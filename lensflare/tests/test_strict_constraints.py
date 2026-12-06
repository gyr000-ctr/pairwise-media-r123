"""lensflare 题面硬约束的独立验证（参照实现只用标准库 + pytest）。

覆盖题面六条约束：
* 遮挡判定与深度缓冲逐像素测试一致（独立 oracle，逐像素、包含边界 UV）；
* 光斑链沿光轴等比生成、数量可配、坐标与解析式 <= 1e-12；
* 亮度随离中心距离单调衰减（严格）；
* 太阳在屏幕外时整链不可见（visible=False 且 brightnesses 全为 0.0）；
* 1 万次查询 <= 400 ms（小缓冲与大缓冲各有用例）；
* 非法光斑数与非法深度缓冲抛彼此可区分的异常类型。
另加：确定性 / 不修改入参 / 仅标准库 / bool 冒充整数被拒绝。
"""

import math
import random
import sys
import time

import pytest

import lensflare
from lensflare import (
    DepthBufferError,
    GhostCountError,
    InvalidDepthError,
    InvalidGhostCountError,
    InvalidGhostIndexError,
    InvalidSunError,
    LensFlare,
    LensFlareError,
)

CENTER = 0.5
TOL = 1e-12


# ------------------------------------------------------------------ 参照实现
def ref_chain(sun, n):
    """光轴等比链：P_i = C + i/(n+1) * (C - L)，i = 1..n。"""
    x, y = sun
    return [
        (
            CENTER + (i + 1) / (n + 1) * (CENTER - x),
            CENTER + (i + 1) / (n + 1) * (CENTER - y),
        )
        for i in range(n)
    ]


def ref_pixel(sun, h, w):
    """光栅化覆盖：像素 (r, c) 覆盖 [c/W, (c+1)/W) × [r/H, (r+1)/H)。"""
    x, y = sun
    c = min(max(math.floor(x * w), 0), w - 1)
    r = min(max(math.floor(y * h), 0), h - 1)
    return r, c


def ref_visible(sun, depth):
    """反向深度约定下的逐像素测试：0.0 = 清屏，正深度 = 更近的遮挡表面。"""
    x, y = sun
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        return False
    h, w = len(depth), len(depth[0])
    r, c = ref_pixel(sun, h, w)
    return not (depth[r][c] > 0.0)


def ref_brightness(index, sun, n, radius=0.5):
    x, y = sun
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        return 0.0
    s = (index + 1) / (n + 1)
    gx = CENTER + s * (CENTER - x)
    gy = CENTER + s * (CENTER - y)
    d = math.hypot(gx - CENTER, gy - CENTER)
    return 1.0 / (1.0 + (d / radius) ** 2)


# ------------------------------------------------------------ 光斑链：等比/数量
@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 8, 16, 32, 100])
def test_chain_length_configurable(n):
    lf = LensFlare(n)
    assert lf.ghosts == n
    chain = lf.chain((0.3, 0.7))
    assert isinstance(chain, list) and len(chain) == n
    assert all(isinstance(p, tuple) and len(p) == 2 for p in chain)
    assert all(isinstance(v, float) for p in chain for v in p)


@pytest.mark.parametrize("n", [1, 4, 7, 12, 25])
@pytest.mark.parametrize(
    "sun",
    [(0.5, 0.5), (0.0, 0.0), (1.0, 1.0), (0.2, 0.3), (0.91, 0.13),
     (0.07, 0.88), (0.3333333333, 0.6666666667), (2.0, 2.0), (-0.4, 0.8),
     (1e-9, 1 - 1e-9)],
)
def test_chain_matches_analytic_formula(n, sun):
    got = LensFlare(n).chain(sun)
    expected = ref_chain(sun, n)
    assert len(got) == n
    for (gx, gy), (ex, ey) in zip(got, expected):
        assert abs(gx - ex) <= TOL, (gx, ex)
        assert abs(gy - ey) <= TOL, (gy, ey)


@pytest.mark.parametrize("sun", [(0.2, 0.3), (0.9, 0.1), (0.0, 0.5), (0.5, 0.9)])
def test_chain_collinear_equally_spaced_increasing(sun):
    n = 6
    chain = LensFlare(n).chain(sun)
    lx, ly = sun
    ax, ay = CENTER - lx, CENTER - ly
    # 共线：叉积为零。
    for gx, gy in chain:
        assert abs(ax * (gy - CENTER) - ay * (gx - CENTER)) <= TOL
    # 每个相邻间距 = |C - L| / (n + 1)。
    steps = [
        math.hypot(chain[i + 1][0] - chain[i][0],
                   chain[i + 1][1] - chain[i][1])
        for i in range(n - 1)
    ]
    if n > 1:
        assert all(abs(s - steps[0]) <= TOL for s in steps)
        assert abs(steps[0] - math.hypot(ax, ay) / (n + 1)) <= TOL
    # 到中心距离严格递增。
    d = [math.hypot(x - CENTER, y - CENTER) for x, y in chain]
    assert all(d[i] < d[i + 1] for i in range(len(d) - 1))


def test_chain_deterministic_new_objects_and_no_mutation():
    lf = LensFlare(4)
    a, b = lf.chain((0.1, 0.1)), lf.chain((0.1, 0.1))
    assert a == b and a is not b and a[0] is not b[0]
    sun = [0.1, 0.2]
    lf.chain(sun)
    assert sun == [0.1, 0.2]


# -------------------------------------------------------------- 亮度：单调衰减
@pytest.mark.parametrize("n", [1, 2, 4, 8, 16])
@pytest.mark.parametrize(
    "sun", [(0.2, 0.3), (0.9, 0.1), (0.1, 0.9), (0.49, 0.51), (0.0, 0.0), (0.25, 0.75)]
)
def test_brightness_kernel_and_strict_decay(n, sun):
    lf = LensFlare(n)
    bs = [lf.brightness(k, sun) for k in range(n)]
    assert all(isinstance(b, float) for b in bs)
    assert all(0.0 <= b <= 1.0 for b in bs)
    for k, b in enumerate(bs):
        assert abs(b - ref_brightness(k, sun, n)) <= TOL
    # 距离越远亮度越低（严格）。
    assert all(bs[i] > bs[i + 1] for i in range(n - 1))
    assert lf.brightnesses(sun) == bs


def test_brightness_center_is_max_and_equal():
    lf = LensFlare(5)
    bs = lf.brightnesses((0.5, 0.5))
    assert all(b == 1.0 for b in bs)


@pytest.mark.parametrize("sun", [(2.0, 2.0), (-1.0, 0.5), (0.5, 1.5),
                                 (1.01, 0.5), (0.5, -0.01), (-1e-9, 0.5)])
def test_offscreen_brightness_all_zero(sun):
    lf = LensFlare(6)
    assert lf.brightnesses(sun) == [0.0] * 6
    assert all(lf.brightness(k, sun) == 0.0 for k in range(6))


def test_brightness_index_validation():
    lf = LensFlare(4)
    for bad in (4, -1, -100, 1.0, True, "0", None):
        with pytest.raises(InvalidGhostIndexError):
            lf.brightness(bad, (0.5, 0.5))
    with pytest.raises(ValueError):
        lf.brightness(9, (0.5, 0.5))


# ---------------------------------------------------------- 遮挡：逐像素一致性
@pytest.mark.parametrize("h,w", [(1, 1), (2, 2), (3, 5), (8, 8), (16, 12), (33, 7)])
def test_visible_matches_independent_pixel_oracle(h, w):
    rng = random.Random(20261206 + h * 97 + w)
    lf = LensFlare(4)
    for _ in range(300):
        depth = [
            [rng.choice([0.0, 0.0, 0.0, 1e-300, 0.05, 0.25, 0.5, 0.9, 1.0, -1e-300])
             for _ in range(w)]
            for _ in range(h)
        ]
        sun = (rng.uniform(-0.3, 1.3), rng.uniform(-0.3, 1.3))
        got = lf.visible(sun, depth)
        expected = ref_visible(sun, depth)
        assert got is expected, (sun, h, w, got, expected)


@pytest.mark.parametrize("h,w", [(1, 1), (2, 2), (4, 4), (5, 7)])
def test_only_sun_pixel_matters(h, w):
    lf = LensFlare(4)
    probes = [(0.0, 0.0), (0.24, 0.76), (0.5, 0.5), (0.75, 0.25),
              (1.0, 1.0), (0.999, 0.001), (0.5 / w, 0.5 / h)]
    for sun in probes:
        r, c = ref_pixel(sun, h, w)
        # 映射像素无遮挡、其余都有遮挡 -> 可见。
        depth = [[1.0] * w for _ in range(h)]
        depth[r][c] = 0.0
        assert lf.visible(sun, depth) is True, (sun, r, c)
        # 只让别的像素遮挡 -> 可见（点查询，不聚合邻域）。
        depth2 = [[0.0] * w for _ in range(h)]
        others = [(rr, cc) for rr in range(h) for cc in range(w)
                  if (rr, cc) != (r, c)]
        for rr, cc in others:
            depth2[rr][cc] = 0.9
        assert lf.visible(sun, depth2) is True, (sun, r, c)
        # 映射像素被遮挡 -> 不可见。
        depth3 = [[0.0] * w for _ in range(h)]
        depth3[r][c] = 0.25
        assert lf.visible(sun, depth3) is False, (sun, r, c)


def test_depth_test_exact_threshold():
    lf = LensFlare(4)
    assert lf.visible((0.5, 0.5), [[0.0]]) is True
    assert lf.visible((0.5, 0.5), [[1e-300]]) is False
    assert lf.visible((0.5, 0.5), [[-1e-300]]) is True
    # 精确可表示正数的最小量级附近仍按 > 0 判定。
    assert lf.visible((0.5, 0.5), [[5e-324]]) is False


@pytest.mark.parametrize("sun", [(2.0, 2.0), (-0.01, 0.5), (0.5, 1.01),
                                (3.0, -3.0), (1.0001, 0.5), (-1e-9, 0.5)])
def test_offscreen_always_invisible(sun):
    lf = LensFlare(4)
    for depth in ([[0.0, 0.0], [0.0, 0.0]],
                  [[1.0] * 8 for _ in range(8)],
                  [[0.5] * 3 for _ in range(3)]):
        assert lf.visible(sun, depth) is False


def test_visible_inplace_mutation_is_revalidated():
    lf = LensFlare(4)
    depth = [[0.0, 0.0], [0.0, 0.0]]
    assert lf.visible((0.5, 0.5), depth) is True
    depth[1][1] = float("nan")
    with pytest.raises(InvalidDepthError):
        lf.visible((0.5, 0.5), depth)
    depth[1][1] = 0.5
    assert lf.visible((0.5, 0.5), depth) is False


def test_depth_input_not_mutated():
    lf = LensFlare(4)
    depth = [[0.0, 0.5], [1.0, 0.25]]
    snapshot = [row[:] for row in depth]
    lf.visible((0.5, 0.5), depth)
    assert depth == snapshot


# ---------------------------------------------------------------- 错误可区分
def test_bad_ghost_count_distinct_from_bad_depth():
    for bad in (0, -1, -100, 1.5, 2.0 + 0.5, "4", None, [4], True, False,
                float("nan"), float("inf")):
        with pytest.raises(InvalidGhostCountError):
            LensFlare(bad)
        with pytest.raises(ValueError):
            LensFlare(bad)

    lf = LensFlare(4)
    for bad in ([], [[]], [[], []], [[1, 2], [3]], [[1, 2], [3, 4, 5]],
                "not-a-depth", None, 42, [[1, "x"]], [[float("nan"), 1.0]],
                [[float("inf"), 1.0]], [[1.0, float("-inf")]], [object()],
                [[1.0], None]):
        with pytest.raises(InvalidDepthError):
            lf.visible((0.5, 0.5), bad)

    assert InvalidGhostCountError is not InvalidDepthError
    assert not issubclass(InvalidGhostCountError, InvalidDepthError)
    assert not issubclass(InvalidDepthError, InvalidGhostCountError)
    for cls in (InvalidGhostCountError, InvalidDepthError):
        assert issubclass(cls, LensFlareError)
        assert issubclass(cls, ValueError)
    # 别名指向同一类型，便于按命名习惯捕获。
    assert GhostCountError is InvalidGhostCountError
    assert DepthBufferError is InvalidDepthError


def test_bad_sun_errors():
    lf = LensFlare(4)
    for bad in [(0.5,), (0.5, 0.5, 0.5), (), "ab", None,
                (float("nan"), 0.5), (0.5, float("inf")),
                ("x", 0.5), ([0.5], 0.5), (True, 0.5), 3]:
        with pytest.raises(InvalidSunError):
            lf.visible(bad, [[1.0]])
        with pytest.raises(InvalidSunError):
            lf.chain(bad)
        with pytest.raises(InvalidSunError):
            lf.brightness(0, bad)
    assert issubclass(InvalidSunError, ValueError)


def test_public_names_exported():
    for name in ("LensFlare", "LensFlareError", "InvalidGhostCountError",
                 "InvalidDepthError", "InvalidSunError", "InvalidGhostIndexError",
                 "GhostCountError", "DepthBufferError", "SunPositionError"):
        assert hasattr(lensflare, name)


# ------------------------------------------------------- 性能：1 万次 <= 400ms
def _best_10k_visible_ms(lf, depth, suns, batches=3):
    """测量 ``batches`` 个连续的 1 万次查询批次，返回 (最快批次毫秒, 全部耗时)。

    计时断言取最快批次（共享机器上调度噪声只会抬高单次观测；预算约束的
    含义是实现有能力在 400ms 内完成 1 万次查询），失败信息列出全部批次
    便于判断是实现退化还是环境争用。
    """
    timings = []
    for _ in range(batches):
        t0 = time.perf_counter()
        for i in range(10_000):
            lf.visible(suns[i % len(suns)], depth)
        timings.append((time.perf_counter() - t0) * 1000.0)
    return min(timings), timings


@pytest.mark.parametrize("size", [2, 4, 8, 16, 32])
def test_visible_10k_small_buffers_under_400ms(size):
    lf = LensFlare(8)
    depth = [[0.0 if (r + c) % 7 == 0 else 0.5 for c in range(size)]
             for r in range(size)]
    suns = [(0.5, 0.5), (0.2, 0.8), (0.9, 0.1), (2.0, 2.0)]
    for i in range(200):
        lf.visible(suns[i % 4], depth)
    best_ms, all_ms = _best_10k_visible_ms(lf, depth, suns)
    assert best_ms <= 400.0, "size=%d batch ms=%s" % (
        size, ["%.1f" % t for t in all_ms])


@pytest.mark.parametrize("size", [64, 128, 256])
def test_visible_10k_large_buffers_under_400ms(size):
    lf = LensFlare(8)
    depth = [[0.0 if (r + c) % 11 == 0 else float((r * c) % 5) * 0.1
              for c in range(size)] for r in range(size)]
    suns = [(0.5, 0.5), (0.2, 0.8), (0.9, 0.1), (2.0, 2.0)]
    for i in range(200):
        lf.visible(suns[i % 4], depth)
    best_ms, all_ms = _best_10k_visible_ms(lf, depth, suns)
    assert best_ms <= 400.0, "size=%d batch ms=%s" % (
        size, ["%.1f" % t for t in all_ms])


def test_chain_and_brightness_perf_sanity():
    lf = LensFlare(4)
    t0 = time.perf_counter()
    for _ in range(10_000):
        lf.chain((0.37, 0.62))
        lf.brightnesses((0.37, 0.62))
    assert (time.perf_counter() - t0) * 1000.0 <= 400.0


# ------------------------------------------------------------ 标准库约束
def test_core_uses_stdlib_only():
    import lensflare.core as core
    src = open(core.__file__, encoding="utf-8").read()
    imported = []
    for line in src.splitlines():
        line = line.strip()
        if line.startswith("import ") or line.startswith("from "):
            if line.startswith("from ."):
                continue
            mod = line.split()[1].split(".")[0]
            imported.append(mod)
            assert mod in sys.stdlib_module_names, "non-stdlib import: %s" % mod
    assert {"math", "numbers", "itertools"} <= set(imported)
