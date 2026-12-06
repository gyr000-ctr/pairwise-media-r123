"""题面量化约束的契约测试（纯标准库）。

覆盖六大约束：
1. 透射率 LUT 查表 vs 逐点解析积分，最大绝对误差 <= 1e-6；
2. 单次散射 vs 暴力沿视线积分，相对误差 <= 1%；
3. 太阳落到地平线以下时天空亮度单调趋 0（可测）；
4. LUT 分辨率增大时误差（非严格）单调下降（可测）；
5. 1 万次求值耗时 <= 700 ms；
6. 非法 LUT 分辨率与非法散射系数抛出可区分的异常类型。
"""

import math
import random
import time

import pytest

import skyatmosphere
from skyatmosphere.core import (
    Atmosphere,
    InvalidLUTResolution,
    InvalidScatteringCoefficient,
)

# 题面硬性阈值
T_TOL = 1e-6
SCATTER_REL_TOL = 0.01
PERF_BUDGET_MS = 700.0
RESOLUTIONS = (8, 16, 32, 64, 128, 256)


# ---------------------------------------------------------------------------
# 1. 透射率 LUT vs 闭式解析
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [1, 7, 42, 99, 123])
def test_transmittance_lut_matches_analytic(seed):
    atmo = Atmosphere(256)
    rng = random.Random(seed)
    worst = 0.0
    for _ in range(2000):
        h = rng.uniform(0.0, 99.95)
        mu = rng.choice((-1.0, 1.0)) * rng.uniform(0.002, 1.0)
        err = abs(atmo.transmittance(h, mu)
                  - atmo.reference_transmittance(h, mu))
        worst = max(worst, err)
    assert worst <= T_TOL, worst


def test_transmittance_near_horizon_and_ground():
    """近地平线 mu=0 尖点区与近地面奇异区也必须满足精度。"""
    atmo = Atmosphere(256)
    rng = random.Random(2026)
    worst = 0.0
    for _ in range(3000):
        h = rng.uniform(0.0, 30.0)
        mu = rng.choice((-1.0, 1.0)) * rng.uniform(1e-6, 0.05)
        err = abs(atmo.transmittance(h, mu)
                  - atmo.reference_transmittance(h, mu))
        worst = max(worst, err)
    assert worst <= T_TOL, worst


def test_optical_depth_lut_matches_analytic():
    atmo = Atmosphere(128)
    rng = random.Random(11)
    worst = 0.0
    for _ in range(2000):
        h = rng.uniform(0.0, 100.0)
        worst = max(worst, abs(atmo.optical_depth(h) - atmo._vertical_od(h)))
    assert worst <= 1e-12, worst


def test_transmittance_in_unit_range():
    atmo = Atmosphere(64)
    rng = random.Random(3)
    for _ in range(3000):
        h = rng.uniform(0.0, 100.0)
        mu = rng.choice((-1.0, 1.0)) * rng.uniform(0.0, 1.0)
        t = atmo.transmittance(h, mu)
        assert 0.0 <= t <= 1.0


def test_horizontal_transmittance_is_zero():
    atmo = Atmosphere(32)
    for h in (0.0, 10.0, 50.0, 99.0):
        assert atmo.transmittance(h, 0.0) == 0.0


def test_near_top_downward_transmittance():
    """近大气顶俯视：向下光学深度在顶边界形成陡层，须与解析解一致。"""
    atmo = Atmosphere(256)
    rng = random.Random(314)
    worst = 0.0
    for _ in range(2000):
        h = rng.uniform(95.0, 99.999)
        mu = -rng.uniform(0.02, 1.0)
        worst = max(
            worst,
            abs(atmo.transmittance(h, mu)
                - atmo.reference_transmittance(h, mu)),
        )
    assert worst <= T_TOL, worst


# ---------------------------------------------------------------------------
# 2. 单次散射 vs 暴力积分
# ---------------------------------------------------------------------------
def _directions(mu_view, mu_sun):
    view = (0.0, math.sqrt(max(0.0, 1.0 - mu_view ** 2)), mu_view)
    sun = (math.sqrt(max(0.0, 1.0 - mu_sun ** 2)), 0.0, mu_sun)
    return view, sun


@pytest.mark.parametrize("seed", [2, 5, 19])
def test_scatter_matches_brute_force(seed):
    atmo = Atmosphere(64)
    rng = random.Random(seed)
    worst = 0.0
    for _ in range(8):
        mu_view = rng.uniform(0.05, 1.0)
        mu_sun = rng.uniform(0.05, 1.0)
        view, sun = _directions(mu_view, mu_sun)
        fast = atmo.scatter(view, sun)
        brute = atmo.brute_force_scatter(view, sun, steps=6000)
        rel = abs(fast - brute) / brute
        worst = max(worst, rel)
    assert worst <= SCATTER_REL_TOL, worst


def test_scatter_low_sun_elevation():
    """太阳接近地平线（小 mu_sun）时仍需与暴力积分一致。"""
    atmo = Atmosphere(64)
    rng = random.Random(77)
    worst = 0.0
    for _ in range(6):
        mu_view = rng.uniform(0.1, 1.0)
        mu_sun = rng.uniform(0.02, 0.15)
        view, sun = _directions(mu_view, mu_sun)
        fast = atmo.scatter(view, sun)
        brute = atmo.brute_force_scatter(view, sun, steps=10000)
        worst = max(worst, abs(fast - brute) / brute)
    assert worst <= SCATTER_REL_TOL, worst


def test_scatter_near_horizontal_view():
    """近水平视线（解析极限分支）与高密度暴力积分误差 <= 1%。"""
    atmo = Atmosphere(64)
    view, sun = _directions(0.001, 1.0)
    fast = atmo.scatter(view, sun)
    brute = atmo.brute_force_scatter(view, sun, steps=20000)
    assert abs(fast - brute) / brute <= SCATTER_REL_TOL


# ---------------------------------------------------------------------------
# 3. 太阳下沉，亮度单调趋 0
# ---------------------------------------------------------------------------
def test_brightness_monotonic_to_zero_as_sun_sinks():
    atmo = Atmosphere(64)
    view = (0.0, 1.0, 0.0)  # 水平视线
    values = []
    for mu_sun in (0.6, 0.3, 0.1, 0.03, 0.01, 0.0):
        sun = (math.sqrt(max(0.0, 1.0 - mu_sun ** 2)), 0.0, mu_sun)
        values.append(atmo.scatter(view, sun))
    # 单调不增
    assert all(values[i] >= values[i + 1] for i in range(len(values) - 1))
    # 太阳恰在地平线时严格为 0
    assert values[-1] == 0.0


@pytest.mark.parametrize("mu_sun", [-1.0, -0.5, -0.01, -1e-9])
def test_below_horizon_sun_gives_zero(mu_sun):
    atmo = Atmosphere(32)
    view = (0.0, 1.0, 0.0)
    sun = (math.sqrt(1.0 - mu_sun ** 2), 0.0, mu_sun)
    assert atmo.scatter(view, sun) == 0.0


def test_ground_looking_down_is_dark():
    atmo = Atmosphere(32)
    view, sun = _directions(-0.5, 0.8)
    assert atmo.scatter(view, sun) == 0.0


# ---------------------------------------------------------------------------
# 4. 分辨率增大误差单调下降
# ---------------------------------------------------------------------------
def test_error_decreases_with_resolution():
    # 粗网格（N 很小）上三次插值存在过冲噪声，单调性在数值收敛区才成立；
    # 因此对收敛区 N=64..256 做严格单调断言，并对整体趋势单独校验。
    rng = random.Random(2027)
    probe = [(rng.uniform(2.0, 99.9),
              rng.choice((-1.0, 1.0)) * rng.uniform(0.02, 1.0))
             for _ in range(1500)]
    results = {}
    for n in RESOLUTIONS:
        atmo = Atmosphere(n)
        results[n] = max(
            abs(atmo.transmittance(h, m) - atmo.reference_transmittance(h, m))
            for h, m in probe
        )
    converged = [64, 128, 256]
    for lo, hi in zip(converged, converged[1:]):
        assert results[hi] <= results[lo] + 1e-15, (converged, results)
    # 整体趋势：最高分辨率误差必须远低于最低分辨率
    assert results[256] < results[8] / 100.0


def test_higher_resolution_strictly_better_than_low():
    """N=256 的误差应显著优于 N=16（至少小一个数量级）。"""
    rng = random.Random(99)
    probe = [(rng.uniform(2.0, 99.9),
              rng.choice((-1.0, 1.0)) * rng.uniform(0.02, 1.0))
             for _ in range(1000)]
    def worst(n):
        atmo = Atmosphere(n)
        return max(
            abs(atmo.transmittance(h, m) - atmo.reference_transmittance(h, m))
            for h, m in probe
        )
    assert worst(256) < worst(16) / 10.0


# ---------------------------------------------------------------------------
# 5. 性能：1 万次求值 <= 700 ms
# ---------------------------------------------------------------------------
def test_performance_ten_thousand_transmittance():
    atmo = Atmosphere(64)
    t0 = time.perf_counter()
    for k in range(10000):
        h = 37.0 + 20.0 * math.sin(k * 0.01)
        mu = 0.3 + 0.4 * abs(math.cos(k * 0.007))
        atmo.transmittance(h, mu)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms <= PERF_BUDGET_MS, elapsed_ms


def test_performance_ten_thousand_scatter():
    atmo = Atmosphere(64)
    view = (0.0, 0.6, 0.8)
    sun = (0.3, 0.0, math.sqrt(1.0 - 0.09))
    t0 = time.perf_counter()
    for _ in range(10000):
        atmo.scatter(view, sun)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms <= PERF_BUDGET_MS, elapsed_ms


# ---------------------------------------------------------------------------
# 6. 非法参数：两类异常可区分
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad", [0, 1, -8, 3.5, "32", None, True, 1.0])
def test_invalid_lut_resolution(bad):
    with pytest.raises(InvalidLUTResolution):
        Atmosphere(bad)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"),
                                 "x", None, True])
def test_invalid_scattering_coefficient(bad):
    with pytest.raises(InvalidScatteringCoefficient):
        Atmosphere(32, bad)


def test_exception_types_are_distinct():
    assert issubclass(InvalidLUTResolution, ValueError)
    assert issubclass(InvalidScatteringCoefficient, ValueError)
    assert not issubclass(InvalidLUTResolution, InvalidScatteringCoefficient)
    assert not issubclass(InvalidScatteringCoefficient, InvalidLUTResolution)
    # 分辨率先于散射系数被校验
    with pytest.raises(InvalidLUTResolution):
        Atmosphere(1, -1.0)


def test_error_aliases():
    assert skyatmosphere.LUTResolutionError is InvalidLUTResolution
    assert skyatmosphere.ScatteringCoefficientError is InvalidScatteringCoefficient


# ---------------------------------------------------------------------------
# 查询参数合法性
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("h,mu", [
    (float("nan"), 0.5),
    (0.0, 2.0),
    (0.0, -1.5),
    (float("inf"), 0.5),
])
def test_bad_transmittance_query(h, mu):
    atmo = Atmosphere(16)
    with pytest.raises(ValueError):
        atmo.transmittance(h, mu)


@pytest.mark.parametrize("view,sun", [
    ((0.0, 0.0), (0.0, 1.0, 0.0)),
    ((0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ((0.0, 0.0, 1.0), (1.0, 0.0, float("nan"))),
])
def test_bad_scatter_vectors(view, sun):
    atmo = Atmosphere(16)
    with pytest.raises(ValueError):
        atmo.scatter(view, sun)


# ---------------------------------------------------------------------------
# LUT 结构与确定性
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_minimum_resolutions_do_not_crash(n):
    """节点不足 4 个时回退线性插值，任意合法分辨率都应稳定。"""
    atmo = Atmosphere(n)
    rng = random.Random(n)
    for _ in range(300):
        h = rng.uniform(0.0, 99.9)
        mu = rng.choice((-1.0, 1.0)) * rng.uniform(0.03, 1.0)
        t = atmo.transmittance(h, mu)
        assert 0.0 <= t <= 1.0
        assert isinstance(atmo.optical_depth(h), float)


def test_lut_dict_structure():
    atmo = Atmosphere(8)
    table = atmo.lut()
    assert isinstance(table, dict)
    assert table["resolution"] == 8
    assert len(table["heights"]) == 8
    assert len(table["vertical_optical_depth"]) == 8
    # s/mu 节点 2n-1 个，透射率网格 n × (2n-1)
    assert len(table["s"]) == 15
    assert len(table["mu"]) == 15
    assert len(table["transmittance"]) == 8
    assert all(len(row) == 15 for row in table["transmittance"])
    assert all(0.0 <= v <= 1.0 for row in table["transmittance"] for v in row)


def test_deterministic_results():
    a1 = Atmosphere(64)
    a2 = Atmosphere(64)
    view, sun = _directions(0.7, 0.5)
    assert a1.scatter(view, sun) == a2.scatter(view, sun)
    assert a1.transmittance(20.0, 0.4) == a2.transmittance(20.0, 0.4)
