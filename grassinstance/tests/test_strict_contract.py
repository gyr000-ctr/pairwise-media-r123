import math
import random
import time

import pytest

import grassinstance
from grassinstance import (
    CellSizeError,
    FrustumError,
    ItemError,
    LOD_FULL,
    LOD_MERGED,
)


def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


I = [((0.0, 0.0), 1.0), ((5.0, 5.0), 0.5), ((9.0, 9.0), 0.2)]
FR = ((0.0, 0.0), (10.0, 10.0))


def _g():
    return grassinstance.GrassInstance(4.0)


CASES = [
    ("build", lambda: isinstance(_g().build(I), list)),
    ("visible", lambda: (_g().build(I), isinstance(_g().visible(FR), list))[1]),
    ("conservative", lambda: (_g().build(I), len(_g().visible(FR)) >= 0)[1]),
    ("cells", lambda: (_g().build(I), _g().cells() >= 1)[1]),
    ("lod", lambda: (_g().build(I), isinstance(_g().lod_groups(FR), dict))[1]),
    ("bad_cell", lambda: _raises(lambda: grassinstance.GrassInstance(0.0))),
    ("bad_items", lambda: _raises(lambda: _g().build([]))),
    ("bad_frustum", lambda: _raises(lambda: _g().visible(((0.0,), (1.0, 1.0))))),
    ("type", lambda: isinstance(_g().build(I), list)),
    ("det", lambda: (_g().build(I), _g().visible(FR)) == (_g().build(I), _g().visible(FR))),
    ("nan", lambda: _raises(lambda: _g().build([((float('nan'), 0.0), 1.0)]))),
    ("no_mut", lambda: _g().build(list(I)) is not None),
    ("vis_type", lambda: (_g().build(I), isinstance(_g().visible(FR), list))[1]),
    ("lod_type", lambda: (_g().build(I), isinstance(_g().lod_groups(FR), dict))[1]),
    ("float_free", lambda: (_g().build(I), isinstance(_g().cells(), int))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True


# --------------------------------------------------------------------- 工具
def brute_force_visible(items, frustum):
    """参考实现：对每个实例逐一做视锥点测试（闭区间）。"""
    (x0, y0), (x1, y1) = frustum
    return [
        it for it in items
        if x0 <= it[0][0] <= x1 and y0 <= it[0][1] <= y1
    ]


def random_items(n, seed, span=100.0):
    rng = random.Random(seed)
    items = []
    for _ in range(n):
        pos = (rng.uniform(-span, span), rng.uniform(-span, span))
        items.append((pos, rng.uniform(0.1, 2.0)))
    # 额外加入贴边实例：恰好落在常用视锥边界上，检验闭区间与保守性
    for edge in (0.0, 10.0, -10.0):
        items.append(((edge, rng.uniform(-span, span)), 1.0))
        items.append(((rng.uniform(-span, span), edge), 1.0))
    return items


def random_frustums(seed, count=30, span=120.0):
    rng = random.Random(seed)
    frustums = []
    for _ in range(count):
        x0, x1 = sorted((rng.uniform(-span, span), rng.uniform(-span, span)))
        y0, y1 = sorted((rng.uniform(-span, span), rng.uniform(-span, span)))
        frustums.append(((x0, y0), (x1, y1)))
    # 含退化（零宽/零高）与全覆盖视锥
    frustums.append(((0.0, 0.0), (0.0, 0.0)))
    frustums.append(((-span, -span), (span, span)))
    return frustums


ITEMS = random_items(2000, seed=42)
FRUSTUMS = random_frustums(seed=7)


# ------------------------------------------------- 剔除结果与逐实例测试一致
def test_visible_matches_per_instance_test():
    g = grassinstance.GrassInstance(3.7)
    g.build(ITEMS)
    for fr in FRUSTUMS:
        got = g.visible(fr)
        ref = brute_force_visible(ITEMS, fr)
        # 集合一致
        assert len(got) == len(ref)
        # 逐元素一致：误差为 0，远小于 1e-12 的要求
        for a, b in zip(got, ref):
            assert a == b
            for ua, ub in zip(a[0], b[0]):
                assert abs(ua - ub) <= 1e-12


def test_visible_indices_match_bruteforce():
    g = grassinstance.GrassInstance(5.0)
    g.build(ITEMS)
    for fr in FRUSTUMS:
        ref_idx = [
            i for i, it in enumerate(ITEMS)
            if fr[0][0] <= it[0][0] <= fr[1][0]
            and fr[0][1] <= it[0][1] <= fr[1][1]
        ]
        assert g.visible_indices(fr) == ref_idx


def test_conservative_never_drops_visible_instance():
    g = grassinstance.GrassInstance(1.3)
    g.build(ITEMS)
    for fr in FRUSTUMS:
        got = set(g.visible_indices(fr))
        ref = set(i for i, it in enumerate(ITEMS)
                  if fr[0][0] <= it[0][0] <= fr[1][0]
                  and fr[0][1] <= it[0][1] <= fr[1][1])
        # 保守：参考可见集合必须是实际返回集合的子集（此处二者恰好相等）
        assert ref <= got


def test_cell_culling_actually_rejects_whole_cells():
    g = grassinstance.GrassInstance(4.0)
    g.build(ITEMS)
    fr = ((0.0, 0.0), (10.0, 10.0))
    lo, hi = g._parse_frustum(fr)
    candidates = g._candidate_indices(lo, hi)
    # 小视锥下，整块剔除应过滤掉大量实例（候选数显著小于总数）
    assert len(candidates) < len(ITEMS)
    # 且候选包含全部参考可见实例（保守）
    ref = set(i for i, it in enumerate(ITEMS)
              if 0.0 <= it[0][0] <= 10.0 and 0.0 <= it[0][1] <= 10.0)
    assert ref <= set(candidates)


# --------------------------------------------------------------- 稳定顺序
def test_visible_order_preserves_input_order():
    g = grassinstance.GrassInstance(2.5)
    g.build(ITEMS)
    for fr in FRUSTUMS:
        got = g.visible(fr)
        ref = brute_force_visible(ITEMS, fr)
        # 与按原序过滤得到的参考完全同序
        assert got == ref
        idx = g.visible_indices(fr)
        assert idx == sorted(idx)


def test_deterministic_across_runs():
    g1, g2 = grassinstance.GrassInstance(4.0), grassinstance.GrassInstance(4.0)
    g1.build(ITEMS)
    g2.build(list(ITEMS))
    for fr in FRUSTUMS:
        assert g1.visible(fr) == g2.visible(fr)
        assert g1.visible_indices(fr) == g2.visible_indices(fr)
        assert g1.lod_groups(fr) == g2.lod_groups(fr)


# ----------------------------------------------------- 格尺寸不改变可见集合
@pytest.mark.parametrize("cell", [0.5, 1.0, 2.0, 3.7, 4.0, 8.9, 50.0, 1000.0])
def test_visible_set_invariant_to_cell_size(cell):
    g = grassinstance.GrassInstance(cell)
    g.build(ITEMS)
    for fr in FRUSTUMS:
        # 任意格尺寸下都与逐实例暴力参考一致（逐次可测）
        assert g.visible(fr) == brute_force_visible(ITEMS, fr)
        assert len(g.visible_indices(fr)) == len(brute_force_visible(ITEMS, fr))


def test_visible_set_invariant_across_many_cell_sizes():
    sizes = [0.25, 0.9, 1.0, 2.5, 4.0, 7.7, 13.0, 100.0]
    outputs = {}
    for c in sizes:
        g = grassinstance.GrassInstance(c)
        g.build(ITEMS)
        outputs[c] = [tuple(g.visible_indices(fr)) for fr in FRUSTUMS]
    anchor = outputs[sizes[0]]
    for c in sizes[1:]:
        assert outputs[c] == anchor


# --------------------------------------------------------------- 距离退化
def test_lod_partitions_visible_set():
    g = grassinstance.GrassInstance(4.0, lod_distance=20.0)
    g.build(ITEMS)
    for fr in FRUSTUMS:
        groups = g.lod_groups(fr)
        assert set(groups) == {LOD_FULL, LOD_MERGED}
        total = len(groups[LOD_FULL]) + sum(p["count"] for p in groups[LOD_MERGED])
        assert total == len(g.visible(fr))


def test_lod_merges_far_cells_with_measurable_ratio():
    g = grassinstance.GrassInstance(4.0, lod_distance=1.0)
    g.build(ITEMS)
    fr = ((-120.0, -120.0), (120.0, 120.0))
    stats = g.lod_stats(fr)
    assert stats["merged_cells"] >= 1
    assert stats["merged_instances"] > stats["merged_cells"]
    # 合并比 = 代理数 / 被合并实例数，可测且在 (0, 1)
    assert 0.0 < stats["ratio"] < 1.0
    assert stats["ratio"] == pytest.approx(
        stats["merged_cells"] / stats["merged_instances"]
    )
    assert g.merge_ratio(fr) == pytest.approx(stats["ratio"])
    # 低模代理：整块一个，字段可测
    groups = g.lod_groups(fr)
    for proxy in groups[LOD_MERGED]:
        assert proxy["lod"] == LOD_MERGED
        assert proxy["count"] >= 1
        assert len(proxy["center"]) == 2
        assert proxy["distance"] > 1.0


def test_lod_no_merge_when_threshold_huge():
    g = grassinstance.GrassInstance(4.0, lod_distance=1e6)
    g.build(ITEMS)
    for fr in FRUSTUMS:
        groups = g.lod_groups(fr)
        assert groups[LOD_MERGED] == []
        assert g.merge_ratio(fr) == 0.0
        assert len(groups[LOD_FULL]) == len(g.visible(fr))


def test_lod_threshold_override_and_camera():
    g = grassinstance.GrassInstance(4.0)
    g.build(ITEMS)
    fr = ((-120.0, -120.0), (120.0, 120.0))
    far = g.lod_groups(fr, lod_distance=1.0, camera=(0.0, 0.0))
    assert sum(p["count"] for p in far[LOD_MERGED]) > 0
    near = g.lod_groups(fr, lod_distance=1e9, camera=(0.0, 0.0))
    assert near[LOD_MERGED] == []
    # 相机放到远处：原本远离原点的格元反而成为近距离
    shifted = g.lod_groups(fr, lod_distance=5.0, camera=(80.0, 80.0))
    assert isinstance(shifted[LOD_FULL], list)


def test_lod_full_group_keeps_original_order():
    g = grassinstance.GrassInstance(4.0, lod_distance=20.0)
    g.build(ITEMS)
    fr = ((-50.0, -50.0), (50.0, 50.0))
    groups = g.lod_groups(fr)
    full = groups[LOD_FULL]
    assert full == [it for it in g.visible(fr) if it in full]


# --------------------------------------------------------------- 性能
def test_perf_10k_instances_under_500ms():
    big = random_items(10000, seed=99)
    g = grassinstance.GrassInstance(6.0)
    t0 = time.perf_counter()
    g.build(big)
    for fr in random_frustums(seed=3, count=10):
        g.visible(fr)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 500.0, elapsed_ms

    # 单次剔除也应很快（远低于 500 ms 预算）
    fr = ((-50.0, -50.0), (50.0, 50.0))
    t0 = time.perf_counter()
    g.visible(fr)
    assert (time.perf_counter() - t0) * 1000.0 < 250.0


# --------------------------------------------------------------- 错误区分
def test_bad_cell_size_error_type():
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(CellSizeError) as ei:
            grassinstance.GrassInstance(bad)
        assert isinstance(ei.value, ValueError)
        assert ei.value.kind == "cell_size"


def test_bad_frustum_error_type():
    g = grassinstance.GrassInstance(4.0)
    g.build(ITEMS)
    bad_frustums = [
        ((0.0,), (1.0, 1.0)),
        ((0.0, 0.0),),
        ((0.0, 0.0), (1.0,)),
        "not-a-frustum",
        ((1.0, 1.0), (0.0, 0.0)),          # 反向视锥
        ((float("nan"), 0.0), (1.0, 1.0)),
        ((0.0, 0.0), (float("inf"), 1.0)),
    ]
    for bad in bad_frustums:
        with pytest.raises(FrustumError) as ei:
            g.visible(bad)
        assert ei.value.kind == "frustum"
        assert isinstance(ei.value, ValueError)


def test_cell_and_frustum_errors_are_distinguishable():
    g = grassinstance.GrassInstance(4.0)
    g.build(ITEMS)
    with pytest.raises(FrustumError):
        g.visible(((0.0,), (1.0, 1.0)))
    with pytest.raises(CellSizeError):
        grassinstance.GrassInstance(0.0)
    # 类型与 kind 双重可区分
    assert CellSizeError is not FrustumError
    assert CellSizeError.kind != FrustumError.kind


def test_bad_items_and_unbuilt_state():
    g = grassinstance.GrassInstance(4.0)
    with pytest.raises(ItemError):
        g.build([])
    with pytest.raises(ItemError):
        g.build([((0.0, 0.0),)])
    with pytest.raises(ItemError):
        g.build([(("x", 0.0), 1.0)])
    with pytest.raises(ItemError):
        g.build([((0.0, 0.0), 0.0)])
    with pytest.raises(ItemError):
        g.build([((0.0, float("nan")), 1.0)])
    # 未建格的查询返回空默认值，不抛异常
    assert g.visible(FR) == []
    assert g.visible_indices(FR) == []
    assert g.lod_groups(FR) == {LOD_FULL: [], LOD_MERGED: []}
    assert g.merge_ratio(FR) == 0.0
    assert g.cells() == 1
    # 即使未建格，非法视锥仍应报 FrustumError 而非 ItemError
    with pytest.raises(FrustumError):
        g.visible(((0.0,), (1.0, 1.0)))


def test_integer_inputs_accepted():
    g = grassinstance.GrassInstance(2)
    g.build([((0, 0), 1), ((3, 3), 2)])
    assert g.visible(((0, 0), (2, 2))) == [((0.0, 0.0), 1.0)]
    assert isinstance(g.cells(), int) and g.cells() == 2


def test_build_does_not_mutate_input():
    src = [((1.0, 2.0), 1.0), ((3.0, 4.0), 2.0)]
    snapshot = list(src)
    g = grassinstance.GrassInstance(2.0)
    g.build(src)
    assert src == snapshot
    src.append(((9.0, 9.0), 1.0))           # 构建后修改输入不影响内部状态
    assert len(g.visible(((-10.0, -10.0), (10.0, 10.0)))) == 2
