"""深层约束测试：裁剪贴图结构、缝合接缝、索引映射、性能与可区分报错。

这些约束来自题面，而 ``test_core.py`` 只轻轻触碰它们；本文件把它们
落实为可执行的断言。
"""

import math
import time

import pytest

import terrainclipmap as T


def _c(levels=3, size=8):
    return T.Clipmap(levels, size)


# --------------------------------------------------------------------------- #
# 逐级可测：分辨率每级 ×2，覆盖范围每级 ÷2
# --------------------------------------------------------------------------- #
def test_resolution_doubles_and_coverage_halves():
    c = _c(levels=4)
    res = [c.resolution(l) for l in range(4)]
    cov = [c.coverage(l) for l in range(4)]
    for l in range(3):
        assert abs(res[l + 1] / res[l] - 2.0) <= 1e-12
        assert abs(cov[l + 1] / cov[l] - 0.5) <= 1e-12
        assert abs(c.spacing(l + 1) * 2.0 - c.spacing(l)) <= 1e-12


# --------------------------------------------------------------------------- #
# 接缝：相邻级边界共享顶点位置逐点一致
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("eye", [(0.0, 0.0), (1.2345, -7.77), (-0.7, 0.2)])
def test_seam_vertex_sets_identical(eye):
    c = _c()
    c.move(eye)
    for lvl in range(c.levels() - 1):
        coarse = set(c.boundary_vertices(lvl, inner=True))
        fine = set(c.boundary_vertices(lvl + 1, inner=False))
        assert coarse == fine
        # 共享顶点必须落在同一个世界正方形边界上（半边长 = 细层覆盖范围的一半）
        half = c.coverage(lvl + 1) / 2.0
        ox, oy = c.origin()
        for px, py in coarse:
            assert abs(max(abs(px - ox), abs(py - oy)) - half) <= 1e-12
        # 成对最近点距离恒为 0
        for px, py in fine:
            assert min(math.hypot(px - qx, py - qy) for qx, qy in coarse) <= 1e-12


def test_seam_error_is_zero_and_finite():
    c = _c()
    c.move((0, 0))
    assert isinstance(c.seam_error(), float)
    assert c.seam_error() <= 1e-12


# --------------------------------------------------------------------------- #
# 顶点按视点重定位到网格对齐点
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("eye", [(0.3, 0.3), (5.5, -2.2), (1e6 + 0.4, 0.0)])
def test_vertices_grid_aligned_after_move(eye):
    c = _c()
    c.move(eye)
    ox, oy = c.origin()
    for lvl in range(c.levels()):
        h = c.spacing(lvl)
        for x, y in c.vertices(lvl):
            assert abs(round((x - ox) / h) - (x - ox) / h) <= 1e-9
            assert abs(round((y - oy) / h) - (y - oy) / h) <= 1e-9


# --------------------------------------------------------------------------- #
# 环形块索引映射：双射、解析式、块数恒定
# --------------------------------------------------------------------------- #
def test_ring_index_bijection_and_analytic_bbox():
    c = _c(levels=4)
    c.move((2.0, -1.0))
    for lvl in range(c.levels()):
        n = c._n
        hole = n // 2
        start = (n - hole) // 2
        cells = [c.block_cell(lvl, i) for i in range(c.blocks())]
        assert len(cells) == c.blocks()
        assert len(set(cells)) == c.blocks()
        for bx, by in cells:
            assert 0 <= bx < n and 0 <= by < n
            # 中央孔洞属于更细一级，环内不得包含
            assert not (start <= bx < start + hole and start <= by < start + hole)
    # 块包围盒 == 解析闭式
    for lvl in range(c.levels()):
        side = c.coverage(lvl) / c._n
        half = c.coverage(lvl) / 2.0
        for i in range(c.blocks()):
            bx, by = c.block_cell(lvl, i)
            b = c.block(lvl, i)
            ex = c.origin()[0] - half + bx * side
            ey = c.origin()[1] - half + by * side
            assert abs(b.x0 - ex) <= 1e-12 and abs(b.y0 - ey) <= 1e-12
            assert abs(b.x1 - (ex + side)) <= 1e-12
            assert abs(b.y1 - (ey + side)) <= 1e-12


def test_block_count_constant_across_moves():
    c = _c(levels=4)
    before = c.blocks()
    for k in range(1000):
        c.move((k * 3.1, -k * 0.7))
    assert c.blocks() == before
    assert c.levels() == 4


# --------------------------------------------------------------------------- #
# 性能：1 万次更新 < 600 ms
# --------------------------------------------------------------------------- #
def test_10000_updates_under_600ms():
    c = _c(levels=6)
    t0 = time.perf_counter()
    for k in range(10000):
        c.move((k * 0.37, k * 0.11))
    dt = time.perf_counter() - t0
    assert dt < 0.600
    assert c.updated() == 10000


# --------------------------------------------------------------------------- #
# 可区分报错
# --------------------------------------------------------------------------- #
def test_errors_are_distinguishable():
    c = _c()
    with pytest.raises(T.InvalidLevels):
        T.Clipmap(0, 8)
    with pytest.raises(T.InvalidSize):
        T.Clipmap(3, 0)
    with pytest.raises(T.InvalidEye):
        c.move((float("nan"), 0))
    with pytest.raises(T.InvalidEye):
        c.move((1,))
    with pytest.raises(T.InvalidBlock):
        c.block(9, 0)


def test_error_classes_are_value_errors():
    for cls in (T.InvalidLevels, T.InvalidSize, T.InvalidEye, T.InvalidBlock):
        assert issubclass(cls, ValueError)
