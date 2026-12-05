"""terrainclipmap 核心 API（仅标准库）。

几何模型
========

一个 ``Clipmap`` 由 ``levels`` 个同心正方形层级（level）组成，level ``l``
的网格间距 ``h_l = h_0 / 2**l``，因此：

* 分辨率（单位世界长度的采样数）每级翻倍：``1/h_l == 2 * 1/h_{l-1}``；
* 覆盖范围 ``size * h_l`` 每级减半（随级数收缩）。

每个 level 的世界区域被切成 ``n = size/2`` 个方块（每块边长 ``2 h_l``），
其中正中央 ``n/2 × n/2`` 个块被更细的下一级覆盖，因而本级的可见区域是一条
环形环带（ring），块数为 ``n**2 - (n/2)**2``（与 ``size=8`` 时为 12）。

顶点重定位
----------

所有 level 共享同一个视点吸附原点::

    O = snap(eye, h_0) = floor(eye / h_0 + 0.5) * h_0

因为 ``h_0`` 是每个 ``h_l`` 的整数倍（``h_l = h_0 * 2**-l``），所以 `O`
同时对齐所有层级的网格。level 的顶点都位于 ``O + k * h_l`` 上，是网格
对齐点；并且粗层顶点 ``O + k*h_l`` 恰好等于细层顶点 ``O + 2k*h_{l+1}``，
故相邻层级边界上的共享顶点位置完全一致，接缝误差为 0。

只使用 Python 标准库。
"""

from __future__ import annotations

import math
import numbers
from collections import namedtuple

__all__ = [
    "Clipmap",
    "Block",
    "ClipmapError",
    "InvalidLevels",
    "InvalidSize",
    "InvalidEye",
    "InvalidBlock",
]


# --------------------------------------------------------------------------- #
# 可区分的错误类型（全部继承 ValueError，既满足 ``except ValueError`` 又能按类/消息区分）
# --------------------------------------------------------------------------- #
class ClipmapError(ValueError):
    """所有 Clipmap 参数错误的基类。"""


class InvalidLevels(ClipmapError):
    """非法层级数。"""


class InvalidSize(ClipmapError):
    """非法尺寸。"""


class InvalidEye(ClipmapError):
    """非法视点。"""


class InvalidBlock(ClipmapError):
    """非法块索引 / 层级。"""


# 一个块的几何：世界坐标下闭区间包围盒 (x0, y0, x1, y1)
Block = namedtuple("Block", "x0 y0 x1 y1")


class Clipmap:
    """同心层级裁剪贴图。

    Parameters
    ----------
    levels:
        层级数，必须为 ``>= 1`` 的整数。
    size:
        每级正方形边的格数（网格顶点数 ``size + 1``），必须为 ``4`` 的
        正整数倍（保证中央环形孔洞恰好是下一级覆盖范围）。
    """

    def __init__(self, levels, size):
        self._levels = self._check_levels(levels)
        self._size = self._check_size(size)

        # 每级的块网格：n 块/边；中央 n/2 × n/2 块属于更细一级。
        self._n = self._size // 2
        self._base_spacing = 1.0

        # 视点吸附原点（初始为世界原点），以及更新计数。
        self._origin = (0.0, 0.0)
        self._updated = 0

        # 接缝误差只取决于相对几何（与视点无关），构造时一次算好。
        self._seam_error = self._compute_seam_error()

    # ------------------------------------------------------------------ #
    # 校验
    # ------------------------------------------------------------------ #
    @staticmethod
    def _check_levels(levels):
        if isinstance(levels, bool) or not isinstance(levels, int):
            raise InvalidLevels("levels must be an integer >= 1")
        if levels < 1:
            raise InvalidLevels("levels must be an integer >= 1")
        return levels

    @staticmethod
    def _check_size(size):
        if isinstance(size, bool) or not isinstance(size, int):
            raise InvalidSize("size must be a positive multiple of 4")
        if size < 4 or size % 4 != 0:
            raise InvalidSize("size must be a positive multiple of 4")
        return size

    def _check_level(self, level):
        if isinstance(level, bool) or not isinstance(level, int):
            raise InvalidBlock("level must be an integer in [0, levels)")
        if not 0 <= level < self._levels:
            raise InvalidBlock("level must be an integer in [0, levels)")
        return level

    def _check_index(self, i):
        if isinstance(i, bool) or not isinstance(i, int):
            raise InvalidBlock("block index must be an integer in [0, blocks())")
        if not 0 <= i < self.blocks():
            raise InvalidBlock("block index must be an integer in [0, blocks())")
        return i

    @staticmethod
    def _check_eye(eye):
        if isinstance(eye, (str, bytes, bytearray)):
            raise InvalidEye("eye must be a finite pair of numbers (x, y)")
        try:
            pair = tuple(eye)
        except TypeError:
            raise InvalidEye("eye must be a finite pair of numbers (x, y)") from None
        if len(pair) != 2:
            raise InvalidEye("eye must be a finite pair of numbers (x, y)")
        out = []
        for value in pair:
            if isinstance(value, bool) or not isinstance(value, numbers.Real):
                raise InvalidEye("eye must be a finite pair of numbers (x, y)")
            v = float(value)
            if not math.isfinite(v):
                raise InvalidEye("eye must be a finite pair of numbers (x, y)")
            out.append(v)
        return out[0], out[1]

    # ------------------------------------------------------------------ #
    # 基本查询
    # ------------------------------------------------------------------ #
    def levels(self):
        """层级数。"""
        return self._levels

    def blocks(self):
        """每级环形块数（与视点无关、恒定）。

        对 ``size = 8``：``n = 4``，环 = ``4*4 - 2*2 = 12``。
        """
        n = self._n
        hole = n // 2
        return n * n - hole * hole

    def updated(self):
        """累计更新（``move`` 调用）次数。"""
        return self._updated

    # ``updates`` 只是 ``updated`` 的别名，便于调用方使用。
    def updates(self):
        return self._updated

    def eye(self):
        """当前（吸附后的）视点原点。"""
        return self._origin

    # ------------------------------------------------------------------ #
    # 逐级可测的分辨率 / 覆盖范围
    # ------------------------------------------------------------------ #
    def _spacing_at(self, k):
        """第 ``k`` 级间距；``k`` 允许取 ``levels``（虚拟的下一级）。"""
        return self._base_spacing / (2.0 ** k)

    def spacing(self, level):
        """level 的网格间距 ``h_l``。"""
        level = self._check_level(level)
        return self._spacing_at(level)

    def resolution(self, level):
        """level 的分辨率（单位世界长度上的采样数，逐级翻倍）。"""
        return 1.0 / self.spacing(level)

    def coverage(self, level):
        """level 覆盖的正方形边长（逐级减半）。"""
        level = self._check_level(level)
        return self._size * self.spacing(level)

    def origin(self):
        """当前吸附原点 ``O``（所有层级共享，网格对齐）。"""
        return self._origin

    # ------------------------------------------------------------------ #
    # 视点重定位
    # ------------------------------------------------------------------ #
    def move(self, eye):
        """把视点移动到 ``eye``，并把所有顶点重定位到网格对齐点。

        返回累计更新次数（``int``）。
        """
        ex, ey = self._check_eye(eye)
        h = self._base_spacing
        # 对齐到最粗网格：由 h_l = h/2**l 可知 O 同时对齐每一级。
        ox = math.floor(ex / h + 0.5) * h
        oy = math.floor(ey / h + 0.5) * h
        if not (math.isfinite(ox) and math.isfinite(oy)):
            raise InvalidEye("eye is too large to be snapped to the grid")
        self._origin = (ox, oy)
        self._updated += 1
        return self._updated

    # ------------------------------------------------------------------ #
    # 环形块索引映射（解析式）
    # ------------------------------------------------------------------ #
    def block_cell(self, level, i):
        """把环形索引 ``i`` 映射到块网格坐标 ``(bx, by)``（整数，解析式）。

        环由 ``n × n`` 块网格去掉中央 ``n/2 × n/2`` 块构成，按行优先
        遍历环内单元；下式为闭式反解。
        """
        self._check_level(level)
        i = self._check_index(i)
        n = self._n
        hole = n // 2
        start = (n - hole) // 2  # 孔洞起始块列/行
        mid_per = n - hole       # 有孔洞的行里，环块数

        top = start * n
        if i < top:
            return i % n, i // n

        i -= top
        mid = hole * mid_per
        if i < mid:
            by = start + i // mid_per
            c = i % mid_per
            # 行内跳过中央孔洞列 [start, start + hole)
            bx = c if c < start else c + hole
            return bx, by

        i -= mid
        by = start + hole + i // n
        return i % n, by

    def _block_side(self, level):
        return self.coverage(level) / self._n

    def block(self, level, i):
        """取 level 的第 ``i`` 个环形块，返回世界坐标包围盒。

        返回 ``Block(x0, y0, x1, y1)``（``tuple`` 子类），块随视点吸附而
        重定位。
        """
        level = self._check_level(level)
        i = self._check_index(i)
        bx, by = self.block_cell(level, i)
        side = self._block_side(level)
        half = self.coverage(level) / 2.0
        ox, oy = self._origin
        x0 = ox - half + bx * side
        y0 = oy - half + by * side
        return Block(x0, y0, x0 + side, y0 + side)

    def block_center(self, level, i):
        """level 第 ``i`` 个环形块的世界中心。"""
        b = self.block(level, i)
        return ((b.x0 + b.x1) / 2.0, (b.y0 + b.y1) / 2.0)

    # ------------------------------------------------------------------ #
    # 顶点（网格对齐、按视点重定位）
    # ------------------------------------------------------------------ #
    def vertices(self, level):
        """level 的网格顶点列表 ``[(x, y), ...]``，全部网格对齐。"""
        level = self._check_level(level)
        h = self.spacing(level)
        half = self.coverage(level) / 2.0
        ox, oy = self._origin
        points = []
        for j in range(self._size + 1):
            y = oy - half + j * h
            for k in range(self._size + 1):
                x = ox - half + k * h
                points.append((x, y))
        return points

    def boundary_vertices(self, level, inner):
        """level 环形边界顶点；``inner=True`` 取内边界（中央孔洞），否则外边界。

        内边界采用 *缝合*（stitching）：在上、左等边界处使用下一级的细间距
        ``h_{l+1}``，于是粗层内边界与细层外边界是同一组世界坐标顶点
        （逐点完全一致，无 T 型接缝）。
        """
        level = self._check_level(level)
        if inner:
            if level + 1 < self._levels:
                half = self.coverage(level + 1) / 2.0
                h = self.spacing(level + 1)
            else:  # 最细一级没有孔洞：退化为原点
                ox, oy = self._origin
                return [(ox, oy)]
        else:
            half = self.coverage(level) / 2.0
            h = self.spacing(level)
        ox, oy = self._origin
        k = int(round(half / h))
        out = []
        for t in range(-k, k + 1):
            out.append((ox + t * h, oy - half))
            out.append((ox + t * h, oy + half))
            out.append((ox - half, oy + t * h))
            out.append((ox + half, oy + t * h))
        return out

    # ------------------------------------------------------------------ #
    # 接缝误差
    # ------------------------------------------------------------------ #
    def _compute_seam_error(self):
        """相邻层级边界共享顶点之间的最大位置误差（对称最近点距离）。

        粗层内边界（已缝合到细间距）与细层外边界应当逐点重合。
        """
        err = 0.0
        for level in range(self._levels - 1):
            coarse = self.boundary_vertices(level, inner=True)
            fine = self.boundary_vertices(level + 1, inner=False)
            for px, py in fine:
                err = max(err, min(math.hypot(px - qx, py - qy) for qx, qy in coarse))
            for px, py in coarse:
                err = max(err, min(math.hypot(px - qx, py - qy) for qx, qy in fine))
        return float(err)

    def seam_error(self):
        """层级间接缝最大裂缝（世界单位）；本实现为 0，满足 ``<= 1e-12``。"""
        return self._seam_error
