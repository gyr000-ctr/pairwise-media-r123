"""grassinstance 核心 API：分块格 + 整块视锥剔除 + 距离退化（仅 Python 标准库）。

设计要点
--------
1. **分块格**：均匀网格，格元键为 ``(floor(x / cell), floor(y / cell))``。每个格元
   记录成员实例的原始下标与成员坐标的实际包围盒。包围盒按成员坐标构造，因此
   基于格元盒的整块剔除一定是保守的超集，不会漏掉任何可见实例。
2. **整块视锥剔除**：先做格元 AABB 与视锥矩形的相交测试（带 ``EPS`` 外扩），整块
   丢弃不可能可见的格元；再对候选格元中的实例做闭区间点测试。最终结果与逐个
   实例暴力测试逐元素相等（无浮点重算，误差为 0）。
3. **距离退化**：可见格元中心到相机的距离超过 ``lod_distance`` 时，整块可见实例
   合并为一个低模代理；近距格元保留全精度。合并比 = 代理数 / 被合并实例数。
4. **稳定顺序**：所有可见结果都按原始输入下标升序输出，因此剔除后顺序不变；
   格尺寸只影响格元划分与候选范围，最终判定回到逐实例精确谓词，故可见集合与
   格尺寸无关。
5. **可区分报错**：非法格尺寸抛 :class:`CellSizeError`，非法视锥抛
   :class:`FrustumError`，非法实例数据抛 :class:`ItemError`；三者均继承
   :class:`ValueError`，并通过 ``kind`` 区分。
"""

import math

__all__ = [
    "GrassInstance",
    "GrassError",
    "CellSizeError",
    "FrustumError",
    "ItemError",
    "LOD_FULL",
    "LOD_MERGED",
    "EPS",
    "DEFAULT_LOD_DISTANCE",
]

#: 格元级相交测试的数值外扩容差；逐实例最终判定不使用任何容差。
EPS = 1e-12

#: LOD 等级：全精度（逐实例草叶）。
LOD_FULL = 0
#: LOD 等级：远处整块合并后的低模代理。
LOD_MERGED = 1

#: 默认距离退化阈值（格元包围盒中心到相机的二维欧氏距离）。
DEFAULT_LOD_DISTANCE = 50.0


# ---------------------------------------------------------------------------
# 错误类型（均为 ValueError 子类，用 kind 可区分）
# ---------------------------------------------------------------------------
class GrassError(ValueError):
    """grassinstance 参数/状态错误的基类。"""

    kind = "grass"


class CellSizeError(GrassError):
    """非法格尺寸：非有限实数或 ``<= 0``。"""

    kind = "cell_size"


class FrustumError(GrassError):
    """非法视锥（或相机位置）：结构错误、分量非有限或角点反向。"""

    kind = "frustum"


class ItemError(GrassError):
    """非法实例数据：空序列、结构错误、坐标/缩放非法。"""

    kind = "item"


# ---------------------------------------------------------------------------
# 校验辅助
# ---------------------------------------------------------------------------
def _is_finite_real(value):
    """是否为有限实数（int/float，排除 bool/NaN/Inf 及其他类型）。"""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _as_vec2(value, error_type, what):
    """校验为长度 2 的有限实数向量，返回 ``(float(x), float(y))``。"""
    if (
        isinstance(value, (str, bytes))
        or not isinstance(value, (tuple, list))
        or len(value) != 2
    ):
        raise error_type(
            "%s 必须是长度为 2 的 (x, y) 序列，得到 %r" % (what, value)
        )
    x, y = value
    if not (_is_finite_real(x) and _is_finite_real(y)):
        raise error_type("%s 的两个分量都必须是有限实数，得到 %r" % (what, value))
    return float(x), float(y)


# ---------------------------------------------------------------------------
# 格元
# ---------------------------------------------------------------------------
class _Cell:
    """一个分块格元：成员下标 + 成员坐标的实际包围盒。"""

    __slots__ = ("indices", "minx", "maxx", "miny", "maxy")

    def __init__(self, index, x, y):
        self.indices = [index]
        self.minx = x
        self.maxx = x
        self.miny = y
        self.maxy = y

    def add(self, index, x, y):
        self.indices.append(index)
        if x < self.minx:
            self.minx = x
        if x > self.maxx:
            self.maxx = x
        if y < self.miny:
            self.miny = y
        if y > self.maxy:
            self.maxy = y

    def overlaps(self, lo, hi, eps=EPS):
        """格元成员包围盒与视锥 AABB 是否相交（保守，带 eps 外扩）。"""
        return (
            self.maxx >= lo[0] - eps
            and self.minx <= hi[0] + eps
            and self.maxy >= lo[1] - eps
            and self.miny <= hi[1] + eps
        )

    def bounds_center(self):
        return ((self.minx + self.maxx) * 0.5, (self.miny + self.maxy) * 0.5)


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------
class GrassInstance:
    """草叶实例的分块格管理器。

    Parameters
    ----------
    cell:
        格元边长，必须是正的有限实数，否则抛 :class:`CellSizeError`。
    lod_distance:
        距离退化阈值；格元包围盒中心到相机距离大于该值时整块合并为低模代理。
        默认 :data:`DEFAULT_LOD_DISTANCE`，可在每次 :meth:`lod_groups` 调用时覆盖。
    """

    def __init__(self, cell, lod_distance=None):
        if not _is_finite_real(cell) or cell <= 0:
            raise CellSizeError(
                "格尺寸 cell 必须是正的有限实数，得到 %r" % (cell,)
            )
        if lod_distance is None:
            lod_distance = DEFAULT_LOD_DISTANCE
        if not _is_finite_real(lod_distance) or lod_distance <= 0:
            raise GrassError(
                "lod_distance 必须是正的有限实数，得到 %r" % (lod_distance,)
            )
        self.cell = float(cell)
        self.lod_distance = float(lod_distance)
        self._built = False
        self._items = []      # [((x, y), scale), ...]，下标即原序
        self._grid = {}       # (cx, cy) -> _Cell
        self._cell_count = 0

    # ---------------------------------------------------------------- 建格
    def build(self, items):
        """把实例序列组织进分块格，返回排序后的格元键列表（``list``）。

        每个元素为 ``((x, y), scale)``；位置为二维有限实数，``scale`` 为正有限
        实数。输入不会被修改。非法数据抛 :class:`ItemError`。
        """
        if isinstance(items, (str, bytes)):
            raise ItemError("items 必须是非空的实例序列，得到 %r" % (items,))
        try:
            raw_items = list(items)
        except TypeError:
            raise ItemError("items 必须是可迭代的实例序列，得到 %r" % (items,))
        if not raw_items:
            raise ItemError("items 必须是非空的实例序列")

        cell = self.cell
        grid = {}
        stored = []
        for raw in raw_items:
            if not isinstance(raw, (tuple, list)) or len(raw) != 2:
                raise ItemError(
                    "每个实例必须是 ((x, y), scale) 二元组，得到 %r" % (raw,)
                )
            pos, scale = raw
            x, y = _as_vec2(pos, ItemError, "实例位置")
            if not _is_finite_real(scale) or scale <= 0:
                raise ItemError(
                    "实例 scale 必须是正的有限实数，得到 %r" % (scale,)
                )
            scale_f = float(scale)

            idx = len(stored)
            stored.append(((x, y), scale_f))
            key = (math.floor(x / cell), math.floor(y / cell))
            cell_rec = grid.get(key)
            if cell_rec is None:
                grid[key] = _Cell(idx, x, y)
            else:
                cell_rec.add(idx, x, y)

        self._items = stored
        self._grid = grid
        self._cell_count = len(grid)
        self._built = True
        return sorted(grid.keys())

    # ------------------------------------------------------------ 视锥校验
    @staticmethod
    def _parse_frustum(frustum):
        """校验视锥 ``(min_xy, max_xy)``，返回 ``(lo, hi)`` 两个 float 二元组。

        允许零宽/零高退化视锥；结构错误、非有限分量或角点反向抛
        :class:`FrustumError`。
        """
        if not isinstance(frustum, (tuple, list)) or len(frustum) != 2:
            raise FrustumError(
                "视锥必须是 (近角点, 远角点) 两个长度为 2 的坐标序列，得到 %r"
                % (frustum,)
            )
        lo = _as_vec2(frustum[0], FrustumError, "视锥近角点")
        hi = _as_vec2(frustum[1], FrustumError, "视锥远角点")
        if hi[0] < lo[0] or hi[1] < lo[1]:
            raise FrustumError(
                "视锥远角点必须逐分量不小于近角点（不允许反向视锥），得到 %r"
                % (frustum,)
            )
        return lo, hi

    @staticmethod
    def point_visible(point, frustum):
        """逐实例视锥谓词：点是否落在闭区间视锥内。"""
        lo, hi = GrassInstance._parse_frustum(frustum)
        x, y = _as_vec2(point, FrustumError, "实例位置")
        return lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1]

    # ------------------------------------------------------------ 剔除核心
    def _candidate_indices(self, lo, hi):
        """整块剔除：返回与视锥相交的格元内全部实例下标（未排序，保守超集）。"""
        picked = []
        append = picked.append
        for cell_rec in self._grid.values():
            if cell_rec.overlaps(lo, hi):
                append_indices = cell_rec.indices
                picked.extend(append_indices)
        return picked

    @staticmethod
    def _inside(x, y, lo, hi):
        return lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1]

    def visible_indices(self, frustum):
        """返回可见实例的原始下标列表，按升序（剔除后保持原序）。"""
        lo, hi = self._parse_frustum(frustum)
        if not self._built:
            return []
        candidates = self._candidate_indices(lo, hi)
        candidates.sort()
        items = self._items
        return [
            i for i in candidates
            if self._inside(items[i][0][0], items[i][0][1], lo, hi)
        ]

    def visible(self, frustum):
        """返回可见实例 ``[((x, y), scale), ...]``，顺序与 build 输入一致。"""
        items = self._items
        return [items[i] for i in self.visible_indices(frustum)]

    def cells(self):
        """已占用格元数量（``int``）；未建格时按单格占位返回 ``1``。"""
        if not self._built:
            return 1
        return int(self._cell_count)

    # ------------------------------------------------------------ 距离退化
    def _resolve_lod(self, frustum, lod_distance, camera):
        """校验参数并返回 ``(lo, hi, threshold, cam_x, cam_y)``。"""
        lo, hi = self._parse_frustum(frustum)
        if lod_distance is None:
            lod_distance = self.lod_distance
        if not _is_finite_real(lod_distance) or lod_distance <= 0:
            raise GrassError(
                "lod_distance 必须是正的有限实数，得到 %r" % (lod_distance,)
            )
        if camera is None:
            cam_x = (lo[0] + hi[0]) * 0.5
            cam_y = (lo[1] + hi[1]) * 0.5
        else:
            cam_x, cam_y = _as_vec2(camera, FrustumError, "相机位置")
        return lo, hi, float(lod_distance), cam_x, cam_y

    def lod_groups(self, frustum, lod_distance=None, camera=None):
        """按距离把可见内容分为全精度组与整块合并的低模组。

        返回 ``{LOD_FULL: [...], LOD_MERGED: [...]}``。两组恰好分割
        :meth:`visible` 的结果：``len(FULL) + sum(p["count"] for MERGED)
        == len(visible)``。``LOD_MERGED`` 每块一个低模代理字典。
        """
        lo, hi, threshold, cam_x, cam_y = self._resolve_lod(
            frustum, lod_distance, camera
        )
        if not self._built:
            return {LOD_FULL: [], LOD_MERGED: []}

        items = self._items
        full_indices = []
        merged_proxies = []

        for key in sorted(self._grid):
            cell_rec = self._grid[key]
            if not cell_rec.overlaps(lo, hi):
                continue
            cx, cy = cell_rec.bounds_center()
            distance = math.hypot(cx - cam_x, cy - cam_y)

            visible_members = [
                i for i in cell_rec.indices
                if self._inside(items[i][0][0], items[i][0][1], lo, hi)
            ]
            if not visible_members:
                continue

            if distance <= threshold:
                # 近距：整块保留全精度逐实例。
                full_indices.extend(visible_members)
                continue

            # 远距：整块合并为一个低模代理。
            max_scale = 0.0
            for i in visible_members:
                s = items[i][1]
                if s > max_scale:
                    max_scale = s
            merged_proxies.append({
                "lod": LOD_MERGED,
                "cell": key,
                "count": len(visible_members),
                "center": (cx, cy),
                "distance": distance,
                "scale": max_scale,
                "indices": sorted(visible_members),
            })

        full_indices.sort()
        return {
            LOD_FULL: [items[i] for i in full_indices],
            LOD_MERGED: merged_proxies,
        }

    def merge_ratio(self, frustum, **kwargs):
        """合并比 = 低模代理数 / 被合并的可见实例数；无合并时 ``0.0``。"""
        groups = self.lod_groups(frustum, **kwargs)
        merged_instances = sum(p["count"] for p in groups[LOD_MERGED])
        if merged_instances == 0:
            return 0.0
        return len(groups[LOD_MERGED]) / merged_instances

    def lod_stats(self, frustum, **kwargs):
        """返回 ``full_instances``/``merged_cells``/``merged_instances``/``ratio``。"""
        groups = self.lod_groups(frustum, **kwargs)
        merged_instances = sum(p["count"] for p in groups[LOD_MERGED])
        merged_cells = len(groups[LOD_MERGED])
        return {
            "full_instances": len(groups[LOD_FULL]),
            "merged_cells": merged_cells,
            "merged_instances": merged_instances,
            "ratio": (merged_cells / merged_instances) if merged_instances else 0.0,
        }

    def __repr__(self):
        state = "built" if self._built else "empty"
        return (
            "GrassInstance(cell=%r, lod_distance=%r, cells=%d, %s)"
            % (self.cell, self.lod_distance, self._cell_count, state)
        )
