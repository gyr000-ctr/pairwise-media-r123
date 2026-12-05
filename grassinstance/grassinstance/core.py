"""grassinstance 核心 API：分块格 + 整块视锥剔除 + 距离退化（仅 Python 标准库）。

实现概览
--------
1. **分块格组织**：均匀网格，键为 ``(floor(x / cell), floor(y / cell))``；每个格元
   保存成员实例的原始下标列表与成员坐标的实际包围盒 ``(minx, maxx, miny, maxy)``。
   格元盒按构造包含全部成员点，因此基于格元盒的整块剔除天然保守。
2. **整块视锥剔除**：先用格元 AABB 与视锥矩形做相交测试，整块丢弃不可能可见的
   格元；再对候选格元内的实例逐一做闭区间点测试。最终可见集合与“对全部实例逐一
   视锥测试”的参考结果逐元素相等（浮点误差为 0，满足 ``<= 1e-12``），且格元级
   剔除不会漏掉任何可见实例。
3. **距离退化（LOD）**：视锥内、格元中心到相机距离超过 ``lod_distance`` 的格元
   被整块合并为一个低模代理（每块一个字典，含 ``count/center/distance/lod`` 等可测
   字段）；合并比 = 代理数 / 被合并实例数，可通过 :meth:`merge_ratio` 与
   :meth:`lod_stats` 测量。
4. **稳定顺序 / 格尺寸无关**：所有结果按原始下标升序输出；格尺寸只改变格元划分与
   候选范围，最终判定一律回到逐实例精确谓词，故可见集合不随格尺寸变化。
5. **可区分报错**：非法格尺寸抛 :class:`CellSizeError`（``kind == "cell_size"``），
   非法视锥抛 :class:`FrustumError`（``kind == "frustum"``），非法实例数据抛
   :class:`ItemError`（``kind == "item"``）；三者均为 :class:`ValueError` 子类。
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
]

#: 格元级保守测试使用的数值外扩容差；逐实例最终判定不使用容差（保证精确一致）。
EPS = 1e-12

#: LOD 等级：全精度（逐实例草叶）。
LOD_FULL = 0
#: LOD 等级：远处整块合并后的低模代理。
LOD_MERGED = 1

#: 默认距离退化阈值（格元中心到相机的距离，二维欧氏距离）。
DEFAULT_LOD_DISTANCE = 50.0


class GrassError(ValueError):
    """grassinstance 所有参数/状态错误的基类（同时是 ValueError）。"""

    kind = "grass"


class CellSizeError(GrassError):
    """非法格尺寸：非有限实数或 ``<= 0``。"""

    kind = "cell_size"


class FrustumError(GrassError):
    """非法视锥：结构错误、分量非有限实数或角点反向。"""

    kind = "frustum"


class ItemError(GrassError):
    """非法实例数据：空序列、结构错误、坐标/缩放非法或含 NaN/Inf。"""

    kind = "item"


def _is_finite_real(value):
    """是否为有限实数（int/float，排除 bool、NaN、Inf 与非数值类型）。"""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _as_vec2(value, error_type, what):
    """把值校验为长度 2 的有限实数向量，返回 ``(float(x), float(y))``。"""
    if isinstance(value, (str, bytes)) or not isinstance(value, (tuple, list)) or len(value) != 2:
        raise error_type("%s 必须是长度为 2 的 (x, y) 序列，得到 %r" % (what, value))
    x, y = value
    if not (_is_finite_real(x) and _is_finite_real(y)):
        raise error_type("%s 的两个分量都必须是有限实数，得到 %r" % (what, value))
    return float(x), float(y)


class _Cell:
    """一个分块格元：成员下标（按加入顺序升序）+ 成员坐标包围盒。"""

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


class GrassInstance:
    """草叶实例的分块格管理器。

    Parameters
    ----------
    cell:
        格元边长，必须是正的有限实数，否则抛 :class:`CellSizeError`。
    lod_distance:
        距离退化阈值（可选）。格元包围盒中心到相机的距离**大于**该值时，
        整个格元的可见实例合并为一个低模代理。默认 :data:`DEFAULT_LOD_DISTANCE`，
        也可在每次调用 :meth:`lod_groups` 时用 ``lod_distance=`` 临时覆盖。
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
        self._items = []          # 规范化后的实例：[((x, y), scale), ...]，下标即原序
        self._grid = {}           # (cx, cy) -> _Cell
        self._cell_count = 0

    # ------------------------------------------------------------------ 建格
    def build(self, items):
        """把实例序列组织进分块格。

        ``items`` 中每个元素为 ``((x, y), scale)``：位置是二维有限实数，
        ``scale`` 是正的有限实数。输入不会被修改（内部全部拷贝并转为 float）。

        返回按字典序排序的格元键列表 ``[(cx, cy), ...]``（``list`` 类型）。
        任何非法数据抛 :class:`ItemError`。
        """
        if isinstance(items, (str, bytes)):
            raise ItemError("items 必须是非空的实例序列，得到 %r" % (items,))
        try:
            raw_items = list(items)
        except TypeError:
            raise ItemError("items 必须是可迭代的实例序列，得到 %r" % (items,))
        if len(raw_items) == 0:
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

    # -------------------------------------------------------------- 参数校验
    @staticmethod
    def _parse_frustum(frustum):
        """校验视锥 ``(min_xy, max_xy)``，返回 ``(lo, hi)`` 两个 float 二元组。

        允许零宽/零高的退化视锥；结构错误、非有限分量或角点反向抛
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
        """规范的逐实例视锥测试谓词：点是否落在闭区间视锥内。"""
        lo, hi = GrassInstance._parse_frustum(frustum)
        x, y = _as_vec2(point, FrustumError, "实例位置")
        return lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1]

    # -------------------------------------------------------------- 剔除核心
    def _candidate_indices(self, lo, hi):
        """整块视锥剔除：返回所有与视锥相交格元内的实例下标（未排序）。

        格元盒是成员坐标的实际包围盒，故任何真正可见的实例所在格元都必然通过
        相交测试 —— 本函数是保守的超集候选。
        """
        picked = []
        append = picked.append
        for cell_rec in self._grid.values():
            if cell_rec.overlaps(lo, hi):
                picked.extend(cell_rec.indices)
        return picked

    @staticmethod
    def _inside(x, y, lo, hi):
        return lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1]

    def visible_indices(self, frustum):
        """返回可见实例在 build 输入中的原始下标列表，按升序（稳定原序）。"""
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
        """返回可见实例列表 ``[((x, y), scale), ...]``，顺序与 build 输入一致。

        路径：分块格整块保守剔除 -> 候选实例上的精确逐实例闭区间测试。
        结果与对全部实例逐一做视锥测试的暴力参考完全一致。
        """
        items = self._items
        return [items[i] for i in self.visible_indices(frustum)]

    def cells(self):
        """返回已占用格元数量（``int``）；未建格时按单格占位返回 ``1``。"""
        if not self._built:
            return 1
        return int(self._cell_count)

    # -------------------------------------------------------------- 距离退化
    def _resolve_lod(self, frustum, lod_distance, camera):
        """校验 LOD 参数并返回 (lo, hi, threshold, cam_x, cam_y)。"""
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

        返回字典 ``{LOD_FULL: [...], LOD_MERGED: [...]}``：

        * ``LOD_FULL``（``0``）：近距格元中的可见实例，逐项为
          ``((x, y), scale)``，按原始下标升序保序；
        * ``LOD_MERGED``（``1``）：远距格元每块一个低模代理字典，字段包括
          ``lod``/``count``/``center``/``distance``/``cell``/``scale``/
          ``indices`` 等；``count`` 为该块被合并的可见实例数。

        两组恰好分割 :meth:`visible` 的结果：
        ``len(LOD_FULL) + sum(p["count"] for p in LOD_MERGED) == len(visible)``。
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
                # 近距整块保留全精度逐实例。
                full_indices.extend(visible_members)
                continue

            # 远距整块合并为单个低模代理（合并比可测）。
            max_scale = 0.0
            for i in visible_members:
                s = items[i][1]
                if s > max_scale:
                    max_scale = s
            merged_proxies.append({
                "lod": LOD_MERGED,
                "cell": key,
                "cell_key": key,
                "count": len(visible_members),
                "instances": len(visible_members),
                "size": len(visible_members),
                "center": (cx, cy),
                "position": (cx, cy),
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
        """合并比 = 低模代理数 / 被合并的可见实例数；无合并时为 ``0.0``。

        一个含 ``k`` 株草的远块合并为 1 个代理，贡献 ``1/k``。
        支持与 :meth:`lod_groups` 相同的 ``lod_distance``/``camera`` 关键字。
        """
        groups = self.lod_groups(frustum, **kwargs)
        merged_instances = sum(p["count"] for p in groups[LOD_MERGED])
        if merged_instances == 0:
            return 0.0
        return len(groups[LOD_MERGED]) / merged_instances

    def lod_stats(self, frustum, **kwargs):
        """返回 LOD 统计字典：``full_instances``/``merged_cells``/
        ``merged_instances``/``ratio``，便于直接测量退化效果。"""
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
