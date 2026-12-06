"""terrainclipmap -- 环形层级裁剪贴图（geometry clipmap）核心实现。

设计要点
--------
* 每一级（level）是一个由 12 个方形块组成的环：4x4 的块网格去掉中心的
  2x2 空洞（16 - 4 = 12）。所有级别的块数恒为 12。
* 网格间距（分辨率）逐级减半，因此分辨率逐级翻倍、每级的覆盖范围逐级
  收缩一半：

      cell(level)     = 2 ** (levels - 1 - level)
      block_size(l)   = size * cell(l)
      coverage(l)     = 4 * block_size(l)          （外边界边长）

* 视点被吸附到最细一级的网格点上，所有级别共享同一个吸附后的中心。
  因为相邻级别的网格都是最细网格的整数倍，且中心相同，所以第 l 级
  内边界（空洞边界）与第 l+1 级外边界落在同一条线上，顶点逐一重合，
  接缝误差严格为 0。
* 所有坐标在内部都用整数（以最细网格为单位）运算，避免浮点舍入，
  块的位置/尺寸与解析式完全一致（误差 0）。
* 每个块的索引 -> (列, 行) 映射是固定的解析映射（见 ``_INDEX_TO_GRID``）。
* ``move`` 的复杂度为 O(levels)，1 万次更新远低于 600 ms。

仅使用 Python 标准库。
"""

import math

# 每级环的块数 = 4x4 网格减去中心 2x2 空洞
BLOCKS_PER_LEVEL = 12
_GRID = 4
_HOLE_MIN = 1
_HOLE_MAX = 2

# 索引 -> (col, row) 的解析映射（逆时针环序）。
# 0..3   上边一行（row=3）
# 4,5    左边一列的中下两块（col=0, row=2/1）
# 6,7    右边一列的中上两块（col=3, row=1/2）
# 8..11  下边一行（row=0）
_INDEX_TO_GRID = (
    (0, 3), (1, 3), (2, 3), (3, 3),
    (0, 2), (0, 1), (3, 1), (3, 2),
    (0, 0), (1, 0), (2, 0), (3, 0),
)

_GRID_TO_INDEX = {cell: i for i, cell in enumerate(_INDEX_TO_GRID)}


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


class Clipmap:
    """基于裁剪贴图的同心层级地形环带。"""

    #: 每级固定 12 块，便于外部使用。
    BLOCKS_PER_LEVEL = BLOCKS_PER_LEVEL

    def __init__(self, levels, size):
        """构造一个 ``levels`` 级、每块 ``size`` 个网格单元的裁剪贴图。

        参数
        ----
        levels:
            层级数，正整数。非法时抛出 ``ValueError``（信息以
            ``"invalid levels"`` 开头）。
        size:
            每个块的网格分辨率，正整数。非法时抛出 ``ValueError``
            （信息以 ``"invalid size"`` 开头）。
        """
        if not _is_int(levels) or levels < 1 or levels > 1000:
            raise ValueError(
                "invalid levels: expected a positive integer, got %r" % (levels,)
            )
        if not _is_int(size) or size < 1:
            raise ValueError(
                "invalid size: expected a positive integer, got %r" % (size,)
            )

        self._levels = levels
        self._size = size
        # 吸附后的视点（最细网格上的整数坐标）；初始为原点。
        self._center = (0, 0)
        # 最近一次传入的原始视点。
        self._eye = (0.0, 0.0)
        self._updates = 0

    # ------------------------------------------------------------------
    # 基本查询
    # ------------------------------------------------------------------
    def levels(self):
        """返回层级数（int）。"""
        return self._levels

    def blocks(self, level=None):
        """返回每级的块数（恒为 12，int）。

        给出 ``level`` 时会校验其合法性；块数不随层级变化。
        """
        if level is not None:
            self._check_level(level)
        return BLOCKS_PER_LEVEL

    def spacing(self, level):
        """第 ``level`` 级一个网格单元的边长（float，世界单位）。"""
        return float(self._cell(level))

    def resolution(self, level):
        """第 ``level`` 级的网格分辨率（每世界单位的采样数，float）。"""
        return 1.0 / self.spacing(level)

    def coverage(self, level):
        """第 ``level`` 级环带的外边界边长（float，世界单位）。

        逐级收缩一半：``coverage(l + 1) == coverage(l) / 2``。
        """
        return float(4 * self._block_size(level))

    def center(self, level=None):
        """吸附后的视点中心 ``(x, y)``（float）。"""
        if level is not None:
            self._check_level(level)
        return (float(self._center[0]), float(self._center[1]))

    def eye(self):
        """最近一次通过 ``move`` 设置的原始视点 ``(x, y)``（float）。"""
        return self._eye

    def updated(self):
        """已经执行过的有效更新次数（int）。"""
        return self._updates

    # ------------------------------------------------------------------
    # 视点更新
    # ------------------------------------------------------------------
    def move(self, eye):
        """把视点移动到 ``eye`` 并把所有网格重新吸附/重定位。

        ``eye`` 必须是两个有限数值组成的二维点。非法视点抛出
        ``ValueError``（信息以 ``"invalid eye"`` 开头，与非法层级数
        的错误信息不同，便于区分）。

        返回本次发生位置变化的层级数（int）。
        """
        x, y = self._validate_eye(eye)
        new_center = (int(math.floor(x + 0.5)), int(math.floor(y + 0.5)))
        self._eye = (x, y)

        if new_center == self._center:
            return 0

        self._center = new_center
        self._updates += 1
        # 所有级别的环带都以同一中心重新定位。
        return self._levels

    def _validate_eye(self, eye):
        if isinstance(eye, (str, bytes)) or not isinstance(eye, (tuple, list)):
            raise ValueError(
                "invalid eye: expected a finite 2D point, got %r" % (eye,)
            )
        if len(eye) != 2:
            raise ValueError(
                "invalid eye: expected exactly 2 coordinates, got %r" % (eye,)
            )
        values = []
        for component in eye:
            if isinstance(component, bool) or not isinstance(component, (int, float)):
                raise ValueError(
                    "invalid eye: coordinates must be finite numbers, got %r"
                    % (eye,)
                )
            value = float(component)
            if not math.isfinite(value):
                raise ValueError(
                    "invalid eye: coordinates must be finite numbers, got %r"
                    % (eye,)
                )
            values.append(value)
        return values[0], values[1]

    # ------------------------------------------------------------------
    # 块与顶点
    # ------------------------------------------------------------------
    def block(self, level, i):
        """返回第 ``level`` 级第 ``i`` 个块的矩形 ``(x, y, w, h)``。

        坐标是块左下角，``w == h == block_size(level)``。数值为
        float，位于该级网格上。非法层级或块索引抛出 ``ValueError``。
        """
        self._check_level(level)
        if not _is_int(i) or i < 0 or i >= BLOCKS_PER_LEVEL:
            raise ValueError(
                "invalid block index: expected 0 <= i < %d, got %r"
                % (BLOCKS_PER_LEVEL, i)
            )

        col, row = _INDEX_TO_GRID[i]
        size = self._block_size(level)
        cx, cy = self._center
        x = cx + (col - 2) * size
        y = cy + (row - 2) * size
        return (float(x), float(y), float(size), float(size))

    def block_index(self, level, col, row):
        """``block`` 的逆映射：块网格坐标 ``(col, row)`` -> 块索引。"""
        self._check_level(level)
        if not _is_int(col) or not _is_int(row):
            raise ValueError(
                "invalid block grid position: expected integers, got %r"
                % ((col, row),)
            )
        if not (0 <= col < _GRID and 0 <= row < _GRID):
            raise ValueError(
                "invalid block grid position: expected 0 <= col,row < %d, got %r"
                % (_GRID, (col, row))
            )
        if _HOLE_MIN <= col <= _HOLE_MAX and _HOLE_MIN <= row <= _HOLE_MAX:
            raise ValueError(
                "invalid block grid position: %r is inside the hole"
                % ((col, row),)
            )
        return _GRID_TO_INDEX[(col, row)]

    def block_grid(self, level, i):
        """第 ``i`` 个块在 4x4 网格中的 ``(col, row)``。"""
        self._check_level(level)
        if not _is_int(i) or i < 0 or i >= BLOCKS_PER_LEVEL:
            raise ValueError(
                "invalid block index: expected 0 <= i < %d, got %r"
                % (BLOCKS_PER_LEVEL, i)
            )
        return _INDEX_TO_GRID[i]

    def vertices(self, level):
        """第 ``level`` 级所有块的角点（去重后的 ``(x, y)`` 列表）。"""
        self._check_level(level)
        cx, cy = self._center
        size = self._block_size(level)
        points = set()
        for col, row in _INDEX_TO_GRID:
            x = cx + (col - 2) * size
            y = cy + (row - 2) * size
            points.add((x, y))
            points.add((x + size, y))
            points.add((x, y + size))
            points.add((x + size, y + size))
        return [(float(x), float(y)) for x, y in sorted(points)]

    # ------------------------------------------------------------------
    # 接缝
    # ------------------------------------------------------------------
    def seam_error(self):
        """相邻层级接缝处共享顶点的最大位置误差（float）。

        第 l 级空洞边界的顶点应当与第 l+1 级外边界的顶点逐一重合。
        由于各级共享同一个吸附中心、且较粗网格是较细网格的整数倍，
        误差严格为 0.0。
        """
        error = 0.0
        for level in range(self._levels - 1):
            coarse = self._hole_boundary(level)
            fine = self._outer_boundary(level + 1)

            for point in coarse:
                if point in fine:
                    continue
                # 理论上不会发生；若发生则计算到最近共享顶点的距离。
                nearest = min(
                    math.hypot(point[0] - q[0], point[1] - q[1]) for q in fine
                )
                if nearest > error:
                    error = nearest
        return float(error)

    def _hole_boundary(self, level):
        """第 ``level`` 级空洞边界上的所有网格顶点（整数坐标）。"""
        c = self._cell(level)
        half = self._size * c  # 空洞半宽 = 一个块的世界尺寸
        cx, cy = self._center
        points = set()
        for k in range(-self._size, self._size + 1):
            points.add((cx + k * c, cy + half))
            points.add((cx + k * c, cy - half))
            points.add((cx + half, cy + k * c))
            points.add((cx - half, cy + k * c))
        return points

    def _outer_boundary(self, level):
        """第 ``level`` 级外边界上的所有网格顶点（整数坐标）。"""
        c = self._cell(level)
        half = 2 * self._size * c  # 外边界半宽 = 两个块的世界尺寸
        cx, cy = self._center
        points = set()
        span = 2 * self._size
        for k in range(-span, span + 1):
            points.add((cx + k * c, cy + half))
            points.add((cx + k * c, cy - half))
            points.add((cx + half, cy + k * c))
            points.add((cx - half, cy + k * c))
        return points

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------
    def _cell(self, level):
        """第 ``level`` 级网格间距（整数，世界单位）。"""
        self._check_level(level)
        return 1 << (self._levels - 1 - level)

    def _block_size(self, level):
        """第 ``level`` 级单个方块的世界边长（整数）。"""
        self._check_level(level)
        return self._size * (1 << (self._levels - 1 - level))

    def _check_level(self, level):
        if (
            not _is_int(level)
            or level < 0
            or level >= self._levels
        ):
            raise ValueError(
                "invalid level: expected 0 <= level < %d, got %r"
                % (self._levels, level)
            )
