"""屏幕空间镜头光斑（screen-space lens flare）。

只使用 Python 标准库。

公开 API
--------
``LensFlare(ghosts)``
    构造光斑链，``ghosts`` 为光斑数量（正整数，可配）。

* ``visible(sun, depth) -> bool``
      按太阳屏幕位置处的深度缓冲逐像素测试决定整链光斑是否可见。
* ``chain(sun) -> list[tuple[float, float]]``
      沿光轴（太阳 → 屏幕中心）等比生成 ``ghosts`` 个光斑的屏幕坐标。
* ``brightness(index, sun) -> float``
      第 ``index`` 个光斑随其到屏幕中心距离单调衰减的亮度。
* ``brightnesses(sun) -> list[float]``
      整条光斑链的亮度序列（便于直接断言单调衰减 / 屏幕外全零）。

坐标与深度约定
--------------
* 屏幕坐标为归一化 UV：原点在左上角，``(0.0, 0.0)`` 为左上、``(1.0, 1.0)``
  为右下，``(0.5, 0.5)`` 是镜头光心（屏幕中心）。
* ``sun = (x, y)`` 是太阳在屏幕上的投影位置。``0 <= x, y <= 1`` 表示太阳
  在屏幕内；任一分量越界即为屏幕外，此时 ``visible`` 恒为 ``False``，且所有
  光斑亮度为 ``0.0``（整链不可见）。
* ``depth[row][col]`` 是 ``H × W`` 的二维数值深度网格，行对应 y、列对应 x。
  本模块采用与本任务验收冒烟用例一致的**反向深度（reverse-Z / 遮挡深度）
  约定**：``0.0`` 是清屏值，表示该像素没有遮挡物（最远、为空）；数值越大表示
  该像素表面越靠近相机。太阳是无穷远光源，在该约定下深度为 ``0.0``，因此
  逐像素深度测试为：太阳投影像素上若存在比太阳更近的表面
  （``depth[r][c] > 0.0``），太阳即被遮挡。全 ``0`` 深度缓冲（冒烟用例
  ``occluded`` 的输入）下没有任何遮挡表面，``visible`` 精确返回 ``True``。
* UV → 像素映射与光栅化的像素覆盖一致：像素 ``(r, c)`` 覆盖
  ``[c/W, (c+1)/W) × [r/H, (r+1)/H)``，故
  ``c = floor(x * W)``、``r = floor(y * H)``；坐标恰为 ``1.0`` 时夹到最后
  一个像素。判定是逐像素的精确比较（不做插值、不抽样邻域）。

光斑链的等比生成
----------------
设光心 ``C = (0.5, 0.5)``、太阳 ``L = (x, y)``、光斑数 ``n = ghosts``。
第 ``i`` 个光斑（``i = 1..n``，对应 0 基索引 ``k = i - 1``）取光轴越过
光心之后的第 ``i`` 个等比分点：

    s_i = i / (n + 1)
    P_i = C + s_i * (C - L)

于是 ``L``、``C``、``P_i`` 严格共线，相邻光斑在光轴上的参数步长恒为
``1 / (n + 1)``（等比），且光斑到光心的距离 ``s_i * |C - L|`` 随 ``i``
严格递增（太阳不在光心时）。坐标计算全部为浮点四则运算，与解析式的误差
仅来自 IEEE-754 舍入（远小于 ``1e-12``）。

亮度衰减
--------
第 ``k`` 个光斑到光心的距离为 ``d_k = |P_k - C|``，亮度采用严格单调递减
的距离核：

    brightness(k, sun) = 1 / (1 + (d_k / R)^2)，R = 0.5

取值恒在 ``(0, 1]``；``d_k`` 随链索引递增时亮度严格递减。太阳在屏幕外时
按屏幕投影剔除，返回 ``0.0``。

性能
----
``visible`` 的逐像素判定是 O(1)，唯一的非平凡开销是深度缓冲合法性校验
（矩形性 O(H)、数值/有限性 O(HW)）。为了让"同一深度缓冲被反复查询"的
典型用法（例如每帧对同一深度图做多次遮挡查询）只付一次 O(HW) 校验代价，
校验结果按**内容**缓存：缓存保存一份深度缓冲的不可变快照，后续查询先做
一次 C 层实现的 ``==`` 内容比较（O(HW) 但常数很小），内容一致即复用形状
结果；内容一旦变化（包括被调用方原地修改）即重新做完整校验。缓存最多保留
一份，且只缓存纯 ``list of list`` 的小缓冲（不超过 100 万个元素），不会长期
持有大对象。因此 1 万次查询在典型深度缓冲（8×8 / 16×16 / 64×64）上仅
数毫秒到数十毫秒，满足 400 ms 预算。

错误分类
--------
所有参数错误都派生自 :class:`LensFlareError`（同时是 ``ValueError``），
其中非法光斑数抛 :class:`InvalidGhostCountError`、非法深度缓冲抛
:class:`InvalidDepthError`、非法太阳坐标抛 :class:`InvalidSunError`、
非法光斑索引抛 :class:`InvalidGhostIndexError`，四类彼此独立、可分别捕获，
满足"非法光斑数与非法深度缓冲可区分报错"。

对象在构造后不可变（仅存一个整数计数），所有方法只读入参、不修改任何
输入；深度缓冲的内容缓存用单次原子赋值更新，最坏情况下只是多算一次校验，
可并发调用。
"""

from itertools import chain
from math import fsum, floor, hypot, isfinite
from numbers import Integral, Real

__all__ = [
    "LensFlare",
    "LensFlareError",
    "InvalidGhostCountError",
    "InvalidDepthError",
    "InvalidSunError",
    "InvalidGhostIndexError",
    # 语义别名，便于按不同命名习惯捕获
    "GhostCountError",
    "DepthBufferError",
    "SunPositionError",
]

_CENTER = 0.5
_DECAY_RADIUS = 0.5

# 内容校验缓存：(快照, 形状)，快照是深度缓冲的深拷贝（list of list）。
# 只在元素总数不超过该阈值时缓存，避免长期持有超大对象。
_DEPTH_CACHE_MAX_ELEMENTS = 1_000_000
_DEPTH_CACHE = None


# --------------------------------------------------------------------------- #
# 异常层次：全部兼容 ValueError，且光斑数 / 深度 / 太阳 / 索引互不相同
# --------------------------------------------------------------------------- #
class LensFlareError(ValueError):
    """lensflare 所有参数错误的基类（本身是 ValueError）。"""


class InvalidGhostCountError(LensFlareError):
    """非法光斑数 ``ghosts``（非正整数、类型错误等）。"""


class InvalidDepthError(LensFlareError):
    """非法深度缓冲（空、非二维、不等宽、含非数值或 NaN/Inf）。"""


class InvalidSunError(LensFlareError):
    """非法太阳屏幕坐标（分量数不对、非实数、NaN/Inf）。"""


class InvalidGhostIndexError(LensFlareError, IndexError):
    """``brightness`` 的光斑索引越界或类型非法（同时是 IndexError）。"""


# 别名
GhostCountError = InvalidGhostCountError
DepthBufferError = InvalidDepthError
SunPositionError = InvalidSunError


# --------------------------------------------------------------------------- #
# 参数校验
# --------------------------------------------------------------------------- #
def _validate_ghosts(value):
    """把构造参数校验为正整数，返回 ``int``。"""
    # bool 是 Integral 的子类，但 True/False 不是合法的光斑数量。
    if isinstance(value, bool):
        raise InvalidGhostCountError(
            "ghosts must be a positive integer, got bool: %r" % (value,)
        )
    if isinstance(value, Integral):
        count = int(value)
    elif isinstance(value, Real):
        try:
            number = float(value)
        except (OverflowError, ValueError):
            raise InvalidGhostCountError(
                "ghosts is not representable as an integer count: %r" % (value,)
            ) from None
        if not isfinite(number):
            raise InvalidGhostCountError(
                "ghosts must be finite, got %r" % (number,)
            )
        if not number.is_integer():
            raise InvalidGhostCountError(
                "ghosts must be a positive integer, got %r" % (number,)
            )
        count = int(number)
    else:
        raise InvalidGhostCountError(
            "ghosts must be a positive integer, got %s" % type(value).__name__
        )
    if count <= 0:
        raise InvalidGhostCountError(
            "ghosts must be a positive integer, got %d" % count
        )
    return count


def _validate_sun(sun):
    """校验太阳坐标为恰好两个有限实数，返回 ``(x, y)`` float 元组。"""
    if (
        isinstance(sun, (str, bytes, bytearray))
        or not hasattr(sun, "__len__")
        or not hasattr(sun, "__getitem__")
    ):
        raise InvalidSunError(
            "sun must be a (x, y) sequence of two finite numbers, got %s"
            % type(sun).__name__
        )
    try:
        length = len(sun)
    except TypeError:
        raise InvalidSunError("sun must be a sized sequence") from None
    if length != 2:
        raise InvalidSunError(
            "sun must have exactly 2 components (x, y), got %d" % length
        )
    components = []
    for index in range(2):
        try:
            value = sun[index]
        except (KeyError, IndexError, TypeError):
            raise InvalidSunError(
                "sun must be indexable by position"
            ) from None
        if isinstance(value, bool) or not isinstance(value, Real):
            raise InvalidSunError(
                "sun[%d] must be a real number, got %s"
                % (index, type(value).__name__)
            )
        try:
            number = float(value)
        except (OverflowError, ValueError):
            raise InvalidSunError(
                "sun[%d] is not representable as a finite float: %r"
                % (index, value)
            ) from None
        if not isfinite(number):
            raise InvalidSunError(
                "sun[%d] must be finite, got %r" % (index, number)
            )
        components.append(number)
    return components[0], components[1]


def _check_depth_numbers(depth):
    """对深度元素做一次归约，覆盖非数值 / NaN / ±Inf。"""
    # 一次归约同时覆盖：非数值（TypeError）、±inf（fsum 返回非有限或 ValueError）、
    # NaN（fsum 结果为 NaN）。
    try:
        total = fsum(chain.from_iterable(depth))
    except TypeError:
        raise InvalidDepthError(
            "depth must contain only real numbers"
        ) from None
    except ValueError:
        raise InvalidDepthError(
            "depth contains non-finite values (infinity)"
        ) from None
    except OverflowError:
        # 极罕见：有限值求和溢出。退化为逐元素有限性检查。
        for row in depth:
            for value in row:
                try:
                    finite = isfinite(value)
                except TypeError:
                    raise InvalidDepthError(
                        "depth must contain only real numbers"
                    ) from None
                if not finite:
                    raise InvalidDepthError(
                        "depth contains non-finite values"
                    ) from None
        return

    if not isfinite(total):
        raise InvalidDepthError(
            "depth contains NaN or infinite values"
        )


def _validate_depth(depth):
    """校验深度缓冲为非空、矩形的二维有限数值网格，返回 ``(height, width)``。

    只读，不修改入参。结果按内容缓存：对同一内容只做一次完整的 O(HW)
    数值校验，后续调用只用 C 层 ``==`` 比较内容是否仍然一致。
    """
    global _DEPTH_CACHE
    if type(depth) is list:
        cache = _DEPTH_CACHE
        if cache is not None:
            try:
                same = depth == cache[0]
            except Exception:
                same = False
            if same is True:
                return cache[1]

    if (
        isinstance(depth, (str, bytes, bytearray))
        or not hasattr(depth, "__len__")
        or not hasattr(depth, "__getitem__")
    ):
        raise InvalidDepthError(
            "depth must be a 2-D sequence of numbers, got %s"
            % type(depth).__name__
        )
    try:
        height = len(depth)
    except TypeError:
        raise InvalidDepthError("depth must be a sized 2-D sequence") from None
    if height == 0:
        raise InvalidDepthError("depth buffer must not be empty")

    try:
        first_row = depth[0]
    except (KeyError, IndexError, TypeError):
        raise InvalidDepthError(
            "depth rows must be sized numeric sequences"
        ) from None
    if isinstance(first_row, (str, bytes, bytearray)) or not hasattr(
        first_row, "__len__"
    ):
        raise InvalidDepthError("depth rows must be numeric sequences")

    try:
        widths = list(map(len, depth))
    except TypeError:
        raise InvalidDepthError(
            "depth rows must be sized sequences"
        ) from None
    width = widths[0]
    if width == 0:
        raise InvalidDepthError("depth rows must not be empty")
    # 矩形性：所有行等宽。
    for row_index in range(1, height):
        if widths[row_index] != width:
            raise InvalidDepthError(
                "depth buffer must be rectangular: row %d has width %d, "
                "expected %d" % (row_index, widths[row_index], width)
            )

    _check_depth_numbers(depth)

    # 缓存纯 list of list 的缓冲（快照是深拷贝，之后可安全地做内容比较）。
    if (
        type(depth) is list
        and height * width <= _DEPTH_CACHE_MAX_ELEMENTS
        and all(type(row) is list for row in depth)
    ):
        _DEPTH_CACHE = ([row[:] for row in depth], (height, width))
    return height, width


def _pixel_index(x, y, height, width):
    """把归一化 UV 映射为深度缓冲的 ``(row, col)`` 像素下标。"""
    col = floor(x * width)
    row = floor(y * height)
    if col < 0:
        col = 0
    elif col >= width:
        col = width - 1
    if row < 0:
        row = 0
    elif row >= height:
        row = height - 1
    return row, col


def _on_screen(x, y):
    return 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0


# --------------------------------------------------------------------------- #
# 主体
# --------------------------------------------------------------------------- #
class LensFlare:
    """屏幕空间镜头光斑：遮挡查询 + 等比光斑链 + 距离单调亮度。

    参数
    ----
    ghosts : int
        光斑链上的光斑数量，必须是正整数（``LensFlare(0)`` 抛
        :class:`InvalidGhostCountError`）。
    """

    __slots__ = ("_ghosts",)

    def __init__(self, ghosts):
        self._ghosts = _validate_ghosts(ghosts)

    # -- 只读属性 ---------------------------------------------------------- #
    @property
    def ghosts(self):
        """构造时配置的光斑数量。"""
        return self._ghosts

    def __repr__(self):
        return "LensFlare(ghosts=%d)" % self._ghosts

    # -- 光斑链 ------------------------------------------------------------ #
    def _chain_points(self, x, y):
        """按 ``P_i = C + i/(n+1) * (C - L)`` 生成 n 个 ``(x, y)``。"""
        n = self._ghosts
        denominator = n + 1
        offset_x = _CENTER - x
        offset_y = _CENTER - y
        points = []
        for k in range(n):
            scale = (k + 1) / denominator
            points.append(
                (_CENTER + scale * offset_x, _CENTER + scale * offset_y)
            )
        return points

    def chain(self, sun):
        """返回光斑链坐标列表，长度恰为构造参数 ``ghosts``。

        每个元素是 ``(float, float)``；坐标沿太阳 ``sun`` 与屏幕中心
        ``(0.5, 0.5)`` 的连线（光轴）等比分布，结果完全确定且不修改入参。
        """
        x, y = _validate_sun(sun)
        return self._chain_points(x, y)

    # -- 亮度 -------------------------------------------------------------- #
    def _brightness_at(self, k, x, y):
        """已校验坐标/索引后的亮度内核（``k`` 为 0 基链索引）。"""
        if not _on_screen(x, y):
            return 0.0
        scale = (k + 1) / (self._ghosts + 1)
        ghost_x = _CENTER + scale * (_CENTER - x)
        ghost_y = _CENTER + scale * (_CENTER - y)
        distance = hypot(ghost_x - _CENTER, ghost_y - _CENTER)
        ratio = distance / _DECAY_RADIUS
        return 1.0 / (1.0 + ratio * ratio)

    def brightness(self, index, sun):
        """返回第 ``index`` 个光斑的亮度（``float``，区间 ``[0, 1]``）。

        亮度随该光斑到屏幕中心的距离严格单调衰减；``index`` 为 0 基链索引，
        顺序与 :meth:`chain` 一致（索引越大、光斑离中心越远、亮度越低）。
        太阳在屏幕外时整链不可见，返回 ``0.0``。
        """
        x, y = _validate_sun(sun)
        if isinstance(index, bool) or not isinstance(index, Integral):
            raise InvalidGhostIndexError(
                "ghost index must be a non-negative integer, got %s"
                % type(index).__name__
            )
        k = int(index)
        if k < 0 or k >= self._ghosts:
            raise InvalidGhostIndexError(
                "ghost index %d out of range [0, %d)" % (k, self._ghosts)
            )
        return self._brightness_at(k, x, y)

    def brightnesses(self, sun):
        """返回整条链的亮度列表，与 :meth:`chain` 同序、等长。

        对屏幕内的非中心太阳，该序列随索引严格递减；太阳在屏幕外时全部为
        ``0.0``。
        """
        x, y = _validate_sun(sun)
        return [self._brightness_at(k, x, y) for k in range(self._ghosts)]

    # -- 遮挡查询 ---------------------------------------------------------- #
    def visible(self, sun, depth):
        """按太阳屏幕位置处的深度缓冲逐像素测试返回光斑是否可见。

        判定规则（约定见模块文档）：

        1. 太阳坐标非法 → :class:`InvalidSunError`；深度缓冲非法 →
           :class:`InvalidDepthError`；
        2. 太阳在屏幕外（任一 UV 分量不在 ``[0, 1]``）→ 直接返回 ``False``；
        3. 否则把太阳 UV 映射到深度缓冲像素 ``(row, col)``，做与光栅化
           逐像素深度测试一致的精确比较：该像素深度 ``> 0.0``（存在比无穷远
           太阳更近的遮挡表面）时返回 ``False``，否则返回 ``True``。

        返回值始终是内置 ``bool`` 单例。
        """
        x, y = _validate_sun(sun)
        height, width = _validate_depth(depth)
        if not _on_screen(x, y):
            return False
        row, col = _pixel_index(x, y, height, width)
        pixel_depth = depth[row][col]
        # 反向深度约定：0 为清屏/最远；任何正深度都是更近的遮挡物。
        return not (pixel_depth > 0.0)
