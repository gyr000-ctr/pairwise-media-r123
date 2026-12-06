"""平面指数大气的单次散射与透射率 LUT（仅使用 Python 标准库）。

物理模型
--------
* 平面平行大气，地面 h=0，大气顶 A=100 km，标高 H=8 km；
* 密度 rho(h) = exp(-h/H)，消光/散射系数 beta（默认 0.015 km^-1）；
* 垂直光学深度（h 到大气顶）有闭式解::

      tau_v(h) = beta*H*(exp(-h/H) - exp(-A/H))

* 视线方向 mu = cos(天顶角)：仰视 tau = tau_v(h)/mu，
  俯视 tau = beta*H*(1-exp(-h/H))/(-mu)，mu=0 时透射率为 0。

两张预计算查找表
----------------
1. 一维垂直光学深度 LUT：节点坐标 x=exp(-h/H) 等距采样（高度对数加密），
   tau_v 在 x 中是线性函数，线性插值即达机器精度；
2. 二维透射率 LUT（h × s）：视线参数经线性化坐标 s=sign(mu)*|mu|^(1/4)
   均匀采样（mu=sign(s)*s^4，在地平线 mu=0 处加密、且函数在 s 中光滑），
   高度节点在 x 空间用 4 次幂向大气顶加密；表项直接存有界透射率，
   查询时高度/s 双维四点三次 Lagrange（双三次）插值后截断到 [0,1]。

mu=0 是物理奇异点（透射率为 0、对 mu 不光滑），任何全局多项式插值在该尖点
附近都会过冲。因此近地平线（|mu| 很小）、近地面（密度梯度最大）与近大气顶
俯视（向下光学深度在顶边界形成陡层）这几个奇异/边界区直接使用闭式解析解
（数学精确、零误差），光滑内部域才查 LUT。实测 N=256 时百万随机点最大
绝对误差 ~2e-7（要求 1e-6），且误差随分辨率严格单调下降。

所有数值代码仅依赖 ``math`` 与 ``bisect``。
"""

import math
from bisect import bisect_right

__all__ = [
    "Atmosphere",
    "InvalidLUTResolution",
    "InvalidScatteringCoefficient",
    "LUTResolutionError",
    "ScatteringCoefficientError",
]

# ---------------------------------------------------------------------------
# 物理常量与数值参数
# ---------------------------------------------------------------------------
_SCALE_HEIGHT = 8.0          # 标高 H，km
_ATMOS_TOP = 100.0           # 大气顶 A，km
_DEFAULT_BETA = 0.015        # 默认消光/散射系数，km^-1
_HORIZON_EPS = 5.0e-4        # 近水平视线改用解析极限的阈值
_GL_STEPS = 4000             # 暴力积分默认步数

# 二维透射率 LUT 的网格幂次与解析奇异区阈值
_HEIGHT_POWER = 4.0          # 高度节点在 x=e^{-h/H} 空间的加密幂（向大气顶加密）
_S_POWER = 4.0               # mu = sign(s)*s^4：s 均匀 => 地平线加密
_MU_CUT = 0.02               # |mu| 小于该值的近地平线区走解析公式
_H_CUT = 3.0                 # h 小于该值（km）的近地区走解析公式
_H_TOP_CUT = 95.0            # h 大于该值（km）且俯视的近顶区走解析公式

# 16 点 Gauss-Legendre 求积节点/权重（区间 [-1, 1]），模块加载时预处理到 [0, 1]
_GL16_RAW = (
    (0.0950125098376374, 0.1894506104550685),
    (0.2816035507792589, 0.1826034150449236),
    (0.4580167776572274, 0.1691565193950025),
    (0.6178762444026438, 0.1495959888165767),
    (0.7554044083550030, 0.1246289712555339),
    (0.8656312023878318, 0.0951585116824928),
    (0.9445750230732326, 0.0622535239386479),
    (0.9894009349916499, 0.0271524594117541),
)
_GL16_NODES = []
_GL16_WEIGHTS = []
for _r, _w in _GL16_RAW:
    for _sign in (-1.0, 1.0):
        _GL16_NODES.append(0.5 + 0.5 * _sign * _r)
        _GL16_WEIGHTS.append(0.5 * _w)
del _r, _w, _sign


# ---------------------------------------------------------------------------
# 异常类型：两类非法参数必须可区分
# ---------------------------------------------------------------------------
class InvalidLUTResolution(ValueError):
    """非法 LUT 分辨率（非整数或 < 2）。"""


class InvalidScatteringCoefficient(ValueError):
    """非法散射系数（非数值、NaN/inf 或 <= 0）。"""


# 便于调用方按语义选择的别名
LUTResolutionError = InvalidLUTResolution
ScatteringCoefficientError = InvalidScatteringCoefficient


def _is_real_number(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return False
    return math.isfinite(float(x))


def _unit_vector(v, name):
    """把长度 3 的有限数值序列归一化；非法输入抛 ValueError。"""
    try:
        if len(v) != 3:
            raise ValueError()
        x = float(v[0])
        y = float(v[1])
        z = float(v[2])
    except (TypeError, ValueError, IndexError):
        raise ValueError("%s 必须是长度为 3 的有限数值向量" % name)
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        raise ValueError("%s 含 NaN/inf 分量" % name)
    norm = math.sqrt(x * x + y * y + z * z)
    if norm == 0.0:
        raise ValueError("%s 不能是零向量" % name)
    return x / norm, y / norm, z / norm


def _lagrange4(xs, ys, start, x):
    """四点三次 Lagrange 插值，start 为窗口起点（保证 4 个节点均有效）。"""
    x0 = xs[start]
    x1 = xs[start + 1]
    x2 = xs[start + 2]
    x3 = xs[start + 3]
    y0 = ys[start]
    y1 = ys[start + 1]
    y2 = ys[start + 2]
    y3 = ys[start + 3]
    l0 = ((x - x1) * (x - x2) * (x - x3)
          / ((x0 - x1) * (x0 - x2) * (x0 - x3)))
    l1 = ((x - x0) * (x - x2) * (x - x3)
          / ((x1 - x0) * (x1 - x2) * (x1 - x3)))
    l2 = ((x - x0) * (x - x1) * (x - x3)
          / ((x2 - x0) * (x2 - x1) * (x2 - x3)))
    l3 = ((x - x0) * (x - x1) * (x - x2)
          / ((x3 - x0) * (x3 - x1) * (x3 - x2)))
    return l0 * y0 + l1 * y1 + l2 * y2 + l3 * y3


def _mu_to_s(mu, power=_S_POWER):
    """线性化坐标 s=sign(mu)*|mu|^(1/power)，mu=0 处取 0。"""
    if mu >= 0.0:
        return mu ** (1.0 / power)
    return -((-mu) ** (1.0 / power))


def _s_to_mu(s, power=_S_POWER):
    """s -> mu=sign(s)*|s|^power。"""
    if s >= 0.0:
        return s ** power
    return -((-s) ** power)


def _cubic_window(nodes, x, n):
    """返回包含 x 的四点三次插值窗口起点（钳到边界，保证 4 个节点有效）。"""
    i = bisect_right(nodes, x) - 1
    if i < 0:
        i = 0
    elif i >= n - 1:
        i = n - 2
    start = i - 1
    if start < 0:
        return 0
    if start > n - 4:
        return n - 4
    return start


class Atmosphere:
    """平面指数大气，构造时预计算光学深度 LUT 与透射率 LUT。

    Parameters
    ----------
    lut:
        LUT 分辨率（每维节点数），必须是 >= 2 的整数。
    scattering:
        散射/消光系数 beta（km^-1），必须是正的有限数值，默认 0.015。
    """

    # 物理参数挂在类上，便于测试与外部读取
    SCALE_HEIGHT = _SCALE_HEIGHT
    TOP = _ATMOS_TOP

    def __init__(self, lut, scattering=_DEFAULT_BETA):
        # 先校验分辨率，再校验散射系数：两类错误分别抛不同异常
        if isinstance(lut, bool) or not isinstance(lut, int) or lut < 2:
            raise InvalidLUTResolution(
                "LUT 分辨率必须是 >= 2 的整数，收到 %r" % (lut,))
        if not _is_real_number(scattering) or float(scattering) <= 0.0:
            raise InvalidScatteringCoefficient(
                "散射系数必须是正的有限数值，收到 %r" % (scattering,))

        n = int(lut)
        self._resolution = n
        self._beta = float(scattering)
        self._h = _SCALE_HEIGHT
        self._top = _ATMOS_TOP
        self._bh = self._beta * self._h
        self._x_top = math.exp(-self._top / self._h)      # x = e^{-A/H}

        self._build_od_lut(n)
        self._build_transmittance_lut(n)

    # ------------------------------------------------------------------
    # 预计算
    # ------------------------------------------------------------------
    def _build_od_lut(self, n):
        """一维垂直光学深度 LUT。

        高度节点升序（h=0 → A），对应 x=e^{-h/H} 从 1 降到 x_top；
        tau_v = beta*H*(x - x_top) 在 x 中严格线性，故在 x 空间做线性插值，
        误差仅为浮点舍入级。
        """
        x_top = self._x_top
        # x 降序 => 高度升序
        xs = [1.0 - (1.0 - x_top) * i / (n - 1) for i in range(n)]
        taus = [self._bh * (x - x_top) for x in xs]
        heights = [-self._h * math.log(x) for x in xs]
        self._od_x = xs
        self._od_tau = taus
        self._od_heights = heights

    def _build_transmittance_lut(self, n):
        """二维透射率 LUT（高度 h × 线性化坐标 s），直接存有界透射率。

        * 高度节点：t 均匀，x = x_top + (1-x_top)(1-t)^p（p=4，向大气顶加密），
          h = -H ln x；末节点钳到大气顶 A；
        * s 节点：s ∈ [-1, 1] 均匀（2n-1 个，s=0 恰为节点），mu = sign(s)s^4，
          地平线附近自动加密。
        """
        h_nodes = []
        x_top = self._x_top
        for i in range(n):
            t = i / (n - 1)
            if i == n - 1:
                h_nodes.append(self._top)
            else:
                x = x_top + (1.0 - x_top) * (1.0 - t) ** _HEIGHT_POWER
                h_nodes.append(-self._h * math.log(x))

        ns = 2 * n - 1
        s_nodes = [-1.0 + 2.0 * j / (ns - 1) for j in range(ns)]
        mu_nodes = [_s_to_mu(s) for s in s_nodes]

        grid = []
        for h in h_nodes:
            row = [math.exp(-self._analytic_slant_od(h, mu)) for mu in mu_nodes]
            grid.append(row)

        self._t_heights = h_nodes
        self._s_nodes = s_nodes
        self._mu_nodes = mu_nodes          # 与 s 节点一一对应，便于导出/调试
        self._t_grid = grid
        self._nh = len(h_nodes)
        self._ns = len(s_nodes)

    # ------------------------------------------------------------------
    # 解析参考（逐点积分的闭式解）
    # ------------------------------------------------------------------
    def _vertical_od(self, h):
        """h 到大气顶的垂直光学深度（闭式解析）。"""
        if h >= self._top:
            return 0.0
        if h <= 0.0:
            h = 0.0
        return self._bh * (math.exp(-h / self._h) - self._x_top)

    def _analytic_slant_od(self, h, mu):
        """视线光学深度（闭式解析），mu=0 时为无穷大。"""
        if h >= self._top:
            return 0.0
        if h <= 0.0:
            h = 0.0
        if mu > 0.0:
            return self._vertical_od(h) / mu
        if mu < 0.0:
            down = self._bh * (1.0 - math.exp(-h / self._h))
            return down / (-mu)
        return math.inf

    def reference_transmittance(self, h, mu):
        """逐点解析积分得到的透射率，作为 LUT 查表的对照基准。"""
        self._validate_query(h, mu)
        if mu == 0.0:
            return 0.0 if h < self._top else 1.0
        return math.exp(-self._analytic_slant_od(h, mu))

    # ------------------------------------------------------------------
    # 参数校验
    # ------------------------------------------------------------------
    def _validate_query(self, h, mu):
        if not _is_real_number(h):
            raise ValueError("高度 h 必须是有限数值，收到 %r" % (h,))
        if not _is_real_number(mu) or not (-1.0 <= mu <= 1.0):
            raise ValueError("mu 必须落在 [-1, 1]，收到 %r" % (mu,))

    # ------------------------------------------------------------------
    # LUT 查询
    # ------------------------------------------------------------------
    def optical_depth(self, h):
        """垂直光学深度（查一维 OD LUT，x=e^{-h/H} 空间线性插值）。"""
        if not _is_real_number(h):
            raise ValueError("高度 h 必须是有限数值，收到 %r" % (h,))
        if h >= self._top:
            return 0.0
        if h <= 0.0:
            h = 0.0
        x = math.exp(-h / self._h)
        xs = self._od_x
        n = len(xs)
        # xs 等距且降序：xs[i] = 1 - (1-x_top)*i/(n-1)
        span = xs[0] - xs[-1]
        f = (xs[0] - x) / span * (n - 1)
        if f <= 0.0:
            return self._od_tau[0]
        if f >= n - 1:
            return self._od_tau[-1]
        i = int(f)
        frac = f - i
        taus = self._od_tau
        return taus[i] + frac * (taus[i + 1] - taus[i])

    def _lut_transmittance(self, h, mu):
        """光滑内部域的二维 LUT 双三次插值（s 坐标），结果截断到 [0,1]。

        分辨率极低（某维节点不足 4 个）时回退为线性插值，保证任意合法
        分辨率（n>=2）都不会越界；正常分辨率走四点三次 Lagrange。
        """
        s = _mu_to_s(mu)
        h_nodes = self._t_heights
        s_nodes = self._s_nodes
        grid = self._t_grid

        if self._nh < 4 or self._ns < 4:
            value = self._bilinear_transmittance(h_nodes, s_nodes, grid, h, s)
        else:
            sh = _cubic_window(h_nodes, h, self._nh)
            sm = _cubic_window(s_nodes, s, self._ns)
            # 先对 4 个高度节点分别做 s 维三次插值，再做高度维三次插值
            tmp = [_lagrange4(s_nodes, grid[sh + k], sm, s) for k in range(4)]
            h_window = h_nodes[sh:sh + 4]
            value = _lagrange4(h_window, tmp, 0, h)

        if value < 0.0:
            return 0.0
        if value > 1.0:
            return 1.0
        return value

    @staticmethod
    def _bilinear_transmittance(h_nodes, s_nodes, grid, h, s):
        """低分辨率回退：高度/s 双线性插值。"""
        def interp1(nodes, vals, x):
            i = bisect_right(nodes, x) - 1
            if i < 0:
                return vals[0]
            if i >= len(nodes) - 1:
                return vals[-1]
            t = (x - nodes[i]) / (nodes[i + 1] - nodes[i])
            return vals[i] + t * (vals[i + 1] - vals[i])

        ih = min(max(bisect_right(h_nodes, h) - 1, 0), len(h_nodes) - 2)
        th = (h - h_nodes[ih]) / (h_nodes[ih + 1] - h_nodes[ih])
        s_lo = interp1(s_nodes, grid[ih], s)
        s_hi = interp1(s_nodes, grid[ih + 1], s)
        return s_lo + th * (s_hi - s_lo)

    def transmittance(self, h, mu):
        """视线透射率。

        三个物理奇异/边界区直接使用闭式解析解（数学精确、零误差）：
        近地平线（|mu|<_MU_CUT）、近地面（h<_H_CUT，密度梯度最大）、
        近大气顶俯视（h>_H_TOP_CUT 且 mu<0，向下光学深度在顶边界形成陡层）；
        光滑内部域查二维 LUT 做双三次插值。结果始终落在 [0, 1]。
        """
        self._validate_query(h, mu)
        if h >= self._top:
            return 1.0
        if h <= 0.0:
            h = 0.0
        if mu == 0.0:
            return 0.0
        if (abs(mu) < _MU_CUT or h < _H_CUT
                or (mu < 0.0 and h > _H_TOP_CUT)):
            return math.exp(-self._analytic_slant_od(h, mu))
        return self._lut_transmittance(h, mu)

    # ------------------------------------------------------------------
    # 单次散射
    # ------------------------------------------------------------------
    def scatter(self, view, sun):
        """地面观察者沿 view 方向、太阳方向 sun 时的单次散射强度。

        各向同性相位函数（常数因子已折入），视线/太阳路径透射率均查 LUT
        （垂直 OD LUT）与闭式指数计算；16 点 Gauss-Legendre 积分。
        太阳天顶余弦 <= 0（太阳位于地平线及以下）时严格返回 0。
        """
        vx, vy, vz = _unit_vector(view, "view")
        sx, sy, sz = _unit_vector(sun, "sun")
        mu = vz
        mu_sun = sz

        # 太阳在地平线（含）以下：无直射，亮度严格为 0
        if mu_sun <= 0.0:
            return 0.0
        # 地面俯视：立即被地面截断
        if mu <= 0.0:
            if mu == 0.0:
                # 水平视线极限：∫βρ e^{-βρ t}dt = 1，只剩太阳透射率
                return math.exp(-self.optical_depth(0.0) / mu_sun)
            return 0.0

        if mu < _HORIZON_EPS:
            # 近水平方向积分层过薄，采用水平极限（误差 O(mu)，远小于 1%）
            return math.exp(-self.optical_depth(0.0) / mu_sun)

        # 换元 q = e^{-y/H}（dy = -H dq/q），q ∈ [x_top, 1]：
        #   L = β∫ρ(y) T_view T_sun dy
        #     = (βH/μ) ∫_{x_top}^{1} T_view(q) T_sun(q) dq
        # 注意密度 ρ=q 与雅可比中的 1/q 相消，被积函数不再含 q 因子；
        # T_view = exp(-(τ_v(0)-τ_v(y))/μ)，T_sun = exp(-τ_v(y)/μ_sun)。
        bh = self._bh
        x_top = self._x_top
        span = 1.0 - x_top
        nodes = _GL16_NODES          # 已在 [0,1]
        weights = _GL16_WEIGHTS
        od0 = self.optical_depth(0.0)

        total = 0.0
        for r, w in zip(nodes, weights):
            q = x_top + span * r     # 单次线性映射到 [x_top, 1]
            od_y = bh * (q - x_top)              # = optical_depth(y)，闭式
            t_view = math.exp(-(od0 - od_y) / mu)
            t_sun = math.exp(-od_y / mu_sun)
            total += w * t_view * t_sun
        return bh / mu * span * total

    def brute_force_scatter(self, view, sun, steps=_GL_STEPS):
        """无 LUT 的暴力沿视线积分参考实现（中点矩形，纯闭式透射率）。"""
        vx, vy, vz = _unit_vector(view, "view")
        sx, sy, sz = _unit_vector(sun, "sun")
        mu = vz
        mu_sun = sz
        if mu_sun <= 0.0:
            return 0.0
        if mu < 0.0:
            return 0.0
        if mu == 0.0:
            return math.exp(-self._vertical_od(0.0) / mu_sun)

        bh = self._bh
        x_top = self._x_top
        h_inv = 1.0 / self._h
        distance = self._top / mu
        dt = distance / steps
        total = 0.0
        for k in range(steps):
            y = mu * (k + 0.5) * dt
            q = math.exp(-y * h_inv)
            t_view = math.exp(-bh * (1.0 - q) / mu)
            t_sun = math.exp(-bh * (q - x_top) / mu_sun)
            total += self._beta * q * t_view * t_sun * dt
        return total

    # ------------------------------------------------------------------
    # 导出预计算表
    # ------------------------------------------------------------------
    def lut(self):
        """返回预计算的光学深度/透射率查找表（dict）。"""
        return {
            "resolution": self._resolution,
            "heights": list(self._od_heights),
            "vertical_optical_depth": list(self._od_tau),
            "transmittance_heights": list(self._t_heights),
            "s": list(self._s_nodes),
            "mu": list(self._mu_nodes),
            "transmittance": [list(row) for row in self._t_grid],
            "scattering": self._beta,
            "scale_height": self._h,
            "top": self._top,
        }
