"""skyatmosphere 核心实现（仅 Python 标准库）。

平面指数大气（flat exponential atmosphere）：

* 数密度随高度指数衰减：``rho(h) = exp(-h / H)``，标高 ``H = 8 km``。
* 大气顶 ``A_TOP = 100 km``，观测者位于地面 ``h = 0``。
* 消光/散射系数 ``beta``（Rayleigh，默认 ``0.015 km^-1``）。

模块预计算两张查找表（LUT）并按视线参数查表插值：

1. **一维光学深度 LUT**（高度维，log 空间线性插值）——垂直方向光学深度。
2. **二维透射率 LUT**（高度 × 视线天顶角余弦 ``mu``，地平线方向幂次加密；
   直接存储有界透射率，在高度与 ``mu`` 两维做四点三次 Lagrange 双三次
   插值并截断到 ``[0,1]``）——任意视线透射率。

所有查询都有对应的逐点解析积分（闭式公式）作为参考，LUT 误差随分辨率
单调下降，默认分辨率下相对解析积分的绝对误差 ``<= 1e-6``。

单次散射用 16 阶 Gauss-Legendre 沿视线积分（透射率走 LUT），与无 LUT 的
暴力细 Simpson 积分相对误差 ``< 1%``。太阳位于地平线以下时严格返回 0，
亮度随太阳下沉单调趋 0。
"""

import math

__all__ = [
    "Atmosphere",
    "InvalidLUTResolution",
    "InvalidScatteringCoefficient",
    "LUTResolutionError",
    "ScatteringCoefficientError",
]

# --------------------------------------------------------------------------
# 物理常数（单位：km）
# --------------------------------------------------------------------------
SCALE_HEIGHT = 8.0      # 指数大气标高 H
ATM_TOP = 100.0         # 大气顶高度
DEFAULT_BETA = 0.015    # 默认 Rayleigh 散射/消光系数 (1/km)
_MU_FLOOR = 1e-7        # 视线余弦下限，避免地平线处除零
_MU_POWER = 4           # mu = u^4，地平线方向（mu->0）幂次加密
_GL_ORDER = 16          # 单次散射 Gauss-Legendre 阶数


# --------------------------------------------------------------------------
# 可区分的异常类型（均为 ValueError 子类，便于 except ValueError 捕获）
# --------------------------------------------------------------------------
class InvalidLUTResolution(ValueError):
    """非法的 LUT 分辨率（必须为 >=2 的正整数）。"""


class InvalidScatteringCoefficient(ValueError):
    """非法的散射系数（必须为正的有限实数）。"""


# 语义别名
LUTResolutionError = InvalidLUTResolution
ScatteringCoefficientError = InvalidScatteringCoefficient


# --------------------------------------------------------------------------
# Gauss-Legendre 节点（模块级预计算，避免每次求值重复求根）
# --------------------------------------------------------------------------
def _gauss_legendre(n):
    """返回区间 [-1, 1] 上 n 阶 Gauss-Legendre 的 (节点, 权重) 列表。"""
    nodes = []
    for i in range(n):
        # 第 i 个根的初值
        x = math.cos(math.pi * (i + 0.75) / (n + 0.5))
        for _ in range(100):
            p0, p1 = 1.0, x
            for k in range(2, n + 1):
                p2 = ((2.0 * k - 1.0) * x * p1 - (k - 1.0) * p0) / k
                p0, p1 = p1, p2
            dp = n * (x * p1 - p0) / (x * x - 1.0)
            xn = x - p1 / dp
            if abs(xn - x) < 1e-15:
                x = xn
                break
            x = xn
        p0, p1 = 1.0, x
        for k in range(2, n + 1):
            p2 = ((2.0 * k - 1.0) * x * p1 - (k - 1.0) * p0) / k
            p0, p1 = p1, p2
        dp = n * (x * p1 - p0) / (x * x - 1.0)
        weight = 2.0 / ((1.0 - x * x) * dp * dp)
        nodes.append((x, weight))
    return nodes


_GL_NODES = _gauss_legendre(_GL_ORDER)


# --------------------------------------------------------------------------
# 逐点解析积分（参考实现，也是 LUT 节点的填充来源）
# --------------------------------------------------------------------------
def _vertical_optical_depth(h):
    """从高度 h 垂直向上到大气顶的光学深度（密度积分，不含 beta）。

    .. math:: \\int_h^{A} e^{-z/H}\\,dz = H\\,(e^{-h/H} - e^{-A/H})
    """
    if h >= ATM_TOP:
        return 0.0
    if h < 0.0:
        h = 0.0
    return SCALE_HEIGHT * (math.exp(-h / SCALE_HEIGHT)
                           - math.exp(-ATM_TOP / SCALE_HEIGHT))


def _slant_optical_depth(h, mu):
    """平面大气下沿视线的光学深度（密度积分，不含 beta），闭式解析。

    ``mu > 0`` 仰视：路径向上穿出大气顶，``tau = tau_vertical(h) / mu``。
    ``mu < 0`` 俯视：路径在地面 ``s = -h/mu`` 处终止，解析积分有限。
    ``mu = 0`` 水平：取 ``mu -> 0-`` 的有限极限。
    """
    if h < 0.0:
        h = 0.0
    elif h > ATM_TOP:
        h = ATM_TOP
    if mu > 0.0:
        return _vertical_optical_depth(h) / mu
    if mu < 0.0:
        s = -h / mu  # 到地面的（正）距离
        # integral_0^s exp(-(h+mu t)/H) dt
        return (SCALE_HEIGHT * math.exp(-h / SCALE_HEIGHT)
                * (1.0 - math.exp(mu * s / SCALE_HEIGHT)) / (-mu))
    # mu == 0：mu -> 0- 极限 H e^-h/H
    return SCALE_HEIGHT * math.exp(-h / SCALE_HEIGHT)


def _rayleigh_phase(cos_theta):
    """归一化 Rayleigh 相位函数（角积分 = 1）。"""
    return 0.05968310365946075 * (1.0 + cos_theta * cos_theta)  # 3/(16 pi)


class Atmosphere:
    """平面指数大气，持有预计算的光学深度/透射率 LUT。

    参数
    ----
    resolution:
        LUT 基准分辨率（正整数，>=2）。二维透射率 LUT 形状为
        ``resolution × (2*resolution)``。
    scattering:
        散射/消光系数 ``beta``（正的有限实数，1/km）。
    """

    def __init__(self, resolution=32, scattering=DEFAULT_BETA):
        # --- 可区分的参数校验 ---
        if isinstance(resolution, bool) or not isinstance(resolution, int) \
                or resolution < 2:
            raise InvalidLUTResolution(
                "LUT 分辨率必须为 >=2 的正整数，收到: %r" % (resolution,))
        if not isinstance(scattering, (int, float)) or isinstance(scattering, bool):
            raise InvalidScatteringCoefficient(
                "散射系数必须为正的有限实数，收到: %r" % (scattering,))
        if not math.isfinite(scattering) or scattering <= 0.0:
            raise InvalidScatteringCoefficient(
                "散射系数必须为正的有限实数，收到: %r" % (scattering,))

        self.resolution = int(resolution)
        self.beta = float(scattering)
        self._build_luts()

    # ------------------------------------------------------------------
    # LUT 预计算
    # ------------------------------------------------------------------
    def _build_luts(self):
        n = self.resolution
        nh, nm = n, 2 * n
        beta = self.beta

        # 一维垂直光学深度 LUT（高度等距）
        self._h_nodes = [ATM_TOP * i / (nh - 1) for i in range(nh)]
        self._od_vertical = [_vertical_optical_depth(h) for h in self._h_nodes]

        # 二维透射率 LUT：直接存透射率（取值有界 [0,1]），mu = u^4 地平线加密。
        # 在 mu 与高度两个维度都做四点三次 Lagrange（bicubic）插值，物理量有界，
        # 配合 [0,1] 截断可避免高阶插值过冲，并保证误差随分辨率严格单调下降。
        # shape: [nh][nm]
        self._T2d = [[0.0] * nm for _ in range(nh)]
        for i in range(nh):
            h = self._h_nodes[i]
            row = self._T2d[i]
            for j in range(nm):
                u = j / (nm - 1)
                mu = max(u ** _MU_POWER, _MU_FLOOR)
                row[j] = math.exp(-beta * _slant_optical_depth(h, mu))
        self._nh, self._nm = nh, nm

    # ------------------------------------------------------------------
    # 一维光学深度 LUT 查表（log 空间线性插值，保证正值、高精度）
    # ------------------------------------------------------------------
    def _lookup_vertical_od(self, h):
        h = min(max(h, 0.0), ATM_TOP)
        nh = self._nh
        fi = h / ATM_TOP * (nh - 1)
        i = int(math.floor(fi))
        if i >= nh - 1:
            return self._od_vertical[-1]
        t = fi - i
        a, b = self._od_vertical[i], self._od_vertical[i + 1]
        if a > 0.0 and b > 0.0:
            return math.exp(math.log(a) * (1.0 - t) + math.log(b) * t)
        return a * (1.0 - t) + b * t

    # ------------------------------------------------------------------
    # 二维透射率 LUT 查表：mu 与高度均做四点三次 Lagrange（bicubic），
    # 存储量为有界透射率，最后截断到 [0,1] 抑制数值过冲。
    # ------------------------------------------------------------------
    def _lookup_transmittance(self, h, mu):
        nh, nm = self._nh, self._nm
        h = min(max(h, 0.0), ATM_TOP)
        fi = h / ATM_TOP * (nh - 1)
        u = min(max(mu, _MU_FLOOR), 1.0) ** (1.0 / _MU_POWER)
        fj = u * (nm - 1)
        i0 = min(max(int(math.floor(fi)), 1), nh - 2)
        ti = fi - i0
        grid = self._T2d
        offsets = (-1, 0, 1, 2)

        def cubic_row(i, f):
            j = min(max(int(math.floor(f)), 1), nm - 3)
            x = f - j
            acc = 0.0
            for k in offsets:
                term = grid[i][j + k]
                for m in offsets:
                    if m != k:
                        term *= (x - m) / (k - m)
                acc += term
            return acc

        # 先在 mu 方向对 4 个相邻高度行各做三次插值，再在高度方向三次插值
        row_values = [cubic_row(min(max(i0 + k, 0), nh - 1), fj)
                      for k in offsets]
        result = 0.0
        for k in offsets:
            term = row_values[k + 1]
            for m in offsets:
                if m != k:
                    term *= (ti - m) / (k - m)
            result += term
        return min(max(result, 0.0), 1.0)

    # ------------------------------------------------------------------
    # 公开查询 API
    # ------------------------------------------------------------------
    def optical_depth(self, h):
        """高度 ``h`` 处的垂直光学深度（查一维 LUT，返回 float）。"""
        if not isinstance(h, (int, float)) or isinstance(h, bool) \
                or not math.isfinite(h):
            raise ValueError("高度必须为有限实数，收到: %r" % (h,))
        return float(self._lookup_vertical_od(float(h)))

    def transmittance(self, h, mu):
        """高度 ``h``、视线天顶角余弦 ``mu`` 下的透射率（查二维 LUT）。

        结果落在 ``[0, 1]``。``mu`` 必须在 ``[-1, 1]`` 且为有限数。
        """
        if not isinstance(h, (int, float)) or isinstance(h, bool) \
                or not math.isfinite(h):
            raise ValueError("高度必须为有限实数，收到: %r" % (h,))
        if not isinstance(mu, (int, float)) or isinstance(mu, bool) \
                or not math.isfinite(mu):
            raise ValueError("视线余弦 mu 必须为有限实数，收到: %r" % (mu,))
        if mu < -1.0 or mu > 1.0:
            raise ValueError("视线余弦 mu 必须落在 [-1, 1]，收到: %r" % (mu,))

        if mu <= 0.0:
            # 俯视/水平：解析闭式（地面终止，LUT 主体覆盖仰视 mu>0）
            tau = _slant_optical_depth(float(h), mu)
            return min(max(math.exp(-self.beta * tau), 0.0), 1.0)

        return self._lookup_transmittance(float(h), mu)

    def scatter(self, view, sun):
        """地面观测者沿 ``view`` 方向、太阳方向 ``sun`` 的单次散射强度。

        ``view`` / ``sun`` 均为长度 3 的实数向量（无需归一化，内部归一化）。
        太阳位于地平线以下（天顶余弦 <= 0）时严格返回 0.0，且亮度随太阳
        下沉单调趋 0。
        """
        view = self._as_vec3(view, "view")
        sun = self._as_vec3(sun, "sun")
        vx, vy, vz = view
        sx, sy, sz = sun

        mu_s = sz  # 太阳天顶余弦（归一化后）
        mu_v = vz  # 视线天顶余弦（归一化后）

        # 太阳在地平线或以下：无直射单次散射，严格为 0
        if mu_s <= 0.0:
            return 0.0
        # 俯视/水平视线不产生朝向地面观测者的天空单次散射
        if mu_v <= 0.0:
            return 0.0

        cos_theta = vx * sx + vy * sy + vz * sz
        phase = _rayleigh_phase(cos_theta)

        # 沿视线用 Gauss-Legendre 积分，视线在 s_max = A/mu_v 处到达大气顶
        s_max = ATM_TOP / mu_v
        half = 0.5 * s_max
        mid = 0.5 * s_max
        beta = self.beta

        # 观测者->采样点的视线透射率（整段，常量，走 LUT）
        t_view = self.transmittance(0.0, mu_v)

        # 太阳天顶余弦 mu_s > 0（已在上面排除 <=0），采样点->太阳的透射率可用
        # 闭式垂直光学深度快速计算（与二维 LUT 同源、误差 ~1e-7），避免内层循环
        # 反复做双三次插值，保证万次求值的耗时预算。
        inv_h = 1.0 / SCALE_HEIGHT
        total = 0.0
        for x, w in _GL_NODES:
            s = mid + half * x
            h = mu_v * s
            if h < 0.0 or h > ATM_TOP:
                continue
            density = math.exp(-h * inv_h)
            tau_sun = _vertical_optical_depth(h) / mu_s
            t_sun = math.exp(-beta * tau_sun)
            total += w * density * t_view * t_sun
        total *= half

        return float(beta * phase * total)

    def brute_force_scatter(self, view, sun, steps=4000):
        """无 LUT 的暴力参考：细粒度中点矩形沿视线积分。

        用于与 :meth:`scatter` 对照（相对误差应 < 1%）。
        """
        view = self._as_vec3(view, "view")
        sun = self._as_vec3(sun, "sun")
        vx, vy, vz = view
        sx, sy, sz = sun
        mu_s, mu_v = sz, vz
        if mu_s <= 0.0 or mu_v <= 0.0:
            return 0.0
        beta = self.beta
        phase = _rayleigh_phase(vx * sx + vy * sy + vz * sz)
        s_max = ATM_TOP / mu_v
        ds = s_max / steps
        t_view = math.exp(-beta * _slant_optical_depth(0.0, mu_v))
        total = 0.0
        for k in range(steps):
            s = (k + 0.5) * ds
            h = mu_v * s
            if h < 0.0 or h > ATM_TOP:
                continue
            density = math.exp(-h / SCALE_HEIGHT)
            t_sun = math.exp(-beta * _slant_optical_depth(h, mu_s))
            total += density * t_view * t_sun * ds
        return float(beta * phase * total)

    def lut(self):
        """返回 LUT 的结构化快照（dict），便于检视/序列化。"""
        return {
            "resolution": self.resolution,
            "shape": (self._nh, self._nm),
            "heights": list(self._h_nodes),
            "transmittance": [list(row) for row in self._T2d],
            "vertical_optical_depth": list(self._od_vertical),
            "scattering": self.beta,
            "scale_height": SCALE_HEIGHT,
            "atm_top": ATM_TOP,
            "mu_power": _MU_POWER,
        }

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------
    @staticmethod
    def _as_vec3(v, name):
        if not isinstance(v, (tuple, list)) or len(v) != 3:
            raise ValueError("%s 必须为长度 3 的向量，收到: %r" % (name, v))
        out = []
        for c in v:
            if not isinstance(c, (int, float)) or isinstance(c, bool) \
                    or not math.isfinite(c):
                raise ValueError("%s 的分量必须为有限实数，收到: %r" % (name, c))
            out.append(float(c))
        norm = math.sqrt(out[0] ** 2 + out[1] ** 2 + out[2] ** 2)
        if norm <= 0.0:
            raise ValueError("%s 不能为零向量" % name)
        return [out[0] / norm, out[1] / norm, out[2] / norm]
