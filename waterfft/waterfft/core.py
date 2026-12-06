"""水面 FFT：高斯随机初始频谱 + 色散关系相位演化 + 逆变换高度场。

物理模型（Tessendorf, *Simulating Ocean Water* 风格，深水/有限水深通用）：

1. 网格波矢由 FFT 模式索引映射到有符号物理波数
   ``k_j = 2π/L · (j, j < n/2 时; j-n, 其余)``。
2. 色散关系 ``ω(k) = sqrt(g·|k|·tanh(|k|·h))``，``h`` 为水深，
   不传 ``h`` 时取深水极限 ``ω(k) = sqrt(g·|k|)``。
3. 初始频谱幅度服从高斯分布，方差由 Phillips 谱 ``P_h(k)`` 给出：
   ``h₀(k) = (ξ1 + iξ2)/√2 · √P_h(k)``，ξ1、ξ2 为独立标准高斯随机数；
   零频与 Nyquist 模式强制为 0（保证高度场均值为 0 且逆变换为实）。
4. 相位按色散关系演化：
   ``h(k,t) = h₀(k)·e^{iωt} + conj(h₀(-k))·e^{-iωt}``，
   该构造天然满足 Hermitian 共轭对称，逆 FFT 得到实高度场。

仅使用 Python 标准库（``math``、``cmath``、``random``）。
"""

import cmath
import math
import random

from ._fft import fft, fft2, ifft, ifft2  # noqa: F401  （随包一并导出）

__all__ = [
    "WaterFft",
    "InvalidGridSize",
    "InvalidTime",
    "InvalidSeed",
    "dispersion_relation",
    "phillips_spectrum",
    "wave_numbers",
    "fft",
    "ifft",
    "fft2",
    "ifft2",
]


class InvalidGridSize(ValueError):
    """格边长非法：非正整数或不是 2 的幂。"""


class InvalidTime(ValueError):
    """时间非法：非有限实数或为负数。"""


class InvalidSeed(ValueError):
    """随机种子非法：非非负整数。"""


def dispersion_relation(kx, ky, g=9.81, depth=None):
    """色散关系 ω(k)。

    深水：``ω = sqrt(g·|k|)``；有限水深：``ω = sqrt(g·|k|·tanh(|k|·h))``。
    零波矢返回 0.0。
    """
    k = math.hypot(kx, ky)
    if k == 0.0:
        return 0.0
    if depth is None:
        return math.sqrt(g * k)
    return math.sqrt(g * k * math.tanh(k * depth))


def wave_numbers(n, L):
    """把 n 个 FFT 模式索引映射为有符号物理波数（2π/L 尺度）。"""
    scale = 2.0 * math.pi / L
    half = n >> 1
    return [scale * (j if j < half else j - n) for j in range(n)]


def phillips_spectrum(kx, ky, wind_speed, wind_direction,
                      amplitude=0.01, g=9.81):
    """Phillips 海浪谱 P_h(k)。

    ``P_h(k) = A · exp(-1/(kL)²) / k⁴ · |k̂·w̃|²``，其中 ``L = V²/g``；
    逆风方向（点积为负）的贡献乘以抑制因子 0.07；k=0 处为 0。
    """
    k = math.hypot(kx, ky)
    if k == 0.0:
        return 0.0
    wx, wy = wind_direction
    wnorm = math.hypot(wx, wy)
    if wnorm == 0.0:
        return 0.0
    kdotw = (kx * wx + ky * wy) / (k * wnorm)
    if kdotw < 0.0:
        directional = 0.07 * kdotw * kdotw
    else:
        directional = kdotw * kdotw
    largest_wave = wind_speed * wind_speed / g
    kl = k * largest_wave
    return (amplitude * math.exp(-1.0 / (kl * kl))
            / (k ** 4) * directional)


def _validate_grid(n):
    if isinstance(n, bool) or not isinstance(n, int):
        raise InvalidGridSize("格边长必须为整数，得到 %r" % (n,))
    if n <= 0:
        raise InvalidGridSize("格边长必须为正整数，得到 %r" % (n,))
    if n & (n - 1):
        raise InvalidGridSize("格边长必须为 2 的幂，得到 %r" % (n,))


def _validate_seed(seed):
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise InvalidSeed("随机种子必须为非负整数，得到 %r" % (seed,))


def _validate_time(t):
    if isinstance(t, bool) or not isinstance(t, (int, float)):
        raise InvalidTime("时间必须为实数，得到 %r" % (t,))
    t = float(t)
    if math.isnan(t) or math.isinf(t) or t < 0.0:
        raise InvalidTime("时间必须为非负有限实数，得到 %r" % (t,))
    return t


class WaterFft:
    """n×n 水面高度场的 FFT 模拟器（n 必须为 2 的幂）。

    构造时即依据 ``seed`` 生成高斯随机初始频谱并缓存色散频率；
    后续 :meth:`spectrum` / :meth:`height` 只做相位演化与逆变换，
    相同参数的重复调用结果完全一致，且不会修改内部初始状态。
    """

    def __init__(self, n, seed, L=None, wind_speed=10.0,
                 wind_direction=(1.0, 0.0), amplitude=0.01,
                 g=9.81, depth=None):
        _validate_grid(n)
        _validate_seed(seed)
        if L is None:
            L = float(n)
        if L <= 0.0:
            raise InvalidGridSize("域长 L 必须为正数，得到 %r" % (L,))

        self.n = n
        self.seed = seed
        self.L = float(L)
        self.wind_speed = float(wind_speed)
        self.wind_direction = tuple(wind_direction)
        self.amplitude = float(amplitude)
        self.g = float(g)
        self.depth = None if depth is None else float(depth)

        ks = wave_numbers(n, self.L)
        half = n >> 1

        # 每个格点的色散频率 ω(k)
        omega = [[0.0] * n for _ in range(n)]
        # 初始频谱 h0(k)
        h0 = [[0j] * n for _ in range(n)]
        rng = random.Random(seed)
        sqrt_half = 1.0 / math.sqrt(2.0)

        for i in range(n):
            ky = ks[i]
            row_omega = omega[i]
            row_h0 = h0[i]
            for j in range(n):
                kx = ks[j]
                w = dispersion_relation(kx, ky, g, self.depth)
                row_omega[j] = w
                p = phillips_spectrum(
                    kx, ky, wind_speed, self.wind_direction, amplitude, g)
                if p > 0.0:
                    xi1 = rng.gauss(0.0, 1.0)
                    xi2 = rng.gauss(0.0, 1.0)
                    row_h0[j] = complex(xi1, xi2) * sqrt_half * math.sqrt(p)

        # 零频（决定高度场直流分量/均值）与 Nyquist 模式置零，
        # 同时保证逆 FFT 严格为实值且高度场均值为 0。
        h0[0][0] = 0j
        if n > 1:
            h0[half][0] = 0j
            h0[0][half] = 0j
            h0[half][half] = 0j

        self._ks = ks
        self._omega = omega
        self._h0 = h0

    # ------------------------------------------------------------------ #
    # 物理量查询
    # ------------------------------------------------------------------ #
    def dispersion(self, kx, ky):
        """当前模拟器参数下的色散关系 ω(kx, ky)，返回 float。"""
        return dispersion_relation(kx, ky, self.g, self.depth)

    def initial_spectrum(self):
        """初始频谱 h₀(k) 的深拷贝（n×n complex 列表）。"""
        return [row[:] for row in self._h0]

    # ------------------------------------------------------------------ #
    # 频谱演化
    # ------------------------------------------------------------------ #
    def spectrum(self, t):
        """演化到时刻 ``t`` 的复频谱 h(k,t)（n×n complex 列表）。

        采用 ``h(k,t) = h₀(k)e^{iωt} + conj(h₀(-k))e^{-iωt}``。
        ``t=0`` 时直接返回初始频谱的拷贝，演化不引入任何数值扰动。
        """
        t = _validate_time(t)
        n = self.n
        h0 = self._h0
        omega = self._omega

        if t == 0.0:
            return [row[:] for row in h0]

        evolved = [[0j] * n for _ in range(n)]
        half = n >> 1
        for i in range(n):
            ni = 0 if i == 0 else n - i  # -k 所在行（模 n）
            row = evolved[i]
            row_omega = omega[i]
            row_h0 = h0[i]
            for j in range(n):
                nj = 0 if j == 0 else n - j  # -k 所在列（模 n）
                w = row_omega[j]
                if w == 0.0:
                    row[j] = row_h0[j]
                    continue
                phase = w * t
                # 两个旋转因子互为共轭，复用一次三角函数计算
                c = math.cos(phase)
                s = math.sin(phase)
                ep = complex(c, s)
                em = complex(c, -s)
                row[j] = row_h0[j] * ep + h0[ni][nj].conjugate() * em
        return evolved

    # ------------------------------------------------------------------ #
    # 逆变换与高度场
    # ------------------------------------------------------------------ #
    def height(self, t):
        """时刻 ``t`` 的实高度场 h(x,t)（n×n float 列表，逆 FFT 取实部）。"""
        spec = self.spectrum(t)
        spatial = ifft2(spec)
        n = self.n
        return [[spatial[i][j].real for j in range(n)] for i in range(n)]

    def mean_height(self, t):
        """高度场空间均值（理论上严格为 0）。"""
        field = self.height(t)
        n = self.n
        total = 0.0
        for row in field:
            total += sum(row)
        return total / (n * n)
