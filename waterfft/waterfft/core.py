"""水面 FFT：高斯随机频谱 + 色散关系相位演化 + 逆变换高度场。

仅使用 Python 标准库（math / random）。

数学约定
--------
- N x N 离散网格，物理尺寸 L x L，波矢分量::

      k_j = (2 pi / L) * j,          j <  N / 2
      k_j = (2 pi / L) * (j - N),    j >= N / 2

- 深水色散关系  omega(k) = sqrt(g * |k|)。
- Phillips 能量谱（解析式）::

      P_h(k) = A * exp(-1 / (|k|^2 L_w^2)) / |k|^4
               * (k_hat . w_hat)^2 * damping,        L_w = W^2 / g

- 初始频谱由高斯随机数生成（Hermitian 共轭对称，保证高度场为实数）::

      h0(k) = sqrt(P_h(k) / 2) * (g1 + i g2),   g1, g2 ~ N(0, 1)

  自共轭退化模式（k ≡ -k mod N：直流与三个 Nyquist 模式）初始置零：
  离散网格上它们的 k 与 -k 不可区分，置零后能量平凡守恒、Hermitian 严格
  成立，且直流为零保证高度场均值为零。

- 相位演化保持每个波数的能量 |h|^2 严格不变，同时保持 Hermitian 对称::

      h(k, t) = h0(k) * exp(+i * s(k) * omega(k) * t)

  共轭配对中线性索引较小的模式 s = +1，其共轭镜像 s = -1
  （omega(-k) = omega(k)，于是 h(-k, t) = conj(h(k, t))）。

- IFFT 采用 1/N^2 归一化约定。
"""

import math
import random

__all__ = [
    "WaterFft",
    "GridSizeError",
    "SeedError",
    "TimeError",
]


class GridSizeError(ValueError):
    """非法格边长：不是正的 2 的幂。"""


class SeedError(ValueError):
    """非法随机种子。"""


class TimeError(ValueError):
    """非法演化时间（NaN / Inf）。"""


# --------------------------------------------------------------------------- #
# radix-2 FFT 计划（位反转置换与各级旋转因子按 n 缓存，重复构造 WaterFft 复用）
# --------------------------------------------------------------------------- #
_PLAN_CACHE = {}


class _FftPlan:
    __slots__ = ("n", "logn", "perm", "fw_twiddles", "iv_twiddles")

    def __init__(self, n):
        logn = n.bit_length() - 1
        if n == 1:
            self.n = 1
            self.logn = 0
            self.perm = [0]
            self.fw_twiddles = []
            self.iv_twiddles = []
            return

        perm = [0] * n
        for i in range(n):
            perm[i] = (perm[i >> 1] >> 1) | ((i & 1) << (logn - 1))

        fw_twiddles = []
        iv_twiddles = []
        size = 2
        while size <= n:
            half = size >> 1
            fw = [0j] * half
            iv = [0j] * half
            for j in range(half):
                ang = 2.0 * math.pi * j / size
                fw[j] = complex(math.cos(ang), -math.sin(ang))
                iv[j] = complex(math.cos(ang), math.sin(ang))
            fw_twiddles.append(fw)
            iv_twiddles.append(iv)
            size <<= 1

        self.n = n
        self.logn = logn
        self.perm = perm
        self.fw_twiddles = fw_twiddles
        self.iv_twiddles = iv_twiddles


def _get_plan(n):
    plan = _PLAN_CACHE.get(n)
    if plan is None:
        plan = _FftPlan(n)
        _PLAN_CACHE[n] = plan
    return plan


def _fft1d(a, plan, inverse, base, stride):
    """对 a[base + j*stride] (j=0..n-1) 原地做一维 radix-2 DIT FFT。"""
    n = plan.n
    perm = plan.perm
    for j in range(n):
        k = perm[j]
        if j < k:
            jj = base + j * stride
            kk = base + k * stride
            a[jj], a[kk] = a[kk], a[jj]

    stages = plan.iv_twiddles if inverse else plan.fw_twiddles
    size = 2
    for tw in stages:
        half = size >> 1
        half_stride = half * stride
        for start in range(0, n, size):
            off = base + start * stride
            for j in range(half):
                u = off + j * stride
                v = u + half_stride
                t = tw[j] * a[v]
                av = a[u]
                a[v] = av - t
                a[u] = av + t
        size <<= 1


def _ifft2(flat, plan):
    """扁平长度 n*n 复数数组的二维逆 FFT（1/n^2 归一化），原地。"""
    n = plan.n
    row_stride = 1
    for r in range(n):
        _fft1d(flat, plan, True, r * n, row_stride)
    for c in range(n):
        _fft1d(flat, plan, True, c, n)
    scale = 1.0 / (n * n)
    for i in range(n * n):
        flat[i] = flat[i] * scale


# --------------------------------------------------------------------------- #
# WaterFft
# --------------------------------------------------------------------------- #
class WaterFft:
    """水面频谱演化与 FFT 高度场。

    Parameters
    ----------
    n : int
        网格边长，必须为正的 2 的幂（总格数 n*n）。
    seed : int
        高斯随机数种子，必须为非负整数。
    L : float
        网格物理边长（米）。
    g : float
        重力加速度。
    wind_speed : float
        风速 W（米/秒），决定 Phillips 谱的大波长截止 L_w = W^2 / g。
    wind_dir : tuple[float, float]
        风向（无需归一化，构造时自动归一化）。
    amplitude : float
        Phillips 谱幅度 A。
    damping : float
        额外阻尼乘子（默认 1.0）。
    """

    def __init__(self, n, seed, L=100.0, g=9.81,
                 wind_speed=31.0, wind_dir=(1.0, 0.0),
                 amplitude=1e-5, damping=1.0):
        # --- 参数校验：三类错误可区分，且均为 ValueError 子类 ---------------
        if isinstance(n, bool) or not isinstance(n, int):
            raise GridSizeError("格边长 n 必须为 int，收到 %r" % (n,))
        if n <= 0 or (n & (n - 1)) != 0:
            raise GridSizeError("格边长 n 必须为正的 2 的幂，收到 %r" % (n,))
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise SeedError("随机种子必须为 int，收到 %r" % (seed,))
        if seed < 0:
            raise SeedError("随机种子必须为非负整数，收到 %r" % (seed,))

        self.n = n
        self.seed = seed
        self.L = float(L)
        self.g = float(g)
        self.wind_speed = float(wind_speed)
        self.damping = float(damping)
        wx, wy = wind_dir
        wnorm = math.hypot(wx, wy)
        if wnorm == 0.0:
            raise ValueError("风向不能为零向量")
        self._wind = (wx / wnorm, wy / wnorm)
        self.amplitude = float(amplitude)
        self._wind_length = self.wind_speed * self.wind_speed / self.g

        half = n >> 1
        self._half = half
        self._dk = 2.0 * math.pi / self.L

        plan = _get_plan(n)
        self._plan = plan

        # --- 波矢 / 色散 / 演化符号（扁平索引） ----------------------------
        total = n * n
        omega = [0.0] * total
        sign = [0] * total
        self_conj = bytearray(total)

        def folded(j):
            if half == 0:
                return 0
            return j if j < half else j - n

        for iy in range(n):
            ky_v = folded(iy)
            base = iy * n
            for ix in range(n):
                kx_v = folded(ix)
                idx = base + ix
                kx = self._dk * kx_v
                ky = self._dk * ky_v
                k2 = kx * kx + ky * ky
                if k2 > 0.0:
                    omega[idx] = math.sqrt(self.g * math.sqrt(k2))
                # 共轭镜像网格索引（-k mod N）；idx == mirror 即自共轭退化
                # 模式，共 4 个：(0,0)、(half,0)、(0,half)、(half,half)
                mirror = ((n - iy) % n) * n + ((n - ix) % n)
                if idx == mirror:
                    self_conj[idx] = 1
                elif idx < mirror:
                    sign[idx] = 1   # 共轭配对的所有者
                else:
                    sign[idx] = -1  # 镜像

        self._omega = omega
        self._sign = sign
        self._self_conj = self_conj

        # --- 高斯随机数生成初始频谱（行主序，每个共轭对只绘制一次） ---------
        rng = random.Random(seed)
        h0 = [0j] * total
        for idx in range(total):
            if self_conj[idx]:
                continue  # 自共轭退化模式（含直流）置零，保证零均值与实高度场
            if sign[idx] != 1:
                continue  # 镜像点由其所有者写入
            iy, ix = divmod(idx, n)
            p = self.phillips(ix, iy)
            root = math.sqrt(0.5 * p)
            g1 = rng.gauss(0.0, 1.0)
            g2 = rng.gauss(0.0, 1.0)
            c = complex(root * g1, root * g2)
            h0[idx] = c
            mirror = ((n - iy) % n) * n + ((n - ix) % n)
            h0[mirror] = c.conjugate()
        self._h0 = h0

        self._spec_cache = {}
        self._height_cache = {}

    # ------------------------------------------------------------------ #
    # 解析公式
    # ------------------------------------------------------------------ #
    def _folded_k(self, i):
        j = int(i) % self.n
        if self.n == 1:
            return 0.0
        return self._dk * (j if j < self._half else j - self.n)

    def dispersion(self, ix, iy):
        """色散关系 omega(k)，k 由网格索引 (ix, iy) 指定（自动取模）。"""
        kx = self._folded_k(ix)
        ky = self._folded_k(iy)
        k2 = kx * kx + ky * ky
        if k2 == 0.0:
            return 0.0
        return float(math.sqrt(self.g * math.sqrt(k2)))

    def phillips(self, ix, iy):
        """Phillips 解析能量谱 P_h(k)，k 由网格索引 (ix, iy) 指定。"""
        kx = self._folded_k(ix)
        ky = self._folded_k(iy)
        k2 = kx * kx + ky * ky
        if k2 == 0.0:
            return 0.0
        k = math.sqrt(k2)
        kdot = (kx * self._wind[0] + ky * self._wind[1]) / k
        l2 = self._wind_length * self._wind_length
        p = (self.amplitude
             * math.exp(-1.0 / (k2 * l2))
             / (k2 * k2)
             * (kdot * kdot)
             * self.damping)
        return float(p)

    # ------------------------------------------------------------------ #
    # 校验
    # ------------------------------------------------------------------ #
    @staticmethod
    def _validate_time(t):
        if isinstance(t, bool) or not isinstance(t, (int, float)):
            raise TimeError("时间必须为实数，收到 %r" % (t,))
        try:
            ft = float(t)
        except OverflowError:
            raise TimeError("时间必须为有限实数，收到 %r" % (t,))
        if math.isnan(ft) or math.isinf(ft):
            raise TimeError("时间必须为有限实数，收到 %r" % (t,))
        return ft

    # ------------------------------------------------------------------ #
    # 频谱演化
    # ------------------------------------------------------------------ #
    def _spectrum_flat(self, t):
        ft = self._validate_time(t)
        cached = self._spec_cache.get(ft)
        if cached is not None:
            return cached

        n = self.n
        h0 = self._h0
        if ft == 0.0:
            out = h0.copy()  # t=0：频谱逐元素不变
        else:
            omega = self._omega
            sign = self._sign
            out = [0j] * (n * n)
            for idx, c in enumerate(h0):
                if c == 0j:
                    continue  # 自共轭退化模式恒为零
                ang = sign[idx] * omega[idx] * ft
                ca = math.cos(ang)
                sa = math.sin(ang)
                out[idx] = complex(c.real * ca - c.imag * sa,
                                   c.real * sa + c.imag * ca)
        self._spec_cache[ft] = out
        return out

    def spectrum(self, t):
        """返回 t 时刻的复频谱（n x n 嵌套 list，Hermitian 对称）。"""
        flat = self._spectrum_flat(t)
        n = self.n
        return [flat[r * n:(r + 1) * n][:] for r in range(n)]

    def energy(self, t):
        """能量谱 |h(k, t)|^2（n x n 嵌套 list）。"""
        flat = self._spectrum_flat(t)
        n = self.n
        out = []
        for r in range(n):
            row = []
            base = r * n
            for ix in range(n):
                c = flat[base + ix]
                row.append(c.real * c.real + c.imag * c.imag)
            out.append(row)
        return out

    # ------------------------------------------------------------------ #
    # 逆变换高度场
    # ------------------------------------------------------------------ #
    def _height_flat(self, t):
        ft = self._validate_time(t)
        cached = self._height_cache.get(ft)
        if cached is not None:
            return cached
        spec = self._spectrum_flat(ft)
        field = spec.copy()
        _ifft2(field, self._plan)
        self._height_cache[ft] = field
        return field

    def height(self, t):
        """逆 FFT 得到的实高度场（n x n 嵌套 list，元素为 float）。"""
        flat = self._height_flat(t)
        n = self.n
        return [
            [float(flat[r * n + ix].real) for ix in range(n)]
            for r in range(n)
        ]

    def mean_height(self, t):
        """高度场算术均值（直流分量为零，数值上接近机器精度）。"""
        flat = self._height_flat(t)
        total = 0.0
        for c in flat:
            total += c.real
        return total / (self.n * self.n)
