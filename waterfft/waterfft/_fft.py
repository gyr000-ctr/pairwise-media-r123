"""纯标准库实现的 radix-2 Cooley-Tukey FFT（仅支持 2 的幂长度）。

约定：
- ``fft(a)``   为正向变换，旋转因子 exp(-2πi kn/N)；
- ``ifft(a)``  为逆变换，旋转因子 exp(+2πi kn/N)，结果除以 N；
- 二维变换按"先行后列"的行主序（row-major）一维 FFT 组合得到。

位反转置换表与旋转因子表按长度缓存，同尺寸的重复变换可直接复用。
"""

import cmath
import math

# length -> (bit-reversal permutation, forward twiddle table)
_CACHE = {}


def _tables(n):
    cached = _CACHE.get(n)
    if cached is not None:
        return cached

    # 位反转置换
    bits = n.bit_length() - 1
    perm = [0] * n
    for i in range(n):
        j = i
        r = 0
        for _ in range(bits):
            r = (r << 1) | (j & 1)
            j >>= 1
        perm[i] = r

    # 正向旋转因子表 w[k] = exp(-2πi k/n)，k = 0 .. n-1
    tw = [
        complex(math.cos(-2.0 * math.pi * k / n),
                math.sin(-2.0 * math.pi * k / n))
        for k in range(n)
    ]
    _CACHE[n] = (perm, tw)
    return perm, tw


def fft(a, invert=False):
    """一维离散傅里叶变换，返回新的 complex 列表。

    输入长度必须为 2 的幂。``invert=True`` 时执行带 1/N 归一化的逆变换。
    """
    n = len(a)
    if n == 0:
        return []
    if n & (n - 1):
        raise ValueError("FFT 长度必须为 2 的幂，得到 %r" % (n,))
    if n == 1:
        return [complex(a[0])]

    perm, tw = _tables(n)
    out = [complex(a[perm[i]]) for i in range(n)]

    length = 2
    while length <= n:
        half = length >> 1
        step = n // length  # 旋转因子表中的采样步长
        if invert:
            for i in range(0, n, length):
                j = i
                end = i + half
                k = 0
                while j < end:
                    # 逆变换取正向旋转因子的共轭
                    w = tw[k]
                    t = complex(w.real, -w.imag) * out[j + half]
                    u = out[j]
                    out[j] = u + t
                    out[j + half] = u - t
                    j += 1
                    k += step
        else:
            for i in range(0, n, length):
                j = i
                end = i + half
                k = 0
                while j < end:
                    t = tw[k] * out[j + half]
                    u = out[j]
                    out[j] = u + t
                    out[j + half] = u - t
                    j += 1
                    k += step
        length <<= 1

    if invert:
        inv_n = 1.0 / n
        for i in range(n):
            out[i] *= inv_n
    return out


def ifft(a):
    """一维逆离散傅里叶变换（带 1/N 归一化）。"""
    return fft(a, invert=True)


def fft2(a, invert=False):
    """二维 DFT。``a`` 为 n×n 行主序嵌套列表，返回同样形状的 complex 列表。"""
    n = len(a)
    if n == 0:
        return []
    if any(len(row) != n for row in a):
        raise ValueError("fft2 仅支持 n×n 方阵")

    # 行变换
    out = [fft(row, invert) for row in a]
    # 列变换
    for c in range(n):
        col = [out[r][c] for r in range(n)]
        col = fft(col, invert)
        for r in range(n):
            out[r][c] = col[r]
    return out


def ifft2(a):
    """二维逆离散傅里叶变换（带 1/N² 归一化）。"""
    return fft2(a, invert=True)


def dft_direct(a, invert=False):
    """O(N²) 直接求和参考实现，仅用于测试交叉验证。"""
    n = len(a)
    sign = 1.0 if invert else -1.0
    out = []
    for k in range(n):
        s = 0j
        for j in range(n):
            s += a[j] * cmath.exp(sign * 2j * math.pi * k * j / n)
        if invert:
            s /= n
        out.append(s)
    return out
