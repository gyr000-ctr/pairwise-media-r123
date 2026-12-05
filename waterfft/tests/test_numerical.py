"""任务书硬指标的数值测试（与 test_core.py 的冒烟测试互补）。

覆盖：
- 高斯初始频谱统计吻合 Phillips 解析能量谱
- 色散关系相位演化：t=0 不变、能量谱严格守恒、与解析式逐项一致
- IFFT 高度场与 O(N^2) 直接求和一致
- 高度场零均值、实数性、Hermitian 对称、确定性
- 1 万格级性能上限与三类可区分错误
仅使用标准库。
"""

import math
import time

import pytest

import waterfft
from waterfft import WaterFft, GridSizeError, SeedError, TimeError


def _kfold(j, n):
    half = n >> 1
    return j if j < half else j - n


# --------------------------------------------------------------------------- #
# 初始频谱：高斯随机数 + Phillips 解析谱
# --------------------------------------------------------------------------- #
def test_initial_spectrum_matches_phillips_statistically():
    """E[|h0(k)|^2] = P_h(k)：蒙特卡洛平均与解析能量谱统计吻合。"""
    n = 16
    m_seeds = 200
    acc = [[0.0] * n for _ in range(n)]
    for s in range(m_seeds):
        e = WaterFft(n, 9000 + s).energy(0.0)
        for r in range(n):
            for c in range(n):
                acc[r][c] += e[r][c]
    ref = WaterFft(n, 0)
    half = n >> 1
    worst = 0.0
    for r in range(n):
        for c in range(n):
            # 自共轭退化模式（DC + 3 个 Nyquist 点）按约定置零
            if r in (0, half) and c in (0, half):
                assert acc[r][c] == 0.0
                continue
            p = ref.phillips(c, r)
            if p > 1e-12:
                worst = max(worst, abs(acc[r][c] / m_seeds - p) / p)
    # 蒙特卡洛标准差量级 1/sqrt(M) ≈ 0.07，阈值留出 ~4 倍余量
    assert worst < 0.3


def test_gaussian_coeffs_variance():
    """h0 = sqrt(P/2)*(g1+i g2)：实部与虚部方差各为 P/2。"""
    n = 16
    m_seeds = 300
    # 选一个 Phillips 能量显著的模式
    ref = WaterFft(n, 0)
    target = None
    for r in range(1, n // 2):
        for c in range(1, n // 2):
            if ref.phillips(c, r) > 1e-6:
                target = (r, c)
                break
        if target:
            break
    assert target is not None
    r, c = target
    re_acc = im_acc = 0.0
    p = ref.phillips(c, r)
    for s in range(m_seeds):
        z = WaterFft(n, 30000 + s).spectrum(0.0)[r][c]
        re_acc += z.real * z.real
        im_acc += z.imag * z.imag
    assert abs(re_acc / m_seeds - 0.5 * p) / (0.5 * p) < 0.3
    assert abs(im_acc / m_seeds - 0.5 * p) / (0.5 * p) < 0.3


# --------------------------------------------------------------------------- #
# 色散关系
# --------------------------------------------------------------------------- #
def test_dispersion_formula():
    w = WaterFft(32, 1)
    g, L, n = w.g, w.L, w.n
    dk = 2.0 * math.pi / L
    assert w.dispersion(0, 0) == 0.0
    assert isinstance(w.dispersion(0, 1), float)
    for ix, iy in ((1, 0), (0, 1), (3, 5), (n - 1, n - 2)):
        kx = dk * _kfold(ix, n)
        ky = dk * _kfold(iy, n)
        expect = math.sqrt(g * math.sqrt(kx * kx + ky * ky))
        assert abs(w.dispersion(ix, iy) - expect) <= 1e-12
    # 周期性取模
    assert w.dispersion(1, 2) == w.dispersion(1 + n, 2 - n)


def test_omega_is_even():
    """omega(-k) = omega(k)：色散关系只依赖波数大小。"""
    w = WaterFft(16, 1)
    n = w.n
    for ix in range(n):
        for iy in range(n):
            assert w.dispersion(ix, iy) == w.dispersion((-ix) % n, (-iy) % n)


# --------------------------------------------------------------------------- #
# 相位演化
# --------------------------------------------------------------------------- #
def test_zero_time_does_not_change_spectrum():
    w = WaterFft(32, 42)
    s = w.spectrum(0.0)
    n = w.n
    worst = 0.0
    for r in range(n):
        for c in range(n):
            worst = max(worst, abs(s[r][c] - w._h0[r * n + c]))
    assert worst <= 1e-12


def test_energy_spectrum_conserved_under_evolution():
    n = 32
    w = WaterFft(n, 42)
    e0 = w.energy(0.0)
    scale = max(max(row) for row in e0)
    for t in (0.25, 1.0, 2.5, 7.0):
        et = w.energy(t)
        worst = max(abs(et[r][c] - e0[r][c])
                    for r in range(n) for c in range(n)) / scale
        assert worst <= 1e-9


def test_evolution_matches_dispersion_analytic():
    """独立按 h(k,t)=h0(k) exp(+/- i omega t) 复算，与实现逐项比对。"""
    n = 16
    w = WaterFft(n, 7)
    t = 2.3
    st = w.spectrum(t)
    worst = 0.0
    for idx, c0 in enumerate(w._h0):
        if c0 == 0j:
            assert st[idx // n][idx % n] == 0j
            continue
        ang = w._sign[idx] * w._omega[idx] * t
        ca, sa = math.cos(ang), math.sin(ang)
        expect = complex(c0.real * ca - c0.imag * sa,
                         c0.real * sa + c0.imag * ca)
        worst = max(worst, abs(st[idx // n][idx % n] - expect))
    assert worst <= 1e-9


def test_hermitian_symmetry_preserved():
    n = 16
    w = WaterFft(n, 11)
    for t in (0.0, 0.7, 3.3):
        s = w.spectrum(t)
        worst = 0.0
        for iy in range(n):
            for ix in range(n):
                m = s[(-iy) % n][(-ix) % n]
                z = s[iy][ix]
                worst = max(worst, abs(z.real - m.real), abs(z.imag + m.imag))
        assert worst <= 1e-12


# --------------------------------------------------------------------------- #
# IFFT 高度场
# --------------------------------------------------------------------------- #
def test_height_matches_direct_summation():
    """IFFT 高度场与 O(N^2) 离散傅里叶直接求和一致。"""
    n = 16
    w = WaterFft(n, 7)
    t = 1.25
    h = w.height(t)
    s = w.spectrum(t)
    L, dk = w.L, 2.0 * math.pi / w.L
    worst = 0.0
    for ry in range(0, n, 5):
        for rx in range(0, n, 5):
            x, y = L * rx / n, L * ry / n
            acc_re = 0.0
            for iy in range(n):
                ky = dk * _kfold(iy, n)
                for ix in range(n):
                    kx = dk * _kfold(ix, n)
                    z = s[iy][ix]
                    phase = kx * x + ky * y
                    acc_re += z.real * math.cos(phase) - z.imag * math.sin(phase)
            worst = max(worst, abs(acc_re / (n * n) - h[ry][rx]))
    assert worst <= 1e-6


def test_height_is_real_floats():
    w = WaterFft(16, 5)
    h = w.height(1.0)
    assert isinstance(h, list) and isinstance(h[0], list)
    assert all(isinstance(v, float) for row in h for v in row)
    flat = w._height_flat(1.0)
    assert max(abs(z.imag) for z in flat) <= 1e-10


def test_height_mean_is_zero():
    for t in (0.0, 0.5, 2.0):
        w = WaterFft(32, 99)
        assert abs(w.mean_height(t)) <= 1e-9
        h = w.height(t)
        manual = sum(sum(row) for row in h) / (32 * 32)
        assert abs(manual) <= 1e-9


def test_determinism_and_no_mutation():
    a = WaterFft(16, 5)
    h1 = a.height(1.0)
    h2 = a.height(1.0)
    assert h1 == h2  # 重复调用确定性
    assert WaterFft(16, 5).height(1.0) == WaterFft(16, 5).height(1.0)
    # 返回的是新对象，外部修改不污染内部状态
    h1[0][0] = 1e9
    assert a.height(1.0)[0][0] != 1e9
    s1 = a.spectrum(1.0)
    s1[0][0] = 1e9j
    assert a.spectrum(1.0)[0][0] != 1e9j


# --------------------------------------------------------------------------- #
# 性能：1 万格级（n=128，16384 格，比 1 万更严格）
# --------------------------------------------------------------------------- #
def test_performance_under_800ms():
    w = WaterFft(128, 1)
    w.height(0.0)  # 预热计划缓存
    t0 = time.perf_counter()
    w.height(4.321)  # 冷时间点：频谱演化 + 二维 IFFT
    dt = time.perf_counter() - t0
    assert dt <= 0.8


# --------------------------------------------------------------------------- #
# 错误可区分
# --------------------------------------------------------------------------- #
def test_invalid_grid_size_errors():
    for bad in (0, -8, 15, 100, 1023):
        with pytest.raises(GridSizeError):
            WaterFft(bad, 1)
    with pytest.raises(GridSizeError):
        WaterFft(16.0, 1)  # 类型错误也归入格边长错误
    # 合法边长不报错
    for ok in (1, 2, 8, 64):
        WaterFft(ok, 1)


def test_invalid_seed_errors():
    with pytest.raises(SeedError):
        WaterFft(16, -1)
    with pytest.raises(SeedError):
        WaterFft(16, -100)
    with pytest.raises(SeedError):
        WaterFft(16, 1.5)


def test_invalid_time_errors():
    w = WaterFft(16, 1)
    for bad in (float("nan"), float("inf"), float("-inf"),
                "1.0", 1 + 2j, 10 ** 400):
        with pytest.raises(TimeError):
            w.spectrum(bad)
        with pytest.raises(TimeError):
            w.height(bad)


def test_error_types_are_distinct_and_value_errors():
    assert issubclass(GridSizeError, ValueError)
    assert issubclass(SeedError, ValueError)
    assert issubclass(TimeError, ValueError)
    # 格边长错误不能被时间错误捕获
    with pytest.raises(GridSizeError):
        try:
            WaterFft(15, 1)
        except TimeError:
            raise AssertionError("GridSizeError 被 TimeError 抢先捕获")
    # 时间错误不能被格边长错误捕获
    with pytest.raises(TimeError):
        try:
            WaterFft(16, 1).spectrum(float("nan"))
        except GridSizeError:
            raise AssertionError("TimeError 被 GridSizeError 抢先捕获")
