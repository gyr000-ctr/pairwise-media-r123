"""题面数值约束的完整验证（骨架 test_core.py 之外的深度测试）。"""

import cmath
import math
import time

import pytest

import waterfft
from waterfft import (
    WaterFft,
    InvalidGridSize,
    InvalidTime,
    InvalidSeed,
    dispersion_relation,
    phillips_spectrum,
    wave_numbers,
    fft,
    ifft,
    fft2,
    ifft2,
    dft_direct,
)


# --------------------------------------------------------------------- #
# 一、FFT 本身的正确性
# --------------------------------------------------------------------- #
def test_fft_matches_dft_direct():
    """迭代 FFT 与 O(N²) 直接求和（不同算法路径）一致。"""
    import random
    rng = random.Random(42)
    for n in (1, 2, 4, 8, 16, 32):
        a = [complex(rng.gauss(0, 1), rng.gauss(0, 1)) for _ in range(n)]
        got = fft(a)
        ref = dft_direct(a)
        assert len(got) == n
        for x, y in zip(got, ref):
            assert abs(x - y) <= 1e-10 * max(1.0, abs(y))


def test_ifft_roundtrip():
    import random
    rng = random.Random(7)
    for n in (2, 8, 64):
        a = [complex(rng.gauss(0, 1), rng.gauss(0, 1)) for _ in range(n)]
        back = ifft(fft(a))
        for x, y in zip(back, a):
            assert abs(x - y) <= 1e-12


def test_fft_rejects_non_power_of_two():
    with pytest.raises(ValueError):
        fft([1.0, 0.0, 0.0])


def test_fft2_matches_2d_direct_sum():
    """二维逆 FFT 与四维循环直接求和一致（高度场交叉验证的基础）。"""
    import random
    rng = random.Random(99)
    n = 8
    h = [[complex(rng.gauss(0, 1), rng.gauss(0, 1)) for _ in range(n)]
         for _ in range(n)]
    got = ifft2(h)
    ref = [[0j] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            s = 0j
            for a in range(n):
                for b in range(n):
                    s += h[a][b] * cmath.exp(
                        2j * math.pi * (a * i + b * j) / n)
            ref[i][j] = s / (n * n)
    for i in range(n):
        for j in range(n):
            assert abs(got[i][j] - ref[i][j]) <= 1e-12


# --------------------------------------------------------------------- #
# 二、初始频谱：高斯随机数 + 色散关系
# --------------------------------------------------------------------- #
def test_dispersion_deep_water_formula():
    """深水色散 ω = sqrt(g|k|)，零频为 0 且返回 float。"""
    w = WaterFft(16, 1)
    assert w.dispersion(0, 0) == 0.0
    assert isinstance(w.dispersion(0, 0), float)
    assert isinstance(w.dispersion(1, 1), float)
    got = w.dispersion(3.0, 4.0)
    assert got == pytest.approx(math.sqrt(9.81 * 5.0), rel=1e-15)


def test_dispersion_finite_depth():
    """有限水深 ω = sqrt(g k tanh(kh))，且不超过同波数深水值。"""
    w = WaterFft(16, 1, depth=2.0)
    got = w.dispersion(3.0, 4.0)
    ref = math.sqrt(9.81 * 5.0 * math.tanh(5.0 * 2.0))
    assert got == pytest.approx(ref, rel=1e-15)
    assert got < dispersion_relation(3.0, 4.0)


def test_initial_spectrum_is_gaussian_with_phillips_variance():
    """h0(k) = (ξ1+iξ2)/√2·√P_h：归一化后实/虚部方差 1/2，|h0|²/P 期望为 1。"""
    n = 8
    L = 16.0
    ks = wave_numbers(n, L)
    # 选一个 Phillips 谱严格为正的模式 (1, 0)
    kx, ky = ks[1], ks[0]
    p = phillips_spectrum(kx, ky, 10.0, (1.0, 0.0))
    assert p > 0.0

    re, im, mag2 = [], [], []
    trials = 400
    for seed in range(trials):
        w = WaterFft(n, seed, L=L)
        h0 = w.initial_spectrum()
        z = h0[0][1] / math.sqrt(p)
        re.append(z.real)
        im.append(z.imag)
        mag2.append(abs(z) ** 2)

    mean_re = sum(re) / trials
    mean_im = sum(im) / trials
    var_re = sum(v * v for v in re) / trials - mean_re ** 2
    var_im = sum(v * v for v in im) / trials - mean_im ** 2
    e_mag2 = sum(mag2) / trials

    assert abs(mean_re) < 0.12
    assert abs(mean_im) < 0.12
    assert abs(var_re - 0.5) < 0.12
    assert abs(var_im - 0.5) < 0.12
    assert abs(e_mag2 - 1.0) < 0.25


def test_seed_determinism_and_independence():
    a = WaterFft(16, 1).initial_spectrum()
    b = WaterFft(16, 1).initial_spectrum()
    c = WaterFft(16, 2).initial_spectrum()
    assert a == b
    assert any(a[i][j] != c[i][j]
               for i in range(16) for j in range(16))


def test_dc_and_nyquist_modes_zero():
    n = 16
    h0 = WaterFft(n, 3).initial_spectrum()
    h = n >> 1
    assert h0[0][0] == 0j
    assert h0[h][0] == 0j
    assert h0[0][h] == 0j
    assert h0[h][h] == 0j


# --------------------------------------------------------------------- #
# 三、相位演化：t=0 不变、能量谱解析式、总能量守恒
# --------------------------------------------------------------------- #
def test_spectrum_zero_time_unchanged():
    """t=0 时演化不改变频谱（要求 ≤1e-12，实现为精确拷贝）。"""
    w = WaterFft(32, 5)
    h0 = w.initial_spectrum()
    h_t0 = w.spectrum(0.0)
    diff = max(abs(h_t0[i][j] - h0[i][j])
               for i in range(32) for j in range(32))
    assert diff <= 1e-12
    assert diff == 0.0


def _analytic_energy(w, t):
    """解析式 |h(k,t)|² = |h0(k)|²+|h0(-k)|²+2Re[h0(k)h0(-k)e^{2iωt}]。"""
    n = w.n
    h0 = w.initial_spectrum()
    ks = w._ks
    out = [[0.0] * n for _ in range(n)]
    for i in range(n):
        ni = 0 if i == 0 else n - i
        for j in range(n):
            nj = 0 if j == 0 else n - j
            omega = dispersion_relation(ks[j], ks[i], w.g, w.depth)
            a = h0[i][j]
            b = h0[ni][nj]
            out[i][j] = (
                abs(a) ** 2 + abs(b) ** 2
                + 2.0 * (a * b * cmath.exp(2j * omega * t)).real)
    return out


@pytest.mark.parametrize("t", [0.37, 1.0, 2.5])
def test_energy_spectrum_matches_analytic(t):
    """演化后能量谱与解析式逐格点一致（要求 ≤1e-9）。"""
    n = 32
    w = WaterFft(n, 11)
    evolved = w.spectrum(t)
    analytic = _analytic_energy(w, t)
    worst = 0.0
    for i in range(n):
        for j in range(n):
            worst = max(worst, abs(abs(evolved[i][j]) ** 2 - analytic[i][j]))
    assert worst <= 1e-9


def _total_wave_energy(w, t):
    """势能 + 动能：E = Σ_k (|h(k,t)|² + |ḣ(k,t)|²/ω(k)²)，与时间无关。

    高度场能量本身并不守恒（势能/动能以 2ω 周期交换），
    加入垂向速度 ḣ = iω[h0 e^{iωt} - h0*(-k) e^{-iωt}] 后逐模式守恒。
    """
    n = w.n
    h0 = w.initial_spectrum()
    ks = w._ks
    total = 0.0
    for i in range(n):
        ni = 0 if i == 0 else n - i
        for j in range(n):
            nj = 0 if j == 0 else n - j
            omega = dispersion_relation(ks[j], ks[i], w.g, w.depth)
            if omega == 0.0:
                continue
            ep = cmath.exp(1j * omega * t)
            em = ep.conjugate()
            a = h0[i][j]
            b = h0[ni][nj].conjugate()
            h_t = a * ep + b * em
            dh_t = 1j * omega * (a * ep - b * em)
            total += abs(h_t) ** 2 + abs(dh_t) ** 2 / (omega * omega)
    return total


def test_total_wave_energy_conserved():
    """演化保持总波能（势能+动能）不变；纯高度场能量允许随相位振荡。"""
    w = WaterFft(32, 4)
    e0 = _total_wave_energy(w, 0.0)
    for t in (0.5, 1.7, 3.3):
        et = _total_wave_energy(w, t)
        assert abs(et - e0) <= 1e-10


def test_evolved_spectrum_is_hermitian():
    """h(k,t)=conj(h(-k,t))，保证逆变换严格为实高度场。"""
    n = 16
    w = WaterFft(n, 6)
    h = w.spectrum(1.25)
    for i in range(n):
        ni = 0 if i == 0 else n - i
        for j in range(n):
            nj = 0 if j == 0 else n - j
            assert abs(h[i][j] - h[ni][nj].conjugate()) <= 1e-12


# --------------------------------------------------------------------- #
# 四、逆变换高度场：直接求和交叉验证、零均值、实值、类型与不突变
# --------------------------------------------------------------------- #
def test_height_matches_direct_summation():
    """高度场（FFT 逆变换）与直接求和公式一致（要求 ≤1e-6）。"""
    n = 8
    w = WaterFft(n, 8, L=24.0)
    t = 1.5
    spec = w.spectrum(t)
    direct = [[0.0] * n for _ in range(n)]
    for x in range(n):
        for y in range(n):
            s = 0j
            for a in range(n):
                for b in range(n):
                    s += spec[a][b] * cmath.exp(
                        2j * math.pi * (a * y + b * x) / n)
            direct[y][x] = (s / (n * n)).real
    got = w.height(t)
    worst = max(abs(got[i][j] - direct[i][j])
                for i in range(n) for j in range(n))
    assert worst <= 1e-6


@pytest.mark.parametrize("t", [0.0, 0.7, 2.0])
def test_height_mean_zero(t):
    """高度场均值必须为 0（要求 ≤1e-9）。"""
    w = WaterFft(32, 13)
    assert abs(w.mean_height(t)) <= 1e-9


def test_height_is_real_and_float():
    n = 16
    w = WaterFft(n, 2)
    field = w.height(1.0)
    assert isinstance(field, list)
    assert len(field) == n and all(len(row) == n for row in field)
    assert all(type(v) is float for row in field for v in row)
    # 与逆 FFT 的虚部对照：虚部应为数值零
    spec = w.spectrum(1.0)
    spatial = ifft2(spec)
    assert max(abs(z.imag) for row in spatial for z in row) <= 1e-12


def test_methods_do_not_mutate_internal_state():
    w = WaterFft(16, 1)
    before = w.initial_spectrum()
    w.spectrum(1.0)
    w.height(1.0)
    w.mean_height(1.0)
    after = w.initial_spectrum()
    assert before == after
    # 返回的频谱被外部修改也不影响内部状态
    s = w.spectrum(0.0)
    s[0][1] = 999j
    assert w.initial_spectrum()[0][1] != 999j


def test_height_deterministic():
    w = WaterFft(16, 1)
    assert w.height(1.0) == w.height(1.0)


# --------------------------------------------------------------------- #
# 五、性能：1 万格量级（n=128，16384 格）单次高度场 ≤ 800 ms
# --------------------------------------------------------------------- #
def test_performance_10k_cells():
    n = 128  # 2 的幂中最接近 1 万格（16384 格）
    w = WaterFft(n, 1)
    # 预热（触发旋转因子缓存）
    w.height(0.5)
    start = time.perf_counter()
    w.height(1.0)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    assert elapsed_ms <= 800.0, f"耗时 {elapsed_ms:.1f} ms 超过 800 ms"


# --------------------------------------------------------------------- #
# 六、非法参数：格边长 / 时间 / 种子可区分报错
# --------------------------------------------------------------------- #
def test_invalid_grid_size_distinct_from_invalid_time():
    # 两类错误是不同的异常类型，且都是 ValueError（兼容 isinstance 捕获）
    assert InvalidGridSize is not InvalidTime
    assert issubclass(InvalidGridSize, ValueError)
    assert issubclass(InvalidTime, ValueError)
    assert issubclass(InvalidSeed, ValueError)


@pytest.mark.parametrize("bad_n", [0, -8, 15, 100, 3.0, "16", True])
def test_bad_grid_size(bad_n):
    with pytest.raises(InvalidGridSize):
        WaterFft(bad_n, 1)


def test_power_of_two_grids_accepted():
    for n in (1, 2, 4, 8, 64):
        WaterFft(n, 0)


@pytest.mark.parametrize("bad_seed", [-1, 1.5, "1", None, True])
def test_bad_seed(bad_seed):
    with pytest.raises(InvalidSeed):
        WaterFft(16, bad_seed)


@pytest.mark.parametrize("bad_t", [
    float("nan"), float("inf"), float("-inf"), -0.1, -1.0, "1.0", None,
])
def test_bad_time(bad_t):
    w = WaterFft(16, 1)
    with pytest.raises(InvalidTime):
        w.spectrum(bad_t)
    with pytest.raises(InvalidTime):
        w.height(bad_t)


def test_error_types_are_distinguishable_at_call_site():
    """调用方可以用 except 区分格边长错误与时间错误。"""
    try:
        WaterFft(15, 1)
    except InvalidTime:  # pragma: no cover - 不应命中
        pytest.fail("格边长错误被误报为时间错误")
    except InvalidGridSize:
        pass

    w = WaterFft(16, 1)
    try:
        w.spectrum(float("nan"))
    except InvalidGridSize:  # pragma: no cover - 不应命中
        pytest.fail("时间错误被误报为格边长错误")
    except InvalidTime:
        pass
