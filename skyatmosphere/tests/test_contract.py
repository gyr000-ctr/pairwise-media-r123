"""skyatmosphere 契约测试：覆盖题面全部可量化约束（仅标准库 + pytest）。

约束清单：
1. 必须预计算光学深度与透射率 LUT，并按视线参数查表插值；
   查表结果与逐点解析积分误差 <= 1e-6。
2. 单次散射强度与暴力沿视线积分相对误差 <= 1%。
3. 太阳在地平线以下时天空亮度必须单调趋 0（可测）。
4. LUT 分辨率增大时误差单调下降（可测）。
5. 1 万次求值不超过 700 ms。
6. 非法 LUT 分辨率与非法散射系数可区分报错。
"""
import math
import random
import time

import pytest

import skyatmosphere
from skyatmosphere.core import (
    ATM_TOP,
    DEFAULT_BETA,
    SCALE_HEIGHT,
    InvalidLUTResolution,
    InvalidScatteringCoefficient,
)


# --------------------------------------------------------------------------
# 独立的逐点解析参考（在测试侧重新推导，不调用被测 LUT）
# --------------------------------------------------------------------------
def _vertical_od_ref(h):
    if h >= ATM_TOP:
        return 0.0
    h = max(0.0, h)
    return SCALE_HEIGHT * (math.exp(-h / SCALE_HEIGHT)
                           - math.exp(-ATM_TOP / SCALE_HEIGHT))


def _slant_od_ref(h, mu):
    h = min(max(h, 0.0), ATM_TOP)
    if mu > 0.0:
        return _vertical_od_ref(h) / mu
    if mu < 0.0:
        s = -h / mu
        return (SCALE_HEIGHT * math.exp(-h / SCALE_HEIGHT)
                * (1.0 - math.exp(mu * s / SCALE_HEIGHT)) / (-mu))
    return SCALE_HEIGHT * math.exp(-h / SCALE_HEIGHT)


def _trans_ref(h, mu, beta=DEFAULT_BETA):
    return math.exp(-beta * _slant_od_ref(h, mu))


def _raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    except Exception:
        return False
    return False


# ==========================================================================
# 1. LUT 预计算 + 查表插值，与解析积分 <= 1e-6
# ==========================================================================
def test_lut_snapshot_is_precomputed():
    atm = skyatmosphere.Atmosphere(32)
    snap = atm.lut()
    assert isinstance(snap, dict)
    # 二维透射率与一维光学深度表都已预计算且非空
    assert snap["shape"] == (32, 64)
    assert len(snap["transmittance"]) == 32
    assert len(snap["transmittance"][0]) == 64
    assert len(snap["vertical_optical_depth"]) == 32
    # 透射率节点都在物理合法区间
    for row in snap["transmittance"]:
        for t in row:
            assert 0.0 <= t <= 1.0


def test_transmittance_lut_matches_analytic():
    atm = skyatmosphere.Atmosphere(256)
    rnd = random.Random(2024)
    max_err = 0.0
    for _ in range(4000):
        h = rnd.uniform(0.0, ATM_TOP)
        mu = rnd.uniform(1e-4, 1.0)  # 仰视区域由二维 LUT 覆盖
        err = abs(atm.transmittance(h, mu) - _trans_ref(h, mu, atm.beta))
        max_err = max(max_err, err)
    assert max_err <= 1e-6


def test_optical_depth_lut_matches_analytic():
    atm = skyatmosphere.Atmosphere(256)
    rnd = random.Random(2025)
    max_err = 0.0
    for _ in range(4000):
        h = rnd.uniform(0.0, ATM_TOP)
        max_err = max(max_err, abs(atm.optical_depth(h) - _vertical_od_ref(h)))
    assert max_err <= 1e-6


def test_transmittance_bounds_and_types():
    atm = skyatmosphere.Atmosphere(64)
    rnd = random.Random(1)
    for _ in range(1000):
        h = rnd.uniform(0.0, ATM_TOP)
        mu = rnd.uniform(-1.0, 1.0)
        t = atm.transmittance(h, mu)
        assert isinstance(t, float)
        assert 0.0 <= t <= 1.0
    # 大气顶透射率为 1，地面水平方向透射率很低
    assert atm.transmittance(ATM_TOP, 0.5) == pytest.approx(1.0, abs=1e-12)


def test_downward_looking_uses_closed_form():
    # mu <= 0 的俯视路径同样与解析一致
    atm = skyatmosphere.Atmosphere(128)
    rnd = random.Random(7)
    for _ in range(1000):
        h = rnd.uniform(0.0, ATM_TOP)
        mu = -rnd.uniform(1e-3, 1.0)
        assert atm.transmittance(h, mu) == pytest.approx(
            _trans_ref(h, mu, atm.beta), rel=1e-9, abs=1e-12)


# ==========================================================================
# 2. 单次散射 vs 暴力沿视线积分 <= 1%
# ==========================================================================
def _random_up_vector(rnd):
    az = rnd.uniform(0.0, 2.0 * math.pi)
    elev = rnd.uniform(0.05, 1.4)
    return (math.sin(elev) * math.cos(az),
            math.sin(elev) * math.sin(az),
            math.cos(elev))


def test_scatter_matches_brute_force():
    atm = skyatmosphere.Atmosphere(64)
    rnd = random.Random(99)
    max_rel = 0.0
    for _ in range(30):
        view = _random_up_vector(rnd)
        sun = _random_up_vector(rnd)
        fast = atm.scatter(view, sun)
        brute = atm.brute_force_scatter(view, sun, steps=3000)
        rel = abs(fast - brute) / max(brute, 1e-12)
        max_rel = max(max_rel, rel)
    assert max_rel <= 0.01


def test_scatter_returns_float_and_deterministic():
    atm = skyatmosphere.Atmosphere(32)
    view, sun = (0.0, 0.0, 1.0), (0.0, 0.5, math.sqrt(0.75))
    v = atm.scatter(view, sun)
    assert isinstance(v, float)
    assert v >= 0.0
    assert v == atm.scatter(view, sun)


# ==========================================================================
# 3. 太阳在地平线以下：亮度严格为 0，且随太阳下沉单调趋 0
# ==========================================================================
def test_scatter_zero_below_horizon():
    atm = skyatmosphere.Atmosphere(32)
    view = (0.0, 0.0, 1.0)
    for deg in (90, 91, 100, 120, 179):
        ang = math.radians(deg)
        sun = (math.sin(ang), 0.0, math.cos(ang))
        assert atm.scatter(view, sun) == 0.0


def test_brightness_monotone_to_zero():
    atm = skyatmosphere.Atmosphere(48)
    view = (0.0, 0.0, 1.0)
    values = []
    for k in range(0, 901, 5):  # 太阳从天顶走到地平线
        ang = math.radians(k / 10.0)
        sun = (math.sin(ang), 0.0, math.cos(ang))
        values.append(atm.scatter(view, sun))
    # 单调不增
    for a, b in zip(values, values[1:]):
        assert a >= b
    # 地平线处趋 0
    assert values[-1] <= 1e-6


# ==========================================================================
# 4. LUT 分辨率增大，误差单调下降
# ==========================================================================
def test_error_monotone_with_resolution():
    rnd = random.Random(31337)
    points = [(rnd.uniform(0.0, ATM_TOP), rnd.uniform(1e-4, 1.0))
              for _ in range(1000)]
    resolutions = [8, 16, 32, 64, 128, 256]
    errors = []
    for n in resolutions:
        atm = skyatmosphere.Atmosphere(n)
        worst = 0.0
        for h, mu in points:
            worst = max(worst, abs(atm.transmittance(h, mu)
                                   - _trans_ref(h, mu, atm.beta)))
        errors.append(worst)
    for lo, hi in zip(errors, errors[1:]):
        assert hi < lo  # 严格单调下降
    assert errors[-1] <= 1e-6


# ==========================================================================
# 5. 1 万次求值 <= 700 ms
# ==========================================================================
def test_performance_10k_evaluations():
    atm = skyatmosphere.Atmosphere(64)
    view, sun = (0.0, 0.0, 1.0), (0.0, 0.5, math.sqrt(0.75))
    rnd = random.Random(5)
    queries = [(rnd.uniform(0.0, ATM_TOP), rnd.uniform(1e-3, 1.0))
               for _ in range(10000)]
    t0 = time.perf_counter()
    for h, mu in queries:
        atm.transmittance(h, mu)
    dt_trans = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    for _ in range(10000):
        atm.scatter(view, sun)
    dt_scatter = (time.perf_counter() - t0) * 1000.0

    assert dt_trans < 700.0
    assert dt_scatter < 700.0


# ==========================================================================
# 6. 非法 LUT 分辨率 / 非法散射系数：可区分报错
# ==========================================================================
def test_invalid_lut_resolution_raises_distinct_error():
    for bad in (0, 1, -5, 3.0, "32", None):
        assert _raises(lambda b=bad: skyatmosphere.Atmosphere(b),
                       InvalidLUTResolution)


def test_invalid_scattering_coefficient_raises_distinct_error():
    for bad in (0.0, -0.01, float("nan"), float("inf"), -float("inf")):
        assert _raises(lambda b=bad: skyatmosphere.Atmosphere(32, scattering=b),
                       InvalidScatteringCoefficient)


def test_error_types_are_distinguishable():
    # 两类错误互不混淆，且都是 ValueError 子类
    assert issubclass(InvalidLUTResolution, ValueError)
    assert issubclass(InvalidScatteringCoefficient, ValueError)
    # 非法系数不应报成 LUT 分辨率错误，反之亦然
    assert not _raises(lambda: skyatmosphere.Atmosphere(32, scattering=-1.0),
                       InvalidLUTResolution)
    assert not _raises(lambda: skyatmosphere.Atmosphere(0),
                       InvalidScatteringCoefficient)


def test_invalid_query_arguments_raise():
    atm = skyatmosphere.Atmosphere(32)
    # mu 越界
    assert _raises(lambda: atm.transmittance(0.0, 2.0), ValueError)
    assert _raises(lambda: atm.transmittance(0.0, -1.5), ValueError)
    # NaN
    assert _raises(lambda: atm.transmittance(float("nan"), 1.0), ValueError)
    assert _raises(lambda: atm.transmittance(0.0, float("nan")), ValueError)
    # 向量形状非法
    assert _raises(lambda: atm.scatter((0.0, 0.0), (0.0, 1.0, 0.0)), ValueError)
    assert _raises(lambda: atm.scatter((0.0, 0.0, 1.0), (1.0, 0.0)), ValueError)
    # 零向量
    assert _raises(lambda: atm.scatter((0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
                   ValueError)
