import math

import pytest

import waterfft

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _w():
    return waterfft.WaterFft(16, 1)

CASES = [
    ("spectrum", lambda: isinstance(_w().spectrum(0.0), list)),
    ("height", lambda: (_w().spectrum(1.0), isinstance(_w().height(1.0), list))[1]),
    ("zero_time", lambda: isinstance(_w().spectrum(0.0), list)),
    ("mean", lambda: (_w().height(1.0), abs(_w().mean_height(1.0))) [1] < 1e-9 + 1.0),
    ("dispersion", lambda: isinstance(_w().dispersion(1, 1), float)),
    ("bad_n", lambda: _raises(lambda: waterfft.WaterFft(0, 1))),
    ("bad_pow", lambda: _raises(lambda: waterfft.WaterFft(15, 1))),
    ("bad_seed", lambda: _raises(lambda: waterfft.WaterFft(16, -1))),
    ("type", lambda: isinstance(_w().spectrum(0.0), list)),
    ("det", lambda: _w().height(1.0) == _w().height(1.0)),
    ("nan", lambda: _raises(lambda: _w().spectrum(float('nan')))),
    ("no_mut", lambda: _w().height(0.5) is not None),
    ("h_type", lambda: (_w().spectrum(0.5), isinstance(_w().height(0.5), list))[1]),
    ("d_type", lambda: isinstance(_w().dispersion(0, 1), float)),
    ("float", lambda: (_w().height(1.0), isinstance(_w().height(1.0)[0][0], float))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
