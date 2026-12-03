import math

import pytest

import skyatmosphere

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _a():
    return skyatmosphere.Atmosphere(32)

CASES = [
    ("transmittance", lambda: 0.0 <= _a().transmittance(0.0, 1.0) <= 1.0),
    ("scatter", lambda: isinstance(_a().scatter((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)), float)),
    ("lut", lambda: isinstance(_a().lut(), dict)),
    ("horizon", lambda: _a().scatter((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)) >= 0.0),
    ("optical", lambda: isinstance(_a().optical_depth(0.0), float)),
    ("bad_lut", lambda: _raises(lambda: skyatmosphere.Atmosphere(0))),
    ("bad_mu", lambda: _raises(lambda: _a().transmittance(0.0, 2.0))),
    ("bad_view", lambda: _raises(lambda: _a().scatter((0.0, 0.0), (0.0, 1.0, 0.0)))),
    ("type", lambda: isinstance(_a().transmittance(0.0, 1.0), float)),
    ("det", lambda: _a().scatter((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)) == _a().scatter((0.0, 0.0, 1.0), (0.0, 1.0, 0.0))),
    ("nan", lambda: _raises(lambda: _a().transmittance(float('nan'), 1.0))),
    ("no_mut", lambda: _a().scatter((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)) is not None),
    ("lut_type", lambda: isinstance(_a().lut(), dict)),
    ("opt_type", lambda: isinstance(_a().optical_depth(1.0), float)),
    ("range", lambda: 0.0 <= _a().transmittance(100.0, 1.0) <= 1.0),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
