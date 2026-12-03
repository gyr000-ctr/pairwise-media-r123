import math

import pytest

import lensflare

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

D = [[1.0, 1.0], [1.0, 1.0]]


def _l():
    return lensflare.LensFlare(4)

CASES = [
    ("visible", lambda: isinstance(_l().visible((0.5, 0.5), D), bool)),
    ("chain", lambda: len(_l().chain((0.5, 0.5))) == 4),
    ("offscreen", lambda: _l().visible((2.0, 2.0), D) is False),
    ("decay", lambda: isinstance(_l().brightness(0, (0.5, 0.5)), float)),
    ("occluded", lambda: _l().visible((0.5, 0.5), [[0.0, 0.0], [0.0, 0.0]]) is True),
    ("bad_ghosts", lambda: _raises(lambda: lensflare.LensFlare(0))),
    ("bad_sun", lambda: _raises(lambda: _l().visible((0.5,), D))),
    ("bad_depth", lambda: _raises(lambda: _l().visible((0.5, 0.5), []))),
    ("type", lambda: isinstance(_l().visible((0.5, 0.5), D), bool)),
    ("det", lambda: _l().chain((0.5, 0.5)) == _l().chain((0.5, 0.5))),
    ("nan", lambda: _raises(lambda: _l().visible((float('nan'), 0.5), D))),
    ("no_mut", lambda: _l().chain((0.1, 0.1)) is not None),
    ("ch_type", lambda: (_l().chain((0.5, 0.5)), isinstance(_l().chain((0.5, 0.5)), list))[1]),
    ("br_type", lambda: isinstance(_l().brightness(1, (0.5, 0.5)), float)),
    ("int_chain", lambda: (_l().chain((0.5, 0.5)), isinstance(_l().chain((0.5, 0.5))[0], tuple))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
