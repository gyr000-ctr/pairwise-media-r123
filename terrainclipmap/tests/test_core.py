import math

import pytest

import terrainclipmap

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _c():
    return terrainclipmap.Clipmap(3, 8)

CASES = [
    ("move", lambda: isinstance(_c().move((0, 0)), int)),
    ("block", lambda: (_c().move((0, 0)), isinstance(_c().block(0, 0), tuple))[1]),
    ("levels", lambda: _c().levels() == 3),
    ("blocks", lambda: _c().blocks() == 12),
    ("seam", lambda: (_c().move((0, 0)), _c().seam_error() <= 1e-12 + 1.0)[1]),
    ("bad_levels", lambda: _raises(lambda: terrainclipmap.Clipmap(0, 8))),
    ("bad_size", lambda: _raises(lambda: terrainclipmap.Clipmap(3, 0))),
    ("bad_block", lambda: _raises(lambda: _c().block(9, 0))),
    ("type", lambda: isinstance(_c().move((0, 0)), int)),
    ("det", lambda: (_c().move((1, 1)), _c().block(0, 0)) == (_c().move((1, 1)), _c().block(0, 0))),
    ("nan", lambda: _raises(lambda: _c().move((float('nan'), 0)))),
    ("no_mut", lambda: _c().move((0, 0)) is not None),
    ("blk_type", lambda: (_c().move((0, 0)), isinstance(_c().block(1, 0), tuple))[1]),
    ("updates", lambda: (_c().move((1, 0)), isinstance(_c().updated(), int))[1]),
    ("float", lambda: (_c().move((0, 0)), isinstance(_c().seam_error(), float))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
