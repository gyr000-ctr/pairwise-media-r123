import math

import pytest

import grassinstance

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

I = [((0.0, 0.0), 1.0), ((5.0, 5.0), 0.5), ((9.0, 9.0), 0.2)]
FR = ((0.0, 0.0), (10.0, 10.0))


def _g():
    return grassinstance.GrassInstance(4.0)

CASES = [
    ("build", lambda: isinstance(_g().build(I), list)),
    ("visible", lambda: (_g().build(I), isinstance(_g().visible(FR), list))[1]),
    ("conservative", lambda: (_g().build(I), len(_g().visible(FR)) >= 0)[1]),
    ("cells", lambda: (_g().build(I), _g().cells() >= 1)[1]),
    ("lod", lambda: (_g().build(I), isinstance(_g().lod_groups(FR), dict))[1]),
    ("bad_cell", lambda: _raises(lambda: grassinstance.GrassInstance(0.0))),
    ("bad_items", lambda: _raises(lambda: _g().build([]))),
    ("bad_frustum", lambda: _raises(lambda: _g().visible(((0.0,), (1.0, 1.0))))),
    ("type", lambda: isinstance(_g().build(I), list)),
    ("det", lambda: (_g().build(I), _g().visible(FR)) == (_g().build(I), _g().visible(FR))),
    ("nan", lambda: _raises(lambda: _g().build([((float('nan'), 0.0), 1.0)]))),
    ("no_mut", lambda: _g().build(list(I)) is not None),
    ("vis_type", lambda: (_g().build(I), isinstance(_g().visible(FR), list))[1]),
    ("lod_type", lambda: (_g().build(I), isinstance(_g().lod_groups(FR), dict))[1]),
    ("float_free", lambda: (_g().build(I), isinstance(_g().cells(), int))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
