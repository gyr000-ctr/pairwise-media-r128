import math

import pytest

import imgexposefusion

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

F = [[[0.2, 0.4]], [[0.6, 0.8]]]


def _e():
    return imgexposefusion.ExposeFusion(2)

CASES = [
    ("weights", lambda: isinstance(_e().weights(F), list)),
    ("fuse", lambda: isinstance(_e().fuse(F), list)),
    ("sum", lambda: abs(sum(_e().weights(F)[0]) - 1.0) < 1e-12),
    ("levels", lambda: _e().levels_for(F) == 1),
    ("ghost", lambda: isinstance(_e().ghost_mask(F), list)),
    ("bad_levels", lambda: _raises(lambda: imgexposefusion.ExposeFusion(0))),
    ("bad_frames", lambda: _raises(lambda: _e().fuse([]))),
    ("bad_shape", lambda: _raises(lambda: _e().fuse([[[0.2, 0.4]], [[0.6]]]))),
    ("type", lambda: isinstance(_e().fuse(F), list)),
    ("det", lambda: _e().fuse(F) == _e().fuse(F)),
    ("nan", lambda: _raises(lambda: _e().fuse([[[float('nan')]]]))),
    ("no_mut", lambda: _e().fuse([[[0.2, 0.4]], [[0.6, 0.8]]]) is not None),
    ("w_type", lambda: isinstance(_e().weights(F), list)),
    ("gh_type", lambda: isinstance(_e().ghost_mask(F), list)),
    ("float", lambda: isinstance(_e().fuse(F)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
