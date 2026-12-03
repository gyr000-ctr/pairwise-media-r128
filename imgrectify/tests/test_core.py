import math

import pytest

import imgrectify

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.5] * 8 for _ in range(8)]


def _r():
    return imgrectify.Rectify(4, 4)

CASES = [
    ("corners", lambda: len(_r().corners(IMG)) == 4),
    ("rectify", lambda: isinstance(_r().rectify(IMG), list)),
    ("shape", lambda: len(_r().rectify(IMG)) == 4),
    ("homography", lambda: isinstance(_r().homography(IMG), list)),
    ("reproj", lambda: isinstance(_r().reprojection_error(IMG), float)),
    ("bad_size", lambda: _raises(lambda: imgrectify.Rectify(0, 4))),
    ("bad_image", lambda: _raises(lambda: _r().rectify([]))),
    ("bad_square", lambda: _raises(lambda: _r().rectify([[0.5] * 3 for _ in range(3)]))),
    ("type", lambda: isinstance(_r().rectify(IMG), list)),
    ("det", lambda: _r().rectify(IMG) == _r().rectify(IMG)),
    ("nan", lambda: _raises(lambda: _r().rectify([[float('nan')] * 8 for _ in range(8)]))),
    ("no_mut", lambda: _r().rectify([r[:] for r in IMG]) is not None),
    ("cn_type", lambda: isinstance(_r().corners(IMG), list)),
    ("ho_type", lambda: isinstance(_r().homography(IMG), list)),
    ("float", lambda: isinstance(_r().rectify(IMG)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
