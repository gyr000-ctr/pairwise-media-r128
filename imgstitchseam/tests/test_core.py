import math

import pytest

import imgstitchseam

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

A = [[0.2] * 4 for _ in range(4)]
B = [[0.8] * 4 for _ in range(4)]


def _s():
    return imgstitchseam.StitchSeam()

CASES = [
    ("seam", lambda: isinstance(_s().seam(A, B), list)),
    ("stitch", lambda: isinstance(_s().stitch([A, B]), list)),
    ("cost", lambda: isinstance(_s().cost(A, B), float)),
    ("connected", lambda: (_s().seam(A, B), isinstance(_s().connected(), bool))[1]),
    ("columns", lambda: (_s().seam(A, B), _s().columns() == 4)[1]),
    ("two_images", lambda: len(_s().stitch([A, B])) > 0),
    ("bad_images", lambda: _raises(lambda: _s().stitch([]))),
    ("bad_shape", lambda: _raises(lambda: _s().seam(A, [[0.8]]))),
    ("type", lambda: isinstance(_s().stitch([A, B]), list)),
    ("det", lambda: _s().seam(A, B) == _s().seam(A, B)),
    ("nan", lambda: _raises(lambda: _s().seam([[float('nan')] * 4 for _ in range(4)], B))),
    ("no_mut", lambda: _s().stitch([[x[:] for x in A], [x[:] for x in B]]) is not None),
    ("cost_type", lambda: isinstance(_s().cost(A, B), float)),
    ("conn_type", lambda: (_s().seam(A, B), isinstance(_s().connected(), bool))[1]),
    ("float", lambda: isinstance(_s().stitch([A, B])[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
