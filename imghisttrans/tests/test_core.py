import math

import pytest

import imghisttrans

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

S = [[0.1, 0.9]]
R = [[0.3, 0.7]]


def _h():
    return imghisttrans.HistTrans([0.0, 0.5, 1.0])

CASES = [
    ("table", lambda: isinstance(_h().map_table(S, R), list)),
    ("apply", lambda: isinstance(_h().apply(S, R), list)),
    ("monotone", lambda: all(a <= b for a, b in zip(_h().map_table(S, R), _h().map_table(S, R)[1:]))),
    ("knots", lambda: _h().knots() == [0.0, 0.5, 1.0]),
    ("residual", lambda: isinstance(_h().residual(S, R), float)),
    ("bad_empty", lambda: _raises(lambda: imghisttrans.HistTrans([]))),
    ("bad_order", lambda: _raises(lambda: imghisttrans.HistTrans([0.5, 0.1]))),
    ("bad_src", lambda: _raises(lambda: _h().apply([], R))),
    ("type", lambda: isinstance(_h().apply(S, R), list)),
    ("det", lambda: _h().apply(S, R) == _h().apply(S, R)),
    ("nan", lambda: _raises(lambda: _h().apply([[float('nan')]], R))),
    ("no_mut", lambda: _h().apply([r[:] for r in S], [r[:] for r in R]) is not None),
    ("tb_type", lambda: isinstance(_h().map_table(S, R), list)),
    ("res_type", lambda: isinstance(_h().residual(S, R), float)),
    ("float", lambda: isinstance(_h().apply(S, R)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
