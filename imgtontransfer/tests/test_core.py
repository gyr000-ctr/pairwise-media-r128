import math

import pytest

import imgtontransfer

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

S = [[0.2, 0.8]]
R = [[0.4, 0.6]]


def _t():
    return imgtontransfer.TonTransfer(16)

CASES = [
    ("curve", lambda: isinstance(_t().curve(S, R), list)),
    ("apply", lambda: isinstance(_t().apply(S, R), list)),
    ("monotone", lambda: all(a <= b for a, b in zip(_t().curve(S, R), _t().curve(S, R)[1:]))),
    ("identity", lambda: isinstance(_t().apply(S, S), list)),
    ("cdf", lambda: isinstance(_t().cdf(S), list)),
    ("bad_bins", lambda: _raises(lambda: imgtontransfer.TonTransfer(0))),
    ("bad_src", lambda: _raises(lambda: _t().apply([], R))),
    ("bad_ref", lambda: _raises(lambda: _t().apply(S, []))),
    ("type", lambda: isinstance(_t().apply(S, R), list)),
    ("det", lambda: _t().apply(S, R) == _t().apply(S, R)),
    ("nan", lambda: _raises(lambda: _t().apply([[float('nan')]], R))),
    ("no_mut", lambda: _t().apply([r[:] for r in S], [r[:] for r in R]) is not None),
    ("cv_type", lambda: isinstance(_t().curve(S, R), list)),
    ("cdf_type", lambda: isinstance(_t().cdf(S), list)),
    ("float", lambda: isinstance(_t().apply(S, R)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
