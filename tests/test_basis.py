"""The one test that must never fail.

Everything in this project rests on `basis.build` reproducing the contraction
PyIRI performs. If this breaks, no result downstream means anything.
"""
import numpy as np
import pytest

from iricoeff import basis


def test_matches_pyiri():
    """Rebuilt operator reproduces IRI_sh_params to machine precision."""
    diffs = basis.verify_against_pyiri(year=2015, month=3)
    assert max(diffs.values()) < 1e-10, diffs


@pytest.mark.parametrize("month", [1, 7, 12])
def test_matches_pyiri_across_months(month):
    """Coefficients are stored per month; check more than one."""
    diffs = basis.verify_against_pyiri(year=2015, month=month)
    assert max(diffs.values()) < 1e-10, diffs


def test_daily_blend_matches_pyiri():
    """Shipped PyIRI blends two months; predict_day must reproduce it."""
    worst = basis.verify_day_against_pyiri(year=2015, month=3)
    assert max(worst.values()) < 1e-10, worst


def test_truncation_is_a_prefix():
    """Truncating the basis must equal slicing the full one.

    This is what makes the truncation order a single integer, and it holds only
    because real_SH_func stores degree l at rows [l**2, (l+1)**2).
    """
    kw = dict(year=2015, month=3, ut_hours=[0.0, 7.5],
              lat=[40.0, -12.0], lon=[-105.3, -76.8], params=("foF2",))
    full = basis.build(lmax=basis.LMAX_FULL, **kw)
    for lmax in (4, 8, 13):
        cut = basis.build(lmax=lmax, **kw)
        keep = basis.n_sh(lmax)
        assert cut.F_SH.shape[0] == keep
        np.testing.assert_allclose(cut.F_SH, full.F_SH[:keep], rtol=0, atol=0)
        np.testing.assert_allclose(cut.C0, full.C0[..., :keep], rtol=0, atol=0)


def test_n_sh():
    assert basis.n_sh(0) == 1
    assert basis.n_sh(8) == 81
    assert basis.n_sh(29) == basis.N_SH_FULL == 900
    with pytest.raises(ValueError):
        basis.n_sh(30)


def test_fsh_has_a_time_axis():
    """F_SH must vary with UT: the basis lives in magnetic local time.

    A single fixed matrix per station would be the classic mistake here.
    """
    op = basis.build(2015, 3, [0.0, 12.0], [40.0], [-105.3],
                     params=("foF2",), lmax=4)
    assert op.F_SH.shape == (25, 2, 1)
    assert not np.allclose(op.F_SH[:, 0, 0], op.F_SH[:, 1, 0])


def test_rejects_bad_params():
    with pytest.raises(ValueError):
        basis.build(2015, 3, [0.0], [40.0], [-105.3], params=("foF9",))
