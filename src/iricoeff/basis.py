"""The frozen forward operator: PyIRI's coefficients and basis, as plain arrays.

This is the technical crux of the project. PyIRI reconstructs an ionospheric
parameter as a double expansion -- a Fourier series in universal time times
real spherical harmonics in space::

    param(t, location) = sum_{j,k} C[j, k] * F_FS[t, j] * F_SH[k, t, location]

The reconstruction is **linear in C**. So a network that predicts a correction
``dC`` can be trained end to end against station measurements by treating the
two basis matrices as a frozen linear layer: no autograd port of PyIRI is
needed, and the physics code stays the reference implementation rather than a
fork. PyIRI does this contraction itself at ``sh_library.py:167``.

Three facts that are easy to get wrong, all verified against PyIRI 0.1.7:

1. **The basis is not geographic.** The spherical harmonics are evaluated in
   quasi-dipole colatitude and *magnetic local time*, not latitude/longitude/UT
   (``sh_library.py`` lines 160-163). Station coordinates must go through the
   Apex transform first, and because magnetic local time advances with UT,
   ``F_SH`` carries a time axis -- it is not one fixed matrix per station.

2. **Truncation is a contiguous slice.** ``real_SH_func`` stores the mode of
   degree l and order m at row ``l*(l+1)+m``, so every mode of degree l lives in
   ``[l**2, (l+1)**2)``. Keeping degrees 0..L is exactly ``F_SH[:(L+1)**2]``.
   That makes the truncation order -- the project's main regularizer -- a single
   integer.

3. **Coefficients are stored at two solar anchors, not interpolated.**
   ``load_coeff_matrices`` returns an array whose second axis is (low, high)
   solar activity, and PyIRI interpolates *linearly* between them at run time.
   foF2 and hmF2/SHU2015 are anchored on IG12 = 0 and 100; B0, B1, M3000F2 and
   foEs on R12 = 0 and 100. Mixing those up silently rescales the output.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd

import PyIRI
import PyIRI.main_library as ml
import PyIRI.sh_library as shl

# Row order of the parameter axis of PyIRI's coefficient array, from the
# unpacking at the end of IRI_sh_params.
PARAMS = ("foF2", "B0", "B1", "M3000F2", "foEs", "hmF2")

# Which solar index each parameter's two anchors are defined against.
SOLAR_INDEX = {"foF2": "IG12", "hmF2": "IG12", "B0": "R12",
               "B1": "R12", "M3000F2": "R12", "foEs": "R12"}

LMAX_FULL = 29          # (29+1)**2 == 900 spherical-harmonic modes
N_SH_FULL = 900
N_FS = 11               # real Fourier terms in UT


def n_sh(lmax: int) -> int:
    """Number of real spherical-harmonic modes kept when truncating at lmax."""
    if not 0 <= lmax <= LMAX_FULL:
        raise ValueError(f"lmax must be in 0..{LMAX_FULL}, got {lmax}")
    return (lmax + 1) ** 2


@dataclass
class ForwardOperator:
    """Everything needed to turn coefficients into predictions at stations.

    Attributes
    ----------
    C0 : (n_param, 2, N_FS, n_sh) float64
        PyIRI's stored coefficients for the requested parameters and month,
        truncated to ``lmax``. Axis 1 is the two solar anchors.
    F_FS : (n_time, N_FS) float64
        Fourier basis in universal time.
    F_SH : (n_sh, n_time, n_station) float64
        Spherical-harmonic basis at the stations, in quasi-dipole / magnetic
        local time coordinates. Carries a time axis -- see module docstring.
    params : tuple of str
        Which parameters the first axis of ``C0`` refers to, in order.
    """

    C0: np.ndarray
    F_FS: np.ndarray
    F_SH: np.ndarray
    params: tuple[str, ...]
    lmax: int
    month: int
    year: int
    lat: np.ndarray
    lon: np.ndarray
    ut: np.ndarray

    @property
    def n_station(self) -> int:
        return self.F_SH.shape[2]

    def evaluate(self, C: np.ndarray | None = None) -> np.ndarray:
        """Contract coefficients to station values at both solar anchors.

        Parameters
        ----------
        C : (n_param, 2, N_FS, n_sh), optional
            Coefficients to use. Defaults to the unmodified ``C0``; pass
            ``C0 + dC`` to apply a correction.

        Returns
        -------
        (n_param, n_time, n_station, 2) float64
        """
        C = self.C0 if C is None else C
        if C.shape != self.C0.shape:
            raise ValueError(f"expected C of shape {self.C0.shape}, got {C.shape}")
        return np.einsum("ij,opjk,kil->oilp", self.F_FS, C, self.F_SH,
                         optimize=True)

    def solar_interpolate(self, anchored: np.ndarray, f107: float) -> np.ndarray:
        """Collapse the solar-anchor axis at one F10.7 level.

        Each parameter is interpolated against its own solar index, which is
        why this cannot be a single matrix multiply.

        Parameters
        ----------
        anchored : (n_param, n_time, n_station, 2)
            Output of :meth:`evaluate`.
        f107 : float
            Solar radio flux to interpolate to.

        Returns
        -------
        (n_param, n_time, n_station) float64
        """
        out = np.empty(anchored.shape[:3], dtype=float)
        for i, name in enumerate(self.params):
            out[i] = ml.solar_interpolate(anchored[i, ..., 0],
                                          anchored[i, ..., 1], f107,
                                          solidx=SOLAR_INDEX[name])
        return out

    def predict(self, f107: float, C: np.ndarray | None = None) -> np.ndarray:
        """Convenience: evaluate then interpolate. (n_param, n_time, n_station)."""
        return self.solar_interpolate(self.evaluate(C), f107)


def build(year: int, month: int, ut_hours, lat, lon, *,
          params=("foF2", "hmF2"), lmax: int = LMAX_FULL,
          coeff_dir: str | None = None, foF2_coeff: str = "URSI",
          hmF2_model: str = "SHU2015") -> ForwardOperator:
    """Assemble the frozen forward operator for a set of stations and times.

    Parameters
    ----------
    year, month : int
        PyIRI's coefficients are monthly means; it evaluates the magnetic
        coordinate transform on day 15, and this reproduces that choice so the
        operator matches ``IRI_sh_params`` exactly.
    ut_hours : array-like
        Universal times in decimal hours.
    lat, lon : array-like
        Geographic station coordinates in degrees; ``lon`` in -180..180.
    params : sequence of str
        Subset of :data:`PARAMS` to keep, in the returned order.
    lmax : int
        Spherical-harmonic truncation degree. 29 keeps PyIRI's full basis.

    Notes
    -----
    Cost is dominated by the Apex transform, which runs once per time step.
    ``F_SH`` is ``n_sh * n_time * n_station`` float64 -- 34.6 MB at the full
    basis with 96 times and 50 stations, 3.1 MB at lmax 8. Only the kept
    degrees are computed, because ``real_SH_func`` builds each degree
    independently, so the rows match a slice of the full basis exactly.
    """
    ut = ml.to_numpy_array(np.asarray(ut_hours, dtype=float))
    lat = ml.to_numpy_array(np.asarray(lat, dtype=float))
    lon = ml.to_numpy_array(np.asarray(lon, dtype=float))
    if lat.shape != lon.shape:
        raise ValueError("lat and lon must have the same shape")
    bad = set(params) - set(PARAMS)
    if bad:
        raise ValueError(f"unknown parameters {sorted(bad)}; choose from {PARAMS}")

    keep = n_sh(lmax)

    # Coefficients: (6, 2, 11, 900) -> (len(params), 2, 11, keep)
    C_all = np.asarray(shl.load_coeff_matrices(month, coeff_dir, foF2_coeff,
                                               hmF2_model))
    idx = [PARAMS.index(p) for p in params]
    C0 = C_all[idx][:, :, :, :keep].copy()

    # Fourier basis in UT. n_FS_c is the complex count PyIRI derives from the
    # real count stored in the coefficient array.
    F_FS = shl.real_FS_func(ut, N_FS // 2 + 1)

    # Magnetic coordinates, time step by time step, exactly as IRI_sh_params.
    stamps = (pd.to_datetime(dt.datetime(year, month, 15))
              + pd.to_timedelta(ut, "hours"))
    qdlat = np.zeros((ut.size, lat.size))
    mlt = np.zeros((ut.size, lat.size))
    for i in range(ut.size):
        qdlat[i, :], mlt[i, :] = shl.Apex(lat, lon, stamps[i], "GEO_2_MLT")

    theta = np.deg2rad(-(qdlat - 90.0))
    phi = np.deg2rad(mlt * 15.0)
    F_SH = shl.real_SH_func(theta, phi, lmax=lmax)

    return ForwardOperator(C0=C0, F_FS=F_FS, F_SH=F_SH, params=tuple(params),
                           lmax=lmax, month=month, year=year,
                           lat=lat, lon=lon, ut=ut)


def design_matrix(op: ForwardOperator, param: str) -> np.ndarray:
    """Flatten one parameter's operator into a single linear map.

    Returns the matrix ``G`` with ``G @ c == prediction`` for the flattened
    coefficient vector ``c = C[param, anchor].ravel()``, which is what a
    network's output head produces and what a least-squares diagnostic fit
    needs.

    Returns
    -------
    (n_time * n_station, N_FS * n_sh) float64
    """
    if param not in op.params:
        raise ValueError(f"{param} not in operator params {op.params}")
    # G[(i,l), (j,k)] = F_FS[i,j] * F_SH[k,i,l]
    G = np.einsum("ij,kil->iljk", op.F_FS, op.F_SH, optimize=True)
    n_t, n_l = op.F_SH.shape[1], op.F_SH.shape[2]
    return G.reshape(n_t * n_l, N_FS * op.F_SH.shape[0])


def months_for_day(year: int, month: int, day: int):
    """The two monthly coefficient sets PyIRI blends for one day, and weights.

    ``IRI_density_1day`` does not use the month's own coefficients alone: it
    blends the months either side of the day, weighted by distance from their
    15th (``day_of_the_month_corr``). Only on the 15th does one month carry all
    the weight, so a single :class:`ForwardOperator` reproduces shipped PyIRI
    on that day only.

    Returns
    -------
    ((year, month), (year, month), weight_before, weight_after)
    """
    t1, t2, fr1, fr2 = ml.day_of_the_month_corr(year, month, day)
    return (t1.year, t1.month), (t2.year, t2.month), float(fr1), float(fr2)


def predict_day(before: ForwardOperator, after: ForwardOperator,
                fr1: float, fr2: float, f107: float) -> np.ndarray:
    """Reproduce ``IRI_density_1day`` from two monthly operators.

    ``before`` and ``after`` must be built for the months
    :func:`months_for_day` names, on the same UT grid and stations. ``f107``
    is the day's F10.7, as PyIRI's own year-run tutorial feeds it.

    Returns
    -------
    (n_param, n_time, n_station) float64
    """
    anchored = before.evaluate() * fr1 + after.evaluate() * fr2
    return before.solar_interpolate(anchored, f107)


def verify_day_against_pyiri(year: int = 2015, month: int = 3,
                             days=(3, 15, 28), f107: float = 120.0,
                             rtol: float = 1e-10) -> dict:
    """Check :func:`predict_day` against ``IRI_density_1day`` on several days.

    Covers the month blend and the solar interpolation, which
    :func:`verify_against_pyiri` does not.
    """
    ut = np.array([0.0, 6.0, 12.5, 18.0])
    lat = np.array([40.0, 54.6, -12.0, 67.4])
    lon = np.array([-105.3, 13.4, -76.8, 26.6])
    worst = {}
    for day in days:
        m1, m2, fr1, fr2 = months_for_day(year, month, day)
        ops = [build(*m, ut, lat, lon, params=("foF2", "hmF2")) for m in (m1, m2)]
        mine = predict_day(*ops, fr1, fr2, f107)
        F2 = shl.IRI_density_1day(year, month, day, ut, lon, lat,
                                  np.array([300.0]), f107, old_output=True)[0]
        for i, key in enumerate(("fo", "hm")):
            theirs = np.asarray(F2[key]).reshape(mine[i].shape)
            err = float(np.max(np.abs(mine[i] - theirs)) / np.max(np.abs(theirs)))
            worst[f"day {day} {key}F2"] = err
    if max(worst.values()) > rtol:
        raise AssertionError(f"predict_day disagrees with IRI_density_1day: {worst}")
    return worst


def verify_against_pyiri(year: int = 2015, month: int = 3,
                         rtol: float = 1e-10) -> dict:
    """Check that the rebuilt operator reproduces ``IRI_sh_params`` exactly.

    Run this after any change to this module, and after a PyIRI upgrade. If it
    fails, nothing downstream can be trusted: the whole method rests on this
    contraction being the same one PyIRI performs.
    """
    ut = np.array([0.0, 6.0, 12.5, 18.0])
    lat = np.array([40.0, 54.6, -12.0, 67.4])
    lon = np.array([-105.3, 13.4, -76.8, 26.6])

    op = build(year, month, ut, lat, lon, params=PARAMS, lmax=LMAX_FULL)
    mine = op.evaluate()

    theirs = shl.IRI_sh_params(year, month, ut, lon, lat, coord="GEO")
    # IRI_sh_params returns [foF2, hmF2, B0, B1, M3000, foEs]; ours is PARAMS
    order = ["foF2", "hmF2", "B0", "B1", "M3000F2", "foEs"]
    theirs = np.asarray(theirs)[[order.index(p) for p in PARAMS]]

    diffs = {}
    for i, name in enumerate(PARAMS):
        a, b = np.asarray(mine[i]), np.asarray(theirs[i])
        finite = np.isfinite(a) & np.isfinite(b)
        if not finite.any():
            diffs[name] = float("nan")
            continue
        scale = max(np.nanmax(np.abs(b[finite])), 1e-12)
        diffs[name] = float(np.nanmax(np.abs(a[finite] - b[finite])) / scale)

    worst = max(v for v in diffs.values() if np.isfinite(v))
    if worst > rtol:
        raise AssertionError(
            f"forward operator disagrees with PyIRI (worst relative "
            f"error {worst:.2e} > {rtol:.0e}): {diffs}")
    return diffs


if __name__ == "__main__":
    print("verifying forward operator against PyIRI...")
    for name, err in verify_against_pyiri().items():
        print(f"  {name:8s} max relative error {err:.2e}")
    print("verifying daily blend against IRI_density_1day...")
    for name, err in verify_day_against_pyiri().items():
        print(f"  {name:12s} max relative error {err:.2e}")
    print(f"\ntruncation sizes: " + ", ".join(
        f"lmax={L} -> {n_sh(L)} modes"
        for L in (4, 8, 13, 29)))
