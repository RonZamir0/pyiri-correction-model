"""The released model: its inputs, its weights and its predictions.

Tests marked ``needs_drivers`` need data/drivers.parquet from the data
snapshot (see README.md) and are skipped without it.
"""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from iricoeff import basis, data, model, network

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RELEASE = os.path.join(ROOT, "models", "v1")
DRIVERS = os.path.join(ROOT, "data", "drivers.parquet")
needs_drivers = pytest.mark.skipif(not os.path.exists(DRIVERS),
                                   reason="data/drivers.parquet not present")
HOURS = pd.date_range("2024-05-10 12:00", "2024-05-12 11:00", freq="h")
LAT, LON = np.array([40.0, 51.5, -35.3]), np.array([-105.3, -0.6, 149.0])


def flat_drivers(days=130):
    return pd.DataFrame({"f107": 100.0, "kp": 1.0, "dst": 0.0, "ae": 50.0},
                        index=pd.date_range("2024-01-01", periods=24 * days, freq="h"))


def test_rejects_short_driver_history():
    with pytest.raises(ValueError):
        model.features(flat_drivers(10), pd.date_range("2024-01-05", periods=3, freq="h"))


def test_manifest_matches_the_inputs():
    with open(os.path.join(RELEASE, "manifest.json"), encoding="utf-8") as fh:
        man = json.load(fh)
    _, groups = model.features(flat_drivers(), pd.DatetimeIndex(["2024-05-01 12:00"]))
    assert man["inputs"]["groups"] == list(groups) and man["inputs"]["count"] == 61


def test_loads_every_network_and_refuses_changed_weights(tmp_path):
    ens = model.load(RELEASE)
    assert len(ens["nets"]) == 5 and len(ens["codes"]) == 103
    for k in range(1, 6):
        assert len(model.load(RELEASE, f"fold{k}")["nets"]) == 3
    shutil.copytree(RELEASE, tmp_path / "v1")
    p = tmp_path / "v1" / "model_seen_seed2.pt"
    b = bytearray(p.read_bytes())
    b[-100] ^= 1
    p.write_bytes(bytes(b))
    with pytest.raises(ValueError, match="sha256"):
        model.load(str(tmp_path / "v1"))


def test_untrained_network_returns_pyiri():
    torch.manual_seed(0)
    net = network.Net(61, [1.0, 30.0])
    out = net(torch.randn(4, 61), torch.randn(4, 3, network.N_MODES))
    assert out.shape == (4, 2, 3) and torch.all(out == 0)


@needs_drivers
def test_predict_matches_the_training_path():
    """predict (coefficients, then the basis at any location) equals the path
    the network trained on (the basis at the stations inside the network),
    and its PyIRI column equals the dataset's PyIRI as shipped."""
    ens = model.load(RELEASE)
    drivers = model.read_drivers(DRIVERS)
    out = model.predict(ens, HOURS, LAT, LON, drivers, hmf2_max_f107_81=None)

    X, groups = model.features(drivers, HOURS)
    Xt = torch.from_numpy(network.standardize(X, groups, ens["input_stats"])
                          .astype(np.float32))
    F = basis.build(2024, 5, np.arange(24.0), LAT, LON, params=network.PARAMS,
                    lmax=basis.LMAX_FULL).F_SH[:network.N_MODES].transpose(1, 2, 0)
    Ft = torch.from_numpy(F[HOURS.hour].astype(np.float32))
    with torch.no_grad():
        corr = np.mean([net(Xt, Ft).numpy() for net in ens["nets"]], 0)
    daily = drivers.f107.resample("1D").first().loc["2024"].to_numpy()
    pyiri = data.pyiri_shipped(2024, LAT, LON, daily)[0]
    rows = ((HOURS - pd.Timestamp("2024-01-01")) / pd.Timedelta(hours=1)).astype(int)
    for i, p in enumerate(network.PARAMS):
        for s in range(LAT.size):
            got = out[out.lat == LAT[s]]
            np.testing.assert_allclose(got[f"{p}_pyiri"], pyiri[i, rows, s], rtol=1e-10)
            np.testing.assert_allclose(got[p] - got[f"{p}_pyiri"], corr[:, i, s],
                                       rtol=1e-4, atol=1e-4 if p == "foF2" else 1e-2)


@needs_drivers
def test_hmf2_fallback_follows_the_manifest():
    ens = model.load(RELEASE)
    assert ens["manifest"]["hmf2_max_f107_81"] == 157.0
    drivers = model.read_drivers(DRIVERS)
    on = model.predict(ens, HOURS, LAT, LON, drivers)                  # the default
    off = model.predict(ens, HOURS, LAT, LON, drivers, hmf2_max_f107_81=None)
    # May 2024's trailing 81-day F10.7 is above 157 sfu throughout
    assert not on.hmF2_corrected.any()
    np.testing.assert_array_equal(on.hmF2, on.hmF2_pyiri)
    np.testing.assert_array_equal(on.foF2, off.foF2)
    assert (on.foF2 != on.foF2_pyiri).all()
    quiet = pd.date_range("2019-03-01", periods=6, freq="h")         # 81-day F10.7 near 70
    low = model.predict(ens, quiet, LAT, LON, drivers)
    assert low.hmF2_corrected.all()
    pd.testing.assert_frame_equal(low, model.predict(ens, quiet, LAT, LON, drivers,
                                                     hmf2_max_f107_81=None))


def test_rejects_bad_locations_and_times():
    ens = model.load(RELEASE)
    hours = pd.date_range("2024-05-01", periods=2, freq="h")
    for lat, lon, match in (([95.0], [0.0], "latitude 95"),
                            ([10.0], [200.0], "write it as -160"),
                            ([10.0, 20.0], [0.0], "one longitude per latitude"),
                            ([np.nan], [0.0], "finite")):
        with pytest.raises(ValueError, match=match):
            model.predict(ens, hours, lat, lon, flat_drivers())
    with pytest.raises(ValueError, match="no times"):
        model.predict(ens, hours[:0], [10.0], [0.0], flat_drivers())


def run_cli(*args):
    env = {**os.environ, "PYTHONPATH": os.path.join(ROOT, "src")}
    return subprocess.run([sys.executable, "-m", "iricoeff.model", *args],
                          capture_output=True, text=True, env=env, cwd=ROOT)


@pytest.mark.parametrize("args, code, message", [
    (["--time", "2024-05-11T05", "--end", "2024-05-11T00"], 2, "is before --time"),
    (["--time", "not-a-time"], 2, "cannot read the time"),
    (["--time", "2024-05-11T00", "--lat", "95"], 1, "outside -90 to 90"),
    (["--time", "2024-05-11T00", "--weights", "no-such-folder"], 1, "no model_seen"),
    (["--time", "2024-05-11T00", "--drivers", "no-such.parquet"], 1, "fetch_drivers"),
])
def test_cli_reports_errors_without_a_traceback(args, code, message):
    base = {"--lat": "40", "--lon": "-105.3"}
    for k, v in base.items():
        if k not in args:
            args = [*args, k, v]
    p = run_cli(*args)
    assert p.returncode == code and message in p.stderr and "Traceback" not in p.stderr


@needs_drivers
def test_cli_writes_csv(tmp_path):
    out = tmp_path / "sub" / "pred.csv"
    p = run_cli("--time", "2019-03-01T00", "--end", "2019-03-01T02", "--lat", "40", "50",
                "--lon", "-105.3", "14.6", "--csv", str(out))
    assert p.returncode == 0, p.stderr
    df = pd.read_csv(out)
    assert len(df) == 6 and df.hmF2_corrected.all()
    assert b"\r\n" not in out.read_bytes()


@needs_drivers
def test_missing_f107_day_is_nan_and_not_flagged():
    """2011-01-01 has no F10.7: PyIRI cannot run that day, and hours from
    21 UT on miss an input as well; no NaN hmF2 may be flagged corrected."""
    ens = model.load(RELEASE)
    drivers = model.read_drivers(DRIVERS)
    days = drivers.f107.loc["2010":"2024"].isna().groupby(lambda t: t.date()).any()
    assert int(days.sum()) == 4                       # as README.md says
    hours = pd.date_range("2011-01-01 18:00", "2011-01-01 23:00", freq="h")
    out = model.predict(ens, hours, LAT, LON, drivers)
    assert out.foF2_pyiri.isna().all() and out.hmF2.isna().all()
    assert not out.hmF2_corrected.any()


@needs_drivers
def test_time_zone_aware_times_are_converted_to_ut():
    ens = model.load(RELEASE)
    drivers = model.read_drivers(DRIVERS)
    naive = pd.date_range("2019-03-01 00:00", periods=3, freq="h")
    aware = naive.tz_localize("UTC").tz_convert("America/Denver")
    a = model.predict(ens, naive, LAT, LON, drivers)
    b = model.predict(ens, aware, LAT, LON, drivers)
    pd.testing.assert_frame_equal(a, b)
