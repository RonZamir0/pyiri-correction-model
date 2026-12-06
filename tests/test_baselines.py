"""The offset baselines and the per-station scoring."""
import numpy as np

from iricoeff import baselines as bl
from iricoeff import scoring as sc


def test_offsets_are_means_of_the_fit_hours():
    rng = np.random.default_rng(0)
    R = rng.normal(size=(24 * 30, 2)) + np.array([1.0, -2.0])
    lt = np.tile(np.arange(24)[:, None], (30, 2))
    fit = np.ones(R.shape, bool)
    g1, o2, o3, fell = bl.fit_offsets(R, fit, lt)
    np.testing.assert_allclose(g1, R.mean())
    np.testing.assert_allclose(o2, R.mean(0))
    np.testing.assert_allclose(o3[5], R[lt[:, 0] == 5].mean(0))
    assert fell == {"station_offset": 0, "station_lt_offset": 0}    # 30 hours per bin
    assert bl.offset("pyiri", g1, o2, o3, lt).sum() == 0


def test_summary_counts_and_share():
    rmse = {"pyiri": np.array([2.0, 2.0, 1.0]), "model": np.array([1.0, 3.0, 0.5])}
    bias = {k: np.zeros(3) for k in rmse}
    s = sc.summarize(rmse, bias, np.array([200, 200, 50]), 100, ("pyiri", "model"))
    assert s["scored"] == 2 and s["model"]["beats_pyiri"] == 1
    np.testing.assert_allclose(s["model"]["share_removed"], np.median([0.75, -1.25]))


def test_sign_test_threshold():
    assert sc.k_needed(5) == 5 and sc.k_needed(48) == 31
