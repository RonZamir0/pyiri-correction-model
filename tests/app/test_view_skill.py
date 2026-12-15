"""Station skill builders (matrix rows K1 to K4 in docs/app-test-matrix.md)."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from iricoeff.app import core, style, view_skill as vk

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HAVE = all(os.path.exists(os.path.join(ROOT, "results", y, f)) for y in ("test", "validation")
           for f in ("per_station.csv", "summary.json"))
needs_results = pytest.mark.skipif(not HAVE, reason="results/ not present")

CASES = [(y, p, r, m) for y in ("test", "validation") for p in ("foF2", "hmF2")
         for r, m in (("all", "seen"), ("all", "unseen"), ("storms", "seen"),
                      ("new site, under 500 km", "unseen"))]


def _summary(years, param, readout):
    s = json.load(open(os.path.join(ROOT, "results", years, "summary.json")))["summary"]
    return s[param][readout]


def _synthetic(scored=(True, True, False), er=(0.5, -2.0, 0.3)):
    return pd.DataFrame(dict(
        code=["AA111", "BB222", "CC333"], lat=[10.0, -20.0, 30.0], lon=[-100.0, 20.0, 0.0],
        n=[500, 400, 10], rmse_pyiri=[2.0, 1.0, 1.0], rmse_model=[1.0, 1.7, 0.8],
        error_removed=list(er), bias_model=[-0.25, 0.1, 0.0], scored=list(scored)))


@needs_results
def test_k1_readouts_unseen_only_new_site():
    for y in ("test", "validation"):
        seen = vk.readout_options(y, "seen")
        unseen = vk.readout_options(y, "unseen")
        assert not any(r.startswith("new site") for r in seen)
        assert any(r.startswith("new site") for r in unseen)
        assert seen == [r for r in unseen if not r.startswith("new site")]
        assert seen[0] == "all"


def test_k1_reset_rule_and_labels():
    opts = ["all", "2023"]
    assert vk.reset_readout("2023", opts) == "2023"
    assert vk.reset_readout("new site, under 500 km", opts) == "all"
    assert vk.reset_readout(None, opts) == "all"
    assert vk.readout_label("all") == "All hours" and vk.readout_label("quiet") == "quiet"


@needs_results
def test_k1_defaults_in_options():
    assert vk.readout_options("test", "seen")[0] == "all"
    assert list(vk.YEARS_LABELS)[0] == "test" and list(vk.MODEL_LABELS)[0] == "seen"


@needs_results
@pytest.mark.parametrize("years,param,readout,model", CASES)
def test_k3_sentence_matches_summary_json(years, param, readout, model):
    t = core.skill_table(years, param, readout, model)
    e = _summary(years, param, readout)
    g, m = ("new site", "model_new_site") if model == "unseen" else ("seen", "model")
    s = vk.sentence(t)
    x = f"{e[g][m]['share_removed'] * 100:.1f}".replace("-", "−")
    assert f"removes {x}% of PyIRI's error" in s
    assert f"beats PyIRI at {e[g][m]['beats_pyiri']} of {e[g]['scored']} stations scored" in s


def test_k3_none_scored_and_minus():
    t = _synthetic(scored=(False, False, False))
    assert vk.sentence(t) == "No station has enough hours for this choice."
    t = _synthetic(scored=(True, True, True), er=(-0.5, -0.2, -0.3))
    assert "removes −30.0% of PyIRI's error" in vk.sentence(t)
    assert "beats PyIRI at 2 of 3" in vk.sentence(_synthetic(scored=(True, True, True)))


def test_k2_markers():
    t = _synthetic()
    fig = vk.skill_figure(t, "foF2")
    scored = next(tr for tr in fig.data if tr.name == "Scored")
    unscored = next(tr for tr in fig.data if tr.name.startswith("Not scored"))
    assert list(scored.marker.color) == [50.0, -50.0]          # -200% clipped in colour
    assert (scored.marker.cmin, scored.marker.cmax, scored.marker.cmid) == (-50, 50, 0)
    assert scored.marker.colorscale is not None and style.SKILL_SCALE == "RdBu"
    assert "−200.0%" in scored.text[1]                           # hover keeps the true value
    assert list(scored.marker.colorbar.tickvals) == [-50, -25, 0, 25, 50]
    assert list(scored.marker.colorbar.ticktext) == ["≤ −50", "−25", "0", "25", "≥ 50"]
    assert unscored.marker.symbol == "circle-open" and unscored.marker.color == style.UNSCORED
    assert list(unscored.x) == [0.0]
    assert fig.layout.yaxis.scaleanchor == "x" and fig.layout.yaxis.scaleratio == 1
    assert list(fig.layout.xaxis.range) == [-180, 180]
    assert sum(tr.name.startswith("Coastlines") for tr in fig.data) == 2


def test_k2_hover_content():
    h = vk.skill_figure(_synthetic(), "hmF2").data
    text = next(tr for tr in h if tr.name == "Scored").text[0]
    for part in ("AA111", "10.0°N 100.0°W", "500 hours", "RMSE PyIRI 2.0 km",
                 "RMSE model 1.0 km", "error removed 50.0%"):
        assert part in text


@needs_results
@pytest.mark.parametrize("param", ["foF2", "hmF2"])
def test_k2_real_data_counts(param):
    t = core.skill_table("test", param, "all", "seen")
    fig = vk.skill_figure(t, param)
    scored = next(tr for tr in fig.data if tr.name == "Scored")
    assert len(scored.x) == int(t.scored.sum())
    assert np.all(np.abs(scored.marker.color) <= 50)
    un = [tr for tr in fig.data if tr.name.startswith("Not scored")]
    assert (len(un[0].x) if un else 0) == int((~t.scored).sum())


def test_k4_table_order_numeric_units():
    r = vk.skill_rows(_synthetic(), "hmF2")
    assert list(r.Station) == ["AA111", "BB222"]                 # unscored dropped, best first
    assert "RMSE PyIRI (km)" in r and "RMSE model (km)" in r and "Bias of model (km)" in r
    assert list(r["Error removed (%)"]) == [50.0, -200.0]
    for c in r.columns[2:]:
        assert pd.api.types.is_numeric_dtype(r[c]), c
    # numeric sort, not text: 9.5 sorts below 50.0
    t = _synthetic(scored=(True, True, True), er=(0.095, 0.5, 0.3))
    s = vk.skill_rows(t, "foF2").sort_values("Error removed (%)")
    assert list(s["Error removed (%)"]) == pytest.approx([9.5, 30.0, 50.0])


def test_k4_column_config_formats():
    cfg = vk.column_config("hmF2")
    fmt = {k: v["type_config"]["format"] for k, v in cfg.items()}
    assert fmt == {"Hours": "%d", "RMSE PyIRI (km)": "%.1f", "RMSE model (km)": "%.1f",
                   "Error removed (%)": "%.1f", "Bias of model (km)": "%.1f"}
    assert vk.column_config("foF2")["RMSE model (MHz)"]["type_config"]["format"] == "%.2f"
    assert set(cfg) == {"Hours", "RMSE PyIRI (km)", "RMSE model (km)",
                        "Error removed (%)", "Bias of model (km)"}


def test_k4_nan_stays_nan():
    t = _synthetic()
    t.loc[0, "bias_model"] = np.nan
    assert np.isnan(vk.skill_rows(t, "foF2")["Bias of model (MHz)"][0])


@needs_results
@pytest.mark.parametrize("param", ["foF2", "hmF2"])
def test_k4_real_table(param):
    t = core.skill_table("test", param, "all", "seen")
    r = vk.skill_rows(t, param)
    assert len(r) == core.skill_summary(t)["scored"]
    v = list(r["Error removed (%)"])
    assert v == sorted(v, reverse=True)
    assert f"RMSE PyIRI ({style.unit(param)})" in r.columns


def test_years_labels_from_core():
    assert vk.YEARS_LABELS == {"test": "Test years (2023, 2024)",
                               "validation": "Validation years (2014, 2017)"}


def test_caption():
    assert "results/test/per_station.csv" in vk.caption("test")


def test_no_negative_zero():
    assert vk._num(-0.0004 * 100, 1) == "0.0"
    assert vk._num(-0.06, 1) == "−0.1"
    assert vk._num(-0.04, 1, signed=True) == "0.0"
    assert vk._num(0.3, 1, signed=True) == "+0.3"
    assert vk._pct(-0.0004) == "0.0%"
    t = _synthetic(scored=(True, True, True), er=(-0.0004, -0.0004, -0.0004))
    assert "removes 0.0% of" in vk.sentence(t)
    assert "error removed 0.0%" in vk.skill_figure(t, "foF2").data[-1].text[0]
