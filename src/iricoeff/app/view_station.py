"""Station tab: observed, PyIRI and corrected at one ionosonde (docs/app-spec.md).

The figure and table builders are pure functions (no Streamlit calls) so
tests can check them; ``render`` only wires them to widgets.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from iricoeff.app import core, style

MODELS = {"seen": "Released model", "unseen": "Model that never saw this station"}
UNSEEN_CAPTION = ("The fold ensemble trained without this station's group: it is how the "
                  "model is scored on stations it never trained on.")
NOT_CORRECTED_NAME = f"hmF2 not corrected (81-day F10.7 above {core.HMF2_LIMIT:.0f} sfu)"
DASH = "—"


def station_label(station: core.Station) -> str:
    """'BC840  40.0°N 105.3°W'."""
    return f"{station.code}  {style.fmt_place(station.lat, station.lon)}"


def default_station(codes_with_obs: list[str], all_codes: list[str]) -> str:
    """First station with observations, else the first station."""
    return codes_with_obs[0] if codes_with_obs else all_codes[0]


def fallback_runs(df: pd.DataFrame, f107_81) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Contiguous runs of hours where hmF2 was left to PyIRI because the 81-day
    F10.7 is above the limit, as (first hour, last hour). ``f107_81`` is one
    value per row of ``df`` (core.driver_series(period)["f107_81"]). Hours
    with a missing input are not included: their corrected value is a gap."""
    f = np.asarray(f107_81, dtype=float)
    flag = ((~df["hmF2_corrected"].astype(bool)).to_numpy()
            & np.isfinite(df["hmF2_pyiri"].to_numpy(float)) & (f > core.HMF2_LIMIT))
    times = pd.DatetimeIndex(df["time"])
    runs, start = [], None
    for i, on in enumerate(flag):
        if on and start is None:
            start = i
        if start is not None and (not on or i == len(flag) - 1):
            runs.append((times[start], times[i if on else i - 1]))
            start = None
    return runs


def series_figure(df: pd.DataFrame, param: str, hour, model_name: str = "seen",
                  f107_81=None) -> go.Figure:
    """Observed (markers), PyIRI and corrected (lines) for one parameter."""
    t = pd.DatetimeIndex(df["time"])
    u = style.unit(param)
    d = style.DECIMALS[param]
    corrected = "Corrected" if model_name == "seen" else "Corrected (never saw this station)"
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=t, y=df[f"{param}_obs"].to_numpy(float), mode="markers", name="Observed",
        marker=dict(color=style.OBSERVED, size=6), connectgaps=False,
        hovertemplate=f"%{{x|%Y-%m-%d %H:%M}} UT<br>observed %{{y:.{d}f}} {u}<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=t, y=df[f"{param}_pyiri"].to_numpy(float), mode="lines", name="PyIRI",
        line=dict(color=style.PYIRI, width=4), connectgaps=False,
        hovertemplate=f"%{{x|%Y-%m-%d %H:%M}} UT<br>PyIRI %{{y:.{d}f}} {u}<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=t, y=df[param].to_numpy(float), mode="lines", name=corrected,
        line=dict(color=style.CORRECTED, width=2), connectgaps=False,
        hovertemplate=f"%{{x|%Y-%m-%d %H:%M}} UT<br>corrected %{{y:.{d}f}} {u}<extra></extra>"))

    if param == "hmF2" and f107_81 is not None:
        runs = fallback_runs(df, f107_81)
        if runs:
            for a, b in runs:   # each hour is centred on its time: span half an hour either side
                fig.add_vrect(x0=a - pd.Timedelta(minutes=30), x1=b + pd.Timedelta(minutes=30),
                              fillcolor=style.FALLBACK_FILL, line_width=0, layer="below")
            fig.add_trace(go.Scatter(      # legend-only entry naming the shading
                x=[None], y=[None], mode="markers", name=NOT_CORRECTED_NAME,
                marker=dict(symbol="square", size=12, color=style.FALLBACK_FILL),
                hoverinfo="skip"))

    h = pd.Timestamp(hour)
    fig.add_vline(x=h, line=dict(color=style.ACCENT, width=1.5, dash="dash"))
    fig.update_layout(**style.base_layout(
        xaxis_title="Time (UT)", yaxis_title=style.axis_title(param), height=420))
    return fig


def _num(v: float, decimals: int, unit: str, signed: bool = False) -> str:
    if v is None or not np.isfinite(v):
        return DASH
    s = f"{v:+.{decimals}f}" if signed else f"{v:.{decimals}f}"
    s = s.replace("-", "−")              # real minus sign, as in every view
    return f"{s} {unit}".strip()


def scores_table(scores: pd.DataFrame, param: str) -> pd.DataFrame:
    """One display-formatted row for ``param``: '—' where missing."""
    r = scores.loc[param]
    d, u = style.DECIMALS.get(param, 1), style.unit(param)
    n = int(r["n"]) if np.isfinite(r["n"]) else 0
    pct = r["error_removed"]
    return pd.DataFrame([{
        "Hours with observations": str(n),
        f"RMSE PyIRI ({u})": _num(r["rmse_pyiri"], d, ""),
        f"RMSE model ({u})": _num(r["rmse_model"], d, ""),
        "Error removed": f"{pct * 100:.1f}%" if np.isfinite(pct) else DASH,
        f"Bias PyIRI ({u})": _num(r["bias_pyiri"], d, "", signed=True),
        f"Bias model ({u})": _num(r["bias_model"], d, "", signed=True),
    }])


def _fallback_note(hour) -> str | None:
    s = core.hour_summary(hour)
    if s["hmf2_corrected"]:
        return None
    if not s["f107_81"] > core.HMF2_LIMIT:
        return "hmF2 not corrected this hour: an input is missing."
    return (f"hmF2 not corrected this hour: 81-day F10.7 is {s['f107_81']:.1f} sfu, above "
            f"the model's limit of {core.HMF2_LIMIT:.0f} sfu")


def render(ctx: core.Context) -> None:
    stns = core.stations()
    codes = [s.code for s in stns]
    by_code = {s.code: s for s in stns}
    # default only when unset or invalid: a chosen station survives period/parameter changes
    if st.session_state.get("station_code") not in by_code:
        st.session_state["station_code"] = default_station(
            core.stations_with_obs(ctx.period, ctx.param), codes)
    st.session_state.setdefault("station_model", "seen")

    left, right = st.columns([1, 1])
    with left:
        st.selectbox("Station", codes, key="station_code",
                     format_func=lambda c: station_label(by_code[c]))
    with right:
        st.radio("Model", list(MODELS), key="station_model", horizontal=True,
                 format_func=MODELS.get)
    if st.session_state.station_model == "unseen":
        st.caption(UNSEEN_CAPTION)

    code, model_name = st.session_state.station_code, st.session_state.station_model
    df = core.station_series(code, ctx.period, model_name)
    if not df[f"{ctx.param}_obs"].notna().any():
        st.info(f"{code} has no {ctx.param} observations in this period.")
    f107_81 = core.driver_series(ctx.period)["f107_81"].to_numpy() if ctx.param == "hmF2" else None
    st.plotly_chart(series_figure(df, ctx.param, ctx.hour, model_name, f107_81), width="stretch",
                    key="station_chart")
    if ctx.param == "hmF2":
        note = _fallback_note(ctx.hour)
        if note:
            st.caption(note)
    st.dataframe(scores_table(core.station_scores(df), ctx.param), hide_index=True,
                 width="stretch")
