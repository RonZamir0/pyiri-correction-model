"""Station skill tab (docs/app-spec.md, "View 4").

Figure, sentence and table builders are pure functions of a
``core.skill_table``; ``render`` only reads the widgets and calls them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from iricoeff.app import core, style

MINUS = "−"          # real minus sign
DASH = "—"
CLIP = 50.0         # colour range, percent
YEARS_LABELS = {k: f"{k.capitalize()} years ({a}, {b})"
                for k, (a, b) in sorted(core.SKILL_YEARS.items(), key=lambda kv: kv[0] != "test")}
MODEL_LABELS = {"seen": "Released model", "unseen": "Model that never saw the station"}


def readout_label(name: str) -> str:
    return "All hours" if name == "all" else name


def readout_options(years: str, model: str) -> list[str]:
    """Readouts offered: the "new site, ..." ones only for the unseen model."""
    return [r for r in core.skill_readouts(years)
            if model == "unseen" or not r.startswith("new site")]


def reset_readout(stored: str | None, options: list[str]) -> str:
    """The stored readout if it is offered, else "all"."""
    return stored if stored in options else "all"


def _num(v: float, decimals: int, signed: bool = False) -> str:
    if v is None or not np.isfinite(v):
        return DASH
    a = f"{abs(v):.{decimals}f}"
    if a == f"{0:.{decimals}f}":             # rounds to zero: no sign, never "−0.0"
        return a
    return (MINUS if v < 0 else "+" if signed else "") + a


def _pct(v: float, signed: bool = False) -> str:
    s = _num(v * 100, 1, signed)
    return s if s == DASH else s + "%"


def sentence(table: pd.DataFrame) -> str:
    s = core.skill_summary(table)
    if s["scored"] == 0:
        return "No station has enough hours for this choice."
    x = _num(s["median_error_removed"] * 100, 1)
    return (f"At the median station the model removes {x}% of PyIRI's error; "
            f"it beats PyIRI at {s['beats_pyiri']} of {s['scored']} stations scored.")


def marker_colors(table: pd.DataFrame) -> np.ndarray:
    """Colour value per scored station: error removed in percent, clipped to
    -50..50 (colour only; hover keeps the true value)."""
    return np.clip(table.loc[table.scored, "error_removed"].to_numpy(float) * 100, -CLIP, CLIP)


def _hover(table: pd.DataFrame, param: str) -> list[str]:
    d, u = style.DECIMALS.get(param, 1), style.unit(param)
    out = []
    for r in table.itertuples():
        head = f"<b>{r.code}</b> {style.fmt_place(r.lat, r.lon)}<br>{r.n} hours"
        if not r.scored:
            out.append(head + "<br>not scored: too few hours")
            continue
        out.append(head + f"<br>RMSE PyIRI {_num(r.rmse_pyiri, d)} {u}"
                   f"<br>RMSE model {_num(r.rmse_model, d)} {u}"
                   f"<br>error removed {_pct(r.error_removed)}")
    return out


def skill_figure(table: pd.DataFrame, param: str) -> go.Figure:
    fig = go.Figure()
    cx, cy = style.coastlines()
    for name, width, color in (("Coastlines halo", 2.2, "rgba(255,255,255,0.55)"),
                               ("Coastlines", 0.8, "rgba(40,40,40,0.9)")):
        fig.add_trace(go.Scatter(x=cx, y=cy, mode="lines", hoverinfo="skip",
                                 line=dict(width=width, color=color),
                                 showlegend=False, name=name))
    hover = np.array(_hover(table, param), dtype=object)
    un = table[~table.scored]
    if len(un):
        fig.add_trace(go.Scatter(
            x=un.lon, y=un.lat, mode="markers", name="Not scored (too few hours)",
            text=hover[~table.scored.to_numpy()], hovertemplate="%{text}<extra></extra>",
            marker=dict(size=9, symbol="circle-open", color=style.UNSCORED,
                        line=dict(width=1.5, color=style.UNSCORED))))
    ok = table[table.scored]
    fig.add_trace(go.Scatter(
        x=ok.lon, y=ok.lat, mode="markers", name="Scored",
        text=hover[table.scored.to_numpy()], hovertemplate="%{text}<extra></extra>",
        marker=dict(size=10, color=marker_colors(table), colorscale=style.SKILL_SCALE,
                    cmin=-CLIP, cmax=CLIP, cmid=0, line=dict(width=1, color="black"),
                    colorbar=dict(title=dict(text="Error removed (%)", side="right"),
                                  len=0.85, lenmode="fraction", y=0.5, yanchor="middle",
                                  tickvals=[-50, -25, 0, 25, 50],
                                  ticktext=[f"≤ {MINUS}50", f"{MINUS}25", "0", "25", "≥ 50"]))))
    fig.update_layout(**style.base_layout(margin=dict(l=10, r=10, t=30, b=10), height=450))
    fig.update_xaxes(range=[-180, 180], dtick=60, title="Longitude (°E)", constrain="domain")
    fig.update_yaxes(range=[-90, 90], dtick=30, title="Latitude (°N)",
                     scaleanchor="x", scaleratio=1, constrain="domain")
    return fig


def skill_rows(table: pd.DataFrame, param: str) -> pd.DataFrame:
    """Scored stations, best first; numeric columns (formatted by column_config)."""
    d, u = style.DECIMALS.get(param, 1), style.unit(param)
    t = table[table.scored].sort_values("error_removed", ascending=False, kind="stable")
    return pd.DataFrame({
        "Station": t.code.to_numpy(),
        "Place": [style.fmt_place(a, b) for a, b in zip(t.lat, t.lon)],
        "Hours": t.n.astype(int).to_numpy(),
        f"RMSE PyIRI ({u})": t.rmse_pyiri.to_numpy(float),
        f"RMSE model ({u})": t.rmse_model.to_numpy(float),
        "Error removed (%)": t.error_removed.to_numpy(float) * 100,
        f"Bias of model ({u})": t.bias_model.to_numpy(float),
    })


def column_config(param: str) -> dict:
    """Number formats for the table (st.dataframe cannot print a real minus)."""
    d, u = style.DECIMALS.get(param, 1), style.unit(param)
    nc = st.column_config.NumberColumn
    return {"Hours": nc(format="%d"),
            f"RMSE PyIRI ({u})": nc(format=f"%.{d}f"),
            f"RMSE model ({u})": nc(format=f"%.{d}f"),
            "Error removed (%)": nc(format="%.1f"),
            f"Bias of model ({u})": nc(format=f"%.{d}f")}


def caption(years: str) -> str:
    return (f"From results/{years}/per_station.csv, the released evaluation. "
            "These scores cover the whole years, not the sidebar's period.")


def render(ctx: core.Context) -> None:
    c1, c2, c3 = st.columns(3)
    years = c1.radio("Years", list(YEARS_LABELS), format_func=YEARS_LABELS.get,
                     key="skill_years")
    model = c2.radio("Model", list(MODEL_LABELS), format_func=MODEL_LABELS.get,
                     key="skill_model")
    try:
        options = readout_options(years, model)
    except FileNotFoundError:
        st.error(f"results/{years}/per_station.csv is missing: run "
                 f"`python scripts/evaluate.py` to write it.")
        return
    if "skill_readout" in st.session_state:       # before its widget is drawn
        st.session_state.skill_readout = reset_readout(
            st.session_state.skill_readout, options)
    readout = c3.selectbox("Hours", options, format_func=readout_label, key="skill_readout")

    try:
        table = core.skill_table(years, ctx.param, readout, model)
    except FileNotFoundError:
        st.error(f"results/{years}/per_station.csv is missing: run "
                 f"`python scripts/evaluate.py` to write it.")
        return
    except ValueError as e:
        st.error(f"{e}. Pick another choice of hours.")
        return
    st.markdown(sentence(table))
    st.plotly_chart(skill_figure(table, ctx.param), width="stretch", key="skill_chart")
    rows = skill_rows(table, ctx.param)
    if len(rows):
        st.dataframe(rows, hide_index=True, width="stretch",
                     column_config=column_config(ctx.param))
    st.caption(caption(years))
