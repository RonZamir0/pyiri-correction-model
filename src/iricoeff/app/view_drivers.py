"""Space weather tab: the indices that drive the correction (docs/app-spec.md, View 3).

Everything except ``render`` is pure (no Streamlit), so the tests can call it.
Kp bars are aligned at the start of their 3-hour block (UT 0, 3, ..., 21) and
are 3 hours wide, so a bar covers exactly the hours it describes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from iricoeff.app import core, style

HMF2_LABEL = "hmF2 correction limit (81-day mean)"
STORM_LABEL = "storm (Kp 5)"
KP_STORM = 5.0
LEAD_LABEL = "previous day (model input)"
KP_NAMES = ("Kp below 5", "Kp 5 to below 7", "Kp 7 and above")
BLOCK = pd.Timedelta(hours=3)
ROWS = ("f107", "kp", "dst", "ae")


def kp_level(kp: float) -> int:
    """0, 1 or 2 by style.KP_LEVELS (below 5, 5 to below 7, 7 and above)."""
    for i, (upper, _) in enumerate(style.KP_LEVELS):
        if kp < upper:
            return i
    return len(style.KP_LEVELS) - 1


def kp_blocks(ds: pd.DataFrame) -> pd.DataFrame:
    """One row per 3-hour block (start at UT 0, 3, ..., 21) that has a Kp
    value: columns start (index), kp, level. Blocks with no value are left out."""
    kp = ds["kp"].groupby(ds.index.floor("3h")).mean()     # hourly kp repeats inside a block
    kp = kp.dropna()
    out = pd.DataFrame({"kp": kp, "level": [kp_level(v) for v in kp]}, index=kp.index)
    out.index.name = "start"
    return out


def _ax(row: int) -> str:
    return "" if row == 1 else str(row)


def _py(t) -> object:
    return pd.Timestamp(t).to_pydatetime()


def drivers_figure(ds: pd.DataFrame, period: core.Period, hour) -> go.Figure:
    """Four stacked panels (F10.7, Kp, Dst, AE) over ds, which is
    core.driver_series(period, pad_hours=24)."""
    hour = pd.Timestamp(hour)
    t0 = ds.index[0]
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.04)
    x = ds.index

    # 1: F10.7
    fig.add_scatter(x=x, y=ds["f107"], name="F10.7, daily value used", mode="lines",
                    line=dict(shape="hv", color=style.CORRECTED), connectgaps=False,
                    hovertemplate="%{y:.1f} sfu<extra>F10.7</extra>", row=1, col=1)
    fig.add_scatter(x=x, y=ds["f107_81"], name="F10.7, 81-day mean", mode="lines",
                    line=dict(color=style.PYIRI), connectgaps=False,
                    hovertemplate="%{y:.1f} sfu<extra>81-day mean</extra>", row=1, col=1)
    fig.add_scatter(x=[x[0], x[-1]], y=[core.HMF2_LIMIT] * 2, name=HMF2_LABEL, mode="lines",
                    line=dict(color=style.ACCENT, dash="dot", width=1.5),
                    hovertemplate=f"{core.HMF2_LIMIT:g} sfu<extra>{HMF2_LABEL}</extra>",
                    row=1, col=1)

    # 2: Kp bars, one trace per level
    blocks = kp_blocks(ds)
    for lvl, ((_, colour), name) in enumerate(zip(style.KP_LEVELS, KP_NAMES)):
        b = blocks[blocks.level == lvl]
        fig.add_bar(x=b.index, y=b.kp, name=name, marker_color=colour,
                    width=BLOCK / pd.Timedelta(milliseconds=1) * 0.94, offset=0,
                    hovertemplate="%{x|%Y-%m-%d %H:%M} UT, 3 h<br>Kp %{y:.1f}<extra></extra>",
                    row=2, col=1)
    fig.add_scatter(x=[x[0], x[-1]], y=[KP_STORM] * 2, name=STORM_LABEL, mode="lines",
                    line=dict(color=style.MUTED, dash="dot", width=1.5), hoverinfo="skip",
                    row=2, col=1)

    # 3: Dst, 4: AE
    fig.add_scatter(x=x, y=ds["dst"], name="Dst", mode="lines", connectgaps=False,
                    line=dict(color=style.CORRECTED, width=1.5), showlegend=False,
                    hovertemplate="%{y:.0f} nT<extra>Dst</extra>", row=3, col=1)
    fig.add_scatter(x=[x[0], x[-1]], y=[0, 0], name="Dst = 0", mode="lines",
                    line=dict(color=style.MUTED, dash="dot", width=1), hoverinfo="skip",
                    showlegend=False, row=3, col=1)
    fig.add_scatter(x=x, y=ds["ae"], name="AE", mode="lines", connectgaps=False,
                    line=dict(color=style.CORRECTED, width=1.5), showlegend=False,
                    hovertemplate="%{y:.0f} nT<extra>AE</extra>", row=4, col=1)

    for r, p in enumerate(("f107", "kp", "dst", "ae"), start=1):
        fig.update_yaxes(title_text=style.axis_title(p), row=r, col=1)

    # lead-in shading, period start and selected hour on every panel
    for r in range(1, 5):
        xr, yr = f"x{_ax(r)}", f"y{_ax(r)} domain"
        if t0 < period.start:
            fig.add_shape(type="rect", x0=_py(t0), x1=_py(period.start), y0=0, y1=1,
                          xref=xr, yref=yr, fillcolor=style.FALLBACK_FILL, line_width=0,
                          layer="below", name="lead-in")
        fig.add_shape(type="line", x0=_py(period.start), x1=_py(period.start), y0=0, y1=1,
                      xref=xr, yref=yr, line=dict(color=style.MUTED, width=1.5),
                      name="period start")
        fig.add_shape(type="line", x0=_py(hour), x1=_py(hour), y0=0, y1=1, xref=xr, yref=yr,
                      line=dict(color=style.ACCENT, width=2), name="selected hour")
    if t0 < period.start:
        fig.add_annotation(x=_py(t0 + (period.start - t0) / 2), y=1, xref="x", yref="y domain",
                           text=LEAD_LABEL, showarrow=False, yanchor="bottom",
                           font=dict(size=11, color=style.MUTED))
    fig.add_annotation(x=_py(hour), y=1, xref="x", yref="y domain", showarrow=False,
                       text=f"selected hour {style.fmt_hour(hour)}", yanchor="bottom",
                       xanchor="left" if hour < period.end - (period.end - period.start) / 3
                       else "right", font=dict(size=11, color=style.ACCENT))

    fig.update_xaxes(range=[_py(t0), _py(period.end + pd.Timedelta(hours=1))])
    fig.update_xaxes(title_text="Time (UT)", row=4, col=1)
    fig.update_layout(**style.base_layout(height=700, bargap=0,
                                          margin=dict(l=10, r=10, t=60, b=180),
                                          hovermode="x unified",
                                          legend=dict(orientation="h", yanchor="top",
                                                      y=-0.24, x=0)))
    return fig


def _num(v: float, fmt: str, unit: str = "") -> str:
    if v is None or not np.isfinite(v):
        return "—"
    return f"{v:{fmt}}".replace("-", "\u2212") + (f" {unit}" if unit else "")


def summary_table(summary: dict) -> pd.DataFrame:
    """The values at the selected hour as a two-column table of text."""
    rows = [("Kp", _num(summary["kp"], ".1f")),
            ("Dst", _num(summary["dst"], ".0f", "nT")),
            ("AE", _num(summary["ae"], ".0f", "nT")),
            ("F10.7 (daily, used by the model)", _num(summary["f107"], ".1f", "sfu")),
            ("F10.7, 81-day mean", _num(summary["f107_81"], ".1f", "sfu")),
            ("hmF2 corrected", "yes" if summary["hmf2_corrected"] else "no")]
    return pd.DataFrame(rows, columns=["Index", "Value"])


def fallback_note(summary: dict) -> str | None:
    """Words for an hour whose hmF2 is not corrected, else None."""
    if summary["hmf2_corrected"]:
        return None
    f81 = summary["f107_81"]
    if np.isfinite(f81) and f81 > core.HMF2_LIMIT:
        return (f"hmF2 not corrected this hour: 81-day F10.7 is {f81:.1f} sfu, above the "
                f"model's limit of {core.HMF2_LIMIT:g} sfu.")
    return "hmF2 not corrected this hour: an input is missing."


def render(ctx: core.Context) -> None:
    try:
        ds = core.driver_series(ctx.period, pad_hours=24)
        summary = core.hour_summary(ctx.hour)
    except Exception as e:                       # no view raises to the user
        st.error(f"Cannot show the space-weather indices: {e}. Check the driver file "
                 "(python -m iricoeff.fetch_drivers).")
        return
    st.plotly_chart(drivers_figure(ds, ctx.period, ctx.hour), width="stretch",
                    key="drivers_chart")
    st.caption("F10.7 is the daily value the model uses at each hour (it switches to the "
               "day's own value at 21 UT); the 81-day line is its trailing mean. The grey "
               "band is the 24 hours before the period, which the model also reads. Kp "
               "bars span their 3-hour block.")
    st.markdown(f"**At {style.fmt_hour(ctx.hour)}**")
    st.table(summary_table(summary).set_index("Index"))
    note = fallback_note(summary)
    if note:
        st.info(note)
