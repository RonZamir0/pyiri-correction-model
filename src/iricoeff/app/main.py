"""The viewer's Streamlit page: sidebar, shared state and the four tabs.

    python -m iricoeff.app        (or: streamlit run src/iricoeff/app/main.py)

See docs/app-spec.md. Every view gets a core.Context and draws one tab.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from iricoeff.app import core, style, view_drivers, view_map, view_skill, view_station

CUSTOM = "Custom period"
SPLIT_NOTES = {
    "train": "Training years: the model's weights were fit on these.",
    "validation": "Validation years ({years}): used to stop training early, not to fit "
                  "the weights.",
    "test": "Test years ({years}), held out: never used to train or tune the model.",
    "outside": "Outside the dataset ({years}): no ionosonde data from these years was "
               "used for anything, and the Station tab has no observations.",
}
# Widget keys whose values must survive a run in which their widget is not
# drawn (Streamlit drops those), e.g. while the custom period is invalid.
KEPT = ("period_label", "custom_start", "custom_days", "param", "hour", "map_layer",
        "map_stations", "map_overlays", "map_animate", "map_cell_lat", "map_cell_lon",
        "station_code", "station_model", "skill_years", "skill_model", "skill_readout")


def _years(split: str) -> str:
    spec = core._spec()
    if split == "outside":
        return f"the dataset covers {spec['years'][0]} to {spec['years'][1]}"
    key = {"validation": "val", "test": "test"}[split]
    return " and ".join(str(y) for y in spec["year"][key])


def _default_custom_start(featured, first, last):
    """A start day the date input accepts: the first featured period's start,
    else three days before the end of the driver file."""
    day = featured[0].start if featured else last.floor("D") - pd.Timedelta(days=2)
    return min(max(day, first), last.floor("D")).date()


def _shift_hour(step: int, hours: pd.DatetimeIndex) -> None:
    """Button callback: move the hour by one, stopping at the ends."""
    i = hours.get_loc(st.session_state.hour) + step
    st.session_state.hour = hours[min(max(i, 0), hours.size - 1)]


def sidebar() -> core.Context | None:
    """Draw the sidebar; the Context, or None if the period is not valid."""
    sb = st.sidebar
    featured = core.available_featured()
    labels = [p.label for p in featured] + [CUSTOM]
    sb.selectbox("Period", labels, key="period_label")
    first, last = core.driver_range()
    if st.session_state.period_label == CUSTOM:
        start = st.session_state.get("custom_start")
        if start is None or not first.date() <= start <= last.date():
            st.session_state.custom_start = _default_custom_start(featured, first, last)
        st.session_state.setdefault("custom_days", 3)
        sb.date_input("Start day (00 UT)", key="custom_start",
                      min_value=first.date(), max_value=last.date())
        sb.number_input("Length (days)", min_value=1, max_value=core.MAX_DAYS, step=1,
                        key="custom_days")
        try:
            period = core.check_period(pd.Timestamp(st.session_state.custom_start),
                                       st.session_state.custom_days)
        except ValueError as e:
            st.error(str(e))
            return None
    else:
        period = next(p for p in featured if p.label == st.session_state.period_label)

    sb.radio("Parameter", ["foF2", "hmF2"], key="param", horizontal=True)

    hours = period.hours
    if st.session_state.get("hour") not in hours:
        st.session_state.hour = hours[0]
    sb.select_slider("Hour", options=list(hours), key="hour", format_func=style.fmt_hour)
    left, right = sb.columns(2)
    left.button("◀ hour", on_click=_shift_hour, args=(-1, hours), width="stretch",
                disabled=st.session_state.hour == hours[0])
    right.button("hour ▶", on_click=_shift_hour, args=(1, hours), width="stretch",
                 disabled=st.session_state.hour == hours[-1])

    sb.divider()
    sb.caption(
        "Ionosonde data: GIRO (Lowell DIDBase) through NOAA NCEI, CC BY-NC-SA 4.0; "
        "please acknowledge each station's provider. Indices: NASA GSFC OMNIWeb "
        "(OMNI2). Background model: PyIRI 0.1.7 (its IGRF for the magnetic equator). "
        "Coastlines: Natural Earth.")
    return core.Context(period, st.session_state.param, pd.Timestamp(st.session_state.hour))


def header(ctx: core.Context) -> None:
    p = ctx.period
    st.title("PyIRI correction model")
    st.markdown(f"**{p.label}**: {style.fmt_hour(p.start)} to {style.fmt_hour(p.end)}, "
                f"{p.hours.size} hours. Selected hour **{style.fmt_hour(ctx.hour)}**.")
    for s in core.split_of(p):
        note = SPLIT_NOTES[s].format(years=_years(s) if s != "train" else "")
        (st.warning if s == "test" else st.info)(note)


def main() -> None:
    st.set_page_config(page_title="PyIRI correction model", layout="wide")
    for k in KEPT:                       # re-own widget values so they outlive hidden widgets
        if k in st.session_state:
            st.session_state[k] = st.session_state[k]
    try:
        core.drivers()
    except FileNotFoundError as e:
        st.error(str(e))
        return
    ctx = sidebar()
    if ctx is None:
        return
    header(ctx)
    tabs = st.tabs(["Global map", "Station", "Station skill", "Space weather"])
    for tab, view in zip(tabs, (view_map, view_station, view_skill, view_drivers)):
        with tab:
            view.render(ctx)


main()
