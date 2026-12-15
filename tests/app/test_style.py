"""Shared style: colour scales survive Streamlit's chart theme."""
import re

import pytest
from plotly import colors

from iricoeff.app import style

PLACEHOLDER = re.compile(r"#0000[0-9a-f]{2}")     # Streamlit theme placeholders, #000001..#000040


def stops(scale):
    return scale if isinstance(scale, list) else colors.get_colorscale(scale)


@pytest.mark.parametrize("scale", [style.SEQUENTIAL, style.DIVERGING, style.SPREAD_SCALE,
                                   style.SKILL_SCALE])
def test_no_colour_scale_uses_a_streamlit_placeholder(scale):
    assert not [c for _, c in stops(scale) if PLACEHOLDER.fullmatch(c.lower())]


def test_spread_scale_is_magma_apart_from_the_nudged_black():
    ref = colors.get_colorscale("Magma")
    got = style.SPREAD_SCALE
    assert [p for p, _ in got] == [p for p, _ in ref]
    assert got[0][1] == "#010004" and ref[0][1] == "#000004"
    assert [c for _, c in got[1:]] == [c for _, c in ref[1:]]


@pytest.mark.parametrize("const", ["OBSERVED", "PYIRI", "CORRECTED", "ACCENT", "MUTED", "UNSCORED",
                                   "TERMINATOR", "DIP_EQUATOR", "DIP_EQUATOR_ON_SPREAD", "SUN",
                                   "SELECTED"])
def test_no_single_colour_is_a_placeholder(const):
    assert not PLACEHOLDER.fullmatch(getattr(style, const).lower())


def test_places_that_round_to_zero_or_the_dateline_have_no_letter():
    assert style.fmt_lat(-0.0497) == "0.0°" and style.fmt_lat(0.04) == "0.0°"
    assert style.fmt_lat(-0.05001) == "0.1°S" and style.fmt_lat(40) == "40.0°N"
    assert style.fmt_lon(0.03) == "0.0°" and style.fmt_lon(-179.97) == "180.0°"
    assert style.fmt_lon(179.94) == "179.9°E" and style.fmt_lon(-105.3) == "105.3°W"
