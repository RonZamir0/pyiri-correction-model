"""Regression tests for the page shell (main.py), from the final review."""
import datetime as dt
import os

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from iricoeff.app import core

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MAIN = os.path.join(ROOT, "src", "iricoeff", "app", "main.py")
needs_drivers = pytest.mark.skipif(
    not os.path.exists(os.path.join(ROOT, "data", "drivers.parquet")),
    reason="data/drivers.parquet not present")


def run(at):
    at.run()
    assert not at.exception, at.exception
    return at


@pytest.fixture
def app():
    return run(AppTest.from_file(MAIN, default_timeout=120))


@needs_drivers
def test_state_survives_an_invalid_custom_period(app):
    """Widgets not drawn while the period is invalid keep their values."""
    may = core.FEATURED[0]
    hour = pd.Timestamp("2024-05-11 12:00")
    app.select_slider(key="hour").set_value(hour)
    app.radio(key="map_layer").set_value("pyiri")
    run(app)
    app.selectbox(key="period_label").set_value("Custom period")
    run(app)
    _, last = core.driver_range()
    app.date_input(key="custom_start").set_value(last.date())
    app.number_input(key="custom_days").set_value(3)
    run(app)
    assert app.error                                       # invalid: past the end
    app.date_input(key="custom_start").set_value(dt.date(2024, 5, 10))
    run(app)
    assert not app.error
    assert app.session_state.hour == hour                  # inside the new period: kept
    assert app.session_state.map_layer == "pyiri"
    assert app.session_state.custom_days == 3
    assert may.start <= hour <= may.end


@needs_drivers
def test_custom_period_default_fits_a_short_driver_file(tmp_path, monkeypatch):
    """A driver file ending before May 2024 must not crash the custom period."""
    d = pd.read_parquet(core.paths["drivers"])
    short = tmp_path / "drivers.parquet"
    d[d.datetime < "2021-01-01"].to_parquet(short)
    monkeypatch.setitem(core.paths, "drivers", str(short))
    monkeypatch.setitem(core.paths, "cache", str(tmp_path / "cache"))
    core.clear_caches()
    try:
        at = run(AppTest.from_file(MAIN, default_timeout=120))
        at.selectbox(key="period_label").set_value("Custom period")
        run(at)
        _, last = core.driver_range()
        assert at.session_state.custom_start <= last.date()
        assert not at.error
    finally:
        core.clear_caches()


@needs_drivers
def test_years_before_the_dataset_are_not_called_training(app):
    first, _ = core.driver_range()
    if first.year >= 2010:
        pytest.skip("driver file starts in the dataset years")
    app.selectbox(key="period_label").set_value("Custom period")
    run(app)
    app.date_input(key="custom_start").set_value(dt.date(2005, 3, 1))
    app.number_input(key="custom_days").set_value(2)
    run(app)
    notes = " ".join(e.value for e in list(app.info) + list(app.warning))
    assert "Outside the dataset" in notes and "Training years" not in notes
