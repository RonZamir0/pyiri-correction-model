# Viewer app: test matrix

Every row needs a passing automated test (file and test name in the last
column) or, for rows marked *manual*, a check recorded in the exploratory
pass log. See `docs/app-spec.md` for the behaviour each row checks.

Test files: `tests/app/test_core.py` (C), `tests/app/test_view_map.py` (M),
`tests/app/test_view_station.py` (S), `tests/app/test_view_drivers.py` (D),
`tests/app/test_app_spec.py` (A, black-box through AppTest). Round 2:
`tests/app/test_geo.py` (G), `tests/app/test_view_skill.py` (K),
`tests/app/test_app_features.py` (F, black-box through AppTest); new C and
M rows go in the existing files.

## Data layer

| # | Case | Expect | Test |
|---|---|---|---|
| C1 | grid values at cell centres | equal `model.predict` at the same points, both kinds | C |
| C2 | difference layer | exactly corrected − pyiri, NaN where either is NaN | C |
| C3 | grid axes | lat ±87.5 step 5 south→north, lon ±177.5 step 5 west→east | C |
| C4 | hmF2 fallback hours (May 2024) | `hmf2_corrected` False, hmF2 difference 0 | C |
| C5 | hmF2 below the limit (Dec 2019) | `hmf2_corrected` True | C |
| C6 | missing-F10.7 day (2011-01-01) | PyIRI NaN that day, never flagged corrected | C |
| C7 | disk cache | read back from disk after clearing memory, identical arrays; a driver file changed while running is reread and rekeyed; the hmF2 limit is in the key | C |
| C8 | colour range | same for every hour, covers every finite value, symmetric for difference, PyIRI and corrected share it | C |
| C9 | `check_period` | rejects 0 or 8 days, non-integer days, start before / end after `driver_range`; accepts 1 and 7 days at the range edges | C |
| C10 | `driver_range` | first hour = driver start + 120 days; last = driver end | C |
| C11 | featured periods | 97 hours each storm, labels unique, May 2024 first | C |
| C12 | `split_of` | 2024 → test, 2017 → validation, 2016-12-31..2017-01-02 → train + validation, 2005 → outside | C |
| C13 | `station_series` (seen) | model columns equal `model.predict` at the station | C |
| C14 | `station_series` (unseen) | uses fold `k` of the station; differs from seen | C |
| C15 | observed labels | equal `data.load_labels` medians, test years not blanked, screened station-years blanked | C |
| C16 | period across a year boundary | observations from both years, continuous hourly index | C |
| C17 | `station_scores` | RMSE, error removed, bias by hand on a small frame; NaN for n = 0 | C |
| C18 | `driver_series` | f107 and f107_81 equal the model's own inputs (`model.features`) | C |
| C19 | `hour_summary` | matches `driver_series` at that hour | C |
| C20 | `stations()` | 103, sorted, positions equal the split file | C |
| C21 | `stations_with_obs` | subset of `stations()`, every one has an observation | C |

## Shell and state

| # | Case | Expect | Test |
|---|---|---|---|
| A1 | first load | no exception, May 2024 storm, foF2, first hour, three tabs in order | A |
| A2 | each featured period | renders with no exception or `st.error` | A |
| A3 | custom period valid (1 and 7 days) | renders | A |
| A4 | custom period invalid (start outside range) | one `st.error` with the message, no views | A |
| A5 | switch period, hour inside new period | hour kept | A |
| A6 | switch period, hour outside | hour = new first hour | A |
| A7 | ◀ at first hour, ▶ at last hour | no change, no error | A |
| A8 | ▶ then ◀ | back to the same hour | A |
| A9 | switch parameter | every view follows; hour and period kept | A |
| A10 | split badge | test note on 2024, validation on 2017, train on 2015 | A |
| A11 | rapid changes (10 slider moves) | no exception, final state matches the last move | A |
| A13 | invalid custom period, then valid | hour, layer and custom length kept; a short driver file never crashes the custom default; 2005 says "Outside the dataset" | `tests/app/test_shell.py` |
| A12 | `python -m iricoeff.app --help`-free launch | the module starts Streamlit on main.py | manual |

## Global map

| # | Case | Expect | Test |
|---|---|---|---|
| M1 | each layer × each parameter | one heatmap, correct units in colourbar title | M |
| M2 | colour scale | sequential for PyIRI/corrected, diverging centred on 0 for difference | M |
| M3 | fixed range | zmin/zmax equal `core.color_range` at any hour | M |
| M4 | coastlines | present, inside ±180 / ±90 | M |
| M5 | stations toggle | 103 markers when on, none when off | M |
| M6 | hover | lat/lon with N/S/E/W and the value with unit | M |
| M7 | hmF2 fallback hour | note shown with the 81-day F10.7 value | M + A |
| M8 | all-NaN hour (2011-01-01) | "No values for this hour" with the reason, no empty map | M + A |
| M9 | summary sentence | cos(lat)-weighted mean and largest absolute change equal numpy on the layer | M + A |
| M13 | hmF2 uncorrected for a missing input (2011-01-02 05 UT, PyIRI layer) | "an input is missing" note, never the limit wording | M + A |
| M12 | foF2 below 0 (May 2024, corrected, southern polar hours) | caption with the count, lowest value and place; values not clipped | M + A |
| M10 | dateline and poles | cells at ±177.5 and ±87.5 drawn, no wrap artefact | manual |
| M11 | light and dark theme | readable in both | manual |

## Station

| # | Case | Expect | Test |
|---|---|---|---|
| S1 | default station | first with observations in the period | S + A |
| S2 | three traces | observed (markers), PyIRI, corrected, right colours and names | S |
| S3 | gaps | NaN stays a gap, no zeros, no interpolation (`connectgaps` False) | S |
| S4 | hour marker | at `ctx.hour` | S |
| S5 | unseen model | caption shown, values from `station_series(..., "unseen")` | S + A |
| S6 | no observations | `st.info` with the station code and parameter; model lines still drawn | S + A |
| S7 | scores table | matches `core.station_scores`; "—" for n = 0; percent formatting | S |
| S8 | hmF2 fallback hours | shaded and named in the legend | S |
| S9 | station near the dateline / high latitude | labels with correct hemisphere letters | S |
| S10 | foF2 only station on hmF2 | info message, no crash | S + A |
| S11 | missing-input hours (2011-01-02) on hmF2 | not shaded, no limit wording; limit hours (May 2024) shaded, legend label uses `core.HMF2_LIMIT` | S + A |

## Space weather

| # | Case | Expect | Test |
|---|---|---|---|
| D1 | four panels, shared x axis | order F10.7, Kp, Dst, AE, units on each | D |
| D2 | time span | period plus 24 h before | D |
| D3 | hmF2 limit line | at `core.HMF2_LIMIT`, labelled | D |
| D4 | Kp bars | one per 3-hour block, three colour levels, storm line at 5 | D |
| D5 | hour marker and period start | on every panel | D |
| D6 | values table | equals `core.hour_summary` | D + A |
| D7 | missing values | gaps, not zeros | D |

## Round 2: spread, overlays, animation, cell series, skill

| # | Case | Expect | Test |
|---|---|---|---|
| C22 | spread layer | the mean of the five networks' corrected values equals the corrected layer; spread equals their std (ddof 0) at sample cells, recomputed independently, also across a month and year boundary | C |
| C23 | spread edge hours | 0 in hmF2 limit hours (May 2024), NaN wherever corrected is NaN (2011-01-01), never negative | C |
| C24 | `cell_index` | cell centres map to themselves; edges, ±180°, ±90° and station coordinates land in the containing cell | C |
| C25 | `skill_table` | rows equal `per_station.csv` for both years, both models; error_removed = 1 − (rmse_model / rmse_pyiri)²; `scored` uses 100 hours (50 for storm readouts) | C |
| C26 | `skill_summary` | scored, median error removed and beats-PyIRI equal `summary.json` for every readout, both years, both models, both parameters | C |
| C27 | `color_range` for spread | from 0 to the period's largest spread | C |
| G1 | `subsolar_point` | equals PyIRI's `subsolar_point`; near 23.4°N at the June solstice, near 0° at an equinox; longitude near 0° at 12 UT (within the equation of time) | G |
| G2 | `terminator` | every point has solar zenith 90° ± 0.5° by PyIRI's `solar_zenith`; works at the equinoxes (subsolar latitude near 0) | G |
| G3 | wrap at ±180° | no segment between consecutive finite points spans more than 180° of longitude | G |
| G4 | `dip_equator` | inclination at its points within 0.5° of 0 by PyIRI's IGRF at 300 km; covers −180..180; latitudes within ±15°; changes between years | G |
| M14 | spread layer | sequential scale from 0, colourbar title with unit, sentence says spread, zero-spread sentence in hmF2 limit hours | M + F |
| M15 | overlays | day/night line, subsolar point and magnetic equator traces present with the checkbox, absent without; legend names; subsolar hover | M + F |
| M16 | animation | one frame per hour of the period, slider labels per hour, starts at the sidebar hour, Play runs to the end without wrapping and From start plays the whole period, "(no values)" labels for empty hours, fixed colour range, frames move the day/night line | M |
| M17 | selection callback | a clicked cell sets the pickers to it; a box picks the cell nearest the mean; a station point picks its cell; empty selection changes nothing | M |
| M18 | cell chart | PyIRI and corrected lines, ±1 spread band, hour marker, gaps for NaN, hmF2 limit shading, title is the cell | M |
| M19 | default cell | largest absolute difference at the hour; 2.5°N 2.5°E when the hour has none | M + F |
| M20 | selected cell outline | drawn on the static map at the picked cell | M |
| K1 | skill controls | defaults test / seen / all; "new site, ..." readouts only for unseen; a stored readout not offered resets to all | K + F |
| K2 | skill map | colour = error removed %, range −50..50 centred 0, end ticks ≤ −50 and ≥ 50, unscored hollow grey, hover with code, hours, both RMSEs, percent | K |
| K3 | skill sentence | X and K and N equal `summary.json`; "No station has enough hours" when none scored | K + F |
| K4 | skill table | scored stations only, best first, numeric columns that sort as numbers, units in headers | K |
| F1 | four tabs | Global map, Station, Station skill, Space weather, in that order | F |
| F2 | round-2 widget state | `map_layer` spread, `map_overlays`, `map_animate`, the cell pickers and the three skill widgets survive an invalid custom period | F |
| F3 | skill tab ignores the period | its sentence is the same for every period | F |
| F4 | map selection is on | the static map chart is drawn with points and box selection and a callback | M (AppTest) |

## Exploratory (manual, in the browser)

| # | Case |
|---|---|
| E1 | Every control used once per tab, in both parameters, in a featured storm and the quiet period |
| E2 | Labels never overlap or clip at the default window size and at 1280 × 800 |
| E3 | First load time and per-hour step time feel acceptable (record them) |
| E4 | Text reads correctly: units, signs, UT, hemisphere letters, no "nan" printed anywhere |
| E5 | Clicking and box-selecting a cell on the map updates the pickers and the chart |
| E6 | The animation plays and pauses, starts at the sidebar hour, and stays smooth for a 7-day period |
| E7 | Overlays readable on both colour scales and in both themes; no line jumps across the map |
| E8 | Skill map readable in both themes; hollow unscored markers visible |
