# Viewer app: specification

A local Streamlit app that shows what the correction model does, in four
views: a global map, a station comparison, the model's skill at every
station and the space-weather drivers.
It runs on one machine:

```bash
pip install -e ".[app]"
python -m iricoeff.app          # same as: streamlit run src/iricoeff/app/main.py
```

This document is the contract between the people building the app. The
data layer (`core.py`) and the shell (`main.py`, `style.py`) are fixed by
it; each view is built against it, and the black-box tests are written
from it, not from the code.

## Files and owners

| File | What it is | Owner |
|---|---|---|
| `src/iricoeff/app/core.py` | data layer: periods, predictions, grids, stations, drivers. No Streamlit import. | lead |
| `src/iricoeff/app/style.py` | colours, units, colour ranges, coastlines, shared figure layout | lead |
| `src/iricoeff/app/main.py` | Streamlit entry: page config, sidebar, shared state, tabs | lead |
| `src/iricoeff/app/__main__.py` | `python -m iricoeff.app` launches Streamlit | lead |
| `src/iricoeff/app/precompute.py` | warms the grid cache for the featured periods | lead |
| `src/iricoeff/app/view_map.py` | Global map tab | map builder |
| `src/iricoeff/app/view_station.py` | Station tab | station builder |
| `src/iricoeff/app/view_drivers.py` | Space weather tab | drivers builder |
| `src/iricoeff/app/geo.py` | map geometry: subsolar point, day/night line, magnetic equator. No Streamlit import. | geometry builder |
| `src/iricoeff/app/view_skill.py` | Station skill tab | skill builder |
| `tests/app/test_geo.py` | tests of `geo.py` | geometry builder |
| `tests/app/test_app_features.py` | black-box AppTest tests of the round-2 features | tester |
| `tests/app/test_core.py` | numerical tests of the data layer | lead |
| `tests/app/test_view_<name>.py` | unit tests of one view's figure builders | that view's builder |
| `tests/app/test_app_spec.py` | black-box AppTest tests from this spec | tester |

Nobody edits a file they do not own. A builder who needs a change in
`core.py`, `style.py` or `main.py` reports it to the lead instead.

## Shared rules

- **All times are UT**, whole hours, shown as `2024-05-11 06:00 UT`.
- **Units**: foF2 in MHz, hmF2 in km, F10.7 in sfu, Dst and AE in nT, Kp
  unitless. Every axis, colourbar and hover label carries its unit.
- **Values come only from `core`** (and map geometry only from `geo`). A
  view never calls `iricoeff.model` or PyIRI, reads data files itself, or
  computes a model value of its own.
- **Missing is missing.** NaN is drawn as a gap (no line, a blank map cell,
  "—" in a table), never as 0 and never interpolated.
- **Sign convention**: difference = corrected − PyIRI. Positive means the
  model raises the value. Model error = observed − predicted (as in
  `MODEL_CARD.md`).
- **The hmF2 fallback is always visible.** Wherever hmF2 is shown for an
  hour whose `hmF2_corrected` is False, the view says so in words: "hmF2
  not corrected this hour: 81-day F10.7 is X sfu, above the model's limit
  of 157 sfu" (X to one decimal). hmF2 is also uncorrected when an input
  is missing (e.g. 2011-01-02 00 UT to 2011-01-03 20 UT: the model
  reads the F10.7 of the day it uses and the day before, and 2011-01-01 has
  none, while PyIRI still runs on each day's own value). Then the 81-day mean
  may be far below the limit, and the view says instead: "hmF2 not
  corrected this hour: an input is missing." Decide between the two from
  `core.hour_summary(hour)`: the limit wording only when `f107_81 >
  core.HMF2_LIMIT`.
- **Split badge.** `main.py` shows, once above the tabs, which part of the
  data the period belongs to (from `core.split_of`): train, validation or
  test years. Test years carry the note "held out: never used to train or
  tune the model". Views do not repeat it. Years outside the dataset's
  (before 2010 with the full driver file) are "outside", never "train":
  "Outside the dataset (the dataset covers 2010 to 2024): …".
- Figures are Plotly, drawn with `st.plotly_chart(fig, width="stretch")` (`use_container_width` is deprecated),
  using Streamlit's theme (no hard-coded backgrounds), so light and dark
  mode both work.
- No view raises to the user. Every user-facing problem is an `st.info`,
  `st.warning` or `st.error` with a sentence saying what to do.

## Shared state (owned by `main.py`)

`main.py` draws the sidebar and computes a `core.Context`, passed to every
view's `render(ctx)`:

```python
@dataclass(frozen=True)
class Context:                 # in core.py, so views never import main.py
    period: core.Period        # the chosen period
    param: str                 # "foF2" or "hmF2"
    hour: pd.Timestamp         # the selected hour, inside period
```

Sidebar controls, top to bottom:

1. **Period**: a select box of `core.FEATURED` labels plus "Custom period".
2. With "Custom period": a date input (start day, 00 UT) and a number input
   for length in days (1 to 7). Invalid combinations show the
   `core.check_period` message as `st.error` and the views are not drawn.
3. **Parameter**: radio, foF2 or hmF2.
4. **Hour**: a select slider over every hour of the period, with "◀ hour"
   and "hour ▶" buttons. Changing the period keeps the hour if it is
   inside the new period, otherwise moves it to the new period's first
   hour. The buttons stop at the ends (no wrap-around, no error).

Session-state keys (tests may read them): `period_label`, `custom_start`,
`custom_days`, `param`, `hour`.

Widget keys inside the views (tests address widgets by these):

| View | Widget | Key | Values |
|---|---|---|---|
| map | layer radio | `map_layer` | `"pyiri"`, `"corrected"`, `"difference"`, `"spread"` (shown with `style.LAYERS`) |
| map | stations checkbox | `map_stations` | bool |
| map | overlays checkbox | `map_overlays` | bool, default True |
| map | animate toggle | `map_animate` | bool, default False |
| map | cell latitude select box | `map_cell_lat` | a cell-centre latitude (float) of `core.grid_axes()` |
| map | cell longitude select box | `map_cell_lon` | a cell-centre longitude (float) of `core.grid_axes()` |
| skill | years radio | `skill_years` | `"test"` (default), `"validation"` |
| skill | model radio | `skill_model` | `"seen"` (default), `"unseen"` |
| skill | readout select box | `skill_readout` | a readout name from the results file, default `"all"` |
| station | station select box | `station_code` | station code, shown as `BC840  40.0°N 105.3°W` |
| station | model radio | `station_model` | `"seen"`, `"unseen"` |

The view never sets one of these keys' values from code after its widget
exists (a widget callback, such as the map's selection callback, may set
them: callbacks run before the script). A select box whose stored value is not among its options (for
example `station_code` after the period changes) is reset before the
widget is drawn.

Every widget value above survives a run in which its widget is not drawn
(for example while a custom period is invalid): `main.py` re-assigns those
keys at the start of each run.

The page has four tabs in this order: **Global map**, **Station**,
**Station skill**, **Space weather**. All but Station skill follow the
sidebar's period and hour; Station skill follows only its parameter
(its scores cover whole years, see View 4).

## Data layer (`core.py`)

```python
MAX_DAYS = 7
GRID_STEP = 5.0                       # degrees, cell centres from ±87.5 / ±177.5

@dataclass(frozen=True)
class Period:
    start: pd.Timestamp               # first hour, inclusive
    end: pd.Timestamp                 # last hour, inclusive
    label: str
    @property
    def hours(self) -> pd.DatetimeIndex: ...

FEATURED: list[Period]                # see "Featured periods"

def driver_range() -> tuple[pd.Timestamp, pd.Timestamp]
    # first and last hour the model can predict, from the driver file
def check_period(start, days: int, label="Custom period") -> Period
    # raises ValueError with a sentence fit to show the user
def available_featured() -> list[Period]
    # FEATURED periods inside driver_range()
def split_of(period) -> list[str]     # sorted subset of {"train", "validation", "test"}

@dataclass
class Grid:
    hours: pd.DatetimeIndex           # (h,)
    lat: np.ndarray                   # (nlat,) cell centres, south to north
    lon: np.ndarray                   # (nlon,) cell centres, west to east
    values: dict                      # values[param][kind] -> (h, nlat, nlon) float
                                      # kind in "pyiri", "corrected", "difference", "spread"
    hmf2_corrected: np.ndarray        # (h,) bool, False in the fallback or NaN hours
def global_grid(period) -> Grid       # cached on disk under data/cache/app/
def color_range(grid, param, kind) -> tuple[float, float]
    # fixed over the whole period; symmetric about 0 for "difference";
    # from 0 to the period's largest spread for "spread"
def cell_index(grid, lat, lon) -> tuple[int, int]
    # (i, j) of the cell containing (lat, lon); lon in -180..180
N_NETWORKS: int                       # 5, the networks in the released ensemble

@dataclass(frozen=True)
class Station:
    code: str; lat: float; lon: float; fold: int
def stations() -> list[Station]       # the 103 admitted, sorted by code
def stations_with_obs(period, param) -> list[str]
    # codes with at least one observation of param in the period
def station_series(code, period, model_name="seen") -> pd.DataFrame
    # model_name "seen": the released ensemble; "unseen": the fold ensemble that
    # never trained on this station.
    # columns: time, foF2_obs, hmF2_obs, foF2_pyiri, foF2, hmF2_pyiri,
    #          hmF2, hmF2_corrected; one row per hour of the period
def station_scores(df) -> pd.DataFrame
    # index foF2, hmF2; columns n, rmse_pyiri, rmse_model, error_removed,
    # bias_pyiri, bias_model; NaN where n == 0
def driver_series(period, pad_hours=0) -> pd.DataFrame
    # index time; columns f107 (the daily value the model uses that hour),
    # f107_81 (trailing 81-day mean the model uses), kp, dst, ae
def hour_summary(hour) -> dict
    # kp, dst, ae, f107, f107_81, hmf2_corrected for one hour
SKILL_YEARS: dict                     # {"validation": (2014, 2017), "test": (2023, 2024)}
def skill_readouts(years) -> list[str]
    # readout names in the results file's order ("all", "2023", "quiet", ...)
def skill_table(years, param, readout, model_name="seen") -> pd.DataFrame
    # one row per admitted station, from results/<years>/per_station.csv
    # (the released evaluation, scripts/evaluate.py); columns: code, lat,
    # lon, n, rmse_pyiri, rmse_model, error_removed (1 − (rmse_model /
    # rmse_pyiri)², a share, not percent), bias_model, scored (n at least
    # 100 hours, 50 for storm readouts, as the evaluation). model_name "seen" is
    # the released ensemble, "unseen" the fold network that never saw the
    # station; "new site, ..." readouts exist only for "unseen".
def skill_summary(table) -> dict
    # scored, median_error_removed, beats_pyiri (stations where
    # rmse_model < rmse_pyiri), over scored stations; equals
    # results/<years>/summary.json
HMF2_LIMIT: float                     # 157.0, from the model manifest
```

## Featured periods

Each storm period is the split file's storm window: 24 h before the peak
to 72 h after (97 hours).

| Label | Peak (UT) | Split |
|---|---|---|
| May 2024 storm (Kp 9) | 2024-05-11 00:00 | test |
| October 2024 storm (Kp 8.7) | 2024-10-10 21:00 | test |
| September 2017 storm (Kp 8.3) | 2017-09-08 12:00 | validation |
| March 2015 St. Patrick's Day storm (Kp 7.7) | 2015-03-17 12:00 | train |
| Quiet days, December 2019 (Kp ≤ 0.7) | 2019-12-27 00:00 to 2019-12-31 00:00 | train |

The default period is the May 2024 storm.

## View 1: Global map (`view_map.py`)

Purpose: show where on Earth, and when, the model changes PyIRI.

- **Layer**: radio "PyIRI", "Corrected", "Difference (corrected − PyIRI)".
  Default "Difference".
- **Map**: a Plotly heatmap of the selected layer at `ctx.hour`, longitude
  −180..180 on x, latitude −90..90 on y, equal-angle aspect, with the
  coastlines from `style.coastlines()` drawn over it as thin lines.
  Colour scale: sequential for PyIRI and Corrected, diverging and centred
  on 0 for Difference. The range comes from `core.color_range` and is the
  same for every hour of the period, so stepping through hours compares
  like with like. PyIRI and Corrected share one range per parameter.
- **Hover**: latitude, longitude, value with unit, e.g. `40.0°N 105.0°W:
  8.31 MHz`.
- **Stations** checkbox (default on): the 103 stations as small markers;
  hover shows the code.
- **Above the map**: the hour, Kp and Dst at that hour (from
  `core.hour_summary`), and the hmF2 fallback note when it applies.
- **Below the map**: one sentence summarising the hour: the area-weighted
  global mean of the difference layer (cells weighted by cos latitude, so
  the poles do not count as much as the equator) and the largest absolute
  change, with its sign, and where, e.g. "Area-weighted mean change −1.21
  MHz; largest −4.80 MHz at 52.5°N 2.5°E." When every finite cell of the
  difference is exactly 0 (the hmF2 fallback), the sentence is instead
  "No change this hour: the corrected hmF2 equals PyIRI's." Negative
  numbers use a real minus sign "−" (U+2212) in every view's text.
- **Non-physical values are shown, not clipped.** In the May 2024 storm the
  corrected foF2 drops below 0 MHz at high southern latitudes (no
  ionosonde there; about 0.75% of cell-hours). When the shown foF2 layer
  (PyIRI or Corrected) has cells below 0 at that hour, a caption under the
  map says: "N cells show foF2 below 0 MHz, which is not physical: the
  correction extrapolates where there are no ionosondes (lowest X MHz at
  <place>)."
- An hour whose layer is all NaN shows "No values for this hour:" with the
  reason (PyIRI cannot run on a day without F10.7; the correction needs
  every input), instead of an empty map.

### Network spread layer

The released model is the mean of five networks (`core.N_NETWORKS`), each
trained from a different random start. The fourth layer, "Network spread",
is the standard deviation (population, ddof 0) of their five corrected
values in each cell and hour: where it is large the networks disagree and
the correction is least certain. It is 0 in hmF2 fallback hours (every
network returns PyIRI's value) and NaN wherever the corrected value is
NaN. Sequential colour scale from 0 to the period's largest spread
(`core.color_range(grid, param, "spread")`). The mean of the five
networks' corrected values is the corrected layer (tests check this).
With this layer the sentence under the map is "Area-weighted mean spread
X; largest X at <place>." and the zero rule reads "No spread this hour:
the corrected hmF2 equals PyIRI's for every network."

### Overlays

Checkbox "Day/night line and magnetic equator" (`map_overlays`, default
on) draws, over the heatmap and under the stations:

- the **day/night line**: where the Sun's centre is on the horizon at
  ground level at that hour (solar zenith angle 90°), from `geo`; and the
  **subsolar point** as a sun marker whose hover reads
  `Subsolar point 17.8°N 92.4°W`;
- the **magnetic equator**: where IGRF's magnetic inclination is 0 at
  300 km altitude (PyIRI's own IGRF and height), for the period's first
  hour.

Both are lines distinct from the coastlines and from each other, readable
on both colour scales and in both themes, and named in a legend below the
map ("Day/night line", "Magnetic equator (IGRF, 300 km)"). Neither line
has a jump across the plot where it wraps at ±180°.

`geo.py`:

```python
def subsolar_point(hour) -> tuple[float, float]       # (lat, lon), lon in -180..180
def terminator(hour, n=361) -> tuple[np.ndarray, np.ndarray]
    # (lon, lat) of the day/night line; NaN separates pieces split at ±180°
def dip_equator(when, step=1.0) -> tuple[np.ndarray, np.ndarray]
    # (lon, lat), lon from −180 to 180 every step degrees; lat where the
    # inclination at 300 km is 0 (cached per decimal year to 0.01)
```

### Animate

Toggle "Animate" (`map_animate`, default off). On, the map becomes a
Plotly animation over every hour of the period, played in the browser,
with a frame slider labelled with each hour (`05-11 06:00`) that starts at
the sidebar's hour, and three buttons. "▶ Play" plays from the shown hour
to the end of the period: from a fresh draw it starts at the sidebar's
hour, after moving the slider it continues from there (from the sidebar's
hour if the slider is before it), and at the last hour it plays again from
the sidebar's hour. "❚❚ Pause" stops. "⏮ From start" plays the whole
period from its first hour. Play never wraps around. Frames must change the
picture in place, with no blank between hours: the animated map draws
each cell as a bar (one Plotly bar per cell, sized in degrees, slightly
overlapping its neighbours so no seams show). Each frame recolours
the bars with a redraw (`redraw: true`; bars do not recolour without
one in plotly.js 3.7), which keeps the same 2592 bar shapes and creates no
image. A Plotly heatmap cannot do this: it is redrawn as a new image each
frame and flashes. Each frame updates the
heatmap and the day/night line and subsolar point; colour range, stations,
coastlines and the magnetic equator stay fixed. Hover in a frame shows
place and value with unit. A frame whose hour has no values is blank and
its slider label ends in "(no values)". A caption says: "The animation
plays in your browser; the hour line, notes and summary on this page
follow the sidebar's hour." Cell selection on the map is off while
animating (the cell pickers still work). If the sidebar's hour has no values, the
"No values for this hour" note is shown and the animation is still drawn
when the layer has values in some hour of the period; with none in any
hour, only the note.

### Cell time series

Under the map, a section "One cell through the period":

- Two select boxes, latitude (`map_cell_lat`) and longitude
  (`map_cell_lon`), over the grid's cell centres, shown as `52.5°N` and
  `2.5°E`. Default, set once per session: the cell of the largest absolute
  difference of the sidebar's parameter at the sidebar's hour, or the
  cell at 2.5°N 2.5°E if that hour has no finite non-zero difference
  (no values, or an hmF2 limit hour).
- The section is drawn even when the hour has no values (the map is then
  replaced by the "No values for this hour" note, but the cell's series
  over the period is still useful).
- **Clicking a cell on the map** (or dragging a box over cells with the
  box-select tool) selects it: an `on_select` callback sets the two
  pickers. A box selecting several cells picks the cell nearest the mean
  of the selected points. Clicking a station marker selects the cell
  containing that station. The selected cell is outlined on the map.
- A chart of PyIRI and corrected for `ctx.param` at that cell over the
  period, the corrected line with a band of ±1 network spread, a vertical
  marker at `ctx.hour`, gaps for NaN, hmF2 limit hours shaded as in the
  Station view, hover with `style.DECIMALS`. Its title is the cell, e.g.
  `52.5°N 2.5°E`. A caption: "Click a cell on the map, or pick one here.
  The band is ±1 standard deviation across the model's five networks."
- Values come from the period's `core.Grid` (no new model run).

## View 2: Station (`view_station.py`)

Purpose: compare observed, PyIRI and corrected at one ionosonde.

- **Station**: a select box of `core.stations()`, shown as
  `BC840  40.0°N 105.3°W`. Default the first station with observations in
  the period; if none has any, the first station.
- **Model**: radio "Released model" (`seen`) and "Model that never saw this
  station" (`unseen`), with a one-line caption explaining the second.
- **Chart**: time series over the period of observed (dots), PyIRI (line)
  and corrected (line) for `ctx.param`, with a vertical marker at
  `ctx.hour`. Gaps where values are missing. Hours where hmF2 was not
  corrected because the 81-day F10.7 is above the limit are shaded and
  labelled in the legend (label built from `core.HMF2_LIMIT`). Hours
  uncorrected for a missing input are not shaded: their corrected value
  is NaN, a gap. Hover values use `style.DECIMALS` (2 for MHz, 1 for km).
- **Scores table** under the chart from `core.station_scores`, for the
  selected parameter: hours with observations, RMSE of PyIRI, RMSE of the
  model, share of PyIRI's error removed (percent), bias of each. "—" where
  there are no observations.
- With no observations in the period: `st.info("<code> has no <param>
  observations in this period.")` and the chart still shows PyIRI and the
  model.

## View 3: Space weather (`view_drivers.py`)

Purpose: show the inputs that drive the correction.

- Four stacked panels sharing the time axis, over the period plus 24 hours
  before it (the model reads the previous day):
  1. F10.7: daily value as a step line, its trailing 81-day mean, and a
     dotted horizontal line at `core.HMF2_LIMIT` labelled "hmF2
     correction limit (81-day mean)".
  2. Kp as bars, one per 3-hour block, coloured by level (below 5, 5 to 7,
     7 and above), with a dotted line at 5 labelled "storm (Kp 5)".
  3. Dst (nT), line, with 0 marked.
  4. AE (nT), line.
- A vertical marker at `ctx.hour` on every panel, and the period's start
  marked so the 24-hour lead-in is visibly separate.
- Under the panels: a small table of the values at `ctx.hour` from
  `core.hour_summary`.

## View 4: Station skill (`view_skill.py`)

Purpose: show where the correction helps and where it does not, from the
released evaluation (`results/test/` and `results/validation/`, written
by `scripts/evaluate.py`). It reads no period or hour; the sidebar's
parameter applies.

- Controls in one row: **Years** radio "Test years (2023, 2024)" (`test`,
  default) and "Validation years (2014, 2017)" (`validation`); **Model**
  radio "Released model" (`seen`) and "Model that never saw the station"
  (`unseen`); **Hours** select box of `core.skill_readouts(years)`
  (`all` shown as "All hours"; the "new site, ..." readouts only when the
  model is `unseen`; if the stored readout is not offered, it resets to
  `all` before the widget is drawn).
- **Map**: the stations over the coastlines, the same equal-angle frame as
  the global map, each a marker coloured by the share of PyIRI's error
  removed in percent, diverging and centred on 0 (blue: the model is
  better, red: worse), colour range fixed at −50% to +50%, which holds
  about 95% of stations in every choice (values beyond are drawn at the end
  colour, the colourbar's end ticks read "≤ −50" and "≥ 50", hover shows
  the true value). Stations not
  scored (too few hours) are hollow grey markers. Hover: code, place,
  hours, RMSE of PyIRI and the model with unit, error removed in percent.
- **Sentence above the map**: "At the median station the model removes
  X% of PyIRI's error; it beats PyIRI at K of N stations scored." (X to
  one decimal, real minus sign.) With none scored: "No station has enough
  hours for this choice."
- **Table under the map**: scored stations sorted by error removed, best
  first: code, place, hours, RMSE PyIRI, RMSE model (unit in the header),
  error removed (%), bias of the model. The numbers are numeric columns so
  that clicking a header sorts them as numbers; Streamlit draws their minus
  as a hyphen and NaN as an empty cell, the one exception to the
  real-minus and "—" rules.
- Caption: "From results/<years>/per_station.csv, the released evaluation.
  These scores cover the whole years, not the sidebar's period."

## Done means

1. `python -m pytest -q` passes, with the app tests included.
2. Every row of `docs/app-test-matrix.md` has a passing test or a recorded
   manual check.
3. Two exploratory passes in a row through the running app find nothing new.
4. The numbers spot-checked by hand against `iricoeff.model.predict` match.
