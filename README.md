# PyIRI correction model

A neural network that makes PyIRI's F2-layer peak more accurate using
space-weather indices. Give it a time and any latitude and longitude, and it
returns PyIRI's foF2 (peak plasma frequency, MHz) and hmF2 (peak height, km)
together with corrected values.

On 2023 and 2024, years held out of all training and design choices, the
model lowers PyIRI's foF2 error at the median ionosonde from 1.43 MHz to
1.09 MHz RMSE, removing about 30% of PyIRI's mean squared error. It removes
37% during geomagnetic storms, 61% in the May 2024 storm and 27% at
stations it never trained on. hmF2 improves less (16%).
[MODEL_CARD.md](MODEL_CARD.md) has the full scores and the model's limits.

![How the model corrects PyIRI](figures/report_network.png)

## How it works

[PyIRI](https://github.com/victoriyaforsythe/PyIRI) (the International
Reference Ionosphere in Python) describes foF2 and hmF2 worldwide with a
fixed set of spherical-harmonic coefficients that depend on month and solar
flux. They do not respond to geomagnetic storms or to the day-to-day state
of the Sun.

For each hour, the network reads 61 numbers describing recent space
weather: the solar flux F10.7 (today, yesterday and its 81-day mean), the
geomagnetic indices Kp, Dst and AE over the past day, and the day of the
year. It outputs a correction to PyIRI's coefficients, and PyIRI's own
basis functions turn the corrected coefficients into values at any
location. The network never sees a location, so a single model covers the
whole globe, including places without an ionosonde.

It was trained on hourly foF2 and hmF2 from 103 ionosondes over 2010 to
2022, with 2014 and 2017 kept aside for validation. The released model
averages 5 networks trained with different random seeds.

## Install

Requires Python 3.11 or later and runs on macOS, Linux and Windows. The
download commands also need `curl`, which comes with macOS, Windows 10 and
later, and most Linux distributions.

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[test]"
```

On Debian and Ubuntu, `python3 -m venv` needs the `python3-venv` package
first (`sudo apt install python3-venv`).

On Windows (PowerShell):

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[test]"
```

If PowerShell refuses to run `Activate.ps1`, allow scripts for this window
first with `Set-ExecutionPolicy -Scope Process RemoteSigned`.

Or with conda:

```bash
conda env create -f environment.yml
conda activate pyiri-correction-model
pip install --no-deps -e .
```

Install with `-e` (editable), as above: the package finds the model,
the split file and the data in this repository folder, so a plain
`pip install .` would leave it unable to find them.

PyIRI is pinned to 0.1.7, the version the model was trained against. It
installs with its own coefficient files.

To check the installation (under a minute):

```bash
python -m iricoeff.basis    # every "max relative error" must be below 1e-10
pytest                      # two tests are skipped until the data below is present
```

The first command confirms that this package reproduces PyIRI's own
output to machine precision.

The commands below work in any of these shells, except the checksum
check, which has separate Linux and Windows versions.

## Get the data

The dataset holds every ionosonde sounding at the 103 stations from 2010 to
2024, and the hourly space-weather indices from 1999 to 2024. It is a
450 MB archive attached to this repository's GitHub release `data-v1`.
From the repository root, download it with the
[GitHub CLI](https://cli.github.com/) (or from the release page), check it
and unpack it:

```bash
gh release download data-v1 --repo RonZamir0/pyiri-correction-model
shasum -a 256 -c pyiri-correction-data-v1.tar.gz.sha256
tar -xzf pyiri-correction-data-v1.tar.gz    # creates data/labels/ and data/drivers.parquet
```

On Linux, if `shasum` is missing, use
`sha256sum -c pyiri-correction-data-v1.tar.gz.sha256` instead.

On Windows, check the archive in PowerShell instead of with `shasum`. This
prints `True` when the checksum matches:

```powershell
(Get-FileHash pyiri-correction-data-v1.tar.gz).Hash -eq (Get-Content pyiri-correction-data-v1.tar.gz.sha256).Split()[0]
```

`tar` is built into Windows 10 and later. GNU tar (Linux, Git Bash) prints
an "Ignoring unknown extended header keyword" warning for each file,
because the archive was made on macOS. The warnings are harmless.

You can also rebuild the dataset from its public sources with
`python scripts/fetch_data.py`. This takes several hours, mostly for the
ionosonde downloads, which NOAA rate-limits. The script skips files it has
already fetched, so it can be stopped and restarted. NOAA's archive is
still being updated, so a rebuild can differ slightly from the snapshot;
`scripts/baselines.py` reports whether your data match it.

To make predictions only, you need just the indices, which download in
seconds. Start at least 120 days before the first hour you want to
predict:

```bash
python -m iricoeff.fetch_drivers --years 2023-2024 --out data/drivers.parquet
```

## Make predictions

From the command line, for every hour in a range and at one or more
locations (geographic degrees, longitude east from -180 to 180):

```bash
python -m iricoeff.model --time 2024-05-11T00 --end 2024-05-11T23 --lat 40 50 --lon -105.3 14.6
```

This prints a table. Add `--csv out.csv` to save it instead, and see
`python -m iricoeff.model --help` for the other options. Latitudes run
from -90 to 90 and longitudes from -180 to 180; write 200 degrees east as
-160.

From Python:

```python
import pandas as pd
from iricoeff import model

ens = model.load("models/v1")                 # checks the weights against the manifest
drivers = model.read_drivers("data/drivers.parquet")
out = model.predict(ens, pd.date_range("2024-05-11", periods=24, freq="h"),
                    lat=[40.0, 50.0], lon=[-105.3, 14.6], drivers=drivers)
# columns: time, lat, lon, foF2_pyiri, foF2, hmF2_pyiri, hmF2, hmF2_corrected
```

`foF2` and `hmF2` are the corrected values, and the `_pyiri` columns are
PyIRI 0.1.7 as shipped. If an index is missing for an hour, that hour's
corrected values are NaN. If the day's own F10.7 is missing, PyIRI cannot
run either and its columns are NaN too; this happens on 4 days from 2010
to 2024.

One rule to know: when the 81-day mean of F10.7 is above 157 sfu (high
solar activity, beyond anything in the training years), the model returns
PyIRI's hmF2 unchanged and sets `hmF2_corrected` to False, because its hmF2
correction does not extrapolate there. foF2 is always corrected. To turn
this off, pass `hmf2_max_f107_81=None` in Python or `--no-hmf2-fallback` on
the command line.

## Explore in the viewer

A local app shows the model in four views:

- a global map of PyIRI, the corrected values, their difference and the
  spread of the ensemble's five networks for any hour, with the day/night
  line and the magnetic equator, an animation through the period, and
  the time series of any cell you click;
- observed, PyIRI and corrected at any of the 103 ionosondes;
- each station's skill in the released evaluation (`results/`);
- the space-weather indices the model reads.

It opens on the May 2024 storm, has four more featured periods, and
accepts any period of up to 7 days the driver file covers.

```bash
pip install -e ".[app]"
python -m iricoeff.app               # opens http://localhost:8501
python -m iricoeff.app.precompute    # optional: build the featured maps ahead (about 10 s each)
```

It needs `data/drivers.parquet`, and `data/labels/` for observations at
the stations. Each new period's global map takes about 10 seconds once and
is then cached under `data/cache/app/`. `docs/app-spec.md` describes what
each view shows.

## Reproduce the results

Each step reads `data/`, prints the checks it makes and writes its output
to `runs/`. The first step you run also builds a cache of PyIRI and its
basis at every station and hour, which takes a few minutes once.

1. **Baselines.** Scores PyIRI and simple per-station offsets on the
   validation years 2014 and 2017 (a few minutes). Its first lines check
   that your data match the released dataset.

   ```bash
   python scripts/baselines.py                       # -> runs/baselines/
   ```

2. **Train.** Trains the 5 networks of the model, plus 15 networks that
   each leave out one fifth of the stations; those are used to score
   stations a network never saw. This takes about 30 minutes on a laptop
   CPU, and no GPU is needed. The smoke test trains 2 networks for 3 epochs
   in under a minute, to check the setup first.

   ```bash
   python scripts/train.py --smoke --out runs/smoke   # quick check
   python scripts/train.py                            # -> runs/train/
   ```

   A smoke run trains too few networks to evaluate; `evaluate.py` needs
   a full run.

   Training stops early on the validation loss, and the test years are
   never loaded. Loss curves go to `runs/train/training_curves/`.

3. **Evaluate on the validation years**, for the released model or one you
   trained:

   ```bash
   python scripts/evaluate.py                         # models/v1 -> runs/evaluate_validation/
   python scripts/evaluate.py --models runs/train
   ```

4. **Evaluate on the test years** 2023 and 2024:

   ```bash
   python scripts/evaluate.py --split test            # -> runs/evaluate_test/
   ```

   The released model was scored on the test years once, after every
   design choice had been made; that scorecard is in `results/test/`. Use
   the test years only to reproduce it or to score a finished model, never
   to choose between versions, or they stop being an independent test.

5. **Package** a trained model as a release folder like `models/v1`. The
   script will not write over an existing release unless you pass
   `--force`.

   ```bash
   python scripts/package.py --source runs/train --out models/v2 --version 2.0 --scores runs/evaluate_test/summary.json --snapshot pyiri-correction-data-v1.tar.gz
   ```

   `--snapshot` records the data archive's name and sha256 in the
   manifest, as `models/v1` does; point it at the archive you downloaded.

Retraining reproduces the released weights bit for bit on the machine that
trained them (macOS on Apple silicon, Python 3.13, PyTorch 2.14). On other
hardware or library versions, expect the weights and scores to differ in
their last digits. For example, evaluating the released model on Windows
(x86, PyTorch 2.15) reproduces the scores in `results/` to within 0.002%.

The reference outputs in `results/` are what these steps produce for the
released model:

| Folder | Contents | Made by |
|---|---|---|
| `results/baselines/` | PyIRI and offset baselines, validation years | `baselines.py` |
| `results/validation/` | the model, validation years | `evaluate.py` |
| `results/test/` | the model, test years (the scorecard) | `evaluate.py --split test` |
| `results/training_curves/` | loss by epoch for all 20 networks | `train.py` |

In each `summary.json`, `summary[param][readout][group][model]` holds:

- the median and mean RMSE across stations,
- the median share of PyIRI's mean squared error removed,
- the median bias (observed minus predicted),
- `beats_<other>`: the number of stations where this model's RMSE is lower
  than `<other>`'s.

`group` is "seen" (stations the model trained on) or "new site" (each
station scored by the network that never saw it). `per_station.csv` has
every station's RMSE, bias and hour count.

## Repository layout

```
src/iricoeff/
  model.py            load the model and predict anywhere; the 61 inputs
  network.py          the network and its training loop
  data.py             labels, PyIRI as shipped, the basis, the cache, the test-year lock
  basis.py            PyIRI's coefficients and basis as plain arrays (verified against PyIRI)
  baselines.py        PyIRI plus fitted offsets
  scoring.py          per-station scores, summaries, storm windows, latitude bands
  splits.py           train, validation and test labels for every hour
  plots.py            loss curves
  fetch_drivers.py    download the OMNI2 indices
  fetch_ionosonde.py  download ionosonde soundings from the NOAA mirror
  sources.py          download helpers
  app/                the viewer (python -m iricoeff.app); docs/app-spec.md
scripts/              baselines.py, train.py, evaluate.py, package.py, fetch_data.py
splits/v4.json        the frozen split: years, storms, stations and their groups
models/v1/            the released model: 5 networks, 15 fold networks, manifest
results/              reference outputs (see above)
figures/              summary figures
docs/                 the viewer's specification and test matrix
tests/
```

## Good to know

- PyIRI's basis is in quasi-dipole latitude and magnetic local time, not
  geographic latitude and UT, so the basis at a station changes with the
  hour. `basis.py` explains how the correction plugs into it.
- In the raw ionosonde files a missing value is written as `0.000`, not
  NaN; the fetcher masks it. Autoscaled outliers such as foF2 = 110 MHz
  also occur, so the loader keeps only foF2 from 1 to 20 MHz and hmF2 from
  150 to 600 km. In the released dataset that drops 0.07% of foF2 values
  and 0.5% of hmF2 values.
- Never split hourly ionosonde data at random: neighbouring hours are
  nearly identical, so a random split overstates skill. This repository
  splits by year and, for new sites, by station group.

## Credits

Ionosonde data: the Global Ionospheric Radio Observatory (GIRO, Lowell
DIDBase), through the NOAA NCEI mirror, and each station's data provider.
GIRO asks that the provider of each station be acknowledged. Indices: NASA
GSFC OMNIWeb (OMNI2). Background model: PyIRI 0.1.7 (Forsythe et al.).

The ionosonde data are licensed CC BY-NC-SA 4.0
(https://creativecommons.org/licenses/by-nc-sa/4.0/) under the GIRO Rules of
the Road. The data archive in the `data-v1` release contains that data
filtered and converted to parquet; it is shared under the same license.
Please acknowledge each station's data provider.
