# PyIRI correction model

A neural network that makes PyIRI's F2-layer peak more accurate using
space-weather indices. Give it a time and any latitude and longitude, and it
returns PyIRI's foF2 (peak plasma frequency, MHz) and hmF2 (peak height, km)
together with corrected values.

On 2023 and 2024, years held out of all training and design choices, the
model removes about 30% of PyIRI's foF2 error at the median ionosonde
(1.43 MHz down to 1.09 MHz), 37% during geomagnetic storms and 61% in the
May 2024 storm. At stations it never trained on it still removes 27%. hmF2
improves less (16%). [MODEL_CARD.md](MODEL_CARD.md) has the full scores and
the model's limits.

![How the model corrects PyIRI](figures/report_network.png)

## How it works

[PyIRI](https://github.com/victoriyaforsythe/PyIRI) (the International
Reference Ionosphere in Python) describes foF2 and hmF2 worldwide with a
fixed set of spherical-harmonic coefficients that depend on month and solar
flux. They do not respond to geomagnetic storms or to the day-to-day state
of the Sun.

The network reads the recent space weather for an hour (61 numbers: solar
flux F10.7, the geomagnetic indices Kp, Dst and AE over the past day, and
the day of the year) and outputs a correction to those coefficients. PyIRI's
own basis functions then turn the corrected coefficients into values at any
location. The network never sees a location, so a single model covers the
whole globe, including places without an ionosonde.

It was trained on hourly measurements from 103 ionosondes, 2010 to 2022,
against which PyIRI's error was computed. The released model averages 5
networks trained with different random seeds.

## Install

Python 3.11 or later.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
```

or with conda:

```bash
conda env create -f environment.yml && conda activate pyiri-correction-model
pip install --no-deps -e .
```

PyIRI is pinned to 0.1.7, the version the model was trained against; it
installs with its own coefficient files.

Check that the installation reproduces PyIRI exactly (about a minute):

```bash
python -m iricoeff.basis       # every "max relative error" must be below 1e-10
pytest                         # all tests pass (some need the data below)
```

## Get the data

The dataset (hourly labels at 103 stations, 2010 to 2024, and the hourly
indices, 1999 to 2024) is a 450 MB archive attached to this repository's
GitHub release `data-v1`. From the repository root:

```bash
gh release download data-v1 --repo RonZamir0/pyiri-correction-model
shasum -a 256 -c pyiri-correction-data-v1.tar.gz.sha256
tar -xzf pyiri-correction-data-v1.tar.gz     # creates data/labels/ and data/drivers.parquet
```

Or rebuild it from the public sources with `sh scripts/fetch_data.sh`
(several hours, mostly the ionosonde downloads, which NOAA rate-limits).
The archive is still updated, so a rebuild can differ slightly from the
snapshot; `scripts/baselines.py` reports whether it matches.

To only make predictions you need just the indices, which take seconds to
download for any years (start at least 120 days before the first hour you
predict):

```bash
python -m iricoeff.fetch_drivers --years 2023-2024 --out data/drivers.parquet
```

## Make predictions

From the shell, hourly, at one or more locations (geographic degrees,
longitude east from -180 to 180):

```bash
python -m iricoeff.model --time 2024-05-11T00 --end 2024-05-11T23 \
    --lat 40 50 --lon -105.3 14.6 [--csv out.csv]
```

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

`foF2` and `hmF2` are the corrected values; the `_pyiri` columns are PyIRI
0.1.7 as shipped. An hour with a missing index gets NaN in the corrected
columns.

One rule to know: when the 81-day mean of F10.7 is above 157 sfu (high solar
activity, beyond anything in the training years), the model returns PyIRI's
hmF2 unchanged and `hmF2_corrected` is False, because its hmF2 correction
does not extrapolate there. foF2 is always corrected. Pass
`hmf2_max_f107_81=None`, or `--no-hmf2-fallback`, to turn this off.

## Reproduce the results

Each step reads `data/`, prints what it checks and writes to `runs/`. The
first one to run builds a cache of PyIRI and the basis at every station and
hour (a few minutes, once).

1. Baselines: PyIRI and simple per-station offsets, on the validation
   years 2014 and 2017 (a few minutes). Its first lines check that your
   data match the released dataset.

   ```bash
   python scripts/baselines.py                   # -> runs/baselines/
   ```

2. Train: the 5 networks of the model, plus 15 networks that each leave
   out one fifth of the stations, used to score stations a network never
   saw. About 30 minutes on a laptop CPU; no GPU needed.

   ```bash
   python scripts/train.py                       # -> runs/train/
   python scripts/train.py --smoke --out /tmp/smoke   # a 1-minute test first
   ```

   Loss curves go to `runs/train/training_curves/`. Training stops early on
   the validation loss; the test years are never loaded.

3. Evaluate on the validation years, the released model or your own:

   ```bash
   python scripts/evaluate.py                    # models/v1 -> runs/evaluate_validation/
   python scripts/evaluate.py --models runs/train
   ```

4. Evaluate on the test years 2023 and 2024:

   ```bash
   python scripts/evaluate.py --split test       # -> runs/evaluate_test/
   ```

   The released model was scored on the test years once, after every
   choice was made; that scorecard is in `results/test/`. Use the test
   years to reproduce it or to score a finished model, never to choose
   between versions, or they stop measuring anything.

5. Package a trained model like `models/v1`:

   ```bash
   python scripts/package.py --source runs/train --out models/v2 --version 2.0 \
       --scores runs/evaluate_test/summary.json
   ```

Retraining reproduces the released weights bit for bit on the setup that
trained them (macOS on Apple silicon, Python 3.13, PyTorch 2.14). On other
hardware or library versions expect differences in the last digits of the
weights, not in the scores.

The reference outputs in `results/` are what these steps produce for the
released model:

| Folder | What | Made by |
|---|---|---|
| `results/baselines/` | PyIRI and offset baselines, validation years | `baselines.py` |
| `results/validation/` | the model, validation years | `evaluate.py` |
| `results/test/` | the model, test years (the scorecard) | `evaluate.py --split test` |
| `results/training_curves/` | loss by epoch for all 20 networks | `train.py` |

In `summary.json`, `summary[param][readout][group][model]` holds the median
and mean RMSE across stations, the median share of PyIRI's error removed,
the median bias, and `beats_<other>`, the number of stations where that
model's RMSE is lower. `group` is "seen" (stations the model trained on) or
"new site" (each station scored by the network that never saw it).
`per_station.csv` has every station's RMSE, bias and hour count.

## Repository layout

```
src/iricoeff/
  model.py           load the model and predict anywhere; the 61 inputs
  network.py         the network and its training loop
  data.py            labels, PyIRI as shipped, the basis, the cache, the test-year lock
  basis.py           PyIRI's coefficients and basis as plain arrays (verified against PyIRI)
  baselines.py       PyIRI plus fitted offsets
  scoring.py         per-station scores, summaries, storm windows, latitude bands
  splits.py          train, validation and test labels for every hour
  plots.py           loss curves
  fetch_drivers.py   download OMNI2 indices
  fetch_ionosonde.py download ionosonde labels from the NOAA mirror
  sources.py         download helpers
scripts/             baselines, train, evaluate, package, fetch_data.sh
splits/v4.json       the frozen split: years, storms, stations and their groups
models/v1/           the released model: 5 networks, 15 fold networks, manifest
results/             reference outputs (see above)
figures/             summary figures
tests/
```

## Good to know

- PyIRI's basis is in quasi-dipole latitude and magnetic local time, not
  geographic latitude and UT, so the basis at a station changes with the
  hour. `basis.py` explains how the correction plugs into it.
- In the raw ionosonde files a missing value is `0.000`, not NaN; the
  fetcher masks it. Autoscaled outliers such as foF2 = 110 MHz occur in
  about 0.2% of records; the loader keeps foF2 1 to 20 MHz and hmF2 150 to
  600 km.
- Never split hourly ionosonde data at random: neighbouring hours are
  nearly identical, so a random split overstates skill. This repository
  splits by year and, for new sites, by station group.

## Credits

Ionosonde data: the Global Ionospheric Radio Observatory (GIRO, Lowell
DIDBase), through the NOAA NCEI mirror, and each station's data provider.
GIRO asks that the provider of each station be acknowledged. Indices: NASA
GSFC OMNIWeb (OMNI2). Background model: PyIRI 0.1.7 (Forsythe et al.).
