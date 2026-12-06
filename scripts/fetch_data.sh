#!/bin/sh
# Rebuild the dataset from its public sources instead of downloading the
# snapshot: the space-weather indices from NASA OMNI2 (seconds) and the
# ionosonde labels from the NOAA mirror of GIRO (several hours; NOAA
# throttles bursts, so one station at a time). Finished station-years are
# skipped, so it is safe to stop and rerun.
#
#   sh scripts/fetch_data.sh
#
# The archive is still being updated, so a rebuild may differ slightly from
# the snapshot the model was trained on; scripts/baselines.py reports
# whether the data match.
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH=src
mkdir -p data/labels
python3 -m iricoeff.fetch_drivers --years 1999-2024 --out data/drivers.parquet
python3 -c "
import json
s = json.load(open('splits/v4.json'))['station']['stations']
print('\n'.join(sorted(c for c, v in s.items() if v['admitted'])))" | while read code; do
    for try in 1 2 3; do
        if python3 -m iricoeff.fetch_ionosonde --stations "$code" --parallel 4 \
               --out data/labels; then
            break
        fi
        echo "$code: try $try failed, pausing"
        sleep $((300 * try))
    done
done
echo "done: data/labels and data/drivers.parquet"
