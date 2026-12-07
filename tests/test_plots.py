"""Training-curve figures draw for one panel and for several."""
import numpy as np
import pandas as pd

from iricoeff.plots import plot_training


def curve(n=6):
    e = np.arange(n)
    return pd.DataFrame({"epoch": e, "train_pooled": 2 - 0.1 * e, "val": 2 - 0.05 * e})


def test_one_and_many_panels(tmp_path):
    for n in (1, 3):
        out = tmp_path / f"p{n}.png"
        plot_training({f"seed {i}": curve() for i in range(n)},
                      "a long two-line title, as train.py writes for the model\n"
                      "trained 2010 to 2022 less 2014 and 2017", str(out))
        assert out.stat().st_size > 1000
