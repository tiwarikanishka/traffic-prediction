"""Run: python -m pytest tests -q   (or python tests/test_features.py)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import (CI_COL, HORIZON_STEPS, LOC_COL, OCC_COL, SPEED_COL, TIME_COL, VOL_COL)
from src.features import make_features


def _toy(n=200):
    ts = pd.date_range("2026-11-01", periods=n, freq="1min")
    a = np.arange(n, dtype=float)
    return pd.DataFrame({TIME_COL: ts, LOC_COL: "A", SPEED_COL: a + 100, VOL_COL: a,
                         OCC_COL: a % 90, CI_COL: (a % 90) / 100})


def test_target_is_speed_15_minutes_later():
    f = make_features(_toy(), ["A"])
    assert (f["target_speed"] == f[SPEED_COL] + HORIZON_STEPS).all()


def test_no_future_leakage_in_features():
    """Changing a FUTURE value must not change features of earlier rows."""
    a, b = _toy(), _toy()
    cutoff = 150
    b.loc[cutoff:, [SPEED_COL, VOL_COL, OCC_COL, CI_COL]] = 9999
    fa, fb = make_features(a, ["A"], with_target=False), make_features(b, ["A"], with_target=False)
    t0 = a[TIME_COL].iloc[cutoff]
    pd.testing.assert_frame_equal(fa[fa[TIME_COL] < t0].reset_index(drop=True),
                                  fb[fb[TIME_COL] < t0].reset_index(drop=True))


def test_rolling_excludes_current_row():
    f = make_features(_toy(), ["A"])
    assert (f["speed_roll5_mean"] < f["speed_now"]).all()     # window = previous 5 only


def test_features_do_not_cross_segments():
    a = _toy(); b = _toy(); b[LOC_COL] = "B"
    both = pd.concat([a, b], ignore_index=True)
    f = make_features(both, ["A", "B"])
    assert f.groupby(LOC_COL).size().nunique() == 1


if __name__ == "__main__":
    test_target_is_speed_15_minutes_later(); test_no_future_leakage_in_features()
    test_rolling_excludes_current_row(); test_features_do_not_cross_segments()
    print("all feature tests passed")
