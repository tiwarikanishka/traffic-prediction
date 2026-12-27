"""Feature engineering. Used identically for training and for live prediction."""
import re

import numpy as np
import pandas as pd

from .config import (CI_COL, HORIZON_STEPS, LAGS, LOC_COL, OCC_COL, ROLL_WINDOWS,
                     SHORT, SIGNALS, SPEED_COL, TARGETS, TIME_COL, VOL_COL)

TARGET_COLS = {name: f"target_{name}" for name in TARGETS}      # target_speed, target_congestion


def loc_feature_name(loc: str) -> str:
    return "loc_" + re.sub(r"\W+", "_", str(loc))


def feature_columns(locations) -> list:
    cols = [f"{SHORT[s]}_now" for s in SIGNALS]
    cols += ["hour", "minute_of_day", "dow", "is_weekend", "tod_sin", "tod_cos"]
    cols += [f"{SHORT[s]}_lag{lag}" for lag in LAGS for s in SIGNALS]
    for w in ROLL_WINDOWS:
        cols += [f"speed_roll{w}_mean", f"speed_roll{w}_std", f"vol_roll{w}_mean",
                 f"occ_roll{w}_mean", f"ci_roll{w}_mean"]
    cols += ["speed_delta5", "speed_delta15", "ci_delta5", "ci_delta15"]
    cols += [loc_feature_name(l) for l in locations]
    return cols


def make_features(df: pd.DataFrame, locations, with_target: bool = True) -> pd.DataFrame:
    """Per road segment. Lags / rolling stats only look at the PAST. Targets look 15 min ahead."""
    df = df.sort_values([LOC_COL, TIME_COL]).reset_index(drop=True).copy()
    g = df.groupby(LOC_COL)
    ts = df[TIME_COL]

    for s in SIGNALS:                                       # current readings
        df[f"{SHORT[s]}_now"] = df[s]

    mod = ts.dt.hour * 60 + ts.dt.minute                    # calendar features
    df["hour"], df["minute_of_day"] = ts.dt.hour, mod
    df["dow"] = ts.dt.dayofweek
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["tod_sin"] = np.sin(2 * np.pi * mod / 1440)
    df["tod_cos"] = np.cos(2 * np.pi * mod / 1440)

    for lag in LAGS:                                        # what it looked like 1, 2, ... 60 min ago
        for s in SIGNALS:
            df[f"{SHORT[s]}_lag{lag}"] = g[s].shift(lag)

    for w in ROLL_WINDOWS:                                  # shift(1) first: window never includes "now"
        roll = lambda col, f, w=w: g[col].transform(lambda x: getattr(x.shift(1).rolling(w), f)())
        df[f"speed_roll{w}_mean"] = roll(SPEED_COL, "mean")
        df[f"speed_roll{w}_std"] = roll(SPEED_COL, "std")
        df[f"vol_roll{w}_mean"] = roll(VOL_COL, "mean")
        df[f"occ_roll{w}_mean"] = roll(OCC_COL, "mean")
        df[f"ci_roll{w}_mean"] = roll(CI_COL, "mean")

    df["speed_delta5"] = df["speed_now"] - df["speed_lag5"]
    df["speed_delta15"] = df["speed_now"] - df["speed_lag15"]
    df["ci_delta5"] = df["ci_now"] - df["ci_lag5"]
    df["ci_delta15"] = df["ci_now"] - df["ci_lag15"]

    for loc in locations:
        df[loc_feature_name(loc)] = (df[LOC_COL] == loc).astype(int)

    feats = feature_columns(locations)
    if with_target:
        for name, col in TARGETS.items():
            df[TARGET_COLS[name]] = g[col].shift(-HORIZON_STEPS)
        return df.dropna(subset=feats + list(TARGET_COLS.values())).reset_index(drop=True)
    return df.dropna(subset=feats).reset_index(drop=True)
