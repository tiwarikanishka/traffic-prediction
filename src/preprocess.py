"""Cleaning: parse, validate, de-duplicate, put each road segment on a regular 1-minute grid."""
import numpy as np
import pandas as pd

from .config import (CI_COL, FREQ, HORIZON_STEPS, INTERP_LIMIT, LOC_COL, OCC_COL,
                     PROVIDED_TARGET_COL, SIGNALS, SPEED_COL, TIME_COL, VOL_COL)

STEP = pd.Timedelta(FREQ) * HORIZON_STEPS


def parse_time(s: pd.Series) -> pd.Series:
    """'2026-11-01 00:00:00 IST' -> naive local datetime (the data is all in IST)."""
    s = s.astype("string").str.replace(r"\s*(IST|UTC|GMT)$", "", regex=True)
    return pd.to_datetime(s, errors="coerce")


def clean(raw: pd.DataFrame):
    report = {"rows_raw": int(len(raw))}
    if "source" in raw.columns:
        report["data_source"] = sorted(map(str, raw["source"].dropna().unique()))
    df = raw.copy()

    df[TIME_COL] = parse_time(df[TIME_COL])
    before = len(df)
    df = df.dropna(subset=[TIME_COL, LOC_COL])
    report["dropped_bad_timestamp_or_segment"] = int(before - len(df))

    for c in SIGNALS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # physically impossible values -> NaN
    bad = {
        SPEED_COL: (df[SPEED_COL] <= 0) | (df[SPEED_COL] > 200),
        VOL_COL: df[VOL_COL] < 0,
        OCC_COL: (df[OCC_COL] < 0) | (df[OCC_COL] > 100),
        CI_COL: (df[CI_COL] < 0) | (df[CI_COL] > 1),
    }
    report["invalid_values_set_to_nan"] = int(sum(m.sum() for m in bad.values()))
    for c, m in bad.items():
        df.loc[m, c] = np.nan

    df[TIME_COL] = df[TIME_COL].dt.floor(FREQ)
    before = len(df)
    df = df.drop_duplicates(subset=[LOC_COL, TIME_COL], keep="first")
    report["duplicates_removed"] = int(before - len(df))

    parts = []
    for seg, g in df.groupby(LOC_COL):
        g = g.set_index(TIME_COL).sort_index()
        grid = pd.date_range(g.index.min(), g.index.max(), freq=FREQ)
        report.setdefault("gaps_filled_rows", 0)
        report["gaps_filled_rows"] += int(len(grid) - len(g))
        g = g.reindex(grid)
        g[LOC_COL] = seg
        g[SIGNALS] = g[SIGNALS].interpolate(limit=INTERP_LIMIT, limit_area="inside")  # short gaps only
        parts.append(g.rename_axis(TIME_COL).reset_index())

    out = pd.concat(parts, ignore_index=True).sort_values([LOC_COL, TIME_COL]).reset_index(drop=True)
    report["rows_clean"] = int(len(out))
    report["rows_with_remaining_missing"] = int(out[SIGNALS].isna().any(axis=1).sum())
    report["segments"] = sorted(map(str, out[LOC_COL].unique()))
    report["period"] = [str(out[TIME_COL].min()), str(out[TIME_COL].max())]
    return out[[TIME_COL, LOC_COL] + SIGNALS], report


def verify_provided_target(raw: pd.DataFrame, clean_df: pd.DataFrame):
    """The dataset ships target_speed_15m. Check it equals the observed speed 15 min later,
    which is exactly what features.make_features builds (so we can trust our own target)."""
    if PROVIDED_TARGET_COL not in raw.columns:
        return None
    r = raw[[LOC_COL, TIME_COL, PROVIDED_TARGET_COL]].copy()
    r[TIME_COL] = parse_time(r[TIME_COL]).dt.floor(FREQ)
    c = clean_df[[LOC_COL, TIME_COL, SPEED_COL]].copy()
    c[TIME_COL] = c[TIME_COL] - STEP                     # speed at t+15 aligned to row t
    m = r.merge(c, on=[LOC_COL, TIME_COL], how="inner").dropna()
    return {"rows_compared": int(len(m)),
            "max_abs_diff_vs_observed_t_plus_15": float((m[PROVIDED_TARGET_COL] - m[SPEED_COL]).abs().max())}
