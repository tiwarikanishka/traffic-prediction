"""Prediction logic shared by the API and the dashboard."""
from typing import List, Optional

import joblib
import numpy as np
import pandas as pd

from .config import (CI_COL, DATA_CLEAN, FREQ, HORIZON_STEPS, LOC_COL, MIN_HISTORY, MODEL_PATH,
                     OCC_COL, SIGNALS, SPEED_COL, TIME_COL, VOL_COL, condition_label)
from .features import make_features

STEP = pd.Timedelta(FREQ) * HORIZON_STEPS


class Predictor:
    def __init__(self, model_path=MODEL_PATH, data_path=DATA_CLEAN):
        b = joblib.load(model_path)
        self.models, self.model_names = b["models"], b["model_names"]
        self.features, self.locations = b["features"], b["locations"]
        self.data: Optional[pd.DataFrame] = None
        if data_path and data_path.exists():
            self.data = pd.read_csv(data_path, parse_dates=[TIME_COL])

    def _check_location(self, location: str):
        if location not in self.locations:
            raise ValueError(f"Unknown road segment '{location}'. Known: {self.locations}")

    def _predict_from_history(self, hist: pd.DataFrame) -> dict:
        """hist: consecutive 1-minute readings for ONE road segment, oldest first."""
        feats = make_features(hist, self.locations, with_target=False)
        last_ts = hist[TIME_COL].max()
        if feats.empty or feats[TIME_COL].iloc[-1] != last_ts:
            raise ValueError(f"Need at least {MIN_HISTORY} consecutive 1-minute readings "
                             f"ending at the requested time (no gaps / not enough history).")
        row = feats.iloc[[-1]]
        X = row[self.features]
        speed = max(float(self.models["speed"].predict(X)[0]), 0.0)
        ci = float(np.clip(self.models["congestion"].predict(X)[0], 0.0, 1.0))
        cur_speed, cur_ci = float(row[SPEED_COL].iloc[0]), float(row[CI_COL].iloc[0])
        return {
            "location": str(row[LOC_COL].iloc[0]),
            "timestamp": last_ts.isoformat(),
            "forecast_for": (last_ts + STEP).isoformat(),
            "current_speed": round(cur_speed, 1),
            "predicted_speed": round(speed, 1),
            "current_congestion_index": round(cur_ci, 3),
            "predicted_congestion_index": round(ci, 3),
            "condition_current": condition_label(cur_ci),
            "condition_predicted": condition_label(ci),
            "models": dict(self.model_names),
        }

    def predict_at(self, location: str, timestamp) -> dict:
        """Replay mode: forecast t+15min for a timestamp that exists in the stored dataset."""
        self._check_location(location)
        if self.data is None:
            raise ValueError("No stored dataset available for replay mode.")
        ts = pd.Timestamp(timestamp).floor(FREQ)
        d = self.data[self.data[LOC_COL] == location]
        hist = d[d[TIME_COL] <= ts].tail(MIN_HISTORY + 20)
        if hist.empty or hist[TIME_COL].max() != ts:
            raise ValueError(f"No data for {location} at {ts}.")
        out = self._predict_from_history(hist)
        nxt = d[d[TIME_COL] == ts + STEP]
        ok = not nxt.empty and not nxt[[SPEED_COL, CI_COL]].isna().any(axis=None)
        out["actual_next_speed"] = round(float(nxt[SPEED_COL].iloc[0]), 1) if ok else None
        out["actual_next_congestion_index"] = round(float(nxt[CI_COL].iloc[0]), 3) if ok else None
        return out

    def predict_from_readings(self, location: str, readings: List[dict]) -> dict:
        """Live mode: caller supplies recent readings (all four signals + timestamp)."""
        self._check_location(location)
        hist = pd.DataFrame(readings)
        missing = [c for c in [TIME_COL] + SIGNALS if c not in hist.columns]
        if missing:
            raise ValueError(f"Readings are missing fields: {missing}")
        hist[TIME_COL] = pd.to_datetime(hist[TIME_COL]).dt.tz_localize(None).dt.floor(FREQ)
        hist[LOC_COL] = location
        hist = hist.sort_values(TIME_COL).drop_duplicates(TIME_COL)
        if len(hist) < MIN_HISTORY:
            raise ValueError(f"Need at least {MIN_HISTORY} readings, got {len(hist)}.")
        if not (hist[TIME_COL].diff().dropna() == pd.Timedelta(FREQ)).all():
            raise ValueError("Readings must be consecutive 1-minute intervals with no gaps.")
        return self._predict_from_history(hist[[TIME_COL, LOC_COL] + SIGNALS])
