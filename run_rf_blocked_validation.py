
import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import (
    DATA_CLEAN,
    HORIZON_STEPS,
    LOC_COL,
    RANDOM_STATE,
    REPORTS,
    TARGETS,
    TIME_COL,
)
from src.features import TARGET_COLS, feature_columns, make_features


FOLDS = [
    ("Fold 1", "2026-11-08 00:00:00", "2026-11-10 00:00:00"),
    ("Fold 2", "2026-11-10 00:00:00", "2026-11-12 00:00:00"),
    ("Fold 3", "2026-11-12 00:00:00", "2026-11-14 23:45:00"),
]

OUTPUT_PATH = REPORTS / "random_forest_blocked_validation.json"


def regression_metrics(y_true, y_pred):
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def build_random_forest():
    return RandomForestRegressor(
        n_estimators=80,
        max_depth=12,
        min_samples_leaf=20,
        max_features=0.5,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


def main():
    print("Loading cleaned traffic data...", flush=True)

    raw = pd.read_csv(DATA_CLEAN, parse_dates=[TIME_COL])
    locations = sorted(raw[LOC_COL].unique())
    features = feature_columns(locations)

    print("Building features and 15-minute-ahead targets...", flush=True)

    data = make_features(raw, locations, with_target=True)

    output = {
        "validation": "three-fold expanding-window time-series validation",
        "fold_definition": "Validation windows: 8-10 Nov, 10-12 Nov, and 12-14 Nov 2026",
        "embargo_minutes": HORIZON_STEPS,
        "feature_count": len(features),
        "road_segments": locations,
        "model_parameters": {
            "n_estimators": 80,
            "max_depth": 12,
            "min_samples_leaf": 20,
            "max_features": 0.5,
            "random_state": RANDOM_STATE,
        },
        "targets": {},
    }

    fold_records = {name: [] for name in TARGETS}

    for fold_name, val_start_text, val_end_text in FOLDS:
        val_start = pd.Timestamp(val_start_text)
        val_end = pd.Timestamp(val_end_text)

        train_end = val_start - pd.Timedelta(
            minutes=HORIZON_STEPS
        )

        train = data[data[TIME_COL] <= train_end].copy()

        valid = data[
            (data[TIME_COL] >= val_start)
            & (data[TIME_COL] < val_end)
        ].copy()

        if train.empty or valid.empty:
            raise RuntimeError(
                f"{fold_name} has an empty split. "
                f"Train={len(train)}, validation={len(valid)}"
            )

        print(
            f"\n{fold_name}: "
            f"train={len(train):,}, validation={len(valid):,}",
            flush=True,
        )

        fold_info = {
            "fold": fold_name,
            "train_rows": int(len(train)),
            "validation_rows": int(len(valid)),
            "train_period": [
                str(train[TIME_COL].min()),
                str(train[TIME_COL].max()),
            ],
            "validation_period": [
                str(valid[TIME_COL].min()),
                str(valid[TIME_COL].max()),
            ],
            "train_cutoff": str(train_end),
            "validation_start": str(val_start),
            "validation_end_exclusive": str(val_end),
            "targets": {},
        }

        for target_name in TARGETS:
            target_col = TARGET_COLS[target_name]

            print(
                f"  Fitting Random Forest for {target_name}...",
                flush=True,
            )

            model = build_random_forest()

            started = time.time()

            model.fit(train[features], train[target_col])
            predictions = model.predict(valid[features])

            elapsed = round(time.time() - started, 2)

            metrics = regression_metrics(
                valid[target_col], predictions
            )

            metrics["fit_and_predict_seconds"] = elapsed

            fold_info["targets"][target_name] = metrics
            fold_records[target_name].append(metrics)

            print(
                f"    MAE={metrics['MAE']:.4f}, "
                f"RMSE={metrics['RMSE']:.4f}, "
                f"R2={metrics['R2']:.4f}",
                flush=True,
            )

        output.setdefault("folds", []).append(fold_info)

    for target_name, records in fold_records.items():
        output["targets"][target_name] = {
            "fold_metrics": records,
            "mean_MAE": float(
                np.mean([r["MAE"] for r in records])
            ),
            "mean_RMSE": float(
                np.mean([r["RMSE"] for r in records])
            ),
            "mean_R2": float(
                np.mean([r["R2"] for r in records])
            ),
        }

    REPORTS.mkdir(parents=True, exist_ok=True)

    OUTPUT_PATH.write_text(
        json.dumps(output, indent=2),
        encoding="utf-8",
    )

    print("\n========== THREE-FOLD RANDOM FOREST MEANS ==========")

    for target_name, result in output["targets"].items():
        print(
            f"{target_name}: "
            f"MAE={result['mean_MAE']:.4f}, "
            f"RMSE={result['mean_RMSE']:.4f}, "
            f"R2={result['mean_R2']:.4f}"
        )

    print(f"\nNew report saved to: {OUTPUT_PATH}")
    print("Existing model and metrics files were not modified.")


if __name__ == "__main__":
    main()
