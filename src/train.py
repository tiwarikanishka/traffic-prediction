

"""Train and compare models for speed and congestion prediction."""

import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import (
    CI_COL,
    CONDITION_ORDER,
    DATA_CLEAN,
    HORIZON_STEPS,
    LOC_COL,
    MODEL_PATH,
    RANDOM_STATE,
    REPORTS,
    SHORT,
    SPEED_COL,
    TARGETS,
    TEST_FRACTION,
    TIME_COL,
    condition_label,
)

from .features import TARGET_COLS, feature_columns, make_features


def _metrics(y_true, y_pred) -> dict:
    """Calculate regression evaluation metrics."""

    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def build_models() -> dict:
    """Create the machine learning models."""

    models = {
        "Linear Regression": make_pipeline(
            StandardScaler(),
            LinearRegression()
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=80,
            max_depth=12,
            min_samples_leaf=20,
            max_features=0.5,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }

    # Add XGBoost if it is installed.
    try:
        from xgboost import XGBRegressor

        models["XGBoost"] = XGBRegressor(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    except ImportError:
        warnings.warn(
            "XGBoost is not installed. Skipping XGBoost."
        )

    return models


def _labels(values):
    """Convert congestion values into condition labels."""

    return [condition_label(v) for v in values]


def main(clean_path=DATA_CLEAN) -> dict:
    """Train models, evaluate them, and save the results."""

    # --------------------------------------------------
    # 1. LOAD CLEANED DATA
    # --------------------------------------------------

    df = pd.read_csv(
        clean_path,
        parse_dates=[TIME_COL]
    )

    locations = sorted(df[LOC_COL].unique())

    feats = feature_columns(locations)

    data = make_features(
        df,
        locations,
        with_target=True
    )

    # --------------------------------------------------
    # 2. TIME-BASED TRAIN / TEST SPLIT
    # --------------------------------------------------

    # The last 20% of the timeline is reserved for testing.
    cut = data[TIME_COL].quantile(1 - TEST_FRACTION)

    # Keep a 15-minute gap between training and testing.
    # This prevents future-target leakage because the model
    # predicts traffic HORIZON_STEPS minutes ahead.

    train_cut = cut - pd.Timedelta(
        minutes=HORIZON_STEPS
    )

    train = data[
        data[TIME_COL] <= train_cut
    ].copy()

    test = data[
        data[TIME_COL] > cut
    ].copy()

    if train.empty or test.empty:
        raise ValueError(
            "Training or testing data is empty. "
            "Check TEST_FRACTION and HORIZON_STEPS."
        )

    print("\n========== DATA SPLIT ==========")

    print(f"Features: {len(feats)}")
    print(f"Training rows: {len(train):,}")
    print(f"Testing rows: {len(test):,}")
    print(f"Training cutoff: {train_cut}")
    print(f"Test cutoff: {cut}")

    print(
        f"Training period: {train[TIME_COL].min()} "
        f"to {train[TIME_COL].max()}"
    )

    print(
        f"Testing period: {test[TIME_COL].min()} "
        f"to {test[TIME_COL].max()}"
    )

    # --------------------------------------------------
    # 3. INITIALIZE OUTPUTS
    # --------------------------------------------------

    REPORTS.mkdir(
        exist_ok=True,
        parents=True
    )

    MODEL_PATH.parent.mkdir(
        exist_ok=True,
        parents=True
    )

    out = {
        "split": {
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "cut": str(cut),
            "train_cut": str(train_cut),

            "train_period": [
                str(train[TIME_COL].min()),
                str(train[TIME_COL].max()),
            ],

            "test_period": [
                str(test[TIME_COL].min()),
                str(test[TIME_COL].max()),
            ],
        },

        "targets": {},
    }

    bundle = {
        "models": {},
        "model_names": {},
        "features": feats,
        "locations": locations,
    }

    preds = pd.DataFrame({
        TIME_COL: test[TIME_COL].values,
        LOC_COL: test[LOC_COL].values,
    })

    # --------------------------------------------------
    # 4. TRAIN MODELS FOR EACH TARGET
    # --------------------------------------------------

    for name, signal in TARGETS.items():

        print(f"\n========== TARGET: {name.upper()} ==========")

        tcol = TARGET_COLS[name]

        X_tr = train[feats]
        y_tr = train[tcol]

        X_te = test[feats]
        y_te = test[tcol]

        # Persistence baseline:
        # Assume future traffic value stays equal to
        # the current traffic value.

        now = test[f"{SHORT[signal]}_now"]

        results = [
            {
                "model": "Baseline (persistence)",
                **_metrics(y_te, now),
                "fit_seconds": 0.0,
            }
        ]

        fitted = {}

        # --------------------------------------------------
        # 5. FIT AND EVALUATE MODELS
        # --------------------------------------------------

        for mname, model in build_models().items():

            print(
                f"\n[{name}] Training {mname}...",
                flush=True
            )

            t0 = time.time()

            model.fit(X_tr, y_tr)

            p = model.predict(X_te)

            elapsed = round(
                time.time() - t0,
                1
            )

            results.append({
                "model": mname,
                **_metrics(y_te, p),
                "fit_seconds": elapsed,
            })

            fitted[mname] = (model, p)

            print(
                f"{mname} completed in {elapsed} seconds."
            )

        # --------------------------------------------------
        # 6. SELECT BEST MODEL
        # --------------------------------------------------

        best = min(
            (
                r for r in results
                if r["model"] in fitted
            ),
            key=lambda r: r["RMSE"]
        )["model"]

        best_model, best_p = fitted[best]

        print(f"\nBest model for {name}: {best}")

        # --------------------------------------------------
        # 7. FEATURE IMPORTANCE
        # --------------------------------------------------

        if hasattr(best_model, "feature_importances_"):
            imp_name = best

        else:
            imp_name = "Random Forest"

        importance_model = fitted[imp_name][0]

        importance_df = pd.DataFrame({
            "feature": feats,
            "importance": importance_model.feature_importances_,
        })

        importance_df = importance_df.sort_values(
            "importance",
            ascending=False
        )

        importance_df.to_csv(
            REPORTS / f"feature_importance_{name}.csv",
            index=False
        )

        # --------------------------------------------------
        # 8. SAVE MODEL AND PREDICTIONS
        # --------------------------------------------------

        bundle["models"][name] = best_model
        bundle["model_names"][name] = best

        out["targets"][name] = {
            "signal": signal,
            "best_model": best,
            "importance_model": imp_name,
            "results": results,
        }

        preds[f"actual_{name}"] = y_te.values
        preds[f"pred_{name}"] = best_p
        preds[f"base_{name}"] = now.values

    # --------------------------------------------------
    # 9. CONGESTION CONDITION CLASSIFICATION
    # --------------------------------------------------

    # Convert the actual and predicted congestion index
    # into Low, Moderate, and High conditions.

    act = _labels(
        preds["actual_congestion"]
    )

    pred = _labels(
        preds["pred_congestion"]
    )

    base = _labels(
        preds["base_congestion"]
    )

    out["condition"] = {
        "model_accuracy": float(
            accuracy_score(act, pred)
        ),

        "model_macro_f1": float(
            f1_score(
                act,
                pred,
                average="macro",
                labels=CONDITION_ORDER,
                zero_division=0,
            )
        ),

        "baseline_accuracy": float(
            accuracy_score(act, base)
        ),

        "baseline_macro_f1": float(
            f1_score(
                act,
                base,
                average="macro",
                labels=CONDITION_ORDER,
                zero_division=0,
            )
        ),
    }

    # --------------------------------------------------
    # 10. SAVE TRAINED MODEL AND REPORTS
    # --------------------------------------------------

    joblib.dump(
        bundle,
        MODEL_PATH,
        compress=3
    )

    (REPORTS / "metrics.json").write_text(
        json.dumps(out, indent=2)
    )

    preds.to_csv(
        REPORTS / "test_predictions.csv",
        index=False
    )

    # --------------------------------------------------
    # 11. DISPLAY FINAL RESULTS
    # --------------------------------------------------

    for name in TARGETS:

        print(f"\n========== RESULTS: {name.upper()} ==========")

        print(
            pd.DataFrame(
                out["targets"][name]["results"]
            ).round(3).to_string(index=False)
        )

    print(
        "\n========== CONDITION CLASSIFICATION =========="
    )

    print({
        k: round(v, 3)
        for k, v in out["condition"].items()
    })

    print("\nModel saved at:", MODEL_PATH)
    print("Metrics saved at:", REPORTS / "metrics.json")
    print("Predictions saved at:", REPORTS / "test_predictions.csv")

    return out


if __name__ == "__main__":
    main()


