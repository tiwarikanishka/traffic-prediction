"""Central configuration, tuned for Ludhiana_Traffic_1_Minute_14_Days.xlsx.
Different dataset? Change the column names / FREQ / HORIZON_STEPS / LAGS here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "Ludhiana_Traffic_1_Minute_14_Days.xlsx"
RAW_SHEET = "Traffic_Data"
DATA_CLEAN = ROOT / "data" / "processed" / "traffic_clean.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
REPORTS = ROOT / "reports"

# ---- raw column names ----
TIME_COL = "timestamp"                 # e.g. "2026-11-01 00:00:00 IST" (IST suffix is stripped)
LOC_COL = "road_segment"
SPEED_COL = "traffic_speed_kmph"
VOL_COL = "traffic_volume_1min"
OCC_COL = "road_occupancy_pct"
CI_COL = "congestion_index"            # 0..1, higher = more congested
SIGNALS = [SPEED_COL, VOL_COL, OCC_COL, CI_COL]
SHORT = {SPEED_COL: "speed", VOL_COL: "vol", OCC_COL: "occ", CI_COL: "ci"}
PROVIDED_TARGET_COL = "target_speed_15m"   # only used to sanity-check our own target

# ---- time setup: 1-minute data, predict 15 minutes ahead ----
FREQ = "1min"
HORIZON_STEPS = 15                     # 15 steps x 1 min = t + 15 min
LAGS = [1, 2, 3, 5, 10, 15, 30, 60]    # minutes back
ROLL_WINDOWS = [5, 15, 30, 60]         # rolling windows in minutes
INTERP_LIMIT = 5                       # fill gaps up to 5 minutes
MIN_HISTORY = max(max(LAGS), max(ROLL_WINDOWS)) + 1   # readings needed to make a forecast (61)

# two forecast targets: speed (km/h) and congestion index (0..1)
TARGETS = {"speed": SPEED_COL, "congestion": CI_COL}

TEST_FRACTION = 0.2                    # last 20% of the timeline is the test set
RANDOM_STATE = 42

# Condition labels follow the dataset: Low < 0.35 <= Moderate < 0.65 <= High
CI_MODERATE_FROM = 0.35
CI_HIGH_FROM = 0.65
CONDITION_ORDER = ["Low", "Moderate", "High"]
CONDITION_COLORS = {"Low": "#2ca02c", "Moderate": "#ff9f1c", "High": "#d62728"}


def condition_label(ci: float) -> str:
    if ci >= CI_HIGH_FROM:
        return "High"
    if ci >= CI_MODERATE_FROM:
        return "Moderate"
    return "Low"
