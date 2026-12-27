"""One command: load -> clean -> verify target -> train.
Usage: python run_pipeline.py [--raw path/to/file.xlsx|csv]"""
import argparse
import json
from pathlib import Path

import pandas as pd

from src import train
from src.config import DATA_CLEAN, DATA_RAW, RAW_SHEET, REPORTS
from src.preprocess import clean, verify_provided_target


def load_raw(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in (".xlsx", ".xlsm", ".xls"):
        xl = pd.ExcelFile(path)
        return xl.parse(RAW_SHEET if RAW_SHEET in xl.sheet_names else xl.sheet_names[0])
    return pd.read_csv(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=DATA_RAW, help="raw dataset (.xlsx or .csv)")
    args = ap.parse_args()

    print(f"[1/3] Loading {args.raw}")
    raw = load_raw(args.raw)
    print(f"[2/3] Cleaning ({len(raw):,} rows)")
    clean_df, report = clean(raw)
    chk = verify_provided_target(raw, clean_df)
    if chk:
        report["provided_target_check"] = chk
    DATA_CLEAN.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(DATA_CLEAN, index=False)
    REPORTS.mkdir(exist_ok=True, parents=True)
    (REPORTS / "cleaning_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if "SIMULATED" in " ".join(report.get("data_source", [])).upper():
        print("\n*** NOTE: this dataset is marked SIMULATED. Do not present results as measured traffic. ***\n")

    print("[3/3] Training models")
    train.main(DATA_CLEAN)


if __name__ == "__main__":
    main()
