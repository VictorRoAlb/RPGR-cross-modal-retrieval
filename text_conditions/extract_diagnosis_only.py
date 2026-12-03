#!/usr/bin/env python3
"""
Diagnosis-only text condition for TCGA (Section 4.2): a slide_id -> text CSV with the full
subtype name of each WSI (`cancer_type_detailed`, e.g. "Breast Invasive Ductal Carcinoma"
rather than the OncoTree code "IDC"). No language model is involved.

The output is encoded with text_conditions/encode_reports.py (--text-field diagnosis_only_text).

Usage:
  python -m text_conditions.extract_diagnosis_only --csv reports.csv --ids cohort_ids.csv --out diagnosis_only.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", type=Path, required=True, help="Master reports CSV (';'-separated).")
    p.add_argument("--ids", type=Path, default=None,
                   help="Optional slide_id list to restrict to (e.g. the cohort of the Morphology-only condition).")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    df = pd.read_csv(args.csv, sep=";", low_memory=False)
    if args.ids is not None:
        ids = pd.read_csv(args.ids)["slide_id"]
        df = df[df["slide_id"].isin(ids)]

    missing = df["cancer_type_detailed"].isna().sum()
    if missing:
        print(f"warning: {missing} rows without cancer_type_detailed, excluded")
        df = df[df["cancer_type_detailed"].notna()]

    out = df[["slide_id", "cancer_type_detailed"]].rename(columns={"cancer_type_detailed": "diagnosis_only_text"})
    out.to_csv(args.out, sep=";", index=False)
    print(f"wrote {args.out} ({len(out)} rows)")


if __name__ == "__main__":
    main()
