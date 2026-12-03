#!/usr/bin/env python3
"""
Morphology-only text condition for TCGA (Section 4.2 and Appendix B).

Adds the column slide_reports_no_diagnosis_strict to the reports CSV: a rewrite of
slide_reports with GPT-4.1 (structured output, temperature 0) that keeps the histological
description and removes the diagnosis, grade, stage, immunohistochemistry, margins, gross
findings and any other information not observable in the slide. The prompts are in prompts/.

Each output is checked against a pan-cancer list of forbidden patterns and against terms taken
from the metadata of the same row (cancer_type_detailed, site_of_resection_or_biopsy). If a term
remains, the call is repeated with a stricter instruction (at most three attempts). Reports
without enough morphological description are left empty and excluded.

Rows that already have text are skipped, so an interrupted run can be resumed (--overwrite
regenerates them). An audit JSON stores, for each row, the removed terms, the number of
attempts and any term left after the last attempt.

Usage:
  # pilot on 40 rows stratified by project, written to a separate review CSV
  python -m text_conditions.generate_morphology_only --csv reports.csv --pilot 40
  # full run (updates the CSV in place with an atomic write)
  python -m text_conditions.generate_morphology_only --csv reports.csv

Requires requirements/text_conditions.txt and the OPENAI_API_KEY environment variable.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Optional

import pandas as pd
from tqdm import tqdm

try:
    from openai import OpenAI, RateLimitError, APIError, APITimeoutError
except ImportError:
    sys.exit("Missing OpenAI SDK. Install with: pip install openai")


# Paths are given on the command line (formats in data/loaders.py).
DEFAULT_CSV = None
DEFAULT_STRICT_COMMON_IDS = None
SOURCE_COLUMN = "slide_reports"
NEW_COLUMN = "slide_reports_no_diagnosis_strict"
CSV_SEP = ";"
# OncotreeCode is not used: short codes such as "ASTR" matched ordinary words ("astrocytic").
METADATA_COLUMNS_FOR_DYNAMIC_TERMS = ["cancer_type_detailed", "site_of_resection_or_biopsy"]


# ---------------- text utilities ----------------

def one_paragraph(s) -> str:
    s = str(s or "").replace("\r", "\n")
    s = re.sub(r"[ \t]+", " ", s)
    s = s.replace("\n", " ")
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


def ensure_period(s: str) -> str:
    s = (s or "").strip()
    if s and s[-1] not in ".!?":
        s += "."
    return s


def parse_retry_seconds(msg: str) -> Optional[int]:
    m = re.search(r"try again in (\d+)s", msg, re.I)
    return int(m.group(1)) if m else None


def has_useful_text(s) -> bool:
    if pd.isna(s):
        return False
    return len(one_paragraph(str(s))) >= 15


def safe_write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, sep=CSV_SEP, index=False)
    tmp.replace(path)


def safe_write_json(data, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    tmp.replace(path)


# ---------------- forbidden terms (all projects) ----------------

STATIC_FORBIDDEN_PATTERNS = [
    # entity names
    r"\bcarcinoma\b", r"\badenocarcinoma\b", r"\bsarcoma\b", r"\blymphoma\b",
    r"\bmelanoma\b", r"\bglioma\b", r"\bglioblastoma\b", r"\bastrocytoma\b",
    r"\boligodendroglioma\b", r"\bependymoma\b", r"\bmedulloblastoma\b",
    r"\bmesothelioma\b", r"\bthymoma\b", r"\bseminoma\b", r"\bchordoma\b",
    r"\bmeningioma\b", r"\bschwannoma\b", r"\bneurofibroma\b",
    r"\bpheochromocytoma\b", r"\bparaganglioma\b", r"\bteratoma\b",
    r"\bgerm cell (tumor|neoplasia)\b",
    # "ductal" and "lobular" are also architectural terms; they are forbidden only in the
    # rows whose subtype contains them (dynamic_forbidden_terms). Descriptors of the visible
    # lineage ("neuroendocrine", "melanocytic", "anaplastic") are kept.

    # metastasis / origin
    r"\bmetastasis\b", r"\bmetastatic\b", r"\bsecondary\b",
    r"\bprimary tumor\b", r"\bsite of origin\b",

    # interpretive phrasing
    r"\bcompatible with\b", r"\bconsistent with\b", r"\bsuggestive of\b",
    r"\bin keeping with\b", r"\bfavor(s|ing)?\b", r"\bdiagnostic of\b",

    # comments of the model about its own instructions
    r"\bdiagnostic leakage\b", r"\bmust be omitted\b", r"\bhas been (removed|omitted)\b",
    r"\bthese instructions\b", r"\bto (avoid|prevent) (revealing|disclosing|leaking)\b",

    # formal grade; the degree of differentiation is observable and is kept
    r"\bwho grade\b", r"\bgleason\b", r"\bgrade\s*[ivx1-4]+\b",
    r"\bhigh[\s-]grade\b", r"\blow[\s-]grade\b",

    # staging
    r"\bp[tnm][0-4x]\b", r"\bstage [i1]+[iv]*\b", r"\btnm\b", r"\bconfined to\b",

    # specimen margins / extent
    r"\bmargin(s)?\b", r"\bresection margin\b", r"\bsurgical margin\b",
    r"\bentire specimen\b", r"\bwhole specimen\b", r"\bentire sample\b",

    # immunohistochemistry / biomarkers / molecular
    r"\bimmunohistochem\w*\b", r"\bmolecular\b", r"\bmutation\b",
    r"\bamplification\b", r"\btranslocation\b", r"\breceptor status\b",
    r"\bher2\b", r"\ber\b(?!\w)", r"\bpr\b(?!\w)", r"\bki[\s-]?67\b", r"\bmib[\s-]?1\b",
    r"\bpten\b", r"\begfr\b", r"\bp53\b", r"\bp63\b", r"\bvimentin\b",
    r"\bck\s*7\b", r"\bck\s*20\b", r"\bttf[\s-]?1\b", r"\bcdx2\b", r"\bgata3\b",
    r"\bpax8\b", r"\bs100\b", r"\bmelan[\s-]?a\b", r"\bcd\d{1,3}\b",
    r"\bsynaptophysin\b", r"\bchromogranin\b", r"\bdesmin\b", r"\bcalretinin\b",
    r"\bhbme1?\b",

    # gross findings (size, consistency), not observable in a histological section
    r"\b\d+(\.\d+)?\s*(cm|mm)\b",
    r"\bfleshy\b", r"\brubbery\b", r"\bfriable\b", r"\bspongy\b", r"\bgritty\b",
    r"\bfirm\b", r"\bcut surface(s)?\b", r"\bgross\b",
]

# Metadata words that are also ordinary morphological vocabulary (e.g. "spindle" in
# "High-Grade Spindle Cell Sarcoma"); they are not used as per-row terms.
DYNAMIC_TERM_STOPWORDS = {
    "gland", "glands", "tissue", "site", "type", "cell", "cells", "duct",
    "ducts", "nos", "other", "unclassified", "specified", "otherwise", "not",
    "and", "with", "invasive",
    "high", "low", "grade", "spindle", "pleomorphic", "pleomorphism",
    "clear", "giant", "small", "large",
    # architectural patterns and depth of invasion ("deep soft tissue")
    "papillary", "serous", "mucinous", "soft", "subcutaneous",
    # "malignant" is uninformative in an all-tumour cohort; "nerve" can be invaded tissue
    "malignant", "nerve",
}


def dynamic_forbidden_terms(row: pd.Series) -> set[str]:
    """Forbidden terms of one row, from its subtype name and site of resection."""
    terms: set[str] = set()
    for col in METADATA_COLUMNS_FOR_DYNAMIC_TERMS:
        val = str(row.get(col, "") or "")
        for tok in re.split(r"[^A-Za-z]+", val):
            tok_l = tok.lower()
            if len(tok_l) >= 4 and tok_l not in DYNAMIC_TERM_STOPWORDS:
                terms.add(tok_l)
    return terms


def has_forbidden_leakage(text: str, dynamic_terms: set[str]) -> list[str]:
    """Patterns and terms found in the text (empty if none)."""
    text = text or ""
    matched = [p for p in STATIC_FORBIDDEN_PATTERNS if re.search(p, text, re.I)]
    for term in dynamic_terms:
        if re.search(rf"\b{re.escape(term)}\w*\b", text, re.I):
            matched.append(term)
    return matched


# ---------------- prompts (text_conditions/prompts/) ----------------
PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
PROMPT_NO_DIAGNOSIS_STRICT = (PROMPT_DIR / "morphology_only_system.txt").read_text()
RETRY_SUFFIX_TEMPLATE = (PROMPT_DIR / "morphology_only_retry_suffix.txt").read_text()
USER_TEMPLATE = (PROMPT_DIR / "morphology_only_user.txt").read_text()
SCHEMA = json.loads((PROMPT_DIR / "morphology_only_output_schema.json").read_text())


def build_retry_prompt(matched_terms: list[str]) -> str:
    joined = ", ".join(sorted(set(matched_terms))[:20])
    return PROMPT_NO_DIAGNOSIS_STRICT + RETRY_SUFFIX_TEMPLATE.replace("{forbidden_terms}", joined)


def build_payload(source_text: str) -> str:
    return USER_TEMPLATE.replace("{source_excerpt}", one_paragraph(source_text))


# ---------------- language-model call ----------------

def call_llm(client: OpenAI, model: str, system_prompt: str, payload: str) -> dict:
    r = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": payload},
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": "tcga_no_diagnosis_strict_schema",
                "schema": SCHEMA,
                "strict": True,
            }
        },
        temperature=0.0,
        max_output_tokens=400,
        store=False,
    )
    return json.loads(r.output_text)


def call_llm_with_backoff(client: OpenAI, model: str, system_prompt: str, payload: str) -> dict:
    while True:
        try:
            return call_llm(client, model, system_prompt, payload)
        except RateLimitError as e:
            wait = parse_retry_seconds(str(e))
            time.sleep((wait + 2) if wait else 30)
        except (APITimeoutError, APIError):
            time.sleep(10)


# Shorter outputs are treated as insufficient even if the model reports enough morphology.
MIN_USEFUL_OUTPUT_CHARS = 20


def generate_validated_summary(
    client: OpenAI, model: str, row: pd.Series, max_attempts: int = 3
) -> dict:
    source_text = row[SOURCE_COLUMN]
    terms = dynamic_forbidden_terms(row)
    removed_from_source = sorted(set(has_forbidden_leakage(one_paragraph(source_text), terms)))

    base_result = {
        "slide_id": row["slide_id"],
        "case_id": row.get("case_id"),
        "project_id": row.get("project_id"),
        "original_slide_reports": row[SOURCE_COLUMN],
        "removed_terms": removed_from_source,
    }

    last_text = ""
    last_matched: list[str] = []
    attempts_used = 0
    for attempt in range(1, max_attempts + 1):
        attempts_used = attempt
        system_prompt = (
            build_retry_prompt(last_matched) if attempt > 1 else PROMPT_NO_DIAGNOSIS_STRICT
        )
        payload = build_payload(source_text)
        parsed = call_llm_with_backoff(client, model, system_prompt, payload)
        text = ensure_period(one_paragraph(parsed.get("slide_reports_no_diagnosis_strict", "")))
        has_morphology = bool(parsed.get("has_sufficient_morphology")) and len(text) >= MIN_USEFUL_OUTPUT_CHARS

        if not has_morphology:
            return {
                **base_result,
                "excluded_insufficient_source": True,
                "rewritten_text": "",
                "leakage_flag_after_retries": False,
                "remaining_matched_terms": [],
                "attempts_used": attempt,
            }

        last_text = text
        last_matched = has_forbidden_leakage(text, terms)
        if not last_matched:
            break

    return {
        **base_result,
        "excluded_insufficient_source": False,
        "rewritten_text": last_text,
        "leakage_flag_after_retries": bool(last_matched),
        "remaining_matched_terms": sorted(set(last_matched)),
        "attempts_used": attempts_used,
    }


# ---------------- CSV input and output ----------------

def load_master(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, sep=CSV_SEP, low_memory=False)
    df = df.loc[:, ~df.columns.str.match(r"^Unnamed|^$")]
    return df


def select_universe(df: pd.DataFrame, ids_csv: Path | None) -> pd.DataFrame:
    if ids_csv is None:
        return df
    ids = pd.read_csv(ids_csv)["slide_id"]
    subset = df[df["slide_id"].isin(ids)].copy()
    missing = set(ids) - set(subset["slide_id"])
    if missing:
        print(f"[warning] {len(missing)} slide_id from {ids_csv} not found in the master CSV.", file=sys.stderr)
    return subset


def stratified_pilot(df: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    n = min(n, len(df))
    frac_per_group = n / len(df)
    sample = (
        df.groupby("project_id", group_keys=False)
        .apply(lambda g: g.sample(max(1, round(len(g) * frac_per_group)), random_state=seed),
               include_groups=False)
    )
    sample["project_id"] = df.loc[sample.index, "project_id"]
    if len(sample) > n:
        sample = sample.sample(n, random_state=seed)
    return sample.reset_index(drop=True)


# ---------------- main ----------------

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", type=Path, default=DEFAULT_CSV, required=DEFAULT_CSV is None,
                   help="Master CSV (';'-separated) with the TITAN slide reports: slide_id, "
                        "project_id, slide_reports and the metadata columns cancer_type_detailed "
                        "and site_of_resection_or_biopsy (see the README, \"Data\").")
    p.add_argument("--strict-common-ids", type=Path, default=DEFAULT_STRICT_COMMON_IDS,
                   help="Optional universe: slide_id of the cohort to process (omit = --all).")
    p.add_argument("--all", action="store_true",
                   help="Use every row in the master CSV instead of the strict-common subset.")
    p.add_argument("--pilot", type=int, default=0,
                   help="Sample N rows (stratified by project_id) to review quality before "
                        "launching the full batch.")
    p.add_argument("--pilot-review-out", type=Path, default=None,
                   help="With --pilot: instead of merging into the master CSV, write to this "
                        "review CSV (default /tmp/tcga_no_diagnosis_pilot_review.csv); --csv is "
                        "never touched.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", default="gpt-4.1")
    p.add_argument("--max-attempts", type=int, default=3)
    p.add_argument("--out", type=Path, default=None,
                   help="Defaults to overwriting --csv (atomic write). Use this to write "
                        "elsewhere and leave the original untouched.")
    p.add_argument("--audit-json", type=Path, default=None,
                   help="Defaults to the output CSV path with an _audit.json suffix. One object "
                        "per processed row with what was removed/changed and whether leakage "
                        "may remain.")
    p.add_argument("--overwrite", action="store_true",
                   help="Also regenerate rows that already have text in the new column "
                        "(default: skipped, so an interrupted batch can be resumed).")
    p.add_argument("--checkpoint-every", type=int, default=25)
    args = p.parse_args()

    df = load_master(args.csv)
    ids_csv = None if args.all else args.strict_common_ids
    universe = select_universe(df, ids_csv)

    is_pilot = bool(args.pilot)
    if is_pilot:
        universe = stratified_pilot(universe, args.pilot, seed=args.seed)
        print(f"Pilot: {len(universe)} rows stratified by project_id.")
    else:
        print(f"Full batch: {len(universe)} candidate rows (before applying resume logic).")

    universe = universe[universe[SOURCE_COLUMN].notna() & (universe[SOURCE_COLUMN].str.strip() != "")]

    if NEW_COLUMN not in df.columns:
        df[NEW_COLUMN] = pd.NA

    out_path = args.out or args.csv
    audit_path = args.audit_json or out_path.with_name(out_path.stem + "_audit.json")
    review_csv_path = args.pilot_review_out or Path("/tmp/tcga_no_diagnosis_pilot_review.csv")

    # The audit of previous runs also lists the rows excluded as insufficient, which leave
    # no text in the CSV.
    audit_rows: list[dict] = json.loads(audit_path.read_text()) if audit_path.exists() else []
    already_audited_ids = {r["slide_id"] for r in audit_rows}
    audit_by_id = {r["slide_id"]: r for r in audit_rows}

    if not args.overwrite:
        # Copy into the CSV the texts of previous runs that are only in the audit (e.g. a pilot).
        n_backfilled = 0
        for sid in already_audited_ids & set(universe["slide_id"]):
            r = audit_by_id[sid]
            if r["excluded_insufficient_source"]:
                continue
            mask = df["slide_id"] == sid
            if mask.any() and not has_useful_text(df.loc[mask, NEW_COLUMN].iloc[0]):
                df.loc[mask, NEW_COLUMN] = r["rewritten_text"]
                n_backfilled += 1
        if n_backfilled:
            print(f"Backfilled {n_backfilled} rows already generated in a previous run "
                  f"(from the audit JSON) -> CSV column filled without calling the API again.")

        already_done_mask = df["slide_id"].isin(universe["slide_id"]) & df[NEW_COLUMN].apply(has_useful_text)
        skip_ids = set(df.loc[already_done_mask, "slide_id"]) | (already_audited_ids & set(universe["slide_id"]))
        universe = universe[~universe["slide_id"].isin(skip_ids)]
        if skip_ids:
            print(f"Resuming: {len(skip_ids)} rows already processed (text present, or marked "
                  f"as insufficient morphology) -> skipped (use --overwrite to regenerate them).")
    else:
        audit_rows = [r for r in audit_rows if r["slide_id"] not in set(universe["slide_id"])]

    if universe.empty:
        print("Nothing to process (everything already generated, or the universe/filter selects no rows).")
        return

    client = OpenAI()
    n_leaked = 0
    n_excluded = 0

    for i, row in enumerate(tqdm(list(universe.itertuples(index=False, name="Row")),
                                  desc="tcga_no_diagnosis_strict"), start=1):
        row_series = pd.Series(row._asdict())
        result = generate_validated_summary(client, args.model, row_series, max_attempts=args.max_attempts)
        if result["excluded_insufficient_source"]:
            n_excluded += 1
        elif result["leakage_flag_after_retries"]:
            n_leaked += 1

        if not result["excluded_insufficient_source"]:
            df.loc[df["slide_id"] == result["slide_id"], NEW_COLUMN] = result["rewritten_text"]
        audit_rows.append(result)

        if args.checkpoint_every and i % args.checkpoint_every == 0:
            safe_write_json(audit_rows, audit_path)
            if not is_pilot:
                safe_write_csv(df, out_path)

    safe_write_json(audit_rows, audit_path)

    if is_pilot:
        review_df = pd.DataFrame([{
            "slide_id": r["slide_id"],
            "project_id": r["project_id"],
            SOURCE_COLUMN: r["original_slide_reports"],
            NEW_COLUMN: r["rewritten_text"],
            "excluded_insufficient_source": r["excluded_insufficient_source"],
            "leakage_flag_after_retries": r["leakage_flag_after_retries"],
            "attempts_used": r["attempts_used"],
        } for r in audit_rows if r["slide_id"] in set(universe["slide_id"])])
        review_df.to_csv(review_csv_path, index=False)
        print(f"\nPilot written for manual review to {review_csv_path} ({len(review_df)} rows) "
              f"and {audit_path} (full detail: original text, removed terms, etc). "
              f"{args.csv} was not touched.")
    else:
        safe_write_csv(df, out_path)
        print(f"\nColumn '{NEW_COLUMN}' updated for {len(universe) - n_excluded} rows -> {out_path}")

    print(f"Full audit at {audit_path}.")
    print(f"  {n_excluded}/{len(universe)} rows excluded for having no genuine morphology to "
          f"describe (left empty in '{NEW_COLUMN}', no filler text invented).")
    print(f"  {n_leaked}/{len(universe)} rows may still leak after {args.max_attempts} "
          f"attempts -- review these manually.")


if __name__ == "__main__":
    main()
