#!/usr/bin/env python3
"""
Main Entry Point -- HackerRank Orchestrate
============================================
Reads support_tickets/support_tickets.csv, processes each ticket through
the Agent pipeline, and writes results to support_tickets/output.csv.

Usage:
    python main.py                         # process support_tickets.csv (default)
    python main.py sample_support_tickets.csv   # process a specific file
"""

import sys
import traceback
from pathlib import Path

import pandas as pd
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent            # code/
REPO_ROOT = SCRIPT_DIR.parent                           # repo root
TICKETS_DIR = REPO_ROOT / "support_tickets"

DEFAULT_INPUT = TICKETS_DIR / "support_tickets.csv"
OUTPUT_PATH = TICKETS_DIR / "output.csv"

# Pandas display: don't truncate when printing summaries
pd.set_option("display.max_colwidth", 80)
pd.set_option("display.width", 200)
pd.set_option("display.max_rows", 100)

# Safe fallback for failed tickets
FALLBACK_ROW = {
    "status": "escalated",
    "product_area": "General",
    "response": "Unable to process this ticket.",
    "justification": "Processing error.",
    "request_type": "product_issue",
}


def process_all_tickets(input_path: Path, output_path: Path):
    """Load tickets, run agent on each, write results."""

    # ------------------------------------------------------------------
    # 1. Load input CSV
    # ------------------------------------------------------------------
    print(f"\nLoading tickets from: {input_path}")
    df = pd.read_csv(input_path, encoding="utf-8")
    # Normalize column names to lowercase for consistent access
    df.columns = [c.strip().lower() for c in df.columns]
    print(f"  Loaded {len(df)} tickets")
    print(f"  Columns: {list(df.columns)}")

    # ------------------------------------------------------------------
    # 2. Initialize Agent
    # ------------------------------------------------------------------
    print("\nInitializing Agent...")
    from agent import Agent
    agent = Agent()
    print("  Agent ready.\n")

    # ------------------------------------------------------------------
    # 3. Process each ticket
    # ------------------------------------------------------------------
    results = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing tickets"):
        issue = str(row.get("issue", "")).strip()
        subject = str(row.get("subject", "")).strip()
        company_raw = row.get("company", None)

        # Normalize company
        if pd.isna(company_raw) or str(company_raw).strip().lower() in ("none", "nan", ""):
            company = None
        else:
            company = str(company_raw).strip()

        try:
            result = agent.process_ticket(issue, subject, company)
        except Exception as e:
            print(f"\n  [ERROR] Ticket {idx}: {e}")
            traceback.print_exc()
            result = dict(FALLBACK_ROW)

        # Ensure all required keys exist
        for key in ("status", "product_area", "response", "justification", "request_type"):
            if key not in result:
                result[key] = FALLBACK_ROW[key]

        results.append(result)

    # ------------------------------------------------------------------
    # 4. Build output DataFrame
    # ------------------------------------------------------------------
    results_df = pd.DataFrame(results)

    # Combine input columns + result columns for output
    output_df = pd.DataFrame()
    output_df["issue"] = df["issue"]
    output_df["subject"] = df.get("subject", "")
    output_df["company"] = df.get("company", "")
    output_df["response"] = results_df["response"]
    output_df["product_area"] = results_df["product_area"]
    output_df["status"] = results_df["status"]
    output_df["request_type"] = results_df["request_type"]
    output_df["justification"] = results_df["justification"]

    # ------------------------------------------------------------------
    # 5. Write output CSV
    # ------------------------------------------------------------------
    output_df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"\nOutput written to: {output_path}")
    print(f"  Rows: {len(output_df)}")

    # ------------------------------------------------------------------
    # 6. Print summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("  SUMMARY")
    print("=" * 70)

    total = len(output_df)
    replied = (output_df["status"] == "replied").sum()
    escalated = (output_df["status"] == "escalated").sum()

    print(f"\n  Total tickets:  {total}")
    print(f"  Replied:        {replied}  ({100*replied/total:.1f}%)")
    print(f"  Escalated:      {escalated}  ({100*escalated/total:.1f}%)")

    print(f"\n  Status distribution:")
    for status, count in output_df["status"].value_counts().items():
        print(f"    {status}: {count}")

    print(f"\n  Request type distribution:")
    for rtype, count in output_df["request_type"].value_counts().items():
        print(f"    {rtype}: {count}")

    print(f"\n  Product area distribution:")
    for area, count in output_df["product_area"].value_counts().items():
        print(f"    {area}: {count}")

    print("\n" + "=" * 70)

    return output_df


def evaluate_against_sample(agent, sample_path: Path):
    """Run agent on sample tickets and compare to expected outputs."""
    print(f"\n{'=' * 70}")
    print(f"  EVALUATION: {sample_path.name}")
    print(f"{'=' * 70}")

    df = pd.read_csv(sample_path, encoding="utf-8")
    df.columns = [c.strip().lower() for c in df.columns]
    print(f"  Loaded {len(df)} sample tickets with expected outputs")

    status_matches = 0
    request_type_matches = 0
    both_match = 0

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Evaluating"):
        issue = str(row.get("issue", "")).strip()
        subject = str(row.get("subject", "")).strip()
        company_raw = row.get("company", None)

        if pd.isna(company_raw) or str(company_raw).strip().lower() in ("none", "nan", ""):
            company = None
        else:
            company = str(company_raw).strip()

        try:
            result = agent.process_ticket(issue, subject, company)
        except Exception:
            result = dict(FALLBACK_ROW)

        expected_status = str(row.get("status", "")).strip().lower()
        expected_rtype = str(row.get("request type", row.get("request_type", ""))).strip().lower()

        actual_status = result.get("status", "").strip().lower()
        actual_rtype = result.get("request_type", "").strip().lower()

        s_match = actual_status == expected_status
        r_match = actual_rtype == expected_rtype

        if s_match:
            status_matches += 1
        if r_match:
            request_type_matches += 1
        if s_match and r_match:
            both_match += 1

        if not (s_match and r_match):
            print(f"\n  [MISMATCH] Row {idx}:")
            print(f"    Subject:  {subject[:60]}")
            print(f"    Status:   expected={expected_status}, got={actual_status} {'OK' if s_match else 'MISS'}")
            print(f"    ReqType:  expected={expected_rtype}, got={actual_rtype} {'OK' if r_match else 'MISS'}")

    total = len(df)
    print(f"\n  Results:")
    print(f"    Status match:       {status_matches}/{total} ({100*status_matches/total:.1f}%)")
    print(f"    Request type match: {request_type_matches}/{total} ({100*request_type_matches/total:.1f}%)")
    print(f"    Both match:         {both_match}/{total} ({100*both_match/total:.1f}%)")
    print(f"{'=' * 70}")

    return status_matches, request_type_matches, both_match, total


def main():
    # Determine input file
    if len(sys.argv) > 1:
        input_file = TICKETS_DIR / sys.argv[1]
    else:
        input_file = DEFAULT_INPUT

    if not input_file.exists():
        print(f"ERROR: Input file not found: {input_file}")
        sys.exit(1)

    # Process tickets
    output_df = process_all_tickets(input_file, OUTPUT_PATH)

    # Print first 5 rows
    print("\nFirst 5 rows of output.csv:")
    print(output_df.head().to_string())

    # If sample file exists and wasn't the input, also evaluate
    sample_path = TICKETS_DIR / "sample_support_tickets.csv"
    if sample_path.exists() and input_file != sample_path:
        from agent import Agent
        agent = Agent()
        evaluate_against_sample(agent, sample_path)


if __name__ == "__main__":
    main()
