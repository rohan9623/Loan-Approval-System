"""
CLI prediction: JSON stdin, JSON file, or guided prompts.
Usage:
  python predict.py
  python predict.py --example
  echo {\"Gender\":\"Male\",...} | python predict.py --json
  python predict.py --file input.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from loan_model import FEATURE_ORDER, ensure_model, predict_eligibility


def default_example() -> dict:
    return {
        "Gender": "Male",
        "Married": "Yes",
        "Dependents": "0",
        "Education": "Graduate",
        "Self_Employed": "No",
        "ApplicantIncome": 5000,
        "CoapplicantIncome": 2000,
        "LoanAmount": 120,
        "Loan_Amount_Term": 360,
        "Credit_History": 1.0,
        "Property_Area": "Urban",
    }


def interactive_inputs() -> dict:
    print("Enter applicant details (press Enter for defaults in brackets).\n")
    out: dict = {}
    defaults = default_example()
    for key in FEATURE_ORDER:
        default = defaults[key]
        raw = input(f"{key} [{default}]: ").strip()
        if raw == "":
            out[key] = default
            continue
        if key in (
            "ApplicantIncome",
            "CoapplicantIncome",
            "LoanAmount",
            "Loan_Amount_Term",
        ):
            out[key] = int(float(raw))
        elif key == "Credit_History":
            out[key] = float(raw)
        else:
            out[key] = raw
    return out


def print_result(result: dict) -> None:
    print("\n--- Loan eligibility result ---")
    print(f"Decision:        {result['decision_label']}")
    print(f"P(eligible):     {result['probability_eligible']}")
    print(f"P(not eligible): {result['probability_not_eligible']}")
    print("-------------------------------\n")


def main() -> None:
    p = argparse.ArgumentParser(description="Loan eligibility prediction (CLI)")
    p.add_argument("--json", action="store_true", help="Read one JSON object from stdin")
    p.add_argument("--file", type=str, default=None, help="Path to JSON file with features")
    p.add_argument("--example", action="store_true", help="Run with a built-in example")
    args = p.parse_args()

    pipe = ensure_model()

    if args.example:
        values = default_example()
    elif args.file:
        values = json.loads(Path(args.file).read_text(encoding="utf-8"))
    elif args.json:
        line = sys.stdin.read().strip()
        if not line:
            print("No JSON on stdin.", file=sys.stderr)
            sys.exit(1)
        values = json.loads(line)
        missing = [k for k in FEATURE_ORDER if k not in values]
        if missing:
            print(f"Missing keys: {missing}", file=sys.stderr)
            sys.exit(1)
    else:
        values = interactive_inputs()

    result = predict_eligibility(pipe, values)
    print_result(result)


if __name__ == "__main__":
    main()
