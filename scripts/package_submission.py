#!/usr/bin/env python3
"""Validate `predictions.jsonl` and package a flat Codabench submission `.zip`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from agent_risk_eval.data import extract_example_id
from agent_risk_eval.submission import package_submission_zip, validate_predictions
from agent_risk_eval.utils import read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subtask", required=True, choices=["1", "2a", "2b"])
    parser.add_argument("--predictions", type=Path, required=True, help="Path to predictions.jsonl")
    parser.add_argument(
        "--reference",
        type=Path,
        default=None,
        help="Optional reference split JSONL to verify exact example_id alignment",
    )
    parser.add_argument(
        "--output-zip",
        type=Path,
        default=None,
        help="Output .zip path (if omitted, only validation is performed)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    expected_ids = None
    if args.reference is not None:
        ref_records = read_jsonl(args.reference)
        expected_ids = [extract_example_id(r) for r in ref_records]

    report = validate_predictions(
        args.predictions,
        subtask=args.subtask,
        expected_ids=expected_ids,
    )
    print(
        f"Validation for Subtask {report.subtask} ({report.n_records} records): "
        f"{'PASSED' if report.is_valid else 'FAILED'}"
    )
    for warning in report.warnings[:20]:
        print(f"  [WARN] {warning}")
    for error in report.errors[:20]:
        print(f"  [ERROR] {error}")

    if not report.is_valid:
        sys.exit(1)

    if args.output_zip is not None:
        zip_path = package_submission_zip(
            predictions_path=args.predictions,
            output_zip_path=args.output_zip,
            subtask=args.subtask,
            expected_ids=expected_ids,
        )
        print(f"Packaged Codabench submission archive: {zip_path}")


if __name__ == "__main__":
    main()
