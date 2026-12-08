#!/usr/bin/env python3
"""Evaluate a `predictions.jsonl` file against a gold split for AgentRisk Subtasks 1, 2a, or 2b."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agent_risk_eval.metrics import evaluate_subtask
from agent_risk_eval.taxonomy import get_subtask_spec
from agent_risk_eval.utils import read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subtask", required=True, choices=["1", "2a", "2b"])
    parser.add_argument("--gold", type=Path, required=True, help="Path to gold JSONL file")
    parser.add_argument("--predictions", type=Path, required=True, help="Path to predictions.jsonl")
    parser.add_argument(
        "--save-json",
        type=Path,
        default=None,
        help="Optional path to save computed metrics as JSON",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    spec = get_subtask_spec(args.subtask)
    gold_records = read_jsonl(args.gold)
    pred_records = read_jsonl(args.predictions)

    metrics = evaluate_subtask(gold_records, pred_records, spec)
    direction = "higher is better" if spec.higher_is_better else "lower is better"
    print(f"=== Subtask {spec.subtask_id}: {spec.name} ===")
    print(f"Primary metric ({spec.primary_metric}, {direction}): {metrics[spec.primary_metric]:.4f}")
    print(json.dumps(metrics, indent=2))

    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(f"Saved metrics to {args.save_json}")


if __name__ == "__main__":
    main()
