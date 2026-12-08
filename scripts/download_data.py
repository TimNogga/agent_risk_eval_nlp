#!/usr/bin/env python3
"""Download the AgentRisk (SemEval-2027 Task 10) dataset from Hugging Face to local JSONL files."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from datasets import load_dataset
from dotenv import load_dotenv

from agent_risk_eval.data import DEFAULT_HF_DATASET
from agent_risk_eval.utils import write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        default=DEFAULT_HF_DATASET,
        help=f"Hugging Face dataset repository ID (default: {DEFAULT_HF_DATASET})",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional Hugging Face dataset config/subset name",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory where split JSONL files will be written",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    token = os.getenv("HF_TOKEN") or None

    print(f"Downloading dataset '{args.dataset}' (config={args.config})...")
    dataset_dict = load_dataset(args.dataset, name=args.config, token=token)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, split_ds in dataset_dict.items():
        records = [dict(row) for row in split_ds]
        out_file = args.output_dir / f"{split_name}.jsonl"
        write_jsonl(records, out_file)
        print(f"  Saved split '{split_name}': {len(records)} rows -> {out_file}")
        if records:
            print(f"    Columns: {list(records[0].keys())}")


if __name__ == "__main__":
    main()
