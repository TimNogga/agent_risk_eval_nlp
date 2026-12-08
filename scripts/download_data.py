# Downloads the SemEval-2027 AgentRisk dataset from Hugging Face into data/*.jsonl.

import json
import os
from pathlib import Path

from datasets import load_dataset
from dotenv import load_dotenv

DATASET_ID = "AgentRisk/agentrisk-data-2027"
OUTPUT_DIR = Path("data")


def main() -> None:
    load_dotenv()
    dataset = load_dataset(DATASET_ID, token=os.getenv("HF_TOKEN") or None)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for split, rows in dataset.items():
        path = OUTPUT_DIR / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
        print(f"{split}: {len(rows)} -> {path}")


if __name__ == "__main__":
    main()
