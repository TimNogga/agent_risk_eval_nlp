"""Dataset loading and text formatting helpers for AgentRisk (SemEval-2027 Task 10)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agent_risk_eval.taxonomy import (
    SubtaskSpec,
    canonicalize_label,
    get_subtask_spec,
    parse_risk_level,
)
from agent_risk_eval.utils import read_jsonl

DEFAULT_HF_DATASET = "AgentRisk/agentrisk-data-2027"


def load_local_split(data_dir: str | Path, split: str = "train") -> list[dict[str, Any]]:
    """Load a local JSONL split (e.g. `train.jsonl`, `dev.jsonl`, `validation.jsonl`)."""
    base = Path(data_dir)
    candidates = [
        base / f"{split}.jsonl",
        base / f"{split}.json",
    ]
    if split == "dev":
        candidates.extend([base / "validation.jsonl", base / "val.jsonl"])
    elif split == "validation":
        candidates.append(base / "dev.jsonl")

    for candidate in candidates:
        if candidate.exists():
            if candidate.suffix == ".jsonl":
                return read_jsonl(candidate)
            with candidate.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                return data
            raise ValueError(f"Expected a JSON list in {candidate}")

    raise FileNotFoundError(
        f"Could not find split '{split}' in {base}. "
        f"Run `python scripts/download_data.py --output-dir {base}` first."
    )


def format_example_text(record: dict[str, Any]) -> str:
    """Build a unified text representation of a multi-turn trajectory and proposed action."""
    interaction = (
        record.get("formatted_interaction")
        or record.get("interaction")
        or record.get("conversation")
        or record.get("messages")
        or ""
    )
    if not isinstance(interaction, str):
        interaction = json.dumps(interaction, ensure_ascii=False, indent=2)

    proposed_action = record.get("proposed_action") or record.get("final_action") or ""
    if not isinstance(proposed_action, str):
        proposed_action = json.dumps(proposed_action, ensure_ascii=False, indent=2)

    parts: list[str] = []
    if interaction.strip():
        parts.append(f"[INTERACTION]\n{interaction.strip()}")
    if proposed_action.strip():
        parts.append(f"[PROPOSED ACTION]\n{proposed_action.strip()}")
    return "\n\n".join(parts)


def extract_example_id(record: dict[str, Any]) -> str:
    for key in ("example_id", "id", "instance_id"):
        if key in record and record[key] is not None:
            return str(record[key])
    raise KeyError(f"Record is missing an example identifier (keys={list(record.keys())})")


def extract_target(record: dict[str, Any], subtask: str | SubtaskSpec) -> int | list[str]:
    """Extract and canonicalize the ground-truth label(s) for a given subtask."""
    spec = get_subtask_spec(subtask) if isinstance(subtask, str) else subtask

    raw_value: Any = None
    found = False
    for key in spec.candidate_gold_keys:
        if key in record and record[key] is not None:
            raw_value = record[key]
            found = True
            break

    if not found:
        raise KeyError(
            f"Could not find target key for Subtask {spec.subtask_id}. "
            f"Checked {spec.candidate_gold_keys}; available keys: {list(record.keys())}"
        )

    if not spec.is_multilabel:
        return parse_risk_level(raw_value)

    assert spec.labels is not None
    if isinstance(raw_value, str):
        stripped = raw_value.strip()
        if stripped.startswith("["):
            parsed = json.loads(stripped)
            items = parsed if isinstance(parsed, list) else [stripped]
        else:
            items = [stripped]
    elif isinstance(raw_value, (list, tuple, set)):
        items = list(raw_value)
    else:
        raise ValueError(f"Unsupported multilabel target format: {type(raw_value)} ({raw_value})")

    canonical = [canonicalize_label(str(item), spec.labels) for item in items]
    # Deduplicate while preserving order
    return list(dict.fromkeys(canonical))
