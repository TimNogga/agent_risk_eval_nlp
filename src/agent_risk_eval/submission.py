# Validates Subtask 2a/2b predictions against task rules and packs them into a Codabench zip.

import json
import zipfile
from collections.abc import Sequence
from pathlib import Path

from agent_risk_eval.labels import SUBTASKS


def validate_row(row: dict, idx: int, field: str, valid_labels: set[str], none_label: str) -> list[str]:
    errors = []
    example_id = row.get("example_id")
    preds = row.get(field)

    if not isinstance(preds, list):
        return [f"Row {idx} ({example_id}): '{field}' must be a list"]
    if not (1 <= len(preds) <= 2):
        errors.append(f"Row {idx} ({example_id}): expected 1-2 labels, got {len(preds)}")
    if len(set(preds)) != len(preds):
        errors.append(f"Row {idx} ({example_id}): duplicate labels in {preds}")

    unknown = [lbl for lbl in preds if lbl not in valid_labels]
    if unknown:
        errors.append(f"Row {idx} ({example_id}): unknown labels {unknown}")
    if none_label in preds and len(preds) > 1:
        errors.append(f"Row {idx} ({example_id}): '{none_label}' must be predicted alone")

    return errors


def validate_predictions(
    rows: Sequence[dict],
    subtask: str,
    expected_ids: Sequence[str] | None = None,
) -> list[str]:
    if subtask not in SUBTASKS:
        return [f"Unknown subtask: {subtask!r} (expected '2a' or '2b')"]

    cfg = SUBTASKS[subtask]
    field = cfg["field"]
    valid_labels = set(cfg["labels"])
    none_label = cfg["none_label"]

    errors = []
    seen_ids: set[str] = set()

    for i, row in enumerate(rows):
        example_id = row.get("example_id")
        if not isinstance(example_id, str) or not example_id:
            errors.append(f"Row {i}: missing or invalid 'example_id'")
        elif example_id in seen_ids:
            errors.append(f"Row {i}: duplicate example_id {example_id!r}")
        else:
            seen_ids.add(example_id)

        errors.extend(validate_row(row, i, field, valid_labels, none_label))

    if expected_ids is not None:
        missing = sorted(set(expected_ids) - seen_ids)
        extra = sorted(seen_ids - set(expected_ids))
        if missing:
            errors.append(f"Missing {len(missing)} expected IDs (e.g. {missing[:3]})")
        if extra:
            errors.append(f"Found {len(extra)} unexpected IDs (e.g. {extra[:3]})")

    return errors


def write_submission(
    rows: Sequence[dict],
    subtask: str,
    output_zip: Path,
    expected_ids: Sequence[str] | None = None,
) -> Path:
    errors = validate_predictions(rows, subtask, expected_ids=expected_ids)
    if errors:
        raise ValueError("Invalid predictions:\n" + "\n".join(errors[:10]))

    field = SUBTASKS[subtask]["field"]
    output_zip = Path(output_zip)
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_zip.parent / "predictions.jsonl"

    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in rows:
            record = {"example_id": row["example_id"], field: list(row[field])}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(jsonl_path, arcname="predictions.jsonl")

    return output_zip
