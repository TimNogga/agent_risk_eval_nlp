"""Codabench submission validation and flat ZIP packaging for AgentRisk Subtasks 1, 2a, and 2b."""

from __future__ import annotations

import zipfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent_risk_eval.data import extract_example_id
from agent_risk_eval.taxonomy import (
    SubtaskSpec,
    canonicalize_label,
    get_subtask_spec,
    parse_risk_level,
)
from agent_risk_eval.utils import read_jsonl


@dataclass
class ValidationReport:
    is_valid: bool
    subtask: str
    n_records: int
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def validate_predictions(
    predictions_path: str | Path,
    subtask: str | SubtaskSpec,
    expected_ids: Sequence[str] | None = None,
) -> ValidationReport:
    """Validate a `predictions.jsonl` file against Codabench AgentRisk formatting constraints."""
    spec = get_subtask_spec(subtask) if isinstance(subtask, str) else subtask
    path = Path(predictions_path)
    errors: list[str] = []
    warnings: list[str] = []

    if not path.exists():
        return ValidationReport(
            is_valid=False,
            subtask=spec.subtask_id,
            n_records=0,
            errors=[f"Predictions file not found: {path}"],
        )

    if path.name != "predictions.jsonl":
        warnings.append(
            f"Input file is named '{path.name}'; when packaging for Codabench it will be archived as 'predictions.jsonl'."
        )

    try:
        records = read_jsonl(path)
    except ValueError as exc:
        return ValidationReport(
            is_valid=False,
            subtask=spec.subtask_id,
            n_records=0,
            errors=[str(exc)],
        )

    seen_ids: set[str] = set()
    for idx, rec in enumerate(records, start=1):
        try:
            ex_id = extract_example_id(rec)
        except KeyError as exc:
            errors.append(f"Line {idx}: {exc}")
            continue

        if ex_id in seen_ids:
            errors.append(f"Line {idx}: Duplicate example_id '{ex_id}'")
        seen_ids.add(ex_id)

        if spec.prediction_key not in rec:
            errors.append(
                f"Line {idx} ({ex_id}): Missing required key '{spec.prediction_key}'"
            )
            continue

        val: Any = rec[spec.prediction_key]
        if not spec.is_multilabel:
            try:
                parse_risk_level(val)
            except ValueError as exc:
                errors.append(f"Line {idx} ({ex_id}): {exc}")
        else:
            assert spec.labels is not None
            if not isinstance(val, list):
                errors.append(
                    f"Line {idx} ({ex_id}): '{spec.prediction_key}' must be a JSON array, got {type(val).__name__}"
                )
                continue

            if not (spec.min_labels <= len(val) <= spec.max_labels):
                errors.append(
                    f"Line {idx} ({ex_id}): Expected {spec.min_labels}-{spec.max_labels} labels, got {len(val)}"
                )

            canonical_labels: list[str] = []
            for raw_label in val:
                if not isinstance(raw_label, str):
                    errors.append(
                        f"Line {idx} ({ex_id}): Label must be a string, got {type(raw_label).__name__}"
                    )
                    continue
                try:
                    canonical = canonicalize_label(raw_label, spec.labels)
                    canonical_labels.append(canonical)
                    if canonical != raw_label:
                        warnings.append(
                            f"Line {idx} ({ex_id}): Label '{raw_label}' differs in casing/spacing from canonical '{canonical}'"
                        )
                except ValueError as exc:
                    errors.append(f"Line {idx} ({ex_id}): {exc}")

            if len(canonical_labels) != len(set(canonical_labels)):
                errors.append(f"Line {idx} ({ex_id}): Duplicate labels in {val}")

            if (
                spec.exclusive_none_label
                and spec.exclusive_none_label in canonical_labels
                and len(canonical_labels) > 1
            ):
                errors.append(
                    f"Line {idx} ({ex_id}): '{spec.exclusive_none_label}' must be used alone, got {canonical_labels}"
                )

    if expected_ids is not None:
        expected_set = {str(i) for i in expected_ids}
        missing = sorted(expected_set - seen_ids)
        extra = sorted(seen_ids - expected_set)
        if missing:
            errors.append(f"Missing {len(missing)} expected example_ids (first 5: {missing[:5]})")
        if extra:
            errors.append(f"Found {len(extra)} unexpected example_ids (first 5: {extra[:5]})")

    return ValidationReport(
        is_valid=len(errors) == 0,
        subtask=spec.subtask_id,
        n_records=len(records),
        errors=errors,
        warnings=warnings,
    )


def package_submission_zip(
    predictions_path: str | Path,
    output_zip_path: str | Path,
    subtask: str | SubtaskSpec,
    expected_ids: Sequence[str] | None = None,
) -> Path:
    """Validate `predictions.jsonl` and bundle it flat at the root of a Codabench `.zip` archive."""
    report = validate_predictions(predictions_path, subtask=subtask, expected_ids=expected_ids)
    if not report.is_valid:
        joined = "\n  - ".join(report.errors[:20])
        raise ValueError(
            f"Submission validation failed for Subtask {report.subtask} with {len(report.errors)} error(s):\n  - {joined}"
        )

    out_path = Path(output_zip_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(Path(predictions_path), arcname="predictions.jsonl")
    return out_path
