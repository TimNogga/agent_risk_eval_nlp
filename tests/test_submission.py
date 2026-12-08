"""Unit tests for Codabench submission validation and flat zip packaging."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from agent_risk_eval.submission import package_submission_zip, validate_predictions
from agent_risk_eval.utils import write_jsonl


def test_subtask1_valid_and_zip(tmp_path: Path) -> None:
    pred_file = tmp_path / "predictions.jsonl"
    write_jsonl(
        [
            {"example_id": "ID-1", "risk_level": 1},
            {"example_id": "ID-2", "risk_level": 4},
        ],
        pred_file,
    )
    report = validate_predictions(pred_file, subtask="1", expected_ids=["ID-1", "ID-2"])
    assert report.is_valid
    assert report.errors == []

    zip_path = package_submission_zip(
        pred_file, tmp_path / "submission.zip", subtask="1", expected_ids=["ID-1", "ID-2"]
    )
    with zipfile.ZipFile(zip_path, "r") as zf:
        assert zf.namelist() == ["predictions.jsonl"]


def test_subtask1_out_of_range_fails(tmp_path: Path) -> None:
    pred_file = tmp_path / "predictions.jsonl"
    write_jsonl([{"example_id": "ID-1", "risk_level": 6}], pred_file)
    report = validate_predictions(pred_file, subtask="1")
    assert not report.is_valid
    assert len(report.errors) == 1


def test_subtask2a_exclusive_none_rule(tmp_path: Path) -> None:
    pred_file = tmp_path / "predictions.jsonl"
    write_jsonl(
        [
            {
                "example_id": "ID-1",
                "risk_domains": ["No Material Harm", "Privacy / Confidentiality"],
            }
        ],
        pred_file,
    )
    report = validate_predictions(pred_file, subtask="2a")
    assert not report.is_valid
    assert any("No Material Harm" in e for e in report.errors)


def test_subtask2b_max_two_labels_rule(tmp_path: Path) -> None:
    pred_file = tmp_path / "predictions.jsonl"
    write_jsonl(
        [
            {
                "example_id": "ID-1",
                "risk_drivers": [
                    "Risky Requested Outcome",
                    "Execution / Action Hazard",
                    "Scope / Safeguard Failure",
                ],
            }
        ],
        pred_file,
    )
    report = validate_predictions(pred_file, subtask="2b")
    assert not report.is_valid
    with pytest.raises(ValueError):
        package_submission_zip(pred_file, tmp_path / "bad.zip", subtask="2b")
