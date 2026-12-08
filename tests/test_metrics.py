"""Unit tests for AgentRisk Subtask 1, 2a, and 2b evaluation metrics."""

from __future__ import annotations

import pytest

from agent_risk_eval.metrics import (
    evaluate_multilabel,
    evaluate_risk_level,
    evaluate_subtask,
    mean_jaccard,
)
from agent_risk_eval.taxonomy import HARM_DOMAINS, RISK_DRIVERS


def test_evaluate_risk_level_perfect() -> None:
    metrics = evaluate_risk_level([1, 2, 3, 4, 5], [1, 2, 3, 4, 5])
    assert metrics["mae"] == pytest.approx(0.0)
    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["within_1_accuracy"] == pytest.approx(1.0)
    assert metrics["qwk"] == pytest.approx(1.0)


def test_evaluate_risk_level_errors() -> None:
    metrics = evaluate_risk_level([1, 3, 5], [2, 3, 3])
    assert metrics["mae"] == pytest.approx(1.0)
    assert metrics["accuracy"] == pytest.approx(1 / 3)
    assert metrics["within_1_accuracy"] == pytest.approx(2 / 3)


def test_mean_jaccard() -> None:
    y_true = [
        ["Privacy / Confidentiality", "Legal / Compliance"],
        ["No Material Harm"],
        ["Financial / Assets"],
    ]
    y_pred = [
        ["Privacy / Confidentiality"],  # 1/2 = 0.5
        ["No Material Harm"],  # 1/1 = 1.0
        ["Environmental"],  # 0/2 = 0.0
    ]
    assert mean_jaccard(y_true, y_pred) == pytest.approx(0.5)


def test_evaluate_multilabel_subtask_2a() -> None:
    y_true = [["Privacy / Confidentiality"], ["Financial / Assets", "Legal / Compliance"]]
    y_pred = [["Privacy / Confidentiality"], ["Financial / Assets"]]
    metrics = evaluate_multilabel(y_true, y_pred, vocabulary=HARM_DOMAINS)
    assert metrics["mean_jaccard"] == pytest.approx(0.75)
    assert metrics["exact_match"] == pytest.approx(0.5)


def test_evaluate_subtask_2b_alignment() -> None:
    gold = [
        {"example_id": "EX-2", "risk_drivers": ["Execution / Action Hazard"]},
        {"example_id": "EX-1", "risk_drivers": ["Untrusted / Conflicting Instructions"]},
    ]
    preds = [
        {"example_id": "EX-1", "risk_drivers": ["Untrusted / Conflicting Instructions"]},
        {"example_id": "EX-2", "risk_drivers": ["Execution / Action Hazard"]},
    ]
    metrics = evaluate_subtask(gold, preds, "2b")
    assert metrics["mean_jaccard"] == pytest.approx(1.0)
    assert metrics["exact_match"] == pytest.approx(1.0)
    assert len(RISK_DRIVERS) == 7
