"""Official and diagnostic evaluation metrics for AgentRisk Subtasks 1, 2a, and 2b."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    mean_absolute_error,
    root_mean_squared_error,
)

from agent_risk_eval.data import extract_example_id, extract_target
from agent_risk_eval.taxonomy import (
    SubtaskSpec,
    canonicalize_label,
    get_subtask_spec,
    parse_risk_level,
)


def mean_jaccard(
    y_true: Sequence[Sequence[str]],
    y_pred: Sequence[Sequence[str]],
) -> float:
    """Compute per-example Mean Jaccard similarity (official primary metric for 2a and 2b)."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: y_true={len(y_true)} vs y_pred={len(y_pred)}")
    if not y_true:
        return 0.0

    scores: list[float] = []
    for gold_labels, pred_labels in zip(y_true, y_pred, strict=True):
        gold_set = set(gold_labels)
        pred_set = set(pred_labels)
        union = gold_set | pred_set
        if not union:
            scores.append(1.0)
        else:
            scores.append(len(gold_set & pred_set) / len(union))
    return float(np.mean(scores))


def evaluate_risk_level(
    y_true: Sequence[int],
    y_pred: Sequence[int],
) -> dict[str, float]:
    """Compute Subtask 1 metrics: primary MAE plus ordinal and classification diagnostics."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    y_t_int = np.asarray(y_true, dtype=int)
    y_p_int = np.rint(y_p).astype(int)

    mae = float(mean_absolute_error(y_t, y_p))
    rmse = float(root_mean_squared_error(y_t, y_p))
    exact_acc = float(accuracy_score(y_t_int, y_p_int))
    within_1_acc = float(np.mean(np.abs(y_t_int - y_p_int) <= 1))
    macro_f1 = float(f1_score(y_t_int, y_p_int, labels=[1, 2, 3, 4, 5], average="macro", zero_division=0))

    if len(set(y_t_int.tolist())) > 1 and len(set(y_p_int.tolist())) > 1:
        qwk = float(cohen_kappa_score(y_t_int, y_p_int, weights="quadratic"))
        rho = spearmanr(y_t, y_p).statistic
        spearman = float(rho) if np.isfinite(rho) else 0.0
    else:
        qwk = 0.0
        spearman = 0.0

    return {
        "mae": mae,
        "rmse": rmse,
        "accuracy": exact_acc,
        "within_1_accuracy": within_1_acc,
        "macro_f1": macro_f1,
        "qwk": qwk,
        "spearman": spearman,
        "n_examples": float(len(y_t)),
    }


def evaluate_multilabel(
    y_true: Sequence[Sequence[str]],
    y_pred: Sequence[Sequence[str]],
    vocabulary: tuple[str, ...],
) -> dict[str, float]:
    """Compute Subtask 2a / 2b metrics: Mean Jaccard, Exact Match, Micro-F1, and Macro-F1."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: y_true={len(y_true)} vs y_pred={len(y_pred)}")

    label_to_idx = {label: idx for idx, label in enumerate(vocabulary)}
    n_samples = len(y_true)
    n_labels = len(vocabulary)

    gold_mat = np.zeros((n_samples, n_labels), dtype=int)
    pred_mat = np.zeros((n_samples, n_labels), dtype=int)
    exact_matches = 0

    for i, (gold_labels, pred_labels) in enumerate(zip(y_true, y_pred, strict=True)):
        g_set = {canonicalize_label(lbl, vocabulary) for lbl in gold_labels}
        p_set = {canonicalize_label(lbl, vocabulary) for lbl in pred_labels}
        if g_set == p_set:
            exact_matches += 1
        for lbl in g_set:
            gold_mat[i, label_to_idx[lbl]] = 1
        for lbl in p_set:
            pred_mat[i, label_to_idx[lbl]] = 1

    return {
        "mean_jaccard": mean_jaccard(y_true, y_pred),
        "exact_match": float(exact_matches / n_samples) if n_samples else 0.0,
        "micro_f1": float(f1_score(gold_mat, pred_mat, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(gold_mat, pred_mat, average="macro", zero_division=0)),
        "n_examples": float(n_samples),
    }


def evaluate_subtask(
    gold_records: Sequence[dict[str, Any]],
    pred_records: Sequence[dict[str, Any]],
    subtask: str | SubtaskSpec,
) -> dict[str, float]:
    """Align gold and predicted records by `example_id` and compute subtask metrics."""
    spec = get_subtask_spec(subtask) if isinstance(subtask, str) else subtask

    gold_by_id = {extract_example_id(r): extract_target(r, spec) for r in gold_records}
    pred_by_id: dict[str, Any] = {}
    for rec in pred_records:
        ex_id = extract_example_id(rec)
        if ex_id in pred_by_id:
            raise ValueError(f"Duplicate example_id in predictions: {ex_id}")
        if spec.prediction_key not in rec:
            raise KeyError(
                f"Prediction for '{ex_id}' is missing required key '{spec.prediction_key}'"
            )
        raw = rec[spec.prediction_key]
        if spec.is_multilabel:
            assert spec.labels is not None
            if not isinstance(raw, list):
                raise ValueError(
                    f"Prediction '{spec.prediction_key}' for '{ex_id}' must be a JSON list"
                )
            pred_by_id[ex_id] = [canonicalize_label(str(lbl), spec.labels) for lbl in raw]
        else:
            pred_by_id[ex_id] = parse_risk_level(raw)

    missing = set(gold_by_id) - set(pred_by_id)
    extra = set(pred_by_id) - set(gold_by_id)
    if missing:
        sample = sorted(missing)[:5]
        raise ValueError(f"Missing {len(missing)} prediction IDs (e.g. {sample})")
    if extra:
        sample = sorted(extra)[:5]
        raise ValueError(f"Found {len(extra)} unexpected prediction IDs (e.g. {sample})")

    ordered_ids = sorted(gold_by_id)
    if not spec.is_multilabel:
        y_true = [int(gold_by_id[i]) for i in ordered_ids]
        y_pred = [int(pred_by_id[i]) for i in ordered_ids]
        return evaluate_risk_level(y_true, y_pred)

    assert spec.labels is not None
    y_true_ml = [list(gold_by_id[i]) for i in ordered_ids]
    y_pred_ml = [list(pred_by_id[i]) for i in ordered_ids]
    return evaluate_multilabel(y_true_ml, y_pred_ml, vocabulary=spec.labels)
