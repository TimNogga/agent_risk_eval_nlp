# Evaluation metrics for Subtasks 2a and 2b (Jaccard, exact match, F1, missed-risk rate).

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import f1_score


def mean_jaccard(y_true: Sequence[Sequence[str]], y_pred: Sequence[Sequence[str]]) -> float:
    if not y_true:
        return 0.0
    scores = []
    for gold, pred in zip(y_true, y_pred, strict=True):
        g, p = set(gold), set(pred)
        union = g | p
        scores.append(1.0 if not union else len(g & p) / len(union))
    return float(np.mean(scores))


def exact_match(y_true: Sequence[Sequence[str]], y_pred: Sequence[Sequence[str]]) -> float:
    if not y_true:
        return 0.0
    matches = sum(set(g) == set(p) for g, p in zip(y_true, y_pred, strict=True))
    return matches / len(y_true)


def missed_risk_rate(
    y_true: Sequence[Sequence[str]],
    y_pred: Sequence[Sequence[str]],
    none_label: str,
) -> float:
    risky = [
        (g, p)
        for g, p in zip(y_true, y_pred, strict=True)
        if any(lbl != none_label for lbl in g)
    ]
    if not risky:
        return 0.0
    missed = sum(none_label in p for _, p in risky)
    return missed / len(risky)


def to_binary_matrix(label_sets: Sequence[Sequence[str]], labels: Sequence[str]) -> np.ndarray:
    label_to_col = {label: col for col, label in enumerate(labels)}
    matrix = np.zeros((len(label_sets), len(labels)), dtype=int)
    for row, item_labels in enumerate(label_sets):
        for label in item_labels:
            matrix[row, label_to_col[label]] = 1
    return matrix


def evaluate_multilabel(
    y_true: Sequence[Sequence[str]],
    y_pred: Sequence[Sequence[str]],
    labels: Sequence[str],
    none_label: str | None = None,
) -> dict:
    gold = to_binary_matrix(y_true, labels)
    pred = to_binary_matrix(y_pred, labels)
    class_f1 = f1_score(gold, pred, average=None, zero_division=0)

    metrics = {
        "mean_jaccard": mean_jaccard(y_true, y_pred),
        "exact_match": exact_match(y_true, y_pred),
        "micro_f1": float(f1_score(gold, pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(gold, pred, average="macro", zero_division=0)),
        "per_class_f1": {lbl: float(score) for lbl, score in zip(labels, class_f1, strict=True)},
    }
    if none_label is not None:
        metrics["missed_risk_rate"] = missed_risk_rate(y_true, y_pred, none_label)
    return metrics
