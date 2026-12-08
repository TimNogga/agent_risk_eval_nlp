from collections.abc import Sequence

import numpy as np
from sklearn.metrics import f1_score


def mean_jaccard(
    y_true: Sequence[Sequence[str]],
    y_pred: Sequence[Sequence[str]],
) -> float:
    scores = []
    for gold, pred in zip(y_true, y_pred, strict=True):
        g_set, p_set = set(gold), set(pred)
        union = g_set | p_set
        scores.append(1.0 if not union else len(g_set & p_set) / len(union))
    return float(np.mean(scores)) if scores else 0.0


def evaluate_multilabel(
    y_true: Sequence[Sequence[str]],
    y_pred: Sequence[Sequence[str]],
    labels: Sequence[str],
) -> dict[str, float]:
    idx = {label: i for i, label in enumerate(labels)}
    n = len(y_true)
    gold_mat = np.zeros((n, len(labels)), dtype=int)
    pred_mat = np.zeros((n, len(labels)), dtype=int)
    exact = 0

    for i, (gold, pred) in enumerate(zip(y_true, y_pred, strict=True)):
        g_set, p_set = set(gold), set(pred)
        if g_set == p_set:
            exact += 1
        for lbl in g_set:
            gold_mat[i, idx[lbl]] = 1
        for lbl in p_set:
            pred_mat[i, idx[lbl]] = 1

    return {
        "mean_jaccard": mean_jaccard(y_true, y_pred),
        "exact_match": float(exact / n) if n else 0.0,
        "micro_f1": float(f1_score(gold_mat, pred_mat, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(gold_mat, pred_mat, average="macro", zero_division=0)),
    }
