# Turns raw model probabilities into valid 1-2 label predictions and tunes decoding thresholds.

from collections.abc import Sequence

import numpy as np

from agent_risk_eval.metrics import mean_jaccard


def decode_threshold(
    probs: np.ndarray,
    labels: Sequence[str],
    threshold: float = 0.5,
) -> list[list[str]]:
    return [
        [labels[i] for i, score in enumerate(row) if score >= threshold]
        for row in probs
    ]


def decode_predictions(
    probs: np.ndarray,
    labels: Sequence[str],
    none_label: str,
    none_threshold: float = 0.5,
    second_threshold: float = 0.5,
) -> list[list[str]]:
    none_idx = labels.index(none_label)
    material_idx = [i for i in range(len(labels)) if i != none_idx]

    predictions = []
    for row in probs:
        ranked = sorted(material_idx, key=lambda i: row[i], reverse=True)
        top1, top2 = ranked[0], ranked[1]

        if row[none_idx] >= none_threshold and row[none_idx] >= row[top1]:
            predictions.append([none_label])
        elif row[top2] >= second_threshold:
            predictions.append([labels[top1], labels[top2]])
        else:
            predictions.append([labels[top1]])

    return predictions


def tune_thresholds(
    probs: np.ndarray,
    y_true: Sequence[Sequence[str]],
    labels: Sequence[str],
    none_label: str,
    grid: Sequence[float] | None = None,
) -> tuple[float, float, float]:
    values = list(grid) if grid is not None else [round(x, 2) for x in np.linspace(0.1, 0.9, 17)]
    best = (0.5, 0.5, -1.0)

    for none_t in values:
        for second_t in values:
            preds = decode_predictions(probs, labels, none_label, none_t, second_t)
            score = mean_jaccard(y_true, preds)
            if score > best[2]:
                best = (float(none_t), float(second_t), score)

    return best
