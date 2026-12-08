#!/usr/bin/env python3
"""Fast TF-IDF + linear baseline for AgentRisk Subtasks 1, 2a, and 2b."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer

from agent_risk_eval.data import (
    extract_example_id,
    extract_target,
    format_example_text,
    load_local_split,
)
from agent_risk_eval.metrics import evaluate_subtask
from agent_risk_eval.taxonomy import RISK_LEVEL_MAX, RISK_LEVEL_MIN, get_subtask_spec
from agent_risk_eval.utils import set_seed, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--eval-split", default="dev")
    parser.add_argument("--subtasks", nargs="+", default=["1", "2a", "2b"], choices=["1", "2a", "2b"])
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/predictions/tfidf_baseline"))
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _select_multilabel(
    probs: np.ndarray,
    classes: list[str],
    threshold: float,
    exclusive_none_label: str | None,
    max_labels: int = 2,
) -> list[str]:
    ranked = sorted(zip(classes, probs, strict=True), key=lambda x: x[1], reverse=True)
    selected = [label for label, prob in ranked if prob >= threshold][:max_labels]
    if not selected:
        selected = [ranked[0][0]]

    if exclusive_none_label and exclusive_none_label in selected and len(selected) > 1:
        if selected[0] == exclusive_none_label:
            selected = [exclusive_none_label]
        else:
            selected = [lbl for lbl in selected if lbl != exclusive_none_label]
    return selected


def run_subtask_1(train_records: list[dict], eval_records: list[dict], out_path: Path) -> None:
    x_train = [format_example_text(r) for r in train_records]
    y_train = [int(extract_target(r, "1")) for r in train_records]
    x_eval = [format_example_text(r) for r in eval_records]

    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True)),
            ("reg", Ridge(alpha=1.0)),
        ]
    )
    model.fit(x_train, y_train)
    raw_preds = model.predict(x_eval)
    int_preds = np.clip(np.rint(raw_preds), RISK_LEVEL_MIN, RISK_LEVEL_MAX).astype(int)

    pred_records = [
        {"example_id": extract_example_id(rec), "risk_level": int(pred)}
        for rec, pred in zip(eval_records, int_preds, strict=True)
    ]
    write_jsonl(pred_records, out_path)
    metrics = evaluate_subtask(eval_records, pred_records, "1")
    print(f"\n[Subtask 1] Predictions saved to {out_path}")
    print(json.dumps(metrics, indent=2))


def run_multilabel_subtask(
    subtask: str,
    train_records: list[dict],
    eval_records: list[dict],
    out_path: Path,
    threshold: float,
) -> None:
    spec = get_subtask_spec(subtask)
    assert spec.labels is not None

    x_train = [format_example_text(r) for r in train_records]
    y_train = [extract_target(r, spec) for r in train_records]
    x_eval = [format_example_text(r) for r in eval_records]

    mlb = MultiLabelBinarizer(classes=list(spec.labels))
    y_train_bin = mlb.fit_transform(y_train)

    vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), sublinear_tf=True)
    x_train_vec = vectorizer.fit_transform(x_train)
    x_eval_vec = vectorizer.transform(x_eval)

    clf = OneVsRestClassifier(LogisticRegression(max_iter=1000, class_weight="balanced"))
    clf.fit(x_train_vec, y_train_bin)
    prob_matrix = clf.predict_proba(x_eval_vec)

    pred_records = []
    for rec, probs in zip(eval_records, prob_matrix, strict=True):
        labels = _select_multilabel(
            probs=probs,
            classes=list(spec.labels),
            threshold=threshold,
            exclusive_none_label=spec.exclusive_none_label,
            max_labels=spec.max_labels,
        )
        pred_records.append(
            {"example_id": extract_example_id(rec), spec.prediction_key: labels}
        )

    write_jsonl(pred_records, out_path)
    metrics = evaluate_subtask(eval_records, pred_records, spec)
    print(f"\n[Subtask {spec.subtask_id}] Predictions saved to {out_path}")
    print(json.dumps(metrics, indent=2))


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    train_records = load_local_split(args.data_dir, args.train_split)
    eval_records = load_local_split(args.data_dir, args.eval_split)
    print(f"Loaded {len(train_records)} train and {len(eval_records)} eval records from {args.data_dir}")

    for subtask in args.subtasks:
        out_path = args.output_dir / f"subtask_{subtask}" / "predictions.jsonl"
        if subtask == "1":
            run_subtask_1(train_records, eval_records, out_path)
        else:
            run_multilabel_subtask(subtask, train_records, eval_records, out_path, args.threshold)


if __name__ == "__main__":
    main()
