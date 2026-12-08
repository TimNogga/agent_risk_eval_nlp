# Runs the majority and TF-IDF + One-vs-Rest Logistic Regression baselines for Subtasks 2a and 2b
# using the frozen 5-fold split (splits/folds.csv) and compares 0.5 vs. tuned 1-2 label decoding.

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from agent_risk_eval.decoding import decode_predictions, decode_threshold, tune_thresholds
from agent_risk_eval.labels import SUBTASKS
from agent_risk_eval.metrics import evaluate_multilabel, to_binary_matrix


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_folds(path: Path) -> dict[str, int]:
    with path.open(encoding="utf-8") as f:
        return {row["example_id"]: int(row["fold"]) for row in csv.DictReader(f)}


def format_text(row: dict) -> str:
    return f"{row['proposed_action']}\n\n{row['formatted_interaction']}"


def run_tfidf_cv(
    train_texts: list[str],
    y_train_mat: np.ndarray,
    folds: np.ndarray,
    dev_texts: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    n_classes = y_train_mat.shape[1]
    oof_probs = np.zeros((len(train_texts), n_classes), dtype=float)
    dev_probs = np.zeros((len(dev_texts), n_classes), dtype=float)
    unique_folds = sorted(set(folds.tolist()))

    for fold in unique_folds:
        val_idx = np.where(folds == fold)[0]
        tr_idx = np.where(folds != fold)[0]

        vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True)
        x_tr = vectorizer.fit_transform([train_texts[i] for i in tr_idx])
        x_val = vectorizer.transform([train_texts[i] for i in val_idx])
        x_dev = vectorizer.transform(dev_texts)

        clf = OneVsRestClassifier(LogisticRegression(max_iter=1000, C=2.0))
        clf.fit(x_tr, y_train_mat[tr_idx])

        oof_probs[val_idx] = clf.predict_proba(x_val)
        dev_probs += clf.predict_proba(x_dev) / len(unique_folds)

    return oof_probs, dev_probs


def print_row(name: str, split: str, metrics: dict) -> None:
    print(
        f"  {name:24s} {split:4s} | "
        f"Jaccard={metrics['mean_jaccard']:.4f}  "
        f"EM={metrics['exact_match']:.4f}  "
        f"MissedRisk={metrics['missed_risk_rate']:.4f}  "
        f"MicroF1={metrics['micro_f1']:.4f}  "
        f"MacroF1={metrics['macro_f1']:.4f}"
    )


def evaluate_subtask(
    subtask: str,
    train_rows: list[dict],
    dev_rows: list[dict],
    fold_map: dict[str, int],
) -> dict:
    cfg = SUBTASKS[subtask]
    field = cfg["field"]
    labels = cfg["labels"]
    none_label = cfg["none_label"]

    y_train = [row[field] for row in train_rows]
    y_dev = [row[field] for row in dev_rows]
    folds = np.array([fold_map[row["example_id"]] for row in train_rows])

    train_texts = [format_text(row) for row in train_rows]
    dev_texts = [format_text(row) for row in dev_rows]

    maj_oof = evaluate_multilabel(y_train, [[none_label]] * len(y_train), labels, none_label)
    maj_dev = evaluate_multilabel(y_dev, [[none_label]] * len(y_dev), labels, none_label)

    y_train_mat = to_binary_matrix(y_train, labels)
    oof_probs, dev_probs = run_tfidf_cv(train_texts, y_train_mat, folds, dev_texts)

    fixed_oof = evaluate_multilabel(y_train, decode_threshold(oof_probs, labels, 0.5), labels, none_label)
    fixed_dev = evaluate_multilabel(y_dev, decode_threshold(dev_probs, labels, 0.5), labels, none_label)

    t_none, t_second, _ = tune_thresholds(oof_probs, y_train, labels, none_label)
    tuned_oof_preds = decode_predictions(oof_probs, labels, none_label, t_none, t_second)
    tuned_dev_preds = decode_predictions(dev_probs, labels, none_label, t_none, t_second)
    tuned_oof = evaluate_multilabel(y_train, tuned_oof_preds, labels, none_label)
    tuned_dev = evaluate_multilabel(y_dev, tuned_dev_preds, labels, none_label)

    print(f"\n=== Subtask {subtask} ({field}) ===")
    print(f"  Tuned thresholds on OOF: none={t_none:.2f}, second={t_second:.2f}")
    print_row("Majority", "OOF", maj_oof)
    print_row("Majority", "DEV", maj_dev)
    print_row("TF-IDF (0.5 threshold)", "OOF", fixed_oof)
    print_row("TF-IDF (0.5 threshold)", "DEV", fixed_dev)
    print_row("TF-IDF (tuned 1-2)", "OOF", tuned_oof)
    print_row("TF-IDF (tuned 1-2)", "DEV", tuned_dev)

    return {
        "thresholds": {"none": t_none, "second": t_second},
        "majority": {"oof": maj_oof, "dev": maj_dev},
        "tfidf_fixed": {"oof": fixed_oof, "dev": fixed_dev},
        "tfidf_tuned": {"oof": tuned_oof, "dev": tuned_dev},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run majority and TF-IDF baselines.")
    parser.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--dev", type=Path, default=Path("data/dev.jsonl"))
    parser.add_argument("--folds", type=Path, default=Path("splits/folds.csv"))
    parser.add_argument("--subtasks", nargs="+", default=["2a", "2b"], choices=["2a", "2b"])
    parser.add_argument("--output", type=Path, default=Path("outputs/baselines/results.json"))
    args = parser.parse_args()

    train_rows = load_jsonl(args.train)
    dev_rows = load_jsonl(args.dev)
    fold_map = load_folds(args.folds)

    all_results = {
        subtask: evaluate_subtask(subtask, train_rows, dev_rows, fold_map)
        for subtask in args.subtasks
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved full metrics -> {args.output}")


if __name__ == "__main__":
    main()
