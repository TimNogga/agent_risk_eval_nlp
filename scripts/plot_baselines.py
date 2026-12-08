# Reads outputs/baselines/results.json and saves comparison plots for Subtasks 2a and 2b.

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

MODELS = [
    ("majority", "Majority"),
    ("tfidf_fixed", "TF-IDF (0.5)"),
    ("tfidf_tuned", "TF-IDF (tuned 1-2)"),
]

METRICS = [
    ("mean_jaccard", "Mean Jaccard ↑"),
    ("exact_match", "Exact Match ↑"),
    ("macro_f1", "Macro-F1 ↑"),
    ("missed_risk_rate", "Missed-Risk ↓"),
]


def plot_overview(results: dict, split: str, out_path: Path) -> None:
    subtasks = list(results.keys())
    fig, axes = plt.subplots(1, len(subtasks), figsize=(6.5 * len(subtasks), 4.5), sharey=True)
    if len(subtasks) == 1:
        axes = [axes]

    x = np.arange(len(METRICS))
    width = 0.25

    for ax, subtask in zip(axes, subtasks, strict=True):
        for offset, (key, label) in enumerate(MODELS):
            vals = [results[subtask][key][split][m_key] for m_key, _ in METRICS]
            bars = ax.bar(x + (offset - 1) * width, vals, width, label=label)
            ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)

        ax.set_title(f"Subtask {subtask} ({split.upper()})")
        ax.set_xticks(x)
        ax.set_xticklabels([name for _, name in METRICS], fontsize=9)
        ax.set_ylim(0, 1.12)
        ax.grid(axis="y", linestyle="--", alpha=0.3)

    axes[0].set_ylabel("Score")
    axes[-1].legend(loc="upper right", fontsize=8)
    fig.suptitle(f"Baseline Comparison on {split.upper()}", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_per_class_f1(results: dict, split: str, out_path: Path) -> None:
    subtasks = list(results.keys())
    fig, axes = plt.subplots(1, len(subtasks), figsize=(7 * len(subtasks), 4.8))
    if len(subtasks) == 1:
        axes = [axes]

    for ax, subtask in zip(axes, subtasks, strict=True):
        per_class = results[subtask]["tfidf_tuned"][split]["per_class_f1"]
        items = sorted(per_class.items(), key=lambda kv: kv[1])
        labels = [k for k, _ in items]
        scores = [v for _, v in items]

        bars = ax.barh(labels, scores)
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=3)
        ax.set_title(f"Subtask {subtask} Per-Class F1 — TF-IDF Tuned ({split.upper()})")
        ax.set_xlim(0, 1.12)
        ax.set_xlabel("F1 Score")
        ax.grid(axis="x", linestyle="--", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot baseline evaluation metrics.")
    parser.add_argument("--input", type=Path, default=Path("outputs/baselines/results.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/baselines"))
    parser.add_argument("--split", choices=["oof", "dev"], default="dev")
    args = parser.parse_args()

    results = json.loads(args.input.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    overview_path = args.out_dir / f"baseline_overview_{args.split}.png"
    per_class_path = args.out_dir / f"per_class_f1_{args.split}.png"
    plot_overview(results, args.split, overview_path)
    plot_per_class_f1(results, args.split, per_class_path)

    print(f"Saved plots:\n  {overview_path}\n  {per_class_path}")


if __name__ == "__main__":
    main()
