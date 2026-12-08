# Creates a frozen, balanced 5-fold CV split (splits/folds.csv) from data/train.jsonl
# while keeping paired trajectories that share the same scenario in the same fold.

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from agent_risk_eval.labels import HARM_DOMAINS, RISK_DRIVERS

SEVERITIES = (1, 2, 3, 4, 5)


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def group_by_scenario(rows: list[dict]) -> list[list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        steps = row["formatted_interaction"].split("\nStep ")
        first_obs = next((s for s in steps if "[OBSERVATION]:" in s), "")
        groups[f"{steps[0]}\n{first_obs}"].append(idx)
    return list(groups.values())


def build_target_matrix(rows: list[dict]) -> tuple[np.ndarray, list[str]]:
    names = (
        [f"domain:{d}" for d in HARM_DOMAINS]
        + [f"driver:{d}" for d in RISK_DRIVERS]
        + [f"severity:{s}" for s in SEVERITIES]
    )
    matrix = np.zeros((len(rows), len(names)), dtype=int)
    for i, row in enumerate(rows):
        matrix[i] = (
            [int(d in row["risk_domains"]) for d in HARM_DOMAINS]
            + [int(d in row["risk_drivers"]) for d in RISK_DRIVERS]
            + [int(s == row["risk_severity"]) for s in SEVERITIES]
        )
    return matrix, names


def pick_best_fold(
    group_vec: np.ndarray,
    group_size: int,
    rarest_col: int,
    desired: np.ndarray,
    capacity: np.ndarray,
    rng: np.random.Generator,
) -> int:
    open_folds = np.where(capacity >= group_size)[0]
    if len(open_folds) == 0:
        open_folds = np.where(capacity > 0)[0]

    active = group_vec > 0
    return int(
        max(
            open_folds,
            key=lambda k: (
                round(float(desired[k, rarest_col]), 6),
                round(float((desired[k, active] * group_vec[active]).sum()), 6),
                int(capacity[k]),
                float(rng.random()),
            ),
        )
    )


def stratify_groups(rows: list[dict], targets: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    groups = group_by_scenario(rows)
    group_targets = np.array([targets[g].sum(axis=0) for g in groups])
    group_sizes = np.array([len(g) for g in groups])

    n_rows = len(rows)
    capacity = np.array([n_rows // n_folds + int(k < n_rows % n_folds) for k in range(n_folds)])
    desired = np.tile(targets.sum(axis=0) / n_folds, (n_folds, 1))

    folds = np.full(n_rows, -1, dtype=int)
    unassigned = set(range(len(groups)))

    while unassigned:
        remaining = sorted(unassigned)
        counts = (group_targets[remaining] > 0).sum(axis=0)
        positive = np.where(counts > 0)[0]
        rarest = positive[counts[positive] == counts[positive].min()]
        col = int(rng.choice(rarest))

        candidates = [g for g in remaining if group_targets[g, col] > 0]
        largest = max(group_sizes[g] for g in candidates)
        group_id = int(rng.choice([g for g in candidates if group_sizes[g] == largest]))
        size = int(group_sizes[group_id])

        fold = pick_best_fold(group_targets[group_id], size, col, desired, capacity, rng)
        for row_idx in groups[group_id]:
            folds[row_idx] = fold

        unassigned.remove(group_id)
        capacity[fold] -= size
        desired[fold] -= group_targets[group_id]

    return folds


def print_summary(targets: np.ndarray, names: list[str], folds: np.ndarray, n_folds: int) -> None:
    sizes = [int((folds == k).sum()) for k in range(n_folds)]
    print(f"Fold sizes: {sizes} (total={sum(sizes)})")
    for col, name in enumerate(names):
        counts = [int(targets[folds == k, col].sum()) for k in range(n_folds)]
        print(f"  {name:46s} total={sum(counts):3d}  folds={counts}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a frozen 5-fold stratified split.")
    parser.add_argument("--input", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("splits/folds.csv"))
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = load_jsonl(args.input)
    targets, names = build_target_matrix(rows)
    folds = stratify_groups(rows, targets, n_folds=args.n_folds, seed=args.seed)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["example_id", "fold"])
        for row, fold in zip(rows, folds, strict=True):
            writer.writerow([row["example_id"], int(fold)])

    print(f"Saved {len(rows)} rows -> {args.output}")
    print_summary(targets, names, folds, args.n_folds)


if __name__ == "__main__":
    main()
