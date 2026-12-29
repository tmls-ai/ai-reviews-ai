"""Post hoc sensitivity to the 20 recurrent errors selected for author review.

Run python recurrent.py with NumPy installed. Keep the two CSVs and replay.py
alongside this script.
In recurrent.csv, task_row is the one-based index among the 216 distinct
tasks in outcomes.csv, each of which has three consecutive model rows.
occurrences counts the selected wrong integer across 13 blind calls.
small, middle, large indicate whether that integer was the model's initial
answer (S1). Each task has a single selected integer. The public outcomes
support replay of these sensitivities. Verifying selection and the flags
themselves requires the archived answers and keys.

Two separate scenarios apply to every subset of the 20 tasks.
1. Omit all three candidates and their checks for each selected task.
2. Retain each task and mark its selected value as correct alongside the
   original key. Exact integer agreement remains the criterion for acceptance.
   Only S1 correctness enters the primary ratio, even in cross-model pairs.
The ranges are extrema of point estimates. The additional-credit interval
holds the minimizing subset fixed and ignores uncertainty from selecting it.
"""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODELS = ("small", "middle", "large")
GATES = ("s2_match", "r1_match", "other_blind_match", "other_review_match")


def load():
    with (HERE / "outcomes.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if [r["model"] for r in rows] != list(MODELS) * 216:
        raise ValueError("Expected 216 tasks with rows in the prescribed model order.")
    correct = np.array([int(r["s1_correct"]) for r in rows]).reshape(216, 3)
    accept = np.array([[int(r[k]) for k in GATES] for r in rows]).reshape(216, 3, 4)
    if not np.isin(correct, [0, 1]).all() or not np.isin(accept, [0, 1]).all():
        raise ValueError("Candidate and match indicators must be binary.")
    with (HERE / "recurrent.csv").open(newline="", encoding="utf-8") as f:
        cases = list(csv.DictReader(f))
    idx = np.array([int(r["task_row"]) - 1 for r in cases])
    if len(idx) != 20 or len(set(idx)) != 20 or min(idx) < 0 or max(idx) >= 216:
        raise ValueError("Expected 20 distinct task indices between 1 and 216.")
    flag = np.array([[int(r[m]) for m in MODELS] for r in cases])
    if not np.isin(flag, [0, 1]).all() or (correct[idx] * flag).any():
        raise ValueError("Flags must be binary and identify incorrect candidates.")
    counts = np.array([int(r["occurrences"]) for r in cases])
    if (counts > 13).any() or (counts < 2).any() or (counts < flag.sum(axis=1)).any():
        raise ValueError("Inconsistent counts among the 13 blind solves.")
    print("Occurrences across blind calls", counts.sum())
    print("Initial answers with the selected value", flag.sum())
    print("Accepted among those answers", (flag[:, :, None] * accept[idx]).sum((0, 1)))
    return correct, accept, idx, flag


def ratio(c, f):
    # Correct and incorrect denominators cancel between the two gates
    # within each of the six paired comparisons. Keep the half-counts.
    z = np.log((c + 0.5) / (f + 0.5))
    return np.exp((z[..., 0::2] - z[..., 1::2]).mean(axis=(-2, -1)))


def report(name, c, f):
    print(name)
    print("  accepted", (c + f).sum(0), "wrong", f.sum(0))
    print(f"  blind-to-review LR+ ratio {ratio(c, f):.5f}")


def extrema(c, f, dc, df):
    # Rows encode task-level changes to the two sets of 3 x 4 counts.
    # All binary selections in batches of at most 8192 subsets.
    # Visit masks in ascending order. Ties keep the smallest mask, which
    # leaves out rows having no effect on any accepted count.
    lo, hi = np.inf, -np.inf
    selected = None
    for start in range(0, 2**len(dc), 8192):
        masks = np.arange(start, min(start + 8192, 2**len(dc)))
        take = (masks[:, None] >> np.arange(len(dc))) & 1
        cc = c + (take @ dc.reshape(len(dc), 12)).reshape(-1, 3, 4)
        ff = f + (take @ df.reshape(len(df), 12)).reshape(-1, 3, 4)
        values = ratio(cc, ff)
        i = values.argmin()
        if values[i] < lo:
            lo = values[i]
            selected = take[i].astype(bool)
        hi = max(hi, values.max())
    print(f"  minimum and maximum over all subsets {lo:.5f} {hi:.5f}")
    return selected


def sensitivity(right, gate, idx, flag, selected):
    import replay

    relabeled = right.copy()
    rows = idx[selected]
    relabeled[rows] += flag[selected]
    weights = replay.task_weights(decision=True)
    draws = replay.contrast(weights, relabeled, *np.moveaxis(gate, 2, 0))
    print("  Minimizing additional-credit subset, one-based task rows", *sorted(rows + 1))
    print(f"  Credited {flag[selected].sum()} candidates in {len(rows)} tasks.")
    print("  Nominal 95% interval, factor 1.10. Subset selection uncertainty excluded.")
    replay.report("  Fixed-subset LR+ ratio", draws, widen=1.10, log_scale=True)


def main():
    print("Check order", *GATES)
    right, gate, idx, flag = load()
    correct = right[:, :, None] * gate
    wrong = gate - correct
    c, f = correct.sum(0), wrong.sum(0)
    report("Original", c, f)
    report("Omit all 20 tasks", c - correct[idx].sum(0), f - wrong[idx].sum(0))
    extrema(c, f, -correct[idx], -wrong[idx])
    delta = flag[:, :, None] * gate[idx]
    report("Also credit all 20 values", c + delta.sum(0), f - delta.sum(0))
    selected = extrema(c, f, delta, -delta)
    sensitivity(right, gate, idx, flag, selected)


if __name__ == "__main__":
    main()
