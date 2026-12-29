"""Retrospective comparisons of inference policies and candidate assignment.

All contrasts use the paired task weights supplied by replay.py. Row zero
holds the observed tasks. The remaining rows give ordinary 95% percentiles.
"""
import csv
import math
from pathlib import Path

import numpy as np


NAMES = ("Haiku", "Sonnet", "Opus")
# Sonnet development results reported in the paper. These counts came from
# instruction selection and cannot be recovered from the evaluation ledger.
DEV_CORRECT = (42, 33, 21)  # out of 48 at each task size
DEV_MATCH_WRONG = 21      # selected instruction on the 48 incorrect candidates


def measures():
    """One indexed numeric record per row of outcomes.csv, in the same order."""
    with Path(__file__).with_name("policy.csv").open(encoding="ascii", newline="") as f:
        rows = list(csv.DictReader(f))
    if [int(r["row"]) for r in rows] != list(range(1, 649)):
        raise ValueError("Expected 648 sequential rows in policy.csv")
    x = {}
    for key in ("s1_output", "high_output", "policy_output", "s1_first",
                "output_delta", "thinking_delta", "wall_ms_delta"):
        a = np.array([float(r[key]) for r in rows]).reshape(216, 3)
        if not np.isfinite(a).all():
            raise ValueError(f"Non-finite {key}")
        if key.endswith("_output") and not ((a > 0) & (a == np.floor(a))).all():
            raise ValueError(f"Expected positive integer {key}")
        x[key] = a
    if not np.isin(x["s1_first"], [0, 1]).all() or (x["policy_output"] <= x["s1_output"]).any():
        raise ValueError("Invalid slot indicator or policy total")
    return x


def cochran_q(scores):
    """Equal slot success probabilities within one model, blocked by task."""
    nslot = scores.shape[1]
    by_slot, by_task = scores.sum(axis=0), scores.sum(axis=1)
    total = by_slot.sum()
    q = ((nslot - 1) * (nslot * (by_slot @ by_slot) - total ** 2)
         / (nslot * total - by_task @ by_task))
    # Asymptotic chi-squared survival for 2 or 4 degrees of freedom.
    if nslot not in (3, 5):
        raise ValueError("Expected three or five blind solves")
    return q, math.exp(-q / 2) * (1 + q / 2 if nslot == 5 else 1)


def sign_flip(differences):
    """Follow the protocol's sign stream for a new, post hoc two-sided test."""
    d = differences[differences != 0]
    raw = np.random.PCG64(20261111).random_raw(10_000 * d.size)
    signs = 1 - 2 * (raw >> np.uint64(63)).astype(int).reshape(10_000, d.size)
    extreme = np.count_nonzero(abs(signs @ d) >= abs(d.sum()))
    return (extreme + 1) / 10_001


def fisher_two_sided(accepted1, total1, accepted2, total2):
    """Condition on both margins and sum tables no more probable than observed."""
    accepted = accepted1 + accepted2
    weights = [math.comb(total1, i) * math.comb(total2, accepted - i)
               for i in range(min(total1, accepted) + 1)]
    return sum(v for v in weights if v <= weights[accepted1]) / sum(weights)


def run(data, paired):
    x = measures()
    right, match = data["s1_correct"], data["s2_match"]
    high = data["high_correct"]
    policy = match * right + data["adjudication_correct"]
    saved = data["adjudication_policy_usd"] - data["high_usd"]

    def interval(diff):
        values = (paired @ diff) / diff.size
        lo, hi = np.percentile(values[1:], [2.5, 97.5])
        return f"{values[0]:.5f} [{lo:.5f}, {hi:.5f}]"

    print("\nRetrospective inference policies. Mean output tokens (including reasoning).")
    print("         S1       Higher     Adjudication policy    Wrong/matched  Correct higher/policy")
    for j, label in enumerate((*NAMES, "All")):
        col = j if j < 3 else slice(None)
        tokens = [x[k][:, col].mean() for k in ("s1_output", "high_output", "policy_output")]
        wrong = (match * (1 - right))[:, col].sum()
        print(f"{label:<7}{tokens[0]:8.2f} {tokens[1]:10.2f} {tokens[2]:16.2f}"
              f"         {wrong:3}/{match[:, col].sum():3}"
              f"          {high[:, col].sum():3}/{policy[:, col].sum():3}")
    print("One higher-effort solve versus two low-effort solves with adjudication on disagreement")
    for j, label in enumerate(NAMES):
        print(f"{label:<7} accuracy gain (points) {interval(100 * (high-policy)[:, j])}"
              f"   USD saved per 1,000 {interval(1_000 * saved[:, j])}")
    print("Higher effort, Haiku minus Opus (accuracy points)", interval(100 * (high[:, 0]-high[:, 2])))

    print("\nCandidate assignment. Correct per slot out of 216 and retrospective Cochran Q.")
    all_scores = np.stack([data[f"s{i}_correct"] for i in range(1, 6)], axis=2)
    for j, (model, k) in enumerate(zip(NAMES, (5, 5, 3))):
        scores = all_scores[:, j, :k].astype(int)
        q, p = cochran_q(scores)
        print(f"{model:<7} {str(scores.sum(axis=0).tolist()):26} Q({k-1})={q:.5f}  p={p:.5f}"
              f"   S1 started first {int(x['s1_first'][:, j].sum())}")
    # Equal models, S1 minus other slots. Multiply each task's difference by
    # 12 (3 models times 4 slots) for exact integer comparisons of tied sums.
    diff = (right - np.nanmean(all_scores[:, :, 1:], axis=2)).mean(axis=1)
    p = sign_flip(np.rint(12 * diff).astype(int))
    print("S1 started first among blind solves", int(x["s1_first"].sum()), "of", right.size)
    print("S1 minus other slots, accuracy (points)", interval(100 * diff), f"sign-flip p={p:.5f}")
    for key in ("output_delta", "thinking_delta", "wall_ms_delta"):
        print("S1 minus other slots,", key, interval(x[key].mean(axis=1)))

    incorrect = 1 - right[:, 1]
    matched = int((incorrect * data["r1_match"][:, 1]).sum())
    n_dev = 144 - sum(DEV_CORRECT)
    p = fisher_two_sided(DEV_MATCH_WRONG, n_dev, matched, int(incorrect.sum()))
    print(f"Sonnet reviews on errors: development {DEV_MATCH_WRONG}/{n_dev},"
          f" evaluation {matched}/{incorrect.sum()}, two-sided Fisher p={p:.5f}")
    for label, rule in (("Blind agreement", match), ("Review", data["r1_match"])):
        errors = (1 - right) * rule
        print(f"{label}: {errors.sum()} wrong matches on {np.count_nonzero(errors.sum(axis=1))} tasks")
