"""Replay the comparison of blind agreement and review from outcomes.csv with Python and NumPy.

All weights index tasks and retain all models and paired decisions.
Row zero of each bootstrap array is the observed sample.
"""
import csv
from itertools import product
from pathlib import Path

import numpy as np


FAMILIES = ["assignment", "count", "paths", "routing", "schedule", "selection"]
MODELS = ["small", "middle", "large"]  # IDs in the ledger
MODEL_NAMES = ["Haiku", "Sonnet", "Opus"]
SIZE = np.tile(np.repeat([1, 2, 3], 12), len(FAMILIES))
N = len(SIZE)
TOTAL = N * len(MODELS)
DRAWS = 10_000
WIDEN = np.sqrt(12 / 11)


def load():
    """Read each numeric column as a task-by-model array."""
    with Path(__file__).resolve().with_name("outcomes.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    keys = [(r["family"], int(r["size"]), int(r["ordinal"]), r["model"]) for r in rows]
    if keys != list(product(FAMILIES, range(1, 4), range(1, 13), MODELS)):
        raise ValueError("Expected 648 rows in family, size, ordinal, model order.")
    data = {}
    for name in list(rows[0])[4:]:
        partial = name in ("s4_correct", "s5_correct", "high_blind_match", "high_review_match")
        numeric = float if partial or name.endswith("_usd") else int
        a = np.array([numeric(r[name] or "nan") for r in rows]).reshape(N, 3)
        if partial:
            valid = np.isnan(a[:, 2]).all() and np.isin(a[:, :2], [0, 1]).all()
        elif name.endswith("_usd"):
            valid = np.isfinite(a).all() and (a >= 0).all()
        elif name.endswith(("_rank", "_matches", "_slots", "_pairs")):
            valid = (a >= 0).all()
        else:
            valid = np.isin(a, [0, 1]).all()
        if not valid:
            raise ValueError(f"Invalid values in column {name}.")
        data[name] = a
    if (data["s1_rank"] < 1).any():
        raise ValueError("Every candidate must have a positive confidence rank.")
    for slot in ("s2", "r1"):
        if not np.array_equal(data[slot + "_match"], data[slot + "_rank"] > 0):
            raise ValueError(f"Positive ranks must mark exactly the matches in {slot}.")
    for key, counts in (("same", [4, 4, 2]), ("cross", [5, 3, 5])):
        slots = data[key + "_slots"]
        if (slots != counts).any() or (data[key + "_matches"] > slots).any():
            raise ValueError(f"Inconsistent {key}-model checker counts.")
    for rule in ("adjudication_correct", "tiebreak_correct"):
        if (data[rule] * data["s2_match"]).any():
            raise ValueError(f"{rule} applies only to disagreements.")
    return data


def task_weights(decision):
    """Draw 12 tasks with replacement in each of 18 family-by-size strata."""
    w = np.ones((DRAWS + 1, N), dtype=int)
    if decision:
        # The prespecified bootstrap uses raw PCG64 integers modulo 12.
        raw = np.random.PCG64(20261110).random_raw(DRAWS * N)
        strata = enumerate(raw.reshape(18, DRAWS, 12) % 12)
    else:
        # The retrospective program visited selection, assignment, routing,
        # schedule, count, paths in that order, then sizes 1 to 3 in each.
        # Keep the original draw sequence but return columns in CSV order.
        rng = np.random.Generator(np.random.PCG64(20261210))
        order = [15, 16, 17, 0, 1, 2, 9, 10, 11, 12, 13, 14, 3, 4, 5, 6, 7, 8]
        strata = ((k, rng.choice(12, (DRAWS, 12))) for k in order)
    for k, draw in strata:
        w[1:, 12*k : 12*k+12] = (draw[:, :, None] == np.arange(12)).sum(axis=1)
    return w


def report(label, values, widen=1, log_scale=False):
    """Compute both percentile endpoints, widen if specified, then transform."""
    point = values[0]
    ends = np.percentile(values[1:], [2.5, 97.5])
    result = np.r_[point, point + widen * (ends - point)]
    value, lo, hi = np.exp(result) if log_scale else result
    print(f"{label:<50} {value:10.5f}   [{lo:10.5f}, {hi:10.5f}]")


def log_lr(w, right, gate):
    """Half-corrected log LR for each resample and candidate model."""
    num = (w @ (right * gate) + 0.5) / (w @ right + 1)
    den = (w @ ((1 - right) * gate) + 0.5) / (w @ (1 - right) + 1)
    return np.log(num / den)


def contrast(w, right, blind, review, cross_blind, cross_review):
    same = log_lr(w, right, blind) - log_lr(w, right, review)
    cross = log_lr(w, right, cross_blind) - log_lr(w, right, cross_review)
    return ((same + cross) / 2).mean(axis=1)


def primary(d, w):
    print("\nCandidate checks, pooled counts and geometric mean positive LRs")
    right = d["s1_correct"]
    blind, review = d["s2_match"], d["r1_match"]
    gates = [blind, review, d["other_blind_match"], d["other_review_match"]]
    labels = ["Same blind", "Same review", "Other blind", "Other review"]
    for label, gate in zip(labels, gates):
        lr = np.exp(log_lr(w[:1], right, gate).mean())
        print(f"{label:<15} correct {np.sum(gate*right):3}  wrong {np.sum(gate*(1-right)):2}"
              f"  coverage {100*gate.mean():6.2f}%  LR+ {lr:.4f}")
    print("Same-model checks, acceptance by candidate correctness (pooled)")
    for label, gate in zip(labels[:2], gates[:2]):
        print(f"{label:<15} correct {100*(gate*right).sum()/right.sum():.3f}%  "
              f"incorrect {100*(gate*(1-right)).sum()/(1-right).sum():.3f}%")
    for label, group in [("both", blind * review), ("blind only", blind * (1-review)),
                         ("review only", (1-blind) * review), ("neither", (1-blind) * (1-review))]:
        print(f"{label:<15} candidates {group.sum():3}  wrong {(group*(1-right)).sum():3}")

    print("\nPrespecified decision and accuracy gain (fraction)")
    report("Blind / review LR+ ratio (decision interval)",
           contrast(w, right, *gates), 1.10, log_scale=True)
    disagreement = 1 - blind
    adj, tie = d["adjudication_correct"], d["tiebreak_correct"]
    print(f"Disagreements {disagreement.sum()}, adjudication correct {adj.sum()}, "
          f"tie-break correct {tie.sum()}")
    gain = (w @ (adj - tie) / (w @ disagreement)).mean(axis=1)
    report("Adjudication minus tie-break, mean over models", gain, WIDEN)

    print("\nTask size, finite-cell widening sqrt(12/11)")
    # The equal-size estimate uses the joint bootstrap. Each separate size
    # restarts the primary stream, equivalent to taking its first 72 columns.
    by_size = []
    for size in [1, 2, 3]:
        keep = SIZE == size
        inputs = [v[keep] for v in [right, *gates]]
        by_size.append(contrast(w[:, keep], *inputs))
        single = contrast(w[:, :keep.sum()], *inputs)
        report(f"Size {size}, blind / review LR+", single, WIDEN, log_scale=True)
    report("Retrospective equal-size geometric mean", np.mean(by_size, axis=0), WIDEN, log_scale=True)


def likelihood(d, w):
    """Use the exploratory task weights, including the observed sample in row zero."""
    right = d["s1_correct"]
    blind, review = d["s2_match"], d["r1_match"]
    other_blind, other_review = d["other_blind_match"], d["other_review_match"]
    n_right, n_wrong = w @ right, w @ (1 - right)

    def diagnostics(gate):
        # Half a count per cell, before averaging over candidate models.
        alpha = (w @ (gate * right) + 0.5) / (n_right + 1)
        rho = (w @ (gate * (1 - right)) + 0.5) / (n_wrong + 1)
        pos = np.log(alpha / rho)
        neg = np.log((1 - alpha) / (1 - rho))
        return np.stack([pos, neg, pos - neg, alpha - rho]).mean(axis=2)

    def show(label, scores):
        for name, values in zip(["LR+", "LR-", "DOR", "J"], scores):
            report(f"{label}  {name}", values, log_scale=name != "J")

    print("\nRetrospective diagnostics, ordinary paired task percentiles")
    print("Geometric means of ratios and arithmetic means of J across models.")
    same_b, same_r = diagnostics(blind), diagnostics(review)
    other_b, other_r = diagnostics(other_blind), diagnostics(other_review)
    answer = diagnostics(d["a1_match"])
    show("Same blind", same_b)
    show("Same review", same_r)
    show("Other blind", other_b)
    show("Other review", other_r)
    show("Same answer only", answer)
    print("Blind / review for each ratio, blind minus review for Youden J")
    show("Same", same_b - same_r)
    show("Other", other_b - other_r)
    show("Mean (unwidened)", (same_b - same_r + other_b - other_r) / 2)
    first = same_b[0] - answer[0]
    second = answer[0] - same_r[0]
    report("Blind / answer only LR+", first, log_scale=True)
    report("Answer only / review LR+", second, log_scale=True)
    report("Second LR+ ratio / first", second - first, log_scale=True)
    for name, gate in [("Blind", blind), ("Review", review)]:
        wrong = gate * (1 - right)
        print(f"{name}: {wrong.sum()} wrong accepts on {wrong.any(axis=1).sum()} distinct tasks")

    # Within each family and size, retain checker type and candidate model.
    # The last axis counts blind correct, blind wrong, review correct, review wrong.
    b = np.stack([blind, other_blind], axis=1)
    r = np.stack([review, other_review], axis=1)
    y = right[:, None, :]
    accepts = np.stack([b*y, b*(1-y), r*y, r*(1-y)], axis=-1)
    cells = []
    for start in range(0, len(right), 12):
        ix = slice(start, start + 12)
        counts = w[:, ix] @ accepts[ix].reshape(12, -1)
        cells.append(counts.reshape(len(w), 2, 3, 4))
    cells = np.stack(cells)
    sizes = cells.reshape(6, 3, len(w), 2, 3, 4).sum(axis=0)

    def mh(strata):
        # Pool models within checker type. Empty strata contribute zero.
        # Resampling retains paired decisions, including joint acceptances.
        pooled = strata.sum(axis=-2)
        bc, bw, rc, rw = np.moveaxis(pooled, -1, 0)
        total = np.maximum(pooled.sum(axis=-1), 1)
        num = (bc * rw / total).sum(axis=0)
        den = (bw * rc / total).sum(axis=0)
        return np.log(num / den).mean(axis=-1)

    print("\nRetrospective LR+ summaries pooling candidate models within checker type")
    report("Unstratified, raw counts", mh(sizes.sum(axis=0, keepdims=True)), log_scale=True)
    report("Mantel-Haenszel by size", mh(sizes), log_scale=True)
    family_size = mh(cells)
    report("Mantel-Haenszel by family and size", family_size, log_scale=True)
    print(f"Family and size: {100*(family_size[1:] <= 0).mean():.2f}% of ratios at or below 1")

    def log_ratio(counts):
        bc, bw, rc, rw = np.moveaxis(counts + 0.5, -1, 0)
        return np.log(bc * rw / (bw * rc))

    # Reciprocal cell counts provide working weights only. Recompute them
    # in every paired resample. They do not give a paired sampling variance.
    pooled = sizes.sum(axis=-2)
    log_by_size = log_ratio(pooled)
    weight = 1 / (1 / (pooled + 0.5)).sum(axis=-1)
    weighted = (weight * log_by_size).sum(axis=0) / weight.sum(axis=0)
    report("Inverse-variance weights by size", weighted.mean(axis=1), log_scale=True)
    report("Equal sizes 2 and 3", log_by_size[1:].mean(axis=(0, 2)), log_scale=True)

    def risk_gap(counts):
        bc, bw, rc, rw = np.moveaxis(counts[:, 0].sum(axis=1), -1, 0)
        return 100 * (rw / (rc + rw) - bw / (bc + bw))

    print("\nRetrospective size splits, equal log weights for all six model pairs")
    logs = log_ratio(sizes).mean(axis=(2, 3))
    for i, group in enumerate(sizes):
        rest = sizes.sum(axis=0) - group
        complement = log_ratio(rest).mean(axis=(1, 2))
        report(f"Omit size {i+1}, blind / review LR+", complement, log_scale=True)
        report(f"Size {i+1} LR+ ratio / rest", logs[i] - complement, log_scale=True)
        report(f"Size {i+1} minus rest, same-model risk gap (pt)",
               risk_gap(group) - risk_gap(rest))
    report("LR+ ratio multiplier per size step", (logs[2] - logs[0]) / 2, log_scale=True)
    report("Equal sizes 2 and 3, six pairs", logs[1:].mean(axis=0), log_scale=True)


def assigned_solve(d, w):
    print("\nBlind-solve assignment and higher-effort sensitivity")
    solves = np.stack([d[f"s{k}_correct"] for k in range(1, 6)], axis=2)
    for j, name in enumerate(MODEL_NAMES):
        errors = 1 - solves[:, j, :]
        print(f"{name:<7} S1 errors {int(errors[:,0].sum())}/{N}  "
              f"all blind errors {int(np.nansum(errors))}/{np.isfinite(errors).sum()}")
    # Keep S1 and review fixed. Within each model average the blind
    # match indicators over eligible slots before computing the LRs.
    same = d["same_matches"] / d["same_slots"]
    print(f"Mean under same-model slot averaging: {(same*(1-d['s1_correct'])).sum():.2f}"
          f" wrong in {same.sum():.2f} accepts")
    pooled = contrast(w, d["s1_correct"], same, d["r1_match"],
                      d["cross_matches"] / d["cross_slots"], d["other_review_match"])
    report("All eligible blind checker slots (S1 fixed)", pooled, log_scale=True)
    for j, name in enumerate(MODEL_NAMES[:2]):
        right = d["high_correct"][:, j]
        if min(right.sum(), (1 - right).sum()) < 30:
            print(f"{name} at higher effort, {(1-right).sum()} errors, below the minimum of 30")
            continue
        print(f"{name} higher-effort coverage: blind {100*d['high_blind_match'][:,j].mean():.2f}%, "
              f"review {100*d['high_review_match'][:,j].mean():.2f}%")
        diff = (log_lr(w, right, d["high_blind_match"][:, j])
                - log_lr(w, right, d["high_review_match"][:, j]))
        report(f"{name} at higher effort, same blind / review LR+", diff, WIDEN, log_scale=True)


def joint_errors(d):
    print("\nPost hoc simulation, fitted and observed rates of two errors")
    for j, name in enumerate(MODEL_NAMES):
        slots = (5, 5, 3)[j]
        errors = sum(1 - d[f"s{i}_correct"][:,j] for i in range(1,slots+1))
        p = np.array([errors[SIZE == k].mean()/slots for k in [1,2,3]])
        # Same fitted spread as recalibrate.py: sqrt(3 * .019781), rounded.
        amp = np.minimum(np.minimum(.2436, p), .99-p)
        # The uniform task effect has mean zero and variance 1/3.
        fit = np.mean(p*p + amp*amp/3)
        obs = np.mean(errors*(errors-1)) / (slots*(slots-1))
        print(f"{name:<7} fitted {100*fit:.2f}%  observed {100*obs:.2f}%")


def risks(d, w):
    fixed = d["s1_correct"]
    review = d["r1_correct"]
    print(f"\nReview corrected {((1-fixed)*review).sum()} of {(1-fixed).sum()} errors "
          f"and introduced {(fixed*(1-review)).sum()} errors in {fixed.sum()} correct answers.")
    print("\nUnmodified same-model checks, wrong / accepted and risk gap in points")
    for size in [0, 1, 2, 3]:
        keep = SIZE == size if size else np.ones(N, dtype=bool)
        label = f"Size {size}" if size else "All sizes"
        rates = []
        for name, key in [("blind", "s2_match"), ("review", "r1_match")]:
            accepts = d[key][keep]
            wrong = accepts * (1 - d["s1_correct"][keep])
            rates.append((w[:, keep] @ wrong.sum(axis=1)) / (w[:, keep] @ accepts.sum(axis=1)))
            label += f"  {name} {wrong.sum()}/{accepts.sum()}"
        report(label, 100 * (rates[1] - rates[0]))


def third_call(d, w):
    print("\nAfter blind agreement, third call must also match S1")
    metrics = []
    for name, match, cost in [("Review", "r1_match", "review_added_usd"),
                              ("Third blind", "s3_match", "third_added_usd")]:
        gate = d["s2_match"] * d[match]
        accepts = w @ gate.sum(axis=1)
        wrong = w @ (gate * (1 - d["s1_correct"])).sum(axis=1)
        print(f"{name}, {wrong[0]} errors among {accepts[0]} accepts")
        metrics.append([100 * accepts / TOTAL, 100 * wrong / accepts,
                        1000 * (w @ d[cost].sum(axis=1)) / TOTAL])
    for label, a, b in zip(["coverage (%)", "risk (%)", "added USD per 1,000"],
                           metrics[0], metrics[1]):
        report("Review " + label, a)
        report("Third blind " + label, b)
        report("Review minus third blind " + label.replace("%", "points"), a - b)


def expected_errors(w, target, gate, ranks, wrong):
    """Take the highest ranks first. Average over uniform ties at the cutoff."""
    left = target.copy()
    total = np.zeros(len(w))
    for rank in np.unique(ranks[gate == 1])[::-1]:
        members = gate * (ranks == rank)
        count = w @ members
        take = np.minimum(count, left)
        total += take * (w @ (members * wrong)) / np.maximum(count, 1)
        left -= take
    if left.any():
        raise ValueError("The quota exceeds the available matches.")
    return total


def matched(d, w):
    print("\nMatched coverage, expected errors and review minus blind risk (points)")
    blind, review = d["s2_match"], d["r1_match"]
    zero = np.zeros_like(blind)
    rules = [("Uniform", zero, zero), ("Initial", d["s1_rank"], d["s1_rank"]),
             ("Checker", d["s2_rank"], d["r1_rank"])]
    for width in [N, 12]:
        print("Within model" if width == N else "Within model, family and size")
        counts = np.zeros(len(w), dtype=int)
        errors = np.zeros((len(rules), 2, len(w)))
        for first in range(0, N, width):
            ix = slice(first, first + width)
            weights = w[:, ix]
            for j in range(3):
                b, r = blind[ix, j], review[ix, j]
                wrong = 1 - d["s1_correct"][ix, j]
                target = np.minimum(weights @ b, weights @ r)
                counts += target
                for k, (_, score_b, score_r) in enumerate(rules):
                    errors[k, 0] += expected_errors(weights, target, b, score_b[ix, j], wrong)
                    errors[k, 1] += expected_errors(weights, target, r, score_r[ix, j], wrong)
        print(f"Observed quota {counts[0]}, bootstrap mean {counts[1:].mean():.2f}")
        for (label, _, _), (b, r) in zip(rules, errors):
            report(f"{label:<8}  blind {b[0]:.3f}  review {r[0]:.3f}", 100 * (r - b) / counts)


def effort(d, w):
    print("\nReturned accuracy gains over adjudication on disagreements, mean over models (points)")
    adj = d["adjudication_correct"]
    high = d["high_correct"]
    disagreement = 1 - d["s2_match"]
    for label, alt in [("Review", d["r1_correct"]), ("Higher effort", high)]:
        gain = (w @ ((alt - adj) * disagreement)) / (w @ disagreement)
        correct = (alt * disagreement).sum()
        report(f"{label} ({correct} correct pooled, gain averaged by model)", 100 * gain.mean(axis=1))
    policy = adj + d["s2_match"] * d["s1_correct"]
    print("\nAccuracy gain over adjudication on all tasks (points)")
    report("Higher effort on all tasks", 100 * (w @ (high - policy).sum(axis=1)) / TOTAL)

    print("\nReturned accuracy (%), USD per 1,000, both including initial solve")
    high_cost, policy_cost = d["high_usd"], d["adjudication_policy_usd"]
    for j, name in enumerate(MODEL_NAMES + ["All"]):
        column = j if j < 3 else slice(None)
        print(f"{name:<7} one higher-effort solve {100*high[:,column].mean():6.2f}% "
              f"{1000*high_cost[:,column].mean():6.2f}   "
              f"agree or adjudicate {100*policy[:,column].mean():6.2f}% "
              f"{1000*policy_cost[:,column].mean():6.2f}")
    report("USD saved per 1,000 by one higher-effort solve",
           1000 * (w @ (policy_cost - high_cost).sum(axis=1)) / TOTAL)


def family_transfer(d):
    """Recompute all six folds in each task-cluster resample."""
    families = FAMILIES
    methods = ("blind", "answer-only", "review")
    # This analysis uses a dedicated PCG64 stream, separate from the quota draws.
    # Axis order is draw, family in CSV order, size 1-3, ordinal 1-12.
    rng = np.random.Generator(np.random.PCG64(20261210))
    weights = rng.multinomial(12, [1/12] * 12, size=(DRAWS, 6, 3))
    weights = np.concatenate([np.ones((1, 6, 36), int), weights.reshape(-1, 6, 36)])

    def totals(events):
        # Sum 36 tasks per fold, keeping all model and check results together.
        return np.einsum("bft,ftm->bfm", weights, events.reshape(6, 36, 3))

    def train(counts):
        return counts.sum(axis=1, keepdims=True) - counts

    correct = d["s1_correct"]
    right = totals(correct)
    wrong = 36 - right
    print("\nHeld-out families. Risks in percent, observed minus predicted in points.")
    print("10,000 paired resamples of 12 tasks per family-size stratum, ordinary 95% percentile intervals.")
    print("PCG64(20261210), multinomial weights in draw/family (CSV)/size/ordinal order.")
    print("Check       Family      Wrong/accepted  Observed  Predicted     Gap       95% interval")
    records = {}
    for label, field in zip(methods, ("s2_match", "a1_match", "r1_match")):
        gate = d[field]
        hit = totals(correct * gate)
        miss = totals((1 - correct) * gate)
        alpha = (train(hit) + 0.5) / (train(right) + 1)
        rho = (train(miss) + 0.5) / (train(wrong) + 1)
        # Use the target model's initial error rate and the other five families' LR.
        risk = wrong / (wrong + right * (alpha / rho))
        accepted = (hit + miss).sum(axis=2)
        if np.any(accepted == 0):
            raise ValueError("A held-out family has zero accepts")
        errors = miss.sum(axis=2)
        expected = ((hit + miss) * risk).sum(axis=2)
        observed = 100 * errors / accepted
        predicted = 100 * expected / accepted
        gap = observed - predicted
        bands = np.percentile(gap[1:], [2.5, 97.5], axis=0)
        for j, family in enumerate(families):
            print(f"{label:<11} {family:<11} {errors[0,j]:3}/{accepted[0,j]:<3}       "
                  f"{observed[0,j]:9.5f}   {predicted[0,j]:9.5f}   {gap[0,j]:9.5f}  "
                  f"[{bands[0,j]:9.5f}, {bands[1,j]:9.5f}]")
        n = accepted[0].sum()
        print(f"{label:<11} {'All':<11} {errors[0].sum():3}/{n:<3}       "
              f"{100*errors[0].sum()/n:9.5f}   {100*expected[0].sum()/n:9.5f}")
        mae = np.abs(gap).mean(axis=1)
        lo, hi = np.percentile(mae[1:], [2.5, 97.5])
        print(f"Mean absolute gap {mae[0]:.5f} [{lo:.5f}, {hi:.5f}], "
              f"maximum {np.max(np.abs(gap[0])):.5f} points.")
        records[label] = (observed[0], predicted[0], gap[0], bands, mae)
    return records


def subset_intervals(d):
    """Reproduce the nine subset contrasts supported by the fixed outcomes."""
    ordinal = np.tile(np.arange(1, 13), 18)
    labels = np.repeat(FAMILIES, 36)
    subsets = [("First half", ordinal <= 6), ("Second half", ordinal > 6)]
    subsets += [("Omit " + family, labels != family) for family in FAMILIES]
    print("\nRun halves and omitted families. LR+ ratio, log contrasts, AUROCs and differences in points.")
    for label, keep in subsets:
        # Restart the original stream for each subset. Each retained
        # family-by-size cell contains 6 or 12 tasks.
        n = 6 if keep.sum() == 108 else 12
        size = int(keep.sum())
        raw = np.random.PCG64(20261110).random_raw(DRAWS * size)
        draws = raw.reshape(-1, DRAWS, n) % n
        w = np.ones((DRAWS + 1, size), dtype=int)
        for i, picks in enumerate(draws):
            w[1:, i*n:i*n+n] = (picks[:, :, None] == np.arange(n)).sum(1)
        right = d["s1_correct"][keep]
        blind, review, other, other_review = (d[k][keep] for k in
            ("s2_match", "r1_match", "other_blind_match", "other_review_match"))
        sb, sr, ob, ore = (log_lr(w, right, gate).mean(axis=1)
                           for gate in (blind, review, other, other_review))
        factor = np.sqrt(n / (n-1))
        report(label + ", LR+ ratio", (sb - sr + ob - ore) / 2, factor, log_scale=True)
        report(label + ", model", (ob - sb + ore - sr) / 2, factor)
        report(label + ", interaction", (ob - ore) - (sb - sr), factor)
        # AUROC depends only on the ordering and ties of the S1 scores.
        for j, model in enumerate(MODEL_NAMES):
            ranks = d["s1_rank"][keep, j]
            scores = (ranks[:, None] == np.unique(ranks)).astype(int)
            hits = w @ (scores * right[:, j, None])
            misses = w @ (scores * (1 - right[:, j, None]))
            wins = np.cumsum(misses, axis=1) - 0.5 * misses
            auc = (hits * wins).sum(axis=1) / (hits.sum(axis=1) * misses.sum(axis=1))
            report(label + ", H1 " + model, auc, factor)
        for name, gate in (("H2", review), ("H3b", other)):
            change = (w @ ((gate - blind) * (1-right))) / (w @ (1-right))
            report(label + ", " + name, 100 * change.mean(axis=1), factor)
        gain = d["adjudication_correct"][keep] - d["tiebreak_correct"][keep]
        report(label + ", H5", 100 * ((w @ gain) / (w @ (1-blind))).mean(axis=1), factor)


def main():
    import coverage
    import intervals
    import policy

    data = load()
    print("Point estimates and 95% intervals. Risk gaps subtract blind from review.")
    original = task_weights(decision=True)
    primary(data, original)
    assigned_solve(data, original)
    paired = task_weights(decision=False)
    likelihood(data, paired)
    intervals.diagnostics(data, original, paired)
    risks(data, paired)
    third_call(data, paired)
    joint_errors(data)
    matched(data, paired)
    coverage.run(data, paired)
    effort(data, paired)
    policy.run(data, paired)
    family_transfer(data)
    subset_intervals(data)


if __name__ == "__main__":
    main()
