"""Post hoc Monte Carlo sensitivity for blind agreement and review.

This simulator uses updated evaluation inputs alongside a development control.
The original pre-evaluation calibration used a separate simulator.

Python 3.10+ and NumPy. Run python recalibrate.py for the paper's results.
For a smoke test use python recalibrate.py --studies 100 --resamples 500.
Run python recalibrate.py --verify-inputs outcomes.csv to audit the evaluation
inputs before simulating. By default no files are read.
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

SEED = 20261217
# The pre-evaluation fit used mean error covariance 0.019781 across 54
# cell-by-model-pair combinations. The task effect has variance 1/3.
SPREAD = round((3 * .019781)**.5, 4)
FACTORS = np.array([1.05, 1.10, 1.15, 1.20])
# Inputs recorded in the original development calibration. The rows are
# Haiku, Sonnet and Opus, with one column for each ascending task size.
# Keep the four-decimal rounding used when the simulation was specified.
# The underlying development calls are outside the evaluation ledger.
DEVELOPMENT = np.round(np.array([[11, 26, 53], [13, 34, 58], [7, 26, 45]]) /
                       np.array([102, 102, 90])[:, None], 4)
OBSERVED = np.array([[41, 104, 155], [39, 144, 191], [14, 66, 98]]) / (
    72 * np.array([5, 5, 3])[:, None])
# Both rates condition on two wrong blind solves on the same task.
WITHIN = np.array([82 / 273, 114 / 434, 22 / 97])
ACROSS = np.array([171 / 773, 82 / 495, 69 / 358])  # 1->2, 2->3, 3->1
CASES = ("development", "collisions", "observed")
TESTS = ("fresh-blind null", "equal-LR null", "twofold alternative")


def cyclic(x):
    return np.roll(x, -1, axis=-1)


def scenarios(name):
    """Return task error parameters and wrong-answer law for six model pairs."""
    p = OBSERVED if name == "observed" else DEVELOPMENT
    amp = np.minimum(np.minimum(p, .99 - p), SPREAD)
    if name == "development":
        # In the development calibration, 2 of 21 pairs of errors on the
        # three optimization families and 4 of 39 on the others matched.
        k = np.round([2/21] * 3 + [4/39] * 3, 4)[:, None, None, None]
        share = np.ones(3)
    else:
        # Model i selects its common wrong answer with probability sqrt(k_i).
        # The common answer is global with probability share_i, independently
        # across models, otherwise unique to the model. All other errors differ.
        k = WITHIN
        r = ACROSS / np.sqrt(k * cyclic(k))
        share = np.sqrt(r * np.roll(r, 1) / cyclic(r))
        if not (np.allclose(share * cyclic(share), r) and
                np.all((0 < share) & (share <= 1))):
            raise ValueError("The shared error probabilities are inconsistent.")
    # Integrate the shared task effect U ~ Uniform[-1, 1] exactly. For any
    # models i,j, E[p_i(U)p_j(U)] = p_i p_j + amp_i amp_j/3 at a given size.
    p, amp = p.T, amp.T
    collision = np.broadcast_to(k, (6, 1, 1, 3)).mean(axis=(0, 1, 2))
    lr = []
    for cross in (False, True):
        q, b, kappa = p, amp, collision
        if cross:
            q, b = cyclic(p), cyclic(amp)
            # In development, models have identical within-family rates.
            if name != "development":
                g = np.sqrt(collision) * share
                kappa = g * cyclic(g)
        both = (p * q + amp * b / 3).mean(0)
        alpha = (1 - p.mean(0) - q.mean(0) + both) / (1 - p.mean(0))
        rho = both * kappa / p.mean(0)
        lr.extend(alpha / rho)
    # Each nonblind review preserves .95 of right answers. Matching the
    # population blind LR fixes its acceptance probability on wrong answers.
    wrong = .95 / np.array(lr)
    if not np.all((0 < wrong) & (2 * wrong <= 1)):
        raise ValueError("The implied review probabilities are invalid.")
    return p, amp, np.sqrt(k), share, wrong


def study(params, draws):
    """Sufficient indicators for two nulls and the twofold alternative."""
    p, amp, common, share, wrong = params
    U, shared, first, second, own, other, review = draws
    err = p[None, :, None, :] + amp[None, :, None, :] * U
    shared = shared < share

    def blind(u):
        right = u >= err
        repeated = u < err * common
        return right, repeated

    right, key = blind(first)
    br, bk = blind(second)
    ar, ak = blind(own)
    cr, ck = blind(other)

    def both(a, b):
        return np.concatenate((a, b), axis=-1).reshape(216, 6)

    def matches(s, t, x, y):
        # Same-model S2 or fresh blind check, and other-model S1 or
        # fresh blind check. Global-answer collisions require both shares.
        good = both(right & s, right & cyclic(x))
        bad = both(key & t, key & shared & cyclic(y & shared))
        return good, bad

    bg, bb = matches(br, bk, right, key)
    ag, ab = matches(ar, ak, cr, ck)
    r = both(right, right)
    a = r & (review < .95)
    f1 = (~r) & (review < wrong)
    f2 = (~r) & (review < 2 * wrong)
    return np.hstack((bg, bb, ag, ab, a, f1, f2))


def weight_table():
    # Uniform integers on [0,12^4) encode four independent draws from a
    # 12-task stratum. Three independent groups give a 12-draw bootstrap.
    ix = np.arange(12 ** 4)
    values = np.zeros((len(ix), 12), np.uint8)
    for power in (1, 12, 144, 1728):
        values[ix, (ix // power) % 12] += 1
    return values


def simulation(args):
    start, stop, B = args
    table = weight_table()
    logcounts = np.log(.5 + np.arange(217))
    cases = [scenarios(name) for name in CASES]
    totals = np.zeros((len(cases), 3, len(FACTORS)), np.int64)
    for i in range(start, stop):
        rng = np.random.Generator(np.random.PCG64([SEED, i]))
        draws = (rng.uniform(-1, 1, (6, 3, 12, 1)),
                 *rng.random((5, 6, 3, 12, 3)), rng.random((216, 6)))
        X = np.hstack([study(case, draws) for case in cases]).astype(np.float32)
        a, b, c = rng.integers(12 ** 4, size=(3, 18 * B), dtype=np.int32)
        W = (table[a] + table[b] + table[c]).reshape(B, 216).astype(np.float32)
        # All entries of these matrix products are exact integers <=216.
        # Right/wrong candidate denominators cancel within each contrast.
        counts = np.vstack((X.sum(0), W @ X)).astype(np.int32)
        logs = logcounts[counts].reshape(B + 1, len(cases), 7, 6).mean(axis=-1)
        bg, bb, ag, ab, a0, f1, f2 = np.moveaxis(logs, -1, 0)
        base = bg - bb
        D = np.stack((base - ag + ab, base - a0 + f1, base - a0 + f2), -1)
        lo, hi = np.percentile(D[1:], [2.5, 97.5], axis=0)
        d = D[0]
        # A false rejection can go in either direction under either null.
        # Power counts only rejections in the direction of the alternative.
        above = d[..., None] + (lo - d)[..., None] * FACTORS > 0
        below = d[..., None] + (hi - d)[..., None] * FACTORS < 0
        below[:, 2, :] = False
        totals += above | below
    return totals


def wilson(k, n):
    z = 1.959963984540054
    center = (k + z ** 2 / 2) / (n + z ** 2)
    half = z * np.sqrt(k * (1 - k / n) + z ** 2 / 4) / (n + z ** 2)
    return center - half, center + half


def verify_inputs(filename):
    """Verify pooled simulation inputs using the evaluation outcomes."""
    import csv
    path = Path(filename)
    if path == Path("outcomes.csv") and not path.exists():
        path = Path(__file__).resolve().with_name("outcomes.csv")
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    models = ("small", "middle", "large")
    slots = np.array([5, 5, 3])
    if (len(rows) != 648 or
            any(row["model"] != models[i % 3] for i, row in enumerate(rows))):
        raise ValueError("Expected 216 tasks each with small, middle, large rows")
    for t in range(0, len(rows), 3):
        labels = {(r["family"], r["size"], r["ordinal"]) for r in rows[t:t+3]}
        if len(labels) != 1:
            raise ValueError("A model triplet must correspond to a single task")
    size = np.array([int(row["size"]) for row in rows[::3]])
    if any(sum(size == n) != 72 for n in (1, 2, 3)):
        raise ValueError("Expected 72 tasks at each size")
    errors = []
    for i, row in enumerate(rows):
        flags = [row[f"s{j}_correct"] for j in range(1, slots[i % 3] + 1)]
        if not set(flags) <= {"0", "1"}:
            raise ValueError("Expected binary indicators for all blind solves")
        errors.append(flags.count("0"))
    errors = np.array(errors).reshape(216, 3)
    p = np.stack([errors[size == n].sum(0) / (72 * slots)
                  for n in (1, 2, 3)], axis=1)

    def pair_rate(field, denom):
        num = np.array([int(r[field]) for r in rows]).reshape(216, 3)
        if (num < 0).any() or (num > denom).any():
            raise ValueError("Invalid count of matches among wrong answers")
        return num.sum(0) / denom.sum(0)

    k = pair_rate("within_error_pairs", errors * (errors - 1) // 2)
    cross = pair_rate("across_error_pairs", errors * cyclic(errors))
    for got, expected in ((p, OBSERVED), (k, WITHIN), (cross, ACROSS)):
        if not np.array_equal(got, expected):
            raise ValueError("Simulation inputs disagree with the supplied file")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studies", type=int, default=10000)
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--verify-inputs", metavar="CSV",
                        help="Check the given CSV, defaulting to the adjacent outcomes.csv if absent")
    args = parser.parse_args()
    if args.verify_inputs:
        verify_inputs(args.verify_inputs)
    n = args.studies
    if min(args.studies, args.resamples, args.workers) < 1:
        parser.error("All arguments must be positive.")
    jobs = [(i, min(n, i + 100), args.resamples) for i in range(0, n, 100)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        totals = sum(pool.map(simulation, jobs))
    print(f"# studies={n} resamples={args.resamples} seed={SEED}", file=sys.stderr)
    print("inputs,scenario,factor,rejections,percent,mc_lower95,mc_upper95")
    for i, name in enumerate(CASES):
        for j, scenario in enumerate(TESTS):
            for ell, c in enumerate(FACTORS):
                k = totals[i, j, ell]
                lo, hi = wilson(k, n)
                print(f"{name},{scenario},{c:.2f},{k},{100*k/n:.2f},"
                      f"{100*lo:.2f},{100*hi:.2f}")


if __name__ == "__main__":
    main()
