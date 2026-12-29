"""Retrospective interval checks for the blind-to-review positive LR ratio.

Run this file next to replay.py and outcomes.csv. The optional --nested mode
runs a slower nonparametric coverage experiment. All calls are offline.
"""

import argparse
import math
import os
from statistics import NormalDist

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"

import numpy as np

CELL = 12
N = 18 * CELL
NORMAL = NormalDist()
Z95 = NORMAL.inv_cdf(.975)


def _events(d):
    """One row per task. Preserve all three models and all four paired gates."""
    right = d["s1_correct"]
    rows = np.hstack([gate * label
                      for gate in (d["s2_match"], d["r1_match"],
                                   d["other_blind_match"], d["other_review_match"])
                      for label in (right, 1 - right)])
    if rows.shape != (N, 24):
        raise ValueError("Expected 216 tasks, three models, four checks and two outcomes")
    return rows


def _log_ratio(counts, add=.5):
    # Right/wrong candidate denominators cancel between the two checks per pair.
    z = np.log(counts.astype(float) + add).reshape(-1, 4, 2, 3)
    odds = z[:, :, 0] - z[:, :, 1]
    return (odds[:, ::2] - odds[:, 1::2]).mean(axis=(1, 2))


def _jackknife(events):
    """Delete one task and restore its cell to mass 12, centering within cells."""
    total = events.sum(axis=0)
    block_means = events.reshape(-1, CELL, 24).mean(axis=1).repeat(CELL, axis=0)
    weighted = total + (block_means - events) * CELL / (CELL - 1)
    jack = _log_ratio(weighted).reshape(-1, CELL)
    u = jack.mean(axis=1, keepdims=True) - jack
    ss = np.sum(u**2)
    if ss <= 0:
        raise ValueError("Degenerate jackknife")
    acceleration = np.sum(u**3) / (6 * ss**1.5)
    se = math.sqrt((CELL - 1) / CELL * ss)
    return acceleration, se


def diagnostics(d, original, paired):
    """Use the primary draws for interval comparisons, exploratory draws for placebo."""
    events = _events(d)
    logs = _log_ratio(original @ events)
    theta, draws = logs[0], logs[1:]
    # Bias-corrected and accelerated (BCa) bootstrap, midranks for exact ties.
    acceleration, se = _jackknife(events)
    fraction = (np.sum(draws < theta) + .5 * np.sum(draws == theta)) / len(draws)
    z0 = NORMAL.inv_cdf(float(fraction))
    limits = []
    for z in (-Z95, Z95):
        u = z0 + z
        limits.append(NORMAL.cdf(z0 + u / (1 - acceleration * u)))

    def line(label, estimate, bounds):
        value, lo, hi = np.exp(np.r_[estimate, bounds])
        print(f"{label:<45} {value:.5f}   [{lo:.5f}, {hi:.5f}]")

    print("\nRetrospective interval checks, positive LR ratios")
    print(f"Log estimate {theta:.5f}, bootstrap mean {draws.mean():.5f}")
    print(f"BCa bias correction {z0:.5f}, acceleration {acceleration:.5f}")
    raw = np.quantile(draws, [.025, .975])
    line("Percentile", theta, raw)
    line("Sensitivity, factor 1.15", theta, theta + 1.15 * (raw - theta))
    line("BCa", theta, np.quantile(draws, limits))
    line("Basic on the log scale", theta, 2 * theta - raw[::-1])
    line("Stratified jackknife, normal on log scale", theta, theta + se * np.array([-Z95, Z95]))
    # Hold S1 fixed and swap one same-model blind checker for another.
    s1 = d["s1_correct"]
    placebo = np.hstack([d[k] * label for k in ("s2_match", "s3_match")
                         for label in (s1, 1 - s1)])
    z = np.log(paired @ placebo + .5).reshape(-1, 2, 2, 3)
    dif = ((z[:, 0, 0] - z[:, 0, 1]) - (z[:, 1, 0] - z[:, 1, 1])).mean(axis=1)
    line("S2 / S3 placebo, ordinary percentile", dif[0], np.quantile(dif[1:], [.025, .975]))


def _small_weights():
    # Each uniform integer in [0,12**4) represents four independent draws.
    i = np.arange(CELL**4)
    w = np.zeros((len(i), CELL), np.uint8)
    for j in range(4):
        w[i, (i // CELL**j) % CELL] += 1
    return w


def nested(d, original, outer=10000, inner=2000):
    """Fraction of intervals covering each target in the empirical task distribution."""
    if not 0 < outer < len(original) or inner < 2:
        raise ValueError("Require 1 to 10000 outer draws and at least 2 inner draws")
    events = _events(d)
    counts = events.sum(axis=0)
    if np.any(counts <= 0):
        raise ValueError("The uncorrected empirical population target is undefined")
    targets = np.array([_log_ratio(counts, 0)[0], _log_ratio(counts)[0]])
    factors = np.array([1., math.sqrt(CELL / (CELL - 1)), 1.10, 1.15])
    lower_above = np.zeros((2, len(factors)), dtype=int)
    upper_below = np.zeros_like(lower_above)
    lookup = _small_weights()
    for i, weights in enumerate(original[1:outer+1]):
        # Original task ordering keeps 18 consecutive groups of 12 positions.
        sample = np.repeat(events, weights, axis=0).astype(np.float32)
        point = _log_ratio(sample.sum(axis=0))[0]
        rng = np.random.Generator(np.random.PCG64([20261217, i]))
        a, b, c = rng.integers(CELL**4, size=(3, inner, N // CELL), dtype=np.int32)
        # Exact integer counts at most 216, even in single precision.
        w = (lookup[a] + lookup[b] + lookup[c]).reshape(inner, N).astype(np.float32)
        lo, hi = np.quantile(_log_ratio(w @ sample), [.025, .975])
        lower_above += point + factors * (lo - point) > targets[:, None]
        upper_below += point + factors * (hi - point) < targets[:, None]

    print(f"Nested bootstrap: {outer} outer draws, {inner} inner draws each")
    print("Target, factor, covered %, interval below %, interval above %, MC SE (points)")
    for j, label in enumerate(["Empirical positive LR ratio", "Observed corrected statistic"]):
        for k, factor in enumerate(factors):
            below = upper_below[j, k] / outer
            above = lower_above[j, k] / outer
            cover = 1 - below - above
            se = math.sqrt(max(0., cover * (1 - cover)) / outer)
            print(f"{label} ({np.exp(targets[j]):.5f}), {factor:.5f}, {100*cover:.3f}, "
                  f"{100*below:.3f}, {100*above:.3f}, {100*se:.3f}")


def main():
    import replay
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nested", action="store_true", help="Run the nested bootstrap")
    parser.add_argument("--outer", type=int, default=10000)
    parser.add_argument("--inner", type=int, default=2000)
    args = parser.parse_args()
    d = replay.load()
    original = replay.task_weights(True)
    if args.nested:
        nested(d, original, args.outer, args.inner)
    else:
        diagnostics(d, original, replay.task_weights(False))


if __name__ == "__main__":
    main()
