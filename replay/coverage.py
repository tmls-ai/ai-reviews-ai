"""Retrospective confidence-ranked risk and coverage for the same-model checks.

The row of unit task weights is first, followed by the paired bootstrap draws.
Rank zero denotes a non-match. Each positive rank is a confidence tie group.
"""
import numpy as np


def expected_errors(weights, rank, wrong, quotas):
    """Pool model-specific expected errors for each draw and quota fraction."""
    errors = np.zeros(quotas.shape[:2])
    for j in range(rank.shape[1]):
        remaining = quotas[:, :, j].copy()
        for score in np.unique(rank[:, j])[::-1]:
            if score == 0:
                continue
            members = rank[:, j] == score
            count = weights @ members
            mistakes = weights @ (members * wrong[:, j])
            take = np.minimum(remaining, count[:, None])
            errors += take * (mistakes / np.maximum(1, count))[:, None]
            remaining -= take
        if remaining.any():
            raise ValueError("A model quota exceeds its available matches.")
    return errors


def tie_limits(rank, wrong, quotas):
    """Count fixed and tied errors at each model's observed review cutoff."""
    for j, target in enumerate(quotas):
        scores = rank[:, j]
        cutoff = np.sort(scores)[-target]
        above = scores > cutoff
        tied = scores == cutoff
        take = target - above.sum()
        fixed = wrong[above, j].sum()
        bad = wrong[tied, j].sum()
        least = fixed + max(0, take - (tied.sum() - bad))
        most = fixed + min(take, bad)
        yield above.sum(), fixed, tied.sum(), bad, take, least, most


def curves(data, paired):
    """At each integer percent of each model's smaller match count, round down."""
    wrong = 1 - data["s1_correct"]
    blind, review = data["s2_match"], data["r1_match"]
    limits = np.minimum(paired @ blind, paired @ review)
    percent = np.arange(1, 101)
    quotas = limits[:, None, :] * percent[None, :, None] // 100
    counts = quotas.sum(axis=2)
    if (counts == 0).any():
        raise ValueError("An empty pooled quota has undefined risk.")
    b = expected_errors(paired, data["s2_rank"], wrong, quotas)
    r = expected_errors(paired, data["r1_rank"], wrong, quotas)
    gap = 100 * (r - b) / counts

    def natural_risk(matches):
        return (paired @ (matches * wrong).sum(axis=1)) / (paired @ matches.sum(axis=1))

    unmatched = 100 * (natural_risk(review) - natural_risk(blind))
    reduction = unmatched - gap[:, -1]
    return percent, counts[0], b[0], r[0], gap, reduction, limits[0]


def run(data, paired):
    """Report selected points. The bootstrap resamples tasks, not tie lotteries."""
    percent, counts, b, r, gap, reduction, limits = curves(data, paired)
    print("\nRetrospective coverage curves. Same-model matches ranked by checker confidence.")
    print("Quotas rounded down per model. Risk difference in points, review minus blind.")
    print("Fraction   Accepted   Blind errors   Review errors   Difference  [pointwise 95% interval]")
    for i in range(9, len(percent), 10):
        lo, hi = np.percentile(gap[1:, i], [2.5, 97.5])
        print(f"{percent[i]:7}% {counts[i]:10} {b[i]:14.5f} {r[i]:15.5f}"
              f" {gap[0,i]:12.5f}  [{lo:.5f}, {hi:.5f}]")
    # Uniform width over the displayed grid, using unstudentized deviations.
    radius = np.percentile(np.abs(gap[1:] - gap[0]).max(axis=1), 95)
    upper = np.percentile(gap[1:], 97.5, axis=0)
    print("Quota percentages with pointwise upper endpoint below zero:",
          ", ".join(str(k) for k in percent[upper < 0]))
    print(f"Max absolute observed difference {np.abs(gap[0]).max():.5f}. "
          f"95th percentile of max absolute centered difference {radius:.5f}.")
    lo, hi = np.percentile(reduction[1:], [2.5, 97.5])
    print(f"Unmatched minus matched risk difference at full quota: "
          f"{reduction[0]:.5f} [{lo:.5f}, {hi:.5f}]")
    ties = list(tie_limits(data["r1_rank"], 1 - data["s1_correct"], limits))
    print("Review at full quota. Errors above cutoff, tied errors, places filled, possible errors.")
    for model, row in zip(("Haiku", "Sonnet", "Opus", "All"), ties + [np.sum(ties, axis=0)]):
        n, fixed, size, bad, take, least, most = row
        print(f"{model:<7} {fixed:2}/{n:<3}  {bad:2}/{size:<2}  {take:2}/{size:<2}  {least:2}-{most:2}")
