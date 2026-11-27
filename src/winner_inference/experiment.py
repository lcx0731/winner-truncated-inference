"""Seeded synthetic independent Gaussian experiments and a dependence stress."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtri

from .core import conditional_pivot, naive_interval, null_naive_coverage, selective_interval


def wilson(successes, total):
    z, p = float(ndtri(.975)), successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [float(center - half), float(center + half)]


def run_scenario(name, means, rho, replications, seed):
    means = np.asarray(means, dtype=float)
    rng = np.random.default_rng(seed)
    errors = rng.normal(size=(replications, len(means)))
    if rho:
        errors = np.sqrt(1 - rho) * errors + np.sqrt(rho) * rng.normal(size=(replications, 1))
    draws = means + errors  # each coordinate has known marginal sigma = 1
    winners = np.argmax(draws, axis=1)
    ordered = np.sort(draws, axis=1)
    observed, cutoff = ordered[:, -1], ordered[:, -2]
    targets = means[winners]
    # Extra independent measurements: explicit additional data, not a free split.
    confirmation = targets + rng.normal(size=replications)
    naive_hits, selective_hits, confirmation_hits = 0, 0, 0
    widths, pivots, residuals = [], [], []
    for x, c, theta, confirm in zip(observed, cutoff, targets, confirmation):
        lo, hi = naive_interval(x)
        naive_hits += int(lo <= theta <= hi)
        interval = selective_interval(x, c)
        hit = interval.lower <= theta <= interval.upper
        pivot = conditional_pivot(x, c, theta)
        assert hit == (.025 <= pivot <= .975)
        selective_hits += int(hit)
        lo, hi = naive_interval(confirm)
        confirmation_hits += int(lo <= theta <= hi)
        widths.append(interval.width)
        pivots.append(pivot)
        residuals.append(max(abs(interval.lower_pivot_residual), abs(interval.upper_pivot_residual)))

    def summary(hits):
        return {"covered": hits, "coverage": hits / replications,
                "coverage_mc_wilson_95": wilson(hits, replications)}

    selective = summary(selective_hits)
    selective.update({"median_width": float(np.median(widths)),
                      "p90_width": float(np.quantile(widths, .9)),
                      "max_width": float(np.max(widths)),
                      "max_endpoint_residual": float(np.max(residuals)),
                      "pivot_histogram_counts": np.histogram(pivots, bins=np.linspace(0, 1, 11))[0].tolist()})
    return {"name": name, "candidates": len(means), "means": means.tolist(), "rho": rho,
            "seed": seed, "independence_assumption_valid": rho == 0,
            "mean_selected_error": float(np.mean(observed - targets)),
            "naive": summary(naive_hits), "selective": selective,
            "extra_confirmation": summary(confirmation_hits),
            "ordinary_width": float(2 * ndtri(.975)),
            "analytic_naive_null_coverage": null_naive_coverage(len(means))
                if rho == 0 and np.all(means == 0) else None}


def report(replications=2000):
    if type(replications) is not int or not 20 <= replications <= 10000:
        raise ValueError("replications must be an integer in [20, 10000]")
    settings = [("Null, m=2", [0] * 2, 0), ("Null, m=10", [0] * 10, 0),
                ("Null, m=50", [0] * 50, 0), ("One signal, m=10", [2] + [0] * 9, 0),
                ("Correlated null, m=10", [0] * 10, .8)]
    scenarios = [run_scenario(name, means, rho, replications, 8170 + i)
                 for i, (name, means, rho) in enumerate(settings)]
    gaps = []
    for gap in np.logspace(-6, .6, 23):
        result = selective_interval(1.5 + gap, 1.5)
        gaps.append({"standardized_gap": float(gap), "cutoff": 1.5,
                     "lower": result.lower, "upper": result.upper, "width": result.width,
                     "max_endpoint_residual": max(abs(result.lower_pivot_residual), abs(result.upper_pivot_residual))})
    return {"data": "Seeded synthetic Gaussian observations, known sigma=1, no external dataset.",
            "alpha": .05, "replications": replications,
            "scenarios": scenarios, "gap_sweep": gaps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replications", type=int, default=2000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        data = report(args.replications)
    except ValueError as error:
        parser.error(str(error))
    text = json.dumps(data, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
