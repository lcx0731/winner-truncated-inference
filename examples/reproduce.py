"""Reproduce the synthetic coverage study and standalone figure."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from winner_inference.experiment import report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = report()
    (args.output / "metrics.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold"})
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 9.4), layout="constrained")
    teal, orange, blue = "#007e87", "#cf6b36", "#7560a0"
    fig.suptitle("The winner's interval depends on how the winner was chosen", fontsize=18, fontweight="bold")
    scenarios = data["scenarios"]
    labels = ["Null\n2", "Null\n10", "Null\n50", "Signal\n10", "Correlated\n10"]
    ax = axs[0, 0]
    for offset, method, color, label in [(-.22, "naive", orange, "Ordinary after selection"),
                                        (0, "selective", teal, "Conditional interval"),
                                        (.22, "extra_confirmation", blue, "Extra independent measurement")]:
        y = np.array([s[method]["coverage"] for s in scenarios])
        band = np.array([s[method]["coverage_mc_wilson_95"] for s in scenarios])
        ax.errorbar(np.arange(5) + offset, y, yerr=np.vstack((y - band[:, 0], band[:, 1] - y)),
                    fmt="o", color=color, capsize=3, markersize=5, label=label)
    ax.axhline(.95, color="#555555", ls="--", lw=1)
    ax.axvspan(3.55, 4.5, color=orange, alpha=.08)
    ax.set_xticks(range(5), labels)
    ax.set(title="A  Coverage of the selected coordinate's mean", ylabel="Coverage (95% Monte Carlo intervals)", ylim=(.2, 1.02))
    ax.legend(loc="lower left", frameon=False, fontsize=8)
    ax = axs[0, 1]
    ax.plot(range(5), [s["selective"]["median_width"] for s in scenarios], "o-", color=teal, label="Median selective width")
    ax.plot(range(5), [s["selective"]["p90_width"] for s in scenarios], "s--", color=teal, alpha=.7, label="90th percentile width")
    ax.axhline(scenarios[0]["ordinary_width"], color=orange, label="Ordinary interval width")
    ax.set_xticks(range(5), labels)
    ax.set(title="B  Conditioning can be expensive", ylabel="Interval width (log scale)", yscale="log")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    ax = axs[1, 0]
    for index, color, label in [(1, teal, "Independent null, m=10"), (4, orange, "Correlated stress, m=10")]:
        counts = np.array(scenarios[index]["selective"]["pivot_histogram_counts"])
        ax.stairs(counts / data["replications"] * 10, np.linspace(0, 1, 11), color=color, lw=2, label=label)
    ax.axhline(1, color="#555555", ls="--", lw=1, label="Uniform reference")
    ax.set(title="C  Dependence invalidates this conditional model", xlabel="Conditional pivot at true selected mean", ylabel="Histogram density")
    ax.legend(frameon=False, fontsize=8)
    ax = axs[1, 1]
    gaps = data["gap_sweep"]
    ax.loglog([r["standardized_gap"] for r in gaps], [r["width"] for r in gaps], color=teal, lw=2)
    ax.axhline(scenarios[0]["ordinary_width"], color=orange, label="Ordinary interval width")
    ax.set(title="D  A near tie can yield an enormous interval", xlabel="Winner minus runner-up (sigma units)", ylabel="Selective interval width")
    ax.legend(frameon=False, fontsize=8)
    for ax in axs.flat:
        ax.grid(alpha=.15)
    fig.supxlabel("Synthetic known-noise Gaussian model · 2,000 replications per scenario · confirmation uses extra independent data", fontsize=10)
    fig.savefig(args.output / "selection_audit.png", dpi=180, facecolor="white", metadata={"Software": "winner-truncated-inference"})
    plt.close(fig)
    for s in scenarios:
        print(s["name"], {k: s[k]["coverage"] for k in ("naive", "selective", "extra_confirmation")},
              "median width", s["selective"]["median_width"])


if __name__ == "__main__":
    main()
