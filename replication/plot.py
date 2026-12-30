"""Plot the saved comparison of assigned-plan error and selected-route regret."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT = Path(__file__).resolve().parents[1]


def plot(source, output):
    with source.open(encoding="utf-8") as csv_file:
        rows = sorted(csv.DictReader(csv_file), key=lambda row: float(row["mae"]))
    labels = {
        "Pooled": "Constant power",
        "Physics": "Physical model",
        "Forest": "Random forest",
        "Hybrid": "Hybrid",
        "Linear": "Linear regression",
    }
    plt.rcParams.update(
        {"font.size": 11, "text.color": "#182c40", "axes.axisbelow": True}
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.2), sharey=True)
    fig.subplots_adjust(left=0.186, right=0.98, top=0.78, bottom=0.14, wspace=0.20)
    fig.text(0.022, 0.91, "Fixed-wing route selection", fontsize=14, weight="bold")
    fig.text(
        0.978,
        0.91,
        "1,000 simulated missions  /  64 plans each",
        ha="right",
        color="#44576a",
    )
    for ax, (key, title, scale, ticks, color, precision) in zip(
        axes,
        [
            (
                "mae",
                "Mean absolute forecast error (Wh)",
                1.63,
                [0, 0.4, 0.8, 1.2],
                "#14639b",
                3,
            ),
            (
                "regret",
                "Mean excess energy used (Wh)",
                0.65,
                [0, 0.15, 0.3, 0.45],
                "#a64718",
                4,
            ),
        ],
    ):
        means = [float(row[key]) for row in rows]
        pos = range(len(rows))
        ax.hlines(pos, 0, means, colors=color, linewidth=2.1)
        ax.scatter(means, pos, color=color, s=48, zorder=3)
        for i, value in enumerate(means):
            ax.annotate(
                f"{value:.{precision}f}",
                (value, i),
                xytext=(9, 0),
                textcoords="offset points",
                va="center",
                color=color,
                fontsize=10.5,
            )
        ax.set(
            xticks=ticks, xlim=(-scale * 0.014, scale), ylim=(len(rows) - 0.55, -0.45)
        )
        ax.set_title(title, fontsize=11, loc="left", pad=10, weight="bold")
        ax.set_yticks(list(pos), [labels[row["model"]] for row in rows])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, axis="both", colors="#263d4e")
        ax.tick_params(axis="x", labelsize=9.5, pad=8)
        ax.xaxis.grid(True, color="#d6e0e6", linewidth=0.8)
    fig.savefig(output, dpi=200, facecolor="white", metadata={"Software": "Matplotlib"})
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=PROJECT / "results")
    cli.add_argument(
        "--output", type=Path, default=PROJECT / "docs" / "forecast-and-regret.png"
    )
    args = cli.parse_args()
    plot(args.results / "forecast_metrics.csv", args.output)
