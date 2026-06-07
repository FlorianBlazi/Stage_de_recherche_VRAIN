"""Generate the ROUGE-by-aspect figure used in the README.

Run from the repository root:
    python docs/make_results_chart.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ASPECTS = ["Challenge", "Approach", "Outcome"]
METRICS = ["ROUGE-1", "ROUGE-2", "ROUGE-L"]

# Test-set F1 scores (%) of the LoRA fine-tuned specific models.
SCORES = {
    "LED-base + LoRA": {
        "ROUGE-1": [31.4, 44.4, 37.4],
        "ROUGE-2": [12.2, 21.9, 18.9],
        "ROUGE-L": [24.6, 37.9, 33.8],
    },
    "LongT5-base + LoRA": {
        "ROUGE-1": [30.4, 46.7, 39.8],
        "ROUGE-2": [11.4, 25.1, 19.5],
        "ROUGE-L": [24.5, 41.2, 33.4],
    },
}

COLORS = ["#4C72B0", "#DD8452", "#55A868"]


def main():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    x = np.arange(len(ASPECTS))
    width = 0.26

    for ax, (model, data) in zip(axes, SCORES.items()):
        for i, metric in enumerate(METRICS):
            bars = ax.bar(
                x + (i - 1) * width, data[metric], width,
                label=metric, color=COLORS[i], edgecolor="white",
            )
            ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)

        ax.set_title(model, fontsize=13, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(ASPECTS)
        ax.set_ylim(0, 55)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    axes[0].set_ylabel("F1 score (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Aspect-oriented summarization on ACLSum (test set) — ROUGE F1",
                 y=1.10, fontsize=14, fontweight="bold")
    fig.tight_layout()

    out_dir = os.path.join(os.path.dirname(__file__), "assets")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "rouge_by_aspect.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved figure to {out_path}")


if __name__ == "__main__":
    main()
