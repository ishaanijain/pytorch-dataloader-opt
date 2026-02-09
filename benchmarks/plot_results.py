#!/usr/bin/env python3
"""Matplotlib visualizations: time breakdown and padding waste comparison."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def plot_time_breakdown(
    labels: list[str],
    data_loading_pct: list[float],
    transfer_pct: list[float],
    compute_pct: list[float],
    title: str = "Time Breakdown: Naive vs Optimized",
    save_path: str | None = None,
) -> None:
    """Stacked bar chart of data loading / transfer / compute percentages."""
    x = np.arange(len(labels))
    width = 0.5

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(x, data_loading_pct, width, label="Data Loading", color="#e74c3c")
    ax.bar(x, transfer_pct, width, bottom=data_loading_pct,
           label="H2D Transfer", color="#f39c12")

    bottom2 = [d + t for d, t in zip(data_loading_pct, transfer_pct)]
    ax.bar(x, compute_pct, width, bottom=bottom2, label="Compute", color="#2ecc71")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("% of Total Time")
    ax.set_title(title)
    ax.legend()
    ax.set_ylim(0, 105)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    else:
        plt.show()
    plt.close(fig)


def plot_padding_waste(
    strategies: list[str],
    waste_fractions: list[float],
    title: str = "Padding Waste by Batching Strategy",
    save_path: str | None = None,
) -> None:
    """Bar chart comparing padding waste across batching strategies."""
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#e74c3c", "#3498db", "#9b59b6", "#2ecc71"]

    bars = ax.bar(strategies, [w * 100 for w in waste_fractions],
                  color=colors[: len(strategies)])

    for bar, w in zip(bars, waste_fractions):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{w:.1%}", ha="center", va="bottom", fontweight="bold")

    ax.set_ylabel("Padding Waste (%)")
    ax.set_title(title)
    ax.set_ylim(0, max(w * 100 for w in waste_fractions) * 1.3 + 5)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    else:
        plt.show()
    plt.close(fig)


def main() -> None:
    """Generate example plots with synthetic data."""
    # Example time breakdown
    plot_time_breakdown(
        labels=["Naive", "Optimized"],
        data_loading_pct=[42.0, 9.5],
        transfer_pct=[8.0, 5.5],
        compute_pct=[50.0, 85.0],
        title="Data Loading Overhead: Naive vs Optimized",
        save_path="time_breakdown.png",
    )

    # Example padding waste
    plot_padding_waste(
        strategies=["Random", "Approx.\nSorted", "Bucket", "Sorted"],
        waste_fractions=[0.45, 0.22, 0.12, 0.05],
        title="Padding Waste by Batching Strategy",
        save_path="padding_waste.png",
    )


if __name__ == "__main__":
    main()
