"""Profiling report: breakdown table, plot, JSON export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from dataloader_opt.profiling.timer import TimerAccumulator


class ProfilingReport:
    """Generates human-readable reports from profiling data."""

    def __init__(self, name: str = "Profiling Report") -> None:
        self.name = name
        self.sections: Dict[str, Dict[str, TimerAccumulator]] = {}

    def add_section(
        self, section_name: str, timings: Dict[str, TimerAccumulator]
    ) -> None:
        self.sections[section_name] = timings

    def time_breakdown(self, section_name: str) -> Dict[str, float]:
        """Return percentage breakdown of time across phases."""
        if section_name not in self.sections:
            return {}
        timings = self.sections[section_name]
        totals = {name: acc.total_ms for name, acc in timings.items()}
        grand_total = sum(totals.values())
        if grand_total == 0:
            return {name: 0.0 for name in totals}
        return {name: (t / grand_total) * 100 for name, t in totals.items()}

    def print_summary(self) -> None:
        """Print a formatted summary table to stdout."""
        print(f"\n{'=' * 70}")
        print(f"  {self.name}")
        print(f"{'=' * 70}")

        for section_name, timings in self.sections.items():
            print(f"\n  [{section_name}]")
            print(f"  {'Phase':<20} {'Total (ms)':>12} {'Mean (ms)':>12} "
                  f"{'Std (ms)':>10} {'P95 (ms)':>10} {'%':>8}")
            print(f"  {'-' * 72}")

            grand_total = sum(acc.total_ms for acc in timings.values())
            for name, acc in timings.items():
                pct = (acc.total_ms / grand_total * 100) if grand_total > 0 else 0
                print(
                    f"  {name:<20} {acc.total_ms:>12.1f} {acc.mean_ms:>12.2f} "
                    f"{acc.std_ms:>10.2f} {acc.p95_ms:>10.2f} {pct:>7.1f}%"
                )

            print(f"  {'TOTAL':<20} {grand_total:>12.1f}")
        print(f"\n{'=' * 70}\n")

    def to_dict(self) -> Dict[str, Any]:
        result = {"name": self.name, "sections": {}}
        for section_name, timings in self.sections.items():
            result["sections"][section_name] = {
                "phases": {name: acc.summary() for name, acc in timings.items()},
                "breakdown_pct": self.time_breakdown(section_name),
            }
        return result

    def to_json(self, path: Optional[str] = None) -> str:
        data = self.to_dict()
        json_str = json.dumps(data, indent=2)
        if path is not None:
            Path(path).write_text(json_str)
        return json_str

    def plot_breakdown(
        self,
        save_path: Optional[str] = None,
        figsize: tuple = (10, 5),
    ) -> None:
        """Plot stacked bar chart of time breakdown across sections."""
        import matplotlib.pyplot as plt

        section_names = list(self.sections.keys())
        if not section_names:
            return

        phase_names = list(next(iter(self.sections.values())).keys())
        colors = plt.cm.Set2.colors

        fig, ax = plt.subplots(figsize=figsize)
        x = range(len(section_names))
        bottoms = [0.0] * len(section_names)

        for i, phase in enumerate(phase_names):
            values = []
            for section in section_names:
                breakdown = self.time_breakdown(section)
                values.append(breakdown.get(phase, 0.0))
            color = colors[i % len(colors)]
            ax.bar(x, values, bottom=bottoms, label=phase, color=color)
            bottoms = [b + v for b, v in zip(bottoms, values)]

        ax.set_xticks(x)
        ax.set_xticklabels(section_names)
        ax.set_ylabel("% of Total Time")
        ax.set_title(self.name)
        ax.legend()
        ax.set_ylim(0, 105)

        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"  Plot saved to {save_path}")
        else:
            plt.show()
        plt.close(fig)
