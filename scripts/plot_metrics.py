#!/usr/bin/env python3
"""Plot TieredHive metrics CSV files produced by the benchmark."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def read_rows(path: Path) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for row in csv.DictReader(path.open()):
        rows.append({k: float(v) for k, v in row.items()})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/tiered_hive_metrics.png"))
    args = parser.parse_args()

    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
    for path in args.csv:
        rows = read_rows(path)
        if not rows:
            continue
        x = [r["iteration"] for r in rows]
        label = path.stem
        axes[0].plot(x, [r["throughput_mops"] for r in rows], marker="o", label=label)
        axes[1].plot(x, [r["tier2_load_factor"] for r in rows], marker="o", label=label)
        axes[2].plot(x, [r["redirected_buckets"] for r in rows], marker="o", label=label)

    axes[0].set_ylabel("Throughput (Mops/s)")
    axes[1].set_ylabel("Tier 2 LF")
    axes[2].set_ylabel("Redirected T1 buckets")
    axes[2].set_xlabel("Iteration")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()

