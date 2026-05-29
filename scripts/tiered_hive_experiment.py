#!/usr/bin/env python3
"""Run TieredHive comparison experiments and plot per-iteration metrics.

The script assumes the project has already been built with `make build-all-configs`.
It can still run the default binary if only `make all` has been used.
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "bin"
RESULTS = ROOT / "results"


def run(cmd: list[str]) -> None:
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def run_config(label: str, exe: Path, distribution: str, load: float, table_power: int) -> Path:
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{label}_{distribution}_lf{int(load * 100)}.csv"
    if out.exists():
        out.unlink()
    run([
        str(exe),
        "--table_size", str(table_power),
        "--load_factor", str(load),
        "--insert_ratio", "0.70",
        "--lookup_ratio", "0.20",
        "--delete_ratio", "0.10",
        "--distribution", distribution,
        "--num_iterations", "4",
        "--metrics_csv", str(out),
    ])
    return out


def summarize(csv_path: Path) -> dict[str, float]:
    rows = list(csv.DictReader(csv_path.open()))
    if not rows:
        return {}
    last = rows[-1]
    return {
        "throughput_mops": float(last["throughput_mops"]),
        "tier1_load_factor": float(last["tier1_load_factor"]),
        "tier2_load_factor": float(last["tier2_load_factor"]),
        "redirected_buckets": float(last["redirected_buckets"]),
        "stash_used": float(last["stash_used"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--table-power", type=int, default=20)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()

    if args.build:
        run(["make", "build-all-configs"])

    static = BIN / "tiered_hive_static"
    predictive = BIN / "tiered_hive_predictive"
    if not static.exists():
        static = BIN / "tiered_hive_benchmark"
    if not predictive.exists():
        predictive = BIN / "tiered_hive_benchmark"

    csvs: list[tuple[str, Path]] = []
    for distribution in ("uniform", "zipf"):
        for load in (0.80, 0.90, 0.95):
            csvs.append((f"static-{distribution}-{load}", run_config(
                "static", static, distribution, load, args.table_power)))
            csvs.append((f"predictive-{distribution}-{load}", run_config(
                "predictive", predictive, distribution, load, args.table_power)))

    print("\nSummary")
    print("label,throughput_mops,tier1_lf,tier2_lf,redirected_buckets,stash_used")
    for label, path in csvs:
        s = summarize(path)
        if not s:
            continue
        print(
            f"{label},{s['throughput_mops']:.3f},{s['tier1_load_factor']:.4f},"
            f"{s['tier2_load_factor']:.4f},{s['redirected_buckets']:.0f},"
            f"{s['stash_used']:.0f}"
        )


if __name__ == "__main__":
    main()

