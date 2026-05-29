#!/usr/bin/env python3
"""Run TieredHive/Hive YCSB-style gates across key-skew theta values."""
import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd, cwd, timeout=None):
    print(f"\nRUN [{cwd}]: {' '.join(cmd)}", flush=True)
    completed = subprocess.run(
        cmd,
        cwd=cwd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
    )
    print(completed.stdout, flush=True)
    return completed.returncode


def theta_label(theta):
    return theta.replace(".", "p").replace("-", "m")


def main():
    parser = argparse.ArgumentParser(
        description="Sweep YCSB-style key skew theta for TieredHive vs Hive."
    )
    parser.add_argument("--tiered-dir", default=".")
    parser.add_argument("--hive-dir", default="..")
    parser.add_argument("--thetas", nargs="+", default=["0.0", "0.5", "0.8", "0.99", "1.2", "1.5"])
    parser.add_argument("--loads", nargs="+", default=["0.90", "0.95"])
    parser.add_argument("--workloads", nargs="+", default=["A", "B", "C"])
    parser.add_argument("--table-size-tiered", default="20")
    parser.add_argument("--table-size-hive", default="23")
    parser.add_argument("--tier2-ratio", default="0.05")
    parser.add_argument("--ops", default="1048576")
    parser.add_argument("--iterations", default="8")
    parser.add_argument("--repeats", default="3")
    parser.add_argument("--seed", default="123")
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--out-dir", default="results/zipf_theta_sweep")
    parser.add_argument("--timeout", type=int, default=7200)
    args = parser.parse_args()

    tiered_dir = Path(args.tiered_dir).resolve()
    out_dir = Path(args.out_dir)

    for theta in args.thetas:
        label = theta_label(theta)
        cmd = [
            sys.executable,
            "scripts/run_competitive_ycsb.py",
            "--tiered-dir", str(tiered_dir),
            "--hive-dir", str(Path(args.hive_dir).resolve()),
            "--table-size-tiered", args.table_size_tiered,
            "--table-size-hive", args.table_size_hive,
            "--tier2-ratio", args.tier2_ratio,
            "--ops", args.ops,
            "--iterations", args.iterations,
            "--repeats", args.repeats,
            "--seed", args.seed,
            "--zipf-theta", theta,
            "--loads", *args.loads,
            "--workloads", *args.workloads,
            "--require-bigger-hive-win",
            "--raw-dir", str(out_dir / f"raw_theta{label}"),
            "--out", str(out_dir / f"competitive_theta{label}.csv"),
            "--sweep-timeout", str(args.timeout),
        ]
        if args.skip_build:
            cmd.append("--skip-build")
        code = run(cmd, tiered_dir, timeout=args.timeout)
        if code != 0:
            return code
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.TimeoutExpired as exc:
        print(f"Timed out while running: {exc.cmd}", file=sys.stderr)
        sys.exit(124)
