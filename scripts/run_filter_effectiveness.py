#!/usr/bin/env python3
"""Measure TieredHive filter effectiveness across load factors and workloads."""
import argparse
import csv
import re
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
    return completed.returncode, completed.stdout


def parse_output(output):
    workload_ops = re.search(
        r"YCSB workload ops - reads:\s*(\d+), updates:\s*(\d+), "
        r"rmws:\s*(\d+), latest inserts:\s*(\d+)",
        output,
    )
    reads = int(workload_ops.group(1)) if workload_ops else None
    rmws = int(workload_ops.group(3)) if workload_ops else None
    total_lookup_ops = None
    if reads is not None:
        total_lookup_ops = reads + (rmws or 0)
    patterns = {
        "throughput_mops": r"Throughput:\s*([\d.]+)\s*Mops/s",
        "failed_ops": r"Failed ops:\s*(\d+)",
        "stash_used": r"Stash used:\s*(\d+)",
        "actual_lf_pct": r"T1 load factor:\s*([\d.]+)%",
        "tier2_lf_pct": r"T2 load factor:\s*([\d.]+)%",
        "redirected_buckets": r"Redirected T1 buckets:\s*(\d+)",
        "filter_checks": r"filter_checks:\s*(\d+)",
        "filter_passed": r"filter_passed:\s*(\d+)",
        "filter_rejected": r"filter_rejected:\s*(\d+)",
        "filter_true_pos": r"filter_true_pos:\s*(\d+)",
        "filter_false_pos": r"filter_false_pos:\s*(\d+)",
        "insert_promoted_t2": r"insert_promoted_t2:\s*(\d+)",
        "insert_updated_t2": r"insert_updated_t2:\s*(\d+)",
        "insert_stashed": r"insert_stashed:\s*(\d+)",
        "insert_failed": r"insert_failed:\s*(\d+)",
        "insert_t2_linear_probe_steps": r"insert_t2_linear_probe_steps:\s*(\d+)",
        "insert_avg_t2_probe_steps": r"insert_avg_t2_probe_steps:\s*([\d.]+)",
    }
    parsed = {}
    for key, pattern in patterns.items():
        match = re.search(pattern, output)
        if match:
            parsed[key] = float(match.group(1)) if "." in match.group(1) else int(match.group(1))
        else:
            parsed[key] = None
    if parsed.get("filter_passed") and parsed["filter_passed"] > 0:
        false_pos = parsed.get("filter_false_pos") or 0
        parsed["fp_rate_pct"] = (false_pos / parsed["filter_passed"]) * 100.0
    else:
        parsed["fp_rate_pct"] = None
    parsed["total_lookup_ops"] = total_lookup_ops
    if total_lookup_ops:
        parsed["filter_reach_pct"] = (
            ((parsed.get("filter_checks") or 0) / total_lookup_ops) * 100.0
        )
        parsed["filter_savings_pct"] = (
            ((parsed.get("filter_rejected") or 0) / total_lookup_ops) * 100.0
        )
    else:
        parsed["filter_reach_pct"] = None
        parsed["filter_savings_pct"] = None
    return parsed


def main():
    parser = argparse.ArgumentParser(
        description="Run TieredHive filter-effectiveness sweeps."
    )
    parser.add_argument("--tiered-dir", default=".")
    parser.add_argument("--table-size", default="20")
    parser.add_argument("--tier2-ratio", default="0.05")
    parser.add_argument("--ops", default="1048576")
    parser.add_argument("--iterations", default="4")
    parser.add_argument("--loads", nargs="+", default=["0.70", "0.80", "0.90", "0.95"])
    parser.add_argument("--workloads", nargs="+", default=["A", "B", "C"])
    parser.add_argument("--out", default="results/filter_effectiveness.csv")
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--build", action="store_true",
                        help="Build with FILTER_STATS_ENABLED=1 before running")
    parser.add_argument("--make-var", action="append", default=[],
                        help="Extra Make variable, e.g. HOT_BUCKET_THRESHOLD=7")
    args = parser.parse_args()

    tiered_dir = Path(args.tiered_dir).resolve()
    if args.build:
        code, _ = run(["make", "clean"], tiered_dir, timeout=args.timeout)
        if code != 0:
            sys.exit(code)
        code, _ = run(["make", "PREDICTIVE_RESIZE=1", "FILTER_STATS_ENABLED=1",
                       "INSERT_COUNTERS_ENABLED=1", *args.make_var, "all"],
                      tiered_dir, timeout=args.timeout)
        if code != 0:
            sys.exit(code)

    out_path = tiered_dir / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    for lf in args.loads:
        for workload in args.workloads:
            metrics_csv = f"results/filter_eff_{workload}_lf{lf.replace('.', '')}.csv"
            cmd = [
                "./bin/tiered_hive_ycsb",
                "--table_size", args.table_size,
                "--tier2_ratio", args.tier2_ratio,
                "--load_factor", lf,
                "--num_operations_ycsb", args.ops,
                "--ycsb_workload_type", workload,
                "--num_iterations", args.iterations,
                "--metrics_csv", metrics_csv,
            ]
            code, output = run(cmd, tiered_dir, timeout=args.timeout)
            rows.append({
                "workload": workload,
                "target_lf": lf,
                "exit_code": code,
                **parse_output(output),
            })

    fieldnames = [
        "workload",
        "target_lf",
        "throughput_mops",
        "failed_ops",
        "stash_used",
        "actual_lf_pct",
        "tier2_lf_pct",
        "redirected_buckets",
        "filter_checks",
        "filter_passed",
        "filter_rejected",
        "filter_true_pos",
        "filter_false_pos",
        "fp_rate_pct",
        "total_lookup_ops",
        "filter_reach_pct",
        "filter_savings_pct",
        "insert_promoted_t2",
        "insert_updated_t2",
        "insert_stashed",
        "insert_failed",
        "insert_t2_linear_probe_steps",
        "insert_avg_t2_probe_steps",
        "exit_code",
    ]
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nWrote {out_path}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except subprocess.TimeoutExpired as exc:
        print(f"Timed out while running: {exc.cmd}", file=sys.stderr)
        sys.exit(124)
