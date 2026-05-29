#!/usr/bin/env python3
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


def parse_tiered(output):
    patterns = {
        "throughput_mops": r"Throughput:\s*([\d.]+)\s*Mops/s",
        "failed_ops": r"Failed ops:\s*(\d+)",
        "stash_used": r"Stash used:\s*(\d+)",
        "actual_lf_pct": r"T1 load factor:\s*([\d.]+)%",
        "tier2_lf_pct": r"T2 load factor:\s*([\d.]+)%",
        "redirected_buckets": r"Redirected T1 buckets:\s*(\d+)",
        "tier1_occupied": r"T1 occupied slots:\s*(\d+)",
        "tier2_occupied": r"T2 occupied slots:\s*(\d+)",
        "estimated_memory_bytes": r"Estimated memory bytes:\s*(\d+)",
    }
    parsed = {}
    for key, pattern in patterns.items():
        match = re.search(pattern, output)
        if not match:
            parsed[key] = None
        elif key.endswith("_pct") or key == "throughput_mops":
            parsed[key] = float(match.group(1))
        else:
            parsed[key] = int(match.group(1))
    if parsed["estimated_memory_bytes"] is not None:
        parsed["estimated_memory_mib"] = parsed["estimated_memory_bytes"] / (1024.0 * 1024.0)
    else:
        parsed["estimated_memory_mib"] = None
    return parsed


def main():
    parser = argparse.ArgumentParser(
        description="Sweep HOT_BUCKET_THRESHOLD across TieredHive YCSB runs."
    )
    parser.add_argument("--tiered-dir", default=".", help="TieredHive project directory")
    parser.add_argument("--thresholds", nargs="+", default=["5", "6", "7", "8"])
    parser.add_argument("--loads", nargs="+", default=["0.85", "0.90", "0.95"])
    parser.add_argument("--workloads", nargs="+", default=["A"])
    parser.add_argument("--table-size", default="20")
    parser.add_argument("--tier2-ratio", default="0.05")
    parser.add_argument("--ops", default="1048576")
    parser.add_argument("--iterations", default="4")
    parser.add_argument("--threads", default="256")
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--build", action="store_true",
                        help="Run make build-threshold-sweep before the sweep")
    parser.add_argument("--bin-template", default="./bin/tiered_hive_ycsb_thresh{threshold}",
                        help="Binary path template relative to tiered-dir")
    parser.add_argument("--out", default="results/threshold_sweep_summary.csv")
    args = parser.parse_args()

    tiered_dir = Path(args.tiered_dir).resolve()
    if args.build:
        code, _ = run(["make", "build-threshold-sweep"], tiered_dir, timeout=args.timeout * 4)
        if code != 0:
            sys.exit(code)

    out_path = tiered_dir / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    for threshold in args.thresholds:
        binary = args.bin_template.format(threshold=threshold)
        for lf in args.loads:
            for workload in args.workloads:
                metrics_csv = (
                    f"results/threshold{threshold}_ycsb_{workload}_"
                    f"lf{lf.replace('.', '')}.csv"
                )
                cmd = [
                    binary,
                    "--table_size", args.table_size,
                    "--tier2_ratio", args.tier2_ratio,
                    "--load_factor", lf,
                    "--num_operations_ycsb", args.ops,
                    "--ycsb_workload_type", workload,
                    "--num_iterations", args.iterations,
                    "--threads-per-block", args.threads,
                    "--metrics_csv", metrics_csv,
                ]
                code, output = run(cmd, tiered_dir, timeout=args.timeout)
                rows.append({
                    "threshold": threshold,
                    "workload": workload,
                    "target_lf": lf,
                    "exit_code": code,
                    **parse_tiered(output),
                })

                with out_path.open("w", newline="") as f:
                    writer = csv.DictWriter(
                        f,
                        fieldnames=[
                            "threshold",
                            "workload",
                            "target_lf",
                            "throughput_mops",
                            "failed_ops",
                            "stash_used",
                            "redirected_buckets",
                            "actual_lf_pct",
                            "tier2_lf_pct",
                            "tier1_occupied",
                            "tier2_occupied",
                            "estimated_memory_bytes",
                            "estimated_memory_mib",
                            "exit_code",
                        ],
                    )
                    writer.writeheader()
                    writer.writerows(rows)

    print(f"\nWrote {out_path}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except subprocess.TimeoutExpired as exc:
        print(f"Timed out while running: {exc.cmd}", file=sys.stderr)
        sys.exit(124)
