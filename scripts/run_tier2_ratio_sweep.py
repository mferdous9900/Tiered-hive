#!/usr/bin/env python3
import argparse
from collections import defaultdict
import csv
import re
import subprocess
import sys
from pathlib import Path


def sanitize_label(label):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", label).strip("_") or "tiered"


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
        "redirected_buckets": r"Redirected T1 buckets:\s*(\d+)",
        "actual_lf_pct": r"T1 load factor:\s*([\d.]+)%",
        "tier2_lf_pct": r"T2 load factor:\s*([\d.]+)%",
        "tier1_buckets": r"T1 buckets:\s*(\d+)",
        "tier2_buckets": r"T2 buckets:\s*(\d+)",
        "tier1_occupied": r"T1 occupied slots:\s*(\d+)",
        "tier2_occupied": r"T2 occupied slots:\s*(\d+)",
        "recent_window_slots": r"Recent window slots:\s*(\d+)",
        "estimated_memory_bytes": r"Estimated memory bytes:\s*(\d+)",
        "vectorized_scan": r"vectorized scan:\s*(\d+)",
        "early_update_exit": r"early update exit:\s*(\d+)",
    }

    parsed = {}
    for key, pattern in patterns.items():
        match = re.search(pattern, output)
        if not match:
            parsed[key] = None
            continue
        value = match.group(1)
        parsed[key] = float(value) if key.endswith("_pct") or key == "throughput_mops" else int(value)

    memory_bytes = parsed.get("estimated_memory_bytes")
    parsed["estimated_memory_mib"] = (
        memory_bytes / (1024.0 * 1024.0) if memory_bytes is not None else None
    )
    return parsed


RAW_FIELDNAMES = [
    "system",
    "repeat",
    "tier2_ratio",
    "target_lf",
    "workload",
    "throughput_mops",
    "failed_ops",
    "stash_used",
    "redirected_buckets",
    "actual_lf_pct",
    "tier2_lf_pct",
    "tier1_buckets",
    "tier2_buckets",
    "tier1_occupied",
    "tier2_occupied",
    "recent_window_slots",
    "estimated_memory_bytes",
    "estimated_memory_mib",
    "vectorized_scan",
    "early_update_exit",
    "exit_code",
]


AGGREGATE_FIELDNAMES = [
    "system",
    "tier2_ratio",
    "target_lf",
    "workload",
    "runs",
    "valid_runs",
    "throughput_avg_mops",
    "throughput_min_mops",
    "throughput_max_mops",
    "failed_ops_max",
    "stash_used_max",
    "tier2_lf_avg_pct",
    "tier2_lf_max_pct",
    "estimated_memory_avg_mib",
    "estimated_memory_max_mib",
    "exit_code_max",
]


def numeric_values(rows, key):
    return [row[key] for row in rows if row.get(key) is not None]


def average(values):
    return (sum(values) / len(values)) if values else None


def maximum(values):
    return max(values) if values else None


def minimum(values):
    return min(values) if values else None


def aggregate_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["tier2_ratio"], row["target_lf"], row["workload"])].append(row)

    aggregates = []
    for (ratio, lf, workload), group in sorted(
        groups.items(), key=lambda item: (float(item[0][1]), item[0][2], float(item[0][0]))
    ):
        throughputs = numeric_values(group, "throughput_mops")
        tier2_lfs = numeric_values(group, "tier2_lf_pct")
        memory_mibs = numeric_values(group, "estimated_memory_mib")
        failed_ops = numeric_values(group, "failed_ops")
        stash_used = numeric_values(group, "stash_used")
        exit_codes = numeric_values(group, "exit_code")
        aggregates.append({
            "system": group[0]["system"],
            "tier2_ratio": ratio,
            "target_lf": lf,
            "workload": workload,
            "runs": len(group),
            "valid_runs": len(throughputs),
            "throughput_avg_mops": average(throughputs),
            "throughput_min_mops": minimum(throughputs),
            "throughput_max_mops": maximum(throughputs),
            "failed_ops_max": maximum(failed_ops),
            "stash_used_max": maximum(stash_used),
            "tier2_lf_avg_pct": average(tier2_lfs),
            "tier2_lf_max_pct": maximum(tier2_lfs),
            "estimated_memory_avg_mib": average(memory_mibs),
            "estimated_memory_max_mib": maximum(memory_mibs),
            "exit_code_max": maximum(exit_codes),
        })
    return aggregates


def write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Run a TieredHive YCSB sweep across Tier-2 ratios."
    )
    parser.add_argument("--tiered-dir", default=".", help="TieredHive project directory")
    parser.add_argument("--tiered-bin", default="./bin/tiered_hive_ycsb_predictive")
    parser.add_argument("--tiered-label", default="TieredHive_predictive")
    parser.add_argument("--metrics-prefix", default=None)
    parser.add_argument("--table-size-tiered", default="20")
    parser.add_argument("--tier2-ratios", nargs="+",
                        default=["0.01", "0.025", "0.05", "0.10", "0.20"])
    parser.add_argument("--loads", nargs="+", default=["0.70", "0.80", "0.90", "0.95"])
    parser.add_argument("--workloads", nargs="+", default=["A", "B", "C", "D"])
    parser.add_argument("--ops", default="1048576")
    parser.add_argument("--iterations", default="4")
    parser.add_argument("--repeats", type=int, default=1,
                        help="Independent executions per ratio/load/workload cell")
    parser.add_argument("--threads", default="256")
    parser.add_argument("--out", default="results/ycsb_tier2_ratio_sweep.csv")
    parser.add_argument("--aggregate-out", default=None,
                        help="Optional CSV path for averaged per-cell results")
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--recent-route-min-lf", default=None)
    parser.add_argument("--route-recent-to-t2", choices=["0", "1"], default=None)
    parser.add_argument("--recent-window", choices=["0", "1"], default=None)
    args = parser.parse_args()

    tiered_dir = Path(args.tiered_dir).resolve()
    out_path = tiered_dir / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    aggregate_path = tiered_dir / args.aggregate_out if args.aggregate_out else None
    metrics_prefix = sanitize_label(args.metrics_prefix or args.tiered_label)

    rows = []
    for repeat in range(1, args.repeats + 1):
        repeat_label = f"_rep{repeat}" if args.repeats > 1 else ""
        for ratio in args.tier2_ratios:
            ratio_label = ratio.replace(".", "p")
            for lf in args.loads:
                for workload in args.workloads:
                    metrics_csv = (
                        f"results/{metrics_prefix}{repeat_label}_r{ratio_label}_"
                        f"ycsb_{workload}_lf{lf.replace('.', '')}_sweep.csv"
                    )
                    cmd = [
                        args.tiered_bin,
                        "--table_size", args.table_size_tiered,
                        "--tier2_ratio", ratio,
                        "--load_factor", lf,
                        "--num_operations_ycsb", args.ops,
                        "--ycsb_workload_type", workload,
                        "--num_iterations", args.iterations,
                        "--threads-per-block", args.threads,
                        "--metrics_csv", metrics_csv,
                    ]
                    if args.recent_route_min_lf is not None:
                        cmd.extend(["--recent_route_min_lf", args.recent_route_min_lf])
                    if args.route_recent_to_t2 is not None:
                        cmd.extend(["--route_recent_to_t2", args.route_recent_to_t2])
                    if args.recent_window is not None:
                        cmd.extend(["--recent_window", args.recent_window])

                    code, output = run(cmd, tiered_dir, timeout=args.timeout)
                    parsed = parse_tiered(output)
                    rows.append({
                        "system": args.tiered_label,
                        "repeat": repeat,
                        "tier2_ratio": ratio,
                        "target_lf": lf,
                        "workload": workload,
                        "exit_code": code,
                        **parsed,
                    })

                    write_csv(out_path, RAW_FIELDNAMES, rows)
                    if aggregate_path:
                        write_csv(
                            aggregate_path,
                            AGGREGATE_FIELDNAMES,
                            aggregate_rows(rows),
                        )

    aggregates = aggregate_rows(rows)
    if aggregate_path:
        write_csv(aggregate_path, AGGREGATE_FIELDNAMES, aggregates)

    print(f"\nWrote {out_path}", flush=True)
    if aggregate_path:
        print(f"Wrote {aggregate_path}", flush=True)

    print("\nRaw summary", flush=True)
    print("repeat,tier2_ratio,target_lf,workload,throughput_mops,failed_ops,stash_used,"
          "tier2_lf_pct,estimated_memory_mib", flush=True)
    for row in rows:
        print(
            f"{row['repeat']},{row['tier2_ratio']},{row['target_lf']},{row['workload']},"
            f"{row['throughput_mops']},{row['failed_ops']},{row['stash_used']},"
            f"{row['tier2_lf_pct']},{row['estimated_memory_mib']}",
            flush=True,
        )

    print("\nAggregate summary", flush=True)
    print("tier2_ratio,target_lf,workload,runs,avg_mops,min_mops,max_mops,"
          "max_failed_ops,max_stash_used,avg_memory_mib", flush=True)
    for row in aggregates:
        print(
            f"{row['tier2_ratio']},{row['target_lf']},{row['workload']},"
            f"{row['runs']},{row['throughput_avg_mops']},"
            f"{row['throughput_min_mops']},{row['throughput_max_mops']},"
            f"{row['failed_ops_max']},{row['stash_used_max']},"
            f"{row['estimated_memory_avg_mib']}",
            flush=True,
        )

    print("\nBest ratio per target_lf/workload by average throughput", flush=True)
    print("target_lf,workload,best_ratio,avg_mops,min_mops,max_mops,"
          "avg_memory_mib,max_stash_used,tier2_lf_avg_pct", flush=True)
    for lf in args.loads:
        for workload in args.workloads:
            candidates = [
                row for row in aggregates
                if row["target_lf"] == lf and row["workload"] == workload and
                row["throughput_avg_mops"] is not None
            ]
            if not candidates:
                continue
            best = max(candidates, key=lambda row: row["throughput_avg_mops"])
            print(
                f"{lf},{workload},{best['tier2_ratio']},"
                f"{best['throughput_avg_mops']},{best['throughput_min_mops']},"
                f"{best['throughput_max_mops']},{best['estimated_memory_avg_mib']},"
                f"{best['stash_used_max']},{best['tier2_lf_avg_pct']}",
                flush=True,
            )


if __name__ == "__main__":
    try:
        main()
    except subprocess.TimeoutExpired as exc:
        print(f"Timed out while running: {exc.cmd}", file=sys.stderr)
        sys.exit(124)
