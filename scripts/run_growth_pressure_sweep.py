#!/usr/bin/env python3
import argparse
from collections import defaultdict
import csv
import re
import subprocess
import sys
from pathlib import Path


SYSTEM_BINS = {
    "static": "./bin/tiered_hive_growth_static",
    "lf_resize": "./bin/tiered_hive_growth_lf_resize",
    "predictive": "./bin/tiered_hive_growth_predictive",
    "adaptive": "./bin/tiered_hive_growth_adaptive",
}


FIELDNAMES = [
    "system",
    "repeat",
    "tier2_ratio",
    "prefill_lf",
    "batch_ops",
    "num_batches",
    "exit_code",
    "avg_batch_mops",
    "min_batch_mops",
    "max_batch_mops",
    "last_batch_mops",
    "total_failed_ops",
    "max_failed_ops_batch",
    "last_failed_ops",
    "max_stash_used",
    "last_stash_used",
    "resize_events",
    "total_resize_amount",
    "max_tier1_lf_pct",
    "last_tier1_lf_pct",
    "max_tier2_lf_pct",
    "last_tier2_lf_pct",
    "last_tier2_buckets",
    "last_memory_mib",
]


AGGREGATE_FIELDNAMES = [
    "system",
    "tier2_ratio",
    "prefill_lf",
    "batch_ops",
    "num_batches",
    "runs",
    "avg_batch_mops_mean",
    "avg_batch_mops_min",
    "avg_batch_mops_max",
    "min_batch_mops_min",
    "total_failed_ops_max",
    "max_stash_used_max",
    "resize_events_mean",
    "resize_events_max",
    "last_tier1_lf_pct_mean",
    "last_tier2_lf_pct_mean",
    "last_memory_mib_mean",
    "last_memory_mib_max",
]


def sanitize_label(label):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", label).strip("_") or "growth"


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


def to_float(value):
    if value is None or value == "":
        return None
    return float(value)


def to_int(value):
    if value is None or value == "":
        return None
    return int(float(value))


def average(values):
    return sum(values) / len(values) if values else None


def summarize_metrics(path):
    rows = []
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        return {}

    throughputs = [to_float(row["throughput_mops"]) for row in rows]
    throughputs = [value for value in throughputs if value is not None]
    failed_ops = [to_int(row["failed_ops"]) or 0 for row in rows]
    stash_used = [to_int(row["stash_used"]) or 0 for row in rows]
    resize_events = [to_int(row["resize_event"]) or 0 for row in rows]
    resize_amounts = [to_int(row["resize_amount"]) or 0 for row in rows]
    tier1_lfs = [100.0 * to_float(row["tier1_load_factor"]) for row in rows]
    tier2_lfs = [100.0 * to_float(row["tier2_load_factor"]) for row in rows]
    memory_mib = [
        (to_float(row["total_memory_bytes"]) or 0.0) / (1024.0 * 1024.0)
        for row in rows
    ]
    tier2_buckets = [to_int(row["tier2_buckets"]) or 0 for row in rows]

    return {
        "avg_batch_mops": average(throughputs),
        "min_batch_mops": min(throughputs) if throughputs else None,
        "max_batch_mops": max(throughputs) if throughputs else None,
        "last_batch_mops": throughputs[-1] if throughputs else None,
        "total_failed_ops": sum(failed_ops),
        "max_failed_ops_batch": max(failed_ops) if failed_ops else None,
        "last_failed_ops": failed_ops[-1] if failed_ops else None,
        "max_stash_used": max(stash_used) if stash_used else None,
        "last_stash_used": stash_used[-1] if stash_used else None,
        "resize_events": sum(resize_events),
        "total_resize_amount": sum(resize_amounts),
        "max_tier1_lf_pct": max(tier1_lfs) if tier1_lfs else None,
        "last_tier1_lf_pct": tier1_lfs[-1] if tier1_lfs else None,
        "max_tier2_lf_pct": max(tier2_lfs) if tier2_lfs else None,
        "last_tier2_lf_pct": tier2_lfs[-1] if tier2_lfs else None,
        "last_tier2_buckets": tier2_buckets[-1] if tier2_buckets else None,
        "last_memory_mib": memory_mib[-1] if memory_mib else None,
    }


def numeric_values(rows, key):
    return [row[key] for row in rows if row.get(key) is not None]


def aggregate_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["system"], row["tier2_ratio"], row["prefill_lf"])].append(row)

    aggregates = []
    for (system, ratio, prefill), group in sorted(
        groups.items(), key=lambda item: (item[0][0], float(item[0][1]), float(item[0][2]))
    ):
        avg_mops = numeric_values(group, "avg_batch_mops")
        min_mops = numeric_values(group, "min_batch_mops")
        failed = numeric_values(group, "total_failed_ops")
        stash = numeric_values(group, "max_stash_used")
        resizes = numeric_values(group, "resize_events")
        last_t1 = numeric_values(group, "last_tier1_lf_pct")
        last_t2 = numeric_values(group, "last_tier2_lf_pct")
        memory = numeric_values(group, "last_memory_mib")
        aggregates.append({
            "system": system,
            "tier2_ratio": ratio,
            "prefill_lf": prefill,
            "batch_ops": group[0]["batch_ops"],
            "num_batches": group[0]["num_batches"],
            "runs": len(group),
            "avg_batch_mops_mean": average(avg_mops),
            "avg_batch_mops_min": min(avg_mops) if avg_mops else None,
            "avg_batch_mops_max": max(avg_mops) if avg_mops else None,
            "min_batch_mops_min": min(min_mops) if min_mops else None,
            "total_failed_ops_max": max(failed) if failed else None,
            "max_stash_used_max": max(stash) if stash else None,
            "resize_events_mean": average(resizes),
            "resize_events_max": max(resizes) if resizes else None,
            "last_tier1_lf_pct_mean": average(last_t1),
            "last_tier2_lf_pct_mean": average(last_t2),
            "last_memory_mib_mean": average(memory),
            "last_memory_mib_max": max(memory) if memory else None,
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
        description="Run sustained insert-growth pressure tests for TieredHive."
    )
    parser.add_argument("--tiered-dir", default=".")
    parser.add_argument("--systems", nargs="+", default=["static", "predictive"],
                        choices=sorted(SYSTEM_BINS))
    parser.add_argument("--table-size", default="20")
    parser.add_argument("--tier2-ratios", nargs="+", default=["0.05", "0.10"])
    parser.add_argument("--prefill-loads", nargs="+", default=["0.80", "0.90"])
    parser.add_argument("--batch-ops", default="524288")
    parser.add_argument("--num-batches", default="4")
    parser.add_argument("--threads", default="256")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--tier2-resize-threshold", default="0.72")
    parser.add_argument("--tier2-predict-threshold", default="0.82")
    parser.add_argument("--adaptive-target-load", default="0.68")
    parser.add_argument("--predict-ahead-batches", default="2")
    parser.add_argument("--metrics-prefix", default="growth_pressure")
    parser.add_argument("--out", default="results/growth_pressure_summary.csv")
    parser.add_argument("--aggregate-out", default=None)
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()

    tiered_dir = Path(args.tiered_dir).resolve()
    out_path = tiered_dir / args.out
    aggregate_path = tiered_dir / args.aggregate_out if args.aggregate_out else None
    prefix = sanitize_label(args.metrics_prefix)

    rows = []
    for repeat in range(1, args.repeats + 1):
        for system in args.systems:
            binary = SYSTEM_BINS[system]
            for ratio in args.tier2_ratios:
                ratio_label = ratio.replace(".", "p")
                for prefill in args.prefill_loads:
                    prefill_label = prefill.replace(".", "")
                    metrics_csv = (
                        f"results/{prefix}_rep{repeat}_{system}_r{ratio_label}_"
                        f"prefill{prefill_label}.csv"
                    )
                    cmd = [
                        binary,
                        "--table_size", args.table_size,
                        "--tier2_ratio", ratio,
                        "--prefill_load_factor", prefill,
                        "--batch_ops", args.batch_ops,
                        "--num_batches", args.num_batches,
                        "--threads-per-block", args.threads,
                        "--tier2_resize_threshold", args.tier2_resize_threshold,
                        "--tier2_predict_threshold", args.tier2_predict_threshold,
                        "--tier2_adaptive_target_load", args.adaptive_target_load,
                        "--predict_ahead_batches", args.predict_ahead_batches,
                        "--metrics_csv", metrics_csv,
                    ]
                    code = run(cmd, tiered_dir, timeout=args.timeout)
                    metrics_path = tiered_dir / metrics_csv
                    summary = summarize_metrics(metrics_path) if metrics_path.exists() else {}
                    rows.append({
                        "system": system,
                        "repeat": repeat,
                        "tier2_ratio": ratio,
                        "prefill_lf": prefill,
                        "batch_ops": args.batch_ops,
                        "num_batches": args.num_batches,
                        "exit_code": code,
                        **summary,
                    })
                    write_csv(out_path, FIELDNAMES, rows)
                    if aggregate_path:
                        write_csv(aggregate_path, AGGREGATE_FIELDNAMES, aggregate_rows(rows))

    aggregates = aggregate_rows(rows)
    if aggregate_path:
        write_csv(aggregate_path, AGGREGATE_FIELDNAMES, aggregates)

    print(f"\nWrote {out_path}", flush=True)
    if aggregate_path:
        print(f"Wrote {aggregate_path}", flush=True)

    print("\nAggregate summary", flush=True)
    print("system,tier2_ratio,prefill_lf,runs,avg_batch_mops_mean,total_failed_ops_max,"
          "max_stash_used_max,resize_events_mean,last_t1_lf_pct,last_t2_lf_pct,"
          "last_memory_mib", flush=True)
    for row in aggregates:
        print(
            f"{row['system']},{row['tier2_ratio']},{row['prefill_lf']},"
            f"{row['runs']},{row['avg_batch_mops_mean']},"
            f"{row['total_failed_ops_max']},{row['max_stash_used_max']},"
            f"{row['resize_events_mean']},{row['last_tier1_lf_pct_mean']},"
            f"{row['last_tier2_lf_pct_mean']},{row['last_memory_mib_mean']}",
            flush=True,
        )

    by_key = {
        (row["system"], row["tier2_ratio"], row["prefill_lf"]): row
        for row in aggregates
    }
    if "static" in args.systems and "predictive" in args.systems:
        print("\nPredictive vs static", flush=True)
        print("tier2_ratio,prefill_lf,predictive_mops,static_mops,predictive_over_static,"
              "predictive_failed_max,static_failed_max,predictive_stash_max,"
              "static_stash_max,memory_delta_mib", flush=True)
        for ratio in args.tier2_ratios:
            for prefill in args.prefill_loads:
                pred = by_key.get(("predictive", ratio, prefill))
                stat = by_key.get(("static", ratio, prefill))
                if not pred or not stat:
                    continue
                pm = pred["avg_batch_mops_mean"]
                sm = stat["avg_batch_mops_mean"]
                speedup = (pm / sm) if pm and sm else None
                memory_delta = (
                    pred["last_memory_mib_mean"] - stat["last_memory_mib_mean"]
                    if pred["last_memory_mib_mean"] is not None and
                    stat["last_memory_mib_mean"] is not None
                    else None
                )
                speedup_s = f"{speedup:.3f}x" if speedup is not None else "NA"
                print(
                    f"{ratio},{prefill},{pm},{sm},{speedup_s},"
                    f"{pred['total_failed_ops_max']},{stat['total_failed_ops_max']},"
                    f"{pred['max_stash_used_max']},{stat['max_stash_used_max']},"
                    f"{memory_delta}",
                    flush=True,
                )

    if "lf_resize" in args.systems and "predictive" in args.systems:
        print("\nPredictive vs lf_resize", flush=True)
        print("tier2_ratio,prefill_lf,predictive_mops,lf_resize_mops,"
              "predictive_over_lf_resize,predictive_failed_max,lf_resize_failed_max,"
              "predictive_stash_max,lf_resize_stash_max,memory_delta_mib,"
              "tier2_lf_delta_pct,resize_events_delta", flush=True)
        for ratio in args.tier2_ratios:
            for prefill in args.prefill_loads:
                pred = by_key.get(("predictive", ratio, prefill))
                reactive = by_key.get(("lf_resize", ratio, prefill))
                if not pred or not reactive:
                    continue
                pm = pred["avg_batch_mops_mean"]
                rm = reactive["avg_batch_mops_mean"]
                speedup = (pm / rm) if pm and rm else None
                memory_delta = (
                    pred["last_memory_mib_mean"] - reactive["last_memory_mib_mean"]
                    if pred["last_memory_mib_mean"] is not None and
                    reactive["last_memory_mib_mean"] is not None
                    else None
                )
                tier2_lf_delta = (
                    pred["last_tier2_lf_pct_mean"] - reactive["last_tier2_lf_pct_mean"]
                    if pred["last_tier2_lf_pct_mean"] is not None and
                    reactive["last_tier2_lf_pct_mean"] is not None
                    else None
                )
                resize_events_delta = (
                    pred["resize_events_mean"] - reactive["resize_events_mean"]
                    if pred["resize_events_mean"] is not None and
                    reactive["resize_events_mean"] is not None
                    else None
                )
                speedup_s = f"{speedup:.3f}x" if speedup is not None else "NA"
                print(
                    f"{ratio},{prefill},{pm},{rm},{speedup_s},"
                    f"{pred['total_failed_ops_max']},{reactive['total_failed_ops_max']},"
                    f"{pred['max_stash_used_max']},{reactive['max_stash_used_max']},"
                    f"{memory_delta},{tier2_lf_delta},{resize_events_delta}",
                    flush=True,
                )

    if "lf_resize" in args.systems and "adaptive" in args.systems:
        print("\nAdaptive vs lf_resize", flush=True)
        print("tier2_ratio,prefill_lf,adaptive_mops,lf_resize_mops,"
              "adaptive_over_lf_resize,adaptive_failed_max,lf_resize_failed_max,"
              "adaptive_stash_max,lf_resize_stash_max,memory_delta_mib,"
              "tier2_lf_delta_pct,resize_events_delta", flush=True)
        for ratio in args.tier2_ratios:
            for prefill in args.prefill_loads:
                adaptive = by_key.get(("adaptive", ratio, prefill))
                reactive = by_key.get(("lf_resize", ratio, prefill))
                if not adaptive or not reactive:
                    continue
                am = adaptive["avg_batch_mops_mean"]
                rm = reactive["avg_batch_mops_mean"]
                speedup = (am / rm) if am and rm else None
                memory_delta = (
                    adaptive["last_memory_mib_mean"] - reactive["last_memory_mib_mean"]
                    if adaptive["last_memory_mib_mean"] is not None and
                    reactive["last_memory_mib_mean"] is not None
                    else None
                )
                tier2_lf_delta = (
                    adaptive["last_tier2_lf_pct_mean"] - reactive["last_tier2_lf_pct_mean"]
                    if adaptive["last_tier2_lf_pct_mean"] is not None and
                    reactive["last_tier2_lf_pct_mean"] is not None
                    else None
                )
                resize_events_delta = (
                    adaptive["resize_events_mean"] - reactive["resize_events_mean"]
                    if adaptive["resize_events_mean"] is not None and
                    reactive["resize_events_mean"] is not None
                    else None
                )
                speedup_s = f"{speedup:.3f}x" if speedup is not None else "NA"
                print(
                    f"{ratio},{prefill},{am},{rm},{speedup_s},"
                    f"{adaptive['total_failed_ops_max']},{reactive['total_failed_ops_max']},"
                    f"{adaptive['max_stash_used_max']},{reactive['max_stash_used_max']},"
                    f"{memory_delta},{tier2_lf_delta},{resize_events_delta}",
                    flush=True,
                )

    if "predictive" in args.systems and "adaptive" in args.systems:
        print("\nAdaptive vs predictive", flush=True)
        print("tier2_ratio,prefill_lf,adaptive_mops,predictive_mops,"
              "adaptive_over_predictive,adaptive_failed_max,predictive_failed_max,"
              "adaptive_stash_max,predictive_stash_max,memory_delta_mib,"
              "tier2_lf_delta_pct,resize_events_delta", flush=True)
        for ratio in args.tier2_ratios:
            for prefill in args.prefill_loads:
                adaptive = by_key.get(("adaptive", ratio, prefill))
                pred = by_key.get(("predictive", ratio, prefill))
                if not adaptive or not pred:
                    continue
                am = adaptive["avg_batch_mops_mean"]
                pm = pred["avg_batch_mops_mean"]
                speedup = (am / pm) if am and pm else None
                memory_delta = (
                    adaptive["last_memory_mib_mean"] - pred["last_memory_mib_mean"]
                    if adaptive["last_memory_mib_mean"] is not None and
                    pred["last_memory_mib_mean"] is not None
                    else None
                )
                tier2_lf_delta = (
                    adaptive["last_tier2_lf_pct_mean"] - pred["last_tier2_lf_pct_mean"]
                    if adaptive["last_tier2_lf_pct_mean"] is not None and
                    pred["last_tier2_lf_pct_mean"] is not None
                    else None
                )
                resize_events_delta = (
                    adaptive["resize_events_mean"] - pred["resize_events_mean"]
                    if adaptive["resize_events_mean"] is not None and
                    pred["resize_events_mean"] is not None
                    else None
                )
                speedup_s = f"{speedup:.3f}x" if speedup is not None else "NA"
                print(
                    f"{ratio},{prefill},{am},{pm},{speedup_s},"
                    f"{adaptive['total_failed_ops_max']},{pred['total_failed_ops_max']},"
                    f"{adaptive['max_stash_used_max']},{pred['max_stash_used_max']},"
                    f"{memory_delta},{tier2_lf_delta},{resize_events_delta}",
                    flush=True,
                )


if __name__ == "__main__":
    try:
        main()
    except subprocess.TimeoutExpired as exc:
        print(f"Timed out while running: {exc.cmd}", file=sys.stderr)
        sys.exit(124)
