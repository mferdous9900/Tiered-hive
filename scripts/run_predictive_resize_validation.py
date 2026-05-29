#!/usr/bin/env python3
"""Validate predictive Tier 2 resize against the same binary with it disabled.

Build note: do not compile this benchmark with PREDICTIVE_RESIZE=1. The growth
benchmark ORs the runtime flag with the compile-time macro, so a predictive
compile cannot be switched off at runtime.
"""

import argparse
import csv
import re
import statistics
import subprocess
import sys
from pathlib import Path


RAW_FIELDS = [
    "system",
    "repeat",
    "prefill_lf",
    "tier2_ratio",
    "batch_ops",
    "num_batches",
    "exit_code",
    "observed_predictive_resize",
    "last_batch_mops",
    "avg_batch_mops",
    "min_batch_mops",
    "total_failed_ops",
    "last_failed_ops",
    "max_stash_used",
    "last_stash_used",
    "resize_events",
    "total_resize_amount",
    "last_tier1_lf_pct",
    "last_tier2_lf_pct",
    "last_tier2_buckets",
    "last_memory_mib",
    "stageA_pct",
    "stageB_pct",
    "stageC_pct",
    "stageD_pct",
    "stageE_pct",
    "log_path",
    "metrics_csv",
]

MEDIAN_FIELDS = [
    "system",
    "prefill_lf",
    "tier2_ratio",
    "batch_ops",
    "num_batches",
    "runs",
    "exit_code_max",
    "observed_predictive_resize",
    "median_last_batch_mops",
    "median_avg_batch_mops",
    "median_min_batch_mops",
    "max_total_failed_ops",
    "median_total_failed_ops",
    "max_last_failed_ops",
    "max_stash_used",
    "median_last_stash_used",
    "median_resize_events",
    "median_total_resize_amount",
    "median_last_tier1_lf_pct",
    "median_last_tier2_lf_pct",
    "median_last_tier2_buckets",
    "median_last_memory_mib",
    "median_stageA_pct",
    "median_stageB_pct",
    "median_stageC_pct",
    "median_stageD_pct",
    "median_stageE_pct",
]

COMPARE_FIELDS = [
    "prefill_lf",
    "tier2_ratio",
    "batch_ops",
    "num_batches",
    "predictive_median_last_mops",
    "static_median_last_mops",
    "predictive_over_static_last",
    "predictive_failed_max",
    "static_failed_max",
    "predictive_stash_max",
    "static_stash_max",
    "predictive_resize_events_median",
    "static_resize_events_median",
    "predictive_tier2_lf_pct_median",
    "static_tier2_lf_pct_median",
    "memory_delta_mib",
    "predictive_stageC_pct_median",
    "static_stageC_pct_median",
]


def run(cmd, cwd, timeout):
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


def write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def as_float(value):
    if value is None or value == "":
        return None
    return float(value)


def as_int(value):
    if value is None or value == "":
        return None
    return int(float(value))


def median(values):
    clean = [value for value in values if value is not None]
    return statistics.median(clean) if clean else None


def summarize_metrics(path):
    if not path.exists():
        return {}
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}

    throughputs = [as_float(row.get("throughput_mops")) for row in rows]
    throughputs = [value for value in throughputs if value is not None]
    failed_ops = [as_int(row.get("failed_ops")) or 0 for row in rows]
    stash_used = [as_int(row.get("stash_used")) or 0 for row in rows]
    resize_events = [as_int(row.get("resize_event")) or 0 for row in rows]
    resize_amounts = [as_int(row.get("resize_amount")) or 0 for row in rows]
    tier1_lfs = [100.0 * (as_float(row.get("tier1_load_factor")) or 0.0) for row in rows]
    tier2_lfs = [100.0 * (as_float(row.get("tier2_load_factor")) or 0.0) for row in rows]
    tier2_buckets = [as_int(row.get("tier2_buckets")) or 0 for row in rows]
    memory_mib = [
        (as_float(row.get("total_memory_bytes")) or 0.0) / (1024.0 * 1024.0)
        for row in rows
    ]

    return {
        "last_batch_mops": throughputs[-1] if throughputs else None,
        "avg_batch_mops": sum(throughputs) / len(throughputs) if throughputs else None,
        "min_batch_mops": min(throughputs) if throughputs else None,
        "total_failed_ops": sum(failed_ops),
        "last_failed_ops": failed_ops[-1] if failed_ops else None,
        "max_stash_used": max(stash_used) if stash_used else None,
        "last_stash_used": stash_used[-1] if stash_used else None,
        "resize_events": sum(resize_events),
        "total_resize_amount": sum(resize_amounts),
        "last_tier1_lf_pct": tier1_lfs[-1] if tier1_lfs else None,
        "last_tier2_lf_pct": tier2_lfs[-1] if tier2_lfs else None,
        "last_tier2_buckets": tier2_buckets[-1] if tier2_buckets else None,
        "last_memory_mib": memory_mib[-1] if memory_mib else None,
    }


def parse_stdout(stdout):
    observed = None
    match = re.search(r"predictive resize:\s*([01])", stdout)
    if match:
        observed = int(match.group(1))

    stages = {}
    for label, key in [
        ("stageA_replace_t1_cycles", "stageA_pct"),
        ("stageB_claim_t1_cycles", "stageB_pct"),
        ("stageC_promote_t2_cycles", "stageC_pct"),
        ("stageD_t2_cuckoo_cycles", "stageD_pct"),
        ("stageE_stash_cycles", "stageE_pct"),
    ]:
        match = re.search(rf"{label}:\s*[0-9.eE+-]+\s*\(([0-9.eE+-]+)%\)", stdout)
        stages[key] = float(match.group(1)) if match else None
    return observed, stages


def aggregate_raw(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["system"], row["prefill_lf"], row["tier2_ratio"]), []).append(row)

    medians = []
    for (system, prefill, ratio), group in sorted(
        groups.items(), key=lambda item: (item[0][0], float(item[0][1]), float(item[0][2]))
    ):
        out = {
            "system": system,
            "prefill_lf": prefill,
            "tier2_ratio": ratio,
            "batch_ops": group[0]["batch_ops"],
            "num_batches": group[0]["num_batches"],
            "runs": len(group),
            "exit_code_max": max(as_int(row["exit_code"]) or 0 for row in group),
            "observed_predictive_resize": median(
                as_int(row["observed_predictive_resize"]) for row in group
            ),
        }
        for raw_key, median_key in [
            ("last_batch_mops", "median_last_batch_mops"),
            ("avg_batch_mops", "median_avg_batch_mops"),
            ("min_batch_mops", "median_min_batch_mops"),
            ("total_failed_ops", "median_total_failed_ops"),
            ("last_stash_used", "median_last_stash_used"),
            ("resize_events", "median_resize_events"),
            ("total_resize_amount", "median_total_resize_amount"),
            ("last_tier1_lf_pct", "median_last_tier1_lf_pct"),
            ("last_tier2_lf_pct", "median_last_tier2_lf_pct"),
            ("last_tier2_buckets", "median_last_tier2_buckets"),
            ("last_memory_mib", "median_last_memory_mib"),
            ("stageA_pct", "median_stageA_pct"),
            ("stageB_pct", "median_stageB_pct"),
            ("stageC_pct", "median_stageC_pct"),
            ("stageD_pct", "median_stageD_pct"),
            ("stageE_pct", "median_stageE_pct"),
        ]:
            out[median_key] = median(as_float(row[raw_key]) for row in group)
        out["max_total_failed_ops"] = max(as_int(row["total_failed_ops"]) or 0 for row in group)
        out["max_last_failed_ops"] = max(as_int(row["last_failed_ops"]) or 0 for row in group)
        out["max_stash_used"] = max(as_int(row["max_stash_used"]) or 0 for row in group)
        medians.append(out)
    return medians


def compare_medians(medians):
    by_key = {
        (row["system"], row["prefill_lf"], row["tier2_ratio"]): row
        for row in medians
    }
    comparisons = []
    keys = sorted({(row["prefill_lf"], row["tier2_ratio"]) for row in medians},
                  key=lambda item: (float(item[0]), float(item[1])))
    for prefill, ratio in keys:
        pred = by_key.get(("predictive_on", prefill, ratio))
        static = by_key.get(("predictive_off", prefill, ratio))
        if not pred or not static:
            continue
        pred_mops = as_float(pred["median_last_batch_mops"])
        stat_mops = as_float(static["median_last_batch_mops"])
        comparisons.append({
            "prefill_lf": prefill,
            "tier2_ratio": ratio,
            "batch_ops": pred["batch_ops"],
            "num_batches": pred["num_batches"],
            "predictive_median_last_mops": pred_mops,
            "static_median_last_mops": stat_mops,
            "predictive_over_static_last": (
                pred_mops / stat_mops if pred_mops is not None and stat_mops else None
            ),
            "predictive_failed_max": pred["max_total_failed_ops"],
            "static_failed_max": static["max_total_failed_ops"],
            "predictive_stash_max": pred["max_stash_used"],
            "static_stash_max": static["max_stash_used"],
            "predictive_resize_events_median": pred["median_resize_events"],
            "static_resize_events_median": static["median_resize_events"],
            "predictive_tier2_lf_pct_median": pred["median_last_tier2_lf_pct"],
            "static_tier2_lf_pct_median": static["median_last_tier2_lf_pct"],
            "memory_delta_mib": (
                as_float(pred["median_last_memory_mib"]) - as_float(static["median_last_memory_mib"])
                if pred["median_last_memory_mib"] is not None and
                static["median_last_memory_mib"] is not None
                else None
            ),
            "predictive_stageC_pct_median": pred["median_stageC_pct"],
            "static_stageC_pct_median": static["median_stageC_pct"],
        })
    return comparisons


def main():
    parser = argparse.ArgumentParser(
        description="Run T4 predictive-resize on/off validation for growth pressure."
    )
    parser.add_argument("--tiered-dir", default=".")
    parser.add_argument("--binary", default="./bin/tiered_hive_growth")
    parser.add_argument("--systems", nargs="+", default=["predictive_off", "predictive_on"],
                        choices=["predictive_off", "predictive_on"])
    parser.add_argument("--table-size", default="20")
    parser.add_argument("--tier2-ratio", default="0.05")
    parser.add_argument("--prefill-loads", nargs="+", default=["0.70", "0.80", "0.90", "0.95"])
    parser.add_argument("--batch-ops", default="524288")
    parser.add_argument("--num-batches", default="4")
    parser.add_argument("--threads", default="256")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--tier2-resize-threshold", default="0.72")
    parser.add_argument("--tier2-predict-threshold", default="0.82")
    parser.add_argument("--adaptive-target-load", default="0.68")
    parser.add_argument("--predict-ahead-batches", default="2")
    parser.add_argument("--out-dir", default="results/t4/predictive_resize_validation")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--build", action="store_true",
                        help="Build bin/tiered_hive_growth without PREDICTIVE_RESIZE.")
    parser.add_argument("--sm", default="75")
    args = parser.parse_args()

    tiered_dir = Path(args.tiered_dir).resolve()
    out_dir = tiered_dir / args.out_dir
    logs_dir = out_dir / "logs"
    metrics_dir = out_dir / "metrics"
    logs_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    if args.build:
        for cmd in [
            ["make", "clean"],
            [
                "make",
                f"SM={args.sm}",
                "BREAKDOWN_INSERT=1",
                "INSERT_COUNTERS_ENABLED=1",
                "FILTER_STATS_ENABLED=1",
                "bin/tiered_hive_growth",
            ],
        ]:
            code, _ = run(cmd, tiered_dir, timeout=args.timeout)
            if code != 0:
                return code

    raw_rows = []
    for repeat in range(1, args.repeats + 1):
        for system in args.systems:
            predictive_flag = "1" if system == "predictive_on" else "0"
            for prefill in args.prefill_loads:
                prefill_label = prefill.replace(".", "p")
                metrics_csv = metrics_dir / (
                    f"{system}_lf{prefill_label}_repeat{repeat:02d}.csv"
                )
                log_path = logs_dir / f"{system}_lf{prefill_label}_repeat{repeat:02d}.log"
                if metrics_csv.exists():
                    metrics_csv.unlink()
                cmd = [
                    args.binary,
                    "--table_size", args.table_size,
                    "--tier2_ratio", args.tier2_ratio,
                    "--prefill_load_factor", prefill,
                    "--batch_ops", args.batch_ops,
                    "--num_batches", args.num_batches,
                    "--threads-per-block", args.threads,
                    "--predictive_resize", predictive_flag,
                    "--tier2_resize_threshold", args.tier2_resize_threshold,
                    "--tier2_predict_threshold", args.tier2_predict_threshold,
                    "--tier2_adaptive_target_load", args.adaptive_target_load,
                    "--predict_ahead_batches", args.predict_ahead_batches,
                    "--metrics_csv", str(metrics_csv),
                ]
                code, stdout = run(cmd, tiered_dir, timeout=args.timeout)
                log_path.write_text(stdout)
                observed, stages = parse_stdout(stdout)
                summary = summarize_metrics(metrics_csv)
                row = {
                    "system": system,
                    "repeat": repeat,
                    "prefill_lf": prefill,
                    "tier2_ratio": args.tier2_ratio,
                    "batch_ops": args.batch_ops,
                    "num_batches": args.num_batches,
                    "exit_code": code,
                    "observed_predictive_resize": observed,
                    "log_path": str(log_path),
                    "metrics_csv": str(metrics_csv),
                    **summary,
                    **stages,
                }
                raw_rows.append(row)
                write_csv(out_dir / "predictive_resize_validation_raw.csv", RAW_FIELDS, raw_rows)

    medians = aggregate_raw(raw_rows)
    comparisons = compare_medians(medians)
    write_csv(out_dir / "predictive_resize_validation_medians.csv", MEDIAN_FIELDS, medians)
    write_csv(out_dir / "predictive_resize_validation_comparison.csv",
              COMPARE_FIELDS, comparisons)

    print(f"\nWrote {out_dir / 'predictive_resize_validation_raw.csv'}", flush=True)
    print(f"Wrote {out_dir / 'predictive_resize_validation_medians.csv'}", flush=True)
    print(f"Wrote {out_dir / 'predictive_resize_validation_comparison.csv'}", flush=True)

    print("\nPredictive resize comparison", flush=True)
    print("prefill_lf,predictive_last_mops,static_last_mops,predictive_over_static,"
          "predictive_failed_max,static_failed_max,predictive_stash_max,static_stash_max,"
          "predictive_resize_events,static_resize_events,predictive_stageC_pct",
          flush=True)
    for row in comparisons:
        speedup = row["predictive_over_static_last"]
        speedup_s = f"{speedup:.3f}x" if speedup is not None else "NA"
        print(
            f"{row['prefill_lf']},{row['predictive_median_last_mops']},"
            f"{row['static_median_last_mops']},{speedup_s},"
            f"{row['predictive_failed_max']},{row['static_failed_max']},"
            f"{row['predictive_stash_max']},{row['static_stash_max']},"
            f"{row['predictive_resize_events_median']},"
            f"{row['static_resize_events_median']},"
            f"{row['predictive_stageC_pct_median']}",
            flush=True,
        )

    bad_toggle = [
        row for row in raw_rows
        if (row["system"] == "predictive_off" and row["observed_predictive_resize"] != 0) or
        (row["system"] == "predictive_on" and row["observed_predictive_resize"] != 1)
    ]
    if bad_toggle:
        print("\nERROR: at least one run did not observe the requested predictive flag.",
              file=sys.stderr)
        print("This usually means the binary was compiled with PREDICTIVE_RESIZE=1.",
              file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.TimeoutExpired as exc:
        print(f"Timed out while running: {exc.cmd}", file=sys.stderr)
        sys.exit(124)
