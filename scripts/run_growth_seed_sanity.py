#!/usr/bin/env python3
"""Run growth-pressure Stage C sanity across deterministic key offsets.

The growth benchmark does not expose a random seed. It inserts sequential key
ranges starting at --first_key, so this script uses different first-key offsets
as seed-like deterministic layouts for a lightweight T4 noise/hash-placement
sanity pass.
"""

import argparse
import csv
import math
import re
import statistics
import subprocess
from pathlib import Path


RAW_FIELDS = [
    "seed",
    "first_key",
    "prefill_lf",
    "tier2_ratio",
    "batch_ops",
    "num_batches",
    "exit_code",
    "last_batch_mops",
    "avg_batch_mops",
    "min_batch_mops",
    "total_failed_ops",
    "last_failed_ops",
    "max_stash_used",
    "last_stash_used",
    "resize_events",
    "last_tier2_lf_pct",
    "last_memory_mib",
    "stageA_pct",
    "stageB_pct",
    "stageC_pct",
    "stageD_pct",
    "stageE_pct",
    "log_path",
    "metrics_csv",
]

SUMMARY_FIELDS = [
    "prefill_lf",
    "tier2_ratio",
    "batch_ops",
    "num_batches",
    "runs",
    "exit_code_max",
    "stageC_pct_median",
    "stageC_pct_min",
    "stageC_pct_max",
    "stageC_pct_range",
    "stageC_pct_mean",
    "stageC_pct_stdev",
    "stageC_pct_cv_pct",
    "last_batch_mops_median",
    "last_batch_mops_min",
    "last_batch_mops_max",
    "last_batch_mops_cv_pct",
    "failed_ops_max",
    "stash_used_max",
    "resize_events_median",
    "tier2_lf_pct_median",
    "memory_mib_median",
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


def clean(values):
    return [value for value in values if value is not None]


def median(values):
    vals = clean(values)
    return statistics.median(vals) if vals else None


def cv_pct(values):
    vals = clean(values)
    if len(vals) < 2:
        return 0.0 if vals else None
    mean = statistics.mean(vals)
    if mean == 0:
        return 0.0
    return 100.0 * statistics.stdev(vals) / mean


def summarize_metrics(path):
    if not path.exists():
        return {}
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}

    throughputs = clean(as_float(row.get("throughput_mops")) for row in rows)
    failed_ops = [as_int(row.get("failed_ops")) or 0 for row in rows]
    stash_used = [as_int(row.get("stash_used")) or 0 for row in rows]
    resize_events = [as_int(row.get("resize_event")) or 0 for row in rows]
    tier2_lfs = [100.0 * (as_float(row.get("tier2_load_factor")) or 0.0) for row in rows]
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
        "last_tier2_lf_pct": tier2_lfs[-1] if tier2_lfs else None,
        "last_memory_mib": memory_mib[-1] if memory_mib else None,
    }


def parse_stdout(stdout):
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
    return stages


def seed_to_first_key(seed, stride):
    return 1 + int(seed) * int(stride)


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["prefill_lf"], row["tier2_ratio"]), []).append(row)

    summaries = []
    for (prefill, ratio), group in sorted(
        groups.items(), key=lambda item: (float(item[0][0]), float(item[0][1]))
    ):
        stage_c = clean(as_float(row["stageC_pct"]) for row in group)
        mops = clean(as_float(row["last_batch_mops"]) for row in group)
        summary = {
            "prefill_lf": prefill,
            "tier2_ratio": ratio,
            "batch_ops": group[0]["batch_ops"],
            "num_batches": group[0]["num_batches"],
            "runs": len(group),
            "exit_code_max": max(as_int(row["exit_code"]) or 0 for row in group),
            "stageC_pct_median": median(stage_c),
            "stageC_pct_min": min(stage_c) if stage_c else None,
            "stageC_pct_max": max(stage_c) if stage_c else None,
            "stageC_pct_range": (max(stage_c) - min(stage_c)) if stage_c else None,
            "stageC_pct_mean": statistics.mean(stage_c) if stage_c else None,
            "stageC_pct_stdev": statistics.stdev(stage_c) if len(stage_c) > 1 else 0.0,
            "stageC_pct_cv_pct": cv_pct(stage_c),
            "last_batch_mops_median": median(mops),
            "last_batch_mops_min": min(mops) if mops else None,
            "last_batch_mops_max": max(mops) if mops else None,
            "last_batch_mops_cv_pct": cv_pct(mops),
            "failed_ops_max": max(as_int(row["total_failed_ops"]) or 0 for row in group),
            "stash_used_max": max(as_int(row["max_stash_used"]) or 0 for row in group),
            "resize_events_median": median(as_float(row["resize_events"]) for row in group),
            "tier2_lf_pct_median": median(as_float(row["last_tier2_lf_pct"]) for row in group),
            "memory_mib_median": median(as_float(row["last_memory_mib"]) for row in group),
        }
        summaries.append(summary)
    return summaries


def main():
    parser = argparse.ArgumentParser(
        description="Run growth-pressure Stage C sanity across first-key offsets."
    )
    parser.add_argument("--tiered-dir", default=".")
    parser.add_argument("--binary", default="./bin/tiered_hive_growth")
    parser.add_argument("--prefill-loads", nargs="+", type=float, default=[0.90, 0.95])
    parser.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303, 404, 505])
    parser.add_argument("--first-key-stride", type=int, default=100000000)
    parser.add_argument("--tier2-ratio", type=float, default=0.05)
    parser.add_argument("--table-size", type=int, default=20)
    parser.add_argument("--batch-ops", type=int, default=524288)
    parser.add_argument("--num-batches", type=int, default=4)
    parser.add_argument("--threads", type=int, default=256)
    parser.add_argument("--predictive-resize", type=int, default=1)
    parser.add_argument("--out-dir", default="results/t4/growth_seed_sanity")
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()

    tiered_dir = Path(args.tiered_dir).resolve()
    out_dir = tiered_dir / args.out_dir
    logs_dir = out_dir / "logs"
    metrics_dir = out_dir / "metrics"
    logs_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = []
    for prefill_lf in args.prefill_loads:
        for seed in args.seeds:
            first_key = seed_to_first_key(seed, args.first_key_stride)
            tag = f"lf{prefill_lf:.2f}_seed{seed}".replace(".", "p")
            metrics_csv = metrics_dir / f"{tag}.csv"
            log_path = logs_dir / f"{tag}.log"
            cmd = [
                args.binary,
                "--table_size", str(args.table_size),
                "--tier2_ratio", str(args.tier2_ratio),
                "--prefill_load_factor", str(prefill_lf),
                "--batch_ops", str(args.batch_ops),
                "--num_batches", str(args.num_batches),
                "--first_key", str(first_key),
                "--threads-per-block", str(args.threads),
                "--metrics_csv", str(metrics_csv),
                "--predictive_resize", str(args.predictive_resize),
            ]
            exit_code, stdout = run(cmd, tiered_dir, args.timeout)
            log_path.write_text(stdout)
            metrics = summarize_metrics(metrics_csv)
            stages = parse_stdout(stdout)
            row = {
                "seed": seed,
                "first_key": first_key,
                "prefill_lf": f"{prefill_lf:.2f}",
                "tier2_ratio": args.tier2_ratio,
                "batch_ops": args.batch_ops,
                "num_batches": args.num_batches,
                "exit_code": exit_code,
                "log_path": log_path,
                "metrics_csv": metrics_csv,
            }
            row.update(metrics)
            row.update(stages)
            raw_rows.append(row)
            write_csv(out_dir / "growth_seed_sanity_raw.csv", RAW_FIELDS, raw_rows)

    summary_rows = summarize(raw_rows)
    write_csv(out_dir / "growth_seed_sanity_summary.csv", SUMMARY_FIELDS, summary_rows)

    print(f"\nWrote {out_dir / 'growth_seed_sanity_raw.csv'}")
    print(f"Wrote {out_dir / 'growth_seed_sanity_summary.csv'}")
    print("\nSummary")
    print(",".join(SUMMARY_FIELDS))
    for row in summary_rows:
        print(",".join(str(row.get(field, "")) for field in SUMMARY_FIELDS))

    bad = [row for row in summary_rows if as_float(row["stageC_pct_cv_pct"]) and
           as_float(row["stageC_pct_cv_pct"]) > 10.0]
    if bad:
        print("\nStage C CV above 10%; treat stability claim cautiously.")
        for row in bad:
            print(f"  lf={row['prefill_lf']} stageC_cv={row['stageC_pct_cv_pct']:.2f}%")


if __name__ == "__main__":
    main()
