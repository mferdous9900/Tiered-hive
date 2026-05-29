#!/usr/bin/env python3
import argparse
import csv
import math
import os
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
    throughput = re.search(r"Throughput:\s*([\d.]+)\s*Mops/s", output)
    failed = re.search(r"Failed ops:\s*(\d+)", output)
    stash = re.search(r"Stash used:\s*(\d+)", output)
    t1 = re.search(r"T1 load factor:\s*([\d.]+)%", output)
    t2 = re.search(r"T2 load factor:\s*([\d.]+)%", output)
    redirected = re.search(r"Redirected T1 buckets:\s*(\d+)", output)
    t1_occ = re.search(r"T1 occupied slots:\s*(\d+)", output)
    t2_occ = re.search(r"T2 occupied slots:\s*(\d+)", output)
    recent_slots = re.search(r"Recent window slots:\s*(\d+)", output)
    memory_bytes = re.search(r"Estimated memory bytes:\s*(\d+)", output)
    vectorized = re.search(r"vectorized scan:\s*(\d+)", output)
    early_exit = re.search(r"early update exit:\s*(\d+)", output)
    filter_checks = re.search(r"filter_checks:\s*(\d+)", output)
    filter_passed = re.search(r"filter_passed:\s*(\d+)", output)
    filter_rejected = re.search(r"filter_rejected:\s*(\d+)", output)
    filter_true_pos = re.search(r"filter_true_pos:\s*(\d+)", output)
    filter_false_pos = re.search(r"filter_false_pos:\s*(\d+)", output)
    insert_promoted_t2 = re.search(r"insert_promoted_t2:\s*(\d+)", output)
    insert_updated_t2 = re.search(r"insert_updated_t2:\s*(\d+)", output)
    insert_stashed = re.search(r"insert_stashed:\s*(\d+)", output)
    insert_failed = re.search(r"insert_failed:\s*(\d+)", output)
    insert_t2_claim_direct = re.search(r"insert_t2_claim_direct:\s*(\d+)", output)
    insert_t2_probe_steps = re.search(r"insert_t2_linear_probe_steps:\s*(\d+)", output)
    insert_avg_t2_probe_steps = re.search(r"insert_avg_t2_probe_steps:\s*([\d.]+)", output)
    filter_passed_value = int(filter_passed.group(1)) if filter_passed else None
    filter_false_pos_value = int(filter_false_pos.group(1)) if filter_false_pos else None
    return {
        "throughput_mops": float(throughput.group(1)) if throughput else None,
        "failed_ops": int(failed.group(1)) if failed else None,
        "stash_used": int(stash.group(1)) if stash else None,
        "redirected_buckets": int(redirected.group(1)) if redirected else None,
        "actual_lf_pct": float(t1.group(1)) if t1 else None,
        "tier2_lf_pct": float(t2.group(1)) if t2 else None,
        "tier1_occupied": int(t1_occ.group(1)) if t1_occ else None,
        "tier2_occupied": int(t2_occ.group(1)) if t2_occ else None,
        "recent_window_slots": int(recent_slots.group(1)) if recent_slots else None,
        "estimated_memory_bytes": int(memory_bytes.group(1)) if memory_bytes else None,
        "estimated_memory_mib": (
            int(memory_bytes.group(1)) / (1024.0 * 1024.0) if memory_bytes else None
        ),
        "vectorized_scan": int(vectorized.group(1)) if vectorized else None,
        "early_update_exit": int(early_exit.group(1)) if early_exit else None,
        "filter_checks": int(filter_checks.group(1)) if filter_checks else None,
        "filter_passed": filter_passed_value,
        "filter_rejected": int(filter_rejected.group(1)) if filter_rejected else None,
        "filter_true_pos": int(filter_true_pos.group(1)) if filter_true_pos else None,
        "filter_false_pos": filter_false_pos_value,
        "filter_fp_rate_pct": (
            (filter_false_pos_value / filter_passed_value) * 100.0
            if filter_passed_value else None
        ),
        "insert_promoted_t2": (
            int(insert_promoted_t2.group(1)) if insert_promoted_t2 else None
        ),
        "insert_updated_t2": (
            int(insert_updated_t2.group(1)) if insert_updated_t2 else None
        ),
        "insert_stashed": int(insert_stashed.group(1)) if insert_stashed else None,
        "insert_failed": int(insert_failed.group(1)) if insert_failed else None,
        "insert_t2_claim_direct": (
            int(insert_t2_claim_direct.group(1)) if insert_t2_claim_direct else None
        ),
        "insert_t2_linear_probe_steps": (
            int(insert_t2_probe_steps.group(1)) if insert_t2_probe_steps else None
        ),
        "insert_avg_t2_probe_steps": (
            float(insert_avg_t2_probe_steps.group(1))
            if insert_avg_t2_probe_steps else None
        ),
    }


def parse_hive(output):
    throughput = re.search(r"Throughput:\s*([\d.]+)", output)
    failed = re.search(r"Unsuccessful ops:\s*(\d+)", output)
    lf_matches = re.findall(r"Iteration\s+\d+\s+Load Factor:\s*([\d.]+)%", output)
    table_size = re.search(r"Config: Table Size=(\d+)", output)
    active_bytes = re.search(r"Estimated Hive active table bytes:\s*(\d+)", output)
    reserved_table_bytes = re.search(r"Estimated Hive reserved table bytes:\s*(\d+)", output)
    reserved_stash_bytes = re.search(r"Estimated Hive reserved stash bytes:\s*(\d+)", output)
    active_bytes_value = int(active_bytes.group(1)) if active_bytes else None
    reserved_table_value = (
        int(reserved_table_bytes.group(1)) if reserved_table_bytes else None
    )
    reserved_stash_value = (
        int(reserved_stash_bytes.group(1)) if reserved_stash_bytes else None
    )
    reserved_total = (
        reserved_table_value + reserved_stash_value
        if reserved_table_value is not None and reserved_stash_value is not None
        else None
    )
    return {
        "throughput_mops": float(throughput.group(1)) if throughput else None,
        "failed_ops": int(failed.group(1)) if failed else None,
        "stash_used": None,
        "redirected_buckets": None,
        "actual_lf_pct": float(lf_matches[-1]) if lf_matches else None,
        "tier2_lf_pct": None,
        "tier1_occupied": None,
        "tier2_occupied": None,
        "recent_window_slots": None,
        "capacity_slots": int(table_size.group(1)) if table_size else None,
        "estimated_memory_bytes": active_bytes_value,
        "estimated_memory_mib": (
            active_bytes_value / (1024.0 * 1024.0)
            if active_bytes_value is not None else None
        ),
        "reserved_table_bytes": reserved_table_value,
        "reserved_table_mib": (
            reserved_table_value / (1024.0 * 1024.0)
            if reserved_table_value is not None else None
        ),
        "reserved_stash_bytes": reserved_stash_value,
        "reserved_stash_mib": (
            reserved_stash_value / (1024.0 * 1024.0)
            if reserved_stash_value is not None else None
        ),
        "reserved_total_bytes": reserved_total,
        "reserved_total_mib": (
            reserved_total / (1024.0 * 1024.0)
            if reserved_total is not None else None
        ),
        "vectorized_scan": None,
        "early_update_exit": None,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Run a TieredHive vs Hive YCSB load-factor sweep."
    )
    parser.add_argument("--tiered-dir", default=".", help="TieredHive project directory")
    parser.add_argument("--hive-dir", default="/datalab/hivetable_original",
                        help="Original Hive project directory")
    parser.add_argument("--tiered-bin", default="./bin/tiered_hive_ycsb_predictive",
                        help="TieredHive YCSB binary to run")
    parser.add_argument("--tiered-label", default="TieredHive",
                        help="System label for the TieredHive binary")
    parser.add_argument("--metrics-prefix", default=None,
                        help="Prefix for per-iteration TieredHive metrics CSV files")
    parser.add_argument("--table-size-tiered", default="20")
    parser.add_argument("--table-size-hive", default="23")
    parser.add_argument("--tier2-ratio", default="0.05")
    parser.add_argument("--ops", default="1048576")
    parser.add_argument("--iterations", default="4")
    parser.add_argument("--threads", default="256")
    parser.add_argument("--seed", default="123",
                        help="Deterministic YCSB Zipf/shuffle seed passed to both systems")
    parser.add_argument("--zipf-theta", default="1.5",
                        help="YCSB-style key skew theta passed to both systems; 0 means uniform")
    parser.add_argument("--loads", nargs="+", default=["0.70", "0.80", "0.90", "0.95"])
    parser.add_argument("--workloads", nargs="+", default=["A", "B", "C", "D"])
    parser.add_argument("--out", default="results/ycsb_lf_sweep_summary.csv")
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--recent-route-min-lf", default=None,
                        help="TieredHive YCSB-D routes latest keys to T2 at/above this LF")
    parser.add_argument("--route-recent-to-t2", choices=["0", "1"], default=None,
                        help="Force TieredHive YCSB-D latest-key T2 routing off/on")
    parser.add_argument("--recent-window", choices=["0", "1"], default=None,
                        help="Force TieredHive YCSB-D direct recent-window tier off/on")
    parser.add_argument("--skip-hive", action="store_true")
    parser.add_argument("--skip-bigger-hive", action="store_true",
                        help="Skip the larger power-of-two Hive capacity bracket")
    parser.add_argument("--skip-tiered", action="store_true")
    args = parser.parse_args()

    tiered_dir = Path(args.tiered_dir).resolve()
    hive_dir = Path(args.hive_dir).resolve()
    out_path = tiered_dir / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tiered_label = args.tiered_label
    metrics_prefix = sanitize_label(args.metrics_prefix or tiered_label)
    tiered_t1_buckets = 1 << int(args.table_size_tiered)
    tiered_t2_buckets = max(1024, int(tiered_t1_buckets * float(args.tier2_ratio)))
    tiered_t1_slots = tiered_t1_buckets * 8
    bigger_hive_slots = (tiered_t1_buckets + tiered_t2_buckets) * 8
    bigger_hive_exp = max(1, math.ceil(math.log2(max(1, bigger_hive_slots))))
    bigger_hive_capacity_slots = 1 << bigger_hive_exp

    rows = []
    for lf in args.loads:
        for workload in args.workloads:
            if not args.skip_tiered:
                metrics_csv = (
                    f"results/{metrics_prefix}_ycsb_{workload}_"
                    f"lf{lf.replace('.', '')}_sweep.csv"
                )
                cmd = [
                    args.tiered_bin,
                    "--table_size", args.table_size_tiered,
                    "--tier2_ratio", args.tier2_ratio,
                    "--load_factor", lf,
                    "--num_operations_ycsb", args.ops,
                    "--ycsb_workload_type", workload,
                    "--num_iterations", args.iterations,
                    "--threads-per-block", args.threads,
                    "--metrics_csv", metrics_csv,
                    "--seed", args.seed,
                    "--zipf_theta", args.zipf_theta,
                ]
                if args.recent_route_min_lf is not None:
                    cmd.extend(["--recent_route_min_lf", args.recent_route_min_lf])
                if args.route_recent_to_t2 is not None:
                    cmd.extend(["--route_recent_to_t2", args.route_recent_to_t2])
                if args.recent_window is not None:
                    cmd.extend(["--recent_window", args.recent_window])
                code, output = run(cmd, tiered_dir, timeout=args.timeout)
                parsed = parse_tiered(output)
                parsed["capacity_slots"] = (
                    (tiered_t1_buckets + tiered_t2_buckets) * 8
                )
                parsed["reserved_table_bytes"] = parsed.get("estimated_memory_bytes")
                parsed["reserved_table_mib"] = parsed.get("estimated_memory_mib")
                parsed["reserved_stash_bytes"] = None
                parsed["reserved_stash_mib"] = None
                parsed["reserved_total_bytes"] = parsed.get("estimated_memory_bytes")
                parsed["reserved_total_mib"] = parsed.get("estimated_memory_mib")
                rows.append({
                    "system": tiered_label,
                    "workload": workload,
                    "target_lf": lf,
                    "zipf_theta": args.zipf_theta,
                    "exit_code": code,
                    **parsed,
                })

            if not args.skip_hive:
                hive_configs = [
                    ("Hive", args.table_size_hive, lf),
                ]
                if not args.skip_bigger_hive:
                    target_records = tiered_t1_slots * float(lf)
                    bigger_lf = target_records / float(bigger_hive_capacity_slots)
                    hive_configs.append((
                        "BiggerHive",
                        str(bigger_hive_exp),
                        f"{bigger_lf:.10f}",
                    ))

                for system_label, table_size_arg, load_factor_arg in hive_configs:
                    cmd = [
                        "./bin/hive_hash_table_ycsb",
                        "--table_size", table_size_arg,
                        "--load_factor", load_factor_arg,
                        "--num_operations_ycsb", args.ops,
                        "--ycsb_workload_type", workload,
                        "--num_iterations", args.iterations,
                        "--data_layout", "HybridSoA-AoS",
                        "--threads-per-block", args.threads,
                        "--seed", args.seed,
                        "--zipf_theta", args.zipf_theta,
                    ]
                    code, output = run(cmd, hive_dir, timeout=args.timeout)
                    parsed = parse_hive(output)
                    rows.append({
                        "system": system_label,
                        "workload": workload,
                        "target_lf": lf,
                        "zipf_theta": args.zipf_theta,
                        "exit_code": code,
                        **parsed,
                    })

            with out_path.open("w", newline="") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "system",
                        "workload",
                        "target_lf",
                        "zipf_theta",
                        "throughput_mops",
                        "failed_ops",
                        "stash_used",
                        "redirected_buckets",
                        "actual_lf_pct",
                        "tier2_lf_pct",
                        "tier1_occupied",
                        "tier2_occupied",
                        "recent_window_slots",
                        "capacity_slots",
                        "estimated_memory_bytes",
                        "estimated_memory_mib",
                        "reserved_table_bytes",
                        "reserved_table_mib",
                        "reserved_stash_bytes",
                        "reserved_stash_mib",
                        "reserved_total_bytes",
                        "reserved_total_mib",
                        "vectorized_scan",
                        "early_update_exit",
                        "filter_checks",
                        "filter_passed",
                        "filter_rejected",
                        "filter_true_pos",
                        "filter_false_pos",
                        "filter_fp_rate_pct",
                        "insert_promoted_t2",
                        "insert_updated_t2",
                        "insert_stashed",
                        "insert_failed",
                        "insert_t2_claim_direct",
                        "insert_t2_linear_probe_steps",
                        "insert_avg_t2_probe_steps",
                        "exit_code",
                    ],
                )
                writer.writeheader()
                writer.writerows(rows)

    print(f"\nWrote {out_path}", flush=True)

    by_key = {}
    for row in rows:
        by_key[(row["target_lf"], row["workload"], row["system"])] = row

    print("\nSummary", flush=True)
    if args.skip_hive:
        print(
            "target_lf,workload,system,tiered_mops,failed_ops,stash_used,"
            "actual_lf_pct,tier2_lf_pct,estimated_memory_mib",
            flush=True,
        )
    else:
        print("target_lf,workload,tiered_mops,hive_mops,bigger_hive_mops,"
              "tiered_memory_mib,hive_active_mib,bigger_hive_active_mib,"
              "hive_reserved_mib,bigger_hive_reserved_mib,"
              "speedup_vs_hive,speedup_vs_bigger", flush=True)
    for lf in args.loads:
        for workload in args.workloads:
            tiered = by_key.get((lf, workload, tiered_label))
            hive = by_key.get((lf, workload, "Hive"))
            bigger = by_key.get((lf, workload, "BiggerHive"))
            if args.skip_hive:
                if not tiered:
                    continue
                print(
                    f"{lf},{workload},{tiered_label},{tiered['throughput_mops']},"
                    f"{tiered['failed_ops']},{tiered['stash_used']},"
                    f"{tiered['actual_lf_pct']},{tiered['tier2_lf_pct']},"
                    f"{tiered['estimated_memory_mib']}",
                    flush=True,
                )
                continue
            if not tiered or not hive:
                continue
            tm = tiered["throughput_mops"]
            hm = hive["throughput_mops"]
            bm = bigger["throughput_mops"] if bigger else None
            speedup = (tm / hm) if tm and hm else None
            speedup_bigger = (tm / bm) if tm and bm else None
            speedup_s = f"{speedup:.3f}x" if speedup else "NA"
            speedup_bigger_s = f"{speedup_bigger:.3f}x" if speedup_bigger else "NA"
            print(
                f"{lf},{workload},{tm},{hm},{bm},"
                f"{tiered.get('estimated_memory_mib')},"
                f"{hive.get('estimated_memory_mib') if hive else None},"
                f"{bigger.get('estimated_memory_mib') if bigger else None},"
                f"{hive.get('reserved_total_mib') if hive else None},"
                f"{bigger.get('reserved_total_mib') if bigger else None},"
                f"{speedup_s},{speedup_bigger_s}",
                flush=True,
            )


if __name__ == "__main__":
    try:
        main()
    except subprocess.TimeoutExpired as exc:
        print(f"Timed out while running: {exc.cmd}", file=sys.stderr)
        sys.exit(124)
