#!/usr/bin/env python3
"""Sweep hash join benchmark across overlap ratios and load factors."""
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


def parse_join(output):
    patterns = {
        "build_ms": r"Build time:\s*([\d.]+)\s*ms",
        "build_mops": r"Build throughput:\s*([\d.]+)\s*Mops/s",
        "build_successes": r"Build successful inserts:\s*(\d+)",
        "probe_ms": r"Probe time:\s*([\d.]+)\s*ms",
        "probe_mops": r"Probe throughput:\s*([\d.]+)\s*Mops/s",
        "join_matches": r"Join matches:\s*(\d+)",
        "e2e_ms": r"End-to-end time:\s*([\d.]+)\s*ms",
        "e2e_mops": r"End-to-end throughput:\s*([\d.]+)\s*Mops/s",
        "filter_checks": r"Filter checks:\s*(\d+)",
        "filter_passed": r"Filter passed:\s*(\d+)",
        "filter_rejected": r"Filter rejected:\s*(\d+)",
        "filter_true_pos": r"Filter true positives:\s*(\d+)",
        "filter_false_pos": r"Filter false positives:\s*(\d+)",
    }
    parsed = {}
    for key, pattern in patterns.items():
        match = re.search(pattern, output)
        if match:
            parsed[key] = float(match.group(1)) if "." in match.group(1) else int(match.group(1))
        else:
            parsed[key] = None
    if parsed.get("filter_passed"):
        false_pos = parsed.get("filter_false_pos") or 0
        parsed["fp_rate_pct"] = (false_pos / parsed["filter_passed"]) * 100.0
    else:
        parsed["fp_rate_pct"] = None
    return parsed


def resolve_bin(cwd, binary):
    path = Path(binary)
    if path.is_absolute():
        return path
    return cwd / path


def add_filter_savings(parsed, probe_size):
    checks = parsed.get("filter_checks") or 0
    rejected = parsed.get("filter_rejected") or 0
    passed = parsed.get("filter_passed") or 0
    if checks > 0:
        parsed["filter_reject_rate_pct"] = (rejected / checks) * 100.0
        parsed["filter_pass_rate_pct"] = (passed / checks) * 100.0
    else:
        parsed["filter_reject_rate_pct"] = None
        parsed["filter_pass_rate_pct"] = None
    if probe_size > 0 and parsed.get("filter_rejected") is not None:
        parsed["filter_checks_per_probe"] = checks / probe_size
        parsed["filter_rejected_per_probe"] = rejected / probe_size
        # Historical name retained for existing CSV readers. This is not a
        # bounded percentage of rows; join probes may check multiple T1 metadata
        # candidates per probe row, so values can exceed 100.
        parsed["filter_savings_pct"] = (
            parsed["filter_rejected"] / probe_size
        ) * 100.0
    else:
        parsed["filter_checks_per_probe"] = None
        parsed["filter_rejected_per_probe"] = None
        parsed["filter_savings_pct"] = None


def build_size_for_tiered(table_size_power, lf):
    return int((1 << int(table_size_power)) * 8 * float(lf))


def main():
    parser = argparse.ArgumentParser(
        description="Run TieredHive and Hive hash join sweeps."
    )
    parser.add_argument("--tiered-dir", default=".")
    parser.add_argument("--bin", default="./bin/tiered_hive_join")
    parser.add_argument("--hive-dir", default="..")
    parser.add_argument("--hive-bin", default="./bin/hive_hash_table_join")
    parser.add_argument("--hive-table-size", default="23")
    parser.add_argument("--skip-hive", action="store_true")
    parser.add_argument("--require-hive", action="store_true")
    parser.add_argument("--table-size", default="20")
    parser.add_argument("--tier2-ratio", default="0.05")
    parser.add_argument("--build-lfs", nargs="+", default=["0.70", "0.85", "0.95"])
    parser.add_argument("--overlaps", nargs="+", default=["0.10", "0.50", "0.90"])
    parser.add_argument("--probe-size", default="1048576")
    parser.add_argument("--iterations", default="3")
    parser.add_argument("--threads", default="256")
    parser.add_argument("--zipf", default=None,
                        help="Optional Zipf theta to pass to the join benchmark")
    parser.add_argument("--out", default="results/join_sweep_summary.csv")
    parser.add_argument("--timeout", type=int, default=240)
    args = parser.parse_args()

    tiered_dir = Path(args.tiered_dir).resolve()
    hive_dir = Path(args.hive_dir).resolve()
    out_path = tiered_dir / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    hive_binary = resolve_bin(hive_dir, args.hive_bin)
    run_hive = not args.skip_hive and hive_binary.exists()
    if not args.skip_hive and not run_hive:
        msg = (
            f"Hive join binary not found at {hive_binary}. "
            "Build it with `make join` in the Hive root, or pass --skip-hive."
        )
        if args.require_hive:
            print(msg, file=sys.stderr)
            sys.exit(2)
        print(f"Warning: {msg}", flush=True)

    for lf in args.build_lfs:
        for overlap in args.overlaps:
            build_size = build_size_for_tiered(args.table_size, lf)
            metrics_csv = (
                f"results/join_lf{lf.replace('.', '')}_"
                f"overlap{overlap.replace('.', '')}.csv"
            )
            cmd = [
                args.bin,
                "--table_size", args.table_size,
                "--tier2_ratio", args.tier2_ratio,
                "--build_load_factor", lf,
                "--overlap_ratio", overlap,
                "--probe_size", args.probe_size,
                "--num_iterations", args.iterations,
                "--threads-per-block", args.threads,
                "--metrics_csv", metrics_csv,
            ]
            if args.zipf is not None:
                cmd.extend(["--zipf", args.zipf])
            code, output = run(cmd, tiered_dir, timeout=args.timeout)
            probe_size = int(args.probe_size)
            tiered = parse_join(output)
            add_filter_savings(tiered, probe_size)

            hive = None
            hive_code = None
            if run_hive:
                hive_metrics_csv = (
                    f"results/hive_join_lf{lf.replace('.', '')}_"
                    f"overlap{overlap.replace('.', '')}.csv"
                )
                hive_cmd = [
                    args.hive_bin,
                    "--table_size", args.hive_table_size,
                    "--build_size", str(build_size),
                    "--overlap_ratio", overlap,
                    "--probe_size", args.probe_size,
                    "--num_iterations", args.iterations,
                    "--threads-per-block", args.threads,
                    "--metrics_csv", hive_metrics_csv,
                ]
                if args.zipf is not None:
                    hive_cmd.extend(["--zipf", args.zipf])
                hive_code, hive_output = run(hive_cmd, hive_dir, timeout=args.timeout)
                hive = parse_join(hive_output)
                add_filter_savings(hive, probe_size)

            speedup_vs_hive_probe = None
            if hive and hive.get("probe_mops") and tiered.get("probe_mops"):
                speedup_vs_hive_probe = tiered["probe_mops"] / hive["probe_mops"]

            rows.append({
                "system": "TieredHive",
                "build_lf": lf,
                "build_size": build_size,
                "overlap_ratio": overlap,
                "zipf_theta": args.zipf,
                "exit_code": code,
                "speedup_vs_hive_probe": speedup_vs_hive_probe,
                **tiered,
            })
            if hive:
                rows.append({
                    "system": "Hive",
                    "build_lf": lf,
                    "build_size": build_size,
                    "overlap_ratio": overlap,
                    "zipf_theta": args.zipf,
                    "exit_code": hive_code,
                    "speedup_vs_hive_probe": None,
                    **hive,
                })

    fieldnames = [
        "system",
        "build_lf",
        "build_size",
        "overlap_ratio",
        "zipf_theta",
        "build_ms",
        "build_mops",
        "build_successes",
        "probe_ms",
        "probe_mops",
        "join_matches",
        "e2e_ms",
        "e2e_mops",
        "filter_checks",
        "filter_passed",
        "filter_rejected",
        "filter_true_pos",
        "filter_false_pos",
        "fp_rate_pct",
        "filter_reject_rate_pct",
        "filter_pass_rate_pct",
        "filter_checks_per_probe",
        "filter_rejected_per_probe",
        "filter_savings_pct",
        "speedup_vs_hive_probe",
        "exit_code",
    ]
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nWrote {out_path}", flush=True)
    if run_hive:
        print("\nJoin probe speedups vs Hive", flush=True)
        for row in rows:
            if row.get("system") == "TieredHive" and row.get("speedup_vs_hive_probe") is not None:
                print(
                    "  lf={build_lf} overlap={overlap_ratio}: "
                    "{speedup_vs_hive_probe:.3f}x "
                    "(filter_reject_rate={filter_reject_rate_pct:.2f}%, "
                    "rejected_attempts_per_probe={filter_rejected_per_probe:.2f})"
                    .format(**row),
                    flush=True,
                )


if __name__ == "__main__":
    try:
        main()
    except subprocess.TimeoutExpired as exc:
        print(f"Timed out while running: {exc.cmd}", file=sys.stderr)
        sys.exit(124)
