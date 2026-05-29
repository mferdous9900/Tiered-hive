#!/usr/bin/env python3
import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path


def to_float(value):
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def to_int(value):
    number = to_float(value)
    return int(number) if number is not None else None


def mean(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def minimum(values):
    values = [value for value in values if value is not None]
    return min(values) if values else None


def maximum(values):
    values = [value for value in values if value is not None]
    return max(values) if values else None


def product(values):
    result = 1.0
    for value in values:
        result *= value
    return result


def geometric_mean(values):
    values = [value for value in values if value is not None and value > 0.0]
    if not values:
        return None
    return product(values) ** (1.0 / len(values))


def fmt(value, digits=3, suffix=""):
    if value is None:
        return "NA"
    if isinstance(value, int):
        return f"{value}{suffix}"
    return f"{value:.{digits}f}{suffix}"


def fmt_int(value):
    if value is None:
        return "NA"
    return f"{int(value):,}"


def fmt_mib(value):
    return fmt(value, 1, " MiB")


def fmt_ratio(value):
    return fmt(value, 3, "x")


def read_csv(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def read_existing(paths):
    rows = []
    for path in paths:
        path = Path(path)
        if path.exists():
            part = read_csv(path)
            for row in part:
                row["_source"] = str(path)
            rows.extend(part)
    return rows


def write_csv(path, rows, fieldnames=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def latex_table(rows, columns):
    if not rows:
        return ""
    headers = [label for label, _ in columns]
    lines = [
        "\\begin{tabular}{" + "l" * len(headers) + "}",
        "\\toprule",
        " & ".join(headers) + r" \\",
        "\\midrule",
    ]
    for row in rows:
        lines.append(" & ".join(str(row.get(key, "")) for _, key in columns) + r" \\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines) + "\n"


def prompt_style_tables(csv_paths, out_path):
    sections = ["# TieredHive Paper Tables\n"]
    for path in csv_paths:
        path = Path(path)
        rows = read_csv(path)
        if not rows:
            continue
        name = path.name.lower()
        sections.append(f"## {path.name}\n")

        if "phase1" in name or "gate" in name:
            display = []
            speedups = []
            for row in rows:
                if row.get("system") in ("Hive", "BiggerHive"):
                    continue
                speedup_hive = to_float(row.get("speedup_vs_hive"))
                speedup_bigger = to_float(
                    row.get("speedup_vs_bigger_hive") or row.get("speedup_vs_bigger")
                )
                speedups.append(speedup_bigger)
                display.append({
                    "workload": row.get("workload"),
                    "load_factor": row.get("target_lf") or row.get("load_factor"),
                    "tiered_mops": fmt(to_float(row.get("candidate_mops") or row.get("tiered_mops"))),
                    "hive_mops": fmt(to_float(row.get("hive_mops"))),
                    "bigger_hive_mops": fmt(to_float(row.get("bigger_hive_mops"))),
                    "speedup_vs_hive": fmt_ratio(speedup_hive),
                    "speedup_vs_bigger": fmt_ratio(speedup_bigger),
                })
            display.append({
                "workload": "geomean", "load_factor": "", "tiered_mops": "",
                "hive_mops": "", "bigger_hive_mops": "", "speedup_vs_hive": "",
                "speedup_vs_bigger": fmt_ratio(geometric_mean(speedups)),
            })
            cols = [
                ("workload", "workload"), ("load_factor", "load_factor"),
                ("TieredHive Mops/s", "tiered_mops"), ("Hive Mops/s", "hive_mops"),
                ("BiggerHive Mops/s", "bigger_hive_mops"),
                ("speedup_vs_hive", "speedup_vs_hive"),
                ("speedup_vs_bigger", "speedup_vs_bigger"),
            ]
        elif "filter" in name:
            display = [{
                "workload": row.get("workload"),
                "load_factor": row.get("target_lf") or row.get("load_factor"),
                "filter_checks": row.get("filter_checks", ""),
                "filter_rejected": row.get("filter_rejected", ""),
                "filter_passed": row.get("filter_passed", ""),
                "filter_true_pos": row.get("filter_true_pos", ""),
                "filter_false_pos": row.get("filter_false_pos", ""),
                "FP_rate": row.get("filter_fp_rate") or row.get("FP_rate") or "",
            } for row in rows]
            cols = [
                ("workload", "workload"), ("load_factor", "load_factor"),
                ("filter_checks", "filter_checks"), ("filter_rejected", "filter_rejected"),
                ("filter_passed", "filter_passed"), ("filter_true_pos", "filter_true_pos"),
                ("filter_false_pos", "filter_false_pos"), ("FP_rate", "FP_rate"),
            ]
        elif "join" in name:
            display = [{
                "build_lf": row.get("build_lf") or row.get("target_lf"),
                "overlap": row.get("overlap") or row.get("overlap_ratio"),
                "tiered_probe_mops": row.get("tiered_probe_mops") or row.get("tiered_mops") or row.get("probe_mops"),
                "hive_probe_mops": row.get("hive_probe_mops") or row.get("hive_mops"),
                "speedup": row.get("speedup") or row.get("speedup_vs_hive"),
                "filter_savings_pct": row.get("filter_savings_pct", ""),
            } for row in rows]
            cols = [
                ("build_lf", "build_lf"), ("overlap", "overlap"),
                ("TieredHive probe Mops/s", "tiered_probe_mops"),
                ("Hive probe Mops/s", "hive_probe_mops"), ("speedup", "speedup"),
                ("filter_savings_pct", "filter_savings_pct"),
            ]
        elif "variance" in name:
            display = [{
                "workload": row.get("workload"),
                "load_factor": row.get("target_lf") or row.get("load_factor"),
                "median": row.get("median_mops", ""),
                "mean": row.get("mean_mops", ""),
                "stddev": row.get("stddev_mops", ""),
                "cv_pct": row.get("cv_pct") or row.get("cv_mops") or "",
            } for row in rows]
            cols = [
                ("workload", "workload"), ("load_factor", "load_factor"),
                ("median", "median"), ("mean", "mean"),
                ("stddev", "stddev"), ("cv_pct", "cv_pct"),
            ]
        else:
            display = rows[:20]
            cols = [(key, key) for key in (rows[0].keys() if rows else [])]

        sections.append(markdown_table(display, cols))
        sections.append("```latex\n" + latex_table(display, cols) + "```\n")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(sections))
    print(f"Wrote {out_path}")


def markdown_table(rows, columns):
    if not rows:
        return "_No matching input CSVs found._\n"
    headers = [label for label, _ in columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        values = []
        for _, key in columns:
            value = row.get(key)
            values.append("" if value is None else str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def numeric_row(row, *keys):
    out = {}
    for key in keys:
        out[key] = to_float(row.get(key))
    return out


def grouped_average(rows, key_fields, numeric_fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(field) for field in key_fields)].append(row)

    averaged = []
    for key, group in sorted(groups.items()):
        out = {field: value for field, value in zip(key_fields, key)}
        out["runs"] = len(group)
        for field in numeric_fields:
            out[field] = mean(to_float(row.get(field)) for row in group)
        averaged.append(out)
    return averaged


def pick_system(rows, preferred):
    systems = sorted({row.get("system") for row in rows if row.get("system")})
    for name in preferred:
        if name in systems:
            return name
    for name in systems:
        if name and name.lower() != "hive":
            return name
    return None


def ycsb_vs_hive(paths):
    rows = read_existing(paths)
    if not rows:
        return [], {}

    numeric_fields = [
        "throughput_mops",
        "failed_ops",
        "stash_used",
        "estimated_memory_mib",
        "actual_lf_pct",
        "tier2_lf_pct",
    ]
    avg_rows = grouped_average(
        rows,
        ["system", "target_lf", "workload"],
        numeric_fields,
    )
    tiered_system = pick_system(avg_rows, ["TieredHive", "TieredHive_predictive"])
    hive_system = "Hive"
    by_key = {
        (row["system"], row["target_lf"], row["workload"]): row
        for row in avg_rows
    }

    out = []
    for key in sorted({(row["target_lf"], row["workload"]) for row in avg_rows},
                      key=lambda item: (float(item[0]), item[1])):
        tiered = by_key.get((tiered_system, key[0], key[1]))
        hive = by_key.get((hive_system, key[0], key[1]))
        if not tiered or not hive:
            continue
        tm = tiered.get("throughput_mops")
        hm = hive.get("throughput_mops")
        speedup = (tm / hm) if tm and hm else None
        out.append({
            "target_lf": key[0],
            "workload": key[1],
            "tiered_mops": tm,
            "hive_mops": hm,
            "speedup": speedup,
            "tiered_failed_ops": tiered.get("failed_ops"),
            "hive_failed_ops": hive.get("failed_ops"),
            "tiered_stash_used": tiered.get("stash_used"),
            "tiered_memory_mib": tiered.get("estimated_memory_mib"),
        })

    ratios = [row["speedup"] for row in out if row["speedup"] is not None]
    summary = {
        "cells": len(out),
        "wins": sum(1 for ratio in ratios if ratio > 1.0),
        "min_speedup": minimum(ratios),
        "mean_speedup": mean(ratios),
        "geomean_speedup": geometric_mean(ratios),
        "max_speedup": maximum(ratios),
        "tiered_system": tiered_system,
    }
    return out, summary


def compare_ycsb_systems(baseline_paths, candidate_paths, baseline_name, candidate_name):
    baseline_rows = read_existing(baseline_paths)
    candidate_rows = read_existing(candidate_paths)
    if not baseline_rows or not candidate_rows:
        return [], {}

    numeric_fields = [
        "throughput_mops",
        "failed_ops",
        "stash_used",
        "estimated_memory_mib",
        "actual_lf_pct",
        "tier2_lf_pct",
    ]
    baseline = grouped_average(
        baseline_rows, ["system", "target_lf", "workload"], numeric_fields
    )
    candidate = grouped_average(
        candidate_rows, ["system", "target_lf", "workload"], numeric_fields
    )
    baseline_system = pick_system(baseline, [baseline_name])
    candidate_system = pick_system(candidate, [candidate_name])
    by_key = {
        ("baseline", row["target_lf"], row["workload"]): row
        for row in baseline if row["system"] == baseline_system
    }
    by_key.update({
        ("candidate", row["target_lf"], row["workload"]): row
        for row in candidate if row["system"] == candidate_system
    })

    keys = sorted(
        {(row["target_lf"], row["workload"]) for row in baseline} &
        {(row["target_lf"], row["workload"]) for row in candidate},
        key=lambda item: (float(item[0]), item[1]),
    )
    out = []
    for lf, workload in keys:
        base = by_key.get(("baseline", lf, workload))
        cand = by_key.get(("candidate", lf, workload))
        if not base or not cand:
            continue
        bm = base.get("throughput_mops")
        cm = cand.get("throughput_mops")
        ratio = (bm / cm) if bm and cm else None
        out.append({
            "target_lf": lf,
            "workload": workload,
            "baseline_system": baseline_system,
            "candidate_system": candidate_system,
            "baseline_mops": bm,
            "candidate_mops": cm,
            "baseline_over_candidate": ratio,
            "baseline_failed_ops": base.get("failed_ops"),
            "candidate_failed_ops": cand.get("failed_ops"),
            "baseline_memory_mib": base.get("estimated_memory_mib"),
            "candidate_memory_mib": cand.get("estimated_memory_mib"),
        })

    ratios = [row["baseline_over_candidate"] for row in out
              if row["baseline_over_candidate"] is not None]
    summary = {
        "cells": len(out),
        "wins": sum(1 for ratio in ratios if ratio > 1.0),
        "min_ratio": minimum(ratios),
        "mean_ratio": mean(ratios),
        "geomean_ratio": geometric_mean(ratios),
        "max_ratio": maximum(ratios),
        "baseline_system": baseline_system,
        "candidate_system": candidate_system,
    }
    return out, summary


def ratio_frontier(paths):
    rows = read_existing(paths)
    if not rows:
        return [], [], {}

    throughput_key = "throughput_avg_mops" if "throughput_avg_mops" in rows[0] else "throughput_mops"
    memory_key = "estimated_memory_avg_mib" if "estimated_memory_avg_mib" in rows[0] else "estimated_memory_mib"
    numeric_fields = [
        throughput_key,
        "failed_ops_max",
        "stash_used_max",
        "tier2_lf_avg_pct",
        memory_key,
    ]
    avg_rows = grouped_average(
        rows,
        ["tier2_ratio", "target_lf", "workload"],
        numeric_fields,
    )

    best_rows = []
    wins_by_ratio = defaultdict(int)
    for lf, workload in sorted(
        {(row["target_lf"], row["workload"]) for row in avg_rows},
        key=lambda item: (float(item[0]), item[1]),
    ):
        candidates = [
            row for row in avg_rows
            if row["target_lf"] == lf and row["workload"] == workload and
            row.get(throughput_key) is not None
        ]
        if not candidates:
            continue
        best = max(candidates, key=lambda row: row[throughput_key])
        wins_by_ratio[best["tier2_ratio"]] += 1
        best_rows.append({
            "target_lf": lf,
            "workload": workload,
            "best_ratio": best["tier2_ratio"],
            "best_mops": best.get(throughput_key),
            "best_memory_mib": best.get(memory_key),
            "best_stash_used": best.get("stash_used_max"),
            "best_tier2_lf_pct": best.get("tier2_lf_avg_pct"),
        })

    by_ratio = []
    for ratio in sorted({row["tier2_ratio"] for row in avg_rows}, key=float):
        group = [row for row in avg_rows if row["tier2_ratio"] == ratio]
        by_ratio.append({
            "tier2_ratio": ratio,
            "cells": len(group),
            "wins": wins_by_ratio[ratio],
            "mean_mops": mean(row.get(throughput_key) for row in group),
            "mean_memory_mib": mean(row.get(memory_key) for row in group),
            "max_stash_used": maximum(row.get("stash_used_max") for row in group),
            "mean_tier2_lf_pct": mean(row.get("tier2_lf_avg_pct") for row in group),
        })

    summary = {
        "cells": len(best_rows),
        "best_ratio_by_wins": max(by_ratio, key=lambda row: row["wins"])["tier2_ratio"]
        if by_ratio else None,
        "lowest_memory_ratio": min(by_ratio, key=lambda row: row["mean_memory_mib"])["tier2_ratio"]
        if by_ratio else None,
    }
    return best_rows, by_ratio, summary


def growth_rows(paths):
    rows = read_existing(paths)
    if not rows:
        return []
    out = []
    for row in rows:
        out.append({
            "source": Path(row["_source"]).name,
            "system": row.get("system"),
            "tier2_ratio": row.get("tier2_ratio"),
            "prefill_lf": row.get("prefill_lf"),
            "avg_mops": to_float(row.get("avg_batch_mops_mean")),
            "failed_ops_max": to_float(row.get("total_failed_ops_max")),
            "stash_used_max": to_float(row.get("max_stash_used_max")),
            "resize_events_mean": to_float(row.get("resize_events_mean")),
            "last_t2_lf_pct": to_float(row.get("last_tier2_lf_pct_mean") or row.get("last_t2_lf_pct")),
            "last_memory_mib": to_float(row.get("last_memory_mib_mean") or row.get("last_memory_mib")),
        })
    return out


def compare_growth(rows, left_system, right_system):
    by_key = {
        (row["source"], row["system"], row["tier2_ratio"], row["prefill_lf"]): row
        for row in rows
    }
    keys = sorted(
        {(row["source"], row["tier2_ratio"], row["prefill_lf"]) for row in rows},
        key=lambda item: (item[0], float(item[1]), float(item[2])),
    )
    out = []
    for source, ratio, prefill in keys:
        left = by_key.get((source, left_system, ratio, prefill))
        right = by_key.get((source, right_system, ratio, prefill))
        if not left or not right:
            continue
        lm = left.get("avg_mops")
        rm = right.get("avg_mops")
        speedup = (lm / rm) if lm and rm else None
        memory_delta = (
            left["last_memory_mib"] - right["last_memory_mib"]
            if left.get("last_memory_mib") is not None and
            right.get("last_memory_mib") is not None else None
        )
        t2_delta = (
            left["last_t2_lf_pct"] - right["last_t2_lf_pct"]
            if left.get("last_t2_lf_pct") is not None and
            right.get("last_t2_lf_pct") is not None else None
        )
        out.append({
            "source": source,
            "tier2_ratio": ratio,
            "prefill_lf": prefill,
            "left_system": left_system,
            "right_system": right_system,
            "left_mops": lm,
            "right_mops": rm,
            "left_over_right": speedup,
            "left_failed_max": left.get("failed_ops_max"),
            "right_failed_max": right.get("failed_ops_max"),
            "left_stash_max": left.get("stash_used_max"),
            "right_stash_max": right.get("stash_used_max"),
            "memory_delta_mib": memory_delta,
            "tier2_lf_delta_pct": t2_delta,
        })
    return out


def adaptive_target_from_name(path):
    name = Path(path).name
    match = re.search(r"_t(\d+)p(\d+)_avg", name)
    if match:
        return f"{int(match.group(1))}.{match.group(2)}"
    if "adaptive_avg" in name:
        return "0.68"
    return Path(path).stem


def adaptive_tuning(paths):
    summary_rows = []
    compare_rows = []
    for path in paths:
        rows = growth_rows([path])
        comparisons = compare_growth(rows, "adaptive", "predictive")
        for row in comparisons:
            row["adaptive_target_load"] = adaptive_target_from_name(path)
        compare_rows.extend(comparisons)

        ratios = [row["left_over_right"] for row in comparisons
                  if row["left_over_right"] is not None]
        memory_deltas = [row["memory_delta_mib"] for row in comparisons
                         if row["memory_delta_mib"] is not None]
        summary_rows.append({
            "adaptive_target_load": adaptive_target_from_name(path),
            "cells": len(comparisons),
            "throughput_wins": sum(1 for value in ratios if value > 1.0),
            "mean_adaptive_over_predictive": mean(ratios),
            "min_adaptive_over_predictive": minimum(ratios),
            "max_adaptive_over_predictive": maximum(ratios),
            "mean_memory_delta_mib": mean(memory_deltas),
            "memory_wins": sum(1 for value in memory_deltas if value < 0.0),
            "max_adaptive_stash": maximum(row["left_stash_max"] for row in comparisons),
            "max_predictive_stash": maximum(row["right_stash_max"] for row in comparisons),
        })
    return compare_rows, summary_rows


def display_ycsb_rows(rows):
    return [{
        "LF": row["target_lf"],
        "Workload": row["workload"],
        "TieredHive": fmt(row["tiered_mops"], 1),
        "Hive": fmt(row["hive_mops"], 1),
        "Speedup": fmt_ratio(row["speedup"]),
        "Tiered Stash": fmt_int(row["tiered_stash_used"]),
    } for row in rows]


def display_ycsb_compare(rows):
    return [{
        "LF": row["target_lf"],
        "Workload": row["workload"],
        "Baseline": fmt(row["baseline_mops"], 1),
        "Candidate": fmt(row["candidate_mops"], 1),
        "Ratio": fmt_ratio(row["baseline_over_candidate"]),
        "Candidate Failed": fmt_int(row["candidate_failed_ops"]),
    } for row in rows]


def display_ratio_summary(rows):
    return [{
        "T2 Ratio": row["tier2_ratio"],
        "Wins": f"{row['wins']}/{row['cells']}",
        "Mean Mops": fmt(row["mean_mops"], 1),
        "Mean Memory": fmt_mib(row["mean_memory_mib"]),
        "Max Stash": fmt_int(row["max_stash_used"]),
        "Mean T2 LF": fmt(row["mean_tier2_lf_pct"], 1, "%"),
    } for row in rows]


def display_growth_compare(rows):
    return [{
        "Source": row["source"].replace("growth_pressure_", "").replace("_avg.csv", ""),
        "Ratio": row["tier2_ratio"],
        "Prefill": row["prefill_lf"],
        "Comparison": f"{row['left_system']} / {row['right_system']}",
        "Speedup": fmt_ratio(row["left_over_right"]),
        "Mem Delta": fmt_mib(row["memory_delta_mib"]),
        "Right Stash": fmt_int(row["right_stash_max"]),
        "Left Stash": fmt_int(row["left_stash_max"]),
    } for row in rows]


def display_adaptive_summary(rows):
    return [{
        "Target": row["adaptive_target_load"],
        "Wins": f"{row['throughput_wins']}/{row['cells']}",
        "Mean Speedup": fmt_ratio(row["mean_adaptive_over_predictive"]),
        "Mean Mem Delta": fmt_mib(row["mean_memory_delta_mib"]),
        "Memory Wins": f"{row['memory_wins']}/{row['cells']}",
        "Max Stash": fmt_int(row["max_adaptive_stash"]),
    } for row in rows]


def try_make_figures(out_dir, ycsb_rows, growth_static, adaptive_summary):
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        return [f"Skipped figures: matplotlib unavailable ({exc})."]

    messages = []
    fig_dir = Path(out_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    if ycsb_rows:
        labels = [f"{row['target_lf']}-{row['workload']}" for row in ycsb_rows]
        values = [row["speedup"] for row in ycsb_rows]
        plt.figure(figsize=(10, 4))
        plt.bar(labels, values, color="#355f8d")
        plt.axhline(1.0, color="#555555", linewidth=1)
        plt.ylabel("TieredHive / Hive throughput")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        path = fig_dir / "ycsb_speedup_vs_hive.png"
        plt.savefig(path, dpi=180)
        plt.close()
        messages.append(f"Wrote {path}")

    if growth_static:
        labels = [f"r{row['tier2_ratio']} LF{row['prefill_lf']}" for row in growth_static]
        values = [row["left_over_right"] for row in growth_static]
        plt.figure(figsize=(8, 4))
        plt.bar(labels, values, color="#5b8c5a")
        plt.axhline(1.0, color="#555555", linewidth=1)
        plt.ylabel("Predictive / static insert throughput")
        plt.xticks(rotation=35, ha="right")
        plt.tight_layout()
        path = fig_dir / "growth_predictive_vs_static.png"
        plt.savefig(path, dpi=180)
        plt.close()
        messages.append(f"Wrote {path}")

    if adaptive_summary:
        xs = [to_float(row["adaptive_target_load"]) for row in adaptive_summary]
        ys = [row["mean_adaptive_over_predictive"] for row in adaptive_summary]
        mem = [row["mean_memory_delta_mib"] for row in adaptive_summary]
        valid = [(x, y, m) for x, y, m in zip(xs, ys, mem)
                 if x is not None and y is not None and m is not None]
        if valid:
            plt.figure(figsize=(7, 4))
            plt.scatter([item[0] for item in valid], [item[1] for item in valid],
                        c=[item[2] for item in valid], cmap="coolwarm", s=90)
            plt.axhline(1.0, color="#555555", linewidth=1)
            plt.colorbar(label="Mean memory delta vs predictive (MiB)")
            plt.xlabel("Adaptive target load")
            plt.ylabel("Adaptive / predictive throughput")
            plt.tight_layout()
            path = fig_dir / "adaptive_target_tradeoff.png"
            plt.savefig(path, dpi=180)
            plt.close()
            messages.append(f"Wrote {path}")

    return messages


def main():
    parser = argparse.ArgumentParser(
        description="Create paper-ready TieredHive tables from benchmark CSVs."
    )
    parser.add_argument("csvs", nargs="*", help="CSV files to summarize directly")
    parser.add_argument("--out", default=None, help="Output text file for direct CSV mode")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--out-dir", default="results/paper_tables")
    parser.add_argument("--ycsb-main", nargs="*", default=None)
    parser.add_argument("--fastpath-baseline", nargs="*", default=None)
    parser.add_argument("--fastpath-ablation", nargs="*", default=None)
    parser.add_argument("--resize-baseline", nargs="*", default=None)
    parser.add_argument("--resize-static", nargs="*", default=None)
    parser.add_argument("--ratio-avg", nargs="*", default=None)
    parser.add_argument("--growth-avg", nargs="*", default=None)
    parser.add_argument("--adaptive-avg", nargs="*", default=None)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    if args.csvs:
        prompt_style_tables(args.csvs, args.out or "results/paper_summary.txt")
        return

    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ycsb_main_paths = args.ycsb_main or [results_dir / "ycsb_lf_sweep_summary.csv"]
    fastpath_baseline = args.fastpath_baseline or [
        results_dir / "ycsb_predictive_current.csv",
        results_dir / "ycsb_lf_sweep_summary.csv",
    ]
    fastpath_ablation = args.fastpath_ablation or [
        results_dir / "ycsb_no_fastpath_ablation.csv",
    ]
    resize_baseline = args.resize_baseline or [results_dir / "ycsb_predictive_current.csv"]
    resize_static = args.resize_static or [results_dir / "ycsb_static_resize_ablation.csv"]
    ratio_paths = args.ratio_avg or [
        results_dir / "ycsb_tier2_ratio_repeat_avg.csv",
        results_dir / "ycsb_tier2_ratio_sweep_avg.csv",
    ]
    growth_paths = args.growth_avg or sorted(results_dir.glob("growth_pressure*_avg.csv"))
    adaptive_paths = args.adaptive_avg or sorted(results_dir.glob("growth_pressure_adaptive*_avg.csv"))

    ycsb_rows, ycsb_summary = ycsb_vs_hive(ycsb_main_paths)
    fastpath_rows, fastpath_summary = compare_ycsb_systems(
        fastpath_baseline,
        fastpath_ablation,
        "TieredHive_predictive",
        "TieredHive_no_fastpath",
    )
    resize_rows, resize_summary = compare_ycsb_systems(
        resize_baseline,
        resize_static,
        "TieredHive_predictive",
        "TieredHive_static",
    )
    ratio_best, ratio_summary_rows, ratio_summary = ratio_frontier(ratio_paths)
    growth = growth_rows(growth_paths)
    growth_predictive_static = compare_growth(growth, "predictive", "static")
    growth_predictive_lf = compare_growth(growth, "predictive", "lf_resize")
    growth_adaptive_predictive = compare_growth(growth, "adaptive", "predictive")
    growth_adaptive_lf = compare_growth(growth, "adaptive", "lf_resize")
    adaptive_compare, adaptive_summary = adaptive_tuning(adaptive_paths)

    write_csv(out_dir / "ycsb_vs_hive.csv", ycsb_rows)
    write_csv(out_dir / "fastpath_ablation.csv", fastpath_rows)
    write_csv(out_dir / "ycsb_predictive_resize_ablation.csv", resize_rows)
    write_csv(out_dir / "tier2_ratio_best_cells.csv", ratio_best)
    write_csv(out_dir / "tier2_ratio_summary.csv", ratio_summary_rows)
    write_csv(out_dir / "growth_predictive_vs_static.csv", growth_predictive_static)
    write_csv(out_dir / "growth_predictive_vs_lf_resize.csv", growth_predictive_lf)
    write_csv(out_dir / "growth_adaptive_vs_predictive.csv", growth_adaptive_predictive)
    write_csv(out_dir / "growth_adaptive_vs_lf_resize.csv", growth_adaptive_lf)
    write_csv(out_dir / "adaptive_target_tuning.csv", adaptive_summary)
    write_csv(out_dir / "adaptive_target_tuning_cells.csv", adaptive_compare)

    figure_messages = []
    if not args.no_figures:
        figure_messages = try_make_figures(
            out_dir,
            ycsb_rows,
            [
                row for row in growth_predictive_static
                if row["source"] in {"growth_pressure_repeat_avg.csv", "growth_pressure_avg.csv"}
            ] or growth_predictive_static,
            adaptive_summary,
        )

    report = []
    report.append("# TieredHive Paper Tables\n")
    if ycsb_rows:
        report.append("## Main Throughput: TieredHive vs Hive\n")
        report.append(
            f"Cells: {ycsb_summary['cells']}; wins: "
            f"{ycsb_summary['wins']}/{ycsb_summary['cells']}; "
            f"min speedup: {fmt_ratio(ycsb_summary['min_speedup'])}; "
            f"mean speedup: {fmt_ratio(ycsb_summary['mean_speedup'])}; "
            f"geomean speedup: {fmt_ratio(ycsb_summary['geomean_speedup'])}.\n"
        )
        report.append(markdown_table(display_ycsb_rows(ycsb_rows), [
            ("LF", "LF"), ("Workload", "Workload"), ("TieredHive", "TieredHive"),
            ("Hive", "Hive"), ("Speedup", "Speedup"), ("Tiered Stash", "Tiered Stash"),
        ]))

    if fastpath_rows:
        report.append("## Fast-Path Ablation\n")
        report.append(
            f"Fast path wins: {fastpath_summary['wins']}/{fastpath_summary['cells']}; "
            f"mean ratio: {fmt_ratio(fastpath_summary['mean_ratio'])}; "
            f"geomean ratio: {fmt_ratio(fastpath_summary['geomean_ratio'])}.\n"
        )
        report.append(markdown_table(display_ycsb_compare(fastpath_rows), [
            ("LF", "LF"), ("Workload", "Workload"), ("Fast Path", "Baseline"),
            ("No Fast Path", "Candidate"), ("Ratio", "Ratio"),
            ("No-FP Failed", "Candidate Failed"),
        ]))

    if resize_rows:
        report.append("## YCSB Resize Ablation\n")
        report.append(
            f"Predictive wins: {resize_summary['wins']}/{resize_summary['cells']}; "
            f"mean ratio: {fmt_ratio(resize_summary['mean_ratio'])}; "
            f"geomean ratio: {fmt_ratio(resize_summary['geomean_ratio'])}.\n"
        )
        report.append(markdown_table(display_ycsb_compare(resize_rows), [
            ("LF", "LF"), ("Workload", "Workload"), ("Predictive", "Baseline"),
            ("Static", "Candidate"), ("Ratio", "Ratio"),
            ("Static Failed", "Candidate Failed"),
        ]))

    if ratio_summary_rows:
        report.append("## Tier-2 Ratio Sensitivity\n")
        report.append(
            f"Best-ratio cells: {ratio_summary['cells']}; most cell wins: "
            f"{ratio_summary['best_ratio_by_wins']}; lowest mean memory: "
            f"{ratio_summary['lowest_memory_ratio']}.\n"
        )
        report.append(markdown_table(display_ratio_summary(ratio_summary_rows), [
            ("T2 Ratio", "T2 Ratio"), ("Wins", "Wins"), ("Mean Mops", "Mean Mops"),
            ("Mean Memory", "Mean Memory"), ("Max Stash", "Max Stash"),
            ("Mean T2 LF", "Mean T2 LF"),
        ]))

    if growth_predictive_static:
        report.append("## Growth Pressure: Predictive vs Static\n")
        report.append(markdown_table(display_growth_compare(growth_predictive_static), [
            ("Source", "Source"), ("Ratio", "Ratio"), ("Prefill", "Prefill"),
            ("Comparison", "Comparison"), ("Speedup", "Speedup"),
            ("Mem Delta", "Mem Delta"), ("Static Stash", "Right Stash"),
            ("Predictive Stash", "Left Stash"),
        ]))

    if growth_predictive_lf:
        report.append("## Growth Pressure: Predictive vs Reactive LF Resize\n")
        report.append(markdown_table(display_growth_compare(growth_predictive_lf), [
            ("Source", "Source"), ("Ratio", "Ratio"), ("Prefill", "Prefill"),
            ("Comparison", "Comparison"), ("Speedup", "Speedup"),
            ("Mem Delta", "Mem Delta"), ("LF Stash", "Right Stash"),
            ("Predictive Stash", "Left Stash"),
        ]))

    if growth_adaptive_predictive:
        report.append("## Growth Pressure: Adaptive vs Predictive\n")
        report.append(markdown_table(display_growth_compare(growth_adaptive_predictive), [
            ("Source", "Source"), ("Ratio", "Ratio"), ("Prefill", "Prefill"),
            ("Comparison", "Comparison"), ("Speedup", "Speedup"),
            ("Mem Delta", "Mem Delta"), ("Predictive Stash", "Right Stash"),
            ("Adaptive Stash", "Left Stash"),
        ]))

    if adaptive_summary:
        report.append("## Adaptive Target Tuning\n")
        report.append(markdown_table(display_adaptive_summary(adaptive_summary), [
            ("Target", "Target"), ("Wins", "Wins"),
            ("Mean Speedup", "Mean Speedup"), ("Mean Mem Delta", "Mean Mem Delta"),
            ("Memory Wins", "Memory Wins"), ("Max Stash", "Max Stash"),
        ]))

    if figure_messages:
        report.append("## Figures\n")
        for message in figure_messages:
            report.append(f"- {message}\n")

    report_path = out_dir / "paper_summary.md"
    report_path.write_text("\n".join(report))

    print(f"Wrote {report_path}")
    for path in sorted(out_dir.glob("*.csv")):
        print(f"Wrote {path}")
    for message in figure_messages:
        print(message)


if __name__ == "__main__":
    main()
