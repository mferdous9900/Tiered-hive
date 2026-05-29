#!/usr/bin/env python3
"""Convert trace CSVs to the compact TieredHive binary replay format."""

from __future__ import annotations

import argparse
import csv
import hashlib
import struct
from pathlib import Path

import pandas as pd


MAGIC = b"THAT"
VERSION = 1
OP_MAP = {
    "lookup": 0,
    "insert": 1,
    "update": 2,
    "delete": 3,
}


def value_for_key(key: int, logical_key: str = "") -> int:
    seed = f"{key}:{logical_key}".encode("utf-8")
    return struct.unpack("<I", hashlib.blake2s(seed, digest_size=4).digest())[0]


def first_agent_id(value: object) -> int:
    text = str(value)
    digest = hashlib.blake2s(text.encode("utf-8"), digest_size=1).digest()
    return digest[0]


def convert(csv_path: Path, out_path: Path) -> dict[str, object]:
    df = pd.read_csv(csv_path)
    required = {"operation", "uint32_key"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path} missing columns: {sorted(missing)}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    first_op = df.groupby("uint32_key")["operation"].first()
    # Keys first seen as lookup/update/delete must already exist for replay.
    prefill_keys = sorted(int(k) for k, op in first_op.items() if op != "insert")

    with out_path.open("wb") as fh:
        fh.write(struct.pack("<4sIII", MAGIC, VERSION, len(prefill_keys), len(df)))
        for key in prefill_keys:
            fh.write(struct.pack("<I", key))
        for _, row in df.iterrows():
            key = int(row["uint32_key"])
            logical_key = str(row.get("logical_key", ""))
            op = OP_MAP.get(str(row["operation"]), 0)
            agent_id = first_agent_id(row.get("agent_id", "agent"))
            fh.write(struct.pack("<IIBBH", key, value_for_key(key, logical_key), op, agent_id, 0))

    return {
        "csv_path": str(csv_path),
        "binary_path": str(out_path),
        "num_prefill": len(prefill_keys),
        "num_ops": len(df),
    }


def write_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    fields = ["csv_path", "binary_path", "num_prefill", "num_ops"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert trace CSVs to TieredHive replay binaries.")
    parser.add_argument("--traces", nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("sample_traces/replay"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for trace in args.traces:
        csv_path = Path(trace)
        out_path = args.out_dir / f"{csv_path.stem}.bin"
        row = convert(csv_path, out_path)
        rows.append(row)
        print(f"Converted {csv_path} -> {out_path} ({row['num_prefill']} prefill, {row['num_ops']} ops)")
    write_manifest(args.out_dir / "replay_manifest.csv", rows)
    print(f"Wrote {args.out_dir / 'replay_manifest.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
