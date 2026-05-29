# Sample Trace

This folder contains one small CSV trace and its preconverted binary replay file:

- `scratchpad_s01.csv`
- `scratchpad_s01.bin`

The binary format is consumed by `bin/tiered_hive_trace_replay` and starts with:

- magic: `THAT`
- version: `1`
- number of prefill keys
- number of timed operations

Regenerate the binary from the CSV with:

```bash
python3 tools/convert_trace_to_binary.py \
  --traces sample_traces/scratchpad_s01.csv \
  --out-dir sample_traces/replay
```

