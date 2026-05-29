# TieredHive

TieredHive is a research prototype of a two-level warp-cooperative GPU hash
table inspired by Hive Hash Table. The main idea is to keep a compact fast Tier
1 table, then redirect pressure from hot Tier 1 buckets into a smaller Tier 2
overflow table before falling back to a stash.

This folder is a cleaned, GitHub-ready snapshot containing only the TieredHive
implementation, benchmarks, selected scripts, sample trace replay assets, and
the current paper PDF/source. It intentionally omits the larger working
workspace, prompt files, unrelated cache experiments, and competitor submodules.

## Core Design

TieredHive keeps Hive-style buckets in Tier 1 and Tier 2. Tier 1 bucket metadata
uses a 32-bit `freeMask`:

- bits `0..7`: slot availability (`1 = free`)
- bits `8..29`: compact two-bit Tier 2 membership counters/filter
- bit `30`: Tier 2 redirect flag
- bit `31`: stash-present flag

When Tier 1 pressure crosses `HOT_BUCKET_THRESHOLD` (default `6` occupied slots),
the implementation sets the redirect bit and sends later inserts for that
pressure region to Tier 2. Lookups use the redirect bit plus the compact filter
to avoid most unnecessary Tier 2 probes.

Important implementation note: the active Tier 2 path is bounded linear probing
over `TIER2_LINEAR_PROBE_BUCKETS` buckets (default `4`) followed by stash
fallback. Some historical counter names still contain "cuckoo", but the current
Tier 2 path does not perform a separate cuckoo-displacement stage.

## Repository Layout

```text
include/        TieredHive headers and hash helpers
src/            CUDA dispatch/runtime implementation
benchmark/      Benchmark, YCSB, lookup, growth, join, and trace replay drivers
scripts/        Experiment helpers for sweeps and plotting
tools/          CSV-to-binary trace converter
sample_traces/  Small CSV and binary trace for trace replay smoke tests
paper/          Current paper PDF, TeX source, and figures
results/        Curated CSV tables behind the included paper figures
docs/           Short results/design notes
```

## Requirements

- NVIDIA GPU with CUDA
- CUDA toolkit with `nvcc`
- C++17 host compiler
- Python 3 for scripts
- Optional Python packages for plotting: `numpy`, `pandas`, `matplotlib`

Set the GPU architecture with `SM`. Common values:

- T4: `SM=75`
- A100: `SM=80`
- RTX 4090: `SM=89`
- H100: `SM=90`

## Build

```bash
make clean
make SM=75 all
```

Useful build variants:

```bash
make SM=75 PREDICTIVE_RESIZE=1 all
make SM=75 FILTER_STATS_ENABLED=1 INSERT_COUNTERS_ENABLED=1 PREDICTIVE_RESIZE=1 all
make SM=75 build-fastpath-ablation
```

The main binaries are written to `bin/`:

- `tiered_hive_benchmark`
- `tiered_hive_ycsb`
- `tiered_hive_trace_replay`
- `tiered_hive_lookup`
- `tiered_hive_growth`
- `tiered_hive_join`

## Quick Smoke Tests

Synthetic mixed workload:

```bash
./bin/tiered_hive_benchmark \
  --table_size 20 \
  --load_factor 0.90 \
  --insert_ratio 0.70 \
  --lookup_ratio 0.20 \
  --delete_ratio 0.10 \
  --distribution zipf \
  --num_iterations 4 \
  --metrics_csv results/tiered_zipf.csv
```

YCSB-style workload:

```bash
./bin/tiered_hive_ycsb \
  --table_size 20 \
  --load_factor 0.90 \
  --ycsb_workload_type A \
  --num_operations_ycsb 1048576 \
  --predictive_resize 1 \
  --metrics_csv results/ycsb_a.csv
```

Trace replay using the included small binary trace:

```bash
./bin/tiered_hive_trace_replay \
  --trace sample_traces/scratchpad_s01.bin \
  --table_size 20 \
  --tier2_ratio 0.05 \
  --num_iterations 5 \
  --repeat_ops 16 \
  --threads-per-block 256
```

If the trace replay is too small for stable timing on a fast GPU, increase
`--repeat_ops`.

## Trace Format

`tools/convert_trace_to_binary.py` converts CSV traces with at least:

- `operation`: one of `lookup`, `insert`, `update`, `delete`
- `uint32_key`: integer key

Example:

```bash
python3 tools/convert_trace_to_binary.py \
  --traces sample_traces/scratchpad_s01.csv \
  --out-dir sample_traces/replay
```

## Paper And Figures

The current paper artifact is in:

- `paper/TieredHive_research_paper.pdf`
- `paper/TieredHive_research_paper_compilable.tex`
- `paper/tieredhive_progress_paper.tex`
- `paper/figures/`

The figures are included as PDFs so the design/performance story is visible
without regenerating plots.

## Curated Results

Small CSV tables are included in `results/`:

- `agentic_batch_replay_throughput.csv`: CPU/Hive/TieredHive throughput and
  speedups behind the included agentic batch replay figures.
- `trace_characterization.csv`: compact characterization of the retained
  scratchpad traces.
- `prefix_cache_no_evict_single_tenant_pilot.csv`: a narrow, explicitly scoped
  single-tenant prefix-cache pilot used only as AI-serving motivation.

## Notes For Reviewers

- This is a research prototype, not a production library.
- Build and run commands assume CUDA/NVIDIA. AMD/HIP is not maintained in this
  cleaned snapshot.
- The trace replay benchmark is device-resident: operations are loaded before
  timing. It measures hash-table backend throughput, not one-operation-at-a-time
  host-device transfer latency.
- Scripts that compare against original Hive accept external paths when needed;
  the cleaned folder itself contains only TieredHive code.
