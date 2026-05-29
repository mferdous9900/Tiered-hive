# Results Summary

The implementation in this repository was evaluated primarily on NVIDIA T4 and
L40S-class GPUs during development.

Key observations from the current paper draft:

- TieredHive is designed for high-load and skewed workloads where a small number
  of Tier 1 buckets absorb disproportionate insert/update pressure.
- The active Tier 2 path is bounded linear probing followed by stash fallback.
  The source still contains a few historical counter names containing "cuckoo",
  but the current Tier 2 implementation does not perform a separate cuckoo
  displacement stage.
- On the retained agent/scratchpad replay study, TieredHive showed its strongest
  advantage when replayed as device-resident batches. The measurement excludes
  per-operation PCIe transfer latency; it measures the GPU hash-table backend.
- A narrow single-tenant, no-eviction prefix-cache pilot is mentioned only as
  motivation for future AI-serving workloads. It is not the core evidence for
  this artifact.

For the detailed narrative, see:

- `paper/TieredHive_research_paper.pdf`
- `paper/figures/`

