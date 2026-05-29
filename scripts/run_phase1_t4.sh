#!/usr/bin/env bash
set -euo pipefail

# Strict Phase 1 reconfirmation runner for a Colab/T4-style checkout.
# Usage:
#   bash scripts/run_phase1_t4.sh /datalab/hivetable_original
#
# The first argument is the Hive repository root. It defaults to the Colab path
# used by the benchmark notebooks.

ROOT="${1:-/datalab/hivetable_original}"
TIERED_DIR="${ROOT}/novel-hashtable"
SM_VALUE="${SM:-75}"

if [[ ! -d "${TIERED_DIR}" ]]; then
  echo "TieredHive directory not found: ${TIERED_DIR}" >&2
  exit 2
fi

cd "${TIERED_DIR}"
mkdir -p results/logs results/competitive_raw

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_PATH="results/logs/phase1_t4_${STAMP}.log"
OUT_PATH="results/competitive_ycsb_predictive_confirm.csv"

echo "Writing Phase 1 log to ${LOG_PATH}"

{
  echo "=== Phase 1 strict reconfirmation ==="
  date
  echo "Hive root: ${ROOT}"
  echo "Tiered root: ${TIERED_DIR}"
  echo "SM: ${SM_VALUE}"
  echo
  nvidia-smi || true
  if [[ -x /usr/local/cuda/bin/nvcc ]]; then
    /usr/local/cuda/bin/nvcc --version
  else
    nvcc --version
  fi
  echo

  python3 scripts/run_competitive_ycsb.py \
    --hive-dir "${ROOT}" \
    --sm "${SM_VALUE}" \
    --loads 0.70 0.80 0.90 0.95 \
    --workloads A B C D \
    --ops 1048576 \
    --iterations 8 \
    --threads 256 \
    --require-bigger-hive-win \
    --min-speedup-vs-bigger 0.95 \
    --summary-min-bigger-wins 12 \
    --summary-min-worst-bigger-speedup 0.95 \
    --summary-min-geomean-vs-bigger 1.25 \
    --summary-min-ac-geomean-vs-bigger 1.10 \
    --fail-on-gate \
    --fail-on-summary-gate \
    --out "${OUT_PATH}"

  echo
  echo "=== Phase 1 completed ==="
  echo "Gate CSV: ${TIERED_DIR}/${OUT_PATH}"
  echo "Raw CSV dir: ${TIERED_DIR}/results/competitive_raw"
  echo "Log: ${TIERED_DIR}/${LOG_PATH}"
} 2>&1 | tee "${LOG_PATH}"
