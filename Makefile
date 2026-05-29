# ============================================================================
# TieredHive Makefile
# A Two-Level Warp-Cooperative GPU Hash Table with Pressure-Driven Promotion
# ============================================================================

# CUDA toolkit path (override with: make CUDA_PATH=/your/path)
CUDA_PATH ?= /usr/local/cuda

# GPU architecture (override with: make SM=90 for H100, SM=89 for 4090).
# Colab commonly gives a Tesla T4, so default to sm_75 for the easiest path.
SM ?= 75

NVCC        := $(CUDA_PATH)/bin/nvcc
CXX         := g++

# Directories
SRC_DIR     := src
INC_DIR     := include
BENCH_DIR   := benchmark
BIN_DIR     := bin
RESULT_DIR  := results

# Compiler flags
NVCC_FLAGS  := -std=c++17 \
               -I$(INC_DIR) \
               --expt-relaxed-constexpr \
               --expt-extended-lambda \
               -gencode arch=compute_$(SM),code=[sm_$(SM),compute_$(SM)] \
               -O3 \
               -lineinfo

# Optional build flags
# Usage:
#   make BREAKDOWN_INSERT=1 all     — enable 5-stage insert timing
#   make DYNAMIC_RESIZE=1 all      — enable load-factor-triggered resize
#   make STASH_RESIZE=1 all        — enable stash-pressure-guided resize (HiveFlow)
#   make PREDICTIVE_RESIZE=1 all   — enable predictive T2 trajectory resize
#   make ADAPTIVE_RESIZE=1 all     — enable memory-aware adaptive T2 resize
#   make FILTER_DISABLED=1 all     — disable only the lookup filter gate for
#                                  — ablation; metadata writes stay enabled
#   make VERIFY_DUPLICATES=1 all   — run post-workload host duplicate-key checks
#   make TIERED_USE_VECTORIZED_SCAN=0 TIERED_USE_EARLY_UPDATE_EXIT=0 all
#                                  — disable the update/lookup fast path ablation

ifdef BREAKDOWN_INSERT
NVCC_FLAGS += -DBREAKDOWN_INSERT=$(BREAKDOWN_INSERT)
endif

ifdef DYNAMIC_RESIZE
NVCC_FLAGS += -DDYNAMIC_RESIZE=$(DYNAMIC_RESIZE)
endif

ifdef STASH_RESIZE
NVCC_FLAGS += -DSTASH_RESIZE=$(STASH_RESIZE)
endif

ifdef PREDICTIVE_RESIZE
NVCC_FLAGS += -DPREDICTIVE_RESIZE=$(PREDICTIVE_RESIZE)
endif

ifdef ADAPTIVE_RESIZE
NVCC_FLAGS += -DADAPTIVE_RESIZE=$(ADAPTIVE_RESIZE)
endif

ifdef ADAPTIVE_THRESHOLD_ENABLED
NVCC_FLAGS += -DADAPTIVE_THRESHOLD_ENABLED=$(ADAPTIVE_THRESHOLD_ENABLED)
endif

ifdef BATCH_PROMOTION_ENABLED
NVCC_FLAGS += -DBATCH_PROMOTION_ENABLED=$(BATCH_PROMOTION_ENABLED)
endif

ifdef TIERED_USE_VECTORIZED_SCAN
NVCC_FLAGS += -DTIERED_USE_VECTORIZED_SCAN=$(TIERED_USE_VECTORIZED_SCAN)
endif

ifdef TIERED_USE_EARLY_UPDATE_EXIT
NVCC_FLAGS += -DTIERED_USE_EARLY_UPDATE_EXIT=$(TIERED_USE_EARLY_UPDATE_EXIT)
endif

ifdef HOT_BUCKET_THRESHOLD
NVCC_FLAGS += -DHOT_BUCKET_THRESHOLD=$(HOT_BUCKET_THRESHOLD)
endif

ifdef TIER2_LINEAR_PROBE_BUCKETS
NVCC_FLAGS += -DTIER2_LINEAR_PROBE_BUCKETS=$(TIER2_LINEAR_PROBE_BUCKETS)
endif

ifdef FILTER_STATS_ENABLED
NVCC_FLAGS += -DFILTER_STATS_ENABLED=$(FILTER_STATS_ENABLED)
endif

ifdef FILTER_DISABLED
NVCC_FLAGS += -DFILTER_DISABLED=$(FILTER_DISABLED)
endif

ifdef INSERT_COUNTERS_ENABLED
NVCC_FLAGS += -DINSERT_COUNTERS_ENABLED=$(INSERT_COUNTERS_ENABLED)
endif

ifdef BLOOM_FILTER_LAYOUT
NVCC_FLAGS += -DBLOOM_FILTER_LAYOUT=$(BLOOM_FILTER_LAYOUT)
endif

ifdef VERIFY_DUPLICATES
NVCC_FLAGS += -DVERIFY_DUPLICATES=$(VERIFY_DUPLICATES)
endif

ifdef TIERED_USE_FINGERPRINTS
NVCC_FLAGS += -DTIERED_USE_FINGERPRINTS=$(TIERED_USE_FINGERPRINTS)
endif

NVCC_FLAGS += $(EXTRA_FLAGS)

# Linker flags
LDFLAGS     := -lcudart

# Source files
DISPATCH_SRC := $(SRC_DIR)/tiered_hive_dispatch.cu
BENCH_SRC    := $(BENCH_DIR)/tiered_hive_benchmark.cpp
YCSB_SRC     := $(BENCH_DIR)/tiered_hive_ycsb_benchmark.cpp
TRACE_REPLAY_SRC := $(BENCH_DIR)/tiered_hive_trace_replay.cpp
LOOKUP_SRC   := $(BENCH_DIR)/tiered_hive_lookup_benchmark.cpp
GROWTH_SRC   := $(BENCH_DIR)/tiered_hive_growth_benchmark.cpp
JOIN_SRC     := $(BENCH_DIR)/tiered_hive_join_benchmark.cpp

# Targets
BENCH_BIN    := $(BIN_DIR)/tiered_hive_benchmark
YCSB_BIN     := $(BIN_DIR)/tiered_hive_ycsb
TRACE_REPLAY_BIN := $(BIN_DIR)/tiered_hive_trace_replay
LOOKUP_BIN   := $(BIN_DIR)/tiered_hive_lookup
GROWTH_BIN   := $(BIN_DIR)/tiered_hive_growth
JOIN_BIN     := $(BIN_DIR)/tiered_hive_join

# Header dependencies (rebuild if any header changes)
HEADERS      := $(wildcard $(INC_DIR)/*.cuh) $(wildcard $(INC_DIR)/*.hpp) $(wildcard $(INC_DIR)/*.h)

# ============================================================================
# Build Rules
# ============================================================================

.PHONY: all clean dirs

all: dirs $(BENCH_BIN) $(YCSB_BIN) $(TRACE_REPLAY_BIN) $(LOOKUP_BIN) $(GROWTH_BIN) $(JOIN_BIN)

dirs:
	@mkdir -p $(BIN_DIR) $(RESULT_DIR)

$(BENCH_BIN): $(DISPATCH_SRC) $(BENCH_SRC) $(HEADERS) | dirs
	$(NVCC) $(NVCC_FLAGS) -o $@ $(DISPATCH_SRC) $(BENCH_SRC) $(LDFLAGS)

$(YCSB_BIN): $(DISPATCH_SRC) $(YCSB_SRC) $(HEADERS) | dirs
	$(NVCC) $(NVCC_FLAGS) -o $@ $(DISPATCH_SRC) $(YCSB_SRC) $(LDFLAGS)

$(TRACE_REPLAY_BIN): $(DISPATCH_SRC) $(TRACE_REPLAY_SRC) $(HEADERS) | dirs
	$(NVCC) $(NVCC_FLAGS) -o $@ $(DISPATCH_SRC) $(TRACE_REPLAY_SRC) $(LDFLAGS)

$(LOOKUP_BIN): $(DISPATCH_SRC) $(LOOKUP_SRC) $(HEADERS) | dirs
	$(NVCC) $(NVCC_FLAGS) -o $@ $(DISPATCH_SRC) $(LOOKUP_SRC) $(LDFLAGS)

$(GROWTH_BIN): $(DISPATCH_SRC) $(GROWTH_SRC) $(HEADERS) | dirs
	$(NVCC) $(NVCC_FLAGS) -o $@ $(DISPATCH_SRC) $(GROWTH_SRC) $(LDFLAGS)

$(JOIN_BIN): $(DISPATCH_SRC) $(JOIN_SRC) $(HEADERS) | dirs
	$(NVCC) $(NVCC_FLAGS) -x cu -o $@ $(DISPATCH_SRC) $(JOIN_SRC) $(LDFLAGS)

clean:
	rm -f $(BENCH_BIN) $(YCSB_BIN) $(TRACE_REPLAY_BIN) $(LOOKUP_BIN) $(GROWTH_BIN) $(JOIN_BIN)

# ============================================================================
# Convenience targets for common experiment configurations
# ============================================================================

.PHONY: build-breakdown build-predictive build-adaptive build-fastpath-ablation build-threshold-sweep build-performance-candidates build-all-configs

# Build with insertion breakdown timing
build-breakdown: clean
	$(MAKE) BREAKDOWN_INSERT=1 all

# Build with predictive T2 resize
build-predictive: clean
	$(MAKE) PREDICTIVE_RESIZE=1 all

# Build with memory-aware adaptive T2 resize
build-adaptive: clean
	$(MAKE) ADAPTIVE_RESIZE=1 all

# Build predictive resize with scalar scans and no early update exit.
# Use this as the main fast-path ablation against tiered_hive_ycsb_predictive.
build-fastpath-ablation: clean
	$(MAKE) PREDICTIVE_RESIZE=1 TIERED_USE_VECTORIZED_SCAN=0 TIERED_USE_EARLY_UPDATE_EXIT=0 all
	cp $(BENCH_BIN) $(BIN_DIR)/tiered_hive_predictive_no_fastpath
	cp $(YCSB_BIN) $(BIN_DIR)/tiered_hive_ycsb_predictive_no_fastpath
	cp $(LOOKUP_BIN) $(BIN_DIR)/tiered_hive_lookup_predictive_no_fastpath
	cp $(GROWTH_BIN) $(BIN_DIR)/tiered_hive_growth_predictive_no_fastpath
	cp $(JOIN_BIN) $(BIN_DIR)/tiered_hive_join_predictive_no_fastpath

build-performance-candidates:
	@echo "=== Building Predictive + Adaptive Threshold ==="
	$(MAKE) clean && $(MAKE) PREDICTIVE_RESIZE=1 ADAPTIVE_THRESHOLD_ENABLED=1 all
	cp $(BENCH_BIN) $(BIN_DIR)/tiered_hive_predictive_adaptive_threshold
	cp $(YCSB_BIN) $(BIN_DIR)/tiered_hive_ycsb_predictive_adaptive_threshold
	cp $(LOOKUP_BIN) $(BIN_DIR)/tiered_hive_lookup_predictive_adaptive_threshold
	cp $(GROWTH_BIN) $(BIN_DIR)/tiered_hive_growth_predictive_adaptive_threshold
	cp $(JOIN_BIN) $(BIN_DIR)/tiered_hive_join_predictive_adaptive_threshold
	@echo "=== Building Predictive + Batch Promotion ==="
	$(MAKE) clean && $(MAKE) PREDICTIVE_RESIZE=1 BATCH_PROMOTION_ENABLED=1 all
	cp $(BENCH_BIN) $(BIN_DIR)/tiered_hive_predictive_batch_promotion
	cp $(YCSB_BIN) $(BIN_DIR)/tiered_hive_ycsb_predictive_batch_promotion
	cp $(LOOKUP_BIN) $(BIN_DIR)/tiered_hive_lookup_predictive_batch_promotion
	cp $(GROWTH_BIN) $(BIN_DIR)/tiered_hive_growth_predictive_batch_promotion
	cp $(JOIN_BIN) $(BIN_DIR)/tiered_hive_join_predictive_batch_promotion
	@echo "=== Building Predictive + Adaptive Threshold + Batch Promotion ==="
	$(MAKE) clean && $(MAKE) PREDICTIVE_RESIZE=1 ADAPTIVE_THRESHOLD_ENABLED=1 BATCH_PROMOTION_ENABLED=1 all
	cp $(BENCH_BIN) $(BIN_DIR)/tiered_hive_predictive_adaptive_threshold_batch
	cp $(YCSB_BIN) $(BIN_DIR)/tiered_hive_ycsb_predictive_adaptive_threshold_batch
	cp $(LOOKUP_BIN) $(BIN_DIR)/tiered_hive_lookup_predictive_adaptive_threshold_batch
	cp $(GROWTH_BIN) $(BIN_DIR)/tiered_hive_growth_predictive_adaptive_threshold_batch
	cp $(JOIN_BIN) $(BIN_DIR)/tiered_hive_join_predictive_adaptive_threshold_batch

build-threshold-sweep:
	@for thresh in 5 6 7 8; do \
		echo "=== Building HOT_BUCKET_THRESHOLD=$$thresh ==="; \
		$(MAKE) clean; \
		$(MAKE) HOT_BUCKET_THRESHOLD=$$thresh all; \
		cp $(BENCH_BIN) $(BIN_DIR)/tiered_hive_thresh$$thresh; \
		cp $(YCSB_BIN) $(BIN_DIR)/tiered_hive_ycsb_thresh$$thresh; \
		cp $(LOOKUP_BIN) $(BIN_DIR)/tiered_hive_lookup_thresh$$thresh; \
		cp $(GROWTH_BIN) $(BIN_DIR)/tiered_hive_growth_thresh$$thresh; \
		cp $(JOIN_BIN) $(BIN_DIR)/tiered_hive_join_thresh$$thresh; \
	done

# Build all three configurations for comparison experiments
build-all-configs:
	@echo "=== Building Static (no resize) ==="
	$(MAKE) clean && $(MAKE) all
	cp $(BENCH_BIN) $(BIN_DIR)/tiered_hive_static
	cp $(YCSB_BIN) $(BIN_DIR)/tiered_hive_ycsb_static
	cp $(LOOKUP_BIN) $(BIN_DIR)/tiered_hive_lookup_static
	cp $(GROWTH_BIN) $(BIN_DIR)/tiered_hive_growth_static
	cp $(JOIN_BIN) $(BIN_DIR)/tiered_hive_join_static
	@echo "=== Building Load-Factor Resize ==="
	$(MAKE) clean && $(MAKE) DYNAMIC_RESIZE=1 all
	cp $(BENCH_BIN) $(BIN_DIR)/tiered_hive_lf_resize
	cp $(YCSB_BIN) $(BIN_DIR)/tiered_hive_ycsb_lf_resize
	cp $(LOOKUP_BIN) $(BIN_DIR)/tiered_hive_lookup_lf_resize
	cp $(GROWTH_BIN) $(BIN_DIR)/tiered_hive_growth_lf_resize
	cp $(JOIN_BIN) $(BIN_DIR)/tiered_hive_join_lf_resize
	@echo "=== Building Predictive T2 Resize ==="
	$(MAKE) clean && $(MAKE) PREDICTIVE_RESIZE=1 all
	cp $(BENCH_BIN) $(BIN_DIR)/tiered_hive_predictive
	cp $(YCSB_BIN) $(BIN_DIR)/tiered_hive_ycsb_predictive
	cp $(LOOKUP_BIN) $(BIN_DIR)/tiered_hive_lookup_predictive
	cp $(GROWTH_BIN) $(BIN_DIR)/tiered_hive_growth_predictive
	cp $(JOIN_BIN) $(BIN_DIR)/tiered_hive_join_predictive
	@echo "=== Building Adaptive T2 Resize ==="
	$(MAKE) clean && $(MAKE) ADAPTIVE_RESIZE=1 all
	cp $(BENCH_BIN) $(BIN_DIR)/tiered_hive_adaptive
	cp $(YCSB_BIN) $(BIN_DIR)/tiered_hive_ycsb_adaptive
	cp $(LOOKUP_BIN) $(BIN_DIR)/tiered_hive_lookup_adaptive
	cp $(GROWTH_BIN) $(BIN_DIR)/tiered_hive_growth_adaptive
	cp $(JOIN_BIN) $(BIN_DIR)/tiered_hive_join_adaptive
	@echo "=== All configurations built ==="
