#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "tiered_hive_struct.cuh"
#include "utils.h"

struct TieredHiveMetrics {
    double elapsed_ms = 0.0;
    double throughput_mops = 0.0;
    double tier1_load_factor = 0.0;
    double tier2_load_factor = 0.0;
    double stash_fill_ratio = 0.0;
    uint64_t tier1_occupied = 0;
    uint64_t tier2_occupied = 0;
    uint64_t redirected_buckets = 0;
    uint64_t stash_used = 0;
    uint64_t tier1_buckets = 0;
    uint64_t tier2_buckets = 0;
    uint64_t tier1_capacity_slots = 0;
    uint64_t tier2_capacity_slots = 0;
    uint64_t recent_window_capacity = 0;
    uint64_t tier1_memory_bytes = 0;
    uint64_t tier2_memory_bytes = 0;
    uint64_t stash_memory_bytes = 0;
    uint64_t recent_window_memory_bytes = 0;
    uint64_t total_memory_bytes = 0;
    uint64_t successful_ops = 0;
    uint64_t failed_ops = 0;
    bool duplicate_check_enabled = false;
    uint64_t duplicate_unique_keys = 0;
    uint64_t duplicate_count = 0;
    std::vector<uint32_t> duplicate_samples;
    uint64_t resize_events = 0;
    uint64_t tier2_resize_amount = 0;
    int vectorized_scan_enabled = TIERED_USE_VECTORIZED_SCAN;
    int early_update_exit_enabled = TIERED_USE_EARLY_UPDATE_EXIT;
    FilterStats filter_stats{};
    InsertPathCounters insert_counters{};
};

struct TieredHiveRunConfig {
    size_t tier1_buckets = 1u << 20;
    size_t tier2_buckets = 1u << 18;
    size_t num_iterations = 1;
    size_t threads_per_block = 256;
    bool predictive_resize = false;
    bool load_factor_resize = false;
    bool adaptive_resize = false;
    bool prefer_recent_t2_first = false;
    bool route_recent_to_t2 = false;
    bool use_recent_window = false;
    uint32_t recent_key_threshold = 0;
    size_t recent_window_capacity = 0;
    double tier2_resize_threshold = 0.72;
    double tier2_predict_threshold = 0.82;
    double tier2_adaptive_target_load = 0.68;
    int predict_ahead_batches = 2;
    std::string metrics_csv;
};

void generateLookupTables();

void tiered_hive_create(
    TieredHiveTable& host_table,
    TieredHiveTable** device_table,
    size_t tier1_buckets,
    size_t tier2_buckets);

void tiered_hive_destroy(TieredHiveTable& host_table, TieredHiveTable* device_table);

TieredHiveMetrics tiered_hive_run(
    const std::vector<Operation>& ops,
    const TieredHiveRunConfig& config);

TieredHiveMetrics tiered_hive_run_after_prefill(
    const std::vector<Operation>& prefill_ops,
    const std::vector<Operation>& workload_ops,
    const TieredHiveRunConfig& config);

TieredHiveMetrics tiered_hive_run_lookup_after_prefill(
    const std::vector<Operation>& prefill_ops,
    const std::vector<Operation>& lookup_ops,
    const TieredHiveRunConfig& config);

TieredHiveMetrics tiered_hive_run_insert_growth(
    size_t prefill_records,
    size_t batch_ops,
    size_t num_batches,
    uint64_t first_key,
    const TieredHiveRunConfig& config);
