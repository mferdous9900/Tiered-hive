#include "tiered_hive_api.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <vector>

#include "HashPolicies.cuh"
#include "cuda_helper.cuh"
#include "tiered_hive_kernels.cuh"

namespace {

constexpr int kCounterBlock = 256;

void init_single_table(TieredSingleTable& host, TieredSingleTable** device, size_t num_buckets)
{
    host.num_buckets = num_buckets;
    host.max_num_buckets = num_buckets;
    host.max_evictions = 8;
    host.index_mask = static_cast<uint32_t>(num_buckets - 1);
    host.split_ptr = 0;

    CUDA_CHECK(cudaMalloc(&host.buckets,
                          sizeof(TieredBucketBody<kv_type, TIERED_BUCKET_SLOTS>) * num_buckets));
    CUDA_CHECK(cudaMalloc(&host.freeMask, sizeof(uint32_t) * num_buckets));
    CUDA_CHECK(cudaMalloc(&host.lock, sizeof(uint32_t) * num_buckets));
#if TIERED_USE_FINGERPRINTS
    CUDA_CHECK(cudaMalloc(&host.fingerprints, sizeof(uint64_t) * num_buckets));
#else
    host.fingerprints = nullptr;
#endif

    CUDA_CHECK(cudaMemset(host.buckets, 0,
                          sizeof(TieredBucketBody<kv_type, TIERED_BUCKET_SLOTS>) * num_buckets));
    CUDA_CHECK(cudaMemset(host.lock, 0, sizeof(uint32_t) * num_buckets));
#if TIERED_USE_FINGERPRINTS
    CUDA_CHECK(cudaMemset(host.fingerprints, 0, sizeof(uint64_t) * num_buckets));
#endif

    std::vector<uint32_t> masks(num_buckets, SLOT_MASK);
    CUDA_CHECK(cudaMemcpy(host.freeMask, masks.data(), sizeof(uint32_t) * num_buckets,
                          cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMalloc(device, sizeof(TieredSingleTable)));
    CUDA_CHECK(cudaMemcpy(*device, &host, sizeof(TieredSingleTable), cudaMemcpyHostToDevice));
}

void destroy_single_table(TieredSingleTable* device)
{
    if (!device) return;
    TieredSingleTable host{};
    CUDA_CHECK(cudaMemcpy(&host, device, sizeof(TieredSingleTable), cudaMemcpyDeviceToHost));
    if (host.buckets) CUDA_CHECK(cudaFree(host.buckets));
    if (host.freeMask) CUDA_CHECK(cudaFree(host.freeMask));
    if (host.lock) CUDA_CHECK(cudaFree(host.lock));
    if (host.fingerprints) CUDA_CHECK(cudaFree(host.fingerprints));
    CUDA_CHECK(cudaFree(device));
}

TieredSingleTable copy_single_table(TieredSingleTable* device)
{
    TieredSingleTable host{};
    CUDA_CHECK(cudaMemcpy(&host, device, sizeof(TieredSingleTable), cudaMemcpyDeviceToHost));
    return host;
}

uint64_t count_successes(const std::vector<uint64_t>& results)
{
    return static_cast<uint64_t>(std::count_if(results.begin(), results.end(),
                                               [](uint64_t v) { return v != 0; }));
}

void append_metrics_header_if_needed(const std::string& path)
{
    if (path.empty()) return;
    std::ifstream in(path);
    if (in.good() && in.peek() != std::ifstream::traits_type::eof()) return;
    std::ofstream out(path, std::ios::app);
    out << "iteration,elapsed_ms,throughput_mops,tier1_load_factor,tier2_load_factor,"
           "redirected_buckets,stash_used,stash_fill_ratio,resize_event,resize_amount,"
           "successful_ops,failed_ops,tier1_occupied,tier2_occupied,tier1_buckets,"
           "tier2_buckets,tier1_capacity_slots,tier2_capacity_slots,"
           "recent_window_capacity,tier1_memory_bytes,tier2_memory_bytes,"
           "stash_memory_bytes,recent_window_memory_bytes,total_memory_bytes,"
           "vectorized_scan_enabled,early_update_exit_enabled,"
           "resize_slope,resize_batches_until_threshold,resize_trigger_reason,"
           "filter_checks,filter_passed,filter_rejected,filter_true_pos,"
           "filter_false_pos,insert_replaced_t1,insert_claimed_t1,"
           "insert_promoted_t2,insert_updated_t2,insert_cuckoo_t2,"
           "insert_stashed,insert_failed,insert_t2_claim_direct,"
           "insert_t2_linear_probe_steps,insert_t2_cuckoo_kicks,"
           "bloom_insert_cas_retries,bloom_delete_cas_retries,"
           "t2_count_saturated_events\n";
}

std::string resize_trigger_reason(const TieredHiveRunConfig& config,
                                  const PredictiveResizeState& pred,
                                  const TieredHiveMetrics& metrics)
{
    if (metrics.stash_used > 0 || metrics.failed_ops > 0) {
        return "stash_or_failed_ops";
    }
    if (config.load_factor_resize &&
        metrics.tier2_load_factor > config.tier2_resize_threshold) {
        return "reactive_load_factor";
    }
    if (config.predictive_resize || config.adaptive_resize) {
        int until = pred.batchesUntilThreshold(metrics.tier2_load_factor,
                                               config.tier2_predict_threshold);
        if (until >= 0 && until <= config.predict_ahead_batches &&
            pred.computeSlope() > 1e-6) {
            return "predictive_fill_slope";
        }
        if (metrics.tier2_load_factor >= config.tier2_resize_threshold) {
            return "predictive_load_factor";
        }
    }
    return "none";
}

void append_metrics_row(const std::string& path, size_t iter, const TieredHiveMetrics& m,
                        uint64_t resize_event, uint64_t resize_amount,
                        double resize_slope = 0.0,
                        int resize_batches_until_threshold = -1,
                        const std::string& resize_trigger = "none")
{
    if (path.empty()) return;
    std::ofstream out(path, std::ios::app);
    out << iter << ',' << m.elapsed_ms << ',' << m.throughput_mops << ','
        << m.tier1_load_factor << ',' << m.tier2_load_factor << ','
        << m.redirected_buckets << ',' << m.stash_used << ','
        << m.stash_fill_ratio << ',' << resize_event << ',' << resize_amount << ','
        << m.successful_ops << ',' << m.failed_ops << ','
        << m.tier1_occupied << ',' << m.tier2_occupied << ','
        << m.tier1_buckets << ',' << m.tier2_buckets << ','
        << m.tier1_capacity_slots << ',' << m.tier2_capacity_slots << ','
        << m.recent_window_capacity << ','
        << m.tier1_memory_bytes << ',' << m.tier2_memory_bytes << ','
        << m.stash_memory_bytes << ',' << m.recent_window_memory_bytes << ','
        << m.total_memory_bytes << ','
        << m.vectorized_scan_enabled << ',' << m.early_update_exit_enabled << ','
        << resize_slope << ',' << resize_batches_until_threshold << ','
        << resize_trigger << ','
        << m.filter_stats.filter_checks << ',' << m.filter_stats.filter_passed << ','
        << m.filter_stats.filter_rejected << ',' << m.filter_stats.filter_true_pos << ','
        << m.filter_stats.filter_false_pos << ','
        << m.insert_counters.replaced_t1 << ',' << m.insert_counters.claimed_t1 << ','
        << m.insert_counters.promoted_t2 << ',' << m.insert_counters.updated_t2 << ','
        << m.insert_counters.cuckoo_t2 << ',' << m.insert_counters.stashed << ','
        << m.insert_counters.failed << ',' << m.insert_counters.t2_claim_direct << ','
        << m.insert_counters.t2_linear_probe_steps << ','
        << m.insert_counters.t2_cuckoo_kicks << ','
        << m.insert_counters.bloom_insert_cas_retries << ','
        << m.insert_counters.bloom_delete_cas_retries << ','
        << m.insert_counters.t2_count_saturated_events << '\n';
}

TieredHiveMetrics collect_metrics(TieredHiveTable& host_table)
{
    TieredHiveMetrics m;
    TieredSingleTable t1 = copy_single_table(host_table.tier1);
    TieredSingleTable t2 = copy_single_table(host_table.tier2);

    unsigned long long* d_t1_occ = nullptr;
    unsigned long long* d_t1_redirect = nullptr;
    unsigned long long* d_t2_occ = nullptr;
    unsigned long long* d_t2_redirect = nullptr;
    unsigned long long* d_stash = nullptr;
    CUDA_CHECK(cudaMalloc(&d_t1_occ, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_t1_redirect, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_t2_occ, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_t2_redirect, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_stash, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(d_t1_occ, 0, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(d_t1_redirect, 0, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(d_t2_occ, 0, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(d_t2_redirect, 0, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(d_stash, 0, sizeof(unsigned long long)));

    count_single_table_occupancy_kernel<<<(t1.num_buckets + kCounterBlock - 1) / kCounterBlock,
                                          kCounterBlock>>>(host_table.tier1, d_t1_occ,
                                                           d_t1_redirect);
    count_single_table_occupancy_kernel<<<(t2.num_buckets + kCounterBlock - 1) / kCounterBlock,
                                          kCounterBlock>>>(host_table.tier2, d_t2_occ,
                                                           d_t2_redirect);
    count_stash_kernel<<<(host_table.stash_num_buckets + kCounterBlock - 1) / kCounterBlock,
                         kCounterBlock>>>(host_table.stash, host_table.stash_num_buckets, d_stash);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(&m.tier1_occupied, d_t1_occ, sizeof(unsigned long long),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&m.redirected_buckets, d_t1_redirect, sizeof(unsigned long long),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&m.tier2_occupied, d_t2_occ, sizeof(unsigned long long),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&m.stash_used, d_stash, sizeof(unsigned long long),
                          cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_t1_occ));
    CUDA_CHECK(cudaFree(d_t1_redirect));
    CUDA_CHECK(cudaFree(d_t2_occ));
    CUDA_CHECK(cudaFree(d_t2_redirect));
    CUDA_CHECK(cudaFree(d_stash));

    m.tier1_load_factor =
        static_cast<double>(m.tier1_occupied) /
        static_cast<double>(t1.num_buckets * TieredSingleTable::SLOTS);
    m.tier2_load_factor =
        static_cast<double>(m.tier2_occupied) /
        static_cast<double>(t2.num_buckets * TieredSingleTable::SLOTS);
    m.stash_fill_ratio =
        static_cast<double>(m.stash_used) /
        static_cast<double>(host_table.stash_num_buckets *
                            TieredOverflowStashBucket<kv_type>::SLOTS);
    m.tier1_buckets = t1.num_buckets;
    m.tier2_buckets = t2.num_buckets;
    m.tier1_capacity_slots = t1.num_buckets * TieredSingleTable::SLOTS;
    m.tier2_capacity_slots = t2.num_buckets * TieredSingleTable::SLOTS;
    size_t recent_capacity = host_table.recent ? host_table.recent->capacity : 0;
    m.recent_window_capacity = recent_capacity;
    m.tier1_memory_bytes =
        t1.num_buckets *
        (sizeof(TieredBucketBody<kv_type, TIERED_BUCKET_SLOTS>) +
         sizeof(uint32_t) + sizeof(uint32_t) +
         (TIERED_USE_FINGERPRINTS ? sizeof(uint64_t) : 0));
    m.tier2_memory_bytes =
        t2.num_buckets *
        (sizeof(TieredBucketBody<kv_type, TIERED_BUCKET_SLOTS>) +
         sizeof(uint32_t) + sizeof(uint32_t) +
         (TIERED_USE_FINGERPRINTS ? sizeof(uint64_t) : 0));
    m.stash_memory_bytes =
        host_table.stash_num_buckets * sizeof(TieredOverflowStashBucket<kv_type>);
    m.recent_window_memory_bytes =
        recent_capacity * sizeof(kv_type) +
        (host_table.recent ? sizeof(TieredRecentWindow) : 0);
    m.total_memory_bytes = m.tier1_memory_bytes + m.tier2_memory_bytes +
                           m.stash_memory_bytes + m.recent_window_memory_bytes;
    m.vectorized_scan_enabled = TIERED_USE_VECTORIZED_SCAN;
    m.early_update_exit_enabled = TIERED_USE_EARLY_UPDATE_EXIT;
    if (host_table.filter_stats) {
        m.filter_stats = *host_table.filter_stats;
    }
    if (host_table.insert_counters) {
        m.insert_counters = *host_table.insert_counters;
    }
    return m;
}

void copy_table_state_metrics(TieredHiveMetrics& dst, const TieredHiveMetrics& src)
{
    dst.tier1_load_factor = src.tier1_load_factor;
    dst.tier2_load_factor = src.tier2_load_factor;
    dst.stash_fill_ratio = src.stash_fill_ratio;
    dst.tier1_occupied = src.tier1_occupied;
    dst.tier2_occupied = src.tier2_occupied;
    dst.redirected_buckets = src.redirected_buckets;
    dst.stash_used = src.stash_used;
    dst.tier1_buckets = src.tier1_buckets;
    dst.tier2_buckets = src.tier2_buckets;
    dst.tier1_capacity_slots = src.tier1_capacity_slots;
    dst.tier2_capacity_slots = src.tier2_capacity_slots;
    dst.recent_window_capacity = src.recent_window_capacity;
    dst.tier1_memory_bytes = src.tier1_memory_bytes;
    dst.tier2_memory_bytes = src.tier2_memory_bytes;
    dst.stash_memory_bytes = src.stash_memory_bytes;
    dst.recent_window_memory_bytes = src.recent_window_memory_bytes;
    dst.total_memory_bytes = src.total_memory_bytes;
    dst.vectorized_scan_enabled = src.vectorized_scan_enabled;
    dst.early_update_exit_enabled = src.early_update_exit_enabled;
}

#if BREAKDOWN_INSERT
void print_insert_breakdown(const char* label, InsertBreakdown* d_breakdown, size_t num_ops)
{
    if (d_breakdown == nullptr || num_ops == 0) return;
    std::vector<InsertBreakdown> h_breakdown(num_ops);
    CUDA_CHECK(cudaMemcpy(h_breakdown.data(), d_breakdown,
                          sizeof(InsertBreakdown) * num_ops,
                          cudaMemcpyDeviceToHost));
    double stage_a = 0.0;
    double stage_b = 0.0;
    double stage_c = 0.0;
    double stage_d = 0.0;
    double stage_e = 0.0;
    size_t inserts = 0;
    for (const InsertBreakdown& b : h_breakdown) {
        double total = b.stageA + b.stageB + b.stageC + b.stageD + b.stageE;
        if (total <= 0.0) continue;
        ++inserts;
        stage_a += b.stageA;
        stage_b += b.stageB;
        stage_c += b.stageC;
        stage_d += b.stageD;
        stage_e += b.stageE;
    }
    double total = stage_a + stage_b + stage_c + stage_d + stage_e;
    auto pct = [total](double value) {
        return total > 0.0 ? (value / total) * 100.0 : 0.0;
    };
    std::cout << "TieredHive insert breakdown (" << label << ")\n"
              << "  inserts sampled: " << inserts << "\n"
              << "  stageA_replace_t1_cycles: " << stage_a
              << " (" << pct(stage_a) << "%)\n"
              << "  stageB_claim_t1_cycles: " << stage_b
              << " (" << pct(stage_b) << "%)\n"
              << "  stageC_promote_t2_cycles: " << stage_c
              << " (" << pct(stage_c) << "%)\n"
              << "  stageD_t2_cuckoo_cycles: " << stage_d
              << " (" << pct(stage_d) << "%)\n"
              << "  stageE_stash_cycles: " << stage_e
              << " (" << pct(stage_e) << "%)\n"
              << "  total_insert_breakdown_cycles: " << total << "\n";
}
#endif

void reset_runtime_counters(TieredHiveTable& host_table)
{
#if FILTER_STATS_ENABLED
    if (host_table.filter_stats) {
        CUDA_CHECK(cudaMemset(host_table.filter_stats, 0, sizeof(FilterStats)));
    }
#endif
#if INSERT_COUNTERS_ENABLED
    if (host_table.insert_counters) {
        CUDA_CHECK(cudaMemset(host_table.insert_counters, 0, sizeof(InsertPathCounters)));
    }
#endif
}

#if VERIFY_DUPLICATES
void append_table_keys(const TieredSingleTable& table, std::vector<uint32_t>& keys)
{
    std::vector<TieredBucketBody<kv_type, TIERED_BUCKET_SLOTS>> buckets(table.num_buckets);
    std::vector<uint32_t> masks(table.num_buckets);
    CUDA_CHECK(cudaMemcpy(buckets.data(), table.buckets,
                          sizeof(TieredBucketBody<kv_type, TIERED_BUCKET_SLOTS>) *
                              table.num_buckets,
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(masks.data(), table.freeMask,
                          sizeof(uint32_t) * table.num_buckets,
                          cudaMemcpyDeviceToHost));
    for (size_t bucket = 0; bucket < table.num_buckets; ++bucket) {
        const uint32_t mask = masks[bucket];
        for (size_t slot = 0; slot < TIERED_BUCKET_SLOTS; ++slot) {
            const kv_type kv = buckets[bucket].kv[slot];
            const bool occupied = ((mask & (1u << slot)) == 0u);
            if (occupied && kv != EMPTY_KV) {
                keys.push_back(unpackKey_host(kv));
            }
        }
    }
}

void append_stash_keys(const TieredHiveTable& table, std::vector<uint32_t>& keys)
{
    std::vector<TieredOverflowStashBucket<kv_type>> stash(table.stash_num_buckets);
    CUDA_CHECK(cudaMemcpy(stash.data(), table.stash,
                          sizeof(TieredOverflowStashBucket<kv_type>) *
                              table.stash_num_buckets,
                          cudaMemcpyDeviceToHost));
    for (const auto& bucket : stash) {
        for (size_t slot = 0; slot < TieredOverflowStashBucket<kv_type>::SLOTS; ++slot) {
            const kv_type kv = bucket.kv[slot];
            if (kv != EMPTY_KV) {
                keys.push_back(unpackKey_host(kv));
            }
        }
    }
}

void verify_duplicate_keys(TieredHiveTable& host_table, TieredHiveMetrics& metrics)
{
    std::vector<uint32_t> keys;
    TieredSingleTable t1 = copy_single_table(host_table.tier1);
    TieredSingleTable t2 = copy_single_table(host_table.tier2);
    keys.reserve((t1.num_buckets + t2.num_buckets) * TIERED_BUCKET_SLOTS);
    append_table_keys(t1, keys);
    append_table_keys(t2, keys);
    append_stash_keys(host_table, keys);

    std::sort(keys.begin(), keys.end());
    std::vector<uint32_t> duplicate_samples;
    size_t duplicate_count = 0;
    for (size_t i = 1; i < keys.size(); ++i) {
        if (keys[i] == keys[i - 1]) {
            ++duplicate_count;
            if (duplicate_samples.size() < 10) {
                duplicate_samples.push_back(keys[i]);
            }
        }
    }

    metrics.duplicate_check_enabled = true;
    metrics.duplicate_unique_keys = static_cast<uint64_t>(keys.size() - duplicate_count);
    metrics.duplicate_count = static_cast<uint64_t>(duplicate_count);
    metrics.duplicate_samples = std::move(duplicate_samples);
}
#endif

void destroy_recent_window(TieredHiveTable& host_table)
{
    if (!host_table.recent) return;
    if (host_table.recent->entries) {
        CUDA_CHECK(cudaFree(host_table.recent->entries));
    }
    CUDA_CHECK(cudaFree(host_table.recent));
    host_table.recent = nullptr;
}

void apply_runtime_hints(TieredHiveTable& host_table, TieredHiveTable* device_table,
                         const TieredHiveRunConfig& config)
{
    destroy_recent_window(host_table);

    bool use_window = config.use_recent_window && config.recent_window_capacity > 0;
    bool need_recent =
        use_window || config.prefer_recent_t2_first || config.route_recent_to_t2 ||
        config.recent_key_threshold != 0;
    if (need_recent) {
        CUDA_CHECK(cudaMallocManaged(&host_table.recent, sizeof(TieredRecentWindow)));
        CUDA_CHECK(cudaMemset(host_table.recent, 0, sizeof(TieredRecentWindow)));
        host_table.recent->capacity = use_window ? config.recent_window_capacity : 0;
        host_table.recent->key_threshold = config.recent_key_threshold;
        host_table.recent->prefer_t2_first = config.prefer_recent_t2_first;
        host_table.recent->route_to_t2 = config.route_recent_to_t2;
        host_table.recent->use_window = use_window;

        if (use_window) {
            CUDA_CHECK(cudaMalloc(&host_table.recent->entries,
                                  sizeof(kv_type) * host_table.recent->capacity));
            CUDA_CHECK(cudaMemset(host_table.recent->entries, 0,
                                  sizeof(kv_type) * host_table.recent->capacity));
        }
    }

    CUDA_CHECK(cudaMemcpy(device_table, &host_table, sizeof(TieredHiveTable),
                          cudaMemcpyHostToDevice));
}

void fill_insert_range(std::vector<Operation>& ops, uint64_t first_key, size_t count)
{
    ops.resize(count);
    for (size_t i = 0; i < count; ++i) {
        ops[i] = Operation{OperationType::INSERT, first_key + i};
    }
}

bool tier2_rehash_grow(TieredHiveTable& host_table, TieredHiveTable* device_table,
                       size_t add_buckets, bool force_double = true)
{
    if (add_buckets == 0) return false;

    TieredSingleTable old_t2 = copy_single_table(host_table.tier2);
    size_t new_buckets = old_t2.num_buckets + add_buckets;
    if (force_double) {
        new_buckets = std::max(new_buckets, old_t2.num_buckets * 2);
    }

    TieredSingleTable* new_t2_device = nullptr;
    unsigned long long failed = 0;
    constexpr int kMaxRehashAttempts = 5;

    for (int attempt = 0; attempt < kMaxRehashAttempts; ++attempt) {
        TieredSingleTable new_t2_host{};
        init_single_table(new_t2_host, &new_t2_device, new_buckets);

        unsigned long long* d_moved = nullptr;
        unsigned long long* d_failed = nullptr;
        CUDA_CHECK(cudaMalloc(&d_moved, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_failed, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(d_moved, 0, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(d_failed, 0, sizeof(unsigned long long)));

        size_t total_slots = old_t2.num_buckets * TieredSingleTable::SLOTS;
        reinsert_tier2_kernel<Tier2HashPolicy>
            <<<static_cast<int>((total_slots + 255) / 256), 256>>>(host_table.tier2,
                                                                   new_t2_device,
                                                                   d_moved,
                                                                   d_failed);
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaMemcpy(&failed, d_failed, sizeof(unsigned long long),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_moved));
        CUDA_CHECK(cudaFree(d_failed));

        if (failed == 0) break;

        destroy_single_table(new_t2_device);
        new_t2_device = nullptr;
        new_buckets *= 2;
    }

    if (failed != 0 || new_t2_device == nullptr) {
        std::cerr << "Warning: Tier 2 grow skipped because " << failed
                  << " entries still failed to rehash after retrying with larger tables.\n";
        return false;
    }

    destroy_single_table(host_table.tier2);
    host_table.tier2 = new_t2_device;
    host_table.tier2_num_buckets = new_buckets;
    CUDA_CHECK(cudaMemcpy(device_table, &host_table, sizeof(TieredHiveTable),
                          cudaMemcpyHostToDevice));
    return true;
}

void drain_stash_to_tier2(TieredHiveTable& host_table, TieredHiveTable* device_table)
{
    unsigned long long* d_moved = nullptr;
    unsigned long long* d_failed = nullptr;
    CUDA_CHECK(cudaMalloc(&d_moved, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_failed, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(d_moved, 0, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(d_failed, 0, sizeof(unsigned long long)));

    size_t total_slots =
        host_table.stash_num_buckets * TieredOverflowStashBucket<kv_type>::SLOTS;
    drain_stash_to_tier2_kernel<Tier2HashPolicy>
        <<<static_cast<int>((total_slots + 255) / 256), 256>>>(device_table,
                                                               d_moved,
                                                               d_failed);
    CUDA_CHECK(cudaDeviceSynchronize());

    unsigned long long failed = 0;
    CUDA_CHECK(cudaMemcpy(&failed, d_failed, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    if (failed != 0) {
        std::cerr << "Warning: " << failed
                  << " stash entries could not drain into Tier 2 after grow.\n";
    }

    CUDA_CHECK(cudaFree(d_moved));
    CUDA_CHECK(cudaFree(d_failed));
}

size_t buckets_for_target_load(double occupied_slots, double target_load)
{
    target_load = std::max(0.05, target_load);
    double buckets =
        std::ceil(occupied_slots / (static_cast<double>(TieredSingleTable::SLOTS) *
                                   target_load));
    return static_cast<size_t>(std::max(0.0, buckets));
}

uint64_t choose_standard_resize_amount(const TieredHiveRunConfig& config,
                                       const PredictiveResizeState& pred,
                                       const TieredHiveMetrics& metrics,
                                       size_t current_t2_buckets)
{
    bool should_resize = false;
    if (config.load_factor_resize && metrics.tier2_load_factor > config.tier2_resize_threshold) {
        should_resize = true;
    }

    if (config.predictive_resize) {
        if (metrics.tier2_load_factor >= config.tier2_resize_threshold ||
            metrics.stash_used > 0) {
            should_resize = true;
        }
        int until = pred.batchesUntilThreshold(metrics.tier2_load_factor,
                                               config.tier2_predict_threshold);
        if (until >= 0 && until <= config.predict_ahead_batches) {
            should_resize = true;
        }
    }

    if (!should_resize) return 0;
    double pressure = std::max(metrics.tier2_load_factor, metrics.stash_fill_ratio);
    size_t proportional = static_cast<size_t>(current_t2_buckets * std::max(0.25, pressure));
    double target_load = std::min(0.60, std::max(0.25, config.tier2_resize_threshold));
    size_t needed_for_pending =
        static_cast<size_t>(
            (static_cast<double>(metrics.tier2_occupied + metrics.stash_used) /
             (static_cast<double>(TieredSingleTable::SLOTS) * target_load)) + 1.0);
    size_t capacity_add =
        needed_for_pending > current_t2_buckets ? needed_for_pending - current_t2_buckets : 0;
    return static_cast<uint64_t>(std::max({proportional, capacity_add, static_cast<size_t>(1024)}));
}

uint64_t choose_adaptive_resize_amount(const TieredHiveRunConfig& config,
                                       const PredictiveResizeState& pred,
                                       const TieredHiveMetrics& metrics,
                                       size_t current_t2_buckets)
{
    bool reactive_trigger =
        metrics.tier2_load_factor > config.tier2_resize_threshold || metrics.stash_used > 0;
    int until = pred.batchesUntilThreshold(metrics.tier2_load_factor,
                                           config.tier2_predict_threshold);
    bool predictive_trigger =
        until >= 0 && until <= config.predict_ahead_batches && pred.computeSlope() > 1e-6;

    if (!reactive_trigger && !predictive_trigger) return 0;

    double current_capacity_slots =
        static_cast<double>(current_t2_buckets * TieredSingleTable::SLOTS);
    double projected_occupied =
        static_cast<double>(metrics.tier2_occupied + metrics.stash_used);
    if (predictive_trigger) {
        double projected_growth_slots =
            pred.computeSlope() * current_capacity_slots *
            static_cast<double>(std::max(1, config.predict_ahead_batches));
        projected_occupied += std::max(0.0, projected_growth_slots);
    }

    double target_load =
        std::clamp(config.tier2_adaptive_target_load, 0.50, 0.80);
    if (metrics.stash_used > 0 || metrics.failed_ops > 0) {
        target_load = std::min(target_load, 0.60);
    } else if (reactive_trigger && !predictive_trigger) {
        target_load = std::min(target_load, config.tier2_resize_threshold * 0.95);
    }

    size_t needed_buckets = buckets_for_target_load(projected_occupied, target_load);
    size_t capacity_add =
        needed_buckets > current_t2_buckets ? needed_buckets - current_t2_buckets : 0;
    size_t min_add = std::max(static_cast<size_t>(1024), current_t2_buckets / 8);
    if (metrics.stash_used > 0) {
        min_add = std::max(min_add, current_t2_buckets / 4);
    }
    return static_cast<uint64_t>(std::max(capacity_add, min_add));
}

uint64_t choose_resize_amount(const TieredHiveRunConfig& config,
                              const PredictiveResizeState& pred,
                              const TieredHiveMetrics& metrics,
                              size_t current_t2_buckets)
{
    if (config.adaptive_resize) {
        return choose_adaptive_resize_amount(config, pred, metrics, current_t2_buckets);
    }
    return choose_standard_resize_amount(config, pred, metrics, current_t2_buckets);
}

void update_adaptive_threshold(TieredHiveTable& host_table,
                               TieredHiveTable* device_table,
                               const TieredHiveMetrics& metrics)
{
#if ADAPTIVE_THRESHOLD_ENABLED
    int current = host_table.runtime_hot_threshold;
    if (metrics.tier2_load_factor < 0.50) {
        host_table.runtime_hot_threshold = std::max(4, current - 1);
    } else if (metrics.tier2_load_factor > 0.80) {
        host_table.runtime_hot_threshold =
            std::min(static_cast<int>(TIERED_BUCKET_SLOTS), current + 1);
    }
    if (host_table.runtime_hot_threshold != current) {
        CUDA_CHECK(cudaMemcpy(device_table, &host_table, sizeof(TieredHiveTable),
                              cudaMemcpyHostToDevice));
    }
#else
    (void)host_table;
    (void)device_table;
    (void)metrics;
#endif
}

}  // namespace

void generateLookupTables() {}

void tiered_hive_create(
    TieredHiveTable& host_table,
    TieredHiveTable** device_table,
    size_t tier1_buckets,
    size_t tier2_buckets)
{
    TieredSingleTable t1_host{};
    TieredSingleTable t2_host{};
    init_single_table(t1_host, &host_table.tier1, tier1_buckets);
    init_single_table(t2_host, &host_table.tier2, tier2_buckets);

    host_table.tier1_num_buckets = tier1_buckets;
    host_table.tier2_num_buckets = tier2_buckets;
    host_table.stash_num_buckets = tier1_buckets;
    host_table.runtime_hot_threshold = HOT_BUCKET_THRESHOLD_VAL;
    CUDA_CHECK(cudaMallocManaged(
        &host_table.stash,
        sizeof(TieredOverflowStashBucket<kv_type>) * host_table.stash_num_buckets));
    CUDA_CHECK(cudaMemset(host_table.stash, 0,
                          sizeof(TieredOverflowStashBucket<kv_type>) *
                              host_table.stash_num_buckets));

#if FILTER_STATS_ENABLED
    CUDA_CHECK(cudaMallocManaged(&host_table.filter_stats, sizeof(FilterStats)));
    CUDA_CHECK(cudaMemset(host_table.filter_stats, 0, sizeof(FilterStats)));
#endif
#if INSERT_COUNTERS_ENABLED
    CUDA_CHECK(cudaMallocManaged(&host_table.insert_counters, sizeof(InsertPathCounters)));
    CUDA_CHECK(cudaMemset(host_table.insert_counters, 0, sizeof(InsertPathCounters)));
#endif

    CUDA_CHECK(cudaMalloc(device_table, sizeof(TieredHiveTable)));
    CUDA_CHECK(cudaMemcpy(*device_table, &host_table, sizeof(TieredHiveTable),
                          cudaMemcpyHostToDevice));
}

void tiered_hive_destroy(TieredHiveTable& host_table, TieredHiveTable* device_table)
{
    destroy_single_table(host_table.tier1);
    destroy_single_table(host_table.tier2);
    if (host_table.stash) CUDA_CHECK(cudaFree(host_table.stash));
    destroy_recent_window(host_table);
    if (host_table.filter_stats) CUDA_CHECK(cudaFree(host_table.filter_stats));
    if (host_table.insert_counters) CUDA_CHECK(cudaFree(host_table.insert_counters));
    if (device_table) CUDA_CHECK(cudaFree(device_table));
    host_table = TieredHiveTable{};
}

TieredHiveMetrics tiered_hive_run(
    const std::vector<Operation>& ops,
    const TieredHiveRunConfig& config)
{
    generateLookupTables();

    TieredHiveTable host_table{};
    TieredHiveTable* device_table = nullptr;
    tiered_hive_create(host_table, &device_table, config.tier1_buckets,
                       config.tier2_buckets);
    apply_runtime_hints(host_table, device_table, config);

    Operation* d_ops = nullptr;
    uint64_t* d_results = nullptr;
    #if BREAKDOWN_INSERT
    InsertBreakdown* d_breakdown = nullptr;
    InsertBreakdown* d_prefill_breakdown = nullptr;
    #endif
    CUDA_CHECK(cudaMalloc(&d_ops, sizeof(Operation) * ops.size()));
    CUDA_CHECK(cudaMalloc(&d_results, sizeof(uint64_t) * ops.size()));
    CUDA_CHECK(cudaMemcpy(d_ops, ops.data(), sizeof(Operation) * ops.size(),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_results, 0, sizeof(uint64_t) * ops.size()));
    #if BREAKDOWN_INSERT
    CUDA_CHECK(cudaMalloc(&d_breakdown, sizeof(InsertBreakdown) * ops.size()));
    CUDA_CHECK(cudaMemset(d_breakdown, 0, sizeof(InsertBreakdown) * ops.size()));
    #endif

    append_metrics_header_if_needed(config.metrics_csv);

    PredictiveResizeState pred;
    TieredHiveMetrics last_metrics;
    CoarseGrainedGPUTimer timer;
    const size_t tiles_per_block = config.threads_per_block / TILE_SIZE;
    const int blocks = static_cast<int>((ops.size() + tiles_per_block - 1) / tiles_per_block);

    for (size_t iter = 0; iter < config.num_iterations; ++iter) {
        CUDA_CHECK(cudaMemset(d_results, 0, sizeof(uint64_t) * ops.size()));
        reset_runtime_counters(host_table);
        timer.start();
#if BATCH_PROMOTION_ENABLED
        tiered_hive_mixed_kernel_batched<Default2HashPolicy, Tier2HashPolicy>
            <<<blocks, static_cast<int>(config.threads_per_block)>>>(device_table,
                                                                     d_ops,
                                                                     ops.size(),
                                                                     d_results);
#else
        tiered_hive_mixed_kernel<Default2HashPolicy, Tier2HashPolicy>
            <<<blocks, static_cast<int>(config.threads_per_block)>>>(device_table,
                                                                     d_ops,
                                                                     ops.size(),
                                                                     d_results
                                                                     #if BREAKDOWN_INSERT
                                                                     , d_breakdown
                                                                     #endif
            );
#endif
        timer.stop();
        CUDA_CHECK(cudaGetLastError());

        std::vector<uint64_t> results(ops.size());
        CUDA_CHECK(cudaMemcpy(results.data(), d_results, sizeof(uint64_t) * ops.size(),
                              cudaMemcpyDeviceToHost));

        last_metrics = collect_metrics(host_table);
        last_metrics.elapsed_ms = timer.getElapsedTime();
        last_metrics.throughput_mops =
            (static_cast<double>(ops.size()) / (last_metrics.elapsed_ms / 1000.0)) / 1e6;
        last_metrics.successful_ops = count_successes(results);
        last_metrics.failed_ops = static_cast<uint64_t>(ops.size()) - last_metrics.successful_ops;
        update_adaptive_threshold(host_table, device_table, last_metrics);

        pred.record(last_metrics.tier2_load_factor);
        TieredSingleTable t2 = copy_single_table(host_table.tier2);
        double resize_slope = pred.computeSlope();
        int resize_until = pred.batchesUntilThreshold(last_metrics.tier2_load_factor,
                                                      config.tier2_predict_threshold);
        std::string resize_reason = resize_trigger_reason(config, pred, last_metrics);
        uint64_t resize_amount = choose_resize_amount(config, pred, last_metrics, t2.num_buckets);
        uint64_t resize_event = resize_amount > 0 ? 1 : 0;
        if (resize_amount > 0) {
            bool resized =
                tier2_rehash_grow(host_table, device_table,
                                   static_cast<size_t>(resize_amount),
                                   !config.adaptive_resize);
            if (!resized) {
                resize_event = 0;
                resize_amount = 0;
            }
            if (resized && last_metrics.stash_used > 0) {
                drain_stash_to_tier2(host_table, device_table);
            }
            if (resized) {
                last_metrics.resize_events++;
                last_metrics.tier2_resize_amount += resize_amount;
                TieredHiveMetrics post_control_metrics = collect_metrics(host_table);
                copy_table_state_metrics(last_metrics, post_control_metrics);
            }
        }

        append_metrics_row(config.metrics_csv, iter, last_metrics, resize_event, resize_amount,
                           resize_slope, resize_until,
                           resize_event ? resize_reason : "none");
    }

    CUDA_CHECK(cudaFree(d_ops));
    CUDA_CHECK(cudaFree(d_results));
    #if BREAKDOWN_INSERT
    print_insert_breakdown("last iteration", d_breakdown, ops.size());
    CUDA_CHECK(cudaFree(d_breakdown));
    #endif
    tiered_hive_destroy(host_table, device_table);
    return last_metrics;
}

TieredHiveMetrics tiered_hive_run_after_prefill(
    const std::vector<Operation>& prefill_ops,
    const std::vector<Operation>& workload_ops,
    const TieredHiveRunConfig& config)
{
    generateLookupTables();

    TieredHiveTable host_table{};
    TieredHiveTable* device_table = nullptr;
    tiered_hive_create(host_table, &device_table, config.tier1_buckets,
                       config.tier2_buckets);
    apply_runtime_hints(host_table, device_table, config);

    Operation* d_prefill_ops = nullptr;
    Operation* d_workload_ops = nullptr;
    uint64_t* d_results = nullptr;
    #if BREAKDOWN_INSERT
    InsertBreakdown* d_breakdown = nullptr;
    InsertBreakdown* d_prefill_breakdown = nullptr;
    #endif
    size_t max_ops = std::max(prefill_ops.size(), workload_ops.size());

    CUDA_CHECK(cudaMalloc(&d_prefill_ops, sizeof(Operation) * prefill_ops.size()));
    CUDA_CHECK(cudaMalloc(&d_workload_ops, sizeof(Operation) * workload_ops.size()));
    CUDA_CHECK(cudaMalloc(&d_results, sizeof(uint64_t) * max_ops));
    #if BREAKDOWN_INSERT
    CUDA_CHECK(cudaMalloc(&d_breakdown, sizeof(InsertBreakdown) * workload_ops.size()));
    CUDA_CHECK(cudaMalloc(&d_prefill_breakdown, sizeof(InsertBreakdown) * prefill_ops.size()));
    CUDA_CHECK(cudaMemset(d_breakdown, 0, sizeof(InsertBreakdown) * workload_ops.size()));
    CUDA_CHECK(cudaMemset(d_prefill_breakdown, 0, sizeof(InsertBreakdown) * prefill_ops.size()));
    #endif
    CUDA_CHECK(cudaMemcpy(d_prefill_ops, prefill_ops.data(),
                          sizeof(Operation) * prefill_ops.size(),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_workload_ops, workload_ops.data(),
                          sizeof(Operation) * workload_ops.size(),
                          cudaMemcpyHostToDevice));

    const size_t tiles_per_block = config.threads_per_block / TILE_SIZE;
    const int prefill_blocks =
        static_cast<int>((prefill_ops.size() + tiles_per_block - 1) / tiles_per_block);
    const int workload_blocks =
        static_cast<int>((workload_ops.size() + tiles_per_block - 1) / tiles_per_block);

    CUDA_CHECK(cudaMemset(d_results, 0, sizeof(uint64_t) * max_ops));
    if (!prefill_ops.empty()) {
#if BATCH_PROMOTION_ENABLED
        tiered_hive_mixed_kernel_batched<Default2HashPolicy, Tier2HashPolicy>
            <<<prefill_blocks, static_cast<int>(config.threads_per_block)>>>(device_table,
                                                                             d_prefill_ops,
                                                                             prefill_ops.size(),
                                                                             d_results);
#else
        tiered_hive_mixed_kernel<Default2HashPolicy, Tier2HashPolicy>
            <<<prefill_blocks, static_cast<int>(config.threads_per_block)>>>(device_table,
                                                                             d_prefill_ops,
                                                                             prefill_ops.size(),
                                                                             d_results
                                                                             #if BREAKDOWN_INSERT
                                                                             , d_prefill_breakdown
                                                                             #endif
            );
#endif
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    PredictiveResizeState pred;
    for (int control_iter = 0; control_iter < 4; ++control_iter) {
        TieredHiveMetrics control_metrics = collect_metrics(host_table);
        update_adaptive_threshold(host_table, device_table, control_metrics);
        pred.record(control_metrics.tier2_load_factor);
        TieredSingleTable t2 = copy_single_table(host_table.tier2);
        uint64_t resize_amount = choose_resize_amount(config, pred, control_metrics,
                                                       t2.num_buckets);
        if (resize_amount == 0) break;
        bool resized =
            tier2_rehash_grow(host_table, device_table, static_cast<size_t>(resize_amount),
                               !config.adaptive_resize);
        if (!resized) break;
        if (control_metrics.stash_used > 0) {
            drain_stash_to_tier2(host_table, device_table);
        }
    }

    append_metrics_header_if_needed(config.metrics_csv);

    TieredHiveMetrics last_metrics;
    CoarseGrainedGPUTimer timer;
    for (size_t iter = 0; iter < config.num_iterations; ++iter) {
        CUDA_CHECK(cudaMemset(d_results, 0, sizeof(uint64_t) * workload_ops.size()));
        #if BREAKDOWN_INSERT
        CUDA_CHECK(cudaMemset(d_breakdown, 0, sizeof(InsertBreakdown) * workload_ops.size()));
        #endif
        reset_runtime_counters(host_table);
        timer.start();
#if BATCH_PROMOTION_ENABLED
        tiered_hive_mixed_kernel_batched<Default2HashPolicy, Tier2HashPolicy>
            <<<workload_blocks, static_cast<int>(config.threads_per_block)>>>(device_table,
                                                                              d_workload_ops,
                                                                              workload_ops.size(),
                                                                              d_results);
#else
        tiered_hive_mixed_kernel<Default2HashPolicy, Tier2HashPolicy>
            <<<workload_blocks, static_cast<int>(config.threads_per_block)>>>(device_table,
                                                                              d_workload_ops,
                                                                              workload_ops.size(),
                                                                              d_results
                                                                              #if BREAKDOWN_INSERT
                                                                              , d_breakdown
                                                                              #endif
            );
#endif
        timer.stop();
        CUDA_CHECK(cudaGetLastError());

        std::vector<uint64_t> results(workload_ops.size());
        CUDA_CHECK(cudaMemcpy(results.data(), d_results, sizeof(uint64_t) * workload_ops.size(),
                              cudaMemcpyDeviceToHost));

        last_metrics = collect_metrics(host_table);
        last_metrics.elapsed_ms = timer.getElapsedTime();
        last_metrics.throughput_mops =
            (static_cast<double>(workload_ops.size()) / (last_metrics.elapsed_ms / 1000.0)) / 1e6;
        last_metrics.successful_ops = count_successes(results);
        last_metrics.failed_ops =
            static_cast<uint64_t>(workload_ops.size()) - last_metrics.successful_ops;
        update_adaptive_threshold(host_table, device_table, last_metrics);

        append_metrics_row(config.metrics_csv, iter, last_metrics, 0, 0);
    }

#if VERIFY_DUPLICATES
    verify_duplicate_keys(host_table, last_metrics);
#endif

    CUDA_CHECK(cudaFree(d_prefill_ops));
    CUDA_CHECK(cudaFree(d_workload_ops));
    CUDA_CHECK(cudaFree(d_results));
    #if BREAKDOWN_INSERT
    print_insert_breakdown("last timed workload iteration", d_breakdown, workload_ops.size());
    CUDA_CHECK(cudaFree(d_prefill_breakdown));
    CUDA_CHECK(cudaFree(d_breakdown));
    #endif
    tiered_hive_destroy(host_table, device_table);
    return last_metrics;
}

TieredHiveMetrics tiered_hive_run_lookup_after_prefill(
    const std::vector<Operation>& prefill_ops,
    const std::vector<Operation>& lookup_ops,
    const TieredHiveRunConfig& config)
{
    return tiered_hive_run_after_prefill(prefill_ops, lookup_ops, config);
}

TieredHiveMetrics tiered_hive_run_insert_growth(
    size_t prefill_records,
    size_t batch_ops,
    size_t num_batches,
    uint64_t first_key,
    const TieredHiveRunConfig& config)
{
    generateLookupTables();

    TieredHiveTable host_table{};
    TieredHiveTable* device_table = nullptr;
    tiered_hive_create(host_table, &device_table, config.tier1_buckets,
                       config.tier2_buckets);
    apply_runtime_hints(host_table, device_table, config);

    const size_t max_batch_ops = std::max<size_t>(batch_ops, 1);
    Operation* d_ops = nullptr;
    uint64_t* d_results = nullptr;
    #if BREAKDOWN_INSERT
    InsertBreakdown* d_breakdown = nullptr;
    #endif
    CUDA_CHECK(cudaMalloc(&d_ops, sizeof(Operation) * max_batch_ops));
    CUDA_CHECK(cudaMalloc(&d_results, sizeof(uint64_t) * max_batch_ops));
    #if BREAKDOWN_INSERT
    CUDA_CHECK(cudaMalloc(&d_breakdown, sizeof(InsertBreakdown) * max_batch_ops));
    CUDA_CHECK(cudaMemset(d_breakdown, 0, sizeof(InsertBreakdown) * max_batch_ops));
    #endif

    append_metrics_header_if_needed(config.metrics_csv);

    std::vector<Operation> host_ops;
    host_ops.reserve(max_batch_ops);
    std::vector<uint64_t> results(max_batch_ops);
    PredictiveResizeState pred;
    TieredHiveMetrics last_metrics;
    CoarseGrainedGPUTimer timer;
    const size_t tiles_per_block = config.threads_per_block / TILE_SIZE;
    uint64_t next_key = first_key;

    auto run_batch = [&](size_t count, bool timed, size_t iter) {
        fill_insert_range(host_ops, next_key, count);
        next_key += count;

        CUDA_CHECK(cudaMemcpy(d_ops, host_ops.data(), sizeof(Operation) * count,
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_results, 0, sizeof(uint64_t) * count));
        #if BREAKDOWN_INSERT
        CUDA_CHECK(cudaMemset(d_breakdown, 0, sizeof(InsertBreakdown) * count));
        #endif
        reset_runtime_counters(host_table);

        const int blocks =
            static_cast<int>((count + tiles_per_block - 1) / tiles_per_block);
        if (timed) {
            timer.start();
        }
#if BATCH_PROMOTION_ENABLED
        tiered_hive_mixed_kernel_batched<Default2HashPolicy, Tier2HashPolicy>
            <<<blocks, static_cast<int>(config.threads_per_block)>>>(device_table,
                                                                     d_ops,
                                                                     count,
                                                                     d_results);
#else
        tiered_hive_mixed_kernel<Default2HashPolicy, Tier2HashPolicy>
            <<<blocks, static_cast<int>(config.threads_per_block)>>>(device_table,
                                                                     d_ops,
                                                                     count,
                                                                     d_results
                                                                     #if BREAKDOWN_INSERT
                                                                     , d_breakdown
                                                                     #endif
            );
#endif
        if (timed) {
            timer.stop();
        } else {
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaMemcpy(results.data(), d_results, sizeof(uint64_t) * count,
                              cudaMemcpyDeviceToHost));

        last_metrics = collect_metrics(host_table);
        last_metrics.elapsed_ms = timed ? timer.getElapsedTime() : 0.0;
        last_metrics.throughput_mops =
            timed && last_metrics.elapsed_ms > 0.0
                ? (static_cast<double>(count) / (last_metrics.elapsed_ms / 1000.0)) / 1e6
                : 0.0;
        last_metrics.successful_ops = count_successes(
            std::vector<uint64_t>(results.begin(), results.begin() + count));
        last_metrics.failed_ops = static_cast<uint64_t>(count) - last_metrics.successful_ops;
        update_adaptive_threshold(host_table, device_table, last_metrics);

        pred.record(last_metrics.tier2_load_factor);
        TieredSingleTable t2 = copy_single_table(host_table.tier2);
        double resize_slope = pred.computeSlope();
        int resize_until = pred.batchesUntilThreshold(last_metrics.tier2_load_factor,
                                                      config.tier2_predict_threshold);
        std::string resize_reason = resize_trigger_reason(config, pred, last_metrics);
        uint64_t resize_amount = choose_resize_amount(config, pred, last_metrics, t2.num_buckets);
        uint64_t resize_event = resize_amount > 0 ? 1 : 0;
        if (resize_amount > 0) {
            bool resized =
                tier2_rehash_grow(host_table, device_table,
                                   static_cast<size_t>(resize_amount),
                                   !config.adaptive_resize);
            if (!resized) {
                resize_event = 0;
                resize_amount = 0;
            }
            if (resized && last_metrics.stash_used > 0) {
                drain_stash_to_tier2(host_table, device_table);
            }
            if (resized) {
                last_metrics.resize_events++;
                last_metrics.tier2_resize_amount += resize_amount;
                TieredHiveMetrics post_control_metrics = collect_metrics(host_table);
                copy_table_state_metrics(last_metrics, post_control_metrics);
            }
        }

        if (timed) {
            append_metrics_row(config.metrics_csv, iter, last_metrics, resize_event, resize_amount,
                               resize_slope, resize_until,
                               resize_event ? resize_reason : "none");
        }
    };

    size_t remaining_prefill = prefill_records;
    while (remaining_prefill > 0) {
        size_t count = std::min(batch_ops, remaining_prefill);
        run_batch(count, false, 0);
        remaining_prefill -= count;
    }

    for (size_t batch = 0; batch < num_batches; ++batch) {
        run_batch(batch_ops, true, batch);
    }

    CUDA_CHECK(cudaFree(d_ops));
    CUDA_CHECK(cudaFree(d_results));
    #if BREAKDOWN_INSERT
    print_insert_breakdown("last growth batch", d_breakdown, max_batch_ops);
    CUDA_CHECK(cudaFree(d_breakdown));
    #endif
    tiered_hive_destroy(host_table, device_table);
    return last_metrics;
}
