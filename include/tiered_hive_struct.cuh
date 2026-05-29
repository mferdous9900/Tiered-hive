#pragma once
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <cstdint>
#include <cstddef>
#include <iostream>

#include "cuda_helper.cuh"
#include "utils.h"

// ============================================================================
// Compile-time configuration
// ============================================================================

#ifndef TIERED_BUCKET_SLOTS
#define TIERED_BUCKET_SLOTS 8   // 8 KV pairs per bucket = 64 bytes payload
#endif

#ifndef BREAKDOWN_INSERT
#define BREAKDOWN_INSERT 0
#endif

#ifndef DYNAMIC_RESIZE
#define DYNAMIC_RESIZE 0
#endif

#ifndef STASH_RESIZE
#define STASH_RESIZE 0
#endif

#ifndef PREDICTIVE_RESIZE
#define PREDICTIVE_RESIZE 0
#endif

#ifndef ADAPTIVE_RESIZE
#define ADAPTIVE_RESIZE 0
#endif

#ifndef ADAPTIVE_THRESHOLD_ENABLED
#define ADAPTIVE_THRESHOLD_ENABLED 0
#endif

#ifndef BATCH_PROMOTION_ENABLED
#define BATCH_PROMOTION_ENABLED 0
#endif

#ifndef TIERED_USE_VECTORIZED_SCAN
#define TIERED_USE_VECTORIZED_SCAN 1
#endif

#ifndef TIERED_USE_EARLY_UPDATE_EXIT
#define TIERED_USE_EARLY_UPDATE_EXIT 1
#endif

#ifndef FILTER_STATS_ENABLED
#define FILTER_STATS_ENABLED 0
#endif

#ifndef FILTER_DISABLED
#define FILTER_DISABLED 0
#endif

#ifndef INSERT_COUNTERS_ENABLED
#define INSERT_COUNTERS_ENABLED 0
#endif

#ifndef BLOOM_FILTER_LAYOUT
#define BLOOM_FILTER_LAYOUT 0
#endif

#ifndef TIER2_LINEAR_PROBE_BUCKETS
#define TIER2_LINEAR_PROBE_BUCKETS 4
#endif

#ifndef TIERED_USE_FINGERPRINTS
#define TIERED_USE_FINGERPRINTS 0
#endif

#ifndef HOT_BUCKET_THRESHOLD
#define HOT_BUCKET_THRESHOLD 6
#endif

#define TILE_SIZE 4  // Threads per cooperative tile (sub-warp)

#define STASH_ENABLED 1

// ============================================================================
// freeMask Bit Layout
// ============================================================================
// Bits  0–7:   slot occupancy (1=free, 0=occupied) — same as Hive
// Bits  8–29:  compact Tier-2 membership metadata
//               default: 11 x 2-bit saturating counters
//               BLOOM_FILTER_LAYOUT=1: 4-bit count + 18-bit Bloom filter
// Bit   30:    tier-redirect flag (1 = this bucket has promoted keys to T2)
// Bit   31:    stash flag (1 = this bucket has entries in stash)

static constexpr uint32_t TIER_REDIRECT_BIT = (1u << 30);
static constexpr uint32_t STASH_FLAG_BIT    = (1u << 31);
static constexpr uint32_t METADATA_BITS     = TIER_REDIRECT_BIT | STASH_FLAG_BIT;
static constexpr uint32_t SLOT_MASK         =
    (TIERED_BUCKET_SLOTS < 32) ? ((1u << TIERED_BUCKET_SLOTS) - 1u)
                               : 0xFFFFFFFFu;
static constexpr uint32_t T2_FILTER_SHIFT   = TIERED_BUCKET_SLOTS;
static constexpr uint32_t T2_FILTER_BITS    = 30u - T2_FILTER_SHIFT;
static constexpr uint32_t T2_FILTER_MASK    =
    ((1u << T2_FILTER_BITS) - 1u) << T2_FILTER_SHIFT;
static constexpr uint32_t T2_FILTER_COUNTER_BITS = 2u;
static constexpr uint32_t T2_FILTER_NUM_COUNTERS =
    T2_FILTER_BITS / T2_FILTER_COUNTER_BITS;
static_assert(TIERED_BUCKET_SLOTS < 30,
              "TieredHive needs freeMask bits above the slot mask for metadata");
static_assert(T2_FILTER_BITS >= T2_FILTER_COUNTER_BITS,
              "TieredHive needs at least one T2 filter counter");

#if BLOOM_FILTER_LAYOUT
static constexpr uint32_t T2_COUNT_SHIFT = TIERED_BUCKET_SLOTS;
static constexpr uint32_t T2_COUNT_BITS  = 4u;
static constexpr uint32_t T2_COUNT_MAX   = (1u << T2_COUNT_BITS) - 1u;
static constexpr uint32_t T2_COUNT_MASK  = T2_COUNT_MAX << T2_COUNT_SHIFT;
static constexpr uint32_t BLOOM_SHIFT    = T2_COUNT_SHIFT + T2_COUNT_BITS;
static constexpr uint32_t BLOOM_BITS     = 30u - BLOOM_SHIFT;
static constexpr uint32_t BLOOM_MASK     = ((1u << BLOOM_BITS) - 1u) << BLOOM_SHIFT;
static constexpr uint32_t OVERFLOW_CLEAR_MASK =
    ~(T2_COUNT_MASK | BLOOM_MASK | TIER_REDIRECT_BIT);
static_assert(BLOOM_BITS == 18u, "Expected 18-bit Bloom filter metadata");
#endif

// Pressure threshold: if occupancy >= this, mark bucket as hot.
// Default promotes when 6 of 8 slots are occupied, so T2 intervenes before
// full-bucket cuckoo/stash pressure.
static constexpr int HOT_BUCKET_THRESHOLD_VAL = HOT_BUCKET_THRESHOLD;

struct FilterStats {
    unsigned long long filter_checks = 0;
    unsigned long long filter_passed = 0;
    unsigned long long filter_rejected = 0;
    unsigned long long filter_true_pos = 0;
    unsigned long long filter_false_pos = 0;
};

struct InsertPathCounters {
    unsigned long long replaced_t1 = 0;
    unsigned long long claimed_t1 = 0;
    unsigned long long promoted_t2 = 0;
    unsigned long long updated_t2 = 0;
    unsigned long long cuckoo_t2 = 0;
    unsigned long long stashed = 0;
    unsigned long long failed = 0;
    unsigned long long t2_claim_direct = 0;
    unsigned long long t2_linear_probe_steps = 0;
    unsigned long long t2_cuckoo_kicks = 0;
    unsigned long long bloom_insert_cas_retries = 0;
    unsigned long long bloom_delete_cas_retries = 0;
    unsigned long long t2_count_saturated_events = 0;
};

#ifdef __CUDACC__
__device__ __forceinline__ void tiered_counter_add(unsigned long long* counter,
                                                   unsigned long long value) {
    if (counter == nullptr) return;
    cuda::atomic_ref<unsigned long long, cuda::thread_scope_device>(*counter)
        .fetch_add(value, cuda::memory_order_relaxed);
}

__device__ __forceinline__ uint32_t tier2_filter_hash(uint32_t key) {
    uint32_t h = key;
    h ^= h >> 16;
    h *= 0x7feb352dU;
    h ^= h >> 15;
    h *= 0x846ca68bU;
    h ^= h >> 16;
    return h;
}

__device__ __forceinline__ uint32_t tier2_filter_counter_idx(uint32_t key) {
    return tier2_filter_hash(key) % T2_FILTER_NUM_COUNTERS;
}

#if BLOOM_FILTER_LAYOUT
__device__ __forceinline__ uint32_t bloom_hash_0(uint32_t key) {
    uint32_t h = key;
    h ^= h >> 16;
    h *= 0x7feb352dU;
    h ^= h >> 15;
    return h % BLOOM_BITS;
}

__device__ __forceinline__ uint32_t bloom_hash_1(uint32_t key) {
    uint32_t h = key;
    h ^= h >> 16;
    h *= 0x846ca68bU;
    h ^= h >> 13;
    h *= 0x9e3779b1U;
    h ^= h >> 16;
    return h % BLOOM_BITS;
}

__device__ __forceinline__ uint32_t bloom_bits_for_key(uint32_t key) {
    return (1u << (BLOOM_SHIFT + bloom_hash_0(key))) |
           (1u << (BLOOM_SHIFT + bloom_hash_1(key)));
}

__device__ __forceinline__ uint32_t bloom_t2_count(uint32_t freeMask_val) {
    return (freeMask_val & T2_COUNT_MASK) >> T2_COUNT_SHIFT;
}

__device__ __forceinline__ bool bloom_count_is_saturated(uint32_t freeMask_val) {
    return bloom_t2_count(freeMask_val) >= T2_COUNT_MAX;
}
#endif

__device__ __forceinline__ bool tier2_filter_maybe_present(uint32_t freeMask_val,
                                                           uint32_t key) {
#if FILTER_DISABLED
    // Read-path ablation only: insert/delete still maintain filter metadata so
    // this build isolates the value of skipping unnecessary T2 probes.
    (void)freeMask_val;
    (void)key;
    return true;
#elif BLOOM_FILTER_LAYOUT
    uint32_t bloom_bits = bloom_bits_for_key(key);
    return (freeMask_val & bloom_bits) == bloom_bits;
#else
    uint32_t idx = tier2_filter_counter_idx(key);
    uint32_t shift = T2_FILTER_SHIFT + (idx * T2_FILTER_COUNTER_BITS);
    return ((freeMask_val >> shift) & 3u) != 0u;
#endif
}

__device__ __forceinline__ bool tier2_filter_region_empty(uint32_t freeMask_val) {
#if BLOOM_FILTER_LAYOUT
    return bloom_t2_count(freeMask_val) == 0u;
#else
    return (freeMask_val & T2_FILTER_MASK) == 0u;
#endif
}

__device__ __forceinline__ void tier2_filter_increment(uint32_t* freeMask_ptr,
                                                       uint32_t key,
                                                       InsertPathCounters* counters = nullptr) {
#if BLOOM_FILTER_LAYOUT
    uint32_t bloom_bits = bloom_bits_for_key(key);
    auto mask_ref = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(*freeMask_ptr);
    uint32_t old_mask = mask_ref.load(cuda::memory_order_acquire);
    while (true) {
        uint32_t count = bloom_t2_count(old_mask);
        bool saturated = count >= T2_COUNT_MAX;
        uint32_t new_mask = old_mask | bloom_bits | TIER_REDIRECT_BIT;
        if (!saturated) {
            new_mask = (new_mask & ~T2_COUNT_MASK) |
                       ((count + 1u) << T2_COUNT_SHIFT);
        }

        if (mask_ref.compare_exchange_weak(old_mask, new_mask,
                                           cuda::memory_order_acq_rel,
                                           cuda::memory_order_acquire)) {
            if (saturated && counters != nullptr) {
                tiered_counter_add(&counters->t2_count_saturated_events, 1ull);
            }
            return;
        }
        if (counters != nullptr) {
            tiered_counter_add(&counters->bloom_insert_cas_retries, 1ull);
        }
    }
#else
    (void)counters;
    uint32_t idx = tier2_filter_counter_idx(key);
    uint32_t shift = T2_FILTER_SHIFT + (idx * T2_FILTER_COUNTER_BITS);
    uint32_t counter_mask = 3u << shift;

    auto mask_ref = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(*freeMask_ptr);
    uint32_t old_mask = mask_ref.load(cuda::memory_order_acquire);
    while (true) {
        uint32_t counter = (old_mask >> shift) & 3u;
        if (counter == 3u) return;
        uint32_t new_mask = (old_mask & ~counter_mask) | ((counter + 1u) << shift);
        if (mask_ref.compare_exchange_weak(old_mask, new_mask,
                                           cuda::memory_order_acq_rel,
                                           cuda::memory_order_acquire)) {
            return;
        }
    }
#endif
}

__device__ __forceinline__ void tier2_filter_decrement(uint32_t* freeMask_ptr,
                                                       uint32_t key,
                                                       InsertPathCounters* counters = nullptr) {
#if BLOOM_FILTER_LAYOUT
    (void)key;
    auto mask_ref = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(*freeMask_ptr);
    uint32_t old_mask = mask_ref.load(cuda::memory_order_acquire);
    while (true) {
        uint32_t count = bloom_t2_count(old_mask);
        if (count == 0u) return;
        if (count >= T2_COUNT_MAX) {
            if (counters != nullptr) {
                tiered_counter_add(&counters->t2_count_saturated_events, 1ull);
            }
            return;
        }

        uint32_t new_count = count - 1u;
        uint32_t new_mask = 0;
        if (new_count == 0u) {
            new_mask = old_mask & OVERFLOW_CLEAR_MASK;
        } else {
            new_mask = (old_mask & ~T2_COUNT_MASK) |
                       (new_count << T2_COUNT_SHIFT);
        }

        if (mask_ref.compare_exchange_weak(old_mask, new_mask,
                                           cuda::memory_order_acq_rel,
                                           cuda::memory_order_acquire)) {
            return;
        }
        if (counters != nullptr) {
            tiered_counter_add(&counters->bloom_delete_cas_retries, 1ull);
        }
    }
#else
    (void)counters;
    // Successful T2 inserts increment exactly once, successful T2 deletes
    // decrement exactly once, and saturated counters stay sticky at 3. That
    // keeps the filter one-sided: it may preserve redirects too long, but it
    // must not clear the last possible T2 path for a live key. Under sustained
    // churn, saturated buckets can therefore become sticky and pay extra
    // filter/T2 checks even after their live overflow set shrinks.
    uint32_t idx = tier2_filter_counter_idx(key);
    uint32_t shift = T2_FILTER_SHIFT + (idx * T2_FILTER_COUNTER_BITS);
    uint32_t counter_mask = 3u << shift;

    auto mask_ref = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(*freeMask_ptr);
    uint32_t old_mask = mask_ref.load(cuda::memory_order_acquire);
    while (true) {
        uint32_t counter = (old_mask >> shift) & 3u;
        if (counter == 0u || counter == 3u) return;
        uint32_t new_mask = (old_mask & ~counter_mask) | ((counter - 1u) << shift);
        if (mask_ref.compare_exchange_weak(old_mask, new_mask,
                                           cuda::memory_order_acq_rel,
                                           cuda::memory_order_acquire)) {
            return;
        }
    }
#endif
}

__device__ __forceinline__ uint8_t tiered_fingerprint_tag(uint32_t key) {
    uint32_t h = tier2_filter_hash(key ^ 0xa5a5a5a5U);
    uint8_t tag = static_cast<uint8_t>(h & 0xffu);
    return tag == 0 ? 1 : tag;
}
#endif

struct TieredRecentWindow {
    kv_type* entries = nullptr;
    size_t capacity = 0;
    uint32_t key_threshold = 0;
    bool prefer_t2_first = false;
    bool route_to_t2 = false;
    bool use_window = false;
};

// ============================================================================
// Bucket Body — 128-byte aligned for GPU cache line
// ============================================================================

template <typename KVType, size_t SLOTS>
struct __align__(128) TieredBucketBody {
    alignas(sizeof(KVType)) KVType kv[SLOTS];
};

// ============================================================================
// Single-Tier Table (used for both T1 and T2)
// ============================================================================
// SoA layout: buckets array + separate freeMask + separate lock arrays.
// Identical structure for both tiers — same warp-cooperative access pattern.

struct TieredSingleTable {
    static constexpr size_t SLOTS = TIERED_BUCKET_SLOTS;

    // Bucket payload array
    TieredBucketBody<kv_type, TIERED_BUCKET_SLOTS>* buckets;  // [num_buckets]

    // Per-bucket metadata (SoA)
    uint32_t* freeMask;   // slot bits + T2 filter + redirect/stash flags
    uint32_t* lock;       // Per-bucket lock (only for cuckoo slow path)
    uint64_t* fingerprints = nullptr;  // Optional 8 x 8-bit tags per bucket

    // Sizing
    size_t num_buckets;
    size_t max_num_buckets;

    // Cuckoo eviction budget (only used in T2)
    size_t max_evictions = 8;

    // Linear hashing state (for T2 growth)
    uint32_t index_mask;
    uint32_t split_ptr;

    // ── Device-side accessors ──────────────────────────────────────────

#ifdef __CUDACC__
    __device__ __forceinline__ uint32_t* getFreeMask(size_t bucket_idx) const {
        return &freeMask[bucket_idx];
    }

    __device__ __forceinline__ uint32_t* getLock(size_t bucket_idx) const {
        return &lock[bucket_idx];
    }

    __device__ __forceinline__ kv_type* loadKV(size_t bucket_idx,
                                                size_t slot_idx) const {
        return &buckets[bucket_idx].kv[slot_idx];
    }

    __device__ __forceinline__ uint64_t* getFingerprints(size_t bucket_idx) const {
        return fingerprints == nullptr ? nullptr : &fingerprints[bucket_idx];
    }

    __device__ __forceinline__ void lockBucket(size_t bucket_idx) const {
        auto atomic_lock = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(
            lock[bucket_idx]);
        unsigned backoff = 1u;
        while (atomic_lock.exchange(1u, cuda::memory_order_acquire) != 0u) {
#if defined(__CUDA_ARCH__)
            for (unsigned i = 0; i < backoff; ++i) __nanosleep(1);
#else
            for (volatile unsigned i = 0; i < backoff; ++i) {}
#endif
            backoff = (backoff < 1024u) ? (backoff << 1) : 1024u;
        }
    }

    __device__ __forceinline__ void unlockBucket(size_t bucket_idx) const {
        auto atomic_lock = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(
            lock[bucket_idx]);
        atomic_lock.store(0u, cuda::memory_order_release);
    }
#endif  // __CUDACC__
};

// ============================================================================
// Overflow Stash Bucket (last-resort overflow, same design as Hive)
// ============================================================================

template <typename KVType, size_t N = 8>
struct __align__(128) TieredOverflowStashBucket {
    static constexpr size_t SLOTS = N;
    alignas(sizeof(KVType)) KVType kv[SLOTS];  // EMPTY_KV = 0 means empty
    int count;                                   // Atomic allocation counter
};

// ============================================================================
// TieredHiveTable — The main two-tier structure
// ============================================================================
// This is the top-level struct passed to kernels.
// It holds pointers to both tiers and the stash.

struct TieredHiveTable {
    TieredSingleTable* tier1;   // Device pointer to Tier 1 table
    TieredSingleTable* tier2;   // Device pointer to Tier 2 table

    TieredOverflowStashBucket<kv_type>* stash;  // Device pointer to stash
    TieredRecentWindow* recent = nullptr;       // Optional YCSB-D/latest-key wrapper
    FilterStats* filter_stats = nullptr;
    InsertPathCounters* insert_counters = nullptr;

    // Host-side copies for kernel launch sizing
    size_t tier1_num_buckets;
    size_t tier2_num_buckets;
    size_t stash_num_buckets;   // = tier1_num_buckets (one stash bucket per T1 bucket)
    int runtime_hot_threshold = HOT_BUCKET_THRESHOLD_VAL;
};

// ============================================================================
// Insert Breakdown (5 stages for TieredHive)
// ============================================================================

struct InsertBreakdown {
    double stageA;  // Replace in T1
    double stageB;  // Claim in T1
    double stageC;  // Promote to T2  (NEW)
    double stageD;  // Cuckoo in T2
    double stageE;  // Stash fallback

    __host__ __device__ InsertBreakdown()
        : stageA(0), stageB(0), stageC(0), stageD(0), stageE(0) {}
};

// ============================================================================
// Predictive Resize State (host-side, for trajectory tracking)
// ============================================================================

struct PredictiveResizeState {
    static constexpr int HISTORY_SIZE = 8;

    double t2_fill_history[HISTORY_SIZE] = {0};
    int    history_count  = 0;
    int    history_idx    = 0;  // Ring buffer write position

    // Record a new T2 fill ratio observation
    void record(double fill_ratio) {
        t2_fill_history[history_idx] = fill_ratio;
        history_idx = (history_idx + 1) % HISTORY_SIZE;
        if (history_count < HISTORY_SIZE) history_count++;
    }

    // Compute simple linear slope of fill ratio over recent history
    // Returns fill-ratio-per-batch growth rate
    double computeSlope() const {
        if (history_count < 2) return 0.0;

        int n = history_count;
        double sum_x = 0, sum_y = 0, sum_xy = 0, sum_xx = 0;

        for (int i = 0; i < n; ++i) {
            int read_idx = (history_idx - n + i + HISTORY_SIZE) % HISTORY_SIZE;
            double x = static_cast<double>(i);
            double y = t2_fill_history[read_idx];
            sum_x  += x;
            sum_y  += y;
            sum_xy += x * y;
            sum_xx += x * x;
        }

        double denom = n * sum_xx - sum_x * sum_x;
        if (denom < 1e-12) return 0.0;
        return (n * sum_xy - sum_x * sum_y) / denom;
    }

    // Predict how many batches until T2 hits a danger threshold
    // Returns -1 if fill is decreasing or stable
    int batchesUntilThreshold(double current_fill, double threshold) const {
        double remaining = threshold - current_fill;
        if (remaining <= 0) return 0;  // Already past threshold
        double slope = computeSlope();
        if (slope <= 1e-6) return -1;  // Not growing
        return static_cast<int>(remaining / slope);
    }
};

// ============================================================================
// Device-side helper: valid slot mask
// ============================================================================

#ifdef __CUDACC__

template <typename TableType>
__device__ __forceinline__ uint32_t valid_slot_mask() {
    return (TableType::SLOTS < 32) ? ((1u << TableType::SLOTS) - 1u)
                                    : 0xFFFFFFFFu;
}

template <typename TableType>
__device__ __forceinline__ bool tiered_fingerprint_slot_maybe_matches(
    const TableType* table,
    uint32_t bucket_idx,
    int slot,
    uint32_t key)
{
#if TIERED_USE_FINGERPRINTS
    uint64_t* fp_ptr = table->getFingerprints(bucket_idx);
    if (fp_ptr == nullptr) return true;
    uint64_t tags = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(*fp_ptr)
                        .load(cuda::memory_order_acquire);
    uint8_t tag = static_cast<uint8_t>((tags >> (slot * 8)) & 0xffu);
    return tag == tiered_fingerprint_tag(key);
#else
    (void)table;
    (void)bucket_idx;
    (void)slot;
    (void)key;
    return true;
#endif
}

template <typename TableType>
__device__ __forceinline__ void tiered_fingerprint_set(
    const TableType* table,
    uint32_t bucket_idx,
    int slot,
    uint32_t key)
{
#if TIERED_USE_FINGERPRINTS
    uint64_t* fp_ptr = table->getFingerprints(bucket_idx);
    if (fp_ptr == nullptr) return;
    uint64_t shift = static_cast<uint64_t>(slot * 8);
    uint64_t byte_mask = 0xffull << shift;
    uint64_t tag_bits = static_cast<uint64_t>(tiered_fingerprint_tag(key)) << shift;
    auto fp_ref = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(*fp_ptr);
    uint64_t old_tags = fp_ref.load(cuda::memory_order_acquire);
    while (true) {
        uint64_t new_tags = (old_tags & ~byte_mask) | tag_bits;
        if (fp_ref.compare_exchange_weak(old_tags, new_tags,
                                         cuda::memory_order_acq_rel,
                                         cuda::memory_order_acquire)) {
            return;
        }
    }
#else
    (void)table;
    (void)bucket_idx;
    (void)slot;
    (void)key;
#endif
}

template <typename TableType>
__device__ __forceinline__ void tiered_fingerprint_clear(
    const TableType* table,
    uint32_t bucket_idx,
    int slot)
{
#if TIERED_USE_FINGERPRINTS
    uint64_t* fp_ptr = table->getFingerprints(bucket_idx);
    if (fp_ptr == nullptr) return;
    uint64_t byte_mask = 0xffull << static_cast<uint64_t>(slot * 8);
    cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(*fp_ptr)
        .fetch_and(~byte_mask, cuda::memory_order_release);
#else
    (void)table;
    (void)bucket_idx;
    (void)slot;
#endif
}

__device__ __forceinline__ bool recent_window_index(
    const TieredHiveTable* table,
    uint32_t key,
    size_t* index_out)
{
    if (table->recent == nullptr || !table->recent->use_window ||
        table->recent->entries == nullptr) {
        return false;
    }
    if (key <= table->recent->key_threshold) return false;
    size_t idx = static_cast<size_t>(key - table->recent->key_threshold - 1u);
    if (idx >= table->recent->capacity) return false;
    *index_out = idx;
    return true;
}

#endif  // __CUDACC__
