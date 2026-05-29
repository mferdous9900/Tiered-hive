#pragma once

#include <cooperative_groups.h>
#include <cuda/atomic>

#include "HashPolicies.cuh"
#include "cuda_helper.cuh"
#include "tiered_hive_struct.cuh"
#include "utils.h"

namespace cg = cooperative_groups;

enum class TieredInsertStatus : int {
    FAILED = 0,
    INSERTED_T1 = 1,
    INSERTED_T2 = 2,
    UPDATED_T1 = 3,
    UPDATED_T2 = 4,
    STASHED = 5
};

enum class Tier2InsertStatus : int {
    FAILED = 0,
    INSERTED = 1,
    UPDATED = 2,
    STASHED = 3
};

struct Tier2InsertResult {
    Tier2InsertStatus status = Tier2InsertStatus::FAILED;
    int probe_steps = 0;
    bool direct_claim = false;
};

template <typename TableType>
__device__ __forceinline__ uint32_t slot_mask_v() {
    return valid_slot_mask<TableType>();
}

template <typename TableType>
__device__ __forceinline__ bool table_scan_replace_bucket(
    TableType* table,
    uint32_t bucket_idx,
    uint32_t key,
    uint32_t value,
    cg::thread_block_tile<TILE_SIZE> tile)
{
    const int lane = tile.thread_rank();
    const uint64_t new_kv = packKV(key, value);

#if TIERED_USE_FINGERPRINTS
    bool matched = false;
    for (int slot = lane; slot < static_cast<int>(TableType::SLOTS); slot += TILE_SIZE) {
        if (!tiered_fingerprint_slot_maybe_matches(table, bucket_idx, slot, key)) {
            continue;
        }
        uint64_t old_kv = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(
            *table->loadKV(bucket_idx, slot)).load(cuda::memory_order_acquire);
        if (old_kv != EMPTY_KV && unpackKey(old_kv) == key) {
            cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(
                *table->loadKV(bucket_idx, slot)).store(new_kv,
                                                        cuda::memory_order_release);
            matched = true;
            break;
        }
    }

    return tile.any(matched);
#elif TIERED_USE_VECTORIZED_SCAN
    ulonglong2* bucket_vec = reinterpret_cast<ulonglong2*>(table->buckets[bucket_idx].kv);

    ulonglong2 two_kvs = load_two_kvs(bucket_vec, lane);
    bool match_x = (two_kvs.x != EMPTY_KV && unpackKey(two_kvs.x) == key);
    bool match_y = (two_kvs.y != EMPTY_KV && unpackKey(two_kvs.y) == key);
    unsigned match_mask = tile.ballot(match_x || match_y);

    if (match_mask != 0) {
        int winner_lane = __ffs(match_mask) - 1;
        if (lane == winner_lane) {
            int slot_offset = match_x ? 0 : 1;
            uint32_t target_slot = static_cast<uint32_t>(lane * 2 + slot_offset);
            cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(
                *table->loadKV(bucket_idx, target_slot)).store(new_kv,
                                                               cuda::memory_order_release);
        }
        return true;
    }

    return false;
#else
    bool matched = false;
    for (int slot = lane; slot < static_cast<int>(TableType::SLOTS); slot += TILE_SIZE) {
        uint64_t old_kv = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(
            *table->loadKV(bucket_idx, slot)).load(cuda::memory_order_acquire);
        if (old_kv != EMPTY_KV && unpackKey(old_kv) == key) {
            cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(
                *table->loadKV(bucket_idx, slot)).store(new_kv,
                                                        cuda::memory_order_release);
            matched = true;
            break;
        }
    }

    return tile.any(matched);
#endif
}

template <typename TableType, typename HashPolicy>
__device__ __forceinline__ bool table_scan_replace(
    TableType* table,
    uint32_t key,
    uint32_t value,
    cg::thread_block_tile<TILE_SIZE> tile)
{
    bool replaced = false;
    #pragma unroll
    for (int h = 0; h < HashPolicy::NumHashes; ++h) {
        uint32_t bucket = HashPolicy::get_bucket(h, key, table->num_buckets);
        bool hit = table_scan_replace_bucket(table, bucket, key, value, tile);
#if TIERED_USE_EARLY_UPDATE_EXIT
        if (hit) {
            return true;
        }
#else
        replaced = replaced || hit;
#endif
    }
    return replaced;
}

template <typename TableType>
__device__ __forceinline__ int claim_slot_cooperative(
    TableType* table,
    uint32_t bucket_idx,
    uint64_t kv,
    cg::thread_block_tile<TILE_SIZE> tile)
{
    const int lane = tile.thread_rank();

    uint32_t mask = 0;
    if (lane == 0) {
        auto mask_ref = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(
            *table->getFreeMask(bucket_idx));
        mask = mask_ref.load(cuda::memory_order_acquire);
    }
    mask = tile.shfl(mask, 0);

    uint32_t free_slots = mask & slot_mask_v<TableType>();
    if (free_slots == 0) return -1;

    int my_slot = -1;
    uint32_t remaining = free_slots;
    for (int i = 0; i <= lane && remaining != 0; ++i) {
        int slot = __ffs(remaining) - 1;
        if (i == lane) {
            my_slot = slot;
        }
        remaining &= remaining - 1u;
    }

    bool claimed = false;
    int claimed_slot = -1;
    if (my_slot >= 0) {
        uint32_t bit = 1u << my_slot;
        auto mask_ref = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(
            *table->getFreeMask(bucket_idx));
        uint32_t old_mask = mask_ref.fetch_and(~bit, cuda::memory_order_acq_rel);
        if ((old_mask & bit) != 0) {
            cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(
                *table->loadKV(bucket_idx, my_slot)).store(kv,
                                                           cuda::memory_order_release);
            tiered_fingerprint_set(table, bucket_idx, my_slot, unpackKey(kv));
            claimed = true;
            claimed_slot = my_slot;
        }
    }

    unsigned success_mask = tile.ballot(claimed);
    if (success_mask == 0) return -1;

    int winner_lane = __ffs(success_mask) - 1;
    if (claimed && lane != winner_lane) {
        uint32_t bit = 1u << claimed_slot;
        cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(
            *table->loadKV(bucket_idx, claimed_slot)).store(EMPTY_KV,
                                                            cuda::memory_order_release);
        tiered_fingerprint_clear(table, bucket_idx, claimed_slot);
        cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(
            *table->getFreeMask(bucket_idx)).fetch_or(bit, cuda::memory_order_release);
    }

    tile.sync();
    return tile.shfl(claimed_slot, winner_lane);
}

template <typename TableType, typename HashPolicy>
__device__ __forceinline__ bool table_insert_claim_only(
    TableType* table,
    uint32_t key,
    uint32_t value,
    cg::thread_block_tile<TILE_SIZE> tile)
{
    uint64_t kv = packKV(key, value);
    #pragma unroll
    for (int h = 0; h < HashPolicy::NumHashes; ++h) {
        uint32_t bucket = HashPolicy::get_bucket(h, key, table->num_buckets);
        if (claim_slot_cooperative(table, bucket, kv, tile) >= 0) {
            return true;
        }
    }
    return false;
}

template <typename T1Policy>
__device__ __forceinline__ bool tier1_has_redirect(
    TieredSingleTable* tier1,
    uint32_t key,
    cg::thread_block_tile<TILE_SIZE> tile)
{
    bool redirect = false;
    #pragma unroll
    for (int h = 0; h < T1Policy::NumHashes; ++h) {
        uint32_t bucket = T1Policy::get_bucket(h, key, tier1->num_buckets);
        uint32_t mask = 0;
        if (tile.thread_rank() == 0) {
            mask = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(
                *tier1->getFreeMask(bucket)).load(cuda::memory_order_acquire);
        }
        mask = tile.shfl(mask, 0);
        redirect = redirect || ((mask & TIER_REDIRECT_BIT) != 0);
    }
    return tile.any(redirect);
}

template <typename TableType>
__device__ __forceinline__ bool bucket_is_hot_or_redirected(
    TableType* table,
    uint32_t bucket_idx,
    cg::thread_block_tile<TILE_SIZE> tile,
    int hot_threshold = HOT_BUCKET_THRESHOLD_VAL)
{
    bool hot = false;
    if (tile.thread_rank() == 0) {
        auto mask_ref = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(
            *table->getFreeMask(bucket_idx));
        uint32_t mask = mask_ref.load(cuda::memory_order_acquire);
        if ((mask & TIER_REDIRECT_BIT) != 0) {
            hot = true;
        } else {
            uint32_t free_slots = mask & slot_mask_v<TableType>();
            int occupied = static_cast<int>(TableType::SLOTS) - __popc(free_slots);
            if (occupied >= hot_threshold) {
                mask_ref.fetch_or(TIER_REDIRECT_BIT, cuda::memory_order_release);
                hot = true;
            }
        }
    }
    return tile.shfl(hot, 0);
}

template <typename T1Policy>
__device__ __forceinline__ bool tier1_try_claim_or_mark_hot(
    TieredSingleTable* tier1,
    uint32_t key,
    uint32_t value,
    cg::thread_block_tile<TILE_SIZE> tile,
    bool& redirect_needed,
    int hot_threshold = HOT_BUCKET_THRESHOLD_VAL)
{
    uint64_t kv = packKV(key, value);
    bool inserted = false;
    redirect_needed = false;

    #pragma unroll
    for (int h = 0; h < T1Policy::NumHashes; ++h) {
        uint32_t bucket = T1Policy::get_bucket(h, key, tier1->num_buckets);
        if (bucket_is_hot_or_redirected(tier1, bucket, tile, hot_threshold)) {
            redirect_needed = true;
            continue;
        }
        if (claim_slot_cooperative(tier1, bucket, kv, tile) >= 0) {
            inserted = true;
            break;
        }
    }

    redirect_needed = tile.any(redirect_needed);
    return tile.any(inserted);
}

__device__ __forceinline__ bool push_to_tiered_stash(
    TieredHiveTable* table,
    uint32_t t1_bucket,
    uint64_t kv)
{
    if (t1_bucket >= table->stash_num_buckets) return false;

    auto count_ref = cuda::atomic_ref<int, cuda::thread_scope_device>(
        table->stash[t1_bucket].count);
    uint32_t key = unpackKey(kv);

    #pragma unroll
    for (int slot = 0; slot < static_cast<int>(TieredOverflowStashBucket<kv_type>::SLOTS);
         ++slot) {
        auto kv_ref = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(
            table->stash[t1_bucket].kv[slot]);
        uint64_t old_kv = kv_ref.load(cuda::memory_order_acquire);
        if (old_kv != EMPTY_KV && unpackKey(old_kv) == key) {
            kv_ref.store(kv, cuda::memory_order_release);
            auto mask_ref = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(
                *table->tier1->getFreeMask(t1_bucket));
            mask_ref.fetch_or(STASH_FLAG_BIT, cuda::memory_order_release);
            return true;
        }
    }

    #pragma unroll
    for (int slot = 0; slot < static_cast<int>(TieredOverflowStashBucket<kv_type>::SLOTS);
         ++slot) {
        auto kv_ref = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(
            table->stash[t1_bucket].kv[slot]);
        uint64_t expected = EMPTY_KV;
        if (kv_ref.compare_exchange_strong(expected, kv,
                                           cuda::memory_order_acq_rel,
                                           cuda::memory_order_acquire)) {
            count_ref.fetch_add(1, cuda::memory_order_acq_rel);
            auto mask_ref = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(
                *table->tier1->getFreeMask(t1_bucket));
            mask_ref.fetch_or(STASH_FLAG_BIT, cuda::memory_order_release);
            return true;
        }
    }

    return false;
}

template <typename T2Policy>
__device__ __forceinline__ bool tier2_linear_probe_replace(
    TieredSingleTable* tier2,
    uint32_t key,
    uint32_t value,
    cg::thread_block_tile<TILE_SIZE> tile)
{
    uint32_t start_bucket = T2Policy::get_bucket(0, key, tier2->num_buckets);
    #pragma unroll
    for (int probe = 0; probe < TIER2_LINEAR_PROBE_BUCKETS; ++probe) {
        uint32_t bucket =
            (start_bucket + static_cast<uint32_t>(probe)) %
            static_cast<uint32_t>(tier2->num_buckets);
        if (table_scan_replace_bucket(tier2, bucket, key, value, tile)) {
            return true;
        }
    }
    return false;
}

template <typename T2Policy>
__device__ __forceinline__ Tier2InsertResult tier2_linear_probe_insert(
    TieredSingleTable* tier2,
    uint32_t key,
    uint32_t value,
    cg::thread_block_tile<TILE_SIZE> tile)
{
    uint64_t kv = packKV(key, value);
    uint32_t start_bucket = T2Policy::get_bucket(0, key, tier2->num_buckets);

    #pragma unroll
    for (int probe = 0; probe < TIER2_LINEAR_PROBE_BUCKETS; ++probe) {
        uint32_t bucket =
            (start_bucket + static_cast<uint32_t>(probe)) %
            static_cast<uint32_t>(tier2->num_buckets);

        if (table_scan_replace_bucket(tier2, bucket, key, value, tile)) {
            return Tier2InsertResult{Tier2InsertStatus::UPDATED, probe + 1, false};
        }
        if (claim_slot_cooperative(tier2, bucket, kv, tile) >= 0) {
            return Tier2InsertResult{Tier2InsertStatus::INSERTED, probe + 1, probe == 0};
        }
    }
    return Tier2InsertResult{Tier2InsertStatus::FAILED, TIER2_LINEAR_PROBE_BUCKETS, false};
}

__device__ __forceinline__ void publish_tier2_membership(
    TieredHiveTable* table,
    uint32_t t1_bucket,
    uint32_t key,
    cg::thread_block_tile<TILE_SIZE> tile)
{
    // Insert/update writes the Tier-2 KV first. Publishing the filter and
    // redirect bit with release semantics gives lookup an acquire-visible
    // marker before it probes Tier 2.
    if (tile.thread_rank() == 0) {
        uint32_t* mask_ptr = table->tier1->getFreeMask(t1_bucket);
        tier2_filter_increment(mask_ptr, key, table->insert_counters);
#if !BLOOM_FILTER_LAYOUT
        cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(*mask_ptr)
            .fetch_or(TIER_REDIRECT_BIT, cuda::memory_order_release);
#endif
    }
}

#if INSERT_COUNTERS_ENABLED
__device__ __forceinline__ void record_insert_status_counter(
    TieredHiveTable* table,
    TieredInsertStatus status,
    cg::thread_block_tile<TILE_SIZE> tile)
{
    if (tile.thread_rank() != 0 || table->insert_counters == nullptr) return;
    switch (status) {
        case TieredInsertStatus::UPDATED_T1:
            tiered_counter_add(&table->insert_counters->replaced_t1, 1ull);
            break;
        case TieredInsertStatus::INSERTED_T1:
            tiered_counter_add(&table->insert_counters->claimed_t1, 1ull);
            break;
        case TieredInsertStatus::FAILED:
            tiered_counter_add(&table->insert_counters->failed, 1ull);
            break;
        default:
            break;
    }
}

__device__ __forceinline__ void record_t2_insert_counter(
    TieredHiveTable* table,
    const Tier2InsertResult& result,
    cg::thread_block_tile<TILE_SIZE> tile)
{
    if (tile.thread_rank() != 0 || table->insert_counters == nullptr) return;
    tiered_counter_add(&table->insert_counters->t2_linear_probe_steps,
                       static_cast<unsigned long long>(result.probe_steps));
    switch (result.status) {
        case Tier2InsertStatus::INSERTED:
            tiered_counter_add(&table->insert_counters->promoted_t2, 1ull);
            if (result.direct_claim) {
                tiered_counter_add(&table->insert_counters->t2_claim_direct, 1ull);
            }
            break;
        case Tier2InsertStatus::UPDATED:
            tiered_counter_add(&table->insert_counters->updated_t2, 1ull);
            break;
        case Tier2InsertStatus::STASHED:
            tiered_counter_add(&table->insert_counters->stashed, 1ull);
            break;
        case Tier2InsertStatus::FAILED:
            tiered_counter_add(&table->insert_counters->failed, 1ull);
            break;
    }
}
#else
__device__ __forceinline__ void record_insert_status_counter(
    TieredHiveTable*,
    TieredInsertStatus,
    cg::thread_block_tile<TILE_SIZE>)
{}

__device__ __forceinline__ void record_t2_insert_counter(
    TieredHiveTable*,
    const Tier2InsertResult&,
    cg::thread_block_tile<TILE_SIZE>)
{}
#endif

template <typename T2Policy>
__device__ __forceinline__ Tier2InsertResult tier2_insert_or_overflow(
    TieredHiveTable* table,
    uint32_t t1_bucket,
    uint32_t key,
    uint32_t value,
    cg::thread_block_tile<TILE_SIZE> tile)
{
    Tier2InsertResult result =
        tier2_linear_probe_insert<T2Policy>(table->tier2, key, value, tile);
    if (result.status == Tier2InsertStatus::INSERTED) {
        publish_tier2_membership(table, t1_bucket, key, tile);
        return result;
    }
    if (result.status == Tier2InsertStatus::UPDATED) {
        return result;
    }

    bool stashed = false;
    if (tile.thread_rank() == 0) {
        stashed = push_to_tiered_stash(table, t1_bucket, packKV(key, value));
    }
    stashed = tile.shfl(stashed, 0);
    result.status = stashed ? Tier2InsertStatus::STASHED : Tier2InsertStatus::FAILED;
    return result;
}

template <typename T1Policy, typename T2Policy>
__device__ __forceinline__ TieredInsertStatus tiered_hive_insert_one(
    TieredHiveTable* table,
    uint32_t key,
    uint32_t value,
    cg::thread_block_tile<TILE_SIZE> tile
    #if BREAKDOWN_INSERT
    , InsertBreakdown& breakdown
    #endif
)
{
    if (key == SENTINEL) {
        record_insert_status_counter(table, TieredInsertStatus::FAILED, tile);
        return TieredInsertStatus::FAILED;
    }

    #if BREAKDOWN_INSERT
    uint64_t start = clock64();
    #endif

#if ADAPTIVE_THRESHOLD_ENABLED
    int hot_threshold = table->runtime_hot_threshold;
#else
    int hot_threshold = HOT_BUCKET_THRESHOLD_VAL;
#endif

    size_t recent_idx = 0;
    if (recent_window_index(table, key, &recent_idx)) {
        if (tile.thread_rank() == 0) {
            cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(
                table->recent->entries[recent_idx]).store(packKV(key, value),
                                                          cuda::memory_order_release);
        }
        #if BREAKDOWN_INSERT
        breakdown.stageC += static_cast<double>(clock64() - start);
        #endif
        record_t2_insert_counter(
            table,
            Tier2InsertResult{Tier2InsertStatus::INSERTED, 0, false},
            tile);
        return TieredInsertStatus::INSERTED_T2;
    }

    if (table->recent != nullptr && table->recent->route_to_t2 &&
        key > table->recent->key_threshold) {
        uint32_t t1_bucket = T1Policy::get_bucket(0, key, table->tier1->num_buckets);
        Tier2InsertResult t2_result =
            tier2_insert_or_overflow<T2Policy>(table, t1_bucket, key, value, tile);
        #if BREAKDOWN_INSERT
        breakdown.stageC += static_cast<double>(clock64() - start);
        #endif
        record_t2_insert_counter(table, t2_result, tile);
        if (t2_result.status == Tier2InsertStatus::UPDATED) return TieredInsertStatus::UPDATED_T2;
        if (t2_result.status == Tier2InsertStatus::INSERTED) return TieredInsertStatus::INSERTED_T2;
        if (t2_result.status == Tier2InsertStatus::STASHED) return TieredInsertStatus::STASHED;
        return TieredInsertStatus::FAILED;
    }

    if (table_scan_replace<TieredSingleTable, T1Policy>(table->tier1, key, value, tile)) {
        #if BREAKDOWN_INSERT
        breakdown.stageA += static_cast<double>(clock64() - start);
        #endif
        record_insert_status_counter(table, TieredInsertStatus::UPDATED_T1, tile);
        return TieredInsertStatus::UPDATED_T1;
    }

    #if BREAKDOWN_INSERT
    breakdown.stageA += static_cast<double>(clock64() - start);
    start = clock64();
    #endif

    bool redirect_already = tier1_has_redirect<T1Policy>(table->tier1, key, tile);
    if (redirect_already &&
        tier2_linear_probe_replace<T2Policy>(table->tier2, key, value, tile)) {
        #if BREAKDOWN_INSERT
        breakdown.stageB += static_cast<double>(clock64() - start);
        #endif
        record_t2_insert_counter(
            table,
            Tier2InsertResult{Tier2InsertStatus::UPDATED, 0, false},
            tile);
        return TieredInsertStatus::UPDATED_T2;
    }

    bool redirect_needed_from_t1 = false;
    if (tier1_try_claim_or_mark_hot<T1Policy>(table->tier1, key, value, tile,
                                              redirect_needed_from_t1,
                                              hot_threshold)) {
        #if BREAKDOWN_INSERT
        breakdown.stageB += static_cast<double>(clock64() - start);
        #endif
        record_insert_status_counter(table, TieredInsertStatus::INSERTED_T1, tile);
        return TieredInsertStatus::INSERTED_T1;
    }

    #if BREAKDOWN_INSERT
    breakdown.stageB += static_cast<double>(clock64() - start);
    start = clock64();
    #endif

    uint32_t t1_bucket = T1Policy::get_bucket(0, key, table->tier1->num_buckets);
    Tier2InsertResult t2_result =
        tier2_insert_or_overflow<T2Policy>(table, t1_bucket, key, value, tile);

    #if BREAKDOWN_INSERT
    breakdown.stageC += static_cast<double>(clock64() - start);
    #endif

    record_t2_insert_counter(table, t2_result, tile);
    if (t2_result.status == Tier2InsertStatus::UPDATED) return TieredInsertStatus::UPDATED_T2;
    if (t2_result.status == Tier2InsertStatus::INSERTED) return TieredInsertStatus::INSERTED_T2;
    if (t2_result.status == Tier2InsertStatus::STASHED) return TieredInsertStatus::STASHED;
    return TieredInsertStatus::FAILED;
}
