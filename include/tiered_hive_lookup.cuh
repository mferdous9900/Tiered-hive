#pragma once

#include <cooperative_groups.h>
#include <cuda/atomic>

#include "HashPolicies.cuh"
#include "cuda_helper.cuh"
#include "tiered_hive_struct.cuh"
#include "utils.h"

namespace cg = cooperative_groups;

template <typename TableType>
__device__ __forceinline__ bool table_lookup_bucket(
    TableType* table,
    uint32_t bucket_idx,
    uint32_t key,
    uint32_t* value_out,
    cg::thread_block_tile<TILE_SIZE> tile)
{
    const int lane = tile.thread_rank();

#if TIERED_USE_FINGERPRINTS
    bool found = false;
    uint32_t local_value = 0;

    for (int slot = lane; slot < static_cast<int>(TableType::SLOTS); slot += TILE_SIZE) {
        if (!tiered_fingerprint_slot_maybe_matches(table, bucket_idx, slot, key)) {
            continue;
        }
        uint64_t kv = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(
            *table->loadKV(bucket_idx, slot)).load(cuda::memory_order_acquire);
        if (kv != EMPTY_KV && unpackKey(kv) == key) {
            local_value = unpackValue(kv);
            found = true;
            break;
        }
    }

    unsigned match_mask = tile.ballot(found);
    if (match_mask != 0) {
        int winner_lane = __ffs(match_mask) - 1;
        uint32_t value = tile.shfl(local_value, winner_lane);
        if (lane == 0) {
            *value_out = value;
        }
        return true;
    }

    return false;
#elif TIERED_USE_VECTORIZED_SCAN
    ulonglong2* bucket_vec = reinterpret_cast<ulonglong2*>(table->buckets[bucket_idx].kv);
    ulonglong2 two_kvs = load_two_kvs(bucket_vec, lane);

    bool match_x = (two_kvs.x != EMPTY_KV && unpackKey(two_kvs.x) == key);
    bool match_y = (two_kvs.y != EMPTY_KV && unpackKey(two_kvs.y) == key);
    unsigned match_mask = tile.ballot(match_x || match_y);

    if (match_mask != 0) {
        int winner_lane = __ffs(match_mask) - 1;
        uint32_t value = 0;
        if (lane == winner_lane) {
            value = match_x ? unpackValue(two_kvs.x) : unpackValue(two_kvs.y);
        }
        value = tile.shfl(value, winner_lane);
        if (lane == 0) {
            *value_out = value;
        }
        return true;
    }

    return false;
#else
    bool found = false;
    uint32_t local_value = 0;

    for (int slot = lane; slot < static_cast<int>(TableType::SLOTS); slot += TILE_SIZE) {
        uint64_t kv = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(
            *table->loadKV(bucket_idx, slot)).load(cuda::memory_order_acquire);
        if (kv != EMPTY_KV && unpackKey(kv) == key) {
            local_value = unpackValue(kv);
            found = true;
            break;
        }
    }

    unsigned match_mask = tile.ballot(found);
    if (match_mask != 0) {
        int winner_lane = __ffs(match_mask) - 1;
        uint32_t value = tile.shfl(local_value, winner_lane);
        if (lane == 0) {
            *value_out = value;
        }
        return true;
    }

    return false;
#endif
}

template <typename TableType, typename HashPolicy>
__device__ __forceinline__ bool table_lookup(
    TableType* table,
    uint32_t key,
    uint32_t* value_out,
    cg::thread_block_tile<TILE_SIZE> tile)
{
    bool found = false;
    #pragma unroll
    for (int h = 0; h < HashPolicy::NumHashes; ++h) {
        uint32_t bucket = HashPolicy::get_bucket(h, key, table->num_buckets);
        found = table_lookup_bucket(table, bucket, key, value_out, tile) || found;
        if (tile.any(found)) {
            return true;
        }
    }
    return false;
}

template <typename T2Policy>
__device__ __forceinline__ bool tier2_linear_probe_lookup(
    TieredSingleTable* tier2,
    uint32_t key,
    uint32_t* value_out,
    cg::thread_block_tile<TILE_SIZE> tile)
{
    uint32_t start_bucket = T2Policy::get_bucket(0, key, tier2->num_buckets);
    #pragma unroll
    for (int probe = 0; probe < TIER2_LINEAR_PROBE_BUCKETS; ++probe) {
        uint32_t bucket =
            (start_bucket + static_cast<uint32_t>(probe)) %
            static_cast<uint32_t>(tier2->num_buckets);
        if (table_lookup_bucket(tier2, bucket, key, value_out, tile)) {
            return true;
        }
    }
    return false;
}

#if FILTER_STATS_ENABLED
__device__ __forceinline__ void record_filter_stats(
    TieredHiveTable* table,
    bool passed,
    bool found,
    cg::thread_block_tile<TILE_SIZE> tile)
{
    if (tile.thread_rank() != 0 || table->filter_stats == nullptr) return;
    tiered_counter_add(&table->filter_stats->filter_checks, 1ull);
    if (passed) {
        tiered_counter_add(&table->filter_stats->filter_passed, 1ull);
        tiered_counter_add(found ? &table->filter_stats->filter_true_pos
                                 : &table->filter_stats->filter_false_pos,
                           1ull);
    } else {
        tiered_counter_add(&table->filter_stats->filter_rejected, 1ull);
    }
}
#else
__device__ __forceinline__ void record_filter_stats(
    TieredHiveTable*,
    bool,
    bool,
    cg::thread_block_tile<TILE_SIZE>)
{}
#endif

template <typename T1Policy>
__device__ __forceinline__ uint32_t tier1_metadata_for_key(
    TieredSingleTable* tier1,
    uint32_t key,
    cg::thread_block_tile<TILE_SIZE> tile)
{
    uint32_t metadata = 0;
    #pragma unroll
    for (int h = 0; h < T1Policy::NumHashes; ++h) {
        uint32_t bucket = T1Policy::get_bucket(h, key, tier1->num_buckets);
        uint32_t mask = 0;
        if (tile.thread_rank() == 0) {
            mask = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(
                *tier1->getFreeMask(bucket)).load(cuda::memory_order_acquire);
        }
        mask = tile.shfl(mask, 0);
        metadata |= (mask & METADATA_BITS);
    }
    return metadata;
}

struct TieredLookupMetadata {
    uint32_t metadata;
    bool t2_maybe;
};

template <typename T1Policy>
__device__ __forceinline__ TieredLookupMetadata tier1_lookup_metadata_for_key(
    TieredSingleTable* tier1,
    uint32_t key,
    cg::thread_block_tile<TILE_SIZE> tile)
{
    // Promotions and stash fallback are anchored to hash-0's Tier 1 bucket.
    // T1 lookup still scans all candidate buckets, but after a T1 miss the
    // overflow metadata only needs the primary bucket. This cuts one metadata
    // load and avoids false-positive redirects from the alternate T1 bucket.
    uint32_t bucket = T1Policy::get_bucket(0, key, tier1->num_buckets);
    uint32_t mask = 0;
    bool t2_maybe = false;

    if (tile.thread_rank() == 0) {
        mask = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(
            *tier1->getFreeMask(bucket)).load(cuda::memory_order_acquire);
        t2_maybe = t2_maybe ||
                   (((mask & TIER_REDIRECT_BIT) != 0) &&
                    tier2_filter_maybe_present(mask, key));
    }

    mask = tile.shfl(mask, 0);
    bool any_t2_maybe = (tile.any(t2_maybe) != 0);
    return TieredLookupMetadata{mask & METADATA_BITS, any_t2_maybe};
}

__device__ __forceinline__ bool tiered_stash_lookup_bucket(
    TieredHiveTable* table,
    uint32_t bucket_idx,
    uint32_t key,
    uint32_t* value_out,
    cg::thread_block_tile<TILE_SIZE> tile)
{
    if (bucket_idx >= table->stash_num_buckets) return false;
    const int lane = tile.thread_rank();
    bool found = false;
    uint32_t local_value = 0;

    for (int slot = lane; slot < static_cast<int>(TieredOverflowStashBucket<kv_type>::SLOTS);
         slot += TILE_SIZE) {
        uint64_t kv = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(
            table->stash[bucket_idx].kv[slot]).load(cuda::memory_order_acquire);
        if (kv != EMPTY_KV && unpackKey(kv) == key) {
            local_value = unpackValue(kv);
            found = true;
        }
    }

    uint32_t value = local_value;
    for (int offset = TILE_SIZE / 2; offset > 0; offset /= 2) {
        value |= tile.shfl_down(value, offset);
    }
    bool any_found = tile.any(found);
    if (tile.thread_rank() == 0 && any_found) {
        *value_out = value;
    }
    return any_found;
}

template <typename T1Policy>
__device__ __forceinline__ bool tiered_stash_lookup(
    TieredHiveTable* table,
    uint32_t key,
    uint32_t* value_out,
    cg::thread_block_tile<TILE_SIZE> tile)
{
    uint32_t bucket = T1Policy::get_bucket(0, key, table->tier1->num_buckets);
    uint32_t mask = 0;
    if (tile.thread_rank() == 0) {
        mask = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(
            *table->tier1->getFreeMask(bucket)).load(cuda::memory_order_acquire);
    }
    mask = tile.shfl(mask, 0);
    if ((mask & STASH_FLAG_BIT) == 0) return false;
    return tiered_stash_lookup_bucket(table, bucket, key, value_out, tile);
}

template <typename T1Policy, typename T2Policy>
__device__ __forceinline__ bool tiered_hive_lookup_one(
    TieredHiveTable* table,
    uint32_t key,
    uint32_t* value_out,
    cg::thread_block_tile<TILE_SIZE> tile)
{
    size_t recent_idx = 0;
    if (recent_window_index(table, key, &recent_idx)) {
        uint64_t kv = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(
            table->recent->entries[recent_idx]).load(cuda::memory_order_acquire);
        bool found = kv != EMPTY_KV && unpackKey(kv) == key;
        uint32_t value = found ? unpackValue(kv) : 0;
        for (int offset = TILE_SIZE / 2; offset > 0; offset /= 2) {
            value |= tile.shfl_down(value, offset);
        }
        bool any_found = tile.any(found);
        if (tile.thread_rank() == 0 && any_found) {
            *value_out = value;
        }
        return any_found;
    }

    if (table->recent != nullptr && table->recent->route_to_t2 &&
        key > table->recent->key_threshold) {
        if (tier2_linear_probe_lookup<T2Policy>(table->tier2, key, value_out, tile)) {
            return true;
        }
        return tiered_stash_lookup<T1Policy>(table, key, value_out, tile);
    }

    if (table->recent != nullptr && table->recent->prefer_t2_first &&
        key > table->recent->key_threshold) {
        TieredLookupMetadata metadata =
            tier1_lookup_metadata_for_key<T1Policy>(table->tier1, key, tile);
        if (metadata.t2_maybe) {
            bool found_t2 =
                tier2_linear_probe_lookup<T2Policy>(table->tier2, key, value_out, tile);
            record_filter_stats(table, true, found_t2, tile);
            if (found_t2) {
                return true;
            }
        } else {
            record_filter_stats(table, false, false, tile);
        }

        if (table_lookup<TieredSingleTable, T1Policy>(table->tier1, key, value_out, tile)) {
            return true;
        }

        if ((metadata.metadata & STASH_FLAG_BIT) != 0) {
            return tiered_stash_lookup<T1Policy>(table, key, value_out, tile);
        }
        return false;
    }

    if (table_lookup<TieredSingleTable, T1Policy>(table->tier1, key, value_out, tile)) {
        return true;
    }

    TieredLookupMetadata metadata =
        tier1_lookup_metadata_for_key<T1Policy>(table->tier1, key, tile);
    if (metadata.t2_maybe) {
        bool found_t2 =
            tier2_linear_probe_lookup<T2Policy>(table->tier2, key, value_out, tile);
        record_filter_stats(table, true, found_t2, tile);
        if (found_t2) {
            return true;
        }
    } else {
        record_filter_stats(table, false, false, tile);
    }

    if ((metadata.metadata & STASH_FLAG_BIT) != 0) {
        return tiered_stash_lookup<T1Policy>(table, key, value_out, tile);
    }
    return false;
}
