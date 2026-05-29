#pragma once

#include <cooperative_groups.h>
#include <cuda/atomic>

#include "HashPolicies.cuh"
#include "tiered_hive_lookup.cuh"
#include "tiered_hive_struct.cuh"
#include "utils.h"

namespace cg = cooperative_groups;

template <typename TableType>
__device__ __forceinline__ bool table_delete_bucket(
    TableType* table,
    uint32_t bucket_idx,
    uint32_t key,
    cg::thread_block_tile<TILE_SIZE> tile)
{
    const int lane = tile.thread_rank();
    bool deleted = false;

    for (int slot = lane; slot < static_cast<int>(TableType::SLOTS); slot += TILE_SIZE) {
        auto kv_ref = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(
            *table->loadKV(bucket_idx, slot));
        uint64_t kv = kv_ref.load(cuda::memory_order_acquire);
        if (kv != EMPTY_KV && unpackKey(kv) == key) {
            uint64_t expected = kv;
            if (kv_ref.compare_exchange_strong(expected, EMPTY_KV,
                                               cuda::memory_order_acq_rel,
                                               cuda::memory_order_acquire)) {
                cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(
                    *table->getFreeMask(bucket_idx)).fetch_or(1u << slot,
                                                              cuda::memory_order_release);
                tiered_fingerprint_clear(table, bucket_idx, slot);
                deleted = true;
            }
        }
    }
    return tile.any(deleted);
}

template <typename TableType, typename HashPolicy>
__device__ __forceinline__ bool table_delete(
    TableType* table,
    uint32_t key,
    cg::thread_block_tile<TILE_SIZE> tile)
{
    bool deleted = false;
    #pragma unroll
    for (int h = 0; h < HashPolicy::NumHashes; ++h) {
        uint32_t bucket = HashPolicy::get_bucket(h, key, table->num_buckets);
        deleted = table_delete_bucket(table, bucket, key, tile) || deleted;
    }
    return tile.any(deleted);
}

template <typename T2Policy>
__device__ __forceinline__ bool tier2_linear_probe_delete(
    TieredSingleTable* tier2,
    uint32_t key,
    cg::thread_block_tile<TILE_SIZE> tile)
{
    bool deleted = false;
    uint32_t start_bucket = T2Policy::get_bucket(0, key, tier2->num_buckets);
    #pragma unroll
    for (int probe = 0; probe < TIER2_LINEAR_PROBE_BUCKETS; ++probe) {
        uint32_t bucket =
            (start_bucket + static_cast<uint32_t>(probe)) %
            static_cast<uint32_t>(tier2->num_buckets);
        deleted = table_delete_bucket(tier2, bucket, key, tile) || deleted;
    }
    return tile.any(deleted);
}

__device__ __forceinline__ bool tiered_stash_delete_bucket(
    TieredHiveTable* table,
    uint32_t bucket_idx,
    uint32_t key,
    cg::thread_block_tile<TILE_SIZE> tile)
{
    if (bucket_idx >= table->stash_num_buckets) return false;
    const int lane = tile.thread_rank();
    bool deleted = false;

    for (int slot = lane; slot < static_cast<int>(TieredOverflowStashBucket<kv_type>::SLOTS);
         slot += TILE_SIZE) {
        auto kv_ref = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(
            table->stash[bucket_idx].kv[slot]);
        uint64_t kv = kv_ref.load(cuda::memory_order_acquire);
        if (kv != EMPTY_KV && unpackKey(kv) == key) {
            uint64_t expected = kv;
            bool removed = kv_ref.compare_exchange_strong(expected, EMPTY_KV,
                                                          cuda::memory_order_acq_rel,
                                                          cuda::memory_order_acquire);
            if (removed) {
                cuda::atomic_ref<int, cuda::thread_scope_device>(
                    table->stash[bucket_idx].count).fetch_sub(1, cuda::memory_order_acq_rel);
                deleted = true;
            }
        }
    }
    return tile.any(deleted);
}

template <typename T1Policy>
__device__ __forceinline__ bool tiered_stash_delete(
    TieredHiveTable* table,
    uint32_t key,
    cg::thread_block_tile<TILE_SIZE> tile)
{
    bool deleted = false;
    #pragma unroll
    for (int h = 0; h < T1Policy::NumHashes; ++h) {
        uint32_t bucket = T1Policy::get_bucket(h, key, table->tier1->num_buckets);
        uint32_t mask = 0;
        if (tile.thread_rank() == 0) {
            mask = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(
                *table->tier1->getFreeMask(bucket)).load(cuda::memory_order_relaxed);
        }
        mask = tile.shfl(mask, 0);
        if ((mask & STASH_FLAG_BIT) != 0) {
            deleted = tiered_stash_delete_bucket(table, bucket, key, tile) || deleted;
        }
    }
    return tile.any(deleted);
}

template <typename T1Policy, typename T2Policy>
__device__ __forceinline__ bool tiered_hive_delete_one(
    TieredHiveTable* table,
    uint32_t key,
    cg::thread_block_tile<TILE_SIZE> tile)
{
    size_t recent_idx = 0;
    if (recent_window_index(table, key, &recent_idx)) {
        bool deleted_recent = false;
        if (tile.thread_rank() == 0) {
            auto kv_ref = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(
                table->recent->entries[recent_idx]);
            uint64_t kv = kv_ref.load(cuda::memory_order_acquire);
            if (kv != EMPTY_KV && unpackKey(kv) == key) {
                uint64_t expected = kv;
                deleted_recent = kv_ref.compare_exchange_strong(expected, EMPTY_KV,
                                                                cuda::memory_order_acq_rel,
                                                                cuda::memory_order_acquire);
            }
        }
        if (tile.any(deleted_recent)) return true;
    }

    bool deleted_t1 = table_delete<TieredSingleTable, T1Policy>(table->tier1, key, tile);
    uint32_t metadata = tier1_metadata_for_key<T1Policy>(table->tier1, key, tile);

    bool deleted_t2 = false;
    if ((metadata & TIER_REDIRECT_BIT) != 0) {
        deleted_t2 = tier2_linear_probe_delete<T2Policy>(table->tier2, key, tile);
        if (deleted_t2 && tile.thread_rank() == 0) {
            uint32_t t1_bucket = T1Policy::get_bucket(0, key, table->tier1->num_buckets);
            uint32_t* mask_ptr = table->tier1->getFreeMask(t1_bucket);
            tier2_filter_decrement(mask_ptr, key, table->insert_counters);
#if !BLOOM_FILTER_LAYOUT
            auto mask_ref = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(*mask_ptr);
            uint32_t mask = mask_ref.load(cuda::memory_order_acquire);
            if (tier2_filter_region_empty(mask)) {
                mask_ref.fetch_and(~TIER_REDIRECT_BIT, cuda::memory_order_release);
            }
#endif
        }
    }

    bool deleted_stash = false;
    if ((metadata & STASH_FLAG_BIT) != 0) {
        deleted_stash = tiered_stash_delete<T1Policy>(table, key, tile);
        if (deleted_stash && tile.thread_rank() == 0) {
            uint32_t t1_bucket = T1Policy::get_bucket(0, key, table->tier1->num_buckets);
            auto count_ref = cuda::atomic_ref<int, cuda::thread_scope_device>(
                table->stash[t1_bucket].count);
            if (count_ref.load(cuda::memory_order_acquire) <= 0) {
                cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(
                    *table->tier1->getFreeMask(t1_bucket))
                    .fetch_and(~STASH_FLAG_BIT, cuda::memory_order_release);
            }
        }
    }
    return tile.any(deleted_t1 || deleted_t2 || deleted_stash);
}
