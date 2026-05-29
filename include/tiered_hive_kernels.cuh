#pragma once

#include <cooperative_groups.h>
#include <cuda/atomic>

#include "HashPolicies.cuh"
#include "tiered_hive_delete.cuh"
#include "tiered_hive_insert.cuh"
#include "tiered_hive_lookup.cuh"
#include "tiered_hive_struct.cuh"
#include "utils.h"

namespace cg = cooperative_groups;

template <typename T1Policy, typename T2Policy>
__global__ void tiered_hive_mixed_kernel(
    TieredHiveTable* table,
    const Operation* __restrict__ ops,
    size_t num_ops,
    uint64_t* __restrict__ results
    #if BREAKDOWN_INSERT
    , InsertBreakdown* __restrict__ breakdown
    #endif
)
{
    cg::thread_block block = cg::this_thread_block();
    cg::thread_block_tile<TILE_SIZE> tile = cg::tiled_partition<TILE_SIZE>(block);
    const size_t tiles_per_block = blockDim.x / TILE_SIZE;
    const size_t op_idx = blockIdx.x * tiles_per_block + tile.meta_group_rank();
    if (op_idx >= num_ops) return;

    Operation op = ops[op_idx];
    uint32_t key = static_cast<uint32_t>(op.key);
    uint64_t result = 0;

    switch (op.type) {
        case OperationType::INSERT: {
            #if BREAKDOWN_INSERT
            InsertBreakdown local_breakdown;
            TieredInsertStatus status =
                tiered_hive_insert_one<T1Policy, T2Policy>(
                    table, key, key, tile, local_breakdown);
            if (tile.thread_rank() == 0) breakdown[op_idx] = local_breakdown;
            #else
            TieredInsertStatus status =
                tiered_hive_insert_one<T1Policy, T2Policy>(table, key, key, tile);
            #endif
            result = (status == TieredInsertStatus::FAILED) ? 0 : 1;
            break;
        }
        case OperationType::LOOKUP: {
            uint32_t value = 0;
            bool found = tiered_hive_lookup_one<T1Policy, T2Policy>(table, key, &value, tile);
            result = found ? static_cast<uint64_t>(value) : 0;
            break;
        }
        case OperationType::DELETE: {
            bool deleted = tiered_hive_delete_one<T1Policy, T2Policy>(table, key, tile);
            result = deleted ? 1 : 0;
            break;
        }
        default:
            result = 0;
            break;
    }

    if (tile.thread_rank() == 0) {
        results[op_idx] = result;
    }
}

#if BATCH_PROMOTION_ENABLED
template <typename T1Policy, typename T2Policy>
__global__ void tiered_hive_mixed_kernel_batched(
    TieredHiveTable* table,
    const Operation* __restrict__ ops,
    size_t num_ops,
    uint64_t* __restrict__ results)
{
    __shared__ uint64_t promotion_kv[64];
    __shared__ uint32_t promotion_t1_bucket[64];
    __shared__ size_t promotion_op_idx[64];
    __shared__ int promotion_count;

    cg::thread_block block = cg::this_thread_block();
    cg::thread_block_tile<TILE_SIZE> tile = cg::tiled_partition<TILE_SIZE>(block);
    const size_t tiles_per_block = blockDim.x / TILE_SIZE;
    const size_t tile_id_in_block = tile.meta_group_rank();
    const size_t op_idx = blockIdx.x * tiles_per_block + tile_id_in_block;

    if (threadIdx.x == 0) promotion_count = 0;
    __syncthreads();

    if (op_idx < num_ops) {
        Operation op = ops[op_idx];
        uint32_t key = static_cast<uint32_t>(op.key);
        uint64_t result = 0;

        if (op.type == OperationType::INSERT && key != SENTINEL) {
#if ADAPTIVE_THRESHOLD_ENABLED
            int hot_threshold = table->runtime_hot_threshold;
#else
            int hot_threshold = HOT_BUCKET_THRESHOLD_VAL;
#endif
            size_t recent_idx = 0;
            if (recent_window_index(table, key, &recent_idx)) {
                if (tile.thread_rank() == 0) {
                    cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(
                        table->recent->entries[recent_idx])
                        .store(packKV(key, key), cuda::memory_order_release);
                }
                record_t2_insert_counter(
                    table,
                    Tier2InsertResult{Tier2InsertStatus::INSERTED, 0, false},
                    tile);
                result = 1;
            } else if (table->recent != nullptr && table->recent->route_to_t2 &&
                       key > table->recent->key_threshold) {
                uint32_t t1_bucket =
                    T1Policy::get_bucket(0, key, table->tier1->num_buckets);
                Tier2InsertResult t2_result =
                    tier2_insert_or_overflow<T2Policy>(table, t1_bucket, key, key, tile);
                record_t2_insert_counter(table, t2_result, tile);
                result = (t2_result.status == Tier2InsertStatus::FAILED) ? 0 : 1;
            } else if (table_scan_replace<TieredSingleTable, T1Policy>(
                           table->tier1, key, key, tile)) {
                record_insert_status_counter(table, TieredInsertStatus::UPDATED_T1, tile);
                result = 1;
            } else {
                bool redirect_already = tier1_has_redirect<T1Policy>(table->tier1, key, tile);
                if (redirect_already &&
                    tier2_linear_probe_replace<T2Policy>(table->tier2, key, key, tile)) {
                    record_t2_insert_counter(
                        table,
                        Tier2InsertResult{Tier2InsertStatus::UPDATED, 0, false},
                        tile);
                    result = 1;
                } else {
                    bool redirect_needed = false;
                    if (tier1_try_claim_or_mark_hot<T1Policy>(table->tier1, key, key, tile,
                                                               redirect_needed,
                                                               hot_threshold)) {
                        record_insert_status_counter(table,
                                                     TieredInsertStatus::INSERTED_T1,
                                                     tile);
                        result = 1;
                    } else {
                        uint32_t t1_bucket =
                            T1Policy::get_bucket(0, key, table->tier1->num_buckets);
                        int buffer_slot = -1;
                        if (tile.thread_rank() == 0) {
                            buffer_slot = atomicAdd(&promotion_count, 1);
                            if (buffer_slot < 64) {
                                promotion_kv[buffer_slot] = packKV(key, key);
                                promotion_t1_bucket[buffer_slot] = t1_bucket;
                                promotion_op_idx[buffer_slot] = op_idx;
                            }
                        }
                        buffer_slot = tile.shfl(buffer_slot, 0);
                        if (buffer_slot >= 64) {
                            Tier2InsertResult t2_result =
                                tier2_insert_or_overflow<T2Policy>(table, t1_bucket,
                                                                   key, key, tile);
                            record_t2_insert_counter(table, t2_result, tile);
                            result = (t2_result.status == Tier2InsertStatus::FAILED) ? 0 : 1;
                        }
                    }
                }
            }
        } else if (op.type == OperationType::LOOKUP) {
            uint32_t value = 0;
            bool found = tiered_hive_lookup_one<T1Policy, T2Policy>(table, key, &value, tile);
            result = found ? static_cast<uint64_t>(value) : 0;
        } else if (op.type == OperationType::DELETE) {
            bool deleted = tiered_hive_delete_one<T1Policy, T2Policy>(table, key, tile);
            result = deleted ? 1 : 0;
        }

        if (tile.thread_rank() == 0) {
            results[op_idx] = result;
        }
    }

    __syncthreads();

    int total = promotion_count < 64 ? promotion_count : 64;
    for (int i = static_cast<int>(tile_id_in_block); i < total;
         i += static_cast<int>(tiles_per_block)) {
        uint64_t kv = promotion_kv[i];
        uint32_t key = unpackKey(kv);
        uint32_t value = unpackValue(kv);
        uint32_t t1_bucket = promotion_t1_bucket[i];
        Tier2InsertResult t2_result =
            tier2_insert_or_overflow<T2Policy>(table, t1_bucket, key, value, tile);
        record_t2_insert_counter(table, t2_result, tile);
        if (tile.thread_rank() == 0) {
            results[promotion_op_idx[i]] =
                (t2_result.status == Tier2InsertStatus::FAILED) ? 0ull : 1ull;
        }
    }
}
#endif

template <typename TableType>
__global__ void count_single_table_occupancy_kernel(
    TableType* table,
    unsigned long long* total_occupied,
    unsigned long long* redirected_buckets)
{
    size_t bucket = blockIdx.x * blockDim.x + threadIdx.x;
    if (bucket >= table->num_buckets) return;

    uint32_t mask = *(table->getFreeMask(bucket));
    uint32_t occupied = (~mask) & SLOT_MASK;
    tiered_counter_add(total_occupied, static_cast<unsigned long long>(__popc(occupied)));
    if ((mask & TIER_REDIRECT_BIT) != 0) {
        tiered_counter_add(redirected_buckets, 1ull);
    }
}

static __global__ void count_stash_kernel(
    TieredOverflowStashBucket<kv_type>* stash,
    size_t num_buckets,
    unsigned long long* total_stash)
{
    size_t bucket = blockIdx.x * blockDim.x + threadIdx.x;
    if (bucket >= num_buckets) return;

    unsigned int occupied = 0;
    #pragma unroll
    for (int slot = 0; slot < static_cast<int>(TieredOverflowStashBucket<kv_type>::SLOTS);
         ++slot) {
        uint64_t kv = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(
            stash[bucket].kv[slot]).load(cuda::memory_order_acquire);
        occupied += (kv != EMPTY_KV) ? 1u : 0u;
    }
    if (occupied != 0) {
        tiered_counter_add(total_stash, static_cast<unsigned long long>(occupied));
    }
}

template <typename T2Policy>
__device__ __forceinline__ bool insert_kv_claim_only_single_thread(
    TieredSingleTable* table,
    uint64_t kv)
{
    uint32_t key = unpackKey(kv);
    uint32_t start_bucket = T2Policy::get_bucket(0, key, table->num_buckets);
    #pragma unroll
    for (int probe = 0; probe < TIER2_LINEAR_PROBE_BUCKETS; ++probe) {
        uint32_t bucket =
            (start_bucket + static_cast<uint32_t>(probe)) %
            static_cast<uint32_t>(table->num_buckets);
        #pragma unroll
        for (int slot = 0; slot < static_cast<int>(TieredSingleTable::SLOTS); ++slot) {
            auto kv_ref = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(
                *table->loadKV(bucket, slot));
            uint64_t old_kv = kv_ref.load(cuda::memory_order_acquire);
            if (old_kv != EMPTY_KV && unpackKey(old_kv) == key) {
                kv_ref.store(kv, cuda::memory_order_release);
                return true;
            }
        }

        auto mask_ref = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(
            *table->getFreeMask(bucket));
        uint32_t free_slots = mask_ref.load(cuda::memory_order_acquire) & SLOT_MASK;
        while (free_slots != 0) {
            int slot = __ffs(free_slots) - 1;
            uint32_t bit = 1u << slot;
            uint32_t old = mask_ref.fetch_and(~bit, cuda::memory_order_acq_rel);
            if ((old & bit) != 0) {
                cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(
                    *table->loadKV(bucket, slot)).store(kv, cuda::memory_order_release);
                tiered_fingerprint_set(table, bucket, slot, key);
                return true;
            }
            free_slots = old & SLOT_MASK;
        }
    }
    return false;
}

template <typename T2Policy>
__global__ void reinsert_tier2_kernel(
    TieredSingleTable* old_t2,
    TieredSingleTable* new_t2,
    unsigned long long* moved_count,
    unsigned long long* failed_count)
{
    size_t global_slot = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total_slots = old_t2->num_buckets * TieredSingleTable::SLOTS;
    if (global_slot >= total_slots) return;

    size_t bucket = global_slot / TieredSingleTable::SLOTS;
    size_t slot = global_slot % TieredSingleTable::SLOTS;
    uint64_t kv = old_t2->buckets[bucket].kv[slot];
    if (kv == EMPTY_KV) return;

    if (insert_kv_claim_only_single_thread<T2Policy>(new_t2, kv)) {
        tiered_counter_add(moved_count, 1ull);
    } else {
        tiered_counter_add(failed_count, 1ull);
    }
}

template <typename T2Policy>
__global__ void drain_stash_to_tier2_kernel(
    TieredHiveTable* table,
    unsigned long long* moved_count,
    unsigned long long* failed_count)
{
    size_t global_slot = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total_slots =
        table->stash_num_buckets * TieredOverflowStashBucket<kv_type>::SLOTS;
    if (global_slot >= total_slots) return;

    size_t bucket = global_slot / TieredOverflowStashBucket<kv_type>::SLOTS;
    size_t slot = global_slot % TieredOverflowStashBucket<kv_type>::SLOTS;
    auto kv_ref = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>(
        table->stash[bucket].kv[slot]);
    uint64_t kv = kv_ref.load(cuda::memory_order_acquire);
    if (kv == EMPTY_KV) return;

    if (insert_kv_claim_only_single_thread<T2Policy>(table->tier2, kv)) {
        uint64_t expected = kv;
            if (kv_ref.compare_exchange_strong(expected, EMPTY_KV,
                                               cuda::memory_order_acq_rel,
                                               cuda::memory_order_acquire)) {
                uint32_t key = unpackKey(kv);
                uint32_t* mask_ptr = table->tier1->getFreeMask(bucket);
                tier2_filter_increment(mask_ptr, key, table->insert_counters);
#if !BLOOM_FILTER_LAYOUT
                cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(*mask_ptr)
                    .fetch_or(TIER_REDIRECT_BIT, cuda::memory_order_release);
#endif
                int old_count = cuda::atomic_ref<int, cuda::thread_scope_device>(
                    table->stash[bucket].count).fetch_sub(1, cuda::memory_order_acq_rel);
            if (old_count <= 1) {
                cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(*mask_ptr)
                    .fetch_and(~STASH_FLAG_BIT, cuda::memory_order_release);
            }
            tiered_counter_add(moved_count, 1ull);
        }
    } else {
        tiered_counter_add(failed_count, 1ull);
    }
}
