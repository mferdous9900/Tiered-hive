#pragma once
#include "hash.hpp"
#include <cstdint>

// ============================================================================
// Hash Policies — Template-parameterized, zero runtime cost
// ============================================================================
// Each policy defines:
//   static constexpr int NumHashes;
//   __device__ static uint32_t get_bucket(int idx, uint32_t key, uint32_t n);

// ---------- Tier 1 Policies (same as Hive for compatibility) ----------

struct Default2HashPolicy {
    static constexpr int NumHashes = 2;

    __device__ static inline uint32_t get_bucket(int idx, uint32_t key,
                                                  uint32_t num_buckets) {
        if (idx == 0) return hash1(key, num_buckets);
        return hash2(key, num_buckets);
    }
};

struct TripleHashPolicy {
    static constexpr int NumHashes = 3;

    __device__ static inline uint32_t get_bucket(int idx, uint32_t key,
                                                  uint32_t num_buckets) {
        if (idx == 0) return hash1(key, num_buckets);
        if (idx == 1) return hash2(key, num_buckets);
        return cityhash(key, num_buckets);
    }
};

struct MurmurCityHashPolicy {
    static constexpr int NumHashes = 2;

    __device__ static inline uint32_t get_bucket(int idx, uint32_t key,
                                                  uint32_t num_buckets) {
        if (idx == 0) return murmurhash(key, num_buckets);
        return cityhash(key, num_buckets);
    }
};

// ---------- Tier 2 Policy (independent from T1 for spread) ----------
// T2 uses one independent primary hash followed by bounded linear probing.
// Keeping this as a single-hash policy makes the active overflow path explicit.

struct Tier2HashPolicy {
    static constexpr int NumHashes = 1;

    __device__ static inline uint32_t get_bucket(int idx, uint32_t key,
                                                  uint32_t num_buckets) {
        (void)idx;
        return murmurhash(key, num_buckets);
    }
};
