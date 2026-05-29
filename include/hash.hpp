#pragma once
#include <cstdint>

// ============================================================================
// GPU Hash Functions
// ============================================================================
// Multiple independent hash functions for multi-choice hashing.
// T1 uses hash1/hash2, T2 uses murmurhash/cityhash for independence.

#ifdef __CUDACC__

// ---------- Lookup-table-based hashes (Hive-compatible) ----------

static __device__ __constant__ uint32_t d_hash_lut_a[256];
static __device__ __constant__ uint32_t d_hash_lut_b[256];

__device__ __forceinline__ uint32_t hash1(uint32_t key, uint32_t num_buckets) {
    uint32_t h = key;
    h ^= h >> 16;
    h *= 0x45d9f3b;
    h ^= h >> 16;
    return h % num_buckets;
}

__device__ __forceinline__ uint32_t hash2(uint32_t key, uint32_t num_buckets) {
    uint32_t h = key;
    h ^= h >> 13;
    h *= 0xc2b2ae35;
    h ^= h >> 16;
    h *= 0x85ebca6b;
    h ^= h >> 13;
    return h % num_buckets;
}

// ---------- Murmur3 finalizer ----------

__device__ __forceinline__ uint32_t murmurhash(uint32_t key, uint32_t num_buckets) {
    uint32_t h = key;
    h ^= h >> 16;
    h *= 0x85ebca6b;
    h ^= h >> 13;
    h *= 0xc2b2ae35;
    h ^= h >> 16;
    return h % num_buckets;
}

// ---------- CityHash-style finalizer ----------

__device__ __forceinline__ uint32_t cityhash(uint32_t key, uint32_t num_buckets) {
    uint32_t h = key * 0xcc9e2d51;
    h = (h << 15) | (h >> 17);
    h *= 0x1b873593;
    h ^= h >> 13;
    h *= 0x5bd1e995;
    h ^= h >> 15;
    return h % num_buckets;
}

// ---------- CRC-style hashes ----------

__device__ __forceinline__ uint32_t crc32(uint32_t key) {
    uint32_t crc = 0xFFFFFFFF ^ key;
    for (int i = 0; i < 4; ++i) {
        uint8_t byte = (crc >> (i * 8)) & 0xFF;
        crc = (crc >> 8) ^ d_hash_lut_a[byte];
    }
    return crc ^ 0xFFFFFFFF;
}

__device__ __forceinline__ uint64_t crc64(uint32_t key) {
    uint64_t crc = 0xFFFFFFFFFFFFFFFFULL ^ key;
    for (int i = 0; i < 4; ++i) {
        uint8_t byte = (crc >> (i * 8)) & 0xFF;
        crc = (crc >> 8) ^ d_hash_lut_b[byte];
    }
    return crc ^ 0xFFFFFFFFFFFFFFFFULL;
}

#endif // __CUDACC__

// ============================================================================
// Host-side lookup table generation (call once before kernel launch)
// ============================================================================

void generateLookupTables();
