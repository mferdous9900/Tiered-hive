#pragma once
#include <cstdint>

// ============================================================================
// Key-Value Types
// ============================================================================

using key_type   = uint32_t;
using value_type = uint32_t;
using kv_type    = uint64_t;

// Sentinel / empty markers
static constexpr key_type   SENTINEL   = 0u;
static constexpr kv_type    EMPTY_KV   = 0ull;
static constexpr kv_type    SENTINEL_KV = 0ull;

// ============================================================================
// Operation Types (for benchmark workloads)
// ============================================================================

enum class OperationType : uint8_t {
    NONE       = 0,
    INSERT     = 1,
    LOOKUP     = 2,
    DELETE     = 3,
    ATOMIC_INC = 4
};

struct Operation {
    OperationType type;
    uint64_t      key;  // packed or raw key depending on context
};

// ============================================================================
// Data Layout Enum
// ============================================================================

enum class HashTableDataLayout : uint8_t {
    HYBRID_SOA_AOS                     = 0,  // Hive default: SoA metadata + AoS buckets
    ARRAY_OF_ALIGNED_STRUCTS           = 1,  // AoaS: metadata inside bucket
    ARRAY_OF_ALIGNED_STRUCTS_LEAD_META = 2   // AoaS with leading metadata
};

// ============================================================================
// KV Pack / Unpack (host-side versions)
// ============================================================================

inline uint64_t packKV_host(uint32_t key, uint32_t value) {
    return (static_cast<uint64_t>(value) << 32) | key;
}

inline uint32_t unpackKey_host(uint64_t kv) {
    return static_cast<uint32_t>(kv);
}

inline uint32_t unpackValue_host(uint64_t kv) {
    return static_cast<uint32_t>(kv >> 32);
}

// ============================================================================
// KV Pack / Unpack (device-side versions)
// ============================================================================

#ifdef __CUDACC__

__device__ __forceinline__ uint64_t packKV(uint32_t key, uint32_t value) {
    return (static_cast<uint64_t>(value) << 32) | key;
}

__device__ __forceinline__ uint32_t unpackKey(uint64_t kv) {
    return static_cast<uint32_t>(kv);
}

__device__ __forceinline__ uint32_t unpackValue(uint64_t kv) {
    return static_cast<uint32_t>(kv >> 32);
}

#endif // __CUDACC__
