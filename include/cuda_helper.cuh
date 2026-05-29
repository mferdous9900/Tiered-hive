#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <iostream>

// ============================================================================
// CUDA Error Checking
// ============================================================================

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA Error at %s:%d — %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err));                                   \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

// ============================================================================
// GPU Timer (coarse-grained, event-based)
// ============================================================================

struct CoarseGrainedGPUTimer {
    cudaEvent_t startEvent, stopEvent;
    float elapsed_ms = 0.0f;

    CoarseGrainedGPUTimer() {
        CUDA_CHECK(cudaEventCreate(&startEvent));
        CUDA_CHECK(cudaEventCreate(&stopEvent));
    }

    ~CoarseGrainedGPUTimer() {
        cudaEventDestroy(startEvent);
        cudaEventDestroy(stopEvent);
    }

    void start(cudaStream_t stream = 0) {
        CUDA_CHECK(cudaEventRecord(startEvent, stream));
    }

    void stop(cudaStream_t stream = 0) {
        CUDA_CHECK(cudaEventRecord(stopEvent, stream));
        CUDA_CHECK(cudaEventSynchronize(stopEvent));
        CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, startEvent, stopEvent));
    }

    float getElapsedTime() const { return elapsed_ms; }
};

// ============================================================================
// Vectorized Load Helpers
// ============================================================================

#ifdef __CUDACC__

// Load two consecutive 64-bit KV pairs as a single 128-bit transaction
// BYPASS_L1: use cache-global load to avoid polluting L1
template <bool BYPASS_L1 = false>
__device__ __forceinline__ ulonglong2
load_two_kvs(ulonglong2* bucket_vec, int lane_id) {
    if constexpr (BYPASS_L1) {
        ulonglong2 result;
        asm volatile("ld.global.cg.v2.u64 {%0, %1}, [%2];"
                     : "=l"(result.x), "=l"(result.y)
                     : "l"(&bucket_vec[lane_id]));
        return result;
    } else {
        return bucket_vec[lane_id];
    }
}

// Cache-safe cooperative load (invalidates L1 line)
__device__ __forceinline__ uint4 load_cg_safe(const uint4* ptr) {
    uint4 result;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(result.x), "=r"(result.y), "=r"(result.z),
                   "=r"(result.w)
                 : "l"(ptr));
    return result;
}

#endif // __CUDACC__
