// Phase 0 probe: check device-side assumptions gpucc relies on.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>

#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { printf("%-40s -> %s\n", #x, hipGetErrorString(e)); } } while (0)

__global__ void k_lanes(int *out) {
    if (threadIdx.x == 0) {
        out[0] = warpSize;
        out[1] = __smid();
    }
    // ROCm 7.2 requires 64-bit masks; test zero-extended 32-bit full mask and all-ones
    unsigned long long b = __ballot_sync(0xffffffffull, threadIdx.x & 1);
    int s = __shfl_sync(0xffffffffull, (int)threadIdx.x + 100, 0);
    unsigned long long b2 = __ballot_sync(~0ull, threadIdx.x & 1);
    if (threadIdx.x == 0) { out[2] = (int)__popcll(b); out[3] = s; out[4] = (int)__popcll(b2); }
    if (threadIdx.x == 32) { out[5] = s; out[6] = (int)(b >> 32); }
}

// deep-ish recursion to exercise scratch/stack
__device__ __noinline__ int rec(volatile char *p, int d) {
    volatile char buf[512];
    buf[d & 511] = (char)d;
    return d == 0 ? buf[0] + p[0] : rec(buf, d - 1) + 1;
}
__global__ void k_stack(int *out, int depth) {
    char seed[1] = {1};
    int r = rec(seed, depth);
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = r;
}

int main() {
    hipDeviceProp_t p; CK(hipGetDeviceProperties(&p, 0));
    printf("device            : %s (%s)\n", p.name, p.gcnArchName);
    printf("multiProcessorCount: %d\n", p.multiProcessorCount);
    printf("warpSize (host)    : %d\n", p.warpSize);
    printf("sharedMemPerBlock  : %zu\n", p.sharedMemPerBlock);
    printf("maxSharedPerMP     : %zu\n", p.maxSharedMemoryPerMultiProcessor);
    printf("totalGlobalMem     : %zu MiB\n", p.totalGlobalMem >> 20);
    printf("clockRate kHz      : %d  wallClock kHz: ", p.clockRate);
    int wc = 0; CK(hipDeviceGetAttribute(&wc, hipDeviceAttributeWallClockRate, 0)); printf("%d\n", wc);
    printf("cooperativeLaunch  : %d\n", p.cooperativeLaunch);

    int *d; CK(hipMalloc(&d, 64));
    hipLaunchKernelGGL(k_lanes, dim3(1), dim3(64), 0, 0, d);
    CK(hipDeviceSynchronize());
    int h[8] = {0}; CK(hipMemcpy(h, d, 7 * sizeof(int), hipMemcpyDeviceToHost));
    printf("warpSize (device)  : %d   smid: %d\n", h[0], h[1]);
    printf("wave0: ballot(0xffffffffull) popc=%d  ballot(~0ull) popc=%d  shfl src0=%d\n", h[2], h[4], h[3]);
    printf("wave1 (thread 32): shfl src0=%d (expect 132 if wave32)  ballot>>32=%d\n", h[5], h[6]);

    size_t want[] = {16384, 49152, 65536, 131072, 262144};
    for (size_t w : want) {
        hipError_t e = hipDeviceSetLimit(hipLimitStackSize, w);
        size_t got = 0; hipDeviceGetLimit(&got, hipLimitStackSize);
        printf("stack limit set %6zu -> %-22s got %zu\n", w, hipGetErrorString(e), got);
    }
    CK(hipDeviceSetLimit(hipLimitStackSize, 49152));
    hipEvent_t a, b; hipEventCreate(&a); hipEventCreate(&b);
    hipEventRecord(a);
    hipLaunchKernelGGL(k_stack, dim3(p.multiProcessorCount * 4), dim3(256), 0, 0, d, 60);
    hipError_t e = hipDeviceSynchronize();
    hipEventRecord(b); hipEventSynchronize(b); float ms = 0; hipEventElapsedTime(&ms, a, b);
    CK(hipMemcpy(h, d, 4, hipMemcpyDeviceToHost));
    printf("stack test (60 x 512B frames, 48K limit): %s, result %d, %.2f ms\n", hipGetErrorString(e), h[0], ms);
    return 0;
}
