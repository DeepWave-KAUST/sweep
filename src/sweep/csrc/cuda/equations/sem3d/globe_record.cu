// Recording the whole-Earth solver's stations: one warp per receiver, the three
// components together. (The 2-D recorder, one thread per receiver summing its
// ngll^3 = 125 weights in turn for one component, left 129 stations latency-bound at
// three 28 us launches a step on an A100.)
#include "globe_record.h"

namespace sem3d {
namespace {

__global__ void globe_record3(const float* __restrict__ ux, const float* __restrict__ uy,
                              const float* __restrict__ uz, const long* __restrict__ G,
                              const float* __restrict__ W, float* __restrict__ sx,
                              float* __restrict__ sy, float* __restrict__ sz, int n, int nt,
                              int nrec, int m)
{
    const int r = static_cast<int>((static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5);
    const int lane = threadIdx.x & 31;
    if (r >= nrec) return;                           // whole warps: the shuffles stay full
    const long base = static_cast<long>(r) * m;
    float ax = 0.f, ay = 0.f, az = 0.f;
    for (int j = lane; j < m; j += 32) {
        const long g = G[base + j];
        const float w = W[base + j];
        ax += ux[g] * w; ay += uy[g] * w; az += uz[g] * w;
    }
    for (int o = 16; o > 0; o >>= 1) {
        ax += __shfl_down_sync(0xffffffffu, ax, o);
        ay += __shfl_down_sync(0xffffffffu, ay, o);
        az += __shfl_down_sync(0xffffffffu, az, o);
    }
    if (lane == 0) {
        const long k = static_cast<long>(r) * nt + n;
        sx[k] = ax; sy[k] = ay; sz[k] = az;
    }
}

} // namespace

void globe_record3_launch(const float* const u[3], const long* G, const float* W,
                          float* const seis[3], int n, int nt, int nrec, int m, cudaStream_t st)
{
    if (nrec <= 0) return;
    constexpr int threads = 128;                     // four receivers a block
    const long warps = static_cast<long>(nrec) * 32;
    const int blocks = static_cast<int>((warps + threads - 1) / threads);
    globe_record3<<<blocks, threads, 0, st>>>(u[0], u[1], u[2], G, W, seis[0], seis[1], seis[2],
                                               n, nt, nrec, m);
}

} // namespace sem3d
