#pragma once
// Recording the whole-Earth solver's stations (globe_record.cu).
#include <cuda_runtime.h>

namespace sem3d {

// seis_c[r nt + n] = sum_j u_c[G[r, j]] W[r, j] for the three components at once: one warp
// per receiver, its lanes over the m weights, a fixed-order shuffle reduction
void globe_record3_launch(const float* const u[3], const long* G, const float* W,
                          float* const seis[3], int n, int nt, int nrec, int m, cudaStream_t st);

} // namespace sem3d
