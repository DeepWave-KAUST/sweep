
#include "common.cuh"
#include "../launch/launch.h"   // SWEEP_LAUNCH
#include "context.h"
#include "boundary/strip.cuh"
#include "../../core/check.h"
#include "../../core/device.h"
#include <cuda_runtime.h>
#include <stdio.h>

__global__ void add_source(
    float* __restrict__ u,          // (B, nz, nx)
    const float* __restrict__ source, // (B, nsrc, nt)
    const int* __restrict__ sources_loc,  // (B, nsrc, 2)
    int it,
    int nsrc,
    const SolverContext solver
) {
    int b = blockIdx.x;
    int s = blockIdx.y * blockDim.x + threadIdx.x;

    if (b >= solver.B || s >= nsrc) return;

    int base = (b * nsrc + s) * 2;
    int ix = sources_loc[base + 0];
    int iz = sources_loc[base + 1];

    if (ix < 0 || ix >= solver.nx || iz < 0 || iz >= solver.nz)
        return;

    long long spatial_size = (long long)solver.nx * solver.nz;
    long long u_idx = (long long)b * spatial_size + (long long)iz * solver.nx + ix;
    long long src_idx = ((long long)b * nsrc + s) * solver.nt + it;

    atomicAdd(&u[u_idx], source[src_idx]);

}


__global__ void add_body_force_rho_grad_correction(
    float* __restrict__ grad_rho,
    const float* __restrict__ adj_field,
    const float* __restrict__ rho,
    const float* __restrict__ source,
    const int* __restrict__ sources_loc,
    int amp_it,
    int nsrc,
    int loc_dim,
    const SolverContext solver
) {
    int b = blockIdx.x;
    int s = blockIdx.y * blockDim.x + threadIdx.x;

    if (b >= solver.B || s >= nsrc) return;
    if (amp_it < 0 || amp_it >= solver.nt) return;

    int base = (b * nsrc + s) * loc_dim;
    int ix = sources_loc[base + 0];
    int iz = sources_loc[base + loc_dim - 1];
    int iy = (loc_dim == 3) ? sources_loc[base + 1] : 0;

    if (ix < 0 || ix >= solver.nx || iz < 0 || iz >= solver.nz)
        return;
    if (loc_dim == 3 && (iy < 0 || iy >= solver.ny))
        return;

    long long spatial_size = (long long)solver.nx * solver.nz * (loc_dim == 3 ? solver.ny : 1);
    int row = (loc_dim == 3) ? (iz * solver.ny + iy) : iz;
    long long u_idx = (long long)b * spatial_size + (long long)row * solver.nx + ix;
    long long src_idx = ((long long)b * nsrc + s) * solver.nt + amp_it;

    atomicAdd(&grad_rho[u_idx],
              adj_field[u_idx] * source[src_idx] / rho[u_idx]);
}


__global__ void sub_receiver_rho_grad_correction(
    float* __restrict__ grad_rho,
    const float* __restrict__ fv_now,
    const float* __restrict__ fv_next,
    const float* __restrict__ rho,
    const float* __restrict__ adjoint_source,
    const int* __restrict__ receivers_loc,
    int it,
    int nrec,
    int loc_dim,
    int halo,
    const SolverContext solver
) {
    int b = blockIdx.x;
    int s = blockIdx.y * blockDim.x + threadIdx.x;

    if (b >= solver.B || s >= nrec) return;
    if (it < 0 || it >= solver.nt) return;

    int base = (b * nrec + s) * loc_dim;
    int ix = receivers_loc[base + 0];
    int iz = receivers_loc[base + loc_dim - 1];
    int iy = (loc_dim == 3) ? receivers_loc[base + 1] : 0;

    // Same guards the imaging kernels apply: outside the grid, or inside the
    // stencil halo they skip, nothing was imaged here so there is nothing to undo.
    if (ix < halo || ix >= solver.nx - halo ||
        iz < halo || iz >= solver.nz - halo)
        return;
    if (loc_dim == 3 && (iy < halo || iy >= solver.ny - halo))
        return;

    long long spatial_size = (long long)solver.nx * solver.nz * (loc_dim == 3 ? solver.ny : 1);
    int row = (loc_dim == 3) ? (iz * solver.ny + iy) : iz;
    long long u_idx = (long long)b * spatial_size + (long long)row * solver.nx + ix;
    long long src_idx = ((long long)b * nrec + s) * solver.nt + it;

    atomicAdd(&grad_rho[u_idx],
              -adjoint_source[src_idx] * (fv_now[u_idx] - fv_next[u_idx]) / rho[u_idx]);
}


__global__ void record_kernel(
    const float* __restrict__ u,        // (B, nz, nx)
    float* __restrict__ record,          // (B, nrec, nt)
    const int* __restrict__ receivers,   // (B, nrec, 2)
    int it,
    int nrec,
    SolverContext solver
) {
    int b = blockIdx.x;  
    int r = blockIdx.y * blockDim.x + threadIdx.x;

    if (b >= solver.B || r >= nrec) return;

    int base = (b * nrec + r) * 2;
    int ix = receivers[base + 0];
    int iz = receivers[base + 1];

    if (ix < 0 || ix >= solver.nx || iz < 0 || iz >= solver.nz)
        return;

    long long spatial_size = (long long)solver.nx * solver.nz;
    long long u_idx = (long long)b * spatial_size + (long long)iz * solver.nx + ix;
    long long rec_idx = ((long long)b * nrec + r) * solver.nt + it;

    record[rec_idx] = u[u_idx];
}

// The cell of a 2-D point list entry, or -1 off the grid.
__device__ __forceinline__ long long point_cell_2d(const int* __restrict__ loc, long long i,
                                                   const SolverContext& solver)
{
    const int ix = loc[i * 2 + 0];
    const int iz = loc[i * 2 + 1];
    if (ix < 0 || ix >= solver.nx || iz < 0 || iz >= solver.nz)
        return -1;
    return (long long)iz * solver.nx + ix;
}

__global__ void add_source_record(
    float* u, const float* __restrict__ source, const int* __restrict__ sources_loc, int nsrc,
    float* __restrict__ record, const int* __restrict__ receivers_loc, int nrec,
    int it, SolverContext solver)
{
    const int b = blockIdx.x;
    if (b >= solver.B) return;
    float* ub = u + (long long)b * solver.nx * solver.nz;
#if defined(SWEEP_HOST_CORE)
    for (int s = 0; s < nsrc; ++s) {
#else
    for (int s = threadIdx.x; s < nsrc; s += blockDim.x) {
#endif
        const long long i = (long long)b * nsrc + s;
        const long long c = point_cell_2d(sources_loc, i, solver);
        if (c >= 0) atomicAdd(&ub[c], source[i * solver.nt + it]);
    }
#if defined(SWEEP_HOST_CORE)
    for (int r = 0; r < nrec; ++r) {
#else
    __syncthreads();   // the block's sources are in before any receiver reads
    for (int r = threadIdx.x; r < nrec; r += blockDim.x) {
#endif
        const long long i = (long long)b * nrec + r;
        const long long c = point_cell_2d(receivers_loc, i, solver);
        if (c >= 0) record[i * solver.nt + it] = ub[c];
    }
}

__global__ void add_source_sample_grad(
    float* u, const float* __restrict__ source, const int* __restrict__ sources_loc, int nsrc,
    float* __restrict__ grad_source, const int* __restrict__ sample_loc, int nsamp,
    int it, SolverContext solver)
{
    const int b = blockIdx.x;
    if (b >= solver.B) return;
    float* ub = u + (long long)b * solver.nx * solver.nz;
#if defined(SWEEP_HOST_CORE)
    for (int s = 0; s < nsrc; ++s) {
#else
    for (int s = threadIdx.x; s < nsrc; s += blockDim.x) {
#endif
        const long long i = (long long)b * nsrc + s;
        const long long c = point_cell_2d(sources_loc, i, solver);
        if (c >= 0) atomicAdd(&ub[c], source[i * solver.nt + it]);
    }
#if defined(SWEEP_HOST_CORE)
    for (int s = 0; s < nsamp; ++s) {
#else
    __syncthreads();   // the adjoint source is in before the sampling reads
    for (int s = threadIdx.x; s < nsamp; s += blockDim.x) {
#endif
        const long long i = (long long)b * nsamp + s;
        const long long c = point_cell_2d(sample_loc, i, solver);
        if (c >= 0) grad_source[i * solver.nt + it] += ub[c];
    }
}

__global__ void add_source_3d(
    float* __restrict__ u,                 // (B, nz, ny, nx)
    const float* __restrict__ source,      // (B, nsrc, nt)
    const int* __restrict__ sources_loc,   // (B, nsrc, 3)
    int it,
    int nsrc,
    const SolverContext solver
) {
    int b = blockIdx.x;
    int s = blockIdx.y * blockDim.x + threadIdx.x;

    if (s >= nsrc) return;

    int base = (b * nsrc + s) * 3;

    int ix = sources_loc[base + 0];
    int iy = sources_loc[base + 1];
    int iz = sources_loc[base + 2];

    if (ix < 0 || ix >= solver.nx ||
        iy < 0 || iy >= solver.ny ||
        iz < 0 || iz >= solver.nz)
        return;

    long long spatial_size = (long long)solver.nx * solver.ny * solver.nz;

    long long u_idx = (long long)b * spatial_size
              + (long long)iz * solver.ny * solver.nx
              + iy * solver.nx
              + ix;

    long long src_idx = ((long long)b * nsrc + s) * solver.nt + it;

    atomicAdd(&u[u_idx], source[src_idx]);
}

__global__ void add_source_signed(
    float* __restrict__ u,          // (B, nz, nx)
    const float* __restrict__ source, // (B, nsrc, nt)
    const int* __restrict__ sources_loc,  // (B, nsrc, 2)
    int it,
    int nsrc,
    float sign,
    const SolverContext solver
) {
    int b = blockIdx.x;
    int s = blockIdx.y * blockDim.x + threadIdx.x;

    if (b >= solver.B || s >= nsrc) return;

    int base = (b * nsrc + s) * 2;
    int ix = sources_loc[base + 0];
    int iz = sources_loc[base + 1];

    if (ix < 0 || ix >= solver.nx || iz < 0 || iz >= solver.nz)
        return;

    long long spatial_size = (long long)solver.nx * solver.nz;
    long long u_idx = (long long)b * spatial_size + (long long)iz * solver.nx + ix;
    long long src_idx = ((long long)b * nsrc + s) * solver.nt + it;

    const float v = source[src_idx];
    atomicAdd(&u[u_idx], sign < 0.0f ? -v : v);   // exact sign flip, see common.cuh

}

__global__ void add_source_3d_signed(
    float* __restrict__ u,                 // (B, nz, ny, nx)
    const float* __restrict__ source,      // (B, nsrc, nt)
    const int* __restrict__ sources_loc,   // (B, nsrc, 3)
    int it,
    int nsrc,
    float sign,
    const SolverContext solver
) {
    int b = blockIdx.x;
    int s = blockIdx.y * blockDim.x + threadIdx.x;

    if (s >= nsrc) return;

    int base = (b * nsrc + s) * 3;

    int ix = sources_loc[base + 0];
    int iy = sources_loc[base + 1];
    int iz = sources_loc[base + 2];

    if (ix < 0 || ix >= solver.nx ||
        iy < 0 || iy >= solver.ny ||
        iz < 0 || iz >= solver.nz)
        return;

    long long spatial_size = (long long)solver.nx * solver.ny * solver.nz;

    long long u_idx = (long long)b * spatial_size
              + (long long)iz * solver.ny * solver.nx
              + iy * solver.nx
              + ix;

    long long src_idx = ((long long)b * nsrc + s) * solver.nt + it;

    const float v = source[src_idx];
    atomicAdd(&u[u_idx], sign < 0.0f ? -v : v);   // exact sign flip, see common.cuh
}

// See common.cuh.  Thread/source/sample indexing is add_source's, line for
// line; the only additions are the strip test and the sign.
__global__ void sub_source_in_restore_strip(
    float* __restrict__ u,
    const float* __restrict__ source,
    const int* __restrict__ sources_loc,
    int it,
    int nsrc,
    int width,
    int offset,
    int tangent_pad,
    const SolverContext solver
) {
    int b = blockIdx.x;
    int s = blockIdx.y * blockDim.x + threadIdx.x;

    if (b >= solver.B || s >= nsrc) return;

    int base = (b * nsrc + s) * 2;
    int ix = sources_loc[base + 0];
    int iz = sources_loc[base + 1];

    if (ix < 0 || ix >= solver.nx || iz < 0 || iz >= solver.nz)
        return;
    if (!bs_in_restore_strip_2d(solver, width, offset, tangent_pad, ix, iz))
        return;   // not overwritten by the restore: u already lacks s^it here

    long long spatial_size = (long long)solver.nx * solver.nz;
    long long u_idx = (long long)b * spatial_size + (long long)iz * solver.nx + ix;
    long long src_idx = ((long long)b * nsrc + s) * solver.nt + it;

    atomicAdd(&u[u_idx], -source[src_idx]);   // exact sign flip
}

__global__ void sub_source_in_restore_strip_3d(
    float* __restrict__ u,
    const float* __restrict__ source,
    const int* __restrict__ sources_loc,
    int it,
    int nsrc,
    int width,
    int offset,
    int tangent_pad,
    const SolverContext solver
) {
    int b = blockIdx.x;
    int s = blockIdx.y * blockDim.x + threadIdx.x;

    if (s >= nsrc) return;

    int base = (b * nsrc + s) * 3;

    int ix = sources_loc[base + 0];
    int iy = sources_loc[base + 1];
    int iz = sources_loc[base + 2];

    if (ix < 0 || ix >= solver.nx ||
        iy < 0 || iy >= solver.ny ||
        iz < 0 || iz >= solver.nz)
        return;
    if (!bs_in_restore_strip_3d(solver, width, offset, tangent_pad, ix, iy, iz))
        return;   // not overwritten by the restore: u already lacks s^it here

    long long spatial_size = (long long)solver.nx * solver.ny * solver.nz;

    long long u_idx = (long long)b * spatial_size
              + (long long)iz * solver.ny * solver.nx
              + iy * solver.nx
              + ix;

    long long src_idx = ((long long)b * nsrc + s) * solver.nt + it;

    atomicAdd(&u[u_idx], -source[src_idx]);   // exact sign flip
}

__global__ void record_kernel_3d(
    const float* __restrict__ u,           // (B, nz, ny, nx)
    float* __restrict__ record,            // (B, nrec, nt)
    const int* __restrict__ receivers,     // (B, nrec, 3)
    int it,
    int nrec,
    const SolverContext solver
) {
    int b = blockIdx.x;  

    int r = blockIdx.y * blockDim.x + threadIdx.x;

    if (b >= solver.B || r >= nrec) return;

    int base = (b * nrec + r) * 3;

    int ix = receivers[base + 0];
    int iy = receivers[base + 1];
    int iz = receivers[base + 2];

    if (ix < 0 || ix >= solver.nx ||
        iy < 0 || iy >= solver.ny ||
        iz < 0 || iz >= solver.nz)
        return;

    long long spatial_size = (long long)solver.nx * solver.ny * solver.nz;

    long long u_idx = (long long)b * spatial_size
              + (long long)iz * solver.ny * solver.nx
              + iy * solver.nx
              + ix;

    long long rec_idx = ((long long)b * nrec + r) * solver.nt + it;

    record[rec_idx] = u[u_idx];
}

__global__ void set_boundary_zeros(
    float* __restrict__ u,           // (B, nz, nx)
    int width,
    int nx,
    int nz,
    bool fs_top,       // per-face free-surface flags: a free-surface face is
    bool fs_bottom,    // NOT zeroed (its boundary band holds the image mirror).
    bool fs_left,
    bool fs_right,
    int cut_mask       // DD cut faces keep their rim (neighbour tile data)
)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;
    int b  = blockIdx.z;

    if (ix >= nx || iz >= nz) return;

    int spatial = nx * nz;
    float* u_b = u + b * spatial;

    int halo = width;

    // DD cut faces (cut_mask bits: 0=x_lo, 1=x_hi, 2=z_lo, 3=z_hi) keep
    // their rim values — the neighbour tile's data lives there.
    bool left   = (ix < halo)        && !(cut_mask & 1);
    bool right  = (ix >= nx - halo)  && !(cut_mask & 2);
    bool bottom = (iz >= nz - halo)  && !(cut_mask & 8);
    bool top    = (iz < halo)        && !(cut_mask & 4);

    // Zero a boundary cell unless every face it belongs to is a free surface.
    bool zero = (left && !fs_left) || (right && !fs_right) ||
                (top && !fs_top) || (bottom && !fs_bottom);
    if (zero)
    {
        int idx = iz * nx + ix;
        u_b[idx] = 0.f;
    }
}

__global__ void second_time_difference_kernel(
    float* __restrict__ out, const float* __restrict__ next,
    const float* __restrict__ now, const float* __restrict__ prev, int64_t n)
{
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (next[i] - 2.0f * now[i]) + prev[i];
}

void second_time_difference(const Buf& out, const Buf& next, const Buf& now, const Buf& prev)
{
    SWEEP_CHECK(out.defined() && next.defined() && now.defined() && prev.defined(),
                "second_time_difference expects defined buffers");
    const int64_t n = out.numel();
    SWEEP_CHECK(next.numel() == n && now.numel() == n && prev.numel() == n,
                "second_time_difference expects matching numel (", n, ", ", next.numel(), ", ",
                now.numel(), ", ", prev.numel(), ")");
    SWEEP_CHECK(out.is_contiguous() && next.is_contiguous() && now.is_contiguous() && prev.is_contiguous(),
                "second_time_difference expects contiguous buffers");
    if (n == 0) return;
    constexpr int kThreads = 256;
    const unsigned blocks = static_cast<unsigned>((n + kThreads - 1) / kThreads);
    SWEEP_LAUNCH(second_time_difference_kernel, blocks, kThreads,
        out.data_ptr<float>(), next.data_ptr<float>(), now.data_ptr<float>(), prev.data_ptr<float>(), n);
    SWEEP_CUDA_CHECK(cudaGetLastError());
}

