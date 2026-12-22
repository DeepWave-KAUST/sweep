#pragma once
#include "../../launch/by_order.cuh"
#include "../../launch/cell_path.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include "../../operators/staggered.cuh"
#include "../../operators/gradient.cuh"
#include "../../common/context.h"
#include "../../common/elastic.h"
#include "../../common/elastic_free_surface.cuh"

#define LAUNCH_ELASTIC_VELOCITY(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(elastic_velocity_kernel_by_order, order, grid, block, __VA_ARGS__)


#define LAUNCH_ELASTIC_STRESS(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(elastic_stress_kernel_by_order, order, grid, block, __VA_ARGS__)

#define LAUNCH_ELASTIC_VELOCITY_NOPML(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(elastic_velocity_kernel_nopml_by_order, order, grid, block, __VA_ARGS__)

#define LAUNCH_ELASTIC_STRESS_NOPML(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(elastic_stress_kernel_nopml_by_order, order, grid, block, __VA_ARGS__)

#define LAUNCH_CALCULATE_GRAD_ELASTIC_BS(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(calculate_grad_elastic_bs_by_order, order, grid, block, __VA_ARGS__)

#define LAUNCH_CALCULATE_GRAD_ELASTIC_NOBS(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(calculate_grad_elastic_nobs_by_order, order, grid, block, __VA_ARGS__)

#define LAUNCH_ELASTIC_STRESS_ADJOINT_PREPARE(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(elastic_stress_adjoint_prepare_by_order, order, grid, block, __VA_ARGS__)

#define LAUNCH_ELASTIC_STRESS_ADJOINT_APPLY(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(elastic_stress_adjoint_apply_by_order, order, grid, block, __VA_ARGS__)

#define LAUNCH_ELASTIC_VELOCITY_ADJOINT_PREPARE(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(elastic_velocity_adjoint_prepare_by_order, order, grid, block, __VA_ARGS__)

#define LAUNCH_ELASTIC_VELOCITY_ADJOINT_APPLY(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(elastic_velocity_adjoint_apply_by_order, order, grid, block, __VA_ARGS__)


// One cell of elastic_velocity_kernel: everything after the kernel's guards
// (launch/cell_path.h).  Interior box: the in_pml test's interior, inside the
// FS helpers' forward box (common/host_rows.h elastic_fs_box_2d); FS faces
// as the ELASTIC_FS_Z / ELASTIC_FS_X flags; no optional output.
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void elastic_velocity_cell(
    int ix, int iz, int b,
    const ElasticWavefieldPointer& wf,
    const float* __restrict__ rho,
    const SGradParam& grad_ctx,
    const ElasticCPMLPointer& cpml,
    const SolverContext& solver
)
{
    constexpr bool is_runtime = (Order == -1);
    constexpr int  M_static   = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : M_static;

    int spatial_size = solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;

    auto f = wf.offset(b, spatial_size);

    const float* rho_b = rho + b * spatial_size;

    float dsxx_dx = elastic_fs_sgradient_x_2d<Order, DIFF_FORWARD, Path> (f.sxx, ix, iz, grad_ctx, solver, true);
    float dsxz_dz = elastic_top_fs_sgradient_z_2d<Order, DIFF_BACKWARD, Path>(f.sxz, ix, iz, grad_ctx, solver, true, true);
    float dsxz_dx = elastic_fs_sgradient_x_2d<Order, DIFF_BACKWARD, Path>(f.sxz, ix, iz, grad_ctx, solver, true, true);
    float dszz_dz = elastic_top_fs_sgradient_z_2d<Order, DIFF_FORWARD, Path> (f.szz, ix, iz, grad_ctx, solver, true);

    float inv_rho = 1.f / rho_b[idx];

    // Position-based PML / interior split. All ax/bx CPML coefficients vanish
    // outside the PML band, so the auxiliary fields m_szzz/m_sxzx/m_sxzz/m_sxxx
    // become 0 → 0 in the interior. Skip the four reads + four writes.
    // Per-edge PML band, with DD cut faces switched off entirely: a cut face
    // has zero PML coefficients, so its cells must take the fast path too
    // (matches the backward kernels).  With cut_mask == 0 each ``!cut_*``
    // vanishes and this is exactly the per-edge band; with fs_faces == -1 on
    // top of that, the legacy symmetric split, bit-for-bit.
    bool in_pml = false;
    if constexpr (!interior_path<Path>)
        in_pml = (!solver.cut_x_lo() && ix < solver.padLo(2) + halo) ||
                 (!solver.cut_x_hi() && ix >= solver.nx - solver.padHi(2) - halo - solver.sg_hi(2)) ||
                 (!solver.cut_z_lo() && iz < solver.padLo(0) + halo) ||
                 (!solver.cut_z_hi() && iz >= solver.nz - solver.padHi(0) - halo - solver.sg_hi(0));

    if (!in_pml) {
        f.vx[idx] += solver.dt * inv_rho * (dsxx_dx + dsxz_dz);
        f.vz[idx] += solver.dt * inv_rho * (dsxz_dx + dszz_dz);
        return;
    }

    float az = cpml.az[iz];
    float bz = cpml.bz[iz];
    float azh = cpml.azh[iz];
    float bzh = cpml.bzh[iz];

    float ax = cpml.ax[ix];
    float bx = cpml.bx[ix];
    float axh = cpml.axh[ix];
    float bxh = cpml.bxh[ix];

    // Memory variables live in per-axis slabs: reads go through rd() (out of
    // the band every coefficient is exactly zero, so the clamped read value
    // is irrelevant), the updated value is carried in a register (the legacy
    // __restrict__ re-read was register-forwarded anyway), and stores are
    // gated by stored() -- outside the band they wrote exact zeros.  The
    // float expression tree is unchanged.
    long xi = solver.aux_rd_x2(iz, ix);
    long zi = solver.aux_rd_z2(iz, ix);
    bool st_x = solver.aux_x.stored(ix);
    bool st_z = solver.aux_z.stored(iz);

    float m_szzz = azh * f.m_szzz[zi] + bzh * dszz_dz;
    if (st_z) f.m_szzz[zi] = m_szzz;
    dszz_dz += m_szzz;
    float m_sxzx = ax * f.m_sxzx[xi] + bx * dsxz_dx;
    if (st_x) f.m_sxzx[xi] = m_sxzx;
    dsxz_dx += m_sxzx;

    float m_sxzz = az * f.m_sxzz[zi] + bz * dsxz_dz;
    if (st_z) f.m_sxzz[zi] = m_sxzz;
    dsxz_dz += m_sxzz;
    float m_sxxx = axh * f.m_sxxx[xi] + bxh * dsxx_dx;
    if (st_x) f.m_sxxx[xi] = m_sxxx;
    dsxx_dx += m_sxxx;

    f.vx[idx] += solver.dt * inv_rho *
        (dsxx_dx + dsxz_dz);

    f.vz[idx] += solver.dt * inv_rho *
        (dsxz_dx + dszz_dz);
}

// Forward velocity stencil launches with block(32,8)=256 threads.  Baseline
// ~48 regs / ~53% occupancy on V100 (Volta) — register/occupancy-bound, not
// spill-bound.  Capping at 256 threads/block with minBlocks=8 forces the
// compiler to <=32 regs, lifting occupancy to ~90% (a measured forward win,
// elastic2d 1.19->1.03 vs deepwave on V100).  Math-identical: no effect on
// the adjoint or gradient.
template<int Order>
__global__ void __launch_bounds__(256, 8) elastic_velocity_kernel(
    ElasticWavefieldPointer wf,
    const float* __restrict__ rho,

    SGradParam grad_ctx,
    ElasticCPMLPointer cpml,
    SolverContext solver
)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;
    int b  = blockIdx.z;

    if (ix >= solver.nx || iz >= solver.nz) return;

    constexpr bool is_runtime = (Order == -1);
    constexpr int  M_static   = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : M_static;

    if (ix < halo || ix >= solver.nx - halo ||
        iz < halo || iz >= solver.nz - halo)
        return;

    elastic_velocity_cell<Order>(ix, iz, b, wf, rho, grad_ctx, cpml, solver);
}

using elastic_velocity_kernel_fn = void (*)(ElasticWavefieldPointer, const float*,
    SGradParam, ElasticCPMLPointer, SolverContext);
SWEEP_BY_ORDER_DECL(elastic_velocity_kernel_fn, elastic_velocity_kernel_by_order);

// One cell of elastic_stress_kernel: everything after the kernel's guards
// (launch/cell_path.h).  Interior box: the in_pml test's interior, inside the
// FS helpers' forward box (common/host_rows.h elastic_fs_box_2d, which also
// keeps the surface rows/columns -- the traction BC -- out); FS faces as the
// ELASTIC_FS_Z / ELASTIC_FS_X flags; optional output: u_this.
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void elastic_stress_cell(
    int ix, int iz, int b,
    const ElasticWavefieldPointer& wf,
    const float* __restrict__ lambda,
    const float* __restrict__ mu,
    float* __restrict__ u_this,
    const SGradParam& grad_ctx,
    const ElasticCPMLPointer& cpml,
    const SolverContext& solver
)
{
    constexpr bool is_runtime = (Order == -1);
    constexpr int  M_static   = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : M_static;

    int spatial_size = solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;

    auto f = wf.offset(b, spatial_size);
    float* u_this_b = optional_output<Path>(u_this) ? u_this + b * spatial_size : nullptr;

    const float* lam_b = lambda + b * spatial_size;
    const float* mu_b  = mu     + b * spatial_size;

    float dvx_dx = elastic_fs_sgradient_x_2d<Order, DIFF_BACKWARD, Path> (f.vx, ix, iz, grad_ctx, solver, true, true);
    float dvz_dz = elastic_top_fs_sgradient_z_2d<Order, DIFF_BACKWARD, Path>(f.vz, ix, iz, grad_ctx, solver, true, true);
    float dvx_dz = elastic_top_fs_sgradient_z_2d<Order, DIFF_FORWARD, Path> (f.vx, ix, iz, grad_ctx, solver, false);
    float dvz_dx = elastic_fs_sgradient_x_2d<Order, DIFF_FORWARD, Path>  (f.vz, ix, iz, grad_ctx, solver, false);

    float lam = lam_b[idx];
    float mu_ = mu_b[idx];

    bool in_pml = false;
    if constexpr (!interior_path<Path>) {
        // PML / interior split.  Keep each active z free-surface row INSIDE the
        // in_pml (full-path) zone so the traction BC (σzz=σxz=0, Robertsson σxx)
        // fires after the PML update.
        int z_lo = solver.fsLo(0) ? (solver.phys_z0() + 1) : (solver.padLo(0) + halo);
        int z_hi = solver.fsHi(0) ? elastic_z_bottom_surface_row(solver)
                                  : (solver.nz - solver.padHi(0) - halo - solver.sg_hi(0));
        // Same treatment for the x (left/right) free-surface columns: keep the
        // surface column INSIDE the in_pml (full-path) zone so the x-face traction
        // BC (σxx=σxz=0, Robertsson σzz) fires.  Bit-identical to the old
        // ``padLo(2)+halo`` / ``nx-padHi(2)-halo`` bounds when no x face is free.
        int x_lo = solver.fsLo(2) ? (elastic_x_left_surface_col(solver) + 1)
                                  : (solver.padLo(2) + halo);
        int x_hi = solver.fsHi(2) ? elastic_x_right_surface_col(solver)
                                  : (solver.nx - solver.padHi(2) - halo - solver.sg_hi(2));
        // A DD cut face carries no PML and no free surface, so it drops out of the
        // test entirely; cut_mask == 0 leaves the per-edge bounds untouched.
        in_pml = (!solver.cut_x_lo() && ix < x_lo) ||
                 (!solver.cut_x_hi() && ix >= x_hi) ||
                 (!solver.cut_z_lo() && iz < z_lo) ||
                 (!solver.cut_z_hi() && iz >= z_hi);
    }

    if (!in_pml) {
        f.sxx[idx] += solver.dt * ((lam + 2.f*mu_) * dvx_dx + lam * dvz_dz);
        f.szz[idx] += solver.dt * ((lam + 2.f*mu_) * dvz_dz + lam * dvx_dx);
        f.sxz[idx] += solver.dt * mu_ * (dvx_dz + dvz_dx);
        if (optional_output<Path>(u_this_b)) {
            int comp_stride  = solver.B * spatial_size;
            u_this_b[0 * comp_stride + idx] = f.vx[idx];
            u_this_b[1 * comp_stride + idx] = f.vz[idx];
        }
        return;
    }

    float az = cpml.az[iz];
    float bz = cpml.bz[iz];
    float azh = cpml.azh[iz];
    float bzh = cpml.bzh[iz];

    float ax = cpml.ax[ix];
    float bx = cpml.bx[ix];
    float axh = cpml.axh[ix];
    float bxh = cpml.bxh[ix];

    // Slab-resident memory variables: see elastic_velocity_kernel.
    long xi = solver.aux_rd_x2(iz, ix);
    long zi = solver.aux_rd_z2(iz, ix);
    bool st_x = solver.aux_x.stored(ix);
    bool st_z = solver.aux_z.stored(iz);

    float m_vzz = az * f.m_vzz[zi] + bz * dvz_dz;
    if (st_z) f.m_vzz[zi] = m_vzz;
    dvz_dz += m_vzz;
    float m_vxx = ax * f.m_vxx[xi] + bx * dvx_dx;
    if (st_x) f.m_vxx[xi] = m_vxx;
    dvx_dx += m_vxx;

    f.sxx[idx] += solver.dt *
        ((lam + 2.f*mu_) * dvx_dx +
         lam * dvz_dz);

    f.szz[idx] += solver.dt *
        ((lam + 2.f*mu_) * dvz_dz +
         lam * dvx_dx);

    float m_vxz = azh * f.m_vxz[zi] + bzh * dvx_dz;
    if (st_z) f.m_vxz[zi] = m_vxz;
    dvx_dz += m_vxz;
    float m_vzx = axh * f.m_vzx[xi] + bxh * dvz_dx;
    if (st_x) f.m_vzx[xi] = m_vzx;
    dvz_dx += m_vzx;

    f.sxz[idx] += solver.dt *
        mu_ * (dvx_dz + dvz_dx);

    // Per-face traction BC.  z faces (top/bottom): Robertsson σxx fix, then
    // σzz=σxz=0.  x faces (left/right): Robertsson σzz fix (x<->z swap), then
    // σxx=σxz=0.  Robertsson corrections first, zeroing after, so a z∩x corner
    // ends σxx=σzz=σxz=0 (matches the eager post-step zeroing order).
    bool is_z_fs = elastic_is_top_free_surface_row<Path>(solver, iz);
    bool is_x_fs = elastic_is_x_free_surface_col<Path>(solver, ix);
    if (is_z_fs) f.sxx[idx] += -solver.dt * lam * (lam / (lam + 2.f*mu_) * dvx_dx + dvz_dz);
    if (is_x_fs) f.szz[idx] += -solver.dt * lam * (lam / (lam + 2.f*mu_) * dvz_dz + dvx_dx);
    if (is_z_fs) f.szz[idx] = 0.f;                                   // normal stress: on-surface node
    if (is_x_fs) f.sxx[idx] = 0.f;
    if (elastic_fs_zero_shear<Path>(solver, ix, iz)) f.sxz[idx] = 0.f;     // shear: high-side face only

    if (u_this_b) {
        int comp_stride  = solver.B * spatial_size;
        u_this_b[0 * comp_stride + idx] = f.vx[idx];
        u_this_b[1 * comp_stride + idx] = f.vz[idx];
    }

}

// Forward stress stencil: same block(32,8)=256, same register/occupancy
// regime as elastic_velocity_kernel above.  Cap at 256/block, minBlocks=8
// (<=32 regs) to lift occupancy.  Math-identical (forward-only change).
template<int Order>
__global__ void __launch_bounds__(256, 8) elastic_stress_kernel(
    ElasticWavefieldPointer wf,
    const float* __restrict__ lambda,
    const float* __restrict__ mu,
    float* __restrict__ u_this,

    SGradParam grad_ctx,
    ElasticCPMLPointer cpml,
    SolverContext solver
)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;
    int b  = blockIdx.z;

    if (ix >= solver.nx || iz >= solver.nz) return;

    constexpr bool is_runtime = (Order == -1);
    constexpr int  M_static   = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : M_static;

    if (ix < halo || ix >= solver.nx - halo ||
        iz < halo || iz >= solver.nz - halo)
        return;

    elastic_stress_cell<Order>(ix, iz, b, wf, lambda, mu, u_this, grad_ctx, cpml, solver);
}

using elastic_stress_kernel_fn = void (*)(ElasticWavefieldPointer, const float*,
    const float*, float*, SGradParam, ElasticCPMLPointer, SolverContext);
SWEEP_BY_ORDER_DECL(elastic_stress_kernel_fn, elastic_stress_kernel_by_order);

// Compact copy of the physical box's restore strips (width w* per non-cut
// face) of vx/vz into the boundary-saving carriers: the box cells the NOPML
// kernel below does not compute.  Launched BEFORE the reverse update.
// (Defined in kernels.cu: a definition here is compiled into every TU that
// includes this header.)
__global__ void elastic_capture_strips_2d(
    const float* __restrict__ vx, const float* __restrict__ vz,
    float* __restrict__ fvx, float* __restrict__ fvz,
    int nx, int nz, int x0, int x1, int z0, int z1,
    int wxl, int wxh, int wzl, int wzh);

// One cell of elastic_velocity_kernel_nopml: everything after the kernel's
// guards (launch/cell_path.h).  Interior box: the guard box inside the FS
// helpers' forward box (common/host_rows.h elastic_fs_box_2d); FS faces as the
// ELASTIC_FS_Z / ELASTIC_FS_X flags; optional output: the carriers (fvx_prev
// decides for both, as the kernel tests).
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void elastic_velocity_nopml_cell(
    int ix, int iz, int b,
    const ElasticWavefieldPointer& wf,
    const float* __restrict__ rho,
    const SGradParam& grad_ctx,
    const SolverContext& solver,
    float* __restrict__ fvx_prev,
    float* __restrict__ fvz_prev
)
{
    int spatial_size = solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;

    // Wavefields
    auto f = wf.offset(b, spatial_size);

    const float* rho_b = rho + b * spatial_size;

    float dsxx_dx = elastic_fs_sgradient_x_2d<Order, DIFF_FORWARD, Path> (f.sxx, ix, iz, grad_ctx, solver, true);
    float dsxz_dz = elastic_top_fs_sgradient_z_2d<Order, DIFF_BACKWARD, Path>(f.sxz, ix, iz, grad_ctx, solver, true, true);
    float dsxz_dx = elastic_fs_sgradient_x_2d<Order, DIFF_BACKWARD, Path>(f.sxz, ix, iz, grad_ctx, solver, true, true);
    float dszz_dz = elastic_top_fs_sgradient_z_2d<Order, DIFF_FORWARD, Path> (f.szz, ix, iz, grad_ctx, solver, true);

    float inv_rho = 1.f / rho_b[idx];

    if (optional_output<Path>(fvx_prev)) {
        fvx_prev[b * spatial_size + idx] = f.vx[idx];
        fvz_prev[b * spatial_size + idx] = f.vz[idx];
    }

    f.vx[idx] -= solver.dt * inv_rho *
        (dsxx_dx + dsxz_dz);

    f.vz[idx] -= solver.dt * inv_rho *
        (dsxz_dx + dszz_dz);
}

template<int Order>
__global__ void elastic_velocity_kernel_nopml(
    ElasticWavefieldPointer wf,
    const float* __restrict__ rho,
    SGradParam grad_ctx,
    SolverContext solver,
    // Boundary-saving carriers: receive v(it+1) (the value loaded below)
    // before the in-place reverse update.  nullptr = plain reconstruction.
    float* __restrict__ fvx_prev = nullptr,
    float* __restrict__ fvz_prev = nullptr
)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;
    int b  = blockIdx.z;

    if (ix >= solver.nx || iz >= solver.nz) return;

    int M;
    if constexpr (Order == -1) {
        M = solver.M;
    } else {
        M = Order / 2;
    }

    // Per-side exclusion bands.  A face narrows to the stencil halo M for
    // either of two independent reasons: it is a free surface (its band holds
    // the image mirror), or it is a DD cut (no PML at a cut, the restore skips
    // the cut-face strip, and the cut-adjacent cells are reconstructed by the
    // plain reverse stencil reading the per-phase exchanged M-halo — see
    // acoustic2nd_nopml).  Otherwise it keeps the full PML band + saved strip.
    int halo = solver.abcn + M+1;

    int z_lo = (solver.cut_z_lo() || solver.fsLo(0)) ? M : halo;
    int z_hi = (solver.cut_z_hi() || solver.fsHi(0)) ? M : halo;
    int x_lo = (solver.cut_x_lo() || solver.fsLo(2)) ? M : halo;
    int x_hi = (solver.cut_x_hi() || solver.fsHi(2)) ? M : halo;
    if (ix < x_lo || ix >= solver.nx - x_hi || iz < z_lo || iz >= solver.nz - z_hi)
        return;

    elastic_velocity_nopml_cell<Order>(ix, iz, b, wf, rho, grad_ctx, solver, fvx_prev, fvz_prev);
}

using elastic_velocity_kernel_nopml_fn = void (*)(ElasticWavefieldPointer, const float*,
    SGradParam, SolverContext, float*, float*);
SWEEP_BY_ORDER_DECL(elastic_velocity_kernel_nopml_fn, elastic_velocity_kernel_nopml_by_order);

// One cell of elastic_stress_kernel_nopml: everything after the kernel's
// guards (launch/cell_path.h).  Interior box: the guard box inside the FS
// helpers' forward box (common/host_rows.h elastic_fs_box_2d); FS faces as the
// ELASTIC_FS_Z / ELASTIC_FS_X flags; no optional output.
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void elastic_stress_nopml_cell(
    int ix, int iz, int b,
    const ElasticWavefieldPointer& wf,
    const float* __restrict__ lambda,
    const float* __restrict__ mu,
    const SGradParam& grad_ctx,
    const SolverContext& solver
)
{
    int spatial_size = solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;

    // Wavefields
    auto f = wf.offset(b, spatial_size);

    const float* lam_b = lambda + b * spatial_size;
    const float* mu_b  = mu     + b * spatial_size;

    float dvx_dx = elastic_fs_sgradient_x_2d<Order, DIFF_BACKWARD, Path> (f.vx, ix, iz, grad_ctx, solver, true, true);
    float dvz_dz = elastic_top_fs_sgradient_z_2d<Order, DIFF_BACKWARD, Path>(f.vz, ix, iz, grad_ctx, solver, true, true);
    float dvx_dz = elastic_top_fs_sgradient_z_2d<Order, DIFF_FORWARD, Path> (f.vx, ix, iz, grad_ctx, solver, false);
    float dvz_dx = elastic_fs_sgradient_x_2d<Order, DIFF_FORWARD, Path>  (f.vz, ix, iz, grad_ctx, solver, false);

    float lam = lam_b[idx];
    float mu_ = mu_b[idx];

    f.sxx[idx] -= solver.dt *
        ((lam + 2.f*mu_) * dvx_dx +
         lam * dvz_dz);

    f.szz[idx] -= solver.dt *
        ((lam + 2.f*mu_) * dvz_dz +
         lam * dvx_dx);

    f.sxz[idx] -= solver.dt *
        mu_ * (dvx_dz + dvz_dx);
}

template<int Order>
__global__ void elastic_stress_kernel_nopml(
    ElasticWavefieldPointer wf,
    const float* __restrict__ lambda,
    const float* __restrict__ mu,

    SGradParam grad_ctx,
    SolverContext solver
)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;
    int b  = blockIdx.z;

    if (ix >= solver.nx || iz >= solver.nz) return;

    int M;
    if constexpr (Order == -1) {
        M = solver.M;
    } else {
        M = Order / 2;
    }

    // Per-side exclusion bands.  A face narrows to the stencil halo M for
    // either of two independent reasons: it is a free surface (its band holds
    // the image mirror), or it is a DD cut (no PML at a cut, the restore skips
    // the cut-face strip, and the cut-adjacent cells are reconstructed by the
    // plain reverse stencil reading the per-phase exchanged M-halo — see
    // acoustic2nd_nopml).  Otherwise it keeps the full PML band + saved strip.
    int halo = solver.abcn + M+1;

    int z_lo = (solver.cut_z_lo() || solver.fsLo(0)) ? M : halo;
    int z_hi = (solver.cut_z_hi() || solver.fsHi(0)) ? M : halo;
    int x_lo = (solver.cut_x_lo() || solver.fsLo(2)) ? M : halo;
    int x_hi = (solver.cut_x_hi() || solver.fsHi(2)) ? M : halo;
    if (ix < x_lo || ix >= solver.nx - x_hi || iz < z_lo || iz >= solver.nz - z_hi)
        return;

    elastic_stress_nopml_cell<Order>(ix, iz, b, wf, lambda, mu, grad_ctx, solver);
}

using elastic_stress_kernel_nopml_fn = void (*)(ElasticWavefieldPointer, const float*,
    const float*, SGradParam, SolverContext);
SWEEP_BY_ORDER_DECL(elastic_stress_kernel_nopml_fn, elastic_stress_kernel_nopml_by_order);

// One cell of elastic_stress_adjoint_prepare: everything after the kernel's
// bounds guard (launch/cell_path.h).  Interior box: the in_pml test's
// interior, inside the FS helpers' forward box (common/host_rows.h
// elastic_fs_box_2d: no surface row/column, so no traction transpose, and
// the imaging stencils mirror nothing) and, with imaging, inside the physical
// box; FS faces as the ELASTIC_FS_Z / ELASTIC_FS_X flags; optional output:
// the fused imaging (grad_vp_out decides for all ten pointers).
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void elastic_stress_adjoint_prepare_cell(
    int ix, int iz, int b,
    const ElasticWavefieldPointer& wf,
    const float* __restrict__ lambda,
    const float* __restrict__ mu,
    const ElasticCPMLPointer& cpml,
    const SolverContext& solver,
    float* __restrict__ qxx,
    float* __restrict__ qzz,
    float* __restrict__ qxz,
    float* __restrict__ qzx,
    const SGradParam& grad_ctx,
    const float* __restrict__ grad_fvx,         // fused imaging: see the kernel
    const float* __restrict__ grad_fvz,
    const float* __restrict__ grad_fvx_prev,
    const float* __restrict__ grad_fvz_prev,
    const float* __restrict__ grad_vp_model,
    const float* __restrict__ grad_vs_model,
    const float* __restrict__ grad_rho_model,
    float* __restrict__ grad_vp_out,
    float* __restrict__ grad_vs_out,
    float* __restrict__ grad_rho_out
)
{
    constexpr bool is_runtime = (Order == -1);
    constexpr int  M_static   = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : M_static;

    int spatial_size = solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;

    auto f = wf.offset(b, spatial_size);

    const float* lam_b = lambda + b * spatial_size;
    const float* mu_b  = mu     + b * spatial_size;
    float* qxx_b = qxx + b * spatial_size;
    float* qzz_b = qzz + b * spatial_size;
    float* qxz_b = qxz + b * spatial_size;
    float* qzx_b = qzx + b * spatial_size;

    float lam = lam_b[idx];
    float mu_ = mu_b[idx];

    bool is_z_fs = elastic_is_top_free_surface_row<Path>(solver, iz);
    bool is_x_fs = elastic_is_x_free_surface_col<Path>(solver, ix);
    float bar_sxx = f.sxx[idx];
    float bar_szz = f.szz[idx];
    float bar_sxz = f.sxz[idx];
    if (is_z_fs) { bar_szz = 0.f; f.szz[idx] = 0.f; }
    if (is_x_fs) { bar_sxx = 0.f; f.sxx[idx] = 0.f; }
    if (elastic_fs_zero_shear<Path>(solver, ix, iz)) { bar_sxz = 0.f; f.sxz[idx] = 0.f; }  // shear: high-side only

    // --- FUSED gradient imaging (full-mode only) -----------------------------
    // Equivalent to a calculate_grad_elastic_nobs launch for this reverse step.
    // calculate_grad skips the halo entirely (ix/iz in [halo, n-halo)); replicate
    // that so the folded contribution is bit-identical (halo adjoint cells carry
    // no gradient there).  bar_sxx/bar_szz/bar_sxz above already equal
    // calculate_grad's a.sxx[idx] / bar_szz / bar_sxz (same FS-row zeroing), and
    // f.vx[idx]/f.vz[idx] are the un-mutated post-source adjoint velocities.
    bool image;
    if constexpr (interior_path<Path>)   // the box is inside the physical box
        image = optional_output<Path>(grad_vp_out);
    else
        image = grad_vp_out != nullptr &&
            ix >= solver.phys_x0() && ix < solver.phys_x1() &&
            iz >= solver.phys_z0() && iz < solver.phys_z1();   // physical box only
    if (image) {
        const float* fvx_b      = grad_fvx      + b * spatial_size;
        const float* fvz_b      = grad_fvz      + b * spatial_size;
        const float* fvx_prev_b = grad_fvx_prev + b * spatial_size;
        const float* fvz_prev_b = grad_fvz_prev + b * spatial_size;
        const float* vp_b       = grad_vp_model + b * spatial_size;
        const float* vs_b       = grad_vs_model + b * spatial_size;
        const float* rho_b      = grad_rho_model+ b * spatial_size;
        float* grad_vp_b        = grad_vp_out   + b * spatial_size;
        float* grad_vs_b        = grad_vs_out   + b * spatial_size;
        float* grad_rho_b       = grad_rho_out  + b * spatial_size;

        float fvx_x = elastic_fs_sgradient_x_2d<Order, DIFF_BACKWARD, Path>(fvx_b, ix, iz, grad_ctx, solver, true, true);
        float fvz_z = elastic_top_fs_sgradient_z_2d<Order, DIFF_BACKWARD, Path>(fvz_b, ix, iz, grad_ctx, solver, true, true);
        float fvx_z = elastic_top_fs_sgradient_z_2d<Order, DIFF_FORWARD, Path> (fvx_b, ix, iz, grad_ctx, solver, false);
        float fvz_x = elastic_fs_sgradient_x_2d<Order, DIFF_FORWARD, Path>(fvz_b, ix, iz, grad_ctx, solver, false);

        float grad_lambda, grad_mu;
        if (is_z_fs && is_x_fs) {
            grad_lambda = 0.f; grad_mu = 0.f;   // z∩x corner: sxx=szz=sxz=0, no dependence
        } else if (is_z_fs || is_x_fs) {
            // Material derivative of the Robertsson FS normal-stress fix.  z face:
            // sxx = old + dt*C_surf*dvx_dx (bar_sxx*fvx_x); x face (x<->z swap):
            // szz = old + dt*C_surf*dvz_dz (bar_szz*fvz_z).  C_surf=4mu(lam+mu)/(lam+2mu);
            // with lam=rho(vp^2-2vs^2), mu=rho vs^2, lam+2mu=rho vp^2:
            // dC/dlam = 4 vs^4/vp^4,  dC/dmu = 4 (vp^4 - 2 vp^2 vs^2 + 2 vs^4)/vp^4.
            float vp2 = vp_b[idx] * vp_b[idx];
            float vs2 = vs_b[idx] * vs_b[idx];
            float vp4 = vp2 * vp2;
            float a = is_z_fs ? (bar_sxx * fvx_x) : (bar_szz * fvz_z);
            grad_lambda = a * 4.f * vs2 * vs2 / vp4;
            grad_mu     = a * 4.f * (vp4 - 2.f * vp2 * vs2 + 2.f * vs2 * vs2) / vp4;
        } else {
            grad_lambda = (bar_sxx + bar_szz) * (fvx_x + fvz_z);
            grad_mu = 2*(bar_sxx * fvx_x + bar_szz * fvz_z);
        }
        // shear term: bar_sxz was zeroed above only on high-side FS, so it is
        // nonzero on low-side FS + interior -> add uniformly (self-zeros elsewhere).
        grad_mu += bar_sxz * (fvx_z + fvz_x);

        grad_vp_b[idx] += -2*rho_b[idx]*vp_b[idx]*grad_lambda* solver.dt;
        grad_vs_b[idx] += -(-4*rho_b[idx]*vs_b[idx]*grad_lambda +
                             2*rho_b[idx]*vs_b[idx]*grad_mu)* solver.dt;

        grad_rho_b[idx] += (f.vx[idx] * (fvx_b[idx]-fvx_prev_b[idx]) +
                            f.vz[idx] * (fvz_b[idx]-fvz_prev_b[idx])) / rho_b[idx];
        grad_rho_b[idx] -= grad_lambda * (vp_b[idx]*vp_b[idx] - 2*vs_b[idx]*vs_b[idx])* solver.dt +
                           grad_mu     * (vs_b[idx]*vs_b[idx]) * solver.dt;
    }
    // -------------------------------------------------------------------------

    // Transpose of the Robertsson FS normal-stress fix.  z face: sxx = old +
    // dt*C_surf*dvx_dx so bar_dvx_dx = dt*C_surf*bar_sxx (dvz_dz cancels, szz
    // zeroed).  x face (x<->z swap): bar_dvz_dz = dt*C_surf*bar_szz.  z∩x corner:
    // sxx=szz=0 -> bar_dvx_dx = bar_dvz_dz = 0.  The shear transpose is handled
    // uniformly below via bar_sxz, which is 0 on a high-side FS row and nonzero
    // on a low-side FS row + interior (where the sxz update is the interior one).
    float bar_dvx_dx, bar_dvz_dz;
    if (is_z_fs && is_x_fs) {
        bar_dvx_dx = 0.f; bar_dvz_dz = 0.f;
    } else if (is_z_fs) {
        float c_surf = 4.f * mu_ * (lam + mu_) / (lam + 2.f * mu_);
        bar_dvx_dx = solver.dt * c_surf * bar_sxx;
        bar_dvz_dz = 0.f;
    } else if (is_x_fs) {
        float c_surf = 4.f * mu_ * (lam + mu_) / (lam + 2.f * mu_);
        bar_dvz_dz = solver.dt * c_surf * bar_szz;
        bar_dvx_dx = 0.f;
    } else {
        bar_dvx_dx = solver.dt * ((lam + 2.f * mu_) * bar_sxx + lam * bar_szz);
        bar_dvz_dz = solver.dt * ((lam + 2.f * mu_) * bar_szz + lam * bar_sxx);
    }
    float bar_dvx_dz = solver.dt * mu_ * bar_sxz;
    float bar_dvz_dx = solver.dt * mu_ * bar_sxz;

    // Position-based PML / interior split. Outside the PML band all
    // ax/az/bx/bz coefficients vanish, m_v* aux fields stay 0, so the four
    // q* outputs collapse to bar_dv*_d* and the four m_v* writes become
    // 0 -> 0. Skip them — saves 4 reads + 4 writes per interior cell.
    // Matches the forward elastic_stress_kernel fast-path (line 230).
    // DD cut faces (solver.cut_mask()) carry no PML; the matching cells of
    // the un-split run take the interior branch, so the cut-side band must
    // take it too (the zero-coefficient PML branch is mathematically the
    // identity but not bitwise identical — q at cut-side halo cells feeds
    // owned cells through the apply stencil).  cut_mask == 0 leaves the
    // per-edge band untouched.
    bool in_pml = false;
    if constexpr (!interior_path<Path>)
        in_pml = (!solver.cut_x_lo() && ix < solver.padLo(2) + halo) ||
                 (!solver.cut_x_hi() && ix >= solver.nx - solver.padHi(2) - halo - solver.sg_hi(2)) ||
                 (!solver.cut_z_lo() && iz < solver.padLo(0) + halo) ||
                 (!solver.cut_z_hi() && iz >= solver.nz - solver.padHi(0) - halo - solver.sg_hi(0));
    if (!in_pml) {
        qxx_b[idx] = bar_dvx_dx;
        qzz_b[idx] = bar_dvz_dz;
        qxz_b[idx] = bar_dvx_dz;
        qzx_b[idx] = bar_dvz_dx;
        return;
    }

    float az = cpml.az[iz];
    float bz = cpml.bz[iz];
    float azh = cpml.azh[iz];
    float bzh = cpml.bzh[iz];
    float ax = cpml.ax[ix];
    float bx = cpml.bx[ix];
    float axh = cpml.axh[ix];
    float bxh = cpml.bxh[ix];

    // Slab-resident memory variables: unweighted reads go through rd() but
    // feed only b*-weighted terms (zero outside the band); stores are gated
    // by stored() and grouped per axis (independent arrays, same thread).
    long xi = solver.aux_rd_x2(iz, ix);
    long zi = solver.aux_rd_z2(iz, ix);

    float tmp_vxx = f.m_vxx[xi] + bar_dvx_dx;
    float tmp_vzz = f.m_vzz[zi] + bar_dvz_dz;
    float tmp_vxz = f.m_vxz[zi] + bar_dvx_dz;
    float tmp_vzx = f.m_vzx[xi] + bar_dvz_dx;

    qxx_b[idx] = bar_dvx_dx + bx * tmp_vxx;
    qzz_b[idx] = bar_dvz_dz + bz * tmp_vzz;
    qxz_b[idx] = bar_dvx_dz + bzh * tmp_vxz;
    qzx_b[idx] = bar_dvz_dx + bxh * tmp_vzx;

    if (solver.aux_x.stored(ix)) {
        f.m_vxx[xi] = ax * tmp_vxx;
        f.m_vzx[xi] = axh * tmp_vzx;
    }
    if (solver.aux_z.stored(iz)) {
        f.m_vzz[zi] = az * tmp_vzz;
        f.m_vxz[zi] = azh * tmp_vxz;
    }
}


template<int Order>
__global__ void elastic_stress_adjoint_prepare(
    ElasticWavefieldPointer wf,
    const float* __restrict__ lambda,
    const float* __restrict__ mu,
    ElasticCPMLPointer cpml,
    SolverContext solver,
    float* __restrict__ qxx,
    float* __restrict__ qzz,
    float* __restrict__ qxz,
    float* __restrict__ qzx,
    // grad_ctx is always forwarded (used only when imaging pointers below are
    // non-null); harmless for bs/ckpt callers that pass null imaging args.
    SGradParam grad_ctx,
    // FUSED vp/vs/rho-gradient imaging (full-mode only).  When non-null, this
    // kernel folds in the per-step gradient correlation that the standalone
    // calculate_grad_elastic_nobs would otherwise compute in a separate
    // full-grid pass.  At this kernel's entry the adjoint stress AND velocity
    // are the un-mutated post-source adjoint[it] fields (velocity is only
    // touched later by elastic_stress_adjoint_apply), so the operands match
    // calculate_grad_elastic_nobs exactly.  No lag: in the full backward loop
    // calculate_grad(it) ran immediately before apply_adjoint_step(it), and
    // both consume the same post-source adjoint[it].  All-null (bs/ckpt).
    const float* __restrict__ grad_fvx      = nullptr,  // u_forward[it]   vx
    const float* __restrict__ grad_fvz      = nullptr,  // u_forward[it]   vz
    const float* __restrict__ grad_fvx_prev = nullptr,  // u_forward[it+1] vx
    const float* __restrict__ grad_fvz_prev = nullptr,  // u_forward[it+1] vz
    const float* __restrict__ grad_vp_model = nullptr,  // vp    (B,nz,nx)
    const float* __restrict__ grad_vs_model = nullptr,  // vs    (B,nz,nx)
    const float* __restrict__ grad_rho_model= nullptr,  // rho   (B,nz,nx)
    float* __restrict__ grad_vp_out         = nullptr,  // grad_vp accumulator
    float* __restrict__ grad_vs_out         = nullptr,  // grad_vs accumulator
    float* __restrict__ grad_rho_out        = nullptr   // grad_rho accumulator
)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;
    int b  = blockIdx.z;

    if (ix >= solver.nx || iz >= solver.nz) return;

    elastic_stress_adjoint_prepare_cell<Order>(ix, iz, b, wf, lambda, mu, cpml, solver, qxx, qzz,
        qxz, qzx, grad_ctx, grad_fvx, grad_fvz, grad_fvx_prev, grad_fvz_prev, grad_vp_model,
        grad_vs_model, grad_rho_model, grad_vp_out, grad_vs_out, grad_rho_out);
}

using elastic_stress_adjoint_prepare_fn = void (*)(ElasticWavefieldPointer,
    const float*, const float*, ElasticCPMLPointer, SolverContext, float*, float*,
    float*, float*, SGradParam, const float*, const float*, const float*, const float*,
    const float*, const float*, const float*, float*, float*, float*);
SWEEP_BY_ORDER_DECL(elastic_stress_adjoint_prepare_fn, elastic_stress_adjoint_prepare_by_order);

// One cell of elastic_stress_adjoint_apply: everything after the kernel's
// guards (launch/cell_path.h).  Interior box: the halo box inside the FS
// adjoint helpers' box (common/host_rows.h elastic_fs_box_2d, adjoint); FS
// faces as the ELASTIC_FS_Z / ELASTIC_FS_X flags; no optional output.
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void elastic_stress_adjoint_apply_cell(
    int ix, int iz, int b,
    const ElasticWavefieldPointer& wf,
    const float* __restrict__ qxx,
    const float* __restrict__ qzz,
    const float* __restrict__ qxz,
    const float* __restrict__ qzx,
    const SGradParam& grad_ctx,
    const SolverContext& solver
)
{
    int spatial_size = solver.nx * solver.nz;
    auto f = wf.offset(b, spatial_size);

    const float* qxx_b = qxx + b * spatial_size;
    const float* qzz_b = qzz + b * spatial_size;
    const float* qxz_b = qxz + b * spatial_size;
    const float* qzx_b = qzx + b * spatial_size;

    float dqxx_dx = elastic_fs_adjoint_sgradient_x_2d<Order, DIFF_BACKWARD, Path>(qxx_b, ix, iz, grad_ctx, solver, true, true);
    float dqxz_dz = elastic_top_fs_adjoint_sgradient_z_2d<Order, DIFF_FORWARD, Path> (qxz_b, ix, iz, grad_ctx, solver, false);
    float dqzx_dx = elastic_fs_adjoint_sgradient_x_2d<Order, DIFF_FORWARD, Path>(qzx_b, ix, iz, grad_ctx, solver, false);
    float dqzz_dz = elastic_top_fs_adjoint_sgradient_z_2d<Order, DIFF_BACKWARD, Path>(qzz_b, ix, iz, grad_ctx, solver, true, true);

    int idx = iz * solver.nx + ix;
    f.vx[idx] += dqxx_dx + dqxz_dz;
    f.vz[idx] += dqzx_dx + dqzz_dz;
}

template<int Order>
__global__ void elastic_stress_adjoint_apply(
    ElasticWavefieldPointer wf,
    const float* __restrict__ qxx,
    const float* __restrict__ qzz,
    const float* __restrict__ qxz,
    const float* __restrict__ qzx,
    SGradParam grad_ctx,
    SolverContext solver
)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;
    int b  = blockIdx.z;

    if (ix >= solver.nx || iz >= solver.nz) return;

    constexpr bool is_runtime = (Order == -1);
    constexpr int  M_static   = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : M_static;

    if (ix < halo || ix >= solver.nx - halo ||
        iz < halo || iz >= solver.nz - halo)
        return;

    elastic_stress_adjoint_apply_cell<Order>(ix, iz, b, wf, qxx, qzz, qxz, qzx, grad_ctx, solver);
}

using elastic_stress_adjoint_apply_fn = void (*)(ElasticWavefieldPointer, const float*,
    const float*, const float*, const float*, SGradParam, SolverContext);
SWEEP_BY_ORDER_DECL(elastic_stress_adjoint_apply_fn, elastic_stress_adjoint_apply_by_order);

// One cell of elastic_velocity_adjoint_prepare: everything after the
// kernel's bounds guard (launch/cell_path.h).  Interior box: the in_pml
// test's interior (no free-surface logic here); no optional output.
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void elastic_velocity_adjoint_prepare_cell(
    int ix, int iz, int b,
    const ElasticWavefieldPointer& wf,
    const float* __restrict__ rho,
    const ElasticCPMLPointer& cpml,
    const SolverContext& solver,
    float* __restrict__ pxx,
    float* __restrict__ pzz,
    float* __restrict__ pxz,
    float* __restrict__ pzx
)
{
    constexpr bool is_runtime = (Order == -1);
    constexpr int  M_static   = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : M_static;

    int spatial_size = solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;

    auto f = wf.offset(b, spatial_size);

    const float* rho_b = rho + b * spatial_size;
    float* pxx_b = pxx + b * spatial_size;
    float* pzz_b = pzz + b * spatial_size;
    float* pxz_b = pxz + b * spatial_size;
    float* pzx_b = pzx + b * spatial_size;

    float inv_rho = 1.f / rho_b[idx];
    float bar_dsxx_dx = solver.dt * inv_rho * f.vx[idx];
    float bar_dsxz_dz = solver.dt * inv_rho * f.vx[idx];
    float bar_dsxz_dx = solver.dt * inv_rho * f.vz[idx];
    float bar_dszz_dz = solver.dt * inv_rho * f.vz[idx];

    // Position-based PML / interior split — same logic as
    // elastic_stress_adjoint_prepare above: ax/az/bx/bz vanish outside the
    // PML band, m_s* aux fields stay 0, so the four p* outputs collapse to
    // the bar_ds*_d* values and the four m_s* writes become 0 -> 0.
    // DD cut faces take the interior branch (see stress prepare above).
    bool in_pml = false;
    if constexpr (!interior_path<Path>)
        in_pml = (!solver.cut_x_lo() && ix < solver.padLo(2) + halo) ||
                 (!solver.cut_x_hi() && ix >= solver.nx - solver.padHi(2) - halo - solver.sg_hi(2)) ||
                 (!solver.cut_z_lo() && iz < solver.padLo(0) + halo) ||
                 (!solver.cut_z_hi() && iz >= solver.nz - solver.padHi(0) - halo - solver.sg_hi(0));
    if (!in_pml) {
        pxx_b[idx] = bar_dsxx_dx;
        pxz_b[idx] = bar_dsxz_dz;
        pzx_b[idx] = bar_dsxz_dx;
        pzz_b[idx] = bar_dszz_dz;
        return;
    }

    float az = cpml.az[iz];
    float bz = cpml.bz[iz];
    float azh = cpml.azh[iz];
    float bzh = cpml.bzh[iz];
    float ax = cpml.ax[ix];
    float bx = cpml.bx[ix];
    float axh = cpml.axh[ix];
    float bxh = cpml.bxh[ix];

    // Slab-resident memory variables: see elastic_stress_adjoint_prepare.
    long xi = solver.aux_rd_x2(iz, ix);
    long zi = solver.aux_rd_z2(iz, ix);

    float tmp_sxxx = f.m_sxxx[xi] + bar_dsxx_dx;
    float tmp_sxzz = f.m_sxzz[zi] + bar_dsxz_dz;
    float tmp_sxzx = f.m_sxzx[xi] + bar_dsxz_dx;
    float tmp_szzz = f.m_szzz[zi] + bar_dszz_dz;

    pxx_b[idx] = bar_dsxx_dx + bxh * tmp_sxxx;
    pxz_b[idx] = bar_dsxz_dz + bz * tmp_sxzz;
    pzx_b[idx] = bar_dsxz_dx + bx * tmp_sxzx;
    pzz_b[idx] = bar_dszz_dz + bzh * tmp_szzz;

    if (solver.aux_x.stored(ix)) {
        f.m_sxxx[xi] = axh * tmp_sxxx;
        f.m_sxzx[xi] = ax * tmp_sxzx;
    }
    if (solver.aux_z.stored(iz)) {
        f.m_sxzz[zi] = az * tmp_sxzz;
        f.m_szzz[zi] = azh * tmp_szzz;
    }
}

template<int Order>
__global__ void elastic_velocity_adjoint_prepare(
    ElasticWavefieldPointer wf,
    const float* __restrict__ rho,
    ElasticCPMLPointer cpml,
    SolverContext solver,
    float* __restrict__ pxx,
    float* __restrict__ pzz,
    float* __restrict__ pxz,
    float* __restrict__ pzx
)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;
    int b  = blockIdx.z;

    if (ix >= solver.nx || iz >= solver.nz) return;

    elastic_velocity_adjoint_prepare_cell<Order>(ix, iz, b, wf, rho, cpml, solver, pxx, pzz, pxz, pzx);
}

using elastic_velocity_adjoint_prepare_fn = void (*)(ElasticWavefieldPointer,
    const float*, ElasticCPMLPointer, SolverContext, float*, float*, float*, float*);
SWEEP_BY_ORDER_DECL(elastic_velocity_adjoint_prepare_fn, elastic_velocity_adjoint_prepare_by_order);

// One cell of elastic_velocity_adjoint_apply: everything after the kernel's
// guards (launch/cell_path.h).  Interior box: the halo box inside the FS
// adjoint helpers' box (common/host_rows.h elastic_fs_box_2d, adjoint); FS
// faces as the ELASTIC_FS_Z / ELASTIC_FS_X flags; no optional output.
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void elastic_velocity_adjoint_apply_cell(
    int ix, int iz, int b,
    const ElasticWavefieldPointer& wf,
    const float* __restrict__ pxx,
    const float* __restrict__ pzz,
    const float* __restrict__ pxz,
    const float* __restrict__ pzx,
    const SGradParam& grad_ctx,
    const SolverContext& solver
)
{
    int spatial_size = solver.nx * solver.nz;
    auto f = wf.offset(b, spatial_size);

    const float* pxx_b = pxx + b * spatial_size;
    const float* pzz_b = pzz + b * spatial_size;
    const float* pxz_b = pxz + b * spatial_size;
    const float* pzx_b = pzx + b * spatial_size;

    float dpxx_dx = elastic_fs_adjoint_sgradient_x_2d<Order, DIFF_FORWARD, Path>(pxx_b, ix, iz, grad_ctx, solver, true);
    float dpzz_dz = elastic_top_fs_adjoint_sgradient_z_2d<Order, DIFF_FORWARD, Path> (pzz_b, ix, iz, grad_ctx, solver, true);
    float dpxz_dz = elastic_top_fs_adjoint_sgradient_z_2d<Order, DIFF_BACKWARD, Path>(pxz_b, ix, iz, grad_ctx, solver, true, true);
    float dpzx_dx = elastic_fs_adjoint_sgradient_x_2d<Order, DIFF_BACKWARD, Path>(pzx_b, ix, iz, grad_ctx, solver, true, true);

    int idx = iz * solver.nx + ix;
    f.sxx[idx] += dpxx_dx;
    f.szz[idx] += dpzz_dz;
    f.sxz[idx] += dpxz_dz + dpzx_dx;
}

template<int Order>
__global__ void elastic_velocity_adjoint_apply(
    ElasticWavefieldPointer wf,
    const float* __restrict__ pxx,
    const float* __restrict__ pzz,
    const float* __restrict__ pxz,
    const float* __restrict__ pzx,
    SGradParam grad_ctx,
    SolverContext solver
)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;
    int b  = blockIdx.z;

    if (ix >= solver.nx || iz >= solver.nz) return;

    constexpr bool is_runtime = (Order == -1);
    constexpr int  M_static   = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : M_static;

    if (ix < halo || ix >= solver.nx - halo ||
        iz < halo || iz >= solver.nz - halo)
        return;

    elastic_velocity_adjoint_apply_cell<Order>(ix, iz, b, wf, pxx, pzz, pxz, pzx, grad_ctx, solver);
}

using elastic_velocity_adjoint_apply_fn = void (*)(ElasticWavefieldPointer,
    const float*, const float*, const float*, const float*, SGradParam, SolverContext);
SWEEP_BY_ORDER_DECL(elastic_velocity_adjoint_apply_fn, elastic_velocity_adjoint_apply_by_order);


// One cell of calculate_grad_elastic_bs: everything after the kernel's guards
// (launch/cell_path.h).  Interior box: the physical box inside the FS
// helpers' forward box (common/host_rows.h elastic_fs_box_2d); FS faces as the
// ELASTIC_FS_Z / ELASTIC_FS_X flags; no optional output.
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void calculate_grad_elastic_bs_cell(
    int ix, int iz, int b,
    const ElasticWavefieldPointer& forward,
    const ElasticWavefieldPointer& adjoint,
    const float* __restrict__ fvx_prev,
    const float* __restrict__ fvz_prev,
    const float* __restrict__ vp,
    const float* __restrict__ vs,
    const float* __restrict__ rho,
    float* __restrict__ grad_vp,
    float* __restrict__ grad_vs,
    float* __restrict__ grad_rho,
    const SGradParam& grad_ctx,
    const SolverContext& solver
)
{
    int spatial_size = solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;

    const float* fvx_prev_b = fvx_prev + b * spatial_size;
    const float* fvz_prev_b = fvz_prev + b * spatial_size;

    auto f = forward.offset(b, spatial_size);
    auto a = adjoint.offset(b, spatial_size);

    const float* vp_b = vp + b * spatial_size;
    const float* vs_b = vs + b * spatial_size;
    const float* rho_b = rho + b * spatial_size;

    float* gvp = grad_vp + b * spatial_size;
    float* gvs = grad_vs + b * spatial_size;
    float* grho = grad_rho + b * spatial_size;

    float fvx_x = elastic_fs_sgradient_x_2d<Order, DIFF_BACKWARD, Path>(f.vx, ix, iz, grad_ctx, solver, true, true);
    float fvz_z = elastic_top_fs_sgradient_z_2d<Order, DIFF_BACKWARD, Path>(f.vz, ix, iz, grad_ctx, solver, true, true);
    float fvx_z = elastic_top_fs_sgradient_z_2d<Order, DIFF_FORWARD, Path> (f.vx, ix, iz, grad_ctx, solver, false);
    float fvz_x = elastic_fs_sgradient_x_2d<Order, DIFF_FORWARD, Path>(f.vz, ix, iz, grad_ctx, solver, false);

    bool is_z_fs = elastic_is_top_free_surface_row<Path>(solver, iz);
    bool is_x_fs = elastic_is_x_free_surface_col<Path>(solver, ix);
    float bar_sxx = is_x_fs ? 0.f : a.sxx[idx];               // x face zeroes sxx
    float bar_szz = is_z_fs ? 0.f : a.szz[idx];               // z face zeroes szz
    float bar_sxz = elastic_fs_zero_shear<Path>(solver, ix, iz) ? 0.f : a.sxz[idx];  // shear: high-side FS only
    float grad_lambda, grad_mu;
    if (is_z_fs && is_x_fs) {
        grad_lambda = 0.f; grad_mu = 0.f;   // corner: sxx=szz=0 (shear via bar_sxz below)
    } else if (is_z_fs || is_x_fs) {
        // Robertsson material derivative: z face bar_sxx*dvx_dx, x face bar_szz*dvz_dz.
        float vp2 = vp_b[idx] * vp_b[idx];
        float vs2 = vs_b[idx] * vs_b[idx];
        float vp4 = vp2 * vp2;
        float a = is_z_fs ? (bar_sxx * fvx_x) : (bar_szz * fvz_z);
        grad_lambda = a * 4.f * vs2 * vs2 / vp4;
        grad_mu     = a * 4.f * (vp4 - 2.f * vp2 * vs2 + 2.f * vs2 * vs2) / vp4;
    } else {
        grad_lambda = (bar_sxx + bar_szz) * (fvx_x + fvz_z);
        grad_mu = 2*(bar_sxx * fvx_x + bar_szz * fvz_z);
    }
    grad_mu += bar_sxz * (fvx_z + fvz_x);   // shear: 0 on high-side FS, live on low-side FS + interior

    gvp[idx] +=   -2*rho_b[idx]*vp_b[idx]*grad_lambda* solver.dt;
    gvs[idx] += -(-4*rho_b[idx]*vs_b[idx]*grad_lambda +
                   2*rho_b[idx]*vs_b[idx]*grad_mu)* solver.dt;

    grho[idx] += (a.vx[idx] * (f.vx[idx]-fvx_prev_b[idx]) + 
                  a.vz[idx] * (f.vz[idx]-fvz_prev_b[idx])) / rho_b[idx];
    grho[idx] -= grad_lambda * (vp_b[idx]*vp_b[idx] - 2*vs_b[idx]*vs_b[idx])* solver.dt +
                 grad_mu     * (vs_b[idx]*vs_b[idx]) * solver.dt;
}


template<int Order>
__global__ void calculate_grad_elastic_bs(

    ElasticWavefieldPointer forward,
    ElasticWavefieldPointer adjoint,

    const float* __restrict__ fvx_prev,
    const float* __restrict__ fvz_prev,

    const float* __restrict__ vp,        // (B, nz, nx)
    const float* __restrict__ vs,        // (B, nz, nx)
    const float* __restrict__ rho,       // (B, nz, nx)

    float* __restrict__ grad_vp,             // (B, nz, nx)
    float* __restrict__ grad_vs,             // (B, nz, nx)
    float* __restrict__ grad_rho,            // (B, nz, nx)

    SGradParam grad_ctx,
    SolverContext solver
)
{

    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;
    int b  = blockIdx.z;

    if (ix >= solver.nx || iz >= solver.nz) return;

    constexpr bool is_runtime = (Order == -1);
    constexpr int  M_static   = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : M_static;

    // Physical box only: the model gradient outside [padLo+M, N-padHi-M)
    // per axis is cropped by EdgePadding.backward (never observable), so
    // imaging those cells is pure memory traffic.
    if (ix < solver.phys_x0() || ix >= solver.phys_x1() ||
        iz < solver.phys_z0() || iz >= solver.phys_z1())
        return;

    calculate_grad_elastic_bs_cell<Order>(ix, iz, b, forward, adjoint, fvx_prev, fvz_prev, vp, vs, rho,
                                          grad_vp, grad_vs, grad_rho, grad_ctx, solver);
}

using calculate_grad_elastic_bs_fn = void (*)(ElasticWavefieldPointer,
    ElasticWavefieldPointer, const float*, const float*, const float*, const float*,
    const float*, float*, float*, float*, SGradParam, SolverContext);
SWEEP_BY_ORDER_DECL(calculate_grad_elastic_bs_fn, calculate_grad_elastic_bs_by_order);

// One cell of calculate_grad_elastic_nobs: everything after the kernel's
// guards (launch/cell_path.h).  Interior box: the physical box inside the FS
// helpers' forward box (common/host_rows.h elastic_fs_box_2d); FS faces as the
// ELASTIC_FS_Z / ELASTIC_FS_X flags; no optional output.
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void calculate_grad_elastic_nobs_cell(
    int ix, int iz, int b,
    const ElasticWavefieldPointer& adjoint,
    const float* __restrict__ fvx,
    const float* __restrict__ fvz,
    const float* __restrict__ fvx_prev,
    const float* __restrict__ fvz_prev,
    const float* __restrict__ vp,
    const float* __restrict__ vs,
    const float* __restrict__ rho,
    float* __restrict__ grad_vp,
    float* __restrict__ grad_vs,
    float* __restrict__ grad_rho,
    const SGradParam& grad_ctx,
    const SolverContext& solver
)
{
    int spatial_size = solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;

    const float* fvx_b = fvx + b * spatial_size;
    const float* fvz_b = fvz + b * spatial_size;
    const float* fvx_prev_b = fvx_prev + b * spatial_size;
    const float* fvz_prev_b = fvz_prev + b * spatial_size;

    float*       grad_vp_b       = grad_vp       + b * spatial_size;
    float*       grad_vs_b       = grad_vs       + b * spatial_size;
    float*       grad_rho_b      = grad_rho      + b * spatial_size;

    const float* vp_b         = vp         + b * spatial_size;
    const float* vs_b         = vs         + b * spatial_size;
    const float* rho_b        = rho        + b * spatial_size;

    auto a = adjoint.offset(b, spatial_size);

    float fvx_x = elastic_fs_sgradient_x_2d<Order, DIFF_BACKWARD, Path>(fvx_b, ix, iz, grad_ctx, solver, true, true);
    float fvz_z = elastic_top_fs_sgradient_z_2d<Order, DIFF_BACKWARD, Path>(fvz_b, ix, iz, grad_ctx, solver, true, true);
    float fvx_z = elastic_top_fs_sgradient_z_2d<Order, DIFF_FORWARD, Path> (fvx_b, ix, iz, grad_ctx, solver, false);
    float fvz_x = elastic_fs_sgradient_x_2d<Order, DIFF_FORWARD, Path>(fvz_b, ix, iz, grad_ctx, solver, false);

    bool is_z_fs = elastic_is_top_free_surface_row<Path>(solver, iz);
    bool is_x_fs = elastic_is_x_free_surface_col<Path>(solver, ix);
    float bar_sxx = is_x_fs ? 0.f : a.sxx[idx];
    float bar_szz = is_z_fs ? 0.f : a.szz[idx];
    float bar_sxz = elastic_fs_zero_shear<Path>(solver, ix, iz) ? 0.f : a.sxz[idx];  // shear: high-side FS only
    float grad_lambda, grad_mu;
    if (is_z_fs && is_x_fs) {
        grad_lambda = 0.f; grad_mu = 0.f;   // corner: sxx=szz=0 (shear via bar_sxz below)
    } else if (is_z_fs || is_x_fs) {
        // Robertsson material derivative: z face bar_sxx*dvx_dx, x face bar_szz*dvz_dz.
        float vp2 = vp_b[idx] * vp_b[idx];
        float vs2 = vs_b[idx] * vs_b[idx];
        float vp4 = vp2 * vp2;
        float a = is_z_fs ? (bar_sxx * fvx_x) : (bar_szz * fvz_z);
        grad_lambda = a * 4.f * vs2 * vs2 / vp4;
        grad_mu     = a * 4.f * (vp4 - 2.f * vp2 * vs2 + 2.f * vs2 * vs2) / vp4;
    } else {
        grad_lambda = (bar_sxx + bar_szz) * (fvx_x + fvz_z);
        grad_mu = 2*(bar_sxx * fvx_x + bar_szz * fvz_z);
    }
    grad_mu += bar_sxz * (fvx_z + fvz_x);   // shear: 0 on high-side FS, live on low-side FS + interior

    grad_vp_b[idx] += -2*rho_b[idx]*vp_b[idx]*grad_lambda* solver.dt;
    grad_vs_b[idx] += -(-4*rho_b[idx]*vs_b[idx]*grad_lambda +
                         2*rho_b[idx]*vs_b[idx]*grad_mu)* solver.dt;

    grad_rho_b[idx] += (a.vx[idx] * (fvx_b[idx]-fvx_prev_b[idx]) +
                        a.vz[idx] * (fvz_b[idx]-fvz_prev_b[idx])) / rho_b[idx];
    grad_rho_b[idx] -= grad_lambda * (vp_b[idx]*vp_b[idx] - 2*vs_b[idx]*vs_b[idx])* solver.dt +
                       grad_mu     * (vs_b[idx]*vs_b[idx]) * solver.dt;

}


template<int Order>
__global__ void calculate_grad_elastic_nobs(

    ElasticWavefieldPointer adjoint,

    const float* __restrict__ fvx,
    const float* __restrict__ fvz,

    const float* __restrict__ fvx_prev,
    const float* __restrict__ fvz_prev,

    const float* __restrict__ vp,        // (B, nz, nx)
    const float* __restrict__ vs,        // (B, nz, nx)
    const float* __restrict__ rho,       // (B, nz, nx)

    float* __restrict__ grad_vp,         // (B, nz, nx)
    float* __restrict__ grad_vs,         // (B, nz, nx)
    float* __restrict__ grad_rho,         // (B, nz, nx)

    SGradParam grad_ctx,
    SolverContext solver
)
{

    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;
    int b  = blockIdx.z;

    if (ix >= solver.nx || iz >= solver.nz)
        return;

    constexpr bool is_runtime = (Order == -1);
    constexpr int  M_static   = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : M_static;

    // Physical box only: the model gradient outside [padLo+M, N-padHi-M)
    // per axis is cropped by EdgePadding.backward (never observable), so
    // imaging those cells is pure memory traffic.
    if (ix < solver.phys_x0() || ix >= solver.phys_x1() ||
        iz < solver.phys_z0() || iz >= solver.phys_z1())
        return;

    calculate_grad_elastic_nobs_cell<Order>(ix, iz, b, adjoint, fvx, fvz, fvx_prev, fvz_prev, vp, vs,
                                            rho, grad_vp, grad_vs, grad_rho, grad_ctx, solver);
}

using calculate_grad_elastic_nobs_fn = void (*)(ElasticWavefieldPointer, const float*,
    const float*, const float*, const float*, const float*, const float*, const float*,
    float*, float*, float*, SGradParam, SolverContext);
SWEEP_BY_ORDER_DECL(calculate_grad_elastic_nobs_fn, calculate_grad_elastic_nobs_by_order);
