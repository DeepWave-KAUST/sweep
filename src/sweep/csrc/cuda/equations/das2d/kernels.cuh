#pragma once
#include "../../launch/by_order.cuh"
#include "../../launch/cell_path.h"
#include "../../launch/launch.h"   // SWEEP_LAUNCH

#include <cuda.h>
#include <cuda_runtime.h>

#include "../../common/context.h"
#include "../../common/das.h"
#include "../../common/elastic.h"
#include "../../operators/dim.cuh"
#include "../../operators/staggered.cuh"

#define LAUNCH_DAS2D_FIRST(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(das2d_first_derivatives_kernel_by_order, order, grid, block, __VA_ARGS__)

#define LAUNCH_DAS2D_SECOND(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(das2d_update_kernel_by_order, order, grid, block, __VA_ARGS__)

#define LAUNCH_DAS2D_FIRST_NOPML(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(das2d_first_derivatives_nopml_kernel_by_order, order, grid, block, __VA_ARGS__)

#define LAUNCH_DAS2D_REVERSE_STRAIN_NOPML(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(das2d_reverse_strain_nopml_kernel_by_order, order, grid, block, __VA_ARGS__)

#define LAUNCH_DAS2D_REVERSE_STRESS_NOPML(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(das2d_reverse_stress_nopml_kernel_by_order, order, grid, block, __VA_ARGS__)

#define LAUNCH_DAS2D_PROJECT_MODEL_GRAD(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(das2d_project_model_grad_kernel_by_order, order, grid, block, __VA_ARGS__)

#define LAUNCH_DAS2D_SECOND_ADJOINT(order, direction, grid, block, ...)       \
    do {                                                                      \
        if ((direction) == X) {                                                \
            if      ((order) == 2) SWEEP_LAUNCH((das2d_second_derivative_adjoint_kernel<2, X>), grid, block, __VA_ARGS__); \
            else if ((order) == 4) SWEEP_LAUNCH((das2d_second_derivative_adjoint_kernel<4, X>), grid, block, __VA_ARGS__); \
            else if ((order) == 6) SWEEP_LAUNCH((das2d_second_derivative_adjoint_kernel<6, X>), grid, block, __VA_ARGS__); \
            else if ((order) == 8) SWEEP_LAUNCH((das2d_second_derivative_adjoint_kernel<8, X>), grid, block, __VA_ARGS__); \
            else                   SWEEP_LAUNCH((das2d_second_derivative_adjoint_kernel<-1, X>), grid, block, __VA_ARGS__); \
        } else {                                                              \
            if      ((order) == 2) SWEEP_LAUNCH((das2d_second_derivative_adjoint_kernel<2, Z>), grid, block, __VA_ARGS__); \
            else if ((order) == 4) SWEEP_LAUNCH((das2d_second_derivative_adjoint_kernel<4, Z>), grid, block, __VA_ARGS__); \
            else if ((order) == 6) SWEEP_LAUNCH((das2d_second_derivative_adjoint_kernel<6, Z>), grid, block, __VA_ARGS__); \
            else if ((order) == 8) SWEEP_LAUNCH((das2d_second_derivative_adjoint_kernel<8, Z>), grid, block, __VA_ARGS__); \
            else                   SWEEP_LAUNCH((das2d_second_derivative_adjoint_kernel<-1, Z>), grid, block, __VA_ARGS__); \
        }                                                                     \
    } while (0)

#define LAUNCH_DAS2D_FIRST_ADJOINT(order, direction, grid, block, ...)        \
    do {                                                                      \
        if ((direction) == X) {                                                \
            if      ((order) == 2) SWEEP_LAUNCH((das2d_first_derivative_adjoint_kernel<2, X>), grid, block, __VA_ARGS__); \
            else if ((order) == 4) SWEEP_LAUNCH((das2d_first_derivative_adjoint_kernel<4, X>), grid, block, __VA_ARGS__); \
            else if ((order) == 6) SWEEP_LAUNCH((das2d_first_derivative_adjoint_kernel<6, X>), grid, block, __VA_ARGS__); \
            else if ((order) == 8) SWEEP_LAUNCH((das2d_first_derivative_adjoint_kernel<8, X>), grid, block, __VA_ARGS__); \
            else                   SWEEP_LAUNCH((das2d_first_derivative_adjoint_kernel<-1, X>), grid, block, __VA_ARGS__); \
        } else {                                                              \
            if      ((order) == 2) SWEEP_LAUNCH((das2d_first_derivative_adjoint_kernel<2, Z>), grid, block, __VA_ARGS__); \
            else if ((order) == 4) SWEEP_LAUNCH((das2d_first_derivative_adjoint_kernel<4, Z>), grid, block, __VA_ARGS__); \
            else if ((order) == 6) SWEEP_LAUNCH((das2d_first_derivative_adjoint_kernel<6, Z>), grid, block, __VA_ARGS__); \
            else if ((order) == 8) SWEEP_LAUNCH((das2d_first_derivative_adjoint_kernel<8, Z>), grid, block, __VA_ARGS__); \
            else                   SWEEP_LAUNCH((das2d_first_derivative_adjoint_kernel<-1, Z>), grid, block, __VA_ARGS__); \
        }                                                                     \
    } while (0)

template<int Order>
__device__ __forceinline__ float das2d_staggered_coeff(int m, const SGradParam& grad_ctx)
{
    if constexpr (Order == -1) {
        return grad_ctx.coeff[m];
    } else if constexpr (Order == 2) {
        return 1.f;
    } else if constexpr (Order == 4) {
        return (m == 0) ? 9.f / 8.f : -1.f / 24.f;
    } else if constexpr (Order == 6) {
        return (m == 0) ? 75.f / 64.f : ((m == 1) ? -25.f / 384.f : 3.f / 640.f);
    } else {
        return (m == 0) ? 1225.f / 1024.f
             : (m == 1) ? -245.f / 3072.f
             : (m == 2) ? 49.f / 5120.f
                        : -5.f / 7168.f;
    }
}

template<int Order, int Direction, int Type>
__device__ __forceinline__ void das2d_scatter_sgradient_adjoint(
    float bar,
    float* __restrict__ dst,
    int ix,
    int iz,
    SGradParam grad_ctx
)
{
    constexpr bool is_runtime = (Order == -1);
    const int M = is_runtime ? grad_ctx.M : Order / 2;
    const int idx = ix * grad_ctx.sx + iz * grad_ctx.sz;
    const int stride = (Direction == X) ? grad_ctx.sx : grad_ctx.sz;
    const float inv_h = (Direction == X) ? (1.f / grad_ctx.dx) : (1.f / grad_ctx.dz);

    for (int m = 0; m < M; ++m) {
        const float value = bar * das2d_staggered_coeff<Order>(m, grad_ctx) * inv_h;
        if constexpr (Type == DIFF_FORWARD) {
            atomicAdd(dst + idx + (m + 1) * stride, value);
            atomicAdd(dst + idx - m * stride, -value);
        } else {
            atomicAdd(dst + idx + m * stride, value);
            atomicAdd(dst + idx - (m + 1) * stride, -value);
        }
    }
}

// Where das2d_first_derivatives_cell may run off its own path: the cells its
// in_sg_pml_2d(ix, iz, halo) test puts outside the band (the physical box,
// spelled with the same phys_*(halo) calls), inside the kernel's halo guard.
template<int Order>
__device__ __forceinline__
CellBox das2d_first_interior_box(const SolverContext& solver)
{
    constexpr bool is_runtime = (Order == -1);
    constexpr int M_static = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : M_static;
    return CellBox{solver.phys_x0(halo), solver.phys_x1(halo) - solver.sg_hi(2),
                   solver.phys_z0(halo), solver.phys_z1(halo) - solver.sg_hi(0)}
        .intersect({halo, solver.nx - halo, halo, solver.nz - halo});
}

// One cell of das2d_first_derivatives_kernel: everything after the kernel's
// guards (see launch/cell_path.h).  Interior box: das2d_first_interior_box();
// no optional outputs.
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void das2d_first_derivatives_cell(
    int ix, int iz, int b,
    const DasWavefieldPointer2D& wf,
    float* __restrict__ tmp_sxx_x,
    float* __restrict__ tmp_szz_z,
    float* __restrict__ tmp_txx_z,
    float* __restrict__ tmp_tzz_x,
    const SGradParam& grad_ctx,
    const ElasticCPMLPointer& cpml,
    const SolverContext& solver
)
{
    constexpr bool is_runtime = (Order == -1);
    constexpr int M_static = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : M_static;

    int spatial_size = solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;
    auto f = wf.offset(b, spatial_size);

    float* tmp_sxx_x_b = tmp_sxx_x + b * spatial_size;
    float* tmp_szz_z_b = tmp_szz_z + b * spatial_size;
    float* tmp_txx_z_b = tmp_txx_z + b * spatial_size;
    float* tmp_tzz_x_b = tmp_tzz_x + b * spatial_size;

    // Indexed taps (staggered.cuh SGradAddr): 2-3% faster here than the
    // base-pointer form on A100.
    constexpr SGradAddr A = SGradAddr::Indexed;
    float dsxx_dx = sgradient<2, Order, X, DIFF_FORWARD, A>(f.sxx, ix, 0, iz, grad_ctx);
    float dszz_dz = sgradient<2, Order, Z, DIFF_FORWARD, A>(f.szz, ix, 0, iz, grad_ctx);
    float dtxx_dz = sgradient<2, Order, Z, DIFF_FORWARD, A>(f.txx, ix, 0, iz, grad_ctx);
    float dtzz_dx = sgradient<2, Order, X, DIFF_FORWARD, A>(f.tzz, ix, 0, iz, grad_ctx);

    // Interior fast-path: in PML-free region, axh/bxh/azh/bzh vanish, the
    // aux fields stay zero, and tmp_*_b just stores the raw gradient.
    bool in_pml = false;
    if constexpr (!interior_path<Path>)
        in_pml = solver.in_sg_pml_2d(ix, iz, halo);

    if (!in_pml) {
        tmp_sxx_x_b[idx] = dsxx_dx;
        tmp_szz_z_b[idx] = dszz_dz;
        tmp_txx_z_b[idx] = dtxx_dz;
        tmp_tzz_x_b[idx] = dtzz_dx;
        return;
    }

    float axh = cpml.axh[ix];
    float bxh = cpml.bxh[ix];
    float azh = cpml.azh[iz];
    float bzh = cpml.bzh[iz];

    f.m_sxx_xf[idx] = axh * f.m_sxx_xf[idx] + bxh * dsxx_dx;
    tmp_sxx_x_b[idx] = dsxx_dx + f.m_sxx_xf[idx];

    f.m_szz_zf[idx] = azh * f.m_szz_zf[idx] + bzh * dszz_dz;
    tmp_szz_z_b[idx] = dszz_dz + f.m_szz_zf[idx];

    f.m_txx_zf[idx] = azh * f.m_txx_zf[idx] + bzh * dtxx_dz;
    tmp_txx_z_b[idx] = dtxx_dz + f.m_txx_zf[idx];

    f.m_tzz_xf[idx] = axh * f.m_tzz_xf[idx] + bxh * dtzz_dx;
    tmp_tzz_x_b[idx] = dtzz_dx + f.m_tzz_xf[idx];
}

template<int Order>
__global__ void das2d_first_derivatives_kernel(
    DasWavefieldPointer2D wf,
    float* __restrict__ tmp_sxx_x,
    float* __restrict__ tmp_szz_z,
    float* __restrict__ tmp_txx_z,
    float* __restrict__ tmp_tzz_x,
    SGradParam grad_ctx,
    ElasticCPMLPointer cpml,
    SolverContext solver
)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;
    int b = blockIdx.z;

    if (ix >= solver.nx || iz >= solver.nz || b >= solver.B) return;

    constexpr bool is_runtime = (Order == -1);
    constexpr int M_static = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : M_static;

    if (ix < halo || ix >= solver.nx - halo ||
        iz < halo || iz >= solver.nz - halo) {
        return;
    }

    das2d_first_derivatives_cell<Order>(ix, iz, b, wf, tmp_sxx_x, tmp_szz_z, tmp_txx_z, tmp_tzz_x,
                                        grad_ctx, cpml, solver);
}

using das2d_first_derivatives_kernel_fn = void (*)(DasWavefieldPointer2D, float*,
    float*, float*, float*, SGradParam, ElasticCPMLPointer, SolverContext);
SWEEP_BY_ORDER_DECL(das2d_first_derivatives_kernel_fn, das2d_first_derivatives_kernel_by_order);

// Where das2d_update_cell may run off its own path: the cells its
// in_pml_2d(ix, iz, update_halo) test puts outside the band, inside the
// kernel's update_halo guard.
template<int Order>
__device__ __forceinline__
CellBox das2d_update_interior_box(const SolverContext& solver)
{
    constexpr bool is_runtime = (Order == -1);
    constexpr int M_static = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : M_static;
    int update_halo = 2 * halo;
    return CellBox{solver.phys_x0(update_halo), solver.phys_x1(update_halo),
                   solver.phys_z0(update_halo), solver.phys_z1(update_halo)}
        .intersect({update_halo, solver.nx - update_halo, update_halo, solver.nz - update_halo});
}

// One cell of das2d_update_kernel: everything after the kernel's guards (see
// launch/cell_path.h).  Interior box: das2d_update_interior_box(); no optional
// outputs.
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void das2d_update_cell(
    int ix, int iz, int b,
    const DasWavefieldPointer2D& wf,
    const float* __restrict__ tmp_sxx_x,
    const float* __restrict__ tmp_szz_z,
    const float* __restrict__ tmp_txx_z,
    const float* __restrict__ tmp_tzz_x,
    const float* __restrict__ rho,
    const float* __restrict__ lambda,
    const float* __restrict__ mu,
    const SGradParam& grad_ctx,
    const ElasticCPMLPointer& cpml,
    const SolverContext& solver
)
{
    constexpr bool is_runtime = (Order == -1);
    constexpr int M_static = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : M_static;
    int update_halo = 2 * halo;

    int spatial_size = solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;
    auto f = wf.offset(b, spatial_size);

    const float* tmp_sxx_x_b = tmp_sxx_x + b * spatial_size;
    const float* tmp_szz_z_b = tmp_szz_z + b * spatial_size;
    const float* tmp_txx_z_b = tmp_txx_z + b * spatial_size;
    const float* tmp_tzz_x_b = tmp_tzz_x + b * spatial_size;

    const float* rho_b = rho + b * spatial_size;
    const float* lambda_b = lambda + b * spatial_size;
    const float* mu_b = mu + b * spatial_size;

    float dxx_sxx = sgradient<2, Order, X, DIFF_BACKWARD>(tmp_sxx_x_b, ix, 0, iz, grad_ctx);
    float dzz_szz = sgradient<2, Order, Z, DIFF_BACKWARD>(tmp_szz_z_b, ix, 0, iz, grad_ctx);
    float dzz_txx = sgradient<2, Order, Z, DIFF_BACKWARD>(tmp_txx_z_b, ix, 0, iz, grad_ctx);
    float dxx_tzz = sgradient<2, Order, X, DIFF_BACKWARD>(tmp_tzz_x_b, ix, 0, iz, grad_ctx);

    float inv_rho = 1.f / rho_b[idx];
    float lam = lambda_b[idx];
    float mu_ = mu_b[idx];

    // Interior fast-path: skip the four aux fields entirely when ax/bx vanish.
    // update_halo widens the bounds further than the standard halo, so we
    // re-key the PML check on the larger halo for safety.
    bool in_pml = false;
    if constexpr (!interior_path<Path>)
        in_pml = solver.in_pml_2d(ix, iz, update_halo);

    if (!in_pml) {
        float shear_xz = dzz_txx + dxx_tzz;
        float exx_new = f.exx[idx] + solver.dt * inv_rho * (dxx_sxx + shear_xz);
        float ezz_new = f.ezz[idx] + solver.dt * inv_rho * (dzz_szz + shear_xz);
        f.exx[idx] = exx_new;
        f.ezz[idx] = ezz_new;
        f.sxx[idx] += solver.dt * ((lam + 2.f * mu_) * exx_new + lam * ezz_new);
        f.szz[idx] += solver.dt * ((lam + 2.f * mu_) * ezz_new + lam * exx_new);
        f.txx[idx] += solver.dt * mu_ * exx_new;
        f.tzz[idx] += solver.dt * mu_ * ezz_new;
        f.das35[idx] = exx_new + ezz_new;
        f.das54x[idx] = 4.f * exx_new + ezz_new;
        f.das54z[idx] = exx_new + 4.f * ezz_new;
        return;
    }

    float ax = cpml.ax[ix];
    float bx = cpml.bx[ix];
    float az = cpml.az[iz];
    float bz = cpml.bz[iz];

    f.m_sxx_xb[idx] = ax * f.m_sxx_xb[idx] + bx * dxx_sxx;
    dxx_sxx += f.m_sxx_xb[idx];

    f.m_szz_zb[idx] = az * f.m_szz_zb[idx] + bz * dzz_szz;
    dzz_szz += f.m_szz_zb[idx];

    f.m_txx_zb[idx] = az * f.m_txx_zb[idx] + bz * dzz_txx;
    dzz_txx += f.m_txx_zb[idx];

    f.m_tzz_xb[idx] = ax * f.m_tzz_xb[idx] + bx * dxx_tzz;
    dxx_tzz += f.m_tzz_xb[idx];

    float shear_xz = dzz_txx + dxx_tzz;

    float exx_new = f.exx[idx] + solver.dt * inv_rho * (dxx_sxx + shear_xz);
    float ezz_new = f.ezz[idx] + solver.dt * inv_rho * (dzz_szz + shear_xz);
    f.exx[idx] = exx_new;
    f.ezz[idx] = ezz_new;

    f.sxx[idx] += solver.dt * ((lam + 2.f * mu_) * exx_new + lam * ezz_new);
    f.szz[idx] += solver.dt * ((lam + 2.f * mu_) * ezz_new + lam * exx_new);
    f.txx[idx] += solver.dt * mu_ * exx_new;
    f.tzz[idx] += solver.dt * mu_ * ezz_new;

    f.das35[idx] = exx_new + ezz_new;
    f.das54x[idx] = 4.f * exx_new + ezz_new;
    f.das54z[idx] = exx_new + 4.f * ezz_new;
}

template<int Order>
__global__ void das2d_update_kernel(
    DasWavefieldPointer2D wf,
    const float* __restrict__ tmp_sxx_x,
    const float* __restrict__ tmp_szz_z,
    const float* __restrict__ tmp_txx_z,
    const float* __restrict__ tmp_tzz_x,
    const float* __restrict__ rho,
    const float* __restrict__ lambda,
    const float* __restrict__ mu,
    SGradParam grad_ctx,
    ElasticCPMLPointer cpml,
    SolverContext solver
)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;
    int b = blockIdx.z;

    if (ix >= solver.nx || iz >= solver.nz || b >= solver.B) return;

    constexpr bool is_runtime = (Order == -1);
    constexpr int M_static = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : M_static;
    int update_halo = 2 * halo;

    if (ix < update_halo || ix >= solver.nx - update_halo ||
        iz < update_halo || iz >= solver.nz - update_halo) {
        return;
    }

    das2d_update_cell<Order>(ix, iz, b, wf, tmp_sxx_x, tmp_szz_z, tmp_txx_z, tmp_tzz_x, rho, lambda,
                             mu, grad_ctx, cpml, solver);
}

using das2d_update_kernel_fn = void (*)(DasWavefieldPointer2D, const float*,
    const float*, const float*, const float*, const float*, const float*, const float*,
    SGradParam, ElasticCPMLPointer, SolverContext);
SWEEP_BY_ORDER_DECL(das2d_update_kernel_fn, das2d_update_kernel_by_order);

// The cells of the three reconstruction kernels below: each has no PML branch,
// so its interior box is its guard box -- the halo box (first derivatives) or
// the update_halo box (reverse strain / stress).
template<int Order>
__device__ __forceinline__
CellBox das2d_nopml_halo_box(const SolverContext& solver)
{
    constexpr bool is_runtime = (Order == -1);
    constexpr int M_static = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : M_static;
    return {halo, solver.nx - halo, halo, solver.nz - halo};
}

template<int Order>
__device__ __forceinline__
CellBox das2d_update_halo_box(const SolverContext& solver)
{
    constexpr bool is_runtime = (Order == -1);
    constexpr int M_static = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : M_static;
    int update_halo = 2 * halo;
    return {update_halo, solver.nx - update_halo, update_halo, solver.nz - update_halo};
}

// One cell of das2d_first_derivatives_nopml_kernel: everything after the
// kernel's guards (see launch/cell_path.h).  Straight-line, so every path is
// the same code.  Interior box: das2d_nopml_halo_box().
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void das2d_first_derivatives_nopml_cell(
    int ix, int iz, int b,
    const DasWavefieldPointer2D& wf,
    float* __restrict__ tmp_sxx_x,
    float* __restrict__ tmp_szz_z,
    float* __restrict__ tmp_txx_z,
    float* __restrict__ tmp_tzz_x,
    const SGradParam& grad_ctx,
    const SolverContext& solver
)
{
    int spatial_size = solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;
    auto f = wf.offset(b, spatial_size);

    float* tmp_sxx_x_b = tmp_sxx_x + b * spatial_size;
    float* tmp_szz_z_b = tmp_szz_z + b * spatial_size;
    float* tmp_txx_z_b = tmp_txx_z + b * spatial_size;
    float* tmp_tzz_x_b = tmp_tzz_x + b * spatial_size;

    if constexpr (Order == -1) {
        // Run-time order: as before the base-pointer change (staggered.cuh).
        tmp_sxx_x_b[idx] = sgradient<2, Order, X, DIFF_FORWARD>(f.sxx, ix, 0, iz, grad_ctx);
        tmp_szz_z_b[idx] = sgradient<2, Order, Z, DIFF_FORWARD>(f.szz, ix, 0, iz, grad_ctx);
        tmp_txx_z_b[idx] = sgradient<2, Order, Z, DIFF_FORWARD>(f.txx, ix, 0, iz, grad_ctx);
        tmp_tzz_x_b[idx] = sgradient<2, Order, X, DIFF_FORWARD>(f.tzz, ix, 0, iz, grad_ctx);
    } else {
        // All four derivatives before the first store: nvcc then issues every
        // tap load up front instead of splitting them around a store.
        const float sxx_x = sgradient<2, Order, X, DIFF_FORWARD>(f.sxx, ix, 0, iz, grad_ctx);
        const float szz_z = sgradient<2, Order, Z, DIFF_FORWARD>(f.szz, ix, 0, iz, grad_ctx);
        const float txx_z = sgradient<2, Order, Z, DIFF_FORWARD>(f.txx, ix, 0, iz, grad_ctx);
        const float tzz_x = sgradient<2, Order, X, DIFF_FORWARD>(f.tzz, ix, 0, iz, grad_ctx);
        tmp_sxx_x_b[idx] = sxx_x;
        tmp_szz_z_b[idx] = szz_z;
        tmp_txx_z_b[idx] = txx_z;
        tmp_tzz_x_b[idx] = tzz_x;
    }
}

template<int Order>
__global__ void das2d_first_derivatives_nopml_kernel(
    DasWavefieldPointer2D wf,
    float* __restrict__ tmp_sxx_x,
    float* __restrict__ tmp_szz_z,
    float* __restrict__ tmp_txx_z,
    float* __restrict__ tmp_tzz_x,
    SGradParam grad_ctx,
    SolverContext solver
)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;
    int b = blockIdx.z;

    if (ix >= solver.nx || iz >= solver.nz || b >= solver.B) return;

    constexpr bool is_runtime = (Order == -1);
    constexpr int M_static = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : M_static;

    if (ix < halo || ix >= solver.nx - halo ||
        iz < halo || iz >= solver.nz - halo) {
        return;
    }

    das2d_first_derivatives_nopml_cell<Order>(ix, iz, b, wf, tmp_sxx_x, tmp_szz_z, tmp_txx_z, tmp_tzz_x,
                                              grad_ctx, solver);
}

using das2d_first_derivatives_nopml_kernel_fn = void (*)(DasWavefieldPointer2D, float*,
    float*, float*, float*, SGradParam, SolverContext);
SWEEP_BY_ORDER_DECL(das2d_first_derivatives_nopml_kernel_fn, das2d_first_derivatives_nopml_kernel_by_order);

// One cell of das2d_reverse_strain_nopml_kernel: everything after the
// kernel's guards (see launch/cell_path.h).  Straight-line, so every path is
// the same code.  Interior box: das2d_update_halo_box().
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void das2d_reverse_strain_nopml_cell(
    int ix, int iz, int b,
    const DasWavefieldPointer2D& wf,
    const float* __restrict__ tmp_sxx_x,
    const float* __restrict__ tmp_szz_z,
    const float* __restrict__ tmp_txx_z,
    const float* __restrict__ tmp_tzz_x,
    const float* __restrict__ rho,
    const SGradParam& grad_ctx,
    const SolverContext& solver
)
{
    int spatial_size = solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;
    auto f = wf.offset(b, spatial_size);

    const float* tmp_sxx_x_b = tmp_sxx_x + b * spatial_size;
    const float* tmp_szz_z_b = tmp_szz_z + b * spatial_size;
    const float* tmp_txx_z_b = tmp_txx_z + b * spatial_size;
    const float* tmp_tzz_x_b = tmp_tzz_x + b * spatial_size;
    const float* rho_b = rho + b * spatial_size;

    // Indexed taps (staggered.cuh SGradAddr): with the base-pointer form nvcc
    // issues all z taps, then all x taps, and this kernel runs 5% slower (A100).
    constexpr SGradAddr A = SGradAddr::Indexed;
    float dxx_sxx = sgradient<2, Order, X, DIFF_BACKWARD, A>(tmp_sxx_x_b, ix, 0, iz, grad_ctx);
    float dzz_szz = sgradient<2, Order, Z, DIFF_BACKWARD, A>(tmp_szz_z_b, ix, 0, iz, grad_ctx);
    float dzz_txx = sgradient<2, Order, Z, DIFF_BACKWARD, A>(tmp_txx_z_b, ix, 0, iz, grad_ctx);
    float dxx_tzz = sgradient<2, Order, X, DIFF_BACKWARD, A>(tmp_tzz_x_b, ix, 0, iz, grad_ctx);

    float inv_rho = 1.f / rho_b[idx];
    float shear_xz = dzz_txx + dxx_tzz;

    float exx_prev = f.exx[idx] - solver.dt * inv_rho * (dxx_sxx + shear_xz);
    float ezz_prev = f.ezz[idx] - solver.dt * inv_rho * (dzz_szz + shear_xz);
    f.exx[idx] = exx_prev;
    f.ezz[idx] = ezz_prev;
    f.das35[idx] = exx_prev + ezz_prev;
    f.das54x[idx] = 4.f * exx_prev + ezz_prev;
    f.das54z[idx] = exx_prev + 4.f * ezz_prev;
}

template<int Order>
__global__ void das2d_reverse_strain_nopml_kernel(
    DasWavefieldPointer2D wf,
    const float* __restrict__ tmp_sxx_x,
    const float* __restrict__ tmp_szz_z,
    const float* __restrict__ tmp_txx_z,
    const float* __restrict__ tmp_tzz_x,
    const float* __restrict__ rho,
    SGradParam grad_ctx,
    SolverContext solver
)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;
    int b = blockIdx.z;

    if (ix >= solver.nx || iz >= solver.nz || b >= solver.B) return;

    constexpr bool is_runtime = (Order == -1);
    constexpr int M_static = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : M_static;
    int update_halo = 2 * halo;

    if (ix < update_halo || ix >= solver.nx - update_halo ||
        iz < update_halo || iz >= solver.nz - update_halo) {
        return;
    }

    das2d_reverse_strain_nopml_cell<Order>(ix, iz, b, wf, tmp_sxx_x, tmp_szz_z, tmp_txx_z, tmp_tzz_x,
                                           rho, grad_ctx, solver);
}

using das2d_reverse_strain_nopml_kernel_fn = void (*)(DasWavefieldPointer2D,
    const float*, const float*, const float*, const float*, const float*, SGradParam,
    SolverContext);
SWEEP_BY_ORDER_DECL(das2d_reverse_strain_nopml_kernel_fn, das2d_reverse_strain_nopml_kernel_by_order);

// One cell of das2d_reverse_stress_nopml_kernel: everything after the
// kernel's guards (see launch/cell_path.h).  Pointwise and straight-line, so
// every path is the same code.  Interior box: das2d_update_halo_box().
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void das2d_reverse_stress_nopml_cell(
    int ix, int iz, int b,
    const DasWavefieldPointer2D& wf,
    const float* __restrict__ lambda,
    const float* __restrict__ mu,
    const SolverContext& solver
)
{
    int spatial_size = solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;
    auto f = wf.offset(b, spatial_size);

    const float* lambda_b = lambda + b * spatial_size;
    const float* mu_b = mu + b * spatial_size;

    float lam = lambda_b[idx];
    float mu_ = mu_b[idx];
    float exx = f.exx[idx];
    float ezz = f.ezz[idx];

    f.sxx[idx] -= solver.dt * ((lam + 2.f * mu_) * exx + lam * ezz);
    f.szz[idx] -= solver.dt * ((lam + 2.f * mu_) * ezz + lam * exx);
    f.txx[idx] -= solver.dt * mu_ * exx;
    f.tzz[idx] -= solver.dt * mu_ * ezz;
}

template<int Order>
__global__ void das2d_reverse_stress_nopml_kernel(
    DasWavefieldPointer2D wf,
    const float* __restrict__ lambda,
    const float* __restrict__ mu,
    SolverContext solver
)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;
    int b = blockIdx.z;

    if (ix >= solver.nx || iz >= solver.nz || b >= solver.B) return;

    constexpr bool is_runtime = (Order == -1);
    constexpr int M_static = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : M_static;
    int update_halo = 2 * halo;

    if (ix < update_halo || ix >= solver.nx - update_halo ||
        iz < update_halo || iz >= solver.nz - update_halo) {
        return;
    }

    das2d_reverse_stress_nopml_cell<Order>(ix, iz, b, wf, lambda, mu, solver);
}

using das2d_reverse_stress_nopml_kernel_fn = void (*)(DasWavefieldPointer2D,
    const float*, const float*, SolverContext);
SWEEP_BY_ORDER_DECL(das2d_reverse_stress_nopml_kernel_fn, das2d_reverse_stress_nopml_kernel_by_order);

// One cell of das2d_project_model_grad_kernel: everything after the kernel's
// bounds guard (see launch/cell_path.h).  Interior box: the `active` box,
// das2d_update_halo_box() -- an interior path skips the frame cells' das*
// zeroing; no optional outputs.  ``solver`` is taken BY VALUE, unlike the
// other cells: through a reference nvcc formed the `active` predicate chain
// differently (one instruction fewer, a different opcode mix) from the
// kernel it was split out of; by value the kernel keeps its SASS.
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void das2d_project_model_grad_cell(
    int ix, int iz, int b,
    const DasWavefieldPointer2D& adjoint,
    const float* __restrict__ exx_now,
    const float* __restrict__ ezz_now,
    const float* __restrict__ exx_prev,
    const float* __restrict__ ezz_prev,
    const float* __restrict__ vp,
    const float* __restrict__ vs,
    const float* __restrict__ rho,
    float* __restrict__ grad_vp,
    float* __restrict__ grad_vs,
    float* __restrict__ grad_rho,
    float* __restrict__ bar_dxx_sxx,
    float* __restrict__ bar_dzz_szz,
    float* __restrict__ bar_dzz_txx,
    float* __restrict__ bar_dxx_tzz,
    SolverContext solver
)
{
    int spatial_size = solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;
    auto a = adjoint.offset(b, spatial_size);

    constexpr bool is_runtime = (Order == -1);
    constexpr int M_static = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : M_static;
    int update_halo = 2 * halo;

    bool active = true;
    if constexpr (!interior_path<Path>)
        active = ix >= update_halo && ix < solver.nx - update_halo &&
                 iz >= update_halo && iz < solver.nz - update_halo;

    if (!active) {
        a.das35[idx] = 0.f;
        a.das54x[idx] = 0.f;
        a.das54z[idx] = 0.f;
        return;
    }

    const float* exx_now_b = exx_now + b * spatial_size;
    const float* ezz_now_b = ezz_now + b * spatial_size;
    const float* exx_prev_b = exx_prev + b * spatial_size;
    const float* ezz_prev_b = ezz_prev + b * spatial_size;
    const float* vp_b = vp + b * spatial_size;
    const float* vs_b = vs + b * spatial_size;
    const float* rho_b = rho + b * spatial_size;
    float* gvp = grad_vp + b * spatial_size;
    float* gvs = grad_vs + b * spatial_size;
    float* grho = grad_rho + b * spatial_size;
    float* q_sxx = bar_dxx_sxx + b * spatial_size;
    float* q_szz = bar_dzz_szz + b * spatial_size;
    float* q_txx = bar_dzz_txx + b * spatial_size;
    float* q_tzz = bar_dxx_tzz + b * spatial_size;

    float bar_exx = a.exx[idx] + a.das35[idx] + 4.f * a.das54x[idx] + a.das54z[idx];
    float bar_ezz = a.ezz[idx] + a.das35[idx] + a.das54x[idx] + 4.f * a.das54z[idx];
    a.das35[idx] = 0.f;
    a.das54x[idx] = 0.f;
    a.das54z[idx] = 0.f;

    const float exx = exx_now_b[idx];
    const float ezz = ezz_now_b[idx];
    const float vp_ = vp_b[idx];
    const float vs_ = vs_b[idx];
    const float rho_ = rho_b[idx];
    const float lambda = rho_ * (vp_ * vp_ - 2.f * vs_ * vs_);
    const float mu = rho_ * vs_ * vs_;

    const float bar_sxx = a.sxx[idx];
    const float bar_szz = a.szz[idx];
    const float bar_txx = a.txx[idx];
    const float bar_tzz = a.tzz[idx];

    const float grad_lambda = solver.dt * (bar_sxx + bar_szz) * (exx + ezz);
    const float grad_mu = solver.dt * (
        2.f * bar_sxx * exx +
        2.f * bar_szz * ezz +
        bar_txx * exx +
        bar_tzz * ezz
    );

    bar_exx += solver.dt * ((lambda + 2.f * mu) * bar_sxx + lambda * bar_szz + mu * bar_txx);
    bar_ezz += solver.dt * (lambda * bar_sxx + (lambda + 2.f * mu) * bar_szz + mu * bar_tzz);

    const float dexx = exx - exx_prev_b[idx];
    const float dezz = ezz - ezz_prev_b[idx];

    gvp[idx] += 2.f * rho_ * vp_ * grad_lambda;
    gvs[idx] += -4.f * rho_ * vs_ * grad_lambda + 2.f * rho_ * vs_ * grad_mu;
    grho[idx] += (vp_ * vp_ - 2.f * vs_ * vs_) * grad_lambda +
                 (vs_ * vs_) * grad_mu -
                 (bar_exx * dexx + bar_ezz * dezz) / rho_;

    a.exx[idx] = bar_exx;
    a.ezz[idx] = bar_ezz;

    const float common = solver.dt / rho_ * (bar_exx + bar_ezz);
    q_sxx[idx] = solver.dt / rho_ * bar_exx;
    q_szz[idx] = solver.dt / rho_ * bar_ezz;
    q_txx[idx] = common;
    q_tzz[idx] = common;
}

template<int Order>
__global__ void das2d_project_model_grad_kernel(
    DasWavefieldPointer2D adjoint,
    const float* __restrict__ exx_now,
    const float* __restrict__ ezz_now,
    const float* __restrict__ exx_prev,
    const float* __restrict__ ezz_prev,
    const float* __restrict__ vp,
    const float* __restrict__ vs,
    const float* __restrict__ rho,
    float* __restrict__ grad_vp,
    float* __restrict__ grad_vs,
    float* __restrict__ grad_rho,
    float* __restrict__ bar_dxx_sxx,
    float* __restrict__ bar_dzz_szz,
    float* __restrict__ bar_dzz_txx,
    float* __restrict__ bar_dxx_tzz,
    SolverContext solver
)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;
    int b = blockIdx.z;

    if (ix >= solver.nx || iz >= solver.nz || b >= solver.B) return;

    das2d_project_model_grad_cell<Order>(ix, iz, b, adjoint, exx_now, ezz_now, exx_prev, ezz_prev, vp,
                                         vs, rho, grad_vp, grad_vs, grad_rho, bar_dxx_sxx, bar_dzz_szz,
                                         bar_dzz_txx, bar_dxx_tzz, solver);
}

using das2d_project_model_grad_kernel_fn = void (*)(DasWavefieldPointer2D, const float*,
    const float*, const float*, const float*, const float*, const float*, const float*,
    float*, float*, float*, float*, float*, float*, float*, SolverContext);
SWEEP_BY_ORDER_DECL(das2d_project_model_grad_kernel_fn, das2d_project_model_grad_kernel_by_order);

template<int Order, int Direction>
__global__ void das2d_second_derivative_adjoint_kernel(
    DasWavefieldPointer2D adjoint,
    const float* __restrict__ bar_out,
    float* __restrict__ bar_tmp,
    float* __restrict__ adj_memory,
    SGradParam grad_ctx,
    ElasticCPMLPointer cpml,
    SolverContext solver
)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;
    int b = blockIdx.z;

    if (ix >= solver.nx || iz >= solver.nz || b >= solver.B) return;

    constexpr bool is_runtime = (Order == -1);
    constexpr int M_static = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : M_static;
    int update_halo = 2 * halo;

    if (ix < update_halo || ix >= solver.nx - update_halo ||
        iz < update_halo || iz >= solver.nz - update_halo) {
        return;
    }

    int spatial_size = solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;

    const float* q_b = bar_out + b * spatial_size;
    float* tmp_b = bar_tmp + b * spatial_size;
    float* mem_b = adj_memory + b * spatial_size;

    const float q = q_b[idx];
    const float acoef = (Direction == X) ? cpml.ax[ix] : cpml.az[iz];
    const float bcoef = (Direction == X) ? cpml.bx[ix] : cpml.bz[iz];
    const float total_memory_bar = mem_b[idx] + q;
    const float derivative_bar = q + bcoef * total_memory_bar;
    mem_b[idx] = acoef * total_memory_bar;

    das2d_scatter_sgradient_adjoint<Order, Direction, DIFF_BACKWARD>(
        derivative_bar,
        tmp_b,
        ix,
        iz,
        grad_ctx
    );
}

template<int Order, int Direction>
__global__ void das2d_first_derivative_adjoint_kernel(
    DasWavefieldPointer2D adjoint,
    const float* __restrict__ bar_tmp,
    float* __restrict__ adj_memory,
    float* __restrict__ adj_field,
    SGradParam grad_ctx,
    ElasticCPMLPointer cpml,
    SolverContext solver
)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;
    int b = blockIdx.z;

    if (ix >= solver.nx || iz >= solver.nz || b >= solver.B) return;

    constexpr bool is_runtime = (Order == -1);
    constexpr int M_static = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : M_static;

    if (ix < halo || ix >= solver.nx - halo ||
        iz < halo || iz >= solver.nz - halo) {
        return;
    }

    int spatial_size = solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;

    const float* tmp_b = bar_tmp + b * spatial_size;
    float* mem_b = adj_memory + b * spatial_size;
    float* field_b = adj_field + b * spatial_size;

    const float q = tmp_b[idx];
    const float acoef = (Direction == X) ? cpml.axh[ix] : cpml.azh[iz];
    const float bcoef = (Direction == X) ? cpml.bxh[ix] : cpml.bzh[iz];
    const float total_memory_bar = mem_b[idx] + q;
    const float derivative_bar = q + bcoef * total_memory_bar;
    mem_b[idx] = acoef * total_memory_bar;

    das2d_scatter_sgradient_adjoint<Order, Direction, DIFF_FORWARD>(
        derivative_bar,
        field_b,
        ix,
        iz,
        grad_ctx
    );
}
