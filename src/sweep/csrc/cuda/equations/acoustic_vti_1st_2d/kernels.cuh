#pragma once
#include "../../launch/by_order.cuh"
#include "../../launch/cell_path.h"
#include <cuda.h>
#include <cuda_runtime.h>

#include "../../operators/staggered.cuh"
#include "../../operators/gradient.cuh"
#include "../../common/context.h"
#include "../../common/elastic.h"   // reuses ElasticCPMLPointer (8 vals in 2D)
#include "../../../core/check.h"


namespace acoustic_vti_1st_2d {

// sgradient: kSGradAddrRtOriginal (staggered.cuh) on every call.

// ---------------------------------------------------------------------------
// Wavefield pointer view: 4 physical fields + 4 CPML memory variables
// Layout in Python field order (matches AcousticVTI1st.FIELD_SPECS):
//     [vx, vz, sH, sV, m_sHx, m_sVz, m_vxx, m_vzz]
// ---------------------------------------------------------------------------

struct VTIWavefieldPointer {
    float* __restrict__ vx;
    float* __restrict__ vz;
    float* __restrict__ sH;
    float* __restrict__ sV;
    float* __restrict__ m_sHx;
    float* __restrict__ m_sVz;
    float* __restrict__ m_vxx;
    float* __restrict__ m_vzz;

    __device__ VTIWavefieldPointer offset(int b, int spatial_size) const
    {
        VTIWavefieldPointer out = *this;
        const int shift = b * spatial_size;
        out.vx    += shift;
        out.vz    += shift;
        out.sH    += shift;
        out.sV    += shift;
        out.m_sHx += shift;
        out.m_sVz += shift;
        out.m_vxx += shift;
        out.m_vzz += shift;
        return out;
    }
};


// ---------------------------------------------------------------------------
// LAUNCH macros (compile-time order dispatch, same pattern as elastic2d)
// ---------------------------------------------------------------------------

#define LAUNCH_VTI_VELOCITY(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(acoustic_vti_1st_2d::velocity_kernel_by_order, order, grid, block, __VA_ARGS__)


#define LAUNCH_VTI_STRESS(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(acoustic_vti_1st_2d::stress_kernel_by_order, order, grid, block, __VA_ARGS__)


// ---------------------------------------------------------------------------
// Velocity update kernel
//
//   ∂v_x/∂t = (1/ρ) ∂σ_H/∂x          (∂σ_H/∂x via forward staggered in x)
//   ∂v_z/∂t = (1/ρ) ∂σ_V/∂z          (∂σ_V/∂z via forward staggered in z)
//
// CPML: half-step coefficients (axh/bxh, azh/bzh).
// Reference: Duveneck et al. (2008), Eq (2).
// ---------------------------------------------------------------------------

// The halo guard of the stencil kernels below: [halo, n - halo) per axis.
template<int Order>
__device__ __forceinline__
CellBox vti2d_halo_box(const SolverContext& solver)
{
    constexpr bool is_runtime = (Order == -1);
    constexpr int  M_static   = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : M_static;
    return {halo, solver.nx - halo, halo, solver.nz - halo};
}

// Where velocity_kernel_cell / stress_kernel_cell may run off their own path:
// past the halo guard and outside the PML band (solver.in_sg_pml_2d false).
template<int Order>
__device__ __forceinline__
CellBox vti2d_pml_interior_box(const SolverContext& solver)
{
    constexpr bool is_runtime = (Order == -1);
    constexpr int  M_static   = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : M_static;
    return CellBox{solver.phys_x0(halo), solver.phys_x1(halo) - solver.sg_hi(2),
                   solver.phys_z0(halo), solver.phys_z1(halo) - solver.sg_hi(0)}
        .intersect(vti2d_halo_box<Order>(solver));
}

// One cell of velocity_kernel: everything after the kernel's bounds guards
// (see launch/cell_path.h).  Interior box: vti2d_pml_interior_box().
//
// The CPML profiles come in as separate __restrict__ pointers, not as the
// ElasticCPMLPointer: nvcc honours the __restrict__ of a struct MEMBER only
// where it is loaded straight from the kernel parameter, so a cell handed the
// struct (by reference or by value) loads the profiles without the read-only
// cache (LDG.E instead of LDG.E.CONSTANT) -- a change to the CUDA kernel.
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void velocity_kernel_cell(
    int ix, int iz, int b,
    const VTIWavefieldPointer& wf,
    const float* __restrict__ inv_rho,
    const SGradParam& grad_ctx,
    const float* __restrict__ cpml_axh,
    const float* __restrict__ cpml_bxh,
    const float* __restrict__ cpml_azh,
    const float* __restrict__ cpml_bzh,
    const SolverContext& solver
)
{
    constexpr bool is_runtime = (Order == -1);
    constexpr int  M_static   = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : M_static;

    long long spatial_size = (long long)solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;

    auto f = wf.offset(b, spatial_size);
    const float* inv_rho_b = inv_rho + b * spatial_size;

    // Stress spatial derivatives at velocity locations.
    //   ∂σ_H/∂x  : center→x-face  → forward staggered
    //   ∂σ_V/∂z  : center→z-face  → forward staggered
    float dsH_dx = sgradient<2, Order, X, DIFF_FORWARD, kSGradAddrRtOriginal<Order>>(f.sH, ix, 0, iz, grad_ctx);
    float dsV_dz = sgradient<2, Order, Z, DIFF_FORWARD, kSGradAddrRtOriginal<Order>>(f.sV, ix, 0, iz, grad_ctx);

    float inv_rho_val = inv_rho_b[idx];

    // PML / interior split — outside the PML the half-step coefficients
    // axh/bxh/azh/bzh vanish so the memory variables remain zero.
    bool in_pml = false;
    if constexpr (!interior_path<Path>)
        in_pml =
            solver.in_sg_pml_2d(ix, iz, halo);

    if (!in_pml) {
        f.vx[idx] += solver.dt * inv_rho_val * dsH_dx;
        f.vz[idx] += solver.dt * inv_rho_val * dsV_dz;
        return;
    }

    float axh = cpml_axh[ix];
    float bxh = cpml_bxh[ix];
    float azh = cpml_azh[iz];
    float bzh = cpml_bzh[iz];

    f.m_sHx[idx] = axh * f.m_sHx[idx] + bxh * dsH_dx;
    dsH_dx     += f.m_sHx[idx];

    f.m_sVz[idx] = azh * f.m_sVz[idx] + bzh * dsV_dz;
    dsV_dz     += f.m_sVz[idx];

    f.vx[idx] += solver.dt * inv_rho_val * dsH_dx;
    f.vz[idx] += solver.dt * inv_rho_val * dsV_dz;
}

template<int Order>
__global__ void velocity_kernel(
    VTIWavefieldPointer wf,
    const float* __restrict__ inv_rho,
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

    velocity_kernel_cell<Order>(ix, iz, b, wf, inv_rho, grad_ctx,
                                cpml.axh, cpml.bxh, cpml.azh, cpml.bzh, solver);
}

using velocity_kernel_fn = void (*)(VTIWavefieldPointer, const float*, SGradParam,
    ElasticCPMLPointer, SolverContext);
SWEEP_BY_ORDER_DECL(velocity_kernel_fn, velocity_kernel_by_order);


// ---------------------------------------------------------------------------
// Stress update kernel
//
//   ∂σ_H/∂t = c11 ∂v_x/∂x + c13 ∂v_z/∂z
//   ∂σ_V/∂t = c13 ∂v_x/∂x + c33 ∂v_z/∂z
//
// where c11 = ρ V_P² (1+2ε), c33 = ρ V_P², c13 = ρ V_P² √(1+2δ).
// CPML: cell-centre coefficients (ax/bx, az/bz).
// Reference: Duveneck et al. (2008), Eq (1)–(2).
// ---------------------------------------------------------------------------

// One cell of stress_kernel: everything after the kernel's bounds guards
// (see launch/cell_path.h).  Interior box: vti2d_pml_interior_box().
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void stress_kernel_cell(
    int ix, int iz, int b,
    const VTIWavefieldPointer& wf,
    const float* __restrict__ c11,
    const float* __restrict__ c33,
    const float* __restrict__ c13,
    const SGradParam& grad_ctx,
    const float* __restrict__ cpml_ax,
    const float* __restrict__ cpml_bx,
    const float* __restrict__ cpml_az,
    const float* __restrict__ cpml_bz,
    const SolverContext& solver
)
{
    constexpr bool is_runtime = (Order == -1);
    constexpr int  M_static   = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : M_static;

    long long spatial_size = (long long)solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;

    auto f = wf.offset(b, spatial_size);
    const float* c11_b = c11 + b * spatial_size;
    const float* c33_b = c33 + b * spatial_size;
    const float* c13_b = c13 + b * spatial_size;

    // Velocity spatial derivatives at stress locations (cell centre):
    //   ∂v_x/∂x  : x-face→center → backward staggered
    //   ∂v_z/∂z  : z-face→center → backward staggered
    float dvx_dx = sgradient<2, Order, X, DIFF_BACKWARD, kSGradAddrRtOriginal<Order>>(f.vx, ix, 0, iz, grad_ctx);
    float dvz_dz = sgradient<2, Order, Z, DIFF_BACKWARD, kSGradAddrRtOriginal<Order>>(f.vz, ix, 0, iz, grad_ctx);

    float C11 = c11_b[idx];
    float C33 = c33_b[idx];
    float C13 = c13_b[idx];

    bool in_pml = false;
    if constexpr (!interior_path<Path>)
        in_pml =
            solver.in_sg_pml_2d(ix, iz, halo);

    if (!in_pml) {
        f.sH[idx] += solver.dt * (C11 * dvx_dx + C13 * dvz_dz);
        f.sV[idx] += solver.dt * (C13 * dvx_dx + C33 * dvz_dz);
        return;
    }

    float ax = cpml_ax[ix];
    float bx = cpml_bx[ix];
    float az = cpml_az[iz];
    float bz = cpml_bz[iz];

    f.m_vxx[idx] = ax * f.m_vxx[idx] + bx * dvx_dx;
    dvx_dx     += f.m_vxx[idx];

    f.m_vzz[idx] = az * f.m_vzz[idx] + bz * dvz_dz;
    dvz_dz     += f.m_vzz[idx];

    f.sH[idx] += solver.dt * (C11 * dvx_dx + C13 * dvz_dz);
    f.sV[idx] += solver.dt * (C13 * dvx_dx + C33 * dvz_dz);
}

template<int Order>
__global__ void stress_kernel(
    VTIWavefieldPointer wf,
    const float* __restrict__ c11,
    const float* __restrict__ c33,
    const float* __restrict__ c13,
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

    stress_kernel_cell<Order>(ix, iz, b, wf, c11, c33, c13, grad_ctx,
                              cpml.ax, cpml.bx, cpml.az, cpml.bz, solver);
}

using stress_kernel_fn = void (*)(VTIWavefieldPointer, const float*, const float*,
    const float*, SGradParam, ElasticCPMLPointer, SolverContext);
SWEEP_BY_ORDER_DECL(stress_kernel_fn, stress_kernel_by_order);


// ===========================================================================
//   NO-PML kernels — used by backward_bs to **time-reverse** the saved
//   forward state inside the interior.  Same equations as the PML kernels
//   but:
//   (a) the CPML memory-variable fast-path is removed (the boundary cells
//       in the PML band are restored from the saver after each step), so
//       the m_* fields are never read;
//   (b) `+= dt * ...` becomes `-= dt * ...` to step the forward state
//       backward in time by one Δt.
// ===========================================================================

// The guard of both no-PML kernels -- the legacy abcn + M + 1 band on every
// side -- and the box their cells run in: the body has no run-time test.
template<int Order>
__device__ __forceinline__
CellBox vti2d_nopml_box(const SolverContext& solver)
{
    int M;
    if constexpr (Order == -1) { M = solver.M; } else { M = Order / 2; }
    int halo = solver.abcn + M + 1;
    return {halo, solver.nx - halo, halo, solver.nz - halo};
}

// One cell of velocity_kernel_nopml: everything after the kernel's guards
// (see launch/cell_path.h).  Interior box: vti2d_nopml_box(); no run-time
// test, so every path is the same code.
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void velocity_kernel_nopml_cell(
    int ix, int iz, int b,
    const VTIWavefieldPointer& wf,
    const float* __restrict__ inv_rho,
    const SGradParam& grad_ctx,
    const SolverContext& solver
)
{
    long long spatial_size = (long long)solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;

    auto f = wf.offset(b, spatial_size);
    const float* inv_rho_b = inv_rho + b * spatial_size;

    float dsH_dx = sgradient<2, Order, X, DIFF_FORWARD, kSGradAddrRtOriginal<Order>>(f.sH, ix, 0, iz, grad_ctx);
    float dsV_dz = sgradient<2, Order, Z, DIFF_FORWARD, kSGradAddrRtOriginal<Order>>(f.sV, ix, 0, iz, grad_ctx);

    float ir = inv_rho_b[idx];
    // Time-reverse: subtract one forward step.
    f.vx[idx] -= solver.dt * ir * dsH_dx;
    f.vz[idx] -= solver.dt * ir * dsV_dz;
}

template<int Order>
__global__ void velocity_kernel_nopml(
    VTIWavefieldPointer wf,
    const float* __restrict__ inv_rho,
    SGradParam grad_ctx,
    SolverContext solver
)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;
    int b  = blockIdx.z;

    if (ix >= solver.nx || iz >= solver.nz) return;

    int M;
    if constexpr (Order == -1) { M = solver.M; } else { M = Order / 2; }
    int halo = solver.abcn + M + 1;
    if (ix < halo || ix >= solver.nx - halo ||
        iz < halo || iz >= solver.nz - halo)
        return;

    velocity_kernel_nopml_cell<Order>(ix, iz, b, wf, inv_rho, grad_ctx, solver);
}

using velocity_kernel_nopml_fn = void (*)(VTIWavefieldPointer, const float*, SGradParam,
    SolverContext);
SWEEP_BY_ORDER_DECL(velocity_kernel_nopml_fn, velocity_kernel_nopml_by_order);

// One cell of stress_kernel_nopml (see velocity_kernel_nopml_cell).
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void stress_kernel_nopml_cell(
    int ix, int iz, int b,
    const VTIWavefieldPointer& wf,
    const float* __restrict__ c11,
    const float* __restrict__ c33,
    const float* __restrict__ c13,
    const SGradParam& grad_ctx,
    const SolverContext& solver
)
{
    long long spatial_size = (long long)solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;

    auto f = wf.offset(b, spatial_size);
    const float* c11_b = c11 + b * spatial_size;
    const float* c33_b = c33 + b * spatial_size;
    const float* c13_b = c13 + b * spatial_size;

    float dvx_dx = sgradient<2, Order, X, DIFF_BACKWARD, kSGradAddrRtOriginal<Order>>(f.vx, ix, 0, iz, grad_ctx);
    float dvz_dz = sgradient<2, Order, Z, DIFF_BACKWARD, kSGradAddrRtOriginal<Order>>(f.vz, ix, 0, iz, grad_ctx);

    float C11 = c11_b[idx];
    float C33 = c33_b[idx];
    float C13 = c13_b[idx];

    // Time-reverse: subtract one forward step.
    f.sH[idx] -= solver.dt * (C11 * dvx_dx + C13 * dvz_dz);
    f.sV[idx] -= solver.dt * (C13 * dvx_dx + C33 * dvz_dz);
}

template<int Order>
__global__ void stress_kernel_nopml(
    VTIWavefieldPointer wf,
    const float* __restrict__ c11,
    const float* __restrict__ c33,
    const float* __restrict__ c13,
    SGradParam grad_ctx,
    SolverContext solver
)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;
    int b  = blockIdx.z;

    if (ix >= solver.nx || iz >= solver.nz) return;

    int M;
    if constexpr (Order == -1) { M = solver.M; } else { M = Order / 2; }
    int halo = solver.abcn + M + 1;
    if (ix < halo || ix >= solver.nx - halo ||
        iz < halo || iz >= solver.nz - halo)
        return;

    stress_kernel_nopml_cell<Order>(ix, iz, b, wf, c11, c33, c13, grad_ctx, solver);
}

using stress_kernel_nopml_fn = void (*)(VTIWavefieldPointer, const float*, const float*,
    const float*, SGradParam, SolverContext);
SWEEP_BY_ORDER_DECL(stress_kernel_nopml_fn, stress_kernel_nopml_by_order);


#define LAUNCH_VTI_VELOCITY_NOPML(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(acoustic_vti_1st_2d::velocity_kernel_nopml_by_order, order, grid, block, __VA_ARGS__)

#define LAUNCH_VTI_STRESS_NOPML(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(acoustic_vti_1st_2d::stress_kernel_nopml_by_order, order, grid, block, __VA_ARGS__)


// ===========================================================================
//                     ADJOINT (BACKWARD) KERNELS
// ---------------------------------------------------------------------------
// Implements the discrete adjoint of the Duveneck (2008) VTI step, CPML
// included: the two pre-multiply kernels below carry the transpose of the
// forward memory-variable recursion in the adjoint wavefield's own m_* slots.
// Without it the adjoint field crossed the absorbing band undamped and came
// back off the outer edge of the grid (c vs eager 2e-2 at abcn = 30 with the
// receivers 6 cells from the band).
//
// Derivation summary
// ------------------
// Forward step (one leapfrog cycle):
//   vx += dt * inv_rho * Df_x(sH)
//   vz += dt * inv_rho * Df_z(sV)
//   sH += dt * (c11 * Db_x(vx) + c13 * Db_z(vz))     // uses NEW vx, vz
//   sV += dt * (c13 * Db_x(vx) + c33 * Db_z(vz))
//
// Adjoint state propagation (going backward in time, accumulate "+="):
//   λvx += -dt * c11 * Df_x(λsH) - dt * c13 * Df_x(λsV)   // from stress update
//   λvz += -dt * c13 * Df_z(λsH) - dt * c33 * Df_z(λsV)
//   λsH += -dt * inv_rho * Db_x(λvx)                       // from velocity update
//   λsV += -dt * inv_rho * Db_z(λvz)
//
// Material-parameter gradients per time step:
//   grad_c11    += dt * λsH * Db_x(vx_fwd)
//   grad_c13    += dt * (λsH * Db_z(vz_fwd) + λsV * Db_x(vx_fwd))
//   grad_c33    += dt * λsV * Db_z(vz_fwd)
//   grad_irho   += dt * (λvx * Df_x(sH_fwd) + λvz * Df_z(sV_fwd))
//
// Chain rule to (vp, ε, δ, ρ) is applied in calculate_grad_kernel.
// ===========================================================================


// ---------------------------------------------------------------------------
// Adjoint propagation — split into TWO kernels to avoid the read/write race
// hazard.  In kernel A we read λ_sH/λ_sV and write to λ_vx/λ_vz; in kernel B
// we read the *new* λ_vx/λ_vz and write to λ_sH/λ_sV.  Splitting forces a
// global sync between the two halves.
//
// Order matches the *reverse* of the forward step:
//   forward = velocity-update → stress-update
//   adjoint = adjoint(stress-update) → adjoint(velocity-update)
// ---------------------------------------------------------------------------

// Pre-multiply for kernel A.  The forward stress update is
//
//     s += dt * (c11 * Db_x(v_x) + c13 * Db_z(v_z))
//
// so as an operator on v_x it is M_c11 o Db_x, whose adjoint is
// Db_x^T o M_c11 = -Df_x( c11 * . ) — the stiffness multiplies the adjoint
// stress AT THE STRESS LOCATION and only then is differentiated.  Applying it
// after the derivative instead, as `c11[idx] * Df_x(λsH)`, is the same thing
// only for a homogeneous model; for a heterogeneous one the two differ by a
// grad(c) term that accumulates once per step.  Materialise the products here
// so the stencil differentiates the right field.
//
// In the absorbing band the forward stress update differentiates through a
// memory variable,
//
//     m_vxx' = ax * m_vxx + bx * Db_x(v_x),   s += dt * c11 * (Db_x(v_x) + m_vxx'),
//
// so the field kernel A must differentiate is the transpose of that recursion
// applied to p = c11*λsH + c13*λsV (the adjoint of the effective derivative,
// dt taken out; the adjoint memory carries the same 1/dt scale):
//
//     tmp = λm_vxx + p;   p_out = p + bx * tmp;   λm_vxx' = ax * tmp
//
// (elastic2d's stress_adjoint_prepare).  It runs exactly where the forward
// kernel updates its memory -- inside the band, off the stencil halo -- so
// elsewhere p_out = p and the interior is bit-identical to the plain adjoint.
//
// The two pre-multiply kernels are pointwise with no guard past the grid's
// own; their cells' interior box is in_sg_pml_2d's interior at halo M
// (backward.cu vti2d_premultiply_box), where the band's transpose is dead
// code, and the band and the grid's edge run through the kernels themselves.
// The pointer structs and the context are taken by value, as the kernels take
// them: through references nvcc schedules the CPML branch's address arithmetic
// differently and the kernels' machine code would move.
template<int Dummy, CellPath Path = CellPath::Any>
__device__ __forceinline__
void adjoint_premultiply_stress_cell(
    int ix, int iz, int b,
    VTIWavefieldPointer adj,
    const float* __restrict__ c11,
    const float* __restrict__ c33,
    const float* __restrict__ c13,
    float* __restrict__ px,
    float* __restrict__ pz,
    ElasticCPMLPointer cpml,
    SolverContext solver
)
{
    // No halo guard: the stencil in kernel A reads these cells, so they must be
    // filled everywhere, not just where kernel A writes.
    long long spatial_size = (long long)solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;
    long long u_idx = (long long)b * spatial_size + idx;

    auto a = adj.offset(b, spatial_size);
    const float lSH = a.sH[idx];
    const float lSV = a.sV[idx];
    float p_x = c11[u_idx] * lSH + c13[u_idx] * lSV;
    float p_z = c13[u_idx] * lSH + c33[u_idx] * lSV;

    if constexpr (!interior_path<Path>) {
        const int halo = solver.M;
        if (ix >= halo && ix < solver.nx - halo && iz >= halo && iz < solver.nz - halo &&
            solver.in_sg_pml_2d(ix, iz, halo)) {
            const float tx = a.m_vxx[idx] + p_x;
            const float tz = a.m_vzz[idx] + p_z;
            p_x += cpml.bx[ix] * tx;
            p_z += cpml.bz[iz] * tz;
            a.m_vxx[idx] = cpml.ax[ix] * tx;
            a.m_vzz[idx] = cpml.az[iz] * tz;
        }
    }
    px[u_idx] = p_x;
    pz[u_idx] = p_z;
}

template<int Dummy>
__global__ void adjoint_premultiply_stress_kernel(
    VTIWavefieldPointer adj,
    const float* __restrict__ c11,
    const float* __restrict__ c33,
    const float* __restrict__ c13,
    float* __restrict__ px,          // c11*λsH + c13*λsV   (feeds λvx)
    float* __restrict__ pz,          // c13*λsH + c33*λsV   (feeds λvz)
    ElasticCPMLPointer cpml,
    SolverContext solver
)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;
    int b  = blockIdx.z;
    if (ix >= solver.nx || iz >= solver.nz) return;

    adjoint_premultiply_stress_cell<Dummy>(ix, iz, b, adj, c11, c33, c13, px, pz, cpml, solver);
}


// Pre-multiply for kernel B.  Forward: v += dt * inv_rho * Df_x(s), so the
// adjoint w.r.t. s is -dt * Db_x( inv_rho * λv ) — inv_rho sits at the VELOCITY
// location, inside the derivative.  In the band the velocity update reads
// Df_x(s) + m_sHx' with m_sHx' = axh * m_sHx + bxh * Df_x(s); its transpose is
// the same three lines as in the stress pre-multiply, on the half-step
// coefficients.
template<int Dummy, CellPath Path = CellPath::Any>
__device__ __forceinline__
void adjoint_premultiply_vel_cell(
    int ix, int iz, int b,
    VTIWavefieldPointer adj,
    const float* __restrict__ inv_rho,
    float* __restrict__ qx,
    float* __restrict__ qz,
    ElasticCPMLPointer cpml,
    SolverContext solver
)
{
    long long spatial_size = (long long)solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;
    long long u_idx = (long long)b * spatial_size + idx;

    auto a = adj.offset(b, spatial_size);
    float q_x = inv_rho[u_idx] * a.vx[idx];
    float q_z = inv_rho[u_idx] * a.vz[idx];

    if constexpr (!interior_path<Path>) {
        const int halo = solver.M;
        if (ix >= halo && ix < solver.nx - halo && iz >= halo && iz < solver.nz - halo &&
            solver.in_sg_pml_2d(ix, iz, halo)) {
            const float tx = a.m_sHx[idx] + q_x;
            const float tz = a.m_sVz[idx] + q_z;
            q_x += cpml.bxh[ix] * tx;
            q_z += cpml.bzh[iz] * tz;
            a.m_sHx[idx] = cpml.axh[ix] * tx;
            a.m_sVz[idx] = cpml.azh[iz] * tz;
        }
    }
    qx[u_idx] = q_x;
    qz[u_idx] = q_z;
}

template<int Dummy>
__global__ void adjoint_premultiply_vel_kernel(
    VTIWavefieldPointer adj,
    const float* __restrict__ inv_rho,
    float* __restrict__ qx,          // inv_rho * λvx   (feeds λsH)
    float* __restrict__ qz,          // inv_rho * λvz   (feeds λsV)
    ElasticCPMLPointer cpml,
    SolverContext solver
)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;
    int b  = blockIdx.z;
    if (ix >= solver.nx || iz >= solver.nz) return;

    adjoint_premultiply_vel_cell<Dummy>(ix, iz, b, adj, inv_rho, qx, qz, cpml, solver);
}


// Kernel A: λ_sH/λ_sV → contribute to λ_vx/λ_vz  (adjoint of stress update)
//   λvx += -dt * Df_x(c11*λsH + c13*λsV)
//   λvz += -dt * Df_z(c13*λsH + c33*λsV)
//
// Kernels A and B (and their cells) have no run-time test past the halo
// guard -- the band's memory transpose is in the pre-multiplies -- so their
// interior box is vti2d_halo_box() and every path is the same code.
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void adjoint_stress_to_vel_cell(
    int ix, int iz, int b,
    const VTIWavefieldPointer& adj,
    const float* __restrict__ px,
    const float* __restrict__ pz,
    const SGradParam& grad_ctx,
    const SolverContext& solver
)
{
    long long spatial_size = (long long)solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;

    auto a = adj.offset(b, spatial_size);
    const float* px_b = px + b * spatial_size;
    const float* pz_b = pz + b * spatial_size;

    float dpx_dx = sgradient<2, Order, X, DIFF_FORWARD, kSGradAddrRtOriginal<Order>>(px_b, ix, 0, iz, grad_ctx);
    float dpz_dz = sgradient<2, Order, Z, DIFF_FORWARD, kSGradAddrRtOriginal<Order>>(pz_b, ix, 0, iz, grad_ctx);

    a.vx[idx] += -solver.dt * dpx_dx;
    a.vz[idx] += -solver.dt * dpz_dz;
}

template<int Order>
__global__ void adjoint_stress_to_vel_kernel(
    VTIWavefieldPointer adj,
    const float* __restrict__ px,
    const float* __restrict__ pz,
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

    adjoint_stress_to_vel_cell<Order>(ix, iz, b, adj, px, pz, grad_ctx, solver);
}

using adjoint_stress_to_vel_kernel_fn = void (*)(VTIWavefieldPointer, const float*,
    const float*, SGradParam, SolverContext);
SWEEP_BY_ORDER_DECL(adjoint_stress_to_vel_kernel_fn, adjoint_stress_to_vel_kernel_by_order);


// Kernel B: λ_vx/λ_vz → contribute to λ_sH/λ_sV  (adjoint of velocity update)
//   λsH += -dt * Db_x(inv_rho * λvx)
//   λsV += -dt * Db_z(inv_rho * λvz)
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void adjoint_vel_to_stress_cell(
    int ix, int iz, int b,
    const VTIWavefieldPointer& adj,
    const float* __restrict__ qx,
    const float* __restrict__ qz,
    const SGradParam& grad_ctx,
    const SolverContext& solver
)
{
    long long spatial_size = (long long)solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;

    auto a = adj.offset(b, spatial_size);
    const float* qx_b = qx + b * spatial_size;
    const float* qz_b = qz + b * spatial_size;

    float dqx_dx = sgradient<2, Order, X, DIFF_BACKWARD, kSGradAddrRtOriginal<Order>>(qx_b, ix, 0, iz, grad_ctx);
    float dqz_dz = sgradient<2, Order, Z, DIFF_BACKWARD, kSGradAddrRtOriginal<Order>>(qz_b, ix, 0, iz, grad_ctx);

    a.sH[idx] += -solver.dt * dqx_dx;
    a.sV[idx] += -solver.dt * dqz_dz;
}

template<int Order>
__global__ void adjoint_vel_to_stress_kernel(
    VTIWavefieldPointer adj,
    const float* __restrict__ qx,
    const float* __restrict__ qz,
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

    adjoint_vel_to_stress_cell<Order>(ix, iz, b, adj, qx, qz, grad_ctx, solver);
}

using adjoint_vel_to_stress_kernel_fn = void (*)(VTIWavefieldPointer, const float*,
    const float*, SGradParam, SolverContext);
SWEEP_BY_ORDER_DECL(adjoint_vel_to_stress_kernel_fn, adjoint_vel_to_stress_kernel_by_order);


// ---------------------------------------------------------------------------
// Gradient kernel — accumulates ∂L/∂vp, ∂L/∂ε, ∂L/∂δ, ∂L/∂ρ once per step.
//
// At backward iter `it` we process forward step `it` (which transformed
// state_{it-1} → state_it = u_forward[it]).  The chain rule uses:
//
//   * Stiffness gradients (c11, c33, c13): need vx_new, vz_new used inside
//     the stress sub-step of step it.  Those equal u_forward[it].{vx,vz}
//     (the stress sub-step doesn't change velocities).
//   * Inv-rho gradient: needs sH_old, sV_old used inside the velocity
//     sub-step of step it.  Those equal u_forward[it-1].{sH,sV} (the state
//     at the START of step it).
//
// For iter `it = 0`, u_forward[-1] does not exist — the caller should pass
// a zero buffer; this gives the correct gradient (initial state is zero).
//
// Inputs:
//   fvx_now, fvz_now      : u_forward[it].{vx, vz}    (for stiffness grad)
//   fsH_prev, fsV_prev    : u_forward[it-1].{sH, sV}  (for inv_rho grad)
//   adjoint               : current adjoint state (λ at this time slot)
//   vp, ε, δ, ρ           : models                                 (B, nz, nx)
// Outputs (accumulate into):
//   grad_vp, grad_eps, grad_delta, grad_rho                         (B, nz, nx)
// ---------------------------------------------------------------------------

// Where calculate_grad_cell runs: the kernel's physical-box guard and its
// halo guard both passed (no run-time test after them).
template<int Order>
__device__ __forceinline__
CellBox vti2d_grad_box(const SolverContext& solver)
{
    return CellBox{solver.phys_x0(), solver.phys_x1(), solver.phys_z0(), solver.phys_z1()}
        .intersect(vti2d_halo_box<Order>(solver));
}

// One cell of calculate_grad_kernel: everything after the kernel's guards
// (see launch/cell_path.h).  Interior box: vti2d_grad_box().  The interior
// path spells fmaxf(sqrt_d, 1e-12f) as the select it is for this constant
// (equal for every sqrt_d, NaN included), which a SIMD loop can use and a
// libm call it cannot.
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void calculate_grad_cell(
    int ix, int iz, int b,
    const float* __restrict__ fvx_now,
    const float* __restrict__ fvz_now,
    const float* __restrict__ fsH_prev,
    const float* __restrict__ fsV_prev,
    const VTIWavefieldPointer& adj,
    const float* __restrict__ vp,
    const float* __restrict__ epsilon,
    const float* __restrict__ delta,
    const float* __restrict__ rho,
    float* __restrict__ grad_vp,
    float* __restrict__ grad_eps,
    float* __restrict__ grad_delta,
    float* __restrict__ grad_rho,
    const SGradParam& grad_ctx,
    const SolverContext& solver
)
{
    long long spatial_size = (long long)solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;

    const float* fvx_b = fvx_now  + b * spatial_size;
    const float* fvz_b = fvz_now  + b * spatial_size;
    const float* fsH_b = fsH_prev + b * spatial_size;
    const float* fsV_b = fsV_prev + b * spatial_size;
    auto a = adj.offset(b, spatial_size);

    const float* vp_b   = vp      + b * spatial_size;
    const float* eps_b  = epsilon + b * spatial_size;
    const float* dlt_b  = delta   + b * spatial_size;
    const float* rho_b  = rho     + b * spatial_size;
    float* gvp_b        = grad_vp     + b * spatial_size;
    float* geps_b       = grad_eps    + b * spatial_size;
    float* gdlt_b       = grad_delta  + b * spatial_size;
    float* grho_b       = grad_rho    + b * spatial_size;

    // Forward spatial derivatives at this point.  No memory term: the cells
    // imaged here are off the band, where the forward never adds one.
    // dvx_dx, dvz_dz : at the "stress" location, use vx,vz AT END of step
    //                   (= u_forward[it])
    // dsH_dx, dsV_dz : at the "velocity" location, use sH,sV AT START of step
    //                   (= u_forward[it-1])
    float dvx_dx = sgradient<2, Order, X, DIFF_BACKWARD, kSGradAddrRtOriginal<Order>>(fvx_b, ix, 0, iz, grad_ctx);
    float dvz_dz = sgradient<2, Order, Z, DIFF_BACKWARD, kSGradAddrRtOriginal<Order>>(fvz_b, ix, 0, iz, grad_ctx);
    float dsH_dx = sgradient<2, Order, X, DIFF_FORWARD, kSGradAddrRtOriginal<Order>> (fsH_b, ix, 0, iz, grad_ctx);
    float dsV_dz = sgradient<2, Order, Z, DIFF_FORWARD, kSGradAddrRtOriginal<Order>> (fsV_b, ix, 0, iz, grad_ctx);

    float lSH = a.sH[idx];
    float lSV = a.sV[idx];
    float lvx = a.vx[idx];
    float lvz = a.vz[idx];

    // Stiffness-coefficient gradients (chain rule input)
    float dt = solver.dt;
    float grad_c11    = dt *  lSH * dvx_dx;
    float grad_c33    = dt *  lSV * dvz_dz;
    float grad_c13    = dt * (lSH * dvz_dz + lSV * dvx_dx);
    float grad_irho   = dt * (lvx * dsH_dx + lvz * dsV_dz);

    // Material values
    float vp_v   = vp_b[idx];
    float eps_v  = eps_b[idx];
    float dlt_v  = dlt_b[idx];
    float rho_v  = rho_b[idx];

    float one_p_2eps = 1.f + 2.f * eps_v;
    float one_p_2dlt = 1.f + 2.f * dlt_v;
    float sqrt_d     = sqrtf(one_p_2dlt);
    float vp2        = vp_v * vp_v;

    // Chain rule:
    //   c11 = ρ vp² (1+2ε)        c33 = ρ vp²        c13 = ρ vp² √(1+2δ)
    //   inv_rho = 1/ρ
    //
    //   ∂c11/∂vp = 2 ρ vp (1+2ε)        ∂c11/∂ε = 2 ρ vp²        ∂c11/∂ρ = vp² (1+2ε)
    //   ∂c33/∂vp = 2 ρ vp              ∂c33/∂ρ = vp²
    //   ∂c13/∂vp = 2 ρ vp √(1+2δ)      ∂c13/∂δ = ρ vp² / √(1+2δ)  ∂c13/∂ρ = vp² √(1+2δ)
    //   ∂(1/ρ)/∂ρ = -1/ρ²
    float common_vp  = grad_c11 * one_p_2eps + grad_c33 + grad_c13 * sqrt_d;
    gvp_b[idx]  += 2.f * rho_v * vp_v * common_vp;
    geps_b[idx] += grad_c11 * 2.f * rho_v * vp2;
    if constexpr (interior_path<Path>)
        gdlt_b[idx] += grad_c13 * rho_v * vp2 / (sqrt_d > 1e-12f ? sqrt_d : 1e-12f);
    else
        gdlt_b[idx] += grad_c13 * rho_v * vp2 / fmaxf(sqrt_d, 1e-12f);
    grho_b[idx] += vp2 * common_vp - grad_irho / (rho_v * rho_v);
}

template<int Order>
__global__ void calculate_grad_kernel(
    const float* __restrict__ fvx_now,
    const float* __restrict__ fvz_now,
    const float* __restrict__ fsH_prev,
    const float* __restrict__ fsV_prev,
    VTIWavefieldPointer adj,
    const float* __restrict__ vp,
    const float* __restrict__ epsilon,
    const float* __restrict__ delta,
    const float* __restrict__ rho,
    float* __restrict__ grad_vp,
    float* __restrict__ grad_eps,
    float* __restrict__ grad_delta,
    float* __restrict__ grad_rho,
    SGradParam grad_ctx,
    SolverContext solver
)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;
    int b  = blockIdx.z;

    if (ix >= solver.nx || iz >= solver.nz) return;
    // Image the PHYSICAL box only.  ``EdgePadding.backward`` crops the pad
    // gradients on the way back to the model, so everything this kernel writes
    // in the PML shell and the stencil halo is discarded -- it was read,
    // multiplied and accumulated for nothing, once per time step.  The bounds
    // come from the context and are CUT-AWARE: on a DD cut face phys_x0()
    // collapses to the halo, so the cut-adjacent columns are still imaged.
    if (ix < solver.phys_x0() || ix >= solver.phys_x1() ||
        iz < solver.phys_z0() || iz >= solver.phys_z1()) return;

    constexpr bool is_runtime = (Order == -1);
    constexpr int  M_static   = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : M_static;

    if (ix < halo || ix >= solver.nx - halo ||
        iz < halo || iz >= solver.nz - halo)
        return;

    calculate_grad_cell<Order>(ix, iz, b, fvx_now, fvz_now, fsH_prev, fsV_prev, adj, vp,
                               epsilon, delta, rho, grad_vp, grad_eps, grad_delta, grad_rho,
                               grad_ctx, solver);
}

using calculate_grad_kernel_fn = void (*)(const float*, const float*, const float*,
    const float*, VTIWavefieldPointer, const float*, const float*, const float*,
    const float*, float*, float*, float*, float*, SGradParam, SolverContext);
SWEEP_BY_ORDER_DECL(calculate_grad_kernel_fn, calculate_grad_kernel_by_order);


#define LAUNCH_VTI_ADJOINT_STRESS_TO_VEL(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(acoustic_vti_1st_2d::adjoint_stress_to_vel_kernel_by_order, order, grid, block, __VA_ARGS__)

#define LAUNCH_VTI_ADJOINT_VEL_TO_STRESS(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(acoustic_vti_1st_2d::adjoint_vel_to_stress_kernel_by_order, order, grid, block, __VA_ARGS__)

#define LAUNCH_VTI_CALC_GRAD(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(acoustic_vti_1st_2d::calculate_grad_kernel_by_order, order, grid, block, __VA_ARGS__)


// ---------------------------------------------------------------------------
// Helper: build wavefield pointer from the Python-supplied tensor list.
// Order MUST match AcousticVTI1st.FIELD_SPECS:
//   [vx, vz, sH, sV, m_sHx, m_sVz, m_vxx, m_vzz].
// ---------------------------------------------------------------------------
inline VTIWavefieldPointer make_wf_pointer(const std::vector<Buf>& w)
{
    SWEEP_CHECK(w.size() == 8,
                "AcousticVTI1st 2D expects 8 wavefield tensors; got ", w.size());
    VTIWavefieldPointer p{};
    p.vx    = w[0].data_ptr<float>();
    p.vz    = w[1].data_ptr<float>();
    p.sH    = w[2].data_ptr<float>();
    p.sV    = w[3].data_ptr<float>();
    p.m_sHx = w[4].data_ptr<float>();
    p.m_sVz = w[5].data_ptr<float>();
    p.m_vxx = w[6].data_ptr<float>();
    p.m_vzz = w[7].data_ptr<float>();
    return p;
}


// ---------------------------------------------------------------------------
// Helper: map a Python field-index (0..7) to the corresponding wavefield ptr
// for source injection / receiver recording.  Returns nullptr for indices
// pointing at internal CPML memory variables (sources/receivers should not
// touch those).
// ---------------------------------------------------------------------------
inline float* vti_field_ptr(const VTIWavefieldPointer& wf, int field_index)
{
    switch (field_index) {
        case 0: return wf.vx;
        case 1: return wf.vz;
        case 2: return wf.sH;
        case 3: return wf.sV;
        default: return nullptr;  // m_sHx, m_sVz, m_vxx, m_vzz → not addressable
    }
}

}  // namespace acoustic_vti_1st_2d
