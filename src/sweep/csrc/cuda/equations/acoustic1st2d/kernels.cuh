#pragma once
#include "../../launch/by_order.cuh"
#include "../../launch/cell_path.h"
#include <cuda.h>
#include <cuda_runtime.h>

#include "../../operators/staggered.cuh"
#include "../../operators/gradient.cuh"
#include "../../common/context.h"
#include "../../common/elastic.h"   // ElasticCPMLPointer (the cpmls 8-tuple in 2-D)
#include "../../../core/check.h"


// ---------------------------------------------------------------------------
// Acoustic1st -- 2-D first-order variable-density acoustics, pressure-velocity
// form on a staggered grid (equations/acoustic1st.py, step_cpml).  The kernel
// set mirrors acoustic_vti_1st_2d with one pressure in place of the two VTI
// stresses and the staggering reversed: the velocities sit HALF A CELL BEFORE
// the pressure node, so
//
//     v  -= (dt/rho)      * Db(p)        Db = pd.x_backward / z_backward
//     p  -= (vp^2 rho dt) * Df(v)        Df = pd.x_forward  / z_forward
//
// with the cpmls memory variables psi (on Db(p), half-step profiles axh/azh)
// and phi (on Df(v), profiles ax/az), exactly as the eager step:
//
//     psi' = ah * psi + bh * Db(p);   v -= D * (Db(p) + psi')
//     phi' = a  * phi + b  * Df(v);   p -= K * (Df(vz) + phi_z' + Df(vx) + phi_x')
//
// D = dt/rho and K = vp^2 rho dt are the two derived models (derive_kernel).
// ---------------------------------------------------------------------------

namespace acoustic1st2d {

// Wavefield pointer view in Python field order (Acoustic1st.wavefields_cpml):
//     [p, vx, vz, phix, phiz, psix, psiz]
struct A1WavefieldPointer {
    float* __restrict__ p;
    float* __restrict__ vx;
    float* __restrict__ vz;
    float* __restrict__ phix;
    float* __restrict__ phiz;
    float* __restrict__ psix;
    float* __restrict__ psiz;

    __device__ A1WavefieldPointer offset(int b, int spatial_size) const
    {
        A1WavefieldPointer out = *this;
        const int shift = b * spatial_size;
        out.p    += shift;
        out.vx   += shift;
        out.vz   += shift;
        out.phix += shift;
        out.phiz += shift;
        out.psix += shift;
        out.psiz += shift;
        return out;
    }
};


// ---------------------------------------------------------------------------
// Derived models: D = dt/rho and K = vp^2*rho*dt, in the association and
// rounding of the eager expressions (`dt / rho` is torch's reciprocal(rho)*dt,
// `vp**2 * rho * dt` is ((vp*vp)*rho)*dt).  Pointwise over every cell.
// ---------------------------------------------------------------------------
__global__ void derive_kernel(const float* __restrict__ vp, const float* __restrict__ rho,
                              float* __restrict__ dtr, float* __restrict__ k,
                              float dt, long long n);


// ---------------------------------------------------------------------------
// Boxes
// ---------------------------------------------------------------------------

// The halo guard of the stencil kernels below: [halo, n - halo) per axis.
template<int Order>
__device__ __forceinline__
CellBox a1_halo_box(const SolverContext& solver)
{
    constexpr bool is_runtime = (Order == -1);
    constexpr int  M_static   = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : M_static;
    return {halo, solver.nx - halo, halo, solver.nz - halo};
}

// Where velocity_kernel_cell / pressure_kernel_cell may run off their own
// path: past the halo guard and outside the PML band (in_pml_2d false).
template<int Order>
__device__ __forceinline__
CellBox a1_pml_interior_box(const SolverContext& solver)
{
    constexpr bool is_runtime = (Order == -1);
    constexpr int  M_static   = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : M_static;
    return CellBox{solver.phys_x0(halo), solver.phys_x1(halo),
                   solver.phys_z0(halo), solver.phys_z1(halo)}
        .intersect(a1_halo_box<Order>(solver));
}

// Where velocity_kernel_cell may run off its own path: past the halo guard and
// where in_cpml_2d is false.  The half-step profiles axh / azh the velocity
// memories use are nonzero one cell INSIDE the physical box on the high faces
// (the last physical column / row: the velocity there sits half a cell before
// the node, so its profile point is in the band), so the velocity update runs
// its CPML branch on the band plus that cell -- in_cpml_x / in_cpml_z: the band
// plus one cell past it on a band face, nothing past the halo on a DD cut face.
// (On the low faces the extra cell has axh = azh = 0 and stays exact.)
template<int Order>
__device__ __forceinline__
CellBox a1_cpml_interior_box(const SolverContext& solver)
{
    constexpr bool is_runtime = (Order == -1);
    constexpr int  M_static   = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : M_static;
    return CellBox{solver.phys_x0(halo) + (solver.cut_x_lo() ? 0 : 1),
                   solver.phys_x1(halo) - (solver.cut_x_hi() ? 0 : 1),
                   solver.phys_z0(halo) + (solver.cut_z_lo() ? 0 : 1),
                   solver.phys_z1(halo) - (solver.cut_z_hi() ? 0 : 1)}
        .intersect(a1_halo_box<Order>(solver));
}

// The guard of the no-PML (reverse) kernels -- the abcn + M + 1 band on every
// side, as acoustic_vti_1st_2d -- and the box their cells run in.
template<int Order>
__device__ __forceinline__
CellBox a1_nopml_box(const SolverContext& solver)
{
    int M;
    if constexpr (Order == -1) { M = solver.M; } else { M = Order / 2; }
    int halo = solver.abcn + M + 1;
    return {halo, solver.nx - halo, halo, solver.nz - halo};
}

// Where calculate_grad_cell runs: the physical box inside the halo guard.
template<int Order>
__device__ __forceinline__
CellBox a1_grad_box(const SolverContext& solver)
{
    return CellBox{solver.phys_x0(), solver.phys_x1(), solver.phys_z0(), solver.phys_z1()}
        .intersect(a1_halo_box<Order>(solver));
}


// ---------------------------------------------------------------------------
// Velocity update: v -= D * (Db(p) + psi')
// ---------------------------------------------------------------------------
// The CPML profiles come in as separate __restrict__ pointers (see
// acoustic_vti_1st_2d/kernels.cuh: a struct member's __restrict__ is honoured
// only where it is loaded straight from the kernel parameter).
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void velocity_kernel_cell(
    int ix, int iz, int b,
    const A1WavefieldPointer& wf,
    const float* __restrict__ dtr,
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
    const float D = dtr[b * spatial_size + idx];

    float dp_dx = sgradient<2, Order, X, DIFF_BACKWARD>(f.p, ix, 0, iz, grad_ctx);
    float dp_dz = sgradient<2, Order, Z, DIFF_BACKWARD>(f.p, ix, 0, iz, grad_ctx);

    // in_cpml, not in_pml: see a1_cpml_interior_box.
    bool in_pml = false;
    if constexpr (!interior_path<Path>)
        in_pml = solver.in_cpml_2d(ix, iz, halo);

    if (!in_pml) {
        f.vz[idx] -= D * dp_dz;
        f.vx[idx] -= D * dp_dx;
        return;
    }

    const float azh = cpml_azh[iz];
    const float bzh = cpml_bzh[iz];
    const float axh = cpml_axh[ix];
    const float bxh = cpml_bxh[ix];

    f.psiz[idx] = azh * f.psiz[idx] + bzh * dp_dz;
    dp_dz      += f.psiz[idx];
    f.psix[idx] = axh * f.psix[idx] + bxh * dp_dx;
    dp_dx      += f.psix[idx];

    f.vz[idx] -= D * dp_dz;
    f.vx[idx] -= D * dp_dx;
}

template<int Order>
__global__ void velocity_kernel(
    A1WavefieldPointer wf,
    const float* __restrict__ dtr,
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
    if (ix < halo || ix >= solver.nx - halo || iz < halo || iz >= solver.nz - halo)
        return;

    velocity_kernel_cell<Order>(ix, iz, b, wf, dtr, grad_ctx,
                                cpml.axh, cpml.bxh, cpml.azh, cpml.bzh, solver);
}

using velocity_kernel_fn = void (*)(A1WavefieldPointer, const float*, SGradParam,
    ElasticCPMLPointer, SolverContext);
SWEEP_BY_ORDER_DECL(velocity_kernel_fn, velocity_kernel_by_order);


// ---------------------------------------------------------------------------
// Pressure update: p -= K * (Df(vz) + phiz' + Df(vx) + phix')
// ---------------------------------------------------------------------------
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void pressure_kernel_cell(
    int ix, int iz, int b,
    const A1WavefieldPointer& wf,
    const float* __restrict__ k,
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
    const float K = k[b * spatial_size + idx];

    float dvx_dx = sgradient<2, Order, X, DIFF_FORWARD>(f.vx, ix, 0, iz, grad_ctx);
    float dvz_dz = sgradient<2, Order, Z, DIFF_FORWARD>(f.vz, ix, 0, iz, grad_ctx);

    bool in_pml = false;
    if constexpr (!interior_path<Path>)
        in_pml = solver.in_pml_2d(ix, iz, halo);

    if (!in_pml) {
        f.p[idx] -= K * (dvz_dz + dvx_dx);
        return;
    }

    const float az = cpml_az[iz];
    const float bz = cpml_bz[iz];
    const float ax = cpml_ax[ix];
    const float bx = cpml_bx[ix];

    f.phiz[idx] = az * f.phiz[idx] + bz * dvz_dz;
    dvz_dz     += f.phiz[idx];
    f.phix[idx] = ax * f.phix[idx] + bx * dvx_dx;
    dvx_dx     += f.phix[idx];

    f.p[idx] -= K * (dvz_dz + dvx_dx);
}

template<int Order>
__global__ void pressure_kernel(
    A1WavefieldPointer wf,
    const float* __restrict__ k,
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
    if (ix < halo || ix >= solver.nx - halo || iz < halo || iz >= solver.nz - halo)
        return;

    pressure_kernel_cell<Order>(ix, iz, b, wf, k, grad_ctx,
                                cpml.ax, cpml.bx, cpml.az, cpml.bz, solver);
}

using pressure_kernel_fn = void (*)(A1WavefieldPointer, const float*, SGradParam,
    ElasticCPMLPointer, SolverContext);
SWEEP_BY_ORDER_DECL(pressure_kernel_fn, pressure_kernel_by_order);

#define LAUNCH_A1_VELOCITY(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(acoustic1st2d::velocity_kernel_by_order, order, grid, block, __VA_ARGS__)
#define LAUNCH_A1_PRESSURE(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(acoustic1st2d::pressure_kernel_by_order, order, grid, block, __VA_ARGS__)


// ===========================================================================
//   NO-PML kernels -- backward_bs time-reverses the saved forward state inside
//   the interior (the band is restored from the boundary saver after each
//   half-step), so the CPML memory is never read and each update is undone:
//     v^{n-1} = v^n + D * Db(p^{n-1}),   p^{n-1} = p~^n + K * Df(v^n)
// Each also images the step on its cells, with the stencil it has just taken
// (the gradient formulas are under ADJOINT below):
//     pressure:  acc_k -= lp * Df(v^n)            (= dL/dK / dt summed)
//     velocity:  acc_d -= lv . Db(p^{n-1})        (= dL/dD / dt summed)
// and the pressure one writes kernel A's pre-multiply P = K * lp on its cells
// (px = pz there: they lie off the band), which
// adjoint_premultiply_pressure_frame_kernel does for the rest of the grid.
// lp and lv being the adjoint fields this step images with -- unchanged
// between the two kernels' places in backward_bs (A writes lv before the
// velocity one; B writes lp after the pressure one).  The rest of the
// physical box (the rim the band restore owns) is a1_grad_rim_kernel's.
// ===========================================================================
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void velocity_kernel_nopml_cell(
    int ix, int iz, int b,
    const A1WavefieldPointer& wf,
    const float* __restrict__ dtr,
    const A1WavefieldPointer& adj,
    float* __restrict__ acc_d,
    const SGradParam& grad_ctx,
    const SolverContext& solver
)
{
    long long spatial_size = (long long)solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;
    auto f = wf.offset(b, spatial_size);
    auto a = adj.offset(b, spatial_size);
    const float D = dtr[b * spatial_size + idx];

    float dp_dx = sgradient<2, Order, X, DIFF_BACKWARD>(f.p, ix, 0, iz, grad_ctx);
    float dp_dz = sgradient<2, Order, Z, DIFF_BACKWARD>(f.p, ix, 0, iz, grad_ctx);

    f.vz[idx] += D * dp_dz;
    f.vx[idx] += D * dp_dx;
    acc_d[b * spatial_size + idx] -= a.vx[idx] * dp_dx + a.vz[idx] * dp_dz;
}

template<int Order>
__global__ void velocity_kernel_nopml(
    A1WavefieldPointer wf,
    const float* __restrict__ dtr,
    A1WavefieldPointer adj,
    float* __restrict__ acc_d,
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
    if (ix < halo || ix >= solver.nx - halo || iz < halo || iz >= solver.nz - halo)
        return;

    velocity_kernel_nopml_cell<Order>(ix, iz, b, wf, dtr, adj, acc_d, grad_ctx, solver);
}

using velocity_kernel_nopml_fn = void (*)(A1WavefieldPointer, const float*,
    A1WavefieldPointer, float*, SGradParam, SolverContext);
SWEEP_BY_ORDER_DECL(velocity_kernel_nopml_fn, velocity_kernel_nopml_by_order);

template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void pressure_kernel_nopml_cell(
    int ix, int iz, int b,
    const A1WavefieldPointer& wf,
    const float* __restrict__ k,
    const A1WavefieldPointer& adj,
    float* __restrict__ acc_k,
    float* __restrict__ px,
    float* __restrict__ pz,
    const SGradParam& grad_ctx,
    const SolverContext& solver
)
{
    long long spatial_size = (long long)solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;
    auto f = wf.offset(b, spatial_size);
    auto a = adj.offset(b, spatial_size);
    const float K = k[b * spatial_size + idx];
    const float lp = a.p[idx];
    const float P = K * lp;          // adjoint_premultiply_pressure_cell off the band
    px[b * spatial_size + idx] = P;
    pz[b * spatial_size + idx] = P;

    float dvx_dx = sgradient<2, Order, X, DIFF_FORWARD>(f.vx, ix, 0, iz, grad_ctx);
    float dvz_dz = sgradient<2, Order, Z, DIFF_FORWARD>(f.vz, ix, 0, iz, grad_ctx);
    const float div = dvz_dz + dvx_dx;

    f.p[idx] += K * div;
    acc_k[b * spatial_size + idx] -= lp * div;
}

template<int Order>
__global__ void pressure_kernel_nopml(
    A1WavefieldPointer wf,
    const float* __restrict__ k,
    A1WavefieldPointer adj,
    float* __restrict__ acc_k,
    float* __restrict__ px,
    float* __restrict__ pz,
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
    if (ix < halo || ix >= solver.nx - halo || iz < halo || iz >= solver.nz - halo)
        return;

    pressure_kernel_nopml_cell<Order>(ix, iz, b, wf, k, adj, acc_k, px, pz, grad_ctx, solver);
}

using pressure_kernel_nopml_fn = void (*)(A1WavefieldPointer, const float*,
    A1WavefieldPointer, float*, float*, float*, SGradParam, SolverContext);
SWEEP_BY_ORDER_DECL(pressure_kernel_nopml_fn, pressure_kernel_nopml_by_order);

#define LAUNCH_A1_VELOCITY_NOPML(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(acoustic1st2d::velocity_kernel_nopml_by_order, order, grid, block, __VA_ARGS__)
#define LAUNCH_A1_PRESSURE_NOPML(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(acoustic1st2d::pressure_kernel_nopml_by_order, order, grid, block, __VA_ARGS__)


// ===========================================================================
//                     ADJOINT (BACKWARD) KERNELS
// ---------------------------------------------------------------------------
// The discrete adjoint of step_cpml, CPML included.  Df^T = -Db (and Db^T =
// -Df) for these stencils, so with the adjoint fields lp, lvx, lvz (the
// residual injected with +) one reverse step is
//
//   A (adjoint of the pressure update p -= K Df(v)):   lv += Db(P),   P = K*lp
//   B (adjoint of the velocity update v -= D Db(p)):   lp += Df(Q),   Q = D*lv
//
// In the band each update differentiates through a memory variable
// (m' = a m + b d, field -= C (d + m')); its transpose is carried in the
// adjoint wavefield's own memory slots by the pre-multiplies, with the
// carried memory taken with the opposite sign of the true adjoint so that P
// and Q stay K*lp and D*lv off the band:
//
//     t = lm + P;   P_out = P + b * t;   lm' = a * t
//
// (acoustic_vti_1st_2d's adjoint_premultiply_*; the pressure memories phix /
// phiz go with the profiles ax / az, the velocity memories psix / psiz with
// axh / azh).  The pre-multiplies run where the forward updates its memory --
// inside the band, off the stencil halo -- so the interior is the plain
// adjoint.
//
// Gradients per step (physical box only; no memory term there):
//   dL/dK += -lp * (Df(vz) + Df(vx))          (v = v^n, after the step)
//   dL/dD += -(lvx * Db_x(p) + lvz * Db_z(p)) (p = p^{n-1}, before it)
// with K = vp^2 rho dt and D = dt/rho:
//   grad_vp  += 2 vp rho gk,   grad_rho += vp^2 gk - gi / rho^2,
//   gk = -dt lp div(v) = dL/d(vp^2 rho),  gi = -dt (lv . Db p) = dL/d(1/rho).
// ===========================================================================

// Pre-multiply for kernel A (the pressure update's adjoint): P = K*lp, through
// the phi memory transpose in the band.  Pointwise, no guard past the grid's.
template<int Dummy, CellPath Path = CellPath::Any>
__device__ __forceinline__
void adjoint_premultiply_pressure_cell(
    int ix, int iz, int b,
    A1WavefieldPointer adj,
    const float* __restrict__ k,
    float* __restrict__ px,
    float* __restrict__ pz,
    ElasticCPMLPointer cpml,
    SolverContext solver
)
{
    long long spatial_size = (long long)solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;
    long long u_idx = (long long)b * spatial_size + idx;

    auto a = adj.offset(b, spatial_size);
    const float P = k[u_idx] * a.p[idx];
    float p_x = P;
    float p_z = P;

    if constexpr (!interior_path<Path>) {
        const int halo = solver.M;
        if (ix >= halo && ix < solver.nx - halo && iz >= halo && iz < solver.nz - halo &&
            solver.in_pml_2d(ix, iz, halo)) {
            const float tx = a.phix[idx] + p_x;
            const float tz = a.phiz[idx] + p_z;
            p_x += cpml.bx[ix] * tx;
            p_z += cpml.bz[iz] * tz;
            a.phix[idx] = cpml.ax[ix] * tx;
            a.phiz[idx] = cpml.az[iz] * tz;
        }
    }
    px[u_idx] = p_x;
    pz[u_idx] = p_z;
}

template<int Dummy>
__global__ void adjoint_premultiply_pressure_kernel(
    A1WavefieldPointer adj,
    const float* __restrict__ k,
    float* __restrict__ px,
    float* __restrict__ pz,
    ElasticCPMLPointer cpml,
    SolverContext solver
)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;
    int b  = blockIdx.z;
    if (ix >= solver.nx || iz >= solver.nz) return;
    adjoint_premultiply_pressure_cell<Dummy>(ix, iz, b, adj, k, px, pz, cpml, solver);
}

// Pre-multiply for kernel B (the velocity update's adjoint): Q = D*lv, through
// the psi memory transpose (half-step profiles) in the band.
template<int Dummy, CellPath Path = CellPath::Any>
__device__ __forceinline__
void adjoint_premultiply_vel_cell(
    int ix, int iz, int b,
    A1WavefieldPointer adj,
    const float* __restrict__ dtr,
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
    const float D = dtr[u_idx];
    float q_x = D * a.vx[idx];
    float q_z = D * a.vz[idx];

    // the forward's in_cpml gate (a1_cpml_interior_box)
    if constexpr (!interior_path<Path>) {
        const int halo = solver.M;
        if (ix >= halo && ix < solver.nx - halo && iz >= halo && iz < solver.nz - halo &&
            solver.in_cpml_2d(ix, iz, halo)) {
            const float tx = a.psix[idx] + q_x;
            const float tz = a.psiz[idx] + q_z;
            q_x += cpml.bxh[ix] * tx;
            q_z += cpml.bzh[iz] * tz;
            a.psix[idx] = cpml.axh[ix] * tx;
            a.psiz[idx] = cpml.azh[iz] * tz;
        }
    }
    qx[u_idx] = q_x;
    qz[u_idx] = q_z;
}

template<int Dummy>
__global__ void adjoint_premultiply_vel_kernel(
    A1WavefieldPointer adj,
    const float* __restrict__ dtr,
    float* __restrict__ qx,
    float* __restrict__ qz,
    ElasticCPMLPointer cpml,
    SolverContext solver
)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;
    int b  = blockIdx.z;
    if (ix >= solver.nx || iz >= solver.nz) return;
    adjoint_premultiply_vel_cell<Dummy>(ix, iz, b, adj, dtr, qx, qz, cpml, solver);
}

// Kernel A: lvx += Db_x(px), lvz += Db_z(pz).  No run-time test past the halo
// guard (the band's transpose is in the pre-multiply).
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void adjoint_pressure_to_vel_cell(
    int ix, int iz, int b,
    const A1WavefieldPointer& adj,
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

    float dpx_dx = sgradient<2, Order, X, DIFF_BACKWARD>(px_b, ix, 0, iz, grad_ctx);
    float dpz_dz = sgradient<2, Order, Z, DIFF_BACKWARD>(pz_b, ix, 0, iz, grad_ctx);

    a.vx[idx] += dpx_dx;
    a.vz[idx] += dpz_dz;
}

template<int Order>
__global__ void adjoint_pressure_to_vel_kernel(
    A1WavefieldPointer adj,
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
    if (ix < halo || ix >= solver.nx - halo || iz < halo || iz >= solver.nz - halo)
        return;

    adjoint_pressure_to_vel_cell<Order>(ix, iz, b, adj, px, pz, grad_ctx, solver);
}

using adjoint_pressure_to_vel_kernel_fn = void (*)(A1WavefieldPointer, const float*,
    const float*, SGradParam, SolverContext);
SWEEP_BY_ORDER_DECL(adjoint_pressure_to_vel_kernel_fn, adjoint_pressure_to_vel_kernel_by_order);

// Kernel A with kernel B's pre-multiply folded in (backward_bs): on every
// cell, lv += Db(P) past the halo guard as adjoint_pressure_to_vel_cell, then
// Q = D * lv through the psi transpose as adjoint_premultiply_vel_cell, into
// qx / qz (not the P scratch this kernel reads).  The same operations in the
// same order as the two kernels, so the same bits.
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void adjoint_pressure_to_vel_q_cell(
    int ix, int iz, int b,
    const A1WavefieldPointer& adj,
    const float* __restrict__ px,
    const float* __restrict__ pz,
    const float* __restrict__ dtr,
    float* __restrict__ qx,
    float* __restrict__ qz,
    const float* __restrict__ cpml_axh,
    const float* __restrict__ cpml_bxh,
    const float* __restrict__ cpml_azh,
    const float* __restrict__ cpml_bzh,
    const SGradParam& grad_ctx,
    const SolverContext& solver
)
{
    long long spatial_size = (long long)solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;
    long long u_idx = (long long)b * spatial_size + idx;
    auto a = adj.offset(b, spatial_size);

    constexpr bool is_runtime = (Order == -1);
    constexpr int  M_static   = is_runtime ? 0 : (Order / 2);
    const int halo = is_runtime ? solver.M : M_static;
    bool inside = true;
    if constexpr (!interior_path<Path>)
        inside = !(ix < halo || ix >= solver.nx - halo || iz < halo || iz >= solver.nz - halo);
    if (inside) {
        const float* px_b = px + b * spatial_size;
        const float* pz_b = pz + b * spatial_size;
        float dpx_dx = sgradient<2, Order, X, DIFF_BACKWARD>(px_b, ix, 0, iz, grad_ctx);
        float dpz_dz = sgradient<2, Order, Z, DIFF_BACKWARD>(pz_b, ix, 0, iz, grad_ctx);
        a.vx[idx] += dpx_dx;
        a.vz[idx] += dpz_dz;
    }

    const float D = dtr[u_idx];
    float q_x = D * a.vx[idx];
    float q_z = D * a.vz[idx];
    if constexpr (!interior_path<Path>) {
        if (inside && solver.in_cpml_2d(ix, iz, solver.M)) {
            const float tx = a.psix[idx] + q_x;
            const float tz = a.psiz[idx] + q_z;
            q_x += cpml_bxh[ix] * tx;
            q_z += cpml_bzh[iz] * tz;
            a.psix[idx] = cpml_axh[ix] * tx;
            a.psiz[idx] = cpml_azh[iz] * tz;
        }
    }
    qx[u_idx] = q_x;
    qz[u_idx] = q_z;
}

template<int Order>
__global__ void adjoint_pressure_to_vel_q_kernel(
    A1WavefieldPointer adj,
    const float* __restrict__ px,
    const float* __restrict__ pz,
    const float* __restrict__ dtr,
    float* __restrict__ qx,
    float* __restrict__ qz,
    ElasticCPMLPointer cpml,
    SGradParam grad_ctx,
    SolverContext solver
)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;
    int b  = blockIdx.z;
    if (ix >= solver.nx || iz >= solver.nz) return;
    adjoint_pressure_to_vel_q_cell<Order>(ix, iz, b, adj, px, pz, dtr, qx, qz, cpml.axh, cpml.bxh,
                                          cpml.azh, cpml.bzh, grad_ctx, solver);
}

using adjoint_pressure_to_vel_q_kernel_fn = void (*)(A1WavefieldPointer, const float*,
    const float*, const float*, float*, float*, ElasticCPMLPointer, SGradParam, SolverContext);
SWEEP_BY_ORDER_DECL(adjoint_pressure_to_vel_q_kernel_fn, adjoint_pressure_to_vel_q_kernel_by_order);

// Kernel B: lp += Df_x(qx) + Df_z(qz).
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void adjoint_vel_to_pressure_cell(
    int ix, int iz, int b,
    const A1WavefieldPointer& adj,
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

    float dqx_dx = sgradient<2, Order, X, DIFF_FORWARD>(qx_b, ix, 0, iz, grad_ctx);
    float dqz_dz = sgradient<2, Order, Z, DIFF_FORWARD>(qz_b, ix, 0, iz, grad_ctx);

    a.p[idx] += dqz_dz + dqx_dx;
}

template<int Order>
__global__ void adjoint_vel_to_pressure_kernel(
    A1WavefieldPointer adj,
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
    if (ix < halo || ix >= solver.nx - halo || iz < halo || iz >= solver.nz - halo)
        return;

    adjoint_vel_to_pressure_cell<Order>(ix, iz, b, adj, qx, qz, grad_ctx, solver);
}

using adjoint_vel_to_pressure_kernel_fn = void (*)(A1WavefieldPointer, const float*,
    const float*, SGradParam, SolverContext);
SWEEP_BY_ORDER_DECL(adjoint_vel_to_pressure_kernel_fn, adjoint_vel_to_pressure_kernel_by_order);


// ---------------------------------------------------------------------------
// The rho term on the in_cpml cells of the physical box (the last physical
// column / row on a high band face, the first on a low one).  The velocity
// update there read Db(p) + psi, with psi nonzero on the high faces (the
// half-step profiles start inside the box, see a1_cpml_interior_box), so its
// dL/d(1/rho) is -dt lv (Db p + psi) = rho lv (v(it) - v(it-1)):
//   grad_rho += -lv (v(it) - v(it-1)) / rho
// per component, x on in_cpml_x cells and z on in_cpml_z cells, which
// calculate_grad_cell leaves out.  Every other cell returns at once.
// ---------------------------------------------------------------------------
// The cells of ``outer`` outside ``inner`` (a box within it, possibly
// empty), numbered row by row: the rows above inner, then per inner row its
// left and right parts, then the rows below.  The ring and rim kernels run on
// such a frame, one thread per cell (a1_frame_launch), instead of a thread
// per grid cell that mostly returns at once.
struct A1Frame {
    CellBox outer, inner;

    __host__ __device__ inline long long count() const
    {
        const long long w = outer.x1 - outer.x0, h = outer.z1 - outer.z0;
        return w * h - (long long)(inner.x1 - inner.x0) * (inner.z1 - inner.z0);
    }

    __host__ __device__ inline void cell(long long t, int& ix, int& iz) const
    {
        const long long w = outer.x1 - outer.x0;
        const long long top = (long long)(inner.z0 - outer.z0) * w;
        if (t < top) { iz = outer.z0 + (int)(t / w); ix = outer.x0 + (int)(t % w); return; }
        t -= top;
        const int left = inner.x0 - outer.x0;
        const long long side = left + (outer.x1 - inner.x1);
        const long long mid = (long long)(inner.z1 - inner.z0) * side;
        if (t < mid) {
            iz = inner.z0 + (int)(t / side);
            const int c = (int)(t % side);
            ix = c < left ? outer.x0 + c : inner.x1 + (c - left);
            return;
        }
        t -= mid;
        iz = inner.z1 + (int)(t / w);
        ix = outer.x0 + (int)(t % w);
    }
};

// ``inner`` clipped to ``outer``; an empty one becomes an empty box at the
// corner so the frame is all of ``outer``.
inline A1Frame a1_make_frame(CellBox outer, CellBox inner)
{
    if (outer.x1 < outer.x0) outer.x1 = outer.x0;
    if (outer.z1 < outer.z0) outer.z1 = outer.z0;
    inner = inner.intersect(outer);
    if (inner.x1 <= inner.x0 || inner.z1 <= inner.z0)
        inner = CellBox{outer.x0, outer.x0, outer.z0, outer.z0};
    return A1Frame{outer, inner};
}

// The physical box inside the halo guard (a1_grad_box, on the host).
inline CellBox a1_grad_box_host(const SolverContext& s)
{
    return CellBox{s.phys_x0(), s.phys_x1(), s.phys_z0(), s.phys_z1()}
        .intersect({s.M, s.nx - s.M, s.M, s.nz - s.M});
}

// a1_nopml_box on the host.
inline CellBox a1_nopml_box_host(const SolverContext& s)
{
    const int h = s.abcn + s.M + 1;
    return CellBox{h, s.nx - h, h, s.nz - h};
}

// The decode of a frame kernel: thread -> (ix, iz) on the frame, b from y.
#define A1_FRAME_CELL(frame, ix, iz, b)                                            \
    const long long a1_t_ = blockIdx.x * (long long)blockDim.x + threadIdx.x;      \
    const int b = blockIdx.y;                                                      \
    if (a1_t_ >= (frame).count()) return;                                          \
    int ix, iz;                                                                    \
    (frame).cell(a1_t_, ix, iz)

// Kernel A's pre-multiply on the cells the pressure NOPML kernel leaves (the
// grid outside a1_nopml_box: the band, the rim and the edge).
static __global__ void adjoint_premultiply_pressure_frame_kernel(
    A1Frame frame,
    A1WavefieldPointer adj,
    const float* __restrict__ k,
    float* __restrict__ px,
    float* __restrict__ pz,
    ElasticCPMLPointer cpml,
    SolverContext solver
)
{
    A1_FRAME_CELL(frame, ix, iz, b);
    adjoint_premultiply_pressure_cell<0>(ix, iz, b, adj, k, px, pz, cpml, solver);
}

static __global__ void calculate_grad_ring_kernel(
    A1Frame frame,
    const float* __restrict__ fvx_now,
    const float* __restrict__ fvz_now,
    const float* __restrict__ fvx_prev,
    const float* __restrict__ fvz_prev,
    A1WavefieldPointer adj,
    const float* __restrict__ rho,
    float* __restrict__ grad_rho,
    SolverContext solver
)
{
    A1_FRAME_CELL(frame, ix, iz, b);
    if (ix < solver.phys_x0() || ix >= solver.phys_x1() ||
        iz < solver.phys_z0() || iz >= solver.phys_z1()) return;
    const int halo = solver.M;
    if (ix < halo || ix >= solver.nx - halo || iz < halo || iz >= solver.nz - halo) return;
    const bool cx = solver.in_cpml_x(ix, halo);
    const bool cz = solver.in_cpml_z(iz, halo);
    if (!cx && !cz) return;

    long long spatial_size = (long long)solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;
    const long long u = (long long)b * spatial_size + idx;
    auto a = adj.offset(b, spatial_size);
    float acc = 0.f;
    if (cx) acc += a.vx[idx] * (fvx_now[u] - fvx_prev[u]);
    if (cz) acc += a.vz[idx] * (fvz_now[u] - fvz_prev[u]);
    grad_rho[u] -= acc / rho[u];
}

// Copies vx, vz on the cells calculate_grad_ring_kernel reads (boundary
// saving keeps v(it) there for it once the reverse step has made v(it-1)).
static __global__ void ring_copy_kernel(
    A1Frame frame,
    const float* __restrict__ vx, const float* __restrict__ vz,
    float* __restrict__ out_x, float* __restrict__ out_z, SolverContext solver)
{
    A1_FRAME_CELL(frame, ix, iz, b);
    if (ix < solver.phys_x0() || ix >= solver.phys_x1() ||
        iz < solver.phys_z0() || iz >= solver.phys_z1()) return;
    const int halo = solver.M;
    if (ix < halo || ix >= solver.nx - halo || iz < halo || iz >= solver.nz - halo) return;
    if (!solver.in_cpml_x(ix, halo) && !solver.in_cpml_z(iz, halo)) return;
    const long long u = (long long)b * solver.nx * solver.nz + (long long)iz * solver.nx + ix;
    out_x[u] = vx[u];
    out_z[u] = vz[u];
}

// ---------------------------------------------------------------------------
// Gradient kernel -- accumulates dL/dvp and dL/drho once per step.
//   fvx_now, fvz_now : the forward velocities after step it (u_forward[it])
//   fp_prev          : the forward pressure before step it (u_forward[it-1],
//                      zero at it = 0)
//   adj              : lp at this step, lv after this step's kernel A
// ---------------------------------------------------------------------------
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void calculate_grad_cell(
    int ix, int iz, int b,
    const float* __restrict__ fvx_now,
    const float* __restrict__ fvz_now,
    const float* __restrict__ fp_prev,
    const A1WavefieldPointer& adj,
    const float* __restrict__ vp,
    const float* __restrict__ rho,
    float* __restrict__ grad_vp,
    float* __restrict__ grad_rho,
    const SGradParam& grad_ctx,
    const SolverContext& solver
)
{
    long long spatial_size = (long long)solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;
    const long long off = (long long)b * spatial_size;

    auto a = adj.offset(b, spatial_size);

    float dvx_dx = sgradient<2, Order, X, DIFF_FORWARD> (fvx_now + off, ix, 0, iz, grad_ctx);
    float dvz_dz = sgradient<2, Order, Z, DIFF_FORWARD> (fvz_now + off, ix, 0, iz, grad_ctx);
    float dp_dx  = sgradient<2, Order, X, DIFF_BACKWARD>(fp_prev + off, ix, 0, iz, grad_ctx);
    float dp_dz  = sgradient<2, Order, Z, DIFF_BACKWARD>(fp_prev + off, ix, 0, iz, grad_ctx);

    // The rho term's x (z) part on an in_cpml column (row) is calculate_grad_ring's:
    // there the velocity update read Db(p) + psi, and psi is not kept.
    float gix = a.vx[idx] * dp_dx;
    float giz = a.vz[idx] * dp_dz;
    if constexpr (!interior_path<Path>) {
        constexpr bool is_runtime = (Order == -1);
        constexpr int  M_static   = is_runtime ? 0 : (Order / 2);
        const int halo = is_runtime ? solver.M : M_static;
        if (solver.in_cpml_x(ix, halo)) gix = 0.f;
        if (solver.in_cpml_z(iz, halo)) giz = 0.f;
    }

    const float dt = solver.dt;
    const float gk = -dt * a.p[idx] * (dvz_dz + dvx_dx);               // dL/d(vp^2 rho)
    const float gi = -dt * (gix + giz);                                // dL/d(1/rho)

    const float vp_v  = vp[off + idx];
    const float rho_v = rho[off + idx];
    grad_vp[off + idx]  += 2.f * rho_v * vp_v * gk;
    grad_rho[off + idx] += vp_v * vp_v * gk - gi / (rho_v * rho_v);
}

template<int Order>
__global__ void calculate_grad_kernel(
    const float* __restrict__ fvx_now,
    const float* __restrict__ fvz_now,
    const float* __restrict__ fp_prev,
    A1WavefieldPointer adj,
    const float* __restrict__ vp,
    const float* __restrict__ rho,
    float* __restrict__ grad_vp,
    float* __restrict__ grad_rho,
    SGradParam grad_ctx,
    SolverContext solver
)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;
    int b  = blockIdx.z;
    if (ix >= solver.nx || iz >= solver.nz) return;
    // Image the PHYSICAL box only: EdgePadding.backward crops the pad.
    if (ix < solver.phys_x0() || ix >= solver.phys_x1() ||
        iz < solver.phys_z0() || iz >= solver.phys_z1()) return;

    constexpr bool is_runtime = (Order == -1);
    constexpr int  M_static   = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : M_static;
    if (ix < halo || ix >= solver.nx - halo || iz < halo || iz >= solver.nz - halo)
        return;

    calculate_grad_cell<Order>(ix, iz, b, fvx_now, fvz_now, fp_prev, adj, vp, rho,
                               grad_vp, grad_rho, grad_ctx, solver);
}

using calculate_grad_kernel_fn = void (*)(const float*, const float*, const float*,
    A1WavefieldPointer, const float*, const float*, float*, float*, SGradParam, SolverContext);
SWEEP_BY_ORDER_DECL(calculate_grad_kernel_fn, calculate_grad_kernel_by_order);

// ---------------------------------------------------------------------------
// backward_bs images in K / D accumulators (one grid each, summed over the
// steps without the dt factor) and turns them into the model gradients once:
//   gk = dt acc_k = dL/d(vp^2 rho),   gi = dt acc_d = dL/d(1/rho),
//   grad_vp += 2 vp rho gk,   grad_rho += vp^2 gk - gi / rho^2.
// The NOPML kernels fill the interior (a1_nopml_box); a1_grad_rim_kernel the
// frame of the physical box around it, with calculate_grad_cell's stencils
// and its in_cpml rule (the ring term stays calculate_grad_ring_kernel's).
// ---------------------------------------------------------------------------
template<int Order>
__global__ void a1_grad_rim_kernel(
    A1Frame frame,
    const float* __restrict__ fvx_now,
    const float* __restrict__ fvz_now,
    const float* __restrict__ fp_prev,
    A1WavefieldPointer adj,
    float* __restrict__ acc_k,
    float* __restrict__ acc_d,
    SGradParam grad_ctx,
    SolverContext solver
)
{
    A1_FRAME_CELL(frame, ix, iz, b);
    constexpr bool is_runtime = (Order == -1);
    constexpr int  M_static   = is_runtime ? 0 : (Order / 2);
    const int halo = is_runtime ? solver.M : M_static;
    if (ix < halo || ix >= solver.nx - halo || iz < halo || iz >= solver.nz - halo) return;

    long long spatial_size = (long long)solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;
    const long long off = (long long)b * spatial_size;
    auto a = adj.offset(b, spatial_size);

    float dvx_dx = sgradient<2, Order, X, DIFF_FORWARD> (fvx_now + off, ix, 0, iz, grad_ctx);
    float dvz_dz = sgradient<2, Order, Z, DIFF_FORWARD> (fvz_now + off, ix, 0, iz, grad_ctx);
    float dp_dx  = sgradient<2, Order, X, DIFF_BACKWARD>(fp_prev + off, ix, 0, iz, grad_ctx);
    float dp_dz  = sgradient<2, Order, Z, DIFF_BACKWARD>(fp_prev + off, ix, 0, iz, grad_ctx);

    float gix = a.vx[idx] * dp_dx;
    float giz = a.vz[idx] * dp_dz;
    if (solver.in_cpml_x(ix, halo)) gix = 0.f;
    if (solver.in_cpml_z(iz, halo)) giz = 0.f;

    acc_k[off + idx] -= a.p[idx] * (dvz_dz + dvx_dx);
    acc_d[off + idx] -= gix + giz;
}

using a1_grad_rim_kernel_fn = void (*)(A1Frame, const float*, const float*, const float*,
    A1WavefieldPointer, float*, float*, SGradParam, SolverContext);
SWEEP_BY_ORDER_DECL(a1_grad_rim_kernel_fn, a1_grad_rim_kernel_by_order);

// acc_k / acc_d -> grad_vp / grad_rho on the physical box (the frame of the
// whole box with an empty inner part).
static __global__ void a1_grad_from_acc_kernel(
    A1Frame frame,
    const float* __restrict__ acc_k,
    const float* __restrict__ acc_d,
    const float* __restrict__ vp,
    const float* __restrict__ rho,
    float* __restrict__ grad_vp,
    float* __restrict__ grad_rho,
    SolverContext solver
)
{
    A1_FRAME_CELL(frame, ix, iz, b);
    const long long u = (long long)b * solver.nx * solver.nz + (long long)iz * solver.nx + ix;
    const float gk = solver.dt * acc_k[u];
    const float gi = solver.dt * acc_d[u];
    const float vp_v = vp[u], rho_v = rho[u];
    grad_vp[u]  += 2.f * rho_v * vp_v * gk;
    grad_rho[u] += vp_v * vp_v * gk - gi / (rho_v * rho_v);
}

#define LAUNCH_A1_ADJOINT_P_TO_V_Q(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(acoustic1st2d::adjoint_pressure_to_vel_q_kernel_by_order, order, grid, block, __VA_ARGS__)
#define LAUNCH_A1_GRAD_RIM(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(acoustic1st2d::a1_grad_rim_kernel_by_order, order, grid, block, __VA_ARGS__)
#define LAUNCH_A1_ADJOINT_P_TO_V(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(acoustic1st2d::adjoint_pressure_to_vel_kernel_by_order, order, grid, block, __VA_ARGS__)
#define LAUNCH_A1_ADJOINT_V_TO_P(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(acoustic1st2d::adjoint_vel_to_pressure_kernel_by_order, order, grid, block, __VA_ARGS__)
#define LAUNCH_A1_CALC_GRAD(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(acoustic1st2d::calculate_grad_kernel_by_order, order, grid, block, __VA_ARGS__)


// ---------------------------------------------------------------------------
// Field index (Python order) -> pointer, for source / receiver loops; the
// CPML memory fields are not addressable.
// ---------------------------------------------------------------------------
inline float* a1_field_ptr(const A1WavefieldPointer& wf, int field_index)
{
    switch (field_index) {
        case 0: return wf.p;
        case 1: return wf.vx;
        case 2: return wf.vz;
        default: return nullptr;
    }
}

}  // namespace acoustic1st2d
