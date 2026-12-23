#pragma once
#include "../../launch/by_order.cuh"
#include "../../launch/cell_path.h"
#include <cuda.h>
#include <cuda_runtime.h>

#include "../../operators/staggered.cuh"
#include "../../operators/gradient.cuh"
#include "../../common/context.h"
#include "../../common/elastic.h"   // ElasticCPMLPointer (the cpmls 12-tuple in 3-D)
#include "../../../core/check.h"


// ---------------------------------------------------------------------------
// Acoustic1st3D -- 3-D first-order variable-density acoustics, pressure-
// velocity form on a staggered grid (equations/acoustic1st.py, step_cpml_3d).
// acoustic1st2d with a y axis: the velocities sit HALF A CELL BEFORE the
// pressure node on each axis, so
//
//     v  -= (dt/rho)      * Db(p)        Db = pd.x/y/z_backward
//     p  -= (vp^2 rho dt) * Df(v)        Df = pd.x/y/z_forward
//
// with the cpmls memory variables psi (on Db(p), half-step profiles axh / ayh
// / azh) and phi (on Df(v), profiles ax / ay / az), exactly as the eager step:
//
//     psi' = ah * psi + bh * Db(p);   v -= D * (Db(p) + psi')
//     phi' = a  * phi + b  * Df(v);   p -= K * ((Dfz + phiz') + (Dfy + phiy') + (Dfx + phix'))
//
// D = dt/rho and K = vp^2 rho dt are the two derived models (derive_kernel).
// The adjoint, the gradient formulas and the boundary-saving reconstruction
// are those of acoustic1st2d/kernels.cuh, one axis more.
// ---------------------------------------------------------------------------

namespace acoustic1st3d {

// Wavefield pointer view in Python field order (Acoustic1st3D.FIELD_SPECS):
//     [p, vx, vy, vz, phix, phiy, phiz, psix, psiy, psiz]
struct A13WavefieldPointer {
    float* __restrict__ p;
    float* __restrict__ vx;
    float* __restrict__ vy;
    float* __restrict__ vz;
    float* __restrict__ phix;
    float* __restrict__ phiy;
    float* __restrict__ phiz;
    float* __restrict__ psix;
    float* __restrict__ psiy;
    float* __restrict__ psiz;

    __device__ A13WavefieldPointer offset(int b, long long spatial_size) const
    {
        A13WavefieldPointer out = *this;
        const long long shift = b * spatial_size;
        out.p    += shift;
        out.vx   += shift;
        out.vy   += shift;
        out.vz   += shift;
        out.phix += shift;
        out.phiy += shift;
        out.phiz += shift;
        out.psix += shift;
        out.psiy += shift;
        out.psiz += shift;
        return out;
    }
};

// Derived models D = dt/rho and K = vp^2*rho*dt (acoustic1st2d's rounding).
__global__ void derive_kernel(const float* __restrict__ vp, const float* __restrict__ rho,
                              float* __restrict__ dtr, float* __restrict__ k,
                              float dt, long long n);

// The thread -> (ix, iy, iz, b) decode of the Wave3D launches (gz = b*nz + iz).
#define A13_WAVE3D_CELL(solver, ix, iy, iz, b)                                     \
    const int ix = blockIdx.x * blockDim.x + threadIdx.x;                          \
    const int iy = blockIdx.y * blockDim.y + threadIdx.y;                          \
    const int a13_gz_ = blockIdx.z * blockDim.z + threadIdx.z;                     \
    if (ix >= (solver).nx || iy >= (solver).ny) return;                            \
    if (a13_gz_ >= (solver).nz * (solver).B) return;                               \
    const int b = a13_gz_ / (solver).nz;                                           \
    const int iz = a13_gz_ % (solver).nz


// ---------------------------------------------------------------------------
// Boxes
// ---------------------------------------------------------------------------

template<int Order>
__host__ __device__ __forceinline__ int a13_halo(const SolverContext& solver)
{
    if constexpr (Order == -1) return solver.M; else return Order / 2;
}

// The halo guard of the stencil kernels: [halo, n - halo) per axis.
template<int Order>
__host__ __device__ __forceinline__
CellBox3 a13_halo_box(const SolverContext& solver)
{
    const int h = a13_halo<Order>(solver);
    return {h, solver.nx - h, h, solver.ny - h, h, solver.nz - h};
}

// Past the halo guard and outside the PML band (in_pml_3d false).
template<int Order>
__host__ __device__ __forceinline__
CellBox3 a13_pml_interior_box(const SolverContext& solver)
{
    const int h = a13_halo<Order>(solver);
    return CellBox3{solver.phys_x0(h), solver.phys_x1(h), solver.phys_y0(h), solver.phys_y1(h),
                    solver.phys_z0(h), solver.phys_z1(h)}
        .intersect(a13_halo_box<Order>(solver));
}

// Past the halo guard and where in_cpml_3d is false: the half-step profiles
// the velocity memories use are nonzero one cell inside the physical box on
// the high faces (see acoustic1st2d's a1_cpml_interior_box).
template<int Order>
__host__ __device__ __forceinline__
CellBox3 a13_cpml_interior_box(const SolverContext& solver)
{
    const int h = a13_halo<Order>(solver);
    return CellBox3{solver.phys_x0(h) + (solver.cut_x_lo() ? 0 : 1),
                    solver.phys_x1(h) - (solver.cut_x_hi() ? 0 : 1),
                    solver.phys_y0(h) + (solver.cut_y_lo() ? 0 : 1),
                    solver.phys_y1(h) - (solver.cut_y_hi() ? 0 : 1),
                    solver.phys_z0(h) + (solver.cut_z_lo() ? 0 : 1),
                    solver.phys_z1(h) - (solver.cut_z_hi() ? 0 : 1)}
        .intersect(a13_halo_box<Order>(solver));
}

// The box of the no-PML (reverse) kernels: abcn + M + 1 in from every face.
template<int Order>
__host__ __device__ __forceinline__
CellBox3 a13_nopml_box(const SolverContext& solver)
{
    const int h = solver.abcn + a13_halo<Order>(solver) + 1;
    return {h, solver.nx - h, h, solver.ny - h, h, solver.nz - h};
}


// ---------------------------------------------------------------------------
// Velocity update: v -= D * (Db(p) + psi')
// ---------------------------------------------------------------------------
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void velocity_kernel_cell(
    int ix, int iy, int iz, int b,
    const A13WavefieldPointer& wf,
    const float* __restrict__ dtr,
    const SGradParam& grad_ctx,
    const float* __restrict__ cpml_axh,
    const float* __restrict__ cpml_bxh,
    const float* __restrict__ cpml_ayh,
    const float* __restrict__ cpml_byh,
    const float* __restrict__ cpml_azh,
    const float* __restrict__ cpml_bzh,
    const SolverContext& solver
)
{
    const int halo = a13_halo<Order>(solver);
    const long long spatial_size = (long long)solver.nx * solver.ny * solver.nz;
    const long long idx = ((long long)iz * solver.ny + iy) * solver.nx + ix;

    auto f = wf.offset(b, spatial_size);
    const float D = dtr[b * spatial_size + idx];

    float dp_dx = sgradient<3, Order, X, DIFF_BACKWARD>(f.p, ix, iy, iz, grad_ctx);
    float dp_dy = sgradient<3, Order, Y, DIFF_BACKWARD>(f.p, ix, iy, iz, grad_ctx);
    float dp_dz = sgradient<3, Order, Z, DIFF_BACKWARD>(f.p, ix, iy, iz, grad_ctx);

    bool in_pml = false;
    if constexpr (!interior_path<Path>)
        in_pml = solver.in_cpml_3d(ix, iy, iz, halo);

    if (!in_pml) {
        f.vz[idx] -= D * dp_dz;
        f.vy[idx] -= D * dp_dy;
        f.vx[idx] -= D * dp_dx;
        return;
    }

    f.psiz[idx] = cpml_azh[iz] * f.psiz[idx] + cpml_bzh[iz] * dp_dz;
    dp_dz      += f.psiz[idx];
    f.psiy[idx] = cpml_ayh[iy] * f.psiy[idx] + cpml_byh[iy] * dp_dy;
    dp_dy      += f.psiy[idx];
    f.psix[idx] = cpml_axh[ix] * f.psix[idx] + cpml_bxh[ix] * dp_dx;
    dp_dx      += f.psix[idx];

    f.vz[idx] -= D * dp_dz;
    f.vy[idx] -= D * dp_dy;
    f.vx[idx] -= D * dp_dx;
}

template<int Order>
__global__ void velocity_kernel(
    A13WavefieldPointer wf,
    const float* __restrict__ dtr,
    SGradParam grad_ctx,
    ElasticCPMLPointer cpml,
    SolverContext solver
)
{
    A13_WAVE3D_CELL(solver, ix, iy, iz, b);
    if (a13_halo_box<Order>(solver).outside(ix, iy, iz)) return;
    velocity_kernel_cell<Order>(ix, iy, iz, b, wf, dtr, grad_ctx, cpml.axh, cpml.bxh,
                                cpml.ayh, cpml.byh, cpml.azh, cpml.bzh, solver);
}

using velocity_kernel_fn = void (*)(A13WavefieldPointer, const float*, SGradParam,
    ElasticCPMLPointer, SolverContext);
SWEEP_BY_ORDER_DECL(velocity_kernel_fn, velocity_kernel_by_order);


// ---------------------------------------------------------------------------
// Pressure update: p -= K * ((Df(vz) + phiz') + (Df(vy) + phiy') + (Df(vx) + phix'))
// ---------------------------------------------------------------------------
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void pressure_kernel_cell(
    int ix, int iy, int iz, int b,
    const A13WavefieldPointer& wf,
    const float* __restrict__ k,
    const SGradParam& grad_ctx,
    const float* __restrict__ cpml_ax,
    const float* __restrict__ cpml_bx,
    const float* __restrict__ cpml_ay,
    const float* __restrict__ cpml_by,
    const float* __restrict__ cpml_az,
    const float* __restrict__ cpml_bz,
    const SolverContext& solver
)
{
    const int halo = a13_halo<Order>(solver);
    const long long spatial_size = (long long)solver.nx * solver.ny * solver.nz;
    const long long idx = ((long long)iz * solver.ny + iy) * solver.nx + ix;

    auto f = wf.offset(b, spatial_size);
    const float K = k[b * spatial_size + idx];

    float dvx_dx = sgradient<3, Order, X, DIFF_FORWARD>(f.vx, ix, iy, iz, grad_ctx);
    float dvy_dy = sgradient<3, Order, Y, DIFF_FORWARD>(f.vy, ix, iy, iz, grad_ctx);
    float dvz_dz = sgradient<3, Order, Z, DIFF_FORWARD>(f.vz, ix, iy, iz, grad_ctx);

    bool in_pml = false;
    if constexpr (!interior_path<Path>)
        in_pml = solver.in_pml_3d(ix, iy, iz, halo);

    if (!in_pml) {
        f.p[idx] -= K * ((dvz_dz + dvy_dy) + dvx_dx);
        return;
    }

    f.phiz[idx] = cpml_az[iz] * f.phiz[idx] + cpml_bz[iz] * dvz_dz;
    dvz_dz     += f.phiz[idx];
    f.phiy[idx] = cpml_ay[iy] * f.phiy[idx] + cpml_by[iy] * dvy_dy;
    dvy_dy     += f.phiy[idx];
    f.phix[idx] = cpml_ax[ix] * f.phix[idx] + cpml_bx[ix] * dvx_dx;
    dvx_dx     += f.phix[idx];

    f.p[idx] -= K * ((dvz_dz + dvy_dy) + dvx_dx);
}

template<int Order>
__global__ void pressure_kernel(
    A13WavefieldPointer wf,
    const float* __restrict__ k,
    SGradParam grad_ctx,
    ElasticCPMLPointer cpml,
    SolverContext solver
)
{
    A13_WAVE3D_CELL(solver, ix, iy, iz, b);
    if (a13_halo_box<Order>(solver).outside(ix, iy, iz)) return;
    pressure_kernel_cell<Order>(ix, iy, iz, b, wf, k, grad_ctx, cpml.ax, cpml.bx,
                                cpml.ay, cpml.by, cpml.az, cpml.bz, solver);
}

using pressure_kernel_fn = void (*)(A13WavefieldPointer, const float*, SGradParam,
    ElasticCPMLPointer, SolverContext);
SWEEP_BY_ORDER_DECL(pressure_kernel_fn, pressure_kernel_by_order);

#define LAUNCH_A13_VELOCITY(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(acoustic1st3d::velocity_kernel_by_order, order, grid, block, __VA_ARGS__)
#define LAUNCH_A13_PRESSURE(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(acoustic1st3d::pressure_kernel_by_order, order, grid, block, __VA_ARGS__)


// ===========================================================================
//   NO-PML kernels (backward_bs; acoustic1st2d's, one axis more):
//     v^{n-1} = v^n + D * Db(p^{n-1}),   p^{n-1} = p~^n + K * Df(v^n)
// imaging the step on their cells with the stencils just taken:
//     pressure:  acc_k -= lp * Df(v^n)            (= dL/dK / dt summed)
//     velocity:  acc_d -= lv . Db(p^{n-1})        (= dL/dD / dt summed)
// and the pressure one writes kernel A's pre-multiply P = K * lp on its cells.
// ===========================================================================
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void velocity_kernel_nopml_cell(
    int ix, int iy, int iz, int b,
    const A13WavefieldPointer& wf,
    const float* __restrict__ dtr,
    const A13WavefieldPointer& adj,
    float* __restrict__ acc_d,
    const SGradParam& grad_ctx,
    const SolverContext& solver
)
{
    const long long spatial_size = (long long)solver.nx * solver.ny * solver.nz;
    const long long idx = ((long long)iz * solver.ny + iy) * solver.nx + ix;
    auto f = wf.offset(b, spatial_size);
    auto a = adj.offset(b, spatial_size);
    const float D = dtr[b * spatial_size + idx];

    float dp_dx = sgradient<3, Order, X, DIFF_BACKWARD>(f.p, ix, iy, iz, grad_ctx);
    float dp_dy = sgradient<3, Order, Y, DIFF_BACKWARD>(f.p, ix, iy, iz, grad_ctx);
    float dp_dz = sgradient<3, Order, Z, DIFF_BACKWARD>(f.p, ix, iy, iz, grad_ctx);

    f.vz[idx] += D * dp_dz;
    f.vy[idx] += D * dp_dy;
    f.vx[idx] += D * dp_dx;
    acc_d[b * spatial_size + idx] -= (a.vx[idx] * dp_dx + a.vy[idx] * dp_dy) + a.vz[idx] * dp_dz;
}

template<int Order>
__global__ void velocity_kernel_nopml(
    A13WavefieldPointer wf,
    const float* __restrict__ dtr,
    A13WavefieldPointer adj,
    float* __restrict__ acc_d,
    SGradParam grad_ctx,
    SolverContext solver
)
{
    A13_WAVE3D_CELL(solver, ix, iy, iz, b);
    if (a13_nopml_box<Order>(solver).outside(ix, iy, iz)) return;
    velocity_kernel_nopml_cell<Order>(ix, iy, iz, b, wf, dtr, adj, acc_d, grad_ctx, solver);
}

using velocity_kernel_nopml_fn = void (*)(A13WavefieldPointer, const float*,
    A13WavefieldPointer, float*, SGradParam, SolverContext);
SWEEP_BY_ORDER_DECL(velocity_kernel_nopml_fn, velocity_kernel_nopml_by_order);

template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void pressure_kernel_nopml_cell(
    int ix, int iy, int iz, int b,
    const A13WavefieldPointer& wf,
    const float* __restrict__ k,
    const A13WavefieldPointer& adj,
    float* __restrict__ acc_k,
    float* __restrict__ px,
    float* __restrict__ py,
    float* __restrict__ pz,
    const SGradParam& grad_ctx,
    const SolverContext& solver
)
{
    const long long spatial_size = (long long)solver.nx * solver.ny * solver.nz;
    const long long idx = ((long long)iz * solver.ny + iy) * solver.nx + ix;
    const long long u = b * spatial_size + idx;
    auto f = wf.offset(b, spatial_size);
    auto a = adj.offset(b, spatial_size);
    const float K = k[u];
    const float lp = a.p[idx];
    const float P = K * lp;          // adjoint_premultiply_pressure_cell off the band
    px[u] = P;
    py[u] = P;
    pz[u] = P;

    float dvx_dx = sgradient<3, Order, X, DIFF_FORWARD>(f.vx, ix, iy, iz, grad_ctx);
    float dvy_dy = sgradient<3, Order, Y, DIFF_FORWARD>(f.vy, ix, iy, iz, grad_ctx);
    float dvz_dz = sgradient<3, Order, Z, DIFF_FORWARD>(f.vz, ix, iy, iz, grad_ctx);
    const float div = (dvz_dz + dvy_dy) + dvx_dx;

    f.p[idx] += K * div;
    acc_k[u] -= lp * div;
}

template<int Order>
__global__ void pressure_kernel_nopml(
    A13WavefieldPointer wf,
    const float* __restrict__ k,
    A13WavefieldPointer adj,
    float* __restrict__ acc_k,
    float* __restrict__ px,
    float* __restrict__ py,
    float* __restrict__ pz,
    SGradParam grad_ctx,
    SolverContext solver
)
{
    A13_WAVE3D_CELL(solver, ix, iy, iz, b);
    if (a13_nopml_box<Order>(solver).outside(ix, iy, iz)) return;
    pressure_kernel_nopml_cell<Order>(ix, iy, iz, b, wf, k, adj, acc_k, px, py, pz, grad_ctx,
                                      solver);
}

using pressure_kernel_nopml_fn = void (*)(A13WavefieldPointer, const float*,
    A13WavefieldPointer, float*, float*, float*, float*, SGradParam, SolverContext);
SWEEP_BY_ORDER_DECL(pressure_kernel_nopml_fn, pressure_kernel_nopml_by_order);

#define LAUNCH_A13_VELOCITY_NOPML(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(acoustic1st3d::velocity_kernel_nopml_by_order, order, grid, block, __VA_ARGS__)
#define LAUNCH_A13_PRESSURE_NOPML(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(acoustic1st3d::pressure_kernel_nopml_by_order, order, grid, block, __VA_ARGS__)


// ===========================================================================
//                     ADJOINT (BACKWARD) KERNELS
// The discrete adjoint of step_cpml_3d, CPML included (acoustic1st2d's
// derivation):
//   A (adjoint of the pressure update):   lv += Db(P),   P = K*lp
//   B (adjoint of the velocity update):   lp += Df(Q),   Q = D*lv
// with the memory transposes in the pre-multiplies
//     t = lm + P;   P_out = P + b * t;   lm' = a * t.
// Gradients per step (physical box only):
//   gk = -dt lp div(v)   = dL/d(vp^2 rho),   gi = -dt (lv . Db p) = dL/d(1/rho)
//   grad_vp += 2 vp rho gk,   grad_rho += vp^2 gk - gi / rho^2.
// ===========================================================================

// Pre-multiply for kernel A: P = K*lp, through the phi transpose in the band.
template<int Dummy, CellPath Path = CellPath::Any>
__device__ __forceinline__
void adjoint_premultiply_pressure_cell(
    int ix, int iy, int iz, int b,
    A13WavefieldPointer adj,
    const float* __restrict__ k,
    float* __restrict__ px,
    float* __restrict__ py,
    float* __restrict__ pz,
    ElasticCPMLPointer cpml,
    SolverContext solver
)
{
    const long long spatial_size = (long long)solver.nx * solver.ny * solver.nz;
    const long long idx = ((long long)iz * solver.ny + iy) * solver.nx + ix;
    const long long u = b * spatial_size + idx;

    auto a = adj.offset(b, spatial_size);
    const float P = k[u] * a.p[idx];
    float p_x = P, p_y = P, p_z = P;

    if constexpr (!interior_path<Path>) {
        const int halo = solver.M;
        if (ix >= halo && ix < solver.nx - halo && iy >= halo && iy < solver.ny - halo &&
            iz >= halo && iz < solver.nz - halo && solver.in_pml_3d(ix, iy, iz, halo)) {
            const float tx = a.phix[idx] + p_x;
            const float ty = a.phiy[idx] + p_y;
            const float tz = a.phiz[idx] + p_z;
            p_x += cpml.bx[ix] * tx;
            p_y += cpml.by[iy] * ty;
            p_z += cpml.bz[iz] * tz;
            a.phix[idx] = cpml.ax[ix] * tx;
            a.phiy[idx] = cpml.ay[iy] * ty;
            a.phiz[idx] = cpml.az[iz] * tz;
        }
    }
    px[u] = p_x;
    py[u] = p_y;
    pz[u] = p_z;
}

template<int Dummy>
__global__ void adjoint_premultiply_pressure_kernel(
    A13WavefieldPointer adj,
    const float* __restrict__ k,
    float* __restrict__ px,
    float* __restrict__ py,
    float* __restrict__ pz,
    ElasticCPMLPointer cpml,
    SolverContext solver
)
{
    A13_WAVE3D_CELL(solver, ix, iy, iz, b);
    adjoint_premultiply_pressure_cell<Dummy>(ix, iy, iz, b, adj, k, px, py, pz, cpml, solver);
}

// The psi transpose of one cell on Q = D*lv (the forward's in_cpml gate).
__device__ __forceinline__
void a13_vel_memory_transpose(
    int ix, int iy, int iz, long long idx,
    const A13WavefieldPointer& a,
    float& q_x, float& q_y, float& q_z,
    const float* __restrict__ cpml_axh, const float* __restrict__ cpml_bxh,
    const float* __restrict__ cpml_ayh, const float* __restrict__ cpml_byh,
    const float* __restrict__ cpml_azh, const float* __restrict__ cpml_bzh)
{
    const float tx = a.psix[idx] + q_x;
    const float ty = a.psiy[idx] + q_y;
    const float tz = a.psiz[idx] + q_z;
    q_x += cpml_bxh[ix] * tx;
    q_y += cpml_byh[iy] * ty;
    q_z += cpml_bzh[iz] * tz;
    a.psix[idx] = cpml_axh[ix] * tx;
    a.psiy[idx] = cpml_ayh[iy] * ty;
    a.psiz[idx] = cpml_azh[iz] * tz;
}

// Pre-multiply for kernel B: Q = D*lv, through the psi transpose in the band.
template<int Dummy, CellPath Path = CellPath::Any>
__device__ __forceinline__
void adjoint_premultiply_vel_cell(
    int ix, int iy, int iz, int b,
    A13WavefieldPointer adj,
    const float* __restrict__ dtr,
    float* __restrict__ qx,
    float* __restrict__ qy,
    float* __restrict__ qz,
    ElasticCPMLPointer cpml,
    SolverContext solver
)
{
    const long long spatial_size = (long long)solver.nx * solver.ny * solver.nz;
    const long long idx = ((long long)iz * solver.ny + iy) * solver.nx + ix;
    const long long u = b * spatial_size + idx;

    auto a = adj.offset(b, spatial_size);
    const float D = dtr[u];
    float q_x = D * a.vx[idx];
    float q_y = D * a.vy[idx];
    float q_z = D * a.vz[idx];

    if constexpr (!interior_path<Path>) {
        const int halo = solver.M;
        if (ix >= halo && ix < solver.nx - halo && iy >= halo && iy < solver.ny - halo &&
            iz >= halo && iz < solver.nz - halo && solver.in_cpml_3d(ix, iy, iz, halo))
            a13_vel_memory_transpose(ix, iy, iz, idx, a, q_x, q_y, q_z, cpml.axh, cpml.bxh,
                                     cpml.ayh, cpml.byh, cpml.azh, cpml.bzh);
    }
    qx[u] = q_x;
    qy[u] = q_y;
    qz[u] = q_z;
}

template<int Dummy>
__global__ void adjoint_premultiply_vel_kernel(
    A13WavefieldPointer adj,
    const float* __restrict__ dtr,
    float* __restrict__ qx,
    float* __restrict__ qy,
    float* __restrict__ qz,
    ElasticCPMLPointer cpml,
    SolverContext solver
)
{
    A13_WAVE3D_CELL(solver, ix, iy, iz, b);
    adjoint_premultiply_vel_cell<Dummy>(ix, iy, iz, b, adj, dtr, qx, qy, qz, cpml, solver);
}

// Kernel A: lv += Db(P) per component.
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void adjoint_pressure_to_vel_cell(
    int ix, int iy, int iz, int b,
    const A13WavefieldPointer& adj,
    const float* __restrict__ px,
    const float* __restrict__ py,
    const float* __restrict__ pz,
    const SGradParam& grad_ctx,
    const SolverContext& solver
)
{
    const long long spatial_size = (long long)solver.nx * solver.ny * solver.nz;
    const long long idx = ((long long)iz * solver.ny + iy) * solver.nx + ix;
    auto a = adj.offset(b, spatial_size);
    a.vx[idx] += sgradient<3, Order, X, DIFF_BACKWARD>(px + b * spatial_size, ix, iy, iz, grad_ctx);
    a.vy[idx] += sgradient<3, Order, Y, DIFF_BACKWARD>(py + b * spatial_size, ix, iy, iz, grad_ctx);
    a.vz[idx] += sgradient<3, Order, Z, DIFF_BACKWARD>(pz + b * spatial_size, ix, iy, iz, grad_ctx);
}

template<int Order>
__global__ void adjoint_pressure_to_vel_kernel(
    A13WavefieldPointer adj,
    const float* __restrict__ px,
    const float* __restrict__ py,
    const float* __restrict__ pz,
    SGradParam grad_ctx,
    SolverContext solver
)
{
    A13_WAVE3D_CELL(solver, ix, iy, iz, b);
    if (a13_halo_box<Order>(solver).outside(ix, iy, iz)) return;
    adjoint_pressure_to_vel_cell<Order>(ix, iy, iz, b, adj, px, py, pz, grad_ctx, solver);
}

using adjoint_pressure_to_vel_kernel_fn = void (*)(A13WavefieldPointer, const float*,
    const float*, const float*, SGradParam, SolverContext);
SWEEP_BY_ORDER_DECL(adjoint_pressure_to_vel_kernel_fn, adjoint_pressure_to_vel_kernel_by_order);

// Kernel A with kernel B's pre-multiply folded in (backward_bs): lv += Db(P)
// past the halo guard, then Q = D * lv through the psi transpose, into q*.
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void adjoint_pressure_to_vel_q_cell(
    int ix, int iy, int iz, int b,
    const A13WavefieldPointer& adj,
    const float* __restrict__ px,
    const float* __restrict__ py,
    const float* __restrict__ pz,
    const float* __restrict__ dtr,
    float* __restrict__ qx,
    float* __restrict__ qy,
    float* __restrict__ qz,
    const float* __restrict__ cpml_axh,
    const float* __restrict__ cpml_bxh,
    const float* __restrict__ cpml_ayh,
    const float* __restrict__ cpml_byh,
    const float* __restrict__ cpml_azh,
    const float* __restrict__ cpml_bzh,
    const SGradParam& grad_ctx,
    const SolverContext& solver
)
{
    const long long spatial_size = (long long)solver.nx * solver.ny * solver.nz;
    const long long idx = ((long long)iz * solver.ny + iy) * solver.nx + ix;
    const long long u = b * spatial_size + idx;
    auto a = adj.offset(b, spatial_size);

    bool inside = true;
    if constexpr (!interior_path<Path>)
        inside = !a13_halo_box<Order>(solver).outside(ix, iy, iz);
    if (inside) {
        a.vx[idx] += sgradient<3, Order, X, DIFF_BACKWARD>(px + b * spatial_size, ix, iy, iz, grad_ctx);
        a.vy[idx] += sgradient<3, Order, Y, DIFF_BACKWARD>(py + b * spatial_size, ix, iy, iz, grad_ctx);
        a.vz[idx] += sgradient<3, Order, Z, DIFF_BACKWARD>(pz + b * spatial_size, ix, iy, iz, grad_ctx);
    }

    const float D = dtr[u];
    float q_x = D * a.vx[idx];
    float q_y = D * a.vy[idx];
    float q_z = D * a.vz[idx];
    if constexpr (!interior_path<Path>) {
        if (inside && solver.in_cpml_3d(ix, iy, iz, solver.M))
            a13_vel_memory_transpose(ix, iy, iz, idx, a, q_x, q_y, q_z, cpml_axh, cpml_bxh,
                                     cpml_ayh, cpml_byh, cpml_azh, cpml_bzh);
    }
    qx[u] = q_x;
    qy[u] = q_y;
    qz[u] = q_z;
}

template<int Order>
__global__ void adjoint_pressure_to_vel_q_kernel(
    A13WavefieldPointer adj,
    const float* __restrict__ px,
    const float* __restrict__ py,
    const float* __restrict__ pz,
    const float* __restrict__ dtr,
    float* __restrict__ qx,
    float* __restrict__ qy,
    float* __restrict__ qz,
    ElasticCPMLPointer cpml,
    SGradParam grad_ctx,
    SolverContext solver
)
{
    A13_WAVE3D_CELL(solver, ix, iy, iz, b);
    adjoint_pressure_to_vel_q_cell<Order>(ix, iy, iz, b, adj, px, py, pz, dtr, qx, qy, qz,
                                          cpml.axh, cpml.bxh, cpml.ayh, cpml.byh, cpml.azh,
                                          cpml.bzh, grad_ctx, solver);
}

using adjoint_pressure_to_vel_q_kernel_fn = void (*)(A13WavefieldPointer, const float*,
    const float*, const float*, const float*, float*, float*, float*, ElasticCPMLPointer,
    SGradParam, SolverContext);
SWEEP_BY_ORDER_DECL(adjoint_pressure_to_vel_q_kernel_fn, adjoint_pressure_to_vel_q_kernel_by_order);

// Kernel B: lp += (Df_z(qz) + Df_y(qy)) + Df_x(qx).
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void adjoint_vel_to_pressure_cell(
    int ix, int iy, int iz, int b,
    const A13WavefieldPointer& adj,
    const float* __restrict__ qx,
    const float* __restrict__ qy,
    const float* __restrict__ qz,
    const SGradParam& grad_ctx,
    const SolverContext& solver
)
{
    const long long spatial_size = (long long)solver.nx * solver.ny * solver.nz;
    const long long idx = ((long long)iz * solver.ny + iy) * solver.nx + ix;
    auto a = adj.offset(b, spatial_size);
    const float dqx_dx = sgradient<3, Order, X, DIFF_FORWARD>(qx + b * spatial_size, ix, iy, iz, grad_ctx);
    const float dqy_dy = sgradient<3, Order, Y, DIFF_FORWARD>(qy + b * spatial_size, ix, iy, iz, grad_ctx);
    const float dqz_dz = sgradient<3, Order, Z, DIFF_FORWARD>(qz + b * spatial_size, ix, iy, iz, grad_ctx);
    a.p[idx] += (dqz_dz + dqy_dy) + dqx_dx;
}

template<int Order>
__global__ void adjoint_vel_to_pressure_kernel(
    A13WavefieldPointer adj,
    const float* __restrict__ qx,
    const float* __restrict__ qy,
    const float* __restrict__ qz,
    SGradParam grad_ctx,
    SolverContext solver
)
{
    A13_WAVE3D_CELL(solver, ix, iy, iz, b);
    if (a13_halo_box<Order>(solver).outside(ix, iy, iz)) return;
    adjoint_vel_to_pressure_cell<Order>(ix, iy, iz, b, adj, qx, qy, qz, grad_ctx, solver);
}

using adjoint_vel_to_pressure_kernel_fn = void (*)(A13WavefieldPointer, const float*,
    const float*, const float*, SGradParam, SolverContext);
SWEEP_BY_ORDER_DECL(adjoint_vel_to_pressure_kernel_fn, adjoint_vel_to_pressure_kernel_by_order);


// ---------------------------------------------------------------------------
// Frames: the cells of ``outer`` outside ``inner`` (a box within it, possibly
// empty), numbered slab by slab in z: the slabs below inner, then per inner
// slab the 2-D frame of its (x, y) plane (rows before inner, per inner row
// its left and right parts, rows after), then the slabs above.  The ring and
// rim kernels run on such a frame, one thread per cell.
// ---------------------------------------------------------------------------
struct A13Frame {
    CellBox3 outer, inner;

    __host__ __device__ inline long long count() const
    {
        const long long w = outer.x1 - outer.x0, h = outer.y1 - outer.y0, d = outer.z1 - outer.z0;
        return w * h * d - (long long)(inner.x1 - inner.x0) * (inner.y1 - inner.y0) * (inner.z1 - inner.z0);
    }

    __host__ __device__ inline void cell(long long t, int& ix, int& iy, int& iz) const
    {
        const long long w = outer.x1 - outer.x0;
        const long long plane = w * (outer.y1 - outer.y0);
        const long long low = (long long)(inner.z0 - outer.z0) * plane;
        if (t < low) {
            iz = outer.z0 + (int)(t / plane);
            const long long r = t % plane;
            iy = outer.y0 + (int)(r / w);
            ix = outer.x0 + (int)(r % w);
            return;
        }
        t -= low;
        const long long slab = plane - (long long)(inner.x1 - inner.x0) * (inner.y1 - inner.y0);
        const long long mid = (long long)(inner.z1 - inner.z0) * slab;
        if (t < mid) {
            iz = inner.z0 + (int)(t / slab);
            long long r = t % slab;
            const long long top = (long long)(inner.y0 - outer.y0) * w;
            if (r < top) { iy = outer.y0 + (int)(r / w); ix = outer.x0 + (int)(r % w); return; }
            r -= top;
            const int left = inner.x0 - outer.x0;
            const long long side = left + (outer.x1 - inner.x1);
            const long long rows = (long long)(inner.y1 - inner.y0) * side;
            if (r < rows) {
                iy = inner.y0 + (int)(r / side);
                const int c = (int)(r % side);
                ix = c < left ? outer.x0 + c : inner.x1 + (c - left);
                return;
            }
            r -= rows;
            iy = inner.y1 + (int)(r / w);
            ix = outer.x0 + (int)(r % w);
            return;
        }
        t -= mid;
        iz = inner.z1 + (int)(t / plane);
        const long long r = t % plane;
        iy = outer.y0 + (int)(r / w);
        ix = outer.x0 + (int)(r % w);
    }
};

// ``inner`` clipped to ``outer``; an empty one becomes an empty box at the
// corner so the frame is all of ``outer``.
inline A13Frame a13_make_frame(CellBox3 outer, CellBox3 inner)
{
    if (outer.x1 < outer.x0) outer.x1 = outer.x0;
    if (outer.y1 < outer.y0) outer.y1 = outer.y0;
    if (outer.z1 < outer.z0) outer.z1 = outer.z0;
    inner = inner.intersect(outer);
    if (inner.x1 <= inner.x0 || inner.y1 <= inner.y0 || inner.z1 <= inner.z0)
        inner = CellBox3{outer.x0, outer.x0, outer.y0, outer.y0, outer.z0, outer.z0};
    return A13Frame{outer, inner};
}

// The physical box inside the halo guard, on the host.
inline CellBox3 a13_grad_box_host(const SolverContext& s)
{
    return CellBox3{s.phys_x0(), s.phys_x1(), s.phys_y0(), s.phys_y1(), s.phys_z0(), s.phys_z1()}
        .intersect({s.M, s.nx - s.M, s.M, s.ny - s.M, s.M, s.nz - s.M});
}

// a13_nopml_box on the host.
inline CellBox3 a13_nopml_box_host(const SolverContext& s)
{
    const int h = s.abcn + s.M + 1;
    return CellBox3{h, s.nx - h, h, s.ny - h, h, s.nz - h};
}

// The decode of a frame kernel: thread -> (ix, iy, iz) on the frame, b from y.
#define A13_FRAME_CELL(frame, ix, iy, iz, b)                                       \
    const long long a13_t_ = blockIdx.x * (long long)blockDim.x + threadIdx.x;     \
    const int b = blockIdx.y;                                                      \
    if (a13_t_ >= (frame).count()) return;                                         \
    int ix, iy, iz;                                                                \
    (frame).cell(a13_t_, ix, iy, iz)

// Kernel A's pre-multiply on the cells the pressure NOPML kernel leaves.
static __global__ void adjoint_premultiply_pressure_frame_kernel(
    A13Frame frame,
    A13WavefieldPointer adj,
    const float* __restrict__ k,
    float* __restrict__ px,
    float* __restrict__ py,
    float* __restrict__ pz,
    ElasticCPMLPointer cpml,
    SolverContext solver
)
{
    A13_FRAME_CELL(frame, ix, iy, iz, b);
    adjoint_premultiply_pressure_cell<0>(ix, iy, iz, b, adj, k, px, py, pz, cpml, solver);
}

// The rho term on the in_cpml cells of the physical box (acoustic1st2d's
// calculate_grad_ring_kernel): there the velocity update read Db(p) + psi,
// so dL/d(1/rho) is -dt lv (Db p + psi) = rho lv (v(it) - v(it-1)):
//   grad_rho += -lv (v(it) - v(it-1)) / rho
// per component, on the in_cpml cells of its axis.
static __global__ void calculate_grad_ring_kernel(
    A13Frame frame,
    const float* __restrict__ fvx_now,
    const float* __restrict__ fvy_now,
    const float* __restrict__ fvz_now,
    const float* __restrict__ fvx_prev,
    const float* __restrict__ fvy_prev,
    const float* __restrict__ fvz_prev,
    A13WavefieldPointer adj,
    const float* __restrict__ rho,
    float* __restrict__ grad_rho,
    SolverContext solver
)
{
    A13_FRAME_CELL(frame, ix, iy, iz, b);
    if (ix < solver.phys_x0() || ix >= solver.phys_x1() ||
        iy < solver.phys_y0() || iy >= solver.phys_y1() ||
        iz < solver.phys_z0() || iz >= solver.phys_z1()) return;
    const int halo = solver.M;
    if (ix < halo || ix >= solver.nx - halo || iy < halo || iy >= solver.ny - halo ||
        iz < halo || iz >= solver.nz - halo) return;
    const bool cx = solver.in_cpml_x(ix, halo);
    const bool cy = solver.in_cpml_y(iy, halo);
    const bool cz = solver.in_cpml_z(iz, halo);
    if (!cx && !cy && !cz) return;

    const long long spatial_size = (long long)solver.nx * solver.ny * solver.nz;
    const long long idx = ((long long)iz * solver.ny + iy) * solver.nx + ix;
    const long long u = b * spatial_size + idx;
    auto a = adj.offset(b, spatial_size);
    float acc = 0.f;
    if (cx) acc += a.vx[idx] * (fvx_now[u] - fvx_prev[u]);
    if (cy) acc += a.vy[idx] * (fvy_now[u] - fvy_prev[u]);
    if (cz) acc += a.vz[idx] * (fvz_now[u] - fvz_prev[u]);
    grad_rho[u] -= acc / rho[u];
}

// Copies vx, vy, vz on the cells calculate_grad_ring_kernel reads.
static __global__ void ring_copy_kernel(
    A13Frame frame,
    const float* __restrict__ vx, const float* __restrict__ vy, const float* __restrict__ vz,
    float* __restrict__ out_x, float* __restrict__ out_y, float* __restrict__ out_z,
    SolverContext solver)
{
    A13_FRAME_CELL(frame, ix, iy, iz, b);
    if (ix < solver.phys_x0() || ix >= solver.phys_x1() ||
        iy < solver.phys_y0() || iy >= solver.phys_y1() ||
        iz < solver.phys_z0() || iz >= solver.phys_z1()) return;
    const int halo = solver.M;
    if (ix < halo || ix >= solver.nx - halo || iy < halo || iy >= solver.ny - halo ||
        iz < halo || iz >= solver.nz - halo) return;
    if (!solver.in_cpml_x(ix, halo) && !solver.in_cpml_y(iy, halo) && !solver.in_cpml_z(iz, halo))
        return;
    const long long u = b * (long long)solver.nx * solver.ny * solver.nz
                      + ((long long)iz * solver.ny + iy) * solver.nx + ix;
    out_x[u] = vx[u];
    out_y[u] = vy[u];
    out_z[u] = vz[u];
}

// ---------------------------------------------------------------------------
// Gradient kernel -- accumulates dL/dvp and dL/drho once per step.
//   fv*_now : the forward velocities after step it
//   fp_prev : the forward pressure before step it (zero at it = 0)
//   adj     : lp at this step, lv after this step's kernel A
// The rho term's x (y, z) part on an in_cpml cell of that axis is the ring
// kernel's.
// ---------------------------------------------------------------------------
template<int Order, CellPath Path>
__device__ __forceinline__
void a13_image_terms(
    int ix, int iy, int iz, long long off, long long idx,
    const float* __restrict__ fvx_now,
    const float* __restrict__ fvy_now,
    const float* __restrict__ fvz_now,
    const float* __restrict__ fp_prev,
    const A13WavefieldPointer& a,
    const SGradParam& grad_ctx,
    const SolverContext& solver,
    float& lp_div, float& lv_dp)
{
    const float dvx_dx = sgradient<3, Order, X, DIFF_FORWARD> (fvx_now + off, ix, iy, iz, grad_ctx);
    const float dvy_dy = sgradient<3, Order, Y, DIFF_FORWARD> (fvy_now + off, ix, iy, iz, grad_ctx);
    const float dvz_dz = sgradient<3, Order, Z, DIFF_FORWARD> (fvz_now + off, ix, iy, iz, grad_ctx);
    const float dp_dx  = sgradient<3, Order, X, DIFF_BACKWARD>(fp_prev + off, ix, iy, iz, grad_ctx);
    const float dp_dy  = sgradient<3, Order, Y, DIFF_BACKWARD>(fp_prev + off, ix, iy, iz, grad_ctx);
    const float dp_dz  = sgradient<3, Order, Z, DIFF_BACKWARD>(fp_prev + off, ix, iy, iz, grad_ctx);

    float gix = a.vx[idx] * dp_dx;
    float giy = a.vy[idx] * dp_dy;
    float giz = a.vz[idx] * dp_dz;
    if constexpr (!interior_path<Path>) {
        const int halo = a13_halo<Order>(solver);
        if (solver.in_cpml_x(ix, halo)) gix = 0.f;
        if (solver.in_cpml_y(iy, halo)) giy = 0.f;
        if (solver.in_cpml_z(iz, halo)) giz = 0.f;
    }
    lp_div = a.p[idx] * ((dvz_dz + dvy_dy) + dvx_dx);
    lv_dp  = (gix + giy) + giz;
}

template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void calculate_grad_cell(
    int ix, int iy, int iz, int b,
    const float* __restrict__ fvx_now,
    const float* __restrict__ fvy_now,
    const float* __restrict__ fvz_now,
    const float* __restrict__ fp_prev,
    const A13WavefieldPointer& adj,
    const float* __restrict__ vp,
    const float* __restrict__ rho,
    float* __restrict__ grad_vp,
    float* __restrict__ grad_rho,
    const SGradParam& grad_ctx,
    const SolverContext& solver
)
{
    const long long spatial_size = (long long)solver.nx * solver.ny * solver.nz;
    const long long idx = ((long long)iz * solver.ny + iy) * solver.nx + ix;
    const long long off = b * spatial_size;
    auto a = adj.offset(b, spatial_size);

    float lp_div, lv_dp;
    a13_image_terms<Order, Path>(ix, iy, iz, off, idx, fvx_now, fvy_now, fvz_now, fp_prev, a,
                                 grad_ctx, solver, lp_div, lv_dp);
    const float dt = solver.dt;
    const float gk = -dt * lp_div;   // dL/d(vp^2 rho)
    const float gi = -dt * lv_dp;    // dL/d(1/rho)

    const float vp_v  = vp[off + idx];
    const float rho_v = rho[off + idx];
    grad_vp[off + idx]  += 2.f * rho_v * vp_v * gk;
    grad_rho[off + idx] += vp_v * vp_v * gk - gi / (rho_v * rho_v);
}

// Where calculate_grad_cell runs: the physical box inside the halo guard.
template<int Order>
__host__ __device__ __forceinline__
CellBox3 a13_grad_box(const SolverContext& solver)
{
    return CellBox3{solver.phys_x0(), solver.phys_x1(), solver.phys_y0(), solver.phys_y1(),
                    solver.phys_z0(), solver.phys_z1()}
        .intersect(a13_halo_box<Order>(solver));
}

template<int Order>
__global__ void calculate_grad_kernel(
    const float* __restrict__ fvx_now,
    const float* __restrict__ fvy_now,
    const float* __restrict__ fvz_now,
    const float* __restrict__ fp_prev,
    A13WavefieldPointer adj,
    const float* __restrict__ vp,
    const float* __restrict__ rho,
    float* __restrict__ grad_vp,
    float* __restrict__ grad_rho,
    SGradParam grad_ctx,
    SolverContext solver
)
{
    A13_WAVE3D_CELL(solver, ix, iy, iz, b);
    // Image the PHYSICAL box only: EdgePadding.backward crops the pad.
    if (a13_grad_box<Order>(solver).outside(ix, iy, iz)) return;
    calculate_grad_cell<Order>(ix, iy, iz, b, fvx_now, fvy_now, fvz_now, fp_prev, adj, vp, rho,
                               grad_vp, grad_rho, grad_ctx, solver);
}

using calculate_grad_kernel_fn = void (*)(const float*, const float*, const float*, const float*,
    A13WavefieldPointer, const float*, const float*, float*, float*, SGradParam, SolverContext);
SWEEP_BY_ORDER_DECL(calculate_grad_kernel_fn, calculate_grad_kernel_by_order);

// backward_bs's imaging on the frame of the physical box around the nopml
// box, into the K / D accumulators (acoustic1st2d's a1_grad_rim_kernel).
template<int Order>
__global__ void a13_grad_rim_kernel(
    A13Frame frame,
    const float* __restrict__ fvx_now,
    const float* __restrict__ fvy_now,
    const float* __restrict__ fvz_now,
    const float* __restrict__ fp_prev,
    A13WavefieldPointer adj,
    float* __restrict__ acc_k,
    float* __restrict__ acc_d,
    SGradParam grad_ctx,
    SolverContext solver
)
{
    A13_FRAME_CELL(frame, ix, iy, iz, b);
    if (a13_halo_box<Order>(solver).outside(ix, iy, iz)) return;
    const long long spatial_size = (long long)solver.nx * solver.ny * solver.nz;
    const long long idx = ((long long)iz * solver.ny + iy) * solver.nx + ix;
    const long long off = b * spatial_size;
    auto a = adj.offset(b, spatial_size);
    float lp_div, lv_dp;
    a13_image_terms<Order, CellPath::Any>(ix, iy, iz, off, idx, fvx_now, fvy_now, fvz_now, fp_prev,
                                          a, grad_ctx, solver, lp_div, lv_dp);
    acc_k[off + idx] -= lp_div;
    acc_d[off + idx] -= lv_dp;
}

using a13_grad_rim_kernel_fn = void (*)(A13Frame, const float*, const float*, const float*,
    const float*, A13WavefieldPointer, float*, float*, SGradParam, SolverContext);
SWEEP_BY_ORDER_DECL(a13_grad_rim_kernel_fn, a13_grad_rim_kernel_by_order);

// acc_k / acc_d -> grad_vp / grad_rho on the physical box.
static __global__ void a13_grad_from_acc_kernel(
    A13Frame frame,
    const float* __restrict__ acc_k,
    const float* __restrict__ acc_d,
    const float* __restrict__ vp,
    const float* __restrict__ rho,
    float* __restrict__ grad_vp,
    float* __restrict__ grad_rho,
    SolverContext solver
)
{
    A13_FRAME_CELL(frame, ix, iy, iz, b);
    const long long u = b * (long long)solver.nx * solver.ny * solver.nz
                      + ((long long)iz * solver.ny + iy) * solver.nx + ix;
    const float gk = solver.dt * acc_k[u];
    const float gi = solver.dt * acc_d[u];
    const float vp_v = vp[u], rho_v = rho[u];
    grad_vp[u]  += 2.f * rho_v * vp_v * gk;
    grad_rho[u] += vp_v * vp_v * gk - gi / (rho_v * rho_v);
}

#define LAUNCH_A13_ADJOINT_P_TO_V_Q(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(acoustic1st3d::adjoint_pressure_to_vel_q_kernel_by_order, order, grid, block, __VA_ARGS__)
#define LAUNCH_A13_GRAD_RIM(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(acoustic1st3d::a13_grad_rim_kernel_by_order, order, grid, block, __VA_ARGS__)
#define LAUNCH_A13_ADJOINT_P_TO_V(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(acoustic1st3d::adjoint_pressure_to_vel_kernel_by_order, order, grid, block, __VA_ARGS__)
#define LAUNCH_A13_ADJOINT_V_TO_P(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(acoustic1st3d::adjoint_vel_to_pressure_kernel_by_order, order, grid, block, __VA_ARGS__)
#define LAUNCH_A13_CALC_GRAD(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(acoustic1st3d::calculate_grad_kernel_by_order, order, grid, block, __VA_ARGS__)


// Field index (Python order) -> pointer, for source / receiver loops; the
// CPML memory fields are not addressable.
inline float* a13_field_ptr(const A13WavefieldPointer& wf, int field_index)
{
    switch (field_index) {
        case 0: return wf.p;
        case 1: return wf.vx;
        case 2: return wf.vy;
        case 3: return wf.vz;
        default: return nullptr;
    }
}

}  // namespace acoustic1st3d
