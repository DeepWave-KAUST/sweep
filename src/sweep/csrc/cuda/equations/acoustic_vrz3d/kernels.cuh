#pragma once
#include "../../launch/by_order.cuh"
#include "../../launch/cell_path.h"
#include "../../launch/launch.h"   // SWEEP_LAUNCH
#include <cuda.h>
#include <cuda_runtime.h>

#include "../../common/acoustic.h"
#include "../../common/context.h"
#include "../../common/acoustic_vrz_fused.cuh"
#include "../../operators/gradient.cuh"
#include "../../operators/laplace.cuh"

#if defined(SWEEP_HOST_CORE)
// The host row launchers' unit-stride copy of the gradient parameters
// (kernels.cu, forward_split.cu).  gradient<> steps x by the run-time
// grad_ctx.sx, which every driver of this equation sets to 1 (GradParam{1, nx, nx * ny, ...}).  A
// stride the compiler cannot see turns the x taps of a row into strided
// element loads, so the cells get a copy with sx = 1 written in (ix * 1 ==
// ix * sx: the same indices); a launcher whose grad_ctx.sx is not 1 hands
// launch_rows an empty span, and every cell runs through the kernel.
inline GradParam vrz3d_unit_sx(GradParam g)
{
    g.sx = 1;
    return g;
}
#endif

// Defined in kernels.cu.
__global__ void build_kappa_lambda_vrz3d(
    const float* __restrict__ lambda_now,
    const float* __restrict__ vp,
    const float* __restrict__ z,
    float* __restrict__ kappa_lambda,
    SolverContext solver
);

template<int Order>
__global__ void build_vrz_grad_fields_3d(
    const float* __restrict__ f_u_now,
    const float* __restrict__ lambda_now,
    const float* __restrict__ vp,
    const float* __restrict__ z,
    float* __restrict__ c_x, float* __restrict__ c_y, float* __restrict__ c_z,
    float* __restrict__ e_x, float* __restrict__ e_y, float* __restrict__ e_z,
    GradParam grad_ctx,
    SolverContext solver
);

template<int Order>
__global__ void build_vrz_adjoint_fields_3d(
    const float* __restrict__ lambda_now,
    const float* __restrict__ vp,
    const float* __restrict__ z,
    const float* __restrict__ inv_z,
    float* __restrict__ aq0, float* __restrict__ aqx,
    float* __restrict__ aqy, float* __restrict__ aqz,
    GradParam grad_ctx,
    SolverContext solver
);

template<int Order>
__global__ void acoustic_vrz3nd_adjoint(
    AcousticWavefieldPointer wf,
    const float* __restrict__ vp,
    const float* __restrict__ z,
    const float* __restrict__ inv_z,
    const float* __restrict__ aq0,
    const float* __restrict__ aqx,
    const float* __restrict__ aqy,
    const float* __restrict__ aqz,
    LaplaceParam lap_ctx,
    GradParam grad_ctx,
    GradParam grad_ctx_x,
    GradParam grad_ctx_y,
    GradParam grad_ctx_z,
    AcousticCPMLPointer cpml,
    SolverContext solver
);

template<int Order>
__global__ void calculate_grad_vrz3d(
    const float* __restrict__ f_u_now,
    const float* __restrict__ lambda_now,
    const float* __restrict__ p_tt,       // U_{it+1} − 2U_it + U_{it−1}, or nullptr
    const float* __restrict__ p_prev,     // used when p_tt == nullptr
    const float* __restrict__ p_next,
    const float* __restrict__ c_x, const float* __restrict__ c_y, const float* __restrict__ c_z,
    const float* __restrict__ e_x, const float* __restrict__ e_y, const float* __restrict__ e_z,
    const float* __restrict__ vp,
    const float* __restrict__ z,
    const float* __restrict__ inv_z,
    float* __restrict__ grad_vp,
    float* __restrict__ grad_z,
    GradParam grad_ctx,
    LaplaceParam lap_ctx,
    SolverContext solver
);

#define ACOUSTIC_VRZ3D_ADJOINT(order, grid, block, ...)                                     \
    do {                                                                                    \
        if      ((order) == 2) SWEEP_LAUNCH((acoustic_vrz3nd_adjoint<2>), grid, block, __VA_ARGS__);    \
        else if ((order) == 4) SWEEP_LAUNCH((acoustic_vrz3nd_adjoint<4>), grid, block, __VA_ARGS__);    \
        else if ((order) == 6) SWEEP_LAUNCH((acoustic_vrz3nd_adjoint<6>), grid, block, __VA_ARGS__);    \
        else if ((order) == 8) SWEEP_LAUNCH((acoustic_vrz3nd_adjoint<8>), grid, block, __VA_ARGS__);    \
        else                   SWEEP_LAUNCH((acoustic_vrz3nd_adjoint<-1>), grid, block, __VA_ARGS__);   \
    } while (0)

#define BUILD_VRZ_ADJOINT_FIELDS_3D(order, grid, block, ...)                                \
    do {                                                                                    \
        if      ((order) == 2) SWEEP_LAUNCH((build_vrz_adjoint_fields_3d<2>), grid, block, __VA_ARGS__);\
        else if ((order) == 4) SWEEP_LAUNCH((build_vrz_adjoint_fields_3d<4>), grid, block, __VA_ARGS__);\
        else if ((order) == 6) SWEEP_LAUNCH((build_vrz_adjoint_fields_3d<6>), grid, block, __VA_ARGS__);\
        else if ((order) == 8) SWEEP_LAUNCH((build_vrz_adjoint_fields_3d<8>), grid, block, __VA_ARGS__);\
        else                   SWEEP_LAUNCH((build_vrz_adjoint_fields_3d<-1>), grid, block, __VA_ARGS__);\
    } while (0)

#define BUILD_VRZ_GRAD_FIELDS_3D(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(build_vrz_grad_fields_3d_by_order, order, grid, block, __VA_ARGS__)

#define CALCULATE_GRAD_VRZ3D(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(calculate_grad_vrz3d_by_order, order, grid, block, __VA_ARGS__)

template<int Order>
__device__ inline void vrz3d_index(
    SolverContext solver,
    int& ix,
    int& iy,
    int& iz,
    int& b
) {
    // ``solver.x_base`` (default 0) offsets the ranged phase-split launch used
    // by the DD comm/compute overlap forward; every legacy launch leaves it 0,
    // so ix is unchanged there.  Paired with ``solver.x_end()`` in
    // vrz3d_interior (the ranged upper bound).
    ix = blockIdx.x * blockDim.x + threadIdx.x + solver.x_base;
    iy = blockIdx.y * blockDim.y + threadIdx.y;
    int iz_global = blockIdx.z * blockDim.z + threadIdx.z;
    b = iz_global / solver.nz;
    iz = iz_global % solver.nz;
}

// GridBounds overload: used by the gradient accessors, which are inlined once
// per stencil tap.  The SolverContext version below stays for the kernel-level
// callers (one call per thread, not per tap).
template<int Order>
__device__ __forceinline__ bool vrz3d_interior(GridBounds solver, int ix, int iy, int iz, int b)
{
    if (b >= solver.B || ix >= solver.x_end || iy >= solver.ny || iz >= solver.nz)
        return false;
    constexpr bool is_runtime = (Order == -1);
    constexpr int m_static = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : m_static;
    return ix >= halo && ix < solver.nx - halo
        && iy >= halo && iy < solver.ny - halo
        && iz >= halo && iz < solver.nz - halo;
}

template<int Order>
__device__ inline bool vrz3d_interior(SolverContext solver, int ix, int iy, int iz, int b)
{
    // ``solver.x_end()`` (default nx) bounds the ranged phase-split launch; the
    // stencil-halo / physical-extent check below still uses the true nx-halo.
    if (b >= solver.B || ix >= solver.x_end() || iy >= solver.ny || iz >= solver.nz)
        return false;

    constexpr bool is_runtime = (Order == -1);
    constexpr int m_static = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : m_static;

    return ix >= halo && ix < solver.nx - halo
        && iy >= halo && iy < solver.ny - halo
        && iz >= halo && iz < solver.nz - halo;
}

template<int Order, int Direction>
__device__ __forceinline__ bool vrz3d_grad_product_interior(
    GridBounds solver,
    int ix,
    int iy,
    int iz
) {
    constexpr bool is_runtime = (Order == -1);
    constexpr int m_static = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : m_static;

    return ix >= halo && ix < solver.nx - halo
        && iy >= halo && iy < solver.ny - halo
        && iz >= halo && iz < solver.nz - halo
        && ix >= solver.phys_x0() && ix < solver.phys_x1()
        && iy >= solver.phys_y0() && iy < solver.phys_y1()
        && iz >= solver.phys_z0() && iz < solver.phys_z1();
}

#if 0
// Old fused path retained for comparison. It computes d/dx_i(q * d_i p),
// and the caller subtracted q * lap(p) to recover grad(q) * grad(p).
template<int Order, int Direction>
__device__ __forceinline__ float vrz3d_q_gradp(
    const float* __restrict__ q,
    const float* __restrict__ p,
    int ix,
    int iy,
    int iz,
    GradParam grad_ctx,
    SolverContext solver
) {
    if (!vrz3d_grad_product_interior<Order, Direction>(solver, ix, iy, iz))
        return 0.f;

    int idx = iz * solver.nx * solver.ny + iy * solver.nx + ix;
    return q[idx] * gradient<3, Order, Direction>(p, ix, iy, iz, grad_ctx);
}

template<int Order, int Direction>
struct VRZ3DGradientProductAccessor {
    const float* q;
    const float* p;
    int ix;
    int iy;
    int iz;
    int sx;
    int sy;
    int sz;
    GradParam grad_ctx;
    GridBounds solver;          // not SolverContext: this is inlined per tap

    __device__ __forceinline__
    float operator()(int offset) const
    {
        return vrz3d_q_gradp<Order, Direction>(
            q,
            p,
            ix + offset * sx,
            iy + offset * sy,
            iz + offset * sz,
            grad_ctx,
            solver
        );
    }
};

template<int Order, int Direction>
__device__ __forceinline__ float vrz3d_grad_q_gradp(
    const float* __restrict__ q,
    const float* __restrict__ p,
    int ix,
    int iy,
    int iz,
    GradParam grad_ctx,
    SolverContext solver
) {
    int sx = 0, sy = 0, sz = 0;
    float h = 1.f;

    if constexpr (Direction & X) {
        sx = 1;
        h = grad_ctx.dx;
    } else if constexpr (Direction & Y) {
        sy = 1;
        h = grad_ctx.dy;
    } else {
        sz = 1;
        h = grad_ctx.dz;
    }

    return centered_gradient_stencil<Order>(
        VRZ3DGradientProductAccessor<Order, Direction>{
            q, p, ix, iy, iz, sx, sy, sz, grad_ctx, solver.bounds()
        },
        solver.M,
        grad_ctx.coeff,
        h
    );
}
#endif

template<int Order, int Direction>
__device__ __forceinline__ float vrz3d_grad_q_gradp(
    const float* __restrict__ q,
    const float* __restrict__ p,
    int ix,
    int iy,
    int iz,
    GradParam grad_ctx,
    SolverContext solver
) {
    if (!vrz3d_grad_product_interior<Order, Direction>(solver, ix, iy, iz))
        return 0.f;

    float dq = gradient<3, Order, Direction>(q, ix, iy, iz, grad_ctx);
    float dp = gradient<3, Order, Direction>(p, ix, iy, iz, grad_ctx);
    return dq * dp;
}

// Forward step and boundary-saving reconstruction (forward_split.cu): an
// interior launch plus a per-axis CPML launch over the slabs around it, every
// order (orders above 8 through the runtime-order instantiation).
void launch_acoustic_vrz3d_forward(
    int order, AcousticWavefieldPointer wf,
    const float* vp, const float* z, const float* inv_z,
    LaplaceParam lap_ctx, GradParam grad_ctx,
    GradParam grad_ctx_x, GradParam grad_ctx_y, GradParam grad_ctx_z,
    AcousticCPMLPointer cpml, SolverContext ctx);
void launch_acoustic_vrz3d_nopml(
    int order, AcousticWavefieldPointer wf,
    const float* vp, const float* z, const float* inv_z,
    LaplaceParam lap_ctx, GradParam grad_ctx, SolverContext ctx);

// The indices of one cell, as the kernels decode them, handed to a _cell body
// (launch/cell_path.h) in one by-value struct rather than as four int
// parameters (as elastic_tti_sg3d's CellIndex3): nvcc puts a compare's
// operands in a canonical order by kind, and a bare int parameter ranks below
// a load, so a test on it is emitted with its operands swapped; a field of a
// by-value struct ranks like the kernel's own decoded index, and the split
// kernel keeps its SASS (docs/dev/host_core.md rule 7).  On the host it is
// free.  Used by every split kernel of this equation (forward_split.cu,
// adjoint_split.cu and the gradient kernels below).
struct Vrz3dCellIndex {
    int ix, iy, iz, b;
};

// Reverse-mode buffers for the exact discrete-adjoint gradient (3-D):
//   c_d = λ·vp·∂_d p ,   e_d = λ·vp²·z·∂_d p   (d = x, y, z)
// One cell of build_vrz_grad_fields_3d: everything after the kernel's guards.
// Straight-line, so every path is the same code; the host's interior box is
// the guard's own (kernels.cu).
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void build_vrz_grad_fields_3d_cell(
    Vrz3dCellIndex cell,
    const float* __restrict__ f_u_now,
    const float* __restrict__ lambda_now,
    const float* __restrict__ vp,
    const float* __restrict__ z,
    float* __restrict__ c_x, float* __restrict__ c_y, float* __restrict__ c_z,
    float* __restrict__ e_x, float* __restrict__ e_y, float* __restrict__ e_z,
    const GradParam& grad_ctx,
    const SolverContext& solver
) {
    const int ix = cell.ix, iy = cell.iy, iz = cell.iz, b = cell.b;

    int spatial_size = solver.nx * solver.ny * solver.nz;
    int idx = iz * solver.nx * solver.ny + iy * solver.nx + ix;
    int gidx = b * spatial_size + idx;

    const float* p_b = f_u_now + b * spatial_size;
    const float* lam_b = lambda_now + b * spatial_size;
    const float* vp_b = vp + b * spatial_size;
    const float* z_b = z + b * spatial_size;

    float dpdx = gradient<3, Order, X>(p_b, ix, iy, iz, grad_ctx);
    float dpdy = gradient<3, Order, Y>(p_b, ix, iy, iz, grad_ctx);
    float dpdz = gradient<3, Order, Z>(p_b, ix, iy, iz, grad_ctx);
    float v = vp_b[idx];
    float lam = lam_b[idx] * (solver.dt * solver.dt);   // dt²·λ (calculate_grad_vrz3d_cell)
    float lam_v = lam * v;
    float lam_v2z = lam * v * v * z_b[idx];

    c_x[gidx] = lam_v * dpdx;
    c_y[gidx] = lam_v * dpdy;
    c_z[gidx] = lam_v * dpdz;
    e_x[gidx] = lam_v2z * dpdx;
    e_y[gidx] = lam_v2z * dpdy;
    e_z[gidx] = lam_v2z * dpdz;
}

template<int Order>
__global__ void build_vrz_grad_fields_3d(
    const float* __restrict__ f_u_now,
    const float* __restrict__ lambda_now,
    const float* __restrict__ vp,
    const float* __restrict__ z,
    float* __restrict__ c_x, float* __restrict__ c_y, float* __restrict__ c_z,
    float* __restrict__ e_x, float* __restrict__ e_y, float* __restrict__ e_z,
    GradParam grad_ctx,
    SolverContext solver
) {
    int ix, iy, iz, b;
    vrz3d_index<Order>(solver, ix, iy, iz, b);
    if (!vrz3d_interior<Order>(solver, ix, iy, iz, b)) return;

    build_vrz_grad_fields_3d_cell<Order>(Vrz3dCellIndex{ix, iy, iz, b}, f_u_now, lambda_now, vp, z,
                                         c_x, c_y, c_z, e_x, e_y, e_z, grad_ctx, solver);
}

using build_vrz_grad_fields_3d_fn = void (*)(const float*, const float*, const float*,
    const float*, float*, float*, float*, float*, float*, float*, GradParam,
    SolverContext);
SWEEP_BY_ORDER_DECL(build_vrz_grad_fields_3d_fn, build_vrz_grad_fields_3d_by_order);

// Pre-multiply λ by the model-only adjoint coefficients (race-free split):
//   aq0 = b·κ·λ = vp²·λ ,  aq_d = (∂_d b·κ)·λ   (d = x, y, z)
template<int Order>
__global__ void build_vrz_adjoint_fields_3d(
    const float* __restrict__ lambda_now,
    const float* __restrict__ vp,
    const float* __restrict__ z,
    const float* __restrict__ inv_z,
    float* __restrict__ aq0, float* __restrict__ aqx,
    float* __restrict__ aqy, float* __restrict__ aqz,
    GradParam grad_ctx,
    SolverContext solver
) {
    int ix, iy, iz, b;
    vrz3d_index<Order>(solver, ix, iy, iz, b);
    if (!vrz3d_interior<Order>(solver, ix, iy, iz, b)) return;

    int spatial_size = solver.nx * solver.ny * solver.nz;
    int idx = iz * solver.nx * solver.ny + iy * solver.nx + ix;
    int gidx = b * spatial_size + idx;

    const float* vp_b = vp + b * spatial_size;
    const float* z_b = z + b * spatial_size;
    const float* inv_z_b = inv_z + b * spatial_size;
    const float* lam_b = lambda_now + b * spatial_size;

    float dvpdx = gradient<3, Order, X>(vp_b, ix, iy, iz, grad_ctx);
    float dvpdy = gradient<3, Order, Y>(vp_b, ix, iy, iz, grad_ctx);
    float dvpdz = gradient<3, Order, Z>(vp_b, ix, iy, iz, grad_ctx);
    float z1x = gradient<3, Order, X>(inv_z_b, ix, iy, iz, grad_ctx);
    float z1y = gradient<3, Order, Y>(inv_z_b, ix, iy, iz, grad_ctx);
    float z1z = gradient<3, Order, Z>(inv_z_b, ix, iy, iz, grad_ctx);
    float v = vp_b[idx];
    float inv_z0 = inv_z_b[idx];
    float kappa = v * z_b[idx];
    float dbdx = dvpdx * inv_z0 + v * z1x;
    float dbdy = dvpdy * inv_z0 + v * z1y;
    float dbdz = dvpdz * inv_z0 + v * z1z;
    float lam = lam_b[idx];

    aq0[gidx] = v * v * lam;
    aqx[gidx] = dbdx * kappa * lam;
    aqy[gidx] = dbdy * kappa * lam;
    aqz[gidx] = dbdz * kappa * lam;
}

// Proper adjoint propagation (3-D): transpose Aᵀλ of the forward interior
//   A u = κ·(b·∇²u + ∂ₓb·∂ₓu + ∂_yb·∂_yu + ∂_zb·∂_zu) is
//   Aᵀλ = ∇²(vp²λ) − ∂ₓ((κ∂ₓb)λ) − ∂_y((κ∂_yb)λ) − ∂_z((κ∂_zb)λ),
// applied to the pre-multiplied buffers from build_vrz_adjoint_fields_3d.
// PML branch keeps the forward formulation (as in acoustic / 2-D VRZ).
template<int Order>
__global__ void acoustic_vrz3nd_adjoint(
    AcousticWavefieldPointer wf,
    const float* __restrict__ vp,
    const float* __restrict__ z,
    const float* __restrict__ inv_z,
    const float* __restrict__ aq0,
    const float* __restrict__ aqx,
    const float* __restrict__ aqy,
    const float* __restrict__ aqz,
    LaplaceParam lap_ctx,
    GradParam grad_ctx,
    GradParam grad_ctx_x,
    GradParam grad_ctx_y,
    GradParam grad_ctx_z,
    AcousticCPMLPointer cpml,
    SolverContext solver
) {
    int ix, iy, iz, b;
    vrz3d_index<Order>(solver, ix, iy, iz, b);
    if (!vrz3d_interior<Order>(solver, ix, iy, iz, b)) return;

    int spatial_size = solver.nx * solver.ny * solver.nz;
    int idx = iz * solver.nx * solver.ny + iy * solver.nx + ix;

    constexpr bool is_runtime = (Order == -1);
    constexpr int m_static = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : m_static;

    auto f = wf.offset(b, spatial_size);

    bool in_pml = solver.in_pml_3d(ix, iy, iz, halo);

    if (!in_pml) {
        const float* aq0_b = aq0 + b * spatial_size;
        const float* aqx_b = aqx + b * spatial_size;
        const float* aqy_b = aqy + b * spatial_size;
        const float* aqz_b = aqz + b * spatial_size;
        float lap_x = laplace_diff<3, Order, X>(aq0_b, ix, iy, iz, lap_ctx);
        float lap_y = laplace_diff<3, Order, Y>(aq0_b, ix, iy, iz, lap_ctx);
        float lap_z = laplace_diff<3, Order, Z>(aq0_b, ix, iy, iz, lap_ctx);
        float gx = gradient<3, Order, X>(aqx_b, ix, iy, iz, grad_ctx);
        float gy = gradient<3, Order, Y>(aqy_b, ix, iy, iz, grad_ctx);
        float gz = gradient<3, Order, Z>(aqz_b, ix, iy, iz, grad_ctx);
        float rhs = (lap_x + lap_y + lap_z) - gx - gy - gz;
        f.u_next[idx] = 2.0f * f.u_now[idx] - f.u_prev[idx] + solver.dt * solver.dt * rhs;
        return;
    }

    const float* vp_b = vp + b * spatial_size;
    const float* z_b = z + b * spatial_size;
    const float* inv_z_b = inv_z + b * spatial_size;

    float lap_x = laplace_diff<3, Order, X>(f.u_now, ix, iy, iz, lap_ctx);
    float lap_y = laplace_diff<3, Order, Y>(f.u_now, ix, iy, iz, lap_ctx);
    float lap_z = laplace_diff<3, Order, Z>(f.u_now, ix, iy, iz, lap_ctx);

    float dudx = gradient<3, Order, X>(f.u_now, ix, iy, iz, grad_ctx);
    float dudy = gradient<3, Order, Y>(f.u_now, ix, iy, iz, grad_ctx);
    float dudz = gradient<3, Order, Z>(f.u_now, ix, iy, iz, grad_ctx);

    float dvpdx = gradient<3, Order, X>(vp_b, ix, iy, iz, grad_ctx);
    float dvpdy = gradient<3, Order, Y>(vp_b, ix, iy, iz, grad_ctx);
    float dvpdz = gradient<3, Order, Z>(vp_b, ix, iy, iz, grad_ctx);
    float z1x = gradient<3, Order, X>(inv_z_b, ix, iy, iz, grad_ctx);
    float z1y = gradient<3, Order, Y>(inv_z_b, ix, iy, iz, grad_ctx);
    float z1z = gradient<3, Order, Z>(inv_z_b, ix, iy, iz, grad_ctx);

    float v = vp_b[idx];
    float inv_z0 = inv_z_b[idx];
    float beta = v * inv_z0;
    float kappa = v * z_b[idx];
    float dbdx = dvpdx * inv_z0 + v * z1x;
    float dbdy = dvpdy * inv_z0 + v * z1y;
    float dbdz = dvpdz * inv_z0 + v * z1z;

    float dpsixdx = gradient<3, Order, X>(f.psix, ix, iy, iz, grad_ctx);
    float dpsiydy = gradient<3, Order, Y>(f.psiy, ix, iy, iz, grad_ctx);
    float dpsizdz = gradient<3, Order, Z>(f.psiz, ix, iy, iz, grad_ctx);

    float daxdx = gradient<2, Order, X>(cpml.ax, ix, 0, 0, grad_ctx_x);
    float daydy = gradient<2, Order, X>(cpml.ay, iy, 0, 0, grad_ctx_y);
    float dazdz = gradient<2, Order, X>(cpml.az, iz, 0, 0, grad_ctx_z);

    float ax_ = cpml.ax[ix];
    float ay_ = cpml.ay[iy];
    float az_ = cpml.az[iz];
    float bx_ = cpml.bx[ix];
    float by_ = cpml.by[iy];
    float bz_ = cpml.bz[iz];

    float tmpx = ((1.0f + bx_) * lap_x + cpml.dbxdx[ix] * dudx)
               + daxdx * f.psix[idx] + ax_ * dpsixdx;
    float tmpy = ((1.0f + by_) * lap_y + cpml.dbydy[iy] * dudy)
               + daydy * f.psiy[idx] + ay_ * dpsiydy;
    float tmpz = ((1.0f + bz_) * lap_z + cpml.dbzdz[iz] * dudz)
               + dazdz * f.psiz[idx] + az_ * dpsizdz;

    float psixn = bx_ * dudx + ax_ * f.psix[idx];
    float psiyn = by_ * dudy + ay_ * f.psiy[idx];
    float psizn = bz_ * dudz + az_ * f.psiz[idx];
    float zetaxn = bx_ * tmpx + ax_ * f.zetax[idx];
    float zetayn = by_ * tmpy + ay_ * f.zetay[idx];
    float zetazn = bz_ * tmpz + az_ * f.zetaz[idx];

    float px = dudx + psixn;
    float py = dudy + psiyn;
    float pz = dudz + psizn;
    float w_sum = (1.0f + bx_) * tmpx + ax_ * f.zetax[idx]
                + (1.0f + by_) * tmpy + ay_ * f.zetay[idx]
                + (1.0f + bz_) * tmpz + az_ * f.zetaz[idx];

    float rhs = kappa * (beta * w_sum + dbdx * px + dbdy * py + dbdz * pz);

    // Race-free adjoint psi double-buffer: dpsi*d* above neighbour-reads psi
    // in this same launch, so the new psi must land in psi*n (caller pairs
    // with swap_pml()).  zeta is only ever read at idx — in-place is safe.
    (f.psixn ? f.psixn : f.psix)[idx] = psixn;
    (f.psiyn ? f.psiyn : f.psiy)[idx] = psiyn;
    (f.psizn ? f.psizn : f.psiz)[idx] = psizn;
    f.zetax[idx] = zetaxn;
    f.zetay[idx] = zetayn;
    f.zetaz[idx] = zetazn;
    f.u_next[idx] = 2.0f * f.u_now[idx] - f.u_prev[idx] + solver.dt * solver.dt * rhs;
}

// Exact discrete-adjoint gradient (3-D), reverse-mode transpose of the forward
//   rhs = vp²·∇²p + vp·(∇vp·∇p) + vp²·z·(∇(1/z)·∇p).  Mirrors calculate_grad_vrz2d.
// One cell of calculate_grad_vrz3d: everything after the kernel's guards
// (launch/cell_path.h).  The host's interior box is the guards' own (the
// physical box inside the halo guard, kernels.cu); optional input p_tt
// (slot 0: present = the stored second time difference, absent = three time
// levels).
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void calculate_grad_vrz3d_cell(
    Vrz3dCellIndex cell,
    const float* __restrict__ f_u_now,
    const float* __restrict__ lambda_now,
    const float* __restrict__ p_tt,
    const float* __restrict__ p_prev,
    const float* __restrict__ p_next,
    const float* __restrict__ c_x, const float* __restrict__ c_y, const float* __restrict__ c_z,
    const float* __restrict__ e_x, const float* __restrict__ e_y, const float* __restrict__ e_z,
    const float* __restrict__ vp,
    const float* __restrict__ z,
    const float* __restrict__ inv_z,
    float* __restrict__ grad_vp,
    float* __restrict__ grad_z,
    const GradParam& grad_ctx,
    const SolverContext& solver
) {
    const int ix = cell.ix, iy = cell.iy, iz = cell.iz, b = cell.b;

    int spatial_size = solver.nx * solver.ny * solver.nz;
    int idx = iz * solver.nx * solver.ny + iy * solver.nx + ix;
    int shift = b * spatial_size;

    const float* p_b = f_u_now + shift;
    const float* lambda_b = lambda_now + shift;
    const float* cx_b = c_x + shift;
    const float* cy_b = c_y + shift;
    const float* cz_b = c_z + shift;
    const float* ex_b = e_x + shift;
    const float* ey_b = e_y + shift;
    const float* ez_b = e_z + shift;
    const float* vp_b = vp + shift;
    const float* z_b = z + shift;
    const float* inv_z_b = inv_z + shift;
    float* grad_vp_b = grad_vp + shift;
    float* grad_z_b = grad_z + shift;

    // 2·v·λ·∇²p is replaced through the forward identity (same operators as
    // the forward kernel, so exact in the interior up to rounding):
    //   U_{it+1} − 2U_it + U_{it−1} = dt²·κ·(β·∇²p + ∇b·∇p)   (+ S at source cells)
    //   => 2vλ∇²p = 2λ·p_tt/(dt²·v) − 2λ·∇p·∇vp − 2vzλ·∇p·∇(1/z)
    // so grad_vp takes NO second spatial derivative of the stored /
    // reconstructed field.  Source term removed by vrz3d_utt_source_correction.
    float ptt = optional_output<Path>(p_tt)
        ? p_tt[shift + idx]
        : (p_next[shift + idx] - 2.0f * p_b[idx] + p_prev[shift + idx]);

    float dpdx = gradient<3, Order, X>(p_b, ix, iy, iz, grad_ctx);
    float dpdy = gradient<3, Order, Y>(p_b, ix, iy, iz, grad_ctx);
    float dpdz = gradient<3, Order, Z>(p_b, ix, iy, iz, grad_ctx);

    float dvpdx = gradient<3, Order, X>(vp_b, ix, iy, iz, grad_ctx);
    float dvpdy = gradient<3, Order, Y>(vp_b, ix, iy, iz, grad_ctx);
    float dvpdz = gradient<3, Order, Z>(vp_b, ix, iy, iz, grad_ctx);
    float z1x = gradient<3, Order, X>(inv_z_b, ix, iy, iz, grad_ctx);
    float z1y = gradient<3, Order, Y>(inv_z_b, ix, iy, iz, grad_ctx);
    float z1z = gradient<3, Order, Z>(inv_z_b, ix, iy, iz, grad_ctx);

    float div_c = gradient<3, Order, X>(cx_b, ix, iy, iz, grad_ctx)
                + gradient<3, Order, Y>(cy_b, ix, iy, iz, grad_ctx)
                + gradient<3, Order, Z>(cz_b, ix, iy, iz, grad_ctx);
    float div_e = gradient<3, Order, X>(ex_b, ix, iy, iz, grad_ctx)
                + gradient<3, Order, Y>(ey_b, ix, iy, iz, grad_ctx)
                + gradient<3, Order, Z>(ez_b, ix, iy, iz, grad_ctx);

    float v = vp_b[idx];
    float inv_z0 = inv_z_b[idx];
    float lam = lambda_b[idx];

    float dp_dvp   = dpdx * dvpdx + dpdy * dvpdy + dpdz * dvpdz;
    float dp_dinvz = dpdx * z1x  + dpdy * z1y  + dpdz * z1z;

    float dt2 = solver.dt * solver.dt;
    float lam_dt2 = lam * dt2;                      // c and e carry dt² already
    // grad_vp += −dt²·[2λ·p_tt/(dt²·v) − λ·∇p·∇vp − ∇·(λ·vp·∇p)]
    grad_vp_b[idx] += -2.0f * lam * ptt / v + (lam_dt2 * dp_dvp + div_c);
    float g_z  = lam_dt2 * v * v * dp_dinvz
               + div_e * inv_z0 * inv_z0;
    grad_z_b[idx]  += -g_z;
}

template<int Order>
__global__ void calculate_grad_vrz3d(
    const float* __restrict__ f_u_now,
    const float* __restrict__ lambda_now,
    const float* __restrict__ p_tt,       // U_{it+1} − 2U_it + U_{it−1}, or nullptr
    const float* __restrict__ p_prev,     // used when p_tt == nullptr
    const float* __restrict__ p_next,
    const float* __restrict__ c_x, const float* __restrict__ c_y, const float* __restrict__ c_z,
    const float* __restrict__ e_x, const float* __restrict__ e_y, const float* __restrict__ e_z,
    const float* __restrict__ vp,
    const float* __restrict__ z,
    const float* __restrict__ inv_z,
    float* __restrict__ grad_vp,
    float* __restrict__ grad_z,
    GradParam grad_ctx,
    LaplaceParam lap_ctx,
    SolverContext solver
) {
    int ix, iy, iz, b;
    vrz3d_index<Order>(solver, ix, iy, iz, b);
    if (!vrz3d_interior<Order>(solver, ix, iy, iz, b)) return;

    // Image the PHYSICAL box only.  ``EdgePadding.backward`` crops the pad
    // gradients on the way back to the model, so everything this kernel writes
    // in the PML shell, the sigma=0 buffer and the stencil halo is read,
    // multiplied and accumulated for nothing, once per time step -- 43% of the
    // threads on a production-size 3-D grid (stepped vs
    // physical cells).  The 2-D twin and acoustic3d have had this guard; the 3-D VRZ
    // kernels did not.  The bounds are CUT-AWARE: on a DD cut face phys_x0()
    // collapses to the halo, so cut-adjacent cells are still imaged.
    if (ix < solver.phys_x0() || ix >= solver.phys_x1() ||
        iy < solver.phys_y0() || iy >= solver.phys_y1() ||
        iz < solver.phys_z0() || iz >= solver.phys_z1()) return;

    calculate_grad_vrz3d_cell<Order>(Vrz3dCellIndex{ix, iy, iz, b}, f_u_now, lambda_now, p_tt,
                                     p_prev, p_next, c_x, c_y, c_z, e_x, e_y, e_z, vp, z, inv_z,
                                     grad_vp, grad_z, grad_ctx, solver);
}

using calculate_grad_vrz3d_fn = void (*)(const float*, const float*, const float*,
    const float*, const float*, const float*, const float*, const float*, const float*,
    const float*, const float*, const float*, const float*, const float*, float*,
    float*, GradParam, LaplaceParam, SolverContext);
SWEEP_BY_ORDER_DECL(calculate_grad_vrz3d_fn, calculate_grad_vrz3d_by_order);

// ===========================================================================
// Fused backward kernels (3-D). Same functor recompute-at-tap approach as the
// 2-D fused kernels, bit-exact (mod fast-math FMA) with the split prepare+apply
// path.  Time-invariant coefficients (vp², ∂_d b·κ) precomputed once.
// ===========================================================================

template<int Order>
__global__ void build_vrz_adjoint_coeffs_3d(
    const float* __restrict__ vp,
    const float* __restrict__ z,
    const float* __restrict__ inv_z,
    float* __restrict__ C0, float* __restrict__ Cx,
    float* __restrict__ Cy, float* __restrict__ Cz,
    GradParam grad_ctx,
    SolverContext solver
) {
    int ix, iy, iz, b;
    vrz3d_index<Order>(solver, ix, iy, iz, b);
    if (!vrz3d_interior<Order>(solver, ix, iy, iz, b)) return;

    int spatial_size = solver.nx * solver.ny * solver.nz;
    int idx = iz * solver.nx * solver.ny + iy * solver.nx + ix;
    int gidx = b * spatial_size + idx;

    const float* vp_b = vp + b * spatial_size;
    const float* z_b = z + b * spatial_size;
    const float* inv_z_b = inv_z + b * spatial_size;

    float dvpdx = gradient<3, Order, X>(vp_b, ix, iy, iz, grad_ctx);
    float dvpdy = gradient<3, Order, Y>(vp_b, ix, iy, iz, grad_ctx);
    float dvpdz = gradient<3, Order, Z>(vp_b, ix, iy, iz, grad_ctx);
    float z1x = gradient<3, Order, X>(inv_z_b, ix, iy, iz, grad_ctx);
    float z1y = gradient<3, Order, Y>(inv_z_b, ix, iy, iz, grad_ctx);
    float z1z = gradient<3, Order, Z>(inv_z_b, ix, iy, iz, grad_ctx);
    float v = vp_b[idx];
    float inv_z0 = inv_z_b[idx];
    float kappa = v * z_b[idx];
    float dbdx = dvpdx * inv_z0 + v * z1x;
    float dbdy = dvpdy * inv_z0 + v * z1y;
    float dbdz = dvpdz * inv_z0 + v * z1z;

    C0[gidx] = v * v;
    Cx[gidx] = dbdx * kappa;
    Cy[gidx] = dbdy * kappa;
    Cz[gidx] = dbdz * kappa;
}

using build_vrz_adjoint_coeffs_3d_fn = void (*)(const float*, const float*,
    const float*, float*, float*, float*, float*, GradParam, SolverContext);
SWEEP_BY_ORDER_DECL(build_vrz_adjoint_coeffs_3d_fn, build_vrz_adjoint_coeffs_3d_by_order);



// Accessor recomputing c_d = λ·vp·∂_d p (UseE=false) or e_d = λ·vp²·z·∂_d p
// (UseE=true) at stencil tap `off` along Dir, matching build_vrz_grad_fields_3d.
// On an interior Path (launch/cell_path.h) every tap passes the tap test --
// the host's box (kernels.cu) keeps the taps inside the halo box and short of
// x_end() -- so the test is gone; on Any it is the kernel's own.
template<int Order, int Dir, bool UseE, CellPath Path = CellPath::Any>
struct VrzGradAccessor3D {
    const float* __restrict__ p;
    const float* __restrict__ lam;
    const float* __restrict__ vp;
    const float* __restrict__ z;
    int ix, iy, iz, b;
    GridBounds solver;          // not SolverContext: this is inlined per tap
    GradParam grad_ctx;
    float dt2;                  // λ is taken times dt² (calculate_grad_vrz3d_cell)

    __device__ __forceinline__ float operator()(int off) const
    {
        int jx = ix, jy = iy, jz = iz;
        if constexpr (Dir & X) jx = ix + off;
        else if constexpr (Dir & Y) jy = iy + off;
        else jz = iz + off;
        if constexpr (!interior_path<Path>) {
            if (!vrz3d_interior<Order>(solver, jx, jy, jz, b))
                return 0.f;
        }
        int j = jz * solver.nx * solver.ny + jy * solver.nx + jx;
        float dpd = gradient<3, Order, Dir>(p, jx, jy, jz, grad_ctx);
        float lam_j = lam[j] * dt2;
        float v_j = vp[j];
        if constexpr (UseE) {
            float lam_v2z = ((lam_j * v_j) * v_j) * z[j];
            return lam_v2z * dpd;
        } else {
            float lam_v = lam_j * v_j;
            return lam_v * dpd;
        }
    }
};

// One cell of calculate_grad_vrz3d_fused: everything after the kernel's
// guards (launch/cell_path.h).  The host's interior box (kernels.cu) is the
// guards' own, cut further so that no tap of the six VrzGradAccessor3D
// stencils fails the accessor's tap test; optional input p_tt (slot 0, as
// calculate_grad_vrz3d_cell).
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void calculate_grad_vrz3d_fused_cell(
    Vrz3dCellIndex cell,
    const float* __restrict__ f_u_now,
    const float* __restrict__ lambda_now,
    const float* __restrict__ p_tt,
    const float* __restrict__ p_prev,
    const float* __restrict__ p_next,
    const float* __restrict__ vp,
    const float* __restrict__ z,
    const float* __restrict__ inv_z,
    float* __restrict__ grad_vp,
    float* __restrict__ grad_z,
    const GradParam& grad_ctx,
    const SolverContext& solver
) {
    const int ix = cell.ix, iy = cell.iy, iz = cell.iz, b = cell.b;

    int spatial_size = solver.nx * solver.ny * solver.nz;
    int idx = iz * solver.nx * solver.ny + iy * solver.nx + ix;
    int shift = b * spatial_size;

    const float* p_b = f_u_now + shift;
    const float* lambda_b = lambda_now + shift;
    const float* vp_b = vp + shift;
    const float* z_b = z + shift;
    const float* inv_z_b = inv_z + shift;
    float* grad_vp_b = grad_vp + shift;
    float* grad_z_b = grad_z + shift;

    // 2·v·λ·∇²p is replaced through the forward identity (same operators as
    // the forward kernel, so exact in the interior up to rounding):
    //   U_{it+1} − 2U_it + U_{it−1} = dt²·κ·(β·∇²p + ∇b·∇p)   (+ S at source cells)
    //   => 2vλ∇²p = 2λ·p_tt/(dt²·v) − 2λ·∇p·∇vp − 2vzλ·∇p·∇(1/z)
    // so grad_vp takes NO second spatial derivative of the stored /
    // reconstructed field.  Source term removed by vrz3d_utt_source_correction.
    float ptt = optional_output<Path>(p_tt)
        ? p_tt[shift + idx]
        : (p_next[shift + idx] - 2.0f * p_b[idx] + p_prev[shift + idx]);

    float dpdx = gradient<3, Order, X>(p_b, ix, iy, iz, grad_ctx);
    float dpdy = gradient<3, Order, Y>(p_b, ix, iy, iz, grad_ctx);
    float dpdz = gradient<3, Order, Z>(p_b, ix, iy, iz, grad_ctx);

    float dvpdx = gradient<3, Order, X>(vp_b, ix, iy, iz, grad_ctx);
    float dvpdy = gradient<3, Order, Y>(vp_b, ix, iy, iz, grad_ctx);
    float dvpdz = gradient<3, Order, Z>(vp_b, ix, iy, iz, grad_ctx);
    float z1x = gradient<3, Order, X>(inv_z_b, ix, iy, iz, grad_ctx);
    float z1y = gradient<3, Order, Y>(inv_z_b, ix, iy, iz, grad_ctx);
    float z1z = gradient<3, Order, Z>(inv_z_b, ix, iy, iz, grad_ctx);

    float dt2 = solver.dt * solver.dt;
    VrzGradAccessor3D<Order, X, false, Path> cx{p_b, lambda_b, vp_b, z_b, ix, iy, iz, b, solver.bounds(), grad_ctx, dt2};
    VrzGradAccessor3D<Order, Y, false, Path> cy{p_b, lambda_b, vp_b, z_b, ix, iy, iz, b, solver.bounds(), grad_ctx, dt2};
    VrzGradAccessor3D<Order, Z, false, Path> cz{p_b, lambda_b, vp_b, z_b, ix, iy, iz, b, solver.bounds(), grad_ctx, dt2};
    float div_c = centered_gradient_stencil<Order>(cx, solver.M, grad_ctx.coeff, grad_ctx.dx)
                + centered_gradient_stencil<Order>(cy, solver.M, grad_ctx.coeff, grad_ctx.dy)
                + centered_gradient_stencil<Order>(cz, solver.M, grad_ctx.coeff, grad_ctx.dz);
    VrzGradAccessor3D<Order, X, true, Path> ex{p_b, lambda_b, vp_b, z_b, ix, iy, iz, b, solver.bounds(), grad_ctx, dt2};
    VrzGradAccessor3D<Order, Y, true, Path> ey{p_b, lambda_b, vp_b, z_b, ix, iy, iz, b, solver.bounds(), grad_ctx, dt2};
    VrzGradAccessor3D<Order, Z, true, Path> ez{p_b, lambda_b, vp_b, z_b, ix, iy, iz, b, solver.bounds(), grad_ctx, dt2};
    float div_e = centered_gradient_stencil<Order>(ex, solver.M, grad_ctx.coeff, grad_ctx.dx)
                + centered_gradient_stencil<Order>(ey, solver.M, grad_ctx.coeff, grad_ctx.dy)
                + centered_gradient_stencil<Order>(ez, solver.M, grad_ctx.coeff, grad_ctx.dz);

    float v = vp_b[idx];
    float inv_z0 = inv_z_b[idx];
    float lam = lambda_b[idx];

    float dp_dvp   = dpdx * dvpdx + dpdy * dvpdy + dpdz * dvpdz;
    float dp_dinvz = dpdx * z1x  + dpdy * z1y  + dpdz * z1z;

    float lam_dt2 = lam * dt2;                      // c and e carry dt² already
    // grad_vp += −dt²·[2λ·p_tt/(dt²·v) − λ·∇p·∇vp − ∇·(λ·vp·∇p)]
    grad_vp_b[idx] += -2.0f * lam * ptt / v + (lam_dt2 * dp_dvp + div_c);
    float g_z  = lam_dt2 * v * v * dp_dinvz
               + div_e * inv_z0 * inv_z0;
    grad_z_b[idx]  += -g_z;
}

template<int Order>
__global__ void calculate_grad_vrz3d_fused(
    const float* __restrict__ f_u_now,
    const float* __restrict__ lambda_now,
    const float* __restrict__ p_tt,       // U_{it+1} − 2U_it + U_{it−1}, or nullptr
    const float* __restrict__ p_prev,     // used when p_tt == nullptr
    const float* __restrict__ p_next,
    const float* __restrict__ vp,
    const float* __restrict__ z,
    const float* __restrict__ inv_z,
    float* __restrict__ grad_vp,
    float* __restrict__ grad_z,
    GradParam grad_ctx,
    LaplaceParam lap_ctx,
    SolverContext solver
) {
    int ix, iy, iz, b;
    vrz3d_index<Order>(solver, ix, iy, iz, b);
    if (!vrz3d_interior<Order>(solver, ix, iy, iz, b)) return;

    // Image the PHYSICAL box only.  ``EdgePadding.backward`` crops the pad
    // gradients on the way back to the model, so everything this kernel writes
    // in the PML shell, the sigma=0 buffer and the stencil halo is read,
    // multiplied and accumulated for nothing, once per time step -- 43% of the
    // threads on a production-size 3-D grid (stepped vs
    // physical cells).  The 2-D twin and acoustic3d have had this guard; the 3-D VRZ
    // kernels did not.  The bounds are CUT-AWARE: on a DD cut face phys_x0()
    // collapses to the halo, so cut-adjacent cells are still imaged.
    if (ix < solver.phys_x0() || ix >= solver.phys_x1() ||
        iy < solver.phys_y0() || iy >= solver.phys_y1() ||
        iz < solver.phys_z0() || iz >= solver.phys_z1()) return;

    calculate_grad_vrz3d_fused_cell<Order>(Vrz3dCellIndex{ix, iy, iz, b}, f_u_now, lambda_now, p_tt,
                                           p_prev, p_next, vp, z, inv_z, grad_vp, grad_z, grad_ctx,
                                           solver);
}

using calculate_grad_vrz3d_fused_fn = void (*)(const float*, const float*, const float*,
    const float*, const float*, const float*, const float*, const float*, float*,
    float*, GradParam, LaplaceParam, SolverContext);
SWEEP_BY_ORDER_DECL(calculate_grad_vrz3d_fused_fn, calculate_grad_vrz3d_fused_by_order);

// Source-cell correction of the p_tt imaging (see the 2-D twin): the stored
// second time difference contains the wavelet add_source_3d added at it;
// add back the 2·λ·S/v the imaging subtracted.  Same indexing as add_source_3d.
// (Defined in kernels.cu: a definition here is compiled into every TU that
// includes this header.)
__global__ void vrz3d_utt_source_correction(
    float* __restrict__ grad_vp,
    const float* __restrict__ lambda_now,
    const float* __restrict__ vp,
    const float* __restrict__ source,      // (B, nsrc, nt)
    const int* __restrict__ sources_loc,   // (B, nsrc, 3)
    int it,
    int nsrc,
    SolverContext solver
);

#define BUILD_VRZ_ADJOINT_COEFFS_3D(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(build_vrz_adjoint_coeffs_3d_by_order, order, grid, block, __VA_ARGS__)

// The adjoint step (adjoint_split.cu): a pure-interior launch plus a per-axis
// CPML-shell launch, every order.
void launch_acoustic_vrz3d_adjoint(
    int order, AcousticWavefieldPointer wf,
    const float* C0, const float* Cx, const float* Cy, const float* Cz,
    LaplaceParam lap_ctx, GradParam grad_ctx,
    GradParam grad_ctx_x, GradParam grad_ctx_y, GradParam grad_ctx_z,
    AcousticCPMLPointer cpml, SolverContext ctx,
    float* psix_out, float* psiy_out, float* psiz_out,
    float* zetax_out, float* zetay_out, float* zetaz_out);

#define CALCULATE_GRAD_VRZ3D_FUSED(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(calculate_grad_vrz3d_fused_by_order, order, grid, block, __VA_ARGS__)

// 2.5-D tiled gradient (grad_tiled.cu), orders 2-8; returns false (the kernels
// below run) for a runtime order, or for a DD cut tile without the deep strips
// (the non-phased capture step).  deep_x/deep_y: phased DD only (the coupling
// slots C_X/C_Y after the exchange), nullptr on a single domain.
// launch_acoustic_vrz3d_grad_pack fills them in phase 1.
// Orders the tiled gradient serves (2-8); the phased DD schedule follows it
// (cuda_layout.dd_tiled_gradient_orders on the Python side).
bool acoustic_vrz3d_grad_is_tiled(int order);
bool launch_acoustic_vrz3d_grad_tiled(
    int order, const float* p, const float* lam, const float* ptt, const float* pprev,
    const float* pnext, const float* vp, const float* z, const float* invz,
    float* gvp, float* gz, const GradParam& grad_ctx, const SolverContext& ctx,
    const float* deep_x = nullptr, const float* deep_y = nullptr);
bool launch_acoustic_vrz3d_grad_pack(int order, const float* p, float* deep_x, float* deep_y,
                                     const SolverContext& ctx);

// Gradient dispatch: the tiled kernel; where it does not run, fuse for order<=4
// and split for order>=6 (and runtime orders), where the O(M²) nested stencils
// regress.
#define CALCULATE_GRAD_VRZ3D_AUTO(order, grid, block, P, LAM, PTT, PPREV, PNEXT, VP, Z, INVZ, CX, CY, CZ, EX, EY, EZ, GVP, GZ, GCTX, LCTX, SCTX) \
    do {                                                                                        \
        if (launch_acoustic_vrz3d_grad_tiled((order), P, LAM, PTT, PPREV, PNEXT,                \
                                             VP, Z, INVZ, GVP, GZ, GCTX, SCTX)) break;          \
        if ((order) == 2 || (order) == 4) {                                                     \
            CALCULATE_GRAD_VRZ3D_FUSED((order), grid, block,                                    \
                P, LAM, PTT, PPREV, PNEXT, VP, Z, INVZ, GVP, GZ, GCTX, LCTX, SCTX);             \
        } else {                                                                                \
            BUILD_VRZ_GRAD_FIELDS_3D((order), grid, block,                                      \
                P, LAM, VP, Z, CX, CY, CZ, EX, EY, EZ, GCTX, SCTX);                             \
            CALCULATE_GRAD_VRZ3D((order), grid, block,                                          \
                P, LAM, PTT, PPREV, PNEXT, CX, CY, CZ, EX, EY, EZ, VP, Z, INVZ, GVP, GZ, GCTX, LCTX, SCTX); \
        }                                                                                       \
    } while (0)
