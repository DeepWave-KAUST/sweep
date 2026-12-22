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
// grad_ctx.sx, which every driver of this equation sets to 1 (GradParam{1, 0, nx, ...}).  A
// stride the compiler cannot see turns the x taps of a row into strided
// element loads, so the cells get a copy with sx = 1 written in (ix * 1 ==
// ix * sx: the same indices); a launcher whose grad_ctx.sx is not 1 hands
// launch_rows an empty span, and every cell runs through the kernel.
inline GradParam vrz2d_unit_sx(GradParam g)
{
    g.sx = 1;
    return g;
}
#endif

// The VRZ2D forward and adjoint steps (forward_split.cu, adjoint_split.cu): the
// interior box plus one launch over the CPML ring around it, every order
// (orders above 8 through the runtime-order instantiation).
void launch_acoustic_vrz2d_forward(
    int order, AcousticWavefieldPointer wf,
    const float* vp, const float* z, const float* inv_z,
    LaplaceParam lap_ctx, GradParam grad_ctx, GradParam grad_ctx_x, GradParam grad_ctx_z,
    AcousticCPMLPointer cpml, SolverContext ctx);
void launch_acoustic_vrz2d_adjoint(
    int order, AcousticWavefieldPointer wf,
    const float* C0, const float* Cx, const float* Cz,
    LaplaceParam lap_ctx, GradParam grad_ctx, GradParam grad_ctx_x, GradParam grad_ctx_z,
    AcousticCPMLPointer cpml, SolverContext ctx,
    float* psix_out, float* psiz_out, float* zetax_out, float* zetaz_out);

// The model gradient at it (grad_tiled.cu): one 2-D tiled kernel at orders 4-8,
// CALCULATE_GRAD_VRZ2D_AUTO (launched over grid/block) at order 2 and the
// runtime orders.
// p_tt is the stored second difference (full) or nullptr (then from p_prev,
// p, p_next).
bool acoustic_vrz2d_grad_is_tiled(int order);
void launch_acoustic_vrz2d_grad(
    int order, dim3 grid, dim3 block,
    const float* p, const float* lam, const float* p_tt, const float* p_prev, const float* p_next,
    const float* vp, const float* z, const float* inv_z,
    float* c_x, float* c_z, float* e_x, float* e_z,
    float* grad_vp, float* grad_z, GradParam grad_ctx, LaplaceParam lap_ctx, SolverContext ctx);
// Boundary saving, tiled orders: the reverse step's U_{it-1} (into wf.u_next,
// forward source included) and the gradient at it in one pass.  The strip
// restore of u_next must have run.
void launch_acoustic_vrz2d_recon_grad(
    int order, AcousticWavefieldPointer wf, const float* lam,
    const float* vp, const float* z, const float* inv_z,
    const float* source, const int* sources_loc, int nsrc, int it,
    float* grad_vp, float* grad_z, GradParam grad_ctx, LaplaceParam lap_ctx, SolverContext ctx);

template<int Order>
__global__ void acoustic_vrz2nd_nopml(
    AcousticWavefieldPointer wf,
    const float* __restrict__ vp,
    const float* __restrict__ z,
    const float* __restrict__ inv_z,
    LaplaceParam lap_ctx,
    GradParam grad_ctx,
    SolverContext solver
);

template<int Order>
__global__ void build_vrz_adjoint_fields(
    const float* __restrict__ lambda_now,
    const float* __restrict__ vp,
    const float* __restrict__ z,
    const float* __restrict__ inv_z,
    float* __restrict__ aq0,
    float* __restrict__ aqx,
    float* __restrict__ aqz,
    GradParam grad_ctx,
    SolverContext solver
);

template<int Order>
__global__ void acoustic_vrz2nd_adjoint(
    AcousticWavefieldPointer wf,
    const float* __restrict__ vp,
    const float* __restrict__ z,
    const float* __restrict__ inv_z,
    const float* __restrict__ aq0,   // b·κ·λ      (= vp²·λ)
    const float* __restrict__ aqx,   // (∂ₓb·κ)·λ
    const float* __restrict__ aqz,   // (∂_z b·κ)·λ
    LaplaceParam lap_ctx,
    GradParam grad_ctx,
    GradParam grad_ctx_x,
    GradParam grad_ctx_z,
    AcousticCPMLPointer cpml,
    SolverContext solver
);

// Defined in kernels.cu.
__global__ void build_kappa_lambda_vrz2d(
    const float* __restrict__ lambda_now,
    const float* __restrict__ vp,
    const float* __restrict__ z,
    float* __restrict__ kappa_lambda,
    SolverContext solver
);

// Pre-compute the reverse-mode buffers for the exact discrete-adjoint gradient:
//   c_d = λ·vp·∂_d p ,   e_d = λ·vp²·z·∂_d p   (d = x, z)
template<int Order>
__global__ void build_vrz_grad_fields(
    const float* __restrict__ f_u_now,
    const float* __restrict__ lambda_now,
    const float* __restrict__ vp,
    const float* __restrict__ z,
    float* __restrict__ c_x,
    float* __restrict__ c_z,
    float* __restrict__ e_x,
    float* __restrict__ e_z,
    GradParam grad_ctx,
    SolverContext solver
);

template<int Order>
__global__ void calculate_grad_vrz2d(
    const float* __restrict__ f_u_now,
    const float* __restrict__ lambda_now,
    const float* __restrict__ p_tt,       // U_{it+1} − 2U_it + U_{it−1}, or nullptr
    const float* __restrict__ p_prev,     // used when p_tt == nullptr
    const float* __restrict__ p_next,
    const float* __restrict__ c_x,
    const float* __restrict__ c_z,
    const float* __restrict__ e_x,
    const float* __restrict__ e_z,
    const float* __restrict__ vp,
    const float* __restrict__ z,
    const float* __restrict__ inv_z,
    float* __restrict__ grad_vp,
    float* __restrict__ grad_z,
    GradParam grad_ctx,
    LaplaceParam lap_ctx,
    SolverContext solver
);

#define ACOUSTIC_VRZ2D_NOPML(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(acoustic_vrz2nd_nopml_by_order, order, grid, block, __VA_ARGS__)

#define ACOUSTIC_VRZ2D_ADJOINT(order, grid, block, ...)                                      \
    do {                                                                                     \
        if      ((order) == 2) SWEEP_LAUNCH((acoustic_vrz2nd_adjoint<2>), grid, block, __VA_ARGS__);     \
        else if ((order) == 4) SWEEP_LAUNCH((acoustic_vrz2nd_adjoint<4>), grid, block, __VA_ARGS__);     \
        else if ((order) == 6) SWEEP_LAUNCH((acoustic_vrz2nd_adjoint<6>), grid, block, __VA_ARGS__);     \
        else if ((order) == 8) SWEEP_LAUNCH((acoustic_vrz2nd_adjoint<8>), grid, block, __VA_ARGS__);     \
        else                   SWEEP_LAUNCH((acoustic_vrz2nd_adjoint<-1>), grid, block, __VA_ARGS__);    \
    } while (0)

#define CALCULATE_GRAD_VRZ2D(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(calculate_grad_vrz2d_by_order, order, grid, block, __VA_ARGS__)

#define BUILD_VRZ_GRAD_FIELDS(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(build_vrz_grad_fields_by_order, order, grid, block, __VA_ARGS__)

#define BUILD_VRZ_ADJOINT_FIELDS(order, grid, block, ...)                                    \
    do {                                                                                     \
        if      ((order) == 2) SWEEP_LAUNCH((build_vrz_adjoint_fields<2>), grid, block, __VA_ARGS__);    \
        else if ((order) == 4) SWEEP_LAUNCH((build_vrz_adjoint_fields<4>), grid, block, __VA_ARGS__);    \
        else if ((order) == 6) SWEEP_LAUNCH((build_vrz_adjoint_fields<6>), grid, block, __VA_ARGS__);    \
        else if ((order) == 8) SWEEP_LAUNCH((build_vrz_adjoint_fields<8>), grid, block, __VA_ARGS__);    \
        else                   SWEEP_LAUNCH((build_vrz_adjoint_fields<-1>), grid, block, __VA_ARGS__);   \
    } while (0)

template<int Order, int Direction>
__device__ __forceinline__ bool vrz2d_grad_product_interior(
    GridBounds solver,
    int ix,
    int iz
) {
    constexpr bool is_runtime = (Order == -1);
    constexpr int m_static = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : m_static;

    return ix >= halo && ix < solver.nx - halo
        && iz >= halo && iz < solver.nz - halo
        && ix >= solver.phys_x0() && ix < solver.phys_x1()
        && iz >= solver.phys_z0() && iz < solver.phys_z1();
}

// Old fused path retained for comparison. It computes d/dx_i(q * d_i p),
// and the caller subtracted q * lap(p) to recover grad(q) * grad(p).
template<int Order, int Direction>
__device__ __forceinline__ float vrz2d_q_gradp(
    const float* __restrict__ q,
    const float* __restrict__ p,
    int ix,
    int iz,
    GradParam grad_ctx,
    GridBounds solver
) {
    if (!vrz2d_grad_product_interior<Order, Direction>(solver, ix, iz))
        return 0.f;

    int idx = iz * solver.nx + ix;
    return q[idx] * gradient<2, Order, Direction>(p, ix, 0, iz, grad_ctx);
}

template<int Order, int Direction>
struct VRZ2DGradientProductAccessor {
    const float* q;
    const float* p;
    int ix;
    int iz;
    int sx;
    int sz;
    GradParam grad_ctx;
    GridBounds solver;          // not SolverContext: this is inlined per tap

    __device__ __forceinline__
    float operator()(int offset) const
    {
        return vrz2d_q_gradp<Order, Direction>(
            q,
            p,
            ix + offset * sx,
            iz + offset * sz,
            grad_ctx,
            solver
        );
    }
};

template<int Order, int Direction>
__device__ __forceinline__ float vrz2d_fused_grad_q_gradp(
    const float* __restrict__ q,
    const float* __restrict__ p,
    int ix,
    int iz,
    GradParam grad_ctx,
    SolverContext solver
) {
    int sx = 0, sz = 0;
    float h = 1.f;

    if constexpr (Direction & X) {
        sx = 1;
        h = grad_ctx.dx;
    } else {
        sz = 1;
        h = grad_ctx.dz;
    }

    return centered_gradient_stencil<Order>(
        VRZ2DGradientProductAccessor<Order, Direction>{
            q, p, ix, iz, sx, sz, grad_ctx, solver.bounds()
        },
        solver.M,
        grad_ctx.coeff,
        h
    );
}

template<int Order, int Direction>
__device__ __forceinline__ float vrz2d_split_grad_q_gradp(
    const float* __restrict__ q,
    const float* __restrict__ p,
    int ix,
    int iz,
    GradParam grad_ctx,
    GridBounds solver
) {
    if (!vrz2d_grad_product_interior<Order, Direction>(solver, ix, iz))
        return 0.f;

    float dq = gradient<2, Order, Direction>(q, ix, 0, iz, grad_ctx);
    float dp = gradient<2, Order, Direction>(p, ix, 0, iz, grad_ctx);
    return dq * dp;
}

// The cells the boundary-saving reverse step reconstructs, [x0, x1) x [z0, z1):
// the physical box less its first M cells on every face that carries a saved
// band -- the cells the fused CPML term d(a psi) reaches, which the strip
// restore (offset -(M-1), width 2M-1) writes instead.  A DD cut face carries
// no band (common/boundary/strip.cuh drops it), so the box keeps its cell at
// phys_*0() == M there and reconstructs it from the exchanged halo.  Inset on
// a cut face as well, that cell was neither restored nor reconstructed: it
// kept what the triple buffer held three steps earlier.
// One definition for acoustic_vrz2nd_nopml, the fused step of grad_tiled.cu
// and the host core's rows (kernels.cu vrz2d_nopml_box); the 3-D twin is
// acoustic_vrz3d/forward_split.cu launch_nopml.
struct Vrz2dReconBox { int x0, x1, z0, z1; };

__host__ __device__ __forceinline__ Vrz2dReconBox vrz2d_recon_box(const SolverContext& s)
{
    return {s.phys_x0() + (s.cut_x_lo() ? 0 : s.M), s.phys_x1() - (s.cut_x_hi() ? 0 : s.M),
            s.phys_z0() + (s.cut_z_lo() ? 0 : s.M), s.phys_z1() - (s.cut_z_hi() ? 0 : s.M)};
}

// One cell of acoustic_vrz2nd_nopml: everything after the kernel's guards
// (launch/cell_path.h).  Interior box: the guard's own box, vrz2d_recon_box
// (kernels.cu vrz2d_nopml_box); the body has no run-time test, so every path
// is the same code.
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void acoustic_vrz2nd_nopml_cell(
    int ix, int iz, int b,
    const AcousticWavefieldPointer& wf,
    const float* __restrict__ vp,
    const float* __restrict__ z,
    const float* __restrict__ inv_z,
    const LaplaceParam& lap_ctx,
    const GradParam& grad_ctx,
    const SolverContext& solver
) {
    int spatial_size = solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;

    auto f = wf.offset(b, spatial_size);
    const float* vp_b = vp + b * spatial_size;
    const float* z_b = z + b * spatial_size;
    const float* inv_z_b = inv_z + b * spatial_size;

    float lap_x = laplace<2, Order, X>(f.u_now, ix, 0, iz, lap_ctx);
    float lap_z = laplace<2, Order, Z>(f.u_now, ix, 0, iz, lap_ctx);

    float dudx = gradient<2, Order, X>(f.u_now, ix, 0, iz, grad_ctx);
    float dudz = gradient<2, Order, Z>(f.u_now, ix, 0, iz, grad_ctx);

    float dvpdx = gradient<2, Order, X>(vp_b, ix, 0, iz, grad_ctx);
    float dvpdz = gradient<2, Order, Z>(vp_b, ix, 0, iz, grad_ctx);
    float z1x = gradient<2, Order, X>(inv_z_b, ix, 0, iz, grad_ctx);
    float z1z = gradient<2, Order, Z>(inv_z_b, ix, 0, iz, grad_ctx);

    float v = vp_b[idx];
    float inv_z0 = inv_z_b[idx];
    float beta = v * inv_z0;
    float kappa = v * z_b[idx];
    float dbdx = dvpdx * inv_z0 + v * z1x;
    float dbdz = dvpdz * inv_z0 + v * z1z;
    float rhs = kappa * (beta * (lap_x + lap_z) + dbdx * dudx + dbdz * dudz);

    f.u_next[idx] = 2.0f * f.u_now[idx] - f.u_prev[idx] + solver.dt * solver.dt * rhs;
}

template<int Order>
__global__ void acoustic_vrz2nd_nopml(
    AcousticWavefieldPointer wf,
    const float* __restrict__ vp,
    const float* __restrict__ z,
    const float* __restrict__ inv_z,
    LaplaceParam lap_ctx,
    GradParam grad_ctx,
    SolverContext solver
) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;
    int b  = blockIdx.z;

    if (ix >= solver.nx || iz >= solver.nz) return;

    const Vrz2dReconBox r = vrz2d_recon_box(solver);
    if (ix < r.x0 || ix >= r.x1 || iz < r.z0 || iz >= r.z1)
        return;

    acoustic_vrz2nd_nopml_cell<Order>(ix, iz, b, wf, vp, z, inv_z, lap_ctx, grad_ctx, solver);
}

using acoustic_vrz2nd_nopml_fn = void (*)(AcousticWavefieldPointer, const float*,
    const float*, const float*, LaplaceParam, GradParam, SolverContext);
SWEEP_BY_ORDER_DECL(acoustic_vrz2nd_nopml_fn, acoustic_vrz2nd_nopml_by_order);

// Pre-multiply λ by the model-only adjoint coefficients so the transpose
// stencils in acoustic_vrz2nd_adjoint can be applied without a read-then-write
// race:  aq0 = b·κ·λ = vp²·λ,  aqx = (∂ₓb·κ)·λ,  aqz = (∂_z b·κ)·λ.
template<int Order>
__global__ void build_vrz_adjoint_fields(
    const float* __restrict__ lambda_now,
    const float* __restrict__ vp,
    const float* __restrict__ z,
    const float* __restrict__ inv_z,
    float* __restrict__ aq0,
    float* __restrict__ aqx,
    float* __restrict__ aqz,
    GradParam grad_ctx,
    SolverContext solver
) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;
    int b  = blockIdx.z;
    if (ix >= solver.nx || iz >= solver.nz) return;

    constexpr bool is_runtime = (Order == -1);
    constexpr int m_static = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : m_static;
    if (ix < halo || ix >= solver.nx - halo || iz < halo || iz >= solver.nz - halo)
        return;

    int spatial_size = solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;
    int gidx = b * spatial_size + idx;

    const float* vp_b = vp + b * spatial_size;
    const float* z_b = z + b * spatial_size;
    const float* inv_z_b = inv_z + b * spatial_size;
    const float* lam_b = lambda_now + b * spatial_size;

    float dvpdx = gradient<2, Order, X>(vp_b, ix, 0, iz, grad_ctx);
    float dvpdz = gradient<2, Order, Z>(vp_b, ix, 0, iz, grad_ctx);
    float z1x = gradient<2, Order, X>(inv_z_b, ix, 0, iz, grad_ctx);
    float z1z = gradient<2, Order, Z>(inv_z_b, ix, 0, iz, grad_ctx);
    float v = vp_b[idx];
    float inv_z0 = inv_z_b[idx];
    float kappa = v * z_b[idx];
    float dbdx = dvpdx * inv_z0 + v * z1x;
    float dbdz = dvpdz * inv_z0 + v * z1z;
    float lam = lam_b[idx];

    aq0[gidx] = v * v * lam;            // b·κ·λ  (= vp²·λ)
    aqx[gidx] = dbdx * kappa * lam;     // (∂ₓb·κ)·λ
    aqz[gidx] = dbdz * kappa * lam;     // (∂_z b·κ)·λ
}

template<int Order>
__global__ void acoustic_vrz2nd_adjoint(
    AcousticWavefieldPointer wf,
    const float* __restrict__ vp,
    const float* __restrict__ z,
    const float* __restrict__ inv_z,
    const float* __restrict__ aq0,   // b·κ·λ      (= vp²·λ)
    const float* __restrict__ aqx,   // (∂ₓb·κ)·λ
    const float* __restrict__ aqz,   // (∂_z b·κ)·λ
    LaplaceParam lap_ctx,
    GradParam grad_ctx,
    GradParam grad_ctx_x,
    GradParam grad_ctx_z,
    AcousticCPMLPointer cpml,
    SolverContext solver
) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;
    int b  = blockIdx.z;

    if (ix >= solver.nx || iz >= solver.nz) return;

    constexpr bool is_runtime = (Order == -1);
    constexpr int m_static = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : m_static;

    if (ix < halo || ix >= solver.nx - halo || iz < halo || iz >= solver.nz - halo)
        return;

    int spatial_size = solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;

    auto f = wf.offset(b, spatial_size);

    // Position-based PML / interior split (mirrors the forward fast-path).
    bool in_pml = solver.in_pml_2d(ix, iz, halo);

    if (!in_pml) {
        // Exact transpose Aᵀλ of the forward interior operator
        //   A u = κ·(b·∇²u + ∂ₓb·∂ₓu + ∂_z b·∂_z u).
        // L is symmetric and the centred first-difference antisymmetric, so
        //   Aᵀλ = ∇²(b·κ·λ) − ∂ₓ((∂ₓb·κ)·λ) − ∂_z((∂_z b·κ)·λ),
        // computed on the pre-multiplied buffers from build_vrz_adjoint_fields
        // (split into a separate launch to keep the neighbour reads race-free).
        const float* aq0_b = aq0 + b * spatial_size;
        const float* aqx_b = aqx + b * spatial_size;
        const float* aqz_b = aqz + b * spatial_size;
        float lap_x = laplace_diff<2, Order, X>(aq0_b, ix, 0, iz, lap_ctx);
        float lap_z = laplace_diff<2, Order, Z>(aq0_b, ix, 0, iz, lap_ctx);
        float gx = gradient<2, Order, X>(aqx_b, ix, 0, iz, grad_ctx);
        float gz = gradient<2, Order, Z>(aqz_b, ix, 0, iz, grad_ctx);
        float rhs = (lap_x + lap_z) - gx - gz;
        f.u_next[idx] = 2.0f * f.u_now[idx] - f.u_prev[idx] + solver.dt * solver.dt * rhs;
        return;
    }

    // PML branch: forward formulation retained (small residual error confined
    // to the absorbing zone, mirroring the acoustic proper-adjoint kernel).
    const float* vp_b = vp + b * spatial_size;
    const float* z_b = z + b * spatial_size;
    const float* inv_z_b = inv_z + b * spatial_size;

    float lap_x = laplace_diff<2, Order, X>(f.u_now, ix, 0, iz, lap_ctx);
    float lap_z = laplace_diff<2, Order, Z>(f.u_now, ix, 0, iz, lap_ctx);

    float dqdx = gradient<2, Order, X>(f.u_now, ix, 0, iz, grad_ctx);
    float dqdz = gradient<2, Order, Z>(f.u_now, ix, 0, iz, grad_ctx);

    float dvpdx = gradient<2, Order, X>(vp_b, ix, 0, iz, grad_ctx);
    float dvpdz = gradient<2, Order, Z>(vp_b, ix, 0, iz, grad_ctx);
    float z1x = gradient<2, Order, X>(inv_z_b, ix, 0, iz, grad_ctx);
    float z1z = gradient<2, Order, Z>(inv_z_b, ix, 0, iz, grad_ctx);

    float v = vp_b[idx];
    float inv_z0 = inv_z_b[idx];
    float beta = v * inv_z0;
    float dbdx = dvpdx * inv_z0 + v * z1x;
    float dbdz = dvpdz * inv_z0 + v * z1z;
    float kappa = v * z_b[idx];

    float ax_ = cpml.ax[ix];
    float az_ = cpml.az[iz];
    float bx_ = cpml.bx[ix];
    float bz_ = cpml.bz[iz];
    float dbxdx_ = cpml.dbxdx[ix];
    float dbzdz_ = cpml.dbzdz[iz];

    float dpsixdx = gradient<2, Order, X>(f.psix, ix, 0, iz, grad_ctx);
    float dpsizdz = gradient<2, Order, Z>(f.psiz, ix, 0, iz, grad_ctx);

    float daxdx = gradient<2, Order, X>(cpml.ax, ix, 0, 0, grad_ctx_x);
    float dazdz = gradient<2, Order, X>(cpml.az, iz, 0, 0, grad_ctx_z);

    float tmpx = ((1.0f + bx_) * lap_x + dbxdx_ * dqdx) + (daxdx * f.psix[idx] + ax_ * dpsixdx);
    float psixn = bx_ * dqdx + ax_ * f.psix[idx];
    float zetaxn = bx_ * tmpx + ax_ * f.zetax[idx];

    float tmpz = ((1.0f + bz_) * lap_z + dbzdz_ * dqdz) + (dazdz * f.psiz[idx] + az_ * dpsizdz);
    float psizn = bz_ * dqdz + az_ * f.psiz[idx];
    float zetazn = bz_ * tmpz + az_ * f.zetaz[idx];

    float qx = dqdx + psixn;
    float qz = dqdz + psizn;
    float w_sum = (1.0f + bx_) * tmpx + ax_ * f.zetax[idx]
                + (1.0f + bz_) * tmpz + az_ * f.zetaz[idx];

    float rhs = kappa * (beta * w_sum + dbdx * qx + dbdz * qz);

    // Race-free adjoint psi double-buffer: dpsi*d* above neighbour-reads psi
    // in this same launch, so the new psi must land in psi*n (caller pairs
    // with swap_pml()).  zeta is only ever read at idx — in-place is safe.
    (f.psixn ? f.psixn : f.psix)[idx] = psixn;
    (f.psizn ? f.psizn : f.psiz)[idx] = psizn;
    f.zetax[idx] = zetaxn;
    f.zetaz[idx] = zetazn;

    f.u_next[idx] = 2.0f * f.u_now[idx] - f.u_prev[idx] + solver.dt * solver.dt * rhs;
}

// One cell of build_vrz_grad_fields: everything after the kernel's guards
// (launch/cell_path.h).  Interior box: the guard's own halo box (kernels.cu
// vrz2d_halo_box); the body has no run-time test, so every path is the same
// code.
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void build_vrz_grad_fields_cell(
    int ix, int iz, int b,
    const float* __restrict__ f_u_now,
    const float* __restrict__ lambda_now,
    const float* __restrict__ vp,
    const float* __restrict__ z,
    float* __restrict__ c_x,
    float* __restrict__ c_z,
    float* __restrict__ e_x,
    float* __restrict__ e_z,
    const GradParam& grad_ctx,
    const SolverContext& solver
) {
    int spatial_size = solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;
    int gidx = b * spatial_size + idx;

    const float* p_b = f_u_now + b * spatial_size;
    const float* lam_b = lambda_now + b * spatial_size;
    const float* vp_b = vp + b * spatial_size;
    const float* z_b = z + b * spatial_size;

    float dpdx = gradient<2, Order, X>(p_b, ix, 0, iz, grad_ctx);
    float dpdz = gradient<2, Order, Z>(p_b, ix, 0, iz, grad_ctx);
    float v = vp_b[idx];
    float lam = lam_b[idx] * (solver.dt * solver.dt);   // dt²·λ (calculate_grad_vrz2d_cell)
    float lam_v = lam * v;
    float lam_v2z = lam * v * v * z_b[idx];

    c_x[gidx] = lam_v * dpdx;          // dt²·λ·vp·∂ₓp
    c_z[gidx] = lam_v * dpdz;          // dt²·λ·vp·∂_z p
    e_x[gidx] = lam_v2z * dpdx;        // dt²·λ·vp²·z·∂ₓp
    e_z[gidx] = lam_v2z * dpdz;        // dt²·λ·vp²·z·∂_z p
}

template<int Order>
__global__ void build_vrz_grad_fields(
    const float* __restrict__ f_u_now,
    const float* __restrict__ lambda_now,
    const float* __restrict__ vp,
    const float* __restrict__ z,
    float* __restrict__ c_x,
    float* __restrict__ c_z,
    float* __restrict__ e_x,
    float* __restrict__ e_z,
    GradParam grad_ctx,
    SolverContext solver
) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;
    int b  = blockIdx.z;

    if (ix >= solver.nx || iz >= solver.nz) return;

    constexpr bool is_runtime = (Order == -1);
    constexpr int m_static = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : m_static;
    if (ix < halo || ix >= solver.nx - halo || iz < halo || iz >= solver.nz - halo)
        return;

    build_vrz_grad_fields_cell<Order>(ix, iz, b, f_u_now, lambda_now, vp, z, c_x, c_z, e_x, e_z,
                                      grad_ctx, solver);
}

using build_vrz_grad_fields_fn = void (*)(const float*, const float*, const float*,
    const float*, float*, float*, float*, float*, GradParam, SolverContext);
SWEEP_BY_ORDER_DECL(build_vrz_grad_fields_fn, build_vrz_grad_fields_by_order);

// Exact discrete-adjoint gradient (reverse-mode transpose of the forward rhs
//   rhs = vp²·∇²p + vp·(∇vp·∇p) + vp²·z·(∇(1/z)·∇p) ).
// SymPy-verified term-by-term against autograd (test/vrz_sympy_grad_audit.py):
//   grad_vp = 2·vp·λ·∇²p + λ·(∇vp·∇p) - ∇·(λ·vp·∇p) + 2·vp·z·λ·(∇(1/z)·∇p)
//   grad_z  = λ·vp²·(∇(1/z)·∇p) + ∇·(λ·vp²·z·∇p)/z²
// The ∇·(...) divergences read the pre-computed c_d / e_d buffers (so the FD
// gradient stencil — which is the transpose of the forward gradient — can read
// neighbours).  The (-dt²) weight matches the forward u_next += dt²·rhs.  It
// goes into λ first, in c_d / e_d too: λ·vp²·z·∇p, formed first, was up to
// 1/dt² times the largest product of eager's backward, and overflowed float32
// for records of 1e12 where eager's did not.
//
// One cell of calculate_grad_vrz2d: everything after the kernel's guards
// (launch/cell_path.h).  Interior box: the guard's own halo box (kernels.cu
// vrz2d_halo_box); its one run-time test is the optional input p_tt (slot 0:
// present = the stored second time difference, absent = three time levels).
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void calculate_grad_vrz2d_cell(
    int ix, int iz, int b,
    const float* __restrict__ f_u_now,
    const float* __restrict__ lambda_now,
    const float* __restrict__ p_tt,
    const float* __restrict__ p_prev,
    const float* __restrict__ p_next,
    const float* __restrict__ c_x,
    const float* __restrict__ c_z,
    const float* __restrict__ e_x,
    const float* __restrict__ e_z,
    const float* __restrict__ vp,
    const float* __restrict__ z,
    const float* __restrict__ inv_z,
    float* __restrict__ grad_vp,
    float* __restrict__ grad_z,
    const GradParam& grad_ctx,
    const SolverContext& solver
) {
    int spatial_size = solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;
    int shift = b * spatial_size;

    const float* p_b = f_u_now + shift;
    const float* lambda_b = lambda_now + shift;
    const float* cx_b = c_x + shift;
    const float* cz_b = c_z + shift;
    const float* ex_b = e_x + shift;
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
    // reconstructed field (the int8 rim came from exactly that).  The source
    // term is removed by vrz2d_utt_source_correction.  p_tt is either
    // precomputed (full store, slot 5 of u_forward) or formed here from the
    // three time levels (bs, ckpt).
    float ptt = optional_output<Path>(p_tt)
        ? p_tt[shift + idx]
        : (p_next[shift + idx] - 2.0f * p_b[idx] + p_prev[shift + idx]);

    float dpdx = gradient<2, Order, X>(p_b, ix, 0, iz, grad_ctx);
    float dpdz = gradient<2, Order, Z>(p_b, ix, 0, iz, grad_ctx);

    float dvpdx = gradient<2, Order, X>(vp_b, ix, 0, iz, grad_ctx);
    float dvpdz = gradient<2, Order, Z>(vp_b, ix, 0, iz, grad_ctx);
    float z1x = gradient<2, Order, X>(inv_z_b, ix, 0, iz, grad_ctx);
    float z1z = gradient<2, Order, Z>(inv_z_b, ix, 0, iz, grad_ctx);

    // ∇·(c)  and  ∇·(e)  via the FD gradient stencil (transpose of forward grad).
    float div_c = gradient<2, Order, X>(cx_b, ix, 0, iz, grad_ctx)
                + gradient<2, Order, Z>(cz_b, ix, 0, iz, grad_ctx);
    float div_e = gradient<2, Order, X>(ex_b, ix, 0, iz, grad_ctx)
                + gradient<2, Order, Z>(ez_b, ix, 0, iz, grad_ctx);

    float v = vp_b[idx];
    float inv_z0 = inv_z_b[idx];
    float lam = lambda_b[idx];

    float dp_dvp   = dpdx * dvpdx + dpdz * dvpdz;   // ∇p·∇vp
    float dp_dinvz = dpdx * z1x  + dpdz * z1z;      // ∇p·∇(1/z)

    float dt2 = solver.dt * solver.dt;
    float lam_dt2 = lam * dt2;                      // c and e carry dt² already
    // grad_vp += −dt²·[2λ·p_tt/(dt²·v) − λ·∇p·∇vp − ∇·(λ·vp·∇p)]
    grad_vp_b[idx] += -2.0f * lam * ptt / v + (lam_dt2 * dp_dvp + div_c);
    float g_z  = lam_dt2 * v * v * dp_dinvz
               + div_e * inv_z0 * inv_z0;           // ∇·(e)/z²
    grad_z_b[idx]  += -g_z;
}

template<int Order>
__global__ void calculate_grad_vrz2d(
    const float* __restrict__ f_u_now,
    const float* __restrict__ lambda_now,
    const float* __restrict__ p_tt,       // U_{it+1} − 2U_it + U_{it−1}, or nullptr
    const float* __restrict__ p_prev,     // used when p_tt == nullptr
    const float* __restrict__ p_next,
    const float* __restrict__ c_x,
    const float* __restrict__ c_z,
    const float* __restrict__ e_x,
    const float* __restrict__ e_z,
    const float* __restrict__ vp,
    const float* __restrict__ z,
    const float* __restrict__ inv_z,
    float* __restrict__ grad_vp,
    float* __restrict__ grad_z,
    GradParam grad_ctx,
    LaplaceParam lap_ctx,
    SolverContext solver
) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;
    int b  = blockIdx.z;

    if (ix >= solver.nx || iz >= solver.nz) return;

    constexpr bool is_runtime = (Order == -1);
    constexpr int m_static = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : m_static;

    if (ix < halo || ix >= solver.nx - halo || iz < halo || iz >= solver.nz - halo)
        return;

    calculate_grad_vrz2d_cell<Order>(ix, iz, b, f_u_now, lambda_now, p_tt, p_prev, p_next, c_x, c_z,
                                     e_x, e_z, vp, z, inv_z, grad_vp, grad_z, grad_ctx, solver);
}

using calculate_grad_vrz2d_fn = void (*)(const float*, const float*, const float*,
    const float*, const float*, const float*, const float*, const float*, const float*,
    const float*, const float*, const float*, float*, float*, GradParam, LaplaceParam,
    SolverContext);
SWEEP_BY_ORDER_DECL(calculate_grad_vrz2d_fn, calculate_grad_vrz2d_by_order);

// ===========================================================================
// Fused backward kernels (functor recompute-at-tap, bit-exact with the split
// prepare+apply path above).  Backward per step: build_vrz_adjoint_fields +
// acoustic_vrz2nd_adjoint -> launch_acoustic_vrz2d_adjoint;  build_vrz_grad_fields
// + calculate_grad_vrz2d -> calculate_grad_vrz2d_fused.  The time-invariant
// adjoint coefficients (vp^2, dx b*kappa, dz b*kappa) are precomputed once by
// build_vrz_adjoint_coeffs before the timestep loop.
// ===========================================================================

// Time-invariant adjoint transpose coefficients (computed once per backward):
//   C0 = vp^2 ,  Cx = (dx b)*kappa ,  Cz = (dz b)*kappa
// so that per step aq0 = C0*lambda, aqx = Cx*lambda, aqz = Cz*lambda exactly.
template<int Order>
__global__ void build_vrz_adjoint_coeffs(
    const float* __restrict__ vp,
    const float* __restrict__ z,
    const float* __restrict__ inv_z,
    float* __restrict__ C0,
    float* __restrict__ Cx,
    float* __restrict__ Cz,
    GradParam grad_ctx,
    SolverContext solver
) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;
    int b  = blockIdx.z;
    if (ix >= solver.nx || iz >= solver.nz) return;

    constexpr bool is_runtime = (Order == -1);
    constexpr int m_static = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : m_static;
    if (ix < halo || ix >= solver.nx - halo || iz < halo || iz >= solver.nz - halo)
        return;

    int spatial_size = solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;
    int gidx = b * spatial_size + idx;

    const float* vp_b = vp + b * spatial_size;
    const float* z_b = z + b * spatial_size;
    const float* inv_z_b = inv_z + b * spatial_size;

    float dvpdx = gradient<2, Order, X>(vp_b, ix, 0, iz, grad_ctx);
    float dvpdz = gradient<2, Order, Z>(vp_b, ix, 0, iz, grad_ctx);
    float z1x = gradient<2, Order, X>(inv_z_b, ix, 0, iz, grad_ctx);
    float z1z = gradient<2, Order, Z>(inv_z_b, ix, 0, iz, grad_ctx);
    float v = vp_b[idx];
    float inv_z0 = inv_z_b[idx];
    float kappa = v * z_b[idx];
    float dbdx = dvpdx * inv_z0 + v * z1x;
    float dbdz = dvpdz * inv_z0 + v * z1z;

    C0[gidx] = v * v;            // b*kappa = vp^2
    Cx[gidx] = dbdx * kappa;     // (dx b)*kappa
    Cz[gidx] = dbdz * kappa;     // (dz b)*kappa
}

using build_vrz_adjoint_coeffs_fn = void (*)(const float*, const float*, const float*,
    float*, float*, float*, GradParam, SolverContext);
SWEEP_BY_ORDER_DECL(build_vrz_adjoint_coeffs_fn, build_vrz_adjoint_coeffs_by_order);

// Accessor recomputing c_d = λ·vp·∂_d p  (UseE=false) or e_d = λ·vp²·z·∂_d p
// (UseE=true) at stencil tap `off` along Dir, matching build_vrz_grad_fields.
// On an interior Path (launch/cell_path.h) the cell is at least 2·halo from
// every edge, so every tap is inside [halo, n - halo) and the tap test, false
// for each of them, is not compiled.
template<int Order, int Dir, bool UseE, CellPath Path = CellPath::Any>
struct VrzGradAccessor2D {
    const float* __restrict__ p;
    const float* __restrict__ lam;
    const float* __restrict__ vp;
    const float* __restrict__ z;
    int ix, iz, nx, nz, halo;
    GradParam grad_ctx;
    float dt2;                  // λ is taken times dt² (calculate_grad_vrz2d_cell)

    __device__ __forceinline__ float operator()(int off) const
    {
        int jx = ix;
        int jz = iz;
        if constexpr (Dir & X) jx = ix + off; else jz = iz + off;
        if constexpr (!interior_path<Path>) {
            if (jx < halo || jx >= nx - halo || jz < halo || jz >= nz - halo)
                return 0.f;
        }
        int j = jz * nx + jx;
        float dpd = gradient<2, Order, Dir>(p, jx, 0, jz, grad_ctx);
        float lam_j = lam[j] * dt2;
        float v_j = vp[j];
        if constexpr (UseE) {
            float lam_v2z = ((lam_j * v_j) * v_j) * z[j];   // dt²·λ·vp²·z
            return lam_v2z * dpd;
        } else {
            float lam_v = lam_j * v_j;                       // dt²·λ·vp
            return lam_v * dpd;
        }
    }
};

// One cell of calculate_grad_vrz2d_fused: everything after the kernel's guards
// (launch/cell_path.h).  Interior box: the guards' physical box, at least
// 2·halo from every edge, so that no tap of the VrzGradAccessor2D stencils
// meets their tap test (kernels.cu vrz2d_fused_grad_box); optional input p_tt
// (slot 0).
//
// ``halo`` is the kernel's own, the value its halo guard tested, handed in
// rather than recomputed: with a second solver.M load of its own the cell's
// tap tests were formed in the other order at order -1 (the two compares of
// ``jx < halo || jx >= nx - halo`` swapped, 16 lines of
// calculate_grad_vrz2d_fused<-1> moved); with the guard's value the split
// kernel keeps its SASS.  An interior path passes Order / 2, the same value.
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void calculate_grad_vrz2d_fused_cell(
    int ix, int iz, int b, int halo,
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
    int spatial_size = solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;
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
    // reconstructed field (the int8 rim came from exactly that).  The source
    // term is removed by vrz2d_utt_source_correction.  p_tt is either
    // precomputed (full store, slot 5 of u_forward) or formed here from the
    // three time levels (bs, ckpt).
    float ptt = optional_output<Path>(p_tt)
        ? p_tt[shift + idx]
        : (p_next[shift + idx] - 2.0f * p_b[idx] + p_prev[shift + idx]);

    float dpdx = gradient<2, Order, X>(p_b, ix, 0, iz, grad_ctx);
    float dpdz = gradient<2, Order, Z>(p_b, ix, 0, iz, grad_ctx);

    float dvpdx = gradient<2, Order, X>(vp_b, ix, 0, iz, grad_ctx);
    float dvpdz = gradient<2, Order, Z>(vp_b, ix, 0, iz, grad_ctx);
    float z1x = gradient<2, Order, X>(inv_z_b, ix, 0, iz, grad_ctx);
    float z1z = gradient<2, Order, Z>(inv_z_b, ix, 0, iz, grad_ctx);

    // ∇·(c) and ∇·(e) recomputed tap-by-tap (transpose of forward gradient).
    float dt2 = solver.dt * solver.dt;
    VrzGradAccessor2D<Order, X, false, Path> cx{p_b, lambda_b, vp_b, z_b, ix, iz, solver.nx, solver.nz, halo, grad_ctx, dt2};
    VrzGradAccessor2D<Order, Z, false, Path> cz{p_b, lambda_b, vp_b, z_b, ix, iz, solver.nx, solver.nz, halo, grad_ctx, dt2};
    VrzGradAccessor2D<Order, X, true, Path>  ex{p_b, lambda_b, vp_b, z_b, ix, iz, solver.nx, solver.nz, halo, grad_ctx, dt2};
    VrzGradAccessor2D<Order, Z, true, Path>  ez{p_b, lambda_b, vp_b, z_b, ix, iz, solver.nx, solver.nz, halo, grad_ctx, dt2};
    float div_c = centered_gradient_stencil<Order>(cx, solver.M, grad_ctx.coeff, grad_ctx.dx)
                + centered_gradient_stencil<Order>(cz, solver.M, grad_ctx.coeff, grad_ctx.dz);
    float div_e = centered_gradient_stencil<Order>(ex, solver.M, grad_ctx.coeff, grad_ctx.dx)
                + centered_gradient_stencil<Order>(ez, solver.M, grad_ctx.coeff, grad_ctx.dz);

    float v = vp_b[idx];
    float inv_z0 = inv_z_b[idx];
    float lam = lambda_b[idx];

    float dp_dvp   = dpdx * dvpdx + dpdz * dvpdz;
    float dp_dinvz = dpdx * z1x  + dpdz * z1z;

    float lam_dt2 = lam * dt2;                      // c and e carry dt² already
    // grad_vp += −dt²·[2λ·p_tt/(dt²·v) − λ·∇p·∇vp − ∇·(λ·vp·∇p)]
    grad_vp_b[idx] += -2.0f * lam * ptt / v + (lam_dt2 * dp_dvp + div_c);
    float g_z  = lam_dt2 * v * v * dp_dinvz
               + div_e * inv_z0 * inv_z0;
    grad_z_b[idx]  += -g_z;
}

template<int Order>
__global__ void calculate_grad_vrz2d_fused(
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
    constexpr int m_static = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : m_static;

    if (ix < halo || ix >= solver.nx - halo || iz < halo || iz >= solver.nz - halo)
        return;

    calculate_grad_vrz2d_fused_cell<Order>(ix, iz, b, halo, f_u_now, lambda_now, p_tt, p_prev,
                                           p_next, vp, z, inv_z, grad_vp, grad_z, grad_ctx, solver);
}

using calculate_grad_vrz2d_fused_fn = void (*)(const float*, const float*, const float*,
    const float*, const float*, const float*, const float*, const float*, float*,
    float*, GradParam, LaplaceParam, SolverContext);
SWEEP_BY_ORDER_DECL(calculate_grad_vrz2d_fused_fn, calculate_grad_vrz2d_fused_by_order);

// The p_tt imaging uses U_{it+1} − 2U_it + U_{it−1}, which at a source cell
// is dt²·rhs + S_it (add_source adds the wavelet to u_next after the step,
// unscaled).  The exact adjoint wants dt²·rhs alone: add back the 2·λ·S/v the
// imaging subtracted.  Same indexing as add_source.
// (Defined in kernels.cu: a definition here is compiled into every TU that
// includes this header.)
__global__ void vrz2d_utt_source_correction(
    float* __restrict__ grad_vp,
    const float* __restrict__ lambda_now,
    const float* __restrict__ vp,
    const float* __restrict__ source,      // (B, nsrc, nt)
    const int* __restrict__ sources_loc,   // (B, nsrc, 2)
    int it,
    int nsrc,
    SolverContext solver
);

#define BUILD_VRZ_ADJOINT_COEFFS(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(build_vrz_adjoint_coeffs_by_order, order, grid, block, __VA_ARGS__)

#define CALCULATE_GRAD_VRZ2D_FUSED(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(calculate_grad_vrz2d_fused_by_order, order, grid, block, __VA_ARGS__)

// Gradient dispatch: the fused functor kernel recomputes ∂p at every stencil tap
// (O(M²) per point), which beats the buffered split path only at low order.
// Measured on RTX 6000 Ada: order 4 ~1.3–2.0x faster, order 8 ~0.8x (slower).
// So fuse for order<=4 and fall back to the split (build+calculate) for order>=6.
#define CALCULATE_GRAD_VRZ2D_AUTO(order, grid, block, P, LAM, PTT, PPREV, PNEXT, VP, Z, INVZ, CX, CZ, EX, EZ, GVP, GZ, GCTX, LCTX, SCTX) \
    do {                                                                                      \
        if ((order) == 2 || (order) == 4) {                                                   \
            CALCULATE_GRAD_VRZ2D_FUSED((order), grid, block,                                  \
                P, LAM, PTT, PPREV, PNEXT, VP, Z, INVZ, GVP, GZ, GCTX, LCTX, SCTX);           \
        } else {                                                                              \
            BUILD_VRZ_GRAD_FIELDS((order), grid, block,                                       \
                P, LAM, VP, Z, CX, CZ, EX, EZ, GCTX, SCTX);                                   \
            CALCULATE_GRAD_VRZ2D((order), grid, block,                                        \
                P, LAM, PTT, PPREV, PNEXT, CX, CZ, EX, EZ, VP, Z, INVZ, GVP, GZ, GCTX, LCTX, SCTX); \
        }                                                                                     \
    } while (0)
