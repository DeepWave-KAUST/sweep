#pragma once
#include "../../launch/by_order.cuh"
#include "../../launch/cell_path.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include "../../operators/laplace.cuh"
#include "../../operators/gradient.cuh"
#include "../../common/context.h"
#include "../../common/acoustic.h"

// The indices of one cell, as the acoustic2d kernels decode them, handed to a
// _cell body (launch/cell_path.h) in one by-value struct rather than as three
// int parameters (as elastic_tti_2nd2d's CellIndex2): nvcc orders a compare's
// operands by kind, and a bare int parameter ranks below a load, so the cells'
// tests on ix / iz (the air test, the imaging boxes) would be emitted with
// their operands swapped.  A field of a by-value struct is a load, ranked like
// the kernel's own decoded index, and the split kernels keep their SASS
// (docs/dev/host_core.md rule 7).  On the host it is free.
struct Acoustic2dCellIndex {
    int ix, iz, b;
};

// Accessor returning (a · psi) at a stencil tap: a is a 1-D profile (neighbour
// stride 1 along the differencing axis), psi a 2-D field at linear index idx
// with the given stride.  Feeding this to centered_gradient_stencil computes the
// FUSED product derivative  d(a·psi)/dx  in a single stencil — matching the
// eager reference grad_op(a*psi) (and deepwave's DIFFX1(AX_PSIX)).  Replaces the
// product-rule split  a·d(psi) + d(a)·psi, which needs d(psi) AND d(a) held live
// at once -> higher register pressure.
struct AProductAccessor {
    const float* __restrict__ a;
    const float* __restrict__ psi;
    int a_pos;
    int idx;
    int psi_stride;
    __device__ __forceinline__ float operator()(int offset) const {
        return a[a_pos + offset] * psi[idx + offset * psi_stride];
    }
};

// Slab-aware variant of AProductAccessor: the tap's axis coordinate maps
// through AuxSlab::rd(), so taps outside the stored slab read element 0 —
// their profile weight a[...] is exactly zero there, so the value is
// irrelevant and the FLOAT expression tree is unchanged (same contraction).
struct AProductSlabAccessor {
    const float* __restrict__ a;
    const float* __restrict__ psi;
    int a_pos;
    int64_t pre;    // index contribution of the non-differencing axes
    int64_t step;   // slab stride along the differencing axis
    SolverContext::AuxSlab slab;
    __device__ __forceinline__
    float operator()(int offset) const {
        return a[a_pos + offset] * psi[pre + (int64_t)slab.rd(a_pos + offset) * step];
    }
};

template<int Order>
__device__ __forceinline__
float fused_d_aPsi_slab(const float* __restrict__ a, const float* __restrict__ psi,
                        int a_pos, int64_t pre, int64_t step,
                        const SolverContext::AuxSlab& slab,
                        int M, const float* __restrict__ coeff, float h)
{
    return centered_gradient_stencil<Order>(
        AProductSlabAccessor{a, psi, a_pos, pre, step, slab}, M, coeff, h);
}

template<int Order>
__device__ __forceinline__
float fused_d_aPsi(const float* __restrict__ a, const float* __restrict__ psi,
                   int a_pos, int idx, int psi_stride,
                   int M, const float* __restrict__ coeff, float h)
{
    return centered_gradient_stencil<Order>(
        AProductAccessor{a, psi, a_pos, idx, psi_stride}, M, coeff, h);
}

#define ACOUSTIC2D(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(acoustic2nd_by_order, order, grid, block, __VA_ARGS__)




// FUSED exact adjoint: ONE launch, no scratch (recompute g_* inline at each tap),
// writes next psi/zeta to SEPARATE buffers (double-buffer) -> race-free + ~forward
// bandwidth.  Caller swaps psi/zeta via swap_aux() each step.
#define ACOUSTIC2D_ADJOINT_FUSED(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(acoustic2nd_adjoint_fused_by_order, order, grid, block, __VA_ARGS__)

// Pre-pass: clear air cells (above per-column topo surface).  Launched
// BEFORE acoustic2nd so the main kernel can early-return on air cells
// without writing any aux field — eliminating intra-launch RAW races
// between air-zeroing and PML stencil reads.  See sweep VTI history.
// (Defined in kernels.cu: a definition here is compiled into every TU that
// includes this header.)
__global__ void acoustic2d_air_clear_kernel(
    AcousticWavefieldPointer wf,
    bool save_all_wavefields,
    float* __restrict__ u_this,
    SolverContext solver
);

#define ACOUSTIC2D_NOPML(order, grid, block, ...) \
    SWEEP_LAUNCH_BY_ORDER(acoustic2nd_nopml_by_order, order, grid, block, __VA_ARGS__)

// The acoustic2d forward and adjoint steps (forward_split.cu, adjoint_split.cu):
// the interior box plus one launch over the CPML ring around it, every order
// (orders above 8 through the runtime-order instantiation).  The single-launch
// kernels below stay for visco_acoustic2d.
void launch_acoustic2d_forward(
    int order, AcousticWavefieldPointer wf, float* u_this, const float* vp,
    LaplaceParam lap_ctx, GradParam grad_ctx, GradParam grad_ctx_x, GradParam grad_ctx_z,
    AcousticCPMLPointer cpml, SolverContext ctx);
void launch_acoustic2d_adjoint(
    int order, AcousticWavefieldPointer wf, const float* vp, LaplaceParam lap_ctx,
    GradParam grad_ctx_x, GradParam grad_ctx_z, AcousticCPMLPointer cpml, SolverContext ctx,
    float* psix_out, float* psiz_out, float* zetax_out, float* zetaz_out,
    const float* grad_forward_img, float* grad_out);

template<int Order>
__global__ void acoustic2nd(
    AcousticWavefieldPointer wf,
    bool save_all_wavefields,
    float* __restrict__ u_this,
    const float* __restrict__ vp,
    LaplaceParam lap_ctx,
    GradParam grad_ctx,
    GradParam grad_ctx_x,
    GradParam grad_ctx_z,
    AcousticCPMLPointer cpml,
    SolverContext solver
){
    int ix = blockIdx.x * blockDim.x + threadIdx.x + solver.x_base;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;
    int b  = blockIdx.z;

    if (ix >= solver.x_end() || iz >= solver.nz) return;

    constexpr bool is_runtime = (Order == -1);
    constexpr int  M_static  = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : M_static;

    if (ix < halo || ix >= solver.nx - halo ||
        iz < halo || iz >= solver.nz - halo)
        return;

    int spatial_size = solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;

    auto f = wf.offset(b, spatial_size);

    // Irregular free-surface topography (vacuum staircase / image method):
    // any cell strictly above the per-column surface row is air.  Mirror
    // Python's ``zero_above_topo`` — clear the wavefield and any CPML aux
    // fields, then skip the FD update.  Solid cells just below the surface
    // see these zeros through the stencil, which is what reproduces the
    // ``p=0`` boundary condition.
    // Air cells were already cleared by acoustic2d_air_clear_kernel (a
    // separate pre-pass launch).  Just early-return here — no writes —
    // so this kernel only stencil-reads psix/psiz that the prior launch
    // finished writing.
    if (solver.has_topo && iz < solver.topo_rows[ix]) {
        return;
    }

    float* u_this_b = u_this ? u_this + b * spatial_size : nullptr;
    const float* vp_b = vp + b * spatial_size;

    float lap_x = laplace<2, Order, X>(f.u_now, ix, 0, iz, lap_ctx);
    float lap_z = laplace<2, Order, Z>(f.u_now, ix, 0, iz, lap_ctx);

    float v  = vp_b[idx];
    float v2_dt2 = (v * v) * solver.dt * solver.dt;

    // Position-based PML / interior split. ax/bx coefficient arrays are
    // exactly zero outside the PML band (which ends pad + halo from the edge),
    // but the CPML terms are not: the d(a psi)/dx taps reach halo cells past
    // the band and dbxdx (np.gradient of bx) is nonzero one cell past it.  So
    // the bare Laplacian is only exact from pad + 2 halo on -- the bound the
    // adjoint's pure_interior uses; cutting at pad + halo dropped those terms
    // on the halo cells next to every band (stronger reflection off the
    // CPML, and a forward the adjoint is not the transpose of).  Skipping the
    // PML update beyond the bound avoids ~8 aux-field loads/stores per cell.
    // The check is warp-coherent (same outcome for 32 consecutive ix values),
    // so warps diverge only at the band boundary.
    //
    // These are the ``phys_*()`` bounds spelled out against ``halo`` rather
    // than ``solver.M``, so the static-M specialisation keeps folding them
    // into compile-time constants.  A DD cut face carries only the halo strip
    // with zero PML coefficients, so its interior must take the fast path too
    // — otherwise the algebraically-equal zero-coefficient PML branch reorders
    // the FMAs and seeds ulp drift.  With cut_mask == 0 every bound collapses
    // to the per-edge ``padLo/padHi + halo`` (and, with fs_faces == -1, to the
    // legacy ``abcn + halo`` / free-surface form), bit-for-bit.
    int pml_x0 = solver.cut_x_lo() ? halo : solver.padLo(2) + halo;
    int pml_x1 = solver.nx - (solver.cut_x_hi() ? halo : solver.padHi(2) + halo);
    int pml_z0 = solver.cut_z_lo() ? halo : solver.padLo(0) + halo;
    int pml_z1 = solver.nz - (solver.cut_z_hi() ? halo : solver.padHi(0) + halo);
    // pml_x0 + halo on a band face, pml_x0 (= halo) on a cut face.
    int fast_x0 = solver.cut_x_lo() ? pml_x0 : pml_x0 + halo;
    int fast_x1 = solver.cut_x_hi() ? pml_x1 : pml_x1 - halo;
    int fast_z0 = solver.cut_z_lo() ? pml_z0 : pml_z0 + halo;
    int fast_z1 = solver.cut_z_hi() ? pml_z1 : pml_z1 - halo;
    bool in_pml = (ix < fast_x0) || (ix >= fast_x1) || (iz < fast_z0) || (iz >= fast_z1);

    if (!in_pml) {
        f.u_next[idx] = 2.0f * f.u_now[idx] - f.u_prev[idx] +
                        v2_dt2 * (lap_x + lap_z);
        if (u_this_b != nullptr)
            u_this_b[idx] = (v * v) * (lap_x + lap_z);
        return;
    }

    float w_sum = 0.0f;

    // Per-axis split of the PML update.  The legacy union gate ran BOTH
    // axis expressions for every frame cell, so the compute band of an axis
    // extends one halo past its coefficient band: a frame cell within halo
    // of the band edge still picks up nonzero fused-tap terms (a·psi taps
    // reach into the band; dbxdx has one extra cell of support).  Beyond
    // that the axis expression collapses to the bare Laplacian term
    // bit-for-bit and its aux fields stay untouched zeros -- which is what
    // allows psi/zeta to live in per-axis slabs (width pad + 3*halo + 1;
    // fused taps from compute-band cells reach at most pad + 3*halo - 1).
    bool cx = (ix < pml_x0 + halo) || (ix >= pml_x1 - halo);
    bool cz = (iz < pml_z0 + halo) || (iz >= pml_z1 - halo);

    // X direction.  Race-free: read psix at neighbours, write the NEXT
    // psix to a separate buffer (psixn) when double-buffering; fall back to
    // in-place when psixn is null (equations that have not opted in).
    if (cx) {
        float ax_ = cpml.ax[ix];
        float bx_ = cpml.bx[ix];
        float dbxdx_ = cpml.dbxdx[ix];
        float dudx = gradient<2, Order, X>(f.u_now, ix, 0, iz, grad_ctx);
        // rd(): on a DD cut tile the compute band reaches cut-side columns
        // that have NO slab storage (slab width 0 on cut faces); map() would
        // hand them a NEGATIVE offset, and the unguarded psix/zetax stores
        // below then ALIASED into other rows' slab cells (racing their
        // owners with +/-0 -- the coefficients are zero here) or ran off
        // the front of the tensor.  rd() clamps the read base in-bounds
        // (zero-weight reads, value irrelevant) and stored() skips the
        // stores, whose written value is exactly the +/-0 they clobbered
        // with.  Single-domain: every cx cell is stored, bit-identical.
        int64_t xi = solver.aux_rd_x2(iz, ix);
        float daipxix_dx = fused_d_aPsi<Order>(cpml.ax, f.psix, ix, (int)xi, grad_ctx.sx, halo, grad_ctx.coeff, grad_ctx.dx);
        float tmpx = ((1.0f+bx_)*lap_x + dbxdx_*dudx) + daipxix_dx;
        w_sum += (1.0f+bx_) * tmpx + ax_ * f.zetax[xi];
        if (solver.aux_x.stored(ix)) {
            (f.psixn ? f.psixn : f.psix)[xi]  = bx_ * dudx + ax_ * f.psix[xi];
            f.zetax[xi] = bx_ * tmpx + ax_ * f.zetax[xi];
        }
    } else {
        w_sum += lap_x;
    }

    // Z direction
    if (cz) {
        float az_ = cpml.az[iz];
        float bz_ = cpml.bz[iz];
        float dbzdz_ = cpml.dbzdz[iz];
        float dudz = gradient<2, Order, Z>(f.u_now, ix, 0, iz, grad_ctx);
        // See the cx branch: rd() + stored() gate (z cuts do not exist in
        // 2-D DD v1, but the invariant is per-axis, not per-configuration).
        int64_t zi = solver.aux_rd_z2(iz, ix);
        float daipsiz_dz = fused_d_aPsi<Order>(cpml.az, f.psiz, iz, (int)zi, grad_ctx.sz, halo, grad_ctx.coeff, grad_ctx.dz);
        float tmpz = ((1.0f+bz_)*lap_z + dbzdz_*dudz) + daipsiz_dz;
        w_sum += (1.0f+bz_) * tmpz + az_ * f.zetaz[zi];
        if (solver.aux_z.stored(iz)) {
            (f.psizn ? f.psizn : f.psiz)[zi]  = bz_ * dudz + az_ * f.psiz[zi];
            f.zetaz[zi] = bz_ * tmpz + az_ * f.zetaz[zi];
        }
    } else {
        w_sum += lap_z;
    }

    f.u_next[idx] =
        2.0f * f.u_now[idx] -
        f.u_prev[idx] +
        v2_dt2 * w_sum;

    // The vp image is the update actually applied, v^2 * w_sum: on the halo
    // cells next to a band (now on this branch) w_sum is not the bare
    // Laplacian, and boundary saving's u_tt images exactly this.
    if (u_this_b != nullptr)
        u_this_b[idx] = (v * v) * w_sum;
}

using acoustic2nd_fn = void (*)(AcousticWavefieldPointer, bool, float*, const float*,
    LaplaceParam, GradParam, GradParam, GradParam, AcousticCPMLPointer, SolverContext);
SWEEP_BY_ORDER_DECL(acoustic2nd_fn, acoustic2nd_by_order);





// ---------------------------------------------------------------------------
// FUSED exact discrete adjoint — single kernel, NO scratch.
// Same math as prepare/apply but the per-cell scratch (g_l/g_g/g_q) is
// recomputed INLINE at each stencil tap from the *current* adjoint fields,
// instead of being materialised in global memory.  Reads current
// lambda(u_now)/psi/zeta at idx+neighbours, writes next-step lambda (u_next)
// and the next-step aux into SEPARATE buffers (psi*_out/zeta*_out) -> read-old
// / write-new, exactly like the forward time-step, so there is no race even
// though aux is now read at neighbours.  Caller must double-buffer the aux and
// swap (psi*_out/zeta*_out) <-> (f.psi*/f.zeta*) each step.
// Each tap is read once and feeds all three transposed stencils
// (Lx(g_lx), Dx(g_gx), Dx(g_qx)) -> bandwidth-optimal (no 6/9-field round-trip).
template<int Order>
__global__ void acoustic2nd_adjoint_fused(
    AcousticWavefieldPointer wf,
    const float* __restrict__ vp,
    LaplaceParam lap_ctx,
    GradParam grad_ctx_x,
    GradParam grad_ctx_z,
    AcousticCPMLPointer cpml,
    SolverContext solver,
    float* __restrict__ psix_out,
    float* __restrict__ psiz_out,
    float* __restrict__ zetax_out,
    float* __restrict__ zetaz_out,
    const float* __restrict__ grad_forward_img,  // u_forward[it+1] (vp^2 Lap u), or nullptr
    float* __restrict__ grad_out                 // vp gradient accumulator, or nullptr
){
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iz = blockIdx.y * blockDim.y + threadIdx.y;
    int b  = blockIdx.z;
    if (ix >= solver.nx || iz >= solver.nz) return;

    constexpr bool is_runtime = (Order == -1);
    constexpr int  M_static  = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : M_static;
    if (ix < halo || ix >= solver.nx - halo ||
        iz < halo || iz >= solver.nz - halo) return;
    if (solver.has_topo && iz < solver.topo_rows[ix]) return;

    int sp = solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;
    int oidx = b * sp + idx;
    auto f = wf.offset(b, sp);
    const float* vpb = vp + b * sp;
    int sz = solver.nx;                       // z-stride
    float dt2 = solver.dt * solver.dt;
    const float* lc = lap_ctx.coeff;          // [c0 (centre, unused), c1, ..., cM]
    const float* gc = grad_ctx_x.coeff;       // [_, c1, ..., cM]  (antisymmetric)
    float invdx2 = 1.0f / (lap_ctx.dx * lap_ctx.dx);
    float invdz2 = 1.0f / (lap_ctx.dz * lap_ctx.dz);
    float invdx  = 1.0f / lap_ctx.dx;
    float invdz  = 1.0f / lap_ctx.dz;

    float gun = f.u_now[idx];

    // FUSED vp-gradient imaging (lagged one step): at kernel entry u_now holds the
    // post-source adjoint field of step it+1, so accumulate the imaging correlation
    // for that step here instead of a separate calculate_grad pass.  Bit-identical
    // to calculate_grad (same operands, same op order); halo/air cells skipped above
    // carry adjoint==0, so omitting their imaging contributes exactly 0.
    // Physical-box guard: cells outside it are cropped by EdgePadding.backward.
    if (grad_out != nullptr &&
        ix >= solver.phys_x0() && ix < solver.phys_x1() &&
        iz >= solver.phys_z0() && iz < solver.phys_z1())
        grad_out[oidx] += 2.f * solver.dt * solver.dt
                        * grad_forward_img[oidx] * gun / vpb[idx];

    float c0c = vpb[idx]; c0c = c0c * c0c * dt2;
    float gw  = c0c * gun;                     // c * lambda at idx

    // gw at a linear index n  (c[n]*lambda[n])
    #define GW_AT(n) ( vpb[n]*vpb[n]*dt2 * f.u_now[n] )

    // Interior fast-path: aux all 0, g_lx=g_lz=gw -> 2L - L_prev + Lap(gw).
    // On a DD cut side the bound collapses from abcn + 2*halo to halo: a
    // cut clears the global PML band, so cut-adjacent cells are genuine
    // interior cells and must take the SAME fast path (same FP expression)
    // as the matching single-domain cells — taps read lambda from the
    // exchanged M-halo and vp from the tile model's halo slice.
    // + 1: dbdx (np.gradient of b) is nonzero one cell past the band, the
    // forward applies it there, and its transpose reaches M cells further.
    bool pure_interior =
        (ix >= (solver.cut_x_lo() ? halo : solver.padLo(2) + 2 * halo + 1)) &&
        (ix < solver.nx - (solver.cut_x_hi() ? halo : solver.padHi(2) + 2 * halo + 1)) &&
        (iz >= (solver.cut_z_lo() ? halo : solver.padLo(0) + 2 * halo + 1)) &&
        (iz < solver.nz - (solver.cut_z_hi() ? halo : solver.padHi(0) + 2 * halo + 1));
    if (pure_interior) {
        // Lap(gw) in difference form, as laplace_diff (operators/laplace.cuh)
        float lapx = 0.0f, lapz = 0.0f;
        #pragma unroll
        for (int k = 1; k <= halo; ++k) {
            lapx += lc[k] * (tap_diff(GW_AT(idx + k), gw)      + tap_diff(GW_AT(idx - k), gw));
            lapz += lc[k] * (tap_diff(GW_AT(idx + k * sz), gw) + tap_diff(GW_AT(idx - k * sz), gw));
        }
        f.u_next[idx] = 2.0f * gun - f.u_prev[idx] + lapx * invdx2 + lapz * invdz2;
        // Interior aux stays 0: both psi/zeta double-buffers are zero-allocated
        // and no path ever writes a non-zero into the deep interior, so the
        // out-buffers are already 0 here — skip the 4 redundant full-grid zero
        // writes (mirrors the forward kernel's interior early-return; the only
        // readers are PML-band stencils, which read the *input* psi=0).
        return;
    }

    float ax_ = cpml.ax[ix], az_ = cpml.az[iz];
    float bx_ = cpml.bx[ix], bz_ = cpml.bz[iz];
    // Transpose of the FUSED forward term daipxix = d(ax·psix)/dx.  Its exact
    // transpose w.r.t. psix is  -ax·d(gtmp)/dx  (single antisymmetric stencil of
    // gtmp, ax pulled to the centre) — NOT the product-rule pair
    // -d(ax·gtmp)/dx + daxdx·gtmp the old split forward needed.  So daxdx/dazdz
    // are no longer required, and Dx_gqx/Dz_gqz below carry d(gtmp) (un-scaled).

    float gtmpx0 = bx_ * f.zetax[idx] + (1.0f + bx_) * gw;
    float gtmpz0 = bz_ * f.zetaz[idx] + (1.0f + bz_) * gw;

    // local g_tmp / g_l / g_g / g_q at a tap, given the 1D PML index for that axis
    #define GTMP_X(n, nix) ( cpml.bx[nix]*f.zetax[n] + (1.0f+cpml.bx[nix])*(vpb[n]*vpb[n]*dt2)*f.u_now[n] )
    #define GTMP_Z(n, niz) ( cpml.bz[niz]*f.zetaz[n] + (1.0f+cpml.bz[niz])*(vpb[n]*vpb[n]*dt2)*f.u_now[n] )

    // X-direction: Lx(g_lx), Dx(g_gx), Dx(g_qx); one read per tap.
    // Lx((1+b) gtmp) in difference form around its centre tap (operators/laplace.cuh)
    float lx0 = (1.0f + bx_) * gtmpx0;
    float Lx_glx = 0.0f;
    float Dx_ggx = 0.0f, Dx_gqx = 0.0f;
    #pragma unroll
    for (int k = 1; k <= halo; ++k) {
        int np = idx + k, nm = idx - k, nixp = ix + k, nixm = ix - k;
        float tp = GTMP_X(np, nixp), tm = GTMP_X(nm, nixm);
        float bxp = cpml.bx[nixp], bxm = cpml.bx[nixm];
        Lx_glx += lc[k] * (tap_diff((1.0f + bxp) * tp, lx0) + tap_diff((1.0f + bxm) * tm, lx0));
        Dx_ggx += gc[k] * ((bxp * f.psix[np] + cpml.dbxdx[nixp] * tp)
                         - (bxm * f.psix[nm] + cpml.dbxdx[nixm] * tm));
        Dx_gqx += gc[k] * (tp - tm);   // d(gtmp)/dx (ax applied at psix_out)
    }
    Lx_glx *= invdx2; Dx_ggx *= invdx; Dx_gqx *= invdx;

    // Z-direction
    float lz0 = (1.0f + bz_) * gtmpz0;
    float Lz_glz = 0.0f;
    float Dz_ggz = 0.0f, Dz_gqz = 0.0f;
    #pragma unroll
    for (int k = 1; k <= halo; ++k) {
        int np = idx + k * sz, nm = idx - k * sz, nizp = iz + k, nizm = iz - k;
        float tp = GTMP_Z(np, nizp), tm = GTMP_Z(nm, nizm);
        float bzp = cpml.bz[nizp], bzm = cpml.bz[nizm];
        Lz_glz += lc[k] * (tap_diff((1.0f + bzp) * tp, lz0) + tap_diff((1.0f + bzm) * tm, lz0));
        Dz_ggz += gc[k] * ((bzp * f.psiz[np] + cpml.dbzdz[nizp] * tp)
                         - (bzm * f.psiz[nm] + cpml.dbzdz[nizm] * tm));
        Dz_gqz += gc[k] * (tp - tm);   // d(gtmp)/dz (az applied at psiz_out)
    }
    Lz_glz *= invdz2; Dz_ggz *= invdz; Dz_gqz *= invdz;

    f.u_next[idx] = 2.0f * gun - f.u_prev[idx]
                  + (Lx_glx + Lz_glz - Dx_ggx - Dz_ggz);
    psix_out[oidx]  = ax_ * (f.psix[idx] - Dx_gqx);
    psiz_out[oidx]  = az_ * (f.psiz[idx] - Dz_gqz);
    zetax_out[oidx] = ax_ * (f.zetax[idx] + gw);
    zetaz_out[oidx] = az_ * (f.zetaz[idx] + gw);
    #undef GW_AT
    #undef GTMP_X
    #undef GTMP_Z
}

using acoustic2nd_adjoint_fused_fn = void (*)(AcousticWavefieldPointer, const float*,
    LaplaceParam, GradParam, GradParam, AcousticCPMLPointer, SolverContext, float*,
    float*, float*, float*, const float*, float*);
SWEEP_BY_ORDER_DECL(acoustic2nd_adjoint_fused_fn, acoustic2nd_adjoint_fused_by_order);

// One cell of acoustic2nd_nopml: everything after the kernel's guards
// (launch/cell_path.h).  No PML branch and no air test (the reconstruction
// updates every cell inside the boundary band); the one run-time test is the
// fused imaging's.  Interior box (kernels.cu acoustic2nd_nopml_box): the
// guards' box and, with the imaging on, the imaging test's box inside it;
// optional output: grad.
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__
void acoustic2nd_nopml_cell(
    Acoustic2dCellIndex cell,
    const AcousticWavefieldPointer& wf,
    const float* __restrict__ vp,
    const LaplaceParam& lap_ctx,
    const SolverContext& solver,
    const float* __restrict__ adj,
    float* __restrict__ grad,
    int save_width
) {
    const int ix = cell.ix, iz = cell.iz, b = cell.b;

    int spatial_size = solver.nx * solver.nz;
    int idx = iz * solver.nx + ix;

    auto f = wf.offset(b, spatial_size);

    const float* vp_b     = vp     + b * spatial_size;

    float w_sum = 0.0f;

    float lap_x = laplace<2, Order, X>(f.u_now, ix, 0, iz, lap_ctx);
    float lap_z = laplace<2, Order, Z>(f.u_now, ix, 0, iz, lap_ctx);

    w_sum = lap_x + lap_z;

    float v  = vp_b[idx];
    const float u0 = f.u_now[idx];
    const float up = f.u_prev[idx];

    const float un =
        2.0f * u0 -
        up +
        (v * v) * solver.dt * solver.dt * w_sum;
    f.u_next[idx] = un;

    if (optional_output<Path>(grad)) {
        // Physical box minus the restore strips [phys0, phys0 + save_width)
        // of every non-cut face (cut faces: no strip, box starts at M).
        const int ix0 = solver.cut_x_lo() ? solver.phys_x0() : solver.phys_x0() + save_width;
        const int ix1 = solver.cut_x_hi() ? solver.phys_x1() : solver.phys_x1() - save_width;
        const int iz0 = solver.cut_z_lo() ? solver.phys_z0() : solver.phys_z0() + save_width;
        const int iz1 = solver.cut_z_hi() ? solver.phys_z1() : solver.phys_z1() - save_width;
        if (interior_path<Path> || (ix >= ix0 && ix < ix1 && iz >= iz0 && iz < iz1)) {
            const float* adj_b  = adj  + b * spatial_size;
            float*       grad_b = grad + b * spatial_size;
            // Verbatim calculate_grad_utt with this step's operands:
            // u_forward_now = un (w(it-1)), u_forward_prev = u0 (w(it)),
            // u_forward_next = up (w(it+1)).
            float u_tt = (un - 2*u0 + up) / (solver.dt*solver.dt);
            grad_b[idx] += 2.f * solver.dt * solver.dt * u_tt * adj_b[idx] / v;
        }
    }

}

template<int Order>
__global__ void acoustic2nd_nopml(
    AcousticWavefieldPointer wf,
    const float* __restrict__ vp,
    LaplaceParam lap_ctx,
    SolverContext solver,
    // Fused boundary-saving vp-gradient imaging (nullptr = reconstruction
    // only).  Images the computed cells the strip restore will not overwrite;
    // the strips themselves are imaged by calculate_grad_utt_band afterwards.
    const float* __restrict__ adj,
    float* __restrict__ grad,
    int save_width
) {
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

    // Per-face boundary band, from the two independent reasons a face can be
    // narrow:
    //   * DD cut face -> only the stencil halo M.  The cut-adjacent cells are
    //     computed by plain reverse leapfrog reading the per-step exchanged
    //     M-halo of u_now (no PML there; restore skips the cut-face strip).
    //   * free surface (0 pad) -> only the 2*M image halo.
    //   * PML face -> pad + 2*M + 1.
    // Cut wins; with cut_mask == 0 this is exactly the dev per-edge band, and
    // with fs_faces == -1 on top of that, the legacy halo/top_halo.
    int bx_lo = solver.cut_x_lo() ? M : (solver.padLo(2) > 0 ? solver.padLo(2) + 2*M + 1 : 2*M);
    int bx_hi = solver.cut_x_hi() ? M : (solver.padHi(2) > 0 ? solver.padHi(2) + 2*M + 1 : 2*M);
    int bz_lo = solver.cut_z_lo() ? M : (solver.padLo(0) > 0 ? solver.padLo(0) + 2*M + 1 : 2*M);
    int bz_hi = solver.cut_z_hi() ? M : (solver.padHi(0) > 0 ? solver.padHi(0) + 2*M + 1 : 2*M);
    if (ix < bx_lo || ix >= solver.nx - bx_hi || iz < bz_lo || iz >= solver.nz - bz_hi)
        return;

    acoustic2nd_nopml_cell<Order>(Acoustic2dCellIndex{ix, iz, b}, wf, vp, lap_ctx, solver, adj,
                                  grad, save_width);
}

using acoustic2nd_nopml_fn = void (*)(AcousticWavefieldPointer, const float*,
    LaplaceParam, SolverContext, const float*, float*, int);
SWEEP_BY_ORDER_DECL(acoustic2nd_nopml_fn, acoustic2nd_nopml_by_order);

__global__ void calculate_grad(
    const float* __restrict__ u_forward,  // (nt, B, nz, nx)
    const float* __restrict__ u_backward, // (nt, B, nz, nx)
    const float* __restrict__ vp,        // (B, nz, nx)
    float* __restrict__ grad,             // (B, nz, nx)
    int nx, int nz, float dt,
    int x0, int x1, int z0, int z1        // physical box (imaging skipped outside)
);

__global__ void calculate_grad_utt(
    const float* __restrict__ u_forward_next,  // (nt, B, nz, nx)
    const float* __restrict__ u_forward_now,  // (nt, B, nz, nx)
    const float* __restrict__ u_forward_prev,  // (nt, B, nz, nx)
    const float* __restrict__ u_backward, // (nt, B, nz, nx)
    const float* __restrict__ vp,        // (B, nz, nx)
    float* __restrict__ grad,             // (B, nz, nx)
    int nx, int nz, float dt,
    int x0, int x1, int z0, int z1
);

// Strip-only twin of calculate_grad_utt: images the per-face restore strips
// of the physical box (width w* per face, 0 on a DD cut face) -- the cells the
// fused acoustic2nd_nopml imaging leaves to the post-restore pass.  One thread
// per strip cell; grid = (ceil(n_strip / block), B).
__global__ void calculate_grad_utt_band(
    const float* __restrict__ u_forward_next,
    const float* __restrict__ u_forward_now,
    const float* __restrict__ u_forward_prev,
    const float* __restrict__ u_backward,
    const float* __restrict__ vp,
    float* __restrict__ grad,
    int nx, int nz, float dt,
    int x0, int x1, int z0, int z1,
    int wxl, int wxh, int wzl, int wzh
);

// Source illumination is the pseudo-Hessian sum_t u_tt^2 and receiver
// illumination sum_t lambda^2, both over the PHYSICAL box -- the same quantity
// and the same cells whichever memory strategy produced the wavefield.
//
// The full/checkpoint store already holds u_tt (``calculate_grad`` documents it
// as "stored as vp^2 * Lap(u)"), so those callers pass it as ``u_forward_next``
// and leave the other two null. Boundary saving holds the raw reconstructed
// pressure at three time levels instead, and passes all three: this kernel then
// forms u_tt itself, with the same expression and operand order as
// ``calculate_grad_utt_band``. Before this, the two paths accumulated
// sum_t u_tt^2 and sum_t u^2 respectively -- one attribute, two physical
// quantities, ~3e10 apart, chosen by a memory knob.
__global__ void accumulate_illumination_2d(
    const float* __restrict__ u_forward_next,
    const float* __restrict__ u_forward_now,     // null => u_forward_next IS u_tt
    const float* __restrict__ u_forward_prev,
    const float* __restrict__ u_backward,
    float* __restrict__ source_illumination,
    float* __restrict__ receiver_illumination,
    int nx, int nz, float dt,
    int x0, int x1, int z0, int z1
);

__global__ void accumulate_adcig_2d(
    const float* __restrict__ u_forward,
    const float* __restrict__ u_backward,
    float* __restrict__ adcig,           // (nlag, B, nz, nx) runtime-padded
    int nlag, int max_lag,
    int B, int nx, int nz
);

__global__ void accumulate_source_grad_2d(
    const float* __restrict__ u_backward,   // (B, nz, nx)
    float* __restrict__ grad_source,        // (B, nsrc, nt)
    const int* __restrict__ sources_loc,    // (B, nsrc, 2)
    int it,
    int nsrc,
    SolverContext solver
);
