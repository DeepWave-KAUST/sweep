// 3-D acoustic adjoint step as two launches: the pure-interior box and the PML
// shell around it.
//
// One kernel over the whole grid would carry the CPML transpose in every
// thread, so the interior would run at the PML path's register count and
// occupancy, and every shell cell would read and write all six psi/zeta fields
// although it sits in one axis' band.  Here:
//
//   interior  L_prev = 2 L - L_next + Lap(g),  g = vp^2 dt^2 L, one thread per
//             cell, over the pure-interior box only;
//   shell     the CPML transpose, per axis: an axis whose taps cannot touch a
//             non-zero a/b/db takes the plain Laplacian of g and leaves that
//             axis' psi/zeta untouched.  b is 0 off-band and a is masked to the
//             band, but db = np.gradient(b) leaks one cell into the physical
//             box (equations/pml.py; Acoustic3D has no sigma=0 buffer) and the
//             CPML path reads db at its taps -- so the per-axis test keeps an
//             M+1 margin, one more than the pure-interior box.  Out there the
//             CPML terms vanish and the untouched psi/zeta stay at the zero both
//             double buffers start from.
//
// The shell runs over the six slabs around the box (all the computed cells when
// the box is empty).  Blocks are 32x1x8, deep in z, so the z-taps of a block's
// cells are reused in L1; the x slabs, a few cells wide, take 8x4x8.
//
// Host core: the interior kernel is split per launch/cell_path.h (decode +
// guards in the kernel, the body in a _cell) and launched through a row
// launcher (SWEEP_LAUNCH_ROWS) that runs each row's cells as one SIMD loop
// over that same body.  The shell stays scalar.
#include "kernels.cuh"
#include "../../launch/launch.h"   // SWEEP_LAUNCH, SWEEP_LAUNCH_ROWS
#include "../../launch/box.cuh"
#include "../../launch/cell_path.h"   // CellPath
#include "../../common/host_rows.h"   // box_cell_at, box_launch_rows (host core only)
#include "../../../core/check.h"

namespace {

using fdtd::Box;

// The indices of one cell as fdtd::box_cell decodes them, handed to a _cell
// body in one by-value struct rather than as four int parameters: nvcc orders
// a compare's operands by kind, a bare int parameter below a load, so with
// ints the split kernel would not keep its SASS (elastic_tti_sg3d CellIndex3,
// docs/dev/host_core.md rule 7).  On the host it is free.
struct A3dCell { int ix, iy, iz, b; };

// --------------------------------------------------------------------------
// interior, one thread per cell
// --------------------------------------------------------------------------
// One cell of adj3d_interior_percell: everything after the kernel's guards
// (launch/cell_path.h), with the stencil half order it computes first.
// Interior path: the cell is in the physical box, so the imaging test is the
// optional output alone; optional output: grad_out.
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__ void adj3d_interior_percell_cell(
    A3dCell cell, const AcousticWavefieldPointer& wf, const float* __restrict__ vp,
    const LaplaceParam& lap_ctx, const SolverContext& solver,
    const float* __restrict__ grad_forward_img, float* __restrict__ grad_out)
{
    constexpr bool is_runtime = (Order == -1);
    const int halo = is_runtime ? solver.M : Order / 2;
    const int ix = cell.ix, iy = cell.iy, iz = cell.iz, b = cell.b;

    int sy = solver.nx, sz = solver.nx * solver.ny, sp = sz * solver.nz;
    int idx = iz * sz + iy * sy + ix;
    int oidx = b * sp + idx;
    auto f = wf.offset(b, sp);
    const float* vpb = vp + b * sp;
    float dt2 = solver.dt * solver.dt;
    const float* lc = lap_ctx.coeff;          // [c0 (centre, unused), c1, ..., cM]
    float invdx2 = 1.0f / (lap_ctx.dx * lap_ctx.dx);
    float invdy2 = 1.0f / (lap_ctx.dy * lap_ctx.dy);
    float invdz2 = 1.0f / (lap_ctx.dz * lap_ctx.dz);

    float gun = f.u_now[idx];
    bool image;
    if constexpr (interior_path<Path>)
        image = optional_output<Path>(grad_out);
    else
        image = grad_out != nullptr &&
            ix >= solver.phys_x0() && ix < solver.phys_x1() &&
            iy >= solver.phys_y0() && iy < solver.phys_y1() &&
            iz >= solver.phys_z0() && iz < solver.phys_z1();
    if (image)
        grad_out[oidx] += 2.f * solver.dt * solver.dt
                        * grad_forward_img[oidx] * gun / vpb[idx];
    float c0c = vpb[idx]; c0c = c0c * c0c * dt2;
    float gw = c0c * gun;
#define GW_AT(n) ( vpb[n]*vpb[n]*dt2 * f.u_now[n] )
    // Lap(gw) in difference form, as laplace_diff (operators/laplace.cuh)
    float lapx = 0.0f, lapy = 0.0f, lapz = 0.0f;
    #pragma unroll
    for (int k = 1; k <= halo; ++k) {
        lapx += lc[k] * (tap_diff(GW_AT(idx + k), gw)      + tap_diff(GW_AT(idx - k), gw));
        lapy += lc[k] * (tap_diff(GW_AT(idx + k * sy), gw) + tap_diff(GW_AT(idx - k * sy), gw));
        lapz += lc[k] * (tap_diff(GW_AT(idx + k * sz), gw) + tap_diff(GW_AT(idx - k * sz), gw));
    }
#undef GW_AT
    f.u_next[idx] = 2.0f * gun - f.u_prev[idx]
                  + lapx * invdx2 + lapy * invdy2 + lapz * invdz2;
}

template<int Order>
__global__ void adj3d_interior_percell(
    AcousticWavefieldPointer wf, const float* __restrict__ vp,
    LaplaceParam lap_ctx, SolverContext solver, Box box,
    const float* __restrict__ grad_forward_img, float* __restrict__ grad_out)
{
    int ix, iy, iz, b;
    if (!fdtd::box_cell(box, solver.B, ix, iy, iz, b)) return;
    if (solver.has_topo && iz < solver.topo_rows[iy * solver.nx + ix]) return;
    adj3d_interior_percell_cell<Order>(A3dCell{ix, iy, iz, b}, wf, vp, lap_ctx, solver,
                                       grad_forward_img, grad_out);
}

#if defined(SWEEP_HOST_CORE)
// Host launcher of adj3d_interior_percell (SWEEP_LAUNCH_ROWS in
// launch_interior): host/launch.h launch_rows over the kernel's own box launch
// and the cell body run in each row's span.  It holds no arithmetic; the cell
// lambda captures BY VALUE.  Order -1 (runtime M) takes the same span (the box
// does not depend on the order); its row loop does not vectorise.
//
// The span, from the kernel's own tests: its guards are the box decode
// (fdtd::box_cell: in the box, before the last shot) and the air return, which
// common/host_rows.h box_launch_rows answers row by row (the box's whole x
// extent, minus the rows (iy, iz) above the deepest surface row over the
// box's columns).  The cell's one test is the imaging's physical box, run when
// grad_out is there: the launcher's box phys_box(ctx, M + 1) lies inside it on
// every face (a band face M + 1 cells in, a DD cut face at M, which is the
// cut face's phys bound), and when a box does not, no row is interior.
// Nothing else in the cell depends on where it is.
template<int Order>
struct Adj3dInteriorRows {
    static void run(dim3 grid, dim3 block, AcousticWavefieldPointer wf, const float* vp,
                    LaplaceParam lap_ctx, SolverContext solver, Box box,
                    const float* grad_forward_img, float* grad_out)
    {
        auto call = [&](auto&&... a) { adj3d_interior_percell<Order>(a...); };
        const bool in_phys = box.xlo >= solver.phys_x0() && box.xhi <= solver.phys_x1() &&
                             box.ylo >= solver.phys_y0() && box.yhi <= solver.phys_y1() &&
                             box.zlo >= solver.phys_z0() && box.zhi <= solver.phys_z1();
        const auto span = sweep::host::box_launch_rows(
            (grad_out == nullptr || in_phys) ? box : Box{}, solver);
        sweep::host::with_optional(grad_out, [&](auto path) {
            constexpr CellPath P = decltype(path)::value;
            sweep::host::launch_rows(
                grid, block, span,
                [=](int gx, int gy, int gz) {
                    A3dCell c;
                    sweep::host::box_cell_at(box, gx, gy, gz, c.ix, c.iy, c.iz, c.b);
                    adj3d_interior_percell_cell<Order, P>(c, wf, vp, lap_ctx, solver,
                                                          grad_forward_img, grad_out);
                },
                call,
                wf, vp, lap_ctx, solver, box, grad_forward_img, grad_out);
        });
    }
};
#endif

// --------------------------------------------------------------------------
// PML shell: the CPML transpose, per axis
// --------------------------------------------------------------------------
// The launch covers region `reg` (lo corner + extent): one of the shell slabs.
struct Region { int x0, y0, z0, nx, ny, nz; };

// Fused (CUDAOptions(step_launch="fused")): one launch over every computed
// cell; a cell inside `box` runs the interior kernel's guards and body
// instead of leaving it to the interior launch, so the step is the split one
// bit for bit.
template<int Order, bool Fused = false>
__global__ void __launch_bounds__(256) adj3d_shell(
    AcousticWavefieldPointer wf, const float* __restrict__ vp,
    LaplaceParam lap_ctx, GradParam grad_ctx_x, GradParam grad_ctx_y, GradParam grad_ctx_z,
    AcousticCPMLPointer cpml, SolverContext solver, Box box, Box clear, Region reg,
    float* __restrict__ psix_out, float* __restrict__ psiy_out, float* __restrict__ psiz_out,
    float* __restrict__ zetax_out, float* __restrict__ zetay_out, float* __restrict__ zetaz_out,
    const float* __restrict__ grad_forward_img, float* __restrict__ grad_out)
{
    int rx = blockIdx.x * blockDim.x + threadIdx.x;
    int ry = blockIdx.y * blockDim.y + threadIdx.y;
    int iz_global = blockIdx.z * blockDim.z + threadIdx.z;
    int b  = iz_global / reg.nz;
    if (b >= solver.B || rx >= reg.nx || ry >= reg.ny) return;
    int ix = reg.x0 + rx;
    int iy = reg.y0 + ry;
    int iz = reg.z0 + iz_global % reg.nz;

    constexpr bool is_runtime = (Order == -1);
    constexpr int  M_static  = is_runtime ? 0 : (Order / 2);
    int halo = is_runtime ? solver.M : M_static;
    if (ix < halo || ix >= solver.nx - halo ||
        iy < halo || iy >= solver.ny - halo ||
        iz < halo || iz >= solver.nz - halo) return;
    if (ix >= box.xlo && ix < box.xhi && iy >= box.ylo && iy < box.yhi &&
        iz >= box.zlo && iz < box.zhi) {         // pure interior: the interior launch
        if constexpr (Fused) {
            if (solver.has_topo && iz < solver.topo_rows[iy * solver.nx + ix]) return;
            adj3d_interior_percell_cell<Order>(A3dCell{ix, iy, iz, b}, wf, vp, lap_ctx, solver,
                                               grad_forward_img, grad_out);
        }
        return;
    }
    // per-axis: can this cell's taps on that axis touch a non-zero a/b/db?
    const bool inx = ix < clear.xlo || ix >= clear.xhi;
    const bool iny = iy < clear.ylo || iy >= clear.yhi;
    const bool inz = iz < clear.zlo || iz >= clear.zhi;
    if (solver.has_topo && iz < solver.topo_rows[iy * solver.nx + ix]) return;

    int sy = solver.nx;
    int sz = solver.nx * solver.ny;
    int sp = sz * solver.nz;
    int idx  = iz * sz + iy * sy + ix;
    int oidx = b * sp + idx;
    auto f = wf.offset(b, sp);
    const float* vpb = vp + b * sp;
    float dt2 = solver.dt * solver.dt;
    const float* lc = lap_ctx.coeff;          // [c0 (centre, unused), c1, ..., cM]
    const float* gc = grad_ctx_x.coeff;
    float invdx2 = 1.0f / (lap_ctx.dx * lap_ctx.dx);
    float invdy2 = 1.0f / (lap_ctx.dy * lap_ctx.dy);
    float invdz2 = 1.0f / (lap_ctx.dz * lap_ctx.dz);
    float invdx  = 1.0f / lap_ctx.dx;
    float invdy  = 1.0f / lap_ctx.dy;
    float invdz  = 1.0f / lap_ctx.dz;

    float gun = f.u_now[idx];
    if (grad_out != nullptr &&
        ix >= solver.phys_x0() && ix < solver.phys_x1() &&
        iy >= solver.phys_y0() && iy < solver.phys_y1() &&
        iz >= solver.phys_z0() && iz < solver.phys_z1())
        grad_out[oidx] += 2.f * solver.dt * solver.dt
                        * grad_forward_img[oidx] * gun / vpb[idx];

    float c0c = vpb[idx]; c0c = c0c * c0c * dt2;
    float gw  = c0c * gun;

    #define GW_AT(n) ( vpb[n]*vpb[n]*dt2 * f.u_now[n] )
    #define GTMP_X(n, nix) ( cpml.bx[nix]*f.zetax[n] + (1.0f+cpml.bx[nix])*(vpb[n]*vpb[n]*dt2)*f.u_now[n] )
    #define GTMP_Y(n, niy) ( cpml.by[niy]*f.zetay[n] + (1.0f+cpml.by[niy])*(vpb[n]*vpb[n]*dt2)*f.u_now[n] )
    #define GTMP_Z(n, niz) ( cpml.bz[niz]*f.zetaz[n] + (1.0f+cpml.bz[niz])*(vpb[n]*vpb[n]*dt2)*f.u_now[n] )

    float Lx_glx, Dx_ggx = 0.0f;
    if (inx) {
        float ax_ = cpml.ax[ix], bx_ = cpml.bx[ix];
        float daxdx = gradient<2, Order, X>(cpml.ax, ix, 0, 0, grad_ctx_x);
        float gtmpx0 = bx_ * f.zetax[idx] + (1.0f + bx_) * gw;
        float lx0 = (1.0f + bx_) * gtmpx0;   // centre tap, difference form
        Lx_glx = 0.0f;
        float Dx_gqx = 0.0f;
        #pragma unroll
        for (int k = 1; k <= halo; ++k) {
            int np = idx + k, nm = idx - k, nixp = ix + k, nixm = ix - k;
            float tp = GTMP_X(np, nixp), tm = GTMP_X(nm, nixm);
            float bxp = cpml.bx[nixp], bxm = cpml.bx[nixm];
            Lx_glx += lc[k] * (tap_diff((1.0f + bxp) * tp, lx0) + tap_diff((1.0f + bxm) * tm, lx0));
            Dx_ggx += gc[k] * ((bxp * f.psix[np] + cpml.dbxdx[nixp] * tp)
                             - (bxm * f.psix[nm] + cpml.dbxdx[nixm] * tm));
            Dx_gqx += gc[k] * (cpml.ax[nixp] * tp - cpml.ax[nixm] * tm);
        }
        Lx_glx *= invdx2; Dx_ggx *= invdx; Dx_gqx *= invdx;
        psix_out[oidx]  = ax_ * f.psix[idx] + daxdx * gtmpx0 - Dx_gqx;
        zetax_out[oidx] = ax_ * (f.zetax[idx] + gw);
    } else {
        Lx_glx = 0.0f;
        #pragma unroll
        for (int k = 1; k <= halo; ++k)
            Lx_glx += lc[k] * (tap_diff(GW_AT(idx + k), gw) + tap_diff(GW_AT(idx - k), gw));
        Lx_glx *= invdx2;
    }

    float Ly_gly, Dy_ggy = 0.0f;
    if (iny) {
        float ay_ = cpml.ay[iy], by_ = cpml.by[iy];
        float daydy = gradient<2, Order, X>(cpml.ay, iy, 0, 0, grad_ctx_y);
        float gtmpy0 = by_ * f.zetay[idx] + (1.0f + by_) * gw;
        float ly0 = (1.0f + by_) * gtmpy0;   // centre tap, difference form
        Ly_gly = 0.0f;
        float Dy_gqy = 0.0f;
        #pragma unroll
        for (int k = 1; k <= halo; ++k) {
            int np = idx + k * sy, nm = idx - k * sy, niyp = iy + k, niym = iy - k;
            float tp = GTMP_Y(np, niyp), tm = GTMP_Y(nm, niym);
            float byp = cpml.by[niyp], bym = cpml.by[niym];
            Ly_gly += lc[k] * (tap_diff((1.0f + byp) * tp, ly0) + tap_diff((1.0f + bym) * tm, ly0));
            Dy_ggy += gc[k] * ((byp * f.psiy[np] + cpml.dbydy[niyp] * tp)
                             - (bym * f.psiy[nm] + cpml.dbydy[niym] * tm));
            Dy_gqy += gc[k] * (cpml.ay[niyp] * tp - cpml.ay[niym] * tm);
        }
        Ly_gly *= invdy2; Dy_ggy *= invdy; Dy_gqy *= invdy;
        psiy_out[oidx]  = ay_ * f.psiy[idx] + daydy * gtmpy0 - Dy_gqy;
        zetay_out[oidx] = ay_ * (f.zetay[idx] + gw);
    } else {
        Ly_gly = 0.0f;
        #pragma unroll
        for (int k = 1; k <= halo; ++k)
            Ly_gly += lc[k] * (tap_diff(GW_AT(idx + k * sy), gw) + tap_diff(GW_AT(idx - k * sy), gw));
        Ly_gly *= invdy2;
    }

    float Lz_glz, Dz_ggz = 0.0f;
    if (inz) {
        float az_ = cpml.az[iz], bz_ = cpml.bz[iz];
        float dazdz = gradient<2, Order, X>(cpml.az, iz, 0, 0, grad_ctx_z);
        float gtmpz0 = bz_ * f.zetaz[idx] + (1.0f + bz_) * gw;
        float lz0 = (1.0f + bz_) * gtmpz0;   // centre tap, difference form
        Lz_glz = 0.0f;
        float Dz_gqz = 0.0f;
        #pragma unroll
        for (int k = 1; k <= halo; ++k) {
            int np = idx + k * sz, nm = idx - k * sz, nizp = iz + k, nizm = iz - k;
            float tp = GTMP_Z(np, nizp), tm = GTMP_Z(nm, nizm);
            float bzp = cpml.bz[nizp], bzm = cpml.bz[nizm];
            Lz_glz += lc[k] * (tap_diff((1.0f + bzp) * tp, lz0) + tap_diff((1.0f + bzm) * tm, lz0));
            Dz_ggz += gc[k] * ((bzp * f.psiz[np] + cpml.dbzdz[nizp] * tp)
                             - (bzm * f.psiz[nm] + cpml.dbzdz[nizm] * tm));
            Dz_gqz += gc[k] * (cpml.az[nizp] * tp - cpml.az[nizm] * tm);
        }
        Lz_glz *= invdz2; Dz_ggz *= invdz; Dz_gqz *= invdz;
        psiz_out[oidx]  = az_ * f.psiz[idx] + dazdz * gtmpz0 - Dz_gqz;
        zetaz_out[oidx] = az_ * (f.zetaz[idx] + gw);
    } else {
        Lz_glz = 0.0f;
        #pragma unroll
        for (int k = 1; k <= halo; ++k)
            Lz_glz += lc[k] * (tap_diff(GW_AT(idx + k * sz), gw) + tap_diff(GW_AT(idx - k * sz), gw));
        Lz_glz *= invdz2;
    }
    #undef GW_AT
    #undef GTMP_X
    #undef GTMP_Y
    #undef GTMP_Z

    f.u_next[idx] = 2.0f * gun - f.u_prev[idx]
                  + (Lx_glx + Ly_gly + Lz_glz - Dx_ggx - Dy_ggy - Dz_ggz);
}

// the shell: the slabs around the interior box (all the computed cells when the
// box is empty)
template<int Order>
void launch_shell(const AcousticWavefieldPointer& w, const float* vp,
                  const LaplaceParam& lap, const GradParam& gx, const GradParam& gy,
                  const GradParam& gz, const AcousticCPMLPointer& cpml, const SolverContext& ctx,
                  const Box& box, float* const out[6], const float* img, float* grad)
{
    // per axis, the range whose taps cannot reach a non-zero a/b/db (see above)
    const Box clear = fdtd::phys_box(ctx, ctx.M + 1);
    fdtd::for_each_slab(fdtd::computed_box(ctx), box, [&](const Box& r, bool x_slab) {
        const auto L = fdtd::box_launch(r, ctx.B, x_slab ? fdtd::kNarrowBlock : fdtd::kBoxBlock);
        SWEEP_LAUNCH((adj3d_shell<Order>), L.grid, L.block, w, vp, lap, gx, gy, gz, cpml, ctx, box, clear,
            Region{r.xlo, r.ylo, r.zlo, r.xhi - r.xlo, r.yhi - r.ylo, r.zhi - r.zlo},
            out[0], out[1], out[2], out[3], out[4], out[5], img, grad);
    });
}

// step_launch="fused": the shell kernel over all the computed cells, the
// interior box's cells on the interior body
template<int Order>
void launch_fused(const AcousticWavefieldPointer& w, const float* vp,
                  const LaplaceParam& lap, const GradParam& gx, const GradParam& gy,
                  const GradParam& gz, const AcousticCPMLPointer& cpml, const SolverContext& ctx,
                  const Box& box, float* const out[6], const float* img, float* grad)
{
    const Box clear = fdtd::phys_box(ctx, ctx.M + 1);
    const Box r = fdtd::computed_box(ctx);
    if (fdtd::empty(r)) return;
    const auto L = fdtd::box_launch(r, ctx.B, fdtd::kBoxBlock);
    SWEEP_LAUNCH((adj3d_shell<Order, true>), L.grid, L.block, w, vp, lap, gx, gy, gz, cpml, ctx, box, clear,
        Region{r.xlo, r.ylo, r.zlo, r.xhi - r.xlo, r.yhi - r.ylo, r.zhi - r.zlo},
        out[0], out[1], out[2], out[3], out[4], out[5], img, grad);
}

template<int Order>
void launch_interior(const AcousticWavefieldPointer& w, const float* vp, const LaplaceParam& lap,
                     const SolverContext& ctx, const Box& box, const float* img, float* grad)
{
    const auto L = fdtd::box_launch(box, ctx.B, fdtd::kBoxBlock);
    SWEEP_LAUNCH_ROWS((adj3d_interior_percell<Order>), Adj3dInteriorRows<Order>::run, L.grid, L.block,
                      w, vp, lap, ctx, box, img, grad);
}

}  // namespace

void launch_acoustic3d_adjoint(
    int order, const AcousticWavefieldPointer& adj_view, const float* vp, const LaplaceParam& lap_ctx,
    const GradParam& gx, const GradParam& gy, const GradParam& gz,
    const AcousticCPMLPointer& cpml, const SolverContext& ctx,
    float* psixn, float* psiyn, float* psizn, float* zetaxn, float* zetayn, float* zetazn,
    const float* grad_forward_img, float* grad_out)
{
    SWEEP_CHECK(ctx.x_base == 0 && ctx.x_limit < 0,
                "acoustic3d adjoint: an x-ranged context is not supported (the adjoint "
                "step always covers the whole tile)");
    // the pure interior: taps clear of the band AND of the db leak cell past
    // it (the forward applies db there), the shell's per-axis M + 1 margin
    const Box box = fdtd::phys_box(ctx, ctx.M + 1);
    float* const out[6] = {psixn, psiyn, psizn, zetaxn, zetayn, zetazn};
    if (ctx.single_launch) {   // step_launch="fused": one launch, same cells, same bits
#define FUSED(O) launch_fused<O>(adj_view, vp, lap_ctx, gx, gy, gz, cpml, ctx, box, out, grad_forward_img, grad_out)
        switch (order) {
            case 2:  FUSED(2); break;
            case 4:  FUSED(4); break;
            case 6:  FUSED(6); break;
            case 8:  FUSED(8); break;
            default: FUSED(-1); break;
        }
#undef FUSED
        return;
    }
    if (!fdtd::empty(box)) {
        switch (order) {
            case 2:  launch_interior<2>(adj_view, vp, lap_ctx, ctx, box, grad_forward_img, grad_out); break;
            case 4:  launch_interior<4>(adj_view, vp, lap_ctx, ctx, box, grad_forward_img, grad_out); break;
            case 6:  launch_interior<6>(adj_view, vp, lap_ctx, ctx, box, grad_forward_img, grad_out); break;
            case 8:  launch_interior<8>(adj_view, vp, lap_ctx, ctx, box, grad_forward_img, grad_out); break;
            default: launch_interior<-1>(adj_view, vp, lap_ctx, ctx, box, grad_forward_img, grad_out); break;
        }
    }
#define SHELL(O) launch_shell<O>(adj_view, vp, lap_ctx, gx, gy, gz, cpml, ctx, box, out, grad_forward_img, grad_out)
    switch (order) {
        case 2:  SHELL(2); break;
        case 4:  SHELL(4); break;
        case 6:  SHELL(6); break;
        case 8:  SHELL(8); break;
        default: SHELL(-1); break;
    }
#undef SHELL
}
