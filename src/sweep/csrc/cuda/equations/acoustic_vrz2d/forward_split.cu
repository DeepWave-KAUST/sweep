// VRZ2D forward step launched as the interior box plus one launch over the
// CPML ring around it (the 2-D twin of acoustic2d/forward_split.cu).
//
// One kernel over the padded grid made every thread carry the CPML path's
// registers (61-66 on sm_70) although only the ring, a few percent of a 2-D
// grid, takes it.  Here:
//
//   interior  the physical box less the db leak cells (in_cpml_2d false): the plain update;
//   ring      the other computed cells as ONE launch (launch/box.cuh SlabSet):
//             the CPML update of both axes, full-grid aux.
//
// The cells are those of the former single kernel, each computed by the same
// expressions.
#include "kernels.cuh"
#include "../../launch/launch.h"   // SWEEP_LAUNCH, SWEEP_LAUNCH_ROWS
#include "../../launch/box.cuh"
#include "../../launch/cell_path.h"
#include "../../common/host_rows.h"   // host core: box_launch_rows, box_cell_at

namespace {

using fdtd::Box;

// ----------------------------------------------------------------- interior
// One cell of vrz2d_fwd_interior: everything after the kernel's box_cell guard
// (launch/cell_path.h).  The kernel has no other test -- every cell of its box
// takes the plain update -- so its interior box is the launch box itself and
// every path is the same code.
template<int Order, CellPath Path = CellPath::Any>
__device__ __forceinline__ void vrz2d_fwd_interior_cell(
    int ix, int iz, int b,
    const AcousticWavefieldPointer& wf, const float* __restrict__ vp,
    const float* __restrict__ z, const float* __restrict__ inv_z,
    const LaplaceParam& lap_ctx, const GradParam& grad_ctx, const SolverContext& solver)
{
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
__global__ void vrz2d_fwd_interior(
    AcousticWavefieldPointer wf, const float* __restrict__ vp,
    const float* __restrict__ z, const float* __restrict__ inv_z,
    LaplaceParam lap_ctx, GradParam grad_ctx, SolverContext solver, Box box)
{
    int ix, iy, iz, b;
    if (!fdtd::box_cell(box, solver.B, ix, iy, iz, b)) return;

    vrz2d_fwd_interior_cell<Order>(ix, iz, b, wf, vp, z, inv_z, lap_ctx, grad_ctx, solver);
}

#if defined(SWEEP_HOST_CORE)
// Host row launcher of vrz2d_fwd_interior (launch/cell_path.h), for
// SWEEP_LAUNCH_ROWS in launch_fwd: the virtual thread (gx, gy, gz) of the box
// launch is the cell box_cell_at decodes, and the span of row (gy, gz) is
// box_launch_rows: the box's whole x extent, empty past the last shot (and,
// with a surface, above it: VRZ sets none) -- exactly the threads whose
// box_cell guard passes, so every one of them runs the kernel's one body.  No
// arithmetic here; the cell lambda captures BY VALUE (see acoustic2d).  Order
// -1 (runtime M) takes the same span; its row loop does not vectorise.
//
// The cell gets vrz2d_unit_sx(grad_ctx) (kernels.cuh), the unit-stride copy;
// with any other stride the span is empty.

template<int Order>
struct Vrz2dFwdInteriorRows {
    static void run(dim3 grid, dim3 block, AcousticWavefieldPointer wf, const float* vp,
                    const float* z, const float* inv_z, LaplaceParam lap_ctx, GradParam grad_ctx,
                    SolverContext solver, Box box)
    {
        auto call = [&](auto&&... a) { vrz2d_fwd_interior<Order>(a...); };
        const Box span_box = grad_ctx.sx == 1 ? box : Box{0, 0, 0, 0, 0, 0};
        sweep::host::launch_rows(
            grid, block, sweep::host::box_launch_rows(span_box, solver),
            [=](int gx, int gy, int gz) {
                int ix, iy, iz, b;
                sweep::host::box_cell_at(box, gx, gy, gz, ix, iy, iz, b);
                vrz2d_fwd_interior_cell<Order, CellPath::Interior>(
                    ix, iz, b, wf, vp, z, inv_z, lap_ctx, vrz2d_unit_sx(grad_ctx), solver);
            },
            call,
            wf, vp, z, inv_z, lap_ctx, grad_ctx, solver, box);
    }
};
#endif

// ----------------------------------------------------------------- CPML ring
template<int Order>
__global__ void __launch_bounds__(256) vrz2d_fwd_ring(
    AcousticWavefieldPointer wf, const float* __restrict__ vp,
    const float* __restrict__ z, const float* __restrict__ inv_z,
    LaplaceParam lap_ctx, GradParam grad_ctx, GradParam grad_ctx_x, GradParam grad_ctx_z,
    AcousticCPMLPointer cpml, SolverContext solver, fdtd::SlabSet ring)
{
    int ix, iy, iz, b;
    if (!fdtd::slab_cell(ring, solver.B, ix, iy, iz, b)) return;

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

    float ax_ = cpml.ax[ix];
    float az_ = cpml.az[iz];
    float bx_ = cpml.bx[ix];
    float bz_ = cpml.bz[iz];
    float dbxdx_ = cpml.dbxdx[ix];
    float dbzdz_ = cpml.dbzdz[iz];

    constexpr bool is_runtime = (Order == -1);
    constexpr int  m_static  = is_runtime ? 0 : (Order / 2);
    const int halo = is_runtime ? solver.M : m_static;
    float daipsix_dx = fused_d_aPsi<Order>(cpml.ax, f.psix, ix, idx, grad_ctx.sx, halo, grad_ctx.coeff, grad_ctx.dx);
    float daipsiz_dz = fused_d_aPsi<Order>(cpml.az, f.psiz, iz, idx, grad_ctx.sz, halo, grad_ctx.coeff, grad_ctx.dz);

    float tmpx = ((1.0f + bx_) * lap_x + dbxdx_ * dudx) + daipsix_dx;
    float psixn = bx_ * dudx + ax_ * f.psix[idx];
    float zetaxn = bx_ * tmpx + ax_ * f.zetax[idx];

    float tmpz = ((1.0f + bz_) * lap_z + dbzdz_ * dudz) + daipsiz_dz;
    float psizn = bz_ * dudz + az_ * f.psiz[idx];
    float zetazn = bz_ * tmpz + az_ * f.zetaz[idx];

    float px = dudx + psixn;
    float pz = dudz + psizn;
    float w_sum = (1.0f + bx_) * tmpx + ax_ * f.zetax[idx]
                + (1.0f + bz_) * tmpz + az_ * f.zetaz[idx];

    float rhs = kappa * (beta * w_sum + dbdx * px + dbdz * pz);

    (f.psixn ? f.psixn : f.psix)[idx] = psixn;   // race-free forward psi double-buffer
    (f.psizn ? f.psizn : f.psiz)[idx] = psizn;
    f.zetax[idx] = zetaxn;
    f.zetaz[idx] = zetazn;

    f.u_next[idx] = 2.0f * f.u_now[idx] - f.u_prev[idx] + solver.dt * solver.dt * rhs;
}

struct FwdArgs {
    AcousticWavefieldPointer wf; const float *vp, *z, *iz;
    LaplaceParam lap; GradParam g, gx, gz; AcousticCPMLPointer cpml;
};

template<int Order>
void launch_fwd(const FwdArgs& a, const SolverContext& ctx)
{
    const Box all = fdtd::computed_box(ctx);
    // interior = the physical box less the halo cells next to each band: the
    // ring runs the CPML update there, where the fused d(a psi) taps still
    // reach the band (and db = np.gradient(b) is nonzero on the first cell)
    const Box in = fdtd::intersect(fdtd::phys_box(ctx, ctx.M), all);
    if (!fdtd::empty(in)) {
        const auto L = fdtd::box_launch(in, ctx.B, fdtd::kBoxBlock);
        SWEEP_LAUNCH_ROWS((vrz2d_fwd_interior<Order>), Vrz2dFwdInteriorRows<Order>::run, L.grid, L.block,
                          a.wf, a.vp, a.z, a.iz, a.lap, a.g, ctx, in);
    }
    const fdtd::SlabSet ring = fdtd::slab_set(all, in);
    if (ring.n == 0) return;
    const auto L = fdtd::slab_set_launch(ring, ctx.B);
    SWEEP_LAUNCH((vrz2d_fwd_ring<Order>), L.grid, L.block, a.wf, a.vp, a.z, a.iz, a.lap, a.g, a.gx, a.gz,
                                               a.cpml, ctx, ring);
}

}  // namespace

void launch_acoustic_vrz2d_forward(
    int order, AcousticWavefieldPointer wf,
    const float* vp, const float* z, const float* inv_z,
    LaplaceParam lap_ctx, GradParam grad_ctx, GradParam grad_ctx_x, GradParam grad_ctx_z,
    AcousticCPMLPointer cpml, SolverContext ctx)
{
    const FwdArgs a{wf, vp, z, inv_z, lap_ctx, grad_ctx, grad_ctx_x, grad_ctx_z, cpml};
    switch (order) {
        case 2:  launch_fwd<2>(a, ctx); break;
        case 4:  launch_fwd<4>(a, ctx); break;
        case 6:  launch_fwd<6>(a, ctx); break;
        case 8:  launch_fwd<8>(a, ctx); break;
        default: launch_fwd<-1>(a, ctx); break;
    }
}
