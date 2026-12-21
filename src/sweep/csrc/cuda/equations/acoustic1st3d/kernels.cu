// The one translation unit that instantiates this equation's kernel templates:
// the tables behind the order-dispatch macros in kernels.cuh
// (launch/by_order.cuh), plus the derived-model kernel.
#include "kernels.cuh"

#include "../../common/host_rows.h"

namespace acoustic1st3d {

// D = dt/rho and K = ((vp*vp)*rho)*dt as acoustic1st2d's derive_kernel (the
// eager `dt / rho` and `vp**2 * rho * dt`), one round-to-nearest each.
__global__ void derive_kernel(const float* __restrict__ vp, const float* __restrict__ rho,
                              float* __restrict__ dtr, float* __restrict__ k,
                              float dt, long long n)
{
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const float v = vp[i], r = rho[i];
        dtr[i] = __fmul_rn(__fdiv_rn(1.0f, r), dt);
        k[i]   = __fmul_rn(__fmul_rn(__fmul_rn(v, v), r), dt);
    }
}

#if defined(SWEEP_HOST_CORE)
// Host launchers of the stencil kernels (launch/cell_path.h): each hands
// host/launch.h launch_rows the kernel's interior box as Wave3D row spans
// (common/host_rows.h wave3d_rows: gx = ix, gy = iy, gz = b * nz + iz) and the
// cell body to run there.  The cell lambdas capture BY VALUE.  sgradient steps
// x by the run-time grad_ctx.sx, which every driver of this equation sets to
// 1; the cells get a copy with sx = 1 written in, and when sx is not 1 the
// span is empty and every cell runs through the kernel.
namespace {

inline auto stencil_rows(const CellBox3& box, const SGradParam& grad_ctx,
                         const SolverContext& solver)
{
    return sweep::host::wave3d_rows(grad_ctx.sx == 1 ? box : CellBox3{0, 0, 0, 0, 0, 0},
                                    solver, 0);
}

inline SGradParam unit_sx(SGradParam g)
{
    g.sx = 1;
    return g;
}

template<int Order>
struct VelocityRows {
    static void run(dim3 grid, dim3 block, A13WavefieldPointer wf, const float* dtr,
                    SGradParam grad_ctx, ElasticCPMLPointer cpml, SolverContext solver)
    {
        auto call = [&](auto&&... a) { velocity_kernel<Order>(a...); };
        const int nz = solver.nz;
        sweep::host::launch_rows(
            grid, block, stencil_rows(a13_cpml_interior_box<Order>(solver), grad_ctx, solver),
            [=](int gx, int gy, int gz) {
                velocity_kernel_cell<Order, CellPath::Interior>(
                    gx, gy, gz % nz, gz / nz, wf, dtr, unit_sx(grad_ctx), cpml.axh, cpml.bxh,
                    cpml.ayh, cpml.byh, cpml.azh, cpml.bzh, solver);
            },
            call,
            wf, dtr, grad_ctx, cpml, solver);
    }
};

template<int Order>
struct PressureRows {
    static void run(dim3 grid, dim3 block, A13WavefieldPointer wf, const float* k,
                    SGradParam grad_ctx, ElasticCPMLPointer cpml, SolverContext solver)
    {
        auto call = [&](auto&&... a) { pressure_kernel<Order>(a...); };
        const int nz = solver.nz;
        sweep::host::launch_rows(
            grid, block, stencil_rows(a13_pml_interior_box<Order>(solver), grad_ctx, solver),
            [=](int gx, int gy, int gz) {
                pressure_kernel_cell<Order, CellPath::Interior>(
                    gx, gy, gz % nz, gz / nz, wf, k, unit_sx(grad_ctx), cpml.ax, cpml.bx,
                    cpml.ay, cpml.by, cpml.az, cpml.bz, solver);
            },
            call,
            wf, k, grad_ctx, cpml, solver);
    }
};

template<int Order>
struct VelocityNopmlRows {
    static void run(dim3 grid, dim3 block, A13WavefieldPointer wf, const float* dtr,
                    A13WavefieldPointer adj, float* acc_d, SGradParam grad_ctx,
                    SolverContext solver)
    {
        auto call = [&](auto&&... a) { velocity_kernel_nopml<Order>(a...); };
        const int nz = solver.nz;
        sweep::host::launch_rows(
            grid, block, stencil_rows(a13_nopml_box<Order>(solver), grad_ctx, solver),
            [=](int gx, int gy, int gz) {
                velocity_kernel_nopml_cell<Order, CellPath::Interior>(
                    gx, gy, gz % nz, gz / nz, wf, dtr, adj, acc_d, unit_sx(grad_ctx), solver);
            },
            call,
            wf, dtr, adj, acc_d, grad_ctx, solver);
    }
};

template<int Order>
struct PressureNopmlRows {
    static void run(dim3 grid, dim3 block, A13WavefieldPointer wf, const float* k,
                    A13WavefieldPointer adj, float* acc_k, float* px, float* py, float* pz,
                    SGradParam grad_ctx, SolverContext solver)
    {
        auto call = [&](auto&&... a) { pressure_kernel_nopml<Order>(a...); };
        const int nz = solver.nz;
        sweep::host::launch_rows(
            grid, block, stencil_rows(a13_nopml_box<Order>(solver), grad_ctx, solver),
            [=](int gx, int gy, int gz) {
                pressure_kernel_nopml_cell<Order, CellPath::Interior>(
                    gx, gy, gz % nz, gz / nz, wf, k, adj, acc_k, px, py, pz, unit_sx(grad_ctx),
                    solver);
            },
            call,
            wf, k, adj, acc_k, px, py, pz, grad_ctx, solver);
    }
};

template<int Order>
struct AdjointPToVRows {
    static void run(dim3 grid, dim3 block, A13WavefieldPointer adj, const float* px,
                    const float* py, const float* pz, SGradParam grad_ctx, SolverContext solver)
    {
        auto call = [&](auto&&... a) { adjoint_pressure_to_vel_kernel<Order>(a...); };
        const int nz = solver.nz;
        sweep::host::launch_rows(
            grid, block, stencil_rows(a13_halo_box<Order>(solver), grad_ctx, solver),
            [=](int gx, int gy, int gz) {
                adjoint_pressure_to_vel_cell<Order, CellPath::Interior>(
                    gx, gy, gz % nz, gz / nz, adj, px, py, pz, unit_sx(grad_ctx), solver);
            },
            call,
            adj, px, py, pz, grad_ctx, solver);
    }
};

template<int Order>
struct AdjointPToVQRows {
    static void run(dim3 grid, dim3 block, A13WavefieldPointer adj, const float* px,
                    const float* py, const float* pz, const float* dtr, float* qx, float* qy,
                    float* qz, ElasticCPMLPointer cpml, SGradParam grad_ctx, SolverContext solver)
    {
        auto call = [&](auto&&... a) { adjoint_pressure_to_vel_q_kernel<Order>(a...); };
        const int nz = solver.nz;
        sweep::host::launch_rows(
            grid, block, stencil_rows(a13_cpml_interior_box<Order>(solver), grad_ctx, solver),
            [=](int gx, int gy, int gz) {
                adjoint_pressure_to_vel_q_cell<Order, CellPath::Interior>(
                    gx, gy, gz % nz, gz / nz, adj, px, py, pz, dtr, qx, qy, qz, cpml.axh,
                    cpml.bxh, cpml.ayh, cpml.byh, cpml.azh, cpml.bzh, unit_sx(grad_ctx), solver);
            },
            call,
            adj, px, py, pz, dtr, qx, qy, qz, cpml, grad_ctx, solver);
    }
};

template<int Order>
struct AdjointVToPRows {
    static void run(dim3 grid, dim3 block, A13WavefieldPointer adj, const float* qx,
                    const float* qy, const float* qz, SGradParam grad_ctx, SolverContext solver)
    {
        auto call = [&](auto&&... a) { adjoint_vel_to_pressure_kernel<Order>(a...); };
        const int nz = solver.nz;
        sweep::host::launch_rows(
            grid, block, stencil_rows(a13_halo_box<Order>(solver), grad_ctx, solver),
            [=](int gx, int gy, int gz) {
                adjoint_vel_to_pressure_cell<Order, CellPath::Interior>(
                    gx, gy, gz % nz, gz / nz, adj, qx, qy, qz, unit_sx(grad_ctx), solver);
            },
            call,
            adj, qx, qy, qz, grad_ctx, solver);
    }
};

template<int Order>
struct CalculateGradRows {
    static void run(dim3 grid, dim3 block, const float* fvx_now, const float* fvy_now,
                    const float* fvz_now, const float* fp_prev, A13WavefieldPointer adj,
                    const float* vp, const float* rho, float* grad_vp, float* grad_rho,
                    SGradParam grad_ctx, SolverContext solver)
    {
        auto call = [&](auto&&... a) { calculate_grad_kernel<Order>(a...); };
        const int nz = solver.nz;
        sweep::host::launch_rows(
            grid, block, stencil_rows(a13_cpml_interior_box<Order>(solver), grad_ctx, solver),
            [=](int gx, int gy, int gz) {
                calculate_grad_cell<Order, CellPath::Interior>(
                    gx, gy, gz % nz, gz / nz, fvx_now, fvy_now, fvz_now, fp_prev, adj, vp, rho,
                    grad_vp, grad_rho, unit_sx(grad_ctx), solver);
            },
            call,
            fvx_now, fvy_now, fvz_now, fp_prev, adj, vp, rho, grad_vp, grad_rho, grad_ctx, solver);
    }
};

}  // namespace
#endif

SWEEP_BY_ORDER_TABLE_ROWS(velocity_kernel_fn, velocity_kernel_by_order, velocity_kernel, VelocityRows);
SWEEP_BY_ORDER_TABLE_ROWS(pressure_kernel_fn, pressure_kernel_by_order, pressure_kernel, PressureRows);
SWEEP_BY_ORDER_TABLE_ROWS(velocity_kernel_nopml_fn, velocity_kernel_nopml_by_order, velocity_kernel_nopml, VelocityNopmlRows);
SWEEP_BY_ORDER_TABLE_ROWS(pressure_kernel_nopml_fn, pressure_kernel_nopml_by_order, pressure_kernel_nopml, PressureNopmlRows);
SWEEP_BY_ORDER_TABLE_ROWS(adjoint_pressure_to_vel_kernel_fn, adjoint_pressure_to_vel_kernel_by_order, adjoint_pressure_to_vel_kernel, AdjointPToVRows);
SWEEP_BY_ORDER_TABLE_ROWS(adjoint_vel_to_pressure_kernel_fn, adjoint_vel_to_pressure_kernel_by_order, adjoint_vel_to_pressure_kernel, AdjointVToPRows);
SWEEP_BY_ORDER_TABLE_ROWS(calculate_grad_kernel_fn, calculate_grad_kernel_by_order, calculate_grad_kernel, CalculateGradRows);
SWEEP_BY_ORDER_TABLE(a13_grad_rim_kernel_fn, a13_grad_rim_kernel_by_order, a13_grad_rim_kernel);
SWEEP_BY_ORDER_TABLE_ROWS(adjoint_pressure_to_vel_q_kernel_fn, adjoint_pressure_to_vel_q_kernel_by_order, adjoint_pressure_to_vel_q_kernel, AdjointPToVQRows);

}  // namespace acoustic1st3d
