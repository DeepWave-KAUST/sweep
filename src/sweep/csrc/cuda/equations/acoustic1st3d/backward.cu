// ---------------------------------------------------------------------------
// Acoustic1st3D -- 3-D first-order CUDA backward (cpmls).
//
// acoustic1st2d/backward.cu with a y axis, one reverse step per forward step:
//     inject residual -> A (adjoint of the pressure update) -> image -> B
// (adjoint of the velocity update).
//
//   - backward(): the saved history u_forward (nt, 4, B, nz, ny, nx).
//   - backward_bs(): reconstructs [p, vx, vy, vz] from u_last_two with the
//     NOPML kernels, restoring the band from the boundary saver; the imaging
//     and kernel B's pre-multiply are folded into the reverse kernels.
//   - backward_ckpt(): chunked replay from the 10-tensor checkpoints.
//   - backward_recursive_ckpt(): refuses (C_HAS_RECURSIVE_CKPT = False).
// ---------------------------------------------------------------------------

#include <cuda_runtime.h>
#include "../../launch/launch.h"   // SWEEP_LAUNCH

#include "acoustic1st3d.h"
#include "kernels.cuh"
#include "models.h"

#include "../../common/common.cuh"
#include "../../common/context.h"
#include "../../common/cudautils.h"
#include "../../common/elastic.h"
#include "../../common/host_rows.h"
#include "../../common/boundarysaver.cuh"
#include "../../common/boundary_runtime.cuh"
#include "../../common/checkpoint_runtime.cuh"
#include "../../launch/config.h"

namespace acoustic1st3d {

// ---------------------------------------------------------------------------
// Frame kernels (A13Frame, kernels.cuh): one thread per frame cell and shot.
// Defined here, not in kernels.cuh, so that the core holds one copy of each; and
// not in kernels.cu, so that the host core inlines them into their launch loop.
// ---------------------------------------------------------------------------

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

namespace {

enum GradSlot : int { GRAD_VP = 0, GRAD_RHO, N_GRADS };

BufList grad_slots(const BackwardInputCore& p)
{
    SWEEP_CHECK(static_cast<int>(p.grads_out.size()) == N_GRADS,
                "acoustic1st3d/backward requires the propagator-bound grads_out (",
                static_cast<int>(N_GRADS), " tensors {grad_vp, grad_rho}), got ",
                p.grads_out.size());
    return p.grads_out;
}

// p.adjoint_workspace (Acoustic1st3D.cuda_layout.backward_workspace_shapes):
// three pre-multiply scratch grids, a read-only zero "previous state" for the
// first reverse step and the chunk-boundary pressure seed (full: 5 slots);
// the checkpoint mode adds the three velocity seeds (8); the boundary-saving
// mode takes the velocity-seed slots as its K / D accumulators and the
// velocity pre-multiply Q_X, and two more for Q_Y, Q_Z (10).
enum WorkspaceSlot : int {
    SCRATCH_X = 0, SCRATCH_Y, SCRATCH_Z, ZERO_PREV, SEED_P, SEED_VX, SEED_VY, SEED_VZ, N_SLOTS
};
constexpr int ACC_K = SEED_VX, ACC_D = SEED_VY, Q_X = SEED_VZ, Q_Y = N_SLOTS, Q_Z = N_SLOTS + 1;
constexpr int N_SLOTS_BS = N_SLOTS + 2;

BufList workspace_slots(const BackwardInputCore& p, int n)
{
    SWEEP_CHECK(static_cast<int>(p.adjoint_workspace.size()) == n,
                "acoustic1st3d/backward requires the propagator-bound adjoint_workspace (",
                n, " tensors, cuda_layout.backward_workspace_shapes), got ",
                p.adjoint_workspace.size());
    return p.adjoint_workspace;
}

// bind(): the full 10-slot list (adjoint state, checkpoint replay state).
// bind_physical(): the 4-slot bs reconstruction [p, vx, vy, vz]; the memory
// members stay undefined and view() hands nullptr for them.
struct A13StateTensor {
    static constexpr int RECON_WF_COUNT = 4;
    static constexpr int CKPT_STATE_COUNT = 10;

    Buf t[10];

    void bind(const std::vector<Buf>& tensors)
    {
        SWEEP_CHECK(tensors.size() == 10,
                    "Acoustic1st3D backward: expects 10 wavefield tensors, got ", tensors.size());
        for (int i = 0; i < 10; ++i) t[i] = tensors[i];
    }

    void bind_physical(const std::vector<Buf>& tensors)
    {
        SWEEP_CHECK(static_cast<int>(tensors.size()) == RECON_WF_COUNT,
                    "Acoustic1st3D backward_bs: reconstruction list must hold ",
                    RECON_WF_COUNT, " tensors [p, vx, vy, vz], got ", tensors.size());
        for (int i = 0; i < RECON_WF_COUNT; ++i) t[i] = tensors[i];
    }

    A13WavefieldPointer view() const
    {
        A13WavefieldPointer w{};
        w.p  = t[0].data_ptr<float>();
        w.vx = t[1].data_ptr<float>();
        w.vy = t[2].data_ptr<float>();
        w.vz = t[3].data_ptr<float>();
        w.phix = ptr_or_null(t[4]);
        w.phiy = ptr_or_null(t[5]);
        w.phiz = ptr_or_null(t[6]);
        w.psix = ptr_or_null(t[7]);
        w.psiy = ptr_or_null(t[8]);
        w.psiz = ptr_or_null(t[9]);
        return w;
    }

    std::vector<Buf> state_tensors() const { return std::vector<Buf>(t, t + 10); }

    void zero_state() const
    {
        for (int i = 0; i < 10; ++i) zero_tensor_device_async(t[i]);
    }
};

#if defined(SWEEP_HOST_CORE)
// Host row launchers of the two pre-multiply kernels: pointwise; the interior
// box is where the CPML transpose is dead code (in_pml_3d / in_cpml_3d false
// at halo M); the band and the grid's edge run through the kernels.
inline CellBox3 a13_premultiply_box(const SolverContext& s)
{
    return CellBox3{s.phys_x0(s.M), s.phys_x1(s.M), s.phys_y0(s.M), s.phys_y1(s.M),
                    s.phys_z0(s.M), s.phys_z1(s.M)}
        .intersect({0, s.nx, 0, s.ny, 0, s.nz});
}

inline CellBox3 a13_premultiply_vel_box(const SolverContext& s)
{
    return CellBox3{s.phys_x0(s.M) + (s.cut_x_lo() ? 0 : 1), s.phys_x1(s.M) - (s.cut_x_hi() ? 0 : 1),
                    s.phys_y0(s.M) + (s.cut_y_lo() ? 0 : 1), s.phys_y1(s.M) - (s.cut_y_hi() ? 0 : 1),
                    s.phys_z0(s.M) + (s.cut_z_lo() ? 0 : 1), s.phys_z1(s.M) - (s.cut_z_hi() ? 0 : 1)}
        .intersect({0, s.nx, 0, s.ny, 0, s.nz});
}

struct AdjointPremultiplyPressureRows {
    static void run(dim3 grid, dim3 block, A13WavefieldPointer adj, const float* k,
                    float* px, float* py, float* pz, ElasticCPMLPointer cpml, SolverContext solver)
    {
        const int nz = solver.nz;
        sweep::host::launch_rows(
            grid, block, sweep::host::wave3d_rows(a13_premultiply_box(solver), solver, 0),
            [=](int gx, int gy, int gz) {
                adjoint_premultiply_pressure_cell<0, CellPath::Interior>(
                    gx, gy, gz % nz, gz / nz, adj, k, px, py, pz, cpml, solver);
            },
            [&](auto&&... a) { adjoint_premultiply_pressure_kernel<0>(a...); },
            adj, k, px, py, pz, cpml, solver);
    }
};

struct AdjointPremultiplyVelRows {
    static void run(dim3 grid, dim3 block, A13WavefieldPointer adj, const float* dtr,
                    float* qx, float* qy, float* qz, ElasticCPMLPointer cpml, SolverContext solver)
    {
        const int nz = solver.nz;
        sweep::host::launch_rows(
            grid, block, sweep::host::wave3d_rows(a13_premultiply_vel_box(solver), solver, 0),
            [=](int gx, int gy, int gz) {
                adjoint_premultiply_vel_cell<0, CellPath::Interior>(
                    gx, gy, gz % nz, gz / nz, adj, dtr, qx, qy, qz, cpml, solver);
            },
            [&](auto&&... a) { adjoint_premultiply_vel_kernel<0>(a...); },
            adj, dtr, qx, qy, qz, cpml, solver);
    }
};
#endif

// Adjoint half-step A: lv += Db(K*lp), band memory transposed in the pre-multiply.
void a13_adjoint_A(int order, const fdtd::LaunchConfig& lc, A13WavefieldPointer adj_view,
                   const Buf& k, Buf& sx, Buf& sy, Buf& sz, const ElasticCPMLPointer& cpml,
                   const SGradParam& grad_ctx, const SolverContext& solver)
{
    SWEEP_LAUNCH_ROWS((adjoint_premultiply_pressure_kernel<0>), AdjointPremultiplyPressureRows::run,
        lc.grid, lc.block,
        adj_view, k.data_ptr<float>(), sx.data_ptr<float>(), sy.data_ptr<float>(),
        sz.data_ptr<float>(), cpml, solver);
    LAUNCH_A13_ADJOINT_P_TO_V(order, lc.grid, lc.block,
        adj_view, sx.data_ptr<float>(), sy.data_ptr<float>(), sz.data_ptr<float>(), grad_ctx, solver);
}

// Adjoint half-step B: lp += Df(D*lv).
void a13_adjoint_B(int order, const fdtd::LaunchConfig& lc, A13WavefieldPointer adj_view,
                   const Buf& dtr, Buf& sx, Buf& sy, Buf& sz, const ElasticCPMLPointer& cpml,
                   const SGradParam& grad_ctx, const SolverContext& solver)
{
    SWEEP_LAUNCH_ROWS((adjoint_premultiply_vel_kernel<0>), AdjointPremultiplyVelRows::run,
        lc.grid, lc.block,
        adj_view, dtr.data_ptr<float>(), sx.data_ptr<float>(), sy.data_ptr<float>(),
        sz.data_ptr<float>(), cpml, solver);
    LAUNCH_A13_ADJOINT_V_TO_P(order, lc.grid, lc.block,
        adj_view, sx.data_ptr<float>(), sy.data_ptr<float>(), sz.data_ptr<float>(), grad_ctx, solver);
}

// One thread per frame cell and shot (A13Frame).
fdtd::LaunchConfig a13_frame_launch(const A13Frame& frame, int B)
{
    const long long n = frame.count();
    dim3 block(256);
    dim3 grid(static_cast<unsigned>(n > 0 ? (n + 255) / 256 : 1), B);
    return {block, grid};
}

// The ring: the outermost layer of cells of the physical box, where the
// in_cpml cells calculate_grad_ring_kernel and ring_copy_kernel serve lie.
A13Frame a13_ring_frame(const SolverContext& s)
{
    const CellBox3 box = a13_grad_box_host(s);
    return a13_make_frame(box, CellBox3{box.x0 + 1, box.x1 - 1, box.y0 + 1, box.y1 - 1,
                                        box.z0 + 1, box.z1 - 1});
}

// The rho term on the in_cpml cells (calculate_grad_ring_kernel).
void a13_grad_ring(const SolverContext& solver, const float* vx_now, const float* vy_now,
                   const float* vz_now, const float* vx_prev, const float* vy_prev,
                   const float* vz_prev, A13WavefieldPointer adj_view, const Buf& rho,
                   Buf& grad_rho)
{
    const A13Frame ring = a13_ring_frame(solver);
    const auto lc = a13_frame_launch(ring, solver.B);
    SWEEP_LAUNCH(calculate_grad_ring_kernel, lc.grid, lc.block,
        ring, vx_now, vy_now, vz_now, vx_prev, vy_prev, vz_prev, adj_view, rho.data_ptr<float>(),
        grad_rho.data_ptr<float>(), solver);
}

// Shared entry checks and setup of every backward mode.
struct Setup {
    Buf vp_t, rho_t;
    int B = 0, nz = 0, ny = 0, nx = 0;
    float dx = 0.f, dy = 0.f, dz = 0.f;

    Setup(const BackwardInputCore& p, const char* mode)
    {
        SWEEP_CHECK(!p.free_surface, "Acoustic1st3D ", mode,
                    ": free_surface=True is not implemented.");
        SWEEP_CHECK(p.pml_vals.size() == 12,
                    "Acoustic1st3D impl='c' supports pml_type='cpmls' only (12 CPML profiles), got ",
                    p.pml_vals.size(), " profiles.");
        SWEEP_CHECK(p.spacing.size() >= 3, "Acoustic1st3D ", mode, ": spacing length >= 3 required.");
        dx = p.spacing[0];
        dy = p.spacing[1];
        dz = p.spacing[2];
        SWEEP_CHECK(p.models.size() == 2, "Acoustic1st3D ", mode,
                    " expects 2 model tensors [vp, rho]; got ", p.models.size());
        vp_t  = p.models[0];
        rho_t = p.models[1];
        B  = vp_t.size(0) * vp_t.size(1);
        nz = vp_t.size(2);
        ny = vp_t.size(3);
        nx = vp_t.size(4);
    }

    SolverContext solver(const BackwardInputCore& p) const
    {
        return SolverContext{3, nx, ny, nz, B, p.dt, p.nt, p.M, p.abcn, p.free_surface,
                             p.lap_coes.data_ptr<float>(), p.grad_coes.data_ptr<float>(),
                             dx, dy, dz};
    }

    SGradParam grad_ctx(const BackwardInputCore& p) const
    {
        return SGradParam{1, nx, nx * ny, p.M, p.grad_coes.data_ptr<float>(), dx, dy, dz};
    }

    size_t comp() const { return (size_t)B * nz * ny * nx; }
};

void inject_residuals(const BackwardInputCore& p, const A13WavefieldPointer& adj_view,
                      const fdtd::LaunchConfig& cfg, int it, int nsrc, const SolverContext& solver)
{
    const IntSpan receiver_fields = p.receiver_field_indices;
    for (int irec = 0; irec < static_cast<int>(receiver_fields.size()); ++irec) {
        float* field = a13_field_ptr(adj_view, receiver_fields[irec]);
        if (field == nullptr) continue;
        SWEEP_LAUNCH(add_source_3d, cfg.grid, cfg.block,
            field, p.adjoint_source.select(0, irec).data_ptr<float>(),
            p.adjoint_sources_loc.data_ptr<int>(), it, nsrc, solver);
    }
}

// One reverse step of the full / checkpoint modes: A, image, B.
struct StepFields {
    const float *vx_now, *vy_now, *vz_now, *p_prev, *vx_prev, *vy_prev, *vz_prev;
};

void reverse_step(int it, int order, const fdtd::LaunchConfig& lc, A13WavefieldPointer adj_view,
                  const A1Derived& dm, Buf& sx, Buf& sy, Buf& sz,
                  const ElasticCPMLPointer& cpml, const SGradParam& grad_ctx,
                  const SolverContext& solver, const StepFields& f, const Setup& su,
                  Buf& grad_vp, Buf& grad_rho)
{
    if (it > 0)
        a13_adjoint_A(order, lc, adj_view, dm.k, sx, sy, sz, cpml, grad_ctx, solver);
    LAUNCH_A13_CALC_GRAD(order, lc.grid, lc.block,
        f.vx_now, f.vy_now, f.vz_now, f.p_prev, adj_view,
        su.vp_t.data_ptr<float>(), su.rho_t.data_ptr<float>(),
        grad_vp.data_ptr<float>(), grad_rho.data_ptr<float>(), grad_ctx, solver);
    a13_grad_ring(solver, f.vx_now, f.vy_now, f.vz_now, f.vx_prev, f.vy_prev, f.vz_prev,
                  adj_view, su.rho_t, grad_rho);
    if (it > 0)
        a13_adjoint_B(order, lc, adj_view, dm.dtr, sx, sy, sz, cpml, grad_ctx, solver);
}

}  // anonymous namespace


BackwardOutputCore backward_core(const BackwardInputCore& in)
{
    sweep::DeviceGuard device_guard(device_index_of(in.models[0]));
    const auto& p = in;
    BackwardOutputCore out;
    const Setup su(p, "backward");
    const auto dm = derive_models(p, su.vp_t, su.rho_t, "acoustic1st3d::backward");

    SWEEP_CHECK(p.u_forward.defined(),
                "Acoustic1st3D backward (full mode) requires the forward to be run with "
                "save_all_wavefields=True so u_forward is populated.");
    SWEEP_CHECK(p.u_forward.dim() == 6 && p.u_forward.size(1) == 4,
                "u_forward must be (nt, 4, B, nz, ny, nx) [p, vx, vy, vz]; got dim ", p.u_forward.dim());

    A13StateTensor adjoint;
    SWEEP_CHECK(!p.adjoint_wavefields.empty(),
                "acoustic1st3d/full requires the propagator-bound adjoint_wavefields "
                "(cuda_layout.base_nvar + cuda_layout.pml_nvar)");
    adjoint.bind(p.adjoint_wavefields);
    auto adj_view = adjoint.view();

    const auto& gs = grad_slots(p);
    auto grad_vp  = pool_required(gs, GRAD_VP, su.vp_t, "grads_out");
    auto grad_rho = pool_required(gs, GRAD_RHO, su.rho_t, "grads_out");

    const SolverContext solver = su.solver(p);
    const SGradParam grad_ctx = su.grad_ctx(p);
    auto launch_config = fdtd::Wave3D::make(su.nx, su.ny, su.nz, su.B);

    ElasticCPMLTensor cpml;
    cpml.bind(p.pml_vals, 3);
    auto cpml_view = cpml.view();

    const auto& ws = workspace_slots(p, SEED_P + 1);
    auto scratch_x  = pool_required(ws, SCRATCH_X, su.vp_t, "adjoint_workspace");
    auto scratch_y  = pool_required(ws, SCRATCH_Y, su.vp_t, "adjoint_workspace");
    auto scratch_z  = pool_required(ws, SCRATCH_Z, su.vp_t, "adjoint_workspace");
    auto zero_state = pool_required(ws, ZERO_PREV, su.vp_t, "adjoint_workspace");

    const int adjoint_nsrc = p.adjoint_sources_loc.defined() ? p.adjoint_sources_loc.size(1) : 0;
    auto adj_src_config = fdtd::Geom::make(adjoint_nsrc > 0 ? adjoint_nsrc : 1, su.B);

    const int order = (p.M <= 4) ? static_cast<int>(2 * p.M) : -1;
    const float* zero = zero_state.data_ptr<float>();

    for (int it = static_cast<int>(p.nt) - 1; it >= 0; --it) {
        inject_residuals(p, adj_view, adj_src_config, it, adjoint_nsrc, solver);

        auto now = p.u_forward.select(0, it);
        StepFields f{now.select(0, 1).data_ptr<float>(), now.select(0, 2).data_ptr<float>(),
                     now.select(0, 3).data_ptr<float>(), zero, zero, zero, zero};
        if (it > 0) {
            auto prev = p.u_forward.select(0, it - 1);
            f.p_prev  = prev.select(0, 0).data_ptr<float>();
            f.vx_prev = prev.select(0, 1).data_ptr<float>();
            f.vy_prev = prev.select(0, 2).data_ptr<float>();
            f.vz_prev = prev.select(0, 3).data_ptr<float>();
        }
        reverse_step(it, order, launch_config, adj_view, dm, scratch_x, scratch_y, scratch_z,
                     cpml_view, grad_ctx, solver, f, su, grad_vp, grad_rho);
    }

    out.grads = {grad_vp, grad_rho};
    return out;
}


// ---------------------------------------------------------------------------
// Boundary-saving backward (acoustic1st2d's backward_bs, one axis more).
// Seeded from u_last_two; for it = nt-1 .. 1:
//   residual -> un-inject the source -> reverse the pressure update (with the
//   interior imaging into acc_k and A's pre-multiply) -> restore p's band ->
//   A's pre-multiply on the rest -> A fused with B's pre-multiply -> rim
//   imaging -> B -> copy v(it) on the ring -> reverse the velocity update
//   (with the interior imaging into acc_d) -> restore the velocities' band ->
//   the ring's rho term.
// Step 0 images nothing (v(0) and p(-1) are zero).
// ---------------------------------------------------------------------------
BackwardOutputCore backward_bs_core(const BackwardInputCore& in)
{
    sweep::DeviceGuard device_guard(device_index_of(in.models[0]));
    const auto& p = in;
    BackwardOutputCore out;
    const Setup su(p, "backward_bs");
    const auto dm = derive_models(p, su.vp_t, su.rho_t, "acoustic1st3d::backward_bs");

    const SolverContext solver = su.solver(p);
    const SGradParam grad_ctx = su.grad_ctx(p);
    const int order = (p.M <= 4) ? static_cast<int>(2 * p.M) : -1;

    A13StateTensor adjoint;
    SWEEP_CHECK(!p.adjoint_wavefields.empty(),
                "acoustic1st3d/bs requires the propagator-bound adjoint_wavefields "
                "(cuda_layout.base_nvar + cuda_layout.pml_nvar)");
    adjoint.bind(p.adjoint_wavefields);
    auto adj_view = adjoint.view();

    A13StateTensor forward;
    wavefields_required(p.forward_wavefields, A13StateTensor::RECON_WF_COUNT, su.vp_t,
                        "acoustic1st3d/bs reconstruction (cuda_layout.bs_reconstruction_nvar)");
    forward.bind_physical(p.forward_wavefields);
    auto for_view = forward.view();

    SWEEP_CHECK(p.u_last_two.defined(),
                "Acoustic1st3D backward_bs requires p.u_last_two from the boundary-saving forward.");
    for (int f = 0; f < 4; ++f)
        copy_tensor_cuda_async(forward.t[f], p.u_last_two.select(0, f).select(0, 0));

    const auto& gs = grad_slots(p);
    auto grad_vp  = pool_required(gs, GRAD_VP, su.vp_t, "grads_out");
    auto grad_rho = pool_required(gs, GRAD_RHO, su.rho_t, "grads_out");

    ElasticCPMLTensor cpml;
    cpml.bind(p.pml_vals, 3);
    auto cpml_view = cpml.view();

    EffectiveBoundarySaver boundary_saver;
    const int save_width = solver.M + 1;
    SWEEP_CHECK(p.boundary_compress.empty(), "boundary compression (BoundarySaving(compress=...)) is not implemented on this driver");
    const bool staged_boundary = p.boundary_on_cpu || p.boundary_on_disk;
    if (staged_boundary) {
        boundary_saver.allocate(
            /*use_bs=*/true, /*dim=*/3, /*nvar=*/4, solver, su.vp_t,
            save_width, /*last_two_nvar=*/1, /*override_storage=*/true,
            /*store_on_gpu_override=*/false, p.transfer_interval,
            p.boundary_cpu, p.boundary_gpu, /*last_two=*/p.u_last_two,
            p.use_pinned_memory, /*tangent_pad=*/0, p.boundary_staging, p.boundary_compress);
    } else {
        boundary_saver.allocate(
            /*use_bs=*/true, /*dim=*/3, /*nvar=*/4, solver, su.vp_t,
            save_width, /*last_two_nvar=*/1, /*override_storage=*/true,
            /*store_on_gpu_override=*/true, /*transfer_interval=*/1,
            /*boundary_cpu=*/{}, p.boundary_gpu, /*last_two=*/p.u_last_two,
            p.use_pinned_memory, /*tangent_pad=*/0, p.boundary_staging, p.boundary_compress);
        if (p.boundary_gpu.empty() && !p.u_boundary.empty())
            boundary_saver.load_from_vector(p.u_boundary, su.vp_t);
    }
    auto bs = boundary_saver.view();

    auto launch_config = fdtd::Wave3D::make(su.nx, su.ny, su.nz, su.B);

    const auto& ws = workspace_slots(p, N_SLOTS_BS);
    auto scratch_x = pool_required(ws, SCRATCH_X, su.vp_t, "adjoint_workspace");
    auto scratch_y = pool_required(ws, SCRATCH_Y, su.vp_t, "adjoint_workspace");
    auto scratch_z = pool_required(ws, SCRATCH_Z, su.vp_t, "adjoint_workspace");
    auto acc_k     = pool_required(ws, ACC_K, su.vp_t, "adjoint_workspace");
    auto acc_d     = pool_required(ws, ACC_D, su.vp_t, "adjoint_workspace");
    auto q_x       = pool_required(ws, Q_X, su.vp_t, "adjoint_workspace");
    auto q_y       = pool_required(ws, Q_Y, su.vp_t, "adjoint_workspace");
    auto q_z       = pool_required(ws, Q_Z, su.vp_t, "adjoint_workspace");
    zero_tensor_device_async(acc_k);
    zero_tensor_device_async(acc_d);

    const CellBox3 whole{0, su.nx, 0, su.ny, 0, su.nz};
    const A13Frame outside_nopml = a13_make_frame(whole, a13_nopml_box_host(solver));
    const auto outside_nopml_lc = a13_frame_launch(outside_nopml, su.B);
    const A13Frame grad_box = a13_make_frame(a13_grad_box_host(solver), CellBox3{0, 0, 0, 0, 0, 0});
    const A13Frame rim = a13_make_frame(a13_grad_box_host(solver), a13_nopml_box_host(solver));
    const A13Frame ring = a13_ring_frame(solver);
    const auto rim_lc  = a13_frame_launch(rim, su.B);
    const auto ring_lc = a13_frame_launch(ring, su.B);

    const int adjoint_nsrc = p.adjoint_sources_loc.defined() ? p.adjoint_sources_loc.size(1) : 0;
    const int forward_nsrc = p.forward_sources_loc.defined() ? p.forward_sources_loc.size(1) : 0;
    const IntSpan source_fields = p.source_field_indices;
    const int nsrc_fields = static_cast<int>(source_fields.size());
    auto adj_src_config = fdtd::Geom::make(adjoint_nsrc > 0 ? adjoint_nsrc : 1, su.B);
    auto fwd_src_config = fdtd::Geom::make(forward_nsrc > 0 ? forward_nsrc : 1, su.B);
    SWEEP_CHECK(nsrc_fields == 0 || p.forward_source.defined(),
                "Acoustic1st3D backward_bs: forward_source must be defined when source fields "
                "are un-injected.");

    AsyncCopyContext async_copy(staged_boundary);
    const std::vector<std::string> disk_files = p.boundary_disk_files.vec();   // the runtime keeps a pointer to it
    BoundaryRuntime boundary_runtime(
        boundary_saver, /*dim=*/3, /*use_bs=*/true, p.boundary_on_cpu, p.boundary_on_disk,
        p.boundary_disk_async_read, p.transfer_interval, p.boundary_ring_buffers, disk_files,
        async_copy.compute_stream, async_copy.copy_stream);
    boundary_runtime.prefetch_initial_backward_chunk(p.nt);

    for (int it = static_cast<int>(p.nt) - 1; it >= 1; --it) {
        inject_residuals(p, adj_view, adj_src_config, it, adjoint_nsrc, solver);

        for (int isrc = 0; isrc < nsrc_fields; ++isrc) {
            float* field = a13_field_ptr(for_view, source_fields[isrc]);
            if (field == nullptr) continue;
            SWEEP_LAUNCH(add_source_3d_signed, fwd_src_config.grid, fwd_src_config.block,
                field, p.forward_source.data_ptr<float>(), p.forward_sources_loc.data_ptr<int>(),
                it, forward_nsrc, -1.0f, solver);
        }

        // p(it-1) = p~(it) + K Df(v(it)) in the interior, band restored; and
        // acc_k -= lp Df(v(it)) there, and kernel A's P = K lp on those cells.
        LAUNCH_A13_PRESSURE_NOPML(order, launch_config.grid, launch_config.block,
            for_view, dm.k.data_ptr<float>(), adj_view, acc_k.data_ptr<float>(),
            scratch_x.data_ptr<float>(), scratch_y.data_ptr<float>(), scratch_z.data_ptr<float>(),
            grad_ctx, solver);
        boundary_runtime.restore_backward_3d_field(
            it, for_view.p, launch_config.grid, launch_config.block,
            bs, save_width, -p.M, solver, /*field_idx=*/0, /*wait_chunk=*/true, /*record_done=*/false);

        // A: P on the rest of the grid, then lv += Db(P) with B's Q = D lv.
        SWEEP_LAUNCH(adjoint_premultiply_pressure_frame_kernel, outside_nopml_lc.grid,
            outside_nopml_lc.block, outside_nopml, adj_view, dm.k.data_ptr<float>(),
            scratch_x.data_ptr<float>(), scratch_y.data_ptr<float>(), scratch_z.data_ptr<float>(),
            cpml_view, solver);
        LAUNCH_A13_ADJOINT_P_TO_V_Q(order, launch_config.grid, launch_config.block,
            adj_view, scratch_x.data_ptr<float>(), scratch_y.data_ptr<float>(),
            scratch_z.data_ptr<float>(), dm.dtr.data_ptr<float>(), q_x.data_ptr<float>(),
            q_y.data_ptr<float>(), q_z.data_ptr<float>(), cpml_view, grad_ctx, solver);
        LAUNCH_A13_GRAD_RIM(order, rim_lc.grid, rim_lc.block,
            rim, for_view.vx, for_view.vy, for_view.vz, for_view.p, adj_view,
            acc_k.data_ptr<float>(), acc_d.data_ptr<float>(), grad_ctx, solver);
        // B: lp += Df(Q).
        LAUNCH_A13_ADJOINT_V_TO_P(order, launch_config.grid, launch_config.block,
            adj_view, q_x.data_ptr<float>(), q_y.data_ptr<float>(), q_z.data_ptr<float>(),
            grad_ctx, solver);
        // v(it) on the in_cpml cells, for the ring term once v(it-1) is back.
        SWEEP_LAUNCH(ring_copy_kernel, ring_lc.grid, ring_lc.block,
            ring, for_view.vx, for_view.vy, for_view.vz, scratch_x.data_ptr<float>(),
            scratch_y.data_ptr<float>(), scratch_z.data_ptr<float>(), solver);

        // v(it-1) = v(it) + D Db(p(it-1)) in the interior, band restored, and
        // acc_d -= lv . Db(p(it-1)) there.
        LAUNCH_A13_VELOCITY_NOPML(order, launch_config.grid, launch_config.block,
            for_view, dm.dtr.data_ptr<float>(), adj_view, acc_d.data_ptr<float>(), grad_ctx,
            solver);
        float* vel_fields[3] = { for_view.vx, for_view.vy, for_view.vz };
        for (int f = 0; f < 3; ++f) {
            boundary_runtime.restore_backward_3d_field(
                it, vel_fields[f], launch_config.grid, launch_config.block,
                bs, save_width, -p.M, solver, /*field_idx=*/1 + f,
                /*wait_chunk=*/false, /*record_done=*/(f == 2));
        }
        a13_grad_ring(solver, scratch_x.data_ptr<float>(), scratch_y.data_ptr<float>(),
                      scratch_z.data_ptr<float>(), for_view.vx, for_view.vy, for_view.vz,
                      adj_view, su.rho_t, grad_rho);

        boundary_runtime.prefetch_next_backward_chunk_if_needed(it, p.nt);
    }

    {
        const auto lc = a13_frame_launch(grad_box, su.B);
        SWEEP_LAUNCH(a13_grad_from_acc_kernel, lc.grid, lc.block,
            grad_box, acc_k.data_ptr<float>(), acc_d.data_ptr<float>(),
            su.vp_t.data_ptr<float>(), su.rho_t.data_ptr<float>(),
            grad_vp.data_ptr<float>(), grad_rho.data_ptr<float>(), solver);
    }

    boundary_runtime.synchronize();

    out.grads = {grad_vp, grad_rho};
    return out;
}


// ---------------------------------------------------------------------------
// Chunked-checkpoint backward: per chunk (last to first) load the chunk-start
// state, replay the forward over the chunk into u_chunk (seg, 4, B, nz, ny,
// nx), then run the full-mode reverse loop over it.  The chunk-start state's
// p, vx, vy, vz are snapshotted into the seeds (the state before the chunk's
// first step).
// ---------------------------------------------------------------------------
BackwardOutputCore backward_ckpt_core(const BackwardInputCore& in)
{
    sweep::DeviceGuard device_guard(device_index_of(in.models[0]));
    const auto& p = in;
    BackwardOutputCore out;
    const Setup su(p, "backward_ckpt");
    SWEEP_CHECK(p.checkpoint_interval >= 1, "checkpoint_interval must be >= 1");
    SWEEP_CHECK(p.checkpoints.size() == 10,
                "Acoustic1st3D backward_ckpt expects 10 checkpoint tensors "
                "(4 physical + 6 CPML memory); got ", p.checkpoints.size());
    const auto dm = derive_models(p, su.vp_t, su.rho_t, "acoustic1st3d::backward_ckpt");

    const SolverContext solver = su.solver(p);
    const SGradParam grad_ctx = su.grad_ctx(p);
    const int order = (p.M <= 4) ? static_cast<int>(2 * p.M) : -1;

    A13StateTensor adjoint;
    SWEEP_CHECK(!p.adjoint_wavefields.empty(),
                "acoustic1st3d/ckpt requires the propagator-bound adjoint_wavefields "
                "(cuda_layout.base_nvar + cuda_layout.pml_nvar)");
    adjoint.bind(p.adjoint_wavefields);
    auto adj_view = adjoint.view();
    adjoint.zero_state();

    A13StateTensor fwd_state;
    {
        const char* what = "acoustic1st3d ckpt replay state";
        SWEEP_CHECK(!p.forward_wavefields.empty(),
                    "acoustic1st3d/ckpt requires the propagator-bound forward_wavefields "
                    "replay state (cuda_layout base_nvar + pml_nvar slots)");
        auto state = wavefield_set(p.forward_wavefields, 0, A13StateTensor::CKPT_STATE_COUNT, what);
        for (int i = 0; i < A13StateTensor::CKPT_STATE_COUNT; ++i)
            pool_slot_checked(state, i, su.vp_t, what);
        fwd_state.bind(state);
    }
    auto fwd_view = fwd_state.view();

    CheckpointRuntime checkpoint_runtime(
        p.checkpoints, /*expected_tensors=*/10, /*enabled=*/true, /*recursive=*/false,
        p.checkpoint_interval, p.checkpoint_steps, p.checkpoint_on_cpu,
        "backward_chunk", "acoustic1st3d");

    ElasticCPMLTensor cpml;
    cpml.bind(p.pml_vals, 3);
    auto cpml_view = cpml.view();

    const auto& gs = grad_slots(p);
    auto grad_vp  = pool_required(gs, GRAD_VP, su.vp_t, "grads_out");
    auto grad_rho = pool_required(gs, GRAD_RHO, su.rho_t, "grads_out");

    auto launch_config = fdtd::Wave3D::make(su.nx, su.ny, su.nz, su.B);

    const auto& ws = workspace_slots(p, N_SLOTS);
    auto scratch_x = pool_required(ws, SCRATCH_X, su.vp_t, "adjoint_workspace");
    auto scratch_y = pool_required(ws, SCRATCH_Y, su.vp_t, "adjoint_workspace");
    auto scratch_z = pool_required(ws, SCRATCH_Z, su.vp_t, "adjoint_workspace");
    auto zero_prev = pool_required(ws, ZERO_PREV, su.vp_t, "adjoint_workspace");
    Buf seed[4] = {pool_required(ws, SEED_P, su.vp_t, "adjoint_workspace"),
                   pool_required(ws, SEED_VX, su.vp_t, "adjoint_workspace"),
                   pool_required(ws, SEED_VY, su.vp_t, "adjoint_workspace"),
                   pool_required(ws, SEED_VZ, su.vp_t, "adjoint_workspace")};

    const int adjoint_nsrc = p.adjoint_sources_loc.defined() ? p.adjoint_sources_loc.size(1) : 0;
    const int forward_nsrc = p.forward_sources_loc.defined() ? p.forward_sources_loc.size(1) : 0;
    const IntSpan source_fields = p.source_field_indices;
    const int nsrc_fields = static_cast<int>(source_fields.size());
    auto adj_src_config = fdtd::Geom::make(adjoint_nsrc > 0 ? adjoint_nsrc : 1, su.B);
    auto fwd_src_config = fdtd::Geom::make(forward_nsrc > 0 ? forward_nsrc : 1, su.B);

    const int chunk_size = p.checkpoint_interval;
    const int num_chunks = (static_cast<int>(p.nt) + chunk_size - 1) / chunk_size;

    auto u_chunk = pool_required(p.checkpoint_replay, 0, {chunk_size, 4, su.B, su.nz, su.ny, su.nx},
                                 "checkpoint_replay");
    const size_t comp = su.comp();
    float* const phys[4] = {fwd_view.p, fwd_view.vx, fwd_view.vy, fwd_view.vz};
    const float* zero = zero_prev.data_ptr<float>();

    for (int chunk_id = num_chunks - 1; chunk_id >= 0; --chunk_id) {
        const int start = chunk_id * chunk_size;
        const int end = std::min(static_cast<int>(p.nt), start + chunk_size);
        const int local_len = end - start;

        if (chunk_id == 0)
            fwd_state.zero_state();
        else
            checkpoint_runtime.load(chunk_id, fwd_state.state_tensors());

        for (int f = 0; f < 4; ++f)
            cudaMemcpyAsync(seed[f].data_ptr<float>(), phys[f], comp * sizeof(float),
                            cudaMemcpyDeviceToDevice);

        for (int local_i = 0; local_i < local_len; ++local_i) {
            const int it = start + local_i;
            LAUNCH_A13_VELOCITY(order, launch_config.grid, launch_config.block,
                                fwd_view, dm.dtr.data_ptr<float>(), grad_ctx, cpml_view, solver);
            LAUNCH_A13_PRESSURE(order, launch_config.grid, launch_config.block,
                                fwd_view, dm.k.data_ptr<float>(), grad_ctx, cpml_view, solver);
            for (int isrc = 0; isrc < nsrc_fields; ++isrc) {
                float* field = a13_field_ptr(fwd_view, source_fields[isrc]);
                if (field == nullptr) continue;
                SWEEP_LAUNCH(add_source_3d, fwd_src_config.grid, fwd_src_config.block,
                    field, p.forward_source.data_ptr<float>(), p.forward_sources_loc.data_ptr<int>(),
                    it, forward_nsrc, solver);
            }
            float* slot = u_chunk.select(0, local_i).data_ptr<float>();
            for (int f = 0; f < 4; ++f)
                cudaMemcpyAsync(slot + f * comp, phys[f], comp * sizeof(float), cudaMemcpyDeviceToDevice);
        }

        for (int local_i = local_len - 1; local_i >= 0; --local_i) {
            const int it = start + local_i;
            inject_residuals(p, adj_view, adj_src_config, it, adjoint_nsrc, solver);

            auto now = u_chunk.select(0, local_i);
            StepFields f{now.select(0, 1).data_ptr<float>(), now.select(0, 2).data_ptr<float>(),
                         now.select(0, 3).data_ptr<float>(), zero, zero, zero, zero};
            if (it > 0 && local_i > 0) {
                auto prev = u_chunk.select(0, local_i - 1);
                f.p_prev  = prev.select(0, 0).data_ptr<float>();
                f.vx_prev = prev.select(0, 1).data_ptr<float>();
                f.vy_prev = prev.select(0, 2).data_ptr<float>();
                f.vz_prev = prev.select(0, 3).data_ptr<float>();
            } else if (it > 0) {
                f.p_prev  = seed[0].data_ptr<float>();
                f.vx_prev = seed[1].data_ptr<float>();
                f.vy_prev = seed[2].data_ptr<float>();
                f.vz_prev = seed[3].data_ptr<float>();
            }
            reverse_step(it, order, launch_config, adj_view, dm, scratch_x, scratch_y, scratch_z,
                         cpml_view, grad_ctx, solver, f, su, grad_vp, grad_rho);
        }
    }

    out.grads = {grad_vp, grad_rho};
    return out;
}

BackwardOutputCore backward_recursive_ckpt_core(const BackwardInputCore& /*in*/)
{
    SWEEP_CHECK(false, "Acoustic1st3D CUDA backward_recursive_ckpt is not implemented; "
                       "use Ckpt(mode='chunk', ...).");
    return {};
}

}  // namespace acoustic1st3d
