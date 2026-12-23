// ---------------------------------------------------------------------------
// Acoustic1st -- 2-D first-order CUDA backward (cpmls).
//
// A hand-written driver after acoustic_vti_1st_2d/backward.cu, one reverse
// step per forward step, in the order
//     inject residual -> A (adjoint of the pressure update) -> image -> B
// (adjoint of the velocity update): the rho term needs the complete lv(it),
// which exists only once A has added this step's pressure-update coupling.
//
//   - backward(): the saved history u_forward (nt, 3, B, nz, nx) = [p, vx, vz].
//   - backward_bs(): reconstructs [p, vx, vz] from u_last_two with the NOPML
//     kernels, restoring the band from the boundary saver.
//   - backward_ckpt(): chunked replay from the 7-tensor checkpoints.
//   - backward_recursive_ckpt(): refuses (C_HAS_RECURSIVE_CKPT = False).
//
// Gradients follow Acoustic1st.MODEL_SPECS: [vp, rho].  The adjoint and the
// gradient formulas are derived in kernels.cuh.
// ---------------------------------------------------------------------------

#include <cuda_runtime.h>
#include "../../launch/launch.h"   // SWEEP_LAUNCH

#include "acoustic1st2d.h"
#include "kernels.cuh"
#include "models.h"

#include "../../common/common.cuh"
#include "../../common/context.h"
#include "../../common/cudautils.h"
#include "../../common/elastic.h"
#include "../../common/boundarysaver.cuh"
#include "../../common/boundary_runtime.cuh"
#include "../../common/checkpoint_runtime.cuh"
#include "../../launch/config.h"

namespace acoustic1st2d {

// ---------------------------------------------------------------------------
// Frame kernels (A1Frame, kernels.cuh): one thread per frame cell and shot.
// Defined here, not in kernels.cuh, so that the core holds one copy of each; and
// not in kernels.cu, so that the host core inlines them into their launch loop.
// ---------------------------------------------------------------------------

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

// The rho term on the in_cpml cells of the physical box (the last physical
// column / row on a high band face, the first on a low one).  The velocity
// update there read Db(p) + psi, with psi nonzero on the high faces (the
// half-step profiles start inside the box, see a1_cpml_interior_box), so its
// dL/d(1/rho) is -dt lv (Db p + psi) = rho lv (v(it) - v(it-1)):
//   grad_rho += -lv (v(it) - v(it-1)) / rho
// per component, x on in_cpml_x cells and z on in_cpml_z cells, which
// calculate_grad_cell leaves out.  Every other cell returns at once.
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

namespace {

enum GradSlot : int { GRAD_VP = 0, GRAD_RHO, N_GRADS };

// p.grads_out as the propagator binds it: {grad_vp, grad_rho}, zeroed on the
// Python side and accumulated here (no wavelet slot).
BufList grad_slots(const BackwardInputCore& p)
{
    SWEEP_CHECK(static_cast<int>(p.grads_out.size()) == N_GRADS,
                "acoustic1st2d/backward requires the propagator-bound grads_out (",
                static_cast<int>(N_GRADS), " tensors {grad_vp, grad_rho}), got ",
                p.grads_out.size());
    return p.grads_out;
}

// p.adjoint_workspace (Acoustic1st.cuda_layout.backward_workspace_nvar = 4):
// the two pre-multiply scratch grids, a read-only zero "previous pressure"
// for the first reverse step (the pool is zeroed before every
// gradient-bearing forward) and the checkpoint mode's chunk-boundary seed.
// SEED_VX / SEED_VZ exist in the checkpoint mode only (cuda_layout
// backward_workspace_shapes): v(start-1) for calculate_grad_ring at a chunk's
// first reverse step.
// The boundary-saving mode takes slots 4 and 5 as its K / D image
// accumulators (ACC_K, ACC_D; a1_grad_from_acc_kernel) and two more for the
// velocity pre-multiply Q, which its fused kernel A writes while it reads P
// from SCRATCH_X / SCRATCH_Z (Q_X, Q_Z).
enum WorkspaceSlot : int { SCRATCH_X = 0, SCRATCH_Z, ZERO_PREV, SEED_P, SEED_VX, SEED_VZ, N_SLOTS };
constexpr int ACC_K = SEED_VX, ACC_D = SEED_VZ, Q_X = N_SLOTS, Q_Z = N_SLOTS + 1;
constexpr int N_SLOTS_BS = N_SLOTS + 2;

// ``n``: SEED_P + 1 in the full mode, N_SLOTS in the checkpoint mode,
// N_SLOTS_BS in the boundary-saving mode (cuda_layout.backward_workspace_shapes).
BufList workspace_slots(const BackwardInputCore& p, int n)
{
    SWEEP_CHECK(static_cast<int>(p.adjoint_workspace.size()) == n,
                "acoustic1st2d/backward requires the propagator-bound adjoint_workspace (",
                n, " tensors, cuda_layout.backward_workspace_shapes), got ",
                p.adjoint_workspace.size());
    return p.adjoint_workspace;
}

// bind(): the full 7-slot list [p, vx, vz, phix, phiz, psix, psiz] -- the
// adjoint state and the checkpoint replay state.  bind_physical(): the
// 3-slot bs reconstruction [p, vx, vz]; the memory members stay undefined and
// view() hands nullptr for them (only the NOPML kernels see that view).
struct A1StateTensor {
    static constexpr int RECON_WF_COUNT = 3;
    static constexpr const char* RECON_LIST_DESC = "[p, vx, vz]";
    static constexpr int CKPT_STATE_COUNT = 7;

    Buf p_t, vx_t, vz_t, phix_t, phiz_t, psix_t, psiz_t;

    void bind(const std::vector<Buf>& tensors)
    {
        SWEEP_CHECK(tensors.size() == 7,
                    "Acoustic1st2D backward: expects 7 wavefield tensors, got ", tensors.size());
        p_t = tensors[0]; vx_t = tensors[1]; vz_t = tensors[2];
        phix_t = tensors[3]; phiz_t = tensors[4]; psix_t = tensors[5]; psiz_t = tensors[6];
    }

    void bind_physical(const std::vector<Buf>& tensors)
    {
        SWEEP_CHECK(static_cast<int>(tensors.size()) == RECON_WF_COUNT,
                    "Acoustic1st2D backward_bs: reconstruction list must hold ",
                    RECON_WF_COUNT, " tensors ", RECON_LIST_DESC, ", got ", tensors.size());
        p_t = tensors[0]; vx_t = tensors[1]; vz_t = tensors[2];
    }

    A1WavefieldPointer view() const
    {
        A1WavefieldPointer w{};
        w.p  = p_t.data_ptr<float>();
        w.vx = vx_t.data_ptr<float>();
        w.vz = vz_t.data_ptr<float>();
        w.phix = ptr_or_null(phix_t);
        w.phiz = ptr_or_null(phiz_t);
        w.psix = ptr_or_null(psix_t);
        w.psiz = ptr_or_null(psiz_t);
        return w;
    }

    std::vector<Buf> state_tensors() const
    {
        return {p_t, vx_t, vz_t, phix_t, phiz_t, psix_t, psiz_t};
    }

    void zero_state() const
    {
        zero_tensor_device_async(p_t);    zero_tensor_device_async(vx_t);
        zero_tensor_device_async(vz_t);
        zero_tensor_device_async(phix_t); zero_tensor_device_async(phiz_t);
        zero_tensor_device_async(psix_t); zero_tensor_device_async(psiz_t);
    }
};

#if defined(SWEEP_HOST_CORE)
// Host row launchers of the two pre-multiply kernels: pointwise, the interior
// box is in_pml_2d's interior at halo M (the CPML transpose is dead code
// there); the band and the grid's edge run through the kernels themselves.
inline CellBox a1_premultiply_box(const SolverContext& s)
{
    return CellBox{s.phys_x0(s.M), s.phys_x1(s.M), s.phys_z0(s.M), s.phys_z1(s.M)}
        .intersect({0, s.nx, 0, s.nz});
}

struct AdjointPremultiplyPressureRows {
    static void run(dim3 grid, dim3 block, A1WavefieldPointer adj, const float* k,
                    float* px, float* pz, ElasticCPMLPointer cpml, SolverContext solver)
    {
        sweep::host::launch_rows(
            grid, block, sweep::host::box_rows(a1_premultiply_box(solver)),
            [=](int ix, int iz, int b) {
                adjoint_premultiply_pressure_cell<0, CellPath::Interior>(ix, iz, b, adj, k, px,
                                                                         pz, cpml, solver);
            },
            [&](auto&&... a) { adjoint_premultiply_pressure_kernel<0>(a...); },
            adj, k, px, pz, cpml, solver);
    }
};

// The velocity memories' gate is in_cpml (a1_cpml_interior_box).
inline CellBox a1_premultiply_vel_box(const SolverContext& s)
{
    return CellBox{s.phys_x0(s.M) + (s.cut_x_lo() ? 0 : 1), s.phys_x1(s.M) - (s.cut_x_hi() ? 0 : 1),
                   s.phys_z0(s.M) + (s.cut_z_lo() ? 0 : 1), s.phys_z1(s.M) - (s.cut_z_hi() ? 0 : 1)}
        .intersect({0, s.nx, 0, s.nz});
}

struct AdjointPremultiplyVelRows {
    static void run(dim3 grid, dim3 block, A1WavefieldPointer adj, const float* dtr,
                    float* qx, float* qz, ElasticCPMLPointer cpml, SolverContext solver)
    {
        sweep::host::launch_rows(
            grid, block, sweep::host::box_rows(a1_premultiply_vel_box(solver)),
            [=](int ix, int iz, int b) {
                adjoint_premultiply_vel_cell<0, CellPath::Interior>(ix, iz, b, adj, dtr, qx, qz,
                                                                    cpml, solver);
            },
            [&](auto&&... a) { adjoint_premultiply_vel_kernel<0>(a...); },
            adj, dtr, qx, qz, cpml, solver);
    }
};
#endif

// Adjoint half-step A (of the pressure update): lv += Db(K*lp), band memory
// transposed in the pre-multiply.  sx / sz are one-component scratch grids,
// reused by half-step B.
void a1_adjoint_A(int order, const fdtd::LaunchConfig& lc, A1WavefieldPointer adj_view,
                  const Buf& k, Buf& sx, Buf& sz, const ElasticCPMLPointer& cpml,
                  const SGradParam& grad_ctx, const SolverContext& solver)
{
    SWEEP_LAUNCH_ROWS((adjoint_premultiply_pressure_kernel<0>), AdjointPremultiplyPressureRows::run,
        lc.grid, lc.block,
        adj_view, k.data_ptr<float>(), sx.data_ptr<float>(), sz.data_ptr<float>(), cpml, solver);
    LAUNCH_A1_ADJOINT_P_TO_V(order, lc.grid, lc.block,
        adj_view, sx.data_ptr<float>(), sz.data_ptr<float>(), grad_ctx, solver);
}

// Adjoint half-step B (of the velocity update): lp += Df(D*lv).
void a1_adjoint_B(int order, const fdtd::LaunchConfig& lc, A1WavefieldPointer adj_view,
                  const Buf& dtr, Buf& sx, Buf& sz, const ElasticCPMLPointer& cpml,
                  const SGradParam& grad_ctx, const SolverContext& solver)
{
    SWEEP_LAUNCH_ROWS((adjoint_premultiply_vel_kernel<0>), AdjointPremultiplyVelRows::run,
        lc.grid, lc.block,
        adj_view, dtr.data_ptr<float>(), sx.data_ptr<float>(), sz.data_ptr<float>(), cpml, solver);
    LAUNCH_A1_ADJOINT_V_TO_P(order, lc.grid, lc.block,
        adj_view, sx.data_ptr<float>(), sz.data_ptr<float>(), grad_ctx, solver);
}

// One thread per frame cell and shot (A1Frame).
fdtd::LaunchConfig a1_frame_launch(const A1Frame& frame, int B)
{
    const long long n = frame.count();
    dim3 block(256);
    dim3 grid(static_cast<unsigned>(n > 0 ? (n + 255) / 256 : 1), B);
    return {block, grid};
}

// The ring: the outermost row / column of the physical box, where the
// in_cpml cells calculate_grad_ring_kernel and ring_copy_kernel serve lie.
A1Frame a1_ring_frame(const SolverContext& s)
{
    const CellBox box = a1_grad_box_host(s);
    return a1_make_frame(box, CellBox{box.x0 + 1, box.x1 - 1, box.z0 + 1, box.z1 - 1});
}

// The rho term on the in_cpml cells (calculate_grad_ring_kernel).
void a1_grad_ring(const SolverContext& solver, const float* vx_now, const float* vz_now,
                  const float* vx_prev, const float* vz_prev, A1WavefieldPointer adj_view,
                  const Buf& rho, Buf& grad_rho)
{
    const A1Frame ring = a1_ring_frame(solver);
    const auto lc = a1_frame_launch(ring, solver.B);
    SWEEP_LAUNCH(calculate_grad_ring_kernel, lc.grid, lc.block,
        ring, vx_now, vz_now, vx_prev, vz_prev, adj_view, rho.data_ptr<float>(),
        grad_rho.data_ptr<float>(), solver);
}

// Shared entry checks and setup of every backward mode.
struct Setup {
    Buf vp_t, rho_t;
    int B = 0, nz = 0, nx = 0;
    float dx = 0.f, dz = 0.f;

    Setup(const BackwardInputCore& p, const char* mode)
    {
        SWEEP_CHECK(!p.free_surface, "Acoustic1st2D ", mode,
                    ": free_surface=True is not implemented.");
        SWEEP_CHECK(p.pml_vals.size() == 8,
                    "Acoustic1st2D impl='c' supports pml_type='cpmls' only (8 CPML profiles), got ",
                    p.pml_vals.size(), " profiles; use impl='eager' for pml_type='spml'.");
        SWEEP_CHECK(p.spacing.size() >= 2, "Acoustic1st2D ", mode, ": spacing length >= 2 required.");
        dx = p.spacing[0];   // Cartesian order; see forward.cu
        dz = p.spacing[1];
        SWEEP_CHECK(p.models.size() == 2, "Acoustic1st2D ", mode,
                    " expects 2 model tensors [vp, rho]; got ", p.models.size());
        vp_t  = p.models[0];
        rho_t = p.models[1];
        B  = vp_t.size(0) * vp_t.size(1);
        nz = vp_t.size(2);
        nx = vp_t.size(3);
    }

    SolverContext solver(const BackwardInputCore& p) const
    {
        return SolverContext{2, nx, 0, nz, B, p.dt, p.nt, p.M, p.abcn, p.free_surface,
                             p.lap_coes.data_ptr<float>(), p.grad_coes.data_ptr<float>(),
                             dx, 0.f, dz};
    }

    SGradParam grad_ctx(const BackwardInputCore& p) const
    {
        return SGradParam{1, 0, nx, p.M, p.grad_coes.data_ptr<float>(), dx, 0.f, dz};
    }
};

void inject_residuals(const BackwardInputCore& p, const A1WavefieldPointer& adj_view,
                      const fdtd::LaunchConfig& cfg, int it, int nsrc, const SolverContext& solver)
{
    const IntSpan receiver_fields = p.receiver_field_indices;
    for (int irec = 0; irec < static_cast<int>(receiver_fields.size()); ++irec) {
        float* field = a1_field_ptr(adj_view, receiver_fields[irec]);
        if (field == nullptr) continue;
        SWEEP_LAUNCH(add_source, cfg.grid, cfg.block,
            field, p.adjoint_source.select(0, irec).data_ptr<float>(),
            p.adjoint_sources_loc.data_ptr<int>(), it, nsrc, solver);
    }
}

}  // anonymous namespace


BackwardOutputCore backward_core(const BackwardInputCore& in)
{
    sweep::DeviceGuard device_guard(device_index_of(in.models[0]));
    const auto& p = in;
    BackwardOutputCore out;
    const Setup su(p, "backward");
    const auto dm = derive_models(p, su.vp_t, su.rho_t, "acoustic1st2d::backward");

    SWEEP_CHECK(p.u_forward.defined(),
                "Acoustic1st2D backward (full mode) requires the forward to be run with "
                "save_all_wavefields=True so u_forward is populated.");
    SWEEP_CHECK(p.u_forward.dim() == 5 && p.u_forward.size(1) == 3,
                "u_forward must be (nt, 3, B, nz, nx) [p, vx, vz]; got dim ", p.u_forward.dim());

    A1StateTensor adjoint;
    SWEEP_CHECK(!p.adjoint_wavefields.empty(),
                "acoustic1st2d/full requires the propagator-bound adjoint_wavefields "
                "(cuda_layout.base_nvar + cuda_layout.pml_nvar)");
    adjoint.bind(p.adjoint_wavefields);
    auto adj_view = adjoint.view();

    const auto& gs = grad_slots(p);
    auto grad_vp  = pool_required(gs, GRAD_VP, su.vp_t, "grads_out");
    auto grad_rho = pool_required(gs, GRAD_RHO, su.rho_t, "grads_out");

    const SolverContext solver = su.solver(p);
    const SGradParam grad_ctx = su.grad_ctx(p);
    auto launch_config = fdtd::Wave2D::make(su.nx, su.nz, su.B);

    ElasticCPMLTensor cpml;
    cpml.bind(p.pml_vals, 2);
    auto cpml_view = cpml.view();

    const auto& ws = workspace_slots(p, SEED_P + 1);
    auto scratch_x  = pool_required(ws, SCRATCH_X, su.vp_t, "adjoint_workspace");
    auto scratch_z  = pool_required(ws, SCRATCH_Z, su.vp_t, "adjoint_workspace");
    auto zero_state = pool_required(ws, ZERO_PREV, su.vp_t, "adjoint_workspace");

    int adjoint_nsrc = p.adjoint_sources_loc.defined() ? p.adjoint_sources_loc.size(1) : 0;
    auto adj_src_config = fdtd::Geom::make(adjoint_nsrc > 0 ? adjoint_nsrc : 1, su.B);

    const int order = (p.M <= 4) ? static_cast<int>(2 * p.M) : -1;

    for (int it = static_cast<int>(p.nt) - 1; it >= 0; --it) {
        inject_residuals(p, adj_view, adj_src_config, it, adjoint_nsrc, solver);

        // v(it) for the vp term, p(it-1) for the rho term (zero at it = 0).
        const float* fvx_now = p.u_forward.select(0, it).select(0, 1).data_ptr<float>();
        const float* fvz_now = p.u_forward.select(0, it).select(0, 2).data_ptr<float>();
        const float* fp_prev = (it > 0)
            ? p.u_forward.select(0, it - 1).select(0, 0).data_ptr<float>()
            : zero_state.data_ptr<float>();
        const float* fvx_prev = (it > 0)
            ? p.u_forward.select(0, it - 1).select(0, 1).data_ptr<float>()
            : zero_state.data_ptr<float>();
        const float* fvz_prev = (it > 0)
            ? p.u_forward.select(0, it - 1).select(0, 2).data_ptr<float>()
            : zero_state.data_ptr<float>();

        if (it > 0)
            a1_adjoint_A(order, launch_config, adj_view, dm.k, scratch_x, scratch_z, cpml_view,
                         grad_ctx, solver);

        LAUNCH_A1_CALC_GRAD(order, launch_config.grid, launch_config.block,
            fvx_now, fvz_now, fp_prev, adj_view,
            su.vp_t.data_ptr<float>(), su.rho_t.data_ptr<float>(),
            grad_vp.data_ptr<float>(), grad_rho.data_ptr<float>(), grad_ctx, solver);
        a1_grad_ring(solver, fvx_now, fvz_now, fvx_prev, fvz_prev, adj_view,
                     su.rho_t, grad_rho);

        if (it > 0)
            a1_adjoint_B(order, launch_config, adj_view, dm.dtr, scratch_x, scratch_z, cpml_view,
                         grad_ctx, solver);
    }

    out.grads = {grad_vp, grad_rho};
    return out;
}


// ---------------------------------------------------------------------------
// Boundary-saving backward.  Seeded from u_last_two (the post-source state of
// step nt-1); for it = nt-1 .. 1:
//   residual -> un-inject the source (sign -1) -> reverse the pressure update
//   (p(it-1) from v(it)) -> restore p's band -> A -> image -> B -> reverse the
//   velocity update (v(it-1) from p(it-1)) -> restore vx, vz's band.
// Step 0 images nothing: v(0) and p(-1) are zero (the source enters after the
// step), so both gradient terms vanish there.
// The imaging is folded into the two reverse updates, which take the stencils
// it needs (Df(v(it)), Db(p(it-1))) anyway: they add the interior's share to
// the K / D accumulators, a1_grad_rim_kernel the physical box's rim (the cells
// the band restore owns), and a1_grad_from_acc_kernel turns the sums into
// grad_vp / grad_rho after the loop.
// ---------------------------------------------------------------------------
BackwardOutputCore backward_bs_core(const BackwardInputCore& in)
{
    sweep::DeviceGuard device_guard(device_index_of(in.models[0]));
    const auto& p = in;
    BackwardOutputCore out;
    const Setup su(p, "backward_bs");
    const auto dm = derive_models(p, su.vp_t, su.rho_t, "acoustic1st2d::backward_bs");

    const SolverContext solver = su.solver(p);
    const SGradParam grad_ctx = su.grad_ctx(p);
    const int order = (p.M <= 4) ? static_cast<int>(2 * p.M) : -1;

    A1StateTensor adjoint;
    SWEEP_CHECK(!p.adjoint_wavefields.empty(),
                "acoustic1st2d/bs requires the propagator-bound adjoint_wavefields "
                "(cuda_layout.base_nvar + cuda_layout.pml_nvar)");
    adjoint.bind(p.adjoint_wavefields);
    auto adj_view = adjoint.view();

    A1StateTensor forward;
    wavefields_required(p.forward_wavefields, A1StateTensor::RECON_WF_COUNT, su.vp_t,
                        "acoustic1st2d/bs reconstruction (cuda_layout.bs_reconstruction_nvar)");
    forward.bind_physical(p.forward_wavefields);
    auto for_view = forward.view();

    SWEEP_CHECK(p.u_last_two.defined(),
                "Acoustic1st2D backward_bs requires p.u_last_two from the boundary-saving forward.");
    copy_tensor_cuda_async(forward.p_t,  p.u_last_two.select(0, 0).select(0, 0));
    copy_tensor_cuda_async(forward.vx_t, p.u_last_two.select(0, 1).select(0, 0));
    copy_tensor_cuda_async(forward.vz_t, p.u_last_two.select(0, 2).select(0, 0));

    const auto& gs = grad_slots(p);
    auto grad_vp  = pool_required(gs, GRAD_VP, su.vp_t, "grads_out");
    auto grad_rho = pool_required(gs, GRAD_RHO, su.rho_t, "grads_out");

    ElasticCPMLTensor cpml;
    cpml.bind(p.pml_vals, 2);
    auto cpml_view = cpml.view();

    EffectiveBoundarySaver boundary_saver;
    int save_width = solver.M + 1;
    SWEEP_CHECK(p.boundary_compress.empty(), "boundary compression (BoundarySaving(compress=...)) is not implemented on this driver");
    bool staged_boundary = p.boundary_on_cpu || p.boundary_on_disk;
    if (staged_boundary) {
        boundary_saver.allocate(
            /*use_bs=*/true, /*dim=*/2, /*nvar=*/3, solver, su.vp_t,
            save_width, /*last_two_nvar=*/1, /*override_storage=*/true,
            /*store_on_gpu_override=*/false, p.transfer_interval,
            p.boundary_cpu, p.boundary_gpu, /*last_two=*/p.u_last_two,
            p.use_pinned_memory, /*tangent_pad=*/0, p.boundary_staging, p.boundary_compress);
    } else {
        boundary_saver.allocate(
            /*use_bs=*/true, /*dim=*/2, /*nvar=*/3, solver, su.vp_t,
            save_width, /*last_two_nvar=*/1, /*override_storage=*/true,
            /*store_on_gpu_override=*/true, /*transfer_interval=*/1,
            /*boundary_cpu=*/{}, p.boundary_gpu, /*last_two=*/p.u_last_two,
            p.use_pinned_memory, /*tangent_pad=*/0, p.boundary_staging, p.boundary_compress);
        if (p.boundary_gpu.empty() && !p.u_boundary.empty())
            boundary_saver.load_from_vector(p.u_boundary, su.vp_t);
    }
    auto bs = boundary_saver.view();

    auto launch_config = fdtd::Wave2D::make(su.nx, su.nz, su.B);

    const auto& ws = workspace_slots(p, N_SLOTS_BS);
    auto scratch_x = pool_required(ws, SCRATCH_X, su.vp_t, "adjoint_workspace");
    auto scratch_z = pool_required(ws, SCRATCH_Z, su.vp_t, "adjoint_workspace");
    auto acc_k     = pool_required(ws, ACC_K, su.vp_t, "adjoint_workspace");
    auto acc_d     = pool_required(ws, ACC_D, su.vp_t, "adjoint_workspace");
    auto q_x       = pool_required(ws, Q_X, su.vp_t, "adjoint_workspace");
    auto q_z       = pool_required(ws, Q_Z, su.vp_t, "adjoint_workspace");
    // Kernel A's pre-multiply off the pressure NOPML kernel's cells.
    const A1Frame outside_nopml = a1_make_frame(CellBox{0, su.nx, 0, su.nz},
                                                a1_nopml_box_host(solver));
    const auto outside_nopml_lc = a1_frame_launch(outside_nopml, su.B);
    zero_tensor_device_async(acc_k);
    zero_tensor_device_async(acc_d);
    const A1Frame grad_box = a1_make_frame(a1_grad_box_host(solver), CellBox{0, 0, 0, 0});
    const A1Frame rim = a1_make_frame(a1_grad_box_host(solver), a1_nopml_box_host(solver));
    const A1Frame ring = a1_ring_frame(solver);
    const auto rim_lc  = a1_frame_launch(rim, su.B);
    const auto ring_lc = a1_frame_launch(ring, su.B);

    int adjoint_nsrc = p.adjoint_sources_loc.defined() ? p.adjoint_sources_loc.size(1) : 0;
    int forward_nsrc = p.forward_sources_loc.defined() ? p.forward_sources_loc.size(1) : 0;
    const IntSpan source_fields = p.source_field_indices;
    const int nsrc_fields = static_cast<int>(source_fields.size());
    auto adj_src_config = fdtd::Geom::make(adjoint_nsrc > 0 ? adjoint_nsrc : 1, su.B);
    auto fwd_src_config = fdtd::Geom::make(forward_nsrc > 0 ? forward_nsrc : 1, su.B);
    SWEEP_CHECK(nsrc_fields == 0 || p.forward_source.defined(),
                "Acoustic1st2D backward_bs: forward_source must be defined when source fields "
                "are un-injected.");

    AsyncCopyContext async_copy(staged_boundary);
    const std::vector<std::string> disk_files = p.boundary_disk_files.vec();   // the runtime keeps a pointer to it
    BoundaryRuntime boundary_runtime(
        boundary_saver, /*dim=*/2, /*use_bs=*/true, p.boundary_on_cpu, p.boundary_on_disk,
        p.boundary_disk_async_read, p.transfer_interval, p.boundary_ring_buffers, disk_files,
        async_copy.compute_stream, async_copy.copy_stream);
    boundary_runtime.prefetch_initial_backward_chunk(p.nt);

    for (int it = static_cast<int>(p.nt) - 1; it >= 1; --it) {
        inject_residuals(p, adj_view, adj_src_config, it, adjoint_nsrc, solver);

        // Un-inject this step's source (exact sign flip in the kernel).
        for (int isrc = 0; isrc < nsrc_fields; ++isrc) {
            float* field = a1_field_ptr(for_view, source_fields[isrc]);
            if (field == nullptr) continue;
            SWEEP_LAUNCH(add_source_signed, fwd_src_config.grid, fwd_src_config.block,
                field, p.forward_source.data_ptr<float>(), p.forward_sources_loc.data_ptr<int>(),
                it, forward_nsrc, -1.0f, solver);
        }

        // p(it-1) = p~(it) + K Df(v(it)) in the interior, band restored.
        // ... and acc_k -= lp Df(v(it)) there (lp is this step's: A leaves it),
        // and kernel A's P = K lp on the same cells.
        LAUNCH_A1_PRESSURE_NOPML(order, launch_config.grid, launch_config.block,
            for_view, dm.k.data_ptr<float>(), adj_view, acc_k.data_ptr<float>(),
            scratch_x.data_ptr<float>(), scratch_z.data_ptr<float>(), grad_ctx, solver);
        boundary_runtime.restore_backward_2d_field(
            it, for_view.p, launch_config.grid, launch_config.block,
            bs, save_width, -p.M, solver, /*field_idx=*/0, /*is_first=*/true, /*is_last=*/false);

        // for_view now holds v(it) and p(it-1): what this step images.
        // A: P on the rest of the grid, then lv += Db(P) with B's Q = D lv.
        SWEEP_LAUNCH(adjoint_premultiply_pressure_frame_kernel, outside_nopml_lc.grid,
            outside_nopml_lc.block, outside_nopml, adj_view, dm.k.data_ptr<float>(),
            scratch_x.data_ptr<float>(), scratch_z.data_ptr<float>(), cpml_view, solver);
        LAUNCH_A1_ADJOINT_P_TO_V_Q(order, launch_config.grid, launch_config.block,
            adj_view, scratch_x.data_ptr<float>(), scratch_z.data_ptr<float>(),
            dm.dtr.data_ptr<float>(), q_x.data_ptr<float>(), q_z.data_ptr<float>(), cpml_view,
            grad_ctx, solver);
        LAUNCH_A1_GRAD_RIM(order, rim_lc.grid, rim_lc.block,
            rim, for_view.vx, for_view.vz, for_view.p, adj_view,
            acc_k.data_ptr<float>(), acc_d.data_ptr<float>(), grad_ctx, solver);
        // B: lp += Df(Q) (Q from the fused A).
        LAUNCH_A1_ADJOINT_V_TO_P(order, launch_config.grid, launch_config.block,
            adj_view, q_x.data_ptr<float>(), q_z.data_ptr<float>(), grad_ctx, solver);
        // v(it) on the in_cpml cells, for the ring term once v(it-1) is back
        // (the scratch is free until the next step's A; B leaves lv alone).
        SWEEP_LAUNCH(ring_copy_kernel, ring_lc.grid, ring_lc.block,
            ring, for_view.vx, for_view.vz, scratch_x.data_ptr<float>(),
            scratch_z.data_ptr<float>(), solver);

        // v(it-1) = v(it) + D Db(p(it-1)) in the interior, band restored, and
        // acc_d -= lv . Db(p(it-1)) there (lv after A: B leaves it).
        LAUNCH_A1_VELOCITY_NOPML(order, launch_config.grid, launch_config.block,
            for_view, dm.dtr.data_ptr<float>(), adj_view, acc_d.data_ptr<float>(), grad_ctx,
            solver);
        float* vel_fields[2] = { for_view.vx, for_view.vz };
        for (int f = 0; f < 2; ++f) {
            boundary_runtime.restore_backward_2d_field(
                it, vel_fields[f], launch_config.grid, launch_config.block,
                bs, save_width, -p.M, solver, /*field_idx=*/1 + f,
                /*is_first=*/false, /*is_last=*/(f == 1));
        }
        a1_grad_ring(solver, scratch_x.data_ptr<float>(), scratch_z.data_ptr<float>(),
                     for_view.vx, for_view.vz, adj_view, su.rho_t, grad_rho);

        boundary_runtime.prefetch_next_backward_chunk_if_needed(it, p.nt);
    }

    {
        const auto lc = a1_frame_launch(grad_box, su.B);
        SWEEP_LAUNCH(a1_grad_from_acc_kernel, lc.grid, lc.block,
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
// state, replay the forward over the chunk into u_chunk (seg, 3, B, nz, nx),
// then run the full-mode reverse loop over it.  The state before the chunk's
// first step is the checkpoint itself: its p, vx, vz are snapshotted into
// SEED_P, SEED_VX, SEED_VZ.
// ---------------------------------------------------------------------------
BackwardOutputCore backward_ckpt_core(const BackwardInputCore& in)
{
    sweep::DeviceGuard device_guard(device_index_of(in.models[0]));
    const auto& p = in;
    BackwardOutputCore out;
    const Setup su(p, "backward_ckpt");
    SWEEP_CHECK(p.checkpoint_interval >= 1, "checkpoint_interval must be >= 1");
    SWEEP_CHECK(p.checkpoints.size() == 7,
                "Acoustic1st2D backward_ckpt expects 7 checkpoint tensors "
                "(3 physical + 4 CPML memory); got ", p.checkpoints.size());
    const auto dm = derive_models(p, su.vp_t, su.rho_t, "acoustic1st2d::backward_ckpt");

    const SolverContext solver = su.solver(p);
    const SGradParam grad_ctx = su.grad_ctx(p);
    const int order = (p.M <= 4) ? static_cast<int>(2 * p.M) : -1;

    A1StateTensor adjoint;
    SWEEP_CHECK(!p.adjoint_wavefields.empty(),
                "acoustic1st2d/ckpt requires the propagator-bound adjoint_wavefields "
                "(cuda_layout.base_nvar + cuda_layout.pml_nvar)");
    adjoint.bind(p.adjoint_wavefields);
    auto adj_view = adjoint.view();
    adjoint.zero_state();

    A1StateTensor fwd_state;
    {
        const char* what = "acoustic1st2d ckpt replay state";
        SWEEP_CHECK(!p.forward_wavefields.empty(),
                    "acoustic1st2d/ckpt requires the propagator-bound forward_wavefields "
                    "replay state (cuda_layout base_nvar + pml_nvar slots)");
        auto state = wavefield_set(p.forward_wavefields, 0, A1StateTensor::CKPT_STATE_COUNT, what);
        for (int i = 0; i < A1StateTensor::CKPT_STATE_COUNT; ++i)
            pool_slot_checked(state, i, su.vp_t, what);
        fwd_state.bind(state);
    }
    auto fwd_view = fwd_state.view();

    CheckpointRuntime checkpoint_runtime(
        p.checkpoints, /*expected_tensors=*/7, /*enabled=*/true, /*recursive=*/false,
        p.checkpoint_interval, p.checkpoint_steps, p.checkpoint_on_cpu,
        "backward_chunk", "acoustic1st2d");

    ElasticCPMLTensor cpml;
    cpml.bind(p.pml_vals, 2);
    auto cpml_view = cpml.view();

    const auto& gs = grad_slots(p);
    auto grad_vp  = pool_required(gs, GRAD_VP, su.vp_t, "grads_out");
    auto grad_rho = pool_required(gs, GRAD_RHO, su.rho_t, "grads_out");

    auto launch_config = fdtd::Wave2D::make(su.nx, su.nz, su.B);

    const auto& ws = workspace_slots(p, N_SLOTS);
    auto scratch_x = pool_required(ws, SCRATCH_X, su.vp_t, "adjoint_workspace");
    auto scratch_z = pool_required(ws, SCRATCH_Z, su.vp_t, "adjoint_workspace");
    auto zero_prev = pool_required(ws, ZERO_PREV, su.vp_t, "adjoint_workspace");
    auto seed_p    = pool_required(ws, SEED_P, su.vp_t, "adjoint_workspace");
    auto seed_vx   = pool_required(ws, SEED_VX, su.vp_t, "adjoint_workspace");
    auto seed_vz   = pool_required(ws, SEED_VZ, su.vp_t, "adjoint_workspace");

    int adjoint_nsrc = p.adjoint_sources_loc.defined() ? p.adjoint_sources_loc.size(1) : 0;
    int forward_nsrc = p.forward_sources_loc.defined() ? p.forward_sources_loc.size(1) : 0;
    const IntSpan source_fields = p.source_field_indices;
    const int nsrc_fields = static_cast<int>(source_fields.size());
    auto adj_src_config = fdtd::Geom::make(adjoint_nsrc > 0 ? adjoint_nsrc : 1, su.B);
    auto fwd_src_config = fdtd::Geom::make(forward_nsrc > 0 ? forward_nsrc : 1, su.B);

    const int chunk_size = p.checkpoint_interval;
    const int num_chunks = (static_cast<int>(p.nt) + chunk_size - 1) / chunk_size;

    auto u_chunk = pool_required(p.checkpoint_replay, 0, {chunk_size, 3, su.B, su.nz, su.nx},
                                 "checkpoint_replay");
    const size_t comp = (size_t)su.B * su.nz * su.nx;

    for (int chunk_id = num_chunks - 1; chunk_id >= 0; --chunk_id) {
        const int start = chunk_id * chunk_size;
        const int end = std::min(static_cast<int>(p.nt), start + chunk_size);
        const int local_len = end - start;

        if (chunk_id == 0)
            fwd_state.zero_state();
        else
            checkpoint_runtime.load(chunk_id, fwd_state.state_tensors());

        // The chunk-start state's pressure is p(start-1), which the rho term
        // needs at the chunk's first reverse step.
        cudaMemcpyAsync(seed_p.data_ptr<float>(), fwd_view.p, comp * sizeof(float),
                        cudaMemcpyDeviceToDevice);
        cudaMemcpyAsync(seed_vx.data_ptr<float>(), fwd_view.vx, comp * sizeof(float),
                        cudaMemcpyDeviceToDevice);
        cudaMemcpyAsync(seed_vz.data_ptr<float>(), fwd_view.vz, comp * sizeof(float),
                        cudaMemcpyDeviceToDevice);

        for (int local_i = 0; local_i < local_len; ++local_i) {
            const int it = start + local_i;
            LAUNCH_A1_VELOCITY(order, launch_config.grid, launch_config.block,
                               fwd_view, dm.dtr.data_ptr<float>(), grad_ctx, cpml_view, solver);
            LAUNCH_A1_PRESSURE(order, launch_config.grid, launch_config.block,
                               fwd_view, dm.k.data_ptr<float>(), grad_ctx, cpml_view, solver);
            for (int isrc = 0; isrc < nsrc_fields; ++isrc) {
                float* field = a1_field_ptr(fwd_view, source_fields[isrc]);
                if (field == nullptr) continue;
                SWEEP_LAUNCH(add_source, fwd_src_config.grid, fwd_src_config.block,
                    field, p.forward_source.data_ptr<float>(), p.forward_sources_loc.data_ptr<int>(),
                    it, forward_nsrc, solver);
            }
            float* slot = u_chunk.select(0, local_i).data_ptr<float>();
            cudaMemcpyAsync(slot + 0 * comp, fwd_view.p,  comp * sizeof(float), cudaMemcpyDeviceToDevice);
            cudaMemcpyAsync(slot + 1 * comp, fwd_view.vx, comp * sizeof(float), cudaMemcpyDeviceToDevice);
            cudaMemcpyAsync(slot + 2 * comp, fwd_view.vz, comp * sizeof(float), cudaMemcpyDeviceToDevice);
        }

        for (int local_i = local_len - 1; local_i >= 0; --local_i) {
            const int it = start + local_i;
            inject_residuals(p, adj_view, adj_src_config, it, adjoint_nsrc, solver);

            const float* fvx_now = u_chunk.select(0, local_i).select(0, 1).data_ptr<float>();
            const float* fvz_now = u_chunk.select(0, local_i).select(0, 2).data_ptr<float>();
            const float *fp_prev, *fvx_prev, *fvz_prev;
            if (it == 0) {
                fp_prev = fvx_prev = fvz_prev = zero_prev.data_ptr<float>();
            } else if (local_i > 0) {
                auto prev = u_chunk.select(0, local_i - 1);
                fp_prev  = prev.select(0, 0).data_ptr<float>();
                fvx_prev = prev.select(0, 1).data_ptr<float>();
                fvz_prev = prev.select(0, 2).data_ptr<float>();
            } else {
                fp_prev  = seed_p.data_ptr<float>();
                fvx_prev = seed_vx.data_ptr<float>();
                fvz_prev = seed_vz.data_ptr<float>();
            }

            if (it > 0)
                a1_adjoint_A(order, launch_config, adj_view, dm.k, scratch_x, scratch_z,
                             cpml_view, grad_ctx, solver);
            LAUNCH_A1_CALC_GRAD(order, launch_config.grid, launch_config.block,
                fvx_now, fvz_now, fp_prev, adj_view,
                su.vp_t.data_ptr<float>(), su.rho_t.data_ptr<float>(),
                grad_vp.data_ptr<float>(), grad_rho.data_ptr<float>(), grad_ctx, solver);
            a1_grad_ring(solver, fvx_now, fvz_now, fvx_prev, fvz_prev, adj_view,
                         su.rho_t, grad_rho);
            if (it > 0)
                a1_adjoint_B(order, launch_config, adj_view, dm.dtr, scratch_x, scratch_z,
                             cpml_view, grad_ctx, solver);
        }
    }

    out.grads = {grad_vp, grad_rho};
    return out;
}

BackwardOutputCore backward_recursive_ckpt_core(const BackwardInputCore& /*in*/)
{
    SWEEP_CHECK(false, "Acoustic1st2D CUDA backward_recursive_ckpt is not implemented; "
                       "use Ckpt(mode='chunk', ...).");
    return {};
}

}  // namespace acoustic1st2d
