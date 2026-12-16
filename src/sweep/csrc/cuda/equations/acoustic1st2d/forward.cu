// ---------------------------------------------------------------------------
// Acoustic1st -- 2-D first-order pressure-velocity CUDA forward (cpmls).
//
// A hand-written driver after acoustic_vti_1st_2d/forward.cu: velocity
// half-step, pressure half-step, source injection, checkpoint / boundary save,
// history, receivers -- per time step, in that order, as the eager
// propagator runs step_cpml (equations/acoustic1st.py).
// ---------------------------------------------------------------------------

#include <cuda_runtime.h>
#include "../../launch/launch.h"   // SWEEP_LAUNCH

#include "acoustic1st2d.h"
#include "kernels.cuh"
#include "models.h"

#include "../../common/common.cuh"
#include "../../common/context.h"
#include "../../common/cudautils.h"
#include "../../common/elastic.h"     // ElasticCPMLTensor (re-used)
#include "../../common/boundarysaver.cuh"
#include "../../common/boundary_runtime.cuh"
#include "../../common/checkpoint_runtime.cuh"
#include "../../launch/config.h"

namespace acoustic1st2d {

namespace {

// Binds the 7 float tensors (B=N*C, 1, nz, nx) the propagator hands over in
// Acoustic1st.wavefields_cpml order; never allocates (cuda_layout.base_nvar +
// pml_nvar = 7, always bound).
struct A1WavefieldTensor {
    Buf p_t, vx_t, vz_t, phix_t, phiz_t, psix_t, psiz_t;

    void bind(const std::vector<Buf>& tensors)
    {
        SWEEP_CHECK(tensors.size() == 7,
                    "Acoustic1st2D expects 7 wavefield tensors [p, vx, vz, phix, phiz, psix, psiz], got ",
                    tensors.size());
        p_t = tensors[0]; vx_t = tensors[1]; vz_t = tensors[2];
        phix_t = tensors[3]; phiz_t = tensors[4]; psix_t = tensors[5]; psiz_t = tensors[6];
    }

    A1WavefieldPointer view() const
    {
        A1WavefieldPointer w{};
        w.p = p_t.data_ptr<float>();       w.vx = vx_t.data_ptr<float>();
        w.vz = vz_t.data_ptr<float>();
        w.phix = phix_t.data_ptr<float>(); w.phiz = phiz_t.data_ptr<float>();
        w.psix = psix_t.data_ptr<float>(); w.psiz = psiz_t.data_ptr<float>();
        return w;
    }

    std::vector<Buf> state_tensors() const
    {
        return {p_t, vx_t, vz_t, phix_t, phiz_t, psix_t, psiz_t};
    }
};

}  // namespace


ForwardOutputCore forward_core(const ForwardInputCore& in)
{
    sweep::DeviceGuard device_guard(device_index_of(in.models[0]));
    const auto& p = in;
    ForwardOutputCore out;

    SWEEP_CHECK(!p.free_surface,
                "Acoustic1st2D CUDA forward: free_surface=True is not implemented.");
    // cpmls hands 8 profiles (az, bz, azh, bzh, ax, bx, axh, bxh); 'spml' hands
    // 2 and has no compiled path.
    SWEEP_CHECK(p.pml_vals.size() == 8,
                "Acoustic1st2D impl='c' supports pml_type='cpmls' only (8 CPML profiles), got ",
                p.pml_vals.size(), " profiles; use impl='eager' for pml_type='spml'.");
    SWEEP_CHECK(p.spacing.size() >= 2, "Acoustic1st2D: spacing must have length >= 2");
    // Cartesian order: _c.py::_cuda_spacing() hands [dx, dz].
    float dx = p.spacing[0];
    float dz = p.spacing[1];

    SWEEP_CHECK(p.models.size() == 2,
                "Acoustic1st2D expects 2 model tensors [vp, rho]; got ", p.models.size());
    auto vp_t  = p.models[0];
    auto rho_t = p.models[1];

    int N  = vp_t.size(0);
    int C  = vp_t.size(1);
    int nz = vp_t.size(2);
    int nx = vp_t.size(3);
    int B  = N * C;

    const auto dm = derive_models(p, vp_t, rho_t, "acoustic1st2d::forward");

    A1WavefieldTensor wavefield;
    SWEEP_CHECK(!p.wavefields.empty(),
                "acoustic1st2d/forward requires the propagator-bound wavefields "
                "(cuda_layout.base_nvar + cuda_layout.pml_nvar)");
    wavefield.bind(p.wavefields);
    auto wf = wavefield.view();

    ElasticCPMLTensor cpml;
    cpml.bind(p.pml_vals, 2);
    auto cpml_view = cpml.view();

    int nsrc        = p.sources_loc.size(1);
    int nrec        = p.receivers_loc.size(1);
    int nsrc_fields = p.source_field_indices.size();
    int nrec_fields = p.receiver_field_indices.size();
    const IntSpan source_fields = p.source_field_indices;
    const IntSpan receiver_fields = p.receiver_field_indices;

    auto record = bound_required(p.record_out, {nrec_fields, B, nrec, p.nt}, "record_out");

    Buf u_allt;
    if (p.save_all_wavefields)
        u_allt = bound_required(p.u_allt_out, {p.nt, 3, B, nz, nx}, "u_allt_out");  // p, vx, vz

    SolverContext solver{
        2, nx, 0, nz, B, p.dt, p.nt, p.M, p.abcn, p.free_surface,
        p.lap_coes.data_ptr<float>(), p.grad_coes.data_ptr<float>(),
        dx, 0.f, dz
    };

    // Boundary saving: the 3 physical fields [p, vx, vz]; the CPML memory
    // lives only in the band the reverse loop restores and is not needed.
    EffectiveBoundarySaver boundary_saver;
    int save_width = solver.M + 1;
    SWEEP_CHECK(p.boundary_compress.empty(), "boundary compression (BoundarySaving(compress=...)) is not implemented on this driver");
    bool staged_boundary = p.boundary_on_cpu || p.boundary_on_disk;
    if (staged_boundary) {
        boundary_saver.allocate(
            p.use_boundary_saving, /*dim=*/2, /*nvar=*/3, solver, vp_t,
            save_width, /*last_two_nvar=*/1, /*override_storage=*/true,
            /*store_on_gpu_override=*/false, p.transfer_interval,
            p.boundary_cpu, p.boundary_gpu, p.last_two, p.use_pinned_memory, /*tangent_pad=*/0, p.boundary_staging, p.boundary_compress);
    } else {
        boundary_saver.allocate(
            p.use_boundary_saving, /*dim=*/2, /*nvar=*/3, solver, vp_t,
            save_width, /*last_two_nvar=*/1, /*override_storage=*/true,
            /*store_on_gpu_override=*/true, /*transfer_interval=*/1,
            /*boundary_cpu=*/{}, p.boundary_gpu, p.last_two,
            p.use_pinned_memory, /*tangent_pad=*/0, p.boundary_staging, p.boundary_compress);
    }
    auto bs = boundary_saver.view();

    auto launch_config = fdtd::Wave2D::make(nx, nz, B);
    auto src_config    = fdtd::Geom::make(nsrc, B);
    auto rec_config    = fdtd::Geom::make(nrec, B);

    const int order = (p.M <= 4) ? static_cast<int>(2 * p.M) : -1;

    SGradParam grad_ctx{1, 0, nx, p.M, p.grad_coes.data_ptr<float>(), dx, 0.f, dz};

    AsyncCopyContext async_copy(staged_boundary && p.use_boundary_saving);
    const std::vector<std::string> disk_files = p.boundary_disk_files.vec();   // the runtime keeps a pointer to it
    BoundaryRuntime boundary_runtime(
        boundary_saver, /*dim=*/2, p.use_boundary_saving, p.boundary_on_cpu, p.boundary_on_disk,
        p.boundary_disk_async_read, p.transfer_interval, p.boundary_ring_buffers, disk_files,
        async_copy.compute_stream, async_copy.copy_stream);

    // 7 tensors per checkpoint: 3 physical + 4 CPML memory.
    CheckpointRuntime checkpoint_runtime(
        p.checkpoints, /*expected_tensors=*/7, p.use_checkpoint, p.use_recursive_checkpoint,
        p.checkpoint_interval, p.checkpoint_steps, p.checkpoint_on_cpu, "forward", "acoustic1st2d");

    for (unsigned int it = 0; it < p.nt; ++it) {
        LAUNCH_A1_VELOCITY(order, launch_config.grid, launch_config.block,
                           wf, dm.dtr.data_ptr<float>(), grad_ctx, cpml_view, solver);
        LAUNCH_A1_PRESSURE(order, launch_config.grid, launch_config.block,
                           wf, dm.k.data_ptr<float>(), grad_ctx, cpml_view, solver);

        for (int isrc = 0; isrc < nsrc_fields; ++isrc) {
            float* field = a1_field_ptr(wf, source_fields[isrc]);
            if (field == nullptr) continue;
            SWEEP_LAUNCH(add_source, src_config.grid, src_config.block,
                field, p.source.data_ptr<float>(), p.sources_loc.data_ptr<int>(),
                it, nsrc, solver);
        }

        checkpoint_runtime.save_forward(static_cast<int>(it), static_cast<int>(p.nt),
                                        wavefield.state_tensors());

        if (p.use_boundary_saving) {
            float* fields[3] = { wf.p, wf.vx, wf.vz };
            for (int f = 0; f < 3; ++f) {
                boundary_runtime.save_forward_2d_field(
                    it, p.nt, fields[f], launch_config.grid, launch_config.block,
                    bs, save_width, -p.M, solver, f, f == 2);
            }
        }

        // History AFTER source injection (the state step it+1 reads).
        if (u_allt.defined()) {
            const size_t comp = (size_t)B * nz * nx;
            float* u_this_t = u_allt.select(0, it).data_ptr<float>();
            cudaMemcpyAsync(u_this_t + 0 * comp, wf.p,  comp * sizeof(float), cudaMemcpyDeviceToDevice);
            cudaMemcpyAsync(u_this_t + 1 * comp, wf.vx, comp * sizeof(float), cudaMemcpyDeviceToDevice);
            cudaMemcpyAsync(u_this_t + 2 * comp, wf.vz, comp * sizeof(float), cudaMemcpyDeviceToDevice);
        }

        for (int irec = 0; irec < nrec_fields; ++irec) {
            float* field = a1_field_ptr(wf, receiver_fields[irec]);
            if (field == nullptr) continue;
            SWEEP_LAUNCH(record_kernel, rec_config.grid, rec_config.block,
                field, record.select(0, irec).data_ptr<float>(), p.receivers_loc.data_ptr<int>(),
                it, nrec, solver);
        }
    }

    if (p.use_boundary_saving) {
        copy_tensor_cuda_async(boundary_saver.last_two.select(0, 0).select(0, 0), wavefield.p_t);
        copy_tensor_cuda_async(boundary_saver.last_two.select(0, 1).select(0, 0), wavefield.vx_t);
        copy_tensor_cuda_async(boundary_saver.last_two.select(0, 2).select(0, 0), wavefield.vz_t);
    }

    boundary_runtime.synchronize();

    out.wavefield = u_allt;
    out.last_two = p.use_boundary_saving ? p.last_two : Buf{};
    out.record    = record;
    return out;
}

}  // namespace acoustic1st2d
