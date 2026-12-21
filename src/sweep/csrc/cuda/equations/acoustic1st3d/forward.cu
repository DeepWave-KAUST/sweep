// ---------------------------------------------------------------------------
// Acoustic1st3D -- 3-D first-order pressure-velocity CUDA forward (cpmls).
//
// acoustic1st2d/forward.cu with a y axis: velocity half-step, pressure
// half-step, source injection, checkpoint / boundary save, history,
// receivers -- per time step, in that order, as the eager propagator runs
// step_cpml_3d (equations/acoustic1st.py).
// ---------------------------------------------------------------------------

#include <cuda_runtime.h>
#include "../../launch/launch.h"   // SWEEP_LAUNCH

#include "acoustic1st3d.h"
#include "kernels.cuh"
#include "models.h"

#include "../../common/common.cuh"
#include "../../common/context.h"
#include "../../common/cudautils.h"
#include "../../common/elastic.h"     // ElasticCPMLTensor (12 profiles in 3-D)
#include "../../common/boundarysaver.cuh"
#include "../../common/boundary_runtime.cuh"
#include "../../common/checkpoint_runtime.cuh"
#include "../../launch/config.h"

namespace acoustic1st3d {

namespace {

// Binds the 10 float tensors (B=N*C, 1, nz, ny, nx) the propagator hands over
// in Acoustic1st3D.FIELD_SPECS order; never allocates.
struct A13WavefieldTensor {
    Buf t[10];

    void bind(const std::vector<Buf>& tensors)
    {
        SWEEP_CHECK(tensors.size() == 10,
                    "Acoustic1st3D expects 10 wavefield tensors [p, vx, vy, vz, phix, phiy, phiz, "
                    "psix, psiy, psiz], got ", tensors.size());
        for (int i = 0; i < 10; ++i) t[i] = tensors[i];
    }

    A13WavefieldPointer view() const
    {
        A13WavefieldPointer w{};
        w.p = t[0].data_ptr<float>();    w.vx = t[1].data_ptr<float>();
        w.vy = t[2].data_ptr<float>();   w.vz = t[3].data_ptr<float>();
        w.phix = t[4].data_ptr<float>(); w.phiy = t[5].data_ptr<float>();
        w.phiz = t[6].data_ptr<float>(); w.psix = t[7].data_ptr<float>();
        w.psiy = t[8].data_ptr<float>(); w.psiz = t[9].data_ptr<float>();
        return w;
    }

    std::vector<Buf> state_tensors() const { return std::vector<Buf>(t, t + 10); }
};

}  // namespace


ForwardOutputCore forward_core(const ForwardInputCore& in)
{
    sweep::DeviceGuard device_guard(device_index_of(in.models[0]));
    const auto& p = in;
    ForwardOutputCore out;

    SWEEP_CHECK(!p.free_surface,
                "Acoustic1st3D CUDA forward: free_surface=True is not implemented.");
    SWEEP_CHECK(p.pml_vals.size() == 12,
                "Acoustic1st3D impl='c' supports pml_type='cpmls' only (12 CPML profiles), got ",
                p.pml_vals.size(), " profiles.");
    SWEEP_CHECK(p.spacing.size() >= 3, "Acoustic1st3D: spacing must have length >= 3");
    // Cartesian order: _c.py::_cuda_spacing() hands [dx, dy, dz].
    const float dx = p.spacing[0];
    const float dy = p.spacing[1];
    const float dz = p.spacing[2];

    SWEEP_CHECK(p.models.size() == 2,
                "Acoustic1st3D expects 2 model tensors [vp, rho]; got ", p.models.size());
    auto vp_t  = p.models[0];
    auto rho_t = p.models[1];

    const int N  = vp_t.size(0);
    const int C  = vp_t.size(1);
    const int nz = vp_t.size(2);
    const int ny = vp_t.size(3);
    const int nx = vp_t.size(4);
    const int B  = N * C;

    const auto dm = derive_models(p, vp_t, rho_t, "acoustic1st3d::forward");

    A13WavefieldTensor wavefield;
    SWEEP_CHECK(!p.wavefields.empty(),
                "acoustic1st3d/forward requires the propagator-bound wavefields "
                "(cuda_layout.base_nvar + cuda_layout.pml_nvar)");
    wavefield.bind(p.wavefields);
    auto wf = wavefield.view();

    ElasticCPMLTensor cpml;
    cpml.bind(p.pml_vals, 3);
    auto cpml_view = cpml.view();

    const int nsrc        = p.sources_loc.size(1);
    const int nrec        = p.receivers_loc.size(1);
    const int nsrc_fields = p.source_field_indices.size();
    const int nrec_fields = p.receiver_field_indices.size();
    const IntSpan source_fields = p.source_field_indices;
    const IntSpan receiver_fields = p.receiver_field_indices;

    auto record = bound_required(p.record_out, {nrec_fields, B, nrec, p.nt}, "record_out");

    Buf u_allt;
    if (p.save_all_wavefields)
        u_allt = bound_required(p.u_allt_out, {p.nt, 4, B, nz, ny, nx}, "u_allt_out");  // p, vx, vy, vz

    SolverContext solver{
        3, nx, ny, nz, B, p.dt, p.nt, p.M, p.abcn, p.free_surface,
        p.lap_coes.data_ptr<float>(), p.grad_coes.data_ptr<float>(),
        dx, dy, dz
    };

    // Boundary saving: the 4 physical fields [p, vx, vy, vz].
    EffectiveBoundarySaver boundary_saver;
    const int save_width = solver.M + 1;
    SWEEP_CHECK(p.boundary_compress.empty(), "boundary compression (BoundarySaving(compress=...)) is not implemented on this driver");
    const bool staged_boundary = p.boundary_on_cpu || p.boundary_on_disk;
    if (staged_boundary) {
        boundary_saver.allocate(
            p.use_boundary_saving, /*dim=*/3, /*nvar=*/4, solver, vp_t,
            save_width, /*last_two_nvar=*/1, /*override_storage=*/true,
            /*store_on_gpu_override=*/false, p.transfer_interval,
            p.boundary_cpu, p.boundary_gpu, p.last_two, p.use_pinned_memory, /*tangent_pad=*/0, p.boundary_staging, p.boundary_compress);
    } else {
        boundary_saver.allocate(
            p.use_boundary_saving, /*dim=*/3, /*nvar=*/4, solver, vp_t,
            save_width, /*last_two_nvar=*/1, /*override_storage=*/true,
            /*store_on_gpu_override=*/true, /*transfer_interval=*/1,
            /*boundary_cpu=*/{}, p.boundary_gpu, p.last_two,
            p.use_pinned_memory, /*tangent_pad=*/0, p.boundary_staging, p.boundary_compress);
    }
    auto bs = boundary_saver.view();

    auto launch_config = fdtd::Wave3D::make(nx, ny, nz, B);
    auto src_config    = fdtd::Geom::make(nsrc, B);
    auto rec_config    = fdtd::Geom::make(nrec, B);

    const int order = (p.M <= 4) ? static_cast<int>(2 * p.M) : -1;

    SGradParam grad_ctx{1, nx, nx * ny, p.M, p.grad_coes.data_ptr<float>(), dx, dy, dz};

    AsyncCopyContext async_copy(staged_boundary && p.use_boundary_saving);
    const std::vector<std::string> disk_files = p.boundary_disk_files.vec();   // the runtime keeps a pointer to it
    BoundaryRuntime boundary_runtime(
        boundary_saver, /*dim=*/3, p.use_boundary_saving, p.boundary_on_cpu, p.boundary_on_disk,
        p.boundary_disk_async_read, p.transfer_interval, p.boundary_ring_buffers, disk_files,
        async_copy.compute_stream, async_copy.copy_stream);

    // 10 tensors per checkpoint: 4 physical + 6 CPML memory.
    CheckpointRuntime checkpoint_runtime(
        p.checkpoints, /*expected_tensors=*/10, p.use_checkpoint, p.use_recursive_checkpoint,
        p.checkpoint_interval, p.checkpoint_steps, p.checkpoint_on_cpu, "forward", "acoustic1st3d");

    const size_t comp = (size_t)B * nz * ny * nx;

    for (unsigned int it = 0; it < p.nt; ++it) {
        LAUNCH_A13_VELOCITY(order, launch_config.grid, launch_config.block,
                            wf, dm.dtr.data_ptr<float>(), grad_ctx, cpml_view, solver);
        LAUNCH_A13_PRESSURE(order, launch_config.grid, launch_config.block,
                            wf, dm.k.data_ptr<float>(), grad_ctx, cpml_view, solver);

        for (int isrc = 0; isrc < nsrc_fields; ++isrc) {
            float* field = a13_field_ptr(wf, source_fields[isrc]);
            if (field == nullptr) continue;
            SWEEP_LAUNCH(add_source_3d, src_config.grid, src_config.block,
                field, p.source.data_ptr<float>(), p.sources_loc.data_ptr<int>(),
                it, nsrc, solver);
        }

        checkpoint_runtime.save_forward(static_cast<int>(it), static_cast<int>(p.nt),
                                        wavefield.state_tensors());

        if (p.use_boundary_saving) {
            float* fields[4] = { wf.p, wf.vx, wf.vy, wf.vz };
            for (int f = 0; f < 4; ++f) {
                boundary_runtime.save_forward_3d_field(
                    it, p.nt, fields[f], launch_config.grid, launch_config.block,
                    bs, save_width, -p.M, solver, f, f == 3);
            }
        }

        // History AFTER source injection (the state step it+1 reads).
        if (u_allt.defined()) {
            float* u_this_t = u_allt.select(0, it).data_ptr<float>();
            cudaMemcpyAsync(u_this_t + 0 * comp, wf.p,  comp * sizeof(float), cudaMemcpyDeviceToDevice);
            cudaMemcpyAsync(u_this_t + 1 * comp, wf.vx, comp * sizeof(float), cudaMemcpyDeviceToDevice);
            cudaMemcpyAsync(u_this_t + 2 * comp, wf.vy, comp * sizeof(float), cudaMemcpyDeviceToDevice);
            cudaMemcpyAsync(u_this_t + 3 * comp, wf.vz, comp * sizeof(float), cudaMemcpyDeviceToDevice);
        }

        for (int irec = 0; irec < nrec_fields; ++irec) {
            float* field = a13_field_ptr(wf, receiver_fields[irec]);
            if (field == nullptr) continue;
            SWEEP_LAUNCH(record_kernel_3d, rec_config.grid, rec_config.block,
                field, record.select(0, irec).data_ptr<float>(), p.receivers_loc.data_ptr<int>(),
                it, nrec, solver);
        }
    }

    if (p.use_boundary_saving) {
        for (int f = 0; f < 4; ++f)
            copy_tensor_cuda_async(boundary_saver.last_two.select(0, f).select(0, 0), wavefield.t[f]);
    }

    boundary_runtime.synchronize();

    out.wavefield = u_allt;
    out.last_two = p.use_boundary_saving ? p.last_two : Buf{};
    out.record    = record;
    return out;
}

}  // namespace acoustic1st3d
