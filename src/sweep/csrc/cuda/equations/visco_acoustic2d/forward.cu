#include <cuda_runtime.h>
#include "../../launch/launch.h"   // SWEEP_LAUNCH

#include "visco_acoustic2d.h"
#include "kernels.cuh"
#include "../acoustic2d/kernels.cuh"   // reused CPML stencil (ODR-safe: same header)
#include "../../common/common.cuh"
#include "../../common/context.h"
#include "../../common/acoustic.h"
#include "../../common/checkpoint_runtime.cuh"
#include "../../common/cudautils.h"
#include "../../common/derived_models.h"
#include "../../launch/config.h"
#include "../../operators/laplace.cuh"
#include "../../operators/gradient.cuh"

namespace visco_acoustic2d {

// Nearly constant-Q visco-acoustic forward (Zhu & Harris 2014, decoupled):
// the CPML acoustic step run with the dispersion-folded ``vp_step``
// (models[0]) plus the per-step spectral corrections (dispersion remainder
// from B1/B2 = models[1..2], amplitude damping from A = models[3]), each
// active iff its eq_aux filter grid is present.
//
// v1 scope (all guarded, never silent): no DD / stepped segments, no
// topography, no boundary saving (the dissipative term breaks the
// reverse-time reconstruction; use ckpt / full).  Per-edge free surface is
// inherited from the acoustic2d region logic + the post-damping halo zeroing.
//
// Allocation contract: the propagator's pools (wavefields, record_out,
// u_allt_out, derived_models, forward_workspace) are REQUIRED, and with them
// this forward allocates NOTHING on the device -- the spectral terms run on
// forward_workspace slots through the cached cuFFT plan (kernels.cuh
// ViscoScratch / ViscoFFT) and the tables come from derived_models.  The only
// remaining per-call host objects are tensor views and the wrapped CPU scalars
// of the in-place Scalar ops (div_(dt), the ifft normalisation), exactly as the
// ATen expressions had.
ForwardOutputCore forward_core(const ForwardInputCore& in) {
    sweep::DeviceGuard device_guard(device_index_of(in.models[0]));

    const auto& p = in;
    ForwardOutputCore out;

    SWEEP_CHECK(p.models.size() == 4 || p.models.size() == 5,
                "visco_acoustic2d expects the prepared models "
                "(vp_step, B1, B2, A[, G]); got ", p.models.size());
    SWEEP_CHECK(sweep::on_compute_device(p.models[0]),
                "visco_acoustic2d: the models must live on the ", sweep::kComputeDeviceName,
                " device of this core");
    SWEEP_CHECK(p.cut_face_mask == 0 && p.step_phase == 0,
                "visco_acoustic2d does not support domain decomposition (the "
                "amplitude damping is a global FFT)");
    SWEEP_CHECK(p.it_begin == 0 && (p.it_end < 0 || p.it_end == (int)p.nt),
                "visco_acoustic2d does not support stepped forward segments");
    SWEEP_CHECK(!p.has_topo,
                "visco_acoustic2d does not support topography on impl='c' yet; "
                "use impl='eager'");
    SWEEP_CHECK(!p.use_boundary_saving,
                "visco_acoustic2d does not support boundary saving (dissipative "
                "step is not reverse-time reconstructible); use "
                "memory=Ckpt() or memory=Full()");

    auto vp = p.models[0];

    float dx = p.spacing[0];
    float dz = p.spacing[1];

    int N = vp.size(0);
    int C = vp.size(1);
    int nz = vp.size(2);
    int nx = vp.size(3);

    int nsrc = p.sources_loc.size(1);
    int nrec = p.receivers_loc.size(1);
    int B = N * C;

    const int order =
        (p.M <= 4) ? static_cast<int>(2 * p.M) : -1;

    SolverContext ctx{2, nx, 0, nz, B, p.dt, p.nt, p.M, p.abcn, p.free_surface,
                      p.lap_coes.data_ptr<float>(), p.grad_coes.data_ptr<float>(),
                      dx, 0.f, dz};
    ctx.topo_rows    = nullptr;
    ctx.has_topo     = false;
    ctx.set_per_edge(p.fs_faces, p.pad_lo, p.pad_hi);
    ctx.set_cut_mask(0);

    // The propagator binds the forward wavefield state on EVERY call -- the
    // persistent save_all pool or the per-call transient set (_c.py
    // Wrapper.forward, ``params.wavefields = cp.forward_wavefields``, sized by
    // ViscoAcoustic.cuda_layout base_nvar 3 + pml_nvar 6, the CPML aux as
    // per-axis slabs via pml_slot_axes).
    AcousticWavefieldTensor wavefield;
    SWEEP_CHECK(!p.wavefields.empty(),
                "visco_acoustic2d/forward requires the propagator-bound wavefields "
                "(cuda_layout.base_nvar + pml_nvar = 9 tensors)");
    wavefield.bind(p.wavefields, 2, true);
    acoustic_init_aux_slabs(ctx, wavefield);

    AcousticCPMLTensor cpml_tensor;
    cpml_tensor.bind(p.pml_vals, 2);
    auto cpml = cpml_tensor.view();

    // record_out is bound on every call: ViscoAcoustic.cuda_layout declares
    // record_shape, so cp.record_shape is never None and _c.py allocates it.
    auto record = bound_required(p.record_out, {N, p.receivers_loc.size(1), p.nt},
                                 "record_out (visco_acoustic2d/forward, cuda_layout.record_shape)");

    // Full-mode store: RAW pressure u(t) (NOT the acoustic vp^2*Lap(u)
    // carrier) — the attenuation adjoint needs du/dt and its |k| filter; the
    // vp_step-gradient carrier is recomputed in backward (kernels.cuh) --
    // except on the ring next to the CPML bands, where it is the update this
    // forward applied, stored in the K slices after the nt raw ones
    // (visco_ring_tail_slices).  Bound whenever save_all_wavefields is on:
    // cuda_layout declares save_all_shape, so cp.u_allt_shape is never None.
    Buf u_allt;
    float* ring_tail = nullptr;
    if (p.save_all_wavefields) {
        const int64_t K = visco_ring_tail_slices(p.nt, p.M, nz, nx);
        u_allt = bound_required(p.u_allt_out, {static_cast<int64_t>(p.nt) + K, B, nz, nx},
                                "u_allt_out (visco_acoustic2d/forward, cuda_layout.save_all_shape)");
        ring_tail = u_allt.select(0, p.nt).data_ptr<float>();
    }

    CheckpointRuntime checkpoint_runtime(
        p.checkpoints,
        6,
        p.use_checkpoint,
        p.use_recursive_checkpoint,
        p.checkpoint_interval,
        p.checkpoint_steps,
        p.checkpoint_on_cpu,
        "forward",
        "visco_acoustic2d",
        0
    );

    // Spectral terms (damping / NCQ dispersion): selected by the eq_aux
    // composition (kernels.cuh).  Tables from p.derived_models in the forward
    // slot order [dt2A if damping, Gd1, Gd2 if dispersion]
    // (derived::visco_tables); per-step scratch from p.forward_workspace in
    // the order [UTHIS, C0, C1, (C2 if dispersion), FFT_WS] (visco_slots) --
    // both count-checked against the flags at entry.
    ViscoSpectral spectral = visco_acoustic2d_make_spectral_from(
        p.eq_aux, p.models, p.derived_models, derived::ViscoMode::Forward, p.dt, nz, nx,
        "visco_acoustic2d::forward");
    ViscoScratch scratch = visco_acoustic2d_bind_scratch(
        p.forward_workspace, wavefield.u_now_t, spectral.active, spectral.disp,
        derived::ViscoMode::Forward, "visco_acoustic2d::forward forward_workspace");

    auto launch_config = fdtd::Wave2D::make(nx, nz, B);
    auto source_config = fdtd::Geom::make(nsrc, B);
    auto record_config = fdtd::Geom::make(nrec, B);

    LaplaceParam lap_ctx{nx, 1, p.M, p.lap_coes.data_ptr<float>(), dx, 0.f, dz};
    GradParam grad_ctx{1, 0, nx, p.M, p.grad_coes.data_ptr<float>(), dx, 0.f, dz};
    GradParam grad_ctx_x{1, 0, 0, p.M, p.grad_coes.data_ptr<float>(), dx, 0.f, 0.f};
    GradParam grad_ctx_z{1, 0, 0, p.M, p.grad_coes.data_ptr<float>(), dz, 0.f, 0.f};

    for (int it = 0; it < (int)p.nt; ++it) {

        auto view = wavefield.view();

        // Raw store BEFORE the step: u_now == u(t=it).
        if (u_allt.defined())
            copy_tensor_device_to_device_async(u_allt.select(0, it), wavefield.u_now_t);

        ACOUSTIC2D(
            order,
            launch_config.grid,
            launch_config.block,
            view,
            u_allt.defined(),
            u_allt.defined() ? scratch.UTHIS.data_ptr<float>() : nullptr,
            vp.data_ptr<float>(),
            lap_ctx,
            grad_ctx,
            grad_ctx_x,
            grad_ctx_z,
            cpml,
            ctx
        );
        if (u_allt.defined())
            visco_acoustic2d_ring_store(scratch.UTHIS.data_ptr<float>(), ring_tail, it, ctx);

        // Dispersion + damping corrections on the bound slots; the FFTs write
        // into the halo bands, so the helper restores the stencil-kernel
        // invariant (halo == 0 == the free-surface image condition) afterwards.
        visco_acoustic2d_apply_spectral_into(wavefield, spectral, scratch, p.dt, p.M);

        SWEEP_LAUNCH(add_source, source_config.grid, source_config.block,
            view.u_next,
            p.source.data_ptr<float>(),
            p.sources_loc.data_ptr<int>(),
            it,
            nsrc,
            ctx
        );

        SWEEP_LAUNCH(record_kernel, record_config.grid, record_config.block,
            view.u_next,
            record.data_ptr<float>(),
            p.receivers_loc.data_ptr<int>(),
            it,
            nrec,
            ctx
        );

        wavefield.swap_pml();   // rotate u AND psi<->psin: race-free psi double-buffer

        checkpoint_runtime.save_forward(it, static_cast<int>(p.nt), wavefield.checkpoint_tensors());

    }

    out.wavefield = u_allt;
    out.last_two = Buf{};
    out.record = record;

    return out;
}



} // namespace visco_acoustic2d
