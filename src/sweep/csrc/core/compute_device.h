#pragma once
// core/compute_device.h -- which memory tier THIS core computes on.
//
// The same source builds two cores: libsweep_core.so for CUDA (nvcc) and the
// host core (g++ -DSWEEP_HOST_CORE, csrc/host/).  A ``Buf`` says where its
// bytes live (``is_cuda()``: CUDA memory or not -- that meaning never changes,
// the memcpy direction logic depends on it), but a binding check that used to
// ask "is this buffer on the GPU?" really asks "is this buffer where my kernels
// can reach it?".  That is this predicate.  Spelling the check as
// ``on_compute_device(b)`` instead of ``b.is_cuda()`` is what lets the pool /
// wavefield / staging checks keep guarding against a buffer on the wrong tier
// on BOTH cores without a second copy of the check.
//
// Host-staging options (boundary_on_cpu / boundary_on_disk / checkpoint_on_cpu
// / pinned memory) move bytes between the compute tier and the host; on the
// host core the two are the same tier, so the entry prologue refuses them
// (``refuse_host_staging``) rather than running a memcpy ring onto itself.
#include <cstdint>
#include "buf.h"
#include "check.h"

namespace sweep {

#if defined(SWEEP_HOST_CORE)
inline constexpr bool kCoreIsCuda = false;
inline constexpr const char* kComputeDeviceName = "host";
#else
inline constexpr bool kCoreIsCuda = true;
inline constexpr const char* kComputeDeviceName = "CUDA";
#endif

// Where the kernels of this core can read and write.  An undefined Buf is
// "not on the compute device" on both cores (its is_cuda_ is false).
inline bool on_compute_device(const Buf& b) { return b.defined() && b.is_cuda() == kCoreIsCuda; }

// The entry prologue's guard against host/disk staging on the host core.  A
// template so the one function serves ForwardInputCore and BackwardInputCore
// (both carry the same four flags under the same names).
template <class Input>
inline void refuse_host_staging(const Input& p, const char* entry)
{
#if !defined(SWEEP_HOST_CORE)
    (void)p;
    (void)entry;
#else
    SWEEP_CHECK(!p.boundary_on_cpu && !p.boundary_on_disk,
                entry, ": host/disk boundary staging is a CUDA-core option; on the host core "
                "the compute device is the host -- use boundary storage 'gpu' (on the compute device)");
    SWEEP_CHECK(!p.checkpoint_on_cpu,
                entry, ": checkpoint_on_cpu is a CUDA-core option; on the host core the "
                "checkpoints already live on the compute device");
    SWEEP_CHECK(!p.use_pinned_memory,
                entry, ": pinned host memory is a CUDA-core staging option; nothing to pin on the host core");
#endif
}

// The FD kernels reach shot ``b`` of a (B, 1, *spatial) field with 32-bit
// offsets (``int shift = b * spatial_size``, ``vp + spatial_size * b``), so a
// call whose shots x padded cells exceeds INT32_MAX would wrap and read or
// write another shot's cells, or memory outside the tensor, without an error.
// Every model slot is checked (they share the wavefields' batch layout); the
// message says how many shots per call fit.  A template for the same reason as
// refuse_host_staging: ForwardInputCore and BackwardInputCore both carry
// ``models``.
template <class Input>
inline void refuse_int32_overflow(const Input& p, const char* entry)
{
    constexpr int64_t kMaxExtent = INT32_MAX;
    for (int64_t i = 0; i < p.models.size(); ++i) {
        const Buf& m = p.models[i];
        if (!m.defined() || m.numel() <= kMaxExtent) continue;
        const int64_t shots = m.dim() > 0 && m.size(0) > 0 ? m.size(0) : 1;
        const int64_t cells = m.numel() / shots;
        SWEEP_CHECK(cells <= kMaxExtent,
                    entry, ": one shot spans ", cells, " grid cells (absorbing layers included), "
                    "more than the 2^31-1 the compiled kernels' 32-bit offsets can address; split "
                    "the model over devices with sweep.parallel.ModelParallel");
        SWEEP_CHECK(false,
                    entry, ": ", shots, " shots x ", cells, " grid cells (absorbing layers included) = ",
                    m.numel(), " exceeds the 2^31-1 the compiled kernels' 32-bit offsets can address; "
                    "this grid fits at most ", kMaxExtent / cells, " shots per call -- run the shots "
                    "in smaller batches");
    }
}

}  // namespace sweep
