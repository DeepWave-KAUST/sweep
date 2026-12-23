#pragma once
// The two derived models of Acoustic1st3D (cuda_layout.derived_model_nvar = 2):
// D = dt/rho and K = vp^2*rho*dt, written into the propagator's
// ``derived_models`` slots by derive_kernel (kernels.cu) once per call.
#include <algorithm>
#include "kernels.cuh"
#include "../../common/cudautils.h"
#include "../../common/derived_models.h"   // derived::slots (count + per-slot checks)
#include "../../launch/launch.h"
#include "../../../core/device.h"

namespace acoustic1st3d {

enum A1DerivedSlot : int { DTR = 0, KAPPA, N_DERIVED };

struct A1Derived { Buf dtr, k; };

template <class P>
inline A1Derived derive_models(const P& p, const Buf& vp, const Buf& rho, const char* what)
{
    SWEEP_CHECK(rho.numel() == vp.numel(), what, ": rho has ", rho.numel(),
                " elements, vp ", vp.numel());
    auto s = derived::slots(p.derived_models, N_DERIVED, vp, what);
    const long long n = vp.numel();
    if (n > 0) {
        constexpr int threads = 256;
        const unsigned blocks = static_cast<unsigned>(
            std::min<long long>((n + threads - 1) / threads, 65535));
        SWEEP_LAUNCH_ON(derive_kernel, blocks, threads, 0, sweep::current_stream(),
            vp.data_ptr<float>(), rho.data_ptr<float>(),
            s[DTR].template data_ptr<float>(), s[KAPPA].template data_ptr<float>(), p.dt, n);
        SWEEP_KERNEL_LAUNCH_CHECK();
    }
    return {s[DTR], s[KAPPA]};
}

}  // namespace acoustic1st3d
