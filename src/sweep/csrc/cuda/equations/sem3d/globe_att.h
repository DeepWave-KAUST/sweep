#pragma once
// Shear attenuation of the whole-Earth solver (globe_att.cu): the memory-variable
// stiffness and the adjoint of the memory variables.
#include <cuda_runtime.h>

#include "globe_grav.h"
#include "globe_ti.h"

namespace sem3d {

struct GlobeAttLaunch {
    int E, m, ngll, L;
    const int* ibool; const float* D; const float* wJ; const float* I[9];
    const float *lam, *mu, *l2m;                     // C_U (mu = mu_U)
    const float *c, *alpha, *beta, *gamma;           // (L, E, m), (L,) x3
};

// K += K_U u - D^T sum_l R_l (K zeroed by the caller), then the memory update; with
// grav (on) the gravity operator G u in the same pass. Over the elements [e0, e1)
// (e1 < 0: all of them and all of the list) -- or, with ti (its isotropic list given),
// over the isotropic list's entries [e0 - t0, e1 - t1) and the anisotropic list's
// [t0, t1) (the anisotropic elements of [e0, e1)), whose dc : eps joins C_U eps
void globe_att_stiffness_launch(const GlobeAttLaunch& a, const float* ux, const float* uy,
                                const float* uz, float* R, float* eprev,
                                float* Kx, float* Ky, float* Kz, cudaStream_t st,
                                const GlobeGravLaunch* grav = nullptr, int e0 = 0, int e1 = -1,
                                const GlobeTiLaunch* ti = nullptr, int t0 = 0, int t1 = 0);
// the adjoint of the memory variables of one step (K -= E^T sum_l c_l q_l), over the
// elements [e0, e1); grad_c += gw e . q (gw the gradient sample's weight; 0: grad_c is
// neither read nor written)
void globe_att_adjoint_launch(const GlobeAttLaunch& a, const float* rsx, const float* rsy,
                              const float* rsz, const float* ux, const float* uy,
                              const float* uz, float* rho, float* B, float* grad_c,
                              float* Kx, float* Ky, float* Kz, cudaStream_t st, int e0 = 0,
                              int e1 = -1, float gw = 1.f);

} // namespace sem3d
