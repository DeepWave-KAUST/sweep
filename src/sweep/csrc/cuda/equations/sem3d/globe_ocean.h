#pragma once
// The ocean load of the whole-Earth solver (globe_ocean.cu), SPECFEM3D_GLOBE's OCEANS:
// the surface nodes take the normal part of their acceleration with the water's mass.
#include <cuda_runtime.h>

namespace sem3d {

struct GlobeOceanLaunch {
    int np;                                          // ocean points (0: no ocean load)
    const long* nodes;                               // (np,) solid node
    const float *nx, *ny, *nz;                       // (np,) unit normal
    const float* rmo;                                // (np,) 1 / (M + water)
};

// A = invM (pat w[n] - A) + 2 Omega (v_y, -v_x, 0) in place (A holds the force; v null:
// no Coriolis term)
void globe_accel_inplace_launch(float* const A[3], float* const v[3], const float* const pat[3],
                                const float* inv_M, const float* wav, int n, float two_omega,
                                int ng, cudaStream_t st);
// compute_coupling_ocean on A: fnc = sum_c A_c n_c / invM, A += (rmo - invM) fnc n;
// fnc_out (np,) keeps fnc (null: not kept)
void globe_ocean_forward_launch(const GlobeOceanLaunch& o, float* const A[3], const float* inv_M,
                                float* fnc_out, cudaStream_t st);
// v += dt A, u += dt v
void globe_kick_drift_launch(float* const u[3], float* const v[3], float* const A[3], float dt,
                             int ng, cudaStream_t st);
// the adjoint of compute_coupling_ocean: Q (the adjoint of A after it) becomes the adjoint
// of A before it, Q += (rmo - invM) / invM (Q . n) n; rs = invM Q at the ocean nodes;
// grad_rmo += gw (Q . n) fnc, grad_invM -= gw (Q . n) fnc rmo / invM (Q . n before the
// update; gw the gradient sample's weight, 0 on a step without one)
void globe_ocean_adjoint_launch(const GlobeOceanLaunch& o, float* const Q[3], float* const rs[3],
                                const float* inv_M, const float* fnc, float* grad_rmo,
                                float* grad_inv_M, float gw, cudaStream_t st);

} // namespace sem3d
