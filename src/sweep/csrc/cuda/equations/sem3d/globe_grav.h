#pragma once
// Cowling gravity of the whole-Earth solver (globe_grav.cu): the solid's gravity
// operator (forward and transposed, fused into the elastic stiffness) and the CMB/ICB
// coupling term.
#include <cuda_runtime.h>

#include "globe_ti.h"

namespace sem3d {

struct GlobeGravLaunch {
    int on, E, m, ngll, ng, np;
    const int* ibool; const float* D; const float* wJ; const float* I[9];
    const float *gx, *gy, *gz;                       // (n_global,) rho_t (-g) r^
    const float* H;                                  // (6, n_global) rho_t H
    const long* is; const float* wn[3];              // CMB/ICB points: solid node, w n
    const float *rho, *mgw;                          // (n_ifc,) density, factor of u.n / w
};

// K += K_e u + G u (transpose = 0) or K_e v + G^T v (transpose = 1) in one pass over the
// elements: the deformed elastic stiffness (lam, mu, lam2mu per element node) and the
// gravity operator share the gather, the gradient and the scatter (a.on == 0: K_e alone,
// symmetric). Over the elements [e0, e1) (e1 < 0: all of them and all of the list) -- or,
// with ti (its isotropic list given), over the isotropic list's entries [e0 - t0, e1 - t1)
// and the anisotropic list's [t0, t1) (the anisotropic elements of [e0, e1)), whose
// dc : eps joins the pass
void globe_elastic_launch(const GlobeGravLaunch& a, const GlobeTiLaunch* ti, const float* lam,
                          const float* mu, const float* lam2mu, const float* ux, const float* uy,
                          const float* uz, int transpose, float* Kx, float* Ky, float* Kz,
                          cudaStream_t st, int e0 = 0, int e1 = -1, int t0 = 0, int t1 = 0);
// K[s(p)] -= rho mgw (wn . u) wn   (symmetric)
void globe_grav_couple_launch(const GlobeGravLaunch& a, const float* ux, const float* uy,
                              const float* uz, float* Kx, float* Ky, float* Kz, cudaStream_t st);

} // namespace sem3d
