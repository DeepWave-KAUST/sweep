#pragma once
// Cowling gravity of the whole-Earth solver (globe_grav.cu): the solid's gravity
// operator (forward and transposed) and the CMB/ICB coupling term.
#include <cuda_runtime.h>

namespace sem3d {

struct GlobeGravLaunch {
    int on, E, m, ngll, ng, np;
    const int* ibool; const float* D; const float* wJ; const float* I[9];
    const float *gx, *gy, *gz;                       // (n_global,) rho_t (-g) r^
    const float* H;                                  // (6, n_global) rho_t H
    const long* is; const float* wn[3];              // CMB/ICB points: solid node, w n
    const float *rho, *mgw;                          // (n_ifc,) density, factor of u.n / w
};

// K += G u (transpose = 0) or G^T v (transpose = 1)
void globe_grav_solid_launch(const GlobeGravLaunch& a, const float* ux, const float* uy,
                             const float* uz, int transpose, float* Kx, float* Ky, float* Kz,
                             cudaStream_t st);
// K[s(p)] -= rho mgw (wn . u) wn   (symmetric)
void globe_grav_couple_launch(const GlobeGravLaunch& a, const float* ux, const float* uy,
                              const float* uz, float* Kx, float* Ky, float* Kz, cudaStream_t st);

} // namespace sem3d
