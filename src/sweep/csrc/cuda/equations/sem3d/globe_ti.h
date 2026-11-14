#pragma once
// Anisotropic elements of the whole-Earth solver (globe_ti.cu): the stiffness and the
// gradient of dc = c - c_iso on a list of elements, added to the isotropic kernels'.
#include <cuda_runtime.h>

namespace sem3d {

struct GlobeTiLaunch {
    int Et, m, ngll;                                 // Et == 0: none
    const int* elist;                                // (Et,) solid element indices
    const int* ibool; const float* D; const float* wJ; const float* I[9];
    const float* dc;                                 // (21, Et, m) c11 c12 .. c66
};

// K += D^T (dc : eps(u)) over the listed elements [t0, t1) of the list (t1 < 0: all)
void globe_ti_stiffness_launch(const GlobeTiLaunch& a, const float* ux, const float* uy,
                               const float* uz, float* Kx, float* Ky, float* Kz, cudaStream_t st,
                               int t0 = 0, int t1 = -1);
// gdc (21, Et, m) += sign wJ e(u) (x) e(y), symmetrised, over the entries [t0, t1)
void globe_ti_imaging_launch(const GlobeTiLaunch& a, const float* ux, const float* uy,
                             const float* uz, const float* yx, const float* yy, const float* yz,
                             float* gdc, cudaStream_t st, float sign = 1.f, int t0 = 0,
                             int t1 = -1);

} // namespace sem3d
