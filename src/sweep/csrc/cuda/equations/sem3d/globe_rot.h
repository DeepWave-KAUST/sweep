#pragma once
// Rotation of the whole-Earth solver (globe_rot.cu), SPECFEM3D_GLOBE's ROTATION: the
// Coriolis term of the solid and the outer core's memory arrays A, B.
#include <cuda_runtime.h>

namespace sem3d {

struct GlobeRotLaunch {
    int on, Ef, m, ngll;
    const int* f_ibool; const float* D; const float* f_wJ; const float* F[9];
    const float *glx, *gly;              // with gravity: -(-g/vp^2) r^ (x, y); else null
};

// (both over the fluid elements [e0, e1); e1 < 0: all)
// Kf += Q N(c, s) (A, B);  A += f (c d_y chi + s d_x chi),  B += f (s d_y chi - c d_x chi)
// (Q u = D^T[wJ invJ (u_x, u_y, 0)] + wJ (u_x gl_x + u_y gl_y); N = [[c, s], [-s, c]])
void globe_rot_fluid_launch(const GlobeRotLaunch& a, const float* chi, float* A, float* B,
                            float c, float s, float f, float* Kf, cudaStream_t st, int e0 = 0,
                            int e1 = -1);
// the adjoint of that step: Kf -= f G^T M^T (bA, bB) (M = [[s, c], [-c, s]], G chi the
// element-local (d_x chi, d_y chi)), then (bA, bB) -= N^T Q^T rf
void globe_rot_fluid_adjoint_launch(const GlobeRotLaunch& a, const float* rf, float* bA,
                                    float* bB, float c, float s, float f, float* Kf,
                                    cudaStream_t st, int e0 = 0, int e1 = -1);
// v += dt (invM (pat w[n] - K) + 2 Omega (v_y, -v_x, 0)), u += dt v (all three at once:
// the Coriolis term takes the velocity before the kick)
void globe_solid_update_rot_launch(float* const u[3], float* const v[3],
                                   const float* const K[3], const float* const pat[3],
                                   const float* inv_M, const float* wav, int n, float dt,
                                   float two_omega, int ng, cudaStream_t st);
// the adjoint of the Coriolis kick on P (= dt x the adjoint of v): P += f (-Q_y, Q_x, 0),
// Q the adjoint of the acceleration the Coriolis term entered (Q = P without an ocean)
void globe_adj_coriolis_launch(float* Px, float* Py, const float* Qx, const float* Qy, float f,
                               int ng, cudaStream_t st);

} // namespace sem3d
