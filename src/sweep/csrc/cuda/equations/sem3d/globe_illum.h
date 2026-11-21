#pragma once
// The source illumination of the whole-Earth solver (globe_illum.cu),
// sweep.sem.globe.illumination: S(x) = sum_n |a^n(x)|^2 at every solid node, a^n the
// acceleration the leapfrog's kick takes (Shin et al. 2001's pseudo-Hessian diagonal,
// SPECFEM's Hessian1). Each launcher is the forward's update kernel of its variant with the
// accumulation folded in: the same expressions on u and v (the state is bit-identical with
// or without it), plus acc[i] += ax^2 + ay^2 + az^2 in double. Off, none of this runs
// (globe.cu's update_phase dispatches on the accumulator's presence).
#include <cuda_runtime.h>

namespace sem3d {

// globe_solid_update over the three components: v += dt invM (pat w[n] - K), u += dt v
void globe_illum_solid_update_launch(float* const u[3], float* const v[3],
                                     const float* const K[3], const float* const pat[3],
                                     const float* inv_M, const float* wav, int n, float dt,
                                     int ng, double* acc, cudaStream_t st);
// globe_solid_update_rot: the Coriolis term with the velocity before the kick
void globe_illum_solid_update_rot_launch(float* const u[3], float* const v[3],
                                         const float* const K[3], const float* const pat[3],
                                         const float* inv_M, const float* wav, int n, float dt,
                                         float two_omega, int ng, double* acc, cudaStream_t st);
// globe_kick_drift: v += dt A, u += dt v, A the acceleration (ocean load formed it)
void globe_illum_kick_drift_launch(float* const u[3], float* const v[3], float* const A[3],
                                   float dt, int ng, double* acc, cudaStream_t st);

} // namespace sem3d
