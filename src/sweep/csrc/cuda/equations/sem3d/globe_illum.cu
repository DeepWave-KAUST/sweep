// sweep.sem CUDA (impl='c') backend -- the source illumination of the whole-Earth solver
// (sweep.sem.globe.GlobeSEM3D, simulate(illumination=...)):
//     S(x) = sum_n |a^n(x)|^2,   a^n = (v^{n+1/2} - v^{n-1/2}) / dt
// at every solid node, the acceleration the kick of step n takes (Coriolis and ocean
// terms included) -- Shin et al. (2001)'s pseudo-Hessian diagonal, SPECFEM3D_GLOBE's
// Hessian1 (APPROXIMATE_HESS_KL). Three kernels, one per update variant of globe.cu's
// forward (plain: globe_solid_update per component; rotation: globe_solid_update_rot;
// ocean load: globe_kick_drift after the acceleration was formed in K): each is its
// variant's arithmetic on u and v, expression for expression, so the state it leaves is
// the one the plain kernel leaves to the bit, plus the squares added in double (an fp32
// sum of squares of SI accelerations underflows far from the source). The accumulator is
// read and written once a step; nothing else is touched.
#include "../../../core/device.h"
#include <cuda_runtime.h>

#include "globe_illum.h"

namespace sem3d {

namespace {

constexpr int TPB = 256;

inline int blocks(long n) { return static_cast<int>((n + TPB - 1) / TPB); }

__device__ __forceinline__ void add_square(double* __restrict__ acc, int i, float ax, float ay,
                                           float az)
{
    const double x = ax, y = ay, z = az;
    acc[i] += x * x + y * y + z * z;
}

// globe.cu's globe_solid_update, the three components in one pass
__global__ void globe_illum_solid_update(
    float* __restrict__ ux, float* __restrict__ uy, float* __restrict__ uz,
    float* __restrict__ vx, float* __restrict__ vy, float* __restrict__ vz,
    const float* __restrict__ Kx, const float* __restrict__ Ky, const float* __restrict__ Kz,
    const float* __restrict__ px, const float* __restrict__ py, const float* __restrict__ pz,
    const float* __restrict__ inv_M, const float* __restrict__ wav, int n, float dt, int ng,
    double* __restrict__ acc)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ng) return;
    const float ax = inv_M[i] * (px[i] * wav[n] - Kx[i]);
    const float vvx = vx[i] + dt * ax;
    vx[i] = vvx;
    ux[i] += dt * vvx;
    const float ay = inv_M[i] * (py[i] * wav[n] - Ky[i]);
    const float vvy = vy[i] + dt * ay;
    vy[i] = vvy;
    uy[i] += dt * vvy;
    const float az = inv_M[i] * (pz[i] * wav[n] - Kz[i]);
    const float vvz = vz[i] + dt * az;
    vz[i] = vvz;
    uz[i] += dt * vvz;
    add_square(acc, i, ax, ay, az);
}

// globe_rot.cu's globe_solid_update_rot
__global__ void globe_illum_solid_update_rot(
    float* __restrict__ ux, float* __restrict__ uy, float* __restrict__ uz,
    float* __restrict__ vx, float* __restrict__ vy, float* __restrict__ vz,
    const float* __restrict__ Kx, const float* __restrict__ Ky, const float* __restrict__ Kz,
    const float* __restrict__ px, const float* __restrict__ py, const float* __restrict__ pz,
    const float* __restrict__ inv_M, const float* __restrict__ wav, int n, float dt,
    float two_omega, int ng, double* __restrict__ acc)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ng) return;
    const float w = wav[n], im = inv_M[i];
    const float v0x = vx[i], v0y = vy[i];
    const float ax = im * (px[i] * w - Kx[i]) + two_omega * v0y;
    const float ay = im * (py[i] * w - Ky[i]) - two_omega * v0x;
    const float az = im * (pz[i] * w - Kz[i]);
    const float nx = v0x + dt * ax, ny = v0y + dt * ay, nz = vz[i] + dt * az;
    vx[i] = nx; vy[i] = ny; vz[i] = nz;
    ux[i] += dt * nx; uy[i] += dt * ny; uz[i] += dt * nz;
    add_square(acc, i, ax, ay, az);
}

// globe_ocean.cu's globe_kick_drift
__global__ void globe_illum_kick_drift(
    float* __restrict__ ux, float* __restrict__ uy, float* __restrict__ uz,
    float* __restrict__ vx, float* __restrict__ vy, float* __restrict__ vz,
    const float* __restrict__ Ax, const float* __restrict__ Ay, const float* __restrict__ Az,
    float dt, int ng, double* __restrict__ acc)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ng) return;
    const float ax = Ax[i], ay = Ay[i], az = Az[i];
    const float nx = vx[i] + dt * ax, ny = vy[i] + dt * ay, nz = vz[i] + dt * az;
    vx[i] = nx; vy[i] = ny; vz[i] = nz;
    ux[i] += dt * nx; uy[i] += dt * ny; uz[i] += dt * nz;
    add_square(acc, i, ax, ay, az);
}

} // namespace

void globe_illum_solid_update_launch(float* const u[3], float* const v[3],
                                     const float* const K[3], const float* const pat[3],
                                     const float* inv_M, const float* wav, int n, float dt,
                                     int ng, double* acc, cudaStream_t st)
{
    globe_illum_solid_update<<<blocks(ng), TPB, 0, st>>>(
        u[0], u[1], u[2], v[0], v[1], v[2], K[0], K[1], K[2], pat[0], pat[1], pat[2], inv_M,
        wav, n, dt, ng, acc);
}

void globe_illum_solid_update_rot_launch(float* const u[3], float* const v[3],
                                         const float* const K[3], const float* const pat[3],
                                         const float* inv_M, const float* wav, int n, float dt,
                                         float two_omega, int ng, double* acc, cudaStream_t st)
{
    globe_illum_solid_update_rot<<<blocks(ng), TPB, 0, st>>>(
        u[0], u[1], u[2], v[0], v[1], v[2], K[0], K[1], K[2], pat[0], pat[1], pat[2], inv_M,
        wav, n, dt, two_omega, ng, acc);
}

void globe_illum_kick_drift_launch(float* const u[3], float* const v[3], float* const A[3],
                                   float dt, int ng, double* acc, cudaStream_t st)
{
    globe_illum_kick_drift<<<blocks(ng), TPB, 0, st>>>(
        u[0], u[1], u[2], v[0], v[1], v[2], A[0], A[1], A[2], dt, ng, acc);
}

} // namespace sem3d
