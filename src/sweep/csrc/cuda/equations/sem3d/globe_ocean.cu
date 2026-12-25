// sweep.sem CUDA (impl='c') backend -- the ocean load of the whole-Earth solver
// (sweep.sem.globe.GlobeSEM3D, ocean=...), SPECFEM3D_GLOBE's compute_coupling_ocean:
//   a <- a + (1/(M + water) - 1/M) (M a.n) n     at the surface nodes, after Coriolis
// and its discrete adjoint (derivation in sweep/sem/globe/cdriver.py).
#include "../../../core/device.h"
#include "../../../core/sem_input_core.h"
#include <cuda_runtime.h>
#include <cstdint>

#include "globe_ocean.h"

namespace sem3d {

namespace {

constexpr int TPB = 256;

inline int blocks(long n) { return static_cast<int>((n + TPB - 1) / TPB); }

__global__ void globe_accel_inplace(
    float* __restrict__ Ax, float* __restrict__ Ay, float* __restrict__ Az,
    const float* __restrict__ vx, const float* __restrict__ vy,
    const float* __restrict__ px, const float* __restrict__ py, const float* __restrict__ pz,
    const float* __restrict__ inv_M, const float* __restrict__ wav, int n, float two_omega,
    int ng)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ng) return;
    const float w = wav[n], im = inv_M[i];
    float ax = im * (px[i] * w - Ax[i]);
    float ay = im * (py[i] * w - Ay[i]);
    const float az = im * (pz[i] * w - Az[i]);
    if (vx) { ax += two_omega * vy[i]; ay -= two_omega * vx[i]; }
    Ax[i] = ax; Ay[i] = ay; Az[i] = az;
}

__global__ void globe_ocean_forward(
    float* __restrict__ Ax, float* __restrict__ Ay, float* __restrict__ Az,
    const long* __restrict__ nodes, const float* __restrict__ nx, const float* __restrict__ ny,
    const float* __restrict__ nz, const float* __restrict__ inv_M, const float* __restrict__ rmo,
    float* __restrict__ fnc_out, int np)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= np) return;
    const long g = nodes[p];
    const float im = inv_M[g];
    const float a = nx[p], b = ny[p], c = nz[p];
    const float fnc = (Ax[g] * a + Ay[g] * b + Az[g] * c) / im;   // the normal force
    const float add = (rmo[p] - im) * fnc;                          // seen by the water's mass too
    Ax[g] += add * a; Ay[g] += add * b; Az[g] += add * c;
    if (fnc_out) fnc_out[p] = fnc;
}

__global__ void globe_kick_drift(
    float* __restrict__ ux, float* __restrict__ uy, float* __restrict__ uz,
    float* __restrict__ vx, float* __restrict__ vy, float* __restrict__ vz,
    const float* __restrict__ Ax, const float* __restrict__ Ay, const float* __restrict__ Az,
    float dt, int ng)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ng) return;
    const float nx = vx[i] + dt * Ax[i], ny = vy[i] + dt * Ay[i], nz = vz[i] + dt * Az[i];
    vx[i] = nx; vy[i] = ny; vz[i] = nz;
    ux[i] += dt * nx; uy[i] += dt * ny; uz[i] += dt * nz;
}

__global__ void globe_ocean_adjoint(
    float* __restrict__ Qx, float* __restrict__ Qy, float* __restrict__ Qz,
    float* __restrict__ rsx, float* __restrict__ rsy, float* __restrict__ rsz,
    const long* __restrict__ nodes, const float* __restrict__ nx, const float* __restrict__ ny,
    const float* __restrict__ nz, const float* __restrict__ inv_M, const float* __restrict__ rmo,
    const float* __restrict__ fnc, float* __restrict__ grad_rmo, float* __restrict__ grad_inv_M,
    float gw, int np)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= np) return;
    const long g = nodes[p];
    const float im = inv_M[g], r = rmo[p];
    const float a = nx[p], b = ny[p], c = nz[p];
    const float sb = Qx[g] * a + Qy[g] * b + Qz[g] * c;
    if (gw != 0.f) {                           // the gradient sample (weight gw)
        const float f = fnc[p];
        grad_rmo[p] += gw * sb * f;
        grad_inv_M[g] -= gw * sb * f * r / im; // one ocean point per node: no race
    }
    const float k = (r - im) / im * sb;
    const float qx = Qx[g] + k * a, qy = Qy[g] + k * b, qz = Qz[g] + k * c;
    Qx[g] = qx; Qy[g] = qy; Qz[g] = qz;
    rsx[g] = im * qx; rsy[g] = im * qy; rsz[g] = im * qz;
}

} // namespace

void globe_accel_inplace_launch(float* const A[3], float* const v[3], const float* const pat[3],
                                const float* inv_M, const float* wav, int n, float two_omega,
                                int ng, cudaStream_t st)
{
    globe_accel_inplace<<<blocks(ng), TPB, 0, st>>>(
        A[0], A[1], A[2], v ? v[0] : nullptr, v ? v[1] : nullptr, pat[0], pat[1], pat[2], inv_M,
        wav, n, two_omega, ng);
}

void globe_ocean_forward_launch(const GlobeOceanLaunch& o, float* const A[3], const float* inv_M,
                                float* fnc_out, cudaStream_t st)
{
    if (o.np == 0) return;
    globe_ocean_forward<<<blocks(o.np), TPB, 0, st>>>(A[0], A[1], A[2], o.nodes, o.nx, o.ny,
                                                      o.nz, inv_M, o.rmo, fnc_out, o.np);
}

void globe_kick_drift_launch(float* const u[3], float* const v[3], float* const A[3], float dt,
                             int ng, cudaStream_t st)
{
    globe_kick_drift<<<blocks(ng), TPB, 0, st>>>(u[0], u[1], u[2], v[0], v[1], v[2], A[0], A[1],
                                                 A[2], dt, ng);
}

void globe_ocean_adjoint_launch(const GlobeOceanLaunch& o, float* const Q[3], float* const rs[3],
                                const float* inv_M, const float* fnc, float* grad_rmo,
                                float* grad_inv_M, float gw, cudaStream_t st)
{
    if (o.np == 0) return;
    globe_ocean_adjoint<<<blocks(o.np), TPB, 0, st>>>(
        Q[0], Q[1], Q[2], rs[0], rs[1], rs[2], o.nodes, o.nx, o.ny, o.nz, inv_M, o.rmo, fnc,
        grad_rmo, grad_inv_M, gw, o.np);
}

} // namespace sem3d
