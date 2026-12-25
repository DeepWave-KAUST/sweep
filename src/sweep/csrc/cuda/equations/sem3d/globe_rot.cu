// sweep.sem CUDA (impl='c') backend -- rotation of the whole-Earth solver
// (sweep.sem.globe.GlobeSEM3D, rotation=...), SPECFEM3D_GLOBE's ROTATION:
//   solid:  a += 2 Omega (v_y, -v_x, 0), v the half-step velocity before the kick
//           (multiply_accel_elastic)
//   fluid:  grad chi gains (u_x, u_y) = N(theta_n) (A, B) in the stiffness (and in the
//           gravity term), then A, B take an Euler step from this step's grad chi
//           (compute_forces_outer_core), theta_n = 2 Omega n dt.
// Their discrete adjoints: the Coriolis kick on P (= dt x the adjoint of v) and the
// memory arrays' adjoints bA, bB (derivation in sweep/sem/globe/cdriver.py).
#include "../../../core/device.h"
#include "../../../core/sem_input_core.h"
#include <cuda_runtime.h>
#include <cstdint>

#include "globe_rot.h"

namespace sem3d {

namespace {

constexpr int TPB = 256;

inline int blocks(long n) { return static_cast<int>((n + TPB - 1) / TPB); }

struct RMetric { const float* I[9]; };

// element-local d/dxi, d/deta, d/dgamma of the shared field s at node (kx, ky, kz)
__device__ __forceinline__ void ref_grad(const float* __restrict__ D, const float* s, int kx,
                                         int ky, int kz, int ngll, float& a, float& b, float& d)
{
    const int zy = (kz * ngll + ky) * ngll;
    a = 0.f; b = 0.f; d = 0.f;
    for (int q = 0; q < ngll; ++q) {
        a += D[kx * ngll + q] * s[zy + q];
        b += D[ky * ngll + q] * s[(kz * ngll + q) * ngll + kx];
        d += D[kz * ngll + q] * s[(q * ngll + ky) * ngll + kx];
    }
}

// sum_q D^T of the three reference fluxes at node (kx, ky, kz)
__device__ __forceinline__ float ref_div(const float* __restrict__ D, const float* s1,
                                         const float* s2, const float* s3, int kx, int ky,
                                         int kz, int ngll)
{
    const int zy = (kz * ngll + ky) * ngll;
    float r = 0.f;
    for (int q = 0; q < ngll; ++q)
        r += D[q * ngll + kx] * s1[zy + q]
           + D[q * ngll + ky] * s2[(kz * ngll + q) * ngll + kx]
           + D[q * ngll + kz] * s3[(q * ngll + ky) * ngll + kx];
    return r;
}

__global__ void globe_rot_fluid_forward(
    const float* __restrict__ chi, float* __restrict__ A, float* __restrict__ B,
    const int* __restrict__ ibool, const float* __restrict__ D, const float* __restrict__ wJ,
    RMetric M, const float* __restrict__ glx, const float* __restrict__ gly,
    float c, float s, float f, float* __restrict__ Kf, int ngll, int E, int e0)
{
    const int e = e0 + blockIdx.x;              // the elements [e0, e0 + gridDim.x)
    const int m = ngll * ngll * ngll, tid = threadIdx.x;
    if (e >= E || tid >= m) return;            // the launch is exactly m threads: block-uniform
    const int kx = tid % ngll, ky = (tid / ngll) % ngll, kz = tid / (ngll * ngll);
    const int off = e * m + tid;
    extern __shared__ float sh[];
    float* sc = sh; float* s1 = sh + m; float* s2 = sh + 2 * m; float* s3 = sh + 3 * m;
    const int g = ibool[off];
    sc[tid] = chi[g];
    const float av = A[off], bv = B[off];
    const float ux = av * c + bv * s, uy = -av * s + bv * c;
    const float Ixx = M.I[0][off], Ixy = M.I[1][off];
    const float Iex = M.I[3][off], Iey = M.I[4][off];
    const float Igx = M.I[6][off], Igy = M.I[7][off];
    const float w = wJ[off];
    s1[tid] = w * (Ixx * ux + Ixy * uy);
    s2[tid] = w * (Iex * ux + Iey * uy);
    s3[tid] = w * (Igx * ux + Igy * uy);
    __syncthreads();
    float r = ref_div(D, s1, s2, s3, kx, ky, kz, ngll);
    if (glx) r += w * (ux * glx[g] + uy * gly[g]);
    atomicAdd(Kf + g, r);
    float a, b, d;
    ref_grad(D, sc, kx, ky, kz, ngll, a, b, d);
    const float gx = Ixx * a + Iex * b + Igx * d;
    const float gy = Ixy * a + Iey * b + Igy * d;
    A[off] = av + f * (c * gy + s * gx);
    B[off] = bv + f * (s * gy - c * gx);
}

__global__ void globe_rot_fluid_adjoint(
    const float* __restrict__ rf, float* __restrict__ bA, float* __restrict__ bB,
    const int* __restrict__ ibool, const float* __restrict__ D, const float* __restrict__ wJ,
    RMetric M, const float* __restrict__ glx, const float* __restrict__ gly,
    float c, float s, float f, float* __restrict__ Kf, int ngll, int E, int e0)
{
    const int e = e0 + blockIdx.x;
    const int m = ngll * ngll * ngll, tid = threadIdx.x;
    if (e >= E || tid >= m) return;
    const int kx = tid % ngll, ky = (tid / ngll) % ngll, kz = tid / (ngll * ngll);
    const int off = e * m + tid;
    extern __shared__ float sh[];
    float* sr = sh; float* s1 = sh + m; float* s2 = sh + 2 * m; float* s3 = sh + 3 * m;
    const int g = ibool[off];
    const float y = rf[g];
    sr[tid] = y;
    const float pa = bA[off], pb = bB[off];
    // q = M^T (bA, bB), M^T = [[s, -c], [c, s]]; G^T q = D^T[invJ (q_x, q_y, 0)]
    const float qx = s * pa - c * pb, qy = c * pa + s * pb;
    const float Ixx = M.I[0][off], Ixy = M.I[1][off];
    const float Iex = M.I[3][off], Iey = M.I[4][off];
    const float Igx = M.I[6][off], Igy = M.I[7][off];
    s1[tid] = Ixx * qx + Ixy * qy;
    s2[tid] = Iex * qx + Iey * qy;
    s3[tid] = Igx * qx + Igy * qy;
    __syncthreads();
    atomicAdd(Kf + g, -f * ref_div(D, s1, s2, s3, kx, ky, kz, ngll));
    // Q^T rf at this node: wJ (d_x rf, d_y rf) [+ wJ gl rf]; then (bA, bB) -= N^T of it,
    // N^T = [[c, -s], [s, c]]
    float a, b, d;
    ref_grad(D, sr, kx, ky, kz, ngll, a, b, d);
    const float w = wJ[off];
    float tx = w * (Ixx * a + Iex * b + Igx * d);
    float ty = w * (Ixy * a + Iey * b + Igy * d);
    if (glx) { tx += w * glx[g] * y; ty += w * gly[g] * y; }
    bA[off] = pa - (c * tx - s * ty);
    bB[off] = pb - (s * tx + c * ty);
}

__global__ void globe_solid_update_rot(
    float* __restrict__ ux, float* __restrict__ uy, float* __restrict__ uz,
    float* __restrict__ vx, float* __restrict__ vy, float* __restrict__ vz,
    const float* __restrict__ Kx, const float* __restrict__ Ky, const float* __restrict__ Kz,
    const float* __restrict__ px, const float* __restrict__ py, const float* __restrict__ pz,
    const float* __restrict__ inv_M, const float* __restrict__ wav, int n, float dt,
    float two_omega, int ng)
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
}

__global__ void globe_adj_coriolis(float* Px, float* Py, const float* Qx, const float* Qy,
                                   float f, int ng)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ng) return;
    const float x = Qx[i], y = Qy[i];               // read before P changes (Q may be P)
    Px[i] = Px[i] - f * y;
    Py[i] = Py[i] + f * x;
}

RMetric metric(const GlobeRotLaunch& a)
{
    RMetric M;
    for (int j = 0; j < 9; ++j) M.I[j] = a.F[j];
    return M;
}

} // namespace

void globe_rot_fluid_launch(const GlobeRotLaunch& a, const float* chi, float* A, float* B,
                            float c, float s, float f, float* Kf, cudaStream_t st, int e0, int e1)
{
    if (e1 < 0) e1 = a.Ef;
    if (!a.on || e1 <= e0) return;
    globe_rot_fluid_forward<<<e1 - e0, a.m, static_cast<size_t>(4 * a.m) * sizeof(float), st>>>(
        chi, A, B, a.f_ibool, a.D, a.f_wJ, metric(a), a.glx, a.gly, c, s, f, Kf, a.ngll, a.Ef,
        e0);
}

void globe_rot_fluid_adjoint_launch(const GlobeRotLaunch& a, const float* rf, float* bA,
                                    float* bB, float c, float s, float f, float* Kf,
                                    cudaStream_t st, int e0, int e1)
{
    if (e1 < 0) e1 = a.Ef;
    if (!a.on || e1 <= e0) return;
    globe_rot_fluid_adjoint<<<e1 - e0, a.m, static_cast<size_t>(4 * a.m) * sizeof(float), st>>>(
        rf, bA, bB, a.f_ibool, a.D, a.f_wJ, metric(a), a.glx, a.gly, c, s, f, Kf, a.ngll, a.Ef,
        e0);
}

void globe_solid_update_rot_launch(float* const u[3], float* const v[3],
                                   const float* const K[3], const float* const pat[3],
                                   const float* inv_M, const float* wav, int n, float dt,
                                   float two_omega, int ng, cudaStream_t st)
{
    globe_solid_update_rot<<<blocks(ng), TPB, 0, st>>>(
        u[0], u[1], u[2], v[0], v[1], v[2], K[0], K[1], K[2], pat[0], pat[1], pat[2], inv_M,
        wav, n, dt, two_omega, ng);
}

void globe_adj_coriolis_launch(float* Px, float* Py, const float* Qx, const float* Qy, float f,
                               int ng, cudaStream_t st)
{
    globe_adj_coriolis<<<blocks(ng), TPB, 0, st>>>(Px, Py, Qx, Qy, f, ng);
}

} // namespace sem3d
