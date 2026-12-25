// sweep.sem CUDA (impl='c') backend -- anisotropic elements of the whole-Earth solver
// (sweep.sem.globe.anisotropy: transverse isotropy with a radial axis, or any 21 c_ij).
// The isotropic kernels run over every solid element with that element's isotropic
// moduli (kappa_v, mu_v); for the listed elements these kernels add the rest,
//     K += D^T (dc : eps(u)),     dc = c - c_iso  (21 Voigt entries per GLL node)
// (the stiffness kernels fold it into their own pass when the driver passes the other
// elements after the list, globe_ti_stress.cuh; the delta kernel here is the fallback),
// and its gradient, dL/d dc_ij += wJ (e_i(u) e_j(y) + e_j(u) e_i(y)) (i < j; once for
// i = j), with e the Voigt strain (xx, yy, zz, yz+zy, xz+zx, xy+yx) and y the adjoint.
// R (attenuation) is subtracted by the isotropic kernel for every element.
#include "../../../core/device.h"
#include "../../../core/sem_input_core.h"
#include <cuda_runtime.h>
#include <cstdint>

#include "globe_ti.h"

namespace sem3d {

namespace {

struct TiMetric { const float* I[9]; };

// the Voigt engineering strain of the shared field (s0, s1, s2) at this thread's node
__device__ __forceinline__ void ti_voigt_strain(const float* s0, const float* s1, const float* s2,
                                                const float* D, int ngll, int kx, int ky, int kz,
                                                const float* const* I, int off, float e[6])
{
    const int zy = (kz * ngll + ky) * ngll;
    float r[3][3];
    const float* s[3] = {s0, s1, s2};
    for (int p = 0; p < 3; ++p) {
        float a = 0.f, b = 0.f, d = 0.f;
        for (int q = 0; q < ngll; ++q) {
            a += D[kx * ngll + q] * s[p][zy + q];
            b += D[ky * ngll + q] * s[p][(kz * ngll + q) * ngll + kx];
            d += D[kz * ngll + q] * s[p][(q * ngll + ky) * ngll + kx];
        }
        r[p][0] = I[0][off] * a + I[3][off] * b + I[6][off] * d;   // d/dx
        r[p][1] = I[1][off] * a + I[4][off] * b + I[7][off] * d;   // d/dy
        r[p][2] = I[2][off] * a + I[5][off] * b + I[8][off] * d;   // d/dz
    }
    e[0] = r[0][0]; e[1] = r[1][1]; e[2] = r[2][2];
    e[3] = r[1][2] + r[2][1]; e[4] = r[0][2] + r[2][0]; e[5] = r[0][1] + r[1][0];
}

// index of c_ij (0-based, i <= j) in the 21-entry layout c11 c12 .. c16 c22 .. c66
__host__ __device__ constexpr int cij_index(int i, int j)
{
    return i * 6 - (i * (i - 1)) / 2 + (j - i);
}

__global__ void globe_ti_delta_stiffness(
    const float* __restrict__ ux, const float* __restrict__ uy, const float* __restrict__ uz,
    const int* __restrict__ elist, const int* __restrict__ ibool, const float* __restrict__ D,
    const float* __restrict__ wJ, TiMetric M, const float* __restrict__ dc,
    float* __restrict__ Kx, float* __restrict__ Ky, float* __restrict__ Kz, int ngll, int Et,
    int t0)
{
    const int t = t0 + blockIdx.x;              // the list entries [t0, t0 + gridDim.x)
    const int m = ngll * ngll * ngll, tid = threadIdx.x;
    if (t >= Et || tid >= m) return;            // the launch is exactly m threads: block-uniform
    const int e = elist[t];
    const int kx = tid % ngll, ky = (tid / ngll) % ngll, kz = tid / (ngll * ngll);
    const int off = e * m + tid;
    const long Tm = static_cast<long>(Et) * m;
    const long to = static_cast<long>(t) * m + tid;
    extern __shared__ float sh[];
    float* s0 = sh; float* s1 = sh + m; float* s2 = sh + 2 * m; float* F = sh + 3 * m;
    const int g = ibool[off];
    s0[tid] = ux[g]; s1[tid] = uy[g]; s2[tid] = uz[g];
    __syncthreads();
    float ev[6];
    ti_voigt_strain(s0, s1, s2, D, ngll, kx, ky, kz, M.I, off, ev);
    float sg[6];
    for (int i = 0; i < 6; ++i) {
        float acc = 0.f;
        for (int j = 0; j < 6; ++j) {
            const int k = i <= j ? cij_index(i, j) : cij_index(j, i);
            acc += dc[k * Tm + to] * ev[j];
        }
        sg[i] = acc;
    }
    // sxx syy szz syz sxz sxy = sg[0..5]
    const float w = wJ[off];
    const float Ixx = M.I[0][off], Ixy = M.I[1][off], Ixz = M.I[2][off];
    const float Iex = M.I[3][off], Iey = M.I[4][off], Iez = M.I[5][off];
    const float Igx = M.I[6][off], Igy = M.I[7][off], Igz = M.I[8][off];
    const float sxx = sg[0], syy = sg[1], szz = sg[2], syz = sg[3], sxz = sg[4], sxy = sg[5];
    F[0 * m + tid] = w * (sxx * Ixx + sxy * Ixy + sxz * Ixz);
    F[1 * m + tid] = w * (sxx * Iex + sxy * Iey + sxz * Iez);
    F[2 * m + tid] = w * (sxx * Igx + sxy * Igy + sxz * Igz);
    F[3 * m + tid] = w * (sxy * Ixx + syy * Ixy + syz * Ixz);
    F[4 * m + tid] = w * (sxy * Iex + syy * Iey + syz * Iez);
    F[5 * m + tid] = w * (sxy * Igx + syy * Igy + syz * Igz);
    F[6 * m + tid] = w * (sxz * Ixx + syz * Ixy + szz * Ixz);
    F[7 * m + tid] = w * (sxz * Iex + syz * Iey + szz * Iez);
    F[8 * m + tid] = w * (sxz * Igx + syz * Igy + szz * Igz);
    __syncthreads();
    const int zy = (kz * ngll + ky) * ngll;
    float rx = 0.f, ry = 0.f, rz = 0.f;
    for (int q = 0; q < ngll; ++q) {
        const float Tx = D[q * ngll + kx], Ty = D[q * ngll + ky], Tz = D[q * ngll + kz];
        const int iy = (kz * ngll + q) * ngll + kx, iz = (q * ngll + ky) * ngll + kx;
        rx += Tx * F[0 * m + zy + q] + Ty * F[1 * m + iy] + Tz * F[2 * m + iz];
        ry += Tx * F[3 * m + zy + q] + Ty * F[4 * m + iy] + Tz * F[5 * m + iz];
        rz += Tx * F[6 * m + zy + q] + Ty * F[7 * m + iy] + Tz * F[8 * m + iz];
    }
    atomicAdd(Kx + g, rx);
    atomicAdd(Ky + g, ry);
    atomicAdd(Kz + g, rz);
}

__global__ void globe_ti_delta_imaging(
    const float* __restrict__ ux, const float* __restrict__ uy, const float* __restrict__ uz,
    const float* __restrict__ yx, const float* __restrict__ yy, const float* __restrict__ yz,
    const int* __restrict__ elist, const int* __restrict__ ibool, const float* __restrict__ D,
    const float* __restrict__ wJ, TiMetric M, float* __restrict__ gdc, int ngll, int Et,
    int t0, float sign)
{
    const int t = t0 + blockIdx.x;
    const int m = ngll * ngll * ngll, tid = threadIdx.x;
    if (t >= Et || tid >= m) return;
    const int e = elist[t];
    const int kx = tid % ngll, ky = (tid / ngll) % ngll, kz = tid / (ngll * ngll);
    const int off = e * m + tid;
    const long Tm = static_cast<long>(Et) * m;
    const long to = static_cast<long>(t) * m + tid;
    extern __shared__ float sh[];
    float* s[6] = {sh, sh + m, sh + 2 * m, sh + 3 * m, sh + 4 * m, sh + 5 * m};
    const int g = ibool[off];
    s[0][tid] = ux[g]; s[1][tid] = uy[g]; s[2][tid] = uz[g];
    s[3][tid] = yx[g]; s[4][tid] = yy[g]; s[5][tid] = yz[g];
    __syncthreads();
    float eu[6], ey[6];
    ti_voigt_strain(s[0], s[1], s[2], D, ngll, kx, ky, kz, M.I, off, eu);
    ti_voigt_strain(s[3], s[4], s[5], D, ngll, kx, ky, kz, M.I, off, ey);
    const float w = wJ[off];
    for (int i = 0; i < 6; ++i) eu[i] *= w;     // w first: w e(u) e(y) stays in fp32 range
    for (int i = 0; i < 6; ++i)
        for (int j = i; j < 6; ++j) {
            const float v = (i == j) ? eu[i] * ey[i] : eu[i] * ey[j] + eu[j] * ey[i];
            gdc[cij_index(i, j) * Tm + to] += sign * v;
        }
}

} // namespace

void globe_ti_stiffness_launch(const GlobeTiLaunch& a, const float* ux, const float* uy,
                               const float* uz, float* Kx, float* Ky, float* Kz, cudaStream_t st,
                               int t0, int t1)
{
    if (t1 < 0) t1 = a.Et;
    if (t1 <= t0) return;
    TiMetric M;
    for (int j = 0; j < 9; ++j) M.I[j] = a.I[j];
    globe_ti_delta_stiffness<<<t1 - t0, a.m, static_cast<size_t>(12 * a.m) * sizeof(float), st>>>(
        ux, uy, uz, a.elist, a.ibool, a.D, a.wJ, M, a.dc, Kx, Ky, Kz, a.ngll, a.Et, t0);
}

void globe_ti_imaging_launch(const GlobeTiLaunch& a, const float* ux, const float* uy,
                             const float* uz, const float* yx, const float* yy, const float* yz,
                             float* gdc, cudaStream_t st, float sign, int t0, int t1)
{
    if (t1 < 0) t1 = a.Et;
    if (t1 <= t0) return;
    TiMetric M;
    for (int j = 0; j < 9; ++j) M.I[j] = a.I[j];
    globe_ti_delta_imaging<<<t1 - t0, a.m, static_cast<size_t>(6 * a.m) * sizeof(float), st>>>(
        ux, uy, uz, yx, yy, yz, a.elist, a.ibool, a.D, a.wJ, M, gdc, a.ngll, a.Et, t0, sign);
}

} // namespace sem3d
