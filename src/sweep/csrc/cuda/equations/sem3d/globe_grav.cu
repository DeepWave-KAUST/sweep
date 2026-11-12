// sweep.sem CUDA (impl='c') backend -- Cowling gravity of the whole-Earth solver
// (sweep.sem.globe.gravity), SPECFEM3D_GLOBE's compute_element_gravity and its
// coupling term. With g = rho_t (-g) r^ and H = rho_t grad(-g r^) per solid node:
//   forward  : K += D^T sigma_g(u) - wJ H u,   sigma_g(u)_dc = (u.g) delta_dc - u_d g_c
//              (the equation of u_c takes the column c: sum_d sigma_dc d_d w)
//   transpose: K += wJ [g (div v) - (grad v)^T g] - wJ H v
// and at each CMB/ICB point p (solid node s(p), wn = w n):
//   K[s] -= rho_p mgw_p (wn . u_s) wn          (symmetric; mgw = factor of u.n over w)
// The fluid's gravity term is the transpose form of globe_fluid_stiffness's gl term.
#include "../../../core/device.h"
#include "../../../core/sem_input_core.h"
#include <cuda_runtime.h>
#include <cstdint>

#include "globe_grav.h"

namespace sem3d {

namespace {

struct GMetric { const float* I[9]; };

__global__ void globe_grav_solid_forward(
    const float* __restrict__ ux, const float* __restrict__ uy, const float* __restrict__ uz,
    const int* __restrict__ ibool, const float* __restrict__ D, const float* __restrict__ wJ,
    GMetric M, const float* __restrict__ gx, const float* __restrict__ gy,
    const float* __restrict__ gz, const float* __restrict__ H,
    float* __restrict__ Kx, float* __restrict__ Ky, float* __restrict__ Kz, int ngll, int E,
    long ng)
{
    const int e = blockIdx.x;
    const int m = ngll * ngll * ngll, tid = threadIdx.x;
    if (e >= E || tid >= m) return;            // the launch is exactly m threads: block-uniform
    const int kx = tid % ngll, ky = (tid / ngll) % ngll, kz = tid / (ngll * ngll);
    const int off = e * m + tid;
    extern __shared__ float F[];               // 9 m reference fluxes
    const int g = ibool[off];
    const float sx = ux[g], sy = uy[g], sz = uz[g];
    const float Gx = gx[g], Gy = gy[g], Gz = gz[g];
    // sigma_g (row d, column c): (s.g) delta - s_d g_c
    const float sg = sx * Gx + sy * Gy + sz * Gz;
    const float sxx = sg - sx * Gx, syy = sg - sy * Gy, szz = sg - sz * Gz;
    const float sxy = -sx * Gy, syx = -sy * Gx, sxz = -sx * Gz, szx = -sz * Gx;
    const float syz = -sy * Gz, szy = -sz * Gy;
    const float w = wJ[off];
    const float Ixx = M.I[0][off], Ixy = M.I[1][off], Ixz = M.I[2][off];
    const float Iex = M.I[3][off], Iey = M.I[4][off], Iez = M.I[5][off];
    const float Igx = M.I[6][off], Igy = M.I[7][off], Igz = M.I[8][off];
    // equation x: column x (sxx, syx, szx); y: (sxy, syy, szy); z: (sxz, syz, szz)
    F[0 * m + tid] = w * (sxx * Ixx + syx * Ixy + szx * Ixz);
    F[1 * m + tid] = w * (sxx * Iex + syx * Iey + szx * Iez);
    F[2 * m + tid] = w * (sxx * Igx + syx * Igy + szx * Igz);
    F[3 * m + tid] = w * (sxy * Ixx + syy * Ixy + szy * Ixz);
    F[4 * m + tid] = w * (sxy * Iex + syy * Iey + szy * Iez);
    F[5 * m + tid] = w * (sxy * Igx + syy * Igy + szy * Igz);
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
    // the body force: sum_terms += wJ H s, i.e. K -= it (H: xx yy zz xy xz yz)
    const float hxx = H[0 * ng + g], hyy = H[1 * ng + g], hzz = H[2 * ng + g];
    const float hxy = H[3 * ng + g], hxz = H[4 * ng + g], hyz = H[5 * ng + g];
    rx -= w * (sx * hxx + sy * hxy + sz * hxz);
    ry -= w * (sx * hxy + sy * hyy + sz * hyz);
    rz -= w * (sx * hxz + sy * hyz + sz * hzz);
    atomicAdd(Kx + g, rx);
    atomicAdd(Ky + g, ry);
    atomicAdd(Kz + g, rz);
}

__global__ void globe_grav_solid_transpose(
    const float* __restrict__ vx, const float* __restrict__ vy, const float* __restrict__ vz,
    const int* __restrict__ ibool, const float* __restrict__ D, const float* __restrict__ wJ,
    GMetric M, const float* __restrict__ gx, const float* __restrict__ gy,
    const float* __restrict__ gz, const float* __restrict__ H,
    float* __restrict__ Kx, float* __restrict__ Ky, float* __restrict__ Kz, int ngll, int E,
    long ng)
{
    const int e = blockIdx.x;
    const int m = ngll * ngll * ngll, tid = threadIdx.x;
    if (e >= E || tid >= m) return;
    const int kx = tid % ngll, ky = (tid / ngll) % ngll, kz = tid / (ngll * ngll);
    const int off = e * m + tid;
    extern __shared__ float sh[];
    float* s[3] = {sh, sh + m, sh + 2 * m};
    const int g = ibool[off];
    s[0][tid] = vx[g]; s[1][tid] = vy[g]; s[2][tid] = vz[g];
    __syncthreads();
    const int zy = (kz * ngll + ky) * ngll;
    float r[3][3];                               // r[c][d] = d v_c / d x_d
    for (int c = 0; c < 3; ++c) {
        float a = 0.f, b = 0.f, d = 0.f;
        for (int q = 0; q < ngll; ++q) {
            a += D[kx * ngll + q] * s[c][zy + q];
            b += D[ky * ngll + q] * s[c][(kz * ngll + q) * ngll + kx];
            d += D[kz * ngll + q] * s[c][(q * ngll + ky) * ngll + kx];
        }
        r[c][0] = M.I[0][off] * a + M.I[3][off] * b + M.I[6][off] * d;
        r[c][1] = M.I[1][off] * a + M.I[4][off] * b + M.I[7][off] * d;
        r[c][2] = M.I[2][off] * a + M.I[5][off] * b + M.I[8][off] * d;
    }
    const float Gx = gx[g], Gy = gy[g], Gz = gz[g];
    const float div = r[0][0] + r[1][1] + r[2][2];
    const float w = wJ[off];
    // component e: g_e div v - sum_c g_c d v_c / d x_e
    float ox = Gx * div - (Gx * r[0][0] + Gy * r[1][0] + Gz * r[2][0]);
    float oy = Gy * div - (Gx * r[0][1] + Gy * r[1][1] + Gz * r[2][1]);
    float oz = Gz * div - (Gx * r[0][2] + Gy * r[1][2] + Gz * r[2][2]);
    const float px = s[0][tid], py = s[1][tid], pz = s[2][tid];
    const float hxx = H[0 * ng + g], hyy = H[1 * ng + g], hzz = H[2 * ng + g];
    const float hxy = H[3 * ng + g], hxz = H[4 * ng + g], hyz = H[5 * ng + g];
    ox -= px * hxx + py * hxy + pz * hxz;
    oy -= px * hxy + py * hyy + pz * hyz;
    oz -= px * hxz + py * hyz + pz * hzz;
    atomicAdd(Kx + g, w * ox);
    atomicAdd(Ky + g, w * oy);
    atomicAdd(Kz + g, w * oz);
}

// K[s(p)] -= rho_p mgw_p (wn_p . u[s(p)]) wn_p
__global__ void globe_grav_couple(
    const float* __restrict__ ux, const float* __restrict__ uy, const float* __restrict__ uz,
    const long* __restrict__ is, const float* __restrict__ wnx, const float* __restrict__ wny,
    const float* __restrict__ wnz, const float* __restrict__ rho, const float* __restrict__ mgw,
    float* __restrict__ Kx, float* __restrict__ Ky, float* __restrict__ Kz, int n)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    const long s = is[p];
    const float a = wnx[p], b = wny[p], c = wnz[p];
    const float v = rho[p] * mgw[p] * (a * ux[s] + b * uy[s] + c * uz[s]);
    atomicAdd(Kx + s, -v * a);
    atomicAdd(Ky + s, -v * b);
    atomicAdd(Kz + s, -v * c);
}

} // namespace

void globe_grav_solid_launch(const GlobeGravLaunch& a, const float* ux, const float* uy,
                             const float* uz, int transpose, float* Kx, float* Ky, float* Kz,
                             cudaStream_t st)
{
    if (!a.on) return;
    GMetric M;
    for (int j = 0; j < 9; ++j) M.I[j] = a.I[j];
    if (!transpose)
        globe_grav_solid_forward<<<a.E, a.m, static_cast<size_t>(9 * a.m) * sizeof(float), st>>>(
            ux, uy, uz, a.ibool, a.D, a.wJ, M, a.gx, a.gy, a.gz, a.H, Kx, Ky, Kz, a.ngll, a.E,
            static_cast<long>(a.ng));
    else
        globe_grav_solid_transpose<<<a.E, a.m, static_cast<size_t>(3 * a.m) * sizeof(float), st>>>(
            ux, uy, uz, a.ibool, a.D, a.wJ, M, a.gx, a.gy, a.gz, a.H, Kx, Ky, Kz, a.ngll, a.E,
            static_cast<long>(a.ng));
}

void globe_grav_couple_launch(const GlobeGravLaunch& a, const float* ux, const float* uy,
                              const float* uz, float* Kx, float* Ky, float* Kz, cudaStream_t st)
{
    if (!a.on || a.np == 0) return;
    globe_grav_couple<<<(a.np + 255) / 256, 256, 0, st>>>(ux, uy, uz, a.is, a.wn[0], a.wn[1],
                                                          a.wn[2], a.rho, a.mgw, Kx, Ky, Kz, a.np);
}

} // namespace sem3d
