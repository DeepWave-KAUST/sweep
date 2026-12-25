// sweep.sem CUDA (impl='c') backend -- Cowling gravity of the whole-Earth solver
// (sweep.sem.globe.gravity), SPECFEM3D_GLOBE's compute_element_gravity and its
// coupling term. With g = rho_t (-g) r^ and H = rho_t grad(-g r^) per solid node:
//   forward  : K += D^T sigma_g(u) - wJ H u,   sigma_g(u)_dc = (u.g) delta_dc - u_d g_c
//              (the equation of u_c takes the column c: sum_d sigma_dc d_d w)
//   transpose: K += wJ [g (div v) - (grad v)^T g] - wJ H v
// both inside the elastic stiffness kernel's pass (globe_elastic_k); and at each
// CMB/ICB point p (solid node s(p), wn = w n):
//   K[s] -= rho_p mgw_p (wn . u_s) wn          (symmetric; mgw = factor of u.n over w)
// The fluid's gravity term is the transpose form of globe_fluid_stiffness's gl term.
#include "../../../core/device.h"
#include "../../../core/sem_input_core.h"
#include <cuda_runtime.h>
#include <cstdint>

#include "globe_grav.h"
#include "globe_ti.h"
#include "globe_ti_stress.cuh"

namespace sem3d {

namespace {

struct GMetric { const float* I[9]; };

// The deformed elastic stiffness with gravity in the same pass: one gather, gradient and
// scatter (a separate gravity kernel did all three again and cost as much as the
// stiffness). One block per element, m threads. With the stress sigma(u) and, forward,
// sigma_g(u) added column by column (the equation c takes the column c, sigma_g is not
// symmetric):
//   forward  : K += D^T [sigma(u) + sigma_g(u)] - wJ H u
//   transpose: K += D^T sigma(v) + wJ [g (div v) - (grad v)^T g - H v]
// GRAV false: K += D^T sigma(u) alone (the operator is symmetric, TRANSPOSE unused).
// The block's element: e0 + blockIdx.x (list null), else list[l0 + blockIdx.x]; TI: the
// list is the anisotropic one, the block's slot l0 + blockIdx.x, and the stress gains
// dc : eps of that slot before the fluxes (globe_ti_stress.cuh) -- the gather, gradient,
// fluxes and scatter of the separate delta kernel are not done a second time. (In one
// kernel with a per-element branch every element paid for the anisotropic registers: 5%
// lost with all the physics; an instantiation each keeps the isotropic one lean.)
template <bool GRAV, bool TRANSPOSE, bool TI>
__global__ void globe_elastic_k(
    const float* __restrict__ ux, const float* __restrict__ uy, const float* __restrict__ uz,
    const int* __restrict__ ibool, const float* __restrict__ D,
    const float* __restrict__ lam, const float* __restrict__ mu, const float* __restrict__ lam2mu,
    const float* __restrict__ wJ, GMetric M, const float* __restrict__ gx,
    const float* __restrict__ gy, const float* __restrict__ gz, const float* __restrict__ H,
    const int* __restrict__ list, int l0, const float* __restrict__ dc, int Et,
    float* __restrict__ Kx, float* __restrict__ Ky, float* __restrict__ Kz, int ngll, int E,
    long ng, int e0)
{
    const int e = list ? list[l0 + blockIdx.x] : e0 + blockIdx.x;
    const int m = ngll * ngll * ngll, tid = threadIdx.x;
    if (e >= E || tid >= m) return;            // the launch is exactly m threads: block-uniform
    const int kx = tid % ngll, ky = (tid / ngll) % ngll, kz = tid / (ngll * ngll);
    const int off = e * m + tid;
    extern __shared__ float sh[];
    float* s0 = sh; float* s1 = sh + m; float* s2 = sh + 2 * m; float* F = sh + 3 * m;
    const int g = ibool[off];
    const float px = ux[g], py = uy[g], pz = uz[g];
    s0[tid] = px; s1[tid] = py; s2[tid] = pz;
    __syncthreads();
    const int zy = (kz * ngll + ky) * ngll;
    float ax = 0.f, bx = 0.f, cx = 0.f, ay = 0.f, by = 0.f, cy = 0.f, az = 0.f, bz = 0.f, cz = 0.f;
    for (int q = 0; q < ngll; ++q) {
        const float Dx = D[kx * ngll + q], Dy = D[ky * ngll + q], Dz = D[kz * ngll + q];
        const int iy = (kz * ngll + q) * ngll + kx, iz = (q * ngll + ky) * ngll + kx;
        ax += Dx * s0[zy + q]; bx += Dy * s0[iy]; cx += Dz * s0[iz];
        ay += Dx * s1[zy + q]; by += Dy * s1[iy]; cy += Dz * s1[iz];
        az += Dx * s2[zy + q]; bz += Dy * s2[iy]; cz += Dz * s2[iz];
    }
    const float Ixx = M.I[0][off], Ixy = M.I[1][off], Ixz = M.I[2][off];
    const float Iex = M.I[3][off], Iey = M.I[4][off], Iez = M.I[5][off];
    const float Igx = M.I[6][off], Igy = M.I[7][off], Igz = M.I[8][off];
    // g_pd = d u_p / d x_d
    const float gxx = Ixx * ax + Iex * bx + Igx * cx;
    const float gxy = Ixy * ax + Iey * bx + Igy * cx;
    const float gxz = Ixz * ax + Iez * bx + Igz * cx;
    const float gyx = Ixx * ay + Iex * by + Igx * cy;
    const float gyy = Ixy * ay + Iey * by + Igy * cy;
    const float gyz = Ixz * ay + Iez * by + Igz * cy;
    const float gzx = Ixx * az + Iex * bz + Igx * cz;
    const float gzy = Ixy * az + Iey * bz + Igy * cz;
    const float gzz = Ixz * az + Iez * bz + Igz * cz;
    const float l = lam[off], u_ = mu[off], l2m = lam2mu[off], w = wJ[off];
    float sv[6] = {l2m * gxx + l * (gyy + gzz), l2m * gyy + l * (gxx + gzz),
                   l2m * gzz + l * (gxx + gyy), u_ * (gyz + gzy), u_ * (gxz + gzx),
                   u_ * (gxy + gyx)};          // xx yy zz yz xz xy
    if (TI) {
        const float gr[3][3] = {{gxx, gxy, gxz}, {gyx, gyy, gyz}, {gzx, gzy, gzz}};
        globe_ti_add_stress(dc + static_cast<long>(l0 + blockIdx.x) * m + tid,
                            static_cast<long>(Et) * m, gr, sv);
    }
    const float sxx = sv[0], syy = sv[1], szz = sv[2], syz = sv[3], sxz = sv[4], sxy = sv[5];
    // T_dc (row d, column c) and the pointwise part of the result
    float Txx = sxx, Tyx = sxy, Tzx = sxz, Txy = sxy, Tyy = syy, Tzy = syz;
    float Txz = sxz, Tyz = syz, Tzz = szz;
    float rx = 0.f, ry = 0.f, rz = 0.f;
    if (GRAV) {
        const float Gx = gx[g], Gy = gy[g], Gz = gz[g];
        const float hxx = H[0 * ng + g], hyy = H[1 * ng + g], hzz = H[2 * ng + g];
        const float hxy = H[3 * ng + g], hxz = H[4 * ng + g], hyz = H[5 * ng + g];
        const float Hx = px * hxx + py * hxy + pz * hxz;
        const float Hy = px * hxy + py * hyy + pz * hyz;
        const float Hz = px * hxz + py * hyz + pz * hzz;
        if (!TRANSPOSE) {
            const float sg = px * Gx + py * Gy + pz * Gz;   // sigma_g_dc = (u.g) delta - u_d g_c
            Txx += sg - px * Gx; Tyx -= py * Gx; Tzx -= pz * Gx;
            Txy -= px * Gy; Tyy += sg - py * Gy; Tzy -= pz * Gy;
            Txz -= px * Gz; Tyz -= py * Gz; Tzz += sg - pz * Gz;
            rx = -w * Hx; ry = -w * Hy; rz = -w * Hz;
        } else {
            const float dv = gxx + gyy + gzz;
            rx = w * (Gx * dv - (Gx * gxx + Gy * gyx + Gz * gzx) - Hx);
            ry = w * (Gy * dv - (Gx * gxy + Gy * gyy + Gz * gzy) - Hy);
            rz = w * (Gz * dv - (Gx * gxz + Gy * gyz + Gz * gzz) - Hz);
        }
    }
    F[0 * m + tid] = w * (Txx * Ixx + Tyx * Ixy + Tzx * Ixz);
    F[1 * m + tid] = w * (Txx * Iex + Tyx * Iey + Tzx * Iez);
    F[2 * m + tid] = w * (Txx * Igx + Tyx * Igy + Tzx * Igz);
    F[3 * m + tid] = w * (Txy * Ixx + Tyy * Ixy + Tzy * Ixz);
    F[4 * m + tid] = w * (Txy * Iex + Tyy * Iey + Tzy * Iez);
    F[5 * m + tid] = w * (Txy * Igx + Tyy * Igy + Tzy * Igz);
    F[6 * m + tid] = w * (Txz * Ixx + Tyz * Ixy + Tzz * Ixz);
    F[7 * m + tid] = w * (Txz * Iex + Tyz * Iey + Tzz * Iez);
    F[8 * m + tid] = w * (Txz * Igx + Tyz * Igy + Tzz * Igz);
    __syncthreads();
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

void globe_elastic_launch(const GlobeGravLaunch& a, const GlobeTiLaunch* ti, const float* lam,
                          const float* mu, const float* lam2mu, const float* ux, const float* uy,
                          const float* uz, int transpose, float* Kx, float* Ky, float* Kz,
                          cudaStream_t st, int e0, int e1, int t0, int t1)
{
    if (e1 < 0) {                                   // all the elements, all the list
        e1 = a.E;
        if (ti) t1 = ti->Et;
    }
    if (e1 <= e0) return;
    GMetric M;
    for (int j = 0; j < 9; ++j) M.I[j] = a.I[j];
    const size_t shm = static_cast<size_t>(12 * a.m) * sizeof(float);
    const long ng = static_cast<long>(a.ng);
    const bool gv = a.on != 0, tr = gv && transpose;
    // one launch over n blocks: the elements [e0, e0 + n) (list null) or list[l0, l0 + n)
#define SWEEP_ELASTIC_K(GV, TR, TI_, LIST, L0, N)                                             \
    globe_elastic_k<GV, TR, TI_><<<(N), a.m, shm, st>>>(                                     \
        ux, uy, uz, a.ibool, a.D, lam, mu, lam2mu, a.wJ, M, a.gx, a.gy, a.gz, a.H, (LIST), (L0), \
        ti ? ti->dc : nullptr, ti ? ti->Et : 0, Kx, Ky, Kz, a.ngll, a.E, ng, e0)
#define SWEEP_ELASTIC_ALL(TI_, LIST, L0, N)                                                   \
    do {                                                                                     \
        if (!gv) SWEEP_ELASTIC_K(false, false, TI_, LIST, L0, N);                            \
        else if (!tr) SWEEP_ELASTIC_K(true, false, TI_, LIST, L0, N);                        \
        else SWEEP_ELASTIC_K(true, true, TI_, LIST, L0, N);                                  \
    } while (0)
    if (!ti) {
        SWEEP_ELASTIC_ALL(false, nullptr, 0, e1 - e0);
    } else {        // the isotropic list's entries for [e0, e1), then the anisotropic ones
        const int i0 = e0 - t0, i1 = e1 - t1;
        if (i1 > i0) SWEEP_ELASTIC_ALL(false, ti->iso, i0, i1 - i0);
        if (t1 > t0) SWEEP_ELASTIC_ALL(true, ti->elist, t0, t1 - t0);
    }
#undef SWEEP_ELASTIC_ALL
#undef SWEEP_ELASTIC_K
}

void globe_grav_couple_launch(const GlobeGravLaunch& a, const float* ux, const float* uy,
                              const float* uz, float* Kx, float* Ky, float* Kz, cudaStream_t st)
{
    if (!a.on || a.np == 0) return;
    globe_grav_couple<<<(a.np + 255) / 256, 256, 0, st>>>(ux, uy, uz, a.is, a.wn[0], a.wn[1],
                                                          a.wn[2], a.rho, a.mgw, Kx, Ky, Kz, a.np);
}

} // namespace sem3d
