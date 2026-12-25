// sweep.sem CUDA (impl='c') backend -- shear attenuation of the whole-Earth solver
// (sweep.sem.globe.attenuation): L standard linear solids with memory variables
// R_l, five deviatoric components each (xx, yy, xy, xz, yz; zz = -xx - yy), in
// SPECFEM3D_GLOBE's discrete form (compute_element / compute_element_att_memory):
//     sigma^n = C_U eps(u^n) - sum_l R_l^{n-1}
//     R_l^n   = alpha_l R_l^{n-1} + c_l (beta_l e^{n-1} + gamma_l e^n),   e = dev eps
// c_l = factor_common_l / (1 - sum beta) * mu_U per GLL node. R and e are element-
// local: a node shared by two elements carries each element's own.
//
// The adjoint of these steps (rho_l = adjoint of R_l^k, rs = dt^2 invM lambda^{k+1}
// the adjoint of step k's right-hand side, P(grad rs) the R-components of grad rs):
//     q_l    = gamma_l rho_l^k + beta_l rho_l^{k+1}
//     lambda^k += E^T (sum_l c_l q_l),        dL/dc_l += e^k . q_l
//     rho_l^{k-1} = alpha_l rho_l^k + wJ P(grad rs)
// with B_l = beta_l rho_l^{k+1} carried from the step before (derivation in
// sweep/sem/globe/cdriver.py).
#include "../../../core/device.h"
#include "../../../core/sem_input_core.h"
#include <cuda_runtime.h>
#include <cstdint>

#include "globe_att.h"
#include "globe_ti_stress.cuh"

namespace sem3d {

namespace {

// the reference derivatives (d/dxi, d/deta, d/dgamma) of the shared-memory field s
// at this thread's node
__device__ __forceinline__ void att_ref_grad(const float* __restrict__ s, const float* __restrict__ D,
                                             int ngll, int kx, int ky, int kz,
                                             float& a, float& b, float& d)
{
    const int zy = (kz * ngll + ky) * ngll;
    a = 0.f; b = 0.f; d = 0.f;
    for (int q = 0; q < ngll; ++q) {
        a += D[kx * ngll + q] * s[zy + q];
        b += D[ky * ngll + q] * s[(kz * ngll + q) * ngll + kx];
        d += D[kz * ngll + q] * s[(q * ngll + ky) * ngll + kx];
    }
}

struct Metric {
    float xx, xy, xz, ex, ey, ez, gx, gy, gz;
    __device__ __forceinline__ Metric(const float* const* I, int off)
        : xx(I[0][off]), xy(I[1][off]), xz(I[2][off]), ex(I[3][off]), ey(I[4][off]),
          ez(I[5][off]), gx(I[6][off]), gy(I[7][off]), gz(I[8][off]) {}
    // physical gradient (d/dx, d/dy, d/dz) from the reference one
    __device__ __forceinline__ void phys(float a, float b, float d, float& x, float& y, float& z) const {
        x = xx * a + ex * b + gx * d;
        y = xy * a + ey * b + gy * d;
        z = xz * a + ez * b + gz * d;
    }
};

// g[p][d] = du_p/dx_d of the three shared fields s0..s2
__device__ __forceinline__ void att_grad3(const float* s0, const float* s1, const float* s2,
                                          const float* D, int ngll, int kx, int ky, int kz,
                                          const Metric& M, float g[3][3])
{
    const float* s[3] = {s0, s1, s2};
    for (int p = 0; p < 3; ++p) {
        float a, b, d;
        att_ref_grad(s[p], D, ngll, kx, ky, kz, a, b, d);
        M.phys(a, b, d, g[p][0], g[p][1], g[p][2]);
    }
}

// SPECFEM's deviatoric strain (compute_element_deviatoric_strain)
__device__ __forceinline__ void att_dev_strain(const float g[3][3], float e[5])
{
    const float t = (1.f / 3.f) * (g[0][0] + g[1][1] + g[2][2]);
    e[0] = g[0][0] - t;
    e[1] = g[1][1] - t;
    e[2] = 0.5f * (g[0][1] + g[1][0]);
    e[3] = 0.5f * (g[2][0] + g[0][2]);
    e[4] = 0.5f * (g[2][1] + g[1][2]);
}

// out_c += sign * sum_q w_q grad(phi_i)(q) . S_c(q) for the symmetric tensor S of
// this thread's node (F: 9 m shared floats, the reference fluxes)
__device__ __forceinline__ void att_div(float sxx, float syy, float szz, float sxy, float sxz,
                                        float syz, float w, const Metric& M, float* F,
                                        const float* D, int ngll, int kx, int ky, int kz,
                                        int tid, int m, int g, float sign,
                                        float* Kx, float* Ky, float* Kz)
{
    F[0 * m + tid] = w * (sxx * M.xx + sxy * M.xy + sxz * M.xz);
    F[1 * m + tid] = w * (sxx * M.ex + sxy * M.ey + sxz * M.ez);
    F[2 * m + tid] = w * (sxx * M.gx + sxy * M.gy + sxz * M.gz);
    F[3 * m + tid] = w * (sxy * M.xx + syy * M.xy + syz * M.xz);
    F[4 * m + tid] = w * (sxy * M.ex + syy * M.ey + syz * M.ez);
    F[5 * m + tid] = w * (sxy * M.gx + syy * M.gy + syz * M.gz);
    F[6 * m + tid] = w * (sxz * M.xx + syz * M.xy + szz * M.xz);
    F[7 * m + tid] = w * (sxz * M.ex + syz * M.ey + szz * M.ez);
    F[8 * m + tid] = w * (sxz * M.gx + syz * M.gy + szz * M.gz);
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
    atomicAdd(Kx + g, sign * rx);
    atomicAdd(Ky + g, sign * ry);
    atomicAdd(Kz + g, sign * rz);
}

struct MetricPtrs { const float* I[9]; };

// Forward: K += K_U u - D^T sum_l R_l, then R_l <- alpha R_l + c_l (beta e_prev + gamma e)
// and e_prev <- e (the step's deviatoric strain). One block per element, m threads.
// With GRAV the gravity operator joins in the same pass: the stress takes sigma_g(u)
// column by column (globe_grav.cu: the equation c takes the column c) and the result
// -wJ H u. The block's element: e0 + blockIdx.x (list null), else list[l0 + blockIdx.x];
// TI: the list is the anisotropic one, the block's slot l0 + blockIdx.x, and C_U eps
// gains dc : eps of that slot before R is subtracted (globe_ti_stress.cuh).
struct GravPtrs { const float *gx, *gy, *gz, *H; long ng; };
struct TiPtrs { const int* list; int l0; const float* dc; int Et; };

template <bool GRAV, int LT, bool TI>
__global__ void globe_att_stiffness(
    const float* __restrict__ ux, const float* __restrict__ uy, const float* __restrict__ uz,
    const int* __restrict__ ibool, const float* __restrict__ D,
    const float* __restrict__ lam, const float* __restrict__ mu, const float* __restrict__ lam2mu,
    const float* __restrict__ wJ, MetricPtrs I,
    const float* __restrict__ c, const float* __restrict__ alpha, const float* __restrict__ beta,
    const float* __restrict__ gamma, int L,
    float* __restrict__ R, float* __restrict__ eprev,
    float* __restrict__ Kx, float* __restrict__ Ky, float* __restrict__ Kz, int ngll, int E,
    GravPtrs G, TiPtrs T, int e0)
{
    const int e = T.list ? T.list[T.l0 + blockIdx.x] : e0 + blockIdx.x;
    const int m = ngll * ngll * ngll, tid = threadIdx.x;
    if (e >= E || tid >= m) return;             // the launch is exactly m threads: block-uniform
    const int kx = tid % ngll, ky = (tid / ngll) % ngll, kz = tid / (ngll * ngll);
    const int off = e * m + tid;
    const long Em = static_cast<long>(E) * m;
    extern __shared__ float sh[];
    float* s0 = sh; float* s1 = sh + m; float* s2 = sh + 2 * m; float* F = sh + 3 * m;
    const int g = ibool[off];
    s0[tid] = ux[g]; s1[tid] = uy[g]; s2[tid] = uz[g];
    __syncthreads();
    const Metric M(I.I, off);
    float gr[3][3];
    att_grad3(s0, s1, s2, D, ngll, kx, ky, kz, M, gr);
    const float l = lam[off], u_ = mu[off], l2m = lam2mu[off];
    float sv[6] = {l2m * gr[0][0] + l * (gr[1][1] + gr[2][2]),
                   l2m * gr[1][1] + l * (gr[0][0] + gr[2][2]),
                   l2m * gr[2][2] + l * (gr[0][0] + gr[1][1]), u_ * (gr[1][2] + gr[2][1]),
                   u_ * (gr[0][2] + gr[2][0]), u_ * (gr[0][1] + gr[1][0])};   // xx yy zz yz xz xy
    if (TI)
        globe_ti_add_stress(T.dc + static_cast<long>(T.l0 + blockIdx.x) * m + tid,
                            static_cast<long>(T.Et) * m, gr, sv);
    float sxx = sv[0], syy = sv[1], szz = sv[2], syz = sv[3], sxz = sv[4], sxy = sv[5];
    float en[5], ep[5];
    att_dev_strain(gr, en);
    for (int j = 0; j < 5; ++j) ep[j] = eprev[j * Em + off];
    if (LT > 0) {                               // all loads first (see globe_att_adjoint)
        constexpr int NL = LT > 0 ? LT : 1;
        float r[NL][5], cs[NL];
#pragma unroll
        for (int s = 0; s < NL; ++s) {
            cs[s] = c[static_cast<long>(s) * Em + off];
#pragma unroll
            for (int j = 0; j < 5; ++j) r[s][j] = R[(static_cast<long>(s) * 5 + j) * Em + off];
        }
#pragma unroll
        for (int s = 0; s < NL; ++s) {           // SPECFEM subtracts one SLS at a time
            sxx -= r[s][0]; syy -= r[s][1]; szz = szz + r[s][0] + r[s][1];
            sxy -= r[s][2]; sxz -= r[s][3]; syz -= r[s][4];
            const float as = alpha[s], bs = beta[s], gs = gamma[s];
#pragma unroll
            for (int j = 0; j < 5; ++j)
                R[(static_cast<long>(s) * 5 + j) * Em + off] =
                    as * r[s][j] + cs[s] * (bs * ep[j] + gs * en[j]);
        }
    } else {
        for (int s = 0; s < L; ++s) {           // SPECFEM subtracts one SLS at a time
            float* Rs = R + static_cast<long>(s) * 5 * Em + off;
            const float r0 = Rs[0], r1 = Rs[Em], r2 = Rs[2 * Em], r3 = Rs[3 * Em], r4 = Rs[4 * Em];
            sxx -= r0; syy -= r1; szz = szz + r0 + r1; sxy -= r2; sxz -= r3; syz -= r4;
            const float cs = c[static_cast<long>(s) * Em + off];
            const float as = alpha[s], bs = beta[s], gs = gamma[s];
            Rs[0] = as * r0 + cs * (bs * ep[0] + gs * en[0]);
            Rs[Em] = as * r1 + cs * (bs * ep[1] + gs * en[1]);
            Rs[2 * Em] = as * r2 + cs * (bs * ep[2] + gs * en[2]);
            Rs[3 * Em] = as * r3 + cs * (bs * ep[3] + gs * en[3]);
            Rs[4 * Em] = as * r4 + cs * (bs * ep[4] + gs * en[4]);
        }
    }
    for (int j = 0; j < 5; ++j) eprev[j * Em + off] = en[j];
    if (!GRAV) {
        att_div(sxx, syy, szz, sxy, sxz, syz, wJ[off], M, F, D, ngll, kx, ky, kz, tid, m, g, 1.f,
                Kx, Ky, Kz);
        return;
    }
    const float px = s0[tid], py = s1[tid], pz = s2[tid];
    const float Gx = G.gx[g], Gy = G.gy[g], Gz = G.gz[g];
    const float sg = px * Gx + py * Gy + pz * Gz;           // sigma_g_dc = (u.g) delta - u_d g_c
    const float Txx = sxx + sg - px * Gx, Tyx = sxy - py * Gx, Tzx = sxz - pz * Gx;
    const float Txy = sxy - px * Gy, Tyy = syy + sg - py * Gy, Tzy = syz - pz * Gy;
    const float Txz = sxz - px * Gz, Tyz = syz - py * Gz, Tzz = szz + sg - pz * Gz;
    const float* H = G.H;
    const long ng = G.ng;
    const float hxx = H[0 * ng + g], hyy = H[1 * ng + g], hzz = H[2 * ng + g];
    const float hxy = H[3 * ng + g], hxz = H[4 * ng + g], hyz = H[5 * ng + g];
    const float w = wJ[off];
    F[0 * m + tid] = w * (Txx * M.xx + Tyx * M.xy + Tzx * M.xz);
    F[1 * m + tid] = w * (Txx * M.ex + Tyx * M.ey + Tzx * M.ez);
    F[2 * m + tid] = w * (Txx * M.gx + Tyx * M.gy + Tzx * M.gz);
    F[3 * m + tid] = w * (Txy * M.xx + Tyy * M.xy + Tzy * M.xz);
    F[4 * m + tid] = w * (Txy * M.ex + Tyy * M.ey + Tzy * M.ez);
    F[5 * m + tid] = w * (Txy * M.gx + Tyy * M.gy + Tzy * M.gz);
    F[6 * m + tid] = w * (Txz * M.xx + Tyz * M.xy + Tzz * M.xz);
    F[7 * m + tid] = w * (Txz * M.ex + Tyz * M.ey + Tzz * M.ez);
    F[8 * m + tid] = w * (Txz * M.gx + Tyz * M.gy + Tzz * M.gz);
    __syncthreads();
    const int zy = (kz * ngll + ky) * ngll;
    float rx = -w * (px * hxx + py * hxy + pz * hxz);
    float ry = -w * (px * hxy + py * hyy + pz * hyz);
    float rz = -w * (px * hxz + py * hyz + pz * hzz);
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

// Adjoint of step k (see the file note): u = u^k from the tape, rs the adjoint of the
// step's right-hand side; rho (adjoint of R^k on entry, of R^{k-1} on exit), B
// (beta x adjoint of R^{k+1} on entry, of R^k on exit), grad_c += gw e^k . q (GRAD; a
// step without a gradient sample leaves grad_c alone), K -= E^T (sum_l c_l q_l).
// LT > 0: L == LT known at compile time (SPECFEM's three SLS): every memory variable's
// loads issued before any store, so the solids' traffic overlaps instead of queueing one
// SLS after the other (the stores of one aliased, for the compiler, the loads of the next)
template <int LT, bool GRAD>
__global__ void globe_att_adjoint(
    const float* __restrict__ rsx, const float* __restrict__ rsy, const float* __restrict__ rsz,
    const float* __restrict__ ux, const float* __restrict__ uy, const float* __restrict__ uz,
    const int* __restrict__ ibool, const float* __restrict__ D, const float* __restrict__ wJ,
    MetricPtrs I,
    const float* __restrict__ c, const float* __restrict__ alpha, const float* __restrict__ beta,
    const float* __restrict__ gamma, int L,
    float* __restrict__ rho, float* __restrict__ B, float* __restrict__ grad_c, float gw,
    float* __restrict__ Kx, float* __restrict__ Ky, float* __restrict__ Kz, int ngll, int E,
    int e0)
{
    const int e = e0 + blockIdx.x;
    const int m = ngll * ngll * ngll, tid = threadIdx.x;
    if (e >= E || tid >= m) return;
    const int kx = tid % ngll, ky = (tid / ngll) % ngll, kz = tid / (ngll * ngll);
    const int off = e * m + tid;
    const long Em = static_cast<long>(E) * m;
    extern __shared__ float sh[];
    float* s0 = sh; float* s1 = sh + m; float* s2 = sh + 2 * m;
    float* s3 = sh + 3 * m; float* s4 = sh + 4 * m; float* s5 = sh + 5 * m;
    float* F = sh + 6 * m;
    const int g = ibool[off];
    s0[tid] = ux[g]; s1[tid] = uy[g]; s2[tid] = uz[g];
    s3[tid] = rsx[g]; s4[tid] = rsy[g]; s5[tid] = rsz[g];
    __syncthreads();
    const Metric M(I.I, off);
    float gu[3][3], gr[3][3], en[5];
    att_grad3(s0, s1, s2, D, ngll, kx, ky, kz, M, gu);
    att_grad3(s3, s4, s5, D, ngll, kx, ky, kz, M, gr);
    att_dev_strain(gu, en);
    const float w = wJ[off];
    // the R-components of w grad rs: d(D^T R . rs)/dR
    const float P[5] = {w * (gr[0][0] - gr[2][2]), w * (gr[1][1] - gr[2][2]),
                        w * (gr[0][1] + gr[1][0]), w * (gr[0][2] + gr[2][0]),
                        w * (gr[1][2] + gr[2][1])};
    float ea[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
    if (LT > 0) {
        constexpr int NL = LT > 0 ? LT : 1;
        float r[NL][5], bv[NL][5], cs[NL], gc[NL];
#pragma unroll
        for (int s = 0; s < NL; ++s) {
            const long co = static_cast<long>(s) * Em + off;
            cs[s] = c[co];
            gc[s] = GRAD ? grad_c[co] : 0.f;
#pragma unroll
            for (int j = 0; j < 5; ++j) {
                r[s][j] = rho[(static_cast<long>(s) * 5 + j) * Em + off];
                bv[s][j] = B[(static_cast<long>(s) * 5 + j) * Em + off];
            }
        }
#pragma unroll
        for (int s = 0; s < NL; ++s) {
            const float as = alpha[s], bs = beta[s], gs = gamma[s];
            float dot = 0.f;
#pragma unroll
            for (int j = 0; j < 5; ++j) {
                const float q = gs * r[s][j] + bv[s][j];
                ea[j] += cs[s] * q;
                dot += en[j] * q;
                bv[s][j] = bs * r[s][j];
                r[s][j] = as * r[s][j] + P[j];
            }
            gc[s] += gw * dot;
        }
#pragma unroll
        for (int s = 0; s < NL; ++s) {
            if (GRAD) grad_c[static_cast<long>(s) * Em + off] = gc[s];
#pragma unroll
            for (int j = 0; j < 5; ++j) {
                rho[(static_cast<long>(s) * 5 + j) * Em + off] = r[s][j];
                B[(static_cast<long>(s) * 5 + j) * Em + off] = bv[s][j];
            }
        }
    } else {
        for (int s = 0; s < L; ++s) {
            float* rh = rho + static_cast<long>(s) * 5 * Em + off;
            float* bb = B + static_cast<long>(s) * 5 * Em + off;
            const long co = static_cast<long>(s) * Em + off;
            const float cs = c[co], as = alpha[s], bs = beta[s], gs = gamma[s];
            float dot = 0.f;
            for (int j = 0; j < 5; ++j) {
                const float r = rh[j * Em];
                const float q = gs * r + bb[j * Em];
                ea[j] += cs * q;
                dot += en[j] * q;
                bb[j * Em] = bs * r;
                rh[j * Em] = as * r + P[j];
            }
            if (GRAD) grad_c[co] += gw * dot;
        }
    }
    // E^T ea: the tensor tau with tau : grad v = ea . e(v), unweighted
    const float s3r = (ea[0] + ea[1]) * (1.f / 3.f);
    att_div(ea[0] - s3r, ea[1] - s3r, -s3r, 0.5f * ea[2], 0.5f * ea[3], 0.5f * ea[4], 1.f, M, F,
            D, ngll, kx, ky, kz, tid, m, g, -1.f, Kx, Ky, Kz);
}

} // namespace

void globe_att_stiffness_launch(const GlobeAttLaunch& a, const float* ux, const float* uy,
                                const float* uz, float* R, float* eprev,
                                float* Kx, float* Ky, float* Kz, cudaStream_t st,
                                const GlobeGravLaunch* grav, int e0, int e1,
                                const GlobeTiLaunch* ti, int t0, int t1)
{
    if (e1 < 0) {                                   // all the elements, all the list
        e1 = a.E;
        if (ti) t1 = ti->Et;
    }
    if (e1 <= e0) return;
    MetricPtrs I;
    for (int j = 0; j < 9; ++j) I.I[j] = a.I[j];
    const size_t shm = static_cast<size_t>(12 * a.m) * sizeof(float);
    const bool gr = grav && grav->on;
    const GravPtrs G = gr ? GravPtrs{grav->gx, grav->gy, grav->gz, grav->H,
                                     static_cast<long>(grav->ng)} : GravPtrs{};
    // one launch over n blocks: the elements [e0, e0 + n) (T.list null) or T.list[T.l0, + n)
#define SWEEP_ATT_STIFF(GV, NL, TI_, T_, N)                                                  \
    globe_att_stiffness<GV, NL, TI_><<<(N), a.m, shm, st>>>(                                 \
        ux, uy, uz, a.ibool, a.D, a.lam, a.mu, a.l2m, a.wJ, I, a.c, a.alpha, a.beta, a.gamma, \
        a.L, R, eprev, Kx, Ky, Kz, a.ngll, a.E, G, (T_), e0)
#define SWEEP_ATT_ALL(TI_, T_, N)                                                            \
    do {                                                                                     \
        if (gr) { if (a.L == 3) SWEEP_ATT_STIFF(true, 3, TI_, T_, N);                        \
                  else SWEEP_ATT_STIFF(true, 0, TI_, T_, N); }                               \
        else { if (a.L == 3) SWEEP_ATT_STIFF(false, 3, TI_, T_, N);                          \
               else SWEEP_ATT_STIFF(false, 0, TI_, T_, N); }                                 \
    } while (0)
    if (!ti) {
        SWEEP_ATT_ALL(false, (TiPtrs{nullptr, 0, nullptr, 0}), e1 - e0);
    } else {        // the isotropic list's entries for [e0, e1), then the anisotropic ones
        const int i0 = e0 - t0, i1 = e1 - t1;
        if (i1 > i0) SWEEP_ATT_ALL(false, (TiPtrs{ti->iso, i0, nullptr, 0}), i1 - i0);
        if (t1 > t0) SWEEP_ATT_ALL(true, (TiPtrs{ti->elist, t0, ti->dc, ti->Et}), t1 - t0);
    }
#undef SWEEP_ATT_ALL
#undef SWEEP_ATT_STIFF
}

void globe_att_adjoint_launch(const GlobeAttLaunch& a, const float* rsx, const float* rsy,
                              const float* rsz, const float* ux, const float* uy,
                              const float* uz, float* rho, float* B, float* grad_c,
                              float* Kx, float* Ky, float* Kz, cudaStream_t st, int e0, int e1,
                              float gw)
{
    if (e1 < 0) e1 = a.E;
    if (e1 <= e0) return;
    MetricPtrs I;
    for (int j = 0; j < 9; ++j) I.I[j] = a.I[j];
    const size_t shm = static_cast<size_t>(15 * a.m) * sizeof(float);
#define SWEEP_ATT_ADJ(NL, GR)                                                                \
    globe_att_adjoint<NL, GR><<<e1 - e0, a.m, shm, st>>>(                                    \
        rsx, rsy, rsz, ux, uy, uz, a.ibool, a.D, a.wJ, I, a.c, a.alpha, a.beta, a.gamma, a.L, \
        rho, B, grad_c, gw, Kx, Ky, Kz, a.ngll, a.E, e0)
    const bool gr = gw != 0.f;
    if (a.L == 3) { if (gr) SWEEP_ATT_ADJ(3, true); else SWEEP_ATT_ADJ(3, false); }
    else          { if (gr) SWEEP_ATT_ADJ(0, true); else SWEEP_ATT_ADJ(0, false); }
#undef SWEEP_ATT_ADJ
}

} // namespace sem3d
