// sweep.sem CUDA (impl='c') backend -- the coupled solid-fluid Earth
// (sweep.sem.globe.GlobeSEM3D): solid displacement on an unstructured hex mesh
// (the deformed elastic stiffness / imaging kernels of kernels.cu), the outer
// core's potential chi with SPECFEM3D_GLOBE's non-gravitating form
//     (rho/kappa) chi_dd = -K_f chi + C u,   K_f chi = int grad w . (grad chi + chi grad ln rho)
// and the CMB/ICB coupling, fluid first:
//     a_f = invM_f (C u - K_f chi),   a_s = invM (pat w(t) - K_s u + C_w^T(-rho a_f)),
//     v <- v + dt a_s,  u <- u + dt v;   chi_v <- chi_v + dt a_f,  chi <- chi + dt chi_v
// (the leapfrog in kick-drift form, v the half-step velocity: in fp32 the two-level
// form u <- 2u - u_prev + dt^2 a loses the low frequencies over many steps).
// (C u)_i = sum over the interface points p at fluid node i of wn_p . u_{s(p)};
// C_w^T q puts wn_p q_p at the solid node s(p). With attenuation (n_sls > 0) K_s u
// is the memory-variable stiffness of globe_att.cu; anisotropic elements (n_ti > 0)
// add their dc = c - c_iso part, inside the stiffness kernels' pass when the driver gives
// the other elements after the list (else globe_ti.cu); with gravity (globe_grav.cu) K_s gains
// the non-symmetric Cowling operator G, the coupling the -rho g u_r term, and K_f the
// gravity term, the transpose form of the gl kernel with gl = -(-g/vp^2) r^; with
// rotation (globe_rot.cu) the solid kick gains the Coriolis term and K_f the memory
// arrays' term, which advance after the fluid force. The backward is the discrete
// adjoint of exactly these steps (derivation in sweep/sem/globe/cdriver.py).
#include "../../../core/device.h"
#include "../../../core/sem_input_core.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

#include "sem3d.h"
#include "globe_att.h"
#include "globe_ti.h"
#include "globe_ti_stress.cuh"
#include "globe_grav.h"
#include "globe_rot.h"
#include "globe_ocean.h"
#include "globe_illum.h"
#include "globe_record.h"
#include "kernels.cuh"
#include "../sem2d/kernels.cuh"

namespace sem3d {

namespace {

constexpr int TPB = 256;

inline int blocks(long n) { return static_cast<int>((n + TPB - 1) / TPB); }

// Fluid stiffness on the fluid elements, assembled into out (atomics):
//   transpose = 0:  out += K_f chi        = D^T[wJ invJ (grad chi + chi gl)]
//   transpose = 1:  out += K_f^T y        = D^T[wJ invJ grad y] + wJ (grad y . gl)
// gl (per fluid node) may be null: then both are the symmetric part only.
__global__ void globe_fluid_stiffness(
    const float* __restrict__ chi, const int* __restrict__ ibool,
    const float* __restrict__ D, const float* __restrict__ wJ,
    const float* __restrict__ ixx, const float* __restrict__ ixy, const float* __restrict__ ixz,
    const float* __restrict__ iex, const float* __restrict__ iey, const float* __restrict__ iez,
    const float* __restrict__ igx, const float* __restrict__ igy, const float* __restrict__ igz,
    const float* __restrict__ glx, const float* __restrict__ gly, const float* __restrict__ glz,
    int transpose, float* __restrict__ out, int ngll, int E, int e0)
{
    const int e = e0 + blockIdx.x;              // the elements [e0, e0 + gridDim.x)
    const int m = ngll * ngll * ngll, tid = threadIdx.x;
    if (e >= E || tid >= m) return;            // the launch is exactly m threads: block-uniform
    const int kx = tid % ngll, ky = (tid / ngll) % ngll, kz = tid / (ngll * ngll);
    const int off = e * m + tid;
    extern __shared__ float sh[];
    float* sc = sh; float* s1 = sh + m; float* s2 = sh + 2 * m; float* s3 = sh + 3 * m;
    const int g = ibool[off];
    const float c = chi[g];
    sc[tid] = c;
    __syncthreads();
    const int zy = (kz * ngll + ky) * ngll;
    float a = 0.f, b = 0.f, d = 0.f;
    for (int q = 0; q < ngll; ++q) {
        a += D[kx * ngll + q] * sc[zy + q];
        b += D[ky * ngll + q] * sc[(kz * ngll + q) * ngll + kx];
        d += D[kz * ngll + q] * sc[(q * ngll + ky) * ngll + kx];
    }
    const float Ixx = ixx[off], Ixy = ixy[off], Ixz = ixz[off];
    const float Iex = iex[off], Iey = iey[off], Iez = iez[off];
    const float Igx = igx[off], Igy = igy[off], Igz = igz[off];
    float gx = Ixx * a + Iex * b + Igx * d;
    float gy = Ixy * a + Iey * b + Igy * d;
    float gz = Ixz * a + Iez * b + Igz * d;
    float lx = 0.f, ly = 0.f, lz = 0.f;
    if (glx) { lx = glx[g]; ly = gly[g]; lz = glz[g]; }
    if (!transpose) { gx += c * lx; gy += c * ly; gz += c * lz; }
    const float w = wJ[off];
    s1[tid] = w * (Ixx * gx + Ixy * gy + Ixz * gz);
    s2[tid] = w * (Iex * gx + Iey * gy + Iez * gz);
    s3[tid] = w * (Igx * gx + Igy * gy + Igz * gz);
    __syncthreads();
    float r = 0.f;
    for (int q = 0; q < ngll; ++q)
        r += D[q * ngll + kx] * s1[zy + q]
           + D[q * ngll + ky] * s2[(kz * ngll + q) * ngll + kx]
           + D[q * ngll + kz] * s3[(q * ngll + ky) * ngll + kx];
    if (transpose) r += w * (gx * lx + gy * ly + gz * lz);
    atomicAdd(out + g, r);
}

// grad_gl += -gw wJ chi grad(y) at every element node (the gl term of K_f chi,
// differentiated and contracted with the adjoint y; gw the gradient sample's weight).
__global__ void globe_fluid_grad_gl(
    const float* __restrict__ chi, const float* __restrict__ y, const int* __restrict__ ibool,
    const float* __restrict__ D, const float* __restrict__ wJ,
    const float* __restrict__ ixx, const float* __restrict__ ixy, const float* __restrict__ ixz,
    const float* __restrict__ iex, const float* __restrict__ iey, const float* __restrict__ iez,
    const float* __restrict__ igx, const float* __restrict__ igy, const float* __restrict__ igz,
    float gw, float* __restrict__ ggx, float* __restrict__ ggy, float* __restrict__ ggz, int ngll,
    int E, int e0)
{
    const int e = e0 + blockIdx.x;
    const int m = ngll * ngll * ngll, tid = threadIdx.x;
    if (e >= E || tid >= m) return;
    const int kx = tid % ngll, ky = (tid / ngll) % ngll, kz = tid / (ngll * ngll);
    const int off = e * m + tid;
    extern __shared__ float sh[];
    const int g = ibool[off];
    sh[tid] = y[g];
    __syncthreads();
    const int zy = (kz * ngll + ky) * ngll;
    float a = 0.f, b = 0.f, d = 0.f;
    for (int q = 0; q < ngll; ++q) {
        a += D[kx * ngll + q] * sh[zy + q];
        b += D[ky * ngll + q] * sh[(kz * ngll + q) * ngll + kx];
        d += D[kz * ngll + q] * sh[(q * ngll + ky) * ngll + kx];
    }
    const float gx = ixx[off] * a + iex[off] * b + igx[off] * d;
    const float gy = ixy[off] * a + iey[off] * b + igy[off] * d;
    const float gz = ixz[off] * a + iez[off] * b + igz[off] * d;
    const float cw = -gw * wJ[off] * chi[g];
    atomicAdd(ggx + g, cw * gx);
    atomicAdd(ggy + g, cw * gy);
    atomicAdd(ggz + g, cw * gz);
}

// out_f[f(p)] += c * wn_p . u[s(p)]
__global__ void globe_couple_to_fluid(
    const float* __restrict__ ux, const float* __restrict__ uy, const float* __restrict__ uz,
    const long* __restrict__ is, const long* __restrict__ if_,
    const float* __restrict__ wnx, const float* __restrict__ wny, const float* __restrict__ wnz,
    float c, float* __restrict__ out_f, int n)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    const long s = is[p];
    atomicAdd(out_f + if_[p], c * (wnx[p] * ux[s] + wny[p] * uy[s] + wnz[p] * uz[s]));
}

// K[s(p)] += c * rho_p * af[f(p)] * wn_p   (rho null: 1)
__global__ void globe_couple_to_solid(
    const float* __restrict__ af, const long* __restrict__ is, const long* __restrict__ if_,
    const float* __restrict__ wnx, const float* __restrict__ wny, const float* __restrict__ wnz,
    const float* __restrict__ rho, float c,
    float* __restrict__ Kx, float* __restrict__ Ky, float* __restrict__ Kz, int n)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    const float v = c * (rho ? rho[p] : 1.f) * af[if_[p]];
    const long s = is[p];
    atomicAdd(Kx + s, v * wnx[p]);
    atomicAdd(Ky + s, v * wny[p]);
    atomicAdd(Kz + s, v * wnz[p]);
}

// a_f = -invM_f * Kf (Kf holds K_f chi - C u); with chi non-null, also the update
// chi_v += dt a_f, chi += dt chi_v
__global__ void globe_fluid_update(
    float* __restrict__ chi, float* __restrict__ chi_v, const float* __restrict__ Kf,
    const float* __restrict__ inv_M, float dt, float* __restrict__ af, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = -inv_M[i] * Kf[i];
    af[i] = a;
    if (chi) {
        const float v = chi_v[i] + dt * a;
        chi_v[i] = v;
        chi[i] += dt * v;
    }
}

// v += dt invM (pat w[n] - K), u += dt v (in place)
__global__ void globe_solid_update(
    float* __restrict__ u, float* __restrict__ v, const float* __restrict__ K,
    const float* __restrict__ pat, const float* __restrict__ inv_M,
    const float* __restrict__ wav, int n, float dt, int ng)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ng) return;
    const float a = inv_M[i] * (pat[i] * wav[n] - K[i]);
    const float vv = v[i] + dt * a;
    v[i] = vv;
    u[i] += dt * vv;
}

// the adjoint kick: P += dt2 l (P = dt x the adjoint of the half-step velocity);
// r = invM P (invM null: r = P; r null: none)
__global__ void globe_adj_kick(const float* __restrict__ l, float* __restrict__ P,
                               const float* __restrict__ inv_M, float dt2,
                               float* __restrict__ r, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float p = P[i] + dt2 * l[i];
    P[i] = p;
    if (r) r[i] = inv_M ? inv_M[i] * p : p;
}

// adjoint coupling: qbar_p = wn_p . rs[s(p)];  afb[f(p)] -= rho_p qbar_p;
// grad_rho_p += gw (-af[f(p)] + mgw_p wn_p . u[s(p)]) qbar_p  (the second term: gravity,
// mgw null without it; gw the gradient sample's weight, 0 on a step without one)
__global__ void globe_couple_adjoint(
    const float* __restrict__ rsx, const float* __restrict__ rsy, const float* __restrict__ rsz,
    const long* __restrict__ is, const long* __restrict__ if_,
    const float* __restrict__ wnx, const float* __restrict__ wny, const float* __restrict__ wnz,
    const float* __restrict__ rho, const float* __restrict__ af,
    float* __restrict__ afb, float* __restrict__ grad_rho, float gw,
    const float* __restrict__ mgw, const float* __restrict__ ux, const float* __restrict__ uy,
    const float* __restrict__ uz, int n)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    const long s = is[p], f = if_[p];
    const float qb = wnx[p] * rsx[s] + wny[p] * rsy[s] + wnz[p] * rsz[s];
    atomicAdd(afb + f, -rho[p] * qb);
    if (gw == 0.f) return;
    float pr = -af[f];
    if (mgw) pr += mgw[p] * (wnx[p] * ux[s] + wny[p] * uy[s] + wnz[p] * uz[s]);
    grad_rho[p] += gw * pr * qb;
}

// grad_invM += dt2 sum_c l_c (pat_c w[k] - K_c)
__global__ void globe_grad_inv_M(
    const float* __restrict__ lx, const float* __restrict__ ly, const float* __restrict__ lz,
    const float* __restrict__ px, const float* __restrict__ py, const float* __restrict__ pz,
    const float* __restrict__ Kx, const float* __restrict__ Ky, const float* __restrict__ Kz,
    const float* __restrict__ wav, int k, float dt2, float* __restrict__ gM, int ng)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ng) return;
    const float w = wav[k];
    gM[i] += dt2 * (lx[i] * (px[i] * w - Kx[i]) + ly[i] * (py[i] * w - Ky[i])
                    + lz[i] * (pz[i] * w - Kz[i]));
}

// grad_w[k] += sum_i (px rsx + py rsy + pz rsz)
__global__ void globe_grad_wavelet(
    const float* __restrict__ px, const float* __restrict__ py, const float* __restrict__ pz,
    const float* __restrict__ rsx, const float* __restrict__ rsy, const float* __restrict__ rsz,
    int k, float* __restrict__ gW, int ng)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = 0.f;
    if (i < ng) v = px[i] * rsx[i] + py[i] * rsy[i] + pz[i] * rsz[i];
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    __shared__ float s[TPB / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) s[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = lane < (TPB / 32) ? s[lane] : 0.f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) atomicAdd(gW + k, v);
    }
}

// grad_pat[i] += w^k rs[i] for the three components (the load of step k is pat w^k): run
// only when the caller asks for the patterns' gradient
__global__ void globe_grad_pattern(
    const float* __restrict__ rsx, const float* __restrict__ rsy, const float* __restrict__ rsz,
    const float* __restrict__ wav, int k, float* __restrict__ gpx, float* __restrict__ gpy,
    float* __restrict__ gpz, int ng)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ng) return;
    const float w = wav[k];
    gpx[i] += w * rsx[i];
    gpy[i] += w * rsy[i];
    gpz[i] += w * rsz[i];
}

// the adjoint drift: l -= K
__global__ void globe_adj_drift(float* __restrict__ l, const float* __restrict__ K, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) l[i] -= K[i];
}

// grad_finvM += gw afb * (-Kf)   (Kf holds -r_f; gw the gradient sample's weight)
__global__ void globe_grad_f_inv_M(const float* __restrict__ afb, const float* __restrict__ Kf,
                                   float gw, float* __restrict__ g, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) g[i] -= gw * afb[i] * Kf[i];
}

// grad (lam2mu, lam, mu) += sign x the deformed elastic imaging of u with the adjoint y,
// as sem3d_elastic_imaging_deformed but with the weight multiplied into grad u first: on
// a whole-Earth mesh w|J| is ~1e16 and the product grad u * grad y alone is below fp32's
// normal range (the kernels flush it to zero), while (w grad u) * grad y is not. Over
// the elements [e0, e0 + gridDim.x) (list null), else list[l0 + blockIdx.x]; TI: the list
// is the anisotropic one and the block's slot l0 + blockIdx.x takes grad dc += sign w
// e(u) (x) e(y) too, symmetrised (globe_ti_delta_imaging's, without its second gather
// and gradients). (sign = -1 with y = rs is y = -rs to the bit: every product and sum
// only changes sign.)
template <bool TI>
__global__ void globe_elastic_imaging(
    const float* __restrict__ ux, const float* __restrict__ uy, const float* __restrict__ uz,
    const float* __restrict__ yx, const float* __restrict__ yy, const float* __restrict__ yz,
    const int* __restrict__ ibool, const float* __restrict__ D, const float* __restrict__ wJ,
    const float* __restrict__ ixx, const float* __restrict__ ixy, const float* __restrict__ ixz,
    const float* __restrict__ iex, const float* __restrict__ iey, const float* __restrict__ iez,
    const float* __restrict__ igx, const float* __restrict__ igy, const float* __restrict__ igz,
    float* __restrict__ gL2m, float* __restrict__ gLam, float* __restrict__ gMu, int ngll, int E,
    int e0, float sign, const int* __restrict__ list, int l0, float* __restrict__ gdc, int Et)
{
    const int e = list ? list[l0 + blockIdx.x] : e0 + blockIdx.x;
    const int m = ngll * ngll * ngll, tid = threadIdx.x;
    if (e >= E || tid >= m) return;
    const int kx = tid % ngll, ky = (tid / ngll) % ngll, kz = tid / (ngll * ngll);
    const int off = e * m + tid;
    extern __shared__ float sh[];
    float* s[6] = {sh, sh + m, sh + 2 * m, sh + 3 * m, sh + 4 * m, sh + 5 * m};
    const int g = ibool[off];
    s[0][tid] = ux[g]; s[1][tid] = uy[g]; s[2][tid] = uz[g];
    s[3][tid] = yx[g]; s[4][tid] = yy[g]; s[5][tid] = yz[g];
    __syncthreads();
    const int zy = (kz * ngll + ky) * ngll;
    float rxi[6], ret[6], rga[6];
    for (int j = 0; j < 6; ++j) { rxi[j] = 0.f; ret[j] = 0.f; rga[j] = 0.f; }
    for (int q = 0; q < ngll; ++q) {
        const float Dx = D[kx * ngll + q], Dy = D[ky * ngll + q], Dz = D[kz * ngll + q];
        const int iy = (kz * ngll + q) * ngll + kx, iz = (q * ngll + ky) * ngll + kx;
        for (int j = 0; j < 6; ++j) {
            rxi[j] += Dx * s[j][zy + q]; ret[j] += Dy * s[j][iy]; rga[j] += Dz * s[j][iz];
        }
    }
    const float Ixx = ixx[off], Ixy = ixy[off], Ixz = ixz[off];
    const float Iex = iex[off], Iey = iey[off], Iez = iez[off];
    const float Igx = igx[off], Igy = igy[off], Igz = igz[off];
    const float w = wJ[off];
    float gd[6][3];
    for (int j = 0; j < 6; ++j) {
        const float sc = j < 3 ? w : 1.f;          // w into grad u first
        gd[j][0] = sc * (Ixx * rxi[j] + Iex * ret[j] + Igx * rga[j]);
        gd[j][1] = sc * (Ixy * rxi[j] + Iey * ret[j] + Igy * rga[j]);
        gd[j][2] = sc * (Ixz * rxi[j] + Iez * ret[j] + Igz * rga[j]);
    }
    #define GU(p, a) gd[(p)][(a)]
    #define GY(p, a) gd[3 + (p)][(a)]
    gL2m[off] += sign * (GU(0, 0) * GY(0, 0) + GU(1, 1) * GY(1, 1) + GU(2, 2) * GY(2, 2));
    gLam[off] += sign * ((GU(1, 1) + GU(2, 2)) * GY(0, 0) + (GU(0, 0) + GU(2, 2)) * GY(1, 1)
                         + (GU(0, 0) + GU(1, 1)) * GY(2, 2));
    gMu[off] += sign * ((GU(0, 1) + GU(1, 0)) * (GY(0, 1) + GY(1, 0))
                        + (GU(0, 2) + GU(2, 0)) * (GY(0, 2) + GY(2, 0))
                        + (GU(1, 2) + GU(2, 1)) * (GY(1, 2) + GY(2, 1)));
    if (TI) {       // the Voigt strains (w e(u): GU carries w) and the 21 products
        const float eu[6] = {GU(0, 0), GU(1, 1), GU(2, 2), GU(1, 2) + GU(2, 1),
                             GU(0, 2) + GU(2, 0), GU(0, 1) + GU(1, 0)};
        const float ey[6] = {GY(0, 0), GY(1, 1), GY(2, 2), GY(1, 2) + GY(2, 1),
                             GY(0, 2) + GY(2, 0), GY(0, 1) + GY(1, 0)};
        const long Tm = static_cast<long>(Et) * m;
        float* gc = gdc + static_cast<long>(l0 + blockIdx.x) * m + tid;
#pragma unroll
        for (int i = 0; i < 6; ++i)
#pragma unroll
            for (int j = i; j < 6; ++j) {
                const float v = (i == j) ? eu[i] * ey[i] : eu[i] * ey[j] + eu[j] * ey[i];
                gc[globe_ti_cij(i, j) * Tm] += sign * v;
            }
    }
    #undef GU
    #undef GY
}

template <class In>
struct GlobeArgs {
    int E, ng, ngll, m, nrec, nt, Ef, nf, np;
    float dt, dt2;
    const int* ibool; const float* D; const float* wJ; const float* I[9];
    const float *lam, *mu, *l2m, *inv_M, *pat[3], *wav;
    const long* rec_G; const float* rec_W;
    const int* f_ibool; const float* f_wJ; const float* F[9];
    const float *f_inv_M, *gl[3];
    const long *is, *if_; const float *wn[3], *rho;
    GlobeAttLaunch att;                              // att.L == 0: elastic
    GlobeTiLaunch ti;                                // ti.Et == 0: isotropic
    GlobeGravLaunch grav;                            // grav.on == 0: no gravity
    GlobeRotLaunch rot;                              // rot.on == 0: no rotation
    GlobeOceanLaunch ocean;                          // ocean.np == 0: no ocean load
    double two_omega;                                // 2 Omega (rad/s)
    // a decomposed part's outer elements (those touching a node another part holds),
    // first in its tables: solid [0, eo), fluid [0, fo), anisotropic list [0, to); its
    // inner solid elements split at em (the list at tm) between the two exchanges
    int eo, fo, to, em, tm;
    explicit GlobeArgs(const In& in) {
        E = in.n_elements; ng = in.n_global; ngll = in.ngll; m = ngll * ngll * ngll;
        eo = in.dd_e_outer; fo = in.dd_f_outer; to = in.dd_ti_outer;
        em = in.dd_e_split; tm = in.dd_ti_split;
        nrec = in.n_rec; nt = in.nt; Ef = in.f_n_elements; nf = in.f_n_global; np = in.n_ifc;
        dt = static_cast<float>(in.dt);
        dt2 = static_cast<float>(in.dt * in.dt);
        dt_d = in.dt;
        ibool = in.ibool.template data_ptr<int32_t>(); D = in.D.template data_ptr<float>();
        wJ = in.wJ.template data_ptr<float>();
        const decltype(in.ixx)* im[9] = {&in.ixx, &in.ixy, &in.ixz, &in.iex, &in.iey, &in.iez,
                                         &in.igx, &in.igy, &in.igz};
        for (int j = 0; j < 9; ++j) I[j] = im[j]->template data_ptr<float>();
        lam = in.lam.template data_ptr<float>(); mu = in.mu.template data_ptr<float>();
        l2m = in.lam2mu.template data_ptr<float>(); inv_M = in.inv_M.template data_ptr<float>();
        pat[0] = in.pat_x.template data_ptr<float>(); pat[1] = in.pat_y.template data_ptr<float>();
        pat[2] = in.pat_z.template data_ptr<float>(); wav = in.wavelet.template data_ptr<float>();
        rec_G = nrec > 0 ? in.rec_G.template data_ptr<int64_t>() : nullptr;
        rec_W = nrec > 0 ? in.rec_W.template data_ptr<float>() : nullptr;
        f_ibool = Ef > 0 ? in.f_ibool.template data_ptr<int32_t>() : nullptr;
        f_wJ = Ef > 0 ? in.f_wJ.template data_ptr<float>() : nullptr;
        const decltype(in.fxx)* fm[9] = {&in.fxx, &in.fxy, &in.fxz, &in.fex, &in.fey, &in.fez,
                                         &in.fgx, &in.fgy, &in.fgz};
        for (int j = 0; j < 9; ++j) F[j] = Ef > 0 ? fm[j]->template data_ptr<float>() : nullptr;
        f_inv_M = nf > 0 ? in.f_inv_M.template data_ptr<float>() : nullptr;
        const bool has_gl = in.glx.numel() > 0;
        gl[0] = has_gl ? in.glx.template data_ptr<float>() : nullptr;
        gl[1] = has_gl ? in.gly.template data_ptr<float>() : nullptr;
        gl[2] = has_gl ? in.glz.template data_ptr<float>() : nullptr;
        is = np > 0 ? in.ifc_s.template data_ptr<int64_t>() : nullptr;
        if_ = np > 0 ? in.ifc_f.template data_ptr<int64_t>() : nullptr;
        wn[0] = np > 0 ? in.ifc_wnx.template data_ptr<float>() : nullptr;
        wn[1] = np > 0 ? in.ifc_wny.template data_ptr<float>() : nullptr;
        wn[2] = np > 0 ? in.ifc_wnz.template data_ptr<float>() : nullptr;
        rho = np > 0 ? in.ifc_rho.template data_ptr<float>() : nullptr;
        att.E = E; att.m = m; att.ngll = ngll; att.L = in.n_sls;
        att.ibool = ibool; att.D = D; att.wJ = wJ;
        for (int j = 0; j < 9; ++j) att.I[j] = I[j];
        att.lam = lam; att.mu = mu; att.l2m = l2m;
        const bool has_att = in.n_sls > 0;
        att.c = has_att ? in.att_c.template data_ptr<float>() : nullptr;
        att.alpha = has_att ? in.att_alpha.template data_ptr<float>() : nullptr;
        att.beta = has_att ? in.att_beta.template data_ptr<float>() : nullptr;
        att.gamma = has_att ? in.att_gamma.template data_ptr<float>() : nullptr;
        ti.Et = in.n_ti; ti.m = m; ti.ngll = ngll;
        ti.elist = in.n_ti > 0 ? in.ti_elements.template data_ptr<int32_t>() : nullptr;
        // the other solid elements after the list (ti_elements n_elements long): the
        // stiffness kernels fold dc : eps into their pass (else the delta kernel runs)
        ti.iso = (in.n_ti > 0 && in.ti_elements.numel() == static_cast<int64_t>(E))
                     ? ti.elist + in.n_ti : nullptr;
        ti.ibool = ibool; ti.D = D; ti.wJ = wJ;
        for (int j = 0; j < 9; ++j) ti.I[j] = I[j];
        ti.dc = in.n_ti > 0 ? in.ti_dc.template data_ptr<float>() : nullptr;
        grav.on = in.gravity; grav.E = E; grav.m = m; grav.ngll = ngll; grav.ng = ng;
        grav.np = np; grav.ibool = ibool; grav.D = D; grav.wJ = wJ;
        for (int j = 0; j < 9; ++j) grav.I[j] = I[j];
        const float* gg = in.gravity ? in.grav_g.template data_ptr<float>() : nullptr;
        grav.gx = gg; grav.gy = gg ? gg + ng : nullptr; grav.gz = gg ? gg + 2L * ng : nullptr;
        grav.H = in.gravity ? in.grav_H.template data_ptr<float>() : nullptr;
        grav.is = is; grav.wn[0] = wn[0]; grav.wn[1] = wn[1]; grav.wn[2] = wn[2];
        grav.rho = rho;
        grav.mgw = (in.gravity && np > 0) ? in.grav_mgw.template data_ptr<float>() : nullptr;
        two_omega = in.rot_two_omega;
        rot.on = two_omega != 0.0; rot.Ef = Ef; rot.m = m; rot.ngll = ngll;
        rot.f_ibool = f_ibool; rot.D = D; rot.f_wJ = f_wJ;
        for (int j = 0; j < 9; ++j) rot.F[j] = F[j];
        rot.glx = in.gravity ? gl[0] : nullptr;      // the gravity term sees grad chi + u
        rot.gly = in.gravity ? gl[1] : nullptr;
        ocean.np = in.n_ocean;
        const bool oc = in.n_ocean > 0;
        ocean.nodes = oc ? in.ocean_nodes.template data_ptr<int64_t>() : nullptr;
        ocean.nx = oc ? in.ocean_nx.template data_ptr<float>() : nullptr;
        ocean.ny = oc ? in.ocean_ny.template data_ptr<float>() : nullptr;
        ocean.nz = oc ? in.ocean_nz.template data_ptr<float>() : nullptr;
        ocean.rmo = oc ? in.ocean_rmo.template data_ptr<float>() : nullptr;
    }
    // the rotation's phase of step n: cos, sin of 2 Omega n dt, and 2 Omega dt
    void phase(int n, float& c, float& s, float& f) const {
        const double th = two_omega * dt_d * static_cast<double>(n);
        c = static_cast<float>(std::cos(th)); s = static_cast<float>(std::sin(th));
        f = static_cast<float>(two_omega * dt_d);
    }
    double dt_d = 0.0;
};

// K += K_s u over the solid elements [e0, e1) and the anisotropic list entries [t0, t1)
// (the anisotropic elements of [e0, e1); K not zeroed); with the memory variables R /
// e_prev given (attenuation) the stress subtracts R and the step's memory update runs
// (K_U u - D^T sum R, globe_att.cu)
template <class A>
void solid_stiffness_range(const A& a, const float* ux, const float* uy, const float* uz,
                           float* Kx, float* Ky, float* Kz, cudaStream_t st, float* R,
                           float* eprev, int transpose, int e0, int e1, int t0, int t1)
{
    // gravity rides in the stiffness kernel's pass (one gather, gradient and scatter), and
    // so does the anisotropic elements' dc : eps when the driver gave the isotropic list
    SWEEP_CHECK(!(R && transpose), "sem3d globe: the memory-variable stiffness is forward only");
    const GlobeTiLaunch* ti = (a.ti.Et > 0 && a.ti.iso) ? &a.ti : nullptr;
    if (e1 > e0) {
        if (R) {
            globe_att_stiffness_launch(a.att, ux, uy, uz, R, eprev, Kx, Ky, Kz, st,
                                       a.grav.on ? &a.grav : nullptr, e0, e1, ti, t0, t1);
        } else if (a.grav.on || ti) {
            globe_elastic_launch(a.grav, ti, a.lam, a.mu, a.l2m, ux, uy, uz, transpose, Kx, Ky,
                                 Kz, st, e0, e1, t0, t1);
        } else {    // the shared kernel, on its element tables from element e0 on
            const size_t shm = static_cast<size_t>(12 * a.m) * sizeof(float);
            const long o = static_cast<long>(e0) * a.m;
            const int n = e1 - e0;
            SEM3D_LAUNCH_SLAB(false, sem3d_elastic_stiffness_deformed, dim3(n, 1), a.m, shm, st,
                ux, uy, uz, a.ibool + o, a.D, a.lam + o, a.mu + o, a.l2m + o, a.wJ + o,
                a.I[0] + o, a.I[1] + o, a.I[2] + o, a.I[3] + o, a.I[4] + o, a.I[5] + o,
                a.I[6] + o, a.I[7] + o, a.I[8] + o, 0.f, 0.f, Kx, Ky, Kz, a.ngll, n,
                static_cast<long>(a.ng));
        }
    }
    if (!ti) globe_ti_stiffness_launch(a.ti, ux, uy, uz, Kx, Ky, Kz, st, t0, t1);  // no-op w/o TI
}

// K = K_s u over every element (see solid_stiffness_range)
template <class A>
void solid_stiffness(const A& a, const float* ux, const float* uy, const float* uz,
                     float* Kx, float* Ky, float* Kz, cudaStream_t st,
                     float* R = nullptr, float* eprev = nullptr, int transpose = 0)
{
    const size_t b = static_cast<size_t>(a.ng) * sizeof(float);
    cudaMemsetAsync(Kx, 0, b, st); cudaMemsetAsync(Ky, 0, b, st); cudaMemsetAsync(Kz, 0, b, st);
    solid_stiffness_range(a, ux, uy, uz, Kx, Ky, Kz, st, R, eprev, transpose, 0, a.E, 0, a.ti.Et);
}

// Kf += K_f chi (transpose 0) or K_f^T chi (1) over the fluid elements [e0, e1); with
// gravity gl holds -(-g/vp^2) r^ and the gravity term is the gl term's transpose form:
// the kernel's transpose flag is flipped
template <class A>
void fluid_stiffness_range(const A& a, const float* chi, int transpose, float* Kf,
                           cudaStream_t st, int e0, int e1)
{
    if (e1 <= e0) return;
    const int tr = a.grav.on ? 1 - transpose : transpose;
    globe_fluid_stiffness<<<e1 - e0, a.m, static_cast<size_t>(4 * a.m) * sizeof(float), st>>>(
        chi, a.f_ibool, a.D, a.f_wJ, a.F[0], a.F[1], a.F[2], a.F[3], a.F[4], a.F[5],
        a.F[6], a.F[7], a.F[8], a.gl[0], a.gl[1], a.gl[2], tr, Kf, a.ngll, a.Ef, e0);
}

// Kf = K_f chi (or K_f^T) over every fluid element
template <class A>
void fluid_stiffness(const A& a, const float* chi, int transpose, float* Kf, cudaStream_t st)
{
    cudaMemsetAsync(Kf, 0, static_cast<size_t>(a.nf) * sizeof(float), st);
    fluid_stiffness_range(a, chi, transpose, Kf, st, 0, a.Ef);
}

// the outer ranges of a decomposed part are within its tables
template <class A>
void check_outer(const A& a)
{
    SWEEP_CHECK(0 <= a.eo && a.eo <= a.em && a.em <= a.E && 0 <= a.fo && a.fo <= a.Ef
                && 0 <= a.to && a.to <= a.tm && a.tm <= a.ti.Et,
                "sem3d globe: the dd element ranges (dd_e_outer <= dd_e_split <= n_elements, "
                "dd_f_outer, dd_ti_outer <= dd_ti_split <= n_ti) are outside the tables");
}

} // namespace

void globe_forward(const Sem3dGlobeForwardInputCore& in)
{
    sweep::DeviceGuard guard(in.ux.device_index());
    cudaStream_t st = sweep::current_stream();
    const GlobeArgs<Sem3dGlobeForwardInputCore> a(in);
    SWEEP_CHECK(in.batch == 1, "sem3d globe runs batch=1");
    const int t0 = in.t0, t1 = in.t1 > 0 ? in.t1 : a.nt;
    SWEEP_CHECK(0 <= t0 && t0 < t1 && t1 <= a.nt, "sem3d globe: bad step range");
    float* u[3] = {in.ux.data_ptr<float>(), in.uy.data_ptr<float>(), in.uz.data_ptr<float>()};
    float* vel[3] = {in.vx.data_ptr<float>(), in.vy.data_ptr<float>(), in.vz.data_ptr<float>()};
    float* K[3] = {in.Kx.data_ptr<float>(), in.Ky.data_ptr<float>(), in.Kz.data_ptr<float>()};
    float* chi = a.nf > 0 ? in.chi.data_ptr<float>() : nullptr;
    float* chiv = a.nf > 0 ? in.chi_v.data_ptr<float>() : nullptr;
    float* Kf = a.nf > 0 ? in.Kf.data_ptr<float>() : nullptr;
    float* af = a.nf > 0 ? in.af.data_ptr<float>() : nullptr;
    float* seis[3] = {nullptr, nullptr, nullptr};
    if (a.nrec > 0) {
        seis[0] = in.seis_x.data_ptr<float>(); seis[1] = in.seis_y.data_ptr<float>();
        seis[2] = in.seis_z.data_ptr<float>();
    }
    const bool save = in.save_ux.numel() > 0;
    float* sv[3] = {save ? in.save_ux.data_ptr<float>() : nullptr,
                    save ? in.save_uy.data_ptr<float>() : nullptr,
                    save ? in.save_uz.data_ptr<float>() : nullptr};
    float* svc = (save && a.nf > 0) ? in.save_chi.data_ptr<float>() : nullptr;
    const size_t ngb = static_cast<size_t>(a.ng) * sizeof(float);
    const size_t nfb = static_cast<size_t>(a.nf) * sizeof(float);
    // attenuation: the memory variables R (L, 5, E, m) and the previous deviatoric
    // strain e (5, E, m) carried in and out; the tape also takes each step's force
    const bool att = a.att.L > 0;
    float* R = att ? in.att_R.data_ptr<float>() : nullptr;
    float* ep = att ? in.att_e.data_ptr<float>() : nullptr;
    // the tape also takes each step's force when the driver gave it room (always with a
    // tape): the backward then reads it instead of evaluating the stiffness once more
    const bool saveK = save && in.save_Kx.numel() > 0;
    float* svK[3] = {saveK ? in.save_Kx.data_ptr<float>() : nullptr,
                     saveK ? in.save_Ky.data_ptr<float>() : nullptr,
                     saveK ? in.save_Kz.data_ptr<float>() : nullptr};
    // rotation: the fluid's memory arrays A, B (E_f, m) carried in and out. The tape keeps
    // each step's fluid force when the driver gave it room: with rotation (it holds the
    // arrays' term) and on a part of a decomposed Earth (another part completes it)
    const bool rot = a.rot.on;
    float* rA = (rot && a.Ef > 0) ? in.rot_A.data_ptr<float>() : nullptr;
    float* rB = (rot && a.Ef > 0) ? in.rot_B.data_ptr<float>() : nullptr;
    float* svKf = (save && a.nf > 0 && in.save_Kf.numel() > 0) ? in.save_Kf.data_ptr<float>()
                                                                : nullptr;
    const float tw = static_cast<float>(a.two_omega);
    // ocean load: the acceleration is formed in K (Coriolis included), corrected at the
    // surface nodes, then the kick; the tape keeps each step's normal force / mass
    const bool ocean = a.ocean.np > 0;
    float* svOc = (save && ocean) ? in.save_ocean_fnc.data_ptr<float>() : nullptr;
    // the source illumination (sweep.sem.globe.illumination): empty = off, and then the
    // update kernels below are the ones they always were; on, the kick runs as
    // globe_illum.cu's copy of its variant, which adds |a^n|^2 to the accumulator
    double* illum = in.illum.numel() > 0 ? in.illum.data_ptr<double>() : nullptr;
    SWEEP_CHECK(!illum || in.illum.numel() == static_cast<int64_t>(a.ng),
                "sem3d globe: illum must be (n_global,) float64 or empty");

    // the tape takes u^n, chi^n
    auto tape_state = [&](int n) {
        if (!save) return;
        const size_t row = static_cast<size_t>(n - t0);
        for (int c = 0; c < 3; ++c)
            cudaMemcpyAsync(sv[c] + row * a.ng, u[c], ngb, cudaMemcpyDeviceToDevice, st);
        if (svc) cudaMemcpyAsync(svc + row * a.nf, chi, nfb, cudaMemcpyDeviceToDevice, st);
    };
    // Kf += K_f chi (+ the rotation's term; A, B step from grad chi, before chi moves)
    // over the fluid elements [f0, f1), from chi^n
    auto fluid_force = [&](int n, int f0, int f1) {
        float rc = 1.f, rs = 0.f, rf = 0.f;
        if (rot) a.phase(n, rc, rs, rf);
        fluid_stiffness_range(a, chi, 0, Kf, st, f0, f1);
        if (rA) globe_rot_fluid_launch(a.rot, chi, rA, rB, rc, rs, rf, Kf, st, f0, f1);
    };
    // Kf -= C u^n
    auto couple_to_fluid = [&]() {
        if (a.np > 0)
            globe_couple_to_fluid<<<blocks(a.np), TPB, 0, st>>>(
                u[0], u[1], u[2], a.is, a.if_, a.wn[0], a.wn[1], a.wn[2], -1.f, Kf, a.np);
    };
    // a_f = -invM_f Kf and the chi update (the tape takes Kf first)
    auto fluid_update = [&](int n) {
        const size_t row = static_cast<size_t>(n - t0);
        if (svKf) cudaMemcpyAsync(svKf + row * a.nf, Kf, nfb, cudaMemcpyDeviceToDevice, st);
        globe_fluid_update<<<blocks(a.nf), TPB, 0, st>>>(chi, chiv, Kf, a.f_inv_M, a.dt, af, a.nf);
    };
    // K += K_s u^n (+ gravity, attenuation) over the solid elements [e0, e1), the
    // anisotropic list's [l0, l1)
    auto solid_force = [&](int e0, int e1, int l0, int l1) {
        solid_stiffness_range(a, u[0], u[1], u[2], K[0], K[1], K[2], st, R, ep, 0, e0, e1, l0, l1);
    };
    // K -= C_w^T(-rho a_f) (+ the gravity coupling)
    auto couple_to_solid = [&]() {
        if (a.np > 0) {
            globe_couple_to_solid<<<blocks(a.np), TPB, 0, st>>>(
                af, a.is, a.if_, a.wn[0], a.wn[1], a.wn[2], a.rho, 1.f, K[0], K[1], K[2], a.np);
            globe_grav_couple_launch(a.grav, u[0], u[1], u[2], K[0], K[1], K[2], st);
        }
    };
    auto zero_K = [&]() {
        for (int c = 0; c < 3; ++c) cudaMemsetAsync(K[c], 0, ngb, st);
    };
    // one step's fluid force: Kf = K_f chi - C u (+ rotation), from u^n, chi^n
    auto fluid_phase = [&](int n) {
        tape_state(n);
        if (a.nf == 0) return;
        cudaMemsetAsync(Kf, 0, nfb, st);
        fluid_force(n, 0, a.Ef);
        couple_to_fluid();
    };
    // a_f = -invM_f Kf and the chi update; K = K_s u - C_w^T(-rho a_f) (+ gravity)
    auto solid_phase = [&](int n) {
        if (a.nf > 0) fluid_update(n);
        zero_K();
        solid_force(0, a.E, 0, a.ti.Et);
        couple_to_solid();
    };
    // a decomposed part's step (dd_phase; the outer elements first in its tables, the
    // inner solid ones split at em):
    // 1 the tape; Kf over the outer fluid elements, the coupling -- its shared nodes
    //   complete, Kf's shares are sent;
    // 2 Kf over the inner fluid elements, K over the solid elements [0, em) (none of it
    //   touches a shared node of Kf: it runs while the shares travel);
    // 3 (Kf summed) the fluid update and the coupling into K -- its shared nodes complete,
    //   K's shares are sent;
    // 4 K over the solid elements [em, E) (inner);
    // 5 (K summed) the update and the record; 6 is 5 and then 1 of the next step
    auto dd_fluid_outer = [&](int n) {
        tape_state(n);
        if (a.nf == 0) return;
        cudaMemsetAsync(Kf, 0, nfb, st);
        fluid_force(n, 0, a.fo);
        couple_to_fluid();
    };
    auto dd_fluid_inner = [&](int n) {
        if (a.nf > 0) fluid_force(n, a.fo, a.Ef);
        zero_K();
        solid_force(0, a.em, 0, a.tm);
    };
    auto dd_couple = [&](int n) {
        if (a.nf > 0) fluid_update(n);
        couple_to_solid();
    };
    auto dd_solid_inner = [&](int) { solid_force(a.em, a.E, a.tm, a.ti.Et); };
    // the solid's acceleration (Coriolis, ocean), the kick-drift, the record
    auto update_phase = [&](int n) {
        const size_t row = static_cast<size_t>(n - t0);
        if (saveK)
            for (int c = 0; c < 3; ++c)
                cudaMemcpyAsync(svK[c] + row * a.ng, K[c], ngb, cudaMemcpyDeviceToDevice, st);
        if (ocean) {
            globe_accel_inplace_launch(K, rot ? vel : nullptr, a.pat, a.inv_M, a.wav, n, tw,
                                       a.ng, st);
            globe_ocean_forward_launch(a.ocean, K, a.inv_M,
                                       svOc ? svOc + row * a.ocean.np : nullptr, st);
            if (illum)
                globe_illum_kick_drift_launch(u, vel, K, a.dt, a.ng, illum, st);
            else
                globe_kick_drift_launch(u, vel, K, a.dt, a.ng, st);
        } else if (rot) {
            if (illum)
                globe_illum_solid_update_rot_launch(u, vel, K, a.pat, a.inv_M, a.wav, n, a.dt,
                                                    tw, a.ng, illum, st);
            else
                globe_solid_update_rot_launch(u, vel, K, a.pat, a.inv_M, a.wav, n, a.dt, tw,
                                              a.ng, st);
        } else if (illum)
            globe_illum_solid_update_launch(u, vel, K, a.pat, a.inv_M, a.wav, n, a.dt, a.ng,
                                            illum, st);
        else
            for (int c = 0; c < 3; ++c)
                globe_solid_update<<<blocks(a.ng), TPB, 0, st>>>(u[c], vel[c], K[c], a.pat[c],
                                                                a.inv_M, a.wav, n, a.dt, a.ng);
        if (a.nrec > 0)
            globe_record3_launch(u, a.rec_G, a.rec_W, seis, n, a.nt, a.nrec, a.m, st);
    };
    if (in.dd_phase > 0) {
        const int n = in.dd_step;
        SWEEP_CHECK(t0 <= n && n < t1, "sem3d globe: dd_step outside [t0, t1)");
        SWEEP_CHECK(in.dd_phase <= 6, "sem3d globe: dd_phase is 1 .. 6");
        SWEEP_CHECK(in.dd_phase < 6 || n + 1 < t1, "sem3d globe: dd_phase 6 needs a next step");
        check_outer(a);
        switch (in.dd_phase) {
            case 1: dd_fluid_outer(n); break;
            case 2: dd_fluid_inner(n); break;
            case 3: dd_couple(n); break;
            case 4: dd_solid_inner(n); break;
            default:
                update_phase(n);
                if (in.dd_phase == 6) dd_fluid_outer(n + 1);   // nothing to sum in between
        }
    } else {
        for (int n = t0; n < t1; ++n) {
            fluid_phase(n);
            solid_phase(n);
            update_phase(n);
        }
    }
    SWEEP_CUDA_CHECK(cudaGetLastError());
}

void globe_backward(const Sem3dGlobeBackwardInputCore& in)
{
    sweep::DeviceGuard guard(in.inv_M.device_index());
    cudaStream_t st = sweep::current_stream();
    const GlobeArgs<Sem3dGlobeBackwardInputCore> a(in);
    SWEEP_CHECK(in.batch == 1, "sem3d globe runs batch=1");
    const int t0 = in.t0, t1 = in.t1 > 0 ? in.t1 : a.nt;
    SWEEP_CHECK(0 <= t0 && t0 < t1 && t1 <= a.nt, "sem3d globe: bad step range");
    const float* gs[3] = {nullptr, nullptr, nullptr};
    if (a.nrec > 0) {
        gs[0] = in.grad_sx.data_ptr<float>(); gs[1] = in.grad_sy.data_ptr<float>();
        gs[2] = in.grad_sz.data_ptr<float>();
    }
    const float* sv[3] = {in.save_ux.data_ptr<float>(), in.save_uy.data_ptr<float>(),
                          in.save_uz.data_ptr<float>()};
    const float* svc = a.nf > 0 ? in.save_chi.data_ptr<float>() : nullptr;
    float* l1[3] = {in.lx1.data_ptr<float>(), in.ly1.data_ptr<float>(), in.lz1.data_ptr<float>()};
    float* l2[3] = {in.lx2.data_ptr<float>(), in.ly2.data_ptr<float>(), in.lz2.data_ptr<float>()};
    float* rs[3] = {in.rsx.data_ptr<float>(), in.rsy.data_ptr<float>(), in.rsz.data_ptr<float>()};
    float* K[3] = {in.Kx.data_ptr<float>(), in.Ky.data_ptr<float>(), in.Kz.data_ptr<float>()};
    float* y[3] = {in.yx.data_ptr<float>(), in.yy.data_ptr<float>(), in.yz.data_ptr<float>()};
    float *p1 = nullptr, *p2 = nullptr, *Kf = nullptr, *af = nullptr, *rf = nullptr, *afb = nullptr;
    float *gfM = nullptr, *ggl[3] = {nullptr, nullptr, nullptr}, *grho = nullptr;
    if (a.nf > 0) {
        p1 = in.p1.data_ptr<float>(); p2 = in.p2.data_ptr<float>();
        Kf = in.Kf.data_ptr<float>(); af = in.af.data_ptr<float>();
        rf = in.rf.data_ptr<float>(); afb = in.afb.data_ptr<float>();
        gfM = in.grad_f_inv_M.data_ptr<float>();
        if (a.gl[0]) {
            ggl[0] = in.grad_glx.data_ptr<float>(); ggl[1] = in.grad_gly.data_ptr<float>();
            ggl[2] = in.grad_glz.data_ptr<float>();
        }
    }
    if (a.np > 0) grho = in.grad_ifc_rho.data_ptr<float>();
    float* gL2m = in.grad_lam2mu.data_ptr<float>();
    float* gLam = in.grad_lam.data_ptr<float>();
    float* gMu = in.grad_mu.data_ptr<float>();
    float* gM = in.grad_inv_M.data_ptr<float>();
    float* gW = in.grad_wavelet.data_ptr<float>();
    const bool gpat = in.grad_pat_x.numel() > 0;
    float* gP[3] = {gpat ? in.grad_pat_x.data_ptr<float>() : nullptr,
                    gpat ? in.grad_pat_y.data_ptr<float>() : nullptr,
                    gpat ? in.grad_pat_z.data_ptr<float>() : nullptr};
    const bool att = a.att.L > 0;
    const bool tapeK = in.save_Kx.numel() > 0;
    const float* svK[3] = {tapeK ? in.save_Kx.data_ptr<float>() : nullptr,
                           tapeK ? in.save_Ky.data_ptr<float>() : nullptr,
                           tapeK ? in.save_Kz.data_ptr<float>() : nullptr};
    float* arho = att ? in.att_rho.data_ptr<float>() : nullptr;
    float* aB = att ? in.att_B.data_ptr<float>() : nullptr;
    float* gC = att ? in.grad_att_c.data_ptr<float>() : nullptr;
    float* gDc = a.ti.Et > 0 ? in.grad_ti_dc.data_ptr<float>() : nullptr;
    const bool rot = a.rot.on;
    const float* svKf = (a.nf > 0 && in.save_Kf.numel() > 0) ? in.save_Kf.data_ptr<float>()
                                                              : nullptr;
    float* bA = (rot && a.Ef > 0) ? in.rot_bA.data_ptr<float>() : nullptr;
    float* bB = (rot && a.Ef > 0) ? in.rot_bB.data_ptr<float>() : nullptr;
    const bool ocean = a.ocean.np > 0;
    const float* svOc = ocean ? in.save_ocean_fnc.data_ptr<float>() : nullptr;
    float* gRmo = ocean ? in.grad_ocean_rmo.data_ptr<float>() : nullptr;
    const size_t ngb = static_cast<size_t>(a.ng) * sizeof(float);
    const size_t nfb = static_cast<size_t>(a.nf) * sizeof(float);
    const int rj = a.nrec > 0 ? blocks(static_cast<long>(a.nrec) * a.m) : 0;
    const size_t sh_im = static_cast<size_t>(6 * a.m) * sizeof(float);
    auto tape_u = [&](int k, const float* uk[3]) {
        const size_t row = static_cast<size_t>(k - t0);
        for (int c = 0; c < 3; ++c) uk[c] = sv[c] + row * a.ng;
    };
    // the gradients' time integrals (every leaf's but the wavelet's) sampled every S
    // steps (grad_every, SPECFEM3D_GLOBE's NTSTEP_BETWEEN_COMPUTE_KERNELS): on the steps
    // k % S == 0 -- k the step of the whole run, not of the chunk -- their kernels run
    // with the weight S, on the other steps not at all (nor the forward forces they
    // read); the adjoint fields step every step and so does grad w (a value per step)
    const int S = in.grad_every;
    SWEEP_CHECK(S >= 1, "sem3d globe: grad_every is 1 or more");
    auto gweight = [&](int k) { return k % S == 0 ? static_cast<float>(S) : 0.f; };

    // 1: the adjoint kick and everything that reads the solid's adjoint right-hand side
    // rs = invM P_s as it is on this part's copy of a node (the record's adjoint, the
    // ocean's, grad invM, the Coriolis kick's, grad w), with the step's forces again
    auto solid_adjoint = [&](int k) {
        const size_t row = static_cast<size_t>(k - t0);
        const float* uk[3];
        tape_u(k, uk);
        const float gw = gweight(k);
        float rc = 1.f, rsn = 0.f, rfac = 0.f;
        if (rot) a.phase(k, rc, rsn, rfac);
        // the record of step k is G u^{k+1}: its adjoint completes l1 = adjoint of u^{k+1}
        if (a.nrec > 0)
            for (int c = 0; c < 3; ++c)
                sem2d::sem2d_adjoint_source<<<rj, TPB, 0, st>>>(gs[c], a.rec_G, a.rec_W, l1[c],
                                                               k, a.nt, a.nrec, a.m);
        // the adjoint kick: l2 = P_s += dt2 l1, rs = invM P_s (the adjoint of the solid
        // right-hand side); p2 = P_f += dt2 p1, afb = P_f (the fluid's, before coupling)
        for (int c = 0; c < 3; ++c)
            globe_adj_kick<<<blocks(a.ng), TPB, 0, st>>>(l1[c], l2[c], a.inv_M, a.dt2, rs[c], a.ng);
        // the adjoint of the acceleration before the ocean correction, Q (in y): l2 itself
        // without an ocean load; rs = invM Q follows it
        float* Q[3] = {l2[0], l2[1], l2[2]};
        if (ocean) {
            for (int c = 0; c < 3; ++c) {
                cudaMemcpyAsync(y[c], l2[c], ngb, cudaMemcpyDeviceToDevice, st);
                Q[c] = y[c];
            }
            globe_ocean_adjoint_launch(a.ocean, Q, rs, a.inv_M, svOc + row * a.ocean.np, gRmo,
                                       gM, gw, st);
        }
        if (a.nf > 0)
            globe_adj_kick<<<blocks(a.nf), TPB, 0, st>>>(p1, p2, nullptr, a.dt2, afb, a.nf);
        // the forward forces of step k again, from the tape (no chi update): the fluid's
        // Kf and a_f feed grad invM_f and grad rho, the solid's K grad invM -- gradients
        // only, so a step without a gradient sample skips them
        if (gw != 0.f) {
            if (a.nf > 0) {
                if (svKf) {     // rotation: the memory arrays are not on the tape, the force is
                    cudaMemcpyAsync(Kf, svKf + row * a.nf, nfb, cudaMemcpyDeviceToDevice, st);
                } else {
                    fluid_stiffness(a, svc + row * a.nf, 0, Kf, st);
                    if (a.np > 0)
                        globe_couple_to_fluid<<<blocks(a.np), TPB, 0, st>>>(
                            uk[0], uk[1], uk[2], a.is, a.if_, a.wn[0], a.wn[1], a.wn[2], -1.f,
                            Kf, a.np);
                }
                globe_fluid_update<<<blocks(a.nf), TPB, 0, st>>>(nullptr, nullptr, Kf,
                                                                a.f_inv_M, a.dt, af, a.nf);
            }
            if (tapeK) {    // the step's force is on the tape (with attenuation it has to be:
                            // the memory variables are not)
                for (int c = 0; c < 3; ++c)
                    cudaMemcpyAsync(K[c], svK[c] + row * a.ng, ngb, cudaMemcpyDeviceToDevice, st);
            } else {
                solid_stiffness(a, uk[0], uk[1], uk[2], K[0], K[1], K[2], st);
                if (a.np > 0) {
                    globe_couple_to_solid<<<blocks(a.np), TPB, 0, st>>>(
                        af, a.is, a.if_, a.wn[0], a.wn[1], a.wn[2], a.rho, 1.f, K[0], K[1],
                        K[2], a.np);
                    globe_grav_couple_launch(a.grav, uk[0], uk[1], uk[2], K[0], K[1], K[2], st);
                }
            }
            globe_grad_inv_M<<<blocks(a.ng), TPB, 0, st>>>(Q[0], Q[1], Q[2], a.pat[0], a.pat[1],
                                                           a.pat[2], K[0], K[1], K[2], a.wav, k,
                                                           gw, gM, a.ng);
        }
        // the Coriolis kick's adjoint: P_s += 2 Omega dt (-Q_y, Q_x, 0), the last use of
        // Q (and of P_s in this step)
        if (rot) globe_adj_coriolis_launch(l2[0], l2[1], Q[0], Q[1], rfac, a.ng, st);
        globe_grad_wavelet<<<blocks(a.ng), TPB, 0, st>>>(a.pat[0], a.pat[1], a.pat[2], rs[0],
                                                         rs[1], rs[2], k, gW, a.ng);
        if (gpat)
            globe_grad_pattern<<<blocks(a.ng), TPB, 0, st>>>(rs[0], rs[1], rs[2], a.wav, k,
                                                             gP[0], gP[1], gP[2], a.ng);
    };
    // grad (lam2mu, lam, mu) and grad dc += the imaging of u^k with the adjoint y = -rs
    // over the solid elements [e0, e1) and the anisotropic list's [l0, l1)
    // (with the isotropic list the anisotropic elements' grad dc rides in the moduli's pass:
    // an instantiation over each list, as the stiffness)
    auto imaging = [&](int k, int e0, int e1, int l0, int l1) {
        const float gw = gweight(k);
        if (gw == 0.f) return;
        const float* uk[3];
        tape_u(k, uk);
        const bool fold = gDc && a.ti.iso;
#define SWEEP_GLOBE_IMAGING(TI_, LIST, L0, N)                                                 \
        globe_elastic_imaging<TI_><<<(N), a.m, sh_im, st>>>(                                 \
            uk[0], uk[1], uk[2], rs[0], rs[1], rs[2], a.ibool, a.D, a.wJ,                    \
            a.I[0], a.I[1], a.I[2], a.I[3], a.I[4], a.I[5], a.I[6], a.I[7], a.I[8],          \
            gL2m, gLam, gMu, a.ngll, a.E, e0, -gw, (LIST), (L0), gDc, a.ti.Et)
        if (!fold) {
            if (e1 > e0) SWEEP_GLOBE_IMAGING(false, nullptr, 0, e1 - e0);
            if (gDc)
                globe_ti_imaging_launch(a.ti, uk[0], uk[1], uk[2], rs[0], rs[1], rs[2], gDc, st,
                                        -gw, l0, l1);
        } else {    // the isotropic list's entries for [e0, e1), then the anisotropic ones
            const int i0 = e0 - l0, i1 = e1 - l1;
            if (i1 > i0) SWEEP_GLOBE_IMAGING(false, a.ti.iso, i0, i1 - i0);
            if (l1 > l0) SWEEP_GLOBE_IMAGING(true, a.ti.elist, l0, l1 - l0);
        }
#undef SWEEP_GLOBE_IMAGING
    };
    // K += K_s^T rs - E^T sum c q (and the memory variables' adjoint steps) over the solid
    // elements [e0, e1) and the anisotropic list's [l0, l1)
    auto solid_adj_force = [&](int k, int e0, int e1, int l0, int l1) {
        solid_stiffness_range(a, rs[0], rs[1], rs[2], K[0], K[1], K[2], st, nullptr, nullptr, 1,
                              e0, e1, l0, l1);
        if (att) {
            const float* uk[3];
            tape_u(k, uk);
            globe_att_adjoint_launch(a.att, rs[0], rs[1], rs[2], uk[0], uk[1], uk[2], arho, aB,
                                     gC, K[0], K[1], K[2], st, e0, e1, gweight(k));
        }
    };
    // the solid's coupling load in reverse: into the fluid's adjoint and grad rho
    auto couple_adjoint = [&](int k) {
        if (a.np == 0) return;
        const float* uk[3];
        tape_u(k, uk);
        globe_couple_adjoint<<<blocks(a.np), TPB, 0, st>>>(
            rs[0], rs[1], rs[2], a.is, a.if_, a.wn[0], a.wn[1], a.wn[2], a.rho, af,
            afb, grho, gweight(k), a.grav.mgw, uk[0], uk[1], uk[2], a.np);
    };
    // the gravity coupling's (symmetric) adjoint into K
    auto grav_couple_adjoint = [&]() {
        if (a.np > 0) globe_grav_couple_launch(a.grav, rs[0], rs[1], rs[2], K[0], K[1], K[2], st);
    };
    // grad invM_f and the fluid's adjoint right-hand side rf = invM_f afb
    auto fluid_rhs = [&](int k) {
        if (a.nf == 0) return;
        const float gw = gweight(k);
        if (gw != 0.f)
            globe_grad_f_inv_M<<<blocks(a.nf), TPB, 0, st>>>(afb, Kf, gw, gfM, a.nf);
        sem2d::sem2d_scale2<<<blocks(a.nf), TPB, 0, st>>>(afb, a.f_inv_M, 1.f, rf, a.nf);
    };
    // over the fluid elements [f0, f1): grad (grad ln rho), Kf += K_f^T rf and the
    // rotation's adjoint (phi gains f G^T M^T b^{k+1}, then b^k = b^{k+1} - N^T Q^T rf)
    auto fluid_adj_force = [&](int k, int f0, int f1) {
        const size_t row = static_cast<size_t>(k - t0);
        const float gw = gweight(k);
        float rc = 1.f, rsn = 0.f, rfac = 0.f;
        if (rot) a.phase(k, rc, rsn, rfac);
        if (a.gl[0] && !a.grav.on && f1 > f0 && gw != 0.f)
            globe_fluid_grad_gl<<<f1 - f0, a.m, static_cast<size_t>(a.m) * sizeof(float), st>>>(
                svc + row * a.nf, rf, a.f_ibool, a.D, a.f_wJ, a.F[0], a.F[1], a.F[2],
                a.F[3], a.F[4], a.F[5], a.F[6], a.F[7], a.F[8], gw, ggl[0], ggl[1], ggl[2],
                a.ngll, a.Ef, f0);
        fluid_stiffness_range(a, rf, 1, Kf, st, f0, f1);
        if (bA) globe_rot_fluid_adjoint_launch(a.rot, rf, bA, bB, rc, rsn, rfac, Kf, st, f0, f1);
    };
    // the adjoint drift: l1 -= K_s rs - C^T rf - E^T sum c q,  p1 -= K_f^T rf
    auto drift = [&]() {
        if (a.nf > 0) {
            if (a.np > 0)
                globe_couple_to_solid<<<blocks(a.np), TPB, 0, st>>>(
                    rf, a.is, a.if_, a.wn[0], a.wn[1], a.wn[2], nullptr, -1.f, K[0], K[1],
                    K[2], a.np);
            globe_adj_drift<<<blocks(a.nf), TPB, 0, st>>>(p1, Kf, a.nf);
        }
        for (int c = 0; c < 3; ++c)
            globe_adj_drift<<<blocks(a.ng), TPB, 0, st>>>(l1[c], K[c], a.ng);
    };
    auto zero_K = [&]() {
        for (int c = 0; c < 3; ++c) cudaMemsetAsync(K[c], 0, ngb, st);
    };
    // 2: from rs (summed over the copies of a node) the coupling's adjoint, the moduli's
    // imaging, grad invM_f and the fluid's adjoint right-hand side rf = invM_f afb
    auto fluid_adjoint = [&](int k) {
        couple_adjoint(k);
        imaging(k, 0, a.E, 0, a.ti.Et);
        fluid_rhs(k);
    };
    // 3: from rf (summed) the adjoint drift (and grad (grad ln rho))
    auto drift_adjoint = [&](int k) {
        zero_K();
        solid_adj_force(k, 0, a.E, 0, a.ti.Et);
        grav_couple_adjoint();
        if (a.nf > 0) {
            cudaMemsetAsync(Kf, 0, nfb, st);
            fluid_adj_force(k, 0, a.Ef);
        }
        drift();
    };
    // a decomposed part's adjoint step (dd_phase; the outer elements first in its tables,
    // the inner solid ones split at em):
    // 1 up to this copy's rs (nodes only) -- rs's shares are sent;
    // 2 the solid elements [eo, em) (inner: touching no shared node of rs, while the shares
    //   travel): their imaging, K (zeroed first) += K_s^T rs, the memory variables' adjoint;
    // 3 (rs summed) the coupling's adjoint, the outer solid elements, the gravity coupling,
    //   grad invM_f and rf -- rf's shares are sent;
    // 4 the inner fluid elements (Kf zeroed first: K_f^T rf, grad gl, the rotation) and the
    //   solid elements [em, E);
    // 5 (rf summed) the outer fluid elements and the drift; 6 is 5 and then 1 of the step
    //   before
    auto dd_solid_inner = [&](int k) {
        imaging(k, a.eo, a.em, a.to, a.tm);
        zero_K();
        solid_adj_force(k, a.eo, a.em, a.to, a.tm);
    };
    auto dd_solid_outer = [&](int k) {
        couple_adjoint(k);
        imaging(k, 0, a.eo, 0, a.to);
        solid_adj_force(k, 0, a.eo, 0, a.to);
        grav_couple_adjoint();
        fluid_rhs(k);
    };
    auto dd_fluid_inner = [&](int k) {
        if (a.nf > 0) {
            cudaMemsetAsync(Kf, 0, nfb, st);
            fluid_adj_force(k, a.fo, a.Ef);
        }
        imaging(k, a.em, a.E, a.tm, a.ti.Et);
        solid_adj_force(k, a.em, a.E, a.tm, a.ti.Et);
    };
    auto dd_drift = [&](int k) {
        if (a.nf > 0) fluid_adj_force(k, 0, a.fo);
        drift();
    };
    if (in.dd_phase > 0) {
        const int k = in.dd_step;
        SWEEP_CHECK(t0 <= k && k < t1, "sem3d globe: dd_step outside [t0, t1)");
        SWEEP_CHECK(in.dd_phase <= 6, "sem3d globe: dd_phase is 1 .. 6");
        SWEEP_CHECK(in.dd_phase < 6 || k - 1 >= t0, "sem3d globe: dd_phase 6 needs a step before");
        SWEEP_CHECK(tapeK && (a.nf == 0 || svKf),
                    "sem3d globe: a part's adjoint reads its summed forces from the tape");
        check_outer(a);
        switch (in.dd_phase) {
            case 1: solid_adjoint(k); break;
            case 2: dd_solid_inner(k); break;
            case 3: dd_solid_outer(k); break;
            case 4: dd_fluid_inner(k); break;
            default:
                dd_drift(k);
                if (in.dd_phase == 6) solid_adjoint(k - 1);   // nothing to sum in between
        }
    } else {
        for (int k = t1 - 1; k >= t0; --k) {
            solid_adjoint(k);
            fluid_adjoint(k);
            drift_adjoint(k);
        }
    }
    SWEEP_CUDA_CHECK(cudaGetLastError());
}

} // namespace sem3d
