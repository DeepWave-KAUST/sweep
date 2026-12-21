#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include "dim.cuh"

struct SGradParam {
    int sx;   // stride x: always 1 (x-fastest layout); the GPU operator assumes it
              // (SGRAD_SX below, test/test_sgradient_unit_x_stride.py)
    int sy;   // stride y
    int sz;   // stride z

    int M;    // runtime half order
    const float* coeff;

    float dx;
    float dy;
    float dz;
};

// Every driver lays a field out x-fastest and builds its SGradParam as
// {1, nx, nx*ny, ...} (2-D: {1, 0, nx, ...}): sx is always 1.  On the GPU the
// operator takes that 1 as a compile-time constant, so the x taps of a cell
// are immediate offsets from one base pointer instead of a run-time stride
// multiply and a 64-bit address per tap.  The float expressions, and so the
// results, are unchanged.  The host core keeps the run-time stride (its row
// launchers already hand the cell a copy with sx = 1 written in: unit_sx in
// the equations' kernels.cu).
#if defined(__CUDA_ARCH__)
#define SGRAD_SX(p) 1
#else
#define SGRAD_SX(p) (p).sx
#endif

// How a cell's taps are addressed.
//   Base    -- one base pointer at the centre tap, every tap an offset from it,
//              x stride the constant 1 on the GPU (SGRAD_SX).  The default.
//   Indexed -- the operator's original form: u[idx + offset] with the int
//              centre index and the run-time x stride.  Same loads, same float
//              expressions; kept for the kernels nvcc schedules worse in the
//              Base form (das2d, and the VTI run-time order: see their
//              kernels.cuh).  At run-time order it is the original code
//              verbatim (SGradGPURtIndexed, end of file).
enum class SGradAddr { Base, Indexed };

// Base for the fixed orders, the original code at run-time order (Order == -1).
// For the kernels whose run-time-order build is slower in the Base form (A100,
// order 10): the VTI equations (3-11%), the TTI-SG 3-D stress kernel (7%: nvcc
// drops most of its read-only loads) and the TTI 2nd-order 2-D displacement
// kernel (1%).  With it their run-time-order SASS is the same as before.
template<int Order>
inline constexpr SGradAddr kSGradAddrRtOriginal =
    (Order == -1) ? SGradAddr::Indexed : SGradAddr::Base;

template<SGradAddr A>
struct SGradTaps;

template<>
struct SGradTaps<SGradAddr::Base> {
    const float* __restrict__ c;
    __device__ __forceinline__ float operator[](int o) const { return c[o]; }
};

template<>
struct SGradTaps<SGradAddr::Indexed> {
    const float* __restrict__ u;
    int idx;
    __device__ __forceinline__ float operator[](int o) const { return u[idx + o]; }
};

// The taps of the cell at (ix, iy, iz): centre index ix*sx + iy*sy + iz*sz (iy
// and sy only in 3-D), the int expression the operator always used.
template<int ND, SGradAddr A>
__device__ __forceinline__
SGradTaps<A> sgrad_taps(const float* __restrict__ u, int sx, int sy, int sz,
                        int ix, int iy, int iz)
{
    int idx = ix * sx;
    if constexpr (ND == 3)
        idx += iy * sy;
    idx += iz * sz;
    if constexpr (A == SGradAddr::Base)
        return SGradTaps<A>{u + idx};
    else
        return SGradTaps<A>{u, idx};
}

template<int Order, int ND, int Direction, int Type>
struct SGradGPU;

template<int ND, int Direction, int Type>
struct SGradGPURtIndexed;

template<int ND, int Order, int Direction, int Type, SGradAddr A = SGradAddr::Base>
__device__ __forceinline__
float sgradient(
    const float* __restrict__ u,
    int ix, int iy, int iz,
    const SGradParam& p
)
{
    const int sx = (A == SGradAddr::Base) ? SGRAD_SX(p) : p.sx;
    if constexpr (Order == -1 && A == SGradAddr::Indexed)
    {
        return SGradGPURtIndexed<ND, Direction, Type>::eval(
            u,
            p.coeff,
            p.sx, p.sy, p.sz,
            ix, iy, iz,
            p.M,
            p.dx, p.dy, p.dz
        );
    }
    else if constexpr (Order == -1)
    {
        return SGradGPU<-1, ND, Direction, Type>::template eval<A>(
            u,
            p.coeff,
            sx, p.sy, p.sz,
            ix, iy, iz,
            p.M,
            p.dx, p.dy, p.dz
        );
    }
    else
    {
        return SGradGPU<Order, ND, Direction, Type>::template eval<A>(
            u,
            sx, p.sy, p.sz,
            ix, iy, iz,
            p.dx, p.dy, p.dz
        );
    }
}

// ============================================================
// 2nd order
// ============================================================
template<int ND, int Direction, int Type>
struct SGradGPU<2, ND, Direction, Type> {

    template<SGradAddr A>
    __device__ __forceinline__
    static float eval(
        const float* __restrict__ u,
        int sx, int sy, int sz,
        int ix, int iy, int iz,
        float dx, float dy, float dz
    )
    {

        const SGradTaps<A> uc = sgrad_taps<ND, A>(u, sx, sy, sz, ix, iy, iz);

        float grad = 0.f;

        // -----------------------------------
        // X direction
        // -----------------------------------
        if constexpr (Direction & X)
        {
            float inv_dx = 1.f / dx;

            if constexpr (Type & DIFF_FORWARD)
                grad += (uc[sx] - uc[0]) * inv_dx;
            if constexpr (Type & DIFF_BACKWARD)
                grad += (uc[0] - uc[-sx]) * inv_dx;
        }

        // -----------------------------------
        // Y direction (3D only)
        // -----------------------------------
        if constexpr (ND == 3 && (Direction & Y))
        {
            float inv_dy = 1.f / dy;

            if constexpr (Type & DIFF_FORWARD)
                grad += (uc[sy] - uc[0]) * inv_dy;
            if constexpr (Type & DIFF_BACKWARD)
                grad += (uc[0] - uc[-sy]) * inv_dy;
        }
        

        // -----------------------------------
        // Z direction
        // -----------------------------------
        if constexpr (Direction & Z)
        {
            float inv_dz = 1.f / dz;

            if constexpr (Type & DIFF_FORWARD)
                grad += (uc[sz] - uc[0]) * inv_dz;
            if constexpr (Type & DIFF_BACKWARD)
                grad += (uc[0] - uc[-sz]) * inv_dz;
        }

        return grad;
    }
};

// ============================================================
// 4th order
// ============================================================
template<int ND, int Direction, int Type>
struct SGradGPU<4, ND, Direction, Type> {

    template<SGradAddr A>
    __device__ __forceinline__
    static float eval(
        const float* __restrict__ u,
        int sx, int sy, int sz,
        int ix, int iy, int iz,
        float dx, float dy, float dz
    )
    {
        const SGradTaps<A> uc = sgrad_taps<ND, A>(u, sx, sy, sz, ix, iy, iz);

        float grad = 0.f;

        constexpr float c1 = 9.f / 8.f;
        constexpr float c2 = -1.f / 24.f;

        // -----------------------------------
        // X direction
        // -----------------------------------
        if constexpr (Direction & X)
        {
            float inv_dx = 1.f / dx;

            if constexpr (Type & DIFF_FORWARD)
            {
                grad += (
                    c1 * (uc[sx]     - uc[0]) +
                    c2 * (uc[2*sx]   - uc[-sx])
                ) * inv_dx;
            }

            if constexpr (Type & DIFF_BACKWARD)
            {
                grad += (
                    c1 * (uc[0]          - uc[-sx]) +
                    c2 * (uc[sx]     - uc[-2*sx])
                ) * inv_dx;
            }
        }

        // -----------------------------------
        // Y direction (3D only)
        // -----------------------------------
        if constexpr (ND == 3 && (Direction & Y))
        {
            float inv_dy = 1.f / dy;

            if constexpr (Type & DIFF_FORWARD)
            {
                grad += (
                    c1 * (uc[sy]     - uc[0]) +
                    c2 * (uc[2*sy]   - uc[-sy])
                ) * inv_dy;
            }

            if constexpr (Type & DIFF_BACKWARD)
            {
                grad += (
                    c1 * (uc[0]          - uc[-sy]) +
                    c2 * (uc[sy]     - uc[-2*sy])
                ) * inv_dy;
            }
        }

        // -----------------------------------
        // Z direction
        // -----------------------------------
        if constexpr (Direction & Z)
        {
            float inv_dz = 1.f / dz;

            if constexpr (Type & DIFF_FORWARD)
            {
                grad += (
                    c1 * (uc[sz]     - uc[0]) +
                    c2 * (uc[2*sz]   - uc[-sz])
                ) * inv_dz;
            }

            if constexpr (Type & DIFF_BACKWARD)
            {
                grad += (
                    c1 * (uc[0]          - uc[-sz]) +
                    c2 * (uc[sz]     - uc[-2*sz])
                ) * inv_dz;
            }
        }

        return grad;
    }
};

// ============================================================
// 6th order
// ============================================================
template<int ND, int Direction, int Type>
struct SGradGPU<6, ND, Direction, Type> {

    template<SGradAddr A>
    __device__ __forceinline__
    static float eval(
        const float* __restrict__ u,
        int sx, int sy, int sz,
        int ix, int iy, int iz,
        float dx, float dy, float dz
    )
    {
        const SGradTaps<A> uc = sgrad_taps<ND, A>(u, sx, sy, sz, ix, iy, iz);

        float grad = 0.f;

        constexpr float c1 = 75.f/64.f;
        constexpr float c2 = -25.f/384.f;
        constexpr float c3 = 3.f/640.f;

        // ---------------- X ----------------
        if constexpr (Direction & X)
        {
            float inv_dx = 1.f / dx;

            if constexpr (Type & DIFF_FORWARD)
            {
                grad += (
                    c1*(uc[sx]   - uc[0]) +
                    c2*(uc[2*sx] - uc[-sx]) +
                    c3*(uc[3*sx] - uc[-2*sx])
                ) * inv_dx;
            }

            if constexpr (Type & DIFF_BACKWARD)
            {
                grad += (
                    c1*(uc[0]      - uc[-sx]) +
                    c2*(uc[sx]   - uc[-2*sx]) +
                    c3*(uc[2*sx] - uc[-3*sx])
                ) * inv_dx;
            }
        }

        // ---------------- Y ----------------
        if constexpr (ND == 3 && (Direction & Y))
        {
            float inv_dy = 1.f / dy;

            if constexpr (Type & DIFF_FORWARD)
            {
                grad += (
                    c1*(uc[sy]   - uc[0]) +
                    c2*(uc[2*sy] - uc[-sy]) +
                    c3*(uc[3*sy] - uc[-2*sy])
                ) * inv_dy;
            }

            if constexpr (Type & DIFF_BACKWARD)
            {
                grad += (
                    c1*(uc[0]      - uc[-sy]) +
                    c2*(uc[sy]   - uc[-2*sy]) +
                    c3*(uc[2*sy] - uc[-3*sy])
                ) * inv_dy;
            }
        }

        // ---------------- Z ----------------
        if constexpr (Direction & Z)
        {
            float inv_dz = 1.f / dz;

            if constexpr (Type & DIFF_FORWARD)
            {
                grad += (
                    c1*(uc[sz]   - uc[0]) +
                    c2*(uc[2*sz] - uc[-sz]) +
                    c3*(uc[3*sz] - uc[-2*sz])
                ) * inv_dz;
            }

            if constexpr (Type & DIFF_BACKWARD)
            {
                grad += (
                    c1*(uc[0]      - uc[-sz]) +
                    c2*(uc[sz]   - uc[-2*sz]) +
                    c3*(uc[2*sz] - uc[-3*sz])
                ) * inv_dz;
            }
        }

        return grad;
    }
};

// ============================================================
// 8th order
// ============================================================
template<int ND, int Direction, int Type>
struct SGradGPU<8, ND, Direction, Type> {

    template<SGradAddr A>
    __device__ __forceinline__
    static float eval(
        const float* __restrict__ u,
        int sx, int sy, int sz,
        int ix, int iy, int iz,
        float dx, float dy, float dz
    )
    {
        const SGradTaps<A> uc = sgrad_taps<ND, A>(u, sx, sy, sz, ix, iy, iz);

        float grad = 0.f;

        constexpr float c1 = 1225.f/1024.f;
        constexpr float c2 = -245.f/3072.f;
        constexpr float c3 = 49.f/5120.f;
        constexpr float c4 = -5.f/7168.f;

        if constexpr (Direction & X)
        {
            float inv_dx = 1.f / dx;

            if constexpr (Type & DIFF_FORWARD)
            {
                grad += (
                    c1*(uc[sx]     - uc[0]) +
                    c2*(uc[2*sx]   - uc[-sx]) +
                    c3*(uc[3*sx]   - uc[-2*sx]) +
                    c4*(uc[4*sx]   - uc[-3*sx])
                ) * inv_dx;
            }

            if constexpr (Type & DIFF_BACKWARD)
            {
                grad += (
                    c1*(uc[0]        - uc[-sx]) +
                    c2*(uc[sx]     - uc[-2*sx]) +
                    c3*(uc[2*sx]   - uc[-3*sx]) +
                    c4*(uc[3*sx]   - uc[-4*sx])
                ) * inv_dx;
            }
        }

        if constexpr (ND == 3 && (Direction & Y))
        {
            float inv_dy = 1.f / dy;

            if constexpr (Type & DIFF_FORWARD)
            {
                grad += (
                    c1*(uc[sy]     - uc[0]) +
                    c2*(uc[2*sy]   - uc[-sy]) +
                    c3*(uc[3*sy]   - uc[-2*sy]) +
                    c4*(uc[4*sy]   - uc[-3*sy])
                ) * inv_dy;
            }

            if constexpr (Type & DIFF_BACKWARD)
            {
                grad += (
                    c1*(uc[0]        - uc[-sy]) +
                    c2*(uc[sy]     - uc[-2*sy]) +
                    c3*(uc[2*sy]   - uc[-3*sy]) +
                    c4*(uc[3*sy]   - uc[-4*sy])
                ) * inv_dy;
            }
        }

        if constexpr (Direction & Z)
        {
            float inv_dz = 1.f / dz;

            if constexpr (Type & DIFF_FORWARD)
            {
                grad += (
                    c1*(uc[sz]     - uc[0]) +
                    c2*(uc[2*sz]   - uc[-sz]) +
                    c3*(uc[3*sz]   - uc[-2*sz]) +
                    c4*(uc[4*sz]   - uc[-3*sz])
                ) * inv_dz;
            }

            if constexpr (Type & DIFF_BACKWARD)
            {
                grad += (
                    c1*(uc[0]        - uc[-sz]) +
                    c2*(uc[sz]     - uc[-2*sz]) +
                    c3*(uc[2*sz]   - uc[-3*sz]) +
                    c4*(uc[3*sz]   - uc[-4*sz])
                ) * inv_dz;
            }
        }

        return grad;
    }
};

// ============================================================
// 8th order
// ============================================================
template<int ND, int Direction, int Type>
struct SGradGPU<-1, ND, Direction, Type> {

    template<SGradAddr A>
    __device__ __forceinline__
    static float eval(
        const float* __restrict__ u,
        const float* __restrict__ coeff,
        int sx, int sy, int sz,
        int ix, int iy, int iz, int M,
        float dx, float dy, float dz
    )
    {
        const SGradTaps<A> uc = sgrad_taps<ND, A>(u, sx, sy, sz, ix, iy, iz);

        float grad = 0.f;

        // ====================================================
        // X direction
        // ====================================================
        if constexpr (Direction & X)
        {
            float inv_dx = 1.f / dx;
            float gx = 0.f;

            #pragma unroll
            for (int m = 0; m < M; ++m)
            {
                int offset_f = (m + 1) * sx;
                int offset_b = m * sx;

                if constexpr (Type & DIFF_FORWARD)
                    gx += coeff[m] * (uc[offset_f]
                                     - uc[-offset_b]);

                if constexpr (Type & DIFF_BACKWARD)
                    gx += coeff[m] * (uc[offset_b]
                                     - uc[-offset_f]);
            }

            grad += gx * inv_dx;
        }

        // ====================================================
        // Y direction (3D only)
        // ====================================================
        if constexpr (ND == 3 && (Direction & Y))
        {
            float inv_dy = 1.f / dy;
            float gy = 0.f;

            #pragma unroll
            for (int m = 0; m < M; ++m)
            {
                int offset_f = (m + 1) * sy;
                int offset_b = m * sy;

                if constexpr (Type & DIFF_FORWARD)
                    gy += coeff[m] * (uc[offset_f]
                                     - uc[-offset_b]);

                if constexpr (Type & DIFF_BACKWARD)
                    gy += coeff[m] * (uc[offset_b]
                                     - uc[-offset_f]);
            }

            grad += gy * inv_dy;
        }

        // ====================================================
        // Z direction
        // ====================================================
        if constexpr (Direction & Z)
        {
            float inv_dz = 1.f / dz;
            float gz = 0.f;

            #pragma unroll
            for (int m = 0; m < M; ++m)
            {
                int offset_f = (m + 1) * sz;
                int offset_b = m * sz;

                if constexpr (Type & DIFF_FORWARD)
                    gz += coeff[m] * (uc[offset_f]
                                     - uc[-offset_b]);

                if constexpr (Type & DIFF_BACKWARD)
                    gz += coeff[m] * (uc[offset_b]
                                     - uc[-offset_f]);
            }

            grad += gz * inv_dz;
        }

        return grad;
    }
};

// ============================================================
// Run-time order, Indexed: the operator's original code, verbatim
// ============================================================
// SGradGPU<-1>::eval<Indexed> does the same arithmetic, but nvcc compiles the
// VTI run-time-order kernels differently from it (and they run 3-11% slower,
// A100, order 10); with this copy their SASS is the same as before the
// base-pointer change.
template<int ND, int Direction, int Type>
struct SGradGPURtIndexed {

    __device__ __forceinline__
    static float eval(
        const float* __restrict__ u,
        const float* __restrict__ coeff,
        int sx, int sy, int sz,
        int ix, int iy, int iz, int M,
        float dx, float dy, float dz
    )
    {
        // ---------------- index ----------------
        int idx = ix * sx;

        if constexpr (ND == 3)
            idx += iy * sy;

        idx += iz * sz;

        float grad = 0.f;

        // ====================================================
        // X direction
        // ====================================================
        if constexpr (Direction & X)
        {
            float inv_dx = 1.f / dx;
            float gx = 0.f;

            #pragma unroll
            for (int m = 0; m < M; ++m)
            {
                int offset_f = (m + 1) * sx;
                int offset_b = m * sx;

                if constexpr (Type & DIFF_FORWARD)
                    gx += coeff[m] * (u[idx + offset_f]
                                     - u[idx - offset_b]);

                if constexpr (Type & DIFF_BACKWARD)
                    gx += coeff[m] * (u[idx + offset_b]
                                     - u[idx - offset_f]);
            }

            grad += gx * inv_dx;
        }

        // ====================================================
        // Y direction (3D only)
        // ====================================================
        if constexpr (ND == 3 && (Direction & Y))
        {
            float inv_dy = 1.f / dy;
            float gy = 0.f;

            #pragma unroll
            for (int m = 0; m < M; ++m)
            {
                int offset_f = (m + 1) * sy;
                int offset_b = m * sy;

                if constexpr (Type & DIFF_FORWARD)
                    gy += coeff[m] * (u[idx + offset_f]
                                     - u[idx - offset_b]);

                if constexpr (Type & DIFF_BACKWARD)
                    gy += coeff[m] * (u[idx + offset_b]
                                     - u[idx - offset_f]);
            }

            grad += gy * inv_dy;
        }

        // ====================================================
        // Z direction
        // ====================================================
        if constexpr (Direction & Z)
        {
            float inv_dz = 1.f / dz;
            float gz = 0.f;

            #pragma unroll
            for (int m = 0; m < M; ++m)
            {
                int offset_f = (m + 1) * sz;
                int offset_b = m * sz;

                if constexpr (Type & DIFF_FORWARD)
                    gz += coeff[m] * (u[idx + offset_f]
                                     - u[idx - offset_b]);

                if constexpr (Type & DIFF_BACKWARD)
                    gz += coeff[m] * (u[idx + offset_b]
                                     - u[idx - offset_f]);
            }

            grad += gz * inv_dz;
        }

        return grad;
    }
};
