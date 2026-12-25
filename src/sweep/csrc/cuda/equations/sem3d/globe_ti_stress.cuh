#pragma once
// The anisotropic part of an element node's stress, dc : eps (dc = c - c_iso, the 21
// Voigt entries of sweep.sem.globe's anisotropic list), for the stiffness kernels that
// fold the anisotropic elements into their own pass (globe_grav.cu, globe_att.cu): their
// anisotropic instantiations run over the list's entries, the isotropic ones over the
// other elements, so that only the listed elements pay for the registers.
#include <cuda_runtime.h>

namespace sem3d {

// index of c_ij (0-based, i <= j) in the 21-entry layout c11 c12 .. c16 c22 .. c66
static __host__ __device__ constexpr int globe_ti_cij(int i, int j)
{
    return i * 6 - (i * (i - 1)) / 2 + (j - i);
}

// s (xx, yy, zz, yz, xz, xy) += dc : eps at this node, eps the Voigt strain of the
// displacement gradient g[p][d] = du_p/dx_d (engineering shears); c points at the node's
// c11 of its list slot, the 21 entries Tm apart, each read once
static __device__ __forceinline__ void globe_ti_add_stress(const float* __restrict__ c, long Tm,
                                                           const float g[3][3], float s[6])
{
    const float ev[6] = {g[0][0], g[1][1], g[2][2], g[1][2] + g[2][1], g[0][2] + g[2][0],
                         g[0][1] + g[1][0]};
    float ds[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 6; ++i) {
#pragma unroll
        for (int j = i; j < 6; ++j) {
            const float v = c[globe_ti_cij(i, j) * Tm];
            ds[i] += v * ev[j];
            if (j != i) ds[j] += v * ev[i];
        }
    }
#pragma unroll
    for (int i = 0; i < 6; ++i) s[i] += ds[i];
}

} // namespace sem3d
