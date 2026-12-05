// boundary/nvcomp_kernels.cu -- the two device kernels of the boundary ring's
// compression bookkeeping (declared in nvcomp_shim.cuh), compiled once here.
#include "nvcomp_shim.cuh"

#if !defined(SWEEP_HOST_CORE)   // the host core never loads nvCOMP
namespace sweep_nvcomp {

// Exclusive prefix over ``n`` byte counts, each rounded up to kAlign, in one
// block: writes the offsets (as pointers off ``base``) into ``out_ptrs``, the
// total into ``*out_total``, and mirrors the raw sizes into ``out_sizes``
// (both optional).  Tiles of kScanThreads with a carried running sum, so n is
// unbounded in principle; a chunk is at most a few thousand pieces.
__global__ void scan_piece_sizes_kernel(const int64_t* __restrict__ sizes, int n,
                                        const char* base, int64_t* __restrict__ out_ptrs,
                                        int64_t* __restrict__ out_total,
                                        int64_t* __restrict__ out_sizes,
                                        int64_t* __restrict__ out_len, int64_t len_value)
{
    if (threadIdx.x == 0 && out_len != nullptr) *out_len = len_value;
    __shared__ int64_t s[kScanThreads];
    __shared__ int64_t carry;
    if (threadIdx.x == 0) carry = 0;
    __syncthreads();
    for (int tile = 0; tile < n; tile += kScanThreads) {
        const int i = tile + threadIdx.x;
        const int64_t raw = (i < n) ? sizes[i] : 0;
        const int64_t v = (raw + kAlign - 1) / kAlign * kAlign;
        s[threadIdx.x] = v;
        __syncthreads();
        // Hillis-Steele inclusive scan.
        for (int off = 1; off < kScanThreads; off <<= 1) {
            const int64_t add = (threadIdx.x >= off) ? s[threadIdx.x - off] : 0;
            __syncthreads();
            s[threadIdx.x] += add;
            __syncthreads();
        }
        if (i < n) {
            const int64_t excl = carry + s[threadIdx.x] - v;
            out_ptrs[i] = reinterpret_cast<int64_t>(base) + excl;
            if (out_sizes != nullptr) out_sizes[i] = raw;
        }
        __syncthreads();
        if (threadIdx.x == 0) carry += s[kScanThreads - 1];
        __syncthreads();
    }
    if (threadIdx.x == 0 && out_total != nullptr) *out_total = carry;
}

// Gather the pieces of one slot's bound buffer into the packed block: block i
// copies piece i from ``src_ptrs[i]`` (8-aligned) to ``dst_ptrs[i]`` (8-aligned,
// from the scan) -- whole words, then the tail bytes.
__global__ void pack_pieces_kernel(const int64_t* __restrict__ src_ptrs,
                                   const int64_t* __restrict__ sizes,
                                   const int64_t* __restrict__ dst_ptrs)
{
    const int i = blockIdx.x;
    const char* src = reinterpret_cast<const char*>(src_ptrs[i]);
    char* dst = reinterpret_cast<char*>(dst_ptrs[i]);
    const int64_t n = sizes[i];
    const int64_t words = n / 8;
    const uint64_t* s8 = reinterpret_cast<const uint64_t*>(src);
    uint64_t* d8 = reinterpret_cast<uint64_t*>(dst);
    for (int64_t w = threadIdx.x; w < words; w += blockDim.x)
        d8[w] = s8[w];
    const int64_t tail = words * 8;
    for (int64_t b = tail + threadIdx.x; b < n; b += blockDim.x)
        dst[b] = src[b];
}

}  // namespace sweep_nvcomp
#endif  // !SWEEP_HOST_CORE
