// The cuFFT plan cache of the visco-acoustic spectral step (ViscoFFT,
// declared in kernels.cuh) and the binding that sizes the pool's work-area
// slot from it.  One instance per process: forward.cu and backward.cu share
// the plans through ViscoFFT::get.
//
// Why a plan of our own and not at::fft_fft2: ATen allocates the work area
// (at::empty of workspace_size() bytes) and the output on EVERY transform,
// and its plan cache is private to libtorch.  Building the plan with the
// parameters ATen's _exec_fft derives for our operands (see the class note in
// kernels.cuh) and issuing the same cufftXtExec on the same data reproduces
// its bits exactly; only the allocations go away.
//
// The plan is built with the cuFFT API directly.  An earlier version reached
// for at::native::detail::CuFFTConfig to do it, which worked but put a PRIVATE
// ATen header on this tree's compile path -- the only such dependency it had,
// and one that a torch minor bump can break silently.  Same three arguments,
// same plan; what guarantees the bits is the gate, not the provenance of the
// constructor.

#include <map>
#include <tuple>

#include "kernels.cuh"
#include "visco_acoustic2d.h"
#include "../../../core/check.h"
#include "../../../core/device.h"

#if defined(SWEEP_HOST_CORE)
#include <cstring>
#include <vector>
#include "../../../core/compute_device.h"
#define POCKETFFT_NO_MULTITHREADING
#include "../../../host/third_party/pocketfft/pocketfft_hdronly.h"
#endif

// cuFFT status check.  ATen has one (at::native::CUFFT_CHECK) but it is in the
// private header this file exists to stop including.
#define VISCO_CUFFT_CHECK(call)                                                   \
    do {                                                                          \
        const cufftResult _st = (call);                                           \
        SWEEP_CHECK(_st == CUFFT_SUCCESS, "cuFFT error ", static_cast<int>(_st),   \
                    " from " #call);                                              \
    } while (0)

namespace {

using PlanKey = std::tuple<int, int64_t, int64_t, int64_t>;   // (device, B, nz, nx)

std::mutex& plan_cache_mutex()
{
    static std::mutex m;
    return m;
}

std::map<PlanKey, std::shared_ptr<ViscoFFT>>& plan_cache()
{
    static std::map<PlanKey, std::shared_ptr<ViscoFFT>> cache;
    return cache;
}

}  // namespace

std::shared_ptr<ViscoFFT> ViscoFFT::get(int device, int64_t B, int64_t nz, int64_t nx)
{
    SWEEP_CHECK(B >= 1 && nz >= 1 && nx >= 1,
                "ViscoFFT: the transform geometry must be positive, got B=", B, " nz=", nz, " nx=", nx);
    std::lock_guard<std::mutex> lock(plan_cache_mutex());
    auto& cache = plan_cache();
    const PlanKey key(static_cast<int>(device), B, nz, nx);
    auto it = cache.find(key);
    if (it == cache.end())
        it = cache.emplace(key, std::shared_ptr<ViscoFFT>(new ViscoFFT(device, B, nz, nx))).first;
    return it->second;
}

#if defined(SWEEP_HOST_CORE)
// Host core: the same 2-D C2C transform (unnormalised forward, unnormalised
// inverse; ViscoFFT::inverse applies ATen's 1/(nz*nx) through
// visco_ops::cscale as on the device) with pocketfft's 1-D plans: every
// (b, z) row along x, out of place, then every (b, x) column along z, in
// place.  Each line is one transform whatever thread runs it, so the result
// does not depend on OMP_NUM_THREADS.  No work area: workspace_bytes() is 0.
// The plans are const after construction and pocketfft's exec on a shared
// plan is thread-safe (its own threaded mode shares plans the same way); its
// plan cache is not used (POCKETFFT_NO_MULTITHREADING leaves it unlocked).
struct ViscoFFT::HostPlans {
    pocketfft::detail::pocketfft_c<float> along_x, along_z;
    HostPlans(size_t nz, size_t nx) : along_x(nx), along_z(nz) {}
};

ViscoFFT::ViscoFFT(int device, int64_t B, int64_t nz, int64_t nx)
    : device_(device), B_(B), nz_(nz), nx_(nx)
{
    int64_t signal_numel = 1;
    signal_numel *= nz;
    signal_numel *= nx;
    inverse_scale_ = 1.0 / static_cast<double>(signal_numel);
    host_.reset(new HostPlans(static_cast<size_t>(nz), static_cast<size_t>(nx)));
    ws_bytes_ = 0;
}

ViscoFFT::~ViscoFFT() = default;

#else
ViscoFFT::ViscoFFT(int device, int64_t B, int64_t nz, int64_t nx)
    : device_(device), B_(B), nz_(nz), nx_(nx)
{
    // _fft_normalization_scale(fft_norm_mode::by_n, sizes, dims = {-2, -1}):
    // signal_numel = prod(sizes[dim]) as int64, scale = 1.0 / double(signal_numel).
    int64_t signal_numel = 1;
    signal_numel *= nz;
    signal_numel *= nx;
    inverse_scale_ = 1.0 / static_cast<double>(signal_numel);

    // _exec_fft on a contiguous complex64 (B, 1, nz, nx) tensor over dims
    // {2, 3}: the batch dims (0, 1) come first and are collapsed, so the input
    // it plans for is the (B, nz, nx) contiguous reshape and the output the
    // (B, nz, nx) contiguous resize -- strides {nz*nx, nx, 1} on both sides,
    // signal_size {B, nz, nx}, fft_type C2C, value_type Float.
    // sizes {B, nz, nx} give CuFFTConfig batch = sizes[0] = B, signal_ndim =
    // sizes.size() - 1 = 2 and signal_sizes {nz, nx}; kFloat + C2C gives
    // itype = otype = exec_type = CUDA_C_32F.  Both operands are contiguous, so
    // as_cufft_embed() reports `simple` (stride == 1, dist == nz*nx == the
    // signal numel, embed.back() == nx) and CuFFTConfig takes the branch that
    // passes inembed == onembed == nullptr, which tells cuFFT to assume the
    // unit-stride layout and IGNORE istride/idist/ostride/odist.  Passing the
    // {nz*nx, nx, 1} strides as an explicit embedding instead would be the
    // other branch -- a different plan, and no longer a claim about the same
    // bits.  Auto-allocation stays off, as there, so the work area is ours and
    // comes from the pool.
    long long signal_sizes[2] = {static_cast<long long>(nz), static_cast<long long>(nx)};

    // cufftXtMakePlanMany binds the plan to the current device.
    sweep::DeviceGuard guard(device_);
    VISCO_CUFFT_CHECK(cufftCreate(&plan_));
    VISCO_CUFFT_CHECK(cufftSetAutoAllocation(plan_, /*autoAllocate=*/0));
    size_t ws_size_t = 0;
    VISCO_CUFFT_CHECK(cufftXtMakePlanMany(
        plan_, /*rank=*/2, signal_sizes,
        /*inembed=*/nullptr, /*istride=*/1, /*idist=*/1, CUDA_C_32F,
        /*onembed=*/nullptr, /*ostride=*/1, /*odist=*/1, CUDA_C_32F,
        /*batch=*/static_cast<long long>(B), &ws_size_t, /*executiontype=*/CUDA_C_32F));
    ws_bytes_ = static_cast<int64_t>(ws_size_t);
}

ViscoFFT::~ViscoFFT()
{
    if (plan_ != 0) {
        // Unchecked and UNGUARDED, which is what ATen's ~CuFFTHandle does
        // (a bare cufftDestroy, no CUDAGuard, no CUFFT_CHECK).  Both parts
        // matter: a destructor must not throw, and the plan cache is a
        // function-local static, so this runs during static destruction --
        // where a CUDAGuard would call cudaSetDevice on a runtime that may
        // already be torn down, and c10 turning that into an exception inside
        // a destructor is std::terminate.  Deleting the guard here is not a
        // simplification; it removes an exit-time crash the previous code
        // (which destroyed the handle through ATen) never had.
        cufftDestroy(plan_);
        plan_ = 0;
    }
}


#endif  // SWEEP_HOST_CORE

int64_t ViscoFFT::workspace_bytes() const
{
    return ws_bytes_;
}

#if defined(SWEEP_HOST_CORE)
void ViscoFFT::exec(const Buf& in, const Buf& out, const Buf& work_area, bool forward)
{
    (void)work_area;
    auto check = [&](const Buf& t, const char* name) {
        SWEEP_CHECK(sweep::on_compute_device(t),
                    "ViscoFFT: ", name, " must be a tensor on the host");
        SWEEP_CHECK(t.element_size() == 4 && t.is_contiguous() && t.dim() >= 3 && t.size(-1) == 2,
                    "ViscoFFT: ", name, " must be a contiguous (..., 2) float32 slot (complex64 pairs)");
        SWEEP_CHECK(t.size(-3) == nz_ && t.size(-2) == nx_ && t.numel() == 2 * B_ * nz_ * nx_,
                    "ViscoFFT: ", name, " has shape ", t.sizes(), " but the plan is for ",
                    B_, " x (", nz_, ", ", nx_, ") complex");
    };
    check(in, "in");
    check(out, "out");
    SWEEP_CHECK(in.data_ptr() != out.data_ptr(),
                "ViscoFFT: the transform is out of place (in and out must be distinct slots)");

    using cf = pocketfft::detail::cmplx<float>;
    const cf* src = reinterpret_cast<const cf*>(in.data_ptr<float>());
    cf* dst = reinterpret_cast<cf*>(out.data_ptr<float>());
    const int64_t nz = nz_, nx = nx_, B = B_;
    const HostPlans& plans = *host_;

    // Rows: copy each (b, z) row to out and transform it there.
    sweep::host::parallel_for(B * nz, [&](long long r) {
        cf* row = dst + r * nx;
        std::memcpy(row, src + r * nx, static_cast<size_t>(nx) * sizeof(cf));
        plans.along_x.exec(row, 1.f, forward);
    });
    // Columns: gather each (b, x) column, transform, scatter back.  (Gathering
    // 16-column strips instead measured no faster: the transforms dominate.)
    sweep::host::parallel_for(B * nx, [&](long long c) {
        thread_local std::vector<cf> line;
        line.resize(static_cast<size_t>(nz));
        cf* base = dst + (c / nx) * nz * nx + (c % nx);
        for (int64_t z = 0; z < nz; ++z) line[z] = base[z * nx];
        plans.along_z.exec(line.data(), 1.f, forward);
        for (int64_t z = 0; z < nz; ++z) base[z * nx] = line[z];
    });
}
#else
void ViscoFFT::exec(const Buf& in, const Buf& out, const Buf& work_area, bool forward)
{
    // A complex64 slot is (..., nz, nx, 2) contiguous float pairs.
    auto check = [&](const Buf& t, const char* name) {
        SWEEP_CHECK(t.defined() && t.is_cuda() && t.device_index() == device_,
                    "ViscoFFT: ", name, " must live on CUDA device ", static_cast<int>(device_),
                    " (the plan's device)");
        SWEEP_CHECK(t.element_size() == 4 && t.is_contiguous() && t.dim() >= 3 && t.size(-1) == 2,
                    "ViscoFFT: ", name, " must be a contiguous (..., 2) float32 slot (complex64 pairs)");
        SWEEP_CHECK(t.size(-3) == nz_ && t.size(-2) == nx_ && t.numel() == 2 * B_ * nz_ * nx_,
                    "ViscoFFT: ", name, " has shape ", t.sizes(), " but the plan is for ",
                    B_, " x (", nz_, ", ", nx_, ") complex");
    };
    check(in, "in");
    check(out, "out");
    SWEEP_CHECK(in.data_ptr() != out.data_ptr(),
                "ViscoFFT: the transform is out of place (in and out must be distinct slots)");
    SWEEP_CHECK(work_area.defined() && work_area.is_cuda() && work_area.device_index() == device_
                    && work_area.is_contiguous(),
                "ViscoFFT: the work area must be a contiguous CUDA slot on the plan's device");
    const int64_t have = work_area.numel() * work_area.element_size();
    SWEEP_CHECK(have >= workspace_bytes(),
                "ViscoFFT: the work area holds ", have, " bytes but the plan needs ",
                workspace_bytes(), " (size the slot with visco_acoustic2d_fft_workspace_bytes)");

    // ATen's sequence (_exec_fft): stream, work area, exec.  The plan is
    // shared, so the three plan-state calls are serialised per plan.  ATen
    // additionally re-binds a primary context that exists but is not current
    // (via its NVRTC stub, which the pip wheels do not ship); our call sites
    // always run after runtime calls on this thread (the CUDAGuard, the
    // stencil launches), so a current context is guaranteed here.
    sweep::DeviceGuard guard(device_);
    std::lock_guard<std::mutex> lock(mutex_);
    VISCO_CUFFT_CHECK(cufftSetStream(plan_, sweep::current_stream()));
    VISCO_CUFFT_CHECK(cufftSetWorkArea(plan_, work_area.data_ptr()));
    VISCO_CUFFT_CHECK(cufftXtExec(plan_, in.data_ptr(), out.data_ptr(),
                                  forward ? CUFFT_FORWARD : CUFFT_INVERSE));
}

#endif  // SWEEP_HOST_CORE

void ViscoFFT::forward(const Buf& in, const Buf& out, const Buf& work_area)
{
    exec(in, out, work_area, /*forward=*/true);
}

void ViscoFFT::inverse(const Buf& in, const Buf& out, const Buf& work_area)
{
    exec(in, out, work_area, /*forward=*/false);
    // _fft_apply_normalization: (scale == 1.0) ? self : self.mul_(scale), the
    // double Scalar form of Tensor::mul_ -- on complex64 the scalar becomes
    // complex<float>(float(scale), 0) and multiplies (spectral_ops.cuh).
    if (inverse_scale_ != 1.0)
        visco_ops::cscale(visco_acoustic2d_complex_ptr(out), static_cast<float>(inverse_scale_), out.numel() / 2);
}

namespace visco_acoustic2d {

size_t fft_workspace_bytes(int64_t B, int64_t nz, int64_t nx)
{
    const auto plan = ViscoFFT::get(sweep::current_device(), B, nz, nx);
    return static_cast<size_t>(plan->workspace_bytes());
}

}  // namespace visco_acoustic2d
