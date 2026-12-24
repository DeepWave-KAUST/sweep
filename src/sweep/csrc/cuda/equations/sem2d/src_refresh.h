#pragma once
// Per-source wavelets on the sem2d host loops (see SemForwardInput's src_*
// fields in sem_types.h). sem_src_refresh(in, ...) reads the tables off
// any input struct that carries them. Every loop that reads pattern *
// wavelet[n] rewrites that step's source patterns once per step, before the
// first such read, with the step index those reads use (the forward's n, the
// reverse loop's k):
//   zero(n, refresh, stream, {ptr, bytes}, ...) -- the loop's own scratch
//       memsets, and with ``refresh`` the rewrite in the same launch; with no
//       table (or no ``refresh``) exactly those cudaMemsetAsync calls, so the
//       shared-wavelet path runs as before;
//   src(n, stream) -- the rewrite alone, where no memset precedes the reads;
//   src.march(n, back, stream) -- the same for an entry that runs ONE step of a march.
// A step reads a sample of every source, which the caller's (S, nt) wavelets keep
// nt apart: src_blk holds T steps of them time-major, S * T values whatever nt is,
// refilled (sem2d_src_block) when the march leaves it, in either direction.
#include <cstdint>
#include <initializer_list>
#include <cuda_runtime.h>
#include "../../../core/check.h"
#include "../../../core/sem_input_core.h"
#include "../../launch/launch.h"
#include "kernels.cuh"

namespace sem2d {

struct SemSrcRefresh {
    const int64_t* dst = nullptr;
    const int64_t* ptr = nullptr;
    const float* w = nullptr;
    const int32_t* k = nullptr;
    const float* wav = nullptr;
    float* blk = nullptr;
    float* p[3] = {nullptr, nullptr, nullptr};
    int64_t span = 0;
    int U = 0, S = 0, nt = 0, T = 1;

    struct Range { void* ptr; size_t bytes; };

    void operator()(int n, cudaStream_t stream) const
    {
        if (U == 0) return;
        launch(n, stream, SemZeroList{}, 0);
    }

    // One step of a march from outside, this object made anew for it: which
    // steps of the block are filled follows from n alone. ``back``: the march
    // comes from nt - 1 down, else from 0 up; it skips no step.
    void march(int n, bool back, cudaStream_t stream) const
    {
        if (U == 0) return;
        const bool enter = back ? (n == nt - 1 || n % T == T - 1) : n % T == 0;
        if (!enter) held = n / T;
        launch(n, stream, SemZeroList{}, 0);
    }

    // The step's memsets of ``ranges`` (null pointers skipped), and with
    // ``refresh`` this step's patterns in the same launch.
    void zero(int n, bool refresh, cudaStream_t stream,
              std::initializer_list<Range> ranges) const
    {
        if (U == 0 || !refresh) {
            for (const Range& r : ranges)
                if (r.ptr) cudaMemsetAsync(r.ptr, 0, r.bytes, stream);
            return;
        }
        SemZeroList z{};
        int64_t most = 0;
        for (const Range& r : ranges) {
            if (!r.ptr) continue;
            SWEEP_CHECK(z.count < 6 && r.bytes % sizeof(float) == 0,
                        "sem_src_refresh: at most six float ranges to zero");
            z.p[z.count] = static_cast<float*>(r.ptr);
            z.n[z.count] = static_cast<int64_t>(r.bytes / sizeof(float));
            most = z.n[z.count] > most ? z.n[z.count] : most;
            ++z.count;
        }
        // a float4 a thread over the longest range (grid x holds 2^31 - 1)
        launch(n, stream, z, static_cast<int>((most + 4 * TPB - 1) / (4 * TPB)));
    }

private:
    static constexpr int TPB = 256;
    mutable int held = -1;   // the block of T steps src_blk holds

    void launch(int n, cudaStream_t stream, const SemZeroList& z, int zb) const
    {
        if (n / T != held) {
            held = n / T;
            SWEEP_LAUNCH_ON(sem2d_src_block, (S + TPB - 1) / TPB, TPB, 0, stream,
                wav, blk, S, nt, held * T, T);
        }
        SWEEP_LAUNCH_ON(sem2d_src_refresh, zb + (U + TPB - 1) / TPB, TPB, 0, stream,
            dst, ptr, w, k, blk + static_cast<int64_t>(n - held * T) * S,
            p[0], p[1], p[2], span, U, z, zb);
    }
};

// ``pats``: the struct's source patterns in field order (1 to 3 of them), each
// (B, n_global); ``span`` = B * n_global.
template <class In>
inline SemSrcRefresh sem_src_refresh(const In& in, int nt, int64_t span,
                                     const Buf* p0, const Buf* p1 = nullptr,
                                     const Buf* p2 = nullptr)
{
    SemSrcRefresh r;
    const int64_t U = in.src_dst.numel();
    if (U == 0) return r;
    SWEEP_CHECK(in.src_ptr.numel() == U + 1 && in.src_w.numel() == in.src_k.numel()
                && nt > 0 && in.src_wav.numel() > 0 && in.src_wav.numel() % nt == 0,
                "per-source wavelets: src_dst (U,), src_ptr (U+1,), src_w / src_k "
                "(nnz,) and src_wav (S, nt) do not agree");
    const int64_t S = in.src_wav.numel() / nt;
    SWEEP_CHECK(in.src_blk.numel() >= S && in.src_blk.numel() % S == 0,
                "per-source wavelets: src_blk holds ", in.src_blk.numel(),
                " values, expected whole steps of ", S, " sources");
    SWEEP_CHECK(in.src_dst.element_size() == 8 && in.src_ptr.element_size() == 8
                && in.src_k.element_size() == 4,
                "per-source wavelets: src_dst and src_ptr are int64, src_k int32");
    const Buf* ps[3] = {p0, p1, p2};
    for (int f = 0; f < 3; ++f) {
        if (ps[f] == nullptr) continue;
        SWEEP_CHECK(ps[f]->numel() == span,
                    "per-source wavelets: source pattern ", f, " holds ",
                    ps[f]->numel(), " values, expected B*n_global = ", span);
        r.p[f] = ps[f]->template data_ptr<float>();
    }
    r.dst = in.src_dst.template data_ptr<int64_t>();
    r.ptr = in.src_ptr.template data_ptr<int64_t>();
    r.w = in.src_w.template data_ptr<float>();
    r.k = in.src_k.template data_ptr<int32_t>();
    r.wav = in.src_wav.template data_ptr<float>();
    r.span = span;
    r.U = static_cast<int>(U);
    r.blk = in.src_blk.template data_ptr<float>();
    r.S = static_cast<int>(S);
    r.nt = nt;
    r.T = static_cast<int>(in.src_blk.numel() / S);
    return r;
}

}  // namespace sem2d
