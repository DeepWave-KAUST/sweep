#pragma once
#include "../../../core/input_core.h"
#include "../../../core/outputs.h"
#include "../../../core/runner.h"

namespace acoustic1st3d {

// Acoustic1st3D (3-D first-order variable-density acoustics, cpmls): forward,
// full / boundary-saving / chunked-checkpoint backward.  The recursive
// checkpoint entry is a stub that refuses (Acoustic1st3D.C_HAS_RECURSIVE_CKPT).
ForwardOutputCore forward_core(const ForwardInputCore& in);
BackwardOutputCore backward_core(const BackwardInputCore& in);
BackwardOutputCore backward_bs_core(const BackwardInputCore& in);
BackwardOutputCore backward_ckpt_core(const BackwardInputCore& in);
BackwardOutputCore backward_recursive_ckpt_core(const BackwardInputCore& in);

}  // namespace acoustic1st3d
