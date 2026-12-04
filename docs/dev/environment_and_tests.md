# Environment toggles and consistency testing

This page lists the environment variables that sweep reads and the test suite
that compares the gradient-memory modes of the compiled core. It is mainly for
developers who build the core locally or change a solver.

## Environment toggles

A few knobs stay out of the API because the right value depends on the
machine, not on the problem. All are read once per run. None changes the
numbers: a setting that does belongs in the propagator's config, where it is
recorded with the run. The boundary storage dtype used to be one
(`SWEEP_BOUNDARY_DTYPE`, `SWEEP_FP16_BOUNDARY`); it is
`BoundarySaving(storage_dtype=...)` now, and a set variable is an error.

| Variable | Effect |
| --- | --- |
| `SWEEP_DATASETS_CACHE` | Where `sweep.datasets` caches downloads (see [Datasets](../user-guide/datasets.md)). |
| `SWEEP_JIT_FULL=1` | Developer path: compile the pybind shim against your torch instead of using the ctypes layer over the prebuilt core. |
| `SWEEP_CORE=<path>/libsweep_core.so` | Use a custom CUDA core; its `core.json` sidecar gets the same fit check as the shipped one. |
| `SWEEP_JIT_ALLOW_OLD_CUDA=1` | Try an nvcc 12.0–12.3 for a local core build. |
| `TORCH_CUDA_ARCH_LIST` | Target arch(s) of a local core build; when set it overrides the visible GPU's arch, and it is required when no GPU is visible. |
| `TORCH_EXTENSIONS_DIR` | Where a locally built core is cached. |
| `CUDA_HOME` / `CUDA_PATH` | Toolkit for a local core build, version-checked against torch's CUDA major. |

## Consistency testing

The C memory modes are exercised by `test/solver_gradient_mode_suite.py`. The
suite compares eager gradients against compiled full-wavefield, boundary
saving, and checkpoint modes across interior, finite-difference edge, and
free-surface source placements, and writes per-mode gradient figures to
`test/test_outputs/solver_gradient_mode_suite/`.
