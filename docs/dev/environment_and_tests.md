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

### Gradients of `impl='c'`

A gradient test of `impl='c'` compares the gradient in every model with eager float64 by
the relative L2 error, at a unit source in SI units, and runs at least one case at an
extreme scale: a wavelet of `2**-14` or `2**50`, or a model `2**7` times larger. A cosine
may come on top, never alone: `cos >= 1 - 1e-4` admits a 1.4% error, and the tests that
compared with eager float32 by a cosine, at sources of 1e10 to 1e12, missed the CUDA
core's flush to zero for months. A disagreement that changes with the scale is a bug to
find, not an artefact to scale away. Where the two backwards spend an approximation
differently, as with a quantised boundary-saving ring (the rounding moves both gradients
equally far, but not onto the same grid points), the test compares how far it moves each
one's gradient from its own exact run: `test/sem/test_sem_bs_store_dtype.py`.

Three tests hold this for every equation with an `impl='c'` path, read from the
registries, so a newly wired equation is covered without editing them:

- `test/sem/test_sem_c_gradient_scale.py` (CUDA): every class in `C_SUPPORTED`, against
  eager float64, at a unit wavelet, at `2**50`, and `2**7` times larger at `2**-14` with
  the misfit times `2**40`; `impl='c'` within `max(4 x eager float32's error, 5e-5)`.
- `test/test_c_gradient_scale.py` (CUDA): every FD equation with a `C_NAME`, the
  gradient at `2**-30` times the wavelet, and at the largest power up to `2**50` at which
  eager's stays finite, against `a**2` times the one at 1; `impl='c'` moves by at most
  `max(4 x eager's move, 5e-5)`. A known failure goes in `KNOWN_C_ONLY`, where it must
  keep failing until it is fixed and taken out (`NEAR_BOUND` holds cells of the same
  cause that sit at the bound and may pass). An equation whose model names
  `test/gradient_cases.py:model_arrays` has no recipe for fails until one is added.
- `test/test_gradient_test_criteria.py` (no GPU, runs in CI): fails on a new test file
  that runs `impl='c'`, differentiates, and bounds its gradients by a cosine alone.
