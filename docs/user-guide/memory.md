# Memory-saving features

This page covers how a gradient computation stores or rebuilds the forward
wavefield: full storage, boundary saving and checkpointing, and the options of
each. Read it when a gradient does not fit in GPU memory, or when you choose
between the three modes for an inversion. Forward modelling without gradients
needs none of it.

The gradient-memory mode is a **three-way choice, identical for the eager and
CUDA backends**, and the choice is a type:

```python
memory=Full()                                     # keep the forward wavefield
memory=BoundarySaving(storage="gpu")              # reconstruct from the boundary
memory=Ckpt(mode="chunk", chunks=100)             # rematerialise from checkpoints
```

Left unset, `impl="c"` defaults to `BoundarySaving(storage="gpu")` (fp32 ring;
`Full()` for `ViscoAcoustic` and `DASZhao3D`, which have no compiled boundary
saving) and the eager backend to `Ckpt()`.  The modes are mutually exclusive,
and conflicting requests raise a `ValueError` instead of one path silently
winning.

The mode only matters for a call with gradients, one that autograd records
(grad mode on, and a model or the wavelet requiring grad). A forward-only
call, for example inside `torch.no_grad()` during a line search, has no
backward pass to prepare: under any mode it runs the plain forward steps and
saves no boundary, no checkpoint and no wavefield.

| Feature | Path | Configured by |
| --- | --- | --- |
| Full storage (no reconstruction) | both | `Full()` |
| Boundary saving (GPU, CPU or disk ring) | both | `BoundarySaving(storage=..., storage_dtype=..., ...)` |
| Asynchronous disk prefetch | both (always on for `impl="eager"`) | `BoundarySaving(storage="disk", disk_async_read=True, ...)` |
| Boundary tail truncation (steady-state / freqsel objectives) | `impl="c"` acoustic | `BoundarySaving(tail_steps=...)` |
| Lossless compression of the boundary ring (nvCOMP Bitcomp) | `impl="c"`, template-driver equations | `BoundarySaving(compress="bitcomp", ...)` |
| Chunked checkpointing | both | `Ckpt(mode="chunk", chunks=...)` |
| Checkpoints in host memory ([cost](#ckpt-host)) | both, on CUDA | `Ckpt(chunks=..., storage="cpu")` |
| Recursive (fixed-budget) checkpointing | `impl="c"` | `Ckpt(mode="recursive", count=...)` |
| `torch.compile` on the eager step | `impl="eager"` | `EagerOptions(use_compile=True, ...)` |
| [Several time steps per compiled call](eager-tuning.md#steps-per-call) (default 4 for 2-D gradient rollouts on a GPU) | `impl="eager"`, full tape, checkpointing and boundary saving | `EagerOptions(steps_per_call=...)` |
| [Inductor's C++ wrapper and combo kernels](eager-tuning.md#inductor-options) (default on 2-D grids on a GPU) | `impl="eager"` | `EagerOptions(compile_cpp_wrapper=..., compile_combo_kernels=...)` |

A runnable comparison of these options lives in the
[Memory · strategies notebook](../notebooks/hpc/07_memory_strategies.ipynb), which
exercises full-wavefield, boundary saving, and checkpointing on the same
Marmousi shot and prints the per-mode peak GPU / host memory.

??? note "Details: several forwards before one backward"
    **Several forwards before one backward.** Summing the losses of several
    forwards on one propagator and calling `backward()` once gives the same
    gradient as a backward after each forward — on `impl="c"` in every memory
    mode, and on the eager backend with `Full()` or `BoundarySaving()` (eager
    `Ckpt()` still raises "modified by an inplace operation" when another forward
    runs before the backward).  On `impl="c"` the boundary / checkpoint storage the
    backward reads lives on the propagator: the first forward whose backward is
    still pending uses it, and each further forward allocates storage of its own,
    freed when its backward runs or its graph is dropped — so K pending forwards
    hold K copies of that storage.  A forward → backward loop never allocates more
    than one.  A call under `torch.no_grad()` saves nothing for a backward and
    touches none of this storage, whatever `requires_grad` its inputs carry.
    `ModelParallel` keeps one set per instance and refuses a second forward while
    a backward is pending (see [Parallel](parallel.md)).

??? warning "The older spellings still work, and now warn"
    `memory=MemoryOptions(strategy=..., boundary=..., ckpt=...)` and the flat
    `boundary_saving_config={...}` dict are read exactly as before and emit a
    `DeprecationWarning`; the removal criterion is written next to the shim.
    `use_ckpt=` is **not** deprecated — it stays a plain supported keyword.

    Three rules make that resolution predictable:

    * **An off-switch means `'full'`, not "the other trick".**  `use_ckpt=False`
      (or `boundary_saving_config={'enabled': False}`) with nothing else selects
      full-wavefield storage on both backends — the long-standing meaning of
      `impl='c', use_ckpt=False`.  The implicit backend default applies only when
      no gradient-memory knob is passed at all.
    * **A request is honoured, not out-voted.**
      `boundary_saving_config={'enabled': True}` now really runs the boundary
      backward; it used to lose silently to the `use_ckpt=True` default, so
      scripts that thought they were measuring boundary saving were checkpointing.
    * **`memory=` may sit next to a legacy knob when they agree.**
      `memory=BoundarySaving(), use_ckpt=False` states one intent twice and is
      accepted; `memory=BoundarySaving(), use_ckpt=True` contradicts it and
      raises.  Where both carry detail, `memory=` wins.

    Tail truncation has a legacy dict spelling too — `boundary_saving_config=
    {'enabled': True, 'tail_steps': K}` is equivalent to
    `BoundarySaving(tail_steps=K)`.

## Checkpoints in host memory {#ckpt-host}

`Ckpt(chunks=..., storage="cpu")` keeps the checkpoints in host memory, so the GPU memory of a
gradient no longer grows with the number of time steps. With `impl="eager"` on a V100 and a
checkpoint every 25 steps it cut the peak by 65-92 % (1024² `Acoustic` and `Elastic`, 128³
`Acoustic3D`). The cost: a step takes 20-30 % longer, and the host memory grows by about
twice what the GPU saves. Longer chunks make fewer copies.

On a CPU or MPS device `impl="eager"` accepts the option and nothing changes: the checkpoints are
in host memory already. `PropJax` and the domain-decomposed eager driver refuse it.

## Boundary saving next to the PML (eager and JAX) {#bs-near-pml}

On `impl="c"` boundary saving matches `Full()` to rounding on every cell.

On `impl="eager"` the first-order equations (`Acoustic1st`, `Elastic`,
`ElasticVRR`, `ElasticBorn`, `DASMu`, their 3-D forms, and the first-order
equations of `sweep.symbolic`) match it to rounding on every cell too, but for
one line: the outermost cells on the bottom and on the far side of each
horizontal axis.  There the `vp` gradient is at rounding and the gradients of
the other models are slightly off, less the wider the PML:

| PML | Largest error on that line (`vs`, `rho`) |
| --- | --- |
| 10 cells | 1 % (`ElasticBorn` 1.3 %) |
| 20 cells | 0.1 % (`ElasticBorn` 0.16 %) |
| 50 cells (2-D) | 0.01 % |

With a PML of about 10 cells, use `Ckpt()` or the `boundary_buffer` below where
that line matters.

Two cases match to rounding everywhere except the cells next to an absorbing
face, the outermost `M` cells (`M = spatial_order // 2`; `M + 1` for
`Acoustic1st` and `ElasticVRR`):

- the second-order equations on `impl="eager"`;
- every equation on `PropJax`.

There the backward pass re-runs each step from a reconstructed state without the
C-PML memory and without the PML cells beyond the saved ring, so the model
derivative of those cells reads slightly wrong values.  The error grows towards
low frequencies.

The default keeps this error.  To remove it, pass a sigma=0 buffer of `M + 1`
cells:

```python
PropTorch(eq, ..., impl="eager", memory=BoundarySaving(),
          boundary_buffer=3)                      # M + 1 at spatial_order=4
```

With the buffer:

- The cells with the error then fall in the buffer, whose gradient is cropped,
  and the gradient matches `Full()` to rounding on every physical cell (checked
  in fp64 for every equation with eager boundary saving).
- The buffer moves the PML ramp out by `M + 1` cells, so the solution itself
  changes at the level of the PML's reflection (the records by 3e-6 to 2e-3
  relative in our tests), and each absorbing axis grows by `2(M + 1)` cells.
- It cannot be combined with `topography=` yet.
- `impl="c"` needs no buffer, and the eager default `Ckpt()` is exact without
  one.
- `AcousticVRR` has no compiled kernel: when its outermost cells matter, use
  the buffer or `Ckpt()`.

??? note "Measured: the size of the error and its effect on an inversion"
    The error on the outermost line of cells, relative to the gradient on that
    line (order 4, float32, 50 x 90 cells of 12.5 m, a 30-cell PML unless
    noted; the range is over the sides):

    | Equation | 2.5 Hz | 10 Hz |
    | --- | --- | --- |
    | `Acoustic`, eager | 0.6-0.7 % (0.6-5 % on 32 x 40 cells with a 20-cell PML) | 0.04-0.2 % |
    | `AcousticVRZ`, eager | rounding | rounding |
    | `AcousticVRR` (`vp`), eager | 40-65 % | over 80 % |

    The first-order equations on `PropJax` keep an error that `impl="eager"` had
    up to 0.3.8.  With eager it was 12.5 % (`vp`) and 19.3 % (`vs`) of the
    gradient on the bottom row, in the first batch of an elastic Marmousi
    inversion: 8 shots, data low-passed at 1.5 Hz, a 50-cell PML.  The lower the
    frequency the larger it was; only 1.5 Hz, 2.5 Hz and unfiltered data were
    compared.

    In a 300-iteration Adam FWI of a downsampled Marmousi with absorbing faces on
    all four sides, `Acoustic` with boundary saving ended at most 2.3 m/s from the
    `Full()` result, with the same model error.  `AcousticVRR` drove its outermost
    cells to the velocity bounds and ended with a model error about 4 % larger.

## Custom gradients and `imaging()` under boundary saving (eager) {#bs-custom-gradient}

`register_gradient(...)` and `imaging()` call `fn(forward, adjoint, models, dt,
dh)` at every time step (see the
[custom gradient notebook](../notebooks/imaging/14_custom_gradient.ipynb)).
With `memory=Full()` the eager backend keeps every step's fields on the
autograd tape for these calls. With `memory=BoundarySaving()` it calls `fn`
inside the boundary-saving backward instead. Each step is rebuilt from the
saved ring and re-run under autograd, and `fn` receives that step's forward
and adjoint fields, which are freed before the next step. `memory=Ckpt()` is
refused in gradient mode. `imaging()` under `Ckpt()` keeps the full tape.

```python
solver = PropTorch(eq, ..., impl="eager", memory=BoundarySaving())
solver.register_gradient("vp", fn, mode="gradient")
```

`adjoint[name]` is the same in both modes: the derivative of the loss with
respect to the field that the step outputs, including its use later in the
same step (for staggered grids, the stress update reading the new
velocities). Models without a registered `fn`, and the wavelet, keep their
autograd gradients.

Peak GPU memory for `ElasticBorn` on 420 × 720 cells with 50 PML cells on
each side, `fn` reading four fields, fp32, no `torch.compile`, V100:

| Memory mode, gradient | nt = 400 | nt = 5000 |
| --- | --- | --- |
| `BoundarySaving()`, autograd gradient | 0.40 GB | 1.79 GB, 60 s |
| `BoundarySaving()`, registered gradient | 0.40 GB | 1.79 GB, 66 s |
| `BoundarySaving()`, `imaging()` | 0.38 GB | 1.76 GB, 64 s |
| `Full()`, autograd gradient | 8.7 GB | not run |
| `Full()`, registered gradient | 16.4 GB | about 200 GB (41 MB per step) |
| `Full()`, `imaging()` | 7.9 GB | not run |

What `fn` receives:

- The adjoint fields are the same as under `Full()` on every cell, including
  the absorbing layer.
- The forward fields are the same as under `Full()` to fp32 rounding inside
  the model and in the saved ring around it (`M` cells; `W + M` cells with
  `boundary_buffer=W`).
- Further into the absorbing layer the forward fields are wrong, because the
  backward has no C-PML memory to rebuild that layer. In our tests they stay
  finite and of the same order as the true fields. They are largest in the
  first time steps: up to 0.4 of the maximum inside the model for `Acoustic`
  and `Elastic`, and 2.8 for the scattered fields of `ElasticBorn`, against
  0.2, 0.1 and 0.9 under `Full()`.

The registered gradients and images match `Full()` on every model cell (1e-7
to 1e-5 of their maximum for `Acoustic`, `Elastic` and `ElasticBorn`). This
holds when `fn` combines each cell only with cells within `M` of it, as the
usual imaging conditions do. For a second-order equation the gradients left to
autograd keep the error on the outermost `M` cells described
[above](#bs-near-pml).

A `fn` that mixes cells across the whole grid, such as a P/S split by FFT or a
normalisation by the global maximum, carries the wrong absorbing-layer values
into the model. Zero or crop the forward fields outside the model before such
an operation. For a taper instead of a hard cut, pass `boundary_buffer=W` and
taper within the `W + M` exact cells. For the P part of `vx` in an `Elastic`
run, the FFT on the whole grid differed from `Full()` by 3 % to 56 % of its
maximum inside the model (steps 200, 600 and 1500 of 3000). After the fields
outside the model were zeroed in both runs, the two differed by 4e-7 to 7e-6.
Zeroing changes the projection near the edges of the model under `Full()` as
well, so compare against a reference computed the same way.

## Boundary tail truncation (`BoundarySaving.tail_steps`)

For **steady-state objectives** — frequency-selection / DFT-comb FWI, where the
loss reads only the **last** `n_probe` samples of the record and the adjoint
source is therefore zero everywhere earlier — the reverse sweep does not need
to walk the whole record.  `tail_steps=K` makes the forward save only the last
`K` steps' boundary strips and stops the backward after them:

```python
memory=BoundarySaving(storage="gpu", tail_steps=n_probe + margin)
```

- **The forward physics is unchanged** — the wavefield still runs the full
  record so the steady state can ring up.  Only the saved/reconstructed step
  range shrinks, so both the backward wall time and the one-shot boundary
  buffer drop by roughly `1 - K / nt` (measured: 74 % backward time and 75 %
  buffer at `K/nt = 25 %`).
- The restore at reverse step `it` consumes the strip saved at forward step
  `it - 1`, so one saved step is spent on alignment: the **effective reverse
  depth is `K - 1`** — budget it inside `margin`.
- **`margin` is physical**: the dropped gradient term is exactly the
  adjoint × ring-up-transient correlation that steady-state methods discard,
  and it decays as the adjoint field drains through the absorbing boundary.
  Sweep the margin once per setup: on a ramped-sine test the truncated
  gradient converges monotonically to the full one
  (cos 0.992 → 1.000000 for margin 0 → 800 steps on a 140×160 grid).
- **Do not use it with impulsive-source objectives**: there the early
  adjoint–forward correlations are real gradient content and the truncated
  gradient is genuinely different (cos ≈ 0.1 in the same test).
- Scope: `impl="c"` Acoustic 2-D/3-D with the boundary-saving backward, any
  `storage`/`storage_dtype`.  Checkpointing, the eager backend and the other
  equations raise `NotImplementedError`/`ValueError` rather than silently
  ignoring the option.  Unset (`None`, the default) is bit-exact legacy
  behaviour, and `tail_steps >= nt` degenerates to it bitwise.
- **Domain decomposition composes**: `ModelParallel` inherits `tail_steps`
  from the wrapped propagator's memory config exactly like
  `storage`/`storage_dtype`, shrinks every tile's boundary ring to `K`
  steps, and stops the lockstep reverse halo loop at the same global step
  on every rank (the stop index is derived from `(nt, tail_steps)`, which
  are identical across ranks by construction, so no rank can be left
  waiting in an exchange).  The truncated DD gradient is bit-exact against
  the truncated single-domain gradient on fp32 boundaries
  (`test/test_dd_tail_two_tile.py`, `test/dd_tail_nccl_check.py`).

## Boundary ring compression (`BoundarySaving.compress`) {#bs-compress}

`compress="bitcomp"` runs every chunk of the saved boundary through nvCOMP's
lossless Bitcomp coder on the copy stream, and keeps the packed bytes instead
of the chunk: in a device arena (`storage="gpu"`), a pinned host arena
(`storage="cpu"`) or one sparse file (`storage="disk"`).  It is lossless, so
the gradient is **bit-identical** to the same `storage_dtype` without it
(`test/test_boundary_compress.py` asserts `torch.equal` on every storage);
what changes is bytes, and it composes with `storage_dtype`:

```python
memory=BoundarySaving(storage="gpu", storage_dtype="int8",
                      compress="bitcomp", compress_budget=0.6)
```

- **What it saves.**  Packed bytes as a fraction of the ring (measured, one
  shot, `transfer_interval=16`):

  | problem | int8 | fp16 | bf16 | fp32 |
  | --- | --- | --- | --- | --- |
  | Overthrust crop, 3-D acoustic, 100x160x160, 800 steps | 52 % | 54 % | 51 % | 60 % |
  | SEG/EAGE Salt crop, 3-D acoustic, 100x160x160, 800 steps | 37 % | 43 % | 46 % | 52 % |
  | Marmousi2 at 25 m, 2-D elastic (five fields), 2000 steps | 28 % | 28 % | 29 % | 33 % |

  `storage_dtype="int8"` is itself 25 % of fp32, so int8 + compress is 7-14 %
  of an fp32 ring.  The coder is told the element width, which is why an fp32
  ring packs at all (its exponents are smooth).  The ratio of a run is
  `propagator.last_boundary_compress_ratio` (uncompressed / packed) and
  `propagator.boundary_compress_report()` gives it per face.
- **`compress_budget`** (`storage="gpu"` / `"cpu"` only): the arena is
  allocated up front at this fraction of the uncompressed ring (plus the
  int8 / fp16 scales, which ride along uncompressed), since the packed size
  is only known as the forward runs; the bytes a run saves are
  `1 - compress_budget` of the ring, not the ratio it happens to reach.  A run
  that overflows it raises, naming the live set that did not fit and the
  budget it needed.  The disk file is sparse and takes no budget.
- **Chunking.**  The chunk is `transfer_interval` steps (the ring's slot);
  with `storage="gpu"` the knobs `transfer_interval` / `ring_buffers` apply
  as on the staged storages and default to 16 / 2.  `storage="disk"` needs
  `disk_async_read=True` (the packed chunks are fetched by the reader
  thread).  Cost: compressing a chunk is one batched kernel on the copy
  stream per `transfer_interval` steps; it overlaps the next chunk's
  compute, and the per-step save / restore kernels are untouched.
- **When it pays.**  The chunk kernels hide behind compute only when there
  is compute to hide behind.  Measured per-step cost of `compress` (forward
  with saving + backward, int8 ring, RTX 6000 Ada): a step of 0.06-0.14 ms
  (small 2-D grids, a 48x64x64 3-D box) pays 2-8 %, a 0.5 ms step
  (100x160x160) about 1 %, a step of 1.8 ms and up (160x256x256 and
  larger) 0.3 % or less.  Use it where the ring is what limits the problem
  size, not on a small model that fits anyway.
- **Dependency.**  The library is loaded at run time from the
  `nvidia-nvcomp-cu12` wheel (`import nvidia.libnvcomp`) or
  `SWEEP_NVCOMP_LIB=/path/to/libnvcomp.so.6`; nothing falls back, a missing
  library raises `ImportError`.
- Scope: `impl="c"` on a CUDA device, the equations on the shared template
  drivers (Acoustic 2-D/3-D, Elastic 2-D/3-D, the staggered TTI and VRR
  families, DASMu, AcousticVTI, ViscoElastic; `cuda_layout.supports_boundary_compress`).
  The hand-written drivers, the eager backend and the host core raise
  `NotImplementedError` rather than ignoring the option.  `ModelParallel`
  inherits it per tile like `storage_dtype`.  Worked example:
  [Compress the saved boundary with nvCOMP](../notebooks/hpc/35_boundary_ring_compression.ipynb).

??? note "Details: what the arena holds, and how to set the budget"
    **What the arena holds, and how to set the budget.**  With a ring as
    long as the record every chunk stays: the arena holds the whole forward
    packed, and `compress_budget = 1 / ratio` fits.  A ring refilled per
    segment (`ModelParallel(segment_steps=K)`: the ring is `K + 1` steps and
    the forward overwrites it) holds only the chunks the ring still covers,
    at most `ceil((K + 1) / transfer_interval) + 1`; older chunks are
    evicted and the arena is allocated circularly, which can waste up to one
    packed chunk at the wrap.  The budget therefore multiplies that live
    window plus one chunk, so `1 / ratio` of the *live set* fits here too.
    Read the budget off a run instead of guessing it:
    `propagator.boundary_compress_report()` returns, besides the per-face
    bytes of the chunks in the arena *now* (`ratio`), the fullest live set the
    last call held at any time (`peak_ratio`, `peak_bytes`: for a segmented
    ring the forward's last segment or whichever refill packed worst, since
    the backward replays the segments in reverse and leaves the first,
    quietest one in the arena) and `budget_needed`, the `compress_budget`
    that set needed without margin; set about 10 % more.
    `propagator.last_boundary_compress_ratio` is `peak_ratio`.  Under
    `ModelParallel` the store lives on the captured tile params, so call
    `ddp.boundary_compress_report()` / `ddp.last_boundary_compress_ratio` on
    the wrapper (per rank; ranks differ, take the lowest ratio).  Each chunk's
    index row records the steps it was compressed with, so segment ends need
    not align with `transfer_interval`.
