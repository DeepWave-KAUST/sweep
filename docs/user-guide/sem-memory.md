# SEM: speed and memory

How fast the two backends step, how shots batch, and how boundary saving cuts the
backward's memory. The solver itself is in the [SEM propagator](sem.md) guide.

## Speed and memory on `impl='eager'`

`impl='c'` advances a time step with a few fused CUDA kernels. `impl='eager'`
runs the same step as PyTorch operations, about 110–260 kernels per step for the
C-PML equations, so on a GPU its time at small and medium sizes goes to the host
work of issuing them, and at large sizes to the memory traffic between them.
Three things speed it up, and they combine:

- **Compiling the step.** By default the step is compiled with `torch.compile`,
  as on PropTorch (here from torch 2.0, PropTorch's from torch 2.6);
  `eager_options=EagerOptions(use_compile=False)` runs it as it
  is, and the other `compile_*` options of `EagerOptions` pass through. Inductor
  fuses the pointwise work, and when it compiles for CUDA the GLL
  reference-derivative contractions are written out as multiply-adds that it
  fuses with the gather before them and the pointwise work after them. The 3-D
  deformed classes with a C-PML keep them as batched matrix products: there the
  inverse Jacobian makes every physical derivative read all three reference
  directions, and the fused form, one large kernel, ran 1.4 to 6 times slower.
  The first
  call compiles, and so does the first call with a new grid size, shot count,
  dtype or set of models that require grad; each says so on stderr before it
  starts, and later calls reuse it. With gradients, the first steps of a rollout
  run uncompiled until the fields' `requires_grad` flags stop changing, as on
  PropTorch, so that a rollout compiles one graph. On the CPU, Inductor
  builds C++ with `torch._inductor.config.cpp.cxx` (seeded from `$CXX`), which
  must accept `-std=c++20` (g++ 10 or newer); when the compiler fails, the call
  warns once and runs the step uncompiled. The vmapped multi-shot batch of
  boundary saving runs uncompiled, and the CUDA-graph modes (`reduce-overhead`,
  `max-autotune`) go with `Full()` only.
- **`memory=Ckpt(chunks=K)`** — eager's default, with `K = 8` — checkpoints a
  single shot, or each shot of a per-shot model batch: the forward pass keeps one state every `K` steps, and
  the backward pass recomputes each chunk under autograd. Peak memory is `nt/K`
  states plus one chunk's tape. On CUDA each chunk is captured once per call as
  a CUDA graph and replayed `nt/K` times, so the time loop issues no kernels
  from the host. First derivatives only (`create_graph=True` raises; second
  derivatives need `Full()`).
- **The C-PML on the absorbing band only.** The elastic C-PML equations
  (`ElasticSEM2DDeformed`, `ElasticVSSEM2DDeformed`, `ElasticVTISEM2DDeformed`,
  `ElasticTTISEM2DDeformed`, `ElasticVSSEM3D`, `ElasticVSSEM3DDeformed`) run the bare
  operators on the interior elements and the C-PML terms on the band elements, as the CUDA
  kernels do, on meshes with at least 40000 interior elements (an 801 × 1601
  grid has 80000). On smaller meshes the extra element pass costs about as much
  as it saves, or more, so they keep the full-mesh step;
  `equation_options={"band_split": True}` (or `False`) overrides the choice.

Measured on an RTX 6000 Ada (48 GB) for one shot, order 4, fp32, a free surface
on top and the C-PML on the other sides, `nt` from 64 to 640 — forward / forward +
backward in ms per time step, and in parentheses the peak GPU memory of the
forward + backward call in GB:

| ms per step (peak GB) | 2-D elastic, 201 × 401 | 2-D elastic, 801 × 1601 | 3-D elastic VS, 49³ |
| --- | --- | --- | --- |
| `impl='c'`, `Full()` | 0.025 / 0.060 (3.2) | 0.24 / 0.89 (20.4) | 0.30 / 0.83 (20.9) |
| `impl='c'`, `BoundarySaving()` | 0.025 / 0.12 (1.2) | 0.24 / 1.39 (3.4) | — |
| eager, `use_compile=False`, `Full()` | 1.92 / 7.98 (8.3) | 2.65 / 11.33 (37.8) | 2.38 / 9.37 (35.7) |
| eager, `Full()` | 0.59 / 1.85 (6.8) | 0.67 / 2.65 (21.7) | 0.66 / 2.41 (16.3) |
| eager, `use_compile=False`, `Ckpt(chunks=8)` | 0.41 / 1.47 (1.3) | 1.48 / 5.65 (3.9) | 0.80 / 3.36 (7.9) |
| eager, `Ckpt(chunks=8)` (the defaults) | 0.072 / 0.33 (1.2) | 0.48 / 2.17 (3.5) | 0.42 / 1.53 (7.7) |

On a Hex27 mesh, `ElasticVSSEM3DDeformed` runs the same CUDA time loop as
`ElasticVSSEM3D`; its four element kernels apply the full 3 × 3 inverse Jacobian at
every GLL node instead of the Hex8 kernels' one scale factor per axis. On an A100
(order 4, C-PML on five sides, 10³ and 16³ elements, 400 steps) that took 1.15–1.3×
the Hex8 time on the same number of elements, at the same peak memory.

The velocity-stress classes on `impl='c'` (2-D and 3-D, isotropic, VTI / TTI and
visco-elastic) have no boundary saving; their adjoint needs, per step, the velocities
and the stretched velocity gradients, several times the state. `memory=Full()` keeps
them for the whole record. `memory=Ckpt(chunks=K)`, PropSEM's default there with
`K = 64`, keeps the state at the start of every `K`-step chunk instead and reruns each
chunk in the backward pass (one more forward pass in all), with the same records and
gradients up to the kernels' run-to-run rounding (`test/sem/test_sem_c_vs_ckpt.py`).
On an A100, one forward and backward call with the default options:

| | `impl='eager'` (compiled, `Ckpt(8)`) | `impl='c'`, `Full()` | `impl='c'`, `Ckpt(64)` |
| --- | --- | --- | --- |
| `ElasticVSSEM2DDeformed`, 401 × 801, 2000 steps | 2.28 s, 7.3 GB | 0.81 s, 23.3 GB | 1.16 s, 1.8 GB |
| `ElasticVSSEM3DDeformed`, 65³, 1000 steps | 9.84 s, 12.5 GB | 0.91 s, 36.4 GB | 1.32 s, 4.4 GB |

Where the equation has CUDA kernels (the `impl="c"` column of the
[equation table](equations.md#sem-family-spectral-elements)), `impl='c'` is the
faster backend: in the table the fastest eager configuration takes 1.4–2.9× as
long per forward step, and 1.5–2.8× as long per forward + backward step as
`impl='c'` with `BoundarySaving()` (1.8–5.5× against `Full()`). `impl='eager'`
runs everything else: the equations without CUDA kernels
(`AcousticSEM2DDeformed` and `ElasticSHSEM2DDeformed`), the CPU, fp64,
[wavefield snapshots](sem.md#wavefield-snapshots) and second derivatives
(`create_graph=True` with `Full()`). On a GPU, its defaults — the compiled
step and `Ckpt(chunks=8)` — are its fastest configuration for single shots, at
about the memory of `impl='c'` with `BoundarySaving()`. Longer chunks cost more
there: the CUDA graphs are rebuilt per call, at a cost that grows with the
chunk (2-D elastic at 201 × 401, nt = 1000, one forward + backward call on an
A100: 0.51 / 0.61 / 0.81 s for chunks of 8 / 32 / 100 steps, 1.24 s with
`Full()`). On large 3-D meshes the step is bound by the GPU rather than by
issuing kernels, the graphs save little, and the recomputation can make `Ckpt`
slower than compiled `Full()` (1.35× for 3-D acoustic at 81³ on an H100), which
is the faster choice there where its tape fits in memory.

## Shot batching on `impl='c'`

A multi-shot call — `sources` of shape `(nshots, ndim)` — executes as **one
batched CUDA kernel sequence** (`gridDim.y = B`) instead of a per-shot Python
loop. The SEM CUDA backend is launch-bound (many small kernels per time step),
so folding `B` shots into each launch is the main throughput lever:

| B | forward (vs loop) | forward + backward (vs loop) |
| --- | --- | --- |
| 4 | 1.8× | 1.7× |
| 8 | **2.2×** | **1.7× (save-all) / 2.4× (boundary saving)** |
| 16 | **2.4×** | 2.2× (boundary saving) |

(RTX 6000 Ada, 153×401 grid, order 4, nt=1000, ms/shot; the forward keeps
improving with B, the backward saturates around **B ≈ 8** once the grid fills
the SM occupancy.)

The batch engages when all of these hold — otherwise the call falls back to
the per-shot loop, which is equally correct, just unamortised:

- the equation's CUDA path is batch-capable (today: the three 2-D C-PML
  paths — acoustic-potential, the coupled fluid-solid `AcousticElasticSEM2D`
  whose ~15–20 launches per step made its per-shot loop the most launch-bound
  of all, and the standalone elastic `ElasticSEM2DDeformed`);
- every shot has the **same receiver rows** (a fixed spread, or a streamer in
  window-local coordinates);
- `memory` is `None` or `'boundary'`;
- the wavelet is `(nt,)` shared or `(nshots, nt)` per-shot.

Gradient semantics are unchanged from the loop: a model tensor shared by the
whole batch accumulates the **sum of the per-shot gradients** — exactly what
autograd gives a tensor reused across a loop — and this is pinned by tests
against the per-shot reference at the CUDA-atomics noise floor.

The fluid-solid and elastic batches carry every receiver component (and the
derived `p`/`vx`/`vz`) through one kernel sequence, and always share **one
model** across the batch — their kernels have no per-shot-material axis, so a
per-shot model stack declines the batch and runs the per-shot loop instead
(only the acoustic-potential path takes per-shot materials, `Bm == B`). Measured
on an OBN-FWI-sized problem (2584 elements, order 4, nt=1800, B=8, boundary
saving, RTX 6000 Ada), one forward+backward iteration:

| mode | ms/iter | vs loop |
| --- | --- | --- |
| per-shot loop | 3804 | — |
| **batched** | **1173** | **3.2×** |
| batched + CUDA graph | 1052 | 3.6× |

(The standalone elastic batch measures **2.2×** on the same problem size —
fewer launches per step than the coupled system, so less dispatch to
amortise.)

The optional CUDA-graph layer on top captures the whole batched loop once and
replays it (`SEMGraphGradRunner(prop, memory='boundary', batch=props)` — one
graph covers every shot). After batching it only adds ~1.1×: the batch has
already amortised most of the launch dispatch. It stays opt-in — a graph pins
a private memory pool and freezes geometry/nt at capture.

## Boundary saving

`memory=BoundarySaving()` runs the backward pass by **reconstructing** the wavefield
instead of keeping the full autograd tape: the forward stores only the C-PML
**band ring** per step (the absorbing band is the one region the reverse time
march cannot recompute) plus the final field levels, and the backward marches
the interior back exactly. Peak memory goes from O(nt · n_global) to
O(nt · |band|) — the seismograms are unchanged and the model gradient is
pinned to the full tape at the run-to-run noise floor by the test suite.

```python
from sweep.propagator import BoundarySaving

solver = PropSEM(..., memory=BoundarySaving())                       # fp32 ring
solver = PropSEM(..., memory=BoundarySaving(storage_dtype="int8"))   # 4× smaller ring
```

Coverage differs by backend — the [equation table](equations.md#sem-family-spectral-elements)
carries the per-equation column:

| Backend | Coverage |
| --- | --- |
| `impl='eager'` | every equation but the dissipative ones (visco-elastic, visco-acoustic, Biot), which refuse it: stepping their attenuation or drag back amplifies the round-off |
| `impl='c'` | the five C-PML paths: `AcousticPotentialSEM2D`, `ElasticSEM2DDeformed`, `AcousticElasticSEM2D` (each requiring their C-PML), `AcousticSEM3D`, `AcousticSEM3DDeformed` |

Elsewhere `impl=None` runs the equation on eager, and `impl='c'` raises
`NotImplementedError` when the `PropSEM` is built — the kernels once accepted
it and silently ran the full tape, which looked like it worked.

Knobs:

- `BoundarySaving(storage_dtype='bf16' | 'int8')` — low-precision rings,
  wired on **every** C-PML path (acoustic 2-D/3-D, elastic, fluid-solid, and
  their decomposed twins). What it costs differs sharply by path — see [Ring
  precision](#ring-precision) — and the constructor's `bs_store_dtype_elem` sets a separate
  dtype for the ELEMENT rings (`impl='c'`). In the
  shot batch the int8 quantisation scale is **per (field, step, shot)**, so one
  loud shot cannot degrade a quiet shot's reconstruction. `'fp16'`, which
  PropTorch takes, is refused: a plain fp16 ring flushes the SEM's small field
  values to zero (2-D elastic gradients came out 15% off), where `'bf16'` keeps
  fp32's range.
- `bs_band_mode='full' | 'rim'` (constructor) — what the ring covers: the whole
  band (default) or only its first element layer, the one touching the model.
  Both give the full-tape gradient over the whole model. See [Rim mode](#rim-mode).

### Ring precision

- **Keep the source outside the band** for `int8`. int8 keeps one amax per
  (field, step) over the saved set, so a source inside it quantises every other
  node toward zero. A band large enough to hold the source is most of the
  domain, where boundary saving saves little anyway; keep fp32 there.
- **Acoustic and fluid-solid rings** take `bf16` and `int8` at the fp32 ring's
  own reconstruction error.
- **Elastic**: all-int8 is about 8× less accurate than bf16, and the whole cost is
  the two `u` node rings (18% of the ring memory). Store the element rings in
  int8 and the rest in bf16 (the flag is refused on paths that ring nodes only).
- **3-D**: the C-PML rim is a shell on five faces, so the band is a large part of
  small volumes (65% of a 25×49×129 grid); the saving grows with the domain.

```python
prop = PropSEM(..., impl="c", memory=BoundarySaving(storage_dtype="bf16"),
               bs_store_dtype_elem="int8")   # elastic: 160 MB vs 224 (bf16), 143 (int8)
```

The measurements, and the reverse-march stability behind boundary saving, are in
[Validation](sem-validation.md#boundary-saving-reconstruction).

### One index set per field

The acoustic paths (2-D potential, 3-D, and their DD strips, `impl='c'` and
`'eager'`) do not ring every saved field on the whole band. A C-PML memory
field `psi_x` / `zeta_x` is updated as `b_x · (…) + a_x · psi_x` from a zero
start, so it is **exactly zero** wherever `b_x == 0` — on the whole band except
the two x-slabs — and storing it there stores zeros. Each memory field
therefore rings only the band nodes its own coefficient is non-zero on
(`band_idx_x/y/z` in the consts); the wavefield itself keeps the whole band.
The union of the three slabs is about 2.4× any one of them, so the seven 3-D
rings shrink from `7 · |band|` to about half (measured: 244,699 → 122,077
node-slots on a 33³ grid; DD rank memory for forward + backward 921 → 581
B per global node at 161³). In `'rim'` mode they cover the band's first
element layer only, like the wavefield ring. Nothing changes in
what is reconstructed — `test_sem_bs_ring_split.py` checks on the stored
bytes that the dropped entries were all zero, and the eager path is bitwise
identical to the old layout.

### The memory fields live on their slabs

The same fact shrinks the fields themselves, not just their rings. On the
3-D acoustic C path (`AcousticSEM3D`, `AcousticSEM3DDeformed`, single domain
and every DD strip) the fifteen per-node arrays that carry `psi_d`, `zeta_d`,
their double buffers and `a_d·psi_d` used to be `n_global` long each — 60
bytes per node holding zeros on ~93% of a production grid. Each is now
stored only on the index **slab** of its axis, the planes on which some node
has `b_d ≠ 0`; the node numbering `g = (iz·ny + iy)·nx + ix` gives the slot
arithmetically from one short table per axis, so there is no per-node map.
The kernels' floating-point work is unchanged (the SASS of both layouts has
the same multiset of fp32 arithmetic instructions; the additions are the
integer divisions of the slot arithmetic), and what they no longer store is
exactly the `+0.0` the full arrays held, checked bitwise on the full-length
tapes with the wave inside the layers. Measured on one RTX 6000 Ada rank:

| forward-only | full layout | slabs |
|---|---|---|
| 193³ nodes (`nex=48`) | 180.2 B/node | **131.0** B/node |
| 257³ nodes (`nex=64`) | 177.2 B/node | **125.9** B/node |
| forward + backward, boundary saving, 161³ | 580.6 B/node | 554.3 B/node |

The saving grows with the grid (the slabs are a fixed number of planes); at
the 1000³ scale it is ~58 B/node. The backward's six restores and three
products follow the same layout. A save-all tape (no boundary saving,
gradient requested) keeps the full layout, since the tape copies whole
arrays — production runs boundary saving, where the slabs apply.

The backward's twelve adjoint carries (`lpsi_d`, `lzeta_d` and their double
buffers, 48 B/node) live on the slabs too. They are a different case: off
the layer they are **not** zero — the adjoint update accumulates
`a_d·(λ + lap)` there with `a_d = 1` — but they are dead, consumed only as
`b_d·λ` with `b_d = +0.0`. Dropping them changes no value; it can change the
sign of an exact-zero product, which nothing downstream can see. The check
is bit for bit where that is attainable: one reverse step is run on the same
input in both layouts (the full copy carrying random values off the slabs)
and the node kernels' outputs compared bitwise, differing at most in ±0.0.
The assembled adjoint sums `lapx/y/z` stay full-length: they cross the DD
cuts. The 2-D acoustic path keeps its full-length carries, but no longer
allocates three scratch arrays (`apsi_x`, `apsi_z`, `w_sum`, 12 B/node) that
its C entries never read or wrote — proven by filling them with NaN.

### One driver for 3-D acoustic

On CUDA the 3-D acoustic C-PML families (`AcousticSEM3D`,
`AcousticSEM3DDeformed`) have a single driver: the strip driver of
`sweep.sem.dd`. `PropSEM.forward` runs it with one strip, placing sources
and receivers as point stamps (Lagrange weights over one element, since
grid positions are not GLL nodes); `SEMModelParallel` runs the same driver
with `px` strips, and the low-level `SEMCudaPropagator.forward` (a built
equation, no `PropSEM`) reaches it through `SEMModelParallel.for_equation`
and `run`. The fused single-domain driver it replaced built the
global equation first and was measured slower and heavier (129³, nt=60:
backward −15% to −22%, peak memory −43% to −52% with the strip driver).
Only at very small grids does the Python-stepped loop show its ~40 µs per
step. Per-shot model batches (a leading batch axis on the model) still take
the equation path.

### Where the CUDA drivers live

Each equation family's autograd Functions sit in one module of
`sweep/sem/drivers/` (`acoustic2d`, `acoustic3d`, `elastic2d`,
`fluid_solid`, `vs2d` for the 2-D velocity-stress family, and `bare` for the
paths without a C-PML and the 3-D velocity-stress classes, whose chunked
checkpoints both velocity-stress modules take from `vs_chunks`) — the fused
single-domain Function (the C entry runs the time loop) next to the strip
Function `SEMModelParallel` steps (Python runs the stepped entries with one
exchange per assembly). A module names
its struct field families once and fills the forward and backward input
structs through `sweep/sem/cdrive.py`: `fill` copies the constant tables,
`Alloc` hands out the per-step buffers (families a C entry re-zeroes
together are the rows of one buffer, so one memset covers them),
`check_filled` refuses to call a C entry with a field left unset (an unset
tensor is a null pointer on the other side), and the forward's saves reach
the backward by name (`take` / `give`) rather than as a positional tuple.
`prop_c` and `dd` re-export the Functions, so `SEMCudaPropagator`,
`SEMModelParallel`, the shot-batch path and the graph runner see no change.
The constant tables a Function reads come from one builder per family: on
the fused side `SEMCudaPropagator._consts_*` on top of `_ConstsBase` (the
receiver gather, the source patterns, the ibool and geometry casts and the
scalar tail, gathered once per call), on the strip side
`SEMModelParallel._consts_*` on top of `_Strip` — each a single dict
literal with the source of every C-side value beside its key.

The kernels are entries of the same torch-free core as the FD equations
(`libsweep_core.so`): kind 3 of the C API (`core/capi.h`), called through
`sweep_sem_call` with the step index the DD phase entries take. Their input
structs are generated: `utils/gen_input_core.py` turns the torch-typed specs
`cuda/equations/sem2d/sem_types.h` and `sem3d/sem3d_types.h` into the twins the
drivers take (`core/sem_input_core.h`), their ctypes mirror and the layout
probe. On the Python side an input (`sweep._C.SemForwardInput` and the rest,
`sweep/backend/c/sem.py`) writes each assignment straight into its twin, so a
call hands the core a pointer — the C-PML paths call the DD phase entries
several times a step, and re-packing a struct of up to ~230 fields per call
would cost more than the step. Add a field to a spec (never rename or remove
one) and re-run the generator; `test/test_input_core_generated.py` fails on a
stale twin.

### The 3-D save-all backward keeps one tape

Without boundary saving the 3-D acoustic C path used to tape seven
fields per step (`u`, `psi_d`, `zeta_d`; 28 B per node per step) and, at
every reverse step, run the forward's assembly again — `a·psi`, nine
memsets, the element kernel, and under DD an exchange of the nine assembled
fields — only to recompute `w_sum^k`. In 3-D the material gradient enters
through `w_sum` alone and the adjoint element kernel reads no forward
field, so `w_sum^k` is the only forward quantity the backward needs. The
forward now saves it (one `(nt, n_global)` tape, 4 B/node/step) and the
backward rebuilds nothing: the reverse step is the adjoint node algebra,
the adjoint element kernel and `combine`, with one DD exchange per step
instead of two. The memory-field slabs apply in this mode too. What the
old backward recomputed was the forward's `w_sum` up to the assembly's
run-to-run floor; the tape hands it the forward's own bits, and given the
same `w_sum^k` the reverse step is bit-identical (checked kernel by
kernel). The old seven-tape path stays behind `prop_c._WSUM_TAPE = False`.

This moves the line between the two memory modes: save-all now costs
`4·nt·n_global` bytes, while boundary saving keeps its rings (a fraction
of that) plus per-node reconstruction buffers. On small grids the one-tape
save-all is the smaller of the two (measured: 335 MB vs 585 MB on a 33×49×129
DD test grid); boundary saving wins once `nt·n_global` no longer fits,
which is every production run.

### The 2-D save-all backward keeps two tapes

The same trade one dimension down. The 2-D acoustic C-PML save-all backward
used to tape five fields per step (`chi`, `psi_d`, `zeta_d`; 20 B per node
per step) and, at every reverse step, re-run the forward's assembly on the
taped state only to recompute `w_sum^k` — whose consumers are the combine
kernel and `grad_inv_Mg`, which every driver discards. Unlike 3-D, the chi
tape has to stay: the adjoint element kernel images `inv_rho` from `chi^k`.
So the forward now stores `w_sum^n` as well and drops the four memory-field
tapes (8 B per node per step), and the reverse step loses one element
kernel, six memsets and, under DD, the exchange of the six assembled
fields — one exchange per reverse step instead of two. `grad_inv_Mg` is
then never accumulated (it needs the assembly) and stays zero. Boundary
saving is untouched: its reverse march needs `w_sum^k` rebuilt on the fly.
The five-tape path stays behind `prop_c._WSUM_TAPE_2D = False`.

### Rim mode

`bs_band_mode='rim'` rings only the band's **first element layer**, the one
that touches the model, instead of the whole band: one element deep instead of
`abcn` cells. That layer is all the model gradient reads. The reverse march
rebuilds the model's own wavefield once the layer's inner edge (the model's
edge line) is restored, and the model's edge nodes share their material with
the layer's elements, whose stiffness and C-PML memories enter the edge nodes'
update. Deeper band elements hold no model node and are cut from the gradient
(the band is an edge extension of the model, see `_interp_to_gll`), so their
wavefield is never needed. Rim and full give the same gradient over the
**whole model**, its edge included. It is honoured on every path: the
single-domain acoustic/elastic/coupled propagators and every DD strip.

Measured on one shot 300 m from the left edge of a 97×193 grid (2-D, `abcn=20`,
4-sided band) and a 41×41×65 grid (3-D, `abcn=12`), against `Full()` over the
whole model (fluid-solid: element-local models, over the elements inside the
model):

| path | peak MB: `Full()` / full band / rim (old rim) | `1 - cos`, rim (old rim) |
|---|---|---|
| 2-D acoustic potential, `impl='c'` | 755 / 553 / 114 (50) | 1e-11 (0.35) |
| 2-D acoustic potential, eager | 403 / 555 / 116 (52) | 1e-11 (0.82) |
| 2-D acoustic potential, DD px=2 | 766 / 556 / 121 (56) | 5e-11 (0.35) |
| 2-D elastic, `impl='c'` | 4155 / 1773 / 1525 (1471) | 5e-13 (2e-5) |
| 2-D elastic, eager | 4370 / 7140 / 6893 (6838) | 3e-12 (0.11) |
| 2-D elastic, DD px=2 | 4198 / 1784 / 1532 (1477) | 3e-12 (4e-3) |
| fluid-solid, `impl='c'` | 5107 / 1892 / 1235 (1177) | 2e-11 (7e-8) |
| fluid-solid, DD px=2 | 5135 / 1927 / 1263 (1213) | 1e-11 (4e-8) |
| 3-D `AcousticSEM3D`, `impl='c'` | 2103 / 5875 / 1330 (312) | 2e-16 (2e-5) |
| 3-D `AcousticSEM3D`, eager | 2363 / 6123 / 1561 (544) | 9e-15 (2e-4) |
| 3-D `AcousticSEM3D`, DD px=2 | 2199 / 6012 / 1418 (388) | 2e-15 (5e-5) |
| 3-D `AcousticSEM3DDeformed`, `impl='c'` | 2459 / 6291 / 1723 (656) | 8e-16 (2e-5) |
| 3-D `AcousticSEM3DDeformed`, eager | 4316 / 2065 / 758 (551) | 8e-13 (5e-4) |

The full band is the same at round-off on every row. The rim stores about
twice what the old one did (the band's first element layer and its C-PML
memories, where the old one stored four node lines and no memory) and still
4-5x less than the full band on the acoustic paths. On these small test grids
the 3-D full band is most of the mesh, so boundary saving there costs more
than the tape; that is unrelated to rim.

An element belongs to the band when `b_x`, `b_y`, `b_z` (or the elastic
`node_in_pml`) is non-zero at one of its *interior* GLL nodes. Interior nodes
only, because on the band's inner face the profile is zero only up to the
coordinate round-off (measured `b_z = -3.8e-16` on a top edge line). The
derivative profiles `dbx_dx` … come from `np.gradient` and are non-zero on
the model's edge line outright. The first rim used them: it counted the edge
line as band, zeroed it in the reverse march and stored the model's outermost
element instead of the band's first. That element's gradient was wrong (2-D acoustic
`1 - cos` 0.35 uncropped, exact two elements in), and the fluid-solid "2e-5
plateau" this page used to report was the same error.

**Element rings are exempt** and always cover the whole band. The elastic C-PML
memory fields live only inside it, and zeroing them corrupts the adjoint
entering the *interior*, not just the band gradient — dropping them takes even
full-band node mode to cos 0.755. So rim shrinks the node rings only: a big win
where the rings are node-only (acoustic), a small one on elastic and coupled,
where the element rings are the bulk of the bytes.

A model given element-local (GLL-native) covers the band too, and those
entries are not reproduced beyond the first layer; crop the band before
comparing such a gradient.

Asking for `'rim'` on a mesh whose C-PML band covers every node raises — there
is no model node for a first layer to touch, and boundary saving would silently
ring nothing.
Small 3-D test grids hit this routinely (measured: band 5746 of 5746 nodes).

### In the shot batch

Boundary saving rides the batched acoustic and fluid-solid paths: the rings
become `(nt, B, nband)` instead of the save-all histories `(nt, B, n_global)`
— 10–20× less history memory at the same wall-clock, which is what keeps
large batches affordable in forward + backward. (On the fluid-solid path this
is also what makes the batch *usable* for FWI at all: the eight-shot save-all
tape is tens of GB.)

### Coupled fluid-solid

`AcousticElasticSEM2D` stores both domains' rings (the acoustic chi/psi/zeta
node ring, the elastic u ring + six element-local history rings) **plus a
full-state re-anchor checkpoint every ~50 steps** — the coupled reverse map
can amplify roundoff, and the checkpoints bound any drift to one segment.
With the rings the measured anchor-free drift is already flat in nt; the
anchors stay on as insurance. Gradient pinned to the save-all tape and to the
eager full tape at the noise floor (`test/sem/test_sem_fs_bs.py`).
