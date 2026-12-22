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
  derivatives need `Full()` and `use_compile=False`).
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
(`AcousticSEM2DDeformed`, for one), the CPU, fp64,
[wavefield snapshots](sem.md#wavefield-snapshots) and second derivatives
(`create_graph=True` with `Full()` and `use_compile=False`). `impl='c'`,
`BoundarySaving()`, `Ckpt()` and the compiled step give first derivatives only:
`create_graph=True` raises on them in the first backward. On a GPU, its defaults — the compiled
step and `Ckpt(chunks=8)` — are its fastest configuration for single shots, at
about the memory of `impl='c'` with `BoundarySaving()`. Longer chunks cost more
there: the CUDA graphs are rebuilt per call, at a cost that grows with the
chunk (2-D elastic at 201 × 401, nt = 1000, one forward + backward call on an
A100: 0.51 / 0.61 / 0.81 s for chunks of 8 / 32 / 100 steps, 1.24 s with
`Full()`). On large 3-D meshes the step is bound by the GPU rather than by
issuing kernels, the graphs save little, and the recomputation can make `Ckpt`
slower than compiled `Full()` (1.35× for 3-D acoustic at 81³ on an H100), which
is the faster choice there where its tape fits in memory.

### Gradient precision on `impl='c'`

The gradients in the moduli are per pascal and small: under a unit Ricker and
`sum(d**2)`, ~1e-33 for a 2-D Biot rock, and the per-step sums the adjoint adds up are
smaller still, close to FLT_MIN = 1.18e-38, below which a float32 is denormal and keeps
ever fewer bits. `PropSEM` therefore runs the backward on the incoming gradient times the
power of two that brings its largest entry into [0.5, 1), and divides the gradients it
returns by it. A power of two scales exactly, so nothing else changes, and `impl='c'` keeps
eager float32's accuracy from 1e-2 to 1e15 times a unit wavelet. Without the scaling the
Biot moduli gradients were off by up to 0.75 at a unit wavelet on the core that flushed
denormals, and the large 3-D solid below, on the core that keeps them, is off by 1.0 in vp
on `impl='c'` and by 0.68 on eager float32. It costs 0.6–1.0 ms per call. A `create_graph`
backward runs unscaled.

The CUDA core keeps denormals, as eager does (it is built `--use_fast_math --ftz=false`):
the gradient kernels multiply the scaled adjoint by the forward field, and on a large model
those products are denormal. A 3-D elastic solid 100 times the size of the test meshes
(dh 2 km, f0 0.08 Hz) is as close to eager float64 as eager float32 under a unit wavelet
and at 1e-2 times it (2.4e-6 and 3.3e-6); a core that flushed them to zero was off by 0.15
and 1.3. Its float32 atomics (source injection, the assembly) flush in hardware all the
same, so a source term below FLT_MIN never enters the wavefield. Where the exact gradient
is itself below FLT_MIN no float32 result can hold it, on either impl: the Biot moduli
below 1e-2 times a unit wavelet, that large 3-D solid at 1e-4. A factor on the misfit
stays in the gradients `PropSEM` returns (the scaling divides out only its own), so
multiplying the misfit by a power of two (`2**40`, say) and dividing the gradients by it
again brings them back into range, on both impls: in that large solid at 1e-4 with the
misfit times `2**40`, `impl='c'` is within 1.6e-6 of float64 in vp and eager float32
within 1.5e-6 (A100).

The Biot drag operators are a float64 `torch.linalg.matrix_exp`, whose backward is the less
accurate the larger the cotangent it receives (against mpmath: 3e-15 at 1, 6e-4 at
2**40); that cotangent carries the forward wavefield's size, which the records' scale does
not take away, so the exponential runs its own backward at a power of two
(`sweep.sem.backward_scale.matrix_exp`).

The low-level `SEMCudaPropagator`, `SEMGraphGradRunner` and `SEMModelParallel` scale
each CUDA call the same way, from its records back to the arrays the kernels read: the
moduli and densities, not the models they are built from. With a unit wavelet their
gradients match `PropSEM`'s; with models in velocities, at 1e-2 times it the gradients
in the moduli are already denormal and vp, vs, rho of a displacement explosion are off
by about 1e-4 (`PropSEM`, whose scale reaches the models, by 3e-6). A misfit multiplied
by a power of two, and the gradients divided by it again, keeps them in range: with
`2**40`, 3e-6 to 5e-6 down to 1e-4 times a unit wavelet. The
ranks of a domain decomposition run at one scale, each rank's peak going through an
all-reduce (max); `SEMGraphGradRunner` picks it again at every replay.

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

- the equation's CUDA path takes a shot batch: `AcousticPotentialSEM2D` (and
  `ElasticSHSEM2DDeformed` on its kernels), `AcousticElasticSEM2D` and
  `ElasticSEM2DDeformed`, with their C-PML (see
  [Choosing an equation](sem.md#choosing-an-equation));
- every shot has the **same receiver rows** (a fixed spread, or a streamer in
  window-local coordinates);
- `memory` is `None` or `'boundary'` (a boundary-saving batch stores its
  rings at the precision asked for, as the loop does: see [In the shot
  batch](#in-the-shot-batch));
- the wavelet is `(nt,)` shared or `(nshots, nt)` per-shot.

Gradient semantics are unchanged from the loop: a model tensor shared by the
whole batch accumulates the **sum of the per-shot gradients** — exactly what
autograd gives a tensor reused across a loop — and this is pinned by tests
against the per-shot reference at the CUDA-atomics noise floor.

The fluid-solid and elastic batches carry every receiver component (and the
derived `p`/`vx`/`vz`) through one kernel sequence, and always share **one
model** across the batch — their kernels have no per-shot-material axis, so a
per-shot model stack declines the batch and runs the per-shot loop instead
(only the acoustic-potential kernels take per-shot materials, `Bm == B`, so
`AcousticPotentialSEM2D` and `ElasticSHSEM2DDeformed`). Measured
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

- **`impl='eager'`**: every equation but the dissipative ones (visco-elastic,
  visco-acoustic, Biot), which refuse it: stepping their attenuation or drag
  back amplifies the round-off.
- **`impl='c'`**: the six C-PML paths, `AcousticPotentialSEM2D`,
  `ElasticSHSEM2DDeformed`, `ElasticSEM2DDeformed`, `AcousticElasticSEM2D` (each
  requiring their C-PML), `AcousticSEM3D` and `AcousticSEM3DDeformed`.

Elsewhere `impl=None` runs the equation on eager, and `impl='c'` raises
`NotImplementedError` when the `PropSEM` is built.

Knobs:

- `BoundarySaving(storage_dtype='bf16' | 'int8')` — low-precision rings,
  wired on **every** C-PML path (acoustic 2-D/3-D, elastic, fluid-solid, and
  their decomposed twins). What it costs differs sharply by path — see [Ring
  precision](#ring-precision) — and the constructor's `bs_store_dtype_elem` sets a separate
  dtype for the ELEMENT rings (`impl='c'`). On the acoustic paths and the
  fluid of the coupled path a bf16 / int8 ring keeps its nodes on the model in
  fp32 beside it (see [The ring holds the field alone](#the-ring-holds-the-field-alone)). In the
  shot batch the int8 quantisation scale is **per (field, step, shot)**, so one
  loud shot cannot degrade a quiet shot's reconstruction. `'fp16'`, which
  PropTorch takes, is refused: a plain fp16 ring flushes the SEM's small field
  values to zero (2-D elastic gradients came out 15% off), where `'bf16'` keeps
  fp32's range.
- `bs_band_mode='full' | 'rim'` (constructor) — what the ring covers: the whole
  band (default) or only its first element layer, the one touching the model.
  Both give the full-tape gradient over the whole model. See [Rim mode](#rim-mode).

### The ring holds the field alone

The ring stores the wavefield (`chi`, `u`) and none of the C-PML memory fields
`psi` / `zeta` on the acoustic paths (2-D potential, 3-D, the fluid of the
coupled path and their DD strips, `impl='c'` and `'eager'`). The step is linear
in the fields, so the adjoint never reads a memory's value; the memories reach
the model gradient only through the stiffness force `w_sum` that the `kappa`
gradient reads, and on the coupled path through the fluid force on the
interface. On the ring the reverse march reads the memories as zero and sets
`w_sum` from the three field levels the ring holds,

    w_sum^k = ((chi^{k+1} - 2 chi^k + chi^{k-1}) / dt^2 - M^{-1} f^k) / kappa,

the forward's own acceleration (`kappa = 0` nodes are skipped). Off the ring
nothing changes. The ring is one field per node instead of five (2-D) or seven
(3-D), and in `'rim'` mode it covers the band's first element layer only.

The second difference divides the ring's error by `dt^2`, and on the nodes the
ring shares with the model (the model's edge line in rim mode, its outermost
element layer in full mode) `w_sum` is what the `kappa` gradient reads. A ring
stored as `'bf16'` or `'int8'` therefore keeps those nodes in fp32 beside it,
one row per step, and the reverse march writes them over each restored level;
the ring's other nodes do not reach the vp gradient. On `impl='c'` the ring's
own save and load kernels write and read the copy, so it adds no launch per
step, and a forward and backward takes 0.995 to 1.003 times as long as without
it (RTX 6000 Ada and A100; potential, coupled and 3-D rim rings, bf16 and
int8). With the copy a quantised ring gives the fp32 ring's gradient. Measured
with `impl='c'` on a 49×65 grid (vp gradient against eager float64, relative
L2 over the model; the save-all tape is at 4.3e-06):

| ring | without the fp32 copy | with it |
|---|---|---|
| rim, bf16 | 1.6e-04 | 4.7e-06 |
| rim, int8 | 8.3e-04 | 4.0e-06 |
| full, int8 | 1.5e-03 | 5.3e-06 |

The copy is 4 bytes per step for each ring node on the model. On that grid the
rim ring has 1200 nodes, 224 of them on the model, so an int8 rim ring takes
2.1 kB per step instead of 1.2 kB (an fp32 one 4.8 kB); the full ring has 8816
nodes, 1040 on the model. On a 49³ grid the full ring has 258,145 nodes, 50,725
on the model.

The SH form runs on the potential's kernels and keeps the copy too, but its `vs`
gradient is element-wise and reads the nodes of the band's first element layer,
so there the copy cuts the error without reaching the floor (rim int8, the same
grid: `vs` 6.1e-04 → 2.6e-05, `rho` 9.9e-04 → 2.0e-05, the tape 3.1e-06 and
5.1e-06). On the coupled path the copy covers the fluid's ring; the solid's
rings are not pinned and carry no copy (see [Ring precision](#ring-precision)).

`AcousticSEM2D` and `AcousticSEM2DDeformed`, which run on eager only, pin and
keep the copy as well: in float64 on a 49×65 grid an int8 ring moves their vp
gradient against the full tape by 1e-15, against 1.1e-04 (rim) and 2.2e-04
(full) without it. Their ring holds `u` alone, so the copy adds to it: on a
97×193 grid over 1500 steps 3.3 MB beside a 4.2 MB int8 rim ring and 16.0 MB
beside a 22.9 MB full one, the peak of a forward and backward of
`AcousticSEM2D` going from 18.8 to 22.1 MB and from 37.5 to 54.4 MB (float32,
on an A100 and an RTX 6000 Ada alike; the deformed class 0.6 MB above both),
for 0.94 to 1.05 times the time on the A100 and 0.99 to 1.04 on the Ada. The
velocity-stress classes pin on eager too but keep no copy: with one, an int8
ring's vp, vs and rho error fell only to 1/3 to 1/12 of itself, what was left
lying in the model's outermost element layer.

### Ring precision

- **Acoustic rings** (the 2-D potential, `AcousticSEM2D` and
  `AcousticSEM2DDeformed`, the 3-D acoustic classes, their decomposed strips,
  and the fluid of the coupled path) keep their nodes on the
  model in fp32 beside a `bf16` or `int8` ring and give the fp32 ring's vp
  gradient wherever the source is (see [The ring holds the field
  alone](#the-ring-holds-the-field-alone)); the SH form keeps the copy too but
  stays above that floor.
- **Keep the source outside the band** for `int8` on the elastic path and the
  solid of the coupled path. int8 keeps one amax per (field, step) over the
  saved set, so a source inside it quantises every other node toward zero. A
  band large enough to hold the source is most of the domain, where boundary
  saving saves little anyway; keep fp32 there.
- **Fluid-solid**: the solid's rings carry no fp32 copy, so a `bf16` or `int8`
  ring moves all three gradients even with the source outside the band (rim,
  vp / vs / rho: int8 3.8e-05 / 1.1e-04 / 2.6e-04, fp32 5.9e-06 / 1.3e-05 /
  6.6e-06).
- **Elastic**: all-int8 is about 8× less accurate than bf16, and the whole cost is
  the two `u` node rings (18% of the ring memory). Store the element rings in
  int8 and the rest in bf16 (the flag is refused on paths that ring nodes only,
  in a shot batch too).
- **3-D**: the C-PML rim is a shell on five faces, so the band is a large part of
  small volumes (65% of a 25×49×129 grid); the saving grows with the domain.

```python
prop = PropSEM(..., impl="c", memory=BoundarySaving(storage_dtype="bf16"),
               bs_store_dtype_elem="int8")   # elastic: 160 MB vs 224 (bf16), 143 (int8)
```

The measurements, and the reverse-march stability behind boundary saving, are in
[Validation](sem-validation.md#boundary-saving-reconstruction).

### Save-all or boundary saving

On `impl='c'` the acoustic C-PML paths' save-all backward (`Full()`) tapes only
what the reverse step reads: `w_sum` in 3-D (4 B per node per step), `chi` and
`w_sum` in 2-D (8 B). On small grids that tape can be smaller than boundary
saving's rings plus its reconstruction buffers (335 MB against 585 MB on a
33×49×129 grid); boundary saving wins once `nt · n_global` no longer fits, which
is the case for production-sized runs. How the rings and tapes are laid out is in
[SEM internals](../dev/sem_internals.md#boundary-saving-storage).

### Rim mode

`bs_band_mode='rim'` rings only the band's **first element layer**, the one
that touches the model, instead of the whole band: one element deep instead of
`abcn` cells. The reverse march rebuilds the model's own wavefield once the
layer's inner edge (the model's edge line) is restored. On the acoustic paths
the ring pins the force on those nodes from the field it holds there, and for
the acoustic `vp` gradient the edge line alone already gives the full tape.
The rest of the layer is for what reads the elements touching the model inside
the element: the elastic path, which does not pin and takes the force on the
edge line from the layer's fields and element memories, and the
stiffness-type gradients (`rho` on the coupled path, `vs` on SH). Deeper band
elements hold no model node and are cut from the gradient (the band is an
edge extension of the model, see `_interp_to_gll`), so their wavefield is
never needed. Rim and full give the same gradient over the
**whole model**, its edge included. It is honoured on every path: the
single-domain acoustic/elastic/coupled propagators and every DD strip.

Measured on one shot 300 m from the left edge of a 97×193 grid (2-D, `abcn=20`,
4-sided band, 1500 steps) and a 41×41×65 grid (3-D, `abcn=12`, 500 steps): the
peak memory of one forward and backward on an RTX 6000 Ada (eager uncompiled),
and the gradient's relative L2 against the same path's `Full()` over the whole
model (fluid-solid: element-local models, over the elements inside the model;
the largest of the path's parameters):

| path | peak MB: `Full()` / full band / rim / rim int8 | rim / rim int8 against `Full()` |
|---|---|---|
| 2-D acoustic potential, `impl='c'` | 391 / 119 / 44 / 34 | 6.2e-06 / 8.4e-06 |
| 2-D acoustic potential, eager | 3838 / 131 / 56 / 47 | 5.1e-06 / 6.0e-06 |
| 2-D acoustic potential, DD px=2 | 403 / 128 / 53 / 44 | 3.6e-06 / 1.5e-05 |
| 2-D elastic, `impl='c'` | 2109 / 920 / 220 / 100 | 2.3e-06 / 2.8e-03 |
| 2-D elastic, eager | 5303 / 3608 / 3484 / 3459 | 3.3e-06 / 6.7e-03 |
| 2-D elastic, DD px=2 | 2128 / 924 / 222 / 107 | 3.3e-06 / 2.3e-03 |
| fluid-solid, `impl='c'` | 3049 / 1064 / 289 / 160 | 1.0e-05 / 7.1e-05 |
| fluid-solid, DD px=2 | 3048 / 1041 / 263 / 136 | 1.0e-05 / 5.6e-05 |
| 3-D `AcousticSEM3D`, `impl='c'` | 818 / 726 / 260 / 172 | 5.2e-07 / 5.2e-07 |
| 3-D `AcousticSEM3D`, eager | 16363 / 986 / 518 / 431 | 3.6e-07 / 1.8e-07 |
| 3-D `AcousticSEM3D`, DD px=2 | 881 / 790 / 317 / 230 | 4.8e-07 / 1.1e-07 |
| 3-D `AcousticSEM3DDeformed`, `impl='c'` | 1130 / 1038 / 571 / 484 | 2.2e-07 / 1.7e-07 |
| 3-D `AcousticSEM3DDeformed`, eager | 16321 / 1011 / 544 / 456 | 2.2e-07 / 1.6e-07 |

The fp32 rim is at the float32 floor of its path on every row (two runs of the
same path differ by as much; the DD rows scatter more, on an A100 every 2-D DD
column is 1.7e-05 to 2.4e-05), and so is the int8 rim on the acoustic rows,
which keep the ring's nodes on the model in fp32 (see [The ring holds the
field alone](#the-ring-holds-the-field-alone)). The int8 rim of the elastic rows is their quantisation, and
that of the coupled rows the quantisation of the solid's rings (see [Ring
precision](#ring-precision)). The rim is 2.7× to 4.2× smaller than the full band in 2-D and
1.8× to 2.8× in 3-D, where on these small grids the full band covers most of
the mesh.

The **element rings** (elastic, and the solid of the coupled path) shrink with
the node ring: in rim mode they hold the band's first element layer, the
elements all of whose nodes the node ring holds. The elastic C-PML memories
reach the model gradient through the force on the nodes of the element that
holds them, so a deeper element's memories never meet a model node. The first
layer itself is needed: dropping every element ring takes even full-band node
mode to cos 0.755.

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

`storage_dtype` and `bs_store_dtype_elem` store the batched rings as they
store each shot's in the per-shot loop. `int8` keeps one amax per field,
step and shot, so a quiet shot is not quantised against a loud one. On the
coupled path the batched gradient equals the loop's at the same precision
to the CUDA-atomics floor (`test/sem/test_sem_fs_shot_batch.py`). Two
shots, 49×81, order 4, nt=1000, peak of the whole propagation (RTX 6000
Ada):

| ring | batched | per-shot loop |
| --- | --- | --- |
| fp32 | 395.6 MB | 389.5 MB |
| bf16 | 231.1 MB | 223.7 MB |
| nodes bf16, elements int8 | 177.8 MB | 171.2 MB |
| int8 | 153.3 MB | 148.7 MB |

The batch peaks a few MB higher at every precision: it holds both shots'
working arrays at once. `bs_store_dtype_elem` is refused on the acoustic
and SH batches, whose rings hold nodes only, as it is on one shot.

### Coupled fluid-solid

`AcousticElasticSEM2D` stores both domains' rings (the acoustic chi node
ring, the elastic u ring + six element-local history rings) **plus a
full-state re-anchor checkpoint every ~50 steps** — the coupled reverse map
can amplify roundoff, and the checkpoints bound any drift to one segment.
With the rings the measured anchor-free drift is already flat in nt; the
anchors stay on as insurance. Gradient pinned to the save-all tape and to the
eager full tape at the noise floor (`test/sem/test_sem_fs_bs.py`).
