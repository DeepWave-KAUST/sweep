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
(`AcousticSEM2DDeformed`, for one), the CPU, fp64,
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
again brings them back into range -- on eager, and on `impl='c'` except in the 3-D
displacement classes (`ElasticSEM3D`, `ElasticSEM3DDeformed`). Their imaging kernels
apply the quadrature weight after the products of the two fields, so their partial sums
are about 3000 times smaller than eager's and still underflow: in that large solid at
1e-4 with the misfit times `2**40`, eager float32 is within 1.3e-6 of float64 and
`impl='c'` within 3.1e-4 (vp).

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

| path | peak MB: `Full()` / full band / rim | `1 - cos`, rim |
|---|---|---|
| 2-D acoustic potential, `impl='c'` | 755 / 553 / 114 | 1e-11 |
| 2-D acoustic potential, eager | 403 / 555 / 116 | 1e-11 |
| 2-D acoustic potential, DD px=2 | 766 / 556 / 121 | 5e-11 |
| 2-D elastic, `impl='c'` | 4155 / 1773 / 1525 | 5e-13 |
| 2-D elastic, eager | 4370 / 7140 / 6893 | 3e-12 |
| 2-D elastic, DD px=2 | 4198 / 1784 / 1532 | 3e-12 |
| fluid-solid, `impl='c'` | 5107 / 1892 / 1235 | 2e-11 |
| fluid-solid, DD px=2 | 5135 / 1927 / 1263 | 1e-11 |
| 3-D `AcousticSEM3D`, `impl='c'` | 2103 / 5875 / 1330 | 2e-16 |
| 3-D `AcousticSEM3D`, eager | 2363 / 6123 / 1561 | 9e-15 |
| 3-D `AcousticSEM3D`, DD px=2 | 2199 / 6012 / 1418 | 2e-15 |
| 3-D `AcousticSEM3DDeformed`, `impl='c'` | 2459 / 6291 / 1723 | 8e-16 |
| 3-D `AcousticSEM3DDeformed`, eager | 4316 / 2065 / 758 | 8e-13 |

The full band is the same at round-off on every row. The rim keeps the band's
first element layer and its C-PML memories, 2.7-4.9x less than the full band on
the acoustic paths. On these small test grids the 3-D full band is most of the
mesh, so boundary saving there costs more than the tape; that is unrelated to
rim.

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
