# Propagators

A **propagator** wraps an equation object, grid configuration, acquisition
geometry, and model tensors into a callable solver. The two main entry points
are:

- `sweep.propagator.torch.PropTorch` — PyTorch-family runtime
- `sweep.propagator.jax.PropJax` — JAX-family runtime

## `backend` vs `impl`

```python
from sweep.propagator.torch import PropTorch

solver_eager = PropTorch(..., backend="torch", impl="eager")
solver_c     = PropTorch(..., backend="torch", impl="c")
```

```python
from sweep.propagator.jax import PropJax

solver_jax   = PropJax(..., backend="jax")
```

`PropTorch` takes two related but distinct knobs:

- `backend` — the **array / autograd framework** carrying tensors and gradients
  (`"torch"` for PyTorch eager / `torch.compile`; `"jax"` for JAX on
  `PropJax`).
- `impl` — the **implementation path** under that framework (`"eager"` =
  pure-Python operators with PyTorch autograd; `"c"` = the compiled core
  (`libsweep_core.so`) driven through the pure-Python `sweep._C` ctypes layer —
  the prebuilt CUDA core on a CUDA device, the host core built from the same
  sources on a CPU device).

The two axes are orthogonal:

| Backend | Impl | Device | What runs |
| --- | --- | --- | --- |
| `torch` | `eager` | CPU or CUDA | Pure-Python operators + PyTorch autograd |
| `torch` | `c` | CUDA | Prebuilt CUDA core via the `sweep._C` ctypes layer |
| `torch` | `c` (explicit) | CPU | The same compiled code as the [host core](../dev/host_core.md), when one is at hand |
| `jax` | — | CPU or CUDA | JAX implementation via `PropJax` |

The device is not part of either knob:

- `"cuda"` is **not** a backend or `impl` value — it is a device choice driven
  by the tensors you pass in. The compiled path follows that device.
- CUDA tensors run the CUDA core.
- CPU tensors run the host core when `impl="c"` is spelled out and a host core
  is at hand (otherwise a warning and eager).
- A CPU propagator with `impl=None` resolves to `impl="eager"`.
- Models on mixed devices are refused with a clear error.

## Geometry conventions

- `sources` — shape `(nshots, ndim)` for a single point source per shot, or
  `(1, nsources, ndim)` for one source-encoded supershot (all sources fire
  together; `receivers` is then `(1, nreceivers, ndim)` and the wavelet `(nt,)`
  or `(nsources, nt)`)
- `receivers` — shape `(nshots, nreceivers, ndim)`
- 2D coordinates are **`(x, z)`** in grid indices — horizontal first, depth
  last
- 3D coordinates are **`(x, y, z)`** in grid indices — horizontal axes first,
  depth last

Model and wavefield arrays themselves are stored as `(nz, nx)` / `(nz, ny, nx)`
(depth first), which is the same axis order `matplotlib.imshow` expects when
plotting with depth growing downward. The propagator reverses the user-supplied
`(x, z)` / `(x, y, z)` coordinate tuples internally before indexing into the
wavefield tensor.

Coordinates count from the model's first cell and must stay inside the model,
`0 <= x <= nx - 1` and likewise on the other axes: a point in the absorbing pad
raises a `ValueError` on every impl before anything runs. Its record would be
damped, and near the pad's outer edge it differs between impls. To place a
point further out, extend the model.

### Sources and receivers between grid points {#location-interp}

Coordinates are whole grid indices by default, and a fractional one raises a
`ValueError`. A float within `1e-6` of a grid index is taken as that index.
To put sources and receivers anywhere, build the propagator with
`location_interp`:

```python
prop = PropTorch(eq, shape=(nz, nx), dh=dh, dt=dt, location_interp="hicks")
src = np.array([[100.4, 2.6]])                 # (x, z), fractional grid indices
rec = np.stack([np.arange(20, 180) + 0.5, np.full(160, 3.3)], -1)[None]
d = prop(wavelet, src, rec, models=[vp])
```

| `location_interp` | Points per axis | |
|---|---|---|
| `None` (default) | 1 | whole grid indices only |
| `'linear'` | 2 | bilinear / trilinear |
| `'hicks'` | `2 * hicks_halfwidth` (default 8) | Kaiser-windowed sinc (Hicks, 2002) |

Each off-grid point is spread over the grid points around it, one weight per
point: a source becomes several point sources carrying the weighted wavelet, and
a receiver records the weighted sum of its grid points. Both backends
(`impl='c'` and `'eager'`) and every memory strategy run it, and the gradients
with respect to the wavelet and the models follow the weights.

Limits:

- The weights of a point must stay inside the grid. Near a free surface, or
  near `topography`, a `'hicks'` point needs `hicks_halfwidth - 1` rows between
  it and the surface; closer points raise, and `'linear'` or a smaller
  `hicks_halfwidth` places them.
- `location_interp` is applied by `PropTorch.forward`; it is not supported by
  `PropJax`, curvilinear grids or domain decomposition.

Notebook [86](../notebooks/wavefields/86_wavefield_off_grid_locations.ipynb)
slides a source by quarter cells, compares the two weightings and places a
streamer given in metres under a free surface.

??? note "Measured: accuracy against the analytic Green's function"
    On a homogeneous 2-D model with 24 receivers at random fractional positions
    (8th order, `dh = 10 m`, `v = 2000 m/s`), the median misfit to the analytic
    Green's function was:

    | Peak frequency | All on the grid | Rounded to the grid | `'linear'` | `'hicks'` |
    |---|---|---|---|---|
    | 15 Hz | 0.8 % | 14 % | 4.5 % | 1.0 % |
    | 25 Hz | 2.9 % | 23 % | 12 % | 2.8 % |

## Boundaries: free surface and PML

Every propagator takes ``free_surface=`` and ``abcn=`` (PML thickness).
``free_surface`` accepts several equivalent forms, all normalised to one
canonical per-face boolean tuple (axis-major order — 2-D
``(z_lo, z_hi, x_lo, x_hi)``, 3-D ``(z_lo, z_hi, y_lo, y_hi, x_lo, x_hi)``):

```python
PropTorch(eq, ..., free_surface=False)                # absorbing everywhere (default)
PropTorch(eq, ..., free_surface=True)                 # historical top-only free surface
PropTorch(eq, ..., free_surface="top")                # single face name — same as True
PropTorch(eq, ..., free_surface=["top", "left"])      # list/set of face names
PropTorch(eq, ..., free_surface={"bottom": True,
                                 "right": True})      # dict: face name -> on/off
PropTorch(eq, ..., free_surface=(True, False,
                                 True, False))        # canonical per-face tuple: top + left
PropTorch(eq, ..., free_surface=(1, 1, 1, 1))         # same form with ints = closed box
```

The arguments:

- **Face names** (also the order of the canonical tuple): 2-D
  ``top, bottom, left, right``; 3-D ``top, bottom, front, back, left, right``
  — ``top`` is the z-min face, matching the ``(nz, nx)`` depth-first array
  layout. An unknown name raises ``ValueError`` listing the valid names.
- **``free_surface``**: each free face replaces its PML pad with the
  image-method boundary condition; the remaining faces stay absorbing.
- **``abcn``** takes a scalar or a canonical tuple of per-face PML widths (no
  face names or dict). Per-face widths are eager-only -- ``impl='c'`` raises
  ``NotImplementedError`` for them -- and, like per-edge free surfaces, 2-D
  ``Acoustic`` / ``Elastic`` / ``ViscoAcoustic`` only.
- **``boundary_buffer=``** (default ``None``) puts sigma=0 cells between the
  physical box and the PML ramp on every absorbing face. ``None`` gives each
  equation what it needs; see the details below before setting it.

Support matrix:

- **2-D ``Acoustic`` / ``Elastic``** — full per-edge free-surface support on
  the eager and compiled CUDA backends, with adjoint gradients across every
  backward memory mode (full / boundary-saving / checkpointing).
- **2-D ``ViscoAcoustic``** — full per-edge free-surface support on the eager
  and compiled CUDA backends (full / checkpointing gradients; boundary saving
  is refused — the dissipative spectral damping term cannot be
  reverse-time reconstructed, and the ``impl='c'`` default falls back to
  ``'full'``).
- **3-D** — top face only (``free_surface=True``); per-edge lists raise.
- **Topography** (irregular surface) — a separate top-only feature; it
  cannot be combined with per-edge faces.  The image-method staircase
  (``topo_method='image'``) is acoustic-only (``Acoustic``, ``Acoustic3D``,
  ``ViscoAcoustic``).  The elastic staircase was removed: it was unstable on
  slopes steeper than about 0.5 and, stabilised, wrong in a way that grew with
  refinement.  For an elastic surface with topography use
  ``ElasticCurvilinear`` (2-D) or ``PropSEM``.
- **Anisotropic equations** (``AcousticVTI1st``, ``AcousticVTI``,
  ``AcousticTTI``, ``ElasticTTI(SG)``, …) raise ``NotImplementedError`` for
  any free surface: the anisotropic stress-free condition couples through
  the stiffness tensor and is not the isotropic image method these solvers
  implement. Run with ``free_surface=False`` or use an isotropic equation.
- **``DASZhao`` / ``DASElastic`` (2-D and 3-D)** raise ``NotImplementedError``
  for any free surface: their step has no free-surface condition.  For DAS
  under a free surface use ``DASMu`` / ``DASMu3D``.
- **Solids between two faces without PML** — ``Elastic``, ``ElasticBorn`` and
  ``ViscoElastic`` raise ``ValueError`` for some layouts; see the details
  below.

See the [per-edge free surface notebook](../notebooks/wavefields/24_wavefield_per_edge_free_surface.ipynb) for
snapshots of each configuration and a closed-box energy check.

??? note "Details: the free-surface layouts a solid refuses"
    A solid refuses one family of layouts: a PML that runs between two faces of
    the other axis that have no PML, one of them free -- ``["top", "bottom"]``,
    ``["top", "left", "right"]`` and the like, or a free face opposite an ``abcn``
    0 face.  ``Elastic``, ``ElasticBorn`` and ``ViscoElastic`` raise ``ValueError``
    for it.  The solid between those faces is a plate, and a PML amplifies its
    backward-propagating Lamb modes instead of absorbing them (Loh et al. 2009,
    *Phys. Rev. E* 79, 065601): such a run grows without bound after a few
    seconds, and a thicker or retuned PML only changes how fast.  Keep one face of
    the pair absorbing, or free all four faces (a closed box has no PML).  Fluids
    have no backward modes, so ``Acoustic`` and ``ViscoAcoustic`` accept every
    layout.

??? note "Details: `boundary_buffer`"
    ``boundary_buffer=`` (default ``None``) puts that many sigma=0 cells between
    the physical box and the PML ramp on every absorbing face.  Boundary saving
    stores a shell ``M + 1`` cells wide, which is all the reverse time step needs;
    an equation whose gradient stencil reaches further -- ``AcousticVRZ`` and
    ``AcousticVRZ3D`` take a divergence of a gradient, reach ``2M`` -- would image
    cells the shell never restored.  Such an equation declares
    ``BOUNDARY_BUFFER_REACH`` and ``None`` gives it ``REACH * M + 1`` buffer cells
    under every memory strategy and backend, so full, checkpointing and boundary
    saving solve the same grid; the buffer is cropped with the pad, so shapes and
    coordinates do not change.  Equations with pointwise imaging get no buffer.
    An explicit value is honoured, but boundary saving refuses one below the
    equation's need.  A non-zero buffer cannot be combined with ``topography=``
    yet (``NotImplementedError``).  On the eager and JAX backends an explicit
    ``boundary_buffer=M + 1`` also removes the error boundary saving leaves on the
    outermost cells next to the PML; see
    [Boundary saving next to the PML](memory.md#bs-near-pml).

### Model gradients and the PML pad {#pml-pad-gradient}

The models are extended into the PML pad by replicating their edge values, so
an edge cell of the model also sets the medium of the pad cells next to it.
The gradient a propagator returns leaves that dependence out: it holds the
contributions of the physical box only, and what the pad cells collect is
dropped.  Adding it back would put the sensitivity of the whole PML strip on
the outermost ring of model cells, an edge artefact that has nothing to do
with the subsurface.  Every backend and memory strategy follows this rule.

Two consequences, both on the outermost ring of cells of a face that has a
pad (a free face has none):

- ``torch.autograd.gradcheck``, or any finite-difference check of the
  gradient, fails for a perturbation on that ring.  This is expected: the
  difference sees the pad cells change with the edge cell, the gradient does
  not count them.  Keep test perturbations off the ring.
- Forward-mode AD ([Jacobian-vector products](derivatives.md#jacobian-vector-products-forward-mode))
  pads the direction as the model is padded and returns the true derivative of
  the record, pad included.  For a direction on the ring it is therefore not
  the transpose of the gradient; for any direction that is zero on the ring
  the two agree.

## Initial state {#initial-state}

A forward starts from zero unless you give it a wavefield. On the
finite-difference eager backend (`impl="eager"`), `initial_state=` is the state
the first step reads, and `return_final_state=True` returns the one after the
last step. Example:
[Starting from a given wavefield](../notebooks/wavefields/114_wavefield_initial_state.ipynb).

```python
from sweep.initial_state import at_rest

# an initial pressure at rest, no source
record = prop(None, None, receivers, models=[vp], nt=600,
              initial_state=at_rest(prop, p0, [vp]))

# a run in two segments
rec1, state = prop(wavelet[:k], sources, receivers, models=[vp], return_final_state=True)
rec2 = prop(wavelet[k:], sources, receivers, models=[vp], initial_state=state)
```

**What to give.** A dict from wavefield name to tensor, or to the number `0` for
a field that starts at zero. `prop.equation.field_specs` lists the names and
aliases.

- Every field except the C-PML memory ones (`boundary_related` in the list) must
  be there; a missing one raises. The acoustic equation has two, the current and
  the previous time level: `{"p": p_now, "pressure_prev": p_before}`.
- `at_rest` fills them in for a medium at rest. Second-order equations take the
  pressure, and the previous level is computed so that the initial velocity is
  zero to second order in `dt` (`start="repeat"` repeats the pressure instead,
  first order). Velocity-stress equations take the stresses,
  `at_rest(prop, {"sxx": a, "szz": b})`, and start with zero velocities, first
  order in `dt`.
- A final state goes back whole. It holds the C-PML memory too, and remembers its
  `dt` and `dh`: a propagator with others refuses it.

**Grids.** With or without a leading shot axis, a tensor may have the size of

| Grid | Size | Outside it |
| --- | --- | --- |
| the model | `shape` | zero in the PML |
| the PML grid, as snapshots | `prop.shape` | zero in the stencil halo |
| the runtime grid, as a final state | `prop.shape` plus `spatial_order // 2` on each side | – |

A field on the model grid that is not small at an absorbing edge is cut there, and
the cut radiates; above 5 % of the field's peak a warning says so. Taper it, or
give it on the PML grid.

**Time.** Column `t` of the record is the wavefield after step `t`, so the initial
state itself is not in the record. Resuming matches a single run bit for bit
uncompiled, and to float32 rounding with `torch.compile`.

**No source.** `wavelet=None, sources=None, nt=...` runs from the state alone; the
number of shots is that of `receivers`. With a source, the record is the sum of
the two (except on `AcousticVTI` and `AcousticTTI`, which are not linear in the
wavefield).

**Gradients.** A state that requires grad gets its gradient from `backward()`,
together with the models and the wavelet.

- `Full()`, `Ckpt()` and `BoundarySaving()` all take any state, one that is
  non-zero in the PML included, and give the same gradient of the state.
- As without a state, the model gradient of `BoundarySaving()` is slightly off on
  the outermost cells next to an absorbing face
  ([Boundary saving next to the PML](memory.md#bs-near-pml)). It matters more when
  the state is in the PML, since more of the gradient then sits on those cells: we
  measured errors of about 1 % there, and up to 50 % for `AcousticVRR`.
  `boundary_buffer=M + 1` (`M = spatial_order // 2`) removes them.
- Call `at_rest` inside the optimisation loop: its graph is freed by each
  `backward()`, and its state depends on the model.
- Between segments whose gradient you do not need, pass `state.detach()`;
  otherwise the graph of every segment stays in memory.
- `AcousticVTI` and `AcousticTTI` need `s_gradient="exact"`: their default
  backward is not the derivative with respect to the wavefield.

**With a free surface**, the state must be zero where the surface holds it at
zero: in the air above a topography, and in the normal stress on the surface row
of a velocity-stress equation.

**Not supported** (each raises): `impl="c"`, `PropJax`, `PropSEM`, domain
decomposition, curvilinear grids, and calls with a registered custom gradient or
imaging condition.

## Implementation-specific options

Pass each block through the matching kwarg. The memory strategy (`Full`,
`BoundarySaving`, `Ckpt`) always goes through `PropTorch`'s own `memory=`,
whichever `impl` runs:

```python
PropTorch(..., eager_options=EagerOptions(...))  # impl="eager"
PropTorch(..., cuda_options=CUDAOptions(...))    # impl="c"
PropTorch(..., memory=BoundarySaving(...))       # either impl
```

Every option block lives in `sweep.propagator.options` and is documented in
detail on the [Propagator Options](../api/propagators/options.md) page. A
quick reference:

| Option block | Used with | Configures |
| --- | --- | --- |
| `EagerOptions` | `impl="eager"` | `torch.compile` flags, [time steps per compiled call](eager-tuning.md#steps-per-call), the [CPML strip layout](eager-tuning.md#cpml-strips) (`cpml_strips`, on by default in 3-D), [Inductor options](eager-tuning.md#inductor-options), debug knobs |
| `CUDAOptions` | `impl="c"` | Container for `impl="c"`-only options; its `memory=` is equivalent to `PropTorch(memory=...)`; `step_launch=` picks the [Acoustic step launch](#step-launch) |
| `Full` | as `memory=` | Keep the whole forward wavefield. No parameters |
| `BoundarySaving` | as `memory=` | Boundary saving with GPU / CPU / disk storage |
| `Ckpt` | as `memory=` | Chunk- or recursive-mode checkpointing |

??? note "Legacy spelling: `MemoryOptions`"
    `MemoryOptions(strategy=..., boundary=..., ckpt=...)` is the older way to say
    the same three things and is deprecated; `BoundarySaving` and `Ckpt` subclass
    the `BoundaryOptions` / `CkptOptions` it wrapped, so every field, default and
    validation rule is the one you already knew.


### Step launch

On `impl="c"`, `Acoustic` (2-D) and `Acoustic3D` can advance a time step in two
ways, with the same results (bit for bit; in 2-D to float32 rounding at
`spatial_order=16`):

```python
PropTorch(..., cuda_options=CUDAOptions(step_launch="fused"))
```

- `"split"` (default): the interior and the CPML band are separate kernels
  (one ring in 2-D, six slabs in 3-D). The interior kernel is lean, which pays
  off once the grid is large.
- `"fused"`: one kernel over the whole grid. Fewer launches per step (2-D: one
  fewer, 3-D: six fewer; twice that per gradient step), which pays off on
  small grids, where the launches rather than the arithmetic set the time.

Per-step GPU time, 2-D, FD8, 1 shot, 50-cell CPML, `fused` / `split`:

| GPU | 128² | 256² | 512² | 1024² | 2048² |
| --- | --- | --- | --- | --- | --- |
| V100 forward | 0.75 | 0.89 | 1.08 | 1.16 | 1.25 |
| V100 gradient | 0.76 | 0.83 | 0.99 | 1.11 | 1.22 |
| A100 PCIe forward | 0.81 | 0.85 | 0.95 | 1.08 | 1.16 |
| A100 PCIe gradient | 0.76 | 0.83 | 0.94 | 1.10 | 1.21 |
| RTX 6000 Ada forward | 0.76 | 0.80 | 0.93 | 1.11 | 1.19 |
| RTX 6000 Ada gradient | 0.73 | 0.82 | 0.88 | 0.99 | 0.96 |

`Acoustic3D`, FD8, 1 shot, 20-cell CPML, `fused` / `split`:

| GPU | 32³ | 64³ | 96³ | 128³ | 192³ |
| --- | --- | --- | --- | --- | --- |
| V100 forward | 0.64 | 0.75 | 0.82 | 0.90 | 1.04 |
| V100 gradient | 0.70 | 0.80 | 0.88 | 0.93 | 0.99 |
| A100 PCIe forward | 0.56 | 0.72 | 0.84 | 0.93 | 1.02 |
| A100 PCIe gradient | 0.59 | 0.76 | 0.88 | 0.95 | 1.03 |
| RTX 6000 Ada forward | 0.58 | 0.77 | 0.90 | 0.92 | 0.88 |
| RTX 6000 Ada gradient | 0.58 | 0.87 | 0.90 | 0.90 | 0.93 |

With 4 shots the `"fused"` forward is ahead up to 128³ on a V100 (0.82–0.96)
and up to 96³ on an A100 (0.80–0.97), and behind beyond that, by up to 8% at
192³; on an RTX 6000 Ada it is ahead at every size measured (0.85–0.92).

Below 1 means `"fused"` is faster. More shots per call act like a larger grid:
in 2-D, with 8 to 16 shots the break-even edge drops to about 300² on an A100 or an
RTX 6000 Ada and to about 130²–240² on a V100, and `"fused"` gains at most
about 10% below it.
Domain decomposition (`DDPropagator`) always runs `"split"`.

## A full Option composition example

To FWI on a large model with the compiled CUDA path, boundary saving on pinned
host memory, and asynchronous disk fallback at the largest scale:

```python
import torch

from sweep.equations import Acoustic
from sweep.propagator.torch import PropTorch
from sweep.propagator.options import Full, BoundarySaving, Ckpt

dev = torch.device("cuda")
shape = (512, 2048)
dh, dt = 10.0, 0.002

solver = PropTorch(
    Acoustic(spatial_order=8, device=dev),
    shape=shape, dh=dh, dt=dt, device=dev,
    impl="c",
    memory=BoundarySaving(storage="cpu", pinned_memory=True),
)
```

To change the memory strategy, swap the `memory=` object. The strategy IS the
object, so there is no separate `strategy=` string to keep in step with it.

| For | Pass |
| --- | --- |
| the disk fallback | `memory=BoundarySaving(storage="disk", disk_async_read=True)` |
| chunk-mode checkpointing | `memory=Ckpt(mode="chunk", chunks=100)` |
| the checkpoints in host memory | `memory=Ckpt(chunks=100, storage="cpu")` |
| keeping the whole forward wavefield | `memory=Full()` |

The validation rules are enforced in the dataclass `__post_init__` methods, so
incompatible combinations (e.g. `disk_async_read=True` with `storage="cpu"`)
fail loudly at construction time rather than during a long FWI run.

## Related pages

- [PropTorch arguments](proptorch-arguments.md) — every argument with its
  default, one entry each.
- [Memory-saving features](memory.md) — full storage, boundary saving and
  checkpointing for gradients.
- [Derivative products](derivatives.md) — Hessian-vector and Jacobian-vector
  products.
- [Initial state](../api/propagators/initial_state.md) — API of `at_rest` and of
  the final state.
- [Tuning the eager step](eager-tuning.md) — Inductor options, time steps per
  compiled call, C-PML strips.
- [Environment toggles and consistency testing](../dev/environment_and_tests.md)
