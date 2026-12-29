# PropTorch arguments

This page lists every argument of `PropTorch`: what it does, its default, a
short example where one helps, and a link to the page with the details. Use it
to look up an argument; the [Propagators](propagators.md) guide explains the
concepts.

```python
class sweep.propagator.torch.PropTorch(
    equation, shape, dh=10.0, dt=0.002, nt=-1, device=None,              # equation and grid
    source_type=None, receiver_type=None,                                # sources and receivers
    location_interp=None, hicks_halfwidth=None,
    abcn=50, free_surface=False, topography=None, topo_method="auto",    # boundaries
    boundary_buffer=None, pml_type=None,
    backend=None, impl=None, eager_options=None, cuda_options=None,      # backend
    memory=None,                                                         # gradient memory
    B=1, allow_growth=True)                                              # buffers
```

```python
prop = PropTorch(equation, shape=(nz, nx), dh=10.0, dt=0.002,
                 abcn=50, free_surface=True, memory=BoundarySaving())
record = prop(wavelet, sources, receivers, models=[vp])
```

## Parameters

### Equation and grid

- **equation**{: #equation } (*equation object*) – The wave equation to
  solve, an instance of a class from `sweep.equations`. It fixes the
  wavefields, the model parameters and their order in `models`.

    ```python
    from sweep.equations import Acoustic
    PropTorch(Acoustic(spatial_order=8, device="cuda"), shape=(nz, nx))
    ```

    See [Equations](equations.md).

- **shape**{: #shape } (*tuple*) – Size of the model grid, `(nz, nx)` in 2-D
  and `(nz, ny, nx)` in 3-D, without the absorbing layers.

- **dh**{: #dh } (*float or sequence*, default `10.0`) – Grid spacing. A
  sequence is `(dz, dx)` in 2-D and `(dz, dy, dx)` in 3-D: depth first, like
  `shape`, and unlike source and receiver coordinates, which are `(x, z)`.

    ```python
    PropTorch(eq, shape=(nz, nx), dh=10.0)           # the same spacing on every axis
    PropTorch(eq, shape=(nz, nx), dh=(5.0, 12.5))    # dz = 5, dx = 12.5
    ```

    See [Geometry conventions](propagators.md#geometry-conventions).

- **dt**{: #dt } (*float*, default `0.002`) – Time step in seconds.

- **nt**{: #nt } (*int*, default `-1`) – Number of time steps. The default
  takes it from the length of the wavelet.

- **device**{: #device } (*str or `torch.device`*, default `None`) – Device
  the propagator runs on. `None` uses the equation's device.

### Sources and receivers

- **source_type**{: #source_type } (*list of str*, default `None`) – The
  wavefields the source is injected into. `None` uses the equation's
  `default_source_fields`.

- **receiver_type**{: #receiver_type } (*list of str*, default `None`) – The
  wavefields the receivers record. `None` uses the equation's
  `default_receiver_fields`.

    ```python
    PropTorch(Elastic(device=dev), shape=shape,
              source_type=["sxx", "szz"], receiver_type=["vz"])
    ```

    See [Inspecting available sources and receivers](equations.md#inspecting-available-sources-and-receivers).

- **location_interp**{: #location_interp } (*`None`, `"linear"` or
  `"hicks"`*, default `None`) – How a source or receiver between grid points
  is put on the grid. `None` accepts whole grid indices only and raises
  `ValueError` on a fractional one.

    ```python
    PropTorch(eq, shape=(nz, nx), location_interp="hicks")
    ```

    !!! note "Limits"
        - Near a free surface or `topography`, a `"hicks"` point needs
          `hicks_halfwidth - 1` rows between it and the surface.
        - Not supported by `PropJax`, curvilinear grids or domain
          decomposition.

    See [Sources and receivers between grid points](propagators.md#location-interp).

- **hicks_halfwidth**{: #hicks_halfwidth } (*int, 1 to 10*, default `4`) –
  Half-width of the `"hicks"` weights; the default uses 8 points per axis.
  Read only with `location_interp="hicks"`.

### Boundaries

- **abcn**{: #abcn } (*int or per-face tuple*, default `50`) – Thickness of
  the absorbing layer, in cells.

    !!! note "Limits"
        Per-face widths run on `impl="eager"` only (`impl="c"` raises
        `NotImplementedError`), for 2-D `Acoustic`, `Elastic` and
        `ViscoAcoustic`.

- **free_surface**{: #free_surface } (*bool, face name, list or dict of face
  names, or per-face tuple*, default `False`) – Which faces of the model are
  free surfaces. The other faces absorb.

    ```python
    PropTorch(eq, ..., free_surface=True)               # free surface on top
    PropTorch(eq, ..., free_surface=["top", "left"])    # by face name
    ```

    !!! note "Limits"
        - Face names: 2-D `top, bottom, left, right`; 3-D adds `front, back`.
          `top` is the z-min face.
        - More than the top face: 2-D `Acoustic`, `Elastic` and
          `ViscoAcoustic` only; 3-D takes the top face only.
        - Anisotropic equations, `DASZhao` and `DASElastic` raise
          `NotImplementedError` for any free surface.
        - Fixed when the propagator is built; assigning it afterwards raises
          `AttributeError`.

    See [Boundaries: free surface and PML](propagators.md#boundaries-free-surface-and-pml)
    and the notebook
    [per-edge free surface](../notebooks/wavefields/24_wavefield_per_edge_free_surface.ipynb).

- **topography**{: #topography } (*1-D integer array*, default `None`) – An
  irregular free surface: for each column, the row index of the surface in
  the model grid (`0` is the top row). It implies a free surface, so
  `free_surface=True` is not needed.

    !!! note "Limits"
        - The equation must implement the staircase surface on the `impl`
          that runs; otherwise construction raises `NotImplementedError`.
        - Cannot be combined with a non-zero `boundary_buffer`.

    See the notebook
    [topography](../notebooks/wavefields/15_wavefield_topography.ipynb).

- **topo_method**{: #topo_method } (*`"auto"` or `"image"`*, default
  `"auto"`) – The surface scheme used with `topography`. Both values select
  the staircase image method. Ignored without `topography`.

- **boundary_buffer**{: #boundary_buffer } (*int*, default `None`) – Number
  of non-absorbing cells between the model and the absorbing ramp on every
  absorbing face. `None` gives each equation the buffer its boundary saving
  needs.

    !!! note "Limits"
        - Boundary saving refuses a value below what the equation needs.
        - A non-zero value cannot be combined with `topography`.

    See [Boundary saving next to the PML](memory.md#bs-near-pml).

- **pml_type**{: #pml_type } (*str*, default `None`) – The PML formulation.
  `None` uses the equation's `default_pml_type`, which is the right choice
  in almost every case. A value outside `equation.supported_pml` raises
  `ValueError`.

### Backend

- **backend**{: #backend } (*str*, default `None`) – The array and autograd
  framework. `None` inherits the equation's backend, `"torch"` for
  `PropTorch`.

- **impl**{: #impl } (*`None`, `"c"` or `"eager"`*, default `None`) – The
  implementation that runs the time steps: `"c"` is the compiled core,
  `"eager"` is PyTorch operators with PyTorch autograd.

    ```python
    PropTorch(eq, ..., impl="c")       # compiled core
    PropTorch(eq, ..., impl="eager")   # pure PyTorch
    ```

    !!! note "What `None` picks"
        - On a CUDA device: `"c"` when the equation has a compiled
          implementation, otherwise `"eager"`.
        - On a CPU device, see [`backend` vs `impl`](propagators.md#backend-vs-impl).
        - An explicit `impl="c"` that cannot run falls back to `"eager"`
          with a `UserWarning`.

    See [Backends](backends.md).

- **eager_options**{: #eager_options } (*`EagerOptions`*, default `None`) –
  Options of `impl="eager"`: `torch.compile` flags, time steps per compiled
  call, the C-PML strip layout. Raises `ValueError` with `impl="c"`.

    ```python
    from sweep.propagator.options import EagerOptions
    PropTorch(eq, ..., impl="eager", eager_options=EagerOptions(steps_per_call=8))
    ```

    See [Tuning the eager step](eager-tuning.md) and
    [Propagator Options](../api/propagators/options.md).

- **cuda_options**{: #cuda_options } (*`CUDAOptions`*, default `None`) –
  Options of `impl="c"`. `memory` is the same as passing `memory=` directly;
  pass one or the other, not both. `step_launch` (`Acoustic` 2-D and `Acoustic3D` only) picks
  how each time step is launched: `"split"` (the default) runs the interior and
  the CPML band as separate kernels, `"fused"` runs one kernel over the whole grid.
  The results are the same (bit for bit up to `spatial_order=8`); which is
  faster depends on the GPU and the grid size, see
  [Step launch](propagators.md#step-launch). Other equations refuse `"fused"`.

### Gradient memory

- **memory**{: #memory } (*`Full()`, `BoundarySaving(...)` or `Ckpt(...)`*,
  default `BoundarySaving(storage="gpu")` for `impl="c"` and `Ckpt()` for
  `impl="eager"`) – How a call with gradients stores or rebuilds the forward
  wavefield for the backward pass. A forward-only call ignores it.

    ```python
    from sweep.propagator.options import Full, BoundarySaving, Ckpt

    PropTorch(eq, ..., memory=Full())                         # keep the forward wavefield
    PropTorch(eq, ..., memory=BoundarySaving(storage="cpu"))  # reconstruct from the boundary
    PropTorch(eq, ..., memory=Ckpt(mode="chunk", chunks=100)) # rematerialise from checkpoints
    ```

    !!! note "Limits"
        - The three modes are mutually exclusive; conflicting requests raise
          `ValueError`.
        - `ViscoAcoustic` and `DASZhao3D` have no compiled boundary saving;
          their `impl="c"` default is `Full()`.

    See [Memory-saving features](memory.md) and the notebook
    [Memory strategies](../notebooks/hpc/07_memory_strategies.ipynb).

### Buffers

- **B**{: #B } (*int*, default `1`) – Number of shots the `impl="c"` buffers
  are allocated for at first.

- **allow_growth**{: #allow_growth } (*bool*, default `True`) – Lets the
  `impl="c"` buffers grow when a call brings more shots than they hold. With
  `False`, such a call raises `ValueError`.

## Call arguments

```python
record = prop(wavelet, sources, receivers, models=None, return_wavefield=False)
```

- **wavelet**{: #wavelet } (*array or tensor*) – The source time function:
  `(nt,)` for one wavelet shared by all shots, or `(nshots, nt)` for one per
  shot.

- **sources**{: #sources } (*array or tensor*) – Source coordinates in grid
  indices, `(nshots, ndim)`, one point source per shot. Coordinates are
  `(x, z)` in 2-D and `(x, y, z)` in 3-D.

    !!! note "Source encoding"
        `(1, nsources, ndim)` fires all sources together as one shot. The
        wavelet is then `(nt,)` or `(nsources, nt)`, and `receivers` is
        `(1, nreceivers, ndim)`.

- **receivers**{: #receivers } (*array or tensor*) – Receiver coordinates,
  `(nshots, nreceivers, ndim)`, in the same coordinate order as `sources`.

- **models**{: #models } (*list of tensors*, default `None`) – The model
  parameters, in the order of `equation.models`, each a float32 tensor of
  size `shape`, shared by all shots. Another dtype raises `TypeError`.
  Tensors with `requires_grad=True` receive gradients from `backward()`.

    ```python
    vp = torch.full((nz, nx), 2000.0, device=dev, requires_grad=True)
    record = prop(wavelet, sources, receivers, models=[vp])
    ```

    !!! note "One model per shot"
        A model may also carry a leading shot axis, `(nshots, nz, nx)` or
        `(nshots, nz, ny, nx)`: shot `b` runs in `model[b]` and its gradient
        comes back per shot. Every finite-difference equation takes it except
        `ViscoElastic` and the Born equations other than `ElasticBorn`, which
        raise `NotImplementedError`. Domain decomposition runs one shot per
        call, so it has no such form.

- **return_wavefield**{: #return_wavefield } (*bool*, default `False`) –
  With `True`, the call returns `(record, snapshots)`. `snapshot_times=` or
  `snapshot_interval=` choose the time steps; the default keeps every step.
  Read by `impl="eager"`.

- **initial_state**{: #initial_state } (*dict*, default `None`) – The wavefield
  the first step starts from, `{name: tensor or 0}`; `None` starts from zero.
  `impl="eager"` only. See [Initial state](propagators.md#initial-state).

- **return_final_state**{: #return_final_state } (*bool*, default `False`) –
  With `True`, the call also returns the state after the last step, last in the
  tuple: `(record, final_state)` or `(record, snapshots, final_state)`.
  `impl="eager"` only.

- **nt**{: #call-nt } (*int*) – The number of time steps of a call without a
  source, `wavelet=None, sources=None`, which needs `initial_state=`. With a
  wavelet its length is the number of steps, and `nt=` raises.

**Returns** – the record, a tensor `(nshots, nt, nreceivers, nfields)` with
one field per entry of `receiver_type`.

See [Geometry conventions](propagators.md#geometry-conventions).

## Legacy arguments

These still work. New code uses the argument in the right-hand column.

| Argument | Use instead |
| --- | --- |
| `dev` | `device` |
| `use_ckpt` (warns), `ckpt_chunks`, `ckpt_mode`, `ckpt_num`, `ckpt_storage`, `ckpt_pinned_memory` | `memory=Ckpt(...)` |
| `boundary_saving_config` (warns) | `memory=BoundarySaving(...)` |
| `backend_options` | the arguments themselves; the dict is merged into the keyword arguments |

See [Memory-saving features](memory.md) for the mapping of each field.
