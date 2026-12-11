# SEM propagator

`sweep.sem.PropSEM` is the spectral-element counterpart of `PropTorch`. It
keeps the FD constructor and call — the same options with the same meaning
(`shape`, `abcn`, `free_surface`, `topography`, `memory`, `impl`, `device`),
the same geometry conventions, `models=[...]` input, `source_type` /
`receiver_type` selection, and a `(nshots, nt, nrec, ncomp)` seismogram — so
switching a script between the FD and SEM solvers is a construction-line
change, not a rewrite.

```python
import torch
from sweep.sem import PropSEM
from sweep.sem.equations import AcousticPotentialSEM2D

solver = PropSEM(
    AcousticPotentialSEM2D,
    shape=(141, 681), dh=25.0, dt=0.002,
    n_order=4,                    # GLL polynomial degree per element
    abcn=40,                      # C-PML in grid cells (ten elements), outside the model
    free_surface=True,            # the top; or edge names, as on PropTorch
    f_dominant=8.0, device="cuda",
)
seis = solver(wavelet, sources, receivers, models=[vp])   # (nshots, nt, nrec, 1)
```

One forward and one gradient, end to end, is
[Hello · SEM](../notebooks/sem/43_sem_forward_backward.ipynb).

The options PropTorch has mean what they mean there:

- `shape` is the model, and `abcn` grid cells of C-PML are added outside it on
  every side without a free surface; the model is edge-extended into them and
  its gradient stops at the model edge (see [The model edge](#the-model-edge)).
  On a half-space of 10 m elements under a 15 Hz force, the default ten-element
  layer reflects 1.5e-4 of the record (relative L2) on the velocity-stress
  classes and 1.6e-4 on the displacement ones, whose C-PML follows Xie et al. (2014),
  the scheme SPECFEM2D runs (the records agree to 7e-7); SPECFEM2D's Stacey condition reflects 5.7e-2
  (`test/sem/specfem_compare/run_compare_absorb.py`), and the SEM has no Stacey
  condition;
- `free_surface` — `True` (the top), edge names (`"top"`, `["top", "left"]`),
  a per-edge mask or an `{edge: bool}` dict; default `False`. On the
  velocity-stress solids (elastic and Biot) a C-PML side between two free
  faces is refused -- free top, left and right over an absorbing bottom, or
  free top and bottom with absorbing sides: the solid between the free faces
  is a plate, whose backward-propagating Lamb modes a PML amplifies, and the
  run grows without bound after a few seconds. Leave one face of the pair
  absorbing;
- `topography` — the surface row of every column, `(nx,)` in 2-D and
  `(ny, nx)` in 3-D, fractional rows allowed: a free surface on top, which the
  curved mesh follows (it passes through the rows at the element nodes);
- `memory` — `Full()`, `BoundarySaving(storage_dtype=...)` or
  `Ckpt(chunks=...)` from `sweep.propagator` (see
  [Boundary saving](sem-memory.md#boundary-saving)). Without it PropSEM takes PropTorch's
  default strategy: on `impl='c'` boundary saving where its kernels have it,
  checkpoints in chunks of 64 steps for the velocity-stress classes, else the full
  tape; on eager checkpointing in chunks of 8 steps; `memory_strategy` reports
  `'full'`, `'boundary'` or `'ckpt'`;
- `impl` — `None` runs the CUDA kernels where the equation has them and the
  device is CUDA, eager otherwise; `'eager'` / `'c'` choose;
- `eager_options` — `EagerOptions(...)` from `sweep.propagator` (or its dict),
  for `impl='eager'`: the step is compiled with `torch.compile` unless
  `use_compile=False`, with its `compile_mode`, `compile_dynamic`,
  `compile_backend` and `compile_fullgraph` (see
  [Speed and memory](sem-memory.md#speed-and-memory-on-impleager));
- `nt` is optional — the wavelet's length; checked when given — and `device`
  may be spelled `dev`.

Two SEM-specific constraints to know up front:

- every grid axis must tile into elements: `(n - 1) % n_order == 0` for each
  entry of `shape` — this includes the width of any cropped sub-model you
  build (see [local windows](#local-window-fwi) below);
- the absorbing layer is whole elements: `abcn` is a multiple of `n_order`
  (the default, `None`, is ten elements).

The SEM guide has five pages. This one covers the solver call, meshes, models,
sources, receivers and snapshots; the others are

- [Speed and memory](sem-memory.md) — eager compilation, shot batching on
  `impl='c'`, boundary saving and its ring precision;
- [Physics](sem-physics.md) — plane waves, anisotropy, visco-elastic,
  visco-acoustic, SH and Biot poroelastic waves;
- [Domain decomposition](sem-parallel.md) — one model over several GPUs;
- [Validation](sem-validation.md) — against SPECFEM2D and SPECFEM3D, the Biot
  checks, the boundary-saving and multi-GPU measurements, backend parity.

## Choosing an equation

| To model | Use |
| --- | --- |
| acoustic waves in 2-D, for FWI | `AcousticPotentialSEM2D` |
| water over an elastic sea floor (OBN, OBS) | `AcousticElasticSEM2D` |
| elastic waves in 2-D | `ElasticSEM2DDeformed` (displacement, SPECFEM2D's scheme) or `ElasticVSSEM2DDeformed` (velocity-stress) |
| anisotropy in 2-D | `ElasticVTISEM2DDeformed`, `ElasticTTISEM2DDeformed` |
| attenuation in 2-D | `ViscoElasticVSSEM2DDeformed`; `ViscoElasticSEM2DDeformed` (SPECFEM2D's scheme); `ViscoAcousticPotentialSEM2D` |
| SH waves | `ElasticSHSEM2DDeformed` |
| poroelastic waves | `BiotVSSEM2DDeformed`, `BiotAnisoPermSEM2DDeformed`, `ViscoBiotVSSEM2DDeformed`; `BiotVSSEM3DDeformed` |
| acoustic waves in 3-D | `AcousticSEM3D`; `AcousticSEM3DDeformed` under a topography |
| elastic waves in 3-D | `ElasticVSSEM3D`; `ElasticVSSEM3DDeformed` under a topography |
| anisotropy or attenuation in 3-D | `ElasticVTISEM3D`, `ElasticTTISEM3D`, `ViscoElasticVSSEM3D`, each with a `...Deformed` twin |

The 2-D classes mesh with Quad9 elements, curved where a topography or an
interface asks for it, except the flat Quad4 forms `AcousticSEM2D` and
`ElasticSEM2D`. In 3-D, `Deformed` marks the Hex27 mesh that follows a
topography and interfaces; the other 3-D classes mesh flat Hex8 boxes. `VS` is
the first-order velocity-stress form, `Potential` SPECFEM's potential form of the
acoustic wave equation.

Every class runs on `impl='eager'`. On `impl='c'` (the first four rows with a
C-PML):

| On `impl='c'` | Classes |
| --- | --- |
| boundary saving | `AcousticPotentialSEM2D`, `ElasticSHSEM2DDeformed`, `AcousticElasticSEM2D`, `ElasticSEM2DDeformed`, `AcousticSEM3D`, `AcousticSEM3DDeformed` |
| domain decomposition | `AcousticPotentialSEM2D`, `AcousticElasticSEM2D`, `ElasticSEM2DDeformed`, `AcousticSEM3D`, `AcousticSEM3DDeformed` |
| shot batching, illumination | `AcousticPotentialSEM2D`, `ElasticSHSEM2DDeformed`, `AcousticElasticSEM2D`, `ElasticSEM2DDeformed` |
| a different model for each shot of a batch | `AcousticPotentialSEM2D`, `ElasticSHSEM2DDeformed` |
| forward and gradient, with checkpoints in place of boundary saving | the velocity-stress classes (elastic, VTI, TTI, visco-elastic; 2-D and 3-D) and the Biot classes |
| forward and gradient, without a C-PML | `ElasticSEM3D`, `ElasticSEM3DDeformed` |
| not available | `AcousticSEM2D`, `AcousticSEM2DDeformed`, `ElasticSEM2D`, `ViscoElasticSEM2DDeformed`, `ViscoAcousticPotentialSEM2D` |

On `impl='eager'` boundary saving takes every class but the dissipative ones
(visco-elastic, visco-acoustic, Biot), and illumination every class but Biot;
eager has no domain decomposition. The conditions of each feature are in its
section: [Boundary saving](sem-memory.md#boundary-saving),
[Shot batching](sem-memory.md#shot-batching-on-implc),
[Domain decomposition](sem-parallel.md), [Illumination](#illumination).

`sweep.sem.equations.describe()` prints the full table (physics, symmetry,
attenuation, formulation, mesh family, C-PML support, fields, receiver
components) for every equation class, and `sweep.sem.equations.find(...)` the
rows that meet conditions on those columns (see
[Equations](equations.md#sem-family-spectral-elements)). `sweep list equations`
lists them next to the finite-difference ones, `sweep show <Equation>` prints
one's fields, source and receiver types and the `models=` it takes (see
[CLI](cli.md)), and the API is in the [SEM reference](../api/sem/index.md).

## Reading a grid model

A model on the grid, `(nz, nx)` (3-D `(nz, ny, nx)`), is read onto the GLL nodes as the mean
of its bilinear interpolant (trilinear in 3-D) over a box around each node. Along each line of
nodes the boxes tile the line, each as wide as its node's quadrature weight: two neighbours'
boxes meet where the weight summed from the element's start reaches the first one's. The two
ends of a line, the free surface among them (a topography's included), read at the node. Past
the model's edges the model is its edge value, as the absorbing layer reads it (see
[The model edge](#the-model-edge)). A GLL-native model, `(E, ngll, ngll)` (3-D
`(E, ngll, ngll, ngll)`), is taken as it is.

- **The gradient** reaches the grid through the transpose of the read, and on a flat mesh every
  grid sample collects exactly its share of the quadrature weight, whatever the size of the
  elements; in a doubling brick, whose elements slant, 0.89 to 1.09 times its share. Read at
  the nodes themselves, which crowd towards the element faces, the sample in the middle of an
  element collected 1.42 times its share along each axis and its two neighbours 0.75 times
  (0.57 to 2.0 in 2-D): a checkerboard of the element size in every gradient. In a waveform
  gradient on an 81 x 161 model of 10 m at 8 Hz, the part a five-point smoothing removes was
  17.6% of the L2 norm and is now 3.6%. Boxes centred on their nodes would read a linear model
  exactly, but give 0.96 to 1.09 times the share on elements four cells wide and 0.52 to 1.24
  on elements sixteen cells wide (along one axis): stripes in the gradient of a graded or
  doubled mesh.
- **The price** is that a box is not centred on its node. The centres are off by up to 0.0134
  of the element along each axis (`n_order=4`), so a model linear along an axis is read at the
  box centres, a small zig-zag about its values at the nodes. On a smooth model (a linear
  gradient and a Gaussian anomaly, 40 m elements on a 10 m grid, 8 Hz), the records moved by
  1.0e-4 (acoustic) and 5.4e-4 (elastic) against the same model given at the GLL nodes; read at
  the nodes, by 3.4e-5 and 1.2e-5. The offset grows with the element: a mesh whose lower rows
  are twice as tall differs from the uniform one by 2.1e-4, where the model given at the nodes
  gives 5.2e-6. For a comparison at that level, give the model at the GLL nodes.
- **A step between two grid rows** is a ramp one cell wide, and read at the nodes its
  reflection moved with where the step fell between them: against a converged reference (a
  5 m mesh whose rows meet the step), 5.6%, 8.6% and 22.3% off for steps at three depths 10 m
  apart on a 10 m grid, arriving up to 3.2 ms late. Read as the mean, 4.1%, 3.6% and 6.0%,
  within 0.4 ms, at 3-5% lower amplitude.
- **A step that has to be exact** needs the mesh to follow it: see the next section.

## Curved interfaces

A grid model is read onto the GLL nodes as a smooth function (see
[Reading a grid model](#reading-a-grid-model)), so a material step that does not fall on
element boundaries is smeared over the elements it crosses. With `interfaces`, the mesh follows
internal interfaces instead, as SPECFEM2D's internal mesher follows those of its
`interfaces.dat`.

- **The interfaces.** Each is given like `topography`: its row in every column, `(nx,)` in
  2-D and `(ny, nx)` in 3-D, fractional rows allowed, top-down.
- **The layers.** The surface (or the topography), the interfaces and the model's last row
  bound the layers, and each layer gets whole element rows. `interface_elements` sets them,
  top-down; by default the layers share the model's `(nz - 1) / n_order` rows by their mean
  thicknesses. Counts summing to another total make the rows taller or shorter than the
  model's, a graded mesh (see [Graded meshes](#graded-meshes)). In every column of control
  nodes, a layer's rows are graded linearly between its two interfaces.
- **The absorbing pads** join the layers next to them, and the interfaces stay flat across the
  lateral pads.

Interfaces need the curved meshes: the Quad9 classes in 2-D and the Hex27 ones (the
`...Deformed` classes) in 3-D. `element_layer` gives each element's layer, and
`layered_model(values)` gives a GLL-native model of one value per layer, which steps exactly at
the interfaces:

```python
from sweep.sem import AcousticElasticSEM2D, PropSEM

seafloor = (600.0 - 150.0 * np.exp(-((x - 1800.0) / 300.0) ** 2)) / dh   # rows, z down
solver = PropSEM(AcousticElasticSEM2D, shape=(nz, nx), dh=dh, dt=dt, free_surface=True,
                 interfaces=[seafloor], interface_elements=[60, 240],
                 source_type=["chi"], receiver_type=["p", "vx", "vz"])
models = [solver.layered_model(v)
          for v in ([1500.0, 3000.0], [0.0, 1500.0], [1020.0, 2400.0])]     # vp, vs, rho
seis = solver(wavelet, sources, receivers, models=models)
```

The values may be tensors that require gradients. Against SPECFEM2D's mesh of the same
interfaces, see [Against SPECFEM2D](sem-validation.md#against-specfem2d).

In 3-D the mesh is `build_layered_hex27`'s, and a sea floor is the case that needs it:
`BiotVSSEM3DDeformed` models the water and a dry rock in one mesh (its fluid and dry elastic
regions, coupled as SPECFEM3D couples its acoustic and elastic domains), but each element has
to be wholly one medium, so a curved sea floor has to run along element faces:

```python
from sweep.equations.biot_params import biot_elastic, biot_fluid
from sweep.sem import BiotVSSEM3DDeformed, PropSEM

solver = PropSEM(BiotVSSEM3DDeformed, shape=(nz, ny, nx), dh=dh, dt=dt, free_surface=True,
                 interfaces=[seafloor], interface_elements=[3, 7],      # seafloor: (ny, nx) rows
                 source_type=["p"], receiver_type=["vx", "vy", "vz", "p"])
water, rock = biot_fluid(1020.0 * 1500.0 ** 2, 1020.0), biot_elastic(2400.0, 1300.0, 2000.0)
models = [solver.layered_model(c) for c in zip(water, rock)]
seis = solver(wavelet, sources, receivers, models=models)
```

The control nodes of the Hex27 elements, mid-nodes included, lie on the interfaces at their
columns, so the faces between the layers follow the interfaces' curvature. SPECFEM3D's
internal mesher takes only the corners from its interfaces and puts the mid-nodes of its
27-node elements at their averages, which makes its elements straight-sided. On that straight-sided mesh of a curved interface
(20 m of relief over 320 m) `ElasticVSSEM3DDeformed` agrees with SPECFEM3D to 3e-14; on its own
mesh, whose faces follow the interface, the records differ from SPECFEM3D's by 9e-3, which is
the difference between the two meshes (a 10 m element's straight face departs from the curve
by up to 0.1 m there). See [Against SPECFEM3D](sem-validation.md#against-specfem3d). Notebook 61 shows a
seamount in 3-D.

## Graded meshes

The model's element rows are all `n_order * dh` tall, set by the slowest speed the grid has
to resolve. Where the rock is faster, rows that tall carry more GLL points per wavelength than
the run needs. With flat `interfaces` and `interface_elements` that sum to fewer rows than the
model's, the rows below an interface get taller: a layer of `q` model rows meshed in `p`
elements has rows `q / p` times the model's height.

`suggest_grading` picks the layers from the slowest wave speed on the grid (`vs` in a solid,
`vp` in a fluid or an acoustic model):

```python
from sweep.sem import ElasticVSSEM2DDeformed, PropSEM, suggest_grading

g = suggest_grading(vs, dh)          # SEMGrading(68 element rows instead of 90; ...)
solver = PropSEM(ElasticVSSEM2DDeformed, shape=vs.shape, dh=dh, dt=dt, free_surface=True,
                 **g.kwargs)          # interfaces=..., interface_elements=...
```

By default a row may be as tall as keeps the resolution the model's own rows give at the
slowest speed: the slowest rows keep the model's height, and a row whose slowest speed is `r`
times that is up to `r` times taller. With `f_max`, a row is instead as tall as `ppw` GLL
points per shortest wavelength allow (`n_order * v_min / (f_max * ppw)`), and the function
warns where `dh` itself gives fewer. Each layer is at most `growth` (default 2) times taller
than the one above, the layers start and end on the model's rows, a low-velocity zone gets
the shorter rows back, and with a `topography` the first layer reaches below its deepest point.

What changes, and what does not:

- **The element count.** A linear gradient from 1500 to 4500 m/s over 360 rows of 5 m keeps
  68 of the 90 rows (61 with `growth=1.5`). Each step costs in proportion to the elements.
- **The time step does not.** The smallest GLL spacing is still the lateral one, the model's,
  so `dt` stays where it was; only the element count drops.
- **The model read.** In a tall row the GLL nodes are several grid rows apart. Each node
  reads the model's mean over its share of the column, as on every mesh (see
  [Reading a grid model](#reading-a-grid-model)): every grid row is in the model and collects
  exactly its share of the gradient, however tall the rows. Read at the nodes, the rows between
  them would drop out and the gradient would come back in stripes. The boxes' offset from the
  nodes grows with the row height, so a grid model moves the records a little more on a graded
  mesh than on the uniform one.
- **The absorbing layers** keep the model's element height (the bottom pad becomes a layer of
  its own), so the C-PML is as thick, in metres and in elements, as on the uniform mesh.

On a gradient from 1500 to 3500 m/s on 161 x 321 nodes of 5 m (an 8 Hz Ricker), a graded mesh
with 15 rows instead of 25 in its lower 100 model rows changes the records by 3.7e-7 with the
model given at the GLL nodes (float64), and by 3.4e-5 with the model read from the grid; on
81 x 161 nodes of 10 m (1500 to 3000 m/s, 5 Hz), whose taller rows still get 9 GLL points per
wavelength, by 5.2e-6 and 2.1e-4. The gradient of a misfit
with respect to the grid model matches central differences to 8e-11 after Richardson
extrapolation, and the CUDA kernels match eager on a graded mesh
(`test/sem/test_sem_graded_mesh.py`). Graded meshes need the curved-element classes (Quad9,
Hex27), as interfaces do. The 3-D acoustic classes run `impl='c'` on one GPU through one strip
of the multi-GPU decomposition, which takes a graded mesh; cutting it into strips
(`sweep.sem.dd` with more than one) does not yet.

## Doubling layers

A graded mesh makes the rows taller where the rock is faster, but its columns stay as narrow as
the model's. `interface_coarsening` widens them too: it gives each layer's element width in
model elements, top-down, 1, 2, 4 and so on. Where a layer is twice as wide as the one above,
its first row is a row of doubling bricks, the 2-D section of SPECFEM3D's superbrick: under
every four narrow elements, six elements in two half rows end on two wide ones. Where a layer
is half as wide as the one above, the wider layer's last row holds the brick upside down.
Every node is shared by all the elements that touch it, so no node is left hanging and the
fields are continuous across the doubling without constraints.

`suggest_grading(coarsen=True)` widens a layer as much as it makes its rows taller, so the
elements keep their shape (it needs `growth=2`, the default):

```python
from sweep.sem import AcousticSEM2DDeformed, PropSEM, suggest_grading

g = suggest_grading(vp, dh, coarsen=True)
# SEMGrading(16 element rows instead of 20; rows 0-44: 40 m, rows 44-80: 72 m x 2)
solver = PropSEM(AcousticSEM2DDeformed, shape=vp.shape, dh=dh, dt=dt, free_surface=True,
                 **g.kwargs)   # interfaces, interface_elements, interface_coarsening
```

The widths are checked when the solver is built:

- They are powers of two, and neighbouring layers are equal or a factor of two apart.
- The element columns across the padded model (the model's and the absorbing pads') are a
  multiple of four times the narrower width at every doubling, and of the widest width. When
  they are not, the error says which; change `nx` or `abcn`.
- A layer wider than both its neighbours has bricks at both ends and needs two rows or more.

What changes, and what does not:

- **The element count.** In the three layers below, 602 elements instead of 1568; taller rows
  alone give 1064.
- **The time step, if the rows stay short.** A brick's half rows are half as tall as its
  layer's rows. In a layer that keeps the model's row height they halve the stable time step
  (0.43 ms instead of 0.86 ms below). In a layer whose rows are twice as tall, as
  `suggest_grading(coarsen=True)` makes them, they are as tall as the rows above, and the
  time step stays. `check_discretization` reports the limit.
- **The model read** is the mean over each node's share, as on every mesh. In the brick rows,
  whose elements slant, boxes along the axes give each grid sample 0.89 to 1.09 times its share
  of the gradient, and exactly its share elsewhere. `element_layer` and `layered_model` give
  each element its layer, bricks included.
- **The absorbing layers** are as thick in metres as on the uniform mesh. The bottom pad keeps
  the model's element height and takes the last layer's width; a side pad takes the width of
  the layer it joins, so it has fewer elements across in a wide layer.

On 81 x 161 nodes of 10 m with three layers (1500, 2800 and 4800 m/s, steps at 200 and 440 m,
a 6 Hz Ricker), widths 1, 2 and 4 with rows 40, 80 and 120 m tall run a shot in 8.5 s instead
of 18 s (eager on a CPU, float64) at the same time step. Their records differ from the
uniform mesh's by 1.9%. The uniform mesh's own records differ by 7.1% from a reference with
`n_order=8` on 5 m, and the doubled mesh's by 8.2%: at contrasts this strong the error is in
how well the layers are resolved, and the doubling adds about 1% to it. In the same box with
one speed (3000 m/s), where a doubling is a mesh line and nothing else, the records differ from
the uniform mesh's by 3.4e-4, and what arrives after the direct wave at the receivers within
100 m of the source by less than 1e-4 of its peak.

`test/sem/test_sem_doubling.py` checks the mesh as a discretisation: a field linear in x and z
leaves no residual at the inner nodes (the patch test, which a hanging node fails), and the
stiffness is symmetric with the constants in its null space. With one medium the records match
the uniform mesh's to 1.6e-4 (acoustic), 3.5e-5 (elastic) and 8.2e-5 (velocity-stress), and to
9.9e-5 with water over the rock and the sea floor on the bricks. The gradient matches central
differences to 1.1e-12 after Richardson extrapolation, and boundary saving and checkpointing
give the full-storage gradient to 1e-13.

Every 2-D class that takes a curved mesh runs on a doubled one with `impl='eager'`: with
topography, the C-PML, boundary saving and checkpointing, shot batches and per-shot models,
illumination, strain and rotation receivers, moment-tensor sources, float32 and
`torch.compile`. On `AcousticElasticSEM2D` and the Biot classes, a fluid-solid face may meet a
brick's slanted side; the faces are found through each element's neighbours. The CUDA
kernels (`impl='c'`) take the bricks as any other elements: on a doubled mesh their records
and gradient are eager's to 1e-5 in float32, with boundary saving and checkpointing,
illumination, strain and rotation receivers, stress sources and shot batches. The 2-D Biot
classes are the exception: their kernels keep four copies of a node, and a brick's corners
are in six elements, so `impl=None` runs them on eager and `impl='c'` refuses. Not yet: 3-D,
plane-wave incidence, `return_wavefield` and the multi-GPU decomposition (`sweep.sem.dd`
cuts the mesh into strips of element columns, which a doubled mesh does not have). They
refuse a doubled mesh by name.

## Checking a run before it starts

`solver.check_discretization(models)` reads the mesh, `dt` and the models and reports the
fewest GLL points per shortest wavelength in any element and the largest Courant number on an
element's smallest GLL spacing, each with that element's place in grid indices:

```python
report = solver.check_discretization([vp, vs, rho])        # f_max = 2.5 * f_dominant
# SEMCheck(15.0 points per wavelength at 20 Hz, fewest at (194, 2); Courant 0.41 (limit 0.6)
#          at (242, 162), dt 0.0004 s, stable up to 0.000592 s; 0 warning(s))
```

The slowest speed is `vs`, or `vp` where there is no `vs` or it is zero (a fluid); the fastest
is `vp` (on the VTI and TTI classes the horizontal P speed, `vp * sqrt(1 + 2 epsilon)`). It
warns below `ppw` points (default 5) and above 90% of the leapfrog's Courant limit, which at
`n_order=4` was measured on a homogeneous model over 4000 steps: 2-D acoustic stable at 0.60
and not at 0.65, 2-D elastic at 0.65, 3-D acoustic stable at 0.45 and not at 0.50. The Biot
classes, whose speeds follow from their coefficients, are not covered.

## Per-shot models

`models=[vp]` accepts either a shared model or a **per-shot batch** with a
leading shot axis:

```python
vp_b = torch.stack([vp_for_shot_0, vp_for_shot_1, ...])   # (B, nz, nx)
seis = solver(wavelet, sources, receivers, models=[vp_b]) # shot b uses vp_b[b]
```

- Dropping the batch axis broadcasts one model over all shots (the
  "same model, different source positions" case) — on `impl='c'` this reads
  the single model with stride 0 rather than copying it per shot.
- Entries mix freely: `models=[vp_b, rho]` gives each shot its own `vp` and a
  shared `rho`.
- The number of shots and the model batch must agree (`B == nshots`).
- Gradients stay **per shot**: `vp_b.grad[b]` receives only shot `b`'s
  contribution (zero cross-shot leakage, pinned by tests).

Two batch-wide conventions make `impl='c'` (one batched kernel sequence) and
`impl='eager'` (a per-shot loop) return the same numbers:

- **one C-PML profile for the whole batch**, built with the batch-max vp —
  the damping profile is per-mesh in the batched kernels, so eager must not
  give each shot its own damping strength;
- a broadcast model's gradient is the sum over shots (above).

On `impl='eager'`, per-shot models run as a loop over shots (the vmapped
fast path applies to the shared-model batch only); results match `impl='c'`
at the run-to-run noise floor either way.

## Local-window FWI

The FD "local model window" pattern — propagate every shot in a cropped
sub-model around its own aperture instead of the full model — needs no
dedicated machinery on SEM: it is per-shot models plus tensor slicing, and
autograd scatter-adds overlapping windows back onto the full model.

```python
# One window shape W for all shots (a streamer is translation-invariant),
# rounded UP to the SEM element-tiling constraint:
W += (-(W - 1)) % n_order

solver = PropSEM(AcousticPotentialSEM2D, shape=(nz, W),         # window-sized
                 memory=BoundarySaving(), ...)

def batched_syn(vp_full, wavelet):
    crops = torch.stack([vp_full[:, x0[s]:x0[s] + W] for s in range(nshot)])
    return solver(wavelet, loc_sources, loc_receivers,   # window-local coords
                  models=[crops])

loss = misfit(batched_syn(vp_full, wavelet), obs)
loss.backward()          # overlapping windows scatter-add into vp_full.grad
```

Because the window-local geometry is identical for every shot, the receiver
rows match and the call lands on the batched kernel path — the batch differs
only in its material crops. Practical notes:

- pick the padding so no window clips at the model edge; a clipped window
  shifts its local geometry and drops the batch back to the per-shot loop
  (still correct, just slower);
- the window's side boundaries are artificial truncations that carry the
  absorbing layer — size the padding accordingly, exactly as in the FD
  version;
- the window width `W` must satisfy `(W - 1) % n_order == 0`.

A complete Marmousi inversion in this style is
[notebook 44](../notebooks/sem/44_sem_batched_local_window_fwi.ipynb) — the SEM
twin of the FD
[notebook 23](../notebooks/fwi/23_batched_local_window_fwi.ipynb), same recipe on
both solvers.

## FD-aligned receiver components

Field data arrives as pressure and particle velocity, so PropSEM converts
internally -- ``receiver_type=['p', 'vx', 'vz']`` works exactly like the FD
side, on every equation and both backends:

```python
solver = PropSEM(AcousticElasticSEM2D, ..., receiver_type=["vx", "vz"])  # OBS
hydro  = PropSEM(AcousticElasticSEM2D, ..., receiver_type=["p"])   # hydrophone
```

Per family: ``p = -d2(chi)/dt2`` on the potential-form acoustics (SPECFEM
normalization), ``vx/vy/vz = d(u)/dt`` on the displacement elastics, and pure
name aliases where no transform is needed (the scalar-wave acoustics' field is
already the pressure-like wavefield; the velocity-stress family already
evolves velocities). The conversion is a matched-stencil time difference of
the recorded traces, applied on the way out -- shot batching, boundary saving
and gradients all flow through it unchanged. Derived names are receivers
only: as a ``source_type``, ``p`` is refused, and on the elastics ``vx`` /
``vz`` name a force (see [Source types](#source-types)).

On the potential forms (``AcousticPotentialSEM2D`` and the water of
``AcousticElasticSEM2D``) the wavelet is the **pressure** source, as on the
pressure form and ``PropTorch``: the records are those of chi driven by minus
the wavelet's double time integral, so the same wavelet gives the same ``p``
waveform on ``AcousticSEM2DDeformed`` and on the potential form, and in the
fluid-solid class ``p`` agrees with ``vx``/``vz``. The amplitude still
differs by ``kappa = rho*c^2`` at the source (the potential form's normalization).
PropSEM gets these records from the run the wavelet itself drives -- the
equations are linear and time-invariant, so that run records ``p`` sample for
sample and ``chi``/``u``/``v`` are its running integrals -- which keeps float32
from differencing a double integral; only ``return_wavefield=True`` runs the
integrated wavelet, so that the snapshots are chi and u. A wavelet with a
non-zero mean (or first moment) leaves chi and u a static (or ramping) offset
that ``p`` and ``v`` do not see. ``SEMPropagator`` and ``SEMModelParallel``
below PropSEM still take the wavelet as the chi source. Without a
``receiver_type`` PropSEM records ``p`` on the potential form and ``p``,
``vx``, ``vz`` on the fluid-solid class (PropTorch's defaults); ``chi`` is a
near-DC tail, a poor record to fit -- ask for it by name.
### Strain, rotation and pressure

A receiver can also record a spatial derivative of the fields, the seismograms
SPECFEM2D's `seismotype` 4 and 5 give and that DAS and rotational sensors
record. It takes the gradient of its element's basis at its point
(`sweep.sem.receivers`), so it runs on both backends, in shot batches and
under every memory mode, and the gradient reaches the model through it:

| `receiver_type` | on | records |
| --- | --- | --- |
| `exx`, `ezz`, `exz` (3-D also `eyy`, `exy`, `eyz`) | the elastic classes | the strain `(d_i u_j + d_j u_i) / 2` |
| `rot_y` (3-D `rot_x`, `rot_y`, `rot_z`) | the elastic classes | the rotation `curl(u) / 2`, in the solver's axes (z down); in 2-D SPECFEM2D's curl seismogram |
| the same with `_t` | the elastic classes | their rates (DAS records the strain rate `exx_t` along a horizontal fibre) |
| `p` | the isotropic elastic classes | the pressure `-kappa div u`, `kappa = lambda + 2 mu / 3` at the receiver, as SPECFEM takes it (plane strain in 2-D) |
| `ux`, `uz`; `vx`, `vz`; `ax`, `az` | the potential form | the particle displacement `grad(chi) / rho` of `AcousticPotentialSEM2D`, its velocity and acceleration |

On the velocity-stress classes, whose fields are the velocity, the strain is
the running sum of its rate times `dt` -- the displacement their leapfrog
integrates. On `AcousticElasticSEM2D` every receiver takes the medium its
element holds: `vx`, `vz` (and `ux`, `ax`, ...) are the fluid's particle
motion in the water and the displacement's in the rock, `p` is `-d2(chi)/dt2`
in the water and `-kappa div u` in the rock, and the strain and rotation are
zero in the water. The anisotropic classes have no `p`.

The field's gradient jumps across element edges, and receivers on a regular
line sit on them every few channels: a receiver on an edge takes every element
that meets there by its share, as a moment source is spread over them
(`EdgeStamp`), in its own medium on a fluid-solid form. Its own element, whose
medium and material it takes, is the one to the right of the edge or below it
(and at larger y in 3-D), in float32 as in float64: a receiver exactly on a
sea floor is in the rock, so a hydrophone goes just above the floor.

Against SPECFEM2D, which records the same quantities, on the water over the
rock (`test/sem/specfem_compare/run_compare_box.py`): inside an element the
particle velocity at the hydrophones and the pressure at the geophones agree
to round-off (4e-12..5e-12 on the curved sea floor). SPECFEM2D takes one
element at an edge, so a receiver there differs by the gradient's jump: 1e-4
to 2e-4 (median) on the flat sea floor, whose receivers all sit on edges.

## Source types

On the elastic equations `source_type` takes `PropTorch`'s names as well as
the equation's own source fields, and means the same source:

| `source_type` | source | the wavelet is |
| --- | --- | --- |
| `["vz"]`, `["vx"]` (or the field's own name, `v_z` / `u_z`) | a body force along that axis | the force |
| `["vx", "vz"]` | a force at 45°, not an explosion | the force |
| `["sxx", "szz"]` | an explosion: moment tensor `Mxx = Mzz = 1` | the moment rate |
| `["sxz"]` | a shear moment, `Mxz = Mzx = 1` | the moment rate |
| 3-D: `["sxx", "syy", "szz"]`, `["sxy"]`, ... | the explosion, the shear moments (`syy`, `sxy`, `syz` too) | the moment rate |

```python
solver = PropSEM(ElasticVSSEM2DDeformed, ..., source_type=["sxx", "szz"],
                 receiver_type=["vz"])
```

FD injects a source by adding the wavelet to the named fields every step, so
on a stress field the wavelet is the moment *rate*. A SEM elastic equation has
no stress source field -- its loads act on `u` / `v` -- so `PropSEM` stamps
the moment tensor as a weak-form load and drives it with the wavelet's
running integral. With that, the same `source_type` and wavelet give FD's
waveform (`test/sem/test_sem_source_type_fd.py` runs both and checks it);
without it the SEM record would be one time derivative off. The amplitude
scales still differ between the backends.

The default stays a unit vertical force (FD's elastic default is the
explosion). A force and a stress cannot be mixed in one call (they take the
wavelet differently), and a per-call `source_vector` only applies to a
force. Both backends carry every source
type: the kernels only ever see the assembled per-field patterns.

A stress source on an element edge -- every `n_order`-th grid index lands on
one -- is stamped in every element that meets there, each taking the share of
a small disk it holds (half a side on an edge, the corner angles at a
corner): the moment tensor differentiates the basis, whose gradient jumps
across the edge, and stamped in one element the explosion came out 1-2%
lopsided. In 3-D the disk is a ball: a face gives each side half, an edge or a
corner of an axis-aligned mesh a quarter or an eighth, and a curved mesh the
solid angles there. A force needs none of this; its stamp has no derivative.
`test/sem/test_sem_moment3d.py` checks the 3-D stamp against differences of
the point load, the shares, the mirror symmetry of an explosion on a corner and
Hex27 against Hex8.

## Wavefield snapshots

`return_wavefield=True` (eager) returns `(seis, snapshots)` with
`PropTorch`'s `snapshot_times` / `snapshot_interval` rule (default: every
step) and its layout: the snapshots are on the grid of the model and its
absorbing layer, each grid point taking the SEM field through its element's
basis (zero above a topography):

```python
seis, snaps = solver(wavelet, sources, receivers, models=[vp],
                     return_wavefield=True, snapshot_times=[400, 800])
# snaps: (nsnap, nfield, nshots, 1, nz + pads, nx + pads), detached, on the host
solver.snapshot_fields               # the fields, e.g. ['v_z']
```

The fields are the ones the receivers record from (`v_z` behind
`receiver_type=["vz"]`, `chi` behind `p` on the potential form); the shots
run one by one. A receiver records through the same basis, so its trace is the
snapshot at its grid point. `impl='c'` keeps no intermediate state and refuses
snapshots, as do an explicit `BoundarySaving()` and `Ckpt()`; the default
strategy gives way to the full tape for them.

## Illumination

`compute_illumination = True` gives PropTorch's pair after a call and its backward:

```python
solver.compute_illumination = True
syn = solver(wavelet, sources, receivers, models=[vp])
(syn * obs).sum().backward()
image = vp.grad / (solver.source_illumination + eps)
solver.receiver_illumination           # after the backward
```

- **`source_illumination`** is `sum_t |a|^2` at every GLL node, summed over the
  shots. `a` is the second time derivative of the field the gradient is built
  from: `chi_tt` on the potential forms, whose chi in PropSEM's run is the
  pressure the wavelet drives (the wavelet is the pressure source, see above),
  so `a = p_tt` as on the pressure form; `u_tt` on the displacement forms
  and `v_t` on the velocity-stress forms. It is the pseudo-Hessian of Shin et al.
  (2001) and SPECFEM2D's first approximate Hessian (`APPROXIMATE_HESS_KL`,
  `b_accel . b_accel`).
- **`receiver_illumination`** is `sum_t |lambda|^2`, where the adjoint wavefield
  `lambda = M^-1 dL/df` is the field's gradient mapped back through the mass the
  step inverts.

Both come out shaped like the call's models, the way the gradient does. Each
element's GLL nodes take their node's value times `w |J|`, the factor every
model value's gradient carries, and a grid model takes the transpose of its read
(see [Reading a grid model](#reading-a-grid-model)). So `grad / illumination` divides out
the quadrature and the read.

On `AcousticElasticSEM2D` the fluid's and the solid's fields add on the
interface nodes. Their units differ there, so compensate each domain apart. The
switch does not change the gradient.

It runs on `impl='eager'` (on the full tape, shot by shot: an explicit
`BoundarySaving()` or `Ckpt()` is refused, the default strategy gives way) and on
`impl='c'` for the 2-D C-PML paths: `AcousticPotentialSEM2D` (and
`ElasticSHSEM2DDeformed` on its kernels), `ElasticSEM2DDeformed` and
`AcousticElasticSEM2D`. On `impl='c'` it also covers the
shot batch and boundary saving, and the eager and CUDA values agree to 1e-5. The sums are
kept in fp64 and returned as fp64: the receiver term reaches 1e43 on notebook 48's model,
out of fp32's range.

Record the field itself when you want the receiver term. A derived receiver such as
`p = -chi_tt` differentiates the residual twice in the adjoint, which weights it by
`omega^4` toward frequencies the mesh does not resolve. The receiver illumination then
follows that part. In notebook 48 recording `p` instead of `chi` steps it by 3x at the
first reflector and puts the mesh's lines into it; the source term and the image are
unaffected.
`impl='c'` without a C-PML, the 3-D paths and domain decomposition refuse it, as
do the Biot classes, whose solid and fluid velocities share a 2x2 mass
(`test/sem/test_sem_illumination.py`).

## The model edge

The absorbing layer reads the model's edge values, as FD's edge padding
does, and like FD the gradient stops at the model edge: the layer's material
is a constant of the model, so the band's sensitivity does not pile up on the
outermost ring of cells. On the notebook-36 model that ring carries 4.3% of the
gradient's L2, against FD's 4.2%. A node on the model edge counts as inside, on
both elements that share it, which is what keeps the eager and `impl='c'`
gradients equal.

## A sea floor through the absorbing layer

On `AcousticElasticSEM2D` a sea floor may run through the side bands of the C-PML: the
interface points inside a band carry the stretching of both domains' absorbing forms
(`sweep.sem.coupling.InterfaceCPML`), on both backends, in the shot batch, under boundary
saving and on domain decomposition, and the floor there reflects no more than the layer does
on the rock alone. `PropSEM` extends the interfaces flat across the lateral pads, so its
floor is horizontal in the bands; a sloped one, through the low-level
`AcousticElasticSEM2D.build`, works too. A band corner on the interface is refused, as in
SPECFEM2D. The coupling terms are in
[SEM internals](../dev/sem_internals.md#a-sea-floor-in-the-c-pml), the measurements in
[Validation](sem-validation.md#a-sea-floor-through-the-absorbing-layer).
