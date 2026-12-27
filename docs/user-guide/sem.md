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
  multiple of four times the narrower width at every doubling, and of the widest width; in
  3-D the elements along y too. When they are not, the error says which; change `nx`, `ny` or
  `abcn`.
- A doubling takes one row of the wider layer in 2-D and two in 3-D, so a layer wider than
  both its neighbours, with bricks at both ends, needs two rows or more in 2-D and four in
  3-D. `suggest_grading(coarsen=True)` widens a layer too thin for its doublings one step
  less.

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

**In 3-D** a doubling widens the elements along x in one element row and along y in the next.
The first row is the 2-D brick drawn out along y, over the narrow elements' width; the second
is the same brick across y, drawn out along x over the wide elements' width. Under every
4 x 4 narrow elements, 36 elements in the two rows end on 2 x 2 wide ones, and every node is
shared (a node is in up to twelve elements). Where a layer is half as wide as the one above,
the two rows come in the other order, upside down. `test/sem/test_sem_doubling3d.py` repeats
the 2-D checks: the patch test on curved layers (residuals 5e-16 to 9e-16 of the boundary's),
the elements filling the box and each of its sides once, and one node per position. In a
reflecting box of one medium the records match the uniform mesh's to 3.4e-5 (acoustic),
5.5e-4 (velocity-stress) and 2.8e-4 (displacement) at 6 Hz; the difference grows with the
frequency (6.0e-4 and 1.2e-2 at 12 Hz). With absorbing layers the band in a wide layer has one
wide element for two narrow ones and absorbs differently: 1.9e-3 at 8 Hz with `abcn=8`
against 1.0e-4 with `abcn=16` (acoustic). The gradient matches central differences to
1.3e-12 (Richardson), and boundary saving and checkpointing give the full-storage gradient to
1e-15. In notebook 63 (49 x 65 x 65 nodes of 10 m, sediments over rock at 3600 and
4800 m/s, the velocity-stress class) the doubled mesh has 11988 elements instead of 28512
and runs a shot in 1.1 s instead of 2.6 s on an RTX 6000 Ada (`impl='c'`), with records
3.7e-4 from the uniform mesh's.

Every 2-D class that takes a curved mesh runs on a doubled one with `impl='eager'`: with
topography, the C-PML, boundary saving and checkpointing, shot batches and per-shot models,
illumination, strain and rotation receivers, moment-tensor sources, float32 and
`torch.compile`. On `AcousticElasticSEM2D` and the Biot classes, a fluid-solid face may meet a
brick's slanted side; the faces are found through each element's neighbours. The CUDA
kernels (`impl='c'`) take the bricks as any other elements: on a doubled mesh their records
and gradient are eager's to 1e-5 in float32, with boundary saving and checkpointing,
illumination, strain and rotation receivers, stress sources and shot batches. The 2-D Biot
classes are the exception: their kernels keep four copies of a node, and a brick's corners
are in six elements, so `impl=None` runs them on eager and `impl='c'` refuses.

In 3-D every class that takes a curved mesh runs on a doubled one with `impl='eager'`, and on
any Hex27 mesh with explicit connectivity (`ConformingHex27Mesh`; shuffling a structured
mesh's elements gives its records and gradient to 1e-15). On `impl='c'` the velocity-stress
classes (isotropic, VTI, TTI and viscoelastic) and the displacement class give eager's
float64 records to 5e-7 to 2e-6 and its gradients to float32 round-off, as eager in float32
does; so does the acoustic class without absorbing layers (`abcn=0`). Two classes run on
eager with `impl=None` and refuse `impl='c'`: the acoustic class with a C-PML, whose CUDA
route is the multi-GPU decomposition's strip driver even on one GPU, and the Biot class,
whose kernels take a node's flux copies in four groups by their count (1, 2, 4 or 8 on a
structured mesh) where a doubled mesh has seven.

Not yet: plane-wave incidence (2-D), `return_wavefield` and the multi-GPU decomposition
(`sweep.sem.dd` cuts the mesh into strips of element columns, which a doubled mesh does not
have). They refuse a doubled mesh by name.

## SPECFEM2D input

`sweep.sem.io.read_specfem2d` reads a SPECFEM2D case as it is: `DATA/Par_file`, `DATA/SOURCE`,
`DATA/STATIONS` and the files they name. `to_sweep()` sets it up on `PropSEM.from_mesh`, a
solver on a given mesh rather than one built from a model grid:

```python
from sweep.sem.io import read_specfem2d

case = read_specfem2d("path/to/case")        # the directory that holds DATA/
run = case.to_sweep()                        # mesh, models, sources, stations

prop = run.propagator(impl="c", device="cuda")             # a PropSEM.from_mesh
d = prop(run.wavelet, run.sources, run.receivers, models=run.models)   # (1, NSTEP, nrec, nfield)
t, rec = run.seismograms(impl="c", device="cuda")   # as SPECFEM2D's: rec["BXZ_d"], rec["PRE"], ...
t_s, theirs = run.specfem_seismograms()      # SPECFEM2D's own, read from OUTPUT_FILES/

models = [m.clone().requires_grad_() for m in run.models]   # at the GLL nodes, (E, ngll, ngll)
loss = 0.5 * ((prop(run.wavelet, run.sources, run.receivers, models=models) - obs) ** 2).sum()
loss.backward()                              # models[k].grad
```

SPECFEM2D runs all its sources in one simulation, and the case is one sweep call too, with a
[`source_type` per source](#a-source-type-per-source). A SPECFEM2D source is one sweep source
per field it loads, at its point (a force at an angle two, `u_x` and `u_z`; a moment tensor
one per stress component; a fluid source one, `chi`): `run.source_type` lists them,
`run.wavelet` is `(nsrc, NSTEP)`, a row each, `run.sources` `(1, nsrc, 2)` in metres of the
mesh and `run.source_index` the SPECFEM2D source each comes from. The call returns what any
sweep propagator returns: `run.receiver_type`'s fields (`u_x` and `u_z` with `z` down, `chi`)
at the stations (`run.receivers`, `(1, nrec, 2)`) or at any receivers, on sweep's steps. That
is the form for a misfit or an inversion. `seismograms` runs the same call and reads
SPECFEM2D's records instead, to lay over SPECFEM2D's output: the times as a NumPy array
(SPECFEM2D's step `n + 1` is sweep's `n`) and the records, by SPECFEM2D's names, as float64
tensors on the CPU, interpolated at the stations as SPECFEM2D does. It keeps the graph to the
models when one requires grad.

`specfem_seismograms` computes nothing: it reads the records SPECFEM2D wrote when it ran the
case (`OUTPUT_FILES/*.sem?`, the text files), under the same names and on the same samples, so
`rec["BXZ_d"][:len(t_s)] - theirs["BXZ_d"]` is the difference between the two codes. sweep's
records have one sample more, at the end. With `NTSTEP_BETWEEN_OUTPUT_SAMPLE` above 1 only the
steps written are there, at `rec["BXZ_d"][np.searchsorted(t, t_s)]`. It raises when SPECFEM2D
has not run, or when the files are of another `DT` or start time.

What is read:

- **The mesh.** SPECFEM2D's mesher (`interfaces.dat`, rebuilt by meshfem2D's rules) or an
  external mesh (`read_external_mesh`, e.g. written from Gmsh), with 4 or 9 control nodes.
  The elements and their control nodes are kept; 4-node elements get straight sides. Elements
  may be turned any way: a corner list may start at any corner.
- **The model**, at every GLL node: the materials of type 1 (`vs = 0` is a fluid), a
  tomographic material (a type -1 line with `MODEL = default`, as SPECFEM2D takes it: the
  file's values bilinearly interpolated, held at its edge), or `MODEL = gll` / `binary`
  (the `proc000000_{rho,vp,vs}.bin` files). The equation follows the materials: solids only
  `ElasticSEM2DDeformed`, fluids only `AcousticPotentialSEM2D`, both `AcousticElasticSEM2D`.
- **SH waves and attenuation**, in models without fluid elements. `P_SV = .false.` runs
  `ElasticSHSEM2DDeformed` (models `vs`, `rho`); a force loads `u_y` whatever its angle, as
  SPECFEM2D's does, and the records are `BXY_d` and `BXY`. `ATTENUATION_VISCOELASTIC` runs
  `ViscoElasticSEM2DDeformed` (models `vp`, `vs`, `rho`, `Qkappa`, `Qmu`, a Q of 9999 on
  both read as none) with `N_SLS` mechanisms at SPECFEM2D's reference frequency: the first
  source's `f0`, or `ATTENUATION_f0_REFERENCE` for time functions 4 and 5. The velocities are
  unrelaxed, or the ones at that frequency with `READ_VELOCITIES_AT_f0`; `USE_SOLVOPT` is the
  nonlinear fit. `run.equation_options` holds what the solver gets. SH runs on both impls
  (`impl=None` takes `"c"` on CUDA; loss and gradient eager's to 1e-5 in float32, with or
  without the C-PML); attenuation on `impl="eager"` only: `impl="c"` has no kernel for it
  and says so.
- **The boundaries.** The free surface, and the C-PML from the elements' flags (the mesher's
  `NELEM_PML_THICKNESS`, or an external mesh's `absorbing_cpml_file`), with SPECFEM2D's
  damping profile and the rigid outer wall of its layer.
- **Sources and records.** Forces at an angle and moment tensors in a solid, pressure sources
  in a fluid, with `time_function_type` 1 (Ricker), 2 (first derivative of a Gaussian), 3 and
  4 (a Gaussian, which is also SPECFEM2D's Dirac), 5 (Heaviside) or 8 (a file); displacement,
  velocity and
  pressure (`seismotype` 1, 2, 4), read at the stations as SPECFEM2D reads them. The velocity
  and a fluid's pressure are central differences in time; sweep's last sample, one step past
  SPECFEM2D's last, has no step after it and takes a second-order backward difference (about
  1e-2 of the trace's peak off what a run one step longer gives).

The conventions (see `sweep.sem.io.specfem_sweep`):

| | SPECFEM2D | sweep |
|---|---|---|
| coordinates | `z` up | `x - xmin`, `zmax - z`: `z` down from the highest node (`run.to_mesh_frame`) |
| force at angle `a` | `(sin a, -cos a) stf` | `u_x`, `u_z` sources `(sin a, cos a) stf` |
| moment tensor `M` | `+M : grad phi` | stress sources `-M`, `M_xz` with its sign changed; wavelet `diff(stf) / dt` |
| source in a fluid | `stf / kappa` into the potential's load | a `chi` source, `pressure_wavelet=False` |
| time | step `n + 1` | step `n`; `case.times()` gives SPECFEM2D's axis |

Against the double-precision SPECFEM2D 8.1.0 (eager, float64; maximum over each trace,
relative to that trace's peak; "before the first echo" ends 1.5 dominant periods before an
echo from the absorbing layer can arrive):

| Case | Difference |
|---|---|
| The mesher, topography, a fluid layer between solids (no absorbing layer, the edge echoes included) | 4e-14 (displacement), 2e-13 (pressure) |
| The same with its lowest layer from a tomography file | 2e-13; the models at the GLL nodes against SPECFEM2D's `.bin` files 4e-8 (single precision) |
| An external mesh, inner nodes moved by up to 20 %, corners from a random corner, a moment tensor | 5e-6 (see below) |
| The same with C-PML flags on three sides | 5e-5 inside, 3e-4 in the layer after the first echo (the layer's form, below) |
| The mesher, topography, a fluid layer, C-PML on three sides; a force at 0 and 30 degrees, a source in the fluid, or all solid (stations off element sides and off the layer's outer wall) | 8e-13 before the first echo |
| SPECFEM2D's Gmsh example (2942 elements turned every way), a fluid, no absorbing layer | 8e-12 |
| The same, fluid disks in a solid, C-PML on three sides | 6e-12 before the first echo, 2e-5 after (6e-5 at a station in the layer) |
| The same, a solid, C-PML on three sides, a moment tensor | 1e-6 before the first echo (the source's inverse Jacobian, below; 5e-11 with SPECFEM2D's), 3e-5 after |
| The distorted external mesh, two solids, SH waves, a force at 30 degrees, no absorbing layer | 3e-14 |
| The same, attenuation (`N_SLS = 3`, Qkappa / Qmu 40 / 25, and 9999 / 15 in a disk), velocities at the reference frequency | 6e-14 |
| The same with C-PML flags on three sides (unrelaxed velocities) | 3e-5 inside, 3e-4 in the layer, as without attenuation |
| SH with C-PML flags on three sides | 1.2e-3 inside, 1.3e-2 in the layer (SH's layer, below) |
| SPECFEM2D's attenuation examples (C-PML, `N_SLS = 3`) | 3e-14 before the first echo, 2.3e-6 after |
| SPECFEM2D's SH examples, Tape (2007) and Tromp (2005), the `Par_file` edited to the C-PML | 6e-14 before the first echo (3e-8 on one whose source SPECFEM2D places 0.25 % outside its element), 2e-5 to 2.3e-4 after |

The 5e-6 and 1e-6 are a difference of convention, not of error: sweep stamps a source with the
exact inverse Jacobian of the element's map at the source point, SPECFEM2D with the
interpolation of its values at the GLL nodes (`compute_arrays_source.f90`). On distorted
elements the two differ by a few parts in 1e7, and SPECFEM2D's interpolation in sweep gives
1e-13. A station within about 1 % of an element's side can be read in either element;
SPECFEM2D's locator picks one by a distance difference of 1e-13 m. sweep reads it in the
element it lies in, and one on the side itself in the first of the two. In a solid the
displacement and velocity are continuous and agree either way, except the tangential component
on a fluid-solid interface, which slips (1e-2 of the trace's peak). In a fluid they are the
potential's gradient, whose component across the side jumps (7e-2 on SPECFEM2D's flat
ocean-bottom example, whose stations are all on sides). The pressure in a solid comes from the
element's stress, which jumps across the side, and differs by that jump (8 % of the trace's
peak at an element corner on a curved free surface). Taken from the element SPECFEM2D picked,
these records agree to 1e-11. On the rigid outer wall of the absorbing layer SPECFEM2D's
displacement is zero but its velocity is not (up to 2e-2 of the largest velocity in the
experiment): in a one-process run it zeroes the wall nodes before the elements' forces are
added, so the step's update leaves them a velocity of dt/2 times that acceleration; sweep's is
zero. Place stations inside elements, and off the wall, when comparing.

After the first echo the cases with a C-PML differ by 1e-5 to 5e-4, on a box with flat
interfaces as much as on the distorted meshes. Two choices of form cause it, and neither is
an error. First, SPECFEM2D's Newmark step gives the layer's memory variables, as the strain
of the previous step, the strain of `(u_now + 2 u_prev + u_prev2) / 4` (its
`displ_elastic_old = displ + dt²/4 accel`); sweep gives them the strain of `u_prev`. Both
are second order, and they differ by `dt²/4` times the strain's second time derivative. On
the box (a 3-element layer; a box three times as wide and twice as deep as the reference
without echoes) the two echoes carry the same energy (0.91 to 1.03 of SPECFEM2D's over the
stations) and differ by 3 % of the echo (median). Second, where a corner node's `alpha_x` and
`alpha_z` are equal to rounding, the corner separation raises one of the two by comparing
them, so the last bit decides which. sweep computes the profile in its mesh frame and raises
the other one at 11 of the box's corner nodes, which gives up to 5e-5 after the echo. Taking
both as SPECFEM2D takes them, as a diagnostic, gives agreement to 7e-12 over the whole trace
on the box, the topography case, the distorted external mesh and the Gmsh example. sweep keeps
its form: SPECFEM2D's would add a stored displacement to the layer, in eager and on the CUDA
path, and absorbs no better.

SH's layer is the potential form's C-PML, SPECFEM2D's the SH branch of its elastic one; both
keep their inner memory variables per element (sweep's default `cpml_form="element"`, see
[SH waves](sem-physics.md#sh-waves)), damp for the largest `vp` over the layer and hold its
outer wall at `u_y = 0`. They part where the waves reach the layer. On the notebook's `stacey`
case made all solid, with the C-PML grown by three elements, the records lie within 3.3e-4 of
the case grown by 12 elements with no absorbing edges over 2 s (the largest difference over
the peak), SPECFEM2D's C-PML on the same elements within 3.2e-4 and its Stacey run within
2.4e-3; the two C-PMLs lie within 1.9e-5 of each other. On SPECFEM2D's Tape (2007) example (the
C-PML in the case's outer three elements on all four sides, 12 km elements, a 12 s period,
250 s of record) sweep's layer reflects 1.8e-3 against an echo-free box 28 elements larger,
SPECFEM2D's 1.9e-3 and its Stacey run 2.0e-2, and the records lie within 8.9e-5 of
SPECFEM2D's. On the test suite's SH case with C-PML flags the interior stations come within
1.2e-3 of SPECFEM2D's; the rest is the outer memories and their time sampling. The nodal form
(`equation_options={"cpml_form": "nodal"}`, the memories at the global nodes) gives 1.9e-4,
1.5e-4, 5.5e-3, 3.6e-3 and 2.3e-3 there.

Where a fluid-solid interface crosses the layer, the two codes load it differently
([A sea floor through the absorbing layer](#a-sea-floor-through-the-absorbing-layer)) and the
records part more: on the notebook's `stacey` case with its `Par_file` set to the C-PML (its
fluid layer crosses the side layers), by up to 2e-2 of the peak in displacement and 3e-2 in
pressure over the case's 2.0 s. Against the case grown by 12 elements on the three absorbing
sides with no absorbing edges (3000 m at the sides), where no echo comes back within the record
(the two codes agree on it to 1e-13), sweep's C-PML is the closer (median relative L2 over the
stations 6.0e-3 against 1.1e-2 in vertical displacement, 1.5e-2 against 1.7e-2 in pressure).

On `impl='c'` (float32) the records differ from SPECFEM2D's by 1e-5 to 5e-5 (median over the
stations) and from eager's by 3e-5 at most, the gradient from eager's by 2.5e-5. The gradient matches central differences to 1e-8, and
checkpointing gives the full-storage gradient to 2e-15. A misfit on `seismograms`' records,
whose pressure and fluid displacement also read the models at the station, matches central
differences to 4e-9 (eager, float64), and its gradient on `impl='c'` eager float64's to 1e-5.
In float32, scale the sources as
SPECFEM2D does (its `factor`): at unit amplitude on a model in metres the gradient falls
below the smallest float32 normal number and is flushed to zero on the CUDA path.

`read_specfem2d(path, stacey="cpml")` reads a case with Stacey edges
(`STACEY_ABSORBING_CONDITIONS`) and runs a C-PML `NELEM_PML_THICKNESS` elements thick on the
same sides instead. On the internal mesher the layer is grown outside the case, as `PropSEM`
adds its layer outside the model: columns as wide as the case's with every element row
carried on flat beyond the sides, rows below (above) as tall as its lowest (highest) on
average down (up) to a level line, each new element taking the model at the nearest edge,
constant across it (a `MODEL = gll` or tomographic model too). The case's elements are
SPECFEM2D's, node for node; `case.mesh.pad_dir` marks the added ones, which are elements of
`run.mesh` with models of their own. An external mesh cannot be grown: its C-PML is the
elements its `absorbing_cpml_file` flags, inside the model as SPECFEM2D's own C-PML is, and
one without that file is refused.

On the notebook's `stacey` case (three elements on the left, right and bottom, a 3 Hz source),
against the case grown by 12 elements with no absorbing edges (SPECFEM2D's records of it are
the test's `bigbox_ref.npz`), the records lie within 1.3e-5 over the case's 2.0 s (median
relative L2 over the stations, vertical displacement; 5.3e-5 in pressure), and within 2.1e-2
over 4.0 s against the case padded by 24 elements. SPECFEM2D's Stacey run lies within 4.3e-3
and 1.2e-1; the same C-PML in the case's own three outer elements (the `Par_file` edited to
the C-PML) within 6.0e-3 and 6.6e-2, its echoes coming back sooner.

On SPECFEM2D's own Stacey examples, all on its mesher, the case's elements are SPECFEM2D's
node for node, and the records (eager, float64) against SPECFEM2D's runs with the `Par_file`
edited to the C-PML, its layer in the case's outer elements, differ by (over the largest
peak) 3e-13 on Claerbout's acoustic benchmark, whose record ends before any echo; 9e-4 on the
elastic one, from its moment tensor on an element corner, as with the layer inside; 9e-4 and
5e-3 on the tomographic ocean and Tromp (2005) kernel cases, where the two layers' echoes
differ. Tromp (2005)'s `s100` records are zero in both codes: its source starts after them.

**SPECFEM2D's own examples** are cases to try the reader on. They are in SPECFEM2D's
repository, not in sweep's: [`EXAMPLES`, version 8.1.0](https://github.com/SPECFEM/specfem2d/tree/v8.1.0/EXAMPLES)
(its development version has them in other folders).

```bash
git clone --depth 1 --branch v8.1.0 https://github.com/SPECFEM/specfem2d.git
```

```python
run = read_specfem2d("specfem2d/EXAMPLES/thermocline").to_sweep()
```

These 24 cases are read; the others ask for something the reader refuses, and it says what.

| Read | Examples |
|---|---|
| as downloaded | `thermocline`, `simple_topography_and_also_a_simple_fluid_layer`, `semi_infinite_homogeneous`, `infinite_homogeneous_moment_tensor_vertical_dip_slip`, `BENCHIE_water_PVC`, `fluid_solid/` (all three), `salt_dome_CUBIT_mesh_from_Ronan_Madec/CPML_*` (all three) |
| with `stacey="cpml"` | `BENCHMARK_CLAERBOUT_ADJOINT/ACOUSTIC` and `/ELASTIC`, `Tape2007_kernel`, `Tromp2005`, `Tromp2005_kernel` |
| once `Par_file` and `SOURCE` are in `DATA/`, copied from the variant's files as `run_this_example.sh` does | `attenuation/viscoelastic` (two variants), `check_absolute_amplitude_of_force_source_seismograms_elastic` (two), `check_absolute_amplitude_of_force_source_seismograms_viscoelastic` |
| the same, with `stacey="cpml"` | `Tape2007` (`onerec`, with `SOURCE_001`), `Tromp2005` (`s100`), `tomographic_ocean_model` (its script writes the tomography file) |

`specfem_seismograms` has records to read once SPECFEM2D has run the example.

What is refused, by name: Stacey edges (unless `stacey="cpml"`), anisotropic and poroelastic
materials, axisymmetric runs, attenuation in a fluid (`ATTENUATION_VISCOACOUSTIC`) or with SH
waves, SH waves or attenuation in a model with fluid elements, a C-PML element with one of
its two quality factors at 9999 (SPECFEM2D's layer has no attenuation there), the pressure
record with SH waves or attenuation, a moment tensor with SH waves or in a fluid-solid model, a source in an
element whose fluid modulus varies, `NPROC > 1` with `MODEL = gll`, and any `Par_file` or
`SOURCE` parameter the reader does not know or that is set away from its default. A
`from_mesh` solver has no model grid, so what reads one (grid models, per-shot models,
snapshots on the grid, plane waves, illumination, `check_discretization`, the multi-GPU
decomposition) refuses it;
boundary saving runs, except on `AcousticElasticSEM2D` with C-PML elements on the fluid-solid
interface. [SPECFEM2D input](../notebooks/sem/64_sem_specfem2d_input.ipynb) reads a case, lays
its records over SPECFEM2D's and takes a gradient, and runs SH waves and attenuation.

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

### A source type per source

`source_type` also takes a list per source, for sources of different types fired in one
run (mode B, `sources` of shape `(1, nsrc, nd)`), each with its own row of an
`(nsrc, nt)` wavelet:

```python
solver = PropSEM(ElasticSEM2DDeformed, ..., source_type=[["vx"], ["sxx", "szz"], ["sxz"]])
d = solver(wavelet, sources, receivers, models=models)   # wavelet (3, nt), sources (1, 3, 2)
```

Each entry means what it means alone (a stress entry still takes its row's running
integral), and the run is the sum of a run per source. A force at an angle is two sources
at one point, `["vx"]` and `["vz"]` with the sine and the cosine in their rows; a moment
tensor is a stress source per component, its entries in their rows. On the acoustic
equations the entries are their own fields, e.g. `[["chi"], ["chi"]]`. A per-call
`source_vector` does not apply. `impl="c"` takes it on the 2-D displacement kernels
(`AcousticPotentialSEM2D`, `ElasticSEM2DDeformed`, `ElasticSHSEM2DDeformed`,
`AcousticElasticSEM2D`, bare or with the C-PML, any `memory`) and on the 3-D ones
(`AcousticSEM3D` bare or with the C-PML, `ElasticSEM3D`, the `ElasticVSSEM3D` family,
and their topography forms): every step it rebuilds the source pattern as the sum over
sources of each one's pattern times its wavelet sample, then reads it as it reads a shared
wavelet. The C backend does not give the wavelet's gradient there (it refuses a wavelet
that requires grad); its backward reads your `float32` CUDA wavelet again rather than a
copy, so changing it in place before the backward raises. It does not run it on the 2-D velocity-stress kernels, the Biot
kernels or the domain-decomposed driver; `impl="eager"` does all of these but the last.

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
