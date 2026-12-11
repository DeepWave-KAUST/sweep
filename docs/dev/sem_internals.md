# SEM internals

How the SEM `impl='c'` paths store what boundary saving needs, where their CUDA
drivers live, why the domain decomposition reproduces the single-domain
adjoint, and how the sea floor in the C-PML, the plane-wave loads, the
attenuation schemes and the Biot classes are discretised. The user-facing pages
are [Speed and memory](../user-guide/sem-memory.md),
[Domain decomposition](../user-guide/sem-parallel.md) and
[Physics](../user-guide/sem-physics.md); the measurements are in
[Validation](../user-guide/sem-validation.md).

## Boundary-saving storage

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

### Which elements form the rim

An element belongs to the band when `b_x`, `b_y`, `b_z` (or the elastic
`node_in_pml`) is non-zero at one of its *interior* GLL nodes. Interior nodes
only, because on the band's inner face the profile is zero only up to the
coordinate round-off (measured `b_z = -3.8e-16` on a top edge line). The
derivative profiles `dbx_dx` … come from `np.gradient` and are non-zero on
the model's edge line outright. The first rim used them: it counted the edge
line as band, zeroed it in the reverse march and stored the model's outermost
element instead of the band's first. That element's gradient was wrong (2-D acoustic
`1 - cos` 0.35 uncropped, exact two elements in), and the fluid-solid "2e-5
plateau" the user guide used to report was the same error.

## CUDA drivers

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

## Domain decomposition

### Split-phase stepping and the four dedup rules

A cut needs an interface-column **sum** after each step's assembly, so DD
runs the time loop in Python over split-phase C entry points (the FD
stepped pattern): forward = `dd_grads` → exchange six fields → `dd_step`;
backward = `dd_bwd_pre` → exchange 6 → `dd_bwd_mid` → exchange 3 →
`dd_bwd_end`. The exchange is self-adjoint, and **four** DD-specific dedup
rules make the gradients match the fused single-domain adjoint:

1. per-node material gradients are ownership-masked on cut columns — the
   adjoint exchange leaves them COMPLETE on both sides, so summing along
   the strip chain would double them;
2. the wavelet gradient (a global scalar reduction) reads an
   ownership-masked source pattern;
3. a receiver sitting exactly ON a cut is **registered** on both strips —
   otherwise the non-owning side never gets its adjoint injection — but
   **owned** by one, and the duplicate row's `grad_syn` is taken from the
   owner;
4. the source pattern is **not** exchanged at setup: it is a slice of a
   global field and is already complete on both sides, so summing it
   doubles a source that lands on a cut.

Rules 3 and 4 are not hypothetical: skipping them cost 94% on the vp
gradient and 100% on the forward respectively. All four are pinned by
tests against the fused driver, including geometries that deliberately put
the source and receivers on the cut (the px=1 case isolates the stepped
split itself).

Setup follows a strict *slice, don't rebuild* rule: masses, `kappa_node`
and the C-PML profile come from ONE global build, column-sliced per rank —
a per-strip profile rebuild would grow absorbing bands at every internal
cut (the mirror of FD's "PML hole"), and the forward asserts the cut
columns are PML-free (against the GLOBAL profile's peak, since a strip
lying wholly outside the band has no scale of its own).

### Flat 3-D acoustic: nothing global on a rank

For `AcousticSEM3D` with one shared model the rule above is kept in
*value* but not in *construction*: a rank builds neither the global
equation nor the global mesh. It reads the propagator's `Hex8Layout` — the
reference element, the element size and the three 1-D node-coordinate axes,
O(nx+ny+nz) — and produces its own strip's material, mass, geometry
factors, free-surface pins, C-PML block and source pattern from that. Every
entry is bit-identical to slicing a global build (`test_sem_dd_consts_contract.py`
holds the comparison at `== 0.0`), because the same floats are computed by
the same operations: the axes ARE the mesh's coordinate lines
(`x_global` is a meshgrid of `x_axis`), the strip's connectivity composed
with its column map IS the global row-major numbering (checked, with a
negative control, in `test_sem_hex8_layout.py`), and the mass is the same
repeated float32 addition the global `index_add_` performs.

`PropSEM.mesh` is therefore built on first access rather than in the
constructor (same object, same numbers, later — topography meshes stay
eager so an inverted element is still refused at construction). A rank that
only runs DD never triggers it; the fused path does, on its first forward.
Assigning `prop.mesh = other` is honoured by both paths: a mesh built by
`build_hex8_mesh` carries the layout it was tiled from, and the DD strips
describe that one.

What that buys is the size ceiling. Per rank, the global mesh was
50.7 B per *global* node (`ibool` 15.1, `x_e/y_e/z_e` 22.8,
`x/y/z_global` 12) and did not shrink with the number of GPUs; with the
compact source it was the last such term. Measured forward-only on one
GPU: 349 B/node with the mesh forced into existence, 298 without — the
same 51 B/node. The px-invariant residue is now the caller's model tensor
(4 B/node): per rank the account is about 4.5 + 267/px bytes per global
node, measured at px = 1, 4, 8 and 9 (the strip term was 298 before the
flat geometry weights stopped being tiled per element — the 3-D kernels
read those per thread, so `m` floats replace `E·m`). In practice
(forward only, nt=40)
eight 32 GB V100s take a 897³ model, eight 80 GB A100s a 1217³ one
(1025³ at 42 GB per rank), and nine A100s 1225³.

### Topography strips

`AcousticSEM3DDeformed` runs on the same strips and the same stepped kernels. Only the geometry
the strip consts carry changes: the flat kernels read `w_jac` per THREAD —
valid because every element's slice is identical on a flat mesh, which is
what makes an element subset legal there — while the deformed ones read
`w_J` and the nine inverse-Jacobian metrics per ELEMENT-NODE. So a strip
slices all ten from the global build by element id and rebuilds the strip
mesh for its **ibool numbering only**.

That rebuild-vs-slice split is the load-bearing part, so it is asserted
rather than documented: `_assert_strip_ibool` checks that the rebuilt
connectivity reproduces the global one restricted to the strip, i.e. that
global node `gidx[j]` really is the strip's node `j`. A different element
family, or a mesh whose numbering depended on its coordinates, would
misalign every sliced field at once and otherwise do it silently.

### Boundary saving on the strips

Each strip stores only its own C-PML band ring. The
composition with DD needs **no extra interface exchange**, but not for the reason
that first suggests itself. A cut is *not* generally outside the ring — the
rim reaches it through the other axes (the bottom band in 2-D, the y and
bottom bands in 3-D), and on small grids the band covers nearly everything.
What makes it sound is that the profile is sliced from ONE global build, so
the two strips sharing a cut compute **identical band membership** for it:
every shared node is either restored on both sides from rings holding the
same (exchanged) forward values, or recomputed on both sides by the same
pointwise march fed by the already-exchanged assembly — never one of each.
A per-strip profile rebuild is what would break this, which is the same
defect the sliced-profile assertion catches.

The **fluid-solid** path is the one exception to "no extra exchange". Each
strip rings both domains (the fluid band on nodes, the solid band on nodes
*and* elements, since its history buffers are element-local) and re-anchors
on full-state checkpoints every `bs_frame_checkpoint_every` steps, because
the coupled reverse march accumulates error the other paths do not — see
[Reverse-march stability](../user-guide/sem-validation.md#reverse-march-stability). Its reverse march has to
recompute the solid acceleration, and that is an **assembly** — so boundary
saving adds one 4-field exchange per reverse step there, the same set the
forward exchanges after `dd_mid`. Measured on a 24×12-element grid at px=2
(bands 57% fluid / 46% solid nodes / 44% solid elements, so the march
genuinely runs): every material gradient and the wavelet come out at
cos 1.000000 and L2 3–12e-06 against the save-all tape, matching the fused
single-domain driver's own 3–11e-06, and peak memory drops 109 MB → 60 MB.

### What crosses a cut

The field count per exchange is just the number of assembled quantities in
that step, so it tracks the equation, not the mesh: the elastic step has
only ONE assembly per time step, and its C-PML coefficients are
element-local, so internal cut elements carry no PML by construction — the
pure-elastic path is the only one exempt from the sliced-profile assertion,
which every path carrying a node-level `b_x` (including the fluid half of
fluid-solid, and 3-D) still runs. The fluid-solid
path needs no special machinery where the seabed meets a vertical cut — the
exchange moves the whole cut column and the interface node is simply one of
its entries — but interface facets must be assigned by their **element's**
column, since assigning by the node's own column double-counts the shared
one.

**3-D** decomposes the same way with the cut being a whole **YZ plane**:
the global numbering `((iz*ny_g + iy)*nx_g + ix)` puts x fastest, so a cut
plane is still a strided index set and the 2-D geometry generalises by
widening the row axis to `nz_g * ny_g`. Same four dedup rules, same
sliced-profile assertion, same bars (measured: forward and both gradients
5–6e-7 against a fused floor of 2.5e-7–1.1e-6 at px=1/2/3).

## A sea floor in the C-PML

On `AcousticElasticSEM2D`
([SEM propagator](../user-guide/sem.md#a-sea-floor-through-the-absorbing-layer)) each
domain's absorbing form carries its stretching into the interface terms. The solid's
form (SPECFEM2D's) is scaled by `s_x s_z`, so its load from the water is
`(s_z*p n_x, s_x*p n_z)`. The fluid's double-convolution form is not scaled, and its load
from the rock is `(1/s_x)*u_x n_x + (1/s_z)*u_z n_z`. On a horizontal floor through a side
band that is `s_x*p` on the solid and the plain term on the fluid. The interface points
inside a band carry the four convolution memories (`sweep.sem.coupling.InterfaceCPML`); a
sloped floor, through the low-level `AcousticElasticSEM2D.build`, takes all four terms.

SPECFEM2D stretches both loads by `s_x` (`compute_coupling_viscoelastic_ac`,
`compute_coupling_acoustic_el`). That is right for its fluid, whose form it scales too, but
not for ours (see
[Validation](../user-guide/sem-validation.md#a-sea-floor-through-the-absorbing-layer)).

## Plane-wave loads

A `PlaneWave` source
([Physics](../user-guide/sem-physics.md#plane-wave-incidence)) enters through the band of
elements around the box. With `u0` the plane wave, `b` the box's boundary nodes and `e` the
band's other nodes, the band's elements are loaded with `P_b = -K_be u0_e` and
`P_e = K_eb u0_b`, `K` their stiffness; the mass is diagonal, so no mass term enters.
SPECFEM2D starts its run with the plane wave in the mesh and feeds it through its Stacey
edges instead (Bielak's conditions, which its code ties to Stacey).

## Attenuation schemes

### SPECFEM2D's displacement scheme

How `ViscoElasticSEM2DDeformed`
([Physics](../user-guide/sem-physics.md#specfem2ds-displacement-scheme)) runs SPECFEM2D's
memory update. Each mechanism keeps three memories at every element GLL node. At every step each one takes
`e = A^2 e + B (s + A s_old)`, with `A = exp(-dt / (2 tau_sigma))`, from a strain `s` and its
value at the last step: the dilatation `theta` for `e1`, `dux/dx - theta / 2` for `e11` and
the shear strain for `e13`. The stress gains `(lambda + mu)_U sum(e1) + 2 mu_U sum(e11)` (xx),
`(lambda + mu)_U sum(e1) - 2 mu_U sum(e11)` (zz) and `mu_U sum(e13)` (xz).

In the absorbing layer the
stress is the C-PML's non-symmetric stress with the complex moduli,
`sigma_xx = (kappa + mu)(w) (s_z / s_x) dux/dx + (kappa - mu)(w) duz/dz` and so on, and the
memories take the stretched strains: those of `sigma_xx` the strains with `dux/dx` stretched,
those of `sigma_zz` with `duz/dz` stretched, and the two shear stresses one set each. Each
memory therefore has a second copy on the band elements. SPECFEM2D expands the product of the
stretching and the relaxation in partial fractions, one recursion per pole; here the
relaxation runs on the stretched strain. That is the same operator to second order in `dt`,
and it has no two poles to meet: SPECFEM2D's coefficients grow without bound where a
relaxation frequency equals a C-PML `alpha` or `beta`, and both vary across the layer. The
memories load the layer's outer edge as well, so the step pins that edge again after adding
them; unpinned, the outer-edge recursion integrates without damping and the run grows from
round-off after a second or two.

### The nonlinear fit

`fit="nonlinear"`
([Physics](../user-guide/sem-physics.md#the-nonlinear-fit)). Both fits minimise the residual
`Q Im M(w) - Re M(w)` at frequencies log-spaced over the band; the linear one keeps the
relaxation times log-spaced over the band and solves for the strengths, the nonlinear one
moves the relaxation times too and keeps both positive
(`sweep.equations.gsls_nonlinear.GSLSNonlinearFit`). With the nonlinear fit each node has
its own relaxation times, the bulk ones from `Qkappa` and the shear ones from `Qmu`. SPECFEM2D runs
SolvOpt from the linear fit at every GLL point and stops at about four significant digits;
here Levenberg-Marquardt runs to full precision at the Chebyshev nodes of `1 / Q` in
`[0, 1]`, once per number of mechanisms, band ratio and number of frequencies (a fraction of a
second), and a model's Q maps to its mechanisms through the Chebyshev series.

### The visco-acoustic memories

`ViscoAcousticPotentialSEM2D`
([Physics](../user-guide/sem-physics.md#visco-acoustic-attenuation)) keeps its memories as
node fields, as SPECFEM2D does. At every step, with `d = M_geo^-1 (-K chi)` (the stiffness
over the geometric mass), each memory takes `e = A^2 e + B (d + A d_prev)`, with
`A = exp(-dt / (2 tau_sigma))`, and the potential's load gains `M_geo sum(e)`.

## Biot poroelastic

### Where the fields live

The solid of `BiotVSSEM2DDeformed`
([Physics](../user-guide/sem-physics.md#poroelastic-waves-biot)) is discretised as the
velocity-stress elastic equation is: velocity on the continuous nodes, total stress in the
elements, momentum in weak form with a lumped mass. The pore fluid is the pressure form of
the acoustic SEM: `p` lives on the continuous nodes with its equation in weak form, and the
Darcy flux in the elements, driven by the gradient of `p`. The other placement -- the flux
continuous and `p` in the elements, as in SPECFEM2D's poroelastic solver -- leaves the
relative flow, which has no shear stiffness, on a continuous field. A point source then
excites grid-scale modes along the grid lines through it. On those lines the pore pressure
came out 4 to 14 times the analytic one and grew like `1 / dh` under refinement, while the
solid velocity was off by a few percent.

In the undrained limit (`b` → ∞) the volumetric `alpha^2 M` part of the modulus passes
through the continuous `p`, which is why that limit agrees with `ElasticVSSEM2DDeformed`
only to the discretisation.

### The exact drag step

Where an element node is shared, the solid momentum (one value) and the flux copies of the
elements there are coupled through the fluid's inertia. Per node they leave
`A dq/dt + W_b q = r` over the copies. This is integrated exactly over the step (one small
matrix exponential per node, computed once per run), so any permeability is stable. In 3-D
the flux copies at a node, one per element that shares it (1, 2, 4 or 8), are grouped by
their number, and the drag's exponentials are stored per group.

### Biot on CUDA

The 2-D classes run on two core entries, `sem2d_biot_forward` / `_backward`, with the GSLS
frame memories of `ViscoBiotVSSEM2DDeformed` in the stress kernel, as for the visco-elastic
classes. They take the same step as eager in one kernel per sub-step -- the injected
pressure and its pin, the strong pressure gradient, the stress divergence, the flux copies
of every node advanced together with the drag's exact step (the eager class's
`drag_operators`, whose matrix exponentials autograd differentiates), the frame stress and
the weak flux divergence, the fluid-solid interface, the viscous memory and the C-PML on
every derivative -- and the transposes of each. `BiotVSSEM3DDeformed` runs the same step
with y (`sem3d_biot_forward` / `_backward`); its flux copies go in groups of their number
(1 inside an element, 2 on a face, 4 on an edge, 8 at a corner), one launch per group, with
the eager class's blocks of the drag step. Its comparison with eager includes the
fluid-solid faces.
