# SEM: domain decomposition

Multi-GPU runs of one model on `impl='c'`. The solver is in the
[SEM propagator](sem.md) guide.

## Domain decomposition (multi-GPU, phase 1)

`sweep.sem.dd` splits the model domain into **x strips** across ranks on
the **impl='c' backend** — the SEM mirror of the FD `sweep.parallel` stack,
sharing its API shape (`SEMModelParallel(prop, StripTopology(px))` with the
propagator as config carrier, global coordinates in, `gather_record` out):

```python
import torch.distributed as dist
from sweep.sem.dd import SEMModelParallel, StripTopology

dist.init_process_group("nccl")          # torchrun --nproc_per_node=P
ddp = SEMModelParallel(prop, StripTopology(px=world, rank=rank))
rec = ddp(wavelet, src_node, rec_nodes, [vp])   # this rank's columns
full = ddp.gather_record(rec)                   # assembled on rank 0
```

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

### Topography (`AcousticSEM3DDeformed`)

Covered, on the same strips and the same stepped kernels. Only the geometry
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

Modes and bars: without `dist` one process steps every strip (the
correctness harness, one GPU); under `torchrun` each rank owns one strip
via batched `isend/irecv` (NCCL needs one GPU per rank). Unlike FD's
copy-semantics halos, SEM assembles by **summing**, so the cross-device bar
is tolerance-based (fp32 atomics floor), never bitwise.

**Boundary saving composes with DD** — the strips take the propagator's
`memory`:

```python
prop = PropSEM(..., memory=BoundarySaving())
rec = SEMModelParallel(prop, StripTopology(px))(wavelet, src_node, rec_nodes, [vp])
```

Each strip stores only its OWN C-PML band ring, so the two memory levers
multiply: per rank O(nt · |local band|) instead of O(nt · n_global). The
composition needs **no extra interface exchange**, but not for the reason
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
[Reverse-march stability](sem-validation.md#reverse-march-stability). Its reverse march has to
recompute the solid acceleration, and that is an **assembly** — so boundary
saving adds one 4-field exchange per reverse step there, the same set the
forward exchanges after `dd_mid`. Measured on a 24×12-element grid at px=2
(bands 57% fluid / 46% solid nodes / 44% solid elements, so the march
genuinely runs): every material gradient and the wavelet come out at
cos 1.000000 and L2 3–12e-06 against the save-all tape, matching the fused
single-domain driver's own 3–11e-06, and peak memory drops 109 MB → 60 MB.

**Ring precision** works on the strips as on the single domain
(`BoundarySaving(storage_dtype=...)`, `bs_store_dtype_elem`): DD's error matches
the fused driver's to three digits. Which store to pick is in
[Ring precision](sem-memory.md#ring-precision).

Forward and gradients match the fused single-domain driver at its own run-to-run
floor, with and without boundary saving; the measurements and the multi-GPU
checks are in [Validation](sem-validation.md#domain-decomposition).

Coverage (all C-PML, single shot):

| path | forward exchange | backward exchange | boundary saving |
|---|---|---|---|
| `AcousticPotentialSEM2D` | 6 fields | 6 + 3 | yes |
| `ElasticSEM2DDeformed` | 2 | 4 (+2 for the BS march) | yes (fp32/bf16/int8) |
| fluid-solid (`AcousticElasticSEM2D`) | 7 + 4 (two assemblies) | 2 + 6 + 3 + 4 (+4 under BS) | yes (fp32/bf16/int8) |
| `AcousticSEM3D` | 9 | 9 + 4 | yes |

Every ring takes `storage_dtype` (fp32/bf16/int8); what it costs differs
sharply by path. See [Ring precision](sem-memory.md#ring-precision).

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

Comm/compute overlap was measured and rejected; see
[Validation](sem-validation.md#domain-decomposition).
