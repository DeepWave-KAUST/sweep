# SEM: domain decomposition

`sweep.sem.dd` runs one model over several GPUs on `impl='c'`. The solver is in the
[SEM propagator](sem.md) guide; how the decomposition reproduces the single-domain
adjoint is in [SEM internals](../dev/sem_internals.md#domain-decomposition).

## Running on several GPUs

The model is split into **x strips**, one per rank — the SEM mirror of the FD
`sweep.parallel` stack, with the same API shape: `SEMModelParallel(prop,
StripTopology(px))` takes the propagator as its configuration, global coordinates
go in, and `gather_record` assembles the record:

```python
import torch.distributed as dist
from sweep.sem.dd import SEMModelParallel, StripTopology

dist.init_process_group("nccl")          # torchrun --nproc_per_node=P
ddp = SEMModelParallel(prop, StripTopology(px=world, rank=rank))
rec = ddp(wavelet, src_node, rec_nodes, [vp])   # this rank's columns
full = ddp.gather_record(rec)                   # assembled on rank 0
```

Without `dist` one process steps every strip (the
correctness harness, one GPU); under `torchrun` each rank owns one strip
via batched `isend/irecv` (NCCL needs one GPU per rank). Unlike FD's
copy-semantics halos, SEM assembles by **summing**, so the cross-device bar
is tolerance-based (fp32 atomics floor), never bitwise.

Forward and gradients match the single-domain driver at its own run-to-run floor,
with and without boundary saving; the measurements and the multi-GPU check scripts
are in [Validation](sem-validation.md#domain-decomposition).

## Coverage

All C-PML, single shot:

| path | forward exchange | backward exchange | boundary saving |
|---|---|---|---|
| `AcousticPotentialSEM2D` | 6 fields | 6 + 3 | yes |
| `ElasticSEM2DDeformed` | 2 | 4 (+2 for the BS march) | yes (fp32/bf16/int8) |
| fluid-solid (`AcousticElasticSEM2D`) | 7 + 4 (two assemblies) | 2 + 6 + 3 + 4 (+4 under BS) | yes (fp32/bf16/int8) |
| `AcousticSEM3D` | 9 | 9 + 4 | yes |

In 3-D the cut is a whole YZ plane. `AcousticSEM3DDeformed` (topography) runs on
the same strips and kernels as `AcousticSEM3D`.

## Boundary saving on the strips

The strips take the propagator's `memory`:

```python
prop = PropSEM(..., memory=BoundarySaving())
rec = SEMModelParallel(prop, StripTopology(px))(wavelet, src_node, rec_nodes, [vp])
```

Each strip stores only its own C-PML band ring, so the two memory levers multiply:
per rank O(nt · |local band|) instead of O(nt · n_global). The fluid-solid path
adds one 4-field exchange per reverse step and re-anchors on full-state
checkpoints every `bs_frame_checkpoint_every` steps. `storage_dtype` and
`bs_store_dtype_elem` work as on one GPU, with the same error; which store to pick
is in [Ring precision](sem-memory.md#ring-precision).

## Model size per rank

For flat 3-D acoustic (`AcousticSEM3D`, one shared model) a rank builds neither
the global equation nor the global mesh, so its memory falls with the number of
ranks: about 4.5 + 267/px bytes per global node, forward only, measured at
px = 1, 4, 8 and 9. In practice (nt=40) eight 32 GB V100s take a 897³ model,
eight 80 GB A100s a 1217³ one (1025³ at 42 GB per rank), and nine A100s 1225³.
