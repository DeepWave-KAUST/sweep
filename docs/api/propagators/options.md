# Propagator options

Dataclass-based option blocks that configure the `PropTorch` execution paths.
Pass them through `backend_options=`, `eager_options=`, `cuda_options=` on the
`PropTorch` constructor, or use the top-level kwargs that mirror the dataclass
fields; `PropJax` accepts none of these blocks (it takes `memory=` and
`scan_unroll=`).  The gradient-memory mode (`full` / `boundary` / `ckpt`) is
picked once via `memory=Full()` / `memory=BoundarySaving(...)` /
`memory=Ckpt(...)`, on `PropTorch` and `PropJax` alike, and resolved
identically for every backend by `resolve_memory_strategy`.  The older
`MemoryOptions(strategy=...)`, `use_ckpt=` and `boundary_saving_config={...}`
spellings still work and emit a `DeprecationWarning` (see
[Deprecated](#deprecated)).

## Memory strategies (every impl)

`memory=` takes exactly one of these; `BoundarySaving` and `Ckpt` carry the
fields of `BoundaryOptions` and `CkptOptions` below.  Not every backend
implements every field, and an unsupported one raises at construction:
eager boundary saving stores to `'gpu'`, `'cpu'` or `'disk'` and has no `tail_steps`;
`PropJax` boundary saving keeps the ring on the device (`storage='gpu'`) and
has no `tail_steps`; eager and `PropJax` checkpointing are `mode='chunk'` only,
and `Ckpt(storage='cpu')` is for `PropTorch`: `PropJax` and the domain-decomposed
eager driver refuse it.

::: sweep.propagator.options.Full

::: sweep.propagator.options.BoundarySaving

::: sweep.propagator.options.Ckpt

::: sweep.propagator.options.resolve_memory_strategy

## Eager (`impl='eager'`)

::: sweep.propagator.options.EagerOptions

## CUDA core (`impl='c'`)

Pass the memory strategy as `memory=` on `PropTorch`; `CUDAOptions(memory=...)`
is equivalent on `impl='c'`.

::: sweep.propagator.options.CUDAOptions

## Boundary saving

::: sweep.propagator.options.BoundaryOptions

## Checkpointing

::: sweep.propagator.options.CkptOptions

## Deprecated

The spellings below still work and are read exactly as before. Each emits a
`DeprecationWarning` (once per process per spelling) that names the current
one.

| Deprecated | Use instead |
|---|---|
| `memory=MemoryOptions(strategy=..., boundary=..., ckpt=...)` | `memory=Full()` / `BoundarySaving(...)` / `Ckpt(...)` |
| `memory={'strategy': 'boundary', 'boundary': {...}}` (nested dict) | `memory={'kind': 'boundary', ...}` (flat dict) |
| `use_ckpt=True` | `memory=Ckpt(...)` |
| `use_ckpt=False` | `memory=Full()`, or `memory=BoundarySaving(...)` where it was paired with `boundary_saving_config` |
| `boundary_saving_config={...}` on the constructor | `memory=BoundarySaving(...)` (`{'enabled': False}`: `memory=Full()`) |
| constructor keywords `transfer_interval=`, `boundary_on_cpu=`, `use_pinned_memory=`, `boundary_disk_async_read=` | `memory=BoundarySaving(transfer_interval=..., storage='cpu', pinned_memory=..., disk_async_read=...)` |
| `forward()` keywords `transfer_interval=`, `boundary_on_cpu=`, `use_pinned_memory=`, `boundary_ring_buffers=`, `boundary_disk_async_read=` | the same `BoundarySaving` fields on the propagator (`ring_buffers=` for `boundary_ring_buffers=`) |
| `import geophyai` | `import sweep` |

::: sweep.propagator.options.MemoryOptions

## Defaults

::: sweep.propagator.options.PropagatorDefaults

::: sweep.propagator.options.EagerDefaults

::: sweep.propagator.options.CkptDefaults

::: sweep.propagator.options.BoundaryDefaults
