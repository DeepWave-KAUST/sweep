import os
import warnings
import shutil
import tempfile
import weakref
from dataclasses import dataclass, replace

import torch

import numpy as np

try:
    from torch._dynamo import disable as _dynamo_disable
except ImportError:      # torch < 2.0: no Dynamo, nothing to keep out of a trace
    def _dynamo_disable(fn):
        return fn
from sweep.memory.torch import Allocator
from sweep.memory.shape import Layout
from sweep.core.arguments import validate_memory_strategy, warn_deprecated_spelling
from sweep.propagator._call_params import CompiledCallParams
from sweep.propagator._second_order import (HESSIAN_ALTERNATIVES, refuse_create_graph,
                                            refuse_forward_ad, substitute_for)
from sweep.propagator.options import BOUNDARY_DEFAULTS
from sweep.propagator.base import PropBase
from sweep.propagator.options import refuse_retired_boundary_dtype_env
from sweep.equations._edges import is_top_only_or_none
from sweep.utils.torch import EdgePadding
from sweep.scalars import fd_coefficients, second_derivative_coefficients_fp32, staggered_grid_coes
from sweep.equations.base import FirstOrderEquation


def _resolve_boundary_dtype(boundary_dtype=None):
    """The boundary storage dtype a run allocates: the explicit Python kwarg
    (``BoundaryOptions.storage_dtype`` / ``boundary_saving_config
    ['storage_dtype']``), else ``fp32``.

    This only decides what dtype to ALLOCATE the boundary buffers in.  The
    C++ saver derives the storage dtype from the buffer tensors it is handed
    (see csrc/.../boundary/saver.cuh), so a per-instance storage_dtype
    cannot leak into later default-config propagators in the same process.
    The environment no longer takes part: the retired SWEEP_BOUNDARY_DTYPE /
    SWEEP_FP16_BOUNDARY are refused, not read
    (options.refuse_retired_boundary_dtype_env).
    """
    refuse_retired_boundary_dtype_env()
    if boundary_dtype is None:
        boundary_dtype = 'fp32'
    if boundary_dtype not in ('fp32', 'fp16', 'bf16', 'int8'):
        raise ValueError(f"boundary_dtype must be 'fp32'/'fp16'/'bf16'/'int8', got {boundary_dtype!r}")
    return boundary_dtype


def _get_C():
    import torch  # Ensure PyTorch is loaded before importing the compiled extension.
    import sweep._C as _C

    return _C


# ---------------------------------------------------------------------------
# RWI: term III of the AcousticBorn tomographic vp gradient, split out
# ---------------------------------------------------------------------------
# Wu & Alkhalifah (2015) weight the singular image-point term III of the
# reflection vp gradient on its own: grad_v = (II + IV) + beta * III.  With
# SWEEP_LSRTM_SPLIT_III=1 the full / boundary-saving backward of an equation
# whose cuda_layout declares rwi_split_iii writes III to a separate buffer, so
# ``vp.grad`` holds II+IV and ``last_grad_split_iii()`` returns III on the same
# grid (cropped exactly as EdgePadding.backward crops ``vp.grad``).
SPLIT_III_ENV = "SWEEP_LSRTM_SPLIT_III"
_LAST_GRAD_SPLIT_III = None


def last_grad_split_iii():
    """Term III of the last split LSRTM backward, on the model grid, or None.

    Only populated with ``SWEEP_LSRTM_SPLIT_III=1`` on AcousticBorn /
    AcousticBorn3D in the full or boundary-saving mode; ``vp.grad`` then holds
    II+IV, so the paper's weighted gradient is ``vp.grad + beta * III``.
    """
    return _LAST_GRAD_SPLIT_III


def _crop_like_edge_padding(t, pad):
    """The padding adjoint EdgePadding.backward applies to ``vp.grad``: a crop."""
    slices = [slice(None)] * t.dim()
    for i in range(len(pad) // 2):
        left, right = pad[2 * i], pad[2 * i + 1]
        slices[-(i + 1)] = slice(left, -right if right > 0 else None)
    return t[tuple(slices)]


# ---------------------------------------------------------------------------
# Record layout helpers
# ---------------------------------------------------------------------------
# The CUDA kernels write the receiver record with time innermost so each
# timestep writes contiguous receiver values. This gives two raw layouts:
#
#   * single-channel solvers : ``syn.shape == (B, nrec, nt)``
#   * multi-channel solvers  : ``syn.shape == (nfield, B, nrec, nt)``
#
# Both differ from the canonical layout shared with the eager backend and
# with ``sweep_loss``:
#
#   * canonical             : ``(B, nt, nrec, nfield)``
#
# To keep the user-facing API consistent across backends we permute the
# CUDA output to canonical inside the Wrapper / RTM wrappers, and permute
# the canonical-shaped autograd / RTM gradient back to the raw CUDA layout
# before handing it to the C++ adjoint-source kernels.

def _cuda_record_to_canonical(syn: torch.Tensor) -> torch.Tensor:
    """Permute a CUDA record tensor to ``(B, nt, nrec, nfield)``.

    Accepts ``(B, nrec, nt)`` (single-channel) or
    ``(nfield, B, nrec, nt)`` (multi-channel).
    """
    if syn.ndim == 3:
        return syn.permute(0, 2, 1).unsqueeze(-1).contiguous()
    if syn.ndim == 4:
        return syn.permute(1, 3, 2, 0).contiguous()
    raise ValueError(
        f"Unexpected CUDA record ndim={syn.ndim}, shape={tuple(syn.shape)}; "
        "expected (B, nrec, nt) or (nfield, B, nrec, nt)."
    )


def _drop_air_receivers(adjoint_source: torch.Tensor, receivers_loc: torch.Tensor,
                        topo_rows: torch.Tensor) -> torch.Tensor:
    """``adjoint_source`` (canonical ``(B, nt, nrec, nfield)``) with the traces
    of the receivers above the surface zeroed.

    Under image topography the acoustic forward clears the vacuum above the
    surface every step, before the record is taken, so a receiver there records
    an identically-zero trace whatever the model: its cotangent reaches no
    parameter.  Injected anyway, the adjoint kernels -- which neither update nor
    clear air cells -- left it in the vacuum and the solid cells next to it read
    it back, moving the gradient by 5-40% where eager moves it by nothing.
    Zeroing it is the transpose of the forward's air clear.  ``receivers_loc``
    is ``(B, nrec, ndim)`` in padded ``(x[, y], z)``; ``topo_rows`` the runtime
    surface rows, ``(nx,)`` or ``(ny, nx)``.
    """
    loc = receivers_loc.to(device=topo_rows.device, dtype=torch.long)
    x, z = loc[..., 0], loc[..., -1]
    if topo_rows.ndim == 1:
        surface = topo_rows[x.clamp(0, topo_rows.shape[0] - 1)]
    else:
        y = loc[..., 1]
        surface = topo_rows[y.clamp(0, topo_rows.shape[0] - 1), x.clamp(0, topo_rows.shape[1] - 1)]
    air = z < surface                                   # (B or 1, nrec)
    if not bool(air.any()):
        return adjoint_source
    keep = (~air).to(device=adjoint_source.device, dtype=adjoint_source.dtype)
    return adjoint_source * keep[:, None, :, None]


def _canonical_to_cuda_record(grad: torch.Tensor, cuda_ndim: int) -> torch.Tensor:
    """Inverse of :func:`_cuda_record_to_canonical`.

    Given canonical ``(B, nt, nrec, nfield)`` (or a 3-D fallback variant),
    return the raw CUDA layout. ``cuda_ndim`` is the ndim of the original
    CUDA output (3 = single-channel, 4 = multi-channel).
    """
    if cuda_ndim == 3:
        if grad.ndim == 4:
            if grad.shape[-1] != 1:
                raise ValueError(
                    "Single-channel CUDA backward expects canonical "
                    f"grad with last dim = 1, got shape {tuple(grad.shape)}."
                )
            grad = grad.squeeze(-1)
        if grad.ndim != 3:
            raise ValueError(
                f"Single-channel CUDA backward needs 3-D grad, got {tuple(grad.shape)}."
            )
        # (B, nt, nrec) -> (B, nrec, nt)
        return grad.permute(0, 2, 1).contiguous()
    if cuda_ndim == 4:
        if grad.ndim != 4:
            raise ValueError(
                f"Multi-channel CUDA backward needs 4-D grad, got {tuple(grad.shape)}."
            )
        # (B, nt, nrec, nfield) -> (nfield, B, nrec, nt)
        return grad.permute(3, 0, 2, 1).contiguous()
    raise ValueError(f"Unexpected cuda_ndim={cuda_ndim}; expected 3 or 4.")


def _record_buffer(shape, device):
    """The compiled forward's record, allocated here and bound as
    ``ForwardInput.record_out`` (the stepped/DD path has always bound it); the
    forward returns this very tensor, so its lifetime is the one the
    driver-allocated record had."""
    return torch.zeros(shape, device=device)


def _forward_state_buffers(shapes, device):
    """The forward state a backward rebuilds, handed over as
    ``forward_wavefields``: the boundary-saving reconstruction (the physical
    fields stepped backwards from ``u_last_two``, plus the carriers the imaging
    reads) or the checkpoint replay state sets. Zeroed: the reverse and replay
    stencils never write the absorbing rim, so its cells must read as zero
    exactly as the driver's own zeros_like did. One backward call's lifetime --
    the same as the allocation it replaces."""
    return [torch.zeros(shape, device=device) for shape in shapes]


def _recursive_scratch_depth(segment):
    """Scratch state sets the bisecting recursive-checkpoint backward keeps,
    mirroring eq_driver.cuh recursive_checkpoint_scratch_depth."""
    depth = 0
    while segment > 1:
        segment = (segment + 1) // 2
        depth += 1
    return depth


def _derived_model_buffers(n, like):
    """The ``cuda_layout.derived_model_nvar`` model-shaped slots a compiled call
    fills with its derived coefficients (Lame parameters, VTI stiffness, 1/z),
    bound as ``derived_models``. ``torch.empty``: the driver's kernel writes
    every cell before anything reads it, so nobody pays a memset. One call's
    lifetime -- allocated here for the forward and again for the backward,
    never kept on ``ctx`` (the models they derive from are what autograd
    saves)."""
    return [torch.empty_like(like) for _ in range(n)]


def _history_buffer(shape, device):
    """The full-mode forward history (``u_allt``), allocated here and bound as
    ``ForwardInput.u_allt_out`` so the compiled forward writes into it instead
    of allocating its own. One call's lifetime either way: the forward returns
    this very tensor and autograd keeps it until the backward, exactly as it
    kept the driver-allocated one."""
    return torch.zeros(shape, device=device)


def _gradient_buffers(has_wavelet, forward_source, models):
    """One zero tensor per gradient the compiled backward accumulates into, in
    ``BackwardInput.grads_out`` order: ``grad_wavelet`` first when the equation
    declares it (``cuda_layout.grads_out_has_wavelet``), then one per model.

    The stepped/DD path has always bound these; the monolithic path let every
    driver allocate its own. Allocating them here costs the same bytes and the
    same zero-fill per backward as the ``zeros_like`` they replace -- what moves
    is only who allocates, so the C++ side stops owning tensors.
    """
    grads = [torch.zeros_like(forward_source)] if has_wavelet else []
    grads += [torch.zeros_like(m) for m in models]
    return grads


class _BufferLease:
    """A pending backward's claim on the propagator's persistent boundary-saving
    and checkpoint storage.

    The compiled forward writes the boundary strips, ``last_two`` and the
    checkpoint snapshots into storage that lives on the propagator, and the
    backward reads them back through the views ``ctx.cp`` holds. A second
    gradient forward that reused that storage before the first one's backward
    ran rewrote what that backward reads -- through raw pointers, so autograd's
    version counter never saw it: ``u0 = s(...); u1 = s(...);
    (L0 + L1).backward()`` reconstructed shot 0 from shot 1's boundary and gave
    a wrong gradient with no error.

    The lease rides on ``ctx.cp``; the propagator keeps only a weak reference.
    The claim therefore ends exactly when ``Wrapper.backward`` drops ``ctx.cp``
    or the graph is freed without a backward, and a forward that finds it still
    held gets storage of its own for that call (see
    ``_CompiledPropagator.forward``).
    """
    __slots__ = ("__weakref__",)


_COMPRESS_CFG_HEADER = 64   # bytes: 8 int64 words before the per-chunk live flags (runtime.cuh kCfgHeader)


def compress_report(boundary_compress, boundary_gpu, ndim, dev):
    """What ``BoundarySaving(compress='bitcomp')`` packed, read from the store
    alone (so :class:`~sweep.parallel.ModelParallel`, which keeps the store on
    its captured tile params, can report too).

    Returns a dict:

    - ``faces``: ``{name: (raw, packed)}`` bytes of the chunks NOW in the
      arena (the live set: the whole last forward for a ring as long as the
      record; for a ring refilled per segment the segment last refilled, which
      at the end of a call is the first one), ``raw``, ``packed``, ``ratio``
      (raw / packed, scales excluded) summed over them;
    - ``peak_raw``, ``peak_packed``, ``peak_ratio``, ``peak_bytes``: the
      FULLEST live set the last call held at any time (the forward's last
      segment, or whichever refill packed worst); ``peak_bytes`` is what it
      occupied in the arena, scales and alignment included;
    - ``budget_needed``: the ``compress_budget`` that live set needed (no
      margin; set ~10 % more), None for ``storage='disk'``; ``arena_bytes``
      the arena / file allocated.

    cfg word 7 holds flags: 1 = the ring is refilled (one chunk of slack at
    the arena's wrap), 2 = ``storage='disk'``.

    The forward writes one index row per chunk (offset, total, steps, piece
    sizes); the face split follows the piece counts of each face's region in
    the compressor's own order.
    """
    from sweep.backend.c import nvcomp as _nvcomp
    cfg = boundary_compress[10]
    words = cfg[:_COMPRESS_CFG_HEADER].view(torch.int64)
    nt_saved, arena_bytes, TI, R, nt, basis, extra, flags = (int(x) for x in words[:8].tolist())
    ring = boundary_gpu[:6 if ndim == 3 else 4]
    piece = _nvcomp.piece_bytes(dev)
    es = ring[0].element_size()
    names = ("top", "bottom", "front", "back", "left", "right") if ndim == 3 else ("top", "bottom", "left", "right")

    # one region per face (per field in 2-D), in order; its piece count at len steps
    def regions(length):
        out = []
        for name, t in zip(names, ring):
            if t.numel() == 0:
                continue
            if ndim == 3:
                nv = t.shape[0] // (TI * R)
                out.append((name, length * nv * t.stride(0) * es))
            else:
                for v in range(t.shape[0]):
                    out.append((name, length * t.stride(1) * es))
        return out
    idx = boundary_compress[4].view(torch.int64)
    nrows = max(-(-nt_saved // TI), -(-nt // TI))
    max_pieces = idx.numel() // nrows - 3
    idx = idx.view(nrows, 3 + max_pieces)
    live = cfg[_COMPRESS_CFG_HEADER:_COMPRESS_CFG_HEADER + nrows]   # the chunks now in the arena
    faces = {n: [0, 0] for n in names}
    for k in range(nrows):
        length = int(idx[k, 2])          # steps the chunk was compressed with (0: never)
        if length == 0 or int(live[k]) == 0:
            continue
        sizes = idx[k, 3:]
        i = 0
        for name, nbytes in regions(length):
            n = -(-nbytes // piece)
            faces[name][0] += nbytes
            faces[name][1] += int(sum(-(-int(x) // 8) * 8 for x in sizes[i:i + n].tolist()))
            i += n
    raw = sum(v[0] for v in faces.values()); packed = sum(v[1] for v in faces.values())
    stats = boundary_compress[5].view(torch.int64)
    peak_packed, peak_raw, peak_bytes, max_chunk = (int(x) for x in stats[4:8].tolist())
    budget = None
    if basis > 0 and peak_bytes > 0 and not (flags & 2):     # not the sparse disk file
        budget = max(peak_bytes + (max_chunk if flags & 1 else 0) - extra, 0) / basis
    return dict(faces={n: tuple(v) for n, v in faces.items()}, raw=raw, packed=packed,
                ratio=(raw / packed) if packed else None,
                peak_raw=peak_raw, peak_packed=peak_packed,
                peak_ratio=(peak_raw / peak_packed) if peak_packed else None,
                peak_bytes=peak_bytes, budget_needed=budget, arena_bytes=arena_bytes)


@dataclass
class _BoundaryStore:
    """One allocation of boundary-saving storage: everything a boundary-saving
    backward reads back, plus the allocators that own it (the disk path zeroes
    through them per call)."""
    cpu_allocator: Allocator
    gpu_allocator: Allocator
    boundary_cpu: tuple = ()
    boundary_gpu: tuple = ()
    boundary_gpu_full: tuple = ()
    boundary_staging: tuple = ()
    # The nvCOMP workspace of BoundarySaving(compress=...), in the order
    # saver.cuh bind_compress reads it; () when not compressing.
    boundary_compress: tuple = ()
    last_two: torch.Tensor = None
    disk_root: str = None
    disk_files: tuple = ()


@dataclass
class _BoundaryCall:
    """The boundary-saving configuration one ``forward()`` call resolved
    (``_CompiledPropagator._resolve_boundary_call``): the propagator's
    ``boundary_saving_config`` with the call's overrides applied."""
    # What was asked for; a call without a backward still saves nothing
    # (``_CallPlan.use_boundary_saving``).
    enabled: bool
    storage: str                # 'gpu' / 'cpu' / 'disk'
    transfer_interval: int
    ring_buffers: int
    pinned_memory: bool
    disk_dir: object
    disk_async_read: bool
    compress: object            # None when not compressing
    compress_budget: float
    # As given (None = fp32); resolved and validated where the buffers are
    # allocated (_resolve_boundary_dtype).
    storage_dtype: object
    tail_steps: int             # 0 = the whole record
    # Boundary steps the store holds: nt, or the tail when truncating.
    nt_saved: int

    @property
    def on_cpu(self):
        return self.storage in {"cpu", "disk"}

    @property
    def on_disk(self):
        return self.storage == "disk"

    @property
    def staged(self):
        # Every storage saves through the GPU ring when compressing.
        return self.on_cpu or self.compress is not None


@dataclass
class _CallPlan:
    """What one ``forward()`` call decided before it sized any buffer
    (``_CompiledPropagator._resolve_call_plan``)."""
    batch_size: int
    boundary: _BoundaryCall
    requires_backward: bool
    # The gradient-memory mode, each flag already off when no backward runs
    # (``boundary.enabled`` still says what was asked for).
    use_boundary_saving: bool
    use_checkpoint: bool
    use_recursive_checkpoint: bool
    checkpoint_on_cpu: bool
    save_all_wavefields: bool
    # 'recursive' / 'ckpt' / 'bs' / 'full': the mode the backward runs in;
    # None without a backward.
    workspace_mode: object
    # Whether the call saves boundary or checkpoint storage for a backward.
    needs_store: bool
    checkpoint_steps: torch.Tensor
    # Longest replay segment of a checkpointed backward; None otherwise.
    max_segment: object


@dataclass
class _CallBuffers:
    """The buffers one ``forward()`` call binds, narrowed to its batch
    (``_CompiledPropagator._allocate_call_buffers``)."""
    forward_wavefields: tuple
    adjoint_wavefields: tuple
    forward_workspace: tuple
    adjoint_workspace: tuple
    derived_model_nvar_backward: int
    forward_state_shapes: tuple
    bs_replay_shapes: tuple
    checkpoint_buffers: tuple
    checkpoint_replay: tuple
    last_two: torch.Tensor
    boundary_cpu: tuple
    boundary_gpu: tuple
    boundary_staging: tuple
    boundary_compress: tuple
    boundary_disk_files: tuple
    # The _BufferLease of a call that saves for a backward (else None), and
    # whether it saved into storage of its own instead of the propagator's.
    lease: object
    private_store: bool


def _create_disk_files(disk_dir, specs):
    """Sparse files ``(name, nbytes)`` under a fresh temp dir; returns (root, paths)."""
    root = tempfile.mkdtemp(prefix="sweep_boundary_", dir=disk_dir)
    files = []
    for name, nbytes in specs:
        path = os.path.join(root, name)
        with open(path, "wb") as handle:
            handle.truncate(nbytes)
        files.append(path)
    return root, tuple(files)
def _require_float32_models(models, names):
    """Refuse a model that is not float32, by index and name, before anything
    is built from it. The compiled kernels read every model as float32 and
    nothing past this point asks: the core's buffer check spoke only of a
    "boundary storage tag" (float64, int64), a float16 or bfloat16 model tripped
    an assertion that aborted the process, and an int32 one -- as wide as
    float32 -- was read as float bits without a word. Refused rather than cast
    like the wavelet: a float64 model asks for a precision this path does not
    have, and a cast would hide that."""
    for i, m in enumerate(models):
        if torch.is_tensor(m) and m.dtype != torch.float32:
            name = f" ({names[i]!r})" if i < len(names) else ""
            raise TypeError(
                f"impl='c' computes in float32 and takes float32 models; models[{i}]{name} "
                f"is {m.dtype}. Cast it before the call with .float(). (A NumPy array is "
                "float64 unless made float32, and np.linspace(a, b, n, np.float32) is "
                "float64 too: its fourth positional argument is endpoint.)")


def _bind_backward_accumulators(params, ctx, cp):
    """Bind what the compiled backward accumulates into besides the gradients
    -- illumination, the ADCIG cube, RWI term III -- zeroed per call. Returns
    whether term III was asked for."""
    # Compute source/receiver illumination only if the caller requested it
    # (solver.compute_illumination=True allocates a real, non-empty buffer in
    # forward).  It is a ~1/3-of-backward extra grid pass; vp grad unaffected.
    def _wants_illum(b):
        return isinstance(b, torch.Tensor) and b.numel() > 0
    params.compute_illumination = (
        _wants_illum(cp.source_illumination_buffer)
        or _wants_illum(cp.receiver_illumination_buffer)
    )
    # The illumination accumulators the driver adds into (source, receiver),
    # zeroed per backward call, handed over as illum_out for the drivers that
    # declare cuda_layout.illum_nvar; a driver that binds nothing allocates
    # its own only when illumination was asked for.
    if params.compute_illumination and cp.illum_nvar > 0:
        like = ctx.models[0]
        params.illum_out = [torch.zeros(like.shape, device=like.device) for _ in range(cp.illum_nvar)]
    # Space-lag ADCIG: a real, non-empty buffer allocated in forward is the
    # ON signal (mirrors illumination).  ``adcig_max_lag`` sizes the lag axis.
    params.compute_adcig = _wants_illum(cp.adcig_buffer)
    params.adcig_max_lag = int(cp.adcig_max_lag)
    if params.compute_adcig and not ctx.use_boundary_saving:
        raise RuntimeError(
            "compute_adcig=True currently requires boundary-saving mode. The "
            "full/checkpoint forward stores vp^2*Lap(u) for the vp gradient, "
            "not the raw pressure the space-lag ADCIG imaging condition needs. "
            "Enable boundary saving with memory=BoundarySaving()."
        )
    # The cube the driver accumulates into, Python-owned like the
    # illumination pair: (nlag, N, C, nz, nx[, ny]) over the padded model,
    # zeroed per backward call, handed over as adcig_out and read back
    # from there for the model-shaped fit below.
    if params.compute_adcig:
        like = ctx.models[0]
        params.adcig_out = torch.zeros((2 * params.adcig_max_lag + 1, *like.shape),
                                       dtype=like.dtype, device=like.device)
    # RWI term III, split out of grad_vp (full / bs only: the checkpoint modes
    # carry no vp gradient for LSRTM).  Unbound unless asked for.
    split_iii = (cp.rwi_split_iii and not ctx.use_checkpoint
                 and os.environ.get(SPLIT_III_ENV, "") == "1")
    if split_iii:
        like = ctx.models[0]
        params.grad_split_iii_out = torch.zeros(like.shape, dtype=like.dtype, device=like.device)
    return split_iii


def _bind_backward_inputs(params, ctx, cp, adjoint_source, adjoint_sources_loc,
                          source_field_indices, receiver_field_indices, lap_coes, grad_coes):
    """Bind what every memory mode's backward reads: the adjoint source, the
    models, the adjoint state and the call's constants."""
    abcn = cp.abcn
    M  = cp.M
    nt = ctx.nt
    dt = ctx.dt
    fs_faces = cp.fs_faces
    cut_face_mask = cp.cut_face_mask
    params.transfer_interval = cp.transfer_interval
    params.boundary_ring_buffers = cp.boundary_ring_buffers
    params.boundary_tail_steps = cp.boundary_tail_steps
    params.checkpoint_interval = cp.checkpoint_interval
    params.checkpoint_count = cp.checkpoint_count
    params.adjoint_wavefields = [a.zero_() for a in cp.adjoint_wavefields]
    params.adjoint_workspace = list(cp.adjoint_workspace)
    params.models = [m.contiguous() for m in ctx.models]
    params.derived_models = _derived_model_buffers(cp.derived_model_nvar_backward, params.models[0])
    params.grads_out = _gradient_buffers(cp.grads_out_has_wavelet, ctx.forward_source,
                                         params.models)
    params.eq_aux = [t.contiguous() for t in cp.eq_aux]
    # ``adjoint_source`` arrives in the canonical (B, nt, nrec, nfield)
    # layout that ``forward`` returned; permute it back to the raw CUDA
    # layout the C++ adjoint-source kernels expect.
    cuda_record_ndim = getattr(ctx, "cuda_record_ndim", None)
    if cp.drop_air_receivers and cp.has_topo_param:
        adjoint_source = _drop_air_receivers(adjoint_source, adjoint_sources_loc,
                                             cp.topo_rows_param)
    if cuda_record_ndim is None:
        params.adjoint_source = adjoint_source.contiguous()
    else:
        params.adjoint_source = _canonical_to_cuda_record(
            adjoint_source, cuda_record_ndim
        )
    params.lap_coes = lap_coes.contiguous()
    params.grad_coes = grad_coes.contiguous()
    params.M = M
    params.abcn = abcn
    params.adjoint_sources_loc = adjoint_sources_loc.contiguous()
    params.source_field_indices = source_field_indices.contiguous()
    params.receiver_field_indices = receiver_field_indices.contiguous()
    params.pml_vals = [p.contiguous() for p in cp.pml_vals]
    params.nt = nt
    params.dt = dt
    params.spacing = ctx.spacing
    params.free_surface = cp.free_surface
    params.fs_faces = fs_faces
    params.cut_face_mask = cut_face_mask   # see the forward path
    params.single_step_launch = cp.single_step_launch
    # Topography plumbing (image method) — mirrors forward path.
    # ``ctx`` carries the runtime row tensor saved at forward time;
    # ``self`` doesn't exist here (Wrapper.backward is a staticmethod).
    topo_rows_rt = cp.topo_rows_param
    has_topo     = bool(cp.has_topo_param)
    if has_topo and topo_rows_rt is not None:
        params.topo_rows = topo_rows_rt.to(torch.int32).contiguous()
        params.has_topo = True
    else:
        params.topo_rows = torch.empty(
            0, dtype=torch.int32, device=adjoint_source.device,
        )
        params.has_topo = False
    params.boundary_on_cpu = cp.boundary_on_cpu
    params.boundary_on_disk = cp.boundary_on_disk
    params.boundary_disk_async_read = cp.boundary_disk_async_read
    params.use_pinned_memory = cp.use_pinned_memory
    params.checkpoint_on_cpu = cp.checkpoint_on_cpu


def _run_compiled_backward(params, ctx, cp, u_allt, last, forward_sources_loc,
                           checkpoint_steps, checkpoint_tensors):
    """Bind the forward state of this call's memory mode and run its backward
    entry (checkpointing beats boundary saving beats the full history)."""
    if ctx.use_checkpoint:
        params.checkpoints = list(checkpoint_tensors)
        params.checkpoint_replay = list(cp.checkpoint_replay)
        params.checkpoint_steps = checkpoint_steps.contiguous()
        params.forward_source = ctx.forward_source.contiguous()
        params.forward_sources_loc = forward_sources_loc.contiguous()
        # the replay state sets (set 0 = replay / segment start state, the
        # rest = the bisection's scratch states), one backward call's lifetime
        params.forward_wavefields = _forward_state_buffers(cp.forward_state_shapes,
                                                           params.models[0].device)
        if ctx.use_recursive_checkpoint:
            cp.backward_recursive_ckpt_func(params)
        else:
            cp.backward_ckpt_func(params)
    elif not ctx.use_boundary_saving:
        params.u_forward = u_allt.contiguous()
        params.forward_source = ctx.forward_source.contiguous()
        params.forward_sources_loc = forward_sources_loc.contiguous()
        cp.backward_func(params)
    else:
        params.boundary_cpu = (list(cp.boundary_cpu)
                               if (cp.boundary_on_cpu or cp.boundary_compress) else [])
        params.boundary_gpu = list(cp.boundary_gpu) if ctx.use_boundary_saving else []
        # The same staging the forward quantized through: dequantize_step
        # refills it in full before every restore, so it carries nothing
        # across and needs no zeroing here either.
        params.boundary_staging = list(cp.boundary_staging) if ctx.use_boundary_saving else []
        params.boundary_compress = list(cp.boundary_compress)
        params.boundary_disk_files = list(cp.boundary_disk_files) if cp.boundary_on_disk else []
        params.u_last_two = last.contiguous()
        # on the models' device: with cpu/disk boundary staging ``last`` may
        # live on the host, and the reconstruction is stepped on the GPU
        params.forward_wavefields = _forward_state_buffers(cp.forward_state_shapes,
                                                           params.models[0].device)
        # only a driver whose boundary-saving backward re-runs the forward
        # (cuda_layout.bs_backward_replays_forward: DASZhao3D) gets a replay
        # history, for this call's lifetime; () for every reconstructing one
        params.checkpoint_replay = _forward_state_buffers(cp.bs_replay_shapes,
                                                          params.models[0].device)
        params.forward_source = ctx.forward_source.contiguous()
        params.forward_sources_loc = forward_sources_loc.contiguous()
        cp.backward_bs_func(params)


def _collect_illumination(params, cp):
    """Crop the illumination pair the backward accumulated to the model and
    copy it into the buffers the caller reads back."""
    if params.illum_out:
        source_illumination, receiver_illumination = params.illum_out[0], params.illum_out[1]
        source_buffer = cp.source_illumination_buffer
        receiver_buffer = cp.receiver_illumination_buffer

        def fit_illumination_to_model(illumination, target):
            while illumination.dim() > target.dim():
                illumination = illumination.sum(dim=0)

            slices = [slice(None)] * illumination.dim()
            pad = cp.illumination_padding
            pad_pairs = min(len(pad) // 2, illumination.dim(), target.dim())
            for i in range(pad_pairs):
                left = int(pad[2 * i])
                right = int(pad[2 * i + 1])
                dim = -(i + 1)
                end = -right if right > 0 else None
                slices[dim] = slice(left, end)

            illumination = illumination[tuple(slices)]
            if illumination.shape != target.shape:
                trim = []
                for size, target_size in zip(illumination.shape, target.shape):
                    trim.append(slice(0, target_size))
                illumination = illumination[tuple(trim)]
            return illumination

        try:
            if (
                isinstance(source_buffer, torch.Tensor)
                and isinstance(source_illumination, torch.Tensor)
            ):
                source_buffer.copy_(fit_illumination_to_model(source_illumination, source_buffer))
        except RuntimeError as e:
            # The buffer stays all-zeros -- do not let that read as "no
            # illumination" without a trace.
            warnings.warn(f"source illumination left as zeros: crop-to-model failed ({e})")
        try:
            if (
                isinstance(receiver_buffer, torch.Tensor)
                and isinstance(receiver_illumination, torch.Tensor)
            ):
                receiver_buffer.copy_(fit_illumination_to_model(receiver_illumination, receiver_buffer))
        except RuntimeError as e:
            warnings.warn(f"receiver illumination left as zeros: crop-to-model failed ({e})")


def _collect_adcig(params, cp):
    """Sum the ADCIG cube over the batch, crop it to the model and copy it
    into the buffer the caller reads back as ``solver.adcig``."""
    # Space-lag ADCIG cube (``adcig_out``): (nlag, N, C, nz, nx[, ny]) on
    # the runtime-padded grid.  Sum over the batch (N, C) — keeping the
    # leading lag axis — then crop the PML/halo padding, and copy into the
    # model-shaped buffer the user reads back as ``solver.adcig``.
    adcig_buffer = cp.adcig_buffer
    if params.compute_adcig:
        adcig_returned = params.adcig_out
        if isinstance(adcig_returned, torch.Tensor) and adcig_returned.numel() > 0:
            def fit_adcig_to_model(adcig, target):
                # collapse batch dims (dim 1 == N, then C); keep lag at dim 0
                while adcig.dim() > target.dim():
                    adcig = adcig.sum(dim=1)
                slices = [slice(None)] * adcig.dim()
                pad = cp.illumination_padding
                # never crop the leading lag axis (dim 0)
                pad_pairs = min(len(pad) // 2, adcig.dim() - 1)
                for i in range(pad_pairs):
                    left = int(pad[2 * i])
                    right = int(pad[2 * i + 1])
                    end = -right if right > 0 else None
                    slices[-(i + 1)] = slice(left, end)
                adcig = adcig[tuple(slices)]
                if adcig.shape != target.shape:
                    adcig = adcig[tuple(slice(0, s) for s in target.shape)]
                return adcig
            try:
                adcig_buffer.copy_(fit_adcig_to_model(adcig_returned, adcig_buffer))
            except RuntimeError as e:
                warnings.warn(f"ADCIG cube left as zeros: crop-to-model failed ({e})")


def _store_grad_split_iii(params, cp):
    """Keep RWI term III of this backward for ``last_grad_split_iii()``."""
    global _LAST_GRAD_SPLIT_III
    # Undo exactly what autograd undoes for vp.grad: _model_to_cuda_batch
    # broadcast the shared model as m[None, None].repeat(B, ...), whose
    # adjoint sums the shots and drops the channel axis; EdgePadding's
    # adjoint then crops.  (LSRTM has no per-shot model form --
    # supports_batched_models is off -- so the shared form is the only one.)
    iii = params.grad_split_iii_out
    assert iii.dim() == len(cp.illumination_padding) // 2 + 2 and iii.shape[1] == 1, \
        f"grad_split_iii_out has an unexpected layout {tuple(iii.shape)}"
    _LAST_GRAD_SPLIT_III = _crop_like_edge_padding(
        iii.sum(dim=0)[0], cp.illumination_padding).detach().clone()


class Wrapper(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx,
        cp,                  # CompiledCallParams: everything autograd ignores
        wavelet,             # (B, nsrc, nt) -- differentiable, so positional
        *models              # list of (B, nz, nx) tensors -- differentiable
    ):
        """
        Forward modeling: vp -> synthetic seismograms
        """
        # Bound to locals rather than read through ``cp`` because the body
        # REFINES each of these: spacing/dt are coerced, and the three
        # memory-strategy flags are switched off when nothing requires a
        # gradient. Keeping the refinement local makes it visible here and stops
        # it leaking back into the caller's params object.
        spacing = cp.spacing
        dt = cp.dt
        ctx.create_graph_instead = cp.create_graph_instead or HESSIAN_ALTERNATIVES
        use_checkpoint = cp.use_checkpoint
        use_recursive_checkpoint = cp.use_recursive_checkpoint
        use_boundary_saving = cp.use_boundary_saving

        lap_coes, grad_coes = cp.coes_list
        nt = wavelet.shape[-1]
        spacing = [float(s) for s in spacing]
        dt = float(dt)
        
        # Whether this call runs a backward was decided by the caller, before
        # .apply (_CompiledPropagator.forward): in here grad mode is off, and
        # neither the inputs' requires_grad nor ctx.needs_input_grad sees an
        # outer torch.no_grad() -- a per-shot wavelet arrives as a view, which
        # keeps requires_grad=True under no_grad. Read off the inputs, such a
        # call saved the forward for a backward that could never run.
        requires_backward = bool(cp.requires_backward)
        use_recursive_checkpoint = bool(use_recursive_checkpoint and cp.backward_recursive_ckpt_func is not None)
        use_checkpoint = bool(use_checkpoint and (cp.backward_ckpt_func is not None or use_recursive_checkpoint))
        save_all_wavefields = requires_backward
        if requires_backward and (use_boundary_saving or use_checkpoint):
            save_all_wavefields = False
        if not requires_backward:
            save_all_wavefields = False
            use_boundary_saving = False
            use_checkpoint = False
            use_recursive_checkpoint = False

        _C = _get_C()
        params = _C.ForwardInput()
        params.wavefields = cp.forward_wavefields
        params.forward_workspace = list(cp.forward_workspace)
        params.last_two = cp.last_two
        if cp.boundary_on_disk:
            # Zeroed only by a call that saves into them: a call that saves
            # nothing must leave alone the storage a backward still pending on
            # it reads back.
            params.boundary_cpu = [b.zero_() for b in cp.boundary_cpu] if use_boundary_saving else []
            params.boundary_gpu = [b.zero_() for b in cp.boundary_gpu] if use_boundary_saving else []
        elif cp.boundary_on_cpu:
            params.boundary_cpu = list(cp.boundary_cpu)
            params.boundary_gpu = list(cp.boundary_gpu) if use_boundary_saving else []
        elif cp.boundary_compress:
            # Compressed device arena: the ring in boundary_gpu, the ring again
            # (the saver's geometry template) plus the device scales in
            # boundary_cpu; the arena itself is in boundary_compress.
            params.boundary_cpu = list(cp.boundary_cpu) if use_boundary_saving else []
            params.boundary_gpu = list(cp.boundary_gpu) if use_boundary_saving else []
        else:
            params.boundary_cpu = []
            params.boundary_gpu = [b.zero_() for b in cp.boundary_gpu] if use_boundary_saving else []
        # Scaled (int8/fp16) storage only; NOT zeroed per call, unlike the
        # buffers above -- see _ensure_boundary_buffers for why once is enough.
        params.boundary_staging = list(cp.boundary_staging) if use_boundary_saving else []
        # The compression workspace (empty = no compression); the forward
        # restarts its arena from byte 0, so nothing here needs zeroing.
        params.boundary_compress = list(cp.boundary_compress) if use_boundary_saving else []
        params.boundary_disk_files = list(cp.boundary_disk_files) if cp.boundary_on_disk else []
        params.checkpoints = [c.zero_() for c in cp.checkpoint_buffers] if use_checkpoint else []
        params.transfer_interval = cp.transfer_interval
        params.boundary_ring_buffers = cp.boundary_ring_buffers
        params.boundary_tail_steps = cp.boundary_tail_steps
        params.models = [m.contiguous() for m in models]
        params.derived_models = _derived_model_buffers(cp.derived_model_nvar_forward, params.models[0])
        params.source = wavelet.contiguous()
        params.lap_coes = lap_coes.contiguous()
        params.grad_coes = grad_coes.contiguous()
        params.M = cp.M
        params.abcn = cp.abcn
        params.sources_loc = cp.sources_loc.contiguous()
        params.receivers_loc = cp.receivers_loc.contiguous()
        params.source_field_indices = cp.source_field_indices.contiguous()
        params.receiver_field_indices = cp.receiver_field_indices.contiguous()
        if cp.record_shape is not None:
            params.record_out = _record_buffer(cp.record_shape, wavelet.device)
        params.pml_vals = [p.contiguous() for p in cp.pml_vals]
        params.save_all_wavefields = save_all_wavefields
        if save_all_wavefields and cp.u_allt_shape is not None:
            params.u_allt_out = _history_buffer(cp.u_allt_shape, models[0].device)
        params.use_boundary_saving = use_boundary_saving
        params.use_checkpoint = use_checkpoint
        params.use_recursive_checkpoint = use_recursive_checkpoint
        params.checkpoint_on_cpu = cp.checkpoint_on_cpu
        params.boundary_on_cpu = cp.boundary_on_cpu
        params.boundary_on_disk = cp.boundary_on_disk
        params.boundary_disk_async_read = cp.boundary_disk_async_read
        params.use_pinned_memory = cp.use_pinned_memory
        params.free_surface = cp.free_surface
        params.fs_faces = cp.fs_faces
        # Equation-specific aux tensors (opaque to this wrapper; e.g. the
        # visco-acoustic |k| grid).  Constants -- no grad flows through them.
        params.eq_aux = [t.contiguous() for t in cp.eq_aux]
        # DD cut faces MUST be told to C too, not just to the Python Layout:
        # ``Layout(cut_mask=...)`` drops a cut face's boundary buffer to numel 0
        # (gpu_full_shapes), and only ``ctx.cut_*`` stops boundary_kernel2d from
        # writing there. Setting one without the other writes through a null
        # data_ptr. Both sides read the same ``PropBase._dd_cut_mask``.
        params.cut_face_mask = cp.cut_face_mask
        params.single_step_launch = cp.single_step_launch
        # Topography plumbing (image method) — empty tensor + has_topo=False
        # for flat. topo_rows_param is passed in via the autograd Function
        # call site (see Wrapper.apply below).
        if cp.has_topo_param:
            params.topo_rows = cp.topo_rows_param.to(torch.int32).contiguous()
            params.has_topo = True
        else:
            params.topo_rows = torch.empty(0, dtype=torch.int32,
                                            device=wavelet.device)
            params.has_topo = False
        params.nt = nt
        params.dt = dt
        params.spacing = spacing
        params.checkpoint_interval = cp.checkpoint_interval
        params.checkpoint_count = cp.checkpoint_count
        params.checkpoint_steps = cp.checkpoint_steps if cp.checkpoint_steps is not None else torch.empty(0, dtype=torch.int32)

        # -------- CUDA forward --------
        # The entry returns nothing: the core writes into the tensors bound
        # above.  The history exists only when save_all_wavefields asked for
        # it, last_two is filled only under boundary saving (the driver hands
        # it back only then), and the record is always record_out.
        cp.forward_func(params)
        u_allt = params.u_allt_out if save_all_wavefields else None
        last = params.last_two if use_boundary_saving else None
        syn = params.record_out

        # Permute to canonical (B, nt, nrec, nfield) for the user-facing
        # output; remember the raw CUDA ndim so backward can invert it.
        cuda_record_ndim = int(syn.ndim)
        ctx.cuda_record_ndim = cuda_record_ndim
        syn = _cuda_record_to_canonical(syn)
        if any([save_all_wavefields, use_boundary_saving, use_checkpoint]):
            
            ctx.save_for_backward(
                u_allt,
                last,
                cp.sources_loc,
                cp.receivers_loc,
                cp.source_field_indices,
                cp.receiver_field_indices,
                lap_coes, grad_coes,
                cp.checkpoint_steps if cp.checkpoint_steps is not None else torch.empty(0, dtype=torch.int32),
                *cp.checkpoint_buffers,
            )
            # The params object rides on ctx instead of being re-fanned into
            # forty-four per-attribute writes. Twelve of the matching reads in
            # backward were `getattr(ctx, name, default)`, so a missed rename
            # gave a wrong-but-finite gradient -- the legacy z-min free surface
            # instead of per-edge, a flat surface instead of topography -- and
            # never an exception. Reading `cp.X` makes a typo an AttributeError
            # on a non-field while a genuinely absent value still takes the
            # dataclass default.
            #
            # replace(), not `cp` itself, and NOT tidiness: when
            # save_all_wavefields is False, cp.forward_wavefields is the
            # per-call transient scratch whose own docstring says it must not
            # outlive the forward, and their backwards expect an empty list here
            # (the ckpt recompute allocates its own legacy 7/9-slot state paired
            # with the u-only swap()). Holding cp would keep
            # (base_nvar + pml_nvar) tensors of shape (B, 1, *spatial) alive
            # from forward-return through backward on EVERY boundary-saving and
            # checkpoint call -- silently undoing the point of boundary saving,
            # and green, because no gate measures memory.
            # The forward workspace is dropped in every mode: it is one call's
            # scratch and no backward reads it.
            ctx.cp = replace(cp, forward_workspace=(),
                             forward_wavefields=cp.forward_wavefields if save_all_wavefields else ())
            ctx.models = models
            ctx.forward_source = wavelet
            ctx.nt = nt
            ctx.spacing = spacing
            ctx.dt = dt
            # The three refined flags stay on ctx: they are not cp's values.
            # _normalize_cuda_memory_kwargs turns checkpointing off when the C
            # binding is absent, so cp still says what was ASKED for.
            ctx.use_boundary_saving = use_boundary_saving
            ctx.use_checkpoint = use_checkpoint
            ctx.use_recursive_checkpoint = use_recursive_checkpoint

        return syn
    
    @staticmethod
    def jvp(ctx, *tangents):
        refuse_forward_ad("impl='c'", "its compiled kernels propagate no tangent field")

    @staticmethod
    def backward(ctx, adjoint_source):

        refuse_create_graph("impl='c'", "its backward is the compiled adjoint, which autograd "
                            "cannot differentiate again",
                            instead=getattr(ctx, "create_graph_instead", HESSIAN_ALTERNATIVES))
        if not hasattr(ctx, "cp"):
            # The end of this function releases the params object -- wavefields,
            # PML profiles, the forward source -- at the earliest point it can,
            # which is what keeps impl='c' from holding a propagation's worth of
            # buffers alive after the gradient is out. That release is one-way,
            # so a second backward over the same graph has nothing to read.
            # Without this check it surfaced as `AttributeError: 'WrapperBackward'
            # object has no attribute 'cp'` from the middle of the unpack.
            raise RuntimeError(
                "impl='c' does not support a second backward over the same graph "
                "(loss.backward(retain_graph=True) then backward() again): the "
                "compiled path frees its propagation buffers as soon as the first "
                "backward produces the gradient. Run the forward again for a second "
                "gradient, or use impl='eager', which keeps its graph.")

        # -------- unpack --------
        (
            u_allt,
            last,
            forward_sources_loc,
            adjoint_sources_loc,
            source_field_indices,
            receiver_field_indices,
            lap_coes, grad_coes,
            checkpoint_steps,
            *checkpoint_tensors,
        ) = ctx.saved_tensors

        # `cp`, not `p`: the pml_vals comprehension below binds `p`, and
        # `[p.contiguous() for p in p.pml_vals]` would work by accident.
        cp = ctx.cp

        _C = _get_C()
        params = _C.BackwardInput()
        split_iii = _bind_backward_accumulators(params, ctx, cp)
        _bind_backward_inputs(params, ctx, cp, adjoint_source, adjoint_sources_loc,
                              source_field_indices, receiver_field_indices, lap_coes, grad_coes)
        _run_compiled_backward(params, ctx, cp, u_allt, last, forward_sources_loc,
                               checkpoint_steps, checkpoint_tensors)

        # The backward entries return nothing: the core accumulated into the
        # tensors bound above -- the gradients in ``grads_out``, the
        # illumination pair in ``illum_out`` (bound only when illumination was
        # asked for) and the ADCIG cube in ``adcig_out``.
        _collect_illumination(params, cp)
        _collect_adcig(params, cp)
        if split_iii:
            _store_grad_split_iii(params, cp)

        # grads_out is [grad_wavelet?, *model_grads]; the prefix is declared
        # (cuda_layout.grads_out_has_wavelet), the same rule _gradient_buffers
        # bound it by.  A driver that declares the slot but never writes it
        # (acoustic_vrz*, grads_out_wavelet_written=False) leaves the wavelet
        # gradient None, as before; forward() refused a wavelet that asked for it.
        returned_grads = list(params.grads_out)
        wavelet_grad = None
        model_grads = returned_grads
        if cp.grads_out_has_wavelet:
            if cp.grads_out_wavelet_written:
                wavelet_grad = returned_grads[0]
            model_grads = returned_grads[1:]

        # ctx.cp is the only reference to the params object, so this releases
        # every field the per-attribute deletes released, at the same point.
        del ctx.cp, ctx.forward_source, ctx.models
        # One gradient per forward input, in order: the params object (never
        # differentiable), the wavelet, then one per model. The 48-entry wall of
        # ``None``s this replaces had to be kept in lockstep with the signature
        # by hand, and stayed correct only because autograd checks the length.
        return (None, wavelet_grad, *model_grads)

# Legacy per-call keyword -> the BoundarySaving field that replaces it.
_LEGACY_CALL_BOUNDARY_KEYS = {
    "transfer_interval": "transfer_interval",
    "boundary_on_cpu": "storage",
    "use_pinned_memory": "pinned_memory",
    "boundary_ring_buffers": "ring_buffers",
    "boundary_disk_async_read": "disk_async_read",
}


_STEP_LAUNCH_EQUATIONS = ("acoustic2d", "acoustic3d")


def _resolve_step_launch(step_launch, equation):
    """CUDAOptions(step_launch=...): how the compiled Acoustic step is launched.

    ``'split'`` (the default): the interior box and the CPML band as separate
    launches (one ring in 2-D, six slabs in 3-D), so the interior kernel stays
    lean.  ``'fused'``: one launch over the tile -- in 2-D the kernel
    visco_acoustic2d uses, in 3-D the shell kernel over every cell with the
    interior cells on the interior body -- fewer launches per step, but every
    thread carries the CPML path's registers.  Which is faster depends on the
    GPU, the grid and the shots per call; the results agree to float32
    rounding (bit for bit at spatial_order <= 8).  Only the compiled Acoustic
    (2-D and 3-D) step has the two; anything else refuses 'fused'."""
    if step_launch is None:
        return "split"
    if step_launch not in ("split", "fused"):
        raise ValueError(f"step_launch must be 'split' or 'fused', got {step_launch!r}")
    if step_launch == "fused" and getattr(type(equation), "C_NAME", None) not in _STEP_LAUNCH_EQUATIONS:
        raise NotImplementedError(
            f"step_launch='fused' is implemented for Acoustic and Acoustic3D on impl='c' only, "
            f"not {type(equation).__name__}; leave step_launch unset (or 'split').")
    return step_launch


class _CompiledPropagator(PropBase, torch.nn.Module):

    _IMAGE_TOPO_FLAG = "supports_image_topography_c"

    def __init__(self, *args, **kwargs):
        torch.nn.Module.__init__(self)
        # Pre-set the attributes ``__del__`` may touch so a raise-during-init
        # (e.g. the topography guard below) doesn't trip a second exception.
        self._boundary_disk_root = None
        self._boundary_disk_files = ()
        step_launch = kwargs.pop("step_launch", None)
        super().__init__(*args, **kwargs)
        self.step_launch = _resolve_step_launch(step_launch, self.equation)

        # impl='c' does not support per-edge PML *thickness* (a non-scalar abcn):
        # the C side derives every non-free-surface face's pad from the single
        # scalar abcn, so a per-edge abcn list would be silently wrong.  (A
        # per-edge free_surface with a scalar abcn is fine.)
        if not isinstance(self._abcn_arg, int) or isinstance(self._abcn_arg, bool):
            raise NotImplementedError(
                "per-edge PML thickness (abcn as a list) is not supported on "
                "impl='c' yet; pass a scalar abcn (a per-edge free_surface is "
                "fine) or use impl='eager'."
            )
        # Per-edge free surface on impl='c' is staged separately from eager: it
        # needs the migrated CUDA kernels and (for now) runs on CUDA only.
        if not is_top_only_or_none(self.fs_faces):
            if not getattr(self.equation, "supports_per_edge_free_surface_c", False):
                raise NotImplementedError(
                    f"per-edge free surface on impl='c' is not implemented for "
                    f"{type(self.equation).__name__} yet; use impl='eager'."
                )
            # (The host core runs these very kernels, so a CPU device is not
            # refused here: the compiled path is the same source on both.)
            # All three CUDA backward memory modes — full, checkpointing, and
            # boundary saving — are gradient-consistent for every per-edge free
            # surface (cos=1.0 vs eager, all four faces + z∩x corners).  The bs
            # reverse reconstruction re-runs the (now per-edge-correct) forward
            # kernels, so no separate handling is needed.

        # The host core computes on the host: 'cpu'/'disk' boundary staging and
        # CPU checkpoint storage would copy host memory onto itself (and pin
        # it), so a CPU device takes only on-device storage.  The typed memory
        # API refuses this earlier (options.check_memory_supported, the 'c@cpu'
        # row); this catches the legacy kwargs (ckpt_storage=) the typed probe
        # does not see, and the core refuses the flags once more
        # (core/compute_device.h refuse_host_staging).
        if torch.device(self.dev).type == "cpu":
            storage = self.boundary_saving_config.get("storage", "gpu")
            if storage != "gpu":
                raise NotImplementedError(
                    f"impl='c' on a CPU device: boundary storage '{storage}' is a CUDA-core "
                    "staging option; the boundary already lives on the compute device -- use "
                    "storage='gpu' (the default) or impl='eager'.")
            # The flag is inert without checkpointing (checkpoint_on_cpu is
            # derived from use_ckpt and it); refusing it then would reject a
            # call the CUDA core and eager both accept.
            if self.use_ckpt and self.ckpt_storage != "gpu":
                raise NotImplementedError(
                    "impl='c' on a CPU device: ckpt_storage='cpu' is a CUDA-core staging "
                    "option; the checkpoints already live on the compute device -- use "
                    "ckpt_storage='gpu'.")

        # Topography on CUDA is the image method: a per-column staircase
        # (vacuum for Acoustic, Robertsson 1996 image method for Elastic),
        # bound through the same equation._C() function set.

        self.register_buffer('dt', torch.tensor(self._dt, device=self.dev, dtype=torch.float32))
        self.register_buffer('dh', torch.tensor(self._grid_spacing, device=self.dev, dtype=torch.float32))

        funcs = self.equation._C()
        self.forward_func = funcs[0]
        self.backward_func = funcs[1]
        self.backward_bs_func = funcs[2]
        self.backward_ckpt_func = funcs[3] if len(funcs) > 3 else None
        self.backward_recursive_ckpt_func = funcs[4] if len(funcs) > 4 else None
        # Refuse at construction rather than silently running chunk ckpt at the
        # default interval, which is what the forward-time fallback used to do
        # with the requested count ignored.
        if (self.use_ckpt and self.ckpt_mode == "recursive"
                and self.backward_recursive_ckpt_func is None):
            raise NotImplementedError(
                f"Ckpt(mode='recursive'): {type(self.equation).__name__} has no "
                "recursive-checkpoint C binding; use Ckpt(mode='chunk', ...).")

        # Initialize reusable runtime buffers lazily so they always match the
        # current batch size used by the CUDA kernels.
        self.forward_allocator = Allocator(self.dev)
        self.adjoint_allocator = Allocator(self.dev)
        self.boundary_cpu_allocator = Allocator('cpu')
        self.boundary_gpu_allocator = Allocator(self.dev)
        self.forward_wavefields = ()
        self.adjoint_wavefields = ()
        self.workspace_allocator = Allocator(self.dev)
        self.adjoint_workspace = ()
        self.boundary_cpu = ()
        self.boundary_gpu = ()
        self.boundary_gpu_full = ()
        self.boundary_staging = ()
        self.boundary_compress = ()
        self.checkpoint_allocator = Allocator(self.dev)
        self.checkpoints = ()
        self.checkpoint_replay = ()
        self.last_two = torch.empty(0, device=self.dev)
        # Weak reference to the _BufferLease of the forward whose backward has
        # still to read the persistent boundary / checkpoint storage, or None.
        self._store_lease = None
        self._buffer_capacity_batch = None
        self._boundary_cache_mode = None
        self._boundary_cache_interval = None
        self._boundary_cache_ring_buffers = None
        self._boundary_cache_pinned = None
        self._boundary_cache_disk_dir = None
        self._boundary_cache_nt = None
        self._boundary_cache_batch = None
        self._boundary_disk_root = None
        self._boundary_disk_files = ()
        self._checkpoint_cache_interval = None
        self._checkpoint_cache_count = None
        self._checkpoint_cache_nt = None
        self._checkpoint_cache_batch = None
        self._checkpoint_cache_storage = None
        self._checkpoint_cache_pinned = None
        self._checkpoint_cache_segment = None
        self._checkpoint_cache_mode = None
        self._workspace_cache_batch = None
        self._workspace_cache_nt = None
        self._workspace_cache_mode = None
        self.source_illumination = None
        self.receiver_illumination = None
        # Source / receiver illumination: an extra per-timestep grid pass on the
        # backward, ~1/3 of it. Default OFF; set ``solver.compute_illumination =
        # True`` and read ``solver.source_illumination`` /
        # ``solver.receiver_illumination`` back after backward().
        #
        # WHAT THEY ARE, precisely -- this used to be written down nowhere, which
        # is how the two backward paths came to return different quantities under
        # one name (full/ckpt summed u_tt^2, boundary saving summed u^2, ~3e10
        # apart):
        #
        #     source_illumination[x]   = sum_t  u_tt(x,t)^2
        #     receiver_illumination[x] = sum_t  lambda(x,t)^2
        #
        # where ``u_tt = vp^2 * Lap(u)`` is the same forward quantity the vp
        # gradient is built from, and ``lambda`` is the adjoint field. So the
        # source illumination is the Shin (2001) pseudo-Hessian: it is
        # dimensionally paired with the gradient ``sum_t u_tt * lambda``, which
        # is what makes ``grad / (illum + eps)`` a sane preconditioner.
        # Both are accumulated over the PHYSICAL box only, the same cells the
        # gradient kernels image -- outside it EdgePadding.backward crops
        # everything anyway.
        #
        # Neither one feeds the gradient. Enabling them must not move it by one
        # bit; ``test/test_illumination_pin.py`` asserts exactly that.
        self.compute_illumination = False
        # Space-lag ADCIG (angle-domain common-image gathers via the horizontal
        # subsurface-offset extended imaging condition).  Default OFF; set
        # ``solver.compute_adcig = True`` and ``solver.adcig_max_lag = L`` (lag in
        # cells), then read the ``(2L+1, nz, nx[, ny])`` cube from
        # ``solver.adcig`` after backward.  Like illumination it is an extra
        # per-timestep grid pass and only runs when requested.
        self.compute_adcig = False
        self.adcig_max_lag = 0
        self.adcig = None

    def _guard_boundary_saving_topography(self, active):
        """Boundary saving + ``topography=`` produces a WRONG gradient on impl='c'.

        The boundary-saving backward rebuilds the forward wavefield by running
        the propagator backwards in time from the saved edge strips.  With a
        per-column surface that reverse pass does not reproduce the surface
        treatment the forward applied, so the reconstructed wavefield — and with
        it the imaging condition — drifts away from the true one.  The forward
        record is unaffected (it matches the full path to ~5e-7), which is why
        this stays invisible until you look at the gradient:

            elastic 2-D, Gaussian hill, source vz, d(loss)/d(vp,vs,rho)
                full / chunk ckpt / recursive ckpt   cos 1.0000000  rel 1e-6
                boundary saving                      cos -0.028     rel 11

        It is not a near-miss and not a tolerance question — the gradient points
        the wrong way.  It scales with how far the surface sits from row 0 (a
        one-cell-high hill already gives cos 0.52) and hits any surface that is
        not identically zero, including a CONSTANT non-zero topography.  Acoustic
        is affected too (cos 0.9935, rel 0.12 on the same hill), so this is a
        property of the reconstruction, not of the elastic kernels (whose
        staircase has since been removed).  Unaffected:
        ``free_surface=True`` with no topography, both checkpoint modes, the full
        path, and eager boundary saving (``impl='eager'`` +
        ``BoundarySaving()``), which all agree to ~1e-6.

        Fail loud rather than hand back a wrong gradient.
        """
        if not active:
            return
        # ``topography=`` was actually given: the image path stores the runtime
        # surface rows.  A flat ``free_surface=True`` also resolves
        # ``_topo_method='image'`` but leaves ``_topo_rows_runtime`` None — that
        # configuration is fine and must NOT trip this guard.
        has_topography = getattr(self, "_topo_rows_runtime", None) is not None
        if not has_topography:
            return
        raise NotImplementedError(
            "boundary saving cannot be combined with topography= on impl='c': the "
            "reverse reconstruction does not reproduce the surface treatment, so "
            "the gradient comes out wrong (cosine against the full/checkpoint path "
            "drops to ~0 for a 5-cell hill). The forward record is unaffected, "
            "which is why this is otherwise silent.\n"
            "NOTE: boundary saving is impl='c''s DEFAULT memory strategy, so you "
            "can hit this without having asked for it. Fixes:\n"
            "  * memory=Ckpt(mode='chunk', chunks=N)  — checkpointing, "
            "gradient-consistent under topography\n"
            "  * memory=Full()  — full wavefield, also gradient-consistent, "
            "but stores every step\n"
            "  * impl='eager' with memory=BoundarySaving()  — the eager "
            "reconstruction is correct under topography\n"
            "A flat free surface (free_surface=True, no topography=) is unaffected."
        )

    def _cuda_spacing(self):
        # PropBase stores spacing in model-axis order: (dz, dx) or (dz, dy, dx).
        # CUDA kernels expect Cartesian order: [dx, dz] or [dx, dy, dz].
        return list(reversed(self._grid_spacing))

    def _build_fd_coefficients(self, M):
        lap_coes = torch.zeros(M + 1, dtype=torch.float32, device=self.dev)

        # The float32 stencil eager's kernel holds (generate_convolution_kernel):
        # lap_coes[0] = 2 * sum(lap_coes[1:]) exactly, zero on a constant field.
        c0, coes = second_derivative_coefficients_fp32(2 * M)
        lap_coes[1:] = torch.from_numpy(coes).to(self.dev)
        lap_coes[0] = float(-c0)

        # First-order CUDA equations use staggered-grid forward/backward
        # derivatives (`sgradient`), so their first-derivative coefficients
        # must match the staggered stencil rather than the centered gradient
        # coefficients used by second-order equations.
        if isinstance(self.equation, FirstOrderEquation):
            # Runtime staggered kernels read coeff[0..M-1] directly.
            grad_coes = torch.from_numpy(staggered_grid_coes(M)).to(self.dev).float()
        else:
            # Runtime centered-gradient kernels read coeff[1..M], leaving
            # coeff[0] unused for consistency with the Laplacian layout.
            grad_coes = torch.zeros(M + 1, dtype=torch.float32, device=self.dev)
            grad_coes[1:] = torch.from_numpy(fd_coefficients(1, 2 * M)).to(self.dev).float()
            grad_coes[0] = 0.0
        return lap_coes, grad_coes

    def set_parameters(self, model):
        assert len(self.model_names) == len(model), f'Model parameters must be the same length as the model names, got {len(model)} and {len(self.model_names)}'
        for name, data in zip(self.model_names, model):
            setattr(self, name, torch.nn.Parameter(data))

    def _field_indices_tensor(self, kinds, is_source):
        # ``kinds`` is the non-empty list PropBase.__init__ already resolved
        # from the equation's declared defaults (base.py); the c side adds no
        # defaults of its own.
        resolved = list(kinds)
        if not resolved:
            role = 'source_type' if is_source else 'receiver_type'
            raise ValueError(f"{role} resolved to an empty list; PropBase should have defaulted it")
        missing = [name for name in resolved if name not in self.wavefield_names]
        if missing:
            role = 'source_type' if is_source else 'receiver_type'
            raise ValueError(f'Invalid {role} entries {missing}; available wavefields are {self.wavefield_names}')
        indices = [self.wavefield_names.index(name) for name in resolved]
        return torch.tensor(indices, dtype=torch.int32, device=self.dev)

    def _c_eq_aux(self):
        """Equation-specific aux tensors for the C kernels (``eq_aux``).

        Delegates to the equation's ``c_eq_aux(propagator)`` hook when defined
        (e.g. ViscoAcoustic packs its |k| FFT grid); every other equation gets
        the empty default.  Constants — no grad flows through them.
        """
        hook = getattr(self.equation, "c_eq_aux", None)
        if hook is None:
            return ()
        return tuple(hook(self))

    def _cuda_layout(self):
        # An equation whose layout depends on which models need a gradient
        # (AcousticBorn: vp's RWI gradient doubles the backward) declares it per
        # call; forward() sets the mask before anything below allocates for it.
        for_grads = getattr(self.equation, "cuda_layout_for_grads", None)
        if callable(for_grads):
            return for_grads(getattr(self, "_model_grad_mask", None))
        layout = getattr(self.equation, "cuda_layout", None)
        if layout is not None:
            return layout

        raise AttributeError(
            f"{type(self.equation).__name__} must define `cuda_layout` to run with PropTorch impl='c'."
        )

    def _remove_boundary_disk_cache(self):
        # Bypass nn.Module.__setattr__ for these book-keeping attrs: they are
        # plain state, not Parameters/submodules. __setattr__ runs
        # isinstance(value, Parameter), which on interpreter shutdown fails with
        # TypeError once torch.Tensor has been torn down to None -- and __del__
        # calls this method, so the failure surfaces as "Exception ignored in
        # __del__". Writing straight to __dict__ avoids that path entirely.
        root = self.__dict__.get("_boundary_disk_root")
        if root is not None:
            shutil.rmtree(root, ignore_errors=True)
        self.__dict__["_boundary_disk_root"] = None
        self.__dict__["_boundary_disk_files"] = ()

    @staticmethod
    def _boundary_disk_specs(shapes, element_size=4):
        """``(name, nbytes)`` of the boundary files, one per face, full-nt sized."""
        return [(f"boundary_{idx}.bin", int(torch.Size(shape).numel()) * element_size)
                for idx, shape in enumerate(shapes)]

    @classmethod
    def _boundary_disk_specs_int8(cls, main_shapes, scale_shapes, main_element_size=1):
        """Disk files for staged scaled storage (int8/fp16): N payload main
        files (es=1 for uint8, 2 for fp16) followed by N FP32 per-block scale
        files (es=4), full-nt sized.  The order (main..., scale...) matches
        the concatenation the C++ saver expects in ``boundary_disk_files``."""
        return (cls._boundary_disk_specs(main_shapes, main_element_size)
                + [(f"boundary_scale_{idx}.bin", int(torch.Size(shape).numel()) * 4)
                   for idx, shape in enumerate(scale_shapes)])

    def _allocate_boundary_disk_files(self, shapes, disk_dir, element_size=4):
        self._boundary_disk_root, self._boundary_disk_files = _create_disk_files(
            disk_dir, self._boundary_disk_specs(shapes, element_size))

    def _int8_scale_shapes(self, main_shapes, block=256):
        """Per-face FP32 scale-buffer shapes for INT8 boundary storage.

        Mirror each uint8 main shape but collapse the spatial dims of one
        timestep slot to ``ceil(cells_per_step / block)`` blocks, preserving
        the outer (time*field, batch[, ...]) axes so ``_slice_boundary_buffers``
        narrows the same batch axis as the main tensors.  Used for both the
        gpu-direct (full-nt) buffers and the staged (ring) buffers, so the
        C++ saver sees a consistent per-step block count on either path.
        """
        scale_shapes = []
        for s in main_shapes:
            if self.ndim == 3:
                outer = (s[0], s[1])
                spatial = s[2:]
            else:
                outer = (s[0], s[1], s[2])
                spatial = s[3:]
            cells_per_step = 1
            for d in spatial:
                cells_per_step *= d
            n_blocks = (cells_per_step + block - 1) // block
            scale_shapes.append(tuple(outer) + (n_blocks,))
        return tuple(scale_shapes)

    def _ensure_boundary_buffers(self, boundary):
        """Make the persistent boundary store match ``boundary`` (a
        ``_BoundaryCall``) at the propagator's batch capacity; a no-op when
        the cache key is unchanged."""
        boundary_storage = boundary.storage
        transfer_interval = boundary.transfer_interval
        ring_buffers = boundary.ring_buffers
        disk_dir = boundary.disk_dir
        compress = boundary.compress
        compress_budget = boundary.compress_budget
        # nt_saved < self.nt when boundary tail truncation is active: buffers
        # only hold the last nt_saved steps (the C++ side indexes them in
        # shifted saved-step coordinates).
        nt_saved = boundary.nt_saved
        staging_pinned = boundary.pinned_memory or boundary_storage == "disk"
        boundary_dtype = _resolve_boundary_dtype(boundary.storage_dtype)
        # All storage locations (gpu/cpu/disk) support every storage_dtype
        # (fp32/fp16/bf16/int8).  Staged int8 uses a uint8 main + FP32 per-block
        # scale ring (and, for disk, parallel uint8 + scale files); see the
        # int8 allocation branch of _allocate_boundary_store and saver.cuh /
        # runtime.cuh.
        if (
            self._boundary_cache_batch == self.B
            and
            self._boundary_cache_mode == boundary_storage
            and self._boundary_cache_interval == transfer_interval
            and self._boundary_cache_ring_buffers == ring_buffers
            and self._boundary_cache_pinned == staging_pinned
            and self._boundary_cache_disk_dir == disk_dir
            and self._boundary_cache_nt == nt_saved
            and getattr(self, '_boundary_cache_dtype', None) == boundary_dtype
            and getattr(self, '_boundary_cache_compress', None) == (compress, float(compress_budget))
            # the saved field count can change per call (AcousticBorn: 2 when vp
            # needs its RWI gradient, else 1)
            and getattr(self, '_boundary_cache_nvar', None) == self._boundary_nvar_key()
        ):
            return

        store = self._allocate_boundary_store(self.B, boundary)
        self._remove_boundary_disk_cache()
        self.boundary_cpu_allocator = store.cpu_allocator
        self.boundary_gpu_allocator = store.gpu_allocator
        self.boundary_cpu = store.boundary_cpu
        self.boundary_gpu = store.boundary_gpu
        self.boundary_gpu_full = store.boundary_gpu_full
        self.boundary_staging = store.boundary_staging
        self.boundary_compress = store.boundary_compress
        self.last_two = store.last_two
        self._boundary_disk_root = store.disk_root
        self._boundary_disk_files = store.disk_files

        self._boundary_cache_dtype = boundary_dtype
        self._boundary_cache_compress = (compress, float(compress_budget))
        self._boundary_cache_nvar = self._boundary_nvar_key()
        self._boundary_cache_mode = boundary_storage
        self._boundary_cache_interval = transfer_interval
        self._boundary_cache_ring_buffers = ring_buffers
        self._boundary_cache_pinned = staging_pinned
        self._boundary_cache_disk_dir = disk_dir
        self._boundary_cache_nt = nt_saved
        self._boundary_cache_batch = self.B

    def _allocate_boundary_store(self, batch, boundary):
        """Allocate one boundary-saving store at ``batch`` for ``boundary`` (a
        ``_BoundaryCall``) without touching the propagator: the persistent one
        (``_ensure_boundary_buffers``) and the private one a forward takes
        while the persistent store is leased to a pending backward
        (``_allocate_call_buffers``) come out of this same code."""
        boundary_dtype = _resolve_boundary_dtype(boundary.storage_dtype)
        cuda_layout = self._cuda_layout()
        layout = self._boundary_layout(batch, boundary, cuda_layout)

        store = _BoundaryStore(cpu_allocator=Allocator('cpu'), gpu_allocator=Allocator(self.dev))
        last_two_shape = [
            cuda_layout.resolved_last_two_storage_nvar(),
            cuda_layout.last_two_nvar,
            batch,
            1,
            *self.shape_cuda,
        ]

        # FP32 staging for the scaled (int8/fp16) store: the ONE-timestep band
        # per face that the boundary kernel writes, ``launch_quantize_*``
        # compresses into the payload + per-block scale, and the backward's
        # ``launch_dequantize_*`` expands back before the restore kernel reads
        # it.  The C++ saver used to torch::zeros these on every forward AND
        # every backward; they are the same lifetime as the boundary buffers
        # around them (per propagator, re-made when the cache key changes), so
        # they go in the same persistent GPU allocator.  ``fp32``/``bf16``
        # storage has no staging at all -- it stays () and costs no bytes.
        #
        # Zeroed ONCE here, at allocation, not per call, and that is bit-exact.
        # Every cell the band kernel writes is overwritten before quantize
        # reduces over it.  The cells it never writes are (a) the tangential pad
        # of a ``tangent_pad > 0`` layout (VRZ: the band kernels run with
        # tangent_pad = 0 while the buffers are sized with it) and (b) a DD cut
        # face (band kernel and quantize/dequantize both gate on the cut).  The
        # pad cells DO enter the per-block max, so 0 is the load-bearing value
        # and not merely a tidy one -- and they stay 0 for the buffer's whole
        # life, because the only other writer, ``launch_dequantize_*``, maps a
        # cell that was quantized from 0 back to exactly 0.  (On the disk path
        # ``forward()`` calls ``boundary_gpu_allocator.zero_()`` per call, which
        # re-zeroes these too; a superset of "once", so still bit-exact.)
        store.boundary_staging = ()
        if boundary.compress is not None:
            self._allocate_compressed_store(
                store, layout, batch, boundary.storage, boundary.transfer_interval,
                boundary.ring_buffers, boundary_dtype, boundary.disk_dir,
                boundary.pinned_memory or boundary.on_disk, boundary.compress,
                boundary.compress_budget, last_two_shape)
        elif boundary.on_cpu:
            self._allocate_staged_store(store, layout, boundary, boundary_dtype, last_two_shape)
        else:
            self._allocate_device_store(store, layout, boundary_dtype, last_two_shape)
        return store

    # ``last_two`` always stays fp32; the scaled dtypes (int8 / fp16) take
    # their own two-tensor layout in the allocators below.
    _BOUNDARY_TORCH_DTYPE = {
        'fp32': torch.float32,
        'fp16': torch.float16,
        'bf16': torch.bfloat16,
    }

    def _boundary_layout(self, batch, boundary, cuda_layout):
        """The ``Layout`` (face shapes) of a boundary store at ``batch``."""
        transfer_interval = boundary.transfer_interval
        # Compressing stages every storage through the ring: 'gpu' keeps the
        # packed chunks in a device arena instead of the full-nt buffer.
        staged = boundary.staged
        staging_interval = transfer_interval * boundary.ring_buffers
        # A frame shell (cuda_layout.boundary_frame) also covers the whole
        # absorbing pad: abcn more cells across and abcn more tangentially.
        # The C side (save_width / bs_tangent_pad in the driver) assumes one
        # pad on every face, so anything else is refused here.
        frame = int(self.abcn) if getattr(cuda_layout, "boundary_frame", False) else 0
        if frame and any(int(p) != frame for p in self.pml_pad):
            raise NotImplementedError(
                f"boundary saving for {type(self.equation).__name__} needs the same "
                f"absorbing pad on every face (abcn={self.abcn}), got {tuple(self.pml_pad)}; "
                "use a uniform abcn without a free surface, or memory=Full().")
        layout = Layout(
            self.shape_cuda,
            cuda_layout.resolved_boundary_save_nvar(),
            boundary.nt_saved,
            self.abcn,
            self.equation.so // 2,
            batch,
            staging_interval if staged else transfer_interval,
            self._image_method_active,
            (cuda_layout.boundary_save_width(self.equation.so // 2)
             if cuda_layout.boundary_save_width is not None
             else self.equation.so // 2 * cuda_layout.boundary_save_reach + 1) + frame,
            tangent_pad=cuda_layout.boundary_tangent_pad + frame,
            pad=self.pml_pad,   # ramp only: the C side's phys box includes the buffer
            cut_mask=getattr(self, "_dd_cut_mask", 0),
        )
        return layout

    def _allocate_staged_store(self, store, layout, boundary, boundary_dtype, last_two_shape):
        """Fill ``store`` for storage='cpu' / 'disk' without compression: the
        host buffers (for 'disk' one staging window, the full record being in
        the files) and the GPU staging ring."""
        cpu_alloc, gpu_alloc = store.cpu_allocator, store.gpu_allocator
        boundary_storage = boundary.storage
        disk_dir = boundary.disk_dir
        staging_pinned = boundary.pinned_memory or boundary_storage == "disk"
        _bdry_dtype = self._BOUNDARY_TORCH_DTYPE.get(boundary_dtype, torch.float32)
        if boundary_dtype in ('int8', 'fp16'):
            # Staged scaled storage (int8 / fp16): a persistent payload main
            # (uint8 or fp16) + FP32 per-block scale on the cpu side
            # (boundary_cpu = main..., scale...) AND a payload main ring +
            # FP32 scale ring on the gpu (boundary_gpu = main..., scale...),
            # both concatenated main-then-scale to mirror the gpu-direct
            # layout the saver already splits.  For storage='disk' the cpu
            # side is staging-sized and the full-nt data lives in payload +
            # FP32 files.  fp16 shares int8's two-pass flow because a bare
            # fp16 cast flushes values below 2^-24 to zero, which wipes the
            # velocity faces of elastic wavefields (see quantize_fp16_kernel).
            _BLOCK = 256
            main_dtype = torch.uint8 if boundary_dtype == 'int8' else torch.float16
            cpu_main_shapes = (layout.gpu_shapes if boundary_storage == "disk"
                               else layout.cpu_shapes)
            ring_main_shapes = layout.gpu_shapes
            cpu_scale_shapes = self._int8_scale_shapes(cpu_main_shapes, _BLOCK)
            ring_scale_shapes = self._int8_scale_shapes(ring_main_shapes, _BLOCK)
            if boundary_storage == "disk":
                store.disk_root, store.disk_files = _create_disk_files(
                    disk_dir, self._boundary_disk_specs_int8(
                        layout.cpu_shapes,
                        self._int8_scale_shapes(layout.cpu_shapes, _BLOCK),
                        main_element_size=torch.empty((), dtype=main_dtype).element_size()))
            cpu_main = cpu_alloc.zeros(
                cpu_main_shapes, dtype=main_dtype, dev='cpu', pin_memory=staging_pinned)
            cpu_scale = cpu_alloc.zeros(
                cpu_scale_shapes, dtype=torch.float32, dev='cpu', pin_memory=staging_pinned)
            store.boundary_cpu = tuple(cpu_main) + tuple(cpu_scale)
            ring_main = gpu_alloc.zeros(
                ring_main_shapes, dtype=main_dtype)
            ring_scale = gpu_alloc.zeros(
                ring_scale_shapes, dtype=torch.float32)
            store.boundary_gpu = tuple(ring_main) + tuple(ring_scale)
            store.boundary_staging = tuple(gpu_alloc.zeros(
                layout.staging_shapes, dtype=torch.float32))
            store.boundary_gpu_full = ()
            store.last_two = cpu_alloc.zeros(
                [last_two_shape],
                dtype=torch.float32,
                dev='cpu',
                pin_memory=staging_pinned,
            )[0]
        else:
            if boundary_storage == "disk":
                store.disk_root, store.disk_files = _create_disk_files(
                    disk_dir, self._boundary_disk_specs(
                        layout.cpu_shapes,
                        element_size=torch.empty((), dtype=_bdry_dtype).element_size()))
                store.boundary_cpu = cpu_alloc.zeros(
                    layout.gpu_shapes,
                    dtype=_bdry_dtype,
                    dev='cpu',
                    pin_memory=staging_pinned,
                )
            else:
                store.boundary_cpu = cpu_alloc.zeros(
                    layout.cpu_shapes,
                    dtype=_bdry_dtype,
                    dev='cpu',
                    pin_memory=staging_pinned,
                )
            # Staging ring must match the persistent buffer dtype.
            store.boundary_gpu = gpu_alloc.zeros(
                layout.gpu_shapes, dtype=_bdry_dtype)
            store.boundary_gpu_full = ()
            store.last_two = cpu_alloc.zeros(
                [last_two_shape],
                dtype=torch.float32,
                dev='cpu',
                pin_memory=staging_pinned,
            )[0]

    def _allocate_device_store(self, store, layout, boundary_dtype, last_two_shape):
        """Fill ``store`` for storage='gpu' without compression: the whole
        record on the device."""
        gpu_alloc = store.gpu_allocator
        _bdry_dtype = self._BOUNDARY_TORCH_DTYPE.get(boundary_dtype, torch.float32)
        store.boundary_cpu = ()
        store.boundary_gpu = ()
        # Boundary storage dtype: FP32 (default) / FP16 / BF16 cast at
        # the storage boundary inside boundary_kernel*_{fp16,bf16}, or
        # INT8 with per-block symmetric quantization (DeepWave-style,
        # see boundarysaver.cu: quantize_int8_kernel).  last_two stays
        # FP32 — it's a wavefield snapshot used to bootstrap backward.
        if boundary_dtype in ('int8', 'fp16'):
            # Scaled storage (int8 / fp16): Python owns a persistent
            # payload main (uint8 or fp16) + FP32 scale tensors so they
            # survive across forward/backward calls (CUDA-side saver is
            # recreated each call and would otherwise lose the data).
            # Layout: list of N main payload tensors followed by N scale
            # FP32 tensors, where N = 4 (2D) or 6 (3D).  Saver detects
            # this pattern via dtype and binds main + scale, and takes
            # the FP32 staging from ``boundary_staging`` (allocated just
            # below).  fp16 shares int8's two-pass flow because a bare
            # fp16 cast flushes values below 2^-24 to zero, wiping the
            # velocity faces of elastic wavefields.
            # Scale shapes preserve the batch dimension so that
            # ``_slice_boundary_buffers`` narrows the same axis as the
            # main tensors.  Spatial dims collapse to n_blocks (shared
            # with the staged path via ``_int8_scale_shapes``).
            #   3D main  (nvar*nt, B, W, Ny_b, Nx_b)
            #     scale  (nvar*nt, B, n_blocks_per_step)
            #   2D main  (nvar, nt, B, W, Nx_b)
            #     scale  (nvar, nt, B, n_blocks_per_step)
            main_dtype = torch.uint8 if boundary_dtype == 'int8' else torch.float16
            main_shapes = layout.gpu_full_shapes
            main_tensors = gpu_alloc.zeros(
                main_shapes, dtype=main_dtype)
            scale_tensors = gpu_alloc.zeros(
                self._int8_scale_shapes(main_shapes), dtype=torch.float32)
            store.boundary_gpu_full = tuple(main_tensors) + tuple(scale_tensors)
            store.boundary_staging = tuple(gpu_alloc.zeros(
                layout.staging_shapes, dtype=torch.float32))
        else:
            store.boundary_gpu_full = gpu_alloc.zeros(
                layout.gpu_full_shapes, dtype=_bdry_dtype)
        # In the store's own allocator, not forward_allocator: a full-mode
        # forward zeroes forward_allocator on every call, which wiped the
        # seed of a boundary-saving backward still pending on this store.
        store.last_two = gpu_alloc.zeros([last_two_shape])[0]

    def _alloc_padded_ring(self, alloc, shapes, dtype):
        """The ring faces with every per-step pitch rounded up to a multiple of
        8 bytes, as views of one flat allocation each: the compressor's pieces
        start on step boundaries and nvCOMP Bitcomp wants them 8-byte aligned.
        The batch, the spatial strides and the batch axis (what
        ``_slice_boundary_buffers`` narrows and the saver reads its per-shot
        geometry from) are unchanged; only the step pitch (3-D ``stride(0)``,
        2-D ``stride(1)``) grows by the pad, which the saver takes from the
        tensor itself.  The pad cells stay zero for the buffer's life."""
        es = torch.empty((), dtype=dtype).element_size()
        lead = 1 if self.ndim == 3 else 2
        out = []
        for shape in shapes:
            shape = tuple(int(d) for d in shape)
            pitch = 1
            for d in shape[lead:]:
                pitch *= d
            pitch_p = -(-pitch * es // 8) * 8 // es
            n_slots = 1
            for d in shape[:lead]:
                n_slots *= d
            flat = alloc.zeros([(n_slots * pitch_p,)], dtype=dtype)[0]
            inner = []
            st = 1
            for d in reversed(shape[lead:]):
                inner.append(st)
                st *= d
            inner.reverse()
            if self.ndim == 3:
                strides = (pitch_p, *inner)
            else:
                strides = (shape[1] * pitch_p, pitch_p, *inner)
            out.append(flat.as_strided(shape, strides))
        return tuple(out)

    def _allocate_compressed_store(self, store, layout, batch, boundary_storage, transfer_interval,
                                   ring_buffers, boundary_dtype, disk_dir, staging_pinned,
                                   compress, compress_budget, last_two_shape):
        """The ring, its scales and the nvCOMP workspace for
        ``BoundarySaving(compress='bitcomp')`` (csrc/.../boundary/nvcomp_shim.cuh,
        runtime.cuh compress_chunk / fetch_compressed_chunk).

        Every storage runs the forward through the GPU ring; at each chunk end
        the ring slot is compressed on the copy stream and the packed bytes land
        in the persistent tier: a device arena (storage='gpu'), a pinned host
        arena ('cpu'), both ``compress_budget`` x the uncompressed ring, or one
        sparse file ('disk').  The saver binds the ring itself as the
        persistent ``boundary_cpu`` faces (it only reads their geometry there;
        the packed bytes never pass through them), followed by the persistent
        FP32 scales of a scaled dtype: full-nt on the device ('gpu'), full-nt
        pinned ('cpu'), ring-sized pinned staging in front of the scale files
        ('disk') -- the scales are 1.5% of an int8 ring and are not compressed.
        """
        from sweep.backend.c import nvcomp as _nvcomp
        assert compress == "bitcomp"
        _nvcomp.ensure_loaded(self.dev)
        cpu_alloc, gpu_alloc = store.cpu_allocator, store.gpu_allocator
        _BLOCK = 256
        nt_saved = layout.nt
        scaled = boundary_dtype in ('int8', 'fp16')
        main_dtype = {'fp32': torch.float32, 'bf16': torch.bfloat16,
                      'fp16': torch.float16, 'int8': torch.uint8}[boundary_dtype]
        es = torch.empty((), dtype=main_dtype).element_size()

        ring_main = self._alloc_padded_ring(gpu_alloc, layout.gpu_shapes, main_dtype)
        store.boundary_gpu = ring_main
        store.boundary_cpu = ring_main
        scale_step_bytes = 0
        if scaled:
            ring_scale = tuple(gpu_alloc.zeros(
                self._int8_scale_shapes(layout.gpu_shapes, _BLOCK), dtype=torch.float32))
            # The scales ride along with each packed chunk (uncompressed) in the
            # arena / file, so the compressed store keeps no persistent scale
            # buffer: the saver's "persistent" scale is the ring itself (its
            # geometry template), exactly as for the payload faces.
            store.boundary_gpu = ring_main + ring_scale
            store.boundary_cpu = ring_main + ring_scale
            store.boundary_staging = tuple(gpu_alloc.zeros(layout.staging_shapes, dtype=torch.float32))
            for t in ring_scale:
                scale_step_bytes += (layout.nvar * t.stride(0) if self.ndim == 3
                                     else layout.nvar * t.stride(1)) * 4
        store.boundary_gpu_full = ()

        # Piece geometry, mirrored from BoundaryRuntime::comp_pieces: one region
        # per face (per field in 2-D) and chunk, split into PIECE-byte pieces.
        piece = _nvcomp.piece_bytes(self.dev)
        R, TI, nvar = ring_buffers, transfer_interval, layout.nvar
        max_pieces = 0
        raw_bytes = 0
        for t in ring_main:
            if self.ndim == 3:
                pitch = t.stride(0)                       # one (step, field) slot
                region = TI * nvar * pitch * es
                max_pieces += -(-region // piece)
                raw_bytes += nt_saved * nvar * pitch * es
            else:
                pitch = t.stride(1)
                region = TI * pitch * es
                max_pieces += nvar * (-(-region // piece))
                raw_bytes += nvar * nt_saved * pitch * es
        # One index row per chunk of the WHOLE record (absolute chunk ids), not
        # of the ring: a segmented ring (nt_saved = its steps) is refilled per
        # segment while the chunk ids keep counting; the arena only has to hold
        # one refill (sized from nt_saved below).  A row is ~1 KB.
        nchunks = max(-(-nt_saved // TI), -(-int(self.nt) // TI))
        nring_chunks = -(-nt_saved // TI)
        scale_chunk = -(-TI * scale_step_bytes // 8) * 8          # one full chunk's scales, 8-aligned
        raw_scales = nring_chunks * scale_chunk                    # what one fill of the ring appends
        maxout = _nvcomp.max_piece_out(es, self.dev)
        cap = max_pieces * maxout
        temp = max(256, _nvcomp.decompress_temp_bytes(max_pieces, self.dev))
        u8 = torch.uint8
        tab = gpu_alloc.zeros([((R + 1) * 6 * max_pieces * 8,)], dtype=u8)[0]
        status = gpu_alloc.zeros([((R + 1) * max_pieces * 4,)], dtype=u8)[0]
        status_host = cpu_alloc.zeros([((R + 1) * max_pieces * 4,)], dtype=u8, dev='cpu', pin_memory=True)[0]
        index_dev = gpu_alloc.zeros([(nchunks * (3 + max_pieces) * 8,)], dtype=u8)[0]
        index_host = cpu_alloc.zeros([(nchunks * (3 + max_pieces) * 8,)], dtype=u8, dev='cpu', pin_memory=True)[0]
        stats_host = cpu_alloc.zeros([(64,)], dtype=u8, dev='cpu', pin_memory=True)[0]
        bound = gpu_alloc.zeros([(R * cap,)], dtype=u8)[0]
        # More pack slots than ring slots: a chunk's landing (which needs its
        # packed size on the host) can then wait for the pack to finish instead
        # of forcing a host sync when the slot is reused (runtime.cuh land_pending).
        n_pack = max(R, 4)
        # a pack slot carries the packed payload (cap) and the chunk's scales
        pack = gpu_alloc.zeros([(n_pack * (cap + scale_chunk),)], dtype=u8)[0]
        temp_t = gpu_alloc.zeros([(temp,)], dtype=u8)[0]
        # What the arena has to hold.  A ring as long as the record (or its
        # tail) is filled once: every chunk stays, the arena holds the record
        # packed.  A ring REFILLED per segment (ModelParallel(segment_steps=K):
        # nt_saved = K + 1 steps, the forward overwrites it) holds parts of at
        # most ceil(nt_saved / TI) + 1 chunks at a time (one partial chunk at
        # each end when a refill starts mid-chunk); the C++ side evicts older
        # ones and allocates circularly, which can waste up to one packed chunk
        # at the wrap.  So the "basis" compress_budget multiplies is that live
        # window plus one chunk, all at TI steps, and compress_budget = 1 /
        # (live ratio) always fits; the budget a run needed is in the report.
        refilled = getattr(self, "_boundary_ring_steps", None) is not None and nt_saved < int(self.nt)
        step_bytes = raw_bytes // nt_saved
        if refilled:
            arena_chunks = nring_chunks + 2
            basis = arena_chunks * TI * step_bytes
        else:
            arena_chunks = nring_chunks
            basis = raw_bytes
        # beyond budget x basis: the scales (not compressed) and the 8-byte
        # rounding of each chunk
        extra = arena_chunks * scale_chunk + 8 * arena_chunks
        if boundary_storage == "disk":
            # one pinned stage per pack slot (payload cap + one chunk's scales):
            # a landing D2H goes to the stage of the pack slot it drains
            persist = cpu_alloc.zeros([(n_pack * (cap + scale_chunk),)], dtype=u8, dev='cpu', pin_memory=True)[0]
            arena_or_file = int(basis + extra)          # sparse: sized as if budget = 1
            store.disk_root, store.disk_files = _create_disk_files(
                disk_dir, [("boundary_packed.bin", arena_or_file)])
        else:
            arena = -(-int(basis * float(compress_budget)) // 8) * 8 + extra
            arena_or_file = int(arena)
            if boundary_storage == "gpu":
                persist = gpu_alloc.zeros([(arena,)], dtype=u8)[0]
            else:
                persist = cpu_alloc.zeros([(arena,)], dtype=u8, dev='cpu', pin_memory=staging_pinned)[0]
        # cfg: 8 int64 words, then one live flag per chunk (runtime.cuh
        # kCfgHeader).  [0] the step ring's length (the C++ side evicts packed
        # chunks the ring has overwritten), [1] arena / file bytes, [2] TI,
        # [3] R, [4] nt, [5] basis, [6] extra, [7] flags (1 refilled ring: one
        # chunk of slack at the wrap; 2 disk) -- the geometry
        # the report needs, so it reads the store alone (ModelParallel keeps the
        # store on its captured tile params, not on this object).  NOT through
        # the allocator: the disk path zeroes the allocators per call, and the
        # live flags must survive a call.  Kept alive by the store.
        cfg = torch.zeros(_COMPRESS_CFG_HEADER + -(-nchunks // 8) * 8, dtype=u8)
        cfg[:_COMPRESS_CFG_HEADER].view(torch.int64)[:8] = torch.tensor(
            [int(nt_saved), int(arena_or_file), int(TI), int(R), int(self.nt), int(basis), int(extra),
             (1 if refilled else 0) | (2 if boundary_storage == "disk" else 0)], dtype=torch.int64)
        store.boundary_compress = (tab, status, status_host, index_dev, index_host, stats_host,
                                   bound, pack, persist, temp_t, cfg)
        # last_two: on the device for the device arena, else on the host as
        # the staged paths keep it.
        if boundary_storage == "gpu":
            store.last_two = gpu_alloc.zeros([last_two_shape])[0]
        else:
            store.last_two = cpu_alloc.zeros(
                [last_two_shape], dtype=torch.float32, dev='cpu', pin_memory=staging_pinned)[0]

    def boundary_compress_report(self):
        """Packed vs uncompressed bytes of the compressed boundary store
        (``BoundarySaving(compress='bitcomp')``), or None without one.  See
        :func:`compress_report`."""
        if not self.boundary_compress:
            return None
        return compress_report(self.boundary_compress, self.boundary_gpu, self.ndim, self.dev)

    @property
    def last_boundary_compress_ratio(self):
        """uncompressed / packed bytes of the fullest set of packed chunks the
        last call kept in the arena at once (``BoundarySaving(compress='bitcomp')``),
        or None before one ran.  For a ring as long as the record that is the
        whole forward; for a ring refilled per segment it is the fullest
        segment.  ``boundary_compress_report()['budget_needed']`` turns it
        into the ``compress_budget`` the run needed."""
        if not self.boundary_compress:
            return None
        return compress_report(self.boundary_compress, self.boundary_gpu, self.ndim, self.dev)["peak_ratio"]

    def __del__(self):
        self._remove_boundary_disk_cache()

    def _aux_slab_len(self, caxis):
        """Slab length of one CPML aux axis (caxis: 0=z, 1=y, 2=x, C order).

        Mirrors SolverContext::aux_slab_formula exactly: per non-cut side
        ``pad + 3*M + 1`` (band + widest adjoint write band + stencil tap
        reach + staggered half cell), a DD cut side carries nothing, an
        all-cut axis keeps one dummy column for clamped reads, and when the
        two slabs meet the axis degenerates to full coverage.  The C++ side
        recomputes this from the same inputs and TORCH_CHECKs the bound
        tensors, so drift between the two is loud.
        """
        M = self.equation.so // 2
        dims = {0: 0, 1: 1, 2: self.ndim - 1}
        n = self.shape_cuda[dims[caxis]]
        pad_i = {0: 0, 1: 2, 2: (2 if self.ndim == 2 else 4)}[caxis]
        cm = getattr(self, "_dd_cut_mask", 0) or 0
        cut_lo, cut_hi = {0: (4, 8), 1: (16, 32), 2: (1, 2)}[caxis]
        lo = 0 if cm & cut_lo else self.pml_pad[pad_i] + 3 * M + 1
        hi = 0 if cm & cut_hi else self.pml_pad[pad_i + 1] + 3 * M + 1
        if lo + hi == 0:
            lo = 1
        if lo + hi >= n:
            return n
        return lo + hi

    def _aux_slab_shape(self, axis_char, lead):
        """[B, 1, ...] shape of one slab-allocated aux slot (lead = [B, 1])."""
        caxis = {"z": 0, "y": 1, "x": 2}[axis_char]
        w = self._aux_slab_len(caxis)
        sp = list(self.shape_cuda)
        sp[{0: 0, 1: 1, 2: self.ndim - 1}[caxis]] = w
        return lead + sp

    def _forward_wavefield_shapes(self):
        """Per-slot forward wavefield shapes: physical slots on the full grid,
        CPML aux slots as per-axis slabs when the equation declares
        ``pml_slot_axes`` (kernels adapt per bound tensor either way)."""
        cuda_layout = self._cuda_layout()
        base = [[self.B, 1, *self.shape_cuda]] * cuda_layout.base_nvar
        axes = getattr(cuda_layout, "pml_slot_axes", None)
        if not axes:
            return base + [[self.B, 1, *self.shape_cuda]] * cuda_layout.pml_nvar
        assert len(axes) == cuda_layout.pml_nvar, "pml_slot_axes/pml_nvar mismatch"
        return base + [self._aux_slab_shape(a, [self.B, 1]) for a in axes]

    def _ensure_wavefield_buffers(self, batch_size, persist_forward_state=False, need_adjoint=True):
        # persist_forward_state: keep the forward propagation-state buffers
        # (u_prev/now/next + psi/zeta, shape [B,1,*spatial]) as persistent,
        # reused-across-calls tensors. True only in save_all (full) mode,
        # whose backward replays from these. BS/ckpt/no-grad use per-call
        # transient state instead (_transient_forward_wavefields) — they are
        # NOT gated here. This is orthogonal to save_all_wavefields, which
        # gates the big (nt,B,*spatial) u_allt history array, not this state.
        current_capacity = self._buffer_capacity_batch
        if (
            current_capacity is not None
            and batch_size <= current_capacity
            and (not persist_forward_state or self.forward_wavefields)
            and (not need_adjoint or self.adjoint_wavefields)
        ):
            return

        if current_capacity is not None and batch_size > current_capacity and not self.allow_growth:
            raise ValueError(
                f"Input batch size {batch_size} exceeds preallocated CUDA buffer capacity {current_capacity}. "
                "Increase B when constructing PropTorch(..., impl='c') or set allow_growth=True."
            )

        target_capacity = batch_size
        if current_capacity is None:
            target_capacity = max(self.B, batch_size)

        self.B = target_capacity
        cuda_layout = self._cuda_layout()
        total_wavefields = cuda_layout.base_nvar + cuda_layout.pml_nvar
        wavefield_shapes = self._forward_wavefield_shapes()
        # The adjoint may need extra double-buffer tensors (fused single-kernel
        # adjoint double-buffers zeta); the forward never does.  Acoustic's
        # fused adjoint stencil-taps psi/zeta, so its aux stays FULL-domain
        # (adjoint_pml_slab=False); elastic memory variables are own-cell only
        # and reuse the forward slab shapes.
        adjoint_wavefields_n = total_wavefields + int(getattr(cuda_layout, "adjoint_extra_nvar", 0))
        state_slots = cuda_layout.backward_state_slots
        if state_slots is not None:
            adjoint_wavefield_shapes = [wavefield_shapes[i] for i in state_slots] + \
                [[self.B, 1, *self.shape_cuda]] * int(cuda_layout.adjoint_extra_nvar)
        elif getattr(cuda_layout, "adjoint_pml_slab", False):
            extra = adjoint_wavefields_n - total_wavefields
            adjoint_wavefield_shapes = list(wavefield_shapes) + \
                [[self.B, 1, *self.shape_cuda]] * extra
        else:
            adjoint_wavefield_shapes = adjoint_wavefields_n * [[self.B, 1, *self.shape_cuda]]
        if batch_size > (current_capacity or 0):
            self.forward_allocator = Allocator(self.dev)
            self.adjoint_allocator = Allocator(self.dev)
            self.forward_wavefields = ()
            self.adjoint_wavefields = ()

        if persist_forward_state and not self.forward_wavefields:
            self.forward_wavefields = self.forward_allocator.zeros(wavefield_shapes)
        if need_adjoint and not self.adjoint_wavefields:
            self.adjoint_wavefields = self.adjoint_allocator.zeros(adjoint_wavefield_shapes)
        self._buffer_capacity_batch = target_capacity
        self._boundary_cache_batch = None
        self._boundary_cache_ring_buffers = None
        self._checkpoint_cache_batch = None

    def _slice_wavefield_buffers(self, batch_size):
        return tuple(t[:batch_size] for t in self.forward_wavefields), tuple(t[:batch_size] for t in self.adjoint_wavefields)

    def _transient_forward_wavefields(self, batch_size):
        """Per-call zeroed forward wavefields for the non-save_all modes
        (boundary saving / checkpoint / no-grad forward).

        All wavefield state is allocated Python-side so ``cuda_layout``
        stays the single layout authority — the C++-internal ``allocate()``
        once missed the psi double-buffer slots and silently re-enabled the
        in-place psi RAW race.  Deliberately transient (not the persistent
        Allocator): propagation scratch with one-call lifetime, exactly like
        the C++ scratch it replaces, so boundary-saving backward peak memory
        is unchanged.
        """
        return tuple(
            torch.zeros([batch_size, 1, *shape[2:]], device=self.dev)
            for shape in self._forward_wavefield_shapes()
        )

    def _record_shape(self, batch_size, receivers, receiver_field_indices):
        """``cuda_layout.record_shape`` at this batch and receiver count, or None."""
        fn = self._cuda_layout().record_shape
        if fn is None:
            return None
        return tuple(int(x) for x in fn(batch_size, int(receivers.shape[1]),
                                         int(receiver_field_indices.numel()), self.nt))

    def _history_shape(self, batch_size):
        """``cuda_layout.save_all_shape`` at this batch, or None."""
        fn = self._cuda_layout().save_all_shape
        return None if fn is None else tuple(int(x) for x in fn(batch_size, self.nt, self.shape_cuda))

    def _bs_replay_shapes(self, batch_size):
        """``cuda_layout.checkpoint_replay_shapes`` at seg = nt for a driver
        whose boundary-saving backward re-runs the forward into it
        (``bs_backward_replays_forward``), else () -- a reconstructing driver
        reads no replay, and binding one held nt padded grids per backward."""
        layout = self._cuda_layout()
        fn = layout.checkpoint_replay_shapes
        if not layout.bs_backward_replays_forward or fn is None:
            return ()
        return tuple(tuple(int(x) for x in shape)
                     for shape in fn(batch_size, self.nt, self.shape_cuda, self.nt, "bs"))

    def _forward_state_shapes(self, batch_size, mode, max_segment=None):
        """Shapes of the forward state the backward rebuilds, handed over as
        ``forward_wavefields``: in bs mode ``cuda_layout.reconstruction_nvar``
        padded grids; in the checkpoint modes the replay state set -- the
        forward slot list (slab-shaped CPML aux and the psi double-buffer
        shadows included: the replay runs the forward kernel, which reads psi
        at neighbouring cells and so must not update it in place), or
        ``checkpoint_state_nvar`` when declared -- repeated once per recursion
        level for a bisecting driver."""
        layout = self._cuda_layout()
        if mode == "bs":
            n = int(layout.reconstruction_nvar)
            return tuple((batch_size, 1, *self.shape_cuda) for _ in range(n))
        if mode not in ("ckpt", "recursive"):
            return ()
        shapes = [(batch_size, 1, *s[2:]) for s in self._forward_wavefield_shapes()]
        if layout.backward_state_slots is not None:
            shapes = [shapes[i] for i in layout.backward_state_slots]
        elif layout.checkpoint_state_nvar is not None:
            shapes = shapes[:int(layout.checkpoint_state_nvar)]
        elif layout.slots is not None:
            forward_slots = [slot for slot in layout.slots.slots if not slot.adjoint_only]
            assert len(forward_slots) == len(shapes), "slot table / forward shapes mismatch"
            keep_dbuf = bool(getattr(layout, "checkpoint_replay_psi_dbuf", False))
            shapes = [sh for slot, sh in zip(forward_slots, shapes) if slot.role != "dbuf" or keep_dbuf]
        sets = 1
        if mode == "recursive" and layout.recursive_state_depth:
            sets += _recursive_scratch_depth(int(max_segment))
        return tuple(shapes) * sets

    def _derived_model_count(self, mode):
        """``cuda_layout.derived_model_nvar`` for one call: an int, or ``fn(mode)``
        for a driver that derives its coefficients only in some modes (``mode`` is
        "forward", or the backward's memory mode "full"/"bs"/"ckpt"/"recursive")."""
        n = self._cuda_layout().derived_model_nvar
        return int(n(mode)) if callable(n) else int(n)

    def _transient_forward_workspace(self, batch_size):
        """Per-call scratch for the compiled forward, ``cuda_layout.forward_workspace_nvar``
        padded grids per shot.

        Transient for the same reason as the wavefields above: the forward's
        scratch is dead once the forward returns, so a persistent pool would
        sit idle at the backward's peak. One-call lifetime is exactly what the
        C++-side ``zeros_like`` it replaces had, so the bytes and the zero-fill
        per call are unchanged; what moves is only who allocates.
        """
        layout = self._cuda_layout()
        if layout.forward_workspace_shapes is not None:
            # shape-declared scratch is uninitialised: the driver writes every
            # cell before it reads (complex spectra, a cuFFT work area)
            return tuple(torch.empty([int(x) for x in shape], device=self.dev)
                         for shape in layout.forward_workspace_shapes(batch_size, self.shape_cuda))
        n = int(layout.forward_workspace_nvar)
        return tuple(
            torch.zeros([batch_size, 1, *self.shape_cuda], device=self.dev)
            for _ in range(n)
        )

    def _ensure_adjoint_workspace_buffers(self, batch_size, mode):
        cuda_layout = self._cuda_layout()
        workspace_nvar = int(cuda_layout.backward_workspace_nvar)
        custom_shapes_fn = cuda_layout.backward_workspace_shapes
        has_custom_shapes = callable(custom_shapes_fn)
        if workspace_nvar <= 0 and not has_custom_shapes:
            self.adjoint_workspace = ()
            self._workspace_cache_batch = batch_size
            self._workspace_cache_nt = self.nt
            return

        if has_custom_shapes:
            workspace_shapes = custom_shapes_fn(self.B, self.nt, self.shape_cuda, mode)
        else:
            workspace_shapes = workspace_nvar * [[self.B, 1, *self.shape_cuda]]
        # The slot list itself is part of the key: it can change per call with
        # the same mode (AcousticBorn: vp's RWI gradient adds slots).
        shapes_key = tuple(tuple(int(x) for x in s) for s in workspace_shapes)
        if (
            self._workspace_cache_batch is not None
            and batch_size <= self._workspace_cache_batch
            and self._workspace_cache_nt == self.nt
            and self._workspace_cache_mode == mode
            and getattr(self, "_workspace_cache_shapes", None) == shapes_key
        ):
            return

        self.workspace_allocator = Allocator(self.dev)
        self.adjoint_workspace = self.workspace_allocator.zeros(workspace_shapes)
        self._workspace_cache_batch = self.B
        self._workspace_cache_nt = self.nt
        self._workspace_cache_mode = mode
        self._workspace_cache_shapes = shapes_key

    def _slice_adjoint_workspace_buffers(self, batch_size):
        """The pool at this call's batch. A slot's leading axis is the batch
        (``[B, 1, *grid]``, or ``[B, 1, *grid, 2]`` for a complex spectrum);
        a flat one-dimensional slot (a cuFFT work area) has no batch axis and
        is handed over whole."""
        if not self.adjoint_workspace:
            return ()
        return tuple(t[:batch_size] if t.dim() > 1 else t for t in self.adjoint_workspace)

    def _boundary_nvar_key(self):
        """(saved boundary fields, last_two fields) of this call's layout."""
        layout = self._cuda_layout()
        return (int(layout.resolved_boundary_save_nvar()),
                int(layout.resolved_last_two_storage_nvar()))

    def _slice_last_two(self, batch_size):
        return self.last_two[:, :, :batch_size]

    def _slice_boundary_buffers(self, tensors, batch_size):
        if not tensors:
            return ()

        batch_dim = 1 if self.ndim == 3 else 2
        return tuple(t.narrow(batch_dim, 0, batch_size) for t in tensors)

    def _ensure_checkpoint_buffers(self, checkpoint_interval=None, checkpoint_count=None, batch_size=None,
                                  max_segment=None, mode=None, private=False):
        """Make sure this call's checkpoint snapshots and replay buffers exist;
        return ``(checkpoints, checkpoint_replay)`` for the call.

        ``private=True`` is a forward whose persistent snapshots are leased to a
        backward still pending (see ``_BufferLease``): it gets snapshots of its
        own, freed with its graph, and leaves the propagator untouched. The
        replay buffers are backward-only scratch -- written before they are
        read, never re-zeroed -- and backwards run one at a time, so a private
        call shares the persistent ones whenever the shapes agree.
        """
        if not self.use_ckpt or (self.backward_ckpt_func is None and self.backward_recursive_ckpt_func is None):
            return (), ()

        if checkpoint_count is not None:
            n_checkpoints = int(checkpoint_count)
        else:
            n_checkpoints = max(1, (self.nt + checkpoint_interval - 1) // checkpoint_interval)

        # Allocate the checkpoint buffer at the *active* batch size for this
        # call, not at the cached ``self.B`` capacity.  The batch dimension
        # is dim 1 of the buffer, so ``t[:, :active]`` would be a
        # non-contiguous view when ``active < B`` — and the CUDA checkpoint
        # kernels require contiguous storage.  Allocating at the exact
        # active size lets ``_slice_checkpoint_buffers`` return the tensor
        # as-is (always contiguous).
        active_batch = int(batch_size) if batch_size is not None else int(self.B)

        checkpoint_storage = self.ckpt_storage
        checkpoint_pinned = self.ckpt_pinned_memory if checkpoint_storage == "cpu" else False

        if (
            not private
            and self._checkpoint_cache_batch == active_batch
            and self._checkpoint_cache_interval == checkpoint_interval
            and self._checkpoint_cache_count == n_checkpoints
            and self._checkpoint_cache_nt == self.nt
            and self._checkpoint_cache_storage == checkpoint_storage
            and self._checkpoint_cache_pinned == checkpoint_pinned
            and self._checkpoint_cache_segment == max_segment
            and self._checkpoint_cache_mode == mode
        ):
            return self._slice_checkpoint_buffers(active_batch), tuple(self.checkpoint_replay)

        cuda_layout = self._cuda_layout()
        num_checkpoint_tensors = int(cuda_layout.resolved_checkpoint_nvar())
        ckpt_axes = getattr(cuda_layout, "checkpoint_slot_axes", None)
        if ckpt_axes:
            # Per-slot shapes: physical slots on the full grid, CPML aux
            # slots as per-axis slabs (mirrors the C++ checkpoint_tensors()
            # slot order for this equation).
            assert len(ckpt_axes) == num_checkpoint_tensors, \
                "checkpoint_slot_axes/checkpoint_nvar mismatch"
            checkpoint_shapes = [
                [n_checkpoints, active_batch, 1, *self.shape_cuda] if a is None
                else self._aux_slab_shape(a, [n_checkpoints, active_batch, 1])
                for a in ckpt_axes
            ]
        else:
            checkpoint_shapes = (
                num_checkpoint_tensors
                * [[n_checkpoints, active_batch, 1, *self.shape_cuda]]
            )
        checkpoint_device = "cpu" if checkpoint_storage == "cpu" else self.dev
        allocator = Allocator(checkpoint_device)
        checkpoints = tuple(
            allocator.zeros(
                checkpoint_shapes,
                dtype=torch.float32,
                dev=checkpoint_device,
                pin_memory=checkpoint_pinned,
            )
        )
        # The replay buffers live next to the snapshots: the same backward
        # holds both at its peak, so keeping them costs no more than the
        # per-call allocation they replace. Compute-side only; never re-zeroed.
        replay_shapes = cuda_layout.checkpoint_replay_shapes
        replay_shapes = ([tuple(int(x) for x in s) for s in
                          replay_shapes(active_batch, self.nt, self.shape_cuda, int(max_segment), mode)]
                         if replay_shapes is not None else [])
        if private:
            if [tuple(t.shape) for t in self.checkpoint_replay] == replay_shapes:
                return checkpoints, tuple(self.checkpoint_replay)
            return checkpoints, tuple(Allocator(self.dev).zeros([list(s) for s in replay_shapes]))
        self.checkpoint_allocator = allocator
        self.checkpoints = checkpoints
        self.checkpoint_replay = tuple(Allocator(self.dev).zeros([list(s) for s in replay_shapes]))
        self._checkpoint_cache_batch = active_batch
        self._checkpoint_cache_interval = checkpoint_interval
        self._checkpoint_cache_count = n_checkpoints
        self._checkpoint_cache_nt = self.nt
        self._checkpoint_cache_storage = checkpoint_storage
        self._checkpoint_cache_pinned = checkpoint_pinned
        self._checkpoint_cache_segment = max_segment
        self._checkpoint_cache_mode = mode
        return self._slice_checkpoint_buffers(active_batch), tuple(self.checkpoint_replay)

    def _slice_checkpoint_buffers(self, batch_size):
        # Checkpoints are allocated at the active batch size in
        # ``_ensure_checkpoint_buffers``, so no slicing is required.  Kept
        # as a stable callsite so the existing forward() flow doesn't
        # need restructuring.
        if not self.checkpoints:
            return ()
        return tuple(self.checkpoints)

    def _model_to_cuda_batch(self, m, batch_size):
        """Shape a padded model tensor to the CUDA batch layout ``(B, 1, *spatial)``.

        Two input forms are accepted:

        * **shared** — ``m.ndim == self.ndim`` (e.g. ``(nz, nx)`` in 2-D): the
          model is broadcast across the shot batch by repeating it
          ``batch_size`` times.  PyTorch autograd therefore *sums* the per-shot
          CUDA model gradient back into one shared-model gradient — the
          historical ``impl='c'`` behaviour, preserved bit-for-bit.
        * **per-shot** — ``m.ndim == self.ndim + 1`` (e.g. ``(B, nz, nx)`` in
          2-D): shot ``b`` propagates in ``m[b]``.  A singleton channel axis is
          inserted with **no** repeat, so the compiled kernels' per-batch model
          stride reads each shot's own model and autograd keeps the gradient
          per-shot ``(B, *spatial)``.  Only enabled for equations that advertise
          ``supports_batched_models`` (currently the 2-D Acoustic and Elastic
          solvers); every other equation keeps erroring on a batched model
          rather than silently mis-striding it.
        """
        if m.ndim == self.ndim:
            # Shared model — broadcast across the batch.  Kept identical to the
            # original expression so the shared-model path stays bit-exact.
            return m[None, None, ...].repeat(batch_size, *([1] * (m.ndim + 1)))
        if m.ndim == self.ndim + 1:
            if not (self.ndim == 2 and getattr(self.equation, "supports_batched_models", False)):
                raise NotImplementedError(
                    "Per-shot batched velocity models (a leading batch dim) are "
                    "only supported by 2-D impl='c' solvers whose kernels stride "
                    "the model per batch index (currently Acoustic and Elastic); "
                    f"got a {m.ndim}-D model for {type(self.equation).__name__} "
                    f"(ndim={self.ndim}). Pass a single shared {self.ndim}-D "
                    "model broadcast across the batch instead."
                )
            if m.shape[0] != batch_size:
                raise ValueError(
                    f"Per-shot model batch ({int(m.shape[0])}) must equal the "
                    f"shot batch size ({int(batch_size)}); provide exactly one "
                    "model per shot as (B, nz, nx)."
                )
            # Per-shot model: (B, *spatial) -> (B, 1, *spatial).  No repeat, so
            # the CUDA per-batch gradient flows back per-shot.
            return m[:, None, ...]
        raise ValueError(
            f"Model tensor has {m.ndim} dims; expected {self.ndim} for a shared "
            f"model or {self.ndim + 1} for a per-shot batched (B, ...) model."
        )

    @_dynamo_disable
    def _merge_legacy_call_kwargs(self, kwargs, boundary_saving_config):
        """Fold the per-call legacy boundary keywords into the config dict.

        The per-CALL twin of ``core.arguments.merge_legacy_boundary_kwargs``
        (which handles the constructor): same merge direction -- an explicit
        config wins over a loose keyword -- plus ``boundary_ring_buffers``,
        which only exists as a call-time knob. (forward() and the since-removed
        rtm() carried byte-identical copies of this block.)
        """
        legacy_override = {}
        for old_key, new_key in _LEGACY_CALL_BOUNDARY_KEYS.items():
            if old_key in kwargs:
                warn_deprecated_spelling(
                    f"the {old_key}= keyword of forward()",
                    f"memory=BoundarySaving({new_key}=...) on the propagator")
        if "transfer_interval" in kwargs:
            legacy_override["transfer_interval"] = kwargs.pop("transfer_interval")
        if "boundary_on_cpu" in kwargs:
            legacy_override["storage"] = "cpu" if kwargs.pop("boundary_on_cpu") else "gpu"
        if "use_pinned_memory" in kwargs:
            legacy_override["pinned_memory"] = kwargs.pop("use_pinned_memory")
        if "boundary_ring_buffers" in kwargs:
            legacy_override["ring_buffers"] = kwargs.pop("boundary_ring_buffers")
        if "boundary_disk_async_read" in kwargs:
            legacy_override["disk_async_read"] = kwargs.pop("boundary_disk_async_read")
        if boundary_saving_config is None and legacy_override:
            return legacy_override
        if legacy_override:
            return {**legacy_override, **boundary_saving_config}
        return boundary_saving_config

    def _prepare_runtime_geometry(self, kwargs, sources, receivers):
        """Grow the PML profiles to the runtime grid and shift coords onto it.

        Returns ``(M, padding, sources, receivers)`` -- the copies, shifted.
        Shift each physical (x,[y,]z) coord by its axis' LOW-side pad + M.
        Per-edge aware (a free-surface face has 0 pad, so e.g. a top free
        surface shifts z by only M) and DD-aware for free: ``self.pad`` already
        carries the cut faces, so coords land in the right runtime cell on a
        compact-padded tile. For the top-only / no-FS single-domain defaults
        this reproduces the old ``base_shift`` (x/y) + ``M`` (z) behaviour
        bit-for-bit. Integer arithmetic throughout.
        """
        M = self.equation.so // 2
        padding = [p + M for p in self.padding]
        kwargs["shape"] = [p + 2 * M for p in self.shape]
        self.init_abc(**kwargs)

        sources = sources.copy()
        receivers = receivers.copy()
        coord_offset = self._runtime_coord_offset()   # (x, [y,] z) order
        for _i in range(self.ndim):
            sources[..., _i] += coord_offset[_i]
            receivers[..., _i] += coord_offset[_i]
        return M, padding, sources, receivers

    def forward(self, wavelet, sources, receivers, models=None, adj=False, return_wavefield=False, use_boundary_saving=None, boundary_saving_config=None, **kwargs):
        """Forward pass of the wave equation.

        Accepted input shapes (see :meth:`PropBase._normalize_io`):

        - ``wavelet=(nt,)`` + ``sources=(nshots, ndim)`` — shared wavelet, one
          point source per shot.
        - ``wavelet=(nshots, nt)`` + ``sources=(nshots, ndim)`` — per-shot
          wavelet, one point source per shot.
        - ``wavelet=(nt,)`` or ``(nsrc, nt)`` + ``sources=(1, nsrc, ndim)`` —
          source encoding (one super-shot, ``nsrc`` superposed point sources).

        ``receivers`` must always be ``(B, nrec, ndim)``; pre-broadcast a
        shared receiver array to per-shot form.

        Args:
            wavelet: Source wavelet (numpy or torch).
            sources: Source coordinates.
            receivers: Receiver coordinates.
            models: List of model parameters, float32 ``torch.Tensor``; any
                other dtype is a ``TypeError`` (the kernels compute in float32).
        """
        from sweep.initial_state import refuse_state_keys
        refuse_state_keys(
            kwargs, "impl='c'",
            "the compiled drivers start from zero, and their backward has no adjoint of the "
            "initial state yet")

        boundary_saving_config = self._merge_legacy_call_kwargs(
            kwargs, boundary_saving_config)

        mode, batch_size, nsrc_per_shot, _, _ = self._normalize_io(
            wavelet, sources, receivers
        )

        boundary = self._resolve_boundary_call(
            boundary_saving_config, use_boundary_saving, wavelet.shape[-1])
        if self.use_ckpt and self.ckpt_mode not in {"chunk", "recursive"}:
            raise ValueError(f"Unsupported ckpt_mode '{self.ckpt_mode}'. Expected 'chunk' or 'recursive'.")
        M, padding, sources, receivers = self._prepare_runtime_geometry(
            kwargs, sources, receivers)
        (wavelet, sources, receivers, source_field_indices,
         receiver_field_indices) = self._canonicalize_call_inputs(
            mode, batch_size, nsrc_per_shot, wavelet, sources, receivers)

        # Get the model parameters
        models = list(models if models is not None else self.parameters())
        _require_float32_models(models, self.model_names)
        # Called from forward() itself, not from a helper: its stacklevel=3
        # attributes the warning to forward()'s caller.
        self._warn_pml_reference_velocity(models, kwargs)
        unpadded_models = models
        models, coes_list = self._prepare_call_models(models, padding, M, batch_size)

        plan = self._resolve_call_plan(
            boundary, wavelet, models, unpadded_models, batch_size)
        buffers = self._allocate_call_buffers(plan)
        params = self._build_call_params(
            plan, buffers, sources, receivers, source_field_indices,
            receiver_field_indices, coes_list, M, padding)
        # Non-differentiable arguments travel as one object; only the wavelet
        # and the models stay positional, because those are the two autograd
        # must see to return gradients for them.
        syn = Wrapper.apply(params, wavelet, *models)
        if plan.needs_store and not buffers.private_store:
            # Claimed only now that the forward has run: one that raised leaves
            # no backward behind, and its traceback -- which a notebook keeps,
            # and with it this frame's ``buffers.lease`` -- must not hold the
            # store, or every later call would pay for a private one on top of it.
            self._store_lease = weakref.ref(buffers.lease)
        return syn

    def _resolve_boundary_call(self, boundary_saving_config, use_boundary_saving, nt):
        """Resolve this call's boundary-saving configuration into a
        ``_BoundaryCall``.

        Sets ``self.nt`` -- the buffer cache keys and the shape helpers read
        it -- between the compression check and the tail check, where
        ``forward()`` always set it.
        """
        boundary_cfg = self.resolve_boundary_saving_config(
            override=boundary_saving_config,
            use_boundary_saving=use_boundary_saving,
        )
        use_boundary_saving = boundary_cfg["enabled"]
        boundary_compress = boundary_cfg.get("compress") or None
        if boundary_compress is not None and not self._cuda_layout().supports_boundary_compress:
            raise NotImplementedError(
                f"compress: the {type(self.equation).__name__} impl='c' driver does not "
                "implement boundary compression (cuda_layout.supports_boundary_compress).")

        self.nt = nt

        # Boundary tail truncation (steady-state / frequency-selection FWI):
        # save + back-propagate only the last ``tail_steps`` boundary steps.
        # See BoundaryOptions.tail_steps for the validity argument.
        boundary_tail_steps = boundary_cfg.get("tail_steps") or 0
        if boundary_tail_steps:
            if not use_boundary_saving:
                raise ValueError(
                    "boundary_saving_config['tail_steps'] requires boundary "
                    "saving to be enabled.")
            if not self._cuda_layout().supports_boundary_tail_steps:
                raise NotImplementedError(
                    f"tail_steps: the {type(self.equation).__name__} impl='c' "
                    "backend does not implement the truncated boundary "
                    "backward (cuda_layout.supports_boundary_tail_steps).")
            boundary_tail_steps = int(boundary_tail_steps)
        nt_saved = min(self.nt, boundary_tail_steps) if boundary_tail_steps else self.nt
        return _BoundaryCall(
            enabled=use_boundary_saving,
            storage=boundary_cfg["storage"],
            transfer_interval=boundary_cfg["transfer_interval"],
            ring_buffers=boundary_cfg["ring_buffers"],
            pinned_memory=boundary_cfg["pinned_memory"],
            disk_dir=boundary_cfg.get("disk_dir"),
            disk_async_read=boundary_cfg["disk_async_read"],
            compress=boundary_compress,
            compress_budget=float(boundary_cfg.get("compress_budget", BOUNDARY_DEFAULTS.compress_budget)),
            storage_dtype=boundary_cfg.get("storage_dtype"),
            tail_steps=boundary_tail_steps,
            nt_saved=nt_saved,
        )

    def _canonicalize_call_inputs(self, mode, batch_size, nsrc_per_shot, wavelet, sources, receivers):
        """Device tensors in the layout the compiled entry reads.

        Returns ``(wavelet, sources, receivers, source_field_indices,
        receiver_field_indices)``.
        """
        # Canonicalize wavelet/sources to (B, nsrc_per_shot, nt) / (B, nsrc_per_shot, ndim).
        # `mode` was validated by _normalize_io above.
        if isinstance(wavelet, torch.Tensor):
            wavelet = wavelet.to(self.dev, dtype=torch.float32)
        else:
            wavelet = torch.from_numpy(wavelet).to(self.dev).float()
        if mode == 'A1':
            wavelet = wavelet[None, None, :].repeat(batch_size, 1, 1)
        elif mode == 'A2':
            wavelet = wavelet[:, None, :]
        elif mode == 'A3':
            pass  # (B, nsrc, nt) already
        else:  # mode == 'B'
            if wavelet.ndim == 1:
                wavelet = wavelet[None, None, :].repeat(1, nsrc_per_shot, 1)
            else:  # (nsrc, nt)
                wavelet = wavelet[None, :, :]

        sources = torch.from_numpy(sources).to(self.dev).int()
        if mode in ('A1', 'A2'):
            sources = sources[:, None, :]
        # modes 'A3' / 'B': already (B, nsrc, ndim)
        receivers = torch.from_numpy(receivers).to(self.dev).int()
        source_field_indices = self._field_indices_tensor(self.source_type, is_source=True)
        receiver_field_indices = self._field_indices_tensor(self.receiver_type, is_source=False)
        return wavelet, sources, receivers, source_field_indices, receiver_field_indices

    def _prepare_call_models(self, models, padding, M, batch_size):
        """Pad the models to the runtime grid and batch them for the kernels.

        Returns ``(models, (lap_coes, grad_coes))``; keeps the padded,
        unbatched models on ``self.models_padded``.
        """
        models = [EdgePadding.apply(para, padding) for para in models]
        self.models_padded = models

        lap_coes, grad_coes = self._build_fd_coefficients(M)

        models = [self._model_to_cuda_batch(m, batch_size) for m in self.models_padded]
        if getattr(self.equation, "prepare_models_for_c", False):
            # prepare_models_c: an equation whose compiled models differ from
            # the eager ones (ViscoAcoustic adds G for the exponent gradient).
            prepare = (getattr(self.equation, "prepare_models_c", None)
                       or getattr(self.equation, "prepare_models", None))
            if not callable(prepare):
                raise AttributeError(
                    f"{type(self.equation).__name__} sets prepare_models_for_c=True "
                    "but does not define prepare_models()."
                )
            models = list(prepare(models))
        return models, (lap_coes, grad_coes)

    def _resolve_call_plan(self, boundary, wavelet, models, unpadded_models, batch_size):
        """Decide how this call runs, before any buffer is sized: whether a
        backward follows, which gradient-memory mode it uses and the
        checkpoint steps.

        ``wavelet`` and ``models`` are the canonicalised inputs
        ``Wrapper.apply`` receives. Refuses what the compiled backward cannot
        return. State left on ``self``: ``_model_grad_mask`` (picks the layout
        of equations that declare ``cuda_layout_for_grads``; every buffer
        below is sized from it) and the illumination / ADCIG outputs, reset
        for this call.
        """
        use_boundary_saving = boundary.enabled
        # Will this call run a backward? Decided HERE, before Wrapper.apply, and
        # handed to Wrapper.forward (CompiledCallParams.requires_backward):
        # requires_grad is a tensor property, blind to grad mode, and a per-shot
        # wavelet is a view of the caller's tensor (wavelet[:, None, :]), which
        # keeps requires_grad=True under torch.no_grad(). Inside the Function
        # neither that flag nor ctx.needs_input_grad sees the outer no_grad, so
        # a no_grad call with such a wavelet saved the boundary ring or the whole
        # history, allocated the adjoint fields, and was refused what only a
        # backward needs. Autograd records the call exactly when grad mode is on
        # and an input requires grad; so does this.
        grad_enabled = torch.is_grad_enabled()
        # Which models need a gradient picks this call's layout for equations that
        # declare cuda_layout_for_grads (see _cuda_layout); set before the buffers
        # below are sized from it.
        self._model_grad_mask = tuple(grad_enabled and bool(m.requires_grad) for m in models)
        requires_model_grad = any(self._model_grad_mask)
        requires_wavelet_grad = bool(grad_enabled and wavelet.requires_grad)
        requires_backward = bool(requires_model_grad or requires_wavelet_grad)
        # An equation whose compiled backward returns only some of the
        # gradients refuses the rest here, before anything runs (a silently
        # missing gradient is the failure mode this guards).
        refuse = getattr(self.equation, "c_refuse_grads", None)
        if callable(refuse) and requires_backward:
            refuse(bool(requires_wavelet_grad), self._model_grad_mask,
                   boundary_saving=bool(use_boundary_saving),
                   boundary_dtype=(_resolve_boundary_dtype(boundary.storage_dtype)
                                   if use_boundary_saving else None),
                   checkpoint=bool(self.use_ckpt))
        # So does every backward without a written wavelet slot (the elastic,
        # DAS and first-order VTI families have none): the wavelet's grad would
        # otherwise come back None without a word.
        if requires_wavelet_grad:
            layout = self._cuda_layout()
            if not (layout.grads_out_has_wavelet and layout.grads_out_wavelet_written):
                raise NotImplementedError(
                    f"impl='c' {type(self.equation).__name__} does not return the wavelet gradient "
                    "(its compiled backward returns the model gradients only). Detach the wavelet, "
                    "or use impl='eager', whose autograd returns every gradient.")
        if requires_backward and self.compute_illumination:
            self.source_illumination = torch.zeros_like(unpadded_models[0])
            self.receiver_illumination = torch.zeros_like(unpadded_models[0])
        else:
            self.source_illumination = None
            self.receiver_illumination = None
        if requires_backward and self.compute_adcig:
            nlag = 2 * int(self.adcig_max_lag) + 1
            self.adcig = torch.zeros(
                (nlag, *unpadded_models[0].shape),
                dtype=unpadded_models[0].dtype,
                device=unpadded_models[0].device,
            )
        else:
            self.adcig = None
        use_checkpoint = bool(self.use_ckpt and requires_backward)
        validate_memory_strategy(use_checkpoint, use_boundary_saving,
                                 boundary.tail_steps)
        if not requires_backward:
            use_boundary_saving = False
        self._guard_boundary_saving_topography(use_boundary_saving and requires_backward)
        use_recursive_checkpoint = bool(
            use_checkpoint and self.ckpt_mode == "recursive" and self.backward_recursive_ckpt_func is not None
        )
        checkpoint_on_cpu = bool(use_checkpoint and self.ckpt_storage == "cpu")
        save_all_wavefields = bool(requires_backward and not use_boundary_saving and not use_checkpoint)
        # The memory mode this backward will run in, in the backward's own
        # precedence (checkpointing beats boundary saving).
        workspace_mode = None
        if requires_backward:
            workspace_mode = ("recursive" if use_recursive_checkpoint else "ckpt" if use_checkpoint
                              else "bs" if use_boundary_saving else "full")
        needs_store = bool(requires_backward and (use_boundary_saving or use_checkpoint))
        checkpoint_steps = torch.empty(0, dtype=torch.int32)
        max_segment = None
        if use_checkpoint:
            if use_recursive_checkpoint:
                checkpoint_steps = self._build_recursive_checkpoint_steps(self.nt, self.ckpt_num)
                max_segment = self._longest_segment(checkpoint_steps)
            elif self.backward_ckpt_func is not None:
                max_segment = self.ckpt_chunks
        return _CallPlan(
            batch_size=batch_size,
            boundary=boundary,
            requires_backward=requires_backward,
            use_boundary_saving=use_boundary_saving,
            use_checkpoint=use_checkpoint,
            use_recursive_checkpoint=use_recursive_checkpoint,
            checkpoint_on_cpu=checkpoint_on_cpu,
            save_all_wavefields=save_all_wavefields,
            workspace_mode=workspace_mode,
            needs_store=needs_store,
            checkpoint_steps=checkpoint_steps,
            max_segment=max_segment,
        )

    def _allocate_call_buffers(self, plan):
        """Size, zero and narrow to this batch every buffer the call binds.

        The persistent buffers live on ``self`` (grown or re-made when their
        cache key changes); a call that saves for a backward while an earlier
        backward is still pending on the persistent store gets a private one.
        """
        batch_size = plan.batch_size
        requires_backward = plan.requires_backward
        use_boundary_saving = plan.use_boundary_saving
        use_checkpoint = plan.use_checkpoint
        use_recursive_checkpoint = plan.use_recursive_checkpoint
        workspace_mode = plan.workspace_mode
        needs_store = plan.needs_store
        checkpoint_steps = plan.checkpoint_steps
        max_segment = plan.max_segment
        boundary = plan.boundary
        boundary_on_cpu = boundary.on_cpu
        boundary_on_disk = boundary.on_disk
        boundary_staged = boundary.staged
        save_all_wavefields = plan.save_all_wavefields
        self._ensure_wavefield_buffers(batch_size, persist_forward_state=save_all_wavefields, need_adjoint=requires_backward)
        # Same condition as the adjoint wavefields on the line above: the
        # workspace is read by the backward only, so a forward-only call must
        # not pay for it. Unconditional, this allocated Elastic's 8 (Elastic3D's
        # 18) padded grids on the first call of a propagator that would never run
        # a backward, and zeroed them on every call after.
        derived_model_nvar_backward = 0
        forward_state_shapes = ()
        bs_replay_shapes = ()
        if requires_backward:
            self._ensure_adjoint_workspace_buffers(batch_size, workspace_mode)
            derived_model_nvar_backward = self._derived_model_count(workspace_mode)
        # The boundary / checkpoint storage the backward reads back lives on the
        # propagator. While a backward is still pending on it (its lease is
        # alive, see _BufferLease) a call that saves for a backward must not
        # write there: it gets storage of its own, freed with its graph, and
        # leaves the persistent storage alone. Otherwise it takes the lease
        # once its forward has run (in forward()). A call that saves nothing
        # binds no storage at all.
        lease = _BufferLease() if needs_store else None
        private_store = needs_store and self._store_lease is not None and self._store_lease() is not None
        checkpoint_buffers, checkpoint_replay = (), ()
        if use_checkpoint:
            if use_recursive_checkpoint:
                checkpoint_buffers, checkpoint_replay = self._ensure_checkpoint_buffers(
                    checkpoint_count=int(checkpoint_steps.numel()), batch_size=batch_size,
                    max_segment=max_segment, mode="recursive", private=private_store)
            elif self.backward_ckpt_func is not None:
                checkpoint_buffers, checkpoint_replay = self._ensure_checkpoint_buffers(
                    checkpoint_interval=self.ckpt_chunks, batch_size=batch_size,
                    max_segment=max_segment, mode="ckpt", private=private_store)
        if requires_backward:
            forward_state_shapes = self._forward_state_shapes(batch_size, workspace_mode, max_segment)
            if workspace_mode == "bs":
                bs_replay_shapes = self._bs_replay_shapes(batch_size)
        forward_wavefields, adjoint_wavefields = self._slice_wavefield_buffers(batch_size)
        if not forward_wavefields:
            forward_wavefields = self._transient_forward_wavefields(batch_size)
        forward_workspace = self._transient_forward_workspace(batch_size)
        adjoint_workspace = self._slice_adjoint_workspace_buffers(batch_size)

        if self.forward_wavefields:
            self.forward_allocator.zero_()
        if self.adjoint_wavefields:
            self.adjoint_allocator.zero_()
        if adjoint_workspace:
            self.workspace_allocator.zero_()
        if checkpoint_buffers and not private_store:
            self.checkpoint_allocator.zero_()
        # The boundary store this call saves into: none when it saves nothing
        # (what a fresh propagator's first no-grad call binds, so the driver
        # never needs one), a fresh private one while the persistent store is
        # leased, else the persistent one. Only a call that saves zeroes it --
        # a no-grad call zeroing the disk path's host staging and last_two
        # broke the backward still pending on them.
        boundary_cpu, boundary_gpu, boundary_staging, boundary_disk_files = (), (), (), ()
        boundary_compress_bufs = ()
        last_two = torch.empty(0, device=self.dev)
        if use_boundary_saving and private_store:
            # Fresh zeros at exactly this batch: nothing to zero or narrow.
            store = self._allocate_boundary_store(batch_size, boundary)
            if store.disk_root is not None:
                weakref.finalize(lease, shutil.rmtree, store.disk_root, True)
            boundary_cpu = store.boundary_cpu
            boundary_gpu = store.boundary_gpu if boundary_staged else store.boundary_gpu_full
            boundary_staging = store.boundary_staging
            boundary_compress_bufs = store.boundary_compress
            last_two = store.last_two
            boundary_disk_files = store.disk_files
        elif use_boundary_saving:
            self._ensure_boundary_buffers(boundary)
            if boundary_on_disk:
                self.boundary_cpu_allocator.zero_()
                self.boundary_gpu_allocator.zero_()
            elif not boundary_on_cpu:
                for t in self.boundary_gpu_full:
                    t.zero_()
            boundary_cpu = self._slice_boundary_buffers(self.boundary_cpu, batch_size)
            boundary_gpu = self._slice_boundary_buffers(
                self.boundary_gpu if boundary_staged else self.boundary_gpu_full, batch_size)
            # Narrowed on the same batch axis as the buffers it feeds; () unless
            # the storage dtype is scaled (int8/fp16), which is the only path
            # that quantizes through a staging band.
            boundary_staging = self._slice_boundary_buffers(self.boundary_staging, batch_size)
            # Flat byte buffers, never narrowed (the pieces span the ring's
            # capacity pitch; the saver reads the call's batch off the ring).
            boundary_compress_bufs = self.boundary_compress
            last_two = self._slice_last_two(batch_size)
            boundary_disk_files = self._boundary_disk_files if boundary_on_disk else ()
        return _CallBuffers(
            forward_wavefields=forward_wavefields,
            adjoint_wavefields=adjoint_wavefields,
            forward_workspace=forward_workspace,
            adjoint_workspace=adjoint_workspace,
            derived_model_nvar_backward=derived_model_nvar_backward,
            forward_state_shapes=forward_state_shapes,
            bs_replay_shapes=bs_replay_shapes,
            checkpoint_buffers=checkpoint_buffers,
            checkpoint_replay=checkpoint_replay,
            last_two=last_two,
            boundary_cpu=boundary_cpu,
            boundary_gpu=boundary_gpu,
            boundary_staging=boundary_staging,
            boundary_compress=boundary_compress_bufs,
            boundary_disk_files=boundary_disk_files,
            lease=lease,
            private_store=private_store,
        )

    def _build_call_params(self, plan, buffers, sources, receivers, source_field_indices,
                           receiver_field_indices, coes_list, M, padding):
        """The ``CompiledCallParams`` of this call: the plan's flags, the
        buffers bound to it and the per-call constants read off ``self``."""
        batch_size = plan.batch_size
        boundary = plan.boundary
        spacing = self._cuda_spacing()

        # Topography: the image method's runtime surface rows.
        topo_rows_runtime = getattr(self.equation, "_topo_rows_runtime", None)
        topo_rows_arg = topo_rows_runtime
        has_topo_arg = topo_rows_runtime is not None

        # CPML profiles are built on ``equation.device`` (default 'cpu'); pin
        # them to the propagator's compute device so an equation created
        # without ``device=`` (e.g. ``Acoustic()`` + ``PropTorch(dev='cuda')``)
        # doesn't feed host pointers to the CUDA kernel -> illegal address.
        # ``.to`` is a no-op when the tensors already live on ``self.dev``.
        pml_vals = [b.to(self.dev) for b in self.equation.b]
        return CompiledCallParams(
            forward_func=self.forward_func,
            backward_func=self.backward_func,
            backward_bs_func=self.backward_bs_func,
            backward_ckpt_func=self.backward_ckpt_func,
            backward_recursive_ckpt_func=self.backward_recursive_ckpt_func,
            sources_loc=sources,
            receivers_loc=receivers,
            source_field_indices=source_field_indices,
            receiver_field_indices=receiver_field_indices,
            coes_list=coes_list,
            M=M,
            abcn=self.abcn,
            spacing=spacing,
            dt=self._dt,
            pml_vals=pml_vals,
            use_checkpoint=plan.use_checkpoint,
            checkpoint_interval=self.ckpt_chunks,
            use_recursive_checkpoint=plan.use_recursive_checkpoint,
            checkpoint_count=int(plan.checkpoint_steps.numel()),
            checkpoint_steps=plan.checkpoint_steps,
            checkpoint_on_cpu=plan.checkpoint_on_cpu,
            use_boundary_saving=plan.use_boundary_saving,
            use_pinned_memory=boundary.pinned_memory,
            free_surface=self._image_method_active,
            transfer_interval=boundary.transfer_interval,
            boundary_ring_buffers=boundary.ring_buffers,
            boundary_on_cpu=boundary.on_cpu,
            boundary_on_disk=boundary.on_disk,
            boundary_disk_async_read=boundary.disk_async_read,
            boundary_tail_steps=boundary.tail_steps,
            forward_wavefields=buffers.forward_wavefields,
            forward_workspace=buffers.forward_workspace,
            derived_model_nvar_forward=self._derived_model_count("forward"),
            derived_model_nvar_backward=buffers.derived_model_nvar_backward,
            create_graph_instead=substitute_for(self.equation, HESSIAN_ALTERNATIVES),
            forward_state_shapes=buffers.forward_state_shapes,
            bs_replay_shapes=buffers.bs_replay_shapes,
            u_allt_shape=self._history_shape(batch_size),
            record_shape=self._record_shape(batch_size, receivers, receiver_field_indices),
            grads_out_has_wavelet=bool(self._cuda_layout().grads_out_has_wavelet),
            rwi_split_iii=bool(self._cuda_layout().rwi_split_iii),
            grads_out_wavelet_written=bool(self._cuda_layout().grads_out_wavelet_written),
            illum_nvar=int(self._cuda_layout().illum_nvar),
            adjoint_wavefields=buffers.adjoint_wavefields,
            adjoint_workspace=buffers.adjoint_workspace,
            checkpoint_buffers=buffers.checkpoint_buffers,
            checkpoint_replay=buffers.checkpoint_replay,
            last_two=buffers.last_two,
            boundary_cpu=buffers.boundary_cpu,
            boundary_gpu=buffers.boundary_gpu,
            boundary_staging=buffers.boundary_staging,
            boundary_compress=buffers.boundary_compress,
            boundary_disk_files=buffers.boundary_disk_files,
            requires_backward=plan.requires_backward,
            buffer_lease=buffers.lease,
            source_illumination_buffer=self.source_illumination if self.source_illumination is not None else torch.empty(0, device=self.dev),
            receiver_illumination_buffer=self.receiver_illumination if self.receiver_illumination is not None else torch.empty(0, device=self.dev),
            illumination_padding=tuple(padding),
            adcig_buffer=self.adcig if self.adcig is not None else torch.empty(0, device=self.dev),
            adcig_max_lag=int(self.adcig_max_lag),
            topo_rows_param=topo_rows_arg,
            has_topo_param=has_topo_arg,
            drop_air_receivers=bool(has_topo_arg and getattr(
                self.equation, "air_cells_are_vacuum", False)),
            fs_faces=self._fs_faces_c,
            cut_face_mask=getattr(self, "_dd_cut_mask", 0),
            single_step_launch=self.step_launch == "fused",
            eq_aux=tuple(self._c_eq_aux()),
        )


    def _longest_segment(self, checkpoint_steps):
        """Longest span between consecutive recursive checkpoints (the first
        starts at 0, the last ends at nt): what a replay buffer must hold."""
        bounds = [0, *(int(s) for s in checkpoint_steps.tolist()), int(self.nt)]
        return max(b - a for a, b in zip(bounds, bounds[1:]))

    def _build_recursive_checkpoint_steps(self, nt, checkpoint_count):
        checkpoint_count = int(max(0, checkpoint_count))
        if checkpoint_count == 0 or nt <= 1:
            return torch.empty(0, dtype=torch.int32)

        steps = np.linspace(1, nt - 1, num=checkpoint_count + 2, dtype=np.int32)[1:-1]
        steps = np.unique(steps)
        return torch.from_numpy(steps.astype(np.int32, copy=False))
