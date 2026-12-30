from __future__ import annotations
import os
from dataclasses import asdict, dataclass, fields, is_dataclass
from sweep.core.arguments import warn_deprecated_spelling
from typing import Any
from typing import ClassVar
from typing import Literal
from typing import Union


@dataclass(frozen=True)
class EagerDefaults:
    use_compile: bool = True
    compile_mode: str = "default"
    compile_dynamic: bool = False
    compile_backend: str | None = None
    compile_fullgraph: bool = False
    store_last_wavefield: bool = False
    # None: decided by grid -- strips in 3-D, the full grid in 2-D and with
    # topography (see EagerOptions).
    cpml_strips: bool | None = None
    steps_per_call: int | None = None
    compile_cpp_wrapper: bool | None = None
    compile_combo_kernels: bool | None = None


def _check_steps_per_call(steps, use_compile=True):
    """``EagerOptions.steps_per_call`` as an int, or None (the default, chosen
    per propagator); raises on anything else, and on more than one step a call
    without ``use_compile``: uncompiled, the steps run one by one regardless."""
    if steps is None:
        return None
    if isinstance(steps, bool) or not hasattr(steps, "__index__") or steps.__index__() < 1:
        raise ValueError(f"steps_per_call must be a positive integer or None; got {steps!r}.")
    steps = steps.__index__()
    if steps > 1 and not use_compile:
        raise ValueError(
            f"steps_per_call={steps} needs use_compile=True: uncompiled, the eager "
            "propagator runs one step at a time. Leave steps_per_call unset.")
    return steps


@dataclass(frozen=True)
class BoundaryDefaults:
    enabled: bool = False
    storage: Literal["gpu", "cpu", "disk"] = "gpu"
    transfer_interval: int | None = None
    pinned_memory: bool | None = None
    disk_dir: str | None = None
    ring_buffers: int | None = None
    disk_async_read: bool = False
    compress: Literal["bitcomp"] | None = None
    compress_budget: float = 0.75
    # storage='gpu' with compress: the chunk the compressor sees (a 1-step
    # chunk compresses poorly and costs a launch per step).
    compress_gpu_transfer_interval: int = 16
    compress_gpu_ring_buffers: int = 2
    gpu_transfer_interval: int = 1
    gpu_pinned_memory: bool = False
    gpu_ring_buffers: int = 1
    cpu_transfer_interval: int = 64
    cpu_ring_buffers: int = 1
    cpu_pinned_memory: bool = True
    disk_transfer_interval: int = 32
    disk_async_transfer_interval_2d: int = 40
    disk_async_transfer_interval_3d: int = 16
    disk_ring_buffers_2d: int = 3
    disk_ring_buffers_3d: int = 2
    disk_async_ring_buffers: int = 2


@dataclass(frozen=True)
class CkptDefaults:
    mode: Literal["chunk", "recursive"] = "chunk"
    chunks: int = 100
    count: int = 0
    storage: Literal["gpu", "cpu"] = "gpu"
    pinned_memory: bool | None = None
    cpu_pinned_memory: bool = True


@dataclass(frozen=True)
class PropagatorDefaults:
    abcn: int = 50
    free_surface: bool = False
    dh: float = 10.0
    dt: float = 0.002
    dev: str | None = None
    # None = "not specified": the memory strategy resolver picks the backend
    # default (impl='c' -> 'boundary', eager/jax -> 'ckpt').  An explicit
    # True/False is treated as a request for / exclusion of checkpointing.
    use_ckpt: bool | None = None
    nt: int = -1
    batch_size: int = 1
    allow_growth: bool = True


EAGER_DEFAULTS = EagerDefaults()
BOUNDARY_DEFAULTS = BoundaryDefaults()
CKPT_DEFAULTS = CkptDefaults()
PROP_DEFAULTS = PropagatorDefaults()


@dataclass
class EagerOptions:
    """Options of ``impl='eager'``, passed as ``PropTorch(eager_options=...)``.

    ``use_compile`` (the default) compiles the step with ``torch.compile``:
    PropTorch's from torch 2.6 on (an older torch runs it uncompiled, says so
    once, and accepts ``steps_per_call`` and the ``compile_*`` options to no
    effect), PropSEM's from torch 2.0.

    ``cpml_strips`` keeps the CPML memory fields (those whose spec names a
    ``cpml_axis``) on the absorbing strips only; see ``sweep.equations._cpml``.
    ``None``, the default, decides by grid: strips on a 3-D grid, the full grid
    on a 2-D one and with ``topography=``. ``True`` or ``False`` forces a layout
    (``True`` with ``topography=`` raises). The layout only changes where the
    memory fields are kept: snapshots (``return_wavefield=True``) and
    ``last_wavefields`` hold full-grid fields either way.

    The strips skip the CPML's full-grid memory traffic but add kernels, so they
    pay off when the absorbing layers are a small part of the grid. They cut the
    peak memory of a forward without gradients by about a third and of boundary
    saving by a fifth to a third (3-D, ``abcn=50``); with checkpointing, the
    eager default, by 3-9%. A 2-D step of ~1000^2 cells is launch-bound, and
    strips make it slower; a 2-D gradient call of about 3 million cells per
    field or more (shots x padded grid cells: 3 shots of 1000^2) runs faster
    with them (1.2-2x on an RTX 6000 Ada; see the user guide's *C-PML memory
    fields on the absorbing strips*). In 3-D with ``abcn=50`` (A100, V100,
    compiled) the acoustic forward is faster from about 128^3 inner cells and
    its gradient from about 160^3; smaller grids, and elastic gradients up to
    160^3, run 5-50% slower, where ``cpml_strips=False`` is faster.

    ``steps_per_call`` is how many time steps one call of the compiled step
    advances on the full-tape, checkpointed and boundary-saving rollouts, with
    the source injection and the receiver sampling inside the call. A call costs the
    host 0.2-0.5 ms (Dynamo's guards, the autograd wrappers, the kernel
    launches) whatever it computes; on a 2-D grid that is longer than the step
    takes the GPU, which then idles between steps. ``None`` (the default)
    takes 4 for a rollout that autograd records on a 2-D grid on a GPU, and 1
    otherwise: a 3-D step keeps the GPU busy on its own, on a CPU the compute
    dwarfs the overhead, and without gradients Inductor fuses the steps of a
    call into one another in ways that can cost more GPU time on a large grid
    than the call saves the host (twice the step's time at 2000^2, acoustic).
    An explicit value applies with and without gradients.

    The calls start on multiples of ``steps_per_call``; the steps before the
    first one (until the inputs' ``requires_grad`` settles and a multiple is
    reached) and the last ``nt % steps_per_call`` run uncompiled, so no graph
    is compiled for a remainder, and a checkpoint chunk is rounded up to whole
    calls. Under boundary saving the backward pass reconstructs the inputs of
    a call's steps in one call and differentiates the steps in another, each
    at its own reconstructed input, so the gradient is that of one step a call
    up to float32 round-off. ``return_wavefield=True`` advances one step a
    call. A first compile takes longer the more steps a call holds.
    """

    use_compile: bool = EAGER_DEFAULTS.use_compile
    compile_mode: str = EAGER_DEFAULTS.compile_mode
    compile_dynamic: bool = EAGER_DEFAULTS.compile_dynamic
    compile_backend: str | None = EAGER_DEFAULTS.compile_backend
    compile_fullgraph: bool = EAGER_DEFAULTS.compile_fullgraph
    store_last_wavefield: bool = EAGER_DEFAULTS.store_last_wavefield
    # CPML memory fields on the absorbing strips only; None decides by grid
    # (see the class docstring).
    cpml_strips: bool | None = EAGER_DEFAULTS.cpml_strips
    # Time steps one call of the compiled step advances (full tape,
    # checkpointing and boundary saving; return_wavefield takes one at a time).
    # None: 4 for a rollout with gradients on a 2-D grid on a GPU, where each
    # call's host overhead outlasts the step itself, else 1. See
    # _PropTorchEager._stepper and _default_steps_per_call.
    steps_per_call: int | None = EAGER_DEFAULTS.steps_per_call
    # Two Inductor options of the compiled step.  cpp_wrapper generates the host
    # code of each compiled call (allocations, kernel launches) as C++ instead
    # of Python: the same kernels, results bit for bit at the same launch
    # configs (Inductor picks them by timing, for each compile apart).
    # combo_kernels launches independent small kernels of one graph as one:
    # results the same up to float32 round-off.  None = on with Inductor for a
    # 2-D grid on a CUDA device from torch 2.9 (cpp_wrapper only in a
    # compile_mode without CUDA graphs and where torch finds the CUDA toolkit),
    # off elsewhere, 3-D included; True / False force them.
    # A step whose C++ wrapper does not build compiles without it.  See
    # docs/user-guide/eager-tuning.md.
    compile_cpp_wrapper: bool | None = EAGER_DEFAULTS.compile_cpp_wrapper
    compile_combo_kernels: bool | None = EAGER_DEFAULTS.compile_combo_kernels

    def __post_init__(self):
        self.steps_per_call = _check_steps_per_call(self.steps_per_call, self.use_compile)


@dataclass
class BoundaryOptions:
    # storage='cpu' keeps boundary buffers off device and uses pinned memory optionally.
    storage: Literal["gpu", "cpu", "disk"] = BOUNDARY_DEFAULTS.storage
    transfer_interval: int | None = BOUNDARY_DEFAULTS.transfer_interval
    pinned_memory: bool | None = BOUNDARY_DEFAULTS.pinned_memory
    disk_dir: str | None = BOUNDARY_DEFAULTS.disk_dir
    ring_buffers: int | None = BOUNDARY_DEFAULTS.ring_buffers
    disk_async_read: bool = BOUNDARY_DEFAULTS.disk_async_read
    # Low-precision storage for the boundary buffer.  Compute always
    # stays FP32; this only changes how saved boundary values are
    # represented in memory:
    #   'fp32'  — 4 bytes/cell, baseline, no precision loss
    #   'fp16'  — 2 bytes/cell + ~1.6% FP32 scale metadata, 10-bit
    #             mantissa (precision ~5e-4).  Stored per-256-cell
    #             normalized (like int8), so it is amplitude-safe: the
    #             raw fp16 range would otherwise flush the velocity
    #             faces of elastic wavefields (values sit ~rho·vp below
    #             the stresses) to zero and corrupt the gradient.
    #   'bf16'  — 2 bytes/cell, 7-bit mantissa (precision ~8e-3),
    #             same dynamic range as FP32 — safe under arbitrary
    #             source amplitude scaling, slightly noisier reconstruction
    #   'int8'  — ~1 byte/cell + ~0.4% FP32 scale metadata (≈4× compression),
    #             per-256-cell symmetric quantization (DeepWave-style).
    #             Lossier than BF16; intended for memory-bound runs where
    #             3.94× compression beats BF16's 2× and the gradient drop
    #             is acceptable for the equation in question.
    storage_dtype: Literal["fp32", "fp16", "bf16", "int8"] = "fp32"
    # Boundary tail truncation for steady-state / frequency-selection FWI:
    # when set, only the LAST ``tail_steps`` time steps have their boundary
    # strips saved and back-propagated.  The forward physics is unchanged
    # (the wavefield must still ring up), but the reverse sweep stops after
    # ``tail_steps`` steps -- valid when the objective reads only the last
    # ``tail_steps`` record samples (the adjoint source is zero earlier), and
    # the dropped gradient term is exactly the adjoint x ring-up-transient
    # correlation that steady-state methods discard by construction.  Include
    # a safety margin on top of the probe window.  Boundary buffers shrink
    # accordingly.  None = full-length backward (bit-exact legacy).
    # Currently impl='c' Acoustic/Acoustic3D with boundary saving only.
    tail_steps: int | None = None
    # Lossless compression of the saved boundary (impl='c' only): every
    # transfer_interval steps the ring chunk is run through nvCOMP Bitcomp on
    # the copy stream and the packed bytes are what is kept -- in a device
    # arena (storage='gpu'), a pinned host arena ('cpu') or one sparse file
    # ('disk').  Lossless, so the gradient is bit-identical to the same
    # storage_dtype without it; what it buys is bytes.  Measured (Overthrust
    # 3-D acoustic / SEG-EAGE Salt 3-D / Marmousi2 2-D elastic) the packed
    # ring is 52 / 37 / 28 % of an int8 ring, 54 / 43 / 28 % of fp16 and
    # 60 / 52 / 33 % of fp32 (the coder is told the element width, so fp32
    # packs by its exponent structure); the ratio of a run is
    # ``propagator.last_boundary_compress_ratio``.  Needs the
    # ``nvidia-nvcomp-cu12`` wheel (or SWEEP_NVCOMP_LIB); a missing library
    # raises, nothing falls back.  storage='disk' needs disk_async_read=True.
    compress: Literal["bitcomp"] | None = None
    # storage='gpu' / 'cpu' with compress: the arena is allocated up front at
    # this fraction of the uncompressed ring plus the int8/fp16 scales (kept
    # as they are), since the packed size is only known as the forward runs;
    # what the run saves is 1 - compress_budget of the ring.  It holds one
    # fill of the ring (a segmented ring restarts it per refill).  A run whose packed bytes exceed it raises,
    # naming the ratio it reached.  Not read by storage='disk' (the file is
    # sparse), so a non-default value there is refused.
    compress_budget: float = 0.75

    def __post_init__(self):
        if self.storage not in {"gpu", "cpu", "disk"}:
            raise ValueError("BoundaryOptions.storage must be 'gpu', 'cpu', or 'disk'.")
        if self.storage_dtype not in {"fp32", "fp16", "bf16", "int8"}:
            raise ValueError("BoundaryOptions.storage_dtype must be 'fp32', 'fp16', 'bf16', or 'int8'.")
        check_boundary_compress(self.compress, self.compress_budget, self.storage,
                                self.disk_async_read, what="BoundaryOptions")
        # Every storage location (gpu/cpu/disk) supports every storage_dtype,
        # including int8 (staged int8 uses a uint8 main + FP32 per-block scale
        # ring, with parallel uint8/scale files for disk).
        if self.transfer_interval is not None and self.transfer_interval < 1:
            raise ValueError("BoundaryOptions.transfer_interval must be >= 1.")
        if self.ring_buffers is not None and self.ring_buffers < 1:
            raise ValueError("BoundaryOptions.ring_buffers must be >= 1.")
        if self.tail_steps is not None and self.tail_steps < 1:
            raise ValueError("BoundaryOptions.tail_steps must be >= 1 (or None).")
        if self.storage == "gpu":
            # With compress the device store is a ring too (chunks are what gets
            # compressed), so the chunking knobs apply there as on 'cpu'/'disk'.
            if self.transfer_interval not in (None, 1) and self.compress is None:
                raise ValueError(
                    "BoundaryOptions.transfer_interval is only valid when storage='cpu' or "
                    "storage='disk', or with compress='bitcomp'."
                )
            if self.ring_buffers not in (None, 1) and self.compress is None:
                raise ValueError(
                    "BoundaryOptions.ring_buffers is only valid when storage='cpu' or "
                    "storage='disk', or with compress='bitcomp'."
                )
            if self.pinned_memory:
                raise ValueError(
                    "BoundaryOptions.pinned_memory is only valid when storage='cpu'."
                )
            if self.disk_async_read:
                raise ValueError(
                    "BoundaryOptions.disk_async_read is only valid when storage='disk'."
                )
        if self.storage == "disk" and self.pinned_memory:
            raise ValueError(
                "BoundaryOptions.pinned_memory is only valid when storage='cpu'."
            )
        if self.storage == "cpu" and self.disk_async_read:
            raise ValueError(
                "BoundaryOptions.disk_async_read is only valid when storage='disk'."
            )


def check_boundary_compress(compress, compress_budget, storage, disk_async_read, what):
    """The compress option's own rules, shared by the typed dataclass and the
    legacy dict route (base.py ``_normalize_boundary_saving_config``) so a
    config that one accepts the other accepts too."""
    if compress not in (None, "bitcomp"):
        raise ValueError(f"{what}.compress must be 'bitcomp' or None, got {compress!r}.")
    if isinstance(compress_budget, bool) or not isinstance(compress_budget, (int, float)):
        raise ValueError(f"{what}.compress_budget must be a number in (0, 1], got {compress_budget!r}.")
    if not (0.0 < float(compress_budget) <= 1.0):
        raise ValueError(f"{what}.compress_budget must be in (0, 1], got {compress_budget!r}.")
    if compress is None and float(compress_budget) != BOUNDARY_DEFAULTS.compress_budget:
        raise ValueError(
            f"{what}.compress_budget is only read with compress='bitcomp' "
            f"(got compress_budget={compress_budget!r} with compress=None).")
    if compress is not None and storage == "disk":
        if float(compress_budget) != BOUNDARY_DEFAULTS.compress_budget:
            raise ValueError(
                f"{what}.compress_budget is only read with storage='gpu' or 'cpu' "
                "(the disk payload file is sparse and needs no budget).")
        if not disk_async_read:
            raise ValueError(
                f"{what}: compress='bitcomp' with storage='disk' needs disk_async_read=True "
                "(the packed chunks are fetched by the reader thread); pass it explicitly.")


# The staging knobs only some storages accept; BoundaryOptions.__post_init__
# refuses them anywhere else.  The legacy boundary_saving_config dict route
# never validated them, so a config that set them once for every storage
# (``pinned_memory: True`` with ``storage: 'gpu'``) was read, the knob simply
# ignored.  Validating such a dict must keep reading it.
_STORAGE_ONLY_KNOBS = {
    "transfer_interval": ("cpu", "disk"),
    "ring_buffers": ("cpu", "disk"),
    "pinned_memory": ("cpu",),
    "disk_async_read": ("disk",),
    "compress_budget": ("gpu", "cpu"),
}


def _applicable_boundary_knobs(knobs: dict) -> dict:
    """``knobs`` without the staging knobs its storage ignores (the legacy dict
    semantics).  The typed ``BoundarySaving(...)`` stays strict; this is for
    reading a legacy dict only.  A compressed 'gpu' store is a ring, so the
    chunking knobs apply to it as well."""
    storage = knobs.get("storage", BOUNDARY_DEFAULTS.storage)
    ring = "gpu" if knobs.get("compress") else None
    return {k: v for k, v in knobs.items()
            if storage in _STORAGE_ONLY_KNOBS.get(k, (storage,))
            or (storage == ring and k in ("transfer_interval", "ring_buffers"))}


@dataclass
class CkptOptions:
    # mode='chunk' uses periodic replay; mode='recursive' uses a fixed checkpoint budget.
    mode: Literal["chunk", "recursive"] = CKPT_DEFAULTS.mode
    chunks: int = CKPT_DEFAULTS.chunks
    count: int = CKPT_DEFAULTS.count
    storage: Literal["gpu", "cpu"] = CKPT_DEFAULTS.storage
    pinned_memory: bool | None = CKPT_DEFAULTS.pinned_memory

    def __post_init__(self):
        if self.storage not in {"gpu", "cpu"}:
            raise ValueError("CkptOptions.storage must be 'gpu' or 'cpu'.")
        if self.storage == "gpu" and self.pinned_memory:
            raise ValueError("CkptOptions.pinned_memory is only valid when storage='cpu'.")
        if self.mode == "chunk":
            if self.chunks < 1:
                raise ValueError("CkptOptions.chunks must be >= 1 when mode='chunk'.")
            if self.count != 0:
                raise ValueError("CkptOptions.count is only valid when mode='recursive'.")
        elif self.mode == "recursive":
            if self.count < 1:
                raise ValueError("CkptOptions.count must be >= 1 when mode='recursive'.")
            if self.chunks != CKPT_DEFAULTS.chunks:
                raise ValueError("CkptOptions.chunks is only valid when mode='chunk'.")
        else:
            raise ValueError("CkptOptions.mode must be 'chunk' or 'recursive'.")


@dataclass
class MemoryOptions:
    # The gradient-memory mode is a three-way choice, identical for the eager
    # and CUDA backends:
    #   'full'     -- keep everything needed for backward in memory (no
    #                 reconstruction, largest footprint)
    #   'boundary' -- boundary-saving wavefield reconstruction
    #   'ckpt'     -- checkpointing / rematerialisation
    # None = backend default ('boundary' for impl='c', 'ckpt' for eager/jax).
    strategy: Literal["full", "boundary", "ckpt"] | None = None
    boundary: BoundaryOptions | None = None
    ckpt: CkptOptions | None = None

    def __post_init__(self):
        if self.strategy == "full":
            if self.boundary is not None or self.ckpt is not None:
                raise ValueError("MemoryOptions(strategy='full') takes no boundary/ckpt options.")
            return
        if self.strategy is None:
            if self.boundary is not None or self.ckpt is not None:
                raise ValueError(
                    "MemoryOptions.strategy must be set when boundary or ckpt options are provided."
                )
            return
        if self.strategy == "boundary":
            if self.boundary is None:
                raise ValueError("MemoryOptions.boundary must be provided when strategy='boundary'.")
            if self.ckpt is not None:
                raise ValueError("MemoryOptions.ckpt cannot be used when strategy='boundary'.")
        else:
            if self.ckpt is None:
                raise ValueError("MemoryOptions.ckpt must be provided when strategy='ckpt'.")
            if self.boundary is not None:
                raise ValueError("MemoryOptions.boundary cannot be used when strategy='ckpt'.")


@dataclass
class CUDAOptions:
    memory: MemoryOptions | None = None
    # Acoustic (2-D and 3-D) only: 'split' (default; interior + CPML band launches) or
    # 'fused' (one launch per step). See sweep.propagator._c._resolve_step_launch.
    step_launch: str | None = None


EAGER_OPTION_KEYS = {field.name for field in fields(EagerOptions)}
CUDA_OPTION_KEYS = {field.name for field in fields(CUDAOptions)}


def options_to_dict(value: Any) -> Any:
    if value is None:
        return None
    if is_dataclass(value) and not isinstance(value, type):
        return _drop_none(asdict(value))
    if isinstance(value, dict):
        return _drop_none(value)
    raise TypeError(f"Expected a dict or dataclass options object, got {type(value).__name__}.")


def _drop_none(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _drop_none(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_drop_none(v) for v in value]
    return value


# Retired: these used to set the storage dtype of the implicit default boundary
# ring from the environment.  A setting that changes the numbers belongs in the
# propagator's config, where it is recorded with the run and a misspelling is
# refused; in the environment a misspelt name or value fell back to fp32
# unnoticed.  A set one must not go unnoticed either, so it is an error.
_RETIRED_BOUNDARY_DTYPE_ENV = ("SWEEP_BOUNDARY_DTYPE", "SWEEP_FP16_BOUNDARY")


def refuse_retired_boundary_dtype_env():
    """Raise if a retired boundary-dtype environment variable is set.

    Called where every propagator resolves its gradient-memory mode
    (:func:`resolve_memory_strategy`), so the error comes at construction on
    every backend, and again where ``impl='c'`` allocates its ring."""
    for k in _RETIRED_BOUNDARY_DTYPE_ENV:
        if k in os.environ:
            raise ValueError(
                f"{k} is no longer read. The boundary storage dtype is part of the "
                "propagator's config: memory=BoundarySaving(storage_dtype='fp16' | "
                "'bf16' | 'int8'); the default ring is fp32. Unset it.")


def resolve_memory_strategy(impl, memory=None, use_ckpt=None, boundary_saving_config=None):
    """Resolve the three-way gradient-memory mode: 'full' | 'boundary' | 'ckpt'.

    One mode wins, identically for every backend.  Conflicting explicit
    requests raise instead of silently preferring one path (historically
    ``use_ckpt`` -- which defaulted to True -- beat an explicitly enabled
    ``boundary_saving_config``, so "boundary" test scripts silently ran the
    checkpoint backward).

    Requests: ``memory.strategy`` (if set), ``use_ckpt=True`` (-> 'ckpt'),
    ``boundary_saving_config['enabled']=True`` (-> 'boundary').

    An explicit legacy off-switch (``use_ckpt=False``, ``enabled=False``) is
    not a vote for the *other* trick: with no positive request it selects
    ``'full'``.  That is what ``impl='c', use_ckpt=False`` has always meant --
    the knob suppressed the boundary-saving default outright -- and what the
    README and notebooks 00/12/16 document.  The implicit backend default
    ('boundary' for impl='c', 'ckpt' otherwise) applies only when no
    gradient-memory knob was passed at all.
    """
    refuse_retired_boundary_dtype_env()
    requests = {}
    exclude = set()

    if memory is not None:
        mem_strategy = getattr(memory, "strategy", None)
        if mem_strategy is None and isinstance(memory, dict):
            mem_strategy = memory.get("strategy")
        if mem_strategy is not None:
            if mem_strategy not in ("full", "boundary", "ckpt"):
                raise ValueError(f"memory strategy must be 'full', 'boundary' or 'ckpt', got {mem_strategy!r}")
            requests["memory="] = mem_strategy

    if use_ckpt is True:
        requests["use_ckpt=True"] = "ckpt"
    elif use_ckpt is False:
        exclude.add("ckpt")

    if boundary_saving_config is not None:
        enabled = bool(dict(boundary_saving_config).get("enabled", BOUNDARY_DEFAULTS.enabled))
        if enabled:
            requests["boundary_saving_config"] = "boundary"
        else:
            exclude.add("boundary")

    if len(set(requests.values())) > 1:
        detail = ", ".join(f"{src} -> {mode!r}" for src, mode in sorted(requests.items()))
        raise ValueError(
            "Conflicting gradient-memory mode requests: " + detail +
            ". The mode is a three-way choice (full/boundary/ckpt); pass "
            "exactly one via memory=Full() / BoundarySaving(...) / Ckpt(...).")

    if requests:
        strategy = next(iter(requests.values()))
        if strategy in exclude:
            src = next(s for s, m in requests.items() if m == strategy)
            other = next(iter(exclude & {strategy}))
            raise ValueError(
                f"Gradient-memory mode {strategy!r} was requested by {src} but "
                f"excluded by another knob; pass exactly one mode via "
                "memory=Full() / BoundarySaving(...) / Ckpt(...).")
        return strategy

    if exclude:
        # An explicit off-switch and nothing else: no memory trick at all.
        return "full"

    default_order = ("boundary", "full") if impl == "c" else ("ckpt", "full")
    for strategy in default_order:
        if strategy not in exclude:
            return strategy
    return "full"


# ---------------------------------------------------------------------------
# The gradient-memory strategy as a type, not a tag plus optional bags
# ---------------------------------------------------------------------------
# ``MemoryOptions(strategy=..., boundary=..., ckpt=...)`` can express states that
# are not valid -- a strategy with the wrong bag filled, or a bag with no
# strategy -- so it carries six runtime checks whose only job is to reject them.
# When the TYPE carries the strategy, every one of those states becomes
# unrepresentable and the errors move to the call site with the right argument
# names: ``Ckpt(transfer_interval=4)`` is a TypeError from Python itself.
#
# The names follow the vocabulary already in the codebase rather than taste:
# ``Ckpt`` because everything here says ckpt (``use_ckpt``, ``ckpt_chunks``),
# ``Full`` because the strategy string is 'full'. ``BoundarySaving`` is the one
# spelled out: bare ``Boundary`` would be badly ambiguous in a solver where
# "boundary" means the absorbing/PML boundary in ~685 places against ~299 for
# boundary saving.
#
# They subclass the existing option dataclasses, so every field, default and
# validation rule is inherited rather than copied, and ``isinstance(x,
# BoundaryOptions)`` keeps working for code that predates this.

@dataclass
class Full:
    """Keep everything the backward needs in memory. No parameters, by nature."""
    strategy: ClassVar[str] = "full"


@dataclass
class BoundarySaving(BoundaryOptions):
    """Reconstruct the forward wavefield from saved boundary values.

    On impl='c' the gradient matches ``Full()`` to rounding.  So it does for the
    first-order equations on impl='eager', but for the gradients other than
    ``vp``'s on the outermost line of the bottom and far sides (about 1 % off
    with a 10-cell PML, 0.1 % with 20).  For the second-order equations on
    impl='eager' and on PropJax it does too, except on the outermost ``M`` to
    ``M + 1`` cells next to an absorbing face (``M = spatial_order // 2``); pass
    ``boundary_buffer=M + 1`` to the propagator to remove that error.  See
    "Boundary saving next to the PML" in docs/user-guide/memory.md.
    """
    strategy: ClassVar[str] = "boundary"


@dataclass
class Ckpt(CkptOptions):
    """Rematerialise the forward wavefield from checkpoints."""
    strategy: ClassVar[str] = "ckpt"


MemoryStrategy = Union[Full, BoundarySaving, Ckpt]

_STRATEGY_TYPES = {"full": Full, "boundary": BoundarySaving, "ckpt": Ckpt}


def as_memory_strategy(value, *, warn=True):
    """Normalise anything that can name a memory strategy into one of the types.

    Accepts, in order of preference:

    * ``Full`` / ``BoundarySaving`` / ``Ckpt`` -- returned unchanged;
    * a legacy ``MemoryOptions(strategy=..., boundary=..., ckpt=...)``;
    * a dict, either the new flat shape ``{'kind': 'boundary', 'storage': ...}``
      or the legacy nested one ``{'strategy': 'boundary', 'boundary': {...}}``.
      Both are accepted on the way IN because the nested shape is already
      written into stored experiment YAML -- rewriting those files would edit
      the record of what was actually run;
    * ``None`` -- returned as ``None``, meaning "no request", which is distinct
      from ``Full()``.

    ``warn=False`` reads without the deprecation warning, for a look ahead at
    a request that is read again (and warned about) where it is used: the
    warning fires once per process per spelling, so a silenced first read
    would swallow it for good.
    """
    if value is None or isinstance(value, (Full, BoundarySaving, Ckpt)):
        return value

    if isinstance(value, MemoryOptions):
        if warn:
            warn_deprecated_spelling(
                "MemoryOptions(strategy=..., boundary=..., ckpt=...)",
                "Full() / BoundarySaving(...) / Ckpt(...)")
        if value.strategy is None:
            return None
        if value.strategy == "full":
            return Full()
        sub = value.boundary if value.strategy == "boundary" else value.ckpt
        cls = _STRATEGY_TYPES[value.strategy]
        return cls(**{f.name: getattr(sub, f.name) for f in fields(sub)})

    if isinstance(value, dict):
        data = dict(value)
        kind = data.pop("kind", None) or data.pop("strategy", None)
        if kind is None:
            raise ValueError(
                "a memory-strategy dict needs 'kind' (or the legacy 'strategy'); "
                f"got keys {sorted(value)}")
        if kind not in _STRATEGY_TYPES:
            raise ValueError(
                f"memory strategy must be 'full', 'boundary' or 'ckpt', got {kind!r}")
        # Legacy nested shape: the parameters sit under a key named after the
        # strategy, and the same word therefore appears twice.
        nested = data.pop(kind, None)
        if nested is not None:
            if warn:
                warn_deprecated_spelling(
                    f"the nested {{'strategy': {kind!r}, {kind!r}: {{...}}}} dict",
                    f"a flat {{'kind': {kind!r}, ...}} dict")
            data = dict(nested)
        data.pop("boundary", None)
        data.pop("ckpt", None)
        return _STRATEGY_TYPES[kind](**data)

    raise TypeError(
        f"cannot read a memory strategy from {type(value).__name__}; pass "
        "Full(), BoundarySaving(...), Ckpt(...) or a dict with 'kind'.")


def to_legacy_memory_options(strategy):
    """Inverse of :func:`as_memory_strategy`, for the internal plumbing.

    The impl='c' path translates ``cuda_options.memory`` into init kwargs
    through code that reads the tagged shape (``{'strategy': ..., 'boundary':
    {...}}``). Rather than teach every one of those layers the new types, the
    public entry point converts once, here, on the way in. The new types are the
    API; the tagged form remains the wire format until the layers below are
    migrated in their own right.
    """
    if strategy is None or isinstance(strategy, MemoryOptions):
        return strategy
    if isinstance(strategy, Full):
        return MemoryOptions(strategy="full")
    if isinstance(strategy, BoundarySaving):
        return MemoryOptions(
            strategy="boundary",
            boundary=BoundaryOptions(**{f.name: getattr(strategy, f.name)
                                        for f in fields(BoundaryOptions)}))
    if isinstance(strategy, Ckpt):
        return MemoryOptions(
            strategy="ckpt",
            ckpt=CkptOptions(**{f.name: getattr(strategy, f.name)
                                for f in fields(CkptOptions)}))
    raise TypeError(f"not a memory strategy: {type(strategy).__name__}")


# ---------------------------------------------------------------------------
# What each backend can actually do
# ---------------------------------------------------------------------------
# Declared per backend rather than discovered by hitting a scattered ValueError
# somewhere down the call stack, so that the answer to "can eager do this?" is
# one table instead of a search. Every entry below was MEASURED, not read off a
# docstring.
#
# The entry that matters most is ``tail_steps`` on eager. It was being ACCEPTED
# and then dropped: ``_apply_eager_memory`` forwards only storage and
# storage_dtype, and the eager backend has no implementation of truncation at
# all. So ``BoundarySaving(tail_steps=20)`` on eager silently produced a
# full-length gradient. Refusing an unsupported option is a nuisance; accepting
# it and ignoring it is a wrong answer that looks right.
_MEMORY_CAPABILITIES = {
    "c": {
        "strategies": ("full", "boundary", "ckpt"),
        "boundary_storage": ("gpu", "cpu", "disk"),
        "boundary_tail_steps": True,
        "boundary_compress": True,            # nvCOMP Bitcomp on the ring (boundary/nvcomp_shim.cuh)
        "ckpt_mode": ("chunk", "recursive"),
    },
    "eager": {
        "strategies": ("full", "boundary", "ckpt"),
        "boundary_storage": ("gpu", "cpu", "disk"),   # the ring on device, in host RAM or in files
        "boundary_tail_steps": False,         # no truncated backward in the eager driver
        "boundary_compress": False,           # the eager ring is torch tensors, no nvCOMP path
        "ckpt_mode": ("chunk",),              # no recursive/binomial schedule
    },
    # impl='c' on a CPU device runs the host core (sweep.backend.c.hostcore): the
    # same drivers, but the compute device IS the host, so 'cpu'/'disk' staging
    # would copy host memory onto itself (and pin it).  'gpu' means "on the
    # compute device" and is the one storage that exists there.
    "c@cpu": {
        "strategies": ("full", "boundary", "ckpt"),
        "boundary_storage": ("gpu",),
        "boundary_tail_steps": True,
        "boundary_compress": False,           # nvCOMP runs on a GPU; the host core has none
        "ckpt_mode": ("chunk", "recursive"),
        "ckpt_storage": ("gpu",),
    },
}


def _capability_key(impl, device):
    """``'c@cpu'`` for the compiled backend on a CPU device, else the impl."""
    if impl != "c" or device is None:
        return impl
    dtype = getattr(device, "type", None)
    if dtype is None:
        try:
            import torch
            dtype = torch.device(device).type
        except Exception:
            dtype = str(device).split(":", 1)[0]
    return "c@cpu" if dtype == "cpu" else impl


def check_memory_supported(impl, strategy, device=None):
    """Refuse a memory request the backend cannot honour, before it is built.

    Raises :class:`NotImplementedError` naming the impl, the option and what it
    does support. An unsupported request must never be quietly downgraded: the
    run would report one strategy and compute another.  ``device`` picks the
    host core's row for ``impl='c'`` on a CPU device.
    """
    key = _capability_key(impl, device)
    caps = _MEMORY_CAPABILITIES.get(key)
    if caps is None or strategy is None:
        return
    label = "impl='c' on a CPU device" if key == "c@cpu" else f"impl={impl!r}"
    name = getattr(strategy, "strategy", None)
    if name is None:
        return
    if name not in caps["strategies"]:
        raise NotImplementedError(
            f"{label} does not implement the {name!r} gradient-memory "
            f"strategy; it supports {', '.join(caps['strategies'])}.")

    if name == "boundary":
        storage = getattr(strategy, "storage", "gpu")
        if storage not in caps["boundary_storage"]:
            raise NotImplementedError(
                f"{label} boundary saving does not implement "
                f"storage={storage!r}; it supports "
                f"{', '.join(caps['boundary_storage'])}"
                + (" (on a CPU device the boundary already lives on the compute device)."
                   if key == "c@cpu" else "."))
        tail = getattr(strategy, "tail_steps", None)
        if tail and not caps["boundary_tail_steps"]:
            raise NotImplementedError(
                f"{label} boundary saving does not implement tail_steps "
                f"(truncated backward); it would be accepted and ignored, "
                f"returning a full-length gradient. Use impl='c' for "
                f"tail_steps={tail!r}.")
        compress = getattr(strategy, "compress", None)
        if compress and not caps.get("boundary_compress", False):
            raise NotImplementedError(
                f"{label} boundary saving does not implement compress={compress!r} "
                "(the nvCOMP ring compression); it would be accepted and ignored. "
                "Use impl='c' on a CUDA device.")

    elif name == "ckpt":
        mode = getattr(strategy, "mode", "chunk")
        if mode not in caps["ckpt_mode"]:
            raise NotImplementedError(
                f"{label} checkpointing does not implement "
                f"mode={mode!r}; it supports {', '.join(caps['ckpt_mode'])}.")
        storage = getattr(strategy, "storage", "gpu")
        if "ckpt_storage" in caps and storage not in caps["ckpt_storage"]:
            raise NotImplementedError(
                f"{label} checkpointing does not implement storage={storage!r}; "
                f"it supports {', '.join(caps['ckpt_storage'])} (on a CPU device the "
                "checkpoints already live on the compute device).")
