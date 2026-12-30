import functools
import os
import types
import warnings
import weakref

import torch
from torch.utils.checkpoint import checkpoint as ckpt_torch


from sweep._compile import (SettledSteps as _SettledSteps, compile_notice,
                            compiler_failures as _compiler_failures, compiler_hint, failure_reason,
                            init_cuda_before_checkpoint)
from sweep.propagator.base import PropBase
from sweep.propagator.options import EAGER_DEFAULTS, _check_steps_per_call
from sweep.equations._cpml import StripLayout
from sweep.receivers.torch import ReceiverTorch, gather_flat
from sweep.sources.torch import SourceTorch, scatter_source
from sweep.utils.torch import EdgePadding
from sweep.propagator._second_order import (DIFFERENCE_ALTERNATIVES, JVP_ALTERNATIVES,
                                            CreateGraphGuard, has_tangent, refuse_create_graph,
                                            refuse_forward_ad, refuse_second_derivative,
                                            substitute_for)
from sweep.propagator._eager_boundary_saving import _EagerBoundarySavingMixin
from sweep.propagator._torch_eager_custom_grad import _CustomGradientMixin
from sweep import initial_state as _state


_DYNAMO_LIMIT_WARNED = False
# Once-per-process notices: PropSEM's "this torch cannot compile the step"
# (sweep._compile), and PropTorch's own, below DYNAMO_TOO_OLD's floor.
_NO_COMPILE_WARNED = False
_TOO_OLD_WARNED = False

# The step compiles from torch 2.6.0; on an older torch -- a 2.6 pre-release
# included -- it runs uncompiled and says so once (_too_old_to_compile).  Older
# Dynamo breaks the graph at every stencil of the compiled step: 2.2 and 2.3
# trace no autograd.Function with ``setup_context``, the form of the stencils'
# transposed derivative (``sweep.operators.torch._Taps``), and 2.4 and 2.5 hand
# its ``forward`` a ctx (ArgsMismatchError) wherever they see no gradient to
# take.
DYNAMO_TOO_OLD = torch.__version__ < (2, 6)

# An uncompiled rollout makes the step's time-invariant coefficients once
# (``sweep.equations._invariants``).  A/B switch: False recomputes them every
# step, as compiled steps do.
HOIST_INVARIANTS = True

# torch 2.2 keeps the table of compiled backends per thread.  When the autograd
# thread runs a compiled step (a checkpoint recompute, the boundary-saving
# backward), it checks every cache entry on the step's code object -- entries
# other propagators' torch.compile left there too -- and raises KeyError on a
# backend only the main thread knows.  There each propagator compiles its own
# copy of the code; that gives up the reuse of an earlier propagator's graphs,
# which other torch versions keep.
OWN_CODE_PER_COMPILE = (2, 2) <= torch.__version__ < (2, 3)

# torch 2.3's Inductor has two bugs, fixed in 2.4, that the step ran into.
# Its buffer reuse misses that a complex result's ``.real`` still points into
# the buffer and hands it to the next FFT's input: ViscoAcoustic's forward
# turns to NaN, on GPU as on CPU.  Turning reuse off cures that and costs the
# fused step no memory we could measure.  Its C++ backend also fuses a flat
# loop into a group of loops of another shape and fails an assertion, mostly
# while compiling the backward, where no fallback can catch it.  Nothing turns
# that off, so on CPU the step runs uncompiled.  PropTorch's step no longer
# compiles on torch 2.3 at all (DYNAMO_TOO_OLD); PropSEM's (sweep._compile)
# still does, on a GPU with reuse off.
INDUCTOR_23 = (2, 3) <= torch.__version__ < (2, 4)

# Two Inductor options the step compiles with on a 2-D grid on a CUDA device
# from torch 2.9, the version they were measured on, cpp_wrapper where torch
# finds the CUDA toolkit (EagerOptions(compile_cpp_wrapper=...,
# compile_combo_kernels=...) override it: see _resolve_inductor_extras).  On a
# 2-D grid the host time of each compiled call sets the pace, and both cut it
# (a gradient step 1.04-1.21 times faster on an RTX 6000 Ada at 1000^2 under
# boundary saving); a 3-D step keeps the GPU busy, and there they gained
# nothing (combo_kernels made the elastic gradient 1.5 % slower).  cpp_wrapper
# generates the host code of a call (allocations, kernel launches) as C++
# instead of Python: the same kernels, so the same results bit for bit where
# they launch with the same configs (Inductor picks those by timing, for each
# compile apart, and the pick moves float32 results by round-off).
# combo_kernels launches the independent small kernels of a graph (C-PML
# strips, source, receivers, boundary ring) as one: results the same up to
# float32 round-off.
INDUCTOR_EXTRAS_DEFAULT = torch.__version__ >= (2, 9)
# The order in which a step that does not compile drops them: a C++ wrapper
# is built with a C++ compiler against the CUDA toolkit (see _cuda_toolkit).
INDUCTOR_EXTRAS = ("cpp_wrapper", "combo_kernels")

# Device types on which Inductor could not build a step's C++ wrapper in this
# process, with the error: later compiles there go without it at once instead
# of failing again (each failure costs the lowering of the graph).
_CPP_WRAPPER_FAILED: dict = {}
_COMBO_FAILED_WARNED = False


def halo_wall_slots(equation, names, strips=None):
    """The slots of the eager state (``strips``: its ``StripLayout``, or None)
    that hold the equation's ``HALO_WALL_FIELDS``: the next wavefield of a
    second-order equation, which the compiled kernels keep zero on the
    grid-edge halo (``SecondOrderEquation.init_abc``)."""
    fields = getattr(equation, "HALO_WALL_FIELDS", ())
    return tuple(i if strips is None else strips.slots(i)[0]
                 for i, name in enumerate(names) if name in fields)


def apply_halo_wall(equation, wall, out):
    """``out`` (a step's flat outputs) with the ``wall`` slots zeroed outside
    ``equation.halo_keep`` (unchanged without the mask)."""
    keep = getattr(equation, "halo_keep", None) if wall else None
    if keep is None:
        return out
    out = list(out)
    for k in wall:
        out[k] = torch.where(keep, out[k], out[k].new_zeros(()))
    return out


def _takes_invariants(equation):
    """Whether the class that defines the equation's ``func`` declares
    ``takes_invariants`` itself: a subclass that overrides ``func`` is not
    handed the dict unless it says it takes it."""
    for cls in type(equation).__mro__:
        if "func" in vars(cls):
            return bool(vars(cls).get("takes_invariants", False))
    return False


def _with_own_code(fn):
    """``fn`` (or a bound method) with a fresh code object, for torch.compile
    caches that must not be shared (see OWN_CODE_PER_COMPILE)."""
    if isinstance(fn, types.MethodType):
        return types.MethodType(_with_own_code(fn.__func__), fn.__self__)
    if not isinstance(fn, types.FunctionType):
        return fn
    own = types.FunctionType(fn.__code__.replace(), fn.__globals__, fn.__name__,
                             fn.__defaults__, fn.__closure__)
    own.__kwdefaults__ = fn.__kwdefaults__
    own.__qualname__ = fn.__qualname__
    own.__dict__.update(fn.__dict__)
    return own


def _mode_options(mode, dynamic):
    """The Inductor options ``mode`` stands for.  torch.compile takes a mode or
    options, not both, so a compile that adds options spells the mode out."""
    from torch._inductor import list_mode_options
    return {} if mode in (None, "default") else dict(list_mode_options(mode, dynamic))


def _no_buffer_reuse(mode, dynamic):
    """Inductor options for ``mode`` with buffer reuse off (see INDUCTOR_23)."""
    return {**_mode_options(mode, dynamic), "allow_buffer_reuse": False}


@functools.lru_cache(maxsize=None)
def _cuda_toolkit():
    """Whether torch finds the CUDA toolkit Inductor builds a C++ wrapper
    against: ``torch.utils.cpp_extension.CUDA_HOME`` ($CUDA_HOME or $CUDA_PATH,
    else the nvcc on the PATH, else /usr/local/cuda) with ``include/cuda.h``.
    Without it the build fails ("CUDA_HOME environment variable is not set";
    "cuda.h: No such file or directory" with CUDA_HOME at a conda environment,
    whose CUDA packages keep their headers under targets/x86_64-linux), so the
    default leaves the wrapper out instead of failing once in every process."""
    try:
        from torch.utils.cpp_extension import CUDA_HOME
    except Exception:           # e.g. a torch without its build tools
        return False
    return bool(CUDA_HOME) and os.path.exists(os.path.join(CUDA_HOME, "include", "cuda.h"))


def _cpp_wrapper_companions():
    """The Inductor settings torch puts next to a C++ wrapper (its
    ``get_cpp_wrapper_config``: kernel configs picked at compile time, cubins
    kept, no CUDA graphs).  torch.compile applies its options to every graph it
    compiles, but torch 2.9 adds these to a backward graph -- compiled when
    autograd first runs it, after the forward -- only when the wrapper is on in
    the global config: with the option alone, generating that backward fails
    ("CudaKernelParamCache not populated").  Passed with the option, they reach
    the backward too; the forward graphs get them either way."""
    try:
        from torch._inductor.compile_fx import get_cpp_wrapper_config
    except ImportError:
        return {}
    return dict(get_cpp_wrapper_config())


def _compile_kwargs(mode, dynamic, fullgraph, backend, extras):
    """torch.compile's keywords for the step: the EagerOptions settings, with
    the Inductor ``extras`` (see INDUCTOR_EXTRAS) as options.  Without them,
    the mode is passed as it is."""
    kwargs = {"mode": mode, "dynamic": dynamic, "fullgraph": fullgraph}
    if backend is not None:
        kwargs["backend"] = backend
    options = {**_cpp_wrapper_companions(), **extras} if extras.get("cpp_wrapper") else dict(extras)
    if options:
        kwargs["options"] = {**_mode_options(kwargs.pop("mode"), dynamic), **options}
    return kwargs


def _warn_extras_dropped(dropped, exc, device_type, what):
    """A step compiled once the Inductor options ``dropped`` were taken out of
    its compile, the last of them after ``exc``: say so, once per process for
    each option.  A C++ wrapper that does not build is the environment's doing,
    so it is remembered for the device type (see _CPP_WRAPPER_FAILED)."""
    global _COMBO_FAILED_WARNED
    if dropped[-1] == "cpp_wrapper":
        if device_type in _CPP_WRAPPER_FAILED:
            return
        _CPP_WRAPPER_FAILED[device_type] = exc
        warnings.warn(
            f"Inductor could not build the C++ wrapper of {what} on {device_type} "
            f"({type(exc).__name__}: {failure_reason(exc)}); the step compiles with the "
            "Python wrapper instead, as do the later compiles of this process. That gives the "
            "same result and is slower when the host sets the pace (one shot on a 2-D grid). "
            "A C++ wrapper is built with a C++ compiler (torch._inductor.config.cpp.cxx, "
            "seeded from $CXX) against the CUDA toolkit under $CUDA_HOME. Pass "
            "eager_options=EagerOptions(compile_cpp_wrapper=False) to skip the attempt.",
            RuntimeWarning, stacklevel=3)
    elif not _COMBO_FAILED_WARNED:
        _COMBO_FAILED_WARNED = True
        warnings.warn(
            f"torch.compile could not build {what} on {device_type} with Inductor's "
            f"combo_kernels ({type(exc).__name__}: {failure_reason(exc)}); it compiles the "
            f"step without {' and '.join(dropped)} instead, which is slower when the host sets "
            "the pace and gives the same result up to float32 round-off. Pass "
            "eager_options=EagerOptions(compile_combo_kernels=False) to skip the attempt.",
            RuntimeWarning, stacklevel=3)


def _record_column(fields, at, taps, footprint, batch, nrec):
    """One record column, ``(batch, nrec, len(at))``: the receivers sampled in
    ``fields[k]`` for each ``k`` in ``at`` (``ReceiverTorch.step_args`` gives
    ``taps`` and ``footprint``)."""
    if len(at) > 1:
        return torch.stack([gather_flat(fields[k], taps, footprint) for k in at],
                           dim=-1).view(batch, nrec, len(at))
    return gather_flat(fields[at[0]], taps, footprint).view(batch, nrec).unsqueeze(-1)


def _default_steps_per_call(ndim, dev, records):
    """``EagerOptions(steps_per_call=None)``: 4 for a rollout autograd records
    (``records``) on a 2-D grid on a GPU, else 1.  A compiled call costs the
    host 0.2-0.5 ms (guards, wrappers, launches) whatever it computes, which on
    a 2-D grid outlasts the step on the GPU.  Without gradients, though,
    Inductor fuses the steps of a call into one another: rather than write a
    step's fields (the CPML memory fields first) it stores derivatives and
    recomputes the fields from them in the next step, which doubled the GPU
    time of a 2000^2 acoustic step; with gradients the fields are saved for the
    backward anyway, and the step runs as fast as one step a call.  A 3-D step
    keeps the GPU busy on its own, and on a CPU the compute dwarfs the
    overhead: there more steps a call would only lengthen the compile."""
    return 4 if records and ndim == 2 and "cuda" in str(dev) else 1


def _uses_cudagraphs(mode, dynamic):
    """Whether torch.compile's ``mode`` replays the step as CUDA graphs
    (reduce-overhead, max-autotune)."""
    if mode in (None, "default"):
        return False
    try:
        from torch._inductor import list_mode_options
        return bool(list_mode_options(mode, dynamic).get("triton.cudagraphs", False))
    except Exception:           # an unknown mode (torch.compile says so), or no table
        return mode in ("reduce-overhead", "max-autotune")


def _raise_dynamo_recompile_limit(target=32):
    """Raise Dynamo's recompile cap, whatever the installed torch calls it.

    The knob was renamed: ``cache_size_limit`` up to torch 2.5,
    ``recompile_limit`` from 2.6. torch is unpinned here, so keying on the new
    name alone made the bump a silent no-op for every user on an older torch --
    and the cap it was there to lift is exactly what makes Dynamo give up and
    fall back to eager on the many-wavefield equations. ``accumulated_``
    is the secondary cap on the old spelling and has to move with it.
    """
    global _DYNAMO_LIMIT_WARNED
    cfg = getattr(getattr(torch, "_dynamo", None), "config", None)
    if cfg is None:
        return
    names = [n for n in ("recompile_limit", "cache_size_limit",
                         "accumulated_recompile_limit", "accumulated_cache_size_limit")
             if hasattr(cfg, n)]
    primary = [n for n in names if not n.startswith("accumulated_")]
    if not primary:
        if not _DYNAMO_LIMIT_WARNED:
            _DYNAMO_LIMIT_WARNED = True
            warnings.warn(
                f"torch {torch.__version__}'s Dynamo exposes neither "
                "recompile_limit nor cache_size_limit, so the recompile cap "
                "was left alone; torch.compile may fall back to eager on the "
                "many-wavefield equations.", RuntimeWarning, stacklevel=3)
        return
    for name in names:
        if getattr(cfg, name) < target:
            setattr(cfg, name, target)



class _HostCheckpoints:
    """Keeps the chunk inputs of eager checkpointing in host memory.

    The non-reentrant ``torch.utils.checkpoint`` saves a chunk's inputs with
    ``save_for_backward`` before entering its own hooks, so a saved-tensor hook
    around the call sees exactly them.  The wavefield ones are copied to host
    memory (models and anything else stay put); the copy runs on a side stream,
    overlapping the next chunk, when the buffer is pinned.  Backward copies them
    back for the recompute.  The forward itself still uses the device tensors.
    """

    def __init__(self, device, pinned):
        self.device = device
        self.pinned = pinned
        self.stream = torch.cuda.Stream(device) if pinned else None

    def saving(self, wavefield):
        keys = {(w.data_ptr(), tuple(w.shape)) for w in wavefield}

        def pack(t):
            if t.device != self.device or (t.data_ptr(), tuple(t.shape)) not in keys:
                return t
            if not self.pinned:
                return _OnHost(t.to("cpu"), None)
            buf = torch.empty(t.shape, dtype=t.dtype, device="cpu", pin_memory=True)
            self.stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self.stream):
                buf.copy_(t, non_blocking=True)
                done = torch.cuda.Event()
                done.record()
            t.record_stream(self.stream)      # keep t until the copy has read it
            return _OnHost(buf, done)

        def unpack(p):
            if not isinstance(p, _OnHost):
                return p
            if p.done is not None:
                torch.cuda.current_stream(self.device).wait_event(p.done)
            return p.tensor.to(self.device, non_blocking=self.pinned)

        return torch.autograd.graph.saved_tensors_hooks(pack, unpack)


class _OnHost:
    __slots__ = ("tensor", "done")

    def __init__(self, tensor, done):
        self.tensor = tensor
        self.done = done


class _CatSteps(torch.autograd.Function):
    """``torch.cat`` of the steps' record blocks along time whose backward hands
    every block a contiguous gradient.  A slice of the record's gradient is
    not, and the compiled step's backward (AOTAutograd) restrides a tangent
    that is not in the layout it traced with an in-place copy, which under
    ``create_graph=True`` torch 2.15 refuses ("a leaf Variable that requires
    grad is being used in an in-place operation") before the backward reaches
    the ``CreateGraphGuard`` and its own error.  Contiguous, the tangent is
    taken as is, and the rollout's backward costs what it did (the copies
    replace AOTAutograd's)."""

    @staticmethod
    def forward(ctx, *blocks):
        ctx.sizes = [b.shape[1] for b in blocks]
        return torch.cat(blocks, dim=1)

    @staticmethod
    def backward(ctx, grad):
        return tuple(g.contiguous() for g in grad.split(ctx.sizes, dim=1))

class _PropTorchEager(
    PropBase, torch.nn.Module, _CustomGradientMixin, _EagerBoundarySavingMixin
):
    def __init__(self, *args, **kwargs):
        self.store_last_wavefield = kwargs.pop("store_last_wavefield", EAGER_DEFAULTS.store_last_wavefield)
        self.use_compile = kwargs.pop("use_compile", EAGER_DEFAULTS.use_compile)
        self.compile_backend = kwargs.pop("compile_backend", EAGER_DEFAULTS.compile_backend)
        self.compile_mode = kwargs.pop("compile_mode", EAGER_DEFAULTS.compile_mode)
        self.compile_dynamic = kwargs.pop("compile_dynamic", EAGER_DEFAULTS.compile_dynamic)
        self.compile_fullgraph = kwargs.pop("compile_fullgraph", EAGER_DEFAULTS.compile_fullgraph)
        self.compile_cpp_wrapper = kwargs.pop("compile_cpp_wrapper", EAGER_DEFAULTS.compile_cpp_wrapper)
        self.compile_combo_kernels = kwargs.pop("compile_combo_kernels", EAGER_DEFAULTS.compile_combo_kernels)
        self.cpml_strips = kwargs.pop("cpml_strips", EAGER_DEFAULTS.cpml_strips)
        self.steps_per_call = _check_steps_per_call(
            kwargs.pop("steps_per_call", EAGER_DEFAULTS.steps_per_call), self.use_compile)
        torch.nn.Module.__init__(self)
        super().__init__(*args, **kwargs)
        self._check_compile_mode()
        self._inductor_extras = self._resolve_inductor_extras()
        if self.use_compile and DYNAMO_TOO_OLD:
            self._too_old_to_compile()

        self.register_buffer("dt", torch.tensor(self._dt, device=self.dev, dtype=torch.float32))
        self.register_buffer("dh", torch.tensor(self._grid_spacing, device=self.dev, dtype=torch.float32))
        coord_offset = list(self._runtime_coord_offset())
        self.register_buffer("coord_offset", torch.tensor(coord_offset, device=self.dev, dtype=torch.long))
        self.source_indices = [self.wavefield_names.index(name) for name in self.source_type]
        self.receiver_indices = [self.wavefield_names.index(name) for name in self.receiver_type]
        # CPML strips: the eager state holds a strip-held field as its two strips.
        self._strips = self._strip_layout()
        if self._strips is not None:
            self.source_indices = [self._strips.slots(k)[0] for k in self.source_indices]
            self.receiver_indices = [self._strips.slots(k)[0] for k in self.receiver_indices]
        self._equation_spacing = self._normalize_equation_spacing(self._grid_spacing)
        # User-registered custom gradient / imaging conditions.
        #   {param_name: (imaging_fn, mode)}  with mode in {"gradient", "imaging"}
        self._custom_gradients = {}
        self._plain_step_func = self._build_step_func()
        self._plain_steps_func = self._build_steps_func(self._plain_step_func)
        self._steps_funcs = {}          # steps per call -> its compiled steps_func
        self._step_alone = None         # the compiled step alone (_step_alone_fn)

    def _strip_layout(self):
        """The eager state's layout: a ``StripLayout`` when the CPML memory fields
        are kept on the absorbing strips, else None. ``cpml_strips=None`` decides
        by grid: strips in 3-D, the full grid in 2-D (a medium 2-D step is
        launch-bound, and the strips' extra kernels cost more than they save) and
        with topography (its staircase is applied to full-grid fields). Decided
        here, before the CPML profiles exist, so the number of state tensors and
        their positions do not depend on the strip widths."""
        topography = getattr(self, "_topo_rows_runtime", None) is not None
        strips = self.cpml_strips
        if strips is None:
            strips = self.ndim == 3 and not topography
        if not strips:
            return None
        layout = StripLayout(self.equation)
        if len(layout) == len(self.wavefield_names):
            return None                             # no field to strip
        if topography:
            raise NotImplementedError(
                "EagerOptions(cpml_strips=True) with topography=: the staircase is applied to "
                "full-grid fields. Leave cpml_strips unset (the default keeps the full grid "
                "with topography) or pass False.")
        return layout

    def _full_wavefields(self, wavefield):
        """The eager state as one full-grid tensor per wavefield, in wavefield
        order (a strip-held field with its strips put back in place)."""
        return list(wavefield) if self._strips is None else self._strips.full_fields(wavefield)

    def _as_device_tensor(self, value, *, dtype):
        if isinstance(value, torch.Tensor):
            return value.to(device=self.dev, dtype=dtype)
        return torch.as_tensor(value, device=self.dev, dtype=dtype)

    @staticmethod
    def _normalize_equation_spacing(spacing):
        spacing = tuple(float(value) for value in spacing)
        if not spacing:
            return 1.0
        if all(value == spacing[0] for value in spacing):
            return spacing[0]
        return spacing

    def _half_step_slots(self):
        """The equation's ``HALF_STEP_FIELDS`` as positions in the eager state, where
        a strip-held field before them is two."""
        fields = tuple(getattr(self.equation, "HALF_STEP_FIELDS", ()))
        return fields if self._strips is None else tuple(self._strips.slots(k)[0] for k in fields)

    def _build_step_func(self):
        equation = self.equation
        strips = self._strips
        num_wavefields = len(self.wavefield_names) if strips is None else len(strips)
        source_indices = tuple(self.source_indices)
        wall = halo_wall_slots(equation, self.wavefield_names, strips)
        first_half = self._half_step_slots()

        def step_func(*flat_args, source=None, invariants=None, half=None):
            wavefields = flat_args[:num_wavefields]
            models = flat_args[num_wavefields:-3]
            dt, h, b = flat_args[-3:]
            # ``equation.func`` is looked up here, not bound outside: Dynamo
            # before torch 2.4 cannot call a bound method held in a closure.
            if strips is not None:
                wavefields = strips.group(wavefields)
            if half is not None:
                # Boundary saving's re-run (at_half_step): the fields ``first_half``
                # after the step, its source in.
                half = tuple(scatter_source(t, -source[0].detach(), *source[1:]) if k in source_indices else t
                             for k, t in zip(first_half, half))
                out = equation.func(wavefields, models, dt, h, b, half=half)
            elif invariants is None:
                out = equation.func(wavefields, models, dt, h, b)
            else:
                out = equation.func(wavefields, models, dt, h, b, invariants=invariants)
            if strips is not None:
                out = strips.flatten(out)
            out = apply_halo_wall(equation, wall, out)
            if source is None:
                return out
            # Injected inside the step, the compiled graph scatters the source
            # straight into the field it just computed: no full-grid pass.
            out = list(out)
            for k in source_indices:
                out[k] = scatter_source(out[k], *source)
            return out

        return step_func

    def _build_steps_func(self, step):
        """``steps_func(fields, models, dt, h, b, samples, source, receivers)``
        runs one ``step`` (``_build_step_func``) per wavelet sample in
        ``samples``, its source injected (``source`` is the rest of
        ``SourceTorch.step_args``) and then the receivers sampled
        (``receivers``: ``ReceiverTorch.step_args``, batch, nrec).  Returns the
        fields after the last step and the record columns stacked,
        ``(B, len(samples), nrec, len(receiver_type))``.

        Compiled, one call advances ``len(samples)`` steps, the sampling
        included: a call costs the host guards, wrappers and launches whatever
        it computes, which on a 2-D grid outlasts the step on the GPU."""
        at = tuple(self.receiver_indices)

        def steps_func(fields, models, dt, h, b, samples, source, receivers, invariants=None):
            columns = []
            for sample in samples:
                if invariants is None:
                    fields = step(*fields, *models, dt, h, b, source=(sample, *source))
                else:
                    fields = step(*fields, *models, dt, h, b, source=(sample, *source), invariants=invariants)
                columns.append(_record_column(fields, at, *receivers))
            return tuple(fields), torch.stack(columns, dim=1)

        return steps_func

    def _maybe_compile(self, fn, what=None):
        """``torch.compile`` *fn* with the propagator's compile settings, after
        raising Dynamo's recompile limit.  Dynamo specializes the step on
        per-tensor metadata, ``requires_grad`` included, and the graphs of every
        propagator a process builds collect on the step's one code object; at
        the default cap of 8 it silently falls back to eager.  (A rollout runs
        its first steps, while the wavefields' ``requires_grad`` still changes,
        uncompiled: see ``_SettledSteps``.)  Returns *fn* unchanged when
        compilation is off.  Shared by the full-tape and checkpointed steps
        (``_steps_fn``) and the eager boundary-saving step; ``what`` names the
        compile in its notice (default: "the <Equation> step").

        The compile adds the Inductor options of ``_resolve_inductor_extras``
        (by default for a 2-D grid on a CUDA device: cpp_wrapper and
        combo_kernels, see INDUCTOR_EXTRAS).

        The compiled step is wrapped so that a compiler that cannot build it
        (Inductor's CPU backend needs g++ >= 10, for one) costs speed, not the
        run: the step is a pure function of its arguments, so the failing call
        is repeated.  First compiled again without those options, one at a
        time in the order of INDUCTOR_EXTRAS (a C++ wrapper that does not build
        is then left out of every later compile on the device type: see
        _CPP_WRAPPER_FAILED); with none left, uncompiled, and so is every later
        call.  A graph Inductor compiles while autograd runs the backward pass
        (that of a step that records) fails there, out of this wrapper's reach;
        the forward graph of the same step compiles first, with the same
        options and toolchain, and meets a failing C++ compiler before it.
        Before torch 2.6 compilation is off from construction
        (DYNAMO_TOO_OLD)."""
        if not self.use_compile:
            return fn
        _raise_dynamo_recompile_limit()
        settings = (self.compile_mode, self.compile_dynamic, self.compile_fullgraph, self.compile_backend)
        device_type = "cuda" if "cuda" in str(self.dev) else "cpu"
        what = what or f"the {type(self.equation).__name__} step"
        extras = dict(self._inductor_extras)
        if extras.get("cpp_wrapper") and device_type in _CPP_WRAPPER_FAILED:
            del extras["cpp_wrapper"]            # it did not build here before: warned then
        target = _with_own_code(fn) if OWN_CODE_PER_COMPILE else fn
        compiled = torch.compile(target, **_compile_kwargs(*settings, extras))
        # Weak: the step ends up inside autograd graphs (the eager boundary-
        # saving Function keeps it in its ctx) that tensors cached on this
        # propagator keep alive.  A strong reference closes a cycle through the
        # C++ graph that gc cannot see, and a dropped propagator would keep its
        # workspace and boundary ring on the device for good.
        owner = weakref.ref(self)
        # Compiling takes seconds to minutes and prints nothing: every new compile --
        # a new grid size or shot count (the wavefields' shape), a new set of models
        # that require grad -- is announced before it starts (sweep._compile). The
        # models are arguments of the step, and _SettledSteps keeps one set of flags
        # per rollout, so the notice repeats a line only for a new compile.
        grid = "x".join(str(n) for n in self._shape_phys)
        notice = compile_notice(what,
                                lambda shape: f"{shape[0]} shots on a {grid} grid"
                                if shape and shape[0] > 1 else f"a {grid} grid")

        def step(*args, **kwargs):
            nonlocal compiled, extras
            prop = owner()
            if prop is not None and not prop.use_compile:
                return fn(*args, **kwargs)
            notice(args, kwargs)
            try:
                return compiled(*args, **kwargs)
            except _compiler_failures() as exc:
                failure = exc
            dropped = []
            while True:
                name = next((n for n in INDUCTOR_EXTRAS if extras.get(n)), None)
                if name is None:
                    if prop is not None:
                        prop._disable_compile(failure)
                    return fn(*args, **kwargs)
                dropped.append(name)
                extras = {k: v for k, v in extras.items() if k != name}
                compiled = torch.compile(target, **_compile_kwargs(*settings, extras))
                try:
                    out = compiled(*args, **kwargs)
                except _compiler_failures() as exc:
                    failure = exc
                    continue
                _warn_extras_dropped(dropped, failure, device_type, what)
                return out

        return step

    def _resolve_inductor_extras(self):
        """The Inductor options ``EagerOptions(compile_cpp_wrapper=...,
        compile_combo_kernels=...)`` add to the step's compile, as
        ``{option: bool}`` (see INDUCTOR_EXTRAS).  ``None`` takes the default:
        both on with Inductor for a 2-D grid on a CUDA device from torch 2.9,
        cpp_wrapper only in a compile mode without CUDA graphs and where torch
        finds the CUDA toolkit (_cuda_toolkit); elsewhere (3-D among them)
        nothing is added and the step compiles as before.  The default looks at
        the dimension, the device, the backend, the mode, the torch version and
        the toolkit only, never at the grid's size or the shots.  An explicit
        value the compile would not use raises."""
        asked = {"cpp_wrapper": self.compile_cpp_wrapper,
                 "combo_kernels": self.compile_combo_kernels}
        explicit = {name: value for name, value in asked.items() if value is not None}
        spelt = ", ".join(f"compile_{name}={value!r}" for name, value in explicit.items())
        inductor = self.compile_backend in (None, "inductor")
        if explicit and not self.use_compile:
            raise ValueError(
                f"EagerOptions({spelt}) sets an Inductor option of the compiled step, and "
                "use_compile=False compiles nothing: drop it, or compile the step.")
        if explicit and not inductor:
            raise ValueError(
                f"EagerOptions({spelt}) sets an Inductor option, which "
                f"compile_backend={self.compile_backend!r} does not read: drop it, or "
                "compile with Inductor.")
        gpu = "cuda" in str(self.dev)
        by_default = INDUCTOR_EXTRAS_DEFAULT and gpu and self.ndim == 2
        if not self.use_compile or not inductor or not (explicit or by_default):
            return {}
        from torch._inductor import config as inductor_config
        # A C++ wrapper turns the CUDA graphs of the mode off (Inductor's
        # get_cpp_wrapper_config): by default the mode keeps them.
        graphs = bool(_mode_options(self.compile_mode, self.compile_dynamic).get("triton.cudagraphs"))
        if explicit.get("cpp_wrapper") and graphs:
            raise ValueError(
                f"EagerOptions(compile_cpp_wrapper=True, compile_mode={self.compile_mode!r}): "
                "Inductor turns off the CUDA graphs of that mode for a C++ wrapper. Use "
                "compile_mode='default' with the C++ wrapper, or drop compile_cpp_wrapper.")
        if explicit.get("combo_kernels") and not gpu:
            raise ValueError(
                "EagerOptions(compile_combo_kernels=True) needs a CUDA device: Inductor "
                f"generates combo kernels for Triton, and compiles the step on {self.dev} "
                "without them. Drop it.")
        default = {"cpp_wrapper": (by_default and not graphs and asked["cpp_wrapper"] is None
                                   and _cuda_toolkit()),
                   "combo_kernels": by_default}
        extras = {}
        for name, value in asked.items():
            if not hasattr(inductor_config, name):
                if value is not None:
                    raise ValueError(
                        f"EagerOptions(compile_{name}={value!r}): torch {torch.__version__}'s "
                        f"Inductor has no {name} option.")
            elif value is not None:
                extras[name] = bool(value)
            elif default[name]:
                extras[name] = True
        return extras
    def _guard_create_graph(self, tensors):
        """Route the tensors that require grad (the padded models, the wavelet)
        through a ``CreateGraphGuard`` when the eager derivative cannot be
        differentiated again.  A backward reaches the guard last, so it can
        refuse there:

        * ``create_graph=True`` outright when the gradient comes back off the
          tape: the compiled step (AOTAutograd builds its backward without a
          double backward, and its own error does not say that the uncompiled
          step has one -- every named backend but 'eager' goes through
          AOTAutograd; a backend callable is left to torch's own error), eager
          boundary saving, and an equation whose derivative is off the tape
          (the qP ``s_gradient='adjoint'`` step);
        * only a second derivative with respect to these tensors when the
          equation's ``create_graph=True`` gradient is still a valid first-order
          graph (qP 'exact' and 'frozen': it still gives J h by a derivative with
          respect to the residual, which never comes back through the guard)."""
        if not torch.is_grad_enabled():
            return tensors
        idx = [i for i, t in enumerate(tensors) if t.requires_grad]
        if not idx:
            return tensors
        refusal = getattr(self.equation, "second_derivative_refusal", None)
        refusal = refusal() if callable(refusal) else None
        backend = self.compile_backend
        aot = backend is None or (isinstance(backend, str) and backend != "eager")
        compiled = self.use_compile and aot
        boundary = getattr(self, "_eager_bs", False)
        if refusal is None and not compiled and not boundary:
            return tensors
        owner = weakref.ref(self)
        name = type(self.equation).__name__
        instead = substitute_for(self.equation, DIFFERENCE_ALTERNATIVES)

        def check(ctx):
            if refusal is not None:
                why, keeps_first_order_graph = refusal
                if not keeps_first_order_graph:
                    refuse_create_graph(name, why, instead=instead)
                elif getattr(ctx, "differentiated", False):
                    refuse_second_derivative(name, why, instead=instead)
                elif torch.is_grad_enabled():
                    ctx.differentiated = True
            if boundary:
                refuse_create_graph(
                    "impl='eager' with memory=BoundarySaving()",
                    "its backward reconstructs each step's input from the saved boundary and "
                    "re-runs the step on detached copies")
            prop = owner()
            if compiled and prop is not None and prop.use_compile:
                refuse_create_graph(
                    "impl='eager' with torch.compile",
                    "AOTAutograd builds the compiled step's backward without a double backward",
                    instead="Pass eager_options=EagerOptions(use_compile=False) (with memory=Full() "
                            "or Ckpt()): the uncompiled step is twice-differentiable.")

        guarded = CreateGraphGuard.apply(check, *[tensors[i] for i in idx])
        tensors = list(tensors)
        for i, t in zip(idx, guarded):
            tensors[i] = t
        return tensors

    def _refuse_forward_ad(self, wavelet, models, custom_gradient):
        """A dual tensor (forward-mode AD) is carried by the uncompiled step on
        the full tape; the other paths refuse it instead of dropping its tangent
        (the compiled step returned a tangent of zero)."""
        if not has_tangent(wavelet, *(models or ())):
            return
        instead = JVP_ALTERNATIVES
        refusal = getattr(self.equation, "forward_mode_refusal", None)
        refusal = refusal() if callable(refusal) else None
        if refusal is not None:
            what, why = type(self.equation).__name__, refusal
            instead = ("AcousticVTI and AcousticTTI carry J h with s_gradient='exact' through the "
                       "uncompiled step with memory=Full().")
        elif custom_gradient:
            what, why = ("A registered gradient-mode imaging condition",
                         "it replaces the model derivative with a hook-accumulated gradient")
            instead = ("Remove it (clear_gradients()) to carry the tangent through autograd; "
                       + JVP_ALTERNATIVES)
        elif self.use_compile:
            what, why = ("impl='eager' with torch.compile",
                         "the compiled step drops the tangent (it would come back as zero)")
        elif self.use_ckpt:
            what, why = "impl='eager' with memory=Ckpt()", "torch.utils.checkpoint has no forward-mode AD"
        elif getattr(self, "_eager_bs", False):
            what, why = ("impl='eager' with memory=BoundarySaving()",
                         "the backward reconstructs the forward off the tape")
        else:
            return
        refuse_forward_ad(what, why, instead=instead)

    def _too_old_to_compile(self):
        """torch < 2.6 (DYNAMO_TOO_OLD): run uncompiled -- with the results of
        use_compile=False; steps_per_call and the compile_* options, accepted
        already, do nothing -- and say so once per process, on a flag of its
        own (PropSEM's notices name another floor)."""
        global _TOO_OLD_WARNED
        self.use_compile = False
        if not _TOO_OLD_WARNED:
            _TOO_OLD_WARNED = True
            warnings.warn(
                f"torch {torch.__version__} predates 2.6.0, the first torch whose Dynamo compiles "
                "the eager step as one graph: the eager propagator runs uncompiled, which gives "
                "the same result but is several times slower (3-6x measured on GPU), and "
                "steps_per_call and the compile_* options do nothing. Install torch 2.6 or "
                "newer, or pass eager_options=EagerOptions(use_compile=False), without those "
                "options, to skip this notice.", RuntimeWarning, stacklevel=4)

    def _disable_compile(self, exc):
        """Run uncompiled from now on, and say so once."""
        self.use_compile = False
        hint = compiler_hint("cuda" if "cuda" in str(self.dev) else "cpu")
        warnings.warn(
            f"torch.compile could not build the {type(self.equation).__name__} step on "
            f"{self.dev} ({type(exc).__name__}: {failure_reason(exc)}); running it uncompiled, "
            f"which is slower but gives the same result.{hint} Pass "
            "eager_options=EagerOptions(use_compile=False) to skip the attempt.",
            RuntimeWarning, stacklevel=3)

    def _check_compile_mode(self):
        """Refuse the compile modes that replay the compiled step as CUDA graphs
        (reduce-overhead, max-autotune) on a CUDA device.  A replay writes its
        outputs to the buffers of the replay before, which the time loop still
        holds: the record of every call until the rollout ends, and the fields
        a call passes on (a second-order step's earlier level is its input).
        Every rollout failed reading them back ("accessing tensor output of
        CUDAGraphs that has been overwritten by a subsequent run")."""
        if not (self.use_compile and "cuda" in str(self.dev)
                and self.compile_backend in (None, "inductor")
                and _uses_cudagraphs(self.compile_mode, self.compile_dynamic)):
            return
        raise ValueError(
            f"EagerOptions(compile_mode={self.compile_mode!r}) replays the compiled step as CUDA "
            "graphs, and each replay writes over the outputs of the one before, which the time "
            "loop still holds (the records of earlier calls, the fields passed on). Use "
            "compile_mode='default' or 'max-autotune-no-cudagraphs'.")

    def _resolved_steps_per_call(self, records=True):
        """Steps a compiled call advances: ``steps_per_call``, or when it is
        None, ``_default_steps_per_call`` (``records``: autograd records the
        rollout).  Uncompiled, the steps run one by one."""
        if not self.use_compile:
            return 1
        if self.steps_per_call is not None:
            return self.steps_per_call
        return _default_steps_per_call(self.ndim, self.dev, records)

    @staticmethod
    def _records(models, wavelet_steps, fields=()):
        """Whether autograd records a rollout of ``models``, the wavelet and
        the initial ``fields``: grad mode on and one of them requires grad."""
        return torch.is_grad_enabled() and (
            any(m.requires_grad for m in models)
            or any(w.requires_grad for w in wavelet_steps[:1])
            or any(f.requires_grad for f in fields))

    def _steps_fn(self, k):
        """The compiled ``steps_func`` for calls of ``k`` steps (one wrapper
        per ``k``, for the compile notice; Dynamo keeps the graphs of every
        ``k`` on the function's one code object)."""
        fn = self._steps_funcs.get(k)
        if fn is None:
            name = type(self.equation).__name__
            fn = self._maybe_compile(self._plain_steps_func,
                                     what=f"the {name} step" if k == 1 else f"{k} {name} steps per call")
            self._steps_funcs[k] = fn
        return fn

    def _step_alone_fn(self):
        """The compiled step alone (``_build_step_func``, its source injected
        inside), for the calls of one step of a rollout with gradients on CPML
        strips, whose receivers are sampled after the call (``_stepper``)."""
        if self._step_alone is None:
            self._step_alone = self._maybe_compile(self._plain_step_func)
        return self._step_alone

    def _stepper(self, models, wavelet_steps, src, rec, nt, adj, settled, k, invariants=None, records=False):
        """``advance(fields, t, end) -> (fields, block, n)``: steps ``t`` to
        ``t + n - 1`` of the rollout, ``block`` their record columns
        ``(B, n, nrec, len(receiver_type))``.

        Step ``t`` starts a compiled call of ``k`` steps when it is a multiple
        of ``k``, its inputs' ``requires_grad`` has settled (``settled``, the
        rollout's ``_SettledSteps``) and the call ends by ``end``; any other
        step runs alone, uncompiled.  Uncompiled steps are therefore the first
        ones, up to the first multiple of ``k`` after the inputs settle, and
        the last ``nt % k`` -- with no graph compiled for a remainder.  The
        calls sit on multiples of ``k`` whatever ``end`` is, so a rollout cut
        at multiples of ``k`` (checkpoint chunks) takes the
        same steps compiled as one that is not, and a checkpoint's recompute
        the same as its forward.  ``invariants`` is the rollout's (or the
        checkpoint chunk's) dict of time-invariant coefficients
        (``_hoists_invariants``), None when compiled.

        At one step a call, a rollout autograd records (``records``, decided
        once for it) on CPML strips compiles the step alone and samples the
        receivers after the call, outside the graph, as before
        ``steps_per_call``.  With the sampling inside, the backward graph also
        scatters the receivers' gradient into the field, and on the strips
        Inductor then split the step's backward into more full-grid kernels:
        a 160^3 acoustic gradient (strips are the 3-D default) took 2.95
        instead of 2.62 ms a step on an RTX 6000 Ada, a 2-D one of 8 shots at
        1000^2 1.8 instead of 1.6.  On the full grid the two ran alike; and
        elsewhere the sampling stays inside the call, which spares the host
        its ops (a one-shot 2-D forward at 1000^2: 0.15 instead of 0.21 ms a
        step)."""
        h = self._equation_spacing
        models = tuple(models)
        source = src.step_args(wavelet_steps[0])[1:] if nt else ()
        receivers = (*rec.step_args(), rec.batch, rec.nreceivers)
        compiled = self._steps_fn(k)
        plain = self._plain_steps_func

        # Uncompiled only (``_hoists_invariants``), where ``compiled`` is the
        # plain function as well: a compiled call is handed no dict.
        extra = {} if invariants is None else {"invariants": invariants}
        alone = k == 1 and records and self._strips is not None
        if alone:
            step = self._step_alone_fn()
            at = tuple(self.receiver_indices)

        def sample(t):
            return wavelet_steps[nt - t - 1 if adj else t]

        def advance(fields, t, end):
            if settled.compiled(t, fields) and t % k == 0 and t + k <= end:
                if alone:
                    fields = step(*fields, *models, self.dt, h, None, source=(sample(t), *source), **extra)
                    return list(fields), _record_column(fields, at, *receivers).unsqueeze(1), 1
                fields, block = compiled(tuple(fields), models, self.dt, h, None,
                                         tuple(sample(t + j) for j in range(k)), source, receivers, **extra)
                return list(fields), block, k
            fields, block = plain(tuple(fields), models, self.dt, h, None, (sample(t),), source, receivers,
                                  **extra)
            return list(fields), block, 1

        return advance

    def _hoists_invariants(self):
        """Whether this rollout's uncompiled steps make their time-invariant
        coefficients once, in a dict (``sweep.equations._invariants``) new for
        the rollout and for each checkpointed chunk (whose recompute makes them
        again).  Decided once, at the start of the rollout: a chunk's recompute
        must save what its forward saved, even after a failed compile turned
        compiling off in between.  Compiled steps compute them in place."""
        return not self.use_compile and HOIST_INVARIANTS and _takes_invariants(self.equation)

    def _sample_receivers(self, rec, wavefield, receivers):
        """One record column, ``(B, nrec, len(receiver_type))``."""
        return _record_column(wavefield, tuple(self.receiver_indices), *rec.step_args(),
                              rec.batch, rec.nreceivers)

    def _prepare_runtime_models(self, models):
        prepare = getattr(self.equation, "prepare_models", None)
        if callable(prepare):
            if getattr(self.equation, "prepare_takes_spacing", False):
                return prepare(models, self._equation_spacing)
            return prepare(models)
        return models

    def _runtime_batch_layout(self, models, batch_size):
        """Shape padded models to the eager batch layout, per-shot or shared.

        The eager wavefield is laid out as ``(B, 1, *spatial)`` (batch, singleton
        channel, spatial). A model must broadcast against that:

        * **shared** — ``m.ndim == self.ndim`` (e.g. ``(nz, nx)`` in 2-D): the
          model is left untouched so it broadcasts over both the batch and
          channel axes, exactly as before. The shared path is therefore
          bit-identical to the pre-batched-model behaviour.
        * **per-shot** — ``m.ndim == self.ndim + 1`` (e.g. ``(B, nz, nx)``): a
          singleton channel axis is inserted -> ``(B, 1, *spatial)`` so shot
          ``b`` multiplies wavefield ``b`` with model ``b`` (no cross-shot
          broadcast). Without the inserted axis the model's leading batch dim
          would collide with the wavefield's channel dim and broadcast to
          ``(B, B, *spatial)``. Only enabled for equations advertising
          ``supports_batched_models``, in 2-D and 3-D; every other equation
          keeps raising rather than silently mis-broadcasting.
        """
        laid_out = []
        for m in models:
            if m.ndim == self.ndim:
                laid_out.append(m)
                continue
            if m.ndim == self.ndim + 1:
                if not getattr(self.equation, "supports_batched_models", False):
                    raise NotImplementedError(
                        f"{type(self.equation).__name__} does not take a model per shot "
                        f"(supports_batched_models is False); got a {m.ndim}-D model "
                        f"(ndim={self.ndim}). Pass a single shared {self.ndim}-D "
                        "model broadcast across the batch instead."
                    )
                if m.shape[0] != batch_size:
                    raise ValueError(
                        f"Per-shot model batch ({int(m.shape[0])}) must equal the "
                        f"shot batch size ({int(batch_size)}); provide exactly one "
                        "model per shot as (B, nz, nx)."
                    )
                laid_out.append(m[:, None, ...])
                continue
            raise ValueError(
                f"Model tensor has {m.ndim} dims; expected {self.ndim} for a shared "
                f"model or {self.ndim + 1} for a per-shot batched (B, ...) model."
            )
        return laid_out

    def _resolve_snapshot_times(self, nt, return_wavefield, snapshot_times, snapshot_interval):
        if not return_wavefield:
            return []
        if snapshot_times is not None and snapshot_interval is not None:
            raise ValueError("Use either snapshot_times or snapshot_interval, not both.")
        if snapshot_times is not None:
            times = sorted({int(t) for t in snapshot_times})
        elif snapshot_interval is not None:
            interval = int(snapshot_interval)
            if interval < 1:
                raise ValueError("snapshot_interval must be >= 1.")
            times = list(range(0, nt, interval))
        else:
            times = list(range(nt))
        for t in times:
            if t < 0 or t >= nt:
                raise ValueError(f"Snapshot time {t} is outside valid range [0, {nt - 1}].")
        return times

    def set_parameters(self, model):
        assert len(self.model_names) == len(model), (
            f"Model parameters must be the same length as the model names, got {len(model)} and {len(self.model_names)}"
        )
        for name, data in zip(self.model_names, model):
            setattr(self, name, torch.nn.Parameter(data))

    # ------------------------------------------------------------------
    # Custom gradient / imaging-condition registration
    # ------------------------------------------------------------------

    def _pad_models(self, models, batch_size):
        """EdgePad physical models to runtime grid, lay a per-shot model out
        as ``(B, 1, *grid)`` as :meth:`forward` does, apply equation prep."""
        models_p = self._curvilinear_models(
            [self._as_device_tensor(m, dtype=torch.float32) for m in models])
        models_p = [EdgePadding.apply(m, self._runtime_padding()) for m in models_p]
        return models_p, self._prepare_runtime_models(self._runtime_batch_layout(models_p, batch_size))

    def _crop_to_model(self, runtime_grid, model_shape):
        """A runtime-grid ``(B, 1, *grid)`` image, one per shot, as the
        gradient of the model: cropped as EdgePadding.backward crops (the pads
        are per face, so not centred: a free surface has none on top), summed
        over the shots for a model they share (``ndim`` dimensions) or kept per
        shot for a per-shot model, reshaped to the model and, on a
        boundary-fitted grid, taken back to the model grid."""
        crop = [slice(None)] * runtime_grid.dim()
        pad = self._runtime_padding()
        for i in range(len(pad) // 2):
            lo, hi = pad[2 * i], pad[2 * i + 1]
            crop[-(i + 1)] = slice(lo, -hi if hi > 0 else None)
        g = runtime_grid[tuple(crop)]
        if len(model_shape) == self.ndim:
            g = g.reshape((-1,) + tuple(g.shape[-self.ndim:])).sum(0)
        g = g.reshape(model_shape)
        return self._curvilinear_model_grad(g)

    def _rollout_ckpt(self, wavefield, runtime_models, wavelet_steps, src, rec,
                      receivers, nt, adj):
        """Time loop under chunk gradient checkpointing: the nt steps are split
        into ``ckpt_chunks``-sized chunks, each wrapped in ``ckpt_torch`` so its
        activations are recomputed in backward instead of stored.  A chunk is
        rounded up to whole compiled calls (``_stepper``).  Returns
        ``(wavefield, record)``, the record concatenated from the chunks' own
        (see ``_rollout_full`` for why it is not written in place).

        The chunks take the models as ``forward`` prepared them, once for the
        rollout: autograd keeps the prepared models (as ``_rollout_full`` does)
        and sums their gradient over the chunks before the one backward of the
        preparation.  Each chunk used to prepare the models again, in its
        forward and in its recompute -- for the tilted elastic equations,
        whose preparation rotates the stiffness tensor, most of the gradient's
        time (an ElasticTTI rollout 7x slower without gradients, too).

        The checkpoint keeps each chunk's input wavefield until backward.  With
        ``ckpt_storage='cpu'`` on a CUDA device it keeps them in host memory
        instead (see ``_HostCheckpoints``), so device memory no longer grows
        with ``nt``.
        """
        models = runtime_models
        records = self._records(models, wavelet_steps, wavefield)
        k = self._resolved_steps_per_call(records)
        chunk_size = -(-int(max(1, self.ckpt_chunks)) // k) * k
        num_wavefields = len(wavefield)
        num_models = len(models)
        host = None
        if self.ckpt_storage == "cpu" and wavefield[0].device.type == "cuda":
            host = _HostCheckpoints(wavefield[0].device, bool(self.ckpt_pinned_memory))

        settled = _SettledSteps()
        self._steps_fn(k)              # first, as _rollout_full does
        hoist = self._hoists_invariants()
        chunk_records = []
        start = 0
        if self.use_compile:
            # The first compile of the process initializes CUDA, which the
            # checkpointed forward it runs in refuses (sweep._compile).
            init_cuda_before_checkpoint()

        for start_t in range(start, nt, chunk_size):

            def checkpoint_chunk(*chunk_inputs, start_t=start_t):
                state = list(chunk_inputs[:num_wavefields])
                chunk_models = list(chunk_inputs[num_wavefields : num_wavefields + num_models])
                advance = self._stepper(chunk_models, wavelet_steps, src, rec, nt, adj, settled, k,
                                        invariants={} if hoist else None, records=records)
                end = min(start_t + chunk_size, nt)
                blocks, t = [], start_t
                while t < end:
                    state, block, n = advance(state, t, end)
                    blocks.append(block)
                    t += n
                return tuple(state), self._cat_blocks(blocks)

            if host is None:
                wavefield, chunk_record = ckpt_torch(checkpoint_chunk, *wavefield, *models, use_reentrant=False)
            else:
                with host.saving(wavefield):
                    wavefield, chunk_record = ckpt_torch(checkpoint_chunk, *wavefield, *models,
                                                         use_reentrant=False)
            wavefield = list(wavefield)
            chunk_records.append(chunk_record)
        return wavefield, torch.cat(chunk_records, dim=1)

    def _cat_blocks(self, blocks):
        """The record from the steps' blocks: through ``_CatSteps`` when the
        steps compile (their backward wants contiguous tangents, see there),
        ``torch.cat`` otherwise."""
        if self.use_compile:
            return _CatSteps.apply(*blocks)
        return torch.cat(blocks, dim=1)

    def _rollout_full(self, wavefield, runtime_models, wavelet_steps, src, rec,
                      receivers, nt, adj, return_wavefield, snapshots, snapshot_lookup):
        """Plain time loop recording the full autograd tape (the default path):
        PyTorch retains every step's activations and backward differentiates the
        whole graph.  This is the only path that supports ``return_wavefield``
        (wavefield snapshots), which takes one step a call: a snapshot is the
        state after its step.  Returns ``(wavefield, record)``; the snapshots,
        which are detached host copies, are still written in place.
        """
        records = self._records(runtime_models, wavelet_steps, wavefield)
        k = 1 if return_wavefield else self._resolved_steps_per_call(records)
        # Set up compiling the calls (nothing compiles yet), then decide on the
        # dict, which follows use_compile: off from construction before torch
        # 2.6 (DYNAMO_TOO_OLD), or since a compiler failed (_disable_compile).
        self._steps_fn(k)
        invariants = {} if self._hoists_invariants() else None
        advance = self._stepper(runtime_models, wavelet_steps, src, rec, nt, adj, _SettledSteps(), k,
                                invariants=invariants, records=records)
        blocks, t = [], 0
        while t < nt:
            wavefield, block, n = advance(wavefield, t, nt)
            t += n
            if return_wavefield and t - 1 in snapshot_lookup:
                fields = self._full_wavefields([w.detach() for w in wavefield])
                snapshots[snapshot_lookup[t - 1]] = torch.stack(
                    [self._crop_runtime_halo(f).cpu() for f in fields], 0)
            blocks.append(block)
        # One concatenation instead of nt in-place slice writes. Writing into a
        # live autograd tensor builds a chain of nt CopySlices nodes, and EACH of
        # them allocates a full-record buffer and copies the incoming gradient
        # through it, so the record alone cost O(nt^2) backward traffic:
        # 2*nt*|record|, which is 64 GB per shot at nt=4000 with 500 receivers.
        # Concatenating makes it 2*|record|.
        return wavefield, self._cat_blocks(blocks)

    def forward(
        self,
        wavelet,
        sources,
        receivers,
        models=None,
        adj=False,
        return_wavefield=False,
        **kwargs,
    ):
        mode, batch_size, nsrc_per_shot, _, source_encoding = self._normalize_io(
            wavelet, sources, receivers
        )
        # physical grid indices onto a boundary-fitted grid, which counts its
        # rows from the surface (identity on a Cartesian grid); both the
        # autograd and the custom-gradient paths below take the mapped ones
        sources = self._place_on_curvilinear(sources, "source")
        receivers = self._place_on_curvilinear(receivers, "receiver")
        # and its snapshots back onto the Cartesian grid, unless the caller
        # wants the grid's own rows (the surface on row 0 of every column)
        snapshot_grid = kwargs.pop("snapshot_grid", None)
        if snapshot_grid is not None and not return_wavefield:
            raise ValueError("snapshot_grid needs return_wavefield=True.")
        if snapshot_grid not in (None, "physical", "computational"):
            raise ValueError(
                f"snapshot_grid must be 'physical' or 'computational'; got {snapshot_grid!r}")
        if models is not None and not isinstance(models, (list, tuple)):
            models = list(models)
        # A forward from a given state (sweep.initial_state), and the state it
        # ends in; both refused below where the rollout cannot honour them.
        initial_state = kwargs.pop("initial_state", None)
        return_final_state = kwargs.pop("return_final_state", False)
        self._warn_pml_reference_velocity(
            models if models is not None else self.parameters(), kwargs)

        # Custom-gradient routing: a call that records the gradient of a model
        # with a gradient-mode imaging condition takes the hooked path, whose
        # backward gives that model the registered gradient. It is plain
        # forward modelling under memory=Full() or BoundarySaving() only, and
        # refuses the rest. A call that records no such gradient takes the
        # standard path.
        registered = self._registered_recording(models)
        _state.check_call(self, initial_state, return_final_state, registered)
        state_tensors = [v for v in (initial_state or {}).values() if isinstance(v, torch.Tensor)]
        # a dual tensor is refused whenever such a condition is registered,
        # whether or not this call records its gradient
        self._refuse_forward_ad(wavelet, list(models or ()) + state_tensors,
                                bool(self._registered_indices("gradient")))
        if registered:
            self._refuse_custom_gradient_call(adj, return_wavefield)
            return self._custom_gradient_forward(
                wavelet, sources, receivers, models, batch_size, source_encoding,
                registered, **kwargs
            )
        return self._forward_standard(wavelet, sources, receivers, models, adj, return_wavefield,
                                      batch_size, source_encoding, snapshot_grid,
                                      initial_state=initial_state,
                                      return_final_state=return_final_state, **kwargs)

    def _forward_standard(self, wavelet, sources, receivers, models, adj, return_wavefield,
                          batch_size, source_encoding, snapshot_grid, bs_hooks=None,
                          initial_state=None, return_final_state=False, **kwargs):
        """The rollout of :meth:`forward` once the custom-gradient routing is
        done (``sources``/``receivers`` already placed on the grid).
        ``bs_hooks`` (a ``_BSHooks``) evaluates registered imaging conditions
        in the boundary-saving backward; it needs a rollout that autograd
        records under ``memory=BoundarySaving()``.  ``initial_state`` and
        ``return_final_state`` are those of :meth:`forward`, already checked
        (``sweep.initial_state.check_call``)."""
        snapshot_times = kwargs.pop("snapshot_times", None)
        snapshot_interval = kwargs.pop("snapshot_interval", None)
        kwargs.setdefault("fd_pad", self._runtime_fd_pad())
        kwargs.setdefault("shape", self._runtime_shape())
        self.init_abc(**kwargs)
        if self._strips is not None:
            self._strips.size_strips(self.equation, kwargs["shape"], self.dev)

        nt = wavelet.shape[-1]
        snapshot_indices = self._resolve_snapshot_times(nt, return_wavefield, snapshot_times, snapshot_interval)
        snapshot_lookup = {t: i for i, t in enumerate(snapshot_indices)}
        self.snapshot_times_last = tuple(snapshot_indices)

        shape_wavefield = (batch_size, 1) + self._runtime_shape()
        wavelet = self._as_device_tensor(wavelet, dtype=torch.float32)
        (wavelet,) = self._guard_create_graph([wavelet])
        # One contiguous view per step: the compiled step takes a step's sample
        # as an input, and a strided one would specialize the compiled code on
        # nt.  A clone, not .contiguous(): for one shot the time-major (nt, 1)
        # counts as contiguous already, .contiguous() kept its stride of nt,
        # and every new nt compiled the step again.  Unbinding once also gathers
        # the wavelet's gradient in one stack, where a slice per step cost a
        # full-wavelet backward per step.
        wavelet_steps = wavelet.movedim(-1, 0).clone(memory_format=torch.contiguous_format).unbind(0)
        sources = self._as_device_tensor(sources, dtype=torch.long) + self.coord_offset
        receivers = self._as_device_tensor(receivers, dtype=torch.long) + self.coord_offset

        # Equations whose collocated stencils have a checkerboard null space
        # (the rotated staggered grid) declare a small smoothing stencil that
        # is folded into the source injection and the receiver gather so
        # point sources/receivers neither excite nor sample the spurious
        # mode. None (the default) keeps plain single-cell behaviour.
        sr_stencil = getattr(self.equation, "source_receiver_stencil", None)
        src = SourceTorch(sources, shape_wavefield, self.dev, source_encoding, adj,
                          spread_kernel=sr_stencil)
        rec = ReceiverTorch(receivers, gather_kernel=sr_stencil, shape=shape_wavefield)

        has_aux = False
        if return_wavefield:
            has_aux = True
            snapshot_shape = (len(snapshot_indices), len(self.wavefield_names), batch_size, 1) + self.shape
            # Fresh per call, never cached on the propagator: the buffer grows
            # linearly in the number of snapshot steps (every step by default)
            # and is handed to the caller, so a fresh allocation is what lets it
            # be returned without a defensive clone, and what lets it go when
            # the caller drops it.
            snapshots = torch.zeros(snapshot_shape, device=torch.device("cpu"),
                                    dtype=torch.float32)
        else:
            snapshots = None

        models = models if models is not None else self.parameters()
        # physical-grid models onto a boundary-fitted grid's rows (identity on
        # a Cartesian grid), differentiably: the gradient is on the model grid
        models = self._curvilinear_models(
            [self._as_device_tensor(para, dtype=torch.float32) for para in models])
        models = [EdgePadding.apply(para, self._runtime_padding()) for para in models]
        self.models_padded = models
        models = self._guard_create_graph(models)
        # Insert a singleton channel axis for per-shot batched models so each
        # shot propagates in its own model; shared models pass through unchanged
        # (keeping the shared path bit-exact). Done after storing models_padded
        # so that attribute stays the raw padded model, matching the C backend.
        models = self._runtime_batch_layout(models, batch_size)
        runtime_models = self._prepare_runtime_models(models)
        shapes = ([shape_wavefield] * len(self.wavefield_names) if self._strips is None
                  else self._strips.shapes(shape_wavefield))
        # Fresh per call. These were a workspace cached on the propagator and
        # zeroed in place by every call, but a chunk checkpoint saves its
        # inputs, the first chunk's being these: a second forward before the
        # first one's backward bumped their version, and that backward raised.
        # A given initial state is padded into them out of place (its own copy,
        # so its gradient comes back through the padding).
        given = _state.resolve(self, initial_state, batch_size, dtype=torch.float32)
        if given:
            idx = sorted(given)
            for k, t in zip(idx, self._guard_create_graph([given[k] for k in idx])):
                given[k] = t
        if given:
            def _one_step(fields):
                out, _ = self._rollout_full(
                    _state.initial_wavefield(self, fields, shapes, dtype=torch.float32),
                    runtime_models, [torch.zeros_like(wavelet_steps[0])], src, rec, receivers,
                    1, adj, False, None, {})
                return self._full_wavefields(out)
            _state.check_held_cells(self, given, _one_step, dtype=torch.float32)
        wavefield = _state.initial_wavefield(self, given, shapes, dtype=torch.float32)
        # Boundary saving keeps a non-zero step-0 input for its backward (an
        # all-zero one is rebuilt as before, so it matches the call without it).
        self._initial_state_given = any(bool(t.detach().ne(0).any()) for t in given.values())
        if self.use_ckpt and self.ckpt_mode != "chunk":
            raise ValueError(f"Unsupported ckpt_mode '{self.ckpt_mode}' for PropTorch. Expected 'chunk'.")
        if self.use_ckpt and return_wavefield:
            raise ValueError("return_wavefield=True is not supported with chunk checkpointing in PropTorch yet.")

        if bs_hooks is not None and (self.use_ckpt or not getattr(self, "_eager_bs", False)
                                     or not self._records(runtime_models, wavelet_steps)):
            raise RuntimeError(
                "internal: registered imaging conditions reached a rollout that is not "
                "boundary saving under autograd")
        # Every rollout builds its record fresh (stacked, never a workspace
        # buffer), so it is returned without a defensive copy.
        records = self._records(runtime_models, wavelet_steps, wavefield)
        if self.use_ckpt and records:
            # A call autograd does not record has nothing to recompute: under
            # checkpointing it takes the plain steps below, as under boundary
            # saving (return_wavefield still raises, above).
            wavefield, record = self._rollout_ckpt(
                wavefield, runtime_models, wavelet_steps, src, rec, receivers, nt, adj
            )
        elif getattr(self, "_eager_bs", False) and (return_wavefield or records):
            # A call autograd does not record has no backward to save a boundary
            # for: under boundary saving it takes the plain steps below, as
            # impl='c' skips its boundary (return_wavefield still raises).
            if return_wavefield:
                raise ValueError("return_wavefield is not supported with eager boundary saving.")
            wavefield, record = self._rollout_eager_bs(
                wavefield, runtime_models, wavelet_steps, src, rec, receivers, nt, adj,
                hooks=bs_hooks,
            )
        else:
            wavefield, record = self._rollout_full(
                wavefield, runtime_models, wavelet_steps, src, rec, receivers, nt, adj,
                return_wavefield, snapshots, snapshot_lookup,
            )

        self.last_wavefields = tuple(self._full_wavefields(wavefield)) if self.store_last_wavefield else None
        final = (_state.final_state(self, wavefield),) if return_final_state else ()
        if not has_aux:
            return (record, *final) if final else record
        # ``snapshots`` is allocated per call above, so it aliases no workspace
        # and needs no defensive copy -- and may be mapped in place.
        if snapshot_grid != "computational":
            snapshots = self._curvilinear_snapshots(snapshots)
        return (record, snapshots, *final)

    forward_base = forward
