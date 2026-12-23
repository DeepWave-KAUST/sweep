"""A forward started from a given wavefield state.

``PropTorch(..., impl='eager')`` takes two extra call arguments::

    rec, final = prop(wavelet, src, rec_loc, models=[vp],
                      initial_state={"p": p0, "pressure_prev": p_prev},
                      return_final_state=True)

``initial_state``
    A dict from wavefield name (a ``FieldSpec`` name or alias, e.g. ``p`` /
    ``pressure`` / ``h1`` and ``pressure_prev`` / ``h2`` for ``Acoustic``) to a
    tensor, or to the number 0 for a field that starts at zero.  Every field
    but the CPML memory ones has to be named, since one left at zero unnoticed
    is another state: ``Acoustic`` with ``p`` alone is a medium with a large
    initial velocity, not one at rest (:func:`at_rest` builds that one).  The
    CPML memory fields may be left out and then start at zero, which is exact
    as long as the wave has not reached the PML; to resume a rollout hand back
    the whole ``final_state``.  A NaN or Inf is refused.  The two levels of
    a second-order equation swapped are not: that state is the wave running
    backwards in time.

    It is the state step 0 reads: the record's column ``t`` and snapshot ``t``
    are the state after step ``t``, as without it, so the given state itself
    is not in the record.  Each tensor may require grad; the backward then
    also gives its gradient.  A tensor is laid out on one of three grids, with
    or without a leading shot axis (without one it is shared by every shot):

    * the model grid (the shape the propagator was built with): placed in the
      physical box, zero in the PML and in the stencil halo.  A field that is
      not small on the model's edge is cut there, and the cut radiates: above
      5 % of the field's peak a warning says so.  Taper it, or give it on the
      PML grid;
    * the PML grid ``prop.shape`` (a snapshot's grid): zero in the stencil halo;
    * the runtime grid (the PML grid grown by the stencil halo ``so // 2`` on
      every face, a final state's grid): taken as it is.

``return_final_state=True``
    Appends the state after the last step to what the call returns:
    ``(record, final_state)``, or ``(record, snapshots, final_state)`` with
    ``return_wavefield=True``.  ``final_state`` maps every wavefield's name
    to a ``(shots, *runtime_grid)`` tensor, still on the autograd graph.  It is
    on the runtime grid, halo included.  Most equations keep their fields zero
    on the halo, and a snapshot, which has it cropped, resumes a rollout bit
    for bit as well; Acoustic1st, ElasticTTI and Biot step the halo cells too,
    and there only ``final_state`` does.  Handing ``final_state`` back as ``initial_state`` with the next
    samples of the wavelet continues the rollout: bit for bit uncompiled, to
    float32 rounding under ``torch.compile``.  It is a
    :class:`WavefieldState`, a dict that knows the time step and grid spacing
    it was computed with: a propagator with others refuses it (the previous
    level of a second-order equation is one time step back).  A plain dict
    carries neither and is not checked.  Between segments whose gradient is
    not wanted hand back ``final_state.detach()``, or the graph of every
    segment so far stays in memory.

Without a source, give neither wavelet nor sources, and the number of steps::

    rec = prop(None, None, rec_loc, models=[vp], nt=600,
               initial_state=at_rest(prop, p0, [vp]))

The shots are then the receivers' leading axis.  With a wavelet the record is
the sum of the two (on the equations linear in the field).

In an inversion call :func:`at_rest` inside the loop: its state depends on the
model, and its graph is freed by the first backward.  The gradients of a state
and of a velocity differ by orders of magnitude, so give each its own step
length.

Only the finite-difference eager backend starts from a given state; impl='c',
PropJax, PropSEM and ModelParallel refuse both arguments.  On the eager backend
they are refused with a registered custom gradient or imaging condition and on
a boundary-fitted (curvilinear) grid.  A state that requires grad is refused on
the qP equations (AcousticVTI, AcousticTTI) unless they are built with
``s_gradient='exact'``: their default and 'frozen' backwards are by design not
the derivative of the forward in the field.

A field of the state must be zero on the cells the equation's step holds at
zero: the stencil halo on the edge of the runtime grid (which a state on the
model or the PML grid never touches), and with a free surface the air above a
topography and, on the velocity-stress equations, the normal stress (and the
Biot pressure) on the surface row.  Those cells are found by running one step
of the propagator itself from a random state, so the rule follows each
equation's own step (per-edge faces and 3-D included).  A halo value the step
overwrites without reading (the previous level of a second-order equation, the
Biot free-surface halo) is accepted and has no effect.

Under eager boundary saving the given state must be zero in the PML (and stencil
halo) and in the CPML memory fields: the reconstruction replaces both with
zeros.  Use ``memory=Full()`` or ``memory=Ckpt()`` for such a state.

:func:`at_rest` builds the state of a medium at rest with a given pressure or
stress.
"""
from __future__ import annotations

import warnings
from collections.abc import Mapping
from numbers import Real

import numpy as np
import torch
import torch.nn.functional as F

STATE_KEYS = ("initial_state", "return_final_state")

EAGER_INSTEAD = ("Use PropTorch(..., impl='eager') on the finite-difference equation, the one "
                 "backend that starts from a given state.")


def refuse_state_keys(kwargs, what, why="it starts every forward from zero",
                      instead=EAGER_INSTEAD):
    """Raise when ``kwargs`` holds ``initial_state=`` or
    ``return_final_state=`` (even at its default) on an entry point that does
    not honour them: ``what`` names it, ``why`` says why."""
    asked = [k for k in STATE_KEYS if k in kwargs]
    if not asked:
        return
    raise NotImplementedError(
        f"{' and '.join(k + '=' for k in asked)} is not supported by {what}: {why}. {instead}")


class WavefieldState(dict):
    """``{wavefield name: tensor}`` with the time step ``dt`` and the grid
    ``spacing`` (axis-major) it was computed with, which a propagator given it
    as ``initial_state`` compares with its own.  A dict built from it by hand
    carries neither; ``detach()`` keeps them."""

    def __init__(self, fields=(), dt=None, spacing=None):
        super().__init__(fields)
        self.dt = None if dt is None else float(dt)
        self.spacing = None if spacing is None else tuple(float(h) for h in spacing)

    def detach(self):
        """The same state off the autograd graph (no copy)."""
        return type(self)({n: t.detach() for n, t in self.items()}, self.dt, self.spacing)


# torch.load(..., weights_only=True), its default since 2.6, reads a saved state
if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([WavefieldState])


# ---------------------------------------------------------------------------
# eager backend (``_PropTorchEager``)
# ---------------------------------------------------------------------------

def source_free_call(prop, wavelet, sources, receivers, kwargs):
    """``(wavelet, sources)`` of a call on the eager ``prop``: as given, or for
    ``wavelet=None, sources=None`` a zero wavelet of ``nt`` samples at one cell
    of each shot.  Takes ``nt`` out of ``kwargs``."""
    asked = "nt" in kwargs
    nt = kwargs.pop("nt", None)
    if wavelet is not None and sources is not None:
        if asked:
            raise ValueError(
                "nt= is for a call without a source (wavelet=None, sources=None); with a wavelet its "
                "length is the number of steps. Leave nt out.")
        return wavelet, sources
    if wavelet is not None or sources is not None:
        given, left = ("a wavelet", "sources") if sources is None else ("sources", "wavelet")
        raise ValueError(
            f"{given} without {left}: give both, or neither with nt= and initial_state= for a forward "
            "from a given state without a source.")
    if kwargs.get("initial_state") is None:
        raise ValueError(
            "wavelet=None, sources=None without initial_state=: there is nothing to propagate. Give a "
            "wavelet and sources, or the state to start from.")
    if isinstance(nt, bool) or not isinstance(nt, (int, np.integer)) or nt < 1:
        raise ValueError(
            f"a call without a source needs nt=, the number of time steps (an int >= 1); got {nt!r}.")
    shape = tuple(int(n) for n in np.shape(receivers) or ())
    shots = shape[0] if len(shape) == 3 else 1      # another rank is refused with the shapes
    return torch.zeros(int(nt)), torch.zeros((shots, prop.ndim), dtype=torch.long)


def check_call(prop, initial_state, return_final_state, registered):
    """The refusals that do not depend on the state's values."""
    if not isinstance(return_final_state, bool):
        raise TypeError(f"return_final_state must be True or False; got {return_final_state!r}.")
    if initial_state is None and not return_final_state:
        return
    asked = "initial_state=" if initial_state is not None else "return_final_state=True"
    if registered:
        raise NotImplementedError(
            f"{asked} with a registered custom gradient or imaging condition: that call runs its "
            "own time loop, which starts from zero and keeps no state. Remove the condition "
            "(clear_gradients()) and use autograd's gradient, or call without the state.")
    if prop.curvilinear_grid is not None:
        raise NotImplementedError(
            f"{asked} on a boundary-fitted (curvilinear) grid: its state lives on the grid's own "
            "rows, and which of the two grids a given state is on is not settled yet. Use a "
            "Cartesian grid (topography= with the image method) for now.")
    if getattr(prop, "model_parallel", None) is not None:
        raise NotImplementedError(
            f"{asked} with domain decomposition (ModelParallel): the state would have to be split "
            "over the tiles. Run on one domain with impl='eager'.")
    if initial_state is not None and not isinstance(initial_state, Mapping):
        raise TypeError(
            "initial_state must be a dict from wavefield name to tensor; got "
            f"{type(initial_state).__name__}.")
    if isinstance(initial_state, WavefieldState):
        for what, made, own in (("dt", initial_state.dt, float(prop._dt)),
                                ("dh", initial_state.spacing, tuple(prop._grid_spacing))):
            if made is not None and not np.allclose(made, own, rtol=1e-6, atol=0.0):
                raise ValueError(
                    f"initial_state was computed with {what} = {made}, and this propagator has "
                    f"{what} = {own}: its fields are not a state of this grid and time step (the previous "
                    "level of a second-order equation is one time step back). Resume it on a propagator "
                    "with the same dt and dh, or resample the fields and pass them as a plain dict.")
    eq = prop.equation
    mode = getattr(eq, "s_gradient", None)
    if (initial_state is not None and mode not in (None, "exact") and torch.is_grad_enabled()
            and any(isinstance(v, torch.Tensor) and v.requires_grad for v in initial_state.values())):
        raise NotImplementedError(
            f"initial_state= that requires grad on {type(eq).__name__}(s_gradient={mode!r}): the "
            "qP step is nonlinear in the field (S_n takes its direction from the field's own "
            f"gradient), and the {mode!r} backward is by design not the derivative of the forward "
            "in the field, so the state's gradient would be wrong by tens of percent. Build the "
            f"equation with {type(eq).__name__}(s_gradient='exact') and memory=Full() for the "
            "state's gradient, or pass the state detached for the model gradient alone.")


def _physical_names(prop):
    """The wavefields that are not CPML memory fields."""
    return [n for n in prop.wavefield_names
            if not getattr(prop._wavefield_spec_index.get(n), "boundary_related", False)]


def _names(prop, names=None):
    out = []
    for name in prop.wavefield_names if names is None else names:
        spec = prop._wavefield_spec_index.get(name)
        aliases = tuple(getattr(spec, "aliases", ()) or ())
        out.append(f"{name} ({', '.join(aliases)})" if aliases else name)
    return ", ".join(out)


def _grids(prop):
    """``(runtime, pml, model)`` spatial shapes, and the ``F.pad`` padding that
    takes the PML grid and the model grid to the runtime grid."""
    halo = prop._runtime_fd_halo()
    runtime = tuple(int(s) for s in prop._runtime_shape())
    pml = tuple(int(s) for s in prop.shape)
    model = tuple(int(s) for s in prop._shape_phys)
    return runtime, pml, model, [halo, halo] * prop.ndim, list(prop._runtime_padding())


def on_runtime_grid(prop, key, value, batch_size, dtype=torch.float32):
    """``value`` (``initial_state[key]``) as a fresh ``(batch_size, 1,
    *runtime)`` tensor of the rollout's ``dtype`` on the propagator's device,
    through differentiable ops only (its gradient comes back to ``value``)."""
    if value is None:
        raise TypeError(f"initial_state[{key!r}] is None; give 0 to start the field at zero.")
    t = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    if not t.is_floating_point():
        raise TypeError(f"initial_state[{key!r}] must be a real floating-point tensor; got {t.dtype}.")
    nd = prop.ndim
    runtime, pml, model, halo_pad, model_pad = _grids(prop)
    expect = (f"the model grid {model}, the PML grid {pml} (prop.shape, a snapshot's grid) or the "
              f"runtime grid {runtime} (a final state's grid), optionally with a leading shot axis")
    if t.dim() not in (nd, nd + 1):
        raise ValueError(f"initial_state[{key!r}] has shape {tuple(t.shape)}; expected {expect}.")
    spatial = tuple(int(s) for s in t.shape[-nd:])
    if spatial == runtime:
        pad = None
    elif spatial == pml:
        pad = halo_pad
    elif spatial == model:
        pad = model_pad
    else:
        raise ValueError(f"initial_state[{key!r}] has shape {tuple(t.shape)}; expected {expect}.")
    if t.dim() == nd + 1 and t.shape[0] != batch_size:
        raise ValueError(
            f"initial_state[{key!r}] has {t.shape[0]} shots on its leading axis; this call has "
            f"{batch_size}. Pass one per shot, or drop the axis to share the state.")
    t = t.to(device=prop.dev, dtype=dtype)
    if pad is not None:
        t = F.pad(t, pad)
    t = t.reshape((-1, 1) + runtime).expand((batch_size, 1) + runtime)
    # a copy of its own: the rollout never aliases the caller's tensor
    return t.clone(memory_format=torch.contiguous_format)


# The field's largest value on the model's edge, over its peak, above which a
# state given on the model grid is reported as cut there.  A Gaussian cut at 4 %
# of its peak puts 0.4 % into the record, one cut at 14 % 1.5 %, at 88 % 25 %.
EDGE_RATIO = 0.05


def warn_cut_at_the_edge(prop, fields):
    """Warn when a field of ``{key: value}`` given on the model grid is not
    small next to an absorbing face: the zeros padded on beyond it are a step."""
    nd = prop.ndim
    model, pml = tuple(int(s) for s in prop._shape_phys), tuple(int(s) for s in prop.shape)
    if model == pml:
        return
    cut = []
    for key, value in fields.items():
        t = torch.as_tensor(value).detach()
        if t.dim() < nd or tuple(t.shape[-nd:]) != model:
            continue
        peak = float(t.abs().max())
        edge = max(float(t.select(t.dim() - nd + a, side).abs().max())
                   for a in range(nd) for side, pad in ((0, prop.pad[2 * a]), (-1, prop.pad[2 * a + 1]))
                   if pad > 0)
        if peak > 0 and edge > EDGE_RATIO * peak:
            cut.append(repr(key))
    if cut:
        # no number in the text: Python shows a repeated text once, not at every
        # iteration of an inversion
        warnings.warn(
            f"initial_state: {', '.join(cut)} above {EDGE_RATIO:.0%} of its peak on the edge of the model "
            "grid, next to an absorbing face. The PML beyond it starts at zero, so the field is cut there and "
            "the cut radiates into the record. Taper the field to zero at the edge, or give it on the PML "
            f"grid {pml} (prop.shape), where it can go on.", UserWarning, stacklevel=2)


def resolve(prop, initial_state, batch_size, dtype=torch.float32):
    """``{wavefield index: (B, 1, *runtime) tensor}`` of the given fields, in
    the rollout's ``dtype`` (the eager backend's, passed by it).  A field given
    as the number 0 is not in it: it starts from the rollout's own zeros."""
    if initial_state is None:
        return {}
    index = prop._wavefield_spec_index
    given, keys = {}, {}
    for key, value in initial_state.items():
        spec = index.get(key) if isinstance(key, str) else None
        if spec is None or spec.name not in prop.wavefield_names:
            raise ValueError(
                f"initial_state names {key!r}, which is not a wavefield of "
                f"{type(prop.equation).__name__}; its wavefields are {_names(prop)}.")
        k = prop.wavefield_names.index(spec.name)
        if k in keys:
            raise ValueError(
                f"initial_state names {spec.name!r} twice, as {keys[k]!r} and {key!r}.")
        keys[k] = key
        if isinstance(value, Real) and not isinstance(value, bool):
            if value != 0:
                raise ValueError(
                    f"initial_state[{key!r}] is the number {value!r}; the only number it takes is 0, for a "
                    "field that starts at zero. Give a tensor.")
            continue
        given[k] = on_runtime_grid(prop, key, value, batch_size, dtype)
        n_bad = int((~torch.isfinite(given[k].detach())).sum())
        if n_bad:
            raise ValueError(f"initial_state[{key!r}] has {n_bad} NaN or Inf value(s).")
    missing = [n for n in _physical_names(prop) if prop.wavefield_names.index(n) not in keys]
    if missing:
        raise ValueError(
            f"initial_state leaves out {_names(prop, missing)} of {type(prop.equation).__name__}. Only the "
            "CPML memory fields may be left out: any other one at zero is a state of its own (a "
            "second-order equation without its previous level starts with a large velocity). Give the "
            "field, or 0 to start it at zero; sweep.initial_state.at_rest builds the state of a medium at "
            "rest from its pressure or stress.")
    warn_cut_at_the_edge(prop, {keys[k]: initial_state[keys[k]] for k in given})
    return given


def check_held_cells(prop, given, step_once, dtype=torch.float32):
    """Refuse a given field that is non-zero where the equation's step holds it
    at zero: a free surface, or the halo on the grid's edge (``halo_keep``).
    ``step_once(fields)`` runs one source-free step of the rollout from
    ``{index: (B, 1, *runtime) tensor}`` (the other fields at zero) and returns
    the full fields after it.  Run from a random state, every cell it leaves at
    exactly zero is one the step zeroes whatever its input, so a state non-zero
    there is one no rollout produces.  The CPML memory fields are not checked
    here."""
    eq = prop.equation
    if not given or not (getattr(eq, "free_surface", False) or getattr(eq, "halo_keep", None) is not None):
        return
    plain = [k for k, n in enumerate(prop.wavefield_names)
             if not getattr(prop._wavefield_spec_index.get(n), "boundary_related", False)]
    if not any(k in given for k in plain):
        return
    shape = next(iter(given.values())).shape
    gen = torch.Generator().manual_seed(0)
    probe = {k: torch.randn(shape, generator=gen).to(device=prop.dev, dtype=dtype) for k in plain}
    with torch.no_grad():
        after = step_once(probe)
    for k in plain:
        if k not in given:
            continue
        held = after[k] == 0
        bad = held & given[k].detach().ne(0)
        if bool(bad.any()):
            name = prop.wavefield_names[k]
            n_bad = int(bad[0, 0].sum()) if bad.dim() > 2 else int(bad.sum())
            raise ValueError(
                f"initial_state[{name!r}] is non-zero on {n_bad} cell(s) that {type(eq).__name__} holds at "
                "zero after every step (the stencil halo on the edge of the runtime grid; with a free "
                "surface also the air above a topography, or the normal stress on the surface row), so no "
                "rollout reaches it. Zero those cells, or give the field on the model grid.")


def initial_wavefield(prop, given, shapes, dtype=torch.float32):
    """The eager state the rollout starts from: zeros of ``dtype``, with the
    given fields in place (split onto the CPML strips where the state keeps
    them there)."""
    strips = prop._strips
    if strips is None:
        return [given[k] if k in given else torch.zeros(shape, dtype=dtype, device=prop.dev)
                for k, shape in enumerate(shapes)]
    out = []
    for k in range(len(prop.wavefield_names)):
        slots = strips.slots(k)
        if k in given:
            out.extend(strips.split_full(k, given[k], name=prop.wavefield_names[k]))
        else:
            out.extend(torch.zeros(shapes[j], dtype=dtype, device=prop.dev) for j in slots)
    return out


def check_boundary_saving(prop, given):
    """Eager boundary saving rebuilds each step's input with the CPML memory
    zeroed and the PML band restored from the saved ring only, so a state that
    is non-zero in either is refused (the step-0 input itself is kept)."""
    if not given:
        return
    nd = prop.ndim
    halo = prop._runtime_fd_halo()
    runtime = tuple(int(s) for s in prop._runtime_shape())
    box = tuple(slice(prop.pad[2 * a] + halo, runtime[a] - prop.pad[2 * a + 1] - halo) for a in range(nd))
    advice = ("Use memory=Full() or memory=Ckpt(), whose backward differentiates the rollout itself, "
              "or a state that is zero outside the model grid.")
    for k, f in given.items():
        name = prop.wavefield_names[k]
        spec = prop._wavefield_spec_index.get(name)
        g = f.detach()
        if getattr(spec, "boundary_related", False):
            if bool(g.ne(0).any()):
                raise NotImplementedError(
                    f"initial_state[{name!r}] (a CPML memory field) is non-zero under eager boundary "
                    f"saving, whose reconstruction takes the memory fields as zero. {advice}")
            continue
        outside = g.clone()
        outside[(Ellipsis,) + box] = 0
        if bool(outside.ne(0).any()):
            raise NotImplementedError(
                f"initial_state[{name!r}] is non-zero outside the model grid (in the PML or the "
                "stencil halo) under eager boundary saving, whose reconstruction is exact only "
                f"inside it. {advice}")


def final_state(prop, wavefield):
    """The :class:`WavefieldState` ``{wavefield name: (B, *runtime) tensor}``
    after the last step (full grid, halo included, on the autograd graph)."""
    fields = prop._full_wavefields(wavefield)
    return WavefieldState({name: f.squeeze(1) for name, f in zip(prop.wavefield_names, fields)},
                          dt=prop._dt, spacing=prop._grid_spacing)


# ---------------------------------------------------------------------------
# public helper
# ---------------------------------------------------------------------------

# aliases of the fields that are zero in a medium at rest
_RATE_ALIASES = ("velocity_", "momentum_", "darcy_flux_")


def _by_hand(eq, names):
    return NotImplementedError(
        f"at_rest covers second-order equations with one (now, previous) field pair and velocity-stress "
        f"ones; {type(eq).__name__} has the fields {names}. Build its initial_state by hand (both time "
        "levels of a displacement or pressure alike, to first order in dt).")


def _field_of(prop, key):
    spec = prop._wavefield_spec_index.get(key) if isinstance(key, str) else None
    if spec is None or spec.name not in prop.wavefield_names:
        raise ValueError(f"at_rest was given {key!r}, which is not a wavefield of "
                         f"{type(prop.equation).__name__}; its wavefields are {_names(prop)}.")
    return spec


def _at_rest_first_order(prop, p0):
    """Every velocity (momentum, Darcy flux) at zero, the given fields as they
    are, the rest at zero."""
    eq, physical = prop.equation, _physical_names(prop)

    def is_rate(name):
        spec = prop._wavefield_spec_index[name]
        return any(a.startswith(_RATE_ALIASES) for a in getattr(spec, "aliases", ()) or ())

    others = [n for n in physical if not is_rate(n)]
    if len(others) == len(physical):
        raise _by_hand(eq, physical)
    if not isinstance(p0, Mapping):
        if len(others) != 1:
            raise TypeError(
                f"at_rest on {type(eq).__name__} takes a dict from field name to tensor, e.g. "
                f"{{{others[0]!r}: ...}}: one tensor does not say which of {others} it is.")
        p0 = {others[0]: p0}
    state = dict.fromkeys(physical, 0)
    seen = {}
    for key, value in p0.items():
        name = _field_of(prop, key).name
        if name not in others:
            raise ValueError(
                f"at_rest was given {key!r}; it takes the fields a medium at rest can hold, {others}, and "
                "sets the velocities to zero. Pass a moving state as initial_state directly.")
        if name in seen:
            raise ValueError(f"at_rest was given {name!r} twice, as {seen[name]!r} and {key!r}.")
        seen[name] = key
        state[name] = value
    return state


def at_rest(prop, p0, models=None, start=None):
    """The ``initial_state`` of a medium at rest with field ``p0`` at t = 0.

    Second-order equations with one (now, previous) field pair (the acoustic
    ``h1`` / ``h2``): ``p0`` is the pressure, a tensor or ``{"p": tensor}``.
    Step 0 computes u^1 = 2u^0 - u^-1 + L u^0, so the previous level u^-1 sets
    the initial velocity:

    * ``start="taylor"`` (what ``None`` means here): u^-1 = u^0 + L u^0 / 2, so
      u^1 = u^0 + L u^0 / 2, the Taylor step u(dt) = u(0) + dt^2 u_tt(0) / 2 of
      zero initial velocity (second order in dt).  It is taken from the
      equation's own step S, run once from (u^0, u^0) without a source:
      S = u^0 + L u^0, and u^-1 = (u^0 + S) / 2.  Both fields come back on the
      runtime grid, in a ``WavefieldState`` (they hold for this dt only).
    * ``start="repeat"``: u^-1 = u^0, so u^1 = u^0 + L u^0: p_t(0) = 0 only to
      first order in dt.  Both fields are ``p0`` as given.

    First-order (velocity-stress) equations: ``p0`` is a dict of the stresses
    or the pressure, ``{"sxx": sxx0, "szz": szz0}`` for ``Elastic`` (a tensor
    alone where there is one such field, ``Acoustic1st``'s ``p``).  The
    velocities, the attenuation memory variables and any stress left out are
    zero.  The velocities live half a step before t = 0, so the medium is at
    rest to first order in dt.  ``start`` does not apply and is refused, and
    ``models`` is not needed.

    ``p0`` is on any grid ``initial_state`` takes (model, PML or runtime),
    with or without a shot axis, and may require grad, as may ``models`` (the
    ``taylor`` state is differentiable in both).  ``prop`` is an eager
    ``PropTorch``; the step runs on it, with its memory strategy.  Returns a
    dict to pass as ``initial_state``.
    """
    from sweep.equations.base import SecondOrderEquation
    if start not in (None, "taylor", "repeat"):
        raise ValueError(f"start must be 'taylor' or 'repeat'; got {start!r}.")
    backend = getattr(prop, "_backend_impl", prop)
    if not hasattr(backend, "_strips"):
        raise NotImplementedError(
            f"at_rest builds a state for the eager backend; this propagator runs "
            f"impl={getattr(prop, 'impl', type(prop).__name__)!r}. {EAGER_INSTEAD}")
    if not isinstance(prop.equation, SecondOrderEquation):
        if start is not None:
            raise ValueError(
                f"start={start!r} is the previous time level of a second-order equation; "
                f"{type(prop.equation).__name__} is first order and starts from zero velocities. Leave "
                "start out.")
        return _at_rest_first_order(backend, p0)
    pair = _physical_names(backend)
    if len(pair) != 2:
        raise _by_hand(prop.equation, pair)
    now, prev = pair
    if isinstance(p0, Mapping):
        if len(p0) != 1 or _field_of(backend, next(iter(p0))).name != now:
            raise ValueError(
                f"at_rest on {type(prop.equation).__name__} takes the one field {_names(backend, [now])}; got "
                f"{list(p0)}. The previous level is what it computes.")
        p0 = next(iter(p0.values()))
    if start == "repeat":
        return {now: p0, prev: p0}
    p0 = p0 if isinstance(p0, torch.Tensor) else torch.as_tensor(p0)
    nd = prop.ndim
    shots = int(p0.shape[0]) if p0.dim() == nd + 1 else 1
    u0 = on_runtime_grid(backend, "p0", p0, shots).squeeze(1)
    warn_cut_at_the_edge(backend, {"p0": p0})
    receivers = torch.zeros((shots, 1, nd), dtype=torch.long)
    _, final = prop(None, None, receivers, models=models, nt=1,
                    initial_state={now: u0, prev: u0}, return_final_state=True)
    u_prev = 0.5 * (u0 + final[now])
    if p0.dim() == nd:
        u0, u_prev = u0[0], u_prev[0]
    return WavefieldState({now: u0, prev: u_prev}, dt=final.dt, spacing=final.spacing)
