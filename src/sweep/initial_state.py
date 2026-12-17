"""A forward started from a given wavefield state.

``PropTorch(..., impl='eager')`` takes two extra call arguments::

    rec, final = prop(wavelet, src, rec_loc, models=[vp],
                      initial_state={"p": p0, "pressure_prev": p_prev},
                      return_final_state=True)

``initial_state``
    A dict from wavefield name (a ``FieldSpec`` name or alias, e.g. ``p`` /
    ``pressure`` / ``h1`` and ``pressure_prev`` / ``h2`` for ``Acoustic``) to a
    tensor; a field left out starts at zero.  It is the state step 0 reads: the
    record's column ``t`` and snapshot ``t`` are the state after step ``t``, as
    without it.  Each tensor may require grad; the backward then also gives
    its gradient.  A tensor is laid out on one of three grids, with or without
    a leading shot axis (without one it is shared by every shot):

    * the model grid (the shape the propagator was built with): placed in the
      physical box, zero in the PML and in the stencil halo;
    * the PML grid ``prop.shape`` (a snapshot's grid): zero in the stencil halo;
    * the runtime grid (the PML grid grown by the stencil halo ``so // 2`` on
      every face, a final state's grid): taken as it is.

``return_final_state=True``
    Appends the state after the last step to what the call returns:
    ``(record, final_state)``, or ``(record, snapshots, final_state)`` with
    ``return_wavefield=True``.  ``final_state`` maps every wavefield's name
    to a ``(shots, *runtime_grid)`` tensor, still on the autograd graph.  It is
    on the runtime grid, halo included, because the eager step updates the
    halo cells as well (the stencil reads the zeros beyond them), so a state
    with its halo cropped -- a snapshot -- does not resume a rollout bit for
    bit.  Handing ``final_state`` back as ``initial_state`` with the next
    samples of the wavelet continues the rollout exactly.

Only the finite-difference eager backend starts from a given state; impl='c',
PropJax, PropSEM and ModelParallel refuse both arguments.  On the eager backend
they are refused with a registered custom gradient or imaging condition and on
a boundary-fitted (curvilinear) grid.  A state that requires grad is refused on
the qP equations (AcousticVTI, AcousticTTI) unless they are built with
``s_gradient='exact'``: their default and 'frozen' backwards are by design not
the derivative of the forward in the field.  With a free surface, a field of the
state must be zero on the cells the surface holds at zero after every step: the
stencil halo of a free face and the air above a topography for the
second-order equations, the normal stress (and the Biot pressure) on the
surface row for the velocity-stress ones.  Those cells are found by running
one step of the propagator itself from a random state, so the rule follows
each equation's own surface (per-edge faces and 3-D included).  The halo of a
velocity-stress surface is not held at zero, but its step never reads it (the
image method rebuilds it from the interior), so a value there, a final state's
included, is accepted and has no effect.  Under eager boundary saving the given state must be zero in the
PML (and stencil halo) and in the CPML memory fields: the reconstruction
replaces both with zeros.  Use ``memory=Full()`` or ``memory=Ckpt()`` for
such a state.

:func:`at_rest` builds the state of a medium at rest with a given pressure.
"""
from __future__ import annotations

from collections.abc import Mapping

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


# ---------------------------------------------------------------------------
# eager backend (``_PropTorchEager``)
# ---------------------------------------------------------------------------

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


def _names(prop):
    out = []
    for name in prop.wavefield_names:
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
        raise TypeError(f"initial_state[{key!r}] is None; leave the field out to start it at zero.")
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


def resolve(prop, initial_state, batch_size, dtype=torch.float32):
    """``{wavefield index: (B, 1, *runtime) tensor}`` of the given fields, in
    the rollout's ``dtype`` (the eager backend's, passed by it)."""
    if not initial_state:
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
        if k in given:
            raise ValueError(
                f"initial_state names {spec.name!r} twice, as {keys[k]!r} and {key!r}.")
        keys[k] = key
        given[k] = on_runtime_grid(prop, key, value, batch_size, dtype)
    return given


def check_free_surface(prop, given, step_once, dtype=torch.float32):
    """Refuse a given field that is non-zero where a free surface holds it at
    zero.  ``step_once(fields)`` runs one source-free step of the rollout from
    ``{index: (B, 1, *runtime) tensor}`` (the other fields at zero) and returns
    the full fields after it.  Run from a random state, every cell it leaves at
    exactly zero is one the step zeroes whatever its input: the surface's own
    condition, which no forward reaches past, so a state non-zero there is one
    no rollout produces.  The CPML memory fields are not checked here."""
    eq = prop.equation
    if not given or not getattr(eq, "free_surface", False):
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
                f"initial_state[{name!r}] is non-zero on {n_bad} cell(s) the free surface of "
                f"{type(eq).__name__} holds at zero after every step (the stencil halo of a free "
                "face or the air above a topography for a second-order equation, the normal stress "
                "on the surface row for a velocity-stress one), so no rollout reaches it. Zero those "
                "cells, or build the propagator with free_surface=False.")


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
    """``{wavefield name: (B, *runtime) tensor}`` of the state after the last
    step (full grid, halo included, on the autograd graph)."""
    fields = prop._full_wavefields(wavefield)
    return {name: f.squeeze(1) for name, f in zip(prop.wavefield_names, fields)}


# ---------------------------------------------------------------------------
# public helper
# ---------------------------------------------------------------------------

def _second_order_pair(eq):
    from sweep.equations.base import SecondOrderEquation
    specs = list(getattr(eq, "field_specs", []))
    pair = [s.name for s in specs if not getattr(s, "boundary_related", False)]
    if not isinstance(eq, SecondOrderEquation) or len(pair) != 2:
        raise NotImplementedError(
            f"at_rest covers second-order equations with one (now, previous) field pair; "
            f"{type(eq).__name__} has the fields {[s.name for s in specs]}. Build its initial_state "
            "by hand. On a first-order (velocity-stress) equation, give the pressure or stress and "
            "leave the velocities at zero: that is the medium at rest to first order in dt.")
    return pair


def at_rest(prop, p0, models=None, start="taylor"):
    """The ``initial_state`` of a medium at rest with field ``p0`` at t = 0.

    For a second-order equation with one (now, previous) field pair (the
    acoustic ``h1`` / ``h2``): step 0 computes u^1 = 2u^0 - u^-1 + L u^0, so
    the previous level u^-1 sets the initial velocity.

    * ``start="taylor"`` (default): u^-1 = u^0 + L u^0 / 2, so u^1 = u^0 + L u^0 / 2,
      the Taylor step u(dt) = u(0) + dt^2 u_tt(0) / 2 of zero initial velocity
      (second order in dt).  It is taken from the equation's own step S, run
      once from (u^0, u^0) without a source: S = u^0 + L u^0, and
      u^-1 = (u^0 + S) / 2.  Both fields come back on the runtime grid.
    * ``start="repeat"``: u^-1 = u^0, so u^1 = u^0 + L u^0: p_t(0) = 0 only to
      first order in dt.  Both fields are ``p0`` as given.

    ``p0`` is on any grid ``initial_state`` takes (model, PML or runtime),
    with or without a shot axis, and may require grad, as may ``models`` (the
    ``taylor`` state is differentiable in both).  ``prop`` is an eager
    ``PropTorch``; the step runs on it, with its memory strategy.  Returns a
    dict to pass as ``initial_state``.
    """
    if start not in ("taylor", "repeat"):
        raise ValueError(f"start must be 'taylor' or 'repeat'; got {start!r}.")
    now, prev = _second_order_pair(prop.equation)
    if start == "repeat":
        return {now: p0, prev: p0}
    backend = getattr(prop, "_backend_impl", prop)
    if not hasattr(backend, "_strips"):
        raise NotImplementedError(
            f"at_rest runs one step of the eager backend; this propagator runs "
            f"impl={getattr(prop, 'impl', type(prop).__name__)!r}. {EAGER_INSTEAD}")
    p0 = p0 if isinstance(p0, torch.Tensor) else torch.as_tensor(p0)
    nd = prop.ndim
    shots = int(p0.shape[0]) if p0.dim() == nd + 1 else 1
    u0 = on_runtime_grid(backend, "p0", p0, shots).squeeze(1)
    wavelet = torch.zeros(1)
    sources = torch.zeros((shots, nd), dtype=torch.long)
    receivers = torch.zeros((shots, 1, nd), dtype=torch.long)
    _, final = prop(wavelet, sources, receivers, models=models,
                    initial_state={now: u0, prev: u0}, return_final_state=True)
    u_prev = 0.5 * (u0 + final[now])
    if p0.dim() == nd:
        u0, u_prev = u0[0], u_prev[0]
    return {now: u0, prev: u_prev}
