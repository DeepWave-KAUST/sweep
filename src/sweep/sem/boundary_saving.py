"""Pure-PyTorch boundary-saving wavefield reconstruction for the SEM backend.

Cuts the backward-pass peak memory from ``O(nt · n_global)`` (full autograd
tape) to ``O(nt · |interface ring| + few frames)`` by *reconstructing* the
forward wavefield in reverse time during backward.

Class structure mirrors the FD eager path (``sweep.propagator
._eager_boundary_saving``):

* :class:`SEMReconState` — per-rollout state (``batch=B`` for the multi-shot
  march): a pre-allocated per-step
  interface-ring buffer plus ``frame``, the current reconstructed positional
  field tuple, marched backward through the reverse pass. Per-rollout (no
  globals) → multi-shot / re-entrant safe.
* :class:`_SEMBoundarySaveStep` — one time step as a custom ``autograd.Function``.
  Forward runs ``eq.step`` under ``no_grad`` and stores only the boundary ring.
  Backward reconstructs the step's input via ``eq.reverse_step``, restores the
  ring, then re-runs ``eq.bs_recompute`` under autograd; **PyTorch's engine
  threads the per-step adjoint** to the previous step and accumulates the model
  / source gradients.

The state is the equation's positional field tuple (see ``fields.py``); which
fields carry the propagated adjoint vs. are CPML memory (zeroed in reverse) is
read from ``field_specs`` (``boundary_related``). The equation owns the two
physics-specific pieces:

* ``eq.reverse_step(fields, src, dt) -> in_fields`` — exact primal reverse, CPML
  memory zeroed (swap2nd for 2nd-order, substep for velocity-stress).
* ``eq.bs_model_tensors()`` / ``eq.bs_recompute(fields, src, dt, leaves)`` — the
  model-dependent leaves to differentiate, and a forward recompute with them
  substituted (for the per-step VJP).
* ``eq.bs_ring_save`` (field indices) / ``eq.bs_ring_restore``
  (``(field_idx, save_slot, offset)``) — the interface-ring bookkeeping.
* ``eq.bs_pin_fields`` (optional) — fields whose step output the per-step VJP
  pins to the ring (``bs_recompute(..., target=...)``, :func:`pin_to_ring`):
  for equations whose band state the ring does not hold (the velocity-stress
  forms' element-local stresses and memories, the second-order acoustic
  forms' C-PML memories).

The non-reversible CPML band is zeroed and the one-element interior interface
ring restored, so the lossless interior reconstructs exactly (the PML-region
gradient is not reconstructed — same design as FD / SPECFEM; FWI masks it).
"""

from __future__ import annotations

import copy

import torch

from .._compile import compile_or_fallback
from ._assembly import scatter_point_sources
from .fields import BAND_LAYOUTS


def _guard_create_graph(tensors):
    """``tensors`` (the model leaves, the wavelet) with those that require grad
    routed through a ``CreateGraphGuard`` that refuses ``create_graph=True``.

    Each step's backward re-runs the step on detached copies and returns its
    gradients off the tape, so a second derivative came back wrong without an
    error. The refusal sits on the input side, which a backward reaches last:
    raising in one of the per-step nodes instead leaves the rest of the
    engine's work queued (see ``sweep.propagator._second_order``)."""
    if not torch.is_grad_enabled():
        return list(tensors)
    idx = [i for i, t in enumerate(tensors) if t.requires_grad]
    if not idx:
        return list(tensors)
    from sweep.propagator._second_order import (SEM_HESSIAN_ALTERNATIVES, CreateGraphGuard,
                                                refuse_create_graph)

    def check(ctx):
        refuse_create_graph(
            "PropSEM impl='eager' with memory=BoundarySaving()",
            "its backward reconstructs each step's input from the saved boundary and "
            "re-runs the step on detached copies", instead=SEM_HESSIAN_ALTERNATIVES)

    out = list(tensors)
    for i, t in zip(idx, CreateGraphGuard.apply(check, *[tensors[i] for i in idx])):
        out[i] = t
    return out


# Per-step source assembly shared by the BS forward / reverse / VJP. ``wav`` is
# the differentiable per-step source arg(s): a list of ``n_src`` field scalars in
# the shared-wavelet mode (one summed ``(n_global,)`` pattern per source field),
# or a single ``(P,)`` per-source amplitude slice in the FD source-encoding mode
# (``cfg["per_source"]`` — scatter ``Σ_k stamp_k·s_k(t)`` over the P sources).
def _assemble_src(cfg, wav):
    if cfg["per_source"]:
        return scatter_point_sources(cfg["src_G"], cfg["src_W"], wav[0], cfg["like"])
    return [p * w for p, w in zip(cfg["src_patterns"], wav)]


# --------------------------------------------------------------------------- #
# CPML node bookkeeping: absorbing nodes + the interior interface ring.
# --------------------------------------------------------------------------- #
# The profile coefficients that are non-zero exactly where a node damps:
# inside the band, and zero in the model. The derivative profiles
# (``dbx_dx`` ...) are not among them: they come from ``np.gradient``, which
# carries them one node out, onto the model edge. On the band's inner face
# itself even these are only zero up to the coordinate round-off (measured
# b_z = -3.8e-16 on a top edge line), which model_node_mask steps around.
STRICT_PROFILE_NAMES = ("b_x", "b_y", "b_z", "node_in_pml")
PROFILE_NAMES = STRICT_PROFILE_NAMES + ("dbx_dx", "dby_dy", "dbz_dz")


def profile_node_mask(coefs, ibool, n_global):
    """``(n_global,)`` bool: is any of ``coefs`` non-zero at the node? Each
    coefficient is global-node ``(n_global,)`` (acoustic) or element-local
    ``ibool``-shaped (elastic), in 2-D ``(E, g, g)`` or 3-D ``(E, g, g, g)``;
    an element-local one counts at a node if any of its copies is non-zero."""
    device = ibool.device
    out = torch.zeros(n_global, dtype=torch.bool, device=device)
    for v in coefs:
        v = v.to(device)
        if tuple(v.shape) == (n_global,):
            out |= v != 0
        elif tuple(v.shape) == tuple(ibool.shape):
            out[ibool[v != 0]] = True
        else:
            raise ValueError(
                f"unexpected CPML coefficient shape {tuple(v.shape)}")
    return out


def _interior_slots(ibool):
    """The element-INTERIOR GLL nodes (off every face) of an ``ibool``-shaped
    tensor's trailing axes, as an index for ``x[(slice(None),) + idx]``. With
    no interior node (two GLL points per axis) the whole element."""
    g = ibool.shape[1]
    sl = slice(1, g - 1) if g > 2 else slice(None)
    return (slice(None),) + (sl,) * (ibool.dim() - 1)


def model_node_mask(coefs, ibool, n_global):
    """``(n_global,)`` bool: the MODEL's nodes, i.e. every node of every
    element outside the absorbing band (its edge line included).

    An element is in the band when one of ``coefs`` -- the strict profile,
    :data:`STRICT_PROFILE_NAMES` -- is non-zero at one of its INTERIOR GLL
    nodes. Those sit a fraction of an element away from any face, so the
    test never reads the band's inner face, where the profile is zero only up
    to round-off: reading it there would flip edge nodes in and out of the
    band one by one.

    Element adjacency, so it needs the whole mesh: a DD strip slices this
    mask from the global one (``dd._strip_model_nodes``)."""
    E = ibool.shape[0]
    inner = _interior_slots(ibool)
    band_el = torch.zeros(E, dtype=torch.bool, device=ibool.device)
    for v in coefs:
        v = v.to(ibool.device)
        if tuple(v.shape) == (n_global,):
            band_el |= (v[ibool[inner]] != 0).reshape(E, -1).any(1)
        elif tuple(v.shape) == tuple(ibool.shape):
            band_el |= (v[inner] != 0).reshape(E, -1).any(1)
        else:
            raise ValueError(
                f"unexpected CPML coefficient shape {tuple(v.shape)}")
    model = torch.zeros(n_global, dtype=torch.bool, device=ibool.device)
    model[ibool[~band_el].reshape(-1)] = True
    return model


def model_nodes(eq):
    """``(n_global,)`` bool: :func:`model_node_mask` of ``eq``'s strict C-PML
    profile, the mask :func:`cpml_node_masks` builds the rim with."""
    cp = eq.cpml
    coefs = [v for v in (getattr(cp, nm, None) for nm in STRICT_PROFILE_NAMES)
             if v is not None]
    return model_node_mask(coefs, eq.mesh.ibool, eq.mesh.n_global)


def cpml_node_masks(eq) -> tuple[torch.Tensor, torch.Tensor]:
    """``(cpml_zero_idx, interface_save_idx)`` Long index tensors over global
    nodes. Active = any of the CPML *input* coefficients ``b_{x,y,z}`` /
    ``db*_d*`` nonzero (exactly zero outside the band — NOT the decay coef ``a``,
    which is ~1 everywhere): those nodes are zeroed in the reverse march. The
    second tensor is what is stored and restored; see :func:`band_from_active`.
    Both empty when there is no CPML.

    Dimension-agnostic: the coefficient tensors are either global-node
    ``(n_global,)`` (acoustic) or element-local ``ibool``-shaped (elastic), in
    2-D ``(E, g, g)`` or 3-D ``(E, g, g, g)``; ``b_y`` / ``dby_dy`` are simply
    absent in 2-D. The SPECFEM-style *elastic* profile carries no ``b_*`` at all
    (its stretch lives in ``Sx*``/``zx*``/``l*``) and marks its band with the
    element-local bool ``node_in_pml`` — without it the elastic band would be
    reported empty and boundary saving would silently skip band restore.

    ``eq.bs_band_mode`` selects what the second tensor covers:

    * ``"full"`` (default) — active nodes plus their one-element rim.
    * ``"rim"`` — the nodes of the band's first element layer only, the
      layer that touches the model. Its size goes with the band's perimeter
      times one element, not times the band thickness: measured 4.8x less
      peak memory than ``"full"`` on a 97x193 grid with a 5-element band
      (acoustic, impl='c'), more with a thicker band.

    Both give the full-tape gradient everywhere in the model, its edge
    included."""
    mesh = eq.mesh
    n_global = mesh.n_global
    device = mesh.ibool.device
    cp = getattr(eq, "cpml", None)   # bare-only equations have no attr
    if cp is None:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty

    def coefs(names):
        return [v for v in (getattr(cp, nm, None) for nm in names)
                if v is not None]

    active = profile_node_mask(coefs(PROFILE_NAMES), mesh.ibool, n_global)
    if not bool(active.any()):
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty
    model = model_node_mask(coefs(STRICT_PROFILE_NAMES), mesh.ibool, n_global)
    band, _ = band_from_active(active, mesh.ibool.reshape(mesh.n_elements, -1),
                               getattr(eq, "bs_band_mode", "full"), model)
    # never zero a model node the ring does not restore: np.gradient leaves
    # round-off (1.8e-17) on the derivative profile one GLL node INTO the
    # model, which made those nodes "active". The full band stores them; the
    # rim does not, and the reverse march rebuilds them exactly.
    active &= ~model | band
    return (torch.nonzero(active, as_tuple=False).reshape(-1),
            torch.nonzero(band, as_tuple=False).reshape(-1))


def band_from_active(active, elem_nodes, mode="full", model=None):
    """The C-PML ring's node mask, from the mask of nodes the profile damps.

    ``'full'`` is those nodes PLUS their one-element rim. The step is linear
    in the fields, so the adjoint propagation never needed the band values --
    but the MODEL gradients are bilinear (field x adjoint), and the band
    elements' contributions fold back into the interior edge pixels through
    the model-padding edge extension. Restoring the whole band exactly is what
    makes the boundary-saved gradient equal the full-tape one.

    ``'rim'`` is every node of the band's FIRST element layer: the elements
    holding both a ``model`` node (:func:`model_node_mask`) and a node that is
    not one. Its inner edge is the model's edge line, and the reverse march
    rebuilds the model's own nodes once that is restored; on the acoustic
    paths the ring pins the force on those nodes from the field it holds
    there, and for the acoustic ``vp`` gradient the edge line alone already
    gives the full tape (a ring without the layer's other nodes matches it to
    the run-to-run floor, one without the edge line does not; see
    ``test_sem_bs_rim.py``). The rest of the layer is for what reads the band
    elements touching the model inside the element: the elastic path, which
    does not pin and takes the force on the edge line from the layer's fields
    and element memories, and the stiffness-type gradients (``rho`` on the
    coupled path, ``vs`` on SH). Deeper band elements hold no model node and
    stay out of the gradient (``PropSEM._interp_to_gll``).

    ``model`` cannot be read off ``active``: the ``np.gradient`` derivative
    profiles mark the model's edge line too. The old rim (the nodes of
    elements touching ``active``, minus ``active``) therefore stored the
    model's outermost element instead of the band's first, with the edge
    line zeroed, and that whole element's gradient was wrong (cos 0.65
    against the full tape, acoustic, impl='c'). Given ``model``, the test is
    per element on per-node data, so DD strips sharing a cut agree on it.

    Returns ``(band mask, which elements touch the active set)``. Four callers
    built this by hand with four copies of the refusal below -- the eager node
    masks, the DD node band, the DD elastic pin marker, and the coupled path's
    two domains.
    """
    has = active[elem_nodes].any(1)
    band = torch.zeros_like(active)
    if mode == "full":
        band[elem_nodes[has].reshape(-1)] = True
    elif mode == "rim":
        if model is None:
            raise TypeError("bs_band_mode='rim' needs the model node mask")
        in_band = ~model[elem_nodes]
        layer = in_band.any(1) & (~in_band).any(1)
        band[elem_nodes[layer].reshape(-1)] = True
        if active.any() and not band.any():
            raise ValueError(
                "bs_band_mode='rim' has nothing to store here: the C-PML band "
                f"covers every one of the {active.numel()} nodes, so there is "
                "no interface line between it and an interior. Enlarge the "
                "interior (more elements) or thin the band (a smaller "
                "abcn), or use bs_band_mode='full'.")
    else:
        raise ValueError(f"bs_band_mode must be 'full' or 'rim', got {mode!r}")
    return band, has


def cpml_band_element_mask(eq) -> torch.Tensor:
    """``(E,)`` bool: does this element touch the C-PML band?

    The index list (:func:`cpml_band_elements`) is what the ring saving wants;
    the MASK is what a kernel wants, because the element kernels launch one
    block per element and can then take an interior fast path with no warp
    divergence at all. Same computation, so the two cannot disagree.
    """
    mesh = eq.mesh
    device = mesh.ibool.device
    n_global = mesh.n_global
    cp = getattr(eq, "cpml", None)
    if cp is None:
        return torch.zeros(mesh.n_elements, dtype=torch.bool, device=device)
    active = torch.zeros(n_global, dtype=torch.bool, device=device)
    elem_shape = tuple(mesh.ibool.shape)
    for name in ("b_x", "b_y", "b_z", "dbx_dx", "dby_dy", "dbz_dz",
                 "node_in_pml"):
        v = getattr(cp, name, None)
        if v is None:
            continue
        v = v.to(device)
        if tuple(v.shape) == (n_global,):
            active |= v != 0
        elif tuple(v.shape) == elem_shape:
            active[mesh.ibool[v != 0]] = True
    return active[mesh.ibool.reshape(mesh.n_elements, -1)].any(dim=1)


def cpml_band_elements(eq) -> torch.Tensor:
    """Long tensor of element indices touching the CPML band (any active node).

    The elastic 2nd-order displacement form keeps its six CPML memory fields
    element-local ``(E, g, g, 2)``; they are exactly zero outside the band, so
    only these band ELEMENTS need ring-saving (``bs_elem_ring_save``). Empty
    when there is no CPML."""
    device = eq.mesh.ibool.device
    has = cpml_band_element_mask(eq)
    if not bool(has.any()):
        return torch.empty(0, dtype=torch.long, device=device)
    return torch.nonzero(has, as_tuple=False).reshape(-1)


def cpml_ring_elements(eq) -> torch.Tensor:
    """The band elements whose element-local C-PML memories the ring holds.

    ``bs_band_mode='full'``: every band element (:func:`cpml_band_elements`).
    ``'rim'``: the band's first element layer only, the elements all of whose
    nodes the node ring holds (:func:`cpml_node_masks`). The step is linear in
    the fields, so the adjoint never reads the memories' values; the model
    gradient does, through the force on the nodes of the elements that hold
    them. On the model's edge line that is the first layer; a deeper element
    holds no model node, and its gradient is not reconstructed in rim mode
    anyway (its displacement is not ringed). Zeroing every deeper element's
    memories left the eager float64 gradient bit-for-bit unchanged, ringing
    the first layer only the impl='c' one within its run-to-run noise, at a
    ninth of the element ring on a 201x401 grid with a 40-node band."""
    elems = cpml_band_elements(eq)
    if getattr(eq, "bs_band_mode", "full") != "rim" or not elems.numel():
        return elems
    mesh = eq.mesh
    return ring_held_elements(elems, cpml_node_masks(eq)[1],
                              mesh.ibool.reshape(mesh.n_elements, -1),
                              mesh.n_global)


def ring_held_elements(elems, ring_idx, elem_nodes, n_global):
    """The elements of ``elems`` all of whose nodes are in the node ring
    ``ring_idx`` (node indices; ``elem_nodes`` the ``(E, m)`` element-to-node
    table of the same numbering, ``n_global`` its node count). Under
    ``bs_band_mode='rim'`` that is the band's first element layer -- what
    :func:`cpml_ring_elements` rings, and what the C drivers' element rings
    hold (single domain and per strip)."""
    dev = elems.device
    ring = torch.zeros(int(n_global), dtype=torch.bool, device=dev)
    ring[ring_idx.to(dev)] = True
    return elems[ring[elem_nodes.to(dev)[elems]].all(1)]


# --------------------------------------------------------------------------- #
# Per-rollout reconstruction state (positional).
# --------------------------------------------------------------------------- #
# The spellings ``bs_store_dtype`` accepts on the EAGER ring: the C ring's set
# (``prop_c._band_store``), fp32/bf16/int8, and they must FAIL the same way --
# the eager side used to pass the argument straight to ``torch.zeros``, so
# "bf16", which the C path accepts, came back as a TypeError from inside the ring
# allocator instead of a ValueError naming the option. fp16 is refused: the ring
# was a plain fp16 cast, which flushes the SEM's small field values to zero (2-D
# elastic gradients off by 15% with a unit source), where bf16 keeps fp32's range.
_STORE_DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "int8": torch.int8}


def _store_dtype(store):
    """``bs_store_dtype`` -> a torch dtype, or ``None`` for the compute dtype."""
    if store is None or (isinstance(store, torch.dtype) and store is not torch.float16):
        return store
    if store in _STORE_DTYPES:
        return _STORE_DTYPES[store]
    raise ValueError(
        "bs_store_dtype must be None, a torch dtype other than float16, or one of "
        f"{sorted(_STORE_DTYPES)}; got {store!r}")


# A ring stored narrower than the march keeps an exact copy of its nodes on
# the model (ring_exact_positions). A module switch rather than a user knob:
# it exists so a test can build both in one process; the impl='c' drivers
# read it too (prop_c._band_edge).
_EXACT_EDGE = True


def ring_exact_positions(eq, save_idx, store_dtype, dtype):
    """Positions in ``save_idx`` whose values a ring stored as ``store_dtype``
    also keeps exact, in the march ``dtype``; ``None`` for none.

    They are the ring's nodes on the model (:func:`model_nodes`): the model's
    edge line in rim mode, its outermost element layer in full mode. There
    the reverse march writes the ring over the model, and the kappa gradient
    reads the pinned update (:func:`pin_to_ring`), whose target is the
    ring's second time difference: a rounding error on these nodes reaches
    the gradient amplified by the difference instead of averaged by the time
    sum. On a 49x65 acoustic-potential grid (eager float64 against its own
    save-all tape) a rim ring in int8 moves the vp gradient by 8.2e-4 and in
    bf16 by 1.6e-4; with these nodes exact both move it by 8.7e-15. The
    ring's other nodes do not reach the vp gradient: restored as zero they
    give the same 8.7e-15.

    Only for an equation that sets ``bs_exact_edge``: the acoustic forms
    (ElasticSHSEM2DDeformed inherits it with the potential form's kernels,
    where it cuts the error of the element-wise vs and rho gradients without
    reaching the floor). The velocity-stress forms pin too but do not set
    it: there the copy took an int8 ring's vp, vs and rho error to 1/3 to
    1/12 of itself (eager float64), what was left lying in the model's
    outermost element layer. And only when the store is narrower than the
    march (bf16, int8; fp32 under float64)."""
    sd = _store_dtype(store_dtype)
    if (not _EXACT_EDGE or not getattr(eq, "bs_exact_edge", False)
            or sd is None or sd == dtype or not save_idx.numel()):
        return None
    return torch.nonzero(model_nodes(eq).to(save_idx.device)[save_idx]).reshape(-1)


class SEMReconState:
    """Pre-allocated per-step ring buffer ``[nt+1, n_save, |ring|]`` + the current
    reconstructed frame (the equation's positional field tuple).

    ``frames`` holds optional **full-state checkpoints** ``{level: field tuple}``
    used to periodically re-anchor the reverse march. The acoustic and elastic
    reverse iterations are neutrally stable (measured ~×1.0001/step, error flat
    at 1.6e-6 from step 200 through step 600) and need no checkpoints; the
    coupled fluid–solid march accumulates ~2e-5 without them and ~4e-11 with,
    which is what they are for. See ``AcousticElasticSEM2D`` for the numbers and
    for what an earlier ~×1.15/step claim here turned out to be."""

    # no "_slot" / "batch": both were written and never read (the element
    # ring's "_eslot" twin IS read, which is what made them look load-bearing)
    __slots__ = ("save_fields", "save_idx", "idx", "cpml_zero_idx",
                 "ring", "scale", "_int8", "frame", "frames", "_ax",
                 "elem_fields", "_eslot", "elem_idx", "elem_ring", "_masks",
                 "exact_pos", "exact")

    def __init__(self, nt, save_fields, save_idx, cpml_zero_idx, device, dtype,
                 store_dtype=None, elem_fields=(), elem_idx=None,
                 elem_trail=None, batch=None, exact_pos=None):
        """``store_dtype`` controls the ring's storage precision (the dominant BS
        memory, ``O(nt · |interface|)``): ``None`` keeps the compute ``dtype``;
        ``torch.bfloat16`` halves it (cast on save, up-cast on restore; float16 is
        refused, see ``_STORE_DTYPES``); ``torch.int8`` quarters it via per-(step, field) symmetric
        quantization (a small fp32 ``scale`` table is kept alongside).

        The ring is one ``(nt+1, |save_idx|)`` tensor per saved field.

        ``batch=B`` is the multi-shot rollout: every node field carries a
        leading shot axis, so the ring becomes ``(nt+1, B, |idx_f|)`` and the
        node axis moves from 0 to 1. Everything else is shared -- and that is
        the point of the parameter: this class and a ``_SEMReconStateBatched``
        twin used to sit side by side and had ALREADY drifted once (see
        :func:`_bs_setup`), the batched copy having no checkpoint frames and no
        element rings. Element rings ARE refused with ``batch`` -- they are a
        constructor argument, so they can be. ``frames`` is not: nothing passes
        it in, the single-shot rollout fills it after construction and the
        batched one simply never does, so there is nothing here to reject.

        ``exact_pos`` (:func:`ring_exact_positions`) are positions in the ring
        kept in the march ``dtype`` as well: saved next to the rounded ring
        and written over it on restore."""
        self.save_fields = list(save_fields)              # field indices to ring
        self.save_idx = save_idx
        self.cpml_zero_idx = cpml_zero_idx
        self._ax = 0 if batch is None else 1          # the node axis of a field
        if batch is not None and (elem_fields or elem_idx is not None):
            raise NotImplementedError(
                "the batched rollout has no element-local CPML memory ring; "
                "loop the shots through run_boundary_saved instead")
        self.idx = [save_idx for _ in self.save_fields]
        n_save = len(self.save_fields)
        store_dtype = _store_dtype(store_dtype)
        self._int8 = store_dtype is torch.int8
        ring_dtype = store_dtype or dtype
        lead = () if batch is None else (batch,)
        self.ring = [torch.zeros(nt + 1, *lead, int(ix.numel()),
                                 dtype=ring_dtype, device=device)
                     for ix in self.idx]
        # the int8 scale is per (step, field) unbatched and per (step, field,
        # shot) batched: each shot's band has its own amplitude, and taking one
        # amax over the whole batch would quantise the quiet shots to nothing
        self.scale = (torch.zeros(nt + 1, n_save, *lead, dtype=dtype,
                                  device=device) if self._int8 else None)
        self.exact_pos = exact_pos
        self.exact = (None if exact_pos is None else
                      [torch.zeros(nt + 1, *lead, int(exact_pos.numel()),
                                   dtype=dtype, device=device)
                       for _ in self.idx])
        self.frame = None
        self.frames = {}
        # Element-local CPML memory ring (elastic 2nd-order): the band elements
        # of each memory field (cpml_ring_elements: the whole band, or in rim
        # mode its first layer). The memories enter the model gradient through
        # the force on those elements' nodes; the adjoint never reads them.
        self.elem_fields = list(elem_fields)
        self._eslot = {f: i for i, f in enumerate(self.elem_fields)}
        self.elem_idx = (elem_idx if elem_idx is not None
                         else torch.empty(0, dtype=torch.long, device=device))
        if self.elem_fields and self.elem_idx.numel():
            e_dtype = dtype if self._int8 else (store_dtype or dtype)
            self.elem_ring = torch.zeros(
                nt + 1, len(self.elem_fields), int(self.elem_idx.numel()),
                *elem_trail, dtype=e_dtype, device=device)
        else:
            self.elem_ring = None
        self._masks = {}

    def ring_mask(self, f, like):
        """``(n_nodes,)`` bool: the nodes field ``f``'s ring restores, for a
        field shaped ``like`` (its node axis, batched or not)."""
        if f not in self._masks:
            idx = self.idx[self.save_fields.index(f)]
            m = torch.zeros(like.shape[self._ax], dtype=torch.bool, device=like.device)
            self._masks[f] = m.index_fill(0, idx, True)
        return self._masks[f]

    def _band(self, u, idx):
        """``u``'s rows at ``idx`` along the node axis: ``u[idx]`` unbatched,
        ``u[:, idx]`` batched."""
        return u[idx] if self._ax == 0 else u[:, idx]

    def save(self, step, fields):
        for slot, f in enumerate(self.save_fields):
            idx = self.idx[slot]
            if not idx.numel():
                continue
            band = self._band(fields[f], idx)            # (|idx_f|) or (B, |idx_f|)
            if self._int8:
                # amax over the NODE axis only, so each shot keeps its own
                # quantisation step. The amax over the field's own support
                # equals the one over the union band it used to be taken on:
                # the entries dropped are exactly zero, so the step is unchanged
                s = band.abs().amax(dim=-1, keepdim=True) / 127.0 + 1e-30
                self.ring[slot][step] = torch.round(band / s).to(torch.int8)
                self.scale[step, slot] = s.squeeze(-1)
            else:
                self.ring[slot][step] = band              # cast to ring dtype
            if self.exact is not None:
                self.exact[slot][step] = band[..., self.exact_pos]
        if self.elem_ring is not None:
            for f in self.elem_fields:
                self.elem_ring[step, self._eslot[f]] = fields[f][self.elem_idx]

    def restore(self, fields, step, restore_spec, elem_restore_spec=()):
        """``restore_spec`` = [(field_idx, save_slot, offset)]: zero the CPML band
        and copy the saved interface ring into those node fields. ``elem_restore_
        spec`` does the same for element-local memory fields on the band elements
        (they are exactly zero elsewhere, so zero the field then set the band)."""
        if not (self.cpml_zero_idx.numel() or self.save_idx.numel()
                or self.elem_ring is not None):
            return fields
        out = list(fields)
        for field_idx, slot, off in restore_spec:
            u = out[field_idx]
            if self.cpml_zero_idx.numel():
                u = u.index_fill(self._ax, self.cpml_zero_idx, 0.0)
            ix = self.idx[slot]
            if ix.numel():
                k = max(step + off, 0)
                band = self.ring[slot][k].to(u.dtype)
                if self._int8:
                    band = band * self.scale[k, slot].unsqueeze(-1)
                if self.exact is not None:
                    band = band.index_copy(band.dim() - 1, self.exact_pos,
                                           self.exact[slot][k].to(u.dtype))
                # nodes of the union band outside this field's support are
                # not written: they are absorbing nodes (zeroed just above)
                # or rim nodes, where the reverse step already put the exact
                # zero the old ring used to copy back
                u = u.index_copy(self._ax, ix, band)
            out[field_idx] = u
        if self.elem_ring is not None:
            for field_idx, slot, off in elem_restore_spec:
                idx = max(step + off, 0)
                u = torch.zeros_like(out[field_idx])   # memory is 0 off the band
                out[field_idx] = u.index_copy(
                    0, self.elem_idx, self.elem_ring[idx, slot].to(u.dtype))
        return tuple(out)


# --------------------------------------------------------------------------- #
# The step's known output on the ring, for the per-step VJP.
# --------------------------------------------------------------------------- #
def pin_to_ring(v, coef, mask, t):
    """``v`` moved onto ``t`` at the ring nodes ``mask``, straight through.

    For an equation whose band state the ring does not hold, the reverse
    march rebuilds the band wrong, and re-running the step from that frame
    puts a wrong ``v`` on the ring nodes: the velocity-stress forms keep
    their stresses and C-PML memories element-local and ring only the
    velocities; the second-order acoustic forms ring ``u`` only, and the
    model's edge nodes read the C-PML memories of the band element next to
    them. The step is linear in the fields, so the adjoint never read those
    values; the MODEL gradient does. ``coef`` is the model factor of the
    step's increment ``F`` in ``v = v_in + coef F`` -- the velocity update's
    ``inv_M``, the acoustic leapfrog's ``vp²`` -- and the gradient reads
    ``F`` on the edge nodes (and, in the velocity-stress forms, ``∇v`` in the
    stress update): 4e-4 of the 3-D VS gradient against the full tape, 4e-5
    of the 2-D acoustic one, all next to the band. The step's true output
    ``t`` is known on exactly these nodes -- they are the ring -- so add
    ``coef c`` with ``c = (t - v) / coef`` held constant: the value is ``t``,
    the derivatives in the fields are unchanged and the one in ``coef``
    becomes the true increment ``F + c``. Nodes with ``coef = 0`` (the
    C-PML's pinned outer edge) do not move. Elementwise, so it runs under
    ``vmap``."""
    with torch.no_grad():
        k = coef.detach()
        keep = mask & (k != 0)
        c = torch.where(keep, (t - v.detach()) / torch.where(keep, k, torch.ones_like(k)),
                        torch.zeros_like(k))
    return v + coef * c


def _pin_targets(eq, recon, out_frame):
    """``bs_recompute``'s ``target``: the ring masks and the step's output on
    the fields the equation pins (``bs_pin_fields``, see :func:`pin_to_ring`),
    or ``None``. ``out_frame`` is the step's output, exact on the ring."""
    pin = getattr(eq, "bs_pin_fields", ())
    if not pin or not recon.save_idx.numel():
        return None
    return tuple((recon.ring_mask(f, out_frame[f]), out_frame[f]) for f in pin)


# --------------------------------------------------------------------------- #
# One boundary-saved time step (positional).
# --------------------------------------------------------------------------- #
class _SEMBoundarySaveStep(torch.autograd.Function):

    @staticmethod
    def forward(ctx, cfg, *args):
        nm, nw = cfg["n_model"], cfg["n_wav"]
        wav = args[nm:nm + nw]
        fields = args[nm + nw:]                            # full positional tuple
        eq, dt = cfg["eq"], cfg["dt"]
        src = _assemble_src(cfg, wav)
        with torch.no_grad():
            out = eq.step(fields, src, dt)
        cfg["recon"].save(cfg["step"] + 1, out)
        ctx.cfg = cfg
        ctx.wav = tuple(w.detach() for w in wav)
        return out

    @staticmethod
    def backward(ctx, *grad_out):
        cfg, eq, dt = ctx.cfg, ctx.cfg["eq"], ctx.cfg["dt"]
        recon, i = cfg["recon"], cfg["step"]
        gidx, need_wav = cfg["grad_idx"], cfg["need_wav"]
        model_names = cfg["model_names"]

        src_val = _assemble_src(cfg, ctx.wav)
        out_frame = recon.frame          # this step's output, exact on the ring

        # Reconstruct the step's input frame (CPML zeroed), restore the rings.
        # A stored full-state checkpoint at this level overrides the
        # reconstruction outright (re-anchor for reverse-unstable equations).
        if i in recon.frames:
            in_fields = recon.frames[i]
        else:
            with torch.no_grad():
                in_fields = eq.reverse_step(recon.frame, src_val, dt)
            in_fields = recon.restore(in_fields, i, eq.bs_ring_restore,
                                      getattr(eq, "bs_elem_ring_restore", ()))
        recon.frame = tuple(in_fields)

        # Per-step VJP: re-run the forward with model + input + source leaves.
        leaves = {n: t.detach().requires_grad_(True)
                  for n, t in cfg["model_tensors"].items()}
        gset = set(gidx)
        fields_rg = tuple(f.detach().requires_grad_(j in gset)
                          for j, f in enumerate(in_fields))
        with torch.enable_grad():
            if need_wav:
                wav_rg = [w.detach().requires_grad_(True) for w in ctx.wav]
            else:
                wav_rg = list(ctx.wav)
            src_rg = _assemble_src(cfg, wav_rg)
            target = _pin_targets(eq, recon, out_frame)
            out = (eq.bs_recompute(fields_rg, src_rg, dt, leaves) if target is None
                   else eq.bs_recompute(fields_rg, src_rg, dt, leaves, target=target))

        diff = ([leaves[n] for n in model_names]
                + [fields_rg[j] for j in gidx]
                + (wav_rg if need_wav else []))
        # Pure-passthrough outputs (e.g. CPML memory fields when the profile is
        # None: out[k] IS the detached non-grad input) carry no grad_fn;
        # autograd.grad rejects them, so feed it only the differentiable ones.
        keep = [k for k, o in enumerate(out) if o.requires_grad]
        grads = torch.autograd.grad([out[k] for k in keep], diff,
                                    grad_outputs=[grad_out[k] for k in keep],
                                    allow_unused=True, retain_graph=False)
        it = iter(grads)
        g_model = [next(it) for _ in model_names]
        g_field = {j: next(it) for j in gidx}
        g_wav = [next(it) for _ in range(cfg["n_wav"])] if need_wav else None

        grad_fields = [g_field.get(j, None) for j in range(len(in_fields))]
        wav_out = g_wav if need_wav else [None] * cfg["n_wav"]
        return (None, *g_model, *wav_out, *grad_fields)


# --------------------------------------------------------------------------- #
# Entry point (positional).
# --------------------------------------------------------------------------- #
def _bs_setup(eq, recv_idx):
    """The scaffolding both rollouts (single and vmap-batched) share.

    Pure reads: field roles, the adjoint-threading index set, the device/dtype
    reference and the C-PML masks. Extracted verbatim from the two functions
    below, which had already drifted once (frame checkpoints exist only in the
    single-shot one) -- shared scaffolding cannot drift.
    """
    if not hasattr(eq, "reverse_step"):
        raise NotImplementedError(
            f"{type(eq).__name__} has no reverse_step; boundary saving needs a "
            "reverse driver (swap2nd / substep).")
    specs = eq.field_specs
    # Fields whose adjoint is threaded step-to-step. ``boundary_related`` marks a
    # C-PML memory variable, which the reverse march ZEROES -- it does not mean
    # the field carries no gradient. Excluding those fields (the old default) is
    # harmless only while the absorbing band is quiet; once the wavefield reaches
    # it the dropped adjoint shows up in the INTERIOR gradient. Measured on
    # Marmousi with the acoustic potential form: cos 1.0000000 against the full
    # tape at 1.6 s, 0.9997 by 6.3 s. It is not round-off (fp64 gives the same
    # cosine) and not reverse-march drift (re-anchoring every 100 steps does not
    # move it). So the default now threads EVERY field, and an equation may opt
    # out through ``bs_grad_fields`` if it has a reason to.
    grad_idx = list(getattr(eq, "bs_grad_fields", None)
                    or list(range(len(specs))))
    if recv_idx is None:
        recv_idx = [i for i, s in enumerate(specs) if s.supports_receiver]
    n_src = sum(s.supports_source for s in specs)
    ref = getattr(eq, "mass", None)
    if ref is None:
        ref = eq.mass_rho
    return specs, grad_idx, recv_idx, n_src, ref.device, ref.dtype


def run_boundary_saved(eq, source_spec, wavelet, rec_G, rec_W, dt, nt,
                       *, compile_options=None, compile_size=None, store_dtype=None,
                       frame_every=None, recv_idx=None):
    """Boundary-saved single-shot rollout for any SEM equation with BS hooks.

    ``frame_every=K`` additionally stores a **full-state checkpoint every K
    steps** and re-anchors the reverse march on them (memory: ``nt/K`` frames).
    Needed only by the coupled fluid–solid equation, whose reverse march
    accumulates ~2e-5 of the peak field without them and ~4e-11 with (the
    acoustic and elastic marches are flat and need none). Defaults to the
    equation's ``bs_frame_checkpoint_every`` class attribute when present.

    Two source modes, selected by ``wavelet`` dimensionality:

    * **shared** (``wavelet=(nt,)``) — ``source_spec`` is a list of
      ``(n_global,)`` unit patterns, one per source field; the term is
      ``pattern_f(x) · wavelet[n]`` (one time function for all sources).
    * **per-source** (``wavelet=(P, nt)``) — FD source-encoding: ``source_spec``
      is ``(src_G, src_W)`` from :meth:`SEMPropagator._build_per_source_patterns`
      (``P`` superposed point sources), and the term is
      ``Σ_k stamp_k(x) · wavelet[k, n]`` (a distinct time function per source —
      polarity / amplitude / time-shift encoding). The model gradient is the true
      cross-talk source-encoded gradient (one rollout, superposed wavefield).

    * ``rec_G`` / ``rec_W`` — receiver gather matrices, sampled on every receiver
      field.
    * ``store_dtype`` — interface-ring storage precision (the dominant BS memory):
      ``None`` (compute dtype), ``torch.bfloat16`` (½), or
      ``torch.int8`` (¼, per-step quantized). bf16 keeps the gradient within
      reconstruction noise; int8 trades a little accuracy for the smallest tape.
    * ``compile_options`` — an ``EagerOptions`` to wrap ``eq.step`` in
      :func:`torch.compile` with (``None`` or ``use_compile=False``: run it as it
      is; ``compile_size`` names the problem size in its compile notice). Because the
      reverse pass (``reverse_step``) and the per-step VJP (``bs_recompute``) both
      call ``self.step``, compiling that one method fuses the forward recompute,
      the reverse reconstruction *and* the adjoint recompute — ~2× faster on GPU
      with bit-identical gradients. (``eq`` is shallow-copied first so a cached
      caller equation is not mutated; the copy is kept alive by the per-step
      ``ctx`` until backward, so the compiled kernel is still in place then.)
    * returns ``{receiver_field_index: seis (nrec, nt)}``.
    """
    compiles = compile_options is not None and compile_options.use_compile
    if compiles:
        eq = copy.copy(eq)                          # isolate the step monkeypatch
    (specs, grad_idx, recv_idx, n_src,
     device, dtype) = _bs_setup(eq, recv_idx)
    if compiles:
        eq.step = compile_or_fallback(eq.step, device, f"the {type(eq).__name__} step",
                                      compile_options, size=compile_size)

    cpml_zero_idx, save_idx = cpml_node_masks(eq)
    elem_fields = list(getattr(eq, "bs_elem_ring_save", ()) or ())
    elem_idx = elem_trail = None
    if elem_fields:
        state0 = eq.init_state(dt, device, dtype)
        if all(specs[f].layout in BAND_LAYOUTS for f in elem_fields):
            # rows of eq.band_elements (sweep.sem.cpml.band), which on an unsplit
            # mesh is every element: ring only those the C-PML reaches
            ring = torch.isin(eq.band_elements.to(device), cpml_ring_elements(eq).to(device))
            elem_idx = torch.nonzero(ring, as_tuple=False).reshape(-1)
        else:
            elem_idx = cpml_ring_elements(eq)
        elem_trail = tuple(state0[elem_fields[0]].shape[1:])
    recon = SEMReconState(nt, eq.bs_ring_save, save_idx, cpml_zero_idx,
                          device, dtype, store_dtype=store_dtype,
                          elem_fields=elem_fields, elem_idx=elem_idx,
                          elem_trail=elem_trail,
                          exact_pos=ring_exact_positions(eq, save_idx,
                                                         store_dtype, dtype))

    fields = list(eq.init_state(dt, device, dtype))
    recon.save(0, fields)

    model_tensors = eq.bs_model_tensors()
    model_names = list(model_tensors.keys())
    need_wav = bool(wavelet.requires_grad)
    *model_args, wavelet = _guard_create_graph([*model_tensors.values(), wavelet])
    # Source assembly: shared one summed pattern per field × scalar/step; per-source
    # keeps the P sources separate and scatters Σ_k stamp_k·s_k(t) each step.
    per_source = wavelet.dim() == 2
    cfg = {
        "eq": eq, "dt": dt, "recon": recon,
        "grad_idx": grad_idx, "model_tensors": model_tensors,
        "model_names": model_names, "n_model": len(model_names),
        "need_wav": need_wav, "per_source": per_source,
        "n_wav": 1 if per_source else n_src,
    }
    if per_source:
        src_G, src_W = source_spec
        cfg["src_G"], cfg["src_W"] = src_G, src_W
        cfg["like"] = torch.zeros(eq.mesh.n_global, dtype=dtype, device=device)
    else:
        cfg["src_patterns"] = source_spec
    if frame_every is None:
        frame_every = getattr(eq, "bs_frame_checkpoint_every", None)
    seis = {j: [] for j in recv_idx}
    for i in range(nt):
        step_cfg = {**cfg, "step": i}
        wav_i = [wavelet[:, i]] if per_source else [wavelet[i]] * n_src
        fields = list(_SEMBoundarySaveStep.apply(
            step_cfg, *model_args, *wav_i, *fields))
        # full-state checkpoint at level i+1 (the input of backward step i+1)
        if frame_every and (i + 1) % frame_every == 0:
            recon.frames[i + 1] = tuple(f.detach().clone() for f in fields)
        for j in recv_idx:
            seis[j].append((fields[j][rec_G] * rec_W).sum(-1))
    recon.frame = tuple(f.detach() for f in fields)
    return [torch.stack(seis[j], dim=-1) for j in recv_idx]


# --------------------------------------------------------------------------- #
# Batched (vmap over shots) boundary saving — one BS rollout for ALL shots.
# Mirrors the single-shot path above, but the positional fields carry a leading
# batch dim ``B`` and ``eq.step`` / ``reverse_step`` / ``bs_recompute`` are
# ``torch.vmap``-ed over it (the model leaves stay shared, so their gradient
# sums over shots). Bit-identical to looping the single-shot rollout; fills the
# GPU the same way the full-tape ``_run_batched`` path does.
# --------------------------------------------------------------------------- #
class _SEMBoundarySaveStepBatched(torch.autograd.Function):

    @staticmethod
    def forward(ctx, cfg, *args):
        nm, ns = cfg["n_model"], cfg["n_src"]
        wav = args[nm:nm + ns]                             # each (B,)
        fields = args[nm + ns:]                            # each (B, n_global)
        src = [p * w[:, None] for p, w in zip(cfg["src_patterns"], wav)]
        with torch.no_grad():
            out = cfg["vstep"](fields, src)
        cfg["recon"].save(cfg["step"] + 1, out)
        ctx.cfg = cfg
        ctx.wav = tuple(w.detach() for w in wav)
        return out

    @staticmethod
    def backward(ctx, *grad_out):
        cfg, eq, dt = ctx.cfg, ctx.cfg["eq"], ctx.cfg["dt"]
        recon, i = cfg["recon"], cfg["step"]
        gidx, need_wav = cfg["grad_idx"], cfg["need_wav"]
        model_names = cfg["model_names"]

        src_val = [p * w[:, None] for p, w in zip(cfg["src_patterns"], ctx.wav)]
        out_frame = recon.frame          # this step's output, exact on the ring
        with torch.no_grad():
            in_fields = cfg["vreverse"](recon.frame, src_val)
        in_fields = recon.restore(in_fields, i, eq.bs_ring_restore)
        recon.frame = tuple(in_fields)

        leaves = {n: t.detach().requires_grad_(True)
                  for n, t in cfg["model_tensors"].items()}        # shared model
        gset = set(gidx)
        fields_rg = tuple(f.detach().requires_grad_(j in gset)
                          for j, f in enumerate(in_fields))
        with torch.enable_grad():
            if need_wav:
                wav_rg = [w.detach().requires_grad_(True) for w in ctx.wav]
            else:
                wav_rg = list(ctx.wav)
            src_rg = [p * w[:, None] for p, w in zip(cfg["src_patterns"], wav_rg)]
            target = _pin_targets(eq, recon, out_frame)
            if target is None:
                vrec = torch.vmap(lambda f, s: eq.bs_recompute(f, s, dt, leaves),
                                  in_dims=(0, 0))
                out = vrec(fields_rg, src_rg)
            else:                        # the ring masks are shared by the shots
                masks = [m for m, _ in target]
                vrec = torch.vmap(lambda f, s, t: eq.bs_recompute(
                    f, s, dt, leaves, target=tuple(zip(masks, t))), in_dims=(0, 0, 0))
                out = vrec(fields_rg, src_rg, [t for _, t in target])

        diff = ([leaves[n] for n in model_names]
                + [fields_rg[j] for j in gidx]
                + (wav_rg if need_wav else []))
        grads = torch.autograd.grad(out, diff, grad_outputs=grad_out,
                                    allow_unused=True, retain_graph=False)
        it = iter(grads)
        g_model = [next(it) for _ in model_names]
        g_field = {j: next(it) for j in gidx}
        g_wav = [next(it) for _ in range(cfg["n_src"])] if need_wav else None

        grad_fields = [g_field.get(j, None) for j in range(len(in_fields))]
        wav_out = g_wav if need_wav else [None] * cfg["n_src"]
        return (None, *g_model, *wav_out, *grad_fields)


def run_boundary_saved_batched(eq, src_patterns, wavelet, rec_G, rec_W, dt, nt,
                               *, store_dtype=None, recv_idx=None):
    """Batched boundary-saved rollout: all shots in ONE vmapped time loop.

    * ``src_patterns`` — list (one per source field) of ``(B, n_global)`` unit
      patterns. ``wavelet`` — ``(B, nt)``. ``rec_G`` / ``rec_W`` — ``(B, nrec,
      ngll²)`` per-shot receiver gather. Returns a LIST of ``(B, nrec, nt)``
      in ``recv_idx`` order.

    Bit-identical to looping :func:`run_boundary_saved`; the model gradient sums
    over shots (the leaves are shared). Compiling is intentionally not offered
    here — ``compile(vmap)`` of the BS step is a separate lever.
    """
    if getattr(eq, "bs_elem_ring_save", None):
        raise NotImplementedError(
            f"{type(eq).__name__} needs an element-local CPML memory ring, which "
            "the batched BS rollout does not implement; loop the shots through "
            "run_boundary_saved instead.")
    (specs, grad_idx, recv_idx, n_src,
     device, dtype) = _bs_setup(eq, recv_idx)
    B = src_patterns[0].shape[0]

    cpml_zero_idx, save_idx = cpml_node_masks(eq)
    recon = SEMReconState(nt, eq.bs_ring_save, save_idx, cpml_zero_idx,
                          device, dtype, store_dtype=store_dtype, batch=B,
                          exact_pos=ring_exact_positions(eq, save_idx,
                                                         store_dtype, dtype))

    st0 = eq.init_state(dt, device, dtype)
    fields = [f.unsqueeze(0).repeat(B, *([1] * f.dim())).contiguous() for f in st0]
    recon.save(0, fields)

    vstep = torch.vmap(lambda f, s: eq.step(f, s, dt), in_dims=(0, 0))
    vreverse = torch.vmap(lambda f, s: eq.reverse_step(f, s, dt), in_dims=(0, 0))

    model_tensors = eq.bs_model_tensors()
    model_names = list(model_tensors.keys())
    need_wav = bool(wavelet.requires_grad)
    *model_args, wavelet = _guard_create_graph([*model_tensors.values(), wavelet])
    ar = torch.arange(B, device=device)[:, None, None]
    cfg = {
        "eq": eq, "dt": dt, "recon": recon, "src_patterns": src_patterns,
        "grad_idx": grad_idx, "model_tensors": model_tensors,
        "model_names": model_names, "n_model": len(model_names), "n_src": n_src,
        "need_wav": need_wav, "vstep": vstep, "vreverse": vreverse,
    }
    seis = {j: [] for j in recv_idx}
    for i in range(nt):
        step_cfg = {**cfg, "step": i}
        wav_i = [wavelet[:, i]] * n_src                    # each (B,)
        fields = list(_SEMBoundarySaveStepBatched.apply(
            step_cfg, *model_args, *wav_i, *fields))
        for j in recv_idx:
            seis[j].append((fields[j][ar, rec_G] * rec_W).sum(-1))   # (B, nrec)
    recon.frame = tuple(f.detach() for f in fields)
    return [torch.stack(seis[j], dim=-1) for j in recv_idx]          # (B,nrec,nt)
