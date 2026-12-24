"""Shared plumbing of the ``impl='c'`` autograd drivers (``prop_c.py``, ``dd.py``).

Every driver does the same things around its C entry calls: copy the constant
tables into the pybind struct, set the scalar dims, allocate the per-step
state (some of it as the rows of ONE buffer so a single memset re-zeroes a
whole family), pick the memory mode -- boundary rings, save-all tapes or
nothing -- and carry the forward's saves over to the backward. This module
holds those steps so a driver keeps only what is specific to its equation:
which fields exist, and the order its C entries run in.

Two rules the helpers enforce that the hand-written drivers could not:

* a struct goes to a C entry only after :func:`check_filled` -- an unset
  tensor field is a null pointer on the other side, which crashes or reads
  garbage instead of raising;
* the forward's saves reach the backward by NAME (:func:`take` /
  :func:`give`), never as a positional tuple both sides must keep in step.
"""

from __future__ import annotations

import torch

from .backward_scale import apply_scaled, call_scale


class Alloc:
    """Zero-filled fp32 buffers for one part of a driver.

    ``n`` is the length of a per-node field (``B * n_global`` under a shot
    batch), ``nt`` the record length of a tape. ``empty`` is the zero-length
    tensor a driver hands to the fields an entry will not read.
    """

    def __init__(self, dev, n, nt=0):
        self.dev, self.n, self.nt = dev, int(n), int(nt)
        self.empty = torch.empty(0, dtype=torch.float32, device=dev)

    def zeros(self, n=None):
        return torch.zeros(self.n if n is None else int(n),
                           dtype=torch.float32, device=self.dev)

    def block(self, k, n=None):
        """``k`` fields as the rows of ONE ``(k, n)`` buffer: unpack it into
        the fields, keep it where an exchange sends the whole family.

        A C entry that re-zeroes the family every step does it with a single
        memset from the first row, so the row order is part of the contract
        with that entry: unpack in the order the entry expects.
        """
        return torch.zeros(k, self.n if n is None else int(n),
                           dtype=torch.float32, device=self.dev)

    def chunks(self, sizes, with_parent=False):
        """Like :meth:`block` for fields of different lengths.

        ``with_parent`` also returns the ONE buffer they are views of, which
        is what a heterogeneous block exchange indexes (``dd._DDExchange
        .block``) and what a C entry re-zeroes with a single memset.
        """
        buf = torch.zeros(sum(int(s) for s in sizes),
                          dtype=torch.float32, device=self.dev)
        parts = tuple(torch.split(buf, [int(s) for s in sizes]))
        return (parts, buf) if with_parent else parts

    def hist(self, n=None, zero=True):
        """One save-all tape: ``(nt, n)``.

        ``zero=False`` skips the fill, for a tape whose every entry the forward
        writes before the backward reads it. That is most of them, and the fill
        is not free: at nex=160, nt=200 the 2-D elastic save-all path spends
        **13% of its device time** (4.26 of 32.7 ms) zeroing tapes it
        immediately overwrites -- its six per-element-node histories are 3.07 GB
        there.

        Which tapes qualify was MEASURED, not reasoned: filling every tape with
        NaN and running the suite leaves 707 tests green and fails only the five
        that exercise the 2-D acoustic w_sum tape, whose ``combine`` legitimately
        reads a row the forward never wrote. So that one keeps its zeros and the
        rest do not need them.

        The default stays ``True`` on purpose: a tape added later should get
        zeros until someone measures it, not garbage because nobody thought
        about it.
        """
        t = torch.empty(self.nt, self.n if n is None else int(n),
                        dtype=torch.float32, device=self.dev)
        return t.zero_() if zero else t


def memory_mode(c, need_bwd):
    """What the forward keeps for the backward: ``'ring'`` (the C-PML band
    per step, asked for with ``memory='boundary'``), ``'tape'`` (the save-all
    history) or ``'none'`` (no backward will run)."""
    if not need_bwd:
        return "none"
    return "ring" if bool(c.get("bs")) else "tape"


def backward_will_run(*inputs):
    """Whether a backward can run through the call about to be made on
    ``inputs`` (tensors, ``None``, or lists / tuples of them): grad mode on,
    and one of them requires grad.

    Decided at the call site. Inside ``Function.forward`` grad mode is always
    off, and ``requires_grad`` (or ``ctx.needs_input_grad``) does not see an
    outer ``torch.no_grad()``: a leaf that requires grad, passed in under
    ``no_grad``, made the drivers keep a whole tape for a backward that never
    came."""
    if not torch.is_grad_enabled():
        return False
    stack = list(inputs)
    while stack:
        t = stack.pop()
        if isinstance(t, (list, tuple)):
            stack.extend(t)
        elif torch.is_tensor(t) and t.requires_grad:
            return True
    return False


def apply_recorded(fn, *args):
    """``fn.apply(*args)`` for a driver Function, with the backward decided
    here: ``c``, the one dict among ``args``, gets ``need_bwd`` from
    :func:`backward_will_run` over the tensor arguments. The forward keeps
    its backward state (the save-all tapes, the C-PML band ring, the saved
    inputs) only when it is set.

    The backward runs at a power of two (:mod:`sweep.sem.backward_scale`): the
    kernels flush float32 below FLT_MIN to zero, where the moduli gradients of a
    unit wavelet live. Not inside PropSEM.forward, which scales its whole call
    already. ``c["bwd_scale"]`` hands the call's own scale (or ``None``) to its
    forward, whose illumination part takes it back out of the receiver term."""
    (c,) = [a for a in args if isinstance(a, dict)]
    c["need_bwd"] = backward_will_run(*[a for a in args if torch.is_tensor(a)])
    box = c["bwd_scale"] = call_scale(c["need_bwd"])
    return apply_scaled(box, fn, args)


def need_backward(c):
    """A driver forward's ``need_bwd``: the call site's decision
    (:func:`apply_recorded`; the strip drivers' ``dd.py`` sets it on every
    part)."""
    try:
        return bool(c["need_bwd"])
    except KeyError:
        raise KeyError(
            "c['need_bwd'] is unset: call the driver Function through "
            "sweep.sem.cdrive.apply_recorded, which decides it at the call site "
            "(the forward cannot see an outer torch.no_grad())") from None


def refuse_c_create_graph():
    """The first statement of every driver Function's backward: refuse
    ``create_graph=True``. The compiled adjoint returns its gradients off the
    autograd tape, so a second derivative saw only the curvature of the
    build chain (vp -> moduli) and came back wrong without an error. Raised
    in the driver itself, as the FD ``impl='c'`` does: a driver is one node
    for the whole time loop, not one per step."""
    from sweep.propagator._second_order import SEM_HESSIAN_ALTERNATIVES, refuse_create_graph
    refuse_create_graph("PropSEM impl='c'", "its backward is the compiled adjoint, which "
                        "autograd cannot differentiate again",
                        instead=SEM_HESSIAN_ALTERNATIVES)


# The nine inv_J streams of a deformed 3-D mesh, under the names every deformed
# kernel indexes them by and in the ``eq._I`` order the producer emits. The
# drivers' fill lists are built FROM this instead of repeating it: there were
# three copies, and a metric name list that drifts from its producer is the
# same class of failure as the columnar flag that reached only one of the two
# construction sites (see prop_c.metric_consts).
METRIC_NAMES = ("ixx", "ixy", "ixz", "iex", "iey", "iez", "igx", "igy", "igz")


# The elastic C-PML coefficient set, under the names the C struct gives them.
# Six of the twenty-eight arrive as (coef0, coef1, coef2) triples on the
# profile object and flatten to "<nm>_<j>"; EL_CPML_FLAT is that flattened form,
# which is what a driver's fill list needs. There were four copies of these
# names -- prop_c and dd for the producer side, elastic2d and fluid_solid for
# the fill side -- kept in step only by fill() raising on a drift.
EL_CPML_FIELDS = ("Sx0", "Sx1", "Sx2", "Sz0", "Sz1", "Sz2",
                  "La1", "La2", "La3", "La4")
EL_CPML_TRIPLES = ("zx1", "zx2", "xz1", "xz2", "l1", "l2")
EL_CPML_FLAT = EL_CPML_FIELDS + tuple(
    f"{nm}_{j}" for nm in EL_CPML_TRIPLES for j in range(3))
AC_CPML_FIELDS = ("a_x", "b_x", "dbx_dx", "a_z", "b_z", "dbz_dz")


def illum_alloc(c, A):
    """The illumination accumulator a driver hands its entry: zeroed when the
    call asked for it (``c["illum"]``, a :class:`sweep.sem.illumination.
    Illumination`), else the empty tensor that switches it off."""
    if c.get("illum") is None:
        return A.empty
    return torch.zeros(A.n, dtype=torch.float64, device=A.dev)   # sums of squares: fp64


def illum_source(c, acc, B, ng):
    """Give the forward's accumulator, summed over the shots, to the call's
    holder; returns the part its backward fills (``None`` when off), which
    keeps the call's own backward scale (:func:`apply_recorded`)."""
    holder = c.get("illum")
    if holder is None:
        return None
    return holder.add_nodes(src=acc.reshape(B, ng).sum(0), scale=c.get("bwd_scale"))


def illum_receiver(part, acc, B, ng):
    """The backward's accumulator into the part its forward left, with the
    square of the backward's scale -- PropSEM's, or the call's own -- taken out
    of the adjoint's squares."""
    if part is not None:
        rec = acc.reshape(B, ng).sum(0)
        s = part.adjoint_scale()
        part.rec = rec if s is None else rec / s.to(rec) ** 2
        part.rec_seen = True


def fill(s, c, keys):
    """Copy the constant tables ``keys`` of the consts dict onto the struct."""
    for k in keys:
        setattr(s, k, c[k])


# Per-source wavelets (sem_types.h, the src_* fields of SemForwardInput): the
# table the sem2d and sem3d loops rewrite the source patterns from every step. A consts
# dict without it -- every caller but a per-source PropSEM call -- leaves the
# fields empty, which is the shared-wavelet path as it always was.
SRC_SERIES = ("src_dst", "src_ptr", "src_w", "src_k", "src_wav")
# steps of the wavelets the loops keep time-major at a time (``src_blk``)
SRC_BLOCK = 32


def src_wavelets(wavelet):
    """The ``src_wav`` part of the per-source table: the (nsrc, nt) wavelets as
    float32 on cuda, the caller's own memory where they are that already (a copy
    would hold nsrc * nt more values for as long as the graph lives)."""
    t = wavelet.detach().to("cuda", torch.float32).contiguous()
    return {"src_wav": t,
            "src_wav_version": None if t.is_inference() else t._version}


def src_series(s, c):
    """Set the per-source table of the consts dict ``c`` on ``s``, or empty,
    and the scratch block its loop transposes the wavelets into."""
    wav = c.get("src_wav")
    if wav is None:
        empty = torch.empty(0, dtype=torch.float32, device=c["ibool"].device)
        put(s, SRC_SERIES + ("src_blk",), empty)
        return
    if c["src_wav_version"] is not None and wav._version != c["src_wav_version"]:
        raise RuntimeError(
            "the per-source wavelet was changed in place after the forward; the "
            "backward reads it again, so its gradient would be wrong. Pass "
            "wavelet.clone() to the forward, or change it after the backward.")
    fill(s, c, SRC_SERIES)
    nsrc, nt = wav.shape
    s.src_blk = torch.empty(nsrc * min(SRC_BLOCK, nt), dtype=torch.float32,
                            device=wav.device)


def source_csr(dst, w, k, dev):
    """The index part of the per-source table (``SRC_SERIES`` but ``src_wav``)
    from its stamp entries: ``dst`` the flat target of each (field * n_global +
    node), ``w`` its weight, ``k`` its source. The non-zero weights grouped by
    target, in the given order within one target, on ``dev``. ``src_k``, one an entry,
    is int32; the flat targets stay int64 (three fields pass 2^31 from 895^3 nodes)."""
    keep = w != 0
    dst, order = torch.sort(dst[keep], stable=True)
    w, k = w[keep][order], k[keep][order]
    dst, counts = torch.unique_consecutive(dst, return_counts=True)
    ptr = torch.cat([counts.new_zeros(1), torch.cumsum(counts, 0)])
    return {"src_dst": dst.to(dev, torch.int64), "src_ptr": ptr.to(dev, torch.int64),
            "src_w": w.to(dev, torch.float32), "src_k": k.to(dev, torch.int32)}


def put(s, names, make):
    """``s.<name> = make()`` for every name; a tensor ``make`` is shared as is."""
    for nm in names:
        setattr(s, nm, make() if callable(make) else make)


def dims(s, c, ndim, **ints):
    """The scalar dims every entry reads, plus any driver-specific ints."""
    s.dt, s.nt, s.ngll = c["dt"], c["nt"], c["ngll"]
    s.n_elements, s.n_global, s.n_rec = c["n_elements"], c["n_global"], c["n_rec"]
    s.ndim = ndim
    for k, v in ints.items():
        setattr(s, k, int(v))


def check_filled(s):
    """Raise on any tensor field the driver left unset (see the module doc)."""
    unset = [k for k in dir(s) if not k.startswith("_") and getattr(s, k) is None]
    if unset:
        raise RuntimeError(f"{type(s).__name__}: {len(unset)} field(s) never "
                           f"set by the driver: {unset}")
    return s


def take(s, names):
    """The named fields of a struct, as a dict the backward can :func:`give`."""
    return {nm: getattr(s, nm) for nm in names}


def give(s, saved, rename=()):
    """Set the fields of ``saved`` on ``s``; ``rename`` maps a forward name
    onto the backward struct's name for it where the two differ."""
    r = dict(rename)
    for nm, t in saved.items():
        setattr(s, r.get(nm, nm), t)


def swap(s, pairs):
    """Exchange the two fields of every pair (the ``x`` / ``x_n`` carries)."""
    for a, b in pairs:
        x = getattr(s, a)
        setattr(s, a, getattr(s, b))
        setattr(s, b, x)


def roll(s, names):
    """``(a, b, c) <- (b, c, a)``: the time levels advance one step and the
    oldest buffer becomes the next scratch."""
    vals = [getattr(s, nm) for nm in names]
    for nm, v in zip(names, vals[1:] + vals[:1]):
        setattr(s, nm, v)


def grads_or_none(inputs, grads):
    """Autograd's return: a gradient where its input asked for one, else None."""
    return tuple(g if t.requires_grad else None for t, g in zip(inputs, grads))


def all_reduce_(t):
    """Sum ``t`` over the ranks when a process group is up; no-op otherwise."""
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(t)
    except Exception:
        pass
    return t


def dd_grads(ctx, bs_, grads):
    """A strip backward's return tuple: the wavelet gradient, then ``None``
    for ``parts``/``exchange``/``bs``, then the material gradients.

    The wavelet's gradient is a global scalar reduction per step, so every
    strip holds a partial and they sum -- across the strips this rank owns,
    then across ranks. The material gradients are already deduplicated by the
    caller (elements are uniquely owned; per-node ones are masked by
    ``part.own``), so they pass through as they are.
    """
    gw = bs_[0].grad_wavelet
    for b in bs_[1:]:
        gw = gw + b.grad_wavelet
    return (all_reduce_(gw) if ctx.needs_input_grad[0] else None,
            None, None, None, *grads)
