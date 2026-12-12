"""Run an SEM backward on a power-of-two multiple of the incoming gradient.

In SI units the gradients in the elastic moduli are tiny: with a unit Ricker,
``max |dL/dlambda|`` is 5.6e-34 for a 2-D Biot rock and 5.9e-32 for an explosive
(sxx + szz) source in an elastic solid, and the per-step increments the adjoint
adds up are smaller still. The CUDA core was built with ``--use_fast_math`` alone,
which flushes every float32 below FLT_MIN = 1.18e-38 to zero, so those increments
vanished: against eager float64 the impl='c' gradients of H, mu, C, M were off by
5.6e-3, 1.0e-2, 9.3e-3 and 4.7e-2, those of vp, vs, rho under the explosion by
3.5e-4 to 6.0e-4. Eager float32 keeps the denormals and fails about two decades of
amplitude later -- but it fails too: ViscoBiot's C gradient was off by 1.2e-2 at
unit amplitude in eager float32, in the chain rule from the kernel coefficients to
the models.

The core keeps denormals now (``--ftz=false``), and that does not make the scale
below redundant: a denormal holds the fewer bits the smaller it is, the float32
atomics flush in hardware all the same, and a larger model lowers the gradients
further. On the 3-D elastic solid of ``test_sem_c_denormals`` (100 times the test
meshes, a unit wavelet), with the scale switched off impl='c' is off by 1.0 / 1.0 /
0.62 in vp / vs / rho and eager float32 by 0.68 / 0.13 / 0.11; with it, both by
1.3e-6 to 2.1e-6.

The gradient is linear in the cotangent the backward starts from, and scaling a
float by a power of two is exact. So the cotangent that enters the propagator is
multiplied by ``s = 2**-e`` (``e`` the binary exponent of its largest magnitude),
and the gradients that leave it at the inputs are divided by ``s``: where nothing
under- or overflows the result is unchanged bit for bit, and what used to be
flushed is now kept. Measured after the change (unit Ricker, against eager
float64): H, mu, C, M 3.4e-6, 3.3e-6, 4.1e-6, 1.4e-5; vp, vs, rho under the
explosion 2.6e-6, 4.2e-6, 2.7e-6 -- the same as eager float32, from 1e-2 to 1e15
times the wavelet (from 1e-6 for the elastic solid). Below 1e-2 the exact
gradients in the Biot moduli are themselves under FLT_MIN (they are per pascal),
which no float32 result can hold.

The Biot classes gain in a second place. Their drag operators are a float64
``torch.linalg.matrix_exp``, whose backward is the less accurate the larger the
cotangent it receives (against mpmath: 3.1e-15 at 1, 6.6e-10 at 2**20, 5.8e-4 at
2**40), and that cotangent carries the output's. Before the change the gradients
in m and b at 1e15 times the wavelet were off by 2.3e-2 and 3.4e-2, eager float32
and impl='c' alike; after it by 2.7e-5 and 4.6e-5. That cotangent also carries the
forward field's size, which the records' scale does not take away, so the
exponential runs its own backward at a power of two (:func:`matrix_exp`): m and b at
1e15 times the wavelet are now within 3.7e-6 and 3.3e-6 on impl='c' (eager float32
3.9e-6 and 3.1e-6).

Where the scale sits. ``PropSEM.forward`` puts one around its whole call, from
the records back to its models: that also covers the eager path and the chain that
builds the kernels' inputs (the drag's matrix_exp above). The callers that drive
the kernels without it -- ``SEMCudaPropagator``, ``SEMGraphGradRunner``,
``SEMModelParallel`` -- get one per driver call instead, from the Function's
records back to its inputs, which is where the flush is (:func:`call_scale` and
:func:`apply_scaled`, from ``cdrive.apply_recorded`` and ``SEMModelParallel.run``).
Before they did, at a unit wavelet, a 2-D Biot rock on ``SEMCudaPropagator`` was
off by 5.6e-3 / 1.0e-2 / 9.3e-3 / 4.7e-2 in H / mu / C / M, and the displacement
form of the elastic solid under an explosion, on all three, by 0.92 / 0.88 / 0.96
in vp / vs / rho -- its gradients were all but gone. Inside ``PropSEM.forward``
(:func:`scaled_above`) a driver call is not scaled a second time.

A domain decomposition runs one adjoint over its ranks, which meet in every halo
sum and in the receiver rows a cut shares: they must run at one scale. Each rank's
peak goes through an all-reduce (max) before the exponent is taken (``reduce`` in
:func:`pow2_scale`), one float64 per backward.

The scale is a 0-dim tensor on the gradients' device, picked by device operations
without a host synchronisation, so ``SEMGraphGradRunner`` captures the choice into
its backward graph with the rest: every replay picks it again from that replay's
gradient.

Only a first-order backward is scaled. A ``create_graph`` backward (a
Hessian-vector product) also sends cotangents into the forward graph at its
inner nodes, where the output's scale never reached them, so it runs unscaled,
and so does every backward of that call after it.
"""
from __future__ import annotations

import contextlib
import contextvars
import math

import torch

from sweep._float64 import float64_device

__all__ = ["BackwardScale", "apply_scaled", "call_scale", "matrix_exp", "pow2_scale",
           "scaled_above"]

# set while PropSEM.forward runs a call whose backward it scales itself
_ABOVE = contextvars.ContextVar("sweep_sem_backward_scaled_above", default=False)


@contextlib.contextmanager
def scaled_above():
    """While open, :func:`call_scale` declines: the caller scales the whole call
    itself (``PropSEM.forward``, from its records back to its models)."""
    token = _ABOVE.set(True)
    try:
        yield
    finally:
        _ABOVE.reset(token)


def pow2_scale(grads, reduce=None, device=None):
    """``2**-e`` with ``e`` the binary exponent of the largest ``|g|`` over ``grads``,
    so that the scaled maximum lies in [0.5, 1). A 0-dim float64 tensor on the
    gradients' device (on the CPU for MPS, which has no float64); 1 when they are all
    zero or not finite. ``e`` is clipped to [-126, 126], which keeps ``s`` a normal
    float32.

    ``reduce`` makes the choice a common one: it takes the local peak (a 1-element
    float64 tensor) and returns the peak over everyone who shares the adjoint -- the
    ranks of a domain decomposition, by an all-reduce max -- so that each of them
    picks the same ``s``. Every rank must join, so it is called also when ``grads``
    hold no element: the peak is then 0, on ``device``. A non-finite peak goes in as
    +inf, so that all of them fall back to 1 together."""
    peaks = [g.detach().abs().amax() for g in grads if g.numel()]
    if not peaks and reduce is None:
        return None
    if peaks:
        work = float64_device(peaks[0].device)      # the CPU on MPS: no float64 there
        m = torch.stack([p.to(work).double() for p in peaks]).amax()
    else:
        work = float64_device(torch.device(device if device is not None
                                           else grads[0].device))
        m = torch.zeros((), dtype=torch.float64, device=work)
    if reduce is not None:
        m = torch.where(torch.isfinite(m), m, torch.full_like(m, math.inf))
        m = reduce(m.reshape(1).clone()).reshape(())
    e = torch.frexp(m).exponent.clamp(-126, 126)
    one = torch.ones_like(m)
    return torch.where(torch.isfinite(m) & (m > 0), torch.ldexp(one, -e), one)


class _Unscale(torch.autograd.Function):
    """Identity on one input of the propagator; its backward divides the gradient
    by the scale the output's backward chose."""

    @staticmethod
    def forward(ctx, box, x):
        ctx.box = box
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        box = ctx.box
        if torch.is_grad_enabled():           # a create_graph backward
            box.off, box.scale = True, None
        if box.off or box.scale is None:
            return None, g
        return None, g / box.scale.to(device=g.device, dtype=g.dtype)

    @staticmethod
    def jvp(ctx, _box, x_t):
        """A tangent (forward-mode AD) passes unchanged, so that the propagator
        sees the dual input -- and refuses it with its own message. A view, as the
        forward returns one."""
        return x_t.view_as(x_t)


class BackwardScale:
    """The power of two one propagator call's backward runs at.

    :meth:`input` wraps every input that may receive a gradient (before the
    forward uses it), :meth:`watch` the output (after it). The output's
    backward picks the scale from the gradient it receives and multiplies that
    gradient by it; each input's backward divides by it.

    The output side is a pre-hook on the node that produced the output (its
    base's node, when it is a view), not a copy: the caller's own hooks and
    ``retain_grad`` on the returned tensor still see the unscaled gradient, the
    tensor is the propagator's own (in-place edits stay allowed), and an edit of
    it in place leaves that node on every path of the backward.

    ``reduce``: the scale is chosen together with the other ranks of a domain
    decomposition (see :func:`pow2_scale`); ``device`` is where this rank's peak
    lives when no gradient reaches it.
    """

    __slots__ = ("scale", "off", "reduce", "device")

    def __init__(self, reduce=None, device=None):
        self.scale = None
        self.off = False
        self.reduce, self.device = reduce, device

    def input(self, x):
        """``x`` behind the unscaling identity, if it is a tensor that requires
        grad; lists and tuples of them element by element; anything else as is."""
        if torch.is_tensor(x):
            return _Unscale.apply(self, x) if x.requires_grad else x
        if isinstance(x, (list, tuple)) and any(
                torch.is_tensor(v) and v.requires_grad for v in x):
            return type(x)(self.input(v) for v in x)
        return x

    def watch(self, out):
        """Scale the gradient that reaches ``out``; returns ``out`` itself. A tuple or
        list stands for the outputs of one Function, which share its node: the first
        of them that has one is watched."""
        for t in (out if isinstance(out, (list, tuple)) else (out,)):
            if torch.is_tensor(t):
                root = t if t._base is None else t._base
                if root.grad_fn is not None:
                    root.grad_fn.register_prehook(self._prehook)
                    break
        return out

    def _prehook(self, grad_outputs):
        if torch.is_grad_enabled():           # a create_graph backward
            self.off, self.scale = True, None
        if self.off:
            return None
        live = [g for g in grad_outputs if g is not None]
        # with a reduce, every rank joins it -- also one that no gradient reached
        s = (pow2_scale(live, self.reduce, self.device)
             if live or self.reduce is not None else None)
        self.scale = s
        if s is None:
            return None
        return tuple(None if g is None else g * s.to(device=g.device, dtype=g.dtype)
                     for g in grad_outputs)


def call_scale(need_bwd, reduce=None, device=None):
    """The scale of one CUDA driver call: a :class:`BackwardScale` when a backward will
    run through it (``need_bwd``); ``None`` when none will, or when the caller scales
    the whole call itself (inside :func:`scaled_above`). ``reduce`` and ``device`` as
    on :class:`BackwardScale`."""
    if not need_bwd or _ABOVE.get():
        return None
    return BackwardScale(reduce, device)


def apply_scaled(box, fn, args):
    """``fn.apply(*args)`` with its backward run at ``box``'s power of two: every
    tensor argument behind :meth:`BackwardScale.input`, the outputs watched. With
    ``box=None`` it is applied as it is."""
    if box is None:
        return fn.apply(*args)
    return box.watch(fn.apply(*(box.input(a) if torch.is_tensor(a) else a
                                for a in args)))


def matrix_exp(x):
    """``torch.linalg.matrix_exp(x)`` whose backward runs on its cotangent times a
    power of two (the largest magnitude into [0.5, 1)) and divides the gradient it
    returns by it again, through a :class:`BackwardScale` of its own. That backward
    exponentiates the block matrix [[x^T, g], [0, x^T]], so the size of the cotangent
    ``g`` enters the scaling and squaring, and its error grows with |g| itself
    (against mpmath: 3.1e-15 at 1, 6.6e-10 at 2**20, 5.8e-4 at 2**40). The Biot drag
    operators go through it; the cotangent they receive carries the forward field's
    size, which no scale of the records' takes away. A ``create_graph`` backward runs
    unscaled."""
    box = BackwardScale()
    return box.watch(torch.linalg.matrix_exp(box.input(x)))
