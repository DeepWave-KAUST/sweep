"""Run a PropSEM backward on a power-of-two multiple of the incoming gradient.

In SI units the gradients in the elastic moduli are tiny: with a unit Ricker,
``max |dL/dlambda|`` is 5.6e-34 for a 2-D Biot rock and 5.9e-32 for an explosive
(sxx + szz) source in an elastic solid, and the per-step increments the adjoint
adds up are smaller still. The CUDA core is built with ``--use_fast_math``, which
flushes every float32 below FLT_MIN = 1.18e-38 to zero, so those increments
vanished: against eager float64 the impl='c' gradients of H, mu, C, M were off by
5.6e-3, 1.0e-2, 9.3e-3 and 4.7e-2, those of vp, vs, rho under the explosion by
3.5e-4 to 6.0e-4. Eager float32 keeps the denormals and fails about two decades of
amplitude later -- but it fails too: ViscoBiot's C gradient was off by 1.2e-2 at
unit amplitude in eager float32, in the chain rule from the kernel coefficients to
the models.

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
and impl='c' alike; after it by 2.7e-5 and 4.6e-5.

Only a first-order backward is scaled. A ``create_graph`` backward (a
Hessian-vector product) also sends cotangents into the forward graph at its
inner nodes, where the output's scale never reached them, so it runs unscaled,
and so does every backward of that call after it.
"""
from __future__ import annotations

import torch

from sweep._float64 import float64_device

__all__ = ["BackwardScale", "pow2_scale"]


def pow2_scale(grads):
    """``2**-e`` with ``e`` the binary exponent of the largest ``|g|`` over ``grads``,
    so that the scaled maximum lies in [0.5, 1). A 0-dim float64 tensor on the
    gradients' device (on the CPU for MPS, which has no float64); 1 when they are all
    zero or not finite. ``e`` is clipped to [-126, 126], which keeps ``s`` a normal
    float32."""
    peaks = [g.detach().abs().amax() for g in grads if g.numel()]
    if not peaks:
        return None
    work = float64_device(peaks[0].device)          # the CPU on MPS: no float64 there
    m = torch.stack([p.to(work).double() for p in peaks]).amax()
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
    """

    __slots__ = ("scale", "off")

    def __init__(self):
        self.scale = None
        self.off = False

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
        """Scale the gradient that reaches ``out``; returns ``out`` itself."""
        if torch.is_tensor(out):
            root = out if out._base is None else out._base
            if root.grad_fn is not None:
                root.grad_fn.register_prehook(self._prehook)
        return out

    def _prehook(self, grad_outputs):
        if torch.is_grad_enabled():           # a create_graph backward
            self.off, self.scale = True, None
        if self.off:
            return None
        live = [g for g in grad_outputs if g is not None]
        s = pow2_scale(live) if live else None
        self.scale = s
        if s is None:
            return None
        return tuple(None if g is None else g * s.to(device=g.device, dtype=g.dtype)
                     for g in grad_outputs)
