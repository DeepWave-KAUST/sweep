
import torch
import torch.nn.functional as F

class EdgePadding(torch.autograd.Function):
    """Extend a model into the absorbing pad by replicating its edge values.

    ``EdgePadding.apply(model, pad)`` returns ``model`` padded with
    ``F.pad(..., mode='replicate')``; ``pad`` follows the ``F.pad`` layout
    (last axis first, ``(lo, hi)`` per axis).

    Its two derivative rules are not transposes of each other, on purpose:

    * ``backward`` (reverse mode, vjp) **crops** the incoming gradient to the
      physical box.  What the padded cells collected is dropped.
    * ``jvp`` (forward mode) pads the tangent by **replication**, as the model
      itself is padded, so a tangent is the true derivative of the padded
      model along that direction.

    The transpose of replicate padding would add every padded cell's gradient
    onto the edge cell it was copied from.  The sensitivity of the whole
    absorbing strip would then pile up on the outermost ring of model cells
    and show as an edge artefact in the gradient.  Cropping keeps the model
    gradient free of pad contributions; the compiled kernels follow the same
    rule and image the physical box only.

    The two rules agree for every direction that is zero on the cells the pad
    copies: the outermost ring of the model on each face with a non-zero pad.
    For such a direction ``<jvp(h), g> == <h, backward(g)>`` for any ``g``.
    A direction on that ring breaks the identity by the pad part of ``g``,
    which is why ``torch.autograd.gradcheck`` fails there and why
    forward-mode and double-backward Hessian-vector products differ on it.
    """

    @staticmethod
    def forward(ctx, input_tensor, pad):
        ctx.pad = pad
        ctx.input_ndim = input_tensor.dim()

        # replicate padding
        out = F.pad(input_tensor.unsqueeze(0), pad=pad, mode='replicate')
        return out.squeeze(0)

    @staticmethod
    def backward(ctx, grad_output):
        pad = ctx.pad
        ndim = ctx.input_ndim

        slices = [slice(None)] * grad_output.dim()

        pad_pairs = len(pad) // 2

        for i in range(pad_pairs):
            left = pad[2 * i]
            right = pad[2 * i + 1]

            dim = - (i + 1)

            start = left
            end = -right if right > 0 else None

            slices[dim] = slice(start, end)

        grad_input = grad_output[tuple(slices)]

        return grad_input, None

    @staticmethod
    def jvp(ctx, tangent, pad):
        # linear: a model perturbation is padded the way the model is
        return F.pad(tangent.unsqueeze(0), pad=ctx.pad, mode='replicate').squeeze(0)
