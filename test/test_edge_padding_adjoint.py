"""The derivative rules of ``sweep.utils.torch.EdgePadding``.

The forward replicates the model's edge values into the pad.  Reverse mode
crops the gradient to the physical box (the pad's share is dropped, not added
onto the edge cells); forward mode pads the tangent by replication.  The two
are transposes of each other only for directions that are zero on the cells
the pad copies -- the outermost ring of each padded face.
"""
import pytest
import torch
import torch.autograd.forward_ad as fwAD
import torch.nn.functional as F

from sweep.utils.torch import EdgePadding

# (model shape, F.pad layout: last axis first, (lo, hi) per axis)
CASES = [
    ((6, 7), (3, 3, 3, 3)),
    ((6, 7), (2, 4, 0, 3)),            # per-face widths, no pad on the first face
    ((4, 5, 6), (2, 2, 3, 3, 1, 1)),
]


def _replicate(x, pad):
    return F.pad(x.unsqueeze(0), pad=pad, mode="replicate").squeeze(0)


def _crop(y, pad):
    index = [slice(None)] * y.dim()
    for i in range(len(pad) // 2):
        lo, hi = pad[2 * i], pad[2 * i + 1]
        index[-(i + 1)] = slice(lo, y.shape[-(i + 1)] - hi)
    return y[tuple(index)]


def _ring_mask(shape, pad):
    """1 on the cells the pad copies: the outer cell layer of each padded face."""
    mask = torch.zeros(shape, dtype=torch.float64)
    for i in range(len(pad) // 2):
        lo, hi = pad[2 * i], pad[2 * i + 1]
        if lo > 0:
            mask.select(-(i + 1), 0).fill_(1.0)
        if hi > 0:
            mask.select(-(i + 1), -1).fill_(1.0)
    return mask


def _tensors(shape, pad, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(shape, generator=g, dtype=torch.float64)
    h = torch.randn(shape, generator=g, dtype=torch.float64)
    w = torch.randn(_replicate(x, pad).shape, generator=g, dtype=torch.float64)
    return x, h, w


def _vjp(x, pad, w):
    x = x.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(EdgePadding.apply(x, pad), x, grad_outputs=w)
    return grad


def _jvp(x, pad, h):
    with fwAD.dual_level():
        out = EdgePadding.apply(fwAD.make_dual(x, h), pad)
        return fwAD.unpack_dual(out).tangent.clone()


@pytest.mark.parametrize("shape, pad", CASES)
def test_forward_replicates_the_edge(shape, pad):
    x, _, _ = _tensors(shape, pad)
    y = EdgePadding.apply(x, pad)
    assert torch.equal(y, _replicate(x, pad))
    assert torch.equal(_crop(y, pad), x)


@pytest.mark.parametrize("shape, pad", CASES)
def test_vjp_is_a_crop(shape, pad):
    x, _, w = _tensors(shape, pad)
    grad = _vjp(x, pad, w)
    assert torch.equal(grad, _crop(w, pad))
    # the transpose of the replicate padding would add the pad onto the ring
    xr = x.clone().requires_grad_(True)
    (transpose,) = torch.autograd.grad((_replicate(xr, pad) * w).sum(), xr)
    ring = _ring_mask(shape, pad).bool()
    assert torch.equal(transpose[~ring], grad[~ring])
    assert not torch.allclose(transpose[ring], grad[ring])


@pytest.mark.parametrize("shape, pad", CASES)
def test_jvp_replicates_the_tangent(shape, pad):
    x, h, _ = _tensors(shape, pad)
    assert torch.equal(_jvp(x, pad, h), _replicate(h, pad))


@pytest.mark.parametrize("shape, pad", CASES)
def test_adjoint_identity_holds_off_the_ring(shape, pad):
    x, h, w = _tensors(shape, pad)
    h = h * (1.0 - _ring_mask(shape, pad))
    lhs = (_jvp(x, pad, h) * w).sum()
    rhs = (h * _vjp(x, pad, w)).sum()
    assert torch.allclose(lhs, rhs, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("shape, pad", CASES)
def test_adjoint_identity_fails_on_the_ring(shape, pad):
    x, h, w = _tensors(shape, pad)
    h = h * _ring_mask(shape, pad)
    jh = _jvp(x, pad, h)
    lhs = (jh * w).sum()
    rhs = (h * _vjp(x, pad, w)).sum()
    # the gap is exactly the pad's share of <J h, w>, which the crop drops
    in_box = torch.zeros_like(w)
    _crop(in_box, pad).fill_(1.0)
    pad_share = (jh * w * (1.0 - in_box)).sum()
    assert torch.allclose(lhs - rhs, pad_share, rtol=1e-12, atol=1e-12)
    assert abs(lhs - rhs) > 1e-3 * (abs(lhs) + abs(rhs))


def test_gradcheck_fails_on_the_ring_only():
    shape, pad = (5, 6), (2, 2, 2, 2)
    x, _, _ = _tensors(shape, pad)
    ring = _ring_mask(shape, pad)

    def interior(inner):          # perturbs cells off the ring only
        full = x.clone()
        full[1:-1, 1:-1] = inner
        return EdgePadding.apply(full, pad)

    inner = x[1:-1, 1:-1].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(interior, (inner,), check_forward_ad=True)
    assert ring[1:-1, 1:-1].sum() == 0

    full = x.clone().requires_grad_(True)
    assert not torch.autograd.gradcheck(lambda m: EdgePadding.apply(m, pad), (full,),
                                        raise_exception=False)
