"""PropSEM runs its backward on the incoming gradient times a power of two and divides
the gradients it returns by it again (``sweep.sem.backward_scale``), so that the CUDA
kernels' flush to zero keeps the moduli gradients, ~1e-33 per pascal under a unit
wavelet. On the CPU, eager: the scaling changes no bit where nothing under- or
overflows; the caller sees the unscaled gradient of the output (``retain_grad``, its
hooks), and may still edit it in place; a ``create_graph`` backward (a Hessian-vector
product) runs unscaled. Where it changes the numbers -- the CUDA kernels -- is in
test_sem_c_biot2d.py and test_sem_c_vs2d.py.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from sweep.propagator import EagerOptions, Full
from sweep.sem import ElasticVSSEM2DDeformed, PropSEM, prop_base
from sweep.sem.backward_scale import BackwardScale, matrix_exp, pow2_scale

SHAPE, NT, DT = (21, 33), 120, 5e-4


class _NoScale:
    """PropSEM.forward without the scaling."""

    def input(self, x):
        return x

    def watch(self, out):
        return out


def _run(monkeypatch, scaled, *, misfit=None, edit=False, hook=None):
    """Records, model gradients and the record's gradient of one eager float64 run of
    an explosion under a free surface; ``misfit(d)`` defaults to ``sum(d**2)``."""
    monkeypatch.setattr(prop_base, "BackwardScale", BackwardScale if scaled else _NoScale)
    p = PropSEM(ElasticVSSEM2DDeformed, impl="eager", shape=SHAPE, dh=10.0, n_order=4,
                dt=DT, nt=NT, dev="cpu", dtype=torch.float64, abcn=8, free_surface=True,
                f_dominant=12.0, source_type=["sxx", "szz"], memory=Full(),
                eager_options=EagerOptions(use_compile=False))
    r = torch.arange(SHAPE[0], dtype=torch.float64)[:, None]
    vp = (2400.0 + 20.0 * r).expand(SHAPE).contiguous()
    ms = [m.clone().requires_grad_(True) for m in (vp, vp / 1.8, 0.3 * vp + 1000.0)]
    t = np.arange(NT) * DT - 1.2 / 12.0
    a = (math.pi * 12.0 * t) ** 2
    rec = np.stack([np.arange(4.0, 29.0, 4.0), np.full(7, 4.0)], 1)[None]
    d = p(torch.from_numpy((1 - 2 * a) * np.exp(-a)), np.array([[16.3, 10.7]]), rec,
          models=ms)
    d.retain_grad()
    if hook is not None:
        d.register_hook(hook)
    if edit:
        d[..., 0] = 0.0                              # in place, on PropSEM's own tensor
    (d.square().sum() if misfit is None else misfit(d)).backward()
    return d.detach(), [m.grad for m in ms], d.grad


def test_the_scaling_changes_no_bit(monkeypatch):
    _, g0, _ = _run(monkeypatch, False)
    _, g1, _ = _run(monkeypatch, True)
    for a, b in zip(g0, g1):
        assert torch.equal(a, b)


def test_the_caller_sees_the_unscaled_gradient_of_the_records(monkeypatch):
    seen = []
    w = None

    def misfit(d):
        nonlocal w
        w = torch.linspace(-1.0, 1.0, d.numel(), dtype=d.dtype).reshape(d.shape)
        return (w * d).sum()

    _, g1, dg = _run(monkeypatch, True, misfit=misfit, hook=lambda g: seen.append(g.clone()))
    assert torch.equal(dg, w) and torch.equal(seen[0], w)
    _, g0, _ = _run(monkeypatch, False, misfit=misfit)
    for a, b in zip(g0, g1):
        assert torch.equal(a, b)


def test_an_edit_of_the_records_in_place_is_differentiated(monkeypatch):
    _, g0, _ = _run(monkeypatch, False, edit=True)
    _, g1, _ = _run(monkeypatch, True, edit=True)
    _, g2, _ = _run(monkeypatch, True)
    for a, b, c in zip(g0, g1, g2):
        assert torch.equal(a, b) and not torch.equal(b, c)


def test_a_hessian_vector_product_runs_unscaled(monkeypatch):
    def hv(scaled):
        hold = {}

        def misfit(d):
            hold["d"] = d
            return d.square().sum()

        monkeypatch.setattr(prop_base, "BackwardScale",
                            BackwardScale if scaled else _NoScale)
        p = PropSEM(ElasticVSSEM2DDeformed, impl="eager", shape=SHAPE, dh=10.0, n_order=4,
                    dt=DT, nt=NT, dev="cpu", dtype=torch.float64, abcn=8,
                    free_surface=True, f_dominant=12.0, source_type=["sxx", "szz"],
                    memory=Full(), eager_options=EagerOptions(use_compile=False))
        vp = torch.full(SHAPE, 2500.0, dtype=torch.float64)
        ms = [m.clone().requires_grad_(True) for m in (vp, vp / 1.8, 0.3 * vp + 1000.0)]
        t = np.arange(NT) * DT - 1.2 / 12.0
        a = (math.pi * 12.0 * t) ** 2
        rec = np.stack([np.arange(4.0, 29.0, 4.0), np.full(7, 4.0)], 1)[None]
        d = p(torch.from_numpy((1 - 2 * a) * np.exp(-a)), np.array([[16.3, 10.7]]), rec,
              models=ms)
        g = torch.autograd.grad(misfit(d), ms, create_graph=True)
        v = [torch.linspace(0.5, 1.5, m.numel(), dtype=m.dtype).reshape(m.shape) for m in ms]
        h = torch.autograd.grad(sum((gi * vi).sum() for gi, vi in zip(g, v)), ms)
        return [x.detach() for x in g], h

    g0, h0 = hv(False)
    g1, h1 = hv(True)
    for a, b in zip(g0 + list(h0), g1 + list(h1)):
        assert torch.equal(a, b)


def test_a_dual_model_meets_propsems_own_refusal():
    """With grad enabled the scaling wraps the models before PropSEM looks at them; a
    tangent must pass that wrapping for PropSEM to refuse it in its own words."""
    import torch.autograd.forward_ad as fwAD
    p = PropSEM(ElasticVSSEM2DDeformed, impl="eager", shape=SHAPE, dh=10.0, n_order=4,
                dt=DT, nt=NT, dev="cpu", dtype=torch.float64, abcn=8, free_surface=True,
                f_dominant=12.0, source_type=["sxx", "szz"],
                eager_options=EagerOptions(use_compile=False))
    vp = torch.full(SHAPE, 2500.0, dtype=torch.float64)
    with pytest.raises(RuntimeError, match=r"PropSEM does not carry forward-mode"):
        with fwAD.dual_level():
            ms = [fwAD.make_dual(m.clone().requires_grad_(True), torch.ones_like(m))
                  for m in (vp, vp / 1.8, 0.3 * vp + 1000.0)]
            p(torch.ones(NT, dtype=torch.float64), np.array([[16.3, 10.7]]),
              np.array([[[8.0, 4.0]]]), models=ms)


@pytest.mark.parametrize("peak,expect", [(3.0, 0.25), (0.5, 1.0), (1e-34, None),
                                         (0.0, 1.0), (float("inf"), 1.0)])
def test_pow2_scale(peak, expect):
    """The power of two that brings the largest magnitude into [0.5, 1); 1 when there
    is nothing to scale."""
    s = float(pow2_scale([torch.tensor([peak, -peak / 3])]))
    if expect is None:
        assert 0.5 <= peak * s < 1.0 and math.log2(s).is_integer()
    else:
        assert s == expect


def _drag_like(k=3, n=64):
    """[[-A, I], [0, 0]] * dt, the shape the Biot drag operators exponentiate, and a
    cotangent of peak 0.75 (where torch's backward of matrix_exp is accurate)."""
    g = torch.Generator().manual_seed(0)
    A = torch.randn(n, k, k, dtype=torch.float64, generator=g) * 1e3
    eye = torch.eye(k, dtype=torch.float64).expand(n, k, k)
    top = torch.cat([-A, eye], 2)
    cot = torch.randn(n, 2 * k, 2 * k, dtype=torch.float64, generator=g)
    return torch.cat([top, torch.zeros_like(top)], 1) * 5e-4, cot / cot.abs().max() * 0.75


def _matexp_grad(fn, M, cot, c):
    x = M.clone().requires_grad_(True)
    gx, = torch.autograd.grad(fn(x), x, cot * c)
    return gx / c


def test_matrix_exp_backward_does_not_depend_on_the_cotangents_size():
    """torch's backward of matrix_exp exponentiates [[x^T, g], [0, x^T]]: its error
    grows with |g| (here, against c times the backward at a cotangent of peak 0.75:
    1.8e-10, 1.4e-4 and 0.28 at c = 1e6, 1e12, 1e15). The wrapper the Biot drag
    operators use runs it at a power of two: 2.6e-16 at all three."""
    M, cot = _drag_like()
    ref = _matexp_grad(torch.linalg.matrix_exp, M, cot, 1.0)
    rel = lambda a: float((a - ref).norm() / ref.norm())  # noqa: E731
    for c in (1e6, 1e12, 1e15):
        assert rel(_matexp_grad(matrix_exp, M, cot, c)) < 1e-14, c
    # What the wrapper is for. If this fails, torch's backward no longer depends on
    # the cotangent's size and the wrapper may go.
    assert rel(_matexp_grad(torch.linalg.matrix_exp, M, cot, 1e12)) > 1e-6


def test_matrix_exp_create_graph_runs_unscaled():
    """A create_graph backward (a Hessian-vector product) is torch's own, bit for bit,
    and differentiable."""
    M, cot = _drag_like()
    out = []
    for fn in (matrix_exp, torch.linalg.matrix_exp):
        x = M.clone().requires_grad_(True)
        gx, = torch.autograd.grad(fn(x), x, cot, create_graph=True)
        hv, = torch.autograd.grad(gx.sum(), x)
        out.append((gx, hv))
    assert torch.equal(out[0][0], out[1][0]) and torch.equal(out[0][1], out[1][1])

