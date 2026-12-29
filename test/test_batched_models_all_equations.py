"""A model per shot, ``(B, *spatial)``, for every finite-difference equation.

An equation that sets ``supports_batched_models`` promises that shot ``b`` of a
batch runs in ``model[b]``.  Here every shot has its own models, its own source
and its own receiver positions and depth, and the batched call is compared
with one call per shot:

* the record, bit for bit with ``impl='c'`` (to float32 rounding with eager,
  whose convolutions may take another kernel for another batch size);
* the gradient of each shot's models;
* with ``impl='c'``, the Hessian-vector products of K directions in one call
  (``hessian_vector_products`` gives each direction its own copy of the
  models) against the same call with the equation's flag off, which runs the
  directions one after another.

The single-shot record on shot 0's models, and at shot 0's receivers, differs
from the per-shot one by percents, so a run that read the wrong model or the
wrong receivers cannot pass.

Every finite-difference equation of the registry is either tested here or
listed in ``NOT_PER_SHOT`` with its reason: a new equation has to choose.
"""

import numpy as np
import pytest
import torch

from conftest import requires_binding
from sweep.autodiff import hessian_vector_products
from sweep.equations._registry import get_equation, list_equations
from sweep.propagator.options import BoundarySaving, EagerOptions, Full
from sweep.propagator.torch import PropTorch

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DH, DT, ABCN = 10.0, 6e-4, 6
SHAPE_NT = {2: ((36, 44), 120), 3: ((16, 14, 16), 70)}
# Uncompiled 3-D eager on a CPU is what this file costs a runner without a GPU:
# two shots there, three on a GPU.
B = 3 if torch.cuda.is_available() else 2

# Equations that do not take a model per shot, and why.
NOT_PER_SHOT = {
    "ViscoElastic": "prepare_models computes the step coefficients from the first shot's models",
    "AcousticBorn": "the Born kernels were not checked per shot",
    "AcousticBorn3D": "the Born kernels were not checked per shot",
    "AcousticVTIBorn": "the Born kernels were not checked per shot",
    "AcousticTTIBorn": "the Born kernels were not checked per shot",
}

# impl='c' returns these gradients only (the equation's ``c_refuse_grads``).
C_GRADIENTS = {"ElasticBorn": ("dvp", "dvs", "drho")}

FD = list_equations("fd")
PER_SHOT = [n for n in FD if get_equation(n).supports_batched_models]

# Eager, batched against one call per shot: relative limits on the record and on
# the gradient.  Another batch size may take another convolution kernel, which
# moves the result by float32 rounding.  The pure-qP operators divide by the
# wavefield's own gradient and amplify it: with ATEN_CPU_CAPABILITY=default the
# record moves by 2e-5 and the delta gradient by 1.2e-3 (AcousticVTI), and in
# float64 arithmetic by 0.  The wrong shot's model changes the gradient by 100%
# or more.
EAGER_LIMITS = (5e-6, 5e-5)
EAGER_LIMITS_QP = (1e-4, 1e-2)
QP = ("AcousticVTI", "AcousticTTI")

# base + span * g, g in [0, 1]
RECIPES = {
    "vp": (2000.0, 400.0), "vs": (1100.0, 250.0), "rho": (2000.0, 200.0),
    "vp0": (2000.0, 400.0), "vs0": (1100.0, 250.0), "vh": (2200.0, 400.0),
    "vv": (2000.0, 400.0), "v": (2100.0, 400.0), "mp": (0.03, 0.01), "z": (4.0e6, 1.0e6),
    "epsilon": (0.08, 0.04), "delta": (0.03, 0.02), "eta": (0.04, 0.02), "gamma": (0.05, 0.02),
    "theta": (0.25, 0.10), "phi": (0.15, 0.08),
    "rx": (0.0, 0.01), "rz": (0.0, 0.01),
    "Rp_x": (0.0, 0.01), "Rp_z": (0.0, 0.01), "Rs_x": (0.0, 0.01), "Rs_z": (0.0, 0.01),
    "Q": (40.0, 40.0), "Qp": (60.0, 40.0), "Qs": (40.0, 30.0), "omega": (2 * np.pi * 25.0, 0.0),
    "dvp": (10.0, 10.0), "dvs": (5.0, 5.0), "drho": (5.0, 5.0),
}


def _equation(name, order=4):
    return get_equation(name)(spatial_order=order, device=DEV, backend="torch")


def _shape_nt(name):
    return SHAPE_NT[int(getattr(_equation(name), "ndim", 2))]


def _models(name, shape):
    """One smooth, non-uniform float32 model per parameter of ``name``."""
    z = np.linspace(0.0, 1.0, shape[0], dtype=np.float32).reshape([-1] + [1] * (len(shape) - 1))
    x = np.linspace(0.0, 1.0, shape[-1], dtype=np.float32).reshape([1] * (len(shape) - 1) + [-1])
    g = (0.8 * z + 0.2 * x) * np.ones(shape, dtype=np.float32)
    if name == "Biot":
        from sweep.equations.biot import biot_from_biot_constants
        coef = biot_from_biot_constants(P=2.0332e10, Q=0.0953e10, R=0.0331e10, N=0.684e10,
                                        rho11=2167.0, rho12=-83.0, rho22=191.0, b=0.0, phi=0.3)
        # 5% smooth variation on the moduli and densities; the damping b stays 0
        return [(float(c) * (1.0 + 0.05 * g) if i < 7 else np.full(shape, float(c))).astype(np.float32)
                for i, c in enumerate(coef)]
    return [(RECIPES[n][0] + RECIPES[n][1] * g).astype(np.float32) for n in _equation(name).models]


def _shot_models(name, shape, batch=B):
    """``(batch, *shape)`` per parameter: every shot a different model."""
    idx = np.indices(shape).astype(np.float32)
    out = []
    for k, a in enumerate(_models(name, shape)):
        per = [a * (1.0 + 0.09 * b / max(batch - 1, 1))
               * (1.0 + 0.02 * np.sin(0.21 * (b + 1) * idx[0] + 0.13 * (k + 1) * idx[-1])) for b in range(batch)]
        out.append(torch.tensor(np.stack(per).astype(np.float32), device=DEV))
    return out


def _geometry(shape, batch=B):
    """Per-shot sources and per-shot receiver positions, ``(x, [y,] z)``:
    shot b's receivers are shifted by b cells in x and sit at depth 4 + b % 3."""
    nz, nx = shape[0], shape[-1]
    sx = np.linspace(nx // 4, 3 * nx // 4, batch).round().astype(np.int64)
    rx = np.arange(4, nx - 5, 3, dtype=np.int64)
    if len(shape) == 2:
        src = np.stack([sx, np.full(batch, 7)], -1)
        rec = np.stack([np.stack([rx + b, np.full_like(rx, 4 + b % 3)], -1) for b in range(batch)])
    else:
        ny = shape[1]
        src = np.stack([sx, np.full(batch, ny // 2), np.full(batch, 6)], -1)
        gy, gx = np.meshgrid(np.arange(4, ny - 4, 3, dtype=np.int64), rx, indexing="ij")
        rec = np.stack([np.stack([gx.ravel() + b, gy.ravel(), np.full(gx.size, 4 + b % 3)], -1)
                        for b in range(batch)])
    return src.astype(np.int64), rec.astype(np.int64)


def _wavelet(nt):
    t = np.arange(nt, dtype=np.float32) * DT - 0.03
    a = (np.pi * 25.0 * t) ** 2
    return torch.tensor(((1.0 - 2.0 * a) * np.exp(-a)).astype(np.float32), device=DEV)


def _prop(name, impl, memory, free_surface=False):
    shape, nt = _shape_nt(name)
    kw = dict(shape=shape, dh=DH, dt=DT, dev=DEV, abcn=ABCN, nt=nt, backend="torch", impl=impl,
              free_surface=free_surface, memory=memory())
    if impl == "eager":
        # uncompiled: no compile time
        kw["eager_options"] = EagerOptions(use_compile=False)
    return PropTorch(_equation(name), **kw)


def _rel(a, b):
    scale = b.abs().max().item()
    return (a - b).abs().max().item() / scale if scale > 0 else a.abs().max().item()


def _cells():
    """(equation, impl, memory, free surface) for every equation taking a model per shot."""
    cuda = requires_binding()
    for name in PER_SHOT:
        cls = get_equation(name)
        yield pytest.param(name, "eager", Full, False, id=f"{name}-eager-full")
        if getattr(cls, "C_NAME", None) is None:
            continue
        fs = bool(getattr(cls, "supports_free_surface", True))
        yield pytest.param(name, "c", Full, fs, id=f"{name}-c-full{'-fs' if fs else ''}", marks=cuda)
        if getattr(cls, "supports_boundary_saving_c", True):
            yield pytest.param(name, "c", BoundarySaving, False, id=f"{name}-c-bs", marks=cuda)


@pytest.mark.parametrize("name, impl, memory, free_surface", list(_cells()))
def test_batched_models_match_one_call_per_shot(name, impl, memory, free_surface):
    shape, nt = _shape_nt(name)
    record_limit, gradient_limit = EAGER_LIMITS_QP if impl == "eager" and name in QP else EAGER_LIMITS
    wav, (src, rec), models = _wavelet(nt), _geometry(shape), _shot_models(name, shape)
    assert not np.array_equal(rec[0], rec[1])
    solver = lambda: _prop(name, impl, memory, free_surface)

    def one(b, model_of=None, rec_of=None):
        m, r = (b if model_of is None else model_of), (b if rec_of is None else rec_of)
        return solver()(wav, src[b:b + 1], rec[r:r + 1], models=[x[m] for x in models])

    with torch.no_grad():
        batched = solver()(wav, src, rec, models=models)
        looped = torch.cat([one(b) for b in range(B)])
        # the controls: what shot 1 returns on the wrong model / at the wrong receivers
        assert _rel(one(1, model_of=0), looped[1:2]) > 1e-3
        assert _rel(one(1, rec_of=0), looped[1:2]) > 1e-3
    assert torch.isfinite(batched).all() and looped.abs().max() > 0
    if impl == "c":
        assert torch.equal(batched, looped)
    else:
        assert _rel(batched, looped) <= record_limit

    obs = 0.9 * torch.roll(looped, 3, dims=1)
    params = _equation(name).models
    wanted = [impl != "c" or par in C_GRADIENTS.get(name, params) for par in params]
    leaves = [m.clone().requires_grad_(w) for m, w in zip(models, wanted)]
    (0.5 * (solver()(wav, src, rec, models=leaves) - obs).square().sum()).backward()
    for b in range(B):
        single = [m[b].clone().requires_grad_(w) for m, w in zip(models, wanted)]
        (0.5 * (solver()(wav, src[b:b + 1], rec[b:b + 1], models=single) - obs[b:b + 1]).square().sum()).backward()
        for par, got, ref in zip(params, leaves, single):
            assert (got.grad is None) == (ref.grad is None), par
            if ref.grad is not None:
                assert got.grad.shape == (B, *shape)
                assert _rel(got.grad[b], ref.grad) <= gradient_limit, (par, b)


def _hvp_equations():
    """Equations with a compiled core that returns every gradient and a
    Hessian-vector product.  (Eager lays a model per shot out the same way for
    the product as for the gradient above, and its double backward is slow.)"""
    return [n for n in PER_SHOT if getattr(get_equation(n), "C_NAME", None) is not None
            and n not in C_GRADIENTS and _equation(n).curvature_refusal() is None]


@requires_binding()
@pytest.mark.parametrize("name", _hvp_equations())
def test_batched_hessian_vector_products_match_one_direction_at_a_time(name, monkeypatch):
    impl = "c"
    shape, nt = _shape_nt(name)
    wav, (src, rec), base = _wavelet(nt), _geometry(shape, 2), [torch.tensor(a, device=DEV) for a in _models(name, shape)]
    with torch.no_grad():
        obs = _prop(name, impl, Full)(wav, src, rec, models=[1.02 * m for m in base])
    loss = lambda syn: 0.5 * (syn - obs).square().sum()
    gen, inner = torch.Generator().manual_seed(1), torch.zeros(shape)
    inner[(slice(2, -2),) * len(shape)] = 1.0
    directions = [(torch.randn(3, *shape, generator=gen) * inner).to(DEV) * (0.01 * m.abs().mean() + 1e-4)
                  for m in base]
    batched = hessian_vector_products(_prop(name, impl, Full), wav, src, rec, base, directions, loss)
    monkeypatch.setattr(get_equation(name), "supports_batched_models", False)
    in_turn = hessian_vector_products(_prop(name, impl, Full), wav, src, rec, base, directions, loss)
    scale = max(h.abs().max().item() for h in in_turn if h is not None)
    for par, got, ref in zip(_equation(name).models, batched, in_turn):
        assert (got is None) == (ref is None), par
        if ref is not None:
            assert (got - ref).abs().max().item() <= 2e-4 * max(ref.abs().max().item(), 1e-6 * scale), par


@pytest.mark.parametrize("name", sorted(NOT_PER_SHOT))
@pytest.mark.parametrize("impl", ["eager", pytest.param("c", marks=requires_binding())])
def test_equations_without_per_shot_models_refuse_them(name, impl):
    shape, nt = _shape_nt(name)
    src, rec = _geometry(shape)
    with pytest.raises(NotImplementedError, match="does not take a model per shot"):
        _prop(name, impl, Full)(_wavelet(nt), src, rec, models=_shot_models(name, shape))


def test_every_fd_equation_is_decided():
    """Each finite-difference equation takes a model per shot (and is tested
    above) or is in ``NOT_PER_SHOT`` with its reason."""
    assert sorted(set(FD) - set(PER_SHOT)) == sorted(NOT_PER_SHOT)
