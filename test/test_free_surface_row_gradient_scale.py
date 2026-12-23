"""The free-surface row of eager float32 model gradients, against eager float64.

The surface row of the tangential normal stress uses a ratio of moduli,
``4 mu (lam+mu) / (lam+2mu)``.  Its numerator is ~1e19 Pa^2: formed in Pa, the backward
divided the adjoint by 1e10 (1e19 in ElasticBorn's linearised coefficient) before
multiplying it back, and the quotient fell below float32's smallest number.  Records were
right, and so was every row but the first: at a unit wavelet ElasticBorn's dvp gradient
was exactly zero there and DASMu3D's was off by 3%, a few percent or less of the whole
gradient's norm.  So the first row is compared on its own, for every equation that forms
such a ratio, at a wavelet weak enough that the old form failed.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

import sweep.equations as eqs
from sweep.equations._free_surface import fs_tangential_modulus
from sweep.propagator.options import EagerOptions, Full
from sweep.propagator.torch import PropTorch

# Relative L2 per model, the first row and the rest each on its own.  Measured (CPU): at
# most 2.1e-6; with the coefficient formed in Pa the first row was off by 1.1e-4 (DASMu3D
# at the unit wavelet) to 2.4.
TOL = 1e-5
# (equation, wavelet amplitude as a power of two).  The strain records of the DASMu
# classes are weaker, and below these amplitudes their gradients leave float32's range.
CASES = [("ElasticBorn", 0), ("DASMu3D", 0), ("ElasticBorn", -16), ("Elastic", -16), ("Elastic3D", -16),
         ("ElasticCurvilinear", -16), ("Biot", -16), ("DASMu", -10), ("DASMu3D", -10)]
DH, DT, NT, F0, ABCN = 10.0, 1e-3, 90, 20.0, 6


class _Torch64:
    """The FD eager path hard-codes float32; under this name it runs in float64."""
    float32 = torch.float64

    def __getattr__(self, name):
        return getattr(torch, name)


def _to64(obj, seen):
    """Every float32 tensor an equation holds (derivative operators included)."""
    if torch.is_tensor(obj):
        return obj.double() if obj.dtype == torch.float32 else obj
    if isinstance(obj, (list, tuple)) and not hasattr(obj, "_fields"):
        return type(obj)(_to64(o, seen) for o in obj)
    if isinstance(obj, dict):
        return {k: _to64(v, seen) for k, v in obj.items()}
    if hasattr(obj, "__dict__") and type(obj).__module__.startswith("sweep.") and id(obj) not in seen:
        seen.add(id(obj))
        for k, v in list(vars(obj).items()):
            new = _to64(v, seen)
            if new is not v:
                setattr(obj, k, new)
    return obj


def _models(names, shape):
    z = np.linspace(0, 1, shape[0]).reshape((-1,) + (1,) * (len(shape) - 1)) * np.ones(shape)
    vp, rho = 1800 + 600 * z, 2000 + 200 * z
    values = dict(vp=vp, vs=vp / 1.8, rho=rho, dvp=10 + 10 * z, dvs=5 + 5 * z, drho=5 + 5 * z,
                  H=rho * vp ** 2, mu=rho * (vp / 1.8) ** 2, C=4e9 + 1e9 * z, M=5e9 + 1e9 * z,
                  rho_f=1000 + 20 * z, m=8000 + 500 * z, b=1e6 + 1e5 * z)
    return [values[n].astype(np.float32) for n in names]


def _gradients(name, dtype, amplitude, monkeypatch):
    import sweep.operators.torch as ops
    import sweep.propagator._torch_eager as te
    cls = getattr(eqs, name)
    eq = cls(spatial_order=4, device="cpu", backend="torch")
    names = [m.name for m in eq.model_specs]
    shape = (24, 30) if eq.ndim == 2 else (14, 12, 16)
    with monkeypatch.context() as patch:
        if dtype == torch.float64:
            conv = ops._conv_stencil
            patch.setattr(te, "torch", _Torch64())
            patch.setattr(ops, "_conv_stencil", lambda u, k, *a, **kw: conv(u, k.to(u.dtype), *a, **kw))
        prop = PropTorch(eq, impl="eager", shape=shape, dev="cpu", dh=DH, dt=DT, nt=NT, abcn=ABCN,
                         free_surface=True, memory=Full(), eager_options=EagerOptions(use_compile=False))
        if dtype == torch.float64:
            _to64(prop._backend_impl.equation, set())
        t = np.pi * F0 * (np.arange(NT) * DT - 0.04)
        wavelet = torch.tensor((1 - 2 * t ** 2) * np.exp(-t ** 2), dtype=torch.float32).to(dtype) * amplitude
        mid = [n // 2 for n in shape[:0:-1]]
        src = np.array([[*mid, 5]], np.int32)
        rec = np.array([[[x, *mid[1:], 0] for x in range(2, shape[-1] - 2, 3)]], np.int32)
        models = [torch.tensor(m, dtype=dtype, requires_grad=True) for m in _models(names, shape)]
        record = prop(wavelet, src, rec, models=models)
        assert record.dtype == dtype
        record.square().sum().backward()
    return {n: m.grad.double() for n, m in zip(names, models)}


@pytest.mark.parametrize("name,exponent", CASES)
def test_first_row_matches_float64(name, exponent, monkeypatch):
    amplitude = 2.0 ** exponent
    want = _gradients(name, torch.float64, amplitude, monkeypatch)
    got = _gradients(name, torch.float32, amplitude, monkeypatch)
    error = {}
    for n, ref in want.items():
        for part, a, b in (("first row", got[n][0], ref[0]), ("rest", got[n][1:], ref[1:])):
            if float(b.norm()) == 0:                    # Biot's M: p = 0 on the surface
                assert n == "M" and float(a.norm()) == 0, (n, part)
                continue
            error[f"{n}, {part}"] = float((a - b).norm() / b.norm())
    bad = {k: f"{v:.1e}" for k, v in error.items() if not v <= TOL}
    assert not bad, f"relative L2 against eager float64 above {TOL:g}: {bad}"


def test_scaled_coefficient_keeps_the_bits():
    """The scale is a power of two, so the coefficient is the one formed in Pa, bit for bit."""
    gen = torch.Generator().manual_seed(0)
    vp = 1500 + 5000 * torch.rand(20000, generator=gen)
    vs, rho = vp * 0.68 * torch.rand(20000, generator=gen), 1000 + 2000 * torch.rand(20000, generator=gen)
    lam, mu = rho * (vp ** 2 - 2 * vs ** 2), rho * vs ** 2
    lam2mu = lam + 2 * mu
    assert torch.equal(fs_tangential_modulus(lam, mu, lam2mu), 4.0 * mu * (lam + mu) / lam2mu)
