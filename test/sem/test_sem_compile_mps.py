"""The gradient of the compiled ``PropSEM`` step on an Apple GPU, against the uncompiled one.

Metal binds at most 31 buffers to a kernel. Autograd compiles the step's backward graph when
it first runs it, outside the ``try`` that falls back to the uncompiled step, so a backward
kernel past the limit raised ``InductorError`` out of ``backward()``
(``sweep._compile._mps_options`` keeps the kernels within it).

A step that compiles must also be right: Inductor (torch 2.11) fuses a sum over 8 terms or
more with the ``index_add`` that takes it into a kernel that adds it once per term. The 3-D
Biot gradient had one, 12% off without an error (``biot_vs3d_deformed._at_copies``).
"""
import math

import numpy as np
import pytest
import torch

pytest.importorskip("torch._inductor.config")

import sweep._compile as C
from sweep.propagator import EagerOptions
from sweep.sem import PropSEM, AcousticElasticSEM2D, BiotVSSEM3DDeformed, ElasticSEM3D

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")


def _ricker(nt, dt, f0, t0):
    a = (math.pi * f0 * (torch.arange(nt) * dt - t0)) ** 2
    return (1e6 * (1 - 2 * a) * torch.exp(-a)).float()


def _elastic3d(options):
    """The displacement form in a reflecting box (the class takes no C-PML)."""
    shape, dt, nt = (9, 9, 9), 1e-3, 20
    prop = PropSEM(ElasticSEM3D, shape=shape, dh=10.0, dt=dt, n_order=2, abcn=0,
                   free_surface=("top",), f_dominant=25.0, dev="mps", impl="eager",
                   eager_options=options)
    models = [torch.full(shape, v, device="mps") for v in (2500.0, 1400.0, 2000.0)]
    rec = np.array([[[ix, 4, 2] for ix in range(1, 8)]])
    return prop, _ricker(nt, dt, 25.0, 0.01), np.array([[4, 4, 4]]), rec, models


def _fluid_solid(options):
    """Water over rock with C-PML, long enough to be checkpointed; the models are given per
    element, so that the sea floor falls on element boundaries."""
    n, dh, f0, nt = 41, 25.0, 8.0, 200
    dt = 0.30 * (0.172 * 4 * dh) / (2400.0 * 1.2)
    prop = PropSEM(AcousticElasticSEM2D, shape=(n, n), dh=dh, dt=dt, n_order=4, abcn=12,
                   free_surface=("top",), f_dominant=f0, dev="mps", impl="eager",
                   eager_options=options)
    m = prop.mesh
    water = (m.z_e.amax(dim=(1, 2)) <= 300.0)[:, None, None]
    models = [torch.where(water, fluid, solid).expand(m.n_elements, m.ngll, m.ngll).clone()
              for fluid, solid in ((1500.0, 2400.0), (0.0, 1250.0), (1000.0, 2000.0))]
    rec = np.array([[[ix, 24] for ix in range(14, n - 14, 2)]])
    return prop, _ricker(nt, dt, f0, 1.5 / f0), np.array([[n // 2, 6]]), rec, models


def _biot3d(options):
    """The corners of the elements, which eight of them share, are where the sums were."""
    shape, dt, nt = (9, 9, 9), 5e-4, 24
    prop = PropSEM(BiotVSSEM3DDeformed, shape=shape, dh=10.0, dt=dt, n_order=2, abcn=0,
                   free_surface=("top",), f_dominant=40.0, dev="mps", impl="eager",
                   eager_options=options)
    # H, mu, C, M, rho, rho_f, m and the drag of a water-filled sandstone
    models = [torch.full(shape, v, device="mps")
              for v in (2.257e10, 6.84e9, 4.28e9, 3.678e9, 2192.0, 360.0, 2122.0, 7.778e5)]
    rec = np.array([[[ix, 4, 2] for ix in range(1, 8)]])
    return prop, _ricker(nt, dt, 40.0, 0.005), np.array([[4, 4, 4]]), rec, models


def _run(case, options):
    prop, wavelet, src, rec, models = case(options)
    for m in models:
        m.requires_grad_(True)
    out = prop(wavelet, src, rec, models=models)
    scale = 1.0 / float(out.detach().abs().max())     # keep the fp32 gradients away from underflow
    (out * scale).square().sum().backward()
    return [t.detach().cpu().double() for t in (out, *(m.grad for m in models))]


@pytest.mark.parametrize("case", [_elastic3d, _fluid_solid, _biot3d],
                         ids=["elastic3d", "fluid_solid", "biot3d"])
def test_compiled_gradient_matches_uncompiled_on_mps(monkeypatch, case):
    monkeypatch.setattr(C, "_FAILED", {})
    plain = _run(case, EagerOptions(use_compile=False))
    compiled = _run(case, EagerOptions())
    assert not C._FAILED, "the step fell back to the uncompiled one"
    for i, (a, b) in enumerate(zip(compiled, plain)):        # the record, then a gradient per model
        assert float(b.norm()) > 0 and torch.isfinite(a).all(), i
        assert float((a - b).norm() / b.norm()) < 1e-4, i
