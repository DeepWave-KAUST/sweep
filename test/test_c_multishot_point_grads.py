"""impl='c' source-point gradients with more than one shot.

The per-point kernels are launched on ``fdtd::Geom::make(npoints, B)``:
``grid(B, ceil(npoints / 256))``, i.e. the shot in ``blockIdx.x`` and the point
in ``blockIdx.y * blockDim.x + threadIdx.x``.  Two of them decoded the other
way round (point from ``blockIdx.x``, shot from ``blockIdx.y``), so only shot 0
was ever visited:

* ``accumulate_source_grad_3d`` (Acoustic3D wavelet gradient) -- the wavelet
  gradient of every shot after the first stayed zero;
* ``tti2nd_rho_grad_source_correction`` (ElasticTTI2nd rho gradient) -- the
  source-cell compensation of the rho imaging was applied to shot 0 only.

One shot was right, so every single-shot gradient check passed.  Here two shots
with different source and receiver positions are compared with eager, with one
wavelet shared by both shots and with one wavelet per shot.  The host (CPU)
core runs the same kernels on the same virtual grid, so it is checked too.
"""
import os

import numpy as np
import pytest
import torch

from gradient_cases import model_arrays
from sweep.equations import Acoustic3D, ElasticTTI2nd
from sweep.propagator.options import EagerOptions, Full
from sweep.propagator.torch import PropTorch


def _host_core() -> bool:
    if os.environ.get("SWEEP_TEST_HOST_CORE", "1").lower() in ("0", "false", "no", "off"):
        return False
    from sweep.backend.c import hostcore
    return hostcore.available()


DEVICES = [
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")),
    pytest.param("cpu", marks=pytest.mark.skipif(not _host_core(), reason="no host (CPU) core at hand")),
]

DH, DT, NT, ABCN = 10.0, 5e-4, 160, 8

# (equation, shape, two source points, two shots of receivers, the gradient
# compared, its tolerance).  Single-shot c-vs-eager differences on these cases
# are 2.8e-3 (Acoustic3D wavelet) and 1e-6 (ElasticTTI2nd rho); with the
# defect the two-shot differences were ~0.5.
CASES = {
    "Acoustic3D-wavelet": (
        Acoustic3D, (16, 18, 20),
        [[9, 7, 7], [8, 8, 6]],
        [[[13, 5, 4], [4, 9, 10]], [[12, 6, 4], [5, 9, 11]]],
        "wavelet", 1e-2),
    "ElasticTTI2nd-rho": (
        ElasticTTI2nd, (40, 48),
        [[20, 15], [18, 13]],
        [[[30, 8], [10, 22]], [[29, 9], [12, 21]]],
        "rho", 1e-4),
}


def _run(cls, impl, dev, shape, src, rec, per_shot):
    eq = cls(spatial_order=4, device=dev, backend="torch")
    kw = dict(shape=shape, abcn=ABCN, dh=DH, dt=DT, nt=NT, dev=dev, memory=Full())
    if impl == "eager":
        prop = PropTorch(eq, backend="torch", impl="eager", eager_options=EagerOptions(use_compile=False), **kw)
    else:
        prop = PropTorch(eq, backend="torch", impl="c", **kw)
        assert prop.impl == "c"
    names = list(prop.model_names)
    models = [torch.tensor(a, device=dev, requires_grad=True) for a in model_arrays(names, shape)]
    t = np.arange(NT) * DT - 0.04
    a = (np.pi * 25.0 * t) ** 2
    w0 = ((1 - 2 * a) * np.exp(-a)).astype(np.float32)
    w = np.stack([w0, -0.5 * w0]) if per_shot else w0
    wavelet_grad = cls is Acoustic3D   # ElasticTTI2nd's c backward has no wavelet slot
    wav = torch.tensor(w, device=dev, requires_grad=wavelet_grad)
    out = prop(wav, np.asarray(src, np.int32), np.asarray(rec, np.int32), models=models)
    (out.double() ** 2).sum().backward()
    grads = dict(zip(names, (m.grad for m in models)))
    if wavelet_grad:
        grads["wavelet"] = wav.grad
    return grads


@pytest.mark.parametrize("per_shot", (False, True), ids=("shared-wavelet", "per-shot-wavelet"))
@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
@pytest.mark.parametrize("dev", DEVICES)
def test_two_shot_point_gradient_matches_eager(case, dev, per_shot):
    cls, shape, src, rec, key, tol = case
    ref = _run(cls, "eager", dev, shape, src, rec, per_shot)[key]
    got = _run(cls, "c", dev, shape, src, rec, per_shot)[key]
    assert torch.isfinite(got).all()
    rel = float((got.double() - ref.double()).norm() / ref.double().norm())
    assert rel < tol, f"{cls.__name__} {key} gradient, 2 shots: c vs eager rel L2 {rel:.2e} (tol {tol:.0e})"
