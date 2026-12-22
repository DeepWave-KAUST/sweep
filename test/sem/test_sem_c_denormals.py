"""impl='c' keeps float32 denormals: the CUDA core is built --use_fast_math
--ftz=false (``sweep.backend.c.jit._CORE_FLAGS``).

PropSEM runs its backward at a power of two (``sweep.sem.backward_scale``), which
keeps the adjoint field near 1; the gradient kernels multiply it by the forward
field, and on a large model those products sit below FLT_MIN = 1.18e-38. Here the
3-D elastic solid of the suite's other cases is made 100 times larger (dh 2 km,
dt 0.1 s, f0 0.08 Hz, the same grid): on a core that flushed to zero its gradients
lost the weak parts -- against eager float64, vp off by 0.15 under a unit wavelet
and by 1.3 under 1e-2 times it (two bars at the source column were all that was
left). Without the flush (RTX 6000 Ada, max over vp, vs, rho): 2.4e-6 and 3.3e-6;
eager float32 1.9e-6 and 1.8e-6.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from sweep.propagator import EagerOptions
from sweep.sem import ElasticSEM3D, PropSEM

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

SHAPE = (21, 17, 25)
SRC = np.array([[10.0, 6.0, 6.0]])
_R = np.arange(3, 23, 4)
REC = np.stack([_R + 0.0, np.full(len(_R), 9.0), np.full(len(_R), 3.0)], -1)[None]
X = 100.0                          # the model X times larger: dh and dt times X, f0 over X
NT = 200


def _grads(impl, dtype, amp):
    """dL/d(vp, vs, rho) of sum(d**2) for a force source under a free surface."""
    dev = torch.device("cuda")
    kw = dict(eager_options=EagerOptions(use_compile=False)) if impl == "eager" else {}
    p = PropSEM(ElasticSEM3D, shape=SHAPE, dh=20.0 * X, dt=1e-3 * X, nt=NT, n_order=4,
                f_dominant=8.0 / X, free_surface=True, abcn=0, dev=dev, dtype=dtype,
                impl=impl, **kw)
    assert p.impl == impl
    z = torch.arange(SHAPE[0], dtype=torch.float32)[:, None, None].expand(SHAPE)
    x = torch.arange(SHAPE[2], dtype=torch.float32)[None, None, :].expand(SHAPE)
    vp = 2200.0 + 15.0 * z + 120.0 * torch.sin(x / 7.0)
    ms = [m.to(dtype).contiguous().to(dev).requires_grad_(True)
          for m in (vp, vp / 1.8, torch.full(SHAPE, 2100.0))]
    t = np.arange(NT) * 1e-3 * X - 0.15 * X
    a = (np.pi * 8.0 / X * t) ** 2
    w = torch.tensor(amp * (1 - 2 * a) * np.exp(-a), dtype=torch.float32).to(dev, dtype)
    p(w, SRC, REC, models=ms).square().sum().backward()
    return [m.grad.double().cpu() for m in ms]


@pytest.mark.parametrize("amp", [1.0, 1e-2])
def test_a_large_model_keeps_its_gradients(amp):
    ref = _grads("eager", torch.float64, amp)
    got = _grads("c", torch.float32, amp)
    for name, g, r in zip(("vp", "vs", "rho"), got, ref):
        rel = float((g - r).norm() / r.norm())
        assert rel < 1e-5, f"{name}: {rel:.2e} against eager float64"
