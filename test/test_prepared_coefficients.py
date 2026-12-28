"""Equations whose step coefficients hold a derivative of a model make them once
per run, in ``prepare_models`` (``prepare_takes_spacing`` hands it the spacing).

They depend on the models and the grid spacing alone; made inside the step, a
compiled rollout differentiated the models (and, in the backward, took the
adjoints) again at every step.  These tests pin: the step gives the same numbers
from raw and from prepared models; a rollout makes the coefficients once,
checkpointed or not; the user's models stay in front, where registered gradient
conditions read them; and the compiled eager boundary-saving gradient agrees
with ``impl='c'`` (``AcousticVRR``, which has no compiled core: with the full
tape run uncompiled).
"""
import numpy as np
import pytest
import torch

import sweep.equations.acoustic_vrr as VRR
import sweep.equations.acoustic_vrz as VRZ
import sweep.equations.elastic_vrr as EVR
import sweep.propagator._torch_eager as TE
from conftest import requires_compile, ricker
from sweep.equations import AcousticVRR, AcousticVRZ, AcousticVRZ3D, ElasticVRR
from sweep.propagator.options import BoundarySaving, Ckpt, EagerOptions, Full
from sweep.propagator.torch import PropTorch

DT = 1e-3
# class: (module, coefficient function, shape, spacing, number of coefficients)
CASES = {
    AcousticVRZ: (VRZ, "vrz_coefficients", (20, 24), (10.0, 12.0), 4),
    AcousticVRZ3D: (VRZ, "vrz_coefficients", (14, 15, 16), (10.0, 11.0, 12.0), 5),
    AcousticVRR: (VRR, "vrr_coefficients", (20, 24), (10.0, 12.0), 3),
    ElasticVRR: (EVR, "vr_coefficients", (20, 24), (10.0, 12.0), 6),
}
EVERY = pytest.mark.parametrize("cls", CASES, ids=lambda c: c.__name__)


def _models(cls, shape, device="cpu"):
    g = torch.Generator().manual_seed(0)
    r = lambda: torch.rand(shape, generator=g)
    vp = 2000 + 300 * r()
    if cls in (AcousticVRZ, AcousticVRZ3D):
        ms = [vp, vp * (1800 + 200 * r())]
    elif cls is AcousticVRR:
        ms = [vp, 2e-3 * (r() - 0.5), 2e-3 * (r() - 0.5)]
    else:
        ms = [vp, vp / 1.8] + [2e-3 * (r() - 0.5) for _ in range(4)]
    return [m.to(device).requires_grad_(True) for m in ms]


def _run(cls, shape, nt, impl, memory, compiled=False, device="cpu", dh=None, so=4, **kw):
    options = EagerOptions(use_compile=compiled) if impl == "eager" else None
    prop = PropTorch(cls(so, device=device, backend="torch"), impl=impl, shape=shape, dh=dh or CASES[cls][3], dt=DT,
                     nt=nt, abcn=6, dev=device, memory=memory, eager_options=options, **kw)
    models = _models(cls, shape, device)
    middle = [n // 2 for n in shape[:0:-1]]                     # (x, y) or (x,)
    src = np.array([[*middle, 4]])
    rec = np.array([[[ix, *middle[1:], 3] for ix in range(1, shape[-1] - 1, 2)]])
    record = prop(torch.from_numpy(ricker(nt, DT, fm=25.0, delay=0.03)).to(device), src, rec, models=models)
    (record / record.detach().abs().max()).square().sum().backward()
    return record.detach(), [m.grad for m in models], prop


@EVERY
def test_raw_and_prepared_models_give_the_same_step(cls):
    shape, extra = CASES[cls][2], CASES[cls][4]
    _, _, prop = _run(cls, shape, 2, "eager", Full())
    impl = prop._backend_impl
    eq, grid, h = impl.equation, tuple(impl._runtime_shape()), impl._equation_spacing
    g = torch.Generator().manual_seed(1)
    fields = [torch.randn((1, 1, *grid), generator=g) for _ in eq.wavefields]
    raw = [m.detach() for m in _models(cls, grid)]
    prepared = impl._prepare_runtime_models(raw)
    assert len(prepared) == len(raw) + extra and all(a is b for a, b in zip(prepared, raw))
    for a, b in zip(eq.func(fields, raw, DT, h, None), eq.func(fields, prepared, DT, h, None)):
        assert torch.equal(a, b)


@EVERY
@pytest.mark.parametrize("memory", [Full(), Ckpt()], ids=["full", "ckpt"])
def test_a_rollout_makes_the_coefficients_once(cls, memory, monkeypatch):
    module, name, shape = CASES[cls][:3]
    calls, original = [], getattr(module, name)
    monkeypatch.setattr(module, name, lambda *a, **k: calls.append(1) or original(*a, **k))
    monkeypatch.setattr(TE, "HOIST_INVARIANTS", False)      # as compiled steps: no dict to keep them in
    _run(cls, shape, 12, "eager", memory)
    assert len(calls) == 1


@requires_compile
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("cls,so,free_surface", [
    (AcousticVRZ3D, 4, False), (AcousticVRZ3D, 4, True), (AcousticVRZ3D, 2, False),
    (AcousticVRZ, 4, False), (AcousticVRR, 4, True), (ElasticVRR, 4, True),
], ids=lambda v: getattr(v, "__name__", str(v)))
def test_compiled_boundary_saving_gradient_matches_the_reference(cls, so, free_surface):
    """AcousticVRZ3D at order 2: with the strips' derivatives retaken from u, Triton aborted on the backward.

    AcousticVRR and ElasticVRR run with the free surface: under an absorbing top, boundary saving's own
    gradient is off the full tape's in the outermost rows (2e-3 of the vp, 2e-4 of the vs gradient here),
    whether the coefficients are made in the step or before it."""
    kw = dict(device="cuda", dh=10.0, so=so, free_surface=free_surface)
    shape, nt = ((32, 30, 34) if cls is AcousticVRZ3D else (48, 56)), 160
    reference = ("eager", Full()) if cls is AcousticVRR else ("c", BoundarySaving())
    rec_r, grads_r, _ = _run(cls, shape, nt, *reference, **kw)
    rec, grads, prop = _run(cls, shape, nt, "eager", BoundarySaving(), compiled=True, **kw)
    assert prop._backend_impl.use_compile, "the step fell back to uncompiled"
    errors = [float((rec - rec_r).norm() / rec_r.norm())] + [
        float((a - b).norm() / b.norm()) for a, b in zip(grads, grads_r)]
    assert errors[0] < 1e-5 and max(errors[1:]) < 1e-4, errors
