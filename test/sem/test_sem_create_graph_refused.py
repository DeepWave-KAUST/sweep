"""``create_graph=True`` is refused where a SEM backward is off the autograd tape.

The CUDA drivers (``impl='c'``) return the compiled adjoint's gradients, and eager
boundary saving re-runs each step on detached copies. Under ``create_graph=True``
both used to hand back a gradient whose only graph was the chain from vp to the
moduli, so a Hessian-vector product ran without an error and came back wrong (2-D
acoustic, 41 x 81, 700 steps: 1/27 the length of the difference of two gradients,
at 112 degrees to it). Both now raise, naming what works. The compiled eager step and the
checkpointed rollout raised already, but without naming the uncompiled step; they now
do. Eager with the full tape, uncompiled, stays twice-differentiable
(test_sem_backward_scale.py).
"""
from __future__ import annotations

import importlib
import inspect
import pathlib
import pkgutil
import subprocess
import sys

import numpy as np
import pytest
import torch

import sweep.sem.drivers
from sweep.propagator import BoundarySaving, Ckpt, EagerOptions, Full
from sweep.sem import (AcousticPotentialSEM2D, AcousticSEM3D, ElasticSEM2DDeformed,
                       ElasticVSSEM2DDeformed, PropSEM)
from sweep.sem import boundary_saving
from sweep.sem.prop_c import sem_c_available

C_REFUSAL = r"PropSEM impl='c' gives first derivatives only.*use_compile=False"
BS_REFUSAL = r"memory=BoundarySaving\(\) gives first derivatives only.*use_compile=False"
COMPILE_REFUSAL = r"impl='eager' with torch\.compile gives first derivatives only.*use_compile=False"
CKPT_REFUSAL = r"memory=Ckpt\(\) gives first derivatives only.*use_compile=False"
NT, DT, F0, DH = 120, 1e-3, 10.0, 10.0
NT_EAGER, F0_EAGER = 80, 20.0           # the CPU runs: shorter, at a higher frequency
VALUES = {"vp": 2400.0, "vs": 1300.0, "rho": 2000.0}

needs_c = pytest.mark.skipif(not (torch.cuda.is_available() and sem_c_available()),
                             reason="needs CUDA + compiled sweep._C SEM binding")


def _driver_functions():
    """Every autograd Function the CUDA drivers define."""
    found = []
    for info in pkgutil.iter_modules(sweep.sem.drivers.__path__):
        mod = importlib.import_module(f"sweep.sem.drivers.{info.name}")
        found += [cls for _, cls in inspect.getmembers(mod, inspect.isclass)
                  if issubclass(cls, torch.autograd.Function) and cls.__module__ == mod.__name__]
    return found


def test_every_driver_backward_refuses_create_graph():
    """Grad mode is on inside a backward only under create_graph=True; each driver's
    backward refuses then, before it reads its saved state."""
    fns = _driver_functions()
    assert fns
    for fn in fns:
        params = list(inspect.signature(fn.backward).parameters.values())[1:]
        grads = [torch.zeros(1)] * max(len(params), 1)
        with torch.enable_grad(), pytest.raises(RuntimeError, match=C_REFUSAL):
            fn.backward(None, *grads)


def _ricker(device, dtype, nt=NT, f0=F0):
    t = np.arange(nt) * DT - 1.2 / f0
    a = (np.pi * f0 * t) ** 2
    return torch.tensor((1 - 2 * a) * np.exp(-a), dtype=dtype, device=device)


def _acquisition(shape, nshots):
    nx = shape[-1]
    if len(shape) == 2:
        src = np.array([[nx // 2 + 6 * (k - nshots // 2), 4] for k in range(nshots)])
        rec = np.array([[[x, 3] for x in range(4, nx - 4, 4)]] * nshots)
    else:
        src = np.array([[nx // 2, shape[1] // 2, 4]])
        rec = np.array([[[x, shape[1] // 2, 3] for x in range(4, nx - 4, 4)]])
    return src, rec


def _loss(p, wav, src, rec, models):
    # with a regulariser on the tape the gradient comes back WITH a graph, so
    # nothing but the refusal stops a wrong second derivative
    d = p(wav, src, rec, models=models)
    return d.square().sum() + 1e-6 * sum(m.square().sum() for m in models)


# id: (equation, shape, abcn, memory, nshots) -- the driver each one reaches
C_CASES = {
    "acoustic2d_cpml_tape": (AcousticPotentialSEM2D, (41, 61), 12, Full(), 1),
    "acoustic2d_cpml_ring": (AcousticPotentialSEM2D, (41, 61), 12, BoundarySaving(), 1),
    "acoustic2d_cpml_batch": (AcousticPotentialSEM2D, (41, 61), 12, Full(), 3),
    "acoustic2d_bare": (AcousticPotentialSEM2D, (41, 61), 0, Full(), 1),
    "elastic2d_cpml": (ElasticSEM2DDeformed, (41, 61), 12, Full(), 1),
    "vs2d_cpml": (ElasticVSSEM2DDeformed, (41, 61), 12, Full(), 1),
    "acoustic3d_strip": (AcousticSEM3D, (13, 17, 21), 8, Full(), 1),
}


@needs_c
@pytest.mark.parametrize("case", list(C_CASES))
def test_impl_c_refuses_create_graph(case):
    equation, shape, abcn, memory, nshots = C_CASES[case]
    p = PropSEM(equation, shape=shape, dh=DH, dt=DT, nt=NT, n_order=4,
                free_surface=False, abcn=abcn, f_dominant=F0, dev="cuda",
                dtype=torch.float32, impl="c", memory=memory)
    src, rec = _acquisition(shape, nshots)
    wav = _ricker("cuda", torch.float32)
    models = [torch.full(shape, VALUES[n], device="cuda").requires_grad_(True)
              for n in p.model_names]
    with pytest.raises(RuntimeError, match=C_REFUSAL):
        torch.autograd.grad(_loss(p, wav, src, rec, models), models, create_graph=True)
    # and a plain gradient still runs
    grads = torch.autograd.grad(_loss(p, wav, src, rec, models), models)
    assert all(torch.isfinite(g).all() for g in grads)
    assert grads[0].abs().max() > 0


def _eager_prop(memory, options=EagerOptions(use_compile=False)):
    return PropSEM(AcousticPotentialSEM2D, shape=(21, 33), dh=DH, dt=DT, nt=NT_EAGER,
                   n_order=4, free_surface=False, abcn=8, f_dominant=F0_EAGER, dev="cpu",
                   dtype=torch.float64, impl="eager", memory=memory, eager_options=options)


@pytest.mark.parametrize("nshots", [1, 2], ids=["single", "batched"])
def test_eager_boundary_saving_refuses_create_graph(nshots):
    p = _eager_prop(BoundarySaving())
    src, rec = _acquisition((21, 33), nshots)
    wav = _ricker("cpu", torch.float64, NT_EAGER, F0_EAGER)
    vp = torch.full((21, 33), 2400.0, dtype=torch.float64).requires_grad_(True)
    with pytest.raises(RuntimeError, match=BS_REFUSAL):
        torch.autograd.grad(_loss(p, wav, src, rec, [vp]), vp, create_graph=True)
    # the wavelet alone (a source inversion) is refused too
    w = wav.clone().requires_grad_(True)
    with pytest.raises(RuntimeError, match=BS_REFUSAL):
        torch.autograd.grad(p(w, src, rec, models=[vp.detach()]).square().sum(), w,
                            create_graph=True)


@pytest.mark.parametrize("nshots", [1, 2], ids=["single", "batched"])
def test_eager_boundary_saving_first_derivative_unchanged(nshots, monkeypatch):
    """The guard is an identity on the first-order backward: the same bits as
    without it, for the model and the wavelet."""
    src, rec = _acquisition((21, 33), nshots)
    vp = torch.full((21, 33), 2400.0, dtype=torch.float64)
    vp[10:] = 2700.0
    out = []
    for guarded in (True, False):
        if not guarded:
            monkeypatch.setattr(boundary_saving, "_guard_create_graph", list)
        v = vp.clone().requires_grad_(True)
        w = _ricker("cpu", torch.float64, NT_EAGER, F0_EAGER).requires_grad_(True)
        out.append(torch.autograd.grad(_loss(_eager_prop(BoundarySaving()), w, src, rec, [v]),
                                       (v, w)))
    for a, b in zip(*out):
        assert a.abs().max() > 0 and torch.equal(a, b)


# 'aot_eager' goes through the same AOTAutograd as the default Inductor, without
# generating code: what is refused is AOTAutograd's backward
AOT = EagerOptions(compile_backend="aot_eager")


@pytest.mark.parametrize("nshots", [1, 2], ids=["single", "batched"])
def test_compiled_eager_refuses_create_graph(nshots):
    """The compiled step's backward has no double backward. The first backward used to
    run and the second to fail in torch's words ("does not currently support double
    backward"), which do not say that use_compile=False is twice-differentiable; the
    first backward now refuses, saying so."""
    p = _eager_prop(Full(), AOT)
    src, rec = _acquisition((21, 33), nshots)
    wav = _ricker("cpu", torch.float64, NT_EAGER, F0_EAGER)
    vp = torch.full((21, 33), 2400.0, dtype=torch.float64).requires_grad_(True)
    with pytest.raises(RuntimeError, match=COMPILE_REFUSAL):
        torch.autograd.grad(_loss(p, wav, src, rec, [vp]), vp, create_graph=True)
    w = wav.clone().requires_grad_(True)
    with pytest.raises(RuntimeError, match=COMPILE_REFUSAL):
        torch.autograd.grad(p(w, src, rec, models=[vp.detach()]).square().sum(), w,
                            create_graph=True)


def test_compiled_eager_first_derivative_unchanged(monkeypatch):
    """The compile guard is an identity on the first-order backward."""
    src, rec = _acquisition((21, 33), 1)
    vp = torch.full((21, 33), 2400.0, dtype=torch.float64)
    vp[10:] = 2700.0
    out = []
    for guarded in (True, False):
        if not guarded:
            monkeypatch.setattr(PropSEM, "_guard_compiled_create_graph", lambda self, t: None)
        v = vp.clone().requires_grad_(True)
        w = _ricker("cpu", torch.float64, NT_EAGER, F0_EAGER).requires_grad_(True)
        out.append(torch.autograd.grad(_loss(_eager_prop(Full(), AOT), w, src, rec, [v]),
                                       (v, w)))
    for a, b in zip(*out):
        assert a.abs().max() > 0 and torch.equal(a, b)


def test_compile_backend_eager_keeps_the_second_derivative():
    """Backend 'eager' runs the traced step without AOTAutograd: not refused, and its
    Hessian-vector product is the uncompiled one."""
    src, rec = _acquisition((21, 33), 1)
    h = torch.linspace(0.5, 1.5, 21 * 33, dtype=torch.float64).reshape(21, 33)
    out = []
    for options in (EagerOptions(use_compile=False), EagerOptions(compile_backend="eager")):
        vp = torch.full((21, 33), 2400.0, dtype=torch.float64).requires_grad_(True)
        g, = torch.autograd.grad(
            _loss(_eager_prop(Full(), options),
                  _ricker("cpu", torch.float64, NT_EAGER, F0_EAGER), src, rec, [vp]),
            vp, create_graph=True)
        out.append(torch.autograd.grad((g * h).sum(), vp)[0])
    assert out[0].abs().max() > 0 and torch.equal(*out)


def test_ckpt_refusal_names_the_uncompiled_full_tape():
    """The checkpointed rollout's refusal used to say memory=Full() alone, which with
    the default compiled step meets the refusal above."""
    p = _eager_prop(Ckpt(chunks=20))
    src, rec = _acquisition((21, 33), 1)
    vp = torch.full((21, 33), 2400.0, dtype=torch.float64).requires_grad_(True)
    with pytest.raises(RuntimeError, match=CKPT_REFUSAL):
        torch.autograd.grad(_loss(p, _ricker("cpu", torch.float64, NT_EAGER, F0_EAGER),
                                  src, rec, [vp]), vp, create_graph=True)


_EXIT_SCRIPT = """
import sys, warnings
sys.path.insert(0, {src!r})
warnings.simplefilter("ignore")
import numpy as np, torch
from sweep.propagator import BoundarySaving, Ckpt, EagerOptions, Full
from sweep.sem import AcousticPotentialSEM2D, PropSEM
kind = {kind!r}
dev = "cuda" if kind == "c" else "cpu"
plain = EagerOptions(use_compile=False)
kw = {{"c": dict(impl="c"),
      "bs": dict(impl="eager", memory=BoundarySaving(), eager_options=plain),
      "ckpt": dict(impl="eager", memory=Ckpt(chunks=20), eager_options=plain),
      "compiled": dict(impl="eager", memory=Full(),
                       eager_options=EagerOptions(compile_backend="aot_eager"))}}[kind]
p = PropSEM(AcousticPotentialSEM2D, shape=(21, 33), dh=10.0, dt=1e-3, nt=80, n_order=4,
            free_surface=False, abcn=8, f_dominant=10.0, dev=dev,
            dtype=torch.float32 if dev == "cuda" else torch.float64, **kw)
dtype = torch.float32 if dev == "cuda" else torch.float64
t = np.arange(80) * 1e-3 - 0.12
w = torch.tensor((1 - 2 * (np.pi * 10 * t) ** 2) * np.exp(-(np.pi * 10 * t) ** 2),
                 dtype=dtype, device=dev)
vp = torch.full((21, 33), 2400.0, dtype=dtype).requires_grad_(True)   # on the host
try:
    d = p(w, np.array([[16, 4]]), np.array([[[x, 3] for x in range(4, 29, 4)]]),
          models=[vp.to(dev)])
    torch.autograd.grad(d.square().sum(), vp, create_graph=True)
    print("not refused")
except RuntimeError:
    print("refused")
"""


@pytest.mark.parametrize("kind", [
    "bs", "ckpt", "compiled", pytest.param("c", marks=needs_c)])
def test_refusal_leaves_the_interpreter_exiting_normally(kind):
    """A refusal raised in a backward node with work still queued behind it made
    the interpreter abort at exit (SIGABRT) even when the script caught the
    error. One process per case: a later backward in the same process would
    clear what the first one left. The model leaf stays on the host in every case, so
    the backward ends in a CPU node."""
    src = str(pathlib.Path(sweep.__file__).resolve().parents[1])
    out = subprocess.run([sys.executable, "-c", _EXIT_SCRIPT.format(src=src, kind=kind)],
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.split() == ["refused"]
    assert "Fatal Python error" not in out.stderr
