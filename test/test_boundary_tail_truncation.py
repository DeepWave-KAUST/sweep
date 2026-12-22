"""Boundary tail truncation (BoundaryOptions.tail_steps) for steady-state /
frequency-selection objectives: only the last K steps' boundary strips are
saved and back-propagated.

Covers: bit-exact degeneration when the tail covers the whole record,
steady-state margin convergence of the truncated gradient, storage parity,
the 3-D backend, and the unsupported-combination guards. The truncated gradient
is compared with the save-all tape of impl='c' by the relative L2 error (bounds and
measured values at the ``*_TOL`` below).
"""
import numpy as np
import pytest
import torch

from sweep.equations import Acoustic, Acoustic3D, Elastic
from sweep.propagator.torch import PropTorch

if not torch.cuda.is_available():
    pytest.skip("boundary tail truncation is impl='c' CUDA only", allow_module_level=True)

DEV = torch.device("cuda:0")

# Bounds on the relative L2 error of the truncated gradient against the save-all tape.
# MARGIN_TOL: 2-D, a tail of 300 + (0, 200, 600) steps of which the misfit reads the
# last 300; TAIL3D_TOL: 3-D, a tail of 300 steps, the misfit reading the last 120.
# What they bound is the truncation's own error, bit-reproducible run to run and the
# same on an RTX 6000 Ada and an A100: 0.60, 9.5e-2 and 1.6e-4 at the margins 0, 200
# and 600 (the untruncated ring 2.1e-7), 1.9e-5 in 3-D (untruncated 1.9e-7). The
# bounds are about 3x, except at margin 0: there the truncation drops 60% of the
# gradient by design and 3x would pass a zero gradient (rel 1), so the bound sits just
# above it.
MARGIN_TOL = (0.7, 0.3, 5e-4)
TAIL3D_TOL = 6e-5


def _steady_wavelet(nt, dt, f=10.0, rise=0.3):
    t = np.arange(nt) * dt
    ramp = np.clip(t / rise, 0.0, 1.0) ** 2
    return torch.as_tensor((np.sin(2 * np.pi * f * t) * ramp).astype(np.float32),
                           device=DEV)[None]


def _grad_2d(tail, nt=1200, n_probe=300, storage="gpu", bs=True):
    """The gradient with boundary saving (truncated to the last ``tail`` steps when
    given), or with the save-all tape (``bs=False``)."""
    torch.manual_seed(0)
    cfg = {"enabled": True, "storage": storage} if bs else {"enabled": False}
    if tail:
        cfg["tail_steps"] = tail
    shape, abcn, dt = (140, 160), 20, 1e-3
    eq = Acoustic(spatial_order=4, device=DEV, backend="torch")
    p = PropTorch(eq, backend="torch", impl="c", shape=shape, dev=DEV, dh=10.0,
                  dt=dt, nt=nt, abcn=abcn, boundary_saving_config=cfg,
                  use_ckpt=False)
    z = torch.linspace(0, 1, shape[0], device=DEV)
    vp = (1800 + 600 * z)[:, None].expand(shape).contiguous()
    vp[40:70, 50:90] += 180.0
    vp = vp.clone().requires_grad_(True)
    src = np.array([[[45, 80]]], dtype=np.int64)
    # (x, z): a column at x = 22 down to the model's last rows (z = 0..139)
    rec = np.array([[[22, z] for z in range(4, 140, 6)]], dtype=np.int64)
    syn = p(_steady_wavelet(nt, dt), src, rec, models=[vp])
    g = torch.Generator(device="cpu").manual_seed(7)
    w = torch.rand(syn.shape[-2], generator=g).to(DEV)[None, None, :, None]
    (syn[:, -n_probe:] * syn[:, -n_probe:] * w).sum().backward()
    return vp.grad.detach().clone()


def _rel(a, b):
    """Relative L2 error of ``a`` against the reference ``b``, in float64."""
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm())


def test_tail_covering_full_record_is_bitwise():
    g_full = _grad_2d(None)
    g_ge = _grad_2d(1200 + 7)     # tail >= nt must degenerate exactly
    assert torch.equal(g_full, g_ge)


def test_steady_state_margin_convergence():
    g_full = _grad_2d(None, bs=False)
    rs = [_rel(_grad_2d(300 + m), g_full) for m in (0, 200, 600)]
    # truncation discards only the adjoint x ring-up-transient correlation;
    # with a growing drain margin the gradient converges to the full one
    for r, tol in zip(rs, MARGIN_TOL):
        assert r <= tol, f"margins 0/200/600: rel {rs}"
    assert rs == sorted(rs, reverse=True), f"not converging: rel {rs}"


def test_storage_parity_gpu_cpu():
    g_gpu = _grad_2d(500, storage="gpu")
    g_cpu = _grad_2d(500, storage="cpu")
    assert torch.equal(g_gpu, g_cpu)


def _grad_3d(tail, bs=True):
    """As ``_grad_2d``, on a 3-D grid of 400 steps, the misfit reading the last 120."""
    torch.manual_seed(0)
    cfg = {"enabled": True, "storage": "gpu"} if bs else {"enabled": False}
    if tail:
        cfg["tail_steps"] = tail
    nt, dt, shape, abcn = 400, 1e-3, (56, 48, 56), 12
    eq = Acoustic3D(spatial_order=4, device=DEV, backend="torch")
    p = PropTorch(eq, backend="torch", impl="c", shape=shape, dev=DEV,
                  dh=10.0, dt=dt, nt=nt, abcn=abcn,
                  boundary_saving_config=cfg, use_ckpt=False)
    z = torch.linspace(0, 1, shape[0], device=DEV)
    vp = (1800 + 600 * z)[:, None, None].expand(shape).contiguous()
    vp = vp.clone().requires_grad_(True)
    src = np.array([[[24, 24, 28]]], dtype=np.int64)
    rec = np.array([[[14, 24, x] for x in range(6, 50, 4)]], dtype=np.int64)
    syn = p(_steady_wavelet(nt, dt, rise=0.15), src, rec, models=[vp])
    (syn[:, -120:] ** 2).sum().backward()
    return vp.grad.detach().clone()


def test_3d_tail_and_margin():
    g_bs = _grad_3d(None)
    assert torch.equal(g_bs, _grad_3d(400 + 9))
    r = _rel(_grad_3d(120 + 180), _grad_3d(None, bs=False))
    assert r <= TAIL3D_TOL, f"3-D tail of 300 vs full tape rel {r:.2e}"


def test_guards():
    def mk(eq_cls, **kw):
        eq = eq_cls(spatial_order=4, device=DEV, backend="torch")
        return PropTorch(eq, backend="torch", impl="c", shape=(140, 160),
                         dev=DEV, dh=10.0, dt=1e-3, nt=200, abcn=20, **kw)

    def run(p, elastic=False):
        vp = torch.full((140, 160), 2000.0, device=DEV).requires_grad_(True)
        models = [vp]
        if elastic:
            models = [vp, (vp.detach() / 1.73).requires_grad_(True),
                      torch.full((140, 160), 1500.0, device=DEV).requires_grad_(True)]
        src = np.array([[[70, 80]]], dtype=np.int64)
        rec = np.array([[[22, 80]]], dtype=np.int64)
        syn = p(_steady_wavelet(200, 1e-3), src, rec, models=models)
        (syn * syn).sum().backward()

    cfg = {"enabled": True, "storage": "gpu", "tail_steps": 100}
    with pytest.raises(NotImplementedError):
        run(mk(Elastic, boundary_saving_config=cfg, use_ckpt=False,
               source_type=["vz"], receiver_type=["vz"]), elastic=True)
    with pytest.raises(ValueError):
        run(mk(Acoustic, boundary_saving_config={"enabled": False, "tail_steps": 100},
               use_ckpt=False))
    # bs-enabled + use_ckpt=True is now a construction-time mode conflict
    # (three-way selector); the ckpt path can never silently swallow tail_steps.
    with pytest.raises(ValueError, match="Conflicting"):
        mk(Acoustic, boundary_saving_config=cfg, use_ckpt=True)


def test_tail_support_is_declared_not_name_matched():
    """Eligibility is read off ``cuda_layout.supports_boundary_tail_steps``:
    subclasses inherit it, and a new equation opts in with one declaration
    instead of editing a class-name set inside the shared driver."""
    dev = "cpu"
    assert Acoustic(device=dev, backend="torch").cuda_layout.supports_boundary_tail_steps
    assert Acoustic3D(device=dev, backend="torch").cuda_layout.supports_boundary_tail_steps
    assert not Elastic(device=dev, backend="torch").cuda_layout.supports_boundary_tail_steps

    class MyAcoustic(Acoustic):
        pass

    assert MyAcoustic(device=dev, backend="torch").cuda_layout.supports_boundary_tail_steps
