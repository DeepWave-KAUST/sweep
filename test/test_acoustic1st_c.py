"""Acoustic1st on impl='c' (csrc/cuda/equations/acoustic1st2d).

The compiled forward and the vp / rho gradients are checked against a float64
restatement of ``acoustic1st.step_cpml`` (the eager PropTorch casts every
input to float32, so its "float64" run is the float32 one).  The loop below
takes from sweep only the padding (EdgePadding, which crops the gradient) and
the CPML profiles the propagator built; the stencils are written out.

Measured on an A100 (2026-12-16), canonical 48 x 56 model, nt 120, orders 4
and 8, every memory mode: record and per-parameter gradient rel L2 against the
float64 loop <= 4.8e-7 (eager float32: <= 4.2e-7); the outermost physical ring
of the gradient <= 2e-8 of its maximum.  The thresholds are 2e-6 and 1e-6.
The host core (impl='c' on a CPU device, order 4) is held to the same loop;
those six cases are the ones a CPU-only CI job runs (~1.5 s on 4 cores).

Two defects the edge_hi geometry was added for (both invisible to a source in
the middle and to gradients compared as a whole):

* the half-step profiles axh / azh are nonzero on the last physical column /
  row, so the velocity update must run its CPML branch there (in_cpml, not
  in_pml): the last trace of the interior shot was off by 6e-5;
* the rho term there reads Db(p) + psi: without it the rho gradient on that
  ring was off by 8e-6 of its maximum (rel L2 1.4e-5).
"""
from __future__ import annotations

import functools
import os
import warnings
from fractions import Fraction

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from conftest import requires_binding
from sweep.equations import Acoustic1st
from sweep.propagator import BoundarySaving, Ckpt, Full
from sweep.propagator import torch as ptorch
from sweep.propagator.options import EagerOptions
from sweep.propagator.torch import PropTorch
from sweep.utils.torch import EdgePadding

NZ, NX, DH, DT, NT, ABCN = 48, 56, 10.0, 0.0015, 120, 30
REL_TOL = 2e-6     # record and per-parameter gradient rel L2 vs the float64 loop
RING_TOL = 1e-6    # max |diff| on the outermost physical ring / max |ref|

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def _models():
    z = np.linspace(0, 1, NZ, dtype=np.float32)[:, None] * np.ones((1, NX), np.float32)
    vp, rho = 1800 + 600 * z, 1000 + 200 * z
    vp[20:30, 22:34] += 180
    rho[20:30, 22:34] += 60
    return vp.astype(np.float32), rho.astype(np.float32)


def _wavelet():
    t = np.arange(NT) * DT - 0.06
    a = (np.pi * 10 * t) ** 2
    return ((1 - 2 * a) * np.exp(-a)).astype(np.float32)


def _geometry(kind):
    if kind == "interior":
        return (np.array([[NX // 2, NZ // 4]], np.int32),
                np.array([[[ix, 2] for ix in range(0, NX, 6)]], np.int32))
    # the high faces: last row and last column
    pts = [[ix, NZ - 1] for ix in range(0, NX, 5)] + [[NX - 1, iz] for iz in range(0, NZ - 1, 5)]
    return np.array([[NX - 2, NZ - 2]], np.int32), np.array([pts], np.int32)


def _prop(order, impl="c", memory=None, dev="cuda", **kw):
    eq = Acoustic1st(spatial_order=order, device=dev, backend="torch")
    return PropTorch(eq, shape=(NZ, NX), dh=DH, dt=DT, nt=NT, abcn=ABCN, dev=dev,
                     impl=impl, memory=memory or Full(), **kw)


def _run(prop, geom, dev="cuda"):
    src, rec = _geometry(geom)
    ms = [torch.tensor(m, device=dev, requires_grad=True) for m in _models()]
    d = prop(torch.tensor(_wavelet(), device=dev), src, rec, models=ms)
    d.double().square().sum().backward()
    return d.detach().double().squeeze().cpu(), [m.grad.double().cpu() for m in ms]


def _taylor(M):
    out = []
    for m in range(1, M + 1):
        a = Fraction((-1) ** (m + 1), 2 * m - 1)
        for n in range(1, M + 1):
            if n != m:
                num = (2 * n - 1) ** 2
                a *= Fraction(num, abs(num - (2 * m - 1) ** 2))
        out.append(float(a))
    return out


def _shift(u, dim, s):
    """out[i] = u[i + s] along dim (-1 = x, -2 = z), zero outside."""
    if s == 0:
        return u
    n, k = u.shape[dim], (0 if dim == -1 else 2)
    pad = [0, 0, 0, 0]
    pad[k + (1 if s > 0 else 0)] = abs(s)
    return F.pad(u, pad).narrow(dim, s if s > 0 else 0, n)


def _df(u, dim, c):   # at i + 1/2
    return sum(cm * (_shift(u, dim, m) - _shift(u, dim, 1 - m)) for m, cm in enumerate(c, 1)) / DH


def _db(u, dim, c):   # at i - 1/2
    return sum(cm * (_shift(u, dim, m - 1) - _shift(u, dim, -m)) for m, cm in enumerate(c, 1)) / DH


@functools.lru_cache(maxsize=None)
def _ref64(order, geom, dev="cuda"):
    """Float64 record and (vp, rho) gradients on the eager propagator's grid."""
    prop = _prop(order, impl="eager", dev=dev, eager_options=EagerOptions(use_compile=False))
    prop = getattr(prop, "_backend_impl", prop)
    src, rec = _geometry(geom)
    with torch.no_grad():                   # builds the profiles on prop.equation.b
        prop(torch.tensor(_wavelet(), device=dev), src, rec,
             models=[torch.tensor(m, device=dev) for m in _models()])
    pad = prop._runtime_padding()
    ox, oz = (int(v) for v in prop._runtime_coord_offset())
    prof = [torch.as_tensor(b, device=dev).double() for b in prop.equation.b]
    az, bz, azh, bzh = (t.reshape(-1, 1) for t in prof[:4])
    ax, bx, axh, bxh = (t.reshape(1, -1) for t in prof[4:])
    c = _taylor(order // 2)
    ms = [torch.tensor(m, device=dev, dtype=torch.float64, requires_grad=True) for m in _models()]
    vp, rho = (EdgePadding.apply(m, pad) for m in ms)
    p, vx, vz, phix, phiz, psix, psiz = (torch.zeros_like(vp) for _ in range(7))
    D, K = DT / rho, vp ** 2 * rho * DT
    onehot = torch.zeros_like(vp)
    onehot[int(src[0, 1]) + oz, int(src[0, 0]) + ox] = 1.0
    rz = torch.tensor(rec[0, :, 1] + oz, device=dev)
    rx = torch.tensor(rec[0, :, 0] + ox, device=dev)
    w = torch.tensor(_wavelet(), device=dev, dtype=torch.float64)
    out = []
    for it in range(NT):
        p_z = _db(p, -2, c)
        psiz = azh * psiz + bzh * p_z
        vz = vz - D * (p_z + psiz)
        p_x = _db(p, -1, c)
        psix = axh * psix + bxh * p_x
        vx = vx - D * (p_x + psix)
        vz_z = _df(vz, -2, c)
        phiz = az * phiz + bz * vz_z
        vx_x = _df(vx, -1, c)
        phix = ax * phix + bx * vx_x
        p = p - K * ((vz_z + phiz) + (vx_x + phix)) + w[it] * onehot
        out.append(p[rz, rx])
    d = torch.stack(out, 0)
    d.square().sum().backward()
    return d.detach().cpu(), [m.grad.detach().cpu() for m in ms]


def _rel(a, b):
    return float((a - b).norm() / b.norm())


def _ring(diff, ref):
    ring = torch.zeros_like(diff, dtype=torch.bool)
    ring[0, :] = ring[-1, :] = ring[:, 0] = ring[:, -1] = True
    return float(diff[ring].abs().max() / ref.abs().max())


MODES = {"full": Full, "bs_gpu": lambda: BoundarySaving(storage="gpu"),
         "bs_cpu": lambda: BoundarySaving(storage="cpu"), "ckpt_chunk": lambda: Ckpt(mode="chunk", chunks=8)}


@needs_gpu
@requires_binding("acoustic1st2d_forward")
@pytest.mark.parametrize("order", [4, 8])
@pytest.mark.parametrize("geom", ["interior", "edge_hi"])
@pytest.mark.parametrize("mode", list(MODES))
def test_matches_the_float64_loop(order, geom, mode):
    with warnings.catch_warnings(record=True) as caught:   # a silent fallback to eager fails
        warnings.simplefilter("always")
        prop = _prop(order, memory=MODES[mode]())
    assert not [w for w in caught if "falling back" in str(w.message)]
    assert prop.impl == "c"
    _check(prop, order, geom, "cuda")


def _check(prop, order, geom, dev):
    d, g = _run(prop, geom, dev)
    d64, g64 = _ref64(order, geom, dev)
    assert _rel(d, d64) < REL_TOL
    assert float((d - d64).abs().max() / d64.abs().max()) < REL_TOL
    for name, a, b in zip(("vp", "rho"), g, g64):
        assert _rel(a, b) < REL_TOL, f"{name}: rel {_rel(a, b):.2e}"
        assert _ring(a - b, b) < RING_TOL, f"{name}: outermost ring {_ring(a - b, b):.2e}"


def _host_core_at_hand():
    if os.environ.get("SWEEP_TEST_HOST_CORE", "1").lower() in ("0", "false", "no", "off"):
        return False
    from sweep.backend.c import hostcore
    return hostcore.available()


# On a CPU device the boundary ring lives on the compute device ('gpu').
HOST_MODES = {"full": Full, "bs": lambda: BoundarySaving(storage="gpu"),
              "ckpt_chunk": lambda: Ckpt(mode="chunk", chunks=8)}


@pytest.mark.skipif(not _host_core_at_hand(),
                    reason="no host (CPU) core at hand and none buildable (SWEEP_TEST_HOST_CORE=0, or no g++)")
@pytest.mark.parametrize("geom", ["interior", "edge_hi"])
@pytest.mark.parametrize("mode", list(HOST_MODES))
def test_the_host_core_matches_the_float64_loop(geom, mode):
    prop = _prop(4, memory=HOST_MODES[mode](), dev="cpu")
    assert prop.impl == "c"
    _check(prop, 4, geom, "cpu")


@needs_gpu
@requires_binding("acoustic1st2d_forward")
def test_the_wavelet_gradient_is_refused():
    prop = _prop(4)
    src, rec = _geometry("interior")
    w = torch.tensor(_wavelet(), device="cuda", requires_grad=True)
    ms = [torch.tensor(m, device="cuda") for m in _models()]
    with pytest.raises(NotImplementedError, match="wavelet gradient"):
        prop(w, src, rec, models=ms)


@needs_gpu
@requires_binding("acoustic1st2d_forward")
def test_recursive_checkpointing_is_refused():
    with pytest.raises(NotImplementedError, match="recursive"):
        _prop(4, memory=Ckpt(mode="recursive", count=2))


def test_spml_resolves_to_eager(monkeypatch):
    """The compiled kernels are CPML only: 'auto' takes eager for 'spml', and an
    explicit 'c' falls back with a warning that names the pml_type."""
    monkeypatch.setattr(ptorch, "_compiled_binding_available", lambda: True)
    eq = Acoustic1st(device="cpu", backend="torch")
    resolve = functools.partial(ptorch._resolve_impl_with_fallback, equation=eq, device="cuda")
    assert resolve("auto", explicit=False) == "c"
    assert resolve("auto", explicit=False, pml_type="cpmls") == "c"
    assert resolve("auto", explicit=False, pml_type="spml") == "eager"
    with pytest.warns(UserWarning, match="pml_type in \\['cpmls'\\] only"):
        assert resolve("c", explicit=True, pml_type="spml") == "eager"
