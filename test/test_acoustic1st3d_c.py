"""Acoustic1st3D on impl='c' (csrc/cuda/equations/acoustic1st3d).

The 3-D counterpart of test_acoustic1st_c.py: the compiled forward and the
vp / rho gradients against a float64 restatement of
``acoustic1st.step_cpml_3d``, with the eager propagator's padding and CPML
profiles and the stencils written out.  The eager float32 propagator is held
to the same loop, which checks the new eager step as well.

Two geometries: a source inside with receivers near the top, and a source and
receivers on the high faces (last row / column / slice), where the half-step
profiles are nonzero on the last physical cell (in_cpml, not in_pml) and the
rho gradient reads Db(p) + psi.
"""
from __future__ import annotations

import functools
import os
import warnings
from fractions import Fraction

import numpy as np
import pytest
import torch

from conftest import requires_binding
from sweep.equations import Acoustic1st3D
from sweep.propagator import BoundarySaving, Ckpt, Full
from sweep.propagator.options import EagerOptions
from sweep.propagator.torch import PropTorch
from sweep.utils.torch import EdgePadding

NZ, NY, NX, DH, DT, NT, ABCN = 18, 20, 22, 10.0, 0.001, 110, 12
REL_TOL = 2e-6     # record and per-parameter gradient rel L2 vs the float64 loop
RING_TOL = 1e-6    # max |diff| on the outermost physical shell / max |ref|

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def _models():
    z = np.linspace(0, 1, NZ, dtype=np.float32)[:, None, None] * np.ones((1, NY, NX), np.float32)
    vp, rho = 1800 + 600 * z, 1000 + 200 * z
    vp[7:12, 8:13, 9:15] += 180
    rho[7:12, 8:13, 9:15] += 60
    return vp.astype(np.float32), rho.astype(np.float32)


def _wavelet():
    t = np.arange(NT) * DT - 0.05
    a = (np.pi * 15 * t) ** 2
    return ((1 - 2 * a) * np.exp(-a)).astype(np.float32)


def _geometry(kind):
    """(x, y, z) source and receiver coordinates."""
    if kind == "interior":
        return (np.array([[NX // 2, NY // 2, NZ // 4]], np.int32),
                np.array([[[ix, iy, 2] for ix in range(0, NX, 5) for iy in range(1, NY, 6)]], np.int32))
    # the high faces: last slice in z, last column in x, last row in y
    pts = ([[ix, NY // 2, NZ - 1] for ix in range(0, NX, 5)]
           + [[NX - 1, iy, NZ // 2] for iy in range(0, NY, 5)]
           + [[NX // 3, NY - 1, iz] for iz in range(0, NZ - 1, 5)])
    return np.array([[NX - 2, NY - 2, NZ - 2]], np.int32), np.array([pts], np.int32)


def _prop(order, impl="c", memory=None, dev="cuda", **kw):
    eq = Acoustic1st3D(spatial_order=order, device=dev, backend="torch")
    return PropTorch(eq, shape=(NZ, NY, NX), dh=DH, dt=DT, nt=NT, abcn=ABCN, dev=dev,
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
    """out[i] = u[i + s] along dim (-1 = x, -2 = y, -3 = z), zero outside."""
    if s == 0:
        return u
    n = u.shape[dim]
    zshape = list(u.shape)
    zshape[dim] = abs(s)
    z = u.new_zeros(zshape)
    if s > 0:
        return torch.cat([u.narrow(dim, s, n - s), z], dim)
    return torch.cat([z, u.narrow(dim, 0, n + s)], dim)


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
    ox, oy, oz = (int(v) for v in prop._runtime_coord_offset())
    prof = [torch.as_tensor(b, device=dev).double() for b in prop.equation.b]
    az, bz, azh, bzh = (t.reshape(-1, 1, 1) for t in prof[0:4])
    ay, by, ayh, byh = (t.reshape(1, -1, 1) for t in prof[4:8])
    ax, bx, axh, bxh = (t.reshape(1, 1, -1) for t in prof[8:12])
    c = _taylor(order // 2)
    ms = [torch.tensor(m, device=dev, dtype=torch.float64, requires_grad=True) for m in _models()]
    vp, rho = (EdgePadding.apply(m, pad) for m in ms)
    p, vx, vy, vz, phix, phiy, phiz, psix, psiy, psiz = (torch.zeros_like(vp) for _ in range(10))
    D, K = DT / rho, vp ** 2 * rho * DT
    onehot = torch.zeros_like(vp)
    onehot[int(src[0, 2]) + oz, int(src[0, 1]) + oy, int(src[0, 0]) + ox] = 1.0
    rz = torch.tensor(rec[0, :, 2] + oz, device=dev)
    ry = torch.tensor(rec[0, :, 1] + oy, device=dev)
    rx = torch.tensor(rec[0, :, 0] + ox, device=dev)
    w = torch.tensor(_wavelet(), device=dev, dtype=torch.float64)
    out = []
    for it in range(NT):
        p_z = _db(p, -3, c)
        psiz = azh * psiz + bzh * p_z
        vz = vz - D * (p_z + psiz)
        p_y = _db(p, -2, c)
        psiy = ayh * psiy + byh * p_y
        vy = vy - D * (p_y + psiy)
        p_x = _db(p, -1, c)
        psix = axh * psix + bxh * p_x
        vx = vx - D * (p_x + psix)
        vz_z = _df(vz, -3, c)
        phiz = az * phiz + bz * vz_z
        vy_y = _df(vy, -2, c)
        phiy = ay * phiy + by * vy_y
        vx_x = _df(vx, -1, c)
        phix = ax * phix + bx * vx_x
        p = p - K * (((vz_z + phiz) + (vy_y + phiy)) + (vx_x + phix)) + w[it] * onehot
        out.append(p[rz, ry, rx])
    d = torch.stack(out, 0)
    d.square().sum().backward()
    return d.detach().cpu(), [m.grad.detach().cpu() for m in ms]


def _rel(a, b):
    return float((a - b).norm() / b.norm())


def _ring(diff, ref):
    ring = torch.zeros_like(diff, dtype=torch.bool)
    ring[0] = ring[-1] = ring[:, 0] = ring[:, -1] = ring[:, :, 0] = ring[:, :, -1] = True
    return float(diff[ring].abs().max() / ref.abs().max())


def _check(prop, order, geom, dev):
    d, g = _run(prop, geom, dev)
    d64, g64 = _ref64(order, geom, dev)
    assert _rel(d, d64) < REL_TOL, f"record: rel {_rel(d, d64):.2e}"
    assert float((d - d64).abs().max() / d64.abs().max()) < REL_TOL
    for name, a, b in zip(("vp", "rho"), g, g64):
        assert _rel(a, b) < REL_TOL, f"{name}: rel {_rel(a, b):.2e}"
        assert _ring(a - b, b) < RING_TOL, f"{name}: outermost shell {_ring(a - b, b):.2e}"


MODES = {"full": Full, "bs_gpu": lambda: BoundarySaving(storage="gpu"),
         "bs_cpu": lambda: BoundarySaving(storage="cpu"), "ckpt_chunk": lambda: Ckpt(mode="chunk", chunks=8)}


@needs_gpu
@requires_binding("acoustic1st3d_forward")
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


@needs_gpu
@pytest.mark.parametrize("order", [4, 8])
@pytest.mark.parametrize("geom", ["interior", "edge_hi"])
def test_eager_matches_the_float64_loop(order, geom):
    prop = _prop(order, impl="eager", eager_options=EagerOptions(use_compile=False))
    _check(prop, order, geom, "cuda")


def _host_core_at_hand():
    if os.environ.get("SWEEP_TEST_HOST_CORE", "1").lower() in ("0", "false", "no", "off"):
        return False
    from sweep.backend.c import hostcore
    return hostcore.available()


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
@requires_binding("acoustic1st3d_forward")
def test_recursive_checkpointing_is_refused():
    with pytest.raises(NotImplementedError, match="recursive"):
        _prop(4, memory=Ckpt(mode="recursive", count=2))


def test_only_cpmls():
    eq = Acoustic1st3D(device="cpu", backend="torch")
    with pytest.raises(ValueError, match="cpmls"):
        eq.setup_pml("spml")
