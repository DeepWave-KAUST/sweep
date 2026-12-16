"""PropSEM impl='c' (CUDA) vs impl='eager' for the 2-D AcousticPotentialSEM2D,
mimicking notebook-17's Marmousi FWI usage: grid-index sources/receivers, a grid
vp model + gradient, CPML (abcn, added outside the model), multi-shot,
free_surface=False; and on a topography, with and without boundary saving.

impl='c' in float32 against eager in float64, by the relative L2 error of the records
and of dL/dvp (bounds and measured values at ``REC_TOL`` / ``GRAD_TOL``).
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from sweep.propagator import BoundarySaving, EagerOptions
from sweep.sem import PropSEM
from sweep.sem.equations.acoustic_potential2d import AcousticPotentialSEM2D
from sweep.sem.prop_c import sem_c_available

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and sem_c_available()),
    reason="needs CUDA + compiled sweep._C SEM binding")

NZ, NX, DH, DT, NT, FREQ, ABCN = 65, 97, 20.0, 2e-3, 400, 8.0, 10

# Bounds on the relative L2 error of impl='c' (float32) against eager float64: about 3x
# the largest of five c runs (not bit-reproducible: the assembly adds atomically) on an
# RTX 6000 Ada and an A100; eager float32 against float64 -- the float32 floor -- in
# brackets:
#
#                                  RTX 6000 Ada        A100
#   flat, records                  2.5e-6 (2.6e-6)     2.6e-6 (2.8e-6)
#   flat, gradient                 7.7e-6 (7.7e-6)     8.3e-6 (8.1e-6)
#   topography, records            1.6e-6 (1.4e-6)     1.3e-6 (1.3e-6)
#     (with boundary saving)
#   topography, gradient           7.9e-6 (6.5e-6)     7.6e-6 (6.1e-6)
#     (with boundary saving)
#
# The wavelet scaled by 2**-20 and 2**20 moves neither c nor eager float32.
REC_TOL = 8e-6
GRAD_TOL = 2.5e-5


def _vp():
    z = np.arange(NZ)[:, None]; x = np.arange(NX)[None, :]
    return (1800 + 6.0 * z + 200 * np.sin(x / 12.0)).astype(np.float32)


def _wav(dev):
    t = np.arange(NT) * DT - 0.12
    a = (np.pi * FREQ * t) ** 2
    return torch.tensor(((1 - 2 * a) * np.exp(-a)).astype(np.float32), device=dev)


def _rel(a, b):
    """Relative L2 error of ``a`` against the reference ``b``, in float64."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _eager_kw(impl):
    """The float64 reference runs eager uncompiled."""
    return {"eager_options": EagerOptions(use_compile=False)} if impl == "eager" else {}


def _run(impl, dtype=torch.float32):
    dev = "cuda"
    vp = torch.tensor(_vp(), device=dev).to(dtype).requires_grad_(True)
    prop = PropSEM(AcousticPotentialSEM2D, shape=(NZ, NX), dh=DH, dt=DT, nt=NT,
                   n_order=4, free_surface=False,
                   abcn=ABCN * 4, f_dominant=FREQ, dev=dev, impl=impl, dtype=dtype,
                   **_eager_kw(impl))
    srcs = np.array([[15, 2], [45, 2], [75, 2]], dtype=np.int64)
    rix = np.arange(4, NX - 4, 3)
    rec = np.stack([rix, np.full_like(rix, 2)], -1)[None].astype(np.int64)
    seis = prop(_wav(dev).to(dtype), srcs, rec, models=[vp])
    seis = seis / (seis.abs().max().detach() + 1e-12)
    (seis ** 2).sum().backward()
    return seis.detach().cpu().numpy(), vp.grad.detach().cpu().numpy()


def test_propsem_c_matches_eager():
    se, ge = _run("eager", torch.float64)
    sc, gc = _run("c")
    assert _rel(sc, se) <= REC_TOL, f"forward rel {_rel(sc, se):.2e}"
    assert _rel(gc, ge) <= GRAD_TOL, f"grad rel {_rel(gc, ge):.2e}"


def _topo_rows():
    """The surface row of every model column of a 120 m hill."""
    topo = lambda xx: 120.0 * torch.exp(-((xx - NX * DH / 2) / 300.0) ** 2)  # noqa: E731
    return (topo(torch.arange(NX, dtype=torch.float64) * DH) / DH).numpy()


def _run_topo(impl, mem=None, dtype=torch.float32):
    p = PropSEM(AcousticPotentialSEM2D, shape=(NZ, NX), dh=DH, dt=DT, nt=NT,
                n_order=4, free_surface=True,
                abcn=ABCN * 4, f_dominant=FREQ, dev="cuda", impl=impl, dtype=dtype,
                topography=_topo_rows(), memory=mem, **_eager_kw(impl))
    src = np.array([[32, 6]], dtype=np.int64)
    rix = np.arange(4, NX - 4, 3)
    rec = np.stack([rix, np.full_like(rix, 6)], -1)[None].astype(np.int64)
    vp = torch.tensor(_vp(), device="cuda").to(dtype).requires_grad_(True)
    s = p(_wav("cuda").to(dtype), src, rec, models=[vp])
    (s ** 2).sum().backward()
    return s.detach().cpu().numpy(), vp.grad.detach().cpu().numpy()


def test_propsem_c_topography_matches_eager():
    """PropSEM topography + impl='c' (Quad9 curved free surface), with and
    without boundary saving. The CUDA kernels are metric-general (they consume
    the deformed-mesh ixx/ixz/iex/iez), so topo needs no kernel changes."""
    se, ge = _run_topo("eager", dtype=torch.float64)
    for tag, (sc, gc) in {"c": _run_topo("c"),
                          "c+bs": _run_topo("c", BoundarySaving())}.items():
        assert _rel(sc, se) <= REC_TOL, f"{tag} fwd rel {_rel(sc, se):.2e}"
        assert _rel(gc, ge) <= GRAD_TOL, f"{tag} grad rel {_rel(gc, ge):.2e}"
