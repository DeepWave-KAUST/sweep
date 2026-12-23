"""High-level PropSEM(topography=...) 3-D API on a Hex27 mesh.

Acoustic (AcousticSEM3DDeformed): impl='c' matches impl='eager' on the forward
and dL/dvp, and memory=BoundarySaving() matches the save-all gradient — all
through the PropSEM curved-top-surface build path. Elastic
(ElasticSEM3DDeformed): the eager PropSEM route builds the topography mesh and
runs (impl='c' elastic stays on SEMCudaPropagator, covered by
test_sem_c_elastic3d_deformed).

impl='c' in float32 against eager in float64, by the relative L2 error of the records
and of dL/dvp (bounds and measured values at ``REC_TOL`` / ``GRAD_TOL``); the
boundary-saving gradient against the save-all one, both impl='c', cos >= 1-1e-4. With
1e-4 of a unit wavelet and ``sum(d**2)`` the C kernels flushed the gradient increments
to zero below FLT_MIN before PropSEM scaled its backward by a power of two
(``sweep.sem.backward_scale``); a unit wavelet stayed clear of the flush in this class.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from sweep.propagator import BoundarySaving, EagerOptions
from sweep.sem import PropSEM
from sweep.sem.equations.acoustic3d_deformed import AcousticSEM3DDeformed
from sweep.sem.equations.elastic3d_deformed import ElasticSEM3DDeformed
from sweep.sem.prop_c import sem_c_available

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and sem_c_available()),
    reason="needs CUDA + compiled sweep._C SEM binding")

NZ, NY, NX = 25, 21, 29
DH, DT, NT, F0, AB = 20.0, 1.5e-3, 220, 8.0, 3
SRC = np.array([[14, 10, 3]], dtype=np.int64)
_rix = np.arange(4, NX - 4, 2)
REC = np.stack([_rix, np.full_like(_rix, 10), np.full_like(_rix, 4)], -1)[None]

# Bounds on the relative L2 error of impl='c' (float32) against eager float64, about 3x
# the largest of 25 c runs (they are not bit-reproducible: the assembly adds atomically),
# measured on an A100 80GB PCIe; eager float32 against float64 -- the float32 floor -- in
# brackets:
#
#   records                               1.1e-6 (1.1e-6)
#   gradient in vp, both memories         2.6e-5 (1.7e-5)
#   1e-4 of a unit wavelet: records       1.7e-6 (1.4e-6)
#     gradient in vp                      2.6e-6 (1.9e-6)
#
# With the weighted misfit the gradient's error scatters from run to run, for c from
# 3.7e-6 to 2.6e-5 over 25 runs (as much before the backward scaling), for eager float32
# from 5.2e-6 to 1.7e-5 over four: both add atomically on the GPU.
#
# Before PropSEM scaled its backward by a power of two, on a core that flushed float32
# subnormals to zero, the gradient with 1e-4 of a unit wavelet was off by 1.8e-2 (eager
# float32 1.7e-6); the other cases were not affected.
REC_TOL = 6e-6
GRAD_TOL, GRAD_TOL_SMALL = 8e-5, 8e-6


def _ztop(x, y):
    return 60.0 * torch.exp(-(((x - NX * DH * 0.5) / 160.0) ** 2
                              + ((y - NY * DH * 0.5) / 140.0) ** 2))


def _ztop_rows():
    """``_ztop`` on the model columns: the surface row of each, (NY, NX)."""
    Y, X = torch.meshgrid(torch.arange(NY, dtype=torch.float64) * DH,
                          torch.arange(NX, dtype=torch.float64) * DH,
                          indexing="ij")
    return (_ztop(X, Y) / DH).numpy()


def _wav(scale=1.0e6, dtype=torch.float32):
    t = np.arange(NT) * DT
    a = (np.pi * F0 * (t - 0.15)) ** 2
    return torch.tensor(scale * (1 - 2 * a) * np.exp(-a), dtype=torch.float32).to(
        device="cuda", dtype=dtype)


def _vp():
    z = torch.arange(NZ)[:, None, None]
    x = torch.arange(NX)[None, None, :]
    return (1800 + 8.0 * z + 150 * torch.sin(x / 9.0)
            + 0 * torch.arange(NY)[None, :, None]).float().cuda()


def _cos(a, b):
    a = np.asarray(a, np.float64).reshape(-1)
    b = np.asarray(b, np.float64).reshape(-1)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def _rel(a, b):
    """Relative L2 error of ``a`` against the reference ``b``, in float64."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _run_ac(impl, mem, dtype=torch.float32, amp=1.0e6, rec=REC, misfit="weighted"):
    p = PropSEM(AcousticSEM3DDeformed, shape=(NZ, NY, NX), dh=DH, dt=DT, nt=NT,
                n_order=4, free_surface=True,
                abcn=AB * 4, f_dominant=F0, topography=_ztop_rows(), dev="cuda",
                dtype=dtype, impl=impl, memory=mem,
                **({"eager_options": EagerOptions(use_compile=False)} if impl == "eager" else {}))
    vp = _vp().to(dtype).clone().requires_grad_(True)
    s = p(_wav(amp, dtype), SRC, rec, models=[vp])
    if misfit == "l2":
        s.square().sum().backward()
    else:
        W = torch.linspace(0.4, 1.6, s.numel(), device=s.device).reshape(s.shape)
        (W * s).sum().backward()
    return s.detach().cpu().numpy(), vp.grad.detach().cpu().numpy()


def test_propsem_topo3d_acoustic_c_matches_eager():
    se, ge = _run_ac("eager", None, torch.float64)
    sc, gc = _run_ac("c", None)
    assert _rel(sc, se) <= REC_TOL, f"fwd rel {_rel(sc, se):.2e}"
    assert _rel(gc, ge) <= GRAD_TOL, f"grad rel {_rel(gc, ge):.2e}"


def test_propsem_topo3d_acoustic_boundary_saving():
    _, ge = _run_ac("eager", None, torch.float64)
    _, gc = _run_ac("c", None)
    _, gcb = _run_ac("c", BoundarySaving())
    assert _cos(gcb, gc) >= 1 - 1e-4, f"c-BS vs c-full cos={_cos(gcb, gc):.6f}"
    assert _rel(gcb, ge) <= GRAD_TOL, f"c-BS vs eager rel {_rel(gcb, ge):.2e}"


# (x, y, z) grid indices, every receiver inside an element (elements are 4 cells, the
# pads whole elements)
_six = np.arange(3, NX - 3, 4)
SREC = np.stack([_six, np.full_like(_six, 10), np.full_like(_six, 5)], -1)[None]


def test_small_wavelet_matches_float64():
    """1e-4 of a unit wavelet with ``sum(d**2)``: from about there down the C kernels
    flushed the gradient increments to zero before PropSEM scaled its backward by a power
    of two; the comment at the bounds gives the errors without it."""
    kw = dict(amp=1e-4, rec=SREC, misfit="l2")
    se, ge = _run_ac("eager", None, torch.float64, **kw)
    sc, gc = _run_ac("c", None, **kw)
    assert _rel(sc, se) <= REC_TOL, f"fwd rel {_rel(sc, se):.2e}"
    assert _rel(gc, ge) <= GRAD_TOL_SMALL, f"grad rel {_rel(gc, ge):.2e}"


def test_propsem_topo3d_elastic_eager_builds_and_runs():
    # abcn=0: ElasticSEM3DDeformed models no C-PML at all -- its own module
    # docstring says so, its build() takes no `cpml`, and there is no 3-D
    # displacement-elastic builder in sweep.sem.cpml. Passing AB here used to
    # pad the mesh for an absorbing layer and then build none, so this ran in
    # a reflecting box while appearing to ask for absorption (PropSEM now
    # refuses a non-zero abcn for it).
    p = PropSEM(ElasticSEM3DDeformed, shape=(NZ, NY, NX), dh=DH, dt=DT, nt=NT,
                n_order=4, free_surface=True,
                abcn=0, f_dominant=F0, topography=_ztop_rows(), dev="cuda",
                dtype=torch.float32, impl="eager")
    vp = _vp()
    vs = (1000 + 4.0 * torch.arange(NZ)[:, None, None]).float().cuda().expand(
        NZ, NY, NX).contiguous()
    rho = (2000 + 3.0 * torch.arange(NZ)[:, None, None]).float().cuda().expand(
        NZ, NY, NX).contiguous()
    o = p(_wav(), SRC, REC, models=[vp, vs, rho],
          source_vector=(1e6, 0.7e6, 0.5e6))
    assert o.shape == (1, NT, REC.shape[1], 3)
    assert torch.isfinite(o).all()
