"""3-D acoustic on a DEFORMED Hex27 mesh with TOPOGRAPHY, impl='c' vs eager.

AcousticSEM3DDeformed (full per-node 3x3 inv_J chain rule) on a curved-top
mesh: the CUDA deformed-metric kernels must match the eager equation on both
the forward gathers and dL/dvp, bare (reflecting box) AND with 3-direction
C-PML, and the CUDA boundary-saving path must equal the CUDA save-all path.

impl='c' in float32 against eager in float64, by the relative L2 error (bounds and
measured values at ``REC_TOL`` / ``GRAD_TOL``); the boundary-saving path against the
save-all one, both impl='c', cos >= 1-1e-4. test_propsem_c_3d_topography.py runs the
class through PropSEM with 1e-4 of a unit wavelet and ``sum(d**2)``, whose gradient
increments a core that flushed float32 subnormals to zero lost before PropSEM scaled its
backward by a power of two (``sweep.sem.backward_scale``).
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from sweep.sem import SEMPropagator
from sweep.sem.mesh.hex27 import build_topography_hex27
from sweep.sem.equations.acoustic3d_deformed import AcousticSEM3DDeformed
from sweep.sem.cpml.acoustic3d import build_cpml3d
from sweep.sem.prop_c import SEMCudaPropagator, sem_c_available

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and sem_c_available()),
    reason="needs CUDA + compiled sweep._C SEM binding")

NEX, NEY, NEZ = 8, 6, 7
XMAX, YMAX, ZMAX = 800.0, 600.0, 700.0
DT, NT, F0, TSH = 5e-4, 200, 14.0, 0.08
SRC = (XMAX * 0.5, YMAX * 0.45, 300.0)
REC = [(float(x), YMAX * 0.55, 220.0)
       for x in np.linspace(230.0, XMAX - 230.0, 12)]

# Bounds on the relative L2 error of impl='c' (float32) against eager float64, about 3x
# the largest of five c runs (they are not bit-reproducible: the assembly adds
# atomically), measured on an A100 80GB PCIe; eager float32 against float64 -- the
# float32 floor -- in brackets:
#
#   records, forward alone            1.6e-6 (1.3e-6)
#   records, with the gradient        1.5e-6 (1.3e-6)
#   gradient in vp                    1.4e-6 (7.6e-7)
#   gradient in vp, boundary saving   4.0e-6 (3.5e-6)
REC_TOL = 5e-6
GRAD_TOL = 5e-6
GRAD_TOL_BS = 1.2e-5


def _z_top(x, y):
    # a smooth hill: up to ~70 m of relief on the top face (SEM down-positive)
    return 70.0 * torch.exp(-(((x - XMAX * 0.5) / 180.0) ** 2
                              + ((y - YMAX * 0.5) / 150.0) ** 2))


def _mesh(dtype=torch.float32):
    return build_topography_hex27(NEX, NEY, NEZ, XMAX, YMAX, ZMAX, _z_top,
                                  n_order=4, dtype=dtype)


def _eq(dirichlet, dtype=torch.float32, grad=False, cpml=False):
    """The equation on a mesh in ``dtype``, with the vp of the float32 mesh (cast), so
    that a float64 reference runs the same model."""
    m32 = _mesh()
    vp = (2000.0 + 500.0 * (m32.z_e / ZMAX) + 120.0 * torch.sin(m32.x_e / 90.0)
          ).to(torch.float32).to(dtype).contiguous()
    m = m32 if dtype == torch.float32 else _mesh(dtype)
    if grad:
        vp = vp.requires_grad_(True)
    kw = {}
    if cpml:
        kw["cpml"] = build_cpml3d(m, dt=DT, sides=("left", "right", "front",
                                                   "back", "bottom"),
                                  pml_thickness_elements=2, c_max=2700.0,
                                  f_dominant=F0)
    eq = AcousticSEM3DDeformed.build(m, vp, dirichlet=dirichlet, **kw)
    return eq, vp


def _wav():
    t = np.arange(NT) * DT
    a = (np.pi * F0 * (t - TSH)) ** 2
    return torch.tensor((1 - 2 * a) * np.exp(-a), dtype=torch.float32)


def _cos(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def _rel(a, b):
    """Relative L2 error of ``a`` against the reference ``b``, in float64."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _prop(eq, use_cuda):
    return (SEMCudaPropagator if use_cuda else SEMPropagator).build(
        eq, dt=DT, nt=NT, source_xz=[SRC], receiver_xz=REC)


def _grad(eq, vp, use_cuda, mem=None):
    """The records and dL/dvp; the wavelet in the equation's dtype."""
    o = _prop(eq, use_cuda).forward(_wav().to(vp.dtype), memory=mem)
    s = o[..., 0].T
    W = torch.linspace(0.4, 1.6, s.numel(), device=s.device).reshape(s.shape)
    (W * s).sum().backward()
    return o.detach().cpu(), vp.grad.cpu()


@pytest.mark.parametrize("dirichlet", [(), ("top",)], ids=["neumann", "fs"])
@pytest.mark.parametrize("cpml", [False, True], ids=["bare", "cpml"])
def test_deformed3d_forward_matches_eager(dirichlet, cpml):
    eq64, _ = _eq(dirichlet, torch.float64, cpml=cpml)
    eq, _ = _eq(dirichlet, cpml=cpml)
    oe = _prop(eq64, False).forward(_wav().double()).cpu()
    oc = _prop(eq, True).forward(_wav()).cpu()
    assert _rel(oc, oe) <= REC_TOL, f"forward rel {_rel(oc, oe):.2e}"


@pytest.mark.parametrize("dirichlet", [(), ("top",)], ids=["neumann", "fs"])
@pytest.mark.parametrize("cpml", [False, True], ids=["bare", "cpml"])
def test_deformed3d_grads_match_eager(dirichlet, cpml):
    oe, ge = _grad(*_eq(dirichlet, torch.float64, grad=True, cpml=cpml), False)
    oc, gc = _grad(*_eq(dirichlet, grad=True, cpml=cpml), True)
    assert _rel(oc, oe) <= REC_TOL, f"record rel {_rel(oc, oe):.2e}"
    assert _rel(gc, ge) <= GRAD_TOL, f"grad vp rel {_rel(gc, ge):.2e}"


@pytest.mark.parametrize("cpml", [False, True], ids=["bare", "cpml"])
def test_deformed3d_boundary_saving_matches_full(cpml):
    """CUDA boundary saving vs CUDA save-all AND vs eager float64 full tape (fs on)."""
    _, gc_full = _grad(*_eq(("top",), grad=True, cpml=cpml), True, mem=None)
    _, gc_bs = _grad(*_eq(("top",), grad=True, cpml=cpml), True, mem="boundary")
    _, ge = _grad(*_eq(("top",), torch.float64, grad=True, cpml=cpml), False)
    assert _cos(gc_bs, gc_full) >= 1 - 1e-4, \
        f"c-BS vs c-full cos={_cos(gc_bs, gc_full):.6f}"
    assert _rel(gc_bs, ge) <= GRAD_TOL_BS, f"c-BS vs eager rel {_rel(gc_bs, ge):.2e}"
