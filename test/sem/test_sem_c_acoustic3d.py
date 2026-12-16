"""P5 parity: CUDA (impl='c') 3-D acoustic forward + adjoint vs eager
(AcousticSEM3D, axis-aligned Hex8, velocity form).

Forward gathers and dL/dvp, impl='c' in float32 against eager full-tape autograd in
float64, by the relative L2 error (bounds and measured values at ``REC_TOL`` /
``GRAD_TOL``). Heterogeneous vp, free surface (top dirichlet) on/off, interior
receivers, bare and with the C-PML on five sides.

test_propsem_c_3d.py runs the class through PropSEM with 1e-4 of a unit wavelet and
``sum(d**2)``, whose gradient increments a core that flushed float32 subnormals to zero
lost before PropSEM scaled its backward by a power of two (``sweep.sem.backward_scale``).
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from sweep.sem import SEMPropagator
from sweep.sem.mesh.hex8 import build_hex8_mesh
from sweep.sem.equations.acoustic3d import AcousticSEM3D
from sweep.sem.cpml.acoustic3d import build_cpml3d
from sweep.sem.prop_c import SEMCudaPropagator, sem_c_available

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and sem_c_available()),
    reason="needs CUDA + compiled sweep._C SEM binding")

NEX, NEY, NEZ = 8, 6, 7
XMAX, YMAX, ZMAX = 800.0, 600.0, 700.0
DT, NT, F0, TSH = 5e-4, 200, 14.0, 0.08
SRC = (XMAX * 0.5, YMAX * 0.45, 240.0)
REC = [(float(x), YMAX * 0.55, 150.0)
       for x in np.linspace(120.0, XMAX - 120.0, 12)]

# Bounds on the relative L2 error of impl='c' (float32) against eager float64, about 3x
# the largest of five c runs (they are not bit-reproducible: the assembly adds
# atomically), measured on an A100 80GB PCIe; eager float32 against float64 -- the
# float32 floor -- in brackets:
#
#   records, forward alone        1.5e-6 (1.7e-6)
#   records, with the gradient    1.4e-6 (1.7e-6)
#   gradient in vp                1.4e-6 (9.0e-7)
REC_TOL = 6e-6
GRAD_TOL = 6e-6


def _mesh(dtype=torch.float32):
    return build_hex8_mesh(NEX, NEY, NEZ, XMAX, YMAX, ZMAX, n_order=4, dtype=dtype)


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
    eq = AcousticSEM3D.build(m, vp, dirichlet=dirichlet, **kw)
    return eq, vp


def _wav():
    t = np.arange(NT) * DT
    a = (np.pi * F0 * (t - TSH)) ** 2
    return torch.tensor((1 - 2 * a) * np.exp(-a), dtype=torch.float32)


def _rel(a, b):
    """Relative L2 error of ``a`` against the reference ``b``, in float64."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _prop(eq, use_cuda):
    return (SEMCudaPropagator if use_cuda else SEMPropagator).build(
        eq, dt=DT, nt=NT, source_xz=[SRC], receiver_xz=REC)


def _forward(dirichlet, cpml, use_cuda, dtype):
    eq, _ = _eq(dirichlet, dtype, cpml=cpml)
    return _prop(eq, use_cuda).forward(_wav().to(dtype)).cpu()


def _grad(dirichlet, cpml, use_cuda, dtype):
    eq, vp = _eq(dirichlet, dtype, grad=True, cpml=cpml)
    o = _prop(eq, use_cuda).forward(_wav().to(dtype))
    s = o[..., 0].T
    W = torch.linspace(0.4, 1.6, s.numel(), device=s.device).reshape(s.shape)
    (W * s).sum().backward()
    return o.detach().cpu(), vp.grad.cpu()


@pytest.mark.parametrize("dirichlet", [(), ("top",)], ids=["neumann", "fs"])
def test_acoustic3d_forward_matches_eager(dirichlet):
    oe = _forward(dirichlet, False, False, torch.float64)
    oc = _forward(dirichlet, False, True, torch.float32)
    assert _rel(oc, oe) <= REC_TOL, f"forward rel {_rel(oc, oe):.2e}"


@pytest.mark.parametrize("dirichlet", [(), ("top",)], ids=["neumann", "fs"])
def test_acoustic3d_grads_match_eager(dirichlet):
    oe, ge = _grad(dirichlet, False, False, torch.float64)
    oc, gc = _grad(dirichlet, False, True, torch.float32)
    assert _rel(oc, oe) <= REC_TOL, f"record rel {_rel(oc, oe):.2e}"
    assert _rel(gc, ge) <= GRAD_TOL, f"grad vp rel {_rel(gc, ge):.2e}"


@pytest.mark.parametrize("dirichlet", [(), ("top",)], ids=["neumann", "fs"])
def test_acoustic3d_cpml_forward_matches_eager(dirichlet):
    oe = _forward(dirichlet, True, False, torch.float64)
    oc = _forward(dirichlet, True, True, torch.float32)
    assert _rel(oc, oe) <= REC_TOL, f"cpml forward rel {_rel(oc, oe):.2e}"


@pytest.mark.parametrize("dirichlet", [(), ("top",)], ids=["neumann", "fs"])
def test_acoustic3d_cpml_grads_match_eager(dirichlet):
    oe, ge = _grad(dirichlet, True, False, torch.float64)
    oc, gc = _grad(dirichlet, True, True, torch.float32)
    assert _rel(oc, oe) <= REC_TOL, f"cpml record rel {_rel(oc, oe):.2e}"
    assert _rel(gc, ge) <= GRAD_TOL, f"cpml grad vp rel {_rel(gc, ge):.2e}"
