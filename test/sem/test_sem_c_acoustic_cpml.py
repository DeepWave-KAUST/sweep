"""P3a: acoustic-potential C-PML parity -- CUDA (impl='c') vs eager.

The Komatitsch-Martin double-convolution (psi/zeta memory) forward and its adjoint
must match the eager AcousticPotentialSEM2D CPML step, on flat + topography.

impl='c' in float32 against eager in float64, by the relative L2 error of the records
and of every model's gradient (bounds and measured values at ``REC_TOL`` /
``GRAD_TOL``). The float64 reference runs the float32 models, cast, on a float64 mesh.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from sweep.sem import SEMPropagator
from sweep.sem.mesh.quad9 import build_axis_aligned_quad9, build_topography_quad9
from sweep.sem.equations.acoustic_potential2d import AcousticPotentialSEM2D
from sweep.sem.cpml.acoustic import build_cpml
from sweep.sem.prop_c import SEMCudaPropagator, sem_c_available

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and sem_c_available()),
    reason="needs CUDA + compiled sweep._C SEM binding")

NEX, NEZ, XMAX, ZMAX = 30, 22, 1400.0, 1000.0
DT, NT, F0, TSH = 8e-4, 400, 12.0, 0.10
VP, RHO = 2200.0, 1000.0
SRC = (XMAX * 0.5, 200.0)
REC = [(float(x), 60.0) for x in np.linspace(200.0, XMAX - 200.0, 24)]

# Bounds on the relative L2 error of impl='c' (float32) against eager float64, about 3x
# the largest of five c runs (not bit-reproducible: the assembly adds atomically) on the
# flat and the topography mesh, on an RTX 6000 Ada and an A100; eager float32 against
# float64 -- the float32 floor -- in brackets:
#
#                                  RTX 6000 Ada        A100
#   records (forward alone too)    1.6e-6 (1.5e-6)     1.6e-6 (1.5e-6)
#   dL/dvp, dL/drho                2.5e-5 (2.2e-5)     2.1e-5 (1.8e-5)
#
# The wavelet scaled by 2**-20 and 2**20 moves neither c nor eager float32.
REC_TOL = 5e-6
GRAD_TOL = 8e-5


def _hill(x):
    return 40.0 * (1.0 - torch.exp(-((x - XMAX / 2) ** 2) / (2 * 180.0 ** 2)))


def _mesh(kind, dtype=torch.float32):
    if kind == "flat":
        return build_axis_aligned_quad9(nex=NEX, nez=NEZ, x_max=XMAX, z_max=ZMAX, n_order=4, dtype=dtype)
    return build_topography_quad9(nex=NEX, nez=NEZ, x_max=XMAX, z_bottom=ZMAX, z_top_fn=_hill, n_order=4, dtype=dtype)


def _wav(dtype=torch.float32):
    t = np.arange(NT) * DT
    a = (np.pi * F0 * (t - TSH)) ** 2
    return torch.tensor((1 - 2 * a) * np.exp(-a), dtype=torch.float32).to(dtype)


def _rel(a, b):
    """Relative L2 error of ``a`` against the reference ``b``, in float64."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _build(kind, grad, dtype=torch.float32):
    """The equation on a mesh in ``dtype``, with the float32 mesh's models (cast), so
    that a float64 reference runs the same model."""
    m32 = _mesh(kind)
    mesh = m32 if dtype == torch.float32 else _mesh(kind, dtype)
    shp = (mesh.n_elements, mesh.ngll, mesh.ngll)
    vp = torch.full(shp, VP, dtype=dtype)
    rho = ((RHO * (1.0 + 0.3 * (m32.z_e / ZMAX))).to(torch.float32).to(dtype) if grad
           else torch.full(shp, RHO, dtype=dtype))
    if grad:
        vp, rho = vp.requires_grad_(True), rho.requires_grad_(True)
    cp = build_cpml(mesh, dt=DT, sides=("left", "right", "bottom"),
                    pml_thickness_elements=8, c_max=VP, f_dominant=F0)
    eq = AcousticPotentialSEM2D.build(mesh, vp, rho, dirichlet=("top",), cpml=cp)
    return eq, vp, rho


@pytest.mark.parametrize("kind", ["flat", "topo"])
def test_acoustic_cpml_forward_matches_eager(kind):
    kw = dict(dt=DT, nt=NT, source_xz=[SRC], receiver_xz=REC)
    e = SEMPropagator.build(_build(kind, False, torch.float64)[0], **kw).forward(
        _wav(torch.float64))[..., 0].cpu()
    c = SEMCudaPropagator.build(_build(kind, False)[0], **kw).forward(_wav())[..., 0].cpu()
    assert _rel(c, e) <= REC_TOL, f"rel {_rel(c, e):.2e}"


def _run(kind, use_cuda, dtype=torch.float32):
    eq, vp, rho = _build(kind, True, dtype)
    prop = (SEMCudaPropagator if use_cuda else SEMPropagator).build(
        eq, dt=DT, nt=NT, source_xz=[SRC], receiver_xz=REC)
    seis = prop.forward(_wav(dtype))[..., 0].T
    W = torch.linspace(0.3, 1.7, seis.numel(), dtype=dtype,
                       device=seis.device).reshape(seis.shape)
    (W * seis).sum().backward()
    return seis.detach().cpu(), (vp.grad.cpu(), rho.grad.cpu())


@pytest.mark.parametrize("kind", ["flat", "topo"])
def test_acoustic_cpml_grads_match_eager(kind):
    se, ge = _run(kind, False, torch.float64)
    sc, gc = _run(kind, True)
    assert _rel(sc, se) <= REC_TOL, f"record rel {_rel(sc, se):.2e}"
    for name, c, e in zip(("vp", "rho"), gc, ge):
        assert _rel(c, e) <= GRAD_TOL, f"grad {name} rel {_rel(c, e):.2e}"
