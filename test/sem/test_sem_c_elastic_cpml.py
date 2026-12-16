"""P3e parity: CUDA (impl='c') elastic C-PML forward + adjoint vs eager
(ElasticSEM2DDeformed + build_elastic_cpml).

Forward gathers (vx,vz) and gradients dL/dvp, dL/dvs, dL/drho, impl='c' in float32
against eager full-tape autograd in float64, by the relative L2 error of every
component and every model's gradient (bounds and measured values at ``REC_TOL`` /
``GRAD_TOL``). Moment-tensor source (1e6, as in test_sem_c_elastic.py),
heterogeneous vs/rho, flat/topo. The float64 reference runs the float32 models, cast,
on a float64 mesh.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from sweep.sem import SEMPropagator
from sweep.sem.mesh.quad9 import build_axis_aligned_quad9, build_topography_quad9
from sweep.sem.equations.elastic2d_deformed import ElasticSEM2DDeformed
from sweep.sem.cpml.elastic import build_elastic_cpml
from sweep.sem.prop_c import SEMCudaPropagator, sem_c_available

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and sem_c_available()),
    reason="needs CUDA + compiled sweep._C SEM binding")

NEX, NEZ, XMAX, ZMAX = 22, 16, 1100.0, 780.0
DT, NT, F0, TSH = 6e-4, 220, 14.0, 0.10
VP0, VS0, RHO0 = 2400.0, 1200.0, 2000.0
SRC = (XMAX * 0.46, 130.0)
REC = [(float(x), 60.0) for x in np.linspace(300.0, XMAX - 300.0, 16)]
MT = [(1e6, 1e6, 0.0)]
SIDES = ("left", "right", "bottom")
NPML = 5

# Bounds on the relative L2 error of impl='c' (float32) against eager float64, about 3x
# the largest of five c runs (not bit-reproducible: the assembly adds atomically), flat
# and topography, on an RTX 6000 Ada and an A100; eager float32 against float64 -- the
# float32 floor -- in brackets:
#
#                  RTX 6000 Ada        A100
#   records        2.7e-6 (2.6e-6)     2.9e-6 (2.6e-6)
#   gradients      5.9e-6 (5.0e-6)     5.1e-6 (5.0e-6)
#
# GRAD_TOL is set from a longer look at the gradient's tail: thirty c runs on the
# topography at each wavelet scale (1, 2**20, 2**-20) on the Ada reach 6.4e-6, 8.9e-6
# and 6.7e-6 (dL/dvp, medians 3.5e-6, 4.4e-6, 3.8e-6), the scales indistinguishable
# (Mann-Whitney p 0.17-0.67 for every model); eager float32 stays at 5.0e-6.
REC_TOL = 1e-5
GRAD_TOL = 3e-5


def _hill(x):
    return 55.0 * (1.0 - torch.exp(-((x - XMAX / 2) ** 2) / (2 * 140.0 ** 2)))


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


def _models(m32, grad, dtype):
    """The models of the float32 mesh, cast to ``dtype``."""
    shp = (m32.n_elements, m32.ngll, m32.ngll)
    vp = torch.full(shp, VP0, dtype=torch.float32)
    vs = (VS0 * (1.0 + 0.3 * (m32.z_e / ZMAX))).to(torch.float32)
    rho = (RHO0 * (1.0 + 0.2 * (m32.z_e / ZMAX))).to(torch.float32)
    ms = [t.to(dtype).contiguous() for t in (vp, vs, rho)]
    return [t.requires_grad_(True) for t in ms] if grad else ms


def _prop(kind, use_cuda, grad, dtype=torch.float32):
    m32 = _mesh(kind)
    mesh = m32 if dtype == torch.float32 else _mesh(kind, dtype)
    vp, vs, rho = _models(m32, grad, dtype)
    cpml = build_elastic_cpml(mesh, dt=DT, sides=SIDES,
                              pml_thickness_elements=NPML, c_max=VP0 * 1.1,
                              f_dominant=F0)
    eq = ElasticSEM2DDeformed.build(mesh, vp, vs, rho, cpml=cpml)
    prop = (SEMCudaPropagator if use_cuda else SEMPropagator).build(
        eq, dt=DT, nt=NT, source_xz=[SRC], receiver_xz=REC,
        source_kinds=["moment_tensor"], source_payloads=MT)
    return prop, (vp, vs, rho)


@pytest.mark.parametrize("kind", ["flat", "topo"])
def test_elastic_cpml_forward_matches_eager(kind):
    oe = _prop(kind, False, False, torch.float64)[0].forward(_wav(torch.float64)).cpu()
    oc = _prop(kind, True, False)[0].forward(_wav()).cpu()
    for j, nm in enumerate(("u_x", "u_z")):              # component order
        assert _rel(oc[..., j], oe[..., j]) <= REC_TOL, \
            f"{nm} rel {_rel(oc[..., j], oe[..., j]):.2e}"


def _run(kind, use_cuda, dtype=torch.float32):
    prop, (vp, vs, rho) = _prop(kind, use_cuda, True, dtype)
    o = prop.forward(_wav(dtype))
    sx, sz = o[..., 0].T, o[..., 1].T
    Wx = torch.linspace(0.4, 1.6, sx.numel(), dtype=dtype, device=sx.device).reshape(sx.shape)
    Wz = torch.linspace(0.6, 1.4, sz.numel(), dtype=dtype, device=sz.device).reshape(sz.shape)
    ((Wx * sx).sum() + (Wz * sz).sum()).backward()
    return o.detach().cpu(), (vp.grad.cpu(), vs.grad.cpu(), rho.grad.cpu())


@pytest.mark.parametrize("kind", ["flat", "topo"])
def test_elastic_cpml_grads_match_eager(kind):
    oe, ge = _run(kind, False, torch.float64)
    oc, gc = _run(kind, True)
    for j, nm in enumerate(("u_x", "u_z")):
        assert _rel(oc[..., j], oe[..., j]) <= REC_TOL, \
            f"record {nm} rel {_rel(oc[..., j], oe[..., j]):.2e}"
    for name, c, e in zip(("vp", "vs", "rho"), gc, ge):
        assert _rel(c, e) <= GRAD_TOL, f"grad {name} rel {_rel(c, e):.2e}"
