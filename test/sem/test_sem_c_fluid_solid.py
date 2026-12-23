"""P4 parity: CUDA (impl='c') coupled fluid-solid forward + adjoint vs eager
(AcousticElasticSEM2D), bare + dual-CPML, marine geometry (water over solid,
free surface top, near-interface pressure source, receivers in both domains).

seis_chi / seis_x / seis_z and dL/d{vp, vs, rho}, impl='c' in float32 against eager
in float64 (the same equation through SEMPropagator and SEMCudaPropagator), by the
relative L2 error of every component and every model's gradient (bounds and measured
values at ``REC_TOL`` / ``GRAD_TOL``). The float64 reference runs the float32 models,
cast, on a float64 mesh.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from sweep.sem import SEMPropagator
from sweep.sem.mesh.quad9 import build_axis_aligned_quad9
from sweep.sem.equations.acoustic_elastic2d import AcousticElasticSEM2D
from sweep.sem.cpml.acoustic import build_cpml
from sweep.sem.cpml.elastic import build_elastic_cpml
from sweep.sem.prop_c import SEMCudaPropagator, sem_c_available

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and sem_c_available()),
    reason="needs CUDA + compiled sweep._C SEM binding")

NEX, NEZ, DE = 20, 16, 50.0
XMAX, ZMAX, Z_IF = NEX * DE, NEZ * DE, 8 * DE     # interface at 400 m
DT, NT, F0, TSH = 6e-4, 260, 12.0, 0.10
SRC = (XMAX * 0.45, 350.0)                        # water, near the interface
REC = ([(float(x), 200.0) for x in np.linspace(300.0, XMAX - 300.0, 6)]     # fluid
       + [(float(x), 600.0) for x in np.linspace(300.0, XMAX - 300.0, 6)])  # solid
SIDES = ("left", "right", "bottom")
NPML = 4

# Bounds on the relative L2 error of impl='c' (float32) against eager float64, about 3x
# the largest of five c runs (not bit-reproducible: the assembly adds atomically), bare
# and with C-PML, on an RTX 6000 Ada and an A100; eager float32 against float64 -- the
# float32 floor -- in brackets:
#
#                                  RTX 6000 Ada        A100
#   records, forward alone         3.6e-6 (1.8e-6)     4.1e-6 (1.8e-6)
#   records, with the gradient     3.2e-6 (3.2e-6)     2.7e-6 (3.2e-6)
#   dL/dvp, dL/dvs, dL/drho        3.6e-6 (3.7e-6)     3.5e-6 (3.7e-6)
#
# The forward-alone chi record is where c sits furthest above eager float32: 0.9e-6 to
# 3.7e-6 over five runs each at the wavelet scaled by 2**-20, 1, 1e6 and 2**20 (A100),
# against eager float32's 0.8e-6 to 1.6e-6 (its rounding changes with the scale: 1e6 is
# not a power of two); u_x and u_z sit level with it (eager float32 up to 3.2e-6). None
# of it moves with the scale, and with the gradient (payload 1e6) c's chi is at the
# floor. Scaling the wavelet moves neither c's gradients nor eager float32's.
REC_TOL = 1.5e-5
GRAD_TOL = 1.2e-5


def _eq(cpml, grad=False, dtype=torch.float32):
    """The equation on a mesh in ``dtype``; the models are piecewise constant, the same
    in either dtype."""
    m = build_axis_aligned_quad9(nex=NEX, nez=NEZ, x_max=XMAX, z_max=ZMAX,
                                 n_order=4, dtype=dtype)
    shp = (m.n_elements, m.ngll, m.ngll)
    fl = (m.z_e.flatten(1).mean(1) < Z_IF).reshape(-1, 1, 1).expand(shp)
    vp = torch.where(fl, 1500.0, 3000.0).to(dtype).contiguous()
    vs = torch.where(fl, 0.0, 1732.0).to(dtype).contiguous()
    rho = torch.where(fl, 1000.0, 2200.0).to(dtype).contiguous()
    if grad:
        vp = vp.requires_grad_(True)
        vs = vs.requires_grad_(True)
        rho = rho.requires_grad_(True)
    kw = {}
    if cpml:
        kw["cpml_ac"] = build_cpml(m, dt=DT, sides=SIDES,
                                   pml_thickness_elements=NPML,
                                   c_max=1500.0, f_dominant=F0)
        kw["cpml_el"] = build_elastic_cpml(m, dt=DT, sides=SIDES,
                                           pml_thickness_elements=NPML,
                                           c_max=3000.0, f_dominant=F0)
    eq = AcousticElasticSEM2D.build(m, vp, vs, rho, dirichlet=("top",), **kw)
    return (eq, (vp, vs, rho)) if grad else eq


def _wav(dtype=torch.float32):
    t = np.arange(NT) * DT
    a = (np.pi * F0 * (t - TSH)) ** 2
    return torch.tensor((1 - 2 * a) * np.exp(-a), dtype=torch.float32).to(dtype)


def _rel(a, b):
    """Relative L2 error of ``a`` against the reference ``b``, in float64."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _run(cpml, use_cuda, dtype=torch.float32):
    eq = _eq(cpml, dtype=dtype)
    prop = (SEMCudaPropagator if use_cuda else SEMPropagator).build(
        eq, dt=DT, nt=NT, source_xz=[SRC], receiver_xz=REC,
        source_kinds=["scalar"], source_payloads=[(1.0,)],
        pml_guard="off")
    return prop.forward(_wav(dtype)).cpu()


@pytest.mark.parametrize("cpml", [False, True], ids=["bare", "cpml"])
def test_fluid_solid_forward_matches_eager(cpml):
    oe = _run(cpml, False, torch.float64)
    oc = _run(cpml, True)
    for j, nm in enumerate(("chi", "u_x", "u_z")):   # component order
        assert _rel(oc[..., j], oe[..., j]) <= REC_TOL, \
            f"{nm} rel {_rel(oc[..., j], oe[..., j]):.2e}"


def _grads(cpml, use_cuda, dtype=torch.float32):
    eq, (vp, vs, rho) = _eq(cpml, grad=True, dtype=dtype)
    prop = (SEMCudaPropagator if use_cuda else SEMPropagator).build(
        eq, dt=DT, nt=NT, source_xz=[SRC], receiver_xz=REC,
        source_kinds=["scalar"], source_payloads=[(1e6,)],
        pml_guard="off")
    o = prop.forward(_wav(dtype))
    loss = 0.0
    for j in range(o.shape[-1]):                  # chi, u_x, u_z
        s = o[..., j].T
        W = torch.linspace(0.4 + 0.1 * j, 1.6 - 0.1 * j, s.numel(), dtype=dtype,
                           device=s.device).reshape(s.shape)
        loss = loss + (W * s).sum()
    loss.backward()
    return o.detach().cpu(), (vp.grad.cpu(), vs.grad.cpu(), rho.grad.cpu())


@pytest.mark.parametrize("cpml", [False, True], ids=["bare", "cpml"])
def test_fluid_solid_grads_match_eager(cpml):
    oe, ge = _grads(cpml, False, torch.float64)
    oc, gc = _grads(cpml, True)
    for j, nm in enumerate(("chi", "u_x", "u_z")):
        assert _rel(oc[..., j], oe[..., j]) <= REC_TOL, \
            f"record {nm} rel {_rel(oc[..., j], oe[..., j]):.2e}"
    for name, c, e in zip(("vp", "vs", "rho"), gc, ge):
        assert _rel(c, e) <= GRAD_TOL, f"grad {name} rel {_rel(c, e):.2e}"


# Two airguns in the water and a force in the solid, each with its own wavelet: the
# coupled loops rewrite the three source patterns every step (sem2d/src_refresh.h)
EACH_XZ = [SRC, (XMAX * 0.6, 250.0), (XMAX * 0.5, 600.0)]
EACH_KINDS = ["scalar", "scalar", "force"]
EACH_PAYLOADS = [(1e6,), (-7e5,), (0.0, 3e5, 1e6)]      # force: (chi, u_x, u_z)
# The gradients' float32 floor is higher with three sources: on an A100 eager float32
# sits at 1.5e-5 (vp), 4.6e-6 (vs), 1.4e-5 (rho) against float64, and c at 1.4e-5 to
# 1.7e-5 over three runs, bare and C-PML; the records stay at the single-source floor.
EACH_GRAD_TOL = 5e-5


def _each_wav(dtype):
    w = _wav(torch.float64)
    W = torch.stack([w, 0.5 * torch.roll(w, 40), torch.roll(w, 90) - 0.3 * w])
    return W.to(dtype)


@pytest.mark.parametrize("cpml", [False, True], ids=["bare", "cpml"])
def test_fluid_solid_takes_a_wavelet_per_source(cpml):
    out = {}
    for use_cuda, dtype in ((False, torch.float64), (True, torch.float32)):
        eq, ms = _eq(cpml, grad=True, dtype=dtype)
        prop = (SEMCudaPropagator if use_cuda else SEMPropagator).build(
            eq, dt=DT, nt=NT, source_xz=EACH_XZ, receiver_xz=REC,
            source_kinds=EACH_KINDS, source_payloads=EACH_PAYLOADS, pml_guard="off")
        o = prop.forward(_each_wav(dtype))
        W = torch.linspace(0.4, 1.6, o.numel(), dtype=dtype, device=o.device)
        (W.reshape(o.shape) * o).sum().backward()
        out[use_cuda] = o.detach().cpu(), [m.grad.cpu() for m in ms]
    (oe, ge), (oc, gc) = out[False], out[True]
    for j, nm in enumerate(("chi", "u_x", "u_z")):
        assert _rel(oc[..., j], oe[..., j]) <= REC_TOL, \
            f"record {nm} rel {_rel(oc[..., j], oe[..., j]):.2e}"
    for name, c, e in zip(("vp", "vs", "rho"), gc, ge):
        assert _rel(c, e) <= EACH_GRAD_TOL, f"grad {name} rel {_rel(c, e):.2e}"
