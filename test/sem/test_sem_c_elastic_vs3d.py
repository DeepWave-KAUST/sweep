"""P8 parity: CUDA (impl='c') 3-D velocity-stress elastic (ElasticVSSEM3D)
vs eager, bare + simple per-axis CPML.

seis_vx/vy/vz and dL/d{vp,vs,rho}, impl='c' in float32 against eager full-tape
autograd in float64, by the relative L2 error of every component and every model's
gradient (bounds and measured values at ``REC_TOL`` / ``GRAD_TOL``). A unit force and
a unit explosion through PropSEM with ``sum(d**2)`` have gradient increments below
FLT_MIN unless PropSEM runs the backward at a power of two
(``sweep.sem.backward_scale``); a core that flushed float32 subnormals to zero lost
them.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from sweep.propagator import EagerOptions
from sweep.sem import PropSEM, SEMPropagator
from sweep.sem.mesh.hex8 import build_hex8_mesh
from sweep.sem.equations.elastic_vs3d import ElasticVSSEM3D
from sweep.sem.cpml.elastic_vs3d import build_simple_elastic_cpml_3d
from sweep.sem.prop_c import SEMCudaPropagator, sem_c_available

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and sem_c_available()),
    reason="needs CUDA + compiled sweep._C SEM binding")

NEX, NEY, NEZ = 6, 5, 6
XMAX, YMAX, ZMAX = 600.0, 500.0, 600.0
DT, NT, F0, TSH = 4e-4, 160, 16.0, 0.07
SRC = (XMAX * 0.5, YMAX * 0.45, 220.0)
REC = [(float(x), YMAX * 0.55, 150.0)
       for x in np.linspace(120.0, XMAX - 120.0, 8)]
PAYLOAD = (1.0e6, 0.7e6, 0.5e6)
SIDES = ("left", "right", "front", "back", "bottom")

# Bounds on the relative L2 error of impl='c' (float32) against eager float64, about 3x
# the largest of five c runs (they are not bit-reproducible: the assembly adds
# atomically), measured on an A100 80GB PCIe; eager float32 against float64 -- the
# float32 floor -- in brackets:
#
#   records, forward alone        7.1e-7 (7.0e-7)
#   records, with the gradient    6.7e-7 (7.0e-7)
#   gradients                     1.2e-6 (2.0e-6)
#   unit wavelets through PropSEM 1.4e-6 (1.6e-6) in the records, 2.3e-6 (1.9e-6) in the
#                                 gradients
#
# Before PropSEM scaled its backward by a power of two, on a core that flushed float32
# subnormals to zero, the unit wavelets' gradients were at 1.8e-4 / 3.0e-5 / 3.3e-5 (vp /
# vs / rho, the force) and 1.0 / 1.0 / 0.93 (the explosion); eager float32 was at its
# floor for the force and at 4.8e-5 to 5.6e-5 for the explosion.
REC_TOL = 4e-6
GRAD_TOL = 7e-6


def _mesh(dtype=torch.float32):
    return build_hex8_mesh(NEX, NEY, NEZ, XMAX, YMAX, ZMAX, n_order=4, dtype=dtype)


def _eq(cpml, grad=False, dtype=torch.float32):
    """The equation on a mesh in ``dtype``, with the models of the float32 mesh (cast),
    so that a float64 reference runs the same model."""
    m32 = _mesh()
    m = m32 if dtype == torch.float32 else _mesh(dtype)
    vp, vs, rho = (t.to(torch.float32).to(dtype).contiguous() for t in (
        2400.0 + 300.0 * (m32.z_e / ZMAX), 1200.0 + 200.0 * (m32.x_e / XMAX),
        2000.0 + 150.0 * (m32.y_e / YMAX)))
    if grad:
        vp, vs, rho = (vp.requires_grad_(True), vs.requires_grad_(True),
                       rho.requires_grad_(True))
    kw = {}
    if cpml:
        kw["cpml"] = build_simple_elastic_cpml_3d(
            m, dt=DT, sides=SIDES, pml_thickness_elements=2,
            c_max=2700.0, f_dominant=F0)
    return ElasticVSSEM3D.build(m, vp, vs, rho, **kw), (vp, vs, rho)


def _wav():
    t = np.arange(NT) * DT
    a = (np.pi * F0 * (t - TSH)) ** 2
    return torch.tensor((1 - 2 * a) * np.exp(-a), dtype=torch.float32)


def _rel(a, b):
    """Relative L2 error of ``a`` against the reference ``b``, in float64."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _assert_close(oc, oe, gc, ge):
    for j, nm in enumerate(('v_x', 'v_y', 'v_z')):  # component order
        assert _rel(oc[..., j], oe[..., j]) <= REC_TOL, \
            f"record {nm} rel {_rel(oc[..., j], oe[..., j]):.2e}"
    for name, e, c in zip(("vp", "vs", "rho"), ge, gc):
        assert _rel(c, e) <= GRAD_TOL, f"grad {name} rel {_rel(c, e):.2e}"


def _prop(eq, use_cuda):
    return (SEMCudaPropagator if use_cuda else SEMPropagator).build(
        eq, dt=DT, nt=NT, source_xz=[SRC], receiver_xz=REC,
        source_kinds=["force"], source_payloads=[PAYLOAD], pml_guard="off")


@pytest.mark.parametrize("cpml", [False, True], ids=["bare", "cpml"])
def test_elastic_vs3d_forward_matches_eager(cpml):
    oe = _prop(_eq(cpml, dtype=torch.float64)[0], False).forward(_wav().double()).cpu()
    oc = _prop(_eq(cpml)[0], True).forward(_wav()).cpu()
    for j, nm in enumerate(('v_x', 'v_y', 'v_z')):  # component order
        assert _rel(oc[..., j], oe[..., j]) <= REC_TOL, \
            f"{nm} rel {_rel(oc[..., j], oe[..., j]):.2e}"


@pytest.mark.parametrize("cpml", [False, True], ids=["bare", "cpml"])
def test_elastic_vs3d_grads_match_eager(cpml):
    def run(uc, dtype):
        eq, (vp, vs, rho) = _eq(cpml, grad=True, dtype=dtype)
        o = _prop(eq, uc).forward(_wav().to(dtype))
        loss = 0.0
        for j in range(o.shape[-1]):             # every component
            s = o[..., j].T
            W = torch.linspace(0.4 + 0.1 * j, 1.6 - 0.1 * j, s.numel(),
                               device=s.device).reshape(s.shape)
            loss = loss + (W * s).sum()
        loss.backward()
        return o.detach().cpu(), (vp.grad.cpu(), vs.grad.cpu(), rho.grad.cpu())
    oe, ge = run(False, torch.float64)
    oc, gc = run(True, torch.float32)
    _assert_close(oc, oe, gc, ge)


def test_elastic_vs3d_cpml_matches_eager_in_the_layer():
    """The C-PML terms themselves, c against eager: a source next to the bottom
    layer and a record long enough for the wave to go through it and come back
    (the tests above end before the wave reaches the layer). Relative L2, records
    and every gradient: the velocity update's recursion on the strong-form stress
    derivatives must be the same on both paths."""
    nt = 450
    t = np.arange(nt) * DT
    a = (np.pi * F0 * (t - TSH)) ** 2
    wav = torch.tensor((1 - 2 * a) * np.exp(-a), dtype=torch.float32)
    src = (XMAX * 0.5, YMAX * 0.45, ZMAX - 260.0)

    def run(uc, dtype):
        eq, (vp, vs, rho) = _eq(True, grad=True, dtype=dtype)
        o = (SEMCudaPropagator if uc else SEMPropagator).build(
            eq, dt=DT, nt=nt, source_xz=[src], receiver_xz=REC,
            source_kinds=["force"], source_payloads=[PAYLOAD],
            pml_guard="off").forward(wav.to(dtype))
        o.square().sum().backward()
        return o.detach().cpu(), (vp.grad.cpu(), vs.grad.cpu(), rho.grad.cpu())
    oe, ge = run(False, torch.float64)
    oc, gc = run(True, torch.float32)
    _assert_close(oc, oe, gc, ge)


# ---------------- unit wavelets through PropSEM (the scaled path) ---------------- #
NZ, NY, NX = 21, 17, 25
DH, PDT, PNT, AB = 20.0, 1.0e-3, 200, 3
# (x, y, z) grid indices, every point inside an element (elements are 4 cells, the
# pads whole elements)
USRC = np.array([[10, 6, 6]])
_uix = np.arange(3, 23, 4)
UREC = np.stack([_uix, np.full_like(_uix, 9), np.full_like(_uix, 3)], -1)[None]


def _run_propsem(impl, source_type, dtype=torch.float32):
    """A unit wavelet through PropSEM and ``sum(d**2)``: the records and
    dL/d{vp,vs,rho}."""
    kw = {"eager_options": EagerOptions(use_compile=False)} if impl == "eager" else {}
    if source_type is not None:
        kw["source_type"] = source_type
    p = PropSEM(ElasticVSSEM3D, shape=(NZ, NY, NX), dh=DH, dt=PDT, nt=PNT, n_order=4,
                free_surface=True, abcn=AB * 4, f_dominant=8.0, dev="cuda", dtype=dtype,
                impl=impl, **kw)
    assert p.impl == impl
    z = torch.arange(NZ, dtype=torch.float32)[:, None, None]
    x = torch.arange(NX, dtype=torch.float32)[None, None, :]
    vp = (2200.0 + 15.0 * z + 120.0 * torch.sin(x / 7.0)).expand(NZ, NY, NX)
    ms = [t.to(dtype).contiguous().cuda().requires_grad_(True)
          for t in (vp, vp / 1.8, torch.full((NZ, NY, NX), 2100.0))]
    t = np.arange(PNT) * PDT
    a = (np.pi * 8.0 * (t - 0.15)) ** 2
    wav = torch.tensor((1 - 2 * a) * np.exp(-a), dtype=torch.float32).to("cuda", dtype)
    s = p(wav, USRC, UREC, models=ms)
    s.square().sum().backward()
    return s.detach().cpu().numpy(), [m.grad.cpu().numpy() for m in ms]


@pytest.mark.parametrize("source_type", [None, ["sxx", "syy", "szz"]],
                         ids=["force", "explosion"])
def test_unit_wavelet_through_propsem_matches_float64(source_type):
    """A unit vertical force and a unit explosion: the gradient increments are below
    FLT_MIN unless PropSEM scales the backward by a power of two; the comment at the
    bounds gives the errors on a core that flushed them to zero, without the scaling."""
    se, ge = _run_propsem("eager", source_type, torch.float64)
    sc, gc = _run_propsem("c", source_type)
    _assert_close(sc, se, gc, ge)
