"""P7 parity: CUDA (impl='c') 3-D elastic forward + adjoint vs eager
(ElasticSEM3D, axis-aligned Hex8, bare / natural free surface).

seis_x/y/z and dL/d{vp,vs,rho}, impl='c' in float32 against eager full-tape autograd
in float64, by the relative L2 error of every component and every model's gradient
(bounds and measured values at ``REC_TOL`` / ``GRAD_TOL``).

A unit force through PropSEM with ``sum(d**2)`` has gradient increments below FLT_MIN
unless PropSEM runs the backward at a power of two (``sweep.sem.backward_scale``); a
core that flushed float32 subnormals to zero lost these gradients whole.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from sweep.propagator import EagerOptions
from sweep.sem import PropSEM, SEMPropagator
from sweep.sem.mesh.hex8 import build_hex8_mesh
from sweep.sem.equations.elastic3d import ElasticSEM3D
from sweep.sem.prop_c import SEMCudaPropagator, sem_c_available

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and sem_c_available()),
    reason="needs CUDA + compiled sweep._C SEM binding")

NEX, NEY, NEZ = 7, 6, 6
XMAX, YMAX, ZMAX = 700.0, 600.0, 600.0
DT, NT, F0, TSH = 4e-4, 180, 16.0, 0.07
SRC = (XMAX * 0.5, YMAX * 0.45, 220.0)
REC = [(float(x), YMAX * 0.55, 140.0)
       for x in np.linspace(120.0, XMAX - 120.0, 10)]
PAYLOAD = (1.0e6, 0.7e6, 0.5e6)

# Bounds on the relative L2 error of impl='c' (float32) against eager float64, about 3x
# the largest of five c runs (they are not bit-reproducible: the assembly adds
# atomically), measured on an A100 80GB PCIe; eager float32 against float64 -- the
# float32 floor -- in brackets:
#
#   records, forward alone        7.6e-6 (3.8e-6)
#   records, with the gradient    7.4e-6 (3.8e-6)
#   gradients                     4.6e-6 (4.3e-6)
#   a unit force through PropSEM  1.1e-6 (5.7e-7) in the records, 2.5e-6 (1.9e-6) in the
#                                 gradients
#
# Before PropSEM scaled its backward by a power of two, on a core that flushed float32
# subnormals to zero, the unit force's gradients were at 1.0 / 1.0 / 0.62 (vp / vs /
# rho); eager float32 was at its floor.
REC_TOL = 3e-5
GRAD_TOL = 1.5e-5


def _mesh(dtype=torch.float32):
    return build_hex8_mesh(NEX, NEY, NEZ, XMAX, YMAX, ZMAX, n_order=4, dtype=dtype)


def _eq(grad=False, dtype=torch.float32):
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
    return ElasticSEM3D.build(m, vp, vs, rho), (vp, vs, rho)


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
        eq, dt=DT, nt=NT, source_xz=[SRC], receiver_xz=REC,
        source_kinds=["force"], source_payloads=[PAYLOAD])


def test_elastic3d_forward_matches_eager():
    oe = _prop(_eq(dtype=torch.float64)[0], False).forward(_wav().double()).cpu()
    oc = _prop(_eq()[0], True).forward(_wav()).cpu()
    for j, nm in enumerate(('u_x', 'u_y', 'u_z')):        # component order
        assert _rel(oc[..., j], oe[..., j]) <= REC_TOL, \
            f"{nm} rel {_rel(oc[..., j], oe[..., j]):.2e}"


def test_elastic3d_grads_match_eager():
    def run(uc, dtype):
        eq, (vp, vs, rho) = _eq(grad=True, dtype=dtype)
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
    for j, nm in enumerate(('u_x', 'u_y', 'u_z')):
        assert _rel(oc[..., j], oe[..., j]) <= REC_TOL, \
            f"record {nm} rel {_rel(oc[..., j], oe[..., j]):.2e}"
    for name, e, c in zip(("vp", "vs", "rho"), ge, gc):
        assert _rel(c, e) <= GRAD_TOL, f"grad {name} rel {_rel(c, e):.2e}"


# ------------------ a unit force through PropSEM (the scaled path) ------------------ #
NZ, NY, NX = 21, 17, 25
DH, PDT, PNT = 20.0, 1.0e-3, 200
# (x, y, z) grid indices, every point inside an element (elements are 4 cells)
USRC = np.array([[10, 6, 6]])
_uix = np.arange(3, 23, 4)
UREC = np.stack([_uix, np.full_like(_uix, 9), np.full_like(_uix, 3)], -1)[None]


def _run_propsem(impl, dtype=torch.float32):
    """A unit vertical force through PropSEM (no absorbing layer: the displacement
    classes have none) and ``sum(d**2)``: the records and dL/d{vp,vs,rho}."""
    kw = {"eager_options": EagerOptions(use_compile=False)} if impl == "eager" else {}
    p = PropSEM(ElasticSEM3D, shape=(NZ, NY, NX), dh=DH, dt=PDT, nt=PNT, n_order=4,
                free_surface=True, abcn=0, f_dominant=8.0, dev="cuda", dtype=dtype,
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


def test_unit_force_through_propsem_matches_float64():
    """The gradient increments of a unit force are below FLT_MIN unless PropSEM scales
    the backward by a power of two; the comment at the bounds gives the errors on a core
    that flushed them to zero, without the scaling."""
    se, ge = _run_propsem("eager", torch.float64)
    sc, gc = _run_propsem("c")
    for j in range(se.shape[-1]):
        assert _rel(sc[..., j], se[..., j]) <= REC_TOL, \
            f"record {j} rel {_rel(sc[..., j], se[..., j]):.2e}"
    for name, e, c in zip(("vp", "vs", "rho"), ge, gc):
        assert _rel(c, e) <= GRAD_TOL, f"grad {name} rel {_rel(c, e):.2e}"
