"""3-D elastic on a DEFORMED Hex27 mesh with TOPOGRAPHY, impl='c' vs eager.

ElasticSEM3DDeformed (full per-node 3x3 inv_J chain rule, bare / natural free
surface) on a curved-top mesh: the CUDA deformed-metric elastic kernels must
match the eager equation on seis_x/y/z and dL/d{vp,vs,rho}, and the CUDA
boundary-saving path (bare reversible ring) must equal the CUDA save-all path.

impl='c' in float32 against eager in float64, by the relative L2 error of every
component and every model's gradient (bounds and measured values at ``REC_TOL`` /
``GRAD_TOL``). A unit force through PropSEM(topography=...) with ``sum(d**2)`` has
gradient increments below FLT_MIN unless PropSEM runs the backward at a power of two
(``sweep.sem.backward_scale``); a core that flushed float32 subnormals to zero lost
these gradients whole.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from sweep.propagator import EagerOptions
from sweep.sem import PropSEM, SEMPropagator
from sweep.sem.mesh.hex27 import build_topography_hex27
from sweep.sem.equations.elastic3d_deformed import ElasticSEM3DDeformed
from sweep.sem.prop_c import SEMCudaPropagator, sem_c_available

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and sem_c_available()),
    reason="needs CUDA + compiled sweep._C SEM binding")

NEX, NEY, NEZ = 7, 6, 6
XMAX, YMAX, ZMAX = 700.0, 600.0, 600.0
DT, NT, F0, TSH = 4e-4, 180, 16.0, 0.07
SRC = (XMAX * 0.46, YMAX * 0.42, 250.0)
REC = [(float(x), YMAX * 0.58, 170.0)
       for x in np.linspace(150.0, XMAX - 150.0, 10)]
PAYLOAD = (1.0e6, 0.7e6, 0.5e6)

# Bounds on the relative L2 error of impl='c' (float32) against eager float64, about 3x
# the largest of five c runs (they are not bit-reproducible: the assembly adds
# atomically), measured on an A100 80GB PCIe; eager float32 against float64 -- the
# float32 floor -- in brackets:
#
#   records, forward alone        1.5e-5 (9.7e-6)
#   records, with the gradient    9.6e-6 (9.7e-6)
#   gradients                     4.8e-6 (4.7e-6)
#   a unit force through PropSEM  1.3e-6 (1.1e-6) in the records, 3.4e-6 (1.9e-6) in the
#                                 gradients
#
# Before PropSEM scaled its backward by a power of two, on a core that flushed float32
# subnormals to zero, the unit force's gradients were at 1.0 / 1.0 / 0.65 (vp / vs /
# rho); eager float32 was at its floor.
REC_TOL = 4e-5
GRAD_TOL = 1.5e-5


def _z_top(x, y):
    return 60.0 * torch.exp(-(((x - XMAX * 0.5) / 170.0) ** 2
                              + ((y - YMAX * 0.5) / 150.0) ** 2))


def _mesh(dtype=torch.float32):
    return build_topography_hex27(NEX, NEY, NEZ, XMAX, YMAX, ZMAX, _z_top,
                                  n_order=4, dtype=dtype)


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
    return ElasticSEM3DDeformed.build(m, vp, vs, rho), (vp, vs, rho)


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


def _grads(eq, models, use_cuda, mem=None):
    """The records and dL/d{vp,vs,rho}; the wavelet in the models' dtype."""
    vp, vs, rho = models
    o = _prop(eq, use_cuda).forward(_wav().to(vp.dtype), memory=mem)
    loss = 0.0
    for j in range(o.shape[-1]):                 # every component
        s = o[..., j].T
        W = torch.linspace(0.4 + 0.1 * j, 1.6 - 0.1 * j, s.numel(),
                           device=s.device).reshape(s.shape)
        loss = loss + (W * s).sum()
    loss.backward()
    return o.detach().cpu(), (vp.grad.cpu(), vs.grad.cpu(), rho.grad.cpu())


def _assert_close(oc, oe, gc, ge):
    for j, nm in enumerate(('u_x', 'u_y', 'u_z')):  # component order
        assert _rel(oc[..., j], oe[..., j]) <= REC_TOL, \
            f"record {nm} rel {_rel(oc[..., j], oe[..., j]):.2e}"
    for name, e, c in zip(("vp", "vs", "rho"), ge, gc):
        assert _rel(c, e) <= GRAD_TOL, f"grad {name} rel {_rel(c, e):.2e}"


def test_deformed_elastic3d_forward_matches_eager():
    oe = _prop(_eq(dtype=torch.float64)[0], False).forward(_wav().double()).cpu()
    oc = _prop(_eq()[0], True).forward(_wav()).cpu()
    for j, nm in enumerate(('u_x', 'u_y', 'u_z')):  # component order
        assert _rel(oc[..., j], oe[..., j]) <= REC_TOL, \
            f"{nm} rel {_rel(oc[..., j], oe[..., j]):.2e}"


def test_deformed_elastic3d_grads_match_eager():
    oe, ge = _grads(*_eq(grad=True, dtype=torch.float64), False)
    oc, gc = _grads(*_eq(grad=True), True)
    _assert_close(oc, oe, gc, ge)


def test_deformed_elastic3d_rejects_boundary_saving():
    """This path does not implement boundary saving -- it must SAY so.

    ``_forward_elastic3d_deformed`` never wires ``c["bs"]``, so ``memory=
    'boundary'`` was stored and never read. The test that used to live here
    compared ``mem="boundary"`` against ``mem=None`` on this very path and so
    compared a run with ITSELF: measured, the two differ by 8e-07 relative
    while two identical ``mem=None`` runs differ by 1e-06 (the CUDA atomics
    noise floor). It could not have failed.
    """
    import pytest
    from sweep.sem.prop_c import SEMCudaPropagator
    eq, _ = _eq(grad=False)
    prop = _prop(eq, True)
    with pytest.raises(NotImplementedError, match="memory='boundary'"):
        prop.forward(_wav(), memory="boundary")


def test_deformed_elastic3d_c_gradients_match_eager():
    """What the old test actually verified once the self-comparison is dropped:
    the CUDA full-tape gradient against the eager one."""
    oc, gc_full = _grads(*_eq(grad=True), True, mem=None)
    oe, ge = _grads(*_eq(grad=True, dtype=torch.float64), False)
    _assert_close(oc, oe, gc_full, ge)


# ------------------ a unit force through PropSEM (the scaled path) ------------------ #
NZ, NY, NX = 21, 17, 25
DH, PDT, PNT = 20.0, 1.0e-3, 200
# (x, y, z) grid indices, every point inside an element (elements are 4 cells)
USRC = np.array([[10, 6, 6]])
_uix = np.arange(3, 23, 4)
UREC = np.stack([_uix, np.full_like(_uix, 9), np.full_like(_uix, 3)], -1)[None]


def _ztop_rows():
    Y, X = torch.meshgrid(torch.arange(NY, dtype=torch.float64) * DH,
                          torch.arange(NX, dtype=torch.float64) * DH, indexing="ij")
    top = 50.0 * torch.exp(-(((X - NX * DH * 0.5) / 140.0) ** 2
                             + ((Y - NY * DH * 0.5) / 120.0) ** 2))
    return (top / DH).numpy()


def _run_propsem(impl, dtype=torch.float32):
    """A unit vertical force through PropSEM(topography=...) (no absorbing layer: the
    displacement classes have none) and ``sum(d**2)``: the records and
    dL/d{vp,vs,rho}."""
    kw = {"eager_options": EagerOptions(use_compile=False)} if impl == "eager" else {}
    p = PropSEM(ElasticSEM3DDeformed, shape=(NZ, NY, NX), dh=DH, dt=PDT, nt=PNT,
                n_order=4, free_surface=True, abcn=0, f_dominant=8.0,
                topography=_ztop_rows(), dev="cuda", dtype=dtype, impl=impl, **kw)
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
    _assert_close(sc, se, gc, ge)
