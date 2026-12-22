"""3-D velocity-stress elastic on a DEFORMED Hex27 mesh, impl='c' vs eager.

ElasticVSSEM3DDeformed: topography with a natural free surface on top and the
simple C-PML on the other five sides (or bare). The interior is also sheared in
x and y, so all nine inv_J streams are non-zero and a transposed metric index
cannot hide behind a zero cross term (a topography-only mesh leaves six of them
at zero).

impl='c' in float32 against eager full-tape autograd in float64, by the relative L2
error of the records and of every model's gradient (bounds and measured values at
``REC_TOL`` / ``GRAD_TOL``):

* seis_vx/vy/vz and dL/d{vp,vs,rho}, bare and with the C-PML;
* a record long enough to go through the C-PML and back;
* PropSEM(topography=..., impl='c') takes the CUDA path;
* a unit force and a unit explosion through PropSEM with ``sum(d**2)``, whose gradient
  increments lie below FLT_MIN unless PropSEM runs the backward at a power of two
  (``sweep.sem.backward_scale``); a core that flushed float32 subnormals to zero lost
  them.

A flat Hex27 reproduces the Hex8 CUDA path (ElasticVSSEM3D), records and gradients,
to fp32 round-off (both impl='c').
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from sweep.propagator import EagerOptions
from sweep.sem import PropSEM, SEMPropagator
from sweep.sem.cpml.elastic_vs3d import build_simple_elastic_cpml_3d
from sweep.sem.equations.elastic_vs3d import ElasticVSSEM3D
from sweep.sem.equations.elastic_vs3d_deformed import ElasticVSSEM3DDeformed
from sweep.sem.mesh.hex8 import build_hex8_mesh
from sweep.sem.mesh.hex27 import (_pack_control, build_axis_aligned_hex27,
                                  hex27_from_control_nodes)
from sweep.sem.prop_c import SEMCudaPropagator, sem_c_available

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and sem_c_available()),
    reason="needs CUDA + compiled sweep._C SEM binding")

NEX, NEY, NEZ = 7, 6, 6
XMAX, YMAX, ZMAX = 700.0, 600.0, 600.0
DT, NT, F0, TSH = 4e-4, 180, 16.0, 0.07
# Every point sits at a column centre: the Hex27 locator takes the column from
# x/dx_e, y/dy_e (uniform columns), and the interior shear below moves a column
# by at most 22 m, well inside its 100 m width.
SRC = (350.0, 250.0, 250.0)
REC = [(x, y, 170.0) for y in (150.0, 350.0)
       for x in (150.0, 250.0, 350.0, 450.0, 550.0)]
PAYLOAD = (1.0e6, 0.7e6, 0.5e6)
SIDES = ("left", "right", "front", "back", "bottom")

# Bounds on the relative L2 error of impl='c' (float32) against eager float64, about 3x
# the largest of five c runs (they are not bit-reproducible: the assembly adds
# atomically), measured on an A100 80GB PCIe; eager float32 against float64 -- the
# float32 floor -- in brackets:
#
#   records                       2.1e-6 (2.2e-6)
#   records, PropSEM's v_y        1.3e-5 (1.3e-5): source and receivers lie near the
#                                 symmetry plane of the topography, v_y is 1/160 of v_z
#   gradients, SEMCudaPropagator  1.9e-6 (2.0e-6)
#   gradients, PropSEM            4.9e-6 (4.0e-6)
#   gradients, unit wavelets      4.1e-6 (3.8e-6)
#
# Before PropSEM scaled its backward by a power of two, on a core that flushed float32
# subnormals to zero, the unit wavelets' gradients were at 1.2e-4 / 1.8e-5 / 2.5e-5 (vp /
# vs / rho, the force) and 1.0 / 1.0 / 0.95 (the explosion); eager float32 was at its
# floor for the force and at 2.6e-5 to 3.0e-5 for the explosion.
REC_TOL = 7e-6
REC_TOL_PROPSEM = 5e-5
GRAD_TOL = 1.5e-5


def _curved_mesh(dtype=torch.float32):
    """Gaussian valley on top, graded columns, plus an interior x/y shear that
    vanishes on every outer face (the C-PML sides stay planar)."""
    nc = lambda ne: 2 * ne + 1
    d = torch.float64
    x = torch.linspace(0.0, XMAX, nc(NEX), dtype=d)
    y = torch.linspace(0.0, YMAX, nc(NEY), dtype=d)
    f = torch.linspace(0.0, 1.0, nc(NEZ), dtype=d)
    F, Y, X = torch.meshgrid(f, y, x, indexing="ij")
    top = 60.0 * torch.exp(-(((X - XMAX * 0.5) / 170.0) ** 2
                             + ((Y - YMAX * 0.5) / 150.0) ** 2))
    Z = top + F * (ZMAX - top)
    bump = (torch.sin(np.pi * X / XMAX) * torch.sin(np.pi * Y / YMAX)
            * torch.sin(np.pi * F))
    Xs = X + 22.0 * bump * torch.cos(2 * np.pi * Y / YMAX)
    Ys = Y + 18.0 * bump * torch.sin(2 * np.pi * X / XMAX)
    ctl = _pack_control(Xs.contiguous(), Ys.contiguous(), Z.contiguous(),
                        NEZ, NEY, NEX)
    return hex27_from_control_nodes(ctl, NEX, NEY, NEZ, n_order=4, dtype=dtype)


def _models(m, grad, dtype=None):
    """vp, vs, rho on the nodes of ``m`` (float32), in ``dtype`` (``m``'s if None)."""
    dtype = dtype or m.x_e.dtype
    vp, vs, rho = (t.to(torch.float32).to(dtype).contiguous() for t in (
        2400.0 + 300.0 * (m.z_e / ZMAX), 1200.0 + 200.0 * (m.x_e / XMAX),
        2000.0 + 150.0 * (m.y_e / YMAX)))
    if grad:
        vp, vs, rho = (vp.requires_grad_(True), vs.requires_grad_(True),
                       rho.requires_grad_(True))
    return vp, vs, rho


def _eq(cls, m, cpml, grad=False, m32=None):
    """The equation on mesh ``m``, in its dtype, with the models of ``m32`` (the float32
    mesh; ``m`` itself if None) cast, so that a float64 reference runs the same model."""
    vp, vs, rho = _models(m if m32 is None else m32, grad, m.x_e.dtype)
    kw = {}
    if cpml:
        kw["cpml"] = build_simple_elastic_cpml_3d(
            m, dt=DT, sides=SIDES, pml_thickness_elements=2,
            c_max=2700.0, f_dominant=F0)
    return cls.build(m, vp, vs, rho, **kw), (vp, vs, rho)


def _wav(nt=NT):
    t = np.arange(nt) * DT
    a = (np.pi * F0 * (t - TSH)) ** 2
    return torch.tensor((1 - 2 * a) * np.exp(-a), dtype=torch.float32)


def _rel(a, b):
    """Relative L2 error of ``a`` against the reference ``b``, in float64."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _assert_close(oc, oe, gc, ge, names=("vp", "vs", "rho"), rec_tol=None):
    """Records per component, then every model's gradient."""
    rec_tol = REC_TOL if rec_tol is None else rec_tol
    for j in range(oe.shape[-1]):
        assert _rel(oc[..., j], oe[..., j]) <= rec_tol, \
            f"record {j} rel {_rel(oc[..., j], oe[..., j]):.2e}"
    errs = {nm: _rel(c, e) for nm, c, e in zip(names, gc, ge)}
    for nm, err in errs.items():
        assert err <= GRAD_TOL, f"grad {nm}: rel {err:.2e} > {GRAD_TOL:.1e} (all: " + \
            ", ".join(f"{k} {x:.1e}" for k, x in errs.items()) + ")"


def _prop(eq, use_cuda, nt=NT, src=SRC):
    return (SEMCudaPropagator if use_cuda else SEMPropagator).build(
        eq, dt=DT, nt=nt, source_xz=[src], receiver_xz=REC,
        source_kinds=["force"], source_payloads=[PAYLOAD], pml_guard="off")


def _weighted_loss(o):
    loss = 0.0
    for j in range(o.shape[-1]):                 # every component
        s = o[..., j].T
        W = torch.linspace(0.4 + 0.1 * j, 1.6 - 0.1 * j, s.numel(),
                           device=s.device).reshape(s.shape)
        loss = loss + (W * s).sum()
    return loss


def test_the_mesh_exercises_every_metric_stream():
    """Guard against a vacuous comparison: each of the nine inv_J streams must
    carry a non-trivial share of the diagonal's size somewhere."""
    J = _curved_mesh().inv_J
    diag = float(J[..., 0, 0].abs().max())
    for a in range(3):
        for j in range(3):
            assert float(J[..., a, j].abs().max()) > 0.02 * diag, (a, j)


def _run_low(use_cuda, dtype, cpml=True, nt=NT, src=SRC, misfit="weighted"):
    """Records and dL/d{vp,vs,rho} of the low-level propagator on the curved mesh in
    ``dtype``."""
    eq, ms = _eq(ElasticVSSEM3DDeformed, _curved_mesh(dtype), cpml, grad=True,
                 m32=_curved_mesh())
    o = _prop(eq, use_cuda, nt=nt, src=src).forward(_wav(nt).to(dtype))
    (_weighted_loss(o) if misfit == "weighted" else o.square().sum()).backward()
    return o.detach().cpu(), [t.grad.cpu() for t in ms]


@pytest.mark.parametrize("cpml", [False, True], ids=["bare", "cpml"])
def test_forward_matches_eager(cpml):
    eq64, _ = _eq(ElasticVSSEM3DDeformed, _curved_mesh(torch.float64), cpml,
                  m32=_curved_mesh())
    eq, _ = _eq(ElasticVSSEM3DDeformed, _curved_mesh(), cpml)
    oe = _prop(eq64, False).forward(_wav().double()).cpu()
    oc = _prop(eq, True).forward(_wav()).cpu()
    for j, nm in enumerate(("v_x", "v_y", "v_z")):
        assert _rel(oc[..., j], oe[..., j]) <= REC_TOL, \
            f"{nm} rel {_rel(oc[..., j], oe[..., j]):.2e}"


@pytest.mark.parametrize("cpml", [False, True], ids=["bare", "cpml"])
def test_grads_match_eager(cpml):
    oe, ge = _run_low(False, torch.float64, cpml)
    oc, gc = _run_low(True, torch.float32, cpml)
    _assert_close(oc, oe, gc, ge)


def test_cpml_matches_eager_in_the_layer():
    """The C-PML terms on the curved mesh: a source next to the bottom layer and
    a record long enough to go through it and come back (the tests above end
    before the wave reaches the layer). Relative L2, records and every
    gradient."""
    kw = dict(nt=450, src=(350.0, 250.0, ZMAX - 260.0), misfit="l2")
    oe, ge = _run_low(False, torch.float64, **kw)
    oc, gc = _run_low(True, torch.float32, **kw)
    _assert_close(oc, oe, gc, ge)


def test_flat_hex27_matches_the_hex8_cuda_path():
    """Same global node set, same C-PML profile: the deformed kernels on an
    axis-aligned Hex27 against the Hex8 kernels, both on CUDA. The zero cross
    terms still enter the sums, so this is fp32 round-off, not bitwise."""
    h8 = build_hex8_mesh(NEX, NEY, NEZ, XMAX, YMAX, ZMAX, n_order=4,
                         dtype=torch.float32)
    h27 = build_axis_aligned_hex27(NEX, NEY, NEZ, XMAX, YMAX, ZMAX, n_order=4,
                                   dtype=torch.float32)
    assert torch.equal(h8.ibool, h27.ibool)

    def run(cls, m):
        eq, (vp, vs, rho) = _eq(cls, m, True, grad=True)
        o = _prop(eq, True).forward(_wav())
        _weighted_loss(o).backward()
        return o.detach().cpu(), vp.grad.cpu(), vs.grad.cpu(), rho.grad.cpu()
    o8, *g8 = run(ElasticVSSEM3D, h8)
    o27, *g27 = run(ElasticVSSEM3DDeformed, h27)
    assert _rel(o27, o8) < 1e-5, f"record rel {_rel(o27, o8):.2e}"
    for name, a, b in zip(("vp", "vs", "rho"), g8, g27):
        assert _rel(b, a) < 1e-4, f"grad {name} rel {_rel(b, a):.2e}"


# ------------------------ PropSEM(topography=...) -------------------------- #
NZ, NY, NX = 21, 17, 25
DH, PDT, PNT, AB = 20.0, 1.0e-3, 200, 3
PSRC = np.array([[12, 8, 4]], dtype=np.int64)
_rix = np.arange(4, NX - 4, 2)
PREC = np.stack([_rix, np.full_like(_rix, 8), np.full_like(_rix, 5)], -1)[None]


def _ztop_rows():
    Y, X = torch.meshgrid(torch.arange(NY, dtype=torch.float64) * DH,
                          torch.arange(NX, dtype=torch.float64) * DH,
                          indexing="ij")
    top = 50.0 * torch.exp(-(((X - NX * DH * 0.5) / 140.0) ** 2
                             + ((Y - NY * DH * 0.5) / 120.0) ** 2))
    return (top / DH).numpy()


def _run_propsem(impl, dtype=torch.float32, amp=1e10, source_type=None, src=PSRC,
                 rec=PREC, misfit="weighted"):
    kw = {} if source_type is None else {"source_type": source_type}
    if impl == "eager":                  # the float64 reference: no compile
        kw["eager_options"] = EagerOptions(use_compile=False)
    p = PropSEM(ElasticVSSEM3DDeformed, shape=(NZ, NY, NX), dh=DH, dt=PDT,
                nt=PNT, n_order=4, free_surface=True, abcn=AB * 4,
                f_dominant=8.0, topography=_ztop_rows(), dev="cuda",
                dtype=dtype, impl=impl, **kw)
    assert p.impl == impl
    z = torch.arange(NZ, dtype=torch.float32)[:, None, None]
    x = torch.arange(NX, dtype=torch.float32)[None, None, :]
    shape = (NZ, NY, NX)
    vp = (2200.0 + 15.0 * z + 120.0 * torch.sin(x / 7.0)).expand(shape)
    vs = (vp / 1.8)
    rho = torch.full(shape, 2100.0)
    ms = [t.to(dtype).contiguous().cuda().requires_grad_(True) for t in (vp, vs, rho)]
    t = np.arange(PNT) * PDT
    a = (np.pi * 8.0 * (t - 0.15)) ** 2
    wav = torch.tensor(amp * (1 - 2 * a) * np.exp(-a), dtype=torch.float32).to(
        device="cuda", dtype=dtype)
    s = p(wav, src, rec, models=ms)
    if misfit == "l2":
        s.square().sum().backward()
    else:
        W = torch.linspace(0.4, 1.6, s.numel(), device=s.device).reshape(s.shape)
        (W * s).sum().backward()
    return s.detach().cpu().numpy(), [m.grad.cpu().numpy() for m in ms]


def test_propsem_topography_takes_the_cuda_path():
    se, ge = _run_propsem("eager", torch.float64)
    sc, gc = _run_propsem("c")
    _assert_close(sc, se, gc, ge, rec_tol=REC_TOL_PROPSEM)


# every point inside an element (elements are 4 cells, the pads whole elements)
USRC = np.array([[10, 6, 6]])
_uix = np.arange(3, 23, 4)
UREC = np.stack([_uix, np.full_like(_uix, 9), np.full_like(_uix, 3)], -1)[None]


@pytest.mark.parametrize("source_type", [None, ["sxx", "syy", "szz"]],
                         ids=["force", "explosion"])
def test_unit_wavelet_matches_float64(source_type):
    """A unit vertical force and a unit explosion with ``sum(d**2)``: the gradient
    increments are below FLT_MIN unless PropSEM scales the backward by a power of two;
    the comment at the bounds gives the errors on a core that flushed them to zero,
    without the scaling."""
    kw = dict(amp=1.0, source_type=source_type, src=USRC, rec=UREC, misfit="l2")
    se, ge = _run_propsem("eager", torch.float64, **kw)
    sc, gc = _run_propsem("c", **kw)
    _assert_close(sc, se, gc, ge)
