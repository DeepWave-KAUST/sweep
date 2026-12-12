"""VTI / TTI media on the 3-D SEM, impl='c' vs eager.

ElasticVTISEM3D, ElasticTTISEM3D and their Hex27 versions run the velocity-stress
kernels with the Voigt stiffnesses (nine for VTI, 21 for TTI) in place of the
Lame set; the kernels return the stiffness gradients and autograd takes them on
to the Thomsen parameters through the class's ``thomsen_to_cij3d``.

impl='c' in float32 against eager full-tape autograd in float64, by the relative L2
error of the records and of the gradient in every model (``vp, vs, rho, epsilon, delta,
gamma`` and, for TTI, the tilt ``theta`` and azimuth ``phi``; bounds and measured values
at ``REC_TOL`` / ``GRAD_TOL``):

* Hex8 with the C-PML, and a curved Hex27 (a topography and an interior shear, so
  that all nine metric terms are non-zero) with the C-PML;
* a record long enough to go through the C-PML and back, TTI on the curved Hex27;
* PropSEM(topography=..., impl='c') takes the CUDA path for the TTI class;
* a unit force and a unit explosion through PropSEM with ``sum(d**2)``, whose gradient
  increments lie below FLT_MIN unless PropSEM runs the backward at a power of two
  (``sweep.sem.backward_scale``); a core that flushed float32 subnormals to zero lost
  them.

A TTI medium without anisotropy runs the isotropic kernels' numbers (a check of the
Voigt order and of the stress-row mapping against an independent path; both impl='c').
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from sweep.propagator import EagerOptions
from sweep.sem import PropSEM, SEMPropagator
from sweep.sem.cpml.elastic_vs3d import build_simple_elastic_cpml_3d
from sweep.sem.equations.elastic_tti_vs3d import (ElasticTTISEM3D, ElasticTTISEM3DDeformed,
                                                  ElasticVTISEM3D, ElasticVTISEM3DDeformed)
from sweep.sem.equations.elastic_vs3d_deformed import ElasticVSSEM3DDeformed
from sweep.sem.mesh.hex8 import build_hex8_mesh
from sweep.sem.mesh.hex27 import _pack_control, hex27_from_control_nodes
from sweep.sem.prop_c import SEMCudaPropagator, sem_c_available

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and sem_c_available()),
    reason="needs CUDA + compiled sweep._C SEM binding")

NEX, NEY, NEZ = 7, 6, 6
XMAX, YMAX, ZMAX = 700.0, 600.0, 600.0
DT, NT, F0, TSH = 4e-4, 180, 16.0, 0.07
# every point at a column centre: the Hex27 locator takes the column from x/dx_e,
# y/dy_e, and the interior shear moves a column by at most 22 m
SRC = (350.0, 250.0, 250.0)
REC = [(x, y, 170.0) for y in (150.0, 350.0)
       for x in (150.0, 250.0, 350.0, 450.0, 550.0)]
PAYLOAD = (1.0e6, 0.7e6, 0.5e6)
SIDES = ("left", "right", "front", "back", "bottom")
VTI_MODELS = ("vp", "vs", "rho", "epsilon", "delta", "gamma")
TTI_MODELS = VTI_MODELS + ("theta", "phi")

# Bounds on the relative L2 error of impl='c' (float32) against eager float64, about 3x
# the largest of five c runs (they are not bit-reproducible: the assembly adds
# atomically), measured on an A100 80GB PCIe; eager float32 against float64 -- the
# float32 floor -- in brackets:
#
#   records                       2.1e-6 (1.6e-6)
#   gradients, SEMCudaPropagator  3.3e-6 (3.1e-6)
#   gradients, PropSEM            4.7e-6 (4.3e-6)
#   gradients, unit wavelets      4.4e-6 (4.2e-6)
#
# Before PropSEM scaled its backward by a power of two, on a core that flushed float32
# subnormals to zero, the unit wavelets' gradients were at 1.0e-2 / 6.5e-4 / 1.1e-3 /
# 1.7e-4 / 3.1e-3 / 1.1e-4 / 8.0e-5 / 1.3e-4 (vp / vs / rho / epsilon / delta / gamma /
# theta / phi, the force) and 1.0 in all but rho (0.97; the explosion). Eager float32 was
# as far off in vp / vs / rho / delta (1.0e-2 / 6.5e-4 / 1.1e-3 / 3.1e-3 for the force,
# 0.63 / 0.41 / 0.56 / 1.0 for the explosion): the backward of c13 = sqrt(...) - c44 in
# the Thomsen-to-stiffness map divides the stiffness cotangents, ~1e-33 per pascal, by
# ~1e10 into subnormal numbers.
REC_TOL = 6e-6
GRAD_TOL = 1.5e-5


def _hex8(dtype=torch.float32):
    return build_hex8_mesh(NEX, NEY, NEZ, XMAX, YMAX, ZMAX, n_order=4, dtype=dtype)


def _curved(dtype=torch.float32):
    """Gaussian valley on top, graded columns, and an interior x/y shear that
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


def _models(m, names, aniso=True):
    x, y, z = m.x_e / XMAX, m.y_e / YMAX, m.z_e / ZMAX
    a = 1.0 if aniso else 0.0
    v = {"vp": 2400.0 + 300.0 * z, "vs": 1250.0 + 150.0 * x, "rho": 2000.0 + 150.0 * y,
         "epsilon": a * (0.2 + 0.05 * torch.sin(3.0 * x)), "delta": a * (0.1 + 0.03 * x),
         "gamma": a * (0.15 + 0.03 * y), "theta": 0.5 + 0.1 * z, "phi": 0.7 + 0.2 * x}
    return [v[n].to(torch.float32).contiguous() for n in names]


def _cpml(m):
    return build_simple_elastic_cpml_3d(m, dt=DT, sides=SIDES, pml_thickness_elements=2,
                                        c_max=3300.0, f_dominant=F0)


def _eq(cls, m, grad=False, aniso=True, m32=None):
    """The equation on mesh ``m``, in its dtype, with the models of ``m32`` (the float32
    mesh; ``m`` itself if None) cast, so that a float64 reference runs the same model."""
    names = TTI_MODELS if issubclass(cls, ElasticTTISEM3D) and not issubclass(
        cls, ElasticVTISEM3D) else VTI_MODELS
    ms = [t.to(m.x_e.dtype) for t in _models(m if m32 is None else m32, names, aniso)]
    if grad:
        ms = [t.requires_grad_(True) for t in ms]
    return cls.build(m, *ms, cpml=_cpml(m)), dict(zip(names, ms))


def _wav(nt=NT):
    t = np.arange(nt) * DT
    a = (np.pi * F0 * (t - TSH)) ** 2
    return torch.tensor((1 - 2 * a) * np.exp(-a), dtype=torch.float32)


def _rel(a, b):
    """Relative L2 error of ``a`` against the reference ``b``, in float64."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _assert_close(oc, oe, gc, ge):
    """Records per component, then every model's gradient (``{name: array}``)."""
    for j in range(oe.shape[-1]):
        assert _rel(oc[..., j], oe[..., j]) <= REC_TOL, \
            f"record {j} rel {_rel(oc[..., j], oe[..., j]):.2e}"
    errs = {nm: _rel(gc[nm], ge[nm]) for nm in ge}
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


CASES = [(ElasticVTISEM3D, _hex8), (ElasticTTISEM3D, _hex8),
         (ElasticVTISEM3DDeformed, _curved), (ElasticTTISEM3DDeformed, _curved)]


def _run_low(cls, mesh, use_cuda, dtype, nt=NT, src=SRC, misfit="weighted"):
    """Records and model gradients of the low-level propagator on ``mesh(dtype)``."""
    eq, ms = _eq(cls, mesh(dtype), grad=True, m32=mesh())
    o = _prop(eq, use_cuda, nt=nt, src=src).forward(_wav(nt).to(dtype))
    (_weighted_loss(o) if misfit == "weighted" else o.square().sum()).backward()
    return o.detach().cpu(), {k: t.grad.cpu() for k, t in ms.items()}


@pytest.mark.parametrize("cls,mesh", CASES, ids=[c.__name__ for c, _ in CASES])
def test_records_and_gradients_match_eager(cls, mesh):
    oe, ge = _run_low(cls, mesh, False, torch.float64)
    oc, gc = _run_low(cls, mesh, True, torch.float32)
    _assert_close(oc, oe, gc, ge)


def test_tti_cpml_matches_eager_in_the_layer():
    """The C-PML terms with the 21 stiffnesses on the curved mesh: a source next
    to the bottom layer and a record long enough to go through it and come back.
    Relative L2, records and every gradient."""
    kw = dict(nt=450, src=(350.0, 250.0, ZMAX - 260.0), misfit="l2")
    oe, ge = _run_low(ElasticTTISEM3DDeformed, _curved, False, torch.float64, **kw)
    oc, gc = _run_low(ElasticTTISEM3DDeformed, _curved, True, torch.float32, **kw)
    _assert_close(oc, oe, gc, ge)


def test_no_anisotropy_runs_the_isotropic_numbers():
    """epsilon = delta = gamma = 0 with a tilt: the 21-stiffness kernels against the
    Lame-set kernels on the same curved mesh, both on CUDA."""
    m = _curved()
    eq, _ = _eq(ElasticTTISEM3DDeformed, m, aniso=False)
    vp, vs, rho = _models(m, ("vp", "vs", "rho"))
    iso = ElasticVSSEM3DDeformed.build(m, vp, vs, rho, cpml=_cpml(m))
    a = _prop(eq, True).forward(_wav()).cpu()
    b = _prop(iso, True).forward(_wav()).cpu()
    assert _rel(a, b) < 1e-5, f"rel {_rel(a, b):.2e}"


# ------------------------ PropSEM(topography=...) -------------------------- #
NZ, NY, NX = 21, 17, 25
DH, PDT, PNT, AB = 20.0, 8.0e-4, 250, 3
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
    p = PropSEM(ElasticTTISEM3DDeformed, shape=(NZ, NY, NX), dh=DH, dt=PDT,
                nt=PNT, n_order=4, free_surface=True, abcn=AB * 4,
                f_dominant=8.0, topography=_ztop_rows(), dev="cuda",
                dtype=dtype, impl=impl, **kw)
    assert p.impl == impl
    shape = (NZ, NY, NX)
    z = torch.arange(NZ, dtype=torch.float32)[:, None, None].expand(shape)
    x = torch.arange(NX, dtype=torch.float32)[None, None, :].expand(shape)
    vp = 2200.0 + 15.0 * z + 120.0 * torch.sin(x / 7.0)
    vals = (vp, vp / 1.8, torch.full(shape, 2100.0), 0.2 + 0.0 * z, 0.1 + 0.002 * x,
            0.12 + 0.0 * z, 0.4 + 0.01 * z, 0.6 + 0.01 * x)
    ms = [t.to(dtype).contiguous().cuda().requires_grad_(True) for t in vals]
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
    return s.detach().cpu().numpy(), {nm: m.grad.cpu().numpy()
                                      for nm, m in zip(TTI_MODELS, ms)}


def test_propsem_topography_takes_the_cuda_path():
    se, ge = _run_propsem("eager", torch.float64)
    sc, gc = _run_propsem("c")
    _assert_close(sc, se, gc, ge)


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
