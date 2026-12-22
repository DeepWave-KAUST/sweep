"""The 3-D Biot SEM on CUDA (impl='c') against eager, through PropSEM.

BiotVSSEM3DDeformed runs the kernels of ``sem3d/biot3d.cu``: the 2-D Biot step with y,
the flux copies of a node advanced in groups of their number (1 inside an element ...
8 at a corner). Each case compares the thirteen receiver fields and the gradient in
every Biot coefficient, impl='c' in float32, with eager in float64 by the relative L2
error (bounds and measured values at ``REC_TOL`` / ``GRAD_TOL``):

* a layered porous rock, the C-PML on five sides or an open-pore surface, for each
  kind of source (the explosion, a force, a pore-pressure injection, a solid and a
  fluid velocity);
* water over the porous rock (the fluid-solid faces);
* the viscous memory;
* PropSEM's defaults (an explosion, v_x, v_y and v_z recorded) with a unit wavelet and
  ``sum(d**2)``, where the moduli gradients are 1e-40 to 4e-38 per pascal: a core that
  flushed float32 subnormals to zero put them off by 100% (H, mu) to 1.2e4% (M) before
  PropSEM scaled its backward by a power of two (``sweep.sem.backward_scale``);
* receivers on element faces, edges and a corner, where the flux and the stresses of
  the elements jump;
* the checkpointed adjoint against the save-all.

A cosine bound cannot stand in for these: cos >= 1 - 1e-4 admits a 1.4% error
orthogonal to the reference. That was this file's bound, against eager float32 and
only with the wavelet at 1e10 and the misfit scaled by the records' peaks, where the
flush to zero did not reach the gradients.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from sweep.equations.biot import biot_from_rock
from sweep.equations.biot_params import biot_fluid
from sweep.propagator import Ckpt, EagerOptions, Full
from sweep.sem import BiotVSSEM3DDeformed, PropSEM
from sweep.sem.prop_c import sem_c_available

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and sem_c_available()),
    reason="needs CUDA + compiled sweep._C SEM binding")

NO = 4
SHAPE, DH, DT, NT, F0 = (17, 17, 21), 10.0, 5e-4, 200, 20.0
RECV = ["vx", "vy", "vz", "p", "qx", "qy", "qz", "sxx", "syy", "szz", "sxy", "sxz", "syz"]
# Every point inside an element (elements are 4 cells; model indices (x, y, z), the pads
# are whole elements), off the source's symmetry planes so that no component is a
# structural zero. A receiver on a face records the stress and flux copies of one element,
# the one at larger x, y and z in either dtype: EDGE_REC below.
SRC = (9, 7, 7)
REC = np.stack([np.arange(3, 18, 3) + 0.5, np.full(5, 11.0), np.full(5, 11.5)], 1)

# Bounds on the relative L2 error of impl='c' (float32) against eager float64, about 3x
# the largest of five c runs (they are not bit-reproducible: the assembly adds
# atomically), measured on an A100 80GB PCIe; eager float32 against float64 -- the
# float32 floor -- in brackets:
#
#   records                                  7.8e-6 (7.0e-6)
#     with the pore-pressure injection       7.6e-5 (7.3e-5), on an RTX 6000 Ada 1.1e-4
#                                            (1.1e-4)
#     on element faces (EDGE_REC)            1.8e-5 (1.7e-5), q_y
#   gradients but M                          8.4e-6 (7.6e-6)
#     on element faces, M included           1.2e-5 (9.1e-6), m
#   gradient in M                            5.3e-5 (5.1e-5)
#   unit wavelet: records                    3.6e-6 (3.3e-6)
#     gradients in H, mu, rho, rho_f, m, b   7.4e-6 (6.5e-6)
#     gradient in C                          1.7e-5 (1.6e-5)
#     gradient in M                          1.9e-4 (1.8e-4)
#
# M's error is eager float32's at every amplitude from 1e-2 to 1e15. With the unit wavelet
# the exact gradients in H, mu, C and M are below FLT_MIN (M's peak 9.2e-41), so float32
# holds them as subnormals with fewer digits: C and M lose them the same way in eager.
#
# Before PropSEM scaled its backward by a power of two, on a core that flushed float32
# subnormals to zero, the unit wavelet's gradients were off by 1.0 (H, mu), 15 (C), 1.2e2
# (M) and 0.29 (rho_f), eager float32 by 3.1e-3 at most. The other cases were within
# these bounds, but for m and b (up to 2.9e-4 and 1.0e-4): the drag's matrix exponential
# lost accuracy in its backward as the cotangent grew, in float64 as well.
REC_TOL, REC_TOL_INJECTION, REC_TOL_EDGE = 2.5e-5, 3.5e-4, 4e-5
GRAD_TOL = 3e-5
GRAD_TOL_PER_MODEL = {"M": 1.5e-4}
GRAD_TOL_PER_MODEL_UNIT = {"C": 5e-5, "M": 5e-4}


def _rock(shape=SHAPE, kappa=1e-10):
    nz = shape[0]
    z = torch.arange(nz, dtype=torch.float32).view(-1, 1, 1).expand(shape)
    deep = (z > nz // 2).float()
    rock = dict(k_s=36e9, rho_s=2650.0, k_f=2.25e9, rho_f=1000.0, eta=1e-3,
                k_d=8e9 + 6e9 * deep, mu=6e9 + 5e9 * deep, phi=0.25 - 0.1 * deep,
                kappa=kappa, tortuosity=2.0)
    return [torch.as_tensor(c, dtype=torch.float32).expand(shape).contiguous()
            for c in biot_from_rock(**rock)]


def _ricker(nt, dt, f0):
    t = np.arange(nt) * dt - 1.2 / f0
    a = (np.pi * f0 * t) ** 2
    return torch.tensor((1 - 2 * a) * np.exp(-a), dtype=torch.float32)


def _cos(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0.0 or nb == 0.0:
        return 1.0 if na == nb else 0.0
    return float((a / na) @ (b / nb))


def _rel(a, b):
    """Relative L2 error of ``a`` against the reference ``b``, in float64; 0 when both
    are zero, inf when only the reference is."""
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    nb = np.linalg.norm(b)
    if nb == 0.0:
        return 0.0 if np.linalg.norm(a) == 0.0 else float("inf")
    return float(np.linalg.norm(a - b) / nb)


def _prop(impl, *, free_surface=False, memory=None, equation_options=None, src_type=None,
          dtype=torch.float32, recv=RECV):
    kw = {} if memory is None else {"memory": memory}
    if equation_options:
        kw["equation_options"] = equation_options
    if impl == "eager":                      # the float64 reference: no compile
        kw["eager_options"] = EagerOptions(use_compile=False)
    return PropSEM(BiotVSSEM3DDeformed, shape=SHAPE, dh=DH, dt=DT, nt=NT, n_order=NO,
                   f_dominant=F0, free_surface=free_surface, abcn=2 * NO, dev="cuda",
                   dtype=dtype, impl=impl, source_type=src_type, receiver_type=recv, **kw)


def _run(impl, models, src_type, src=SRC, *, dtype=torch.float32, amp=1e10, scale=None,
         misfit="weighted", recv=RECV, rec=REC, **kw):
    """Records, ``{model: gradient}`` and the misfit's scale of one run.
    ``misfit="weighted"`` weighs every field by ``1 / scale`` (its peak in the run, or the
    ``scale`` given -- the reference's, so that both runs differentiate the same
    function); ``"l2"`` is ``sum(s**2)``. ``recv=None`` records PropSEM's default
    fields."""
    p = _prop(impl, src_type=src_type, dtype=dtype, recv=recv, **kw)
    assert p.impl == impl
    ms = [t.to(dtype).clone().cuda().requires_grad_(True) for t in models]
    s = p((amp * _ricker(NT, DT, F0)).to(dtype).cuda(), np.array([list(src)]), rec[None],
          models=ms)
    if misfit == "l2":
        s.square().sum().backward()
    else:
        # a per-field scale, so that every field weighs in the misfit
        if scale is None:
            scale = s.detach().abs().amax(dim=(0, 1, 2), keepdim=True).clamp_min(1e-30)
        W = torch.linspace(0.5, 1.5, s.numel(), device=s.device).reshape(s.shape)
        (W * s / scale.to(s)).sum().backward()
    return s.detach().cpu(), dict(zip(p.model_names, (t.grad.cpu() for t in ms))), scale


def _errors(models, **kw):
    """impl='c' (float32) against eager float64: the relative L2 error of each receiver
    field and of the gradient in each model."""
    s64, g64, scale = _run("eager", models, dtype=torch.float64, **kw)
    s32, g32, _ = _run("c", models, scale=scale, **kw)
    names = kw.get("recv", RECV) or [f"field {j}" for j in range(s64.shape[-1])]
    rec = {nm: _rel(s32[..., j], s64[..., j]) for j, nm in enumerate(names)}
    return rec, {nm: _rel(g32[nm], g64[nm]) for nm in g64}


def _check(models, rec_tol=REC_TOL, grad_tol=GRAD_TOL_PER_MODEL, **kw):
    """Every record and every model's gradient within the bounds above (``grad_tol``
    per model, ``GRAD_TOL`` for the rest)."""
    rec, grad = _errors(models, **kw)
    for nm, e in rec.items():
        assert e <= rec_tol, f"record {nm}: rel {e:.2e} > {rec_tol:.1e}"
    for nm, e in grad.items():
        tol = grad_tol.get(nm, GRAD_TOL)
        assert e <= tol, f"grad {nm}: rel {e:.2e} > {tol:.1e} (all: " + \
            ", ".join(f"{k} {x:.1e}" for k, x in grad.items()) + ")"


@pytest.mark.parametrize("src_type", [["sxx", "syy", "szz"], ["fz"], ["p"], ["vx"], ["qz"]],
                         ids=["explosion", "force", "injection", "solid-velocity",
                              "fluid-velocity"])
@pytest.mark.parametrize("free_surface", [False, True], ids=["cpml", "open-pore"])
def test_porous_rock_matches_eager(src_type, free_surface):
    tol = {"rec_tol": REC_TOL_INJECTION} if src_type == ["p"] else {}
    _check(_rock(), src_type=src_type, free_surface=free_surface, memory=Full(), **tol)


def _layered(mesh, tops, media):
    """GLL-native coefficients, each element wholly one medium (mesh depths)."""
    zc = mesh.z_e.mean((1, 2, 3))
    k = torch.bucketize(zc, torch.tensor(tops[1:], dtype=zc.dtype, device=zc.device))
    E, n = mesh.n_elements, mesh.ngll
    return [torch.stack([torch.as_tensor(float(m[i])) for m in media]).to(zc.device)[k]
            .view(E, 1, 1, 1).expand(E, n, n, n).to(torch.float32).contiguous()
            for i in range(len(media[0]))]


def test_water_over_porous_rock_matches_eager():
    mesh = _prop("eager", free_surface=True, src_type=["p"]).mesh
    poro = biot_from_rock(k_s=36e9, rho_s=2650.0, k_f=2.25e9, rho_f=1000.0, eta=1e-3,
                          k_d=8e9, mu=6e9, phi=0.25, kappa=1e-10, tortuosity=2.0)
    water = biot_fluid(2.25e9, 1000.0)
    models = _layered(mesh, [0.0, 80.0], [water, poro])
    _check(models, src_type=["p"], src=(9, 7, 5), free_surface=True, memory=Full())


#: receivers (x, y, z) on an element face across z, y and x, on the edges where two of them
#: meet, at a corner -- off the source's symmetry planes x = 9, y = 7
EDGE_REC = np.array([[5, 10, 12], [14, 6, 12], [5, 8, 10], [14, 12, 6], [12, 10, 10],
                     [4, 6, 14], [12, 8, 10], [12, 10, 12], [5, 8, 12], [12, 8, 12]],
                    dtype=float)


def test_receivers_on_element_faces_match_eager_float64():
    """A receiver on an element face, edge or corner records the flux and the stresses of
    the element it is located in, and these jump across the face. The locator chose that
    element by the mesh dtype's round-off -- the float32 and the float64 mesh took
    opposite sides of every y face -- so c (float32) and eager float32 read other
    elements than eager float64: q_y 0.77 off, s_yz 0.13, s_xy 5.8e-2, the gradients 0.28
    to 1.3 (A100, before the fix). Both take the element at larger x, y and z now
    (test_sem_point_locator_batch). GRAD_TOL bounds every gradient here, M's too."""
    _check(_rock(), src_type=["sxx", "syy", "szz"], memory=Full(), rec=EDGE_REC,
           rec_tol=REC_TOL_EDGE, grad_tol={})


def test_viscous_memory_matches_eager():
    _check(_rock(), src_type=["sxx", "syy", "szz"], memory=Full(),
           equation_options={"viscous_q": (5.0, 20.0)})


def test_unit_wavelet_matches_float64():
    """PropSEM's defaults -- an explosion, v_x, v_y and v_z recorded, an open-pore
    surface -- with a unit wavelet and ``sum(d**2)``: the moduli gradients are 1e-40 to
    4e-38 per pascal, and their per-step increments lie below FLT_MIN unless PropSEM
    scales the backward by a power of two; the comment at the bounds above gives the
    errors on a core that flushed them to zero, without the scaling."""
    rec = np.stack([np.arange(3, 18, 3) + 0.5, np.full(5, 11.0), np.full(5, 3.0)], 1)
    _check(_rock(), src_type=None, recv=None, rec=rec, free_surface=True, amp=1.0,
           misfit="l2", memory=Full(), grad_tol=GRAD_TOL_PER_MODEL_UNIT)


def test_checkpointed_adjoint_is_the_save_all():
    s_full, g_full, _ = _run("c", _rock(), ["sxx", "syy", "szz"], memory=Full())
    s_ck, g_ck, _ = _run("c", _rock(), ["sxx", "syy", "szz"], memory=Ckpt(chunks=30))
    assert _cos(s_ck, s_full) >= 1 - 1e-6
    for k in g_full:
        if float(g_full[k].abs().max()) == 0.0:
            continue
        assert _cos(g_ck[k], g_full[k]) >= 1 - 1e-6, k
