"""The 2-D Biot SEM on CUDA (impl='c') against eager, through PropSEM.

BiotVSSEM2DDeformed and BiotAnisoPermSEM2DDeformed run the kernels of
``sem2d/biot2d.cu``: the pore pressure injected and pinned, the strong grad p, the
stress divergence, the flux copies at every node advanced with the drag's exact
step, the frame stress, the weak div q, the fluid-solid interface, the viscous
memory, the C-PML on every derivative. Each case compares the eight receiver fields
and the gradient in every Biot coefficient, impl='c' in float32, with eager in float64
by the relative L2 error (bounds and measured values at ``REC_TOL`` / ``GRAD_TOL``):

* a layered porous rock with a drag fast enough for its exponential to matter, the
  C-PML on three sides, open-pore surface or none, for each kind of source (a
  moment, a force, a pore-pressure injection, a solid and a fluid velocity);
* water over the porous rock over a dry elastic solid (the interfaces);
* the viscous memory, a drag tensor, and the GSLS frame of ViscoBiotVSSEM2DDeformed
  (``Q = 1e9`` there gives BiotVSSEM2DDeformed's records);
* PropSEM's defaults (v_x and v_z recorded) with a unit wavelet and ``sum(d**2)``,
  where the moduli gradients are ~1e-33 per pascal and the C kernels' flush to zero
  put them off by 4e-3 to 0.75 before PropSEM scaled its backward by a power of two
  (``sweep.sem.backward_scale``);
* receivers on element edges and corners, where the flux and the stresses of the
  elements jump;
* the checkpointed adjoint (PropSEM's default here) against the save-all.

A cosine bound cannot stand in for these: cos >= 1 - 1e-4 admits a 1.4% error
orthogonal to the reference. That was this file's bound, against eager float32 and
only with the wavelet at 1e10 and the misfit scaled by the records' peaks, where the
flush to zero does not reach the gradients.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from sweep.equations.biot import biot_from_rock
from sweep.equations.biot_params import biot_elastic, biot_fluid
from sweep.propagator import Ckpt, Full
from sweep.sem import (BiotAnisoPermSEM2DDeformed, BiotVSSEM2DDeformed, PropSEM,
                       ViscoBiotVSSEM2DDeformed)
from sweep.sem.prop_c import sem_c_available

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and sem_c_available()),
    reason="needs CUDA + compiled sweep._C SEM binding")

NO = 4
SHAPE, DH, DT, NT, F0 = (33, 41), 10.0, 5e-4, 360, 12.0
RECV = ["vx", "vz", "p", "qx", "qz", "sxx", "szz", "sxz"]

# Bounds on the relative L2 error of impl='c' (float32) against eager float64, 2 to 4
# times the largest of five c runs (they are not bit-reproducible: the assembly adds
# atomically), measured on an RTX 6000 Ada with the core that keeps denormals; eager
# float32 against float64 -- the float32 floor -- in brackets:
#
#   records                                  9.7e-6  (9.0e-6)
#   records, pore-pressure injection         5.0e-4  (4.3e-4), all eight fields
#   records on element edges (EDGE_REC)      2.4e-5  (2.6e-5), q_x, A100 and Ada
#   gradient in M                            3.8e-4  (2.9e-4)
#   gradient in M, pore-pressure injection   2.4e-3  (2.1e-3)
#   gradient in m                            1.9e-5  (2.1e-5)
#   every other gradient                     1.2e-5  (8.3e-6)
#
# M under the pore-pressure injection is the bound at 2x: over 25 runs of each case c
# spread from 2.3e-4 to 2.4e-3, and eager float32 from 2.8e-4 to 2.1e-3 over three (its
# index_add_ is atomic too). The core that flushed to zero spread the same, 2.4e-4 to
# 1.9e-3 over 25; the other numbers above moved by less than 1e-5 relative between the
# two cores.
#
# Before PropSEM scaled its backward by a power of two, c was off at a unit wavelet
# (test_unit_wavelet_matches_float64) by 4.0e-3 / 5.4e-3 / 3.1e-2 / 0.62 in H / mu / C / M
# (Biot; up to 0.75 in M with the drag tensor) and by 4.0e-2 / 0.12 in Qp / Qs: the
# kernels flushed the increments to zero. The cases at 1e10 were off by up to 2.3e-4 /
# 1.1e-4 in m / b against the float64 of now -- the backward of the drag operators'
# matrix_exp, the less accurate the larger its cotangent -- and passed all the same:
# the unscaled eager float64 they were compared with was off as much.
REC_TOL, REC_TOL_INJECTION, REC_TOL_EDGE = 3e-5, 1.5e-3, 8e-5
GRAD_TOL = 3e-5
GRAD_TOL_PER_MODEL = {"M": 1.5e-3, "m": 6e-5}
GRAD_TOL_M_INJECTION = 5e-3


def _rock(shape=SHAPE, kappa=1e-10):
    nz, nx = shape
    z = torch.arange(nz, dtype=torch.float32)[:, None].expand(nz, nx)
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
    """Cosine of two records, scale-free: the flux of a unit moment is ~1e-16, where an
    absolute guard in the denominator would read as a mismatch."""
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


def _run(impl, models, src_type, *, eq=BiotVSSEM2DDeformed, free_surface=False,
         memory=None, equation_options=None, src=(20, 10), amp=1e10,
         dtype=torch.float32, scale=None, misfit="weighted", recv=RECV, rec_z=22.5,
         rec=None):
    """Records, ``{model: gradient}`` and the misfit's scale of one run.
    ``misfit="weighted"`` weighs every field by ``1 / scale`` (its peak in the run, or the
    ``scale`` given -- the reference's, so that both runs differentiate the same
    function); ``"l2"`` is ``sum(s**2)``. ``recv=None`` records PropSEM's default
    fields. The receivers are eight at depth ``rec_z`` (model cells), or ``rec``."""
    kw = {} if memory is None else {"memory": memory}
    if equation_options:
        kw["equation_options"] = equation_options
    p = PropSEM(eq, shape=SHAPE, dh=DH, dt=DT, nt=NT, n_order=NO, f_dominant=F0,
                free_surface=free_surface, abcn=2 * NO, dev="cuda", dtype=dtype,
                impl=impl, source_type=src_type, receiver_type=recv, **kw)
    assert p.impl == impl
    ms = [t.to(dtype).clone().cuda().requires_grad_(True) for t in models]
    if rec is None:
        # inside an element row (rows are 4 cells), where the bounds above were measured;
        # receivers on edges are test_receivers_on_element_edges_match_eager_float64's
        rec = np.stack([np.arange(6, 36, 4), np.full(8, rec_z)], 1)[None]
    s = p((amp * _ricker(NT, DT, F0)).to(dtype).cuda(), np.array([list(src)]), rec,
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


def _errors(case, **kw):
    """impl='c' (float32) against eager float64: the relative L2 error of each receiver
    field and of the gradient in each model."""
    s64, g64, scale = _run("eager", case, dtype=torch.float64, **kw)
    s32, g32, _ = _run("c", case, scale=scale, **kw)
    names = kw.get("recv", RECV) or [f"field {j}" for j in range(s64.shape[-1])]
    rec = {nm: _rel(s32[..., j], s64[..., j]) for j, nm in enumerate(names)}
    return rec, {nm: _rel(g32[nm], g64[nm]) for nm in g64}


def _check(case, rec_tol=REC_TOL, m_tol=GRAD_TOL_PER_MODEL["M"], **kw):
    """Every record and every model's gradient within the bounds above (``m_tol`` M's)."""
    rec, grad = _errors(case, **kw)
    for nm, e in rec.items():
        assert e <= rec_tol, f"record {nm}: rel {e:.2e} > {rec_tol:.0e}"
    for nm, e in grad.items():
        tol = m_tol if nm == "M" else GRAD_TOL_PER_MODEL.get(nm, GRAD_TOL)
        assert e <= tol, f"grad {nm}: rel {e:.2e} > {tol:.0e} (all: " + \
            ", ".join(f"{k} {x:.1e}" for k, x in grad.items()) + ")"


@pytest.mark.parametrize("src_type", [["sxx", "szz"], ["fz"], ["p"], ["vx"], ["qz"]],
                         ids=["moment", "force", "injection", "solid-velocity",
                              "fluid-velocity"])
@pytest.mark.parametrize("free_surface", [False, True], ids=["cpml", "open-pore"])
def test_porous_rock_matches_eager(src_type, free_surface):
    tol = (dict(rec_tol=REC_TOL_INJECTION, m_tol=GRAD_TOL_M_INJECTION) if src_type == ["p"]
           else {})
    _check(_rock(), src_type=src_type, free_surface=free_surface, memory=Full(), **tol)


def _layered(mesh, tops, media):
    """GLL-native coefficients, each element wholly one medium: ``media[k]`` where the
    element's centre lies between ``tops[k]`` and ``tops[k + 1]`` (mesh depths)."""
    zc = mesh.z_e.mean((1, 2))
    k = torch.bucketize(zc, torch.tensor(tops[1:], dtype=zc.dtype, device=zc.device))
    E, n = mesh.n_elements, mesh.ngll
    return [torch.stack([torch.as_tensor(float(m[i])) for m in media]).to(zc.device)[k]
            .view(E, 1, 1).expand(E, n, n).to(torch.float32).contiguous()
            for i in range(len(media[0]))]


def test_water_over_porous_rock_over_dry_rock_matches_eager():
    """The fluid-solid interface (the water's pressure on the frame, the frame's
    normal velocity in the water's equation) and the sealed porous-dry contact."""
    mesh = PropSEM(BiotVSSEM2DDeformed, shape=SHAPE, dh=DH, dt=DT, nt=NT, n_order=NO,
                   f_dominant=F0, free_surface=True, abcn=2 * NO, dev="cuda",
                   impl="eager").mesh
    poro = biot_from_rock(k_s=36e9, rho_s=2650.0, k_f=2.25e9, rho_f=1000.0, eta=1e-3,
                          k_d=8e9, mu=6e9, phi=0.25, kappa=1e-10, tortuosity=2.0)
    water = biot_fluid(2.25e9, 1000.0)
    dry = biot_elastic(4200.0, 2400.0, 2500.0)
    models = _layered(mesh, [0.0, 80.0, 240.0], [water, poro, dry])
    _check(models, src_type=["p"], src=(20, 4), free_surface=True, memory=Full())


#: receivers on a row edge, on corners, on a column edge (model cells)
EDGE_REC = np.array([[[x, 24] for x in (6, 14, 22, 30)] + [[x, 24] for x in (8, 16, 24, 32)]
                     + [[x, 22] for x in (12, 20, 28)]], dtype=float)


def test_receivers_on_element_edges_match_eager_float64():
    """A receiver on an element edge or corner records the flux and the stresses of the
    element it is located in, and these jump across the edge. The locator chose that
    element by the mesh dtype's round-off, so c (float32) and eager float32 read other
    elements than eager float64: q_z 1.9e-2 off, the stresses 3.9e-4 to 2.8e-3, the
    gradients 0.28 to 0.90 (A100, before the fix). Both take the element below / right
    of the edge now (test_sem_point_locator_batch): over five c runs on an A100 and an
    RTX 6000 Ada the records are within 2.4e-5 (q_x; eager float32 2.6e-5), the gradients
    within 1.0e-5 (m 1.9e-5, M 3.0e-4)."""
    _check(_rock(), src_type=["sxx", "szz"], memory=Full(), rec=EDGE_REC,
           rec_tol=REC_TOL_EDGE)


def test_viscous_memory_matches_eager():
    _check(_rock(), src_type=["sxx", "szz"], memory=Full(),
           equation_options={"viscous_q": (5.0, 12.0)})


def _tensor_drag():
    coef = _rock()
    return coef[:7] + [coef[7], 0.3 * coef[7], 2.0 * coef[7]]


def test_drag_tensor_matches_eager():
    _check(_tensor_drag(), src_type=["sxx", "szz"], eq=BiotAnisoPermSEM2DDeformed,
           memory=Full())


def _q(shape=SHAPE, inf=False):
    nz, nx = shape
    z = torch.arange(nz, dtype=torch.float32)[:, None].expand(nz, nx)
    if inf:              # a grid model of inf interpolates to nan on the GLL nodes
        return [torch.full(shape, 1e9), torch.full(shape, 1e9)]
    return [(30.0 + 1.0 * z).contiguous(), (20.0 + 0.6 * z).contiguous()]


def test_gsls_frame_matches_eager():
    _check(_rock() + _q(), src_type=["sxx", "szz"], eq=ViscoBiotVSSEM2DDeformed,
           memory=Full(), equation_options={"f_ref": F0})


UNIT_CASES = {"biot": (BiotVSSEM2DDeformed, _rock, {}),
              "drag-tensor": (BiotAnisoPermSEM2DDeformed, _tensor_drag, {}),
              "gsls": (ViscoBiotVSSEM2DDeformed, lambda: _rock() + _q(), {"f_ref": F0})}


@pytest.mark.parametrize("case", list(UNIT_CASES))
def test_unit_wavelet_matches_float64(case):
    """PropSEM's defaults -- a moment source, v_x and v_z recorded, an open-pore surface
    -- with a unit wavelet and ``sum(d**2)``: the moduli gradients are ~1e-33 per pascal,
    and the kernels flush the per-step increments below FLT_MIN to zero (``-ftz``) unless
    PropSEM scales the backward by a power of two; the comment at the bounds above gives
    the errors without it."""
    eq, models, opts = UNIT_CASES[case]
    _check(models(), src_type=None, recv=None, free_surface=True, rec_z=6.5, amp=1.0,
           misfit="l2", eq=eq, equation_options=opts or None, memory=Full())


def test_gsls_frame_without_attenuation_is_biot():
    s_v = _run("c", _rock() + _q(inf=True), ["sxx", "szz"], eq=ViscoBiotVSSEM2DDeformed,
               memory=Full(), equation_options={"f_ref": F0})[0]
    s_b = _run("c", _rock(), ["sxx", "szz"], memory=Full())[0]
    for j in range(len(RECV)):
        assert _cos(s_v[..., j], s_b[..., j]) >= 1 - 1e-8, RECV[j]


def test_checkpointed_adjoint_is_the_save_all():
    s_full, g_full, _ = _run("c", _rock(), ["sxx", "szz"], memory=Full())
    s_ck, g_ck, _ = _run("c", _rock(), ["sxx", "szz"], memory=Ckpt(chunks=50))
    assert _cos(s_ck, s_full) >= 1 - 1e-6
    for k in g_full:
        if float(g_full[k].abs().max()) == 0.0:
            continue
        assert _cos(g_ck[k], g_full[k]) >= 1 - 1e-6, k
