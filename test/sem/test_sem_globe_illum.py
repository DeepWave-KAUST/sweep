"""``simulate(illumination=...)``: the source illumination ``S = sum_t |u_tt|^2`` of a
coarse whole Earth (nex = 4, PREM, a deep CMT, a few hundred steps) on every path --
eager and ``impl='c'``, one device and two lateral column parts -- against each other,
and the records with it on against the records with it off: the accumulation must not
move the state (the C kernels are the update kernels with the squares added,
``globe_illum.cu``; eager, a hook after the step). Eager that is bit for bit. The C
forward assembles its stiffness with atomics, so two runs of the same thing already
differ by rounding: each C test measures that floor in-process (the same run twice) and
requires the switch to move the records no more than it (test_illumination_pin's way).
``S`` is non-negative, zero in the outer core, and the C path's agrees with the eager
one's (fp32 against fp64 steps) on the nodes that carry it."""

import numpy as np
import pytest
import torch

from conftest import requires_binding
from sweep.sem.globe import (CMTSolution, GlobeIllumination, GlobeSEM3D, Station,
                             cubed_sphere_mesh, prem_on_mesh, simulate, time_step)
from sweep.sem.globe.constants import OMEGA_EARTH
from sweep.sem.globe.ocean import ocean_load

NT = 250
VARIANTS = ("plain", "rotation", "ocean")         # the three kick kernels of the C forward


def _case(device, variant="plain"):
    """``(eq, cmt, stations, dt, region)`` on ``device``: nex = 4, isotropic PREM, and the
    physics the C forward's kick has a kernel of its own for."""
    mesh, region = cubed_sphere_mesh(4, device=device)
    p = prem_on_mesh(mesh)
    kw = {}
    if variant == "rotation":
        kw["rotation"] = 10 * OMEGA_EARTH            # ten times the Earth's: it shows in 250 steps
    elif variant == "ocean":
        kw["ocean"] = ocean_load(mesh)
        kw["rotation"] = 10 * OMEGA_EARTH            # the ocean kernel's kick holds the Coriolis term too
    eq = GlobeSEM3D.build(mesh, region == 2, p["rho"], p["kappa"], p["mu"], **kw)
    cmt = CMTSolution("bolivia", 0.0, 120.0, -13.82, -67.25, 647.1,
                      -7.59e27, 7.75e27, -1.6e26, -2.503e28, 4.2e26, -2.48e27)
    st = [Station("XX", k, la, lo, 0.0, 0.0) for k, la, lo in
          (("A", -13.82, -67.25), ("B", -13.82, -95.0), ("C", 40.0, 30.0), ("D", 10.0, 120.0))]
    vp = torch.sqrt((p["kappa"] + 4.0 / 3.0 * p["mu"]) / p["rho"])
    return eq, cmt, st, time_step(mesh, vp), np.asarray(region)


def _run(case, impl, illumination=None, devices=None):
    eq, cmt, st, dt, _ = case
    with torch.no_grad():
        rec = simulate(eq, [cmt], st, dt=dt, nt=NT, impl=impl, illumination=illumination,
                       devices=devices)
    return rec.seis.detach(), rec.illumination


def _fluid_nodes(mesh, region):
    """The build mesh's nodes of the outer core that no solid element touches."""
    ib = mesh.ibool
    fl = torch.as_tensor(region == 2, device=ib.device)
    solid = torch.zeros(mesh.n_global, dtype=torch.bool, device=ib.device)
    solid[ib[~fl].reshape(-1)] = True
    fluid = torch.zeros_like(solid)
    fluid[ib[fl].reshape(-1)] = True
    return fluid & ~solid


def _rel(a, b):
    return float((a - b).norm() / b.norm())


def _within_floor(case, devices=None):
    """``(S, floor, moved)`` of ``impl='c'``: the records of two runs with the switch off
    differ by ``floor`` (the atomics' spread), the run with it on from the first by
    ``moved``; asserts ``moved`` is within the floor (or, were the forward deterministic,
    within 1e-9 of the peak: an ulp of fp32 would show)."""
    a, _ = _run(case, "c", devices=devices)
    b, _ = _run(case, "c", devices=devices)
    on, S = _run(case, "c", illumination=True, devices=devices)
    peak = float(a.abs().max())
    floor = float((a - b).abs().max())
    moved = float((on - a).abs().max())
    assert moved <= max(4 * floor, 1e-9 * peak), (moved, floor, peak)
    return S, floor, moved


def test_eager_illumination_on_one_device():
    """Eager: the records with the accumulation on are the ones with it off to the bit; S
    is non-negative, zero where only the outer core is, carried by most solid nodes; and a
    GlobeIllumination given to two calls holds their sum."""
    mesh, region = cubed_sphere_mesh(4)
    case = _case("cpu")
    seis0, none = _run(case, "eager")
    assert none is None
    seis1, S = _run(case, "eager", illumination=True)
    assert torch.equal(seis0, seis1)
    assert S.dtype == torch.float64 and S.shape == (mesh.n_global,)
    assert float(S.min()) >= 0.0 and float(S.max()) > 0.0
    fl = _fluid_nodes(mesh, region)
    assert fl.any() and float(S[fl].abs().max()) == 0.0
    solid_S = S[~fl]
    assert float((solid_S > 0).double().mean()) > 0.5
    holder = GlobeIllumination()
    _run(case, "eager", illumination=holder)
    _run(case, "eager", illumination=holder)
    assert holder.calls == 2 and torch.allclose(holder.source, 2 * S) and torch.equal(holder.last, S)


def test_eager_parts_match_one_device():
    """Two lateral column parts in one process (eager, CPU): the same S as one device
    (each part accumulates on its nodes; a shared node's copies agree), the same records
    with or without it."""
    case = _case("cpu")
    _, S = _run(case, "eager", illumination=True)
    seis0, _ = _run(case, "eager", devices=["cpu"] * 2)
    seis1, S2 = _run(case, "eager", illumination=True, devices=["cpu"] * 2)
    assert torch.equal(seis0, seis1)
    assert _rel(S2, S) < 1e-10


@requires_binding("sem3d_globe_forward")
@pytest.mark.parametrize("variant", VARIANTS)
def test_c_matches_eager_and_leaves_the_records(variant):
    """``impl='c'`` with each of its three kick kernels (plain, with the Coriolis term,
    the ocean load's): the records with S on are the records with it off within the
    run-to-run floor, and S agrees with the eager (fp64) run's -- as a whole, and node by
    node where the field has arrived (S above 1e-6 of its peak)."""
    case = _case("cuda", variant)
    S, _, _ = _within_floor(case)
    _, S_e = _run(case, "eager", illumination=True)
    assert float(S.min()) >= 0.0
    assert _rel(S, S_e) < 2e-3, _rel(S, S_e)
    lit = S_e > 1e-6 * S_e.max()
    ratio = S[lit] / S_e[lit]
    assert float((ratio - 1).abs().median()) < 1e-3
    assert float((ratio - 1).abs().max()) < 5e-2, float((ratio - 1).abs().max())


@requires_binding("sem3d_globe_forward")
def test_c_parts_match_one_device():
    """``impl='c'`` on two lateral column parts (a card each when there are two, else both
    on one): the records with S on are the records with it off within the run-to-run
    floor, and the parts' S put together equals the one-device run's to the atomics'
    rounding."""
    case = _case("cuda")
    devs = ["cuda:0", "cuda:1"] if torch.cuda.device_count() > 1 else ["cuda:0"] * 2
    _, S = _run(case, "c", illumination=True)
    S2, _, _ = _within_floor(case, devices=devs)
    assert _rel(S2, S) < 1e-5, _rel(S2, S)


@requires_binding("sem3d_globe_forward", "sem3d_globe_backward")
def test_c_gradient_is_untouched():
    """A gradient through ``impl='c'`` (checkpointed: the backward reruns the forward's
    chunks) with S on is the one with S off within the run-to-run floor: the recompute
    never accumulates, the forward's accumulation never writes the state."""
    mesh, region = cubed_sphere_mesh(4, device="cuda")
    p = prem_on_mesh(mesh)
    cmt = CMTSolution("bolivia", 0.0, 120.0, -13.82, -67.25, 647.1,
                      -7.59e27, 7.75e27, -1.6e26, -2.503e28, 4.2e26, -2.48e27)
    st = [Station("XX", "A", -13.82, -95.0, 0.0, 0.0), Station("XX", "B", 40.0, 30.0, 0.0, 0.0)]
    dt = time_step(mesh, torch.sqrt((p["kappa"] + 4.0 / 3.0 * p["mu"]) / p["rho"]))
    out = []
    for illum in (None, None, True):
        lv = [p[k].clone().requires_grad_() for k in ("rho", "kappa", "mu")]
        eq = GlobeSEM3D.build(mesh, region == 2, *lv)
        rec = simulate(eq, [cmt], st, dt=dt, nt=NT, impl="c", checkpoint_chunk=50,
                       illumination=illum)
        (rec.seis.double() ** 2).sum().backward()
        out.append((rec.seis.detach().clone(), [t.grad.clone() for t in lv], rec.illumination))
    (s0, g0, n0), (s1, g1, _), (s2, g2, S) = out
    gap = lambda a, b: float((a - b).abs().max())
    assert gap(s2, s0) <= max(4 * gap(s1, s0), 1e-9 * float(s0.abs().max()))
    for a, b, c in zip(g0, g1, g2):
        assert gap(c, a) <= max(4 * gap(b, a), 1e-9 * float(a.abs().max())), (gap(c, a), gap(b, a))
    assert n0 is None and S is not None and float(S.max()) > 0
