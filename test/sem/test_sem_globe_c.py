"""impl='c' of the whole-Earth solver (sem3d/globe.cu) against the eager one: the
records and the gradients of a fixed linear functional of them w.r.t. rho, kappa
and mu at every GLL node, on a solid-fluid-solid box whose fluid density varies
(so the chi grad ln rho term and its adjoint are exercised), elastic and with
shear attenuation (memory variables, globe_att.cu; or the dispersion alone), and
with transversely isotropic elements (globe_ti.cu), whose kappah, muh, eta get
gradients too; rotation (globe_rot.cu: the Coriolis kick and the fluid's memory
arrays) at a rate that matters within the box's second; an ocean load on the box's
boundary (globe_ocean.cu: the normal acceleration with the water's mass); and Cowling gravity
(globe_grav.cu) on a coarse whole Earth, where g matters (on the small box it would
not). The equation is
built in float64 and the CUDA driver casts to float32, the global solver's
intended use (a whole-Earth mesh built in float32 loses its Jacobian)."""

import numpy as np
import pytest
import torch

from conftest import requires_binding
from sweep.sem.globe.attenuation import q_attenuation
from sweep.sem.globe.cdriver import run_globe_c
from sweep.sem.globe.simulate import _GlobePropagator
from sweep.sem.globe.solver import GlobeSEM3D
from sweep.sem.mesh.hex27 import build_topography_hex27
from sweep.sem.mesh.hexn import hex_mesh_from_nodes, lagrange_np, locate_hex_points
from sweep.sem.propagator import PointStamp3D

pytestmark = requires_binding("sem3d_globe_forward", "sem3d_globe_backward")


def _stamp(mesh, p):
    e, loc, _ = locate_hex_points(mesh, np.asarray([p], dtype=np.float64))
    nodes = mesh.xi.detach().cpu().double().numpy()
    w = [torch.as_tensor(lagrange_np(nodes, [loc[0, c]])[0][0], dtype=torch.float64,
                         device="cuda") for c in range(3)]
    return int(e[0]), w


def _run(impl, att=None, ti=False, rot=None, ocean=False, aniso=False):
    m27 = build_topography_hex27(3, 3, 6, 3000.0, 3000.0, 6000.0,
                                 lambda x, y: 80 * torch.sin(x / 700) + 120,
                                 n_order=4, dtype=torch.float64)
    mesh = hex_mesh_from_nodes(m27.ibool, torch.stack([m27.x_global, m27.y_global,
                                                       m27.z_global], -1), device="cuda")
    zc = mesh.z_e.flatten(1).mean(1)
    fluid = (zc > 2000) & (zc < 4000)
    sh, f4 = mesh.x_e.shape, fluid[:, None, None, None]
    g = torch.Generator().manual_seed(1)
    pert = lambda: (1 + 0.05 * torch.rand(sh, generator=g, dtype=torch.float64)).cuda()
    rho = torch.where(f4, 1000 + 0.05 * mesh.z_e, 2600 * pert())
    vp = torch.where(f4, torch.full_like(rho, 1500.0), 4000 * pert())
    vs = torch.where(f4, torch.zeros_like(rho), 2300 * pert())
    mu0 = rho * vs * vs
    leaves = [t.clone().requires_grad_() for t in (rho, rho * vp * vp - 4 / 3 * mu0, mu0)]
    transverse = None
    if ti:                  # the top solid layer radially anisotropic about z-ish axes
        tel = ~fluid & (zc < 2000)
        th = [t.clone().requires_grad_() for t in (1.1 * leaves[1].detach(),
                                                     1.15 * leaves[2].detach(),
                                                     torch.full_like(rho, 0.92))]
        transverse = {"elements": tel, "kappah": th[0], "muh": th[1], "eta": th[2]}
        leaves = leaves + th
    anisotropy = None
    if aniso:               # the top solid layer fully anisotropic: isotropic + 5% random c_ij
        from sweep.sem.globe.anisotropy import CIJ
        ael = ~fluid & (zc < 2000)
        k, m = leaves[1].detach(), leaves[2].detach()
        iso = {(0, 0): k + 4 / 3 * m, (1, 1): k + 4 / 3 * m, (2, 2): k + 4 / 3 * m,
               (0, 1): k - 2 / 3 * m, (0, 2): k - 2 / 3 * m, (1, 2): k - 2 / 3 * m,
               (3, 3): m, (4, 4): m, (5, 5): m}
        ga = torch.Generator().manual_seed(3)
        cij = torch.stack([iso.get(ij, torch.zeros_like(k)) + 0.05 * m * (2 * torch.rand(
            k.shape, generator=ga, dtype=torch.float64).cuda() - 1) for ij in CIJ])
        cij = cij.clone().requires_grad_()
        anisotropy = {"elements": ael, "cij": cij}
        leaves = leaves + [cij]
    attn = None
    if att is not None:     # Q = 30 over a band around the 2 Hz wavelet, the solid's order
        attn = q_attenuation(torch.full_like(rho[~fluid], 30.0), (0.05, 5.0),
                             memory=(att == "memory"))
    oc = None
    if ocean:               # 3 km of water on every boundary face of the box's solid
        from sweep.sem.globe.ocean import ocean_load
        oc = ocean_load(mesh, elements=~fluid)
    eq = GlobeSEM3D.build(mesh, fluid, *leaves[:3], attenuation=attn, transverse=transverse,
                          rotation=rot, ocean=oc, anisotropy=anisotropy)
    e, w = _stamp(eq.mesh, [1500.0, 1400.0, 1700.0])
    outer = torch.einsum("k,j,i->kji", w[2], w[1], w[0])
    F = torch.stack([outer, -0.5 * outer, 0.8 * outer])
    stamps = []
    for p in ([700.0, 800.0, 900.0], [2200.0, 1900.0, 1300.0], [1500.0, 2500.0, 5300.0]):
        er, wr = _stamp(eq.mesh, p)
        stamps.append(PointStamp3D(elem_id=er, w_gamma=wr[2], w_eta=wr[1], w_xi=wr[0]))
    nt, dt = 600, 2e-3
    t = torch.arange(nt, dtype=torch.float64, device="cuda") * dt - 0.4
    wav = (1 - 2 * (np.pi * 2 * t) ** 2) * torch.exp(-(np.pi * 2 * t) ** 2)
    prop = _GlobePropagator(eq=eq, dt=dt, nt=nt, sources=[0], receivers=stamps,
                            source_kinds=["array"], source_payloads=[None],
                            receiver_type=["u_x", "u_y", "u_z"], source_arrays=[(e, F)])
    if impl == "c":
        pats = prop._build_source_patterns(eq.mesh.n_global, wav.device, torch.float64)
        sx, sy, sz = run_globe_c(eq, stamps, pats, wav, dt, ckpt=37)
        seis = torch.stack([sx, sy, sz], -1).transpose(0, 1).double()
    else:
        seis = prop.forward(wav)
    W = torch.randn(seis.shape, generator=torch.Generator().manual_seed(5),
                    dtype=torch.float64).cuda()
    (seis * W).sum().backward()
    return seis.detach(), [l.grad for l in leaves], fluid


def test_c_matches_eager():
    ref, gref, fluid = _run("eager")
    out, gc, _ = _run("c")
    rel = lambda a, b: float((a - b).norm() / b.norm())
    assert rel(out, ref) < 3e-5
    for a, b in zip(gc, gref):
        assert rel(a, b) < 1e-4
    # the fluid's own gradients (much smaller than the solid's) too
    f = fluid.cpu()
    for a, b in zip(gc[:2], gref[:2]):
        assert rel(a[f.cuda()], b[f.cuda()]) < 1e-3


@pytest.mark.parametrize("att", ["memory", "dispersion"])
def test_c_matches_eager_attenuation(att):
    ref, gref, _ = _run("eager", att)
    out, gc, _ = _run("c", att)
    rel = lambda a, b: float((a - b).norm() / b.norm())
    assert rel(out, ref) < 3e-5
    for a, b in zip(gc, gref):
        assert rel(a, b) < 1e-4
    # the attenuation acts: the elastic records differ by far more than that
    if att == "memory":
        el, _, _ = _run("eager")
        assert rel(el, ref) > 1e-2


@pytest.mark.parametrize("att", [None, "memory"])
def test_c_matches_eager_transverse_isotropy(att):
    ref, gref, _ = _run("eager", att, ti=True)
    out, gc, _ = _run("c", att, ti=True)
    rel = lambda a, b: float((a - b).norm() / b.norm())
    assert rel(out, ref) < 3e-5
    assert len(gc) == 6
    for a, b in zip(gc, gref):
        assert rel(a, b) < 1e-4
    # the anisotropy acts
    iso, _, _ = _run("eager", att)
    assert rel(iso, ref) > 1e-3


@pytest.mark.parametrize("att", [None, "memory"])
def test_c_matches_eager_rotation(att):
    """Omega = 0.5 rad/s: a quarter turn of the Coriolis phase over the run, the
    fluid's memory arrays and their adjoint carried across the checkpoint chunks."""
    ref, gref, fluid = _run("eager", att, rot=0.5)
    out, gc, _ = _run("c", att, rot=0.5)
    rel = lambda a, b: float((a - b).norm() / b.norm())
    assert rel(out, ref) < 3e-5
    for a, b in zip(gc, gref):
        assert rel(a, b) < 1e-4
    f = fluid.cuda()
    for a, b in zip(gc[:2], gref[:2]):
        assert rel(a[f], b[f]) < 1e-3
    still, _, _ = _run("eager", att)
    assert rel(still, ref) > 1e-2                    # the rotation acts


@pytest.mark.parametrize("att", [None, "memory"])
def test_c_matches_eager_full_anisotropy(att):
    """21 independent c_ij (with attenuation SPECFEM's two shifts through each node's
    radial-frame TI part), their gradient included."""
    ref, gref, _ = _run("eager", att, aniso=True)
    out, gc, _ = _run("c", att, aniso=True)
    rel = lambda a, b: float((a - b).norm() / b.norm())
    assert rel(out, ref) < 3e-5
    assert len(gc) == 4
    for a, b in zip(gc, gref):
        assert rel(a, b) < 1e-4
    iso, _, _ = _run("eager", att)
    assert rel(iso, ref) > 1e-3                      # the anisotropy acts


@pytest.mark.parametrize("rot", [None, 0.5])
def test_c_matches_eager_ocean(rot):
    """The ocean load (and with rotation the order: Coriolis, then the ocean's normal
    correction, and the adjoint of both)."""
    ref, gref, fluid = _run("eager", rot=rot, ocean=True)
    out, gc, _ = _run("c", rot=rot, ocean=True)
    rel = lambda a, b: float((a - b).norm() / b.norm())
    assert rel(out, ref) < 3e-5
    for a, b in zip(gc, gref):
        assert rel(a, b) < 1e-4
    dry, _, _ = _run("eager", rot=rot)
    assert rel(dry, ref) > 1e-2                      # the water acts


def _globe_run(impl, gravity, full=False, rot=None):
    """A coarse whole Earth (nex = 4), records and the gradients of a fixed functional
    w.r.t. rho, kappa, mu: whole-Earth scales (w|J| ~ 1e16) are where fp32 products
    of the gradients can leave the normal range. ``full``: also PREM's Q (memory
    variables) and its transversely isotropic upper mantle (kappah, muh, eta leaves)."""
    from sweep.sem.globe import (CMTSolution, Station, cubed_sphere_mesh, prem_ti_on_mesh,
                                 q_attenuation, simulate, specfem_period_band, time_step)
    mesh, region = cubed_sphere_mesh(4, device="cuda")
    p = prem_ti_on_mesh(mesh)
    names = ("rho", "kappa", "mu") + (("kappah", "muh", "eta") if full else ())
    lv = {k: p[k].clone().requires_grad_() for k in names}
    leaves = [lv[k] for k in names]
    kw = {}
    if full:
        fluid = torch.as_tensor(region == 2, device="cuda")
        kw["attenuation"] = q_attenuation(p["qmu"][~fluid], specfem_period_band(4))
        kw["transverse"] = {"elements": p["tiso"], "kappah": lv["kappah"], "muh": lv["muh"],
                            "eta": lv["eta"]}
        from sweep.sem.globe.ocean import ocean_load
        kw["ocean"] = ocean_load(mesh)
    eq = GlobeSEM3D.build(mesh, region == 2, lv["rho"], lv["kappa"], lv["mu"], gravity=gravity,
                          rotation=rot, **kw)
    cmt = CMTSolution("bolivia", 0.0, 120.0, -13.82, -67.25, 647.1,
                      -7.59e27, 7.75e27, -1.6e26, -2.503e28, 4.2e26, -2.48e27)
    st = [Station("XX", "A", -30.0, -60.0, 0.0, 0.0), Station("XX", "B", 40.0, 30.0, 0.0, 0.0),
          Station("XX", "C", 10.0, 120.0, 0.0, 0.0)]
    vp = torch.sqrt((p["kappa"] + 4.0 / 3.0 * p["mu"]) / p["rho"])
    rec = simulate(eq, [cmt], st, dt=time_step(mesh, vp), nt=700, impl=impl)
    seis = rec.seis.double()
    W = torch.randn(seis.shape, generator=torch.Generator().manual_seed(7),
                    dtype=torch.float64).cuda()
    (seis * W).sum().backward()
    return seis.detach(), [l.grad for l in leaves]


@pytest.mark.parametrize("full", [False, True])
def test_c_matches_eager_whole_earth(full):
    """Gravity (and with ``full`` attenuation, TI, rotation at ten times the Earth's
    rate and PREM's 3 km ocean load) on a whole Earth: records and every modulus
    gradient (before the imaging
    kernels multiplied the weight in first, the moduli gradients underflowed to zero
    almost everywhere at these scales)."""
    from sweep.sem.globe.constants import OMEGA_EARTH
    rot = 10 * OMEGA_EARTH if full else None
    ref, gref = _globe_run("eager", True, full, rot)
    out, gc = _globe_run("c", True, full, rot)
    rel = lambda a, b: float((a - b).norm() / b.norm())
    assert rel(out, ref) < 3e-5
    for a, b in zip(gc, gref):
        assert rel(a, b) < 1e-4
    if not full:
        nog, _ = _globe_run("eager", False)
        assert rel(nog, ref) > 1e-3                  # gravity acts


def _parts_run(full, devices=None):
    """The whole Earth of the decomposition test (nex = 4, gravity; ``full``: also PREM's
    Q, TI, an ocean and rotation at ten times the Earth's rate) with stations in each of
    its three lateral column parts: records, d/d(rho, kappa, mu) of their sum of squares,
    the equation and its fluid mask."""
    from sweep.sem.globe import (CMTSolution, Station, cubed_sphere_mesh, prem_ti_on_mesh,
                                 q_attenuation, simulate, specfem_period_band, time_step)
    from sweep.sem.globe.constants import OMEGA_EARTH
    from sweep.sem.globe.ocean import ocean_load
    mesh, region = cubed_sphere_mesh(4, device="cuda")
    p = prem_ti_on_mesh(mesh)
    fluid = torch.as_tensor(region == 2, device="cuda")
    lv = [p[k].clone().requires_grad_() for k in ("rho", "kappa", "mu")]
    kw = {}
    if full:
        kw = dict(attenuation=q_attenuation(p["qmu"][~fluid], specfem_period_band(4)),
                  transverse={"elements": p["tiso"], "kappah": p["kappah"], "muh": p["muh"],
                              "eta": p["eta"]}, ocean=ocean_load(mesh), rotation=10 * OMEGA_EARTH)
    eq = GlobeSEM3D.build(mesh, region == 2, *lv, gravity=True, **kw)
    cmt = CMTSolution("bolivia", 0.0, 120.0, -13.82, -67.25, 647.1,
                      -7.59e27, 7.75e27, -1.6e26, -2.503e28, 4.2e26, -2.48e27)
    st = [Station("XX", k, la, lo, 0.0, 0.0) for k, la, lo in
          (("A", -13.82, -67.25), ("B", -13.82, -95.0), ("C", 40.0, 30.0), ("D", 10.0, 120.0))]
    vp = torch.sqrt((p["kappa"] + 4.0 / 3.0 * p["mu"]) / p["rho"])
    rec = simulate(eq, [cmt], st, dt=time_step(mesh, vp), nt=700, impl="c", devices=devices)
    (rec.seis.double() ** 2).sum().backward()
    return rec.data, [l.grad for l in lv], eq, np.asarray(region == 2)


@pytest.mark.parametrize("full", [False, True])
def test_c_parts_match_one_device(full):
    """impl='c' on three lateral column parts (sweep.sem.globe.dd: the C entries one
    phase at a time, the shares of the shared nodes summed in between; here the three
    parts share one card) against the one-device run, each station's record relative to
    its own peak and each part's gradient relative to its own norm (in 700 steps the
    fields of the parts away from the source are 1e-13 to 1e-17 of the source's): within
    a few times the one-device run's own spread (atomics; about 2e-6)."""
    from sweep.sem.globe.dd import column_parts
    one, g_one, eq, fluid = _parts_run(full)
    dd, g_dd, _, _ = _parts_run(full, ["cuda:0"] * 3)
    per_station = np.abs(dd - one).max(axis=(1, 2)) / np.abs(one).max(axis=(1, 2))
    assert (per_station < 2e-5).all(), per_station
    ps, pf = column_parts(eq, 3)
    part = np.zeros(len(fluid), dtype=np.int64)
    part[~fluid], part[fluid] = ps, pf
    part = torch.as_tensor(part, device="cuda")
    for a, b in zip(g_one, g_dd):
        for k in range(3):
            assert float((b[part == k] - a[part == k]).norm() / a[part == k].norm()) < 2e-5
