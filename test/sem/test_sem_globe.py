"""The whole-Earth SEM (sweep.sem.globe) on the CPU: PREM, geography, the
cubed-sphere mesher, the coupled solver's operators, an end-to-end run and the
SPECFEM3D_GLOBE readers. The comparison against SPECFEM itself (rounding level on
its own mesh, 30 min of record) is ``test/sem/specfem_compare/run_compare_globe.py``, not here."""

import math
import os
import struct

import numpy as np
import pytest
import torch

from sweep.sem.equations.elastic3d_deformed import ElasticSEM3DDeformed
from sweep.sem.globe.anisotropy import CIJ, bond_matrix, love_cij, radial_angles
from sweep.sem.globe.gravity import gravity_tables
from sweep.sem.globe.attenuation import (attenuation_factors, fit_tau_e, memory_coefficients,
                                         sls_inverse_q,
                                         q_attenuation, relaxation_times, source_frequency,
                                         specfem_period_band)
from sweep.sem.globe.constants import EARTH_R, NRAD_GRAVITY, RCMB, RICB, TOPO_MAXIMUM
from sweep.sem.globe.geo import (geocentric_colatitude, latlon_to_xyz, local_nez,
                                 moment_tensor_to_cartesian)
from sweep.sem.globe.mesher import cubed_sphere_mesh, time_step
from sweep.sem.globe.prem import prem_iso, prem_on_mesh
from sweep.sem.globe.simulate import simulate
from sweep.sem.globe.solver import GlobeSEM3D, specfem_grad_ln_rho
from sweep.sem.globe.sources import CMTSolution, Station, heaviside_stf, source_timing
from sweep.sem.globe.specfem import read_specfem_mesh
from sweep.sem.mesh.hex27 import build_topography_hex27
from sweep.sem.mesh.hexn import hex_mesh_from_nodes


def test_prem_values():
    """Points of the PREM table (isotropic; SPECFEM's ocean is upper crust)."""
    p = prem_iso(np.array([6371e3, 6346.6e3, RCMB, 0.0]),
                 np.array([11, 9, 1, 0]))                   # upper crust, lid, outer core, inner core
    assert np.allclose(p["rho"], [2600.0, 3380.73, 9903.45, 13088.5], atol=0.05)
    assert np.allclose(p["vp"], [5800.0, 8110.6, 8064.79, 11262.2], atol=0.1)
    assert np.allclose(p["vs"], [3200.0, 4491.0, 0.0, 3667.8], atol=0.1)


def test_geography():
    assert math.isclose(float(geocentric_colatitude(0.0)), math.pi / 2)
    # geocentric latitude is smaller than geographic away from the equator
    assert float(geocentric_colatitude(45.0)) > math.pi / 4
    nez = local_nez(-13.82, -67.25)
    assert np.allclose(nez @ nez.T, np.eye(3), atol=1e-12)
    up = latlon_to_xyz(-13.82, -67.25, 0.0) / EARTH_R
    assert np.allclose(nez[2], up, atol=1e-12)
    # the Cartesian moment tensor is a rotation of the local one: same trace and norm
    th, ph = 1.1, -0.4
    M = moment_tensor_to_cartesian(1.0, -2.0, 0.5, 0.3, -0.7, 0.2, th, ph)
    Mxx, Myy, Mzz, Mxy, Mxz, Myz = M
    assert math.isclose(Mxx + Myy + Mzz, -0.5, abs_tol=1e-12)
    loc2 = 1 + 4 + 0.25 + 2 * (0.09 + 0.49 + 0.04)
    assert math.isclose(Mxx ** 2 + Myy ** 2 + Mzz ** 2 + 2 * (Mxy ** 2 + Mxz ** 2 + Myz ** 2),
                        loc2, rel_tol=1e-12)


def test_source_time_function_and_t0():
    cmt = CMTSolution("ev", 29.0, 20.0, 0.0, 0.0, 10.0, 1, 0, 0, 0, 0, 0)
    t0, hdur, tshift = source_timing([cmt], dt=0.2)
    assert t0 == pytest.approx(30.0) and tshift[0] == 0.0           # 1.5 hdur; shifts relative
    assert heaviside_stf(0.0, 20.0) == pytest.approx(0.5)
    assert source_timing([cmt], dt=10.0)[1][0] == 50.0               # hdur >= 5 dt


def test_monochromatic_cmt_source(tmp_path):
    """SPECFEM's USE_MONOCHROMATIC_CMT_SOURCE: the half duration is the period of a sine tapered
    in over ceil(200/T) periods, and the run starts at t = 0."""
    from sweep.sem.globe.sources import read_cmtsolution, source_time_function
    cmt = CMTSolution("ev", 0.0, 100.0, 0.0, 0.0, 10.0, 1, 0, 0, 0, 0, 0, monochromatic=True)
    t0, hdur, _ = source_timing([cmt], dt=0.2)
    assert t0 == 0.0 and hdur[0] == 100.0
    t = np.array([50.0, 125.0, 1025.0])
    s = source_time_function(cmt, t, 100.0)
    taper = 2.0                                                     # ceil(200 / 100) periods
    want = np.sin(2 * np.pi * t / 100.0) * np.where(t < taper * 100.0,
                                                    0.5 - 0.5 * np.cos(2 * np.pi * t / 100.0 / taper / 2.0), 1.0)
    assert np.allclose(s, want, atol=1e-15)
    with pytest.raises(ValueError):
        source_timing([cmt, CMTSolution("b", 0.0, 50.0, 0.0, 0.0, 10.0, 1, 0, 0, 0, 0, 0)], dt=0.2)
    f = tmp_path / "CMTSOLUTION"
    f.write_text("PDE 2000 1 1 0 0 0.0 0 0 10 6 6 x\nevent name: x\ntime shift: 0\nhalf duration: 80\n"
                 "latitude: 0\nlongitude: 0\ndepth: 10\nMrr: 1\nMtt: 0\nMpp: 0\nMrt: 0\nMrp: 0\nMtp: 0\n")
    assert read_cmtsolution(f, monochromatic=True)[0].monochromatic
    assert not read_cmtsolution(f)[0].monochromatic


def test_cubed_sphere_mesh():
    mesh, region = cubed_sphere_mesh(3)
    from sweep.sem.mesh.hexn import match_faces
    _, boundary = match_faces(mesh)
    assert len(boundary) == 6 * 3 * 3                     # closed except the surface
    assert bool((mesh.det_J > 0).all())
    vol = float(mesh.w_jac.sum())
    assert vol == pytest.approx(4 / 3 * math.pi * EARTH_R ** 3, rel=1e-3)
    p = prem_on_mesh(mesh)
    assert float((p["rho"] * mesh.w_jac).sum()) == pytest.approx(5.9756e24, rel=1e-3)
    assert set(np.unique(region)) == {1, 2, 3}


def test_doubling_template():
    """28 right-handed hexahedra tile [0,2] x [0,2] x [0,1] (volume 4) with 16 fine faces
    on top, 4 coarse ones below, and one 6-quadrilateral pattern, symmetric about its
    middle, on every side face (so templates and chunks meet whatever the orientation)."""
    from sweep.sem.globe.mesher import _CORNERS, doubling_template
    nodes, hexes = doubling_template()
    assert hexes.shape == (28, 8) and nodes.shape == (58, 3)
    faces = [(0, 2, 6, 4), (1, 3, 7, 5), (0, 1, 5, 4), (2, 3, 7, 6), (0, 1, 3, 2), (4, 5, 7, 6)]
    inc = {}
    for e, h in enumerate(hexes):
        for f in faces:
            inc.setdefault(tuple(sorted(h[list(f)])), []).append(e)
    assert max(len(v) for v in inc.values()) == 2
    bnd = [np.array(k) for k, v in inc.items() if len(v) == 1]
    g, w = np.polynomial.legendre.leggauss(4)
    g, w = 0.5 * (g + 1), 0.5 * w
    uvw = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    wq = np.einsum("i,j,k->ijk", w, w, w).reshape(-1)
    sgn = np.where(_CORNERS == 1, 1.0, -1.0)
    f = np.where(_CORNERS[None] == 1, uvw[:, None], 1 - uvw[:, None])          # (P, 8, 3)
    dN = np.stack([sgn[None, :, a] * np.delete(f, a, axis=2).prod(-1) for a in range(3)], -1)
    J = np.einsum("pka,hkd->hpda", dN, nodes[hexes])                          # (28, P, 3, 3)
    det = np.linalg.det(J)
    assert (det / np.prod(np.linalg.norm(J, axis=-2), axis=-1)).min() > 0.4
    assert float((det * wq).sum()) == pytest.approx(4.0, rel=1e-12)
    on = lambda ax, val: [q for q in bnd if np.allclose(nodes[q, ax], val)]
    assert len(on(2, 1.0)) == 16 and len(on(2, 0.0)) == 4
    patterns = []
    for ax in (0, 1):
        for val in (0.0, 2.0):
            quads = on(ax, val)
            assert len(quads) == 6
            pat = {frozenset((round(float(nodes[i, 1 - ax]), 9), round(float(nodes[i, 2]), 9))
                             for i in q) for q in quads}
            mirror = {frozenset((round(2 - s, 9), r) for s, r in q) for q in pat}
            assert pat == mirror
            patterns.append(pat)
    assert all(p == patterns[0] for p in patterns)


def test_cubed_sphere_mesh_with_doubling():
    """SPECFEM's three doublings: a conforming mesh (no face shared by three elements,
    open only at the surface), positive Jacobians, the Earth's volume and mass, and
    far fewer elements than without (47104 at nex=16)."""
    from sweep.sem.globe.mesher import SPECFEM_DOUBLINGS
    from sweep.sem.mesh.hexn import face_corners, match_faces
    mesh, region = cubed_sphere_mesh(16, doubling=SPECFEM_DOUBLINGS)
    _, boundary = match_faces(mesh)                       # refuses a face of three elements
    assert len(boundary) == 6 * 16 * 16
    nodes = face_corners(mesh)[boundary[:, 0], boundary[:, 1]].reshape(-1)
    r = torch.linalg.vector_norm(mesh.xyz_global[torch.as_tensor(nodes)], dim=-1)
    assert torch.allclose(r, torch.full_like(r, EARTH_R), rtol=0, atol=1e-3)
    assert bool((mesh.det_J > 0).all())
    assert float(mesh.w_jac.sum()) == pytest.approx(4 / 3 * math.pi * EARTH_R ** 3, rel=1e-6)
    p = prem_on_mesh(mesh)
    assert float((p["rho"] * mesh.w_jac).sum()) == pytest.approx(5.9756e24, rel=1e-3)
    assert set(np.unique(region)) == {1, 2, 3} and mesh.n_elements < 47104 // 4
    with pytest.raises(ValueError, match="multiple of 16"):
        cubed_sphere_mesh(24, doubling=SPECFEM_DOUBLINGS)


def _box(fluid_layers=(2, 4), nez=6):
    m27 = build_topography_hex27(3, 3, nez, 3000.0, 3000.0, 1000.0 * nez,
                                 lambda x, y: 80 * torch.sin(x / 700) + 120,
                                 n_order=4, dtype=torch.float64)
    mesh = hex_mesh_from_nodes(m27.ibool, torch.stack([m27.x_global, m27.y_global,
                                                       m27.z_global], -1))
    zc = mesh.z_e.flatten(1).mean(1)
    fluid = (zc > 1000 * fluid_layers[0]) & (zc < 1000 * fluid_layers[1])
    sh = mesh.x_e.shape
    f4 = fluid[:, None, None, None]
    rho = torch.where(f4, 1000 + 0.05 * mesh.z_e, torch.full(sh, 2600.0, dtype=torch.float64))
    vp = torch.where(f4, torch.full(sh, 1500.0, dtype=torch.float64),
                     torch.full(sh, 4000.0, dtype=torch.float64))
    vs = torch.where(f4, torch.zeros(sh, dtype=torch.float64),
                     torch.full(sh, 2300.0, dtype=torch.float64))
    mu = rho * vs * vs
    return mesh, fluid, rho, rho * vp * vp - 4.0 / 3.0 * mu, mu, m27


def test_solid_only_is_the_elastic_class():
    """Without a fluid the solver is ElasticSEM3DDeformed (lam = kappa - 2/3 mu)."""
    mesh, _, rho, kappa, mu, m27 = _box()
    none = torch.zeros(mesh.n_elements, dtype=torch.bool)
    eq = GlobeSEM3D.build(mesh, none, rho, kappa, mu)
    vs = torch.sqrt(mu / rho)
    vp = torch.sqrt((kappa + 4.0 / 3.0 * mu) / rho)
    ref = ElasticSEM3DDeformed.build(m27, vp, vs, rho)
    g = torch.Generator().manual_seed(0)
    u = [torch.randn(mesh.n_global, generator=g, dtype=torch.float64) for _ in range(3)]
    K = eq.solid_force(*u)
    Kr = ref.stiffness_apply(*u)
    for a, b in zip(K, Kr):
        assert torch.allclose(a, b, rtol=0, atol=1e-11 * float(b.abs().max()))


def test_coupling_terms_are_transposes():
    """<C u, q> on the fluid equals <u, C^T q> on the solid (same points, weights,
    normals), which is what makes the adjoint exact."""
    mesh, fluid, rho, kappa, mu, _ = _box()
    eq = GlobeSEM3D.build(mesh, fluid, rho, kappa, mu)
    ifc = eq.ifc
    assert ifc.n_points == 2 * 9 * 25                         # two interfaces, 9 faces each
    g = torch.Generator().manual_seed(1)
    u = torch.randn(eq.mesh.n_global, 3, generator=g, dtype=torch.float64)
    q = torch.randn(eq.fluid_node.numel(), generator=g, dtype=torch.float64)
    Cu = torch.zeros_like(q).index_add(0, ifc.fluid_node, (eq._ifc_wn * u[ifc.solid_node]).sum(-1))
    CTq = torch.zeros_like(u).index_add(0, ifc.solid_node, eq._ifc_wn * q[ifc.fluid_node, None])
    assert float((Cu * q).sum()) == pytest.approx(float((u * CTq).sum()), rel=1e-12)
    # the normals point out of the fluid (z is depth here): toward smaller z on the
    # upper interface, larger z on the lower one
    z = mesh.z_global[ifc.parent_node]
    nz = ifc.normal[:, 2]
    assert bool((nz[z < 2500] < 0).all()) and bool((nz[z > 3500] > 0).all())


def test_coupled_box_stays_bounded():
    mesh, fluid, rho, kappa, mu, _ = _box()
    eq = GlobeSEM3D.build(mesh, fluid, rho, kappa, mu)
    g = torch.Generator().manual_seed(2)
    state = list(eq.init_state(0.0, "cpu", torch.float64))
    for i in range(3):                       # displaced, at rest (state[4:7] the velocity)
        state[i] = 1e-3 * torch.randn(eq.mesh.n_global, generator=g, dtype=torch.float64)
    zero = [torch.zeros(eq.mesh.n_global, dtype=torch.float64)] * 3
    peak0 = max(float(state[i].abs().max()) for i in range(3))
    for _ in range(600):
        state = eq.step(tuple(state), zero, 2e-3)
    assert all(torch.isfinite(t).all() for t in state)
    assert max(float(state[i].abs().max()) for i in range(3)) < 10 * peak0


def test_attenuation_reproduces_specfem():
    """SPECFEM3D_GLOBE v8.1 for a NEX=32 PREM run: the band and tau_s as its attenuation.bin
    holds them (bit for bit), a Q(ω) of the fitted tau_e as flat as its fit and within 0.4 %
    of it, the solver's factors (the scale factor to 1e-10: SPECFEM's arithmetic cancels and
    is off by 1e-11 at Q = 600, 8e-9 at Q = 9000; ours is exact to 1e-15) and the
    memory-variable coefficients for DT = 0.19 s as its formulas give them."""
    band = specfem_period_band(32)
    assert band[0] == 138.99365830569843
    ts = relaxation_times(*band)
    assert [t.hex() for t in ts] == ["0x1.36ff09011a07cp+10", "0x1.4bc6af40ac18bp+7",
                                     "0x1.61f1c71c71c72p+4"]
    assert math.isclose(source_frequency(*band), float.fromhex("0x1.f7020f4c7f70dp-11"), rel_tol=1e-15)
    tau_e = {600.0: ["0x1.37d3bdbcb646dp+10", "0x1.4c718af6e3153p+7", "0x1.62e5315aa9978p+4"],
             80.0: ["0x1.3d4029815b2f8p+10", "0x1.50e9eb71b51b6p+7", "0x1.695b9216dc81cp+4"],
             84.6: ["0x1.3ce861a7d4fb9p+10", "0x1.50a0777f78bc6p+7", "0x1.68f0006dcd558p+4"]}
    om = 2 * math.pi * np.logspace(math.log10(1 / band[1]), math.log10(1 / band[0]), 400)
    for q, want in tau_e.items():          # our least-squares fit against SPECFEM's simplex one
        ours = fit_tau_e(q, *band)
        theirs = np.array([float.fromhex(h) for h in want])
        q_ours = 1 / sls_inverse_q(om, ts, ours)
        q_theirs = 1 / sls_inverse_q(om, ts, theirs)
        assert np.abs(q_ours / q - 1).max() < 0.021 and np.abs(q_theirs / q - 1).max() < 0.022
        assert np.abs(q_ours / q_theirs - 1).max() < 4e-3
    te = np.array([[float.fromhex(h)] for h in tau_e[600.0]])
    f = attenuation_factors(ts, te, np.array([600.0]), source_frequency(*band))
    assert math.isclose(f["one_minus_sum_beta"][0], 1.0073697339518835, rel_tol=1e-15)
    assert math.isclose(f["scale_factor"][0], 0.98898334320090564, rel_tol=2e-10)
    assert not math.isclose(f["scale_factor"][0], 0.98898334320090564, rel_tol=1e-12)   # SPECFEM's cancellation
    al, _, _ = memory_coefficients(ts, 0.19)
    assert [a.hex() for a in al] == ["0x1.ffebfb74c9581p-1", "0x1.ff69f6688e274p-1",
                                     "0x1.fb9f0dd41542cp-1"]


def test_memory_variables_relax_to_the_relaxed_modulus():
    """Under a held deviatoric strain e the memory variables settle at
    sum R = 2 (mu_U - mu_R) e: the stress 2 mu_U e - sum R relaxes to 2 mu_R e."""
    band = (5.0, 500.0)
    att = q_attenuation(np.full((1, 1, 1, 1), 50.0), band)
    mu = 7e10
    mu_r = mu * float(att.scale_factor)
    mu_u = mu_r * float(att.one_minus_sum_beta)
    c = (att.factor_common / att.one_minus_sum_beta * mu_u).reshape(-1).numpy()
    dt = 0.05
    al, be, ga = memory_coefficients(att.tau_s, dt)
    e, R = 1e-6, np.zeros(3)
    for _ in range(int(20 * att.tau_s.max() / dt)):
        R = al * R + c * (be * e + ga * e)
    assert R.sum() == pytest.approx(2 * (mu_u - mu_r) * e, rel=1e-6)
    assert 2 * mu_u * e - R.sum() == pytest.approx(2 * mu_r * e, rel=1e-6)


def test_dispersion_only_is_elastic_with_the_unrelaxed_modulus():
    """memory=False (SPECFEM's PARTIAL_PHYS_DISPERSION_ONLY): the elastic force with
    mu_U = mu * scale_factor * one_minus_sum_beta, kappa untouched."""
    mesh, fluid, rho, kappa, mu, _ = _box()
    q = torch.full_like(rho[~fluid], 80.0)
    att = q_attenuation(q, (1.0, 50.0), memory=False)
    eq = GlobeSEM3D.build(mesh, fluid, rho, kappa, mu, attenuation=att)
    mu_u = mu.clone()
    mu_u[~fluid] = mu[~fluid] * att.scale_factor * att.one_minus_sum_beta
    ref = GlobeSEM3D.build(mesh, fluid, rho, kappa, mu_u)
    g = torch.Generator().manual_seed(3)
    u = [torch.randn(eq.mesh.n_global, generator=g, dtype=torch.float64) for _ in range(3)]
    for a, b in zip(eq.solid_force(*u), ref.solid_force(*u)):
        assert torch.allclose(a, b, rtol=1e-14, atol=0)


def test_transverse_isotropy_tensor():
    """The radial TI tensor in Cartesian axes: on the z axis the symmetry axis is z
    (c33 = C, c11 = A, c44 = L, c66 = N, c12 = A - 2N, c13 = F); on the x axis it is
    x; isotropic moduli give the isotropic tensor in any orientation."""
    kv, kh, mv, mh, eta = 1.3, 1.1, 0.5, 0.6, 0.9
    t = lambda v: torch.tensor([v], dtype=torch.float64)
    A, C, L, N = kh + 4 / 3 * mh, kv + 4 / 3 * mv, mv, mh
    F = eta * (A - 2 * L)
    th, ph = radial_angles(np.array([[0.0, 0.0, 6.0e6], [6.0e6, 0.0, 0.0]]))
    M = torch.as_tensor(bond_matrix(th, ph))
    c = love_cij(t(kv).expand(2), t(kh).expand(2), t(mv).expand(2), t(mh).expand(2),
                 t(eta).expand(2), M)
    g = lambda i, j, p: float(c[CIJ.index((i - 1, j - 1)), p])
    for (i, j), want in {(3, 3): C, (1, 1): A, (2, 2): A, (4, 4): L, (5, 5): L, (6, 6): N,
                         (1, 2): A - 2 * N, (1, 3): F, (2, 3): F}.items():
        assert g(i, j, 0) == pytest.approx(want, rel=1e-9)
    for (i, j), want in {(1, 1): C, (2, 2): A, (3, 3): A, (6, 6): L, (5, 5): L, (4, 4): N,
                         (2, 3): A - 2 * N, (1, 2): F, (1, 3): F}.items():
        assert g(i, j, 1) == pytest.approx(want, rel=1e-9)
    rng = np.random.default_rng(0)
    th, ph = rng.uniform(0, np.pi, 5), rng.uniform(-np.pi, np.pi, 5)
    ci = love_cij(t(kv).expand(5), t(kv).expand(5), t(mv).expand(5), t(mv).expand(5),
                  torch.ones(5, dtype=torch.float64), torch.as_tensor(bond_matrix(th, ph)))
    lam = kv - 2 / 3 * mv
    iso = {(i, j): (lam + 2 * mv if i == j < 3 else lam if (i < 3 and j < 3) else
                    mv if i == j else 0.0) for i, j in CIJ}
    for k, ij in enumerate(CIJ):
        assert torch.allclose(ci[k], torch.full((5,), iso[ij], dtype=torch.float64), atol=1e-14)


def test_transverse_with_isotropic_moduli_is_the_isotropic_solver():
    """TI elements whose horizontal moduli equal the vertical ones (eta = 1) give the
    isotropic force (only the operation order differs)."""
    mesh, fluid, rho, kappa, mu, _ = _box()
    tel = ~fluid & (mesh.z_e.flatten(1).mean(1) < 2000)
    ti = {"elements": tel, "kappah": kappa, "muh": mu, "eta": torch.ones_like(kappa)}
    eq = GlobeSEM3D.build(mesh, fluid, rho, kappa, mu, transverse=ti)
    ref = GlobeSEM3D.build(mesh, fluid, rho, kappa, mu)
    assert eq.ti.elements.numel() == int(tel.sum())
    g = torch.Generator().manual_seed(4)
    u = [torch.randn(eq.mesh.n_global, generator=g, dtype=torch.float64) for _ in range(3)]
    for a, b in zip(eq.solid_force(*u), ref.solid_force(*u)):
        assert torch.allclose(a, b, rtol=0, atol=1e-12 * float(b.abs().max()))


def test_gravity_tables():
    """g(r) of PREM's density on 70 000 radii: PREM's g at the surface, CMB and ICB,
    dg/dr = 4 pi G rho - 2 g / r between, and g the integral of the density (quadrature)."""
    tab = gravity_tables()
    si = EARTH_R * math.pi * 6.67384e-11 * 5514.3          # g_nd -> m/s^2
    i = tab.index(np.array([1.0, 3480e3 / EARTH_R, 1221.5e3 / EARTH_R]))
    assert -tab.minus_g[i[0]] * si == pytest.approx(9.83, abs=0.01)
    assert tab.g_cmb * si == pytest.approx(10.69, abs=0.01)
    assert tab.g_icb * si == pytest.approx(4.40, abs=0.01)
    j = tab.index(np.array([0.7]))[0]                       # mid-mantle
    g = -tab.minus_g
    num = (g[j + 1] - g[j - 1]) / (tab.r[j + 1] - tab.r[j - 1])
    assert -tab.minus_dg[j] == pytest.approx(num, rel=1e-4)
    from scipy.integrate import quad
    from sweep.sem.globe.gravity import density_nd, gravity_nd
    for x in (0.1, 0.3, 0.5462, 0.7, 0.95, 1.0):
        pts = [b for b in (1221.5e3, 3480e3, 3630e3, 5600e3, 5701e3, 5771e3, 5971e3, 6151e3,
                           6291e3, 6346.6e3, 6356e3) if b / EARTH_R < x]
        m = quad(lambda s: float(density_nd(np.array([s]))[0]) * s * s, 0.0, x,
                 points=[b / EARTH_R for b in pts] or None, limit=200, epsabs=0, epsrel=1e-12)[0]
        assert gravity_nd(np.array([x]))[0][0] == pytest.approx(4 * m / x ** 2, rel=1e-11)


def test_tiny_globe_with_gravity_runs():
    """Cowling gravity on a coarse Earth: the step stays bounded and the records
    differ from the run without gravity."""
    mesh, region = cubed_sphere_mesh(4)
    p = prem_on_mesh(mesh)
    cmt = CMTSolution("bolivia", 0.0, 60.0, -13.82, -67.25, 647.1,
                      -7.59e27, 7.75e27, -1.6e26, -2.503e28, 4.2e26, -2.48e27)
    st = [Station("XX", "A", -30.0, -60.0, 0.0, 0.0)]
    vp = torch.sqrt((p["kappa"] + 4.0 / 3.0 * p["mu"]) / p["rho"])
    dt = time_step(mesh, vp)
    recs = []
    for grav in (False, True):
        eq = GlobeSEM3D.build(mesh, region == 2, p["rho"], p["kappa"], p["mu"], gravity=grav)
        recs.append(simulate(eq, [cmt], st, dt=dt, nt=300).data)
    assert np.isfinite(recs[1]).all()
    assert np.abs(recs[1]).max() < 10 * np.abs(recs[0]).max()
    assert np.abs(recs[1] - recs[0]).max() > 1e-6 * np.abs(recs[0]).max()


def test_rotation_coriolis_kick():
    """SPECFEM's ROTATION: from rest (no force), a uniform horizontal velocity turns by
    the Coriolis term 2 Omega (v_y, -v_x, 0) of the velocity before the kick; the
    fluid's memory arrays stay zero while chi does, and the step counter advances."""
    from sweep.sem.globe.constants import OMEGA_EARTH
    mesh, region = cubed_sphere_mesh(2)
    p = prem_on_mesh(mesh)
    eq = GlobeSEM3D.build(mesh, region == 2, p["rho"], p["kappa"], p["mu"], rotation=True)
    assert eq.rotation == OMEGA_EARTH
    st = list(eq.init_state(10.0, "cpu", torch.float64))
    assert len(st) == 11 and st[8].shape == eq.fluid_mesh.ibool.shape
    st[4] = torch.full_like(st[4], 2.0)              # v_x
    st[5] = torch.full_like(st[5], -1.0)             # v_y
    zero = [torch.zeros_like(st[0])] * 3
    out = eq.step(tuple(st), zero, 10.0)
    f = 2 * OMEGA_EARTH * 10.0
    assert torch.allclose(out[4], torch.full_like(st[4], 2.0 + f * -1.0), rtol=0, atol=1e-15)
    assert torch.allclose(out[5], torch.full_like(st[5], -1.0 - f * 2.0), rtol=0, atol=1e-15)
    assert torch.equal(out[6], torch.zeros_like(st[6]))
    assert not out[8].any() and not out[9].any() and float(out[10]) == 1.0


def test_ocean_load_takes_the_normal_acceleration():
    """SPECFEM's compute_coupling_ocean: at a surface node a force along the normal
    accelerates M + water, one across it accelerates M alone."""
    from sweep.sem.globe.ocean import ocean_load
    mesh, region = cubed_sphere_mesh(2)
    p = prem_on_mesh(mesh)
    oc = ocean_load(mesh)
    eq = GlobeSEM3D.build(mesh, region == 2, p["rho"], p["kappa"], p["mu"], ocean=oc)
    k = 3
    node, n = int(eq.ocean.nodes[k]), eq.ocean.normal[k]
    t = torch.linalg.cross(n, torch.tensor([0.0, 0.0, 1.0], dtype=n.dtype))
    t = t / t.norm()
    st = eq.init_state(10.0, "cpu", torch.float64)
    for f, mass in ((n, eq.mass[node] + eq.ocean.water[k]), (t, eq.mass[node])):
        src = [torch.zeros_like(st[0]).index_fill(0, torch.tensor([node]), float(f[c]))
               for c in range(3)]
        out = eq.step(st, src, 10.0)
        v = torch.stack([out[4][node], out[5][node], out[6][node]])
        want = 10.0 * f / mass
        assert torch.allclose(v, want, rtol=1e-12, atol=1e-12 * float(want.abs().max()))
    assert float(eq.ocean.water.sum()) > 0


@pytest.mark.parametrize("attenuated", [False, True])
def test_full_anisotropy_reduces_to_isotropy_and_ti(attenuated):
    """An isotropic c_ij through the anisotropic path gives the isotropic solver's force
    (with attenuation SPECFEM's two radial-frame shifts give back mu_U), and PREM's TI
    tensor given as c_ij the TI path's."""
    from sweep.sem.globe import prem_ti_on_mesh
    mesh, region = cubed_sphere_mesh(2)
    p = prem_ti_on_mesh(mesh)
    fluid = torch.as_tensor(region == 2)
    k, m = p["kappa"], p["mu"]
    iso = {(0, 0): k + 4 / 3 * m, (1, 1): k + 4 / 3 * m, (2, 2): k + 4 / 3 * m,
           (0, 1): k - 2 / 3 * m, (0, 2): k - 2 / 3 * m, (1, 2): k - 2 / 3 * m,
           (3, 3): m, (4, 4): m, (5, 5): m}
    cij = torch.stack([iso.get(ij, torch.zeros_like(k)) for ij in CIJ])
    att = (q_attenuation(p["qmu"][~fluid], specfem_period_band(2)) if attenuated else None)
    ref = GlobeSEM3D.build(mesh, fluid, p["rho"], k, m, attenuation=att)
    an = GlobeSEM3D.build(mesh, fluid, p["rho"], k, m, attenuation=att,
                          anisotropy={"elements": ~fluid, "cij": cij})
    g = torch.Generator().manual_seed(0)
    u = [torch.randn(ref.mesh.n_global, generator=g, dtype=torch.float64) for _ in range(3)]
    R = (torch.zeros((att.n_sls, 5) + tuple(ref.mesh.ibool.shape)) if ref._mem else None)
    for a, b in zip(ref.solid_force(*u, R=R), an.solid_force(*u, R=R)):
        assert float((a - b).norm() / a.norm()) < 1e-14
    assert torch.allclose(ref._mu_s, an._mu_s, rtol=1e-14, atol=0)
    if not attenuated:
        tel = torch.as_tensor(p["tiso"])
        ti = GlobeSEM3D.build(mesh, fluid, p["rho"], k, m, transverse={
            "elements": tel, "kappah": p["kappah"], "muh": p["muh"], "eta": p["eta"]})
        full = torch.zeros((21,) + tuple(k.shape), dtype=torch.float64)
        full[:, tel] = ti._cij
        an2 = GlobeSEM3D.build(mesh, fluid, p["rho"], k, m,
                               anisotropy={"elements": tel, "cij": full})
        for a, b in zip(ti.solid_force(*u), an2.solid_force(*u)):
            assert torch.equal(a, b)


def test_force_solution_and_time_functions(tmp_path):
    """SPECFEM's FORCESOLUTION (Fortran 'd' exponents), the force's load (its nodal sum
    is factor times the unit direction, East/North/up mapped through the local frame),
    and its time functions and t0."""
    from sweep.sem.globe import (ForceSolution, force_source_array, read_forcesolution,
                                 source_time_function, source_timing)
    from sweep.sem.globe.geo import local_nez
    f = tmp_path / "FORCESOLUTION"
    f.write_text("FORCE  001\ntime shift:     0.0000\nhalf duration:  50.0\n"
                 "latorUTM:       -13.8200\nlongorUTM:      -67.2500\ndepth:          100.0000\n"
                 "source time function:            0\nfactor force source:             1.d20\n"
                 "component dir vect source E:     1.d0\ncomponent dir vect source N:     0.5d0\n"
                 "component dir vect source Z_UP: -1.d0\n")
    (fs,) = read_forcesolution(f)
    assert (fs.stf, fs.factor, fs.east, fs.north, fs.up) == (0, 1e20, 1.0, 0.5, -1.0)
    mesh, region = cubed_sphere_mesh(4)
    p = prem_on_mesh(mesh)
    eq = GlobeSEM3D.build(mesh, region == 2, p["rho"], p["kappa"], p["mu"])
    e, F, info = force_source_array(eq.mesh, fs)
    d = np.array([0.5, 1.0, -1.0]) / 1.5                 # (N, E, Z), normalised
    nez = local_nez(fs.latitude, fs.longitude)
    want = 1e20 * (nez[0] * d[0] + nez[1] * d[1] + nez[2] * d[2])
    assert np.allclose(F.sum((1, 2, 3)).numpy(), want, rtol=1e-12, atol=1e8)
    dt = 1.0
    t0, hdur, _ = source_timing([fs], dt)
    assert t0 == pytest.approx(75.0) and hdur[0] == 50.0           # 1.5 hdur
    t = np.arange(-400, 400) * dt
    g = source_time_function(fs, t, hdur[0])
    assert g.sum() * dt == pytest.approx(1.0, rel=1e-6)          # a unit-area Gaussian
    r = ForceSolution("r", 0.0, 0.01, 0.0, 0.0, 10.0, 1, 1.0, 0.0, 0.0, 1.0)
    t0r, hr, _ = source_timing([r], dt)
    assert t0r == pytest.approx(120.0)                            # 1.2 / f0
    rk = source_time_function(r, t, hr[0])
    assert rk[400] == 1.0 and rk.sum() * dt == pytest.approx(0.0, abs=1e-6)
    with pytest.raises(ValueError):
        source_timing([fs, CMTSolution("c", 0.0, 10.0, 0.0, 0.0, 10.0, 1, 1, 1, 0, 0, 0)], dt)


def test_tiny_globe_end_to_end():
    """A coarse Earth, PREM, a deep CMT and two stations: the records move and the
    time axis is SPECFEM's ((k + 1) dt - t0). (nex=2 is too coarse to be a sphere:
    its Q2 surface strays 14 km, more than a crust element is thick.)"""
    mesh, region = cubed_sphere_mesh(4)
    p = prem_on_mesh(mesh)
    eq = GlobeSEM3D.build(mesh, region == 2, p["rho"], p["kappa"], p["mu"])
    cmt = CMTSolution("bolivia", 0.0, 60.0, -13.82, -67.25, 647.1,
                      -7.59e27, 7.75e27, -1.6e26, -2.503e28, 4.2e26, -2.48e27)
    st = [Station("XX", "A", -30.0, -60.0, 0.0, 0.0), Station("XX", "B", 20.0, 30.0, 0.0, 0.0)]
    vp = torch.sqrt((p["kappa"] + 4.0 / 3.0 * p["mu"]) / p["rho"])
    dt = time_step(mesh, vp)
    rec = simulate(eq, [cmt], st, dt=dt, nt=200)
    assert rec.data.shape == (2, 200, 3)
    assert np.isfinite(rec.data).all() and np.abs(rec.data).max() > 0
    assert rec.time[0] == pytest.approx(dt - rec.t0)


def _tiny_globe():
    mesh, region = cubed_sphere_mesh(4)
    p = prem_on_mesh(mesh)
    eq = GlobeSEM3D.build(mesh, region == 2, p["rho"], p["kappa"], p["mu"])
    dt = time_step(mesh, torch.sqrt((p["kappa"] + 4.0 / 3.0 * p["mu"]) / p["rho"]))
    return mesh, eq, dt


def test_whole_earth_fields_of_a_state():
    """GlobeSEM3D.whole_earth: a linear potential's outer-core field is grad chi +
    chi grad ln rho to rounding (the GLL derivative of a linear field is exact on the Q2
    elements), the solid's is its nodes' values, a CMB/ICB node takes the solid's."""
    mesh, eq, _ = _tiny_globe()
    state = list(eq.init_state(0.1, "cpu", torch.float64))
    xyz_f = mesh.xyz_global[eq.fluid_node]
    gl = eq.grad_ln_rho if eq.grad_ln_rho is not None else torch.zeros_like(xyz_f)
    inner = ~torch.isin(eq.fluid_node, eq.solid_node)
    f64 = lambda *v: torch.tensor(v, dtype=torch.float64)
    cases = (("displacement", 0, 3, f64(1.0, -2.0, 0.5), (1.0, 2.0, 3.0)),
             ("velocity", 4, 7, f64(0.3, 0.2, -1.0), (-1.0, 0.5, 4.0)))
    for what, ks, kf, grad, solid in cases:
        state[kf] = xyz_f @ grad
        for d in range(3):
            state[ks + d] = torch.full_like(state[ks + d], solid[d])
        w = eq.whole_earth(state, what)
        assert w.shape == (3, mesh.n_global)
        want = grad[:, None] + state[kf][None] * gl.T
        got = w[:, eq.fluid_node]
        assert torch.allclose(got[:, inner], want[:, inner], rtol=0,
                              atol=1e-10 * want.abs().max())
        assert torch.equal(w[:, eq.solid_node],
                           torch.tensor(solid, dtype=w.dtype)[:, None].expand(3, len(eq.solid_node)))
    with pytest.raises(ValueError, match="displacement"):
        eq.whole_earth(state, "pressure")


def test_snapshots_of_the_whole_earth():
    """simulate(snapshot_times=...): the whole Earth at the mesh's nodes, the two fields
    tied by the kick-drift: (u after step k+1 - u after step k) / dt is the velocity
    after step k+1, in the solid and in the outer core (a source 40 km above the CMB,
    k 15 s after the origin)."""
    mesh, eq, dt = _tiny_globe()
    k = int((15.0 + 7.5) / dt)                       # t0 = 1.5 half durations = 7.5 s
    cmt = CMTSolution("deep", 0.0, 5.0, -13.82, -67.25, 2850.0,
                      -7.59e27, 7.75e27, -1.6e26, -2.503e28, 4.2e26, -2.48e27)
    st = [Station("XX", "A", -30.0, -60.0, 0.0, 0.0)]
    run = lambda **kw: simulate(eq, [cmt], st, dt=dt, nt=k + 2, snapshot_times=[k, k + 1], **kw)[1]
    u, v = run(), run(snapshot_field="velocity")
    assert u.shape == v.shape == (2, 3, mesh.n_global)
    assert torch.allclose((u[1] - u[0]) / dt, v[1], rtol=0, atol=1e-9 * v[1].abs().max())
    assert v[1][:, eq.fluid_node].abs().max() > 1e-3 * v[1].abs().max()   # the outer core moves
    with pytest.raises(ValueError, match="snapshot_field needs"):
        simulate(eq, [cmt], st, dt=dt, nt=2, snapshot_field="velocity")


# stations in each of three lateral column parts (sweep.sem.globe.dd.column_parts) of the
# NEX 4 Earth: A, B in the source's, C, D in the others' (in the other of two parts B and D)
_DD_STATIONS = [("A", -13.82, -67.25), ("B", -13.82, -95.0), ("C", 40.0, 30.0), ("D", 10.0, 120.0)]


def _dd_case(stations=_DD_STATIONS, device="cpu"):
    """The Earth of the decomposition tests: NEX 4 with attenuation (memory variables),
    TI, gravity, rotation and an ocean, a CMT and ``stations``."""
    from sweep.sem.globe import prem_ti_on_mesh, specfem_period_band
    from sweep.sem.globe.ocean import ocean_load
    mesh, region = cubed_sphere_mesh(4, device=device)
    p = prem_ti_on_mesh(mesh)
    fluid = torch.as_tensor(region == 2)
    kw = dict(attenuation=q_attenuation(p["qmu"][~fluid.to(device)], specfem_period_band(4)),
              transverse={"elements": p["tiso"], "kappah": p["kappah"], "muh": p["muh"], "eta": p["eta"]},
              gravity=True, rotation=True, ocean=ocean_load(mesh))
    cmt = CMTSolution("bolivia", 0.0, 60.0, -13.82, -67.25, 647.1,
                      -7.59e27, 7.75e27, -1.6e26, -2.503e28, 4.2e26, -2.48e27)
    st = [Station("XX", k, la, lo, 0.0, 0.0) for k, la, lo in stations]
    dt = time_step(mesh, torch.sqrt((p["kappa"] + 4.0 / 3.0 * p["mu"]) / p["rho"]))
    return mesh, fluid, p, kw, cmt, st, dt


def _dd_run(case, nt=24, n_tile=0, **kw_sim):
    """``(records, d/d(rho, kappa, mu) of their sum of squares, the equation)``; ``n_tile``:
    the step over element tiles of that size (sweep.sem.globe.tiles), uncompiled."""
    mesh, fluid, p, kw, cmt, st, dt = case
    leaves = [p[k].detach().clone().requires_grad_() for k in ("rho", "kappa", "mu")]
    eq = GlobeSEM3D.build(mesh, fluid, *leaves, **kw)
    if n_tile:
        from sweep.sem.globe.tiles import tiled
        eq = tiled(eq, n_tile, compile=False)
    rec = simulate(eq, [cmt], st, dt=dt, nt=nt, **kw_sim)
    (rec.seis ** 2).sum().backward()
    return rec.data, [l.grad for l in leaves], eq


def _dd_errors(one, g_one, dd, g_dd, eq, fluid, nparts):
    """The decomposed run's differences from the one-part run, each relative to its own
    scale: per station (its records' peak) and per part and parameter (the gradient's
    norm on the part's elements). Within the few steps of a test the records and the
    gradients away from the source's part are many orders of magnitude smaller than in
    it, so a difference relative to all of them would not see those parts at all."""
    from sweep.sem.globe.dd import column_parts
    peak = np.abs(one).max(axis=(1, 2))
    per_station = np.abs(dd - one).max(axis=(1, 2)) / peak
    ps, pf = column_parts(eq, nparts)
    part = np.zeros(len(fluid), dtype=np.int64)
    part[~fluid.numpy()], part[fluid.numpy()] = ps, pf
    part = torch.as_tensor(part, device=g_dd[0].device)
    per_part = [float((b[part == k] - a[part == k]).norm() / a[part == k].norm())
                for a, b in zip(g_one, g_dd) for k in range(nparts)]
    return per_station, per_part


def test_parts_reproduce_the_whole_earth():
    """The Earth cut into three lateral column parts (sweep.sem.globe.dd, here all on the
    CPU of one process) steps as one: every station's record and every part's gradient
    w.r.t. rho, kappa and mu agree with the one-part run to fp64 rounding; each part
    holds a station, the parts balance, and every CMB/ICB point's two elements share a
    part."""
    from sweep.sem.globe.dd import column_parts
    from sweep.sem.globe.sources import station_receivers
    case = _dd_case()
    one, g_one, eq = _dd_run(case)
    ps, pf = column_parts(eq, 3)
    stamps, _, _ = station_receivers(eq.mesh, case[5])
    assert sorted({int(ps[s.elem_id]) for s in stamps}) == [0, 1, 2]
    assert np.bincount(ps).min() > 0.9 * np.bincount(ps).max()
    assert (pf[eq.ifc.fluid_elem.numpy()] == ps[eq.ifc.solid_elem.numpy()]).all()
    dd, g_dd, _ = _dd_run(case, devices=["cpu"] * 3)
    per_station, per_part = _dd_errors(one, g_one, dd, g_dd, eq, case[1], 3)
    assert (per_station < 1e-12).all(), per_station
    assert max(per_part) < 1e-12, per_part


def _ranks_worker(rank, world, port, ref, out):
    """One rank of :func:`test_ranks_reproduce_the_whole_earth` (gloo, uncompiled);
    writes ``ok`` or the traceback to ``out/<rank>``."""
    import traceback
    import torch.distributed as dist
    from sweep.propagator import EagerOptions
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    torch.set_num_threads(2)
    outcome = "ok"
    try:
        dist.init_process_group("gloo", rank=rank, world_size=world)
        one, *g_one = torch.load(ref)
        case = _dd_case(_DD_STATIONS[:1] + [("E", -13.0, -68.0)])
        for n_tile, chunk in ((0, None), (0, 8), (60, None), (60, 8)):
            dd, g_dd, eq = _dd_run(case, devices="dist", checkpoint_chunk=chunk, n_tile=n_tile,
                                   eager_options=EagerOptions(use_compile=False))
            per_station, per_part = _dd_errors(one.numpy(), g_one, dd, g_dd, eq, case[1], world)
            tol = 1e-10 if n_tile else 1e-12       # the tiles add a node's shares in their order
            assert (per_station < tol).all(), (n_tile, chunk, per_station)
            assert max(per_part) < tol, (n_tile, chunk, per_part)
    except Exception:
        outcome = traceback.format_exc()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    with open(os.path.join(out, str(rank)), "w") as f:
        f.write(outcome)


def test_ranks_reproduce_the_whole_earth(tmp_path):
    """The same Earth on two gloo ranks, one CPU process per part (devices='dist'):
    every rank gets the whole record and, from a backward of its loss, the whole
    gradient, as one process does -- with the whole graph and checkpointed. The source
    and both stations are in one part, so the other rank's loss reads constants only:
    its backward still has to send the adjoint across, and the gradient on its part,
    which only the messages carry, is checked on its own scale. The same with the step
    over element tiles: each rank steps its part's tiles, the sums between their stages."""
    import socket
    import torch.multiprocessing as mp
    one, g_one, _ = _dd_run(_dd_case(_DD_STATIONS[:1] + [("E", -13.0, -68.0)]))
    ref = tmp_path / "ref.pt"
    torch.save([torch.as_tensor(one)] + g_one, ref)
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_ranks_worker, args=(r, 2, port, str(ref), str(tmp_path)))
             for r in range(2)]
    for pr in procs:
        pr.start()
    for pr in procs:
        pr.join(timeout=300)
    for pr in procs:
        if pr.is_alive():
            pr.terminate()
    out = {r: (tmp_path / str(r)).read_text() if (tmp_path / str(r)).exists()
           else f"no outcome (exit code {procs[r].exitcode})" for r in range(2)}
    bad = {r: o for r, o in out.items() if o != "ok"}
    assert not bad, "\n".join(f"rank {r}:\n{o}" for r, o in bad.items())


def _cuda_ranks_worker(rank, world, port, ref, out):
    """One rank of :func:`test_cuda_ranks_replay_their_chunks_as_graphs` (NCCL, a card
    each); writes ``ok`` or the traceback to ``out/<rank>``."""
    import traceback
    import warnings
    import torch.distributed as dist
    import sweep.sem.globe.dd as dd
    from sweep.propagator import EagerOptions
    from sweep.sem.globe.solver import GlobeSEM3D as G
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    outcome = "ok"
    try:
        torch.cuda.set_device(rank)
        dist.init_process_group("nccl", rank=rank, world_size=world)
        one, *g_one = torch.load(ref)
        g_one = [g.cuda() for g in g_one]
        case = _dd_case(_DD_STATIONS[:1] + [("E", -13.0, -68.0)], device="cuda")
        replays, real = [], dd._PartRollout._replay

        def spy(self, graph, chunk):
            replays.append(graph is not None)
            return real(self, graph, chunk)
        dd._PartRollout._replay = spy

        def check(what, **kw):
            del replays[:]
            rec, g_dd, eq = _dd_run(case, devices="dist", **kw)
            per_station, per_part = _dd_errors(one.numpy(), g_one, rec, g_dd, eq, case[1], world)
            assert (per_station < 1e-12).all(), (what, per_station)
            assert max(per_part) < 1e-12, (what, per_part)

        plain = EagerOptions(use_compile=False)
        check("graphs", checkpoint_chunk=8, eager_options=plain)
        assert replays == [True, True], replays          # the forward's and the backward's
        mesh, fluid, p, kw, cmt, st, dt = case
        del replays[:]
        with torch.no_grad():                            # a forward alone: one graph, 24 steps
            rec = simulate(GlobeSEM3D.build(mesh, fluid, p["rho"], p["kappa"], p["mu"], **kw),
                           [cmt], st, dt=dt, nt=24, devices="dist", eager_options=plain)
        assert replays == [True], replays
        assert (np.abs(rec.data - one.numpy()).max((1, 2)) < 1e-12 * np.abs(one.numpy()).max((1, 2))).all()
        check("compiled", checkpoint_chunk=8, eager_options=EagerOptions())
        assert replays == [True, True], replays
        # the step over element tiles, each rank its part's, and the checkpoints in pinned
        # host memory: the same records and gradients (a node's shares added in the tiles' order)
        for what, kw in (("tiles", {}), ("tiles, host", {"checkpoint_storage": "host"}),
                         ("host", {"checkpoint_storage": "host", "n_tile": 0})):
            del replays[:]
            rec, g_dd, eq = _dd_run(case, devices="dist", checkpoint_chunk=8,
                                    **{"n_tile": 60, "eager_options": plain, **kw})
            per_station, per_part = _dd_errors(one.numpy(), g_one, rec, g_dd, eq, case[1], world)
            assert (per_station < 1e-10).all(), (what, per_station)
            assert max(per_part) < 1e-10, (what, per_part)
            assert replays == [] if "host" in what else replays == [True, True], (what, replays)
        # a rank whose step cannot be captured (a host sync): every rank runs its chunks
        # from Python, with the same result, and the process is left as it was
        phase = G.phase_update

        def syncing(self, *a):
            if rank == 1 and float(a[0][0].abs().sum()) < 0:     # the .item() is the point
                raise AssertionError
            return phase(self, *a)
        G.phase_update = syncing
        stream = torch.cuda.current_stream()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            check("fallback", checkpoint_chunk=8, eager_options=plain)
        G.phase_update = phase
        assert any("could not be captured as CUDA graphs" in str(w.message) for w in caught)
        assert replays == [False, False] and dd._GRAPHS_FAILED, replays
        torch.rand(4, device="cuda")                     # the CUDA generator out of capture mode
        assert torch.cuda.current_stream() == stream
    except Exception:
        outcome = traceback.format_exc()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    with open(os.path.join(out, str(rank)), "w") as f:
        f.write(outcome)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA devices")
def test_cuda_ranks_replay_their_chunks_as_graphs(tmp_path):
    """The Earth of :func:`test_ranks_reproduce_the_whole_earth` on two CUDA ranks (NCCL, a
    card each): a checkpointed gradient replays each rank's chunks of steps as CUDA graphs
    with the sums' messages inside, and so does a forward alone, uncompiled and compiled;
    the records and every part's gradient agree with one device's to fp64 rounding. A rank
    whose step cannot be captured makes both run their chunks from Python, with the same
    result."""
    import socket
    import torch.multiprocessing as mp
    one, g_one, _ = _dd_run(_dd_case(_DD_STATIONS[:1] + [("E", -13.0, -68.0)], device="cuda"))
    ref = tmp_path / "ref.pt"
    torch.save([torch.as_tensor(one)] + [g.cpu() for g in g_one], ref)
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_cuda_ranks_worker, args=(r, 2, port, str(ref), str(tmp_path)))
             for r in range(2)]
    for pr in procs:
        pr.start()
    for pr in procs:
        pr.join(timeout=600)
    for pr in procs:
        if pr.is_alive():
            pr.terminate()
    out = {r: (tmp_path / str(r)).read_text() if (tmp_path / str(r)).exists()
           else f"no outcome (exit code {procs[r].exitcode})" for r in range(2)}
    bad = {r: o for r, o in out.items() if o != "ok"}
    assert not bad, "\n".join(f"rank {r}:\n{o}" for r, o in bad.items())


def test_eager_options_default_compiles_and_refuses_what_it_would_ignore(monkeypatch):
    """simulate(impl='eager') compiles its step by default, as PropSEM (the suite's
    conftest swaps in an uncompiled default; this checks the real one); options the
    step would ignore are refused, and so is eager_options with impl='c'."""
    import importlib
    gs = importlib.import_module("sweep.sem.globe.simulate")   # the module (the package exports the function)
    from sweep.propagator import EagerOptions
    monkeypatch.setattr(gs, "_DEFAULT_EAGER_OPTIONS", None)
    assert gs._resolve_eager_options(None, None, "cpu").use_compile
    assert not gs._resolve_eager_options({"use_compile": False}, None, "cpu").use_compile
    with pytest.raises(NotImplementedError, match="steps_per_call"):
        gs._resolve_eager_options(EagerOptions(steps_per_call=4), None, "cpu")
    with pytest.raises(ValueError, match="CUDA graphs"):
        gs._resolve_eager_options(EagerOptions(compile_mode="reduce-overhead"), 10, "cuda")
    mesh, region = cubed_sphere_mesh(4)
    p = prem_on_mesh(mesh)
    eq = GlobeSEM3D.build(mesh, region == 2, p["rho"], p["kappa"], p["mu"])
    cmt = CMTSolution("x", 0.0, 60.0, 0.0, 0.0, 100.0, 1e25, 1e25, 1e25, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="only be used with impl='eager'"):
        simulate(eq, [cmt], [Station("XX", "A", 10.0, 0.0, 0.0, 0.0)], dt=1.0, nt=2, impl="c",
                 eager_options=EagerOptions(use_compile=False))


@pytest.mark.parametrize("spec", ["xX,ezyX->ezyx", "yY,ezYx->ezyx", "zZ,eZyx->ezyx",
                                  "Xx,ezyX->ezyx", "Yy,ezYx->ezyx", "Zz,eZyx->ezyx"])
def test_gll_contractions_and_their_transposes(spec):
    """The compiled step's GLL contractions: the multiply-adds with D's entries as
    constants are the einsum to the bit, and _GLLContract's derivative (the contraction
    with D's transpose) is the true one (gradcheck on the einsum, fp64)."""
    from sweep.sem.basis.gll import gll_nodes_weights, lagrange_derivative_matrix
    from sweep.sem.globe.solver import _GLLContract, _deriv, _unrolled
    Dv = _deriv(lagrange_derivative_matrix(gll_nodes_weights(4, dtype=torch.float64)[0]))
    F = torch.randn(3, 5, 5, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    ref = torch.einsum(spec, Dv.t, F)
    got = _unrolled(spec, Dv.c, F)
    # the same products summed in the same order as contract()'s multiply-adds
    from sweep.sem._assembly import _contract_unrolled
    assert torch.equal(got, _contract_unrolled(spec, Dv.t, F))
    assert torch.allclose(got, ref, rtol=0, atol=1e-13 * float(ref.abs().max()))
    F.requires_grad_()
    assert torch.autograd.gradcheck(lambda f: _GLLContract.apply(Dv.t, f, spec, Dv.c), (F,))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="compiling on the CPU takes minutes")
@pytest.mark.parametrize("physics", ["elastic", "full"])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_compiled_eager_step_matches_uncompiled(dtype, physics):
    """torch.compile fuses the step's operations but computes the same: records and
    the gradient with respect to mu agree with the uncompiled step to rounding -- in
    fp32, where the compiled backward contracts with the transposed contractions
    (solver._GLLContract), and in fp64, where it takes d/dxi as a GEMM; elastic, and with
    every physics term (transverse isotropy, memory variables, gravity, rotation, ocean)."""
    import dataclasses
    from sweep.propagator import EagerOptions
    from sweep.sem.globe import prem_ti_on_mesh
    from sweep.sem.globe.ocean import ocean_load

    def cast(x):
        if torch.is_tensor(x) and x.is_floating_point():
            return x.to(dtype)
        if dataclasses.is_dataclass(x) and not isinstance(x, type):
            return type(x)(**{f.name: cast(getattr(x, f.name)) for f in dataclasses.fields(x)})
        return x
    mesh, region = cubed_sphere_mesh(4, device="cuda")
    p = prem_on_mesh(mesh) if physics == "elastic" else prem_ti_on_mesh(mesh)
    fluid = torch.as_tensor(region == 2, device="cuda")
    kw = {}
    if physics == "full":
        kw = dict(attenuation=q_attenuation(p["qmu"][~fluid], specfem_period_band(4)),
                  transverse={"elements": p["tiso"], "kappah": p["kappah"], "muh": p["muh"],
                              "eta": p["eta"]},
                  gravity=True, rotation=True, ocean=ocean_load(mesh))
    # a moment 1e20 times a real one: in 40 steps the record is 1e-24 m of a real one,
    # whose gradient in SI units underflows fp32 (the problem is linear)
    cmt = CMTSolution("x", 0.0, 60.0, -13.8, -67.3, 600.0,
                      *(1e20 * m for m in (-7.6e27, 7.8e27, -1.6e26, -2.5e28, 4.2e26, -2.5e27)))
    st = [Station("XX", "A", 30.0, -60.0, 0.0, 0.0)]
    dt = time_step(mesh, torch.sqrt((p["kappa"] + 4.0 / 3.0 * p["mu"]) / p["rho"]))
    out = {}
    for compiled in (False, True):
        mu = p["mu"].clone().requires_grad_()
        eq = cast(GlobeSEM3D.build(mesh, fluid, p["rho"], p["kappa"], mu, **kw))
        rec = simulate(eq, [cmt], st, dt=dt, nt=40, eager_options=EagerOptions(use_compile=compiled))
        (rec.seis ** 2).sum().backward()
        out[compiled] = (rec.seis.detach(), mu.grad)
    tol = 1e-12 if dtype == torch.float64 else 1e-4
    for a, b in zip(out[False], out[True]):     # norms in fp64: the records' squares underflow fp32
        a, b = a.double(), b.double()
        assert float((a - b).norm() / a.norm()) < tol


def test_specfem_grad_ln_rho_table():
    """SPECFEM reads d ln(rho)/dr from a 70000-entry table at the nearest entry: in
    the outer core it is the outer core's, but a CMB node whose entry lies above
    the CMB takes the D'' layer's."""
    inside = np.array([[0.0, 0.0, 2500e3]])
    g = specfem_grad_ln_rho(inside)
    p = prem_iso(np.array([2500e3]), np.array([1]))
    assert g[0, 2] == pytest.approx(p["drho_dr"][0] / p["rho"][0], rel=1e-3)
    range_max = (EARTH_R + TOPO_MAXIMUM) / EARTH_R
    r_tab = np.floor(RCMB / EARTH_R / range_max * NRAD_GRAVITY + 0.5) / NRAD_GRAVITY * range_max
    layer = 2 if r_tab * EARTH_R > RCMB else 1
    q = prem_iso(np.array([r_tab * EARTH_R]), np.array([layer]))
    assert specfem_grad_ln_rho(np.array([[RCMB, 0.0, 0.0]]))[0, 0] == pytest.approx(
        q["drho_dr"][0] / q["rho"][0], rel=1e-12)


def _record(f, arr):
    b = np.ascontiguousarray(arr).tobytes()
    f.write(struct.pack("<i", len(b)) + b + struct.pack("<i", len(b)))


def test_specfem_interface_rho_per_reference_model():
    """The outer core's CMB/ICB densities SPECFEM couples with follow each model's reference
    1-D model: SEA1D (sea99) keeps PREM's, JP1D has IASP91's, 1066A and CCREM their own (CCREM's
    a double literal, the others float32-rounded)."""
    import numpy as np
    from sweep.sem.globe.specfem import specfem_interface_rho
    f32 = lambda a, b: (float(np.float32(a)), float(np.float32(b)))
    assert specfem_interface_rho("1D_isotropic_prem") == f32(9903.4384, 12166.5888)
    for m in ("1D_sea99", "sea99", "sea99_jp3d1994", "s40rts", "1D_transversely_isotropic_prem2"):
        assert specfem_interface_rho(m) == f32(9903.4384, 12166.5888), m
    for m in ("1D_iasp91", "1D_jp3d", "jp3d1994"):
        assert specfem_interface_rho(m) == f32(9900.2379, 12168.6383), m
    assert specfem_interface_rho("1D_1066a") == f32(9917.45, 12160.65)
    assert specfem_interface_rho("1D_ak135f_no_mud") == f32(9914.5, 12139.1)
    assert specfem_interface_rho("1D_CCREM") == (9913.1, 12147.8)
    assert specfem_interface_rho("s362ani") == f32(9903.48, 12166.35)
    from sweep.sem.globe.specfem import specfem_interface_radii
    assert specfem_interface_radii("1D_transversely_isotropic_prem") == (3480000.0, 1221500.0)
    assert specfem_interface_radii("1D_iasp91") == specfem_interface_radii("jp3d1994") == (3482000.0, 1217000.0)
    assert specfem_interface_radii("sea99") == (3485700.0, 1217100.0)
    assert specfem_interface_radii("s362ani") == (3479958.0, 1221491.0)
    assert specfem_interface_radii("s362ani_prem") == (3480000.0, 1221500.0)    # s362ani on PREM
    assert specfem_interface_rho("s362ani_prem") == f32(9903.4384, 12166.5888)
    # a crust suffix keeps the reference model
    assert specfem_interface_radii("1D_ref_onecrust") == (3479958.0, 1221491.0)
    assert specfem_interface_rho("1D_ref_onecrust") == f32(9903.48, 12166.35)
    assert specfem_interface_rho("1D_iasp91_1Dcrust") == f32(9900.2379, 12168.6383)


def test_gravity_tables_clamp_at_the_mesh_core_boundaries():
    """The fluid's -g/vp^2 is clamped 3 km inside the core boundaries the mesh has, and g for the
    CMB/ICB coupling read there: PREM's by default, IASP91's (CMB 3482 km, ICB 1217 km) when given."""
    import numpy as np
    from sweep.sem.globe.constants import EARTH_R
    from sweep.sem.globe.gravity import gravity_nd, gravity_tables
    a, b = gravity_tables(), gravity_tables(cmb=3482000.0, icb=1217000.0)
    r = a.r * EARTH_R
    inside = (r > 1224.5e3) & (r < 3477e3)              # away from both boundaries: the same
    assert np.array_equal(a.minus_rho_g_over_kappa[inside], b.minus_rho_g_over_kappa[inside])
    moved = (r > 3477.5e3) & (r < 3478.5e3)            # clamped for PREM, not for IASP91
    assert np.all(a.minus_rho_g_over_kappa[moved] == a.minus_rho_g_over_kappa[moved][0])
    assert not np.allclose(a.minus_rho_g_over_kappa[moved], b.minus_rho_g_over_kappa[moved])
    assert b.g_cmb == float(gravity_nd(np.array([3482000.0 / EARTH_R]))[0][0])
    assert a.g_cmb == float(gravity_nd(np.array([3480000.0 / EARTH_R]))[0][0])


def test_one_crust_follows_specfem_models(tmp_path):
    """SPECFEM's ONE_CRUST: every model with a 3-D crust (s362ani's family, PREM plus a 3-D
    crust, crust suffixes) has it, 1-D models and a _1Dcrust suffix do not; it reaches the
    EarthShape of a run."""
    from sweep.sem.globe.specfem import specfem_one_crust, specfem_shape
    on = ["s362ani", "S362ANI_PREM", "s362ani_3DQ", "transversely_isotropic_prem_plus_3D_crust_2.0",
          "s20rts", "1D_transversely_isotropic_prem_crust2.0", "1D_isotropic_prem_onecrust",
          "s362ani_acm"]
    off = ["1D_transversely_isotropic_prem", "1D_isotropic_prem", "1D_ref", "s362ani_1Dcrust"]
    assert all(specfem_one_crust(m) for m in on) and not any(specfem_one_crust(m) for m in off)
    assert not specfem_one_crust("s362ani", suppress_crustal_mesh=True)
    for model, want in (("s362ani", True), ("1D_transversely_isotropic_prem", False)):
        run = tmp_path / model
        (run / "DATA").mkdir(parents=True)
        (run / "DATA" / "Par_file").write_text(
            f"MODEL = {model}\nELLIPTICITY = .true.\nTOPOGRAPHY = .false.\nOCEANS = .false.\n")
        assert specfem_shape(str(run)).one_crust is want


def test_one_crust_gravity_and_ellipticity():
    """With ONE_CRUST the table density of the lower crust is the upper crust's, g is the
    same under the crust and lighter at the surface (the crust's mass), and the ellipticity
    moves; PREM's surface flattening is 1/301.5 (Radau)."""
    from sweep.sem.globe.constants import RHOAV, R_MIDDLE_CRUST, R_MOHO
    from sweep.sem.globe.gravity import gravity_tables
    from sweep.sem.globe.shape import EarthShape, ellipticity
    two, one = gravity_tables(False), gravity_tables(True)
    r = two.r * EARTH_R
    lower = (r > R_MOHO + 200.0) & (r < R_MIDDLE_CRUST - 200.0)
    elsewhere = (r < R_MOHO - 200.0) | (r > R_MIDDLE_CRUST + 200.0)
    assert np.allclose(two.rho[lower] * RHOAV, 2900.0) and np.allclose(one.rho[lower] * RHOAV, 2600.0)
    assert np.array_equal(two.rho[elsewhere], one.rho[elsewhere])
    deep = r < R_MOHO - 200.0
    assert np.array_equal(two.minus_g[deep], one.minus_g[deep])
    surf = np.argmin(np.abs(r - EARTH_R))
    d = (one.minus_g[surf] - two.minus_g[surf]) / two.minus_g[surf]
    assert -5e-4 < d < -5e-5                                      # g at the surface smaller
    e2, e1 = ellipticity(1.0, False), ellipticity(1.0, True)
    assert e1 != e2 and abs(e1 / e2 - 1) < 1e-3
    assert 1 / e2 == pytest.approx(301.53, abs=0.01)
    r = np.linspace(0.0, 1.0, 2001)
    e = ellipticity(r)
    assert np.all(np.diff(e) > 0) and 1.3 < e[-1] / e[0] < 1.45            # centre ~1/417
    a = EarthShape(ellipticity=True).point_xyz(40.0, 30.0, 600e3, source=True)
    b = EarthShape(ellipticity=True, one_crust=True).point_xyz(40.0, 30.0, 600e3, source=True)
    assert 0 < np.linalg.norm(a - b) < 50.0                       # metres


def one_crust_layers(nex):
    """Layer radii of a mesh with one crust element layer (no boundary at 15 km depth)."""
    from sweep.sem.globe.constants import R_MIDDLE_CRUST
    from sweep.sem.globe.mesher import PREM_DISCONTINUITIES, radial_layers
    return radial_layers(nex, radii=[r for r in PREM_DISCONTINUITIES if r != R_MIDDLE_CRUST])


def synthetic_topography():
    """A 1-degree SPECFEM grid: continents to 4 km and oceans to -6 km, with a ridge
    pattern that is steep in latitude across the equator (300 m a degree)."""
    from sweep.sem.globe.shape import Topography
    lat = 89.5 - np.arange(180.0)
    lon = 0.5 + np.arange(360.0)
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    g = (4500.0 * np.sin(np.radians(2 * LO)) * np.cos(np.radians(LA)) - 1000.0
         + 2000.0 * np.sin(np.radians(9 * LA)))
    return Topography(grid=g.astype(np.int16), resolution=60.0)


def test_one_crust_mesh_on_earth_shape():
    """A mesh with one crust element layer, its elements across PREM's 15 km depth, on an
    EarthShape: a flat one (zero topography, no ellipticity) leaves the mesh as built, to
    the bit; with ellipticity and topography it keeps the sphere's layers and radii, its
    surface nodes are where stations are placed (point_xyz: the elevation read at the
    node's own latitude, also within 4 km of the equator's plane), and the ocean load
    takes the water where the bathymetry is deeper than 50 m. PREM with two crust layers
    is refused on it; a spherical shape is kept for its one_crust (gravity)."""
    from sweep.sem.globe.ocean import ocean_load, water_height
    from sweep.sem.globe.prem import LAYER_INDEX, layer_of_elements, prem_ti_on_mesh
    from sweep.sem.globe.shape import EarthShape, Topography, geographic_latlon, mesh_shape
    from sweep.sem.mesh.hexn import face_corners, match_faces
    layers = one_crust_layers(4)
    sph, region = cubed_sphere_mesh(4, layers=layers, shape=EarthShape(one_crust=True))
    assert mesh_shape(sph).one_crust
    lay = layer_of_elements(sph, one_crust=True)
    assert (lay == LAYER_INDEX["upper_crust"]).sum() == 6 * 4 * 4
    flat = EarthShape(topography=Topography(np.zeros((180, 360), np.int16), 60.0))
    m0, _ = cubed_sphere_mesh(4, layers=layers, shape=flat)
    for m in (sph, m0):                       # PREM's two crusts: refused, stretched or not
        with pytest.raises(ValueError, match="one_crust=True"):
            prem_on_mesh(m)
    for k in ("ibool", "x_global", "y_global", "z_global", "x_e", "y_e", "z_e", "inv_J",
              "det_J", "w_jac"):
        assert torch.equal(getattr(m0, k), getattr(sph, k)), k
    assert np.array_equal(m0.labels["prem_layer"], lay)
    p0, ps = prem_ti_on_mesh(m0, one_crust=True), prem_ti_on_mesh(sph, one_crust=True)
    assert all(torch.equal(p0[k], ps[k]) for k in ("rho", "kappa", "mu", "kappah", "muh", "eta"))
    topo = synthetic_topography()
    shape = EarthShape(ellipticity=True, topography=topo, one_crust=True)
    mesh, _ = cubed_sphere_mesh(4, layers=layers, shape=shape)
    assert bool((mesh.det_J > 0).all()) and mesh_shape(mesh) is shape
    assert np.array_equal(mesh.labels["prem_layer"], lay)
    r_sph = torch.sqrt(sph.x_e ** 2 + sph.y_e ** 2 + sph.z_e ** 2).numpy()
    assert np.array_equal(mesh.labels["r_ref"], r_sph)
    _, boundary = match_faces(mesh)
    top = np.unique(face_corners(mesh)[boundary[:, 0], boundary[:, 1]])   # surface corners
    xyz, xs = (m.xyz_global[torch.as_tensor(top)].numpy() for m in (mesh, sph))
    unit = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True)
    assert np.abs(unit(xyz) - unit(xs)).max() < 1e-15                     # moved radially
    lat, lon = geographic_latlon(xyz)
    want = shape.point_xyz(lat, lon, np.zeros(len(top)), source=False)
    err = np.abs(np.linalg.norm(xyz, axis=1) - np.linalg.norm(want, axis=1))
    near = np.abs(xs[:, 2]) < 4e3
    assert err.max() < 1e-6 and near.sum() >= 16                          # metres
    oc = ocean_load(mesh, topo)
    h = water_height(mesh.xyz_global[oc.nodes].numpy(), topo)
    assert bool(((oc.water > 0) == torch.as_tensor(h > 0)).all())
    assert 0.2 < float((h > 0).mean()) < 0.8


def test_internal_topography_moves_the_400_and_670_faces():
    """SPECFEM's ``add_topography_410_650`` on the one-crust mesh: the element faces at
    400 and 670 km land at ``R + elevation`` (their own latitude and longitude) to 1e-6 m,
    the nodes between move linearly in the spherical radius, the 220 and 771 km faces and
    everything outside keep their bits, the spherical radii and PREM layers are kept
    (``r_ref``, ``prem_layer``: PREM's 400/670 jumps move with the faces), and with the
    ellipticity and the topography the order is SPECFEM's -- internal topography, then
    surface topography, then the ellipticity of the moved points. ``transition_zone``
    takes SPECFEM's ``model_s362ani_subtopo`` convention (km, positive down, at the
    colatitude). Bad interfaces and a wrongly shaped evaluator are refused."""
    from sweep.sem.globe.constants import R220, R400, R670, R771
    from sweep.sem.globe.prem import prem_ti_on_mesh
    from sweep.sem.globe.shape import (EarthShape, InternalTopography, ellipticity_factor,
                                       geographic_latlon, stretch_points)
    layers = one_crust_layers(4)
    sph, _ = cubed_sphere_mesh(4, layers=layers)
    f410 = lambda lat, lon: 1e3 * (-10.0 + 8.0 * np.sin(np.radians(2 * lon)) * np.cos(np.radians(lat)))
    f650 = lambda lat, lon: 1e3 * (17.9 - 6.0 * np.cos(np.radians(3 * lat)))
    it = InternalTopography.from_interfaces([(R400, f410), (R670, f650)], bottom=R771, top=R220)
    assert it.radii == (R670, R400)
    shape = EarthShape(internal_topography=it)
    assert not shape.spherical
    mesh, _ = cubed_sphere_mesh(4, layers=layers, shape=shape)
    assert bool((mesh.det_J > 0).all())
    X0 = torch.stack([sph.x_e, sph.y_e, sph.z_e], -1).numpy()
    X = torch.stack([mesh.x_e, mesh.y_e, mesh.z_e], -1).numpy()
    r0 = torch.sqrt(sph.x_e ** 2 + sph.y_e ** 2 + sph.z_e ** 2).numpy()
    assert np.array_equal(mesh.labels["r_ref"], r0)
    r = np.linalg.norm(X, axis=-1)
    lat, lon = geographic_latlon(X)
    unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
    nz = r0 > 0                                                            # not the centre
    assert np.abs(unit(X[nz]) - unit(X0[nz])).max() < 1e-15               # moved radially
    for R, f in ((R400, f410), (R670, f650)):
        on = np.abs(r0 - R) < 1e-6
        assert on.sum() == 2 * 6 * 4 * 4 * 9      # the face's anchors (the GLL nodes between stray)
        assert np.abs(r[on] - (R + f(lat[on], lon[on]))).max() < 1e-6     # metres
    band = (r0 > R771 + 1e-6) & (r0 < R220 - 1e-6)
    assert np.array_equal(X[~band], X0[~band])                             # 220, 771 and outside
    a = (r0 > R400) & (r0 < R220)
    g = (R220 - r0[a]) / (R220 - R400)
    assert np.abs(r[a] - r0[a] - g * f410(lat[a], lon[a])).max() < 1e-6
    b = (r0 > R670) & (r0 < R400)
    g = (R400 - r0[b]) / (R400 - R670)
    assert np.abs(r[b] - r0[b] - (f410(lat[b], lon[b]) + g * (f650(lat[b], lon[b])
                                                             - f410(lat[b], lon[b])))).max() < 1e-6
    c = (r0 > R771) & (r0 < R670)
    g = (r0[c] - R771) / (R670 - R771)
    assert np.abs(r[c] - r0[c] - g * f650(lat[c], lon[c])).max() < 1e-6
    # the model is read at r_ref: PREM's 400 and 670 km jumps sit on the moved faces
    p, p0 = prem_ti_on_mesh(mesh, one_crust=True), prem_ti_on_mesh(sph, one_crust=True)
    assert all(torch.equal(p[k], p0[k]) for k in ("rho", "kappa", "mu"))
    # SPECFEM's order with the surface: internal topography, surface topography, then the
    # ellipticity of the moved points
    topo = synthetic_topography()
    full = EarthShape(ellipticity=True, topography=topo, one_crust=True, internal_topography=it)
    xyz = X0.reshape(-1, 3)
    inner = stretch_points(xyz, EarthShape(internal_topography=it))
    surf = stretch_points(inner, EarthShape(topography=topo))
    th, _, rr = radial_angles(surf, with_radius=True)
    want = surf * ellipticity_factor(np.asarray(rr), np.asarray(th), True)[..., None]   # rr non-dim
    assert np.array_equal(stretch_points(xyz, full), want)
    assert np.array_equal(stretch_points(inner, EarthShape(topography=topo)),
                          stretch_points(stretch_points(xyz, EarthShape(topography=topo)),
                                         EarthShape(internal_topography=it)))   # disjoint
    # SPECFEM's subtopo convention: topo in km, positive for a depression, at the colatitude
    def subtopo(colat, lon):
        return -f410(90.0 - colat, lon) / 1e3, -f650(90.0 - colat, lon) / 1e3
    tz = InternalTopography.transition_zone(subtopo)
    assert tz.radii == (R670, R400) and (tz.bottom, tz.top) == (R771, R220)
    la, lo = np.array([10.0, -40.0, 60.0]), np.array([30.0, 200.0, -90.0])
    rs = np.array([R400, R670, 0.5 * (R400 + R670)])
    assert np.allclose(tz.displacement(rs, la, lo), it.displacement(rs, la, lo), rtol=0, atol=1e-9)
    assert tz.displacement(np.array([R220, R771, EARTH_R, 0.5 * R771]), 0.0, 0.0).tolist() == [0.0] * 4
    with pytest.raises(ValueError, match="increase"):
        InternalTopography((R400, R670), it.elevation, R771, R220)
    with pytest.raises(ValueError, match="bottom"):
        InternalTopography((R670, R400), it.elevation, R670, R220)
    with pytest.raises(ValueError, match="expected"):
        InternalTopography((R670, R400), lambda lat, lon: np.zeros(len(lat)), R771, R220) \
            .displacement(rs, la, lo)


def test_moho_stretching_puts_the_moho_face_on_the_moho():
    """SPECFEM's ``moho_stretching_honor_crust`` on the one-crust mesh, with a Moho from 8 to
    68 km deep: where the Moho is deeper than the mesh's Moho face the face's anchors land
    on ``R - depth`` to 1e-6 m (clamped to 5-90 km), where it is shallower than 15 km the
    15 km radius is brought to it (the face moves by gamma = (R_MOHO - R220)/(R15 - R220) of
    that), in between nothing moves; the nodes move linearly in the spherical radius between
    the surface, the face (or 15 km) and 220 km, whose anchors keep their radii and under
    which every node keeps its bits; SPECFEM moves the anchors and interpolates the other
    nodes. ``r_ref`` is the radius after the Moho stretching and
    the spherical one under 220 km, also with the other stretches, which follow it in
    SPECFEM's order (the ellipticity's place is tested with the internal topography); the element flags are SPECFEM's (crust elements over a deep Moho in
    the crust, every element under them in the mantle). ``depth`` gets each direction once,
    the longitude in (-180, 180]. A mesh without that face and bad input are refused."""
    from sweep.sem.globe.constants import R220, R_MIDDLE_CRUST, R_MOHO
    from sweep.sem.globe.prem import LAYER_INDEX, layer_of_elements
    from sweep.sem.globe.shape import (EarthShape, InternalTopography, MohoStretching,
                                       geographic_latlon, stretch_moho, stretch_points)
    layers = one_crust_layers(4)
    sph, region = cubed_sphere_mesh(4, layers=layers)
    calls = []

    def depth(lat, lon):
        calls.append((np.asarray(lat).size, float(np.min(lon)), float(np.max(lon))))
        return 1e3 * (38.0 + 30.0 * np.sin(np.radians(2 * lon)) * np.cos(np.radians(lat)))
    ms = MohoStretching(depth)
    shape = EarthShape(moho=ms)
    assert not shape.spherical
    mesh, _ = cubed_sphere_mesh(4, layers=layers, shape=shape)
    assert bool((mesh.det_J > 0).all())
    assert all(-180.0 <= lo and hi <= 180.0 for _, lo, hi in calls)
    assert max(c[0] for c in calls) < sph.n_global / 4             # one call per column
    X0 = torch.stack([sph.x_e, sph.y_e, sph.z_e], -1).numpy()
    X = torch.stack([mesh.x_e, mesh.y_e, mesh.z_e], -1).numpy()
    r0 = torch.sqrt(sph.x_e ** 2 + sph.y_e ** 2 + sph.z_e ** 2).numpy()
    r = torch.sqrt(mesh.x_e ** 2 + mesh.y_e ** 2 + mesh.z_e ** 2).numpy()
    lat, lon = geographic_latlon(X0)
    d = np.clip(depth(lat, lon), 5e3, 90e3)
    rm = EARTH_R - d
    deep, shallow = rm < R_MOHO, rm > R_MIDDLE_CRUST
    a = [0, 2, 4]
    anchor = np.zeros(X0.shape[:-1], bool)
    anchor[np.ix_(range(len(anchor)), a, a, a)] = True
    face = anchor & (np.abs(r0 - R_MOHO) < 1e-6)
    assert (face & deep).sum() > 50 and (face & shallow).sum() > 50 and (face & ~deep & ~shallow).sum() > 20
    assert np.abs(r[face & deep] - rm[face & deep]).max() < 1e-6           # metres
    g15 = (R_MOHO - R220) / (R_MIDDLE_CRUST - R220)
    s_ = face & shallow
    assert np.abs(r[s_] - R_MOHO - g15 * (rm[s_] - R_MIDDLE_CRUST)).max() < 1e-6
    assert np.array_equal(X[face & ~deep & ~shallow], X0[face & ~deep & ~shallow])
    for R in (EARTH_R, R220):
        on = anchor & (np.abs(r0 - R) < 1e-6)
        assert on.any() and np.abs(r[on] - r0[on]).max() < 1e-6
    assert np.array_equal(X[r0 < R220 - 1.0], X0[r0 < R220 - 1.0])
    # every anchor between 220 km and the surface: the piecewise-linear rule (the GLL nodes
    # between: the Q2 interpolation of the anchors' displacements)
    band = anchor & (r0 > R220 + 1.0)
    want = np.zeros(r0.shape)
    for sel, ra in ((deep, R_MOHO), (shallow, R_MIDDLE_CRUST)):
        up = r0 >= ra if ra == R_MOHO else r0 > ra
        gm = np.where(up, np.maximum((EARTH_R - r0) / (EARTH_R - ra), 0.0), (r0 - R220) / (ra - R220))
        want = np.where(band & sel, gm * (rm - ra), want)
    assert np.abs((r - r0 - want)[band]).max() < 1e-6
    from sweep.sem.basis.hex27 import evaluate_hex27_map
    ctrl = torch.as_tensor(X[:, a][:, :, a][:, :, :, a])
    assert np.abs(evaluate_hex27_map(ctrl, sph.xi, sph.xi, sph.xi).numpy() - X).max() < 1e-6
    # the models are read after the Moho stretching (and before the rest)
    assert np.array_equal(mesh.labels["r_ref"], r)
    below = (r0 < R220 - 1.0).all((1, 2, 3))
    assert np.array_equal(mesh.labels["r_ref"][below], r0[below])
    assert np.array_equal(mesh.labels["prem_layer"], layer_of_elements(sph, one_crust=True))
    f410 = lambda la, lo: 1e3 * (-10.0 + 8.0 * np.sin(np.radians(2 * lo)) * np.cos(np.radians(la)))
    it = InternalTopography.from_interfaces([(5971000.0, f410)], bottom=5701000.0, top=R220)
    full = EarthShape(topography=synthetic_topography(), internal_topography=it, moho=ms)
    meshf, _ = cubed_sphere_mesh(4, layers=layers, shape=full)
    assert np.array_equal(meshf.labels["r_ref"], mesh.labels["r_ref"])
    xyz = torch.stack([sph.x_global, sph.y_global, sph.z_global], -1).numpy()
    rest = EarthShape(topography=full.topography, internal_topography=it)
    assert np.array_equal(meshf.xyz_global.numpy(), stretch_points(mesh.xyz_global.numpy(), rest))
    xm, _ = stretch_moho(xyz, ms)
    assert np.array_equal(stretch_points(xyz, full), stretch_points(xm, rest))
    # 1-D PREM on it: each node kept inside its element's layer (the crust's faces moved)
    from sweep.sem.globe.prem import prem_on_mesh
    pm, p0 = prem_on_mesh(mesh, one_crust=True), prem_on_mesh(sph, one_crust=True)
    cr = torch.as_tensor(np.isin(pm["layer"], [LAYER_INDEX["lower_crust"], LAYER_INDEX["upper_crust"]]))
    assert all(torch.equal(pm[k][cr], p0[k][cr]) for k in ("rho", "kappa", "mu"))
    # SPECFEM's flags
    lay = mesh.labels["prem_layer"]
    eic, eim = mesh.labels["elem_in_crust"], mesh.labels["elem_in_mantle"]
    for k in (mesh.labels, meshf.labels):
        assert np.array_equal(k["elem_in_crust"], eic) and np.array_equal(k["elem_in_mantle"], eim)
    crust = np.isin(lay, [LAYER_INDEX["lower_crust"], LAYER_INDEX["upper_crust"]])
    anc = lambda v: v[:, a][:, :, a][:, :, :, a].reshape(len(v), 27)
    ra, rma = anc(r), anc(rm)
    assert np.array_equal(eic[crust], (ra >= 0.9999 * rma).all(1)[crust])
    assert eic[crust & anc(deep).all(1)].all() and not eic[crust & (anc(d) < 23e3).any(1)].any()
    assert not eic[~crust].any() and not eim[crust].any()
    cm = np.asarray(region) == 1
    assert np.array_equal(eim, cm & ~crust)          # every element under the crust ones
    # refused: no face at mesh_moho, bad radii, a bad evaluator
    # the clamps (SPECFEM's 5 and 90 km); the shallow branch off (middle_crust=None)
    la, lo = np.array([0.0, 10.0, 20.0]), np.array([0.0, 50.0, 190.0])
    cl = MohoStretching(lambda la_, lo_: np.array([2e3, 40e3, 120e3])[np.argsort(np.argsort(la_))])
    assert np.array_equal(cl.moho_radius(la, lo), EARTH_R - np.array([5e3, 40e3, 90e3]))
    rr = np.array([EARTH_R - 10e3, R_MOHO, EARTH_R - 100e3])
    rm3 = EARTH_R - np.array([5e3, 5e3, 90e3])
    g = np.array([10.0 / 15.0, (R_MOHO - R220) / (R_MIDDLE_CRUST - R220), (EARTH_R - 100e3 - R220) / (R_MOHO - R220)])
    want3 = g * (rm3 - np.array([R_MIDDLE_CRUST, R_MIDDLE_CRUST, R_MOHO]))
    assert np.allclose(cl.displacement(rr, rm3), want3, rtol=0, atol=1e-6)
    nos = MohoStretching(depth, middle_crust=None)
    assert np.array_equal(nos.displacement(rr, rm3), np.array([0.0, 0.0, want3[2]]))
    with pytest.raises(ValueError, match="not a layer radius"):
        cubed_sphere_mesh(4, layers=layers, shape=EarthShape(moho=MohoStretching(depth, mesh_moho=EARTH_R - 35e3)))
    with pytest.raises(ValueError, match="mesh_moho"):
        MohoStretching(depth, mesh_moho=R_MIDDLE_CRUST + 1.0)
    with pytest.raises(ValueError, match="positive"):
        stretch_moho(xyz, MohoStretching(lambda la, lo: -np.ones(len(la))))
    with pytest.raises(ValueError, match="expected"):
        stretch_moho(xyz, MohoStretching(lambda la, lo: np.ones(3)))

def test_specfem_crust_faces_mesh():
    """A mesh with SPECFEM's crust faces of a 3-D crust model (35 and 120 km deep instead of
    PREM's Moho and 80 km, ``honor_moho=False``): refused without the flag; the crust and
    upper-mantle elements span PREM's Moho and 80 km and are accepted, each element carries
    its layer's bounds (``labels['layer_bounds']``, the cube and transition from 0), which
    survive a stretching; the Moho stretching moves the 35-km face (SPECFEM's
    ``RMOHO_FICTITIOUS_IN_MESHER``) onto a deeper Moho and leaves it where the Moho is
    between 15 and 35 km."""
    from sweep.sem.globe.constants import R80, R220, R_MIDDLE_CRUST, R_MOHO
    from sweep.sem.globe.mesher import (PREM_DISCONTINUITIES, SPECFEM_R80_FICTITIOUS,
                                        SPECFEM_RMIDDLE_CRUST_FICTITIOUS, SPECFEM_RMOHO_FICTITIOUS,
                                        radial_layers, specfem_crust_faces)
    from sweep.sem.globe.prem import prem_on_mesh
    from sweep.sem.globe.shape import EarthShape, MohoStretching
    assert SPECFEM_RMOHO_FICTITIOUS == EARTH_R - 35e3 and SPECFEM_R80_FICTITIOUS == EARTH_R - 120e3
    # SPECFEM's stretching_function (ratio 0.75): NER_CRUST 2 -> 14.9975 km, its RMIDDLE_CRUST
    assert SPECFEM_RMIDDLE_CRUST_FICTITIOUS == pytest.approx(EARTH_R - 14997.5, abs=1e-6)
    f3 = specfem_crust_faces(3)
    assert f3[0] == EARTH_R and f3[-1] == SPECFEM_RMOHO_FICTITIOUS and np.all(np.diff(f3) < 0)
    th = -np.diff(f3)
    assert th[0] / th[-1] <= 0.75 and th[0] / th[-1] > 0.74
    deep = radial_layers(4, radii=[r for r in PREM_DISCONTINUITIES
                                   if r not in (R_MIDDLE_CRUST, R_MOHO, R80, EARTH_R)])
    layers = np.concatenate([deep[deep < R220 - 1.0],
                             [R220, SPECFEM_R80_FICTITIOUS, SPECFEM_RMOHO_FICTITIOUS,
                              SPECFEM_RMIDDLE_CRUST_FICTITIOUS, EARTH_R]])
    with pytest.raises(ValueError, match="honor_moho=False"):
        cubed_sphere_mesh(4, layers=layers)
    mesh, region = cubed_sphere_mesh(4, layers=layers, honor_moho=False)
    assert mesh.labels["honors_moho"] is False
    b = mesh.labels["layer_bounds"]
    assert b.shape == (mesh.n_elements, 2)
    ra = torch.linalg.vector_norm(mesh.control_xyz, dim=-1).flatten(1).numpy()
    shell = b[:, 0] > 0
    assert np.all(ra[shell].min(1) >= b[shell, 0] - 1.0) and np.all(ra[shell].max(1) <= b[shell, 1] + 1.0)
    assert np.all(ra[~shell].max(1) <= b[~shell, 1] + 1.0) and (region[~shell] == 3).all()
    crust = np.isclose(b[:, 1], EARTH_R)
    assert np.allclose(b[crust, 0], SPECFEM_RMIDDLE_CRUST_FICTITIOUS)
    p = prem_on_mesh(mesh, one_crust=True)                      # no refusal: the faces are SPECFEM's
    assert torch.isfinite(p["mu"]).all()
    assert mesh.labels.get("honors_moho", True) is not cubed_sphere_mesh(4)[0].labels["honors_moho"]

    def depth(lat, lon):                    # 50 km in the north, 25 km in the south
        return np.where(np.asarray(lat) > 0, 50e3, 25e3)
    shape = EarthShape(moho=MohoStretching(depth, mesh_moho=SPECFEM_RMOHO_FICTITIOUS,
                                           middle_crust=SPECFEM_RMIDDLE_CRUST_FICTITIOUS))
    st, _ = cubed_sphere_mesh(4, layers=layers, honor_moho=False, shape=shape)
    assert np.array_equal(st.labels["layer_bounds"], b)
    assert bool((st.det_J > 0).all())
    face = np.isclose(ra, SPECFEM_RMOHO_FICTITIOUS, rtol=0, atol=1e-3)
    rs = torch.linalg.vector_norm(st.control_xyz, dim=-1).flatten(1).numpy()
    z = st.control_xyz[..., 2].flatten(1).numpy()
    north, south = face & (z > 1e5), face & (z < -1e5)
    assert np.allclose(rs[north], EARTH_R - 50e3, rtol=0, atol=1e-3)
    assert np.allclose(rs[south], SPECFEM_RMOHO_FICTITIOUS, rtol=0, atol=1e-6)


def test_station_above_the_surface_extrapolates_to_its_bound():
    """A station above the mesh's surface (an island over a mesh whose topography is coarser
    than the grid's) is extrapolated from the element under it up to |gamma| = extrapolate
    (SPECFEM's 1.1) and refused farther out; extrapolate=1 moves a point within 0.05 onto the
    mesh. Over a chunk's centre the surface is the sphere and the one crust element 24.4 km
    thick, so 854 m up is gamma = 1.07."""
    from sweep.sem.globe.sources import station_receivers
    mesh, _ = cubed_sphere_mesh(4, layers=one_crust_layers(4))
    up = lambda h: [Station("XX", "UP", 0.0, 0.0, 0.0, -h)]       # burial < 0: above
    _, _, info = station_receivers(mesh, up(854.0))
    assert abs(np.abs(info["loc"][0]).max() - 1.07) < 2e-3 and info["located_misfit_m"][0] < 1e-6
    for h, ex in ((1500.0, 1.1), (854.0, 1.0)):
        with pytest.raises(RuntimeError, match="not inside the mesh"):
            station_receivers(mesh, up(h), extrapolate=ex)
    _, _, info = station_receivers(mesh, up(300.0), extrapolate=1.0)
    assert np.abs(info["loc"][0]).max() == 1.0 and abs(info["located_misfit_m"][0] - 300.0) < 1.0


@pytest.mark.parametrize("real", [np.float32, np.float64])
def test_attenuation_bin_of_either_build(tmp_path, real):
    """SPECFEM writes tau_e and Qmu in its CUSTOM_REAL but tau_s and f_c_source in double
    precision, in both builds: a single-precision file reads with real=float32."""
    from sweep.sem.globe.specfem import read_attenuation_bin
    tau_s, f_c = np.array([1.5, 15.0, 150.0]), 0.02
    tau_e = np.arange(3 * 250, dtype=real) / 7
    qmu = np.arange(250, dtype=real) + 80
    path = tmp_path / "proc000000_reg1_attenuation.bin"
    with open(path, "wb") as f:
        for arr in (tau_s, tau_e, qmu, np.array([f_c])):
            _record(f, arr)
    a = read_attenuation_bin(path, real)
    assert np.array_equal(a["tau_s"], tau_s) and a["f_c_source"] == f_c
    assert a["tau_e"].dtype == real and np.array_equal(a["tau_e"], tau_e)
    assert np.array_equal(a["Qmu"], qmu)


def test_specfem_reader_merges_slices(tmp_path):
    """Two fake crust-mantle slices sharing a face (each numbers its own nodes) and
    an outer-core slice below: one mesh, shared nodes merged, SI units."""
    m27 = build_topography_hex27(2, 1, 2, 2.0, 1.0, 2.0, lambda x, y: 0 * x, n_order=4,
                                 dtype=torch.float64)
    xyz = torch.stack([m27.x_global, m27.y_global, m27.z_global], -1).numpy() / 10.0 + [0, 0, 0.3]
    ib = m27.ibool.numpy()
    zc = m27.z_e.flatten(1).mean(1).numpy()
    xc = m27.x_e.flatten(1).mean(1).numpy()
    parts = [((zc > 1) & (xc < 1), 1, 0), ((zc > 1) & (xc > 1), 1, 1), (zc < 1, 2, 0)]
    for sel, reg, proc in parts:
        e = np.flatnonzero(sel)
        used, local = np.unique(ib[e], return_inverse=True)
        n, ne = len(used), len(e)
        with open(tmp_path / f"proc{proc:06d}_reg{reg}_solver_data.bin", "wb") as f:
            _record(f, np.int32([ne])); _record(f, np.int32([n]))
            for c in range(3):
                _record(f, xyz[used, c])
            _record(f, (local.reshape(ne, 5, 5, 5) + 1).astype(np.int32))
            _record(f, np.full(ne, 1 if reg == 1 else 6, np.int32))
            _record(f, np.zeros(ne, np.int32))
            for _ in range(9):
                _record(f, np.zeros((ne, 5, 5, 5)))
            for _ in range(2 if reg == 2 else 3):
                _record(f, np.ones((ne, 5, 5, 5)))
            _record(f, np.ones(n))
    sm = read_specfem_mesh(str(tmp_path))
    assert sm.mesh.n_elements == 4 and sm.mesh.n_global == m27.n_global
    assert sorted(np.bincount(sm.region)[1:].tolist()) == [2, 2]
    assert float(sm.mesh.z_global.max()) == pytest.approx((0.2 + 0.3) * EARTH_R)


def test_read_specfem_globe(tmp_path):
    """read_specfem_globe on a run directory written from a coarse Earth of sweep's own (one
    slice per region, PREM on its nodes): with sweep's conventions the records are those of
    the mesh it was written from; with SPECFEM's the stations come located its way; with
    seismograms in OUTPUT_FILES the time step, the length and specfem_seismograms() follow them; a
    Par_file sweep would not run as SPECFEM does is refused before the mesh is read."""
    from sweep.sem.globe import GlobeProp, SpecfemUnsupported, read_specfem_globe
    from sweep.sem.globe.constants import RHOAV
    from sweep.sem.globe.specfem import SCALE_MODULUS
    mesh, region = cubed_sphere_mesh(4)
    p = prem_on_mesh(mesh)
    xyz, ib = mesh.xyz_global.numpy() / EARTH_R, mesh.ibool.numpy()
    (tmp_path / "DATA").mkdir(); (tmp_path / "DATABASES_MPI").mkdir(); (tmp_path / "OUTPUT_FILES").mkdir()
    for reg in (1, 2, 3):
        e = np.flatnonzero(region == reg)
        used, local = np.unique(ib[e], return_inverse=True)
        with open(tmp_path / "DATABASES_MPI" / f"proc000000_reg{reg}_solver_data.bin", "wb") as f:
            _record(f, np.int32([len(e)])); _record(f, np.int32([len(used)]))
            for c in range(3):
                _record(f, xyz[used, c])
            _record(f, (local.reshape(ib[e].shape) + 1).astype(np.int32))
            _record(f, np.zeros(len(e), np.int32)); _record(f, np.zeros(len(e), np.int32))
            for _ in range(9):                                   # xix .. gammaz: not used
                _record(f, np.zeros(ib[e].shape))
            _record(f, p["rho"][e].numpy() / RHOAV)
            for key in ("kappa", "mu")[:1 if reg == 2 else 2]:
                _record(f, p[key][e].numpy() / SCALE_MODULUS)
            _record(f, np.ones(len(used)))
    (tmp_path / "DATA" / "Par_file").write_text(
        "NCHUNKS = 6\nNEX_XI = 4\nMODEL = 1D_isotropic_prem\nATTENUATION = .false.\n"
        "GRAVITY = .false.\nROTATION = .true.  # on\nOCEANS = .false.\nELLIPTICITY = .false.\n"
        "TOPOGRAPHY = .false.\n")
    (tmp_path / "DATA" / "CMTSOLUTION").write_text(
        "PDE 1994 6 9 0 33 16.4 -13.82 -67.25 647.1 6.9 6.8 BOLIVIA\nevent name: bolivia\n"
        "time shift: 0\nhalf duration: 60\nlatitude: -13.82\nlongitude: -67.25\ndepth: 647.1\n"
        "Mrr: -7.59e27\nMtt: 7.75e27\nMpp: -1.6e26\nMrt: -2.503e28\nMrp: 4.2e26\nMtp: -2.48e27\n")
    (tmp_path / "DATA" / "STATIONS").write_text("A XX -30.0 -60.0 0.0 0.0\nB XX 20.0 30.0 0.0 0.0\n")

    dt, nt = time_step(mesh, torch.sqrt((p["kappa"] + 4.0 / 3.0 * p["mu"]) / p["rho"])), 20
    case = read_specfem_globe(str(tmp_path))
    assert case.dt is None and case.on("ROTATION") and "rotation" in repr(case)
    run = case.to_sweep(conventions="sweep")
    assert run.dt is None and run.info["rotation"] and not run.info["gravity"]
    assert run.receivers_located is None and run.source_jacobian == "exact"
    with pytest.raises(ValueError, match="dt= and nt="):
        run.simulate()
    rec = run.simulate(dt=dt, nt=nt)
    eq = GlobeSEM3D.build(mesh, region == 2, p["rho"], p["kappa"], p["mu"], rotation=True,
                          interface_radii=(RCMB, RICB))
    want = simulate(eq, run.sources, run.stations, dt=dt, nt=nt).data
    assert np.abs(rec.data - want).max() < 1e-9 * np.abs(want).max()

    # one GlobeProp called twice gives the record again (the stations' and the sources'
    # set-up kept), and with eq= another model's on the same mesh
    prop = run.propagator(dt=dt)
    assert isinstance(prop, GlobeProp)
    first = prop(run.sources, run.stations, nt=nt).data
    kept = prop._receivers
    assert np.array_equal(prop(run.sources, run.stations, nt=nt).data, first)
    assert prop._receivers is kept and np.array_equal(first, rec.data)
    sm = run.specfem_mesh
    rho, kappa, mu = (torch.as_tensor(sm.specfem[k]) for k in ("rho", "kappa", "mu"))
    slow = GlobeSEM3D.build(sm.mesh, sm.fluid, rho, kappa, 0.9 * mu, rotation=True,
                            interface_radii=(RCMB, RICB))
    other = prop(run.sources, run.stations, nt=nt, eq=slow).data
    with pytest.raises(ValueError, match="same elements"):       # the mesh it was written from
        prop(run.sources, run.stations, nt=nt, eq=eq)
    assert np.array_equal(other, simulate(slow, run.sources, run.stations, dt=dt, nt=nt).data)
    assert not np.array_equal(other, first)

    # SPECFEM's seismograms: sample k + 1 is sweep's record k
    t = np.concatenate([[rec.time[0] - dt], rec.time])
    for r, s in enumerate(run.stations[:1]):                     # station A only has files
        for c, comp in enumerate("NEZ"):
            np.savetxt(tmp_path / "OUTPUT_FILES" / f"{s.network}.{s.name}.MX{comp}.sem.ascii",
                       np.stack([t, np.concatenate([[0.0], rec.data[r, :, c]])], -1))
    run = read_specfem_globe(str(tmp_path)).to_sweep()
    assert [s.key for s in run.stations] == ["XX.A"] and run.nt == nt
    assert run.dt == pytest.approx(dt, rel=1e-9)
    assert run.source_jacobian == "interpolated" and len(run.receivers_located[0]) == 1
    assert np.allclose(run.specfem_seismograms(), rec.data[:1], rtol=1e-12, atol=0)
    theirs = run.simulate(nt=5).data
    assert theirs.shape == (1, 5, 3) and np.isfinite(theirs).all()
    par = (tmp_path / "DATA" / "Par_file").read_text()
    for line, word in (("USE_LDDRK = .true.\n", "USE_LDDRK"), ("NCHUNKS = 2\n", "NCHUNKS"),
                       ("NTSTEP_BETWEEN_OUTPUT_SAMPLE = 5\n", "NTSTEP_BETWEEN_OUTPUT_SAMPLE"),
                       ("A_NEW_SWITCH = 1\n", "unknown")):
        (tmp_path / "DATA" / "Par_file").write_text(par.replace("NCHUNKS = 6\n", "") + line)
        with pytest.raises(SpecfemUnsupported, match=word):
            read_specfem_globe(str(tmp_path))
    # the Par_file's monochromatic switch reaches the sources
    (tmp_path / "DATA" / "Par_file").write_text(par + "USE_MONOCHROMATIC_CMT_SOURCE = .true.\n")
    assert all(c.monochromatic for c in read_specfem_globe(str(tmp_path)).sources)
    assert not any(c.monochromatic for c in case.sources)
    (tmp_path / "DATA" / "Par_file").write_text(par.replace("1D_isotropic_prem", "s362ani"))
    with pytest.raises(ValueError, match="MODEL"):
        read_specfem_globe(str(tmp_path)).to_sweep(model="prem")


def test_cmt_parameters_reproduce_the_solution_and_differentiate_the_source():
    """CMTParameters at the reference values runs the CMTSolution's record (to rounding), with
    and without the per-node source mode a load gradient needs; the gradient of a misfit with
    respect to the moment, the time shift, the half duration and the offset matches central
    differences (Richardson) on an elliptical Earth."""
    from sweep.sem.globe import CMTParameters, EarthShape
    mesh, region = cubed_sphere_mesh(4, n_order=2, shape=EarthShape(ellipticity=True))
    p = prem_on_mesh(mesh)
    eq = GlobeSEM3D.build(mesh, region == 2, p["rho"], p["kappa"], p["mu"])
    dt = time_step(mesh, torch.sqrt((p["kappa"] + 4.0 / 3.0 * p["mu"]) / p["rho"]))
    cmt = CMTSolution("toy", 0.0, 20.0, 10.0, 20.0, 150.0, 1e18, -1e18, 2e17, 5e17, -3e17, 1e17)
    st = [Station("XX", "A", -10.0, 45.0, 0.0, 0.0), Station("XX", "B", 35.0, 0.0, 0.0, 0.0)]
    nt = 120
    run = lambda src: simulate(eq, [src], st, dt=dt, nt=nt)
    rel = lambda x, y: float(np.linalg.norm(x - y) / np.linalg.norm(y))
    with torch.no_grad():
        plain = run(cmt).data
        assert rel(run(CMTParameters(cmt, requires_grad=False)).data, plain) < 1e-13
        truth = CMTParameters(cmt, requires_grad=False)
        truth.moment.mul_(torch.tensor([1.1, 0.9, 1.2, 0.8, 1.0, 1.3], dtype=torch.float64))
        truth.time_shift.add_(1.5)
        truth.half_duration.mul_(1.2)
        truth.offset.copy_(torch.tensor([20e3, -10e3, 8e3], dtype=torch.float64))
        d = torch.as_tensor(run(truth).data)
    assert rel(d.numpy(), plain) > 0.05

    def chi(src):
        r = run(src)
        return 0.5 * ((r.seis - d) ** 2).sum(), r

    src = CMTParameters(cmt)
    c0, r0 = chi(src)
    c0.backward()
    assert rel(r0.data, plain) < 1e-13                     # the per-node source mode's record
    steps = {"time_shift": 0.1, "half_duration": 0.1, "offset": 200.0}
    checks = [("time_shift", None), ("half_duration", None)] + [("offset", i) for i in range(3)]
    for name, i in checks:
        g = getattr(src, name).grad.reshape(-1)[0 if i is None else i].item()
        fd = []
        for h in (steps[name], steps[name] / 2):
            cs = []
            for s in (1.0, -1.0):
                q = CMTParameters(cmt, requires_grad=False)
                with torch.no_grad():
                    getattr(q, name).reshape(-1)[0 if i is None else i] += s * h
                    cs.append(chi(q)[0].item())
            fd.append((cs[0] - cs[1]) / (2 * h))
        rich = (4 * fd[1] - fd[0]) / 3
        assert g == pytest.approx(rich, rel=1e-6), (name, i, g, fd)
    # the record is linear in the moment: one direction, one central difference
    v = torch.tensor([0.3, -0.5, 0.2, 0.7, -0.1, 0.4], dtype=torch.float64) * 1e15
    with torch.no_grad():
        cs = []
        for s in (1.0, -1.0):
            q = CMTParameters(cmt, requires_grad=False)
            q.moment.add_(s * v)
            cs.append(chi(q)[0].item())
    assert float(src.moment.grad @ v) == pytest.approx((cs[0] - cs[1]) / 2, rel=1e-8)
    # what the c kernels' one time function and a fixed source element cannot do
    two = [CMTParameters(cmt), CMTParameters(cmt)]
    with pytest.raises(NotImplementedError, match="one source at a time"):
        simulate(eq, two, st, dt=dt, nt=2, impl="c")
    moved = CMTParameters(cmt, requires_grad=False)
    with torch.no_grad():
        moved.offset[0] = 1.0
    info = r0.info["sources"][0]
    with pytest.raises(ValueError, match="offset"):
        simulate(eq, [moved], st, dt=dt, nt=2, sources_located=[(info["elem"], info["loc"])])


@pytest.mark.parametrize("chunk", [None, 8])
def test_tiled_step_reproduces_the_whole_mesh_step(chunk):
    """The step over element tiles (sweep.sem.globe.tiles; TI elements in tiles of their
    own, the last tile of each kind short) is the whole-mesh step: with attenuation, TI,
    gravity, rotation and an ocean, the records and the gradients w.r.t. rho, kappa and mu
    agree to fp64 rounding, on the full tape and through the checkpointed rollout."""
    from sweep.propagator.options import EagerOptions
    from sweep.sem.globe.tiles import tiled
    mesh, fluid, p, kw, cmt, st, dt = _dd_case()
    out = []
    for n_tile in (0, 100):
        leaves = [p[k].detach().clone().requires_grad_() for k in ("rho", "kappa", "mu")]
        eq = GlobeSEM3D.build(mesh, fluid, *leaves, **kw)
        if n_tile:
            eq = tiled(eq, n_tile, compile=False)
            assert len(eq._tiles) > 3 and any(t._ti_axis is not None for t in eq._tiles)
        rec = simulate(eq, [cmt], st, dt=dt, nt=24, impl="eager", checkpoint_chunk=chunk,
                       eager_options=EagerOptions(use_compile=False))
        (rec.seis ** 2).sum().backward()
        out.append((rec.data, [l.grad for l in leaves]))
    (d0, g0), (d1, g1) = out
    assert np.abs(d1 - d0).max() <= 1e-11 * np.abs(d0).max()
    for a, b in zip(g0, g1):
        assert float((b - a).norm() / a.norm()) < 1e-10


@pytest.mark.skipif(not torch.cuda.is_available(), reason="pinned host checkpoints need CUDA")
@pytest.mark.parametrize("n_tile", [0, 100])
def test_eager_host_checkpoints_match_device(n_tile):
    """checkpoint_storage='host' of the eager checkpointed rollout (the whole-mesh and the
    tiled step): the checkpoints leave for pinned host memory between the chunks and come
    back in the backward, and the records and the gradients are those of the device's."""
    from sweep.propagator.options import EagerOptions
    from sweep.sem.globe.tiles import tiled
    mesh, fluid, p, kw, cmt, st, dt = _dd_case(device="cuda")
    out = []
    for storage in ("device", "host"):
        leaves = [p[k].detach().clone().requires_grad_() for k in ("rho", "kappa", "mu")]
        eq = GlobeSEM3D.build(mesh, fluid, *leaves, **kw)
        if n_tile:
            eq = tiled(eq, n_tile, compile=False)
        rec = simulate(eq, [cmt], st, dt=dt, nt=30, impl="eager", checkpoint_chunk=8,
                       checkpoint_storage=storage, eager_options=EagerOptions(use_compile=False))
        (rec.seis ** 2).sum().backward()
        out.append((rec.data, [l.grad for l in leaves]))
    (d0, g0), (d1, g1) = out
    assert np.abs(d1 - d0).max() <= 1e-11 * np.abs(d0).max()
    for a, b in zip(g0, g1):
        assert float((b - a).norm() / a.norm()) < 1e-10
