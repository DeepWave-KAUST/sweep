"""The whole-Earth SEM (sweep.sem.globe) on the CPU: PREM, geography, the
cubed-sphere mesher, the coupled solver's operators, an end-to-end run and the
SPECFEM3D_GLOBE readers. The comparison against SPECFEM itself (rounding level on
its own mesh, 30 min of record) is in _sem_global of the campaign notes, not here."""

import math
import os
import struct

import numpy as np
import pytest
import torch

from sweep.sem.equations.elastic3d_deformed import ElasticSEM3DDeformed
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
    for i in range(3):
        state[i] = 1e-3 * torch.randn(eq.mesh.n_global, generator=g, dtype=torch.float64)
        state[4 + i] = state[i].clone()
    zero = [torch.zeros(eq.mesh.n_global, dtype=torch.float64)] * 3
    peak0 = max(float(state[i].abs().max()) for i in range(3))
    for _ in range(600):
        state = eq.step(tuple(state), zero, 2e-3)
    assert all(torch.isfinite(t).all() for t in state)
    assert max(float(state[i].abs().max()) for i in range(3)) < 10 * peak0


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
