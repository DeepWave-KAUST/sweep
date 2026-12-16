"""Source / receiver points are located together and remembered per point.

Locating a point on a deformed mesh is a Newton solve on the Q2 map. It ran
one point at a time, in torch scalars -- ~0.1 s a point on a 3 km line
meshed at 6 m -- and PropSEM(impl='c') kept its stamps keyed on the whole geometry of
a call, so a new source position re-located every receiver as well: 37
receivers cost 4.7 s against 0.11 s of propagation. The points of a call are
now located in one batched Newton, stamped in one copy to the device, and
each point's location and stamp are kept on the mesh (least recently used
out first), so a shot at the same receivers locates only its source.

These tests pin: the batch recovers points of known element and local
coordinates; its stamps are the per-point formulas; a repeated point is not
located again; the record stays bounded; records do not depend on whether a
stamp came from the record; and a point on a face two elements share goes to
the higher one, whatever the mesh dtype.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

import sweep.sem.propagator as P
from sweep.sem import (AcousticSEM2D, AcousticSEM2DDeformed, AcousticSEM3D,
                       AcousticSEM3DDeformed, PropSEM, ElasticSEM2DDeformed, build_point_stamps,
                       build_topography_hex27, build_topography_quad9, locate_points,
                       quad9_from_control_nodes)
from sweep.sem.basis.quad9 import evaluate_q2_jacobian, q2_basis_at
from sweep.sem.propagator import lagrange_basis_at, lagrange_basis_deriv_at


def _quad9(dtype):
    def z_top(x):
        return 40.0 * (1.0 - torch.exp(-((x - 300.0) ** 2) / (2.0 * 90.0 ** 2)))
    return build_topography_quad9(nex=24, nez=12, x_max=600.0, z_bottom=300.0,
                                  z_top_fn=z_top, n_order=4, dtype=dtype)


def _hex27(dtype=torch.float64):
    def z_top(x, y):
        return 30.0 * torch.exp(-((x - 100.0) ** 2 + (y - 80.0) ** 2) / (2.0 * 40.0 ** 2))
    return build_topography_hex27(nex=6, ney=5, nez=4, x_max=200.0, y_max=160.0, z_bottom=120.0,
                                  z_top_fn=z_top, n_order=4, dtype=dtype)


def _known_points(control, n, seed, ndim):
    """``n`` points of known element and local coordinates, through the Q2 map."""
    rng = np.random.default_rng(seed)
    e = rng.integers(0, control.shape[0], n)
    loc = rng.uniform(-0.98, 0.98, (n, ndim))
    psi = [q2_basis_at(torch.tensor(loc[:, m])) for m in range(ndim)]
    c = control.double()[torch.tensor(e)]
    if ndim == 2:
        xyz = torch.einsum("ni,nj,nijk->nk", psi[1], psi[0], c)
    else:
        xyz = torch.einsum("nk,ni,nj,nkijd->nd", psi[2], psi[1], psi[0], c)
    return e, loc, xyz.numpy()


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=["f64", "f32"])
def test_batched_quad9_locate_recovers_known_points(dtype):
    """Element and (ξ, η) to round-off, float32 meshes included: the Newton
    runs in float64 whatever the mesh dtype."""
    mesh = _quad9(dtype)
    e, loc, xz = _known_points(mesh.control_xy, 300, 0, 2)
    got_e, xi, eta = P._locate_in_quad9_many(mesh, xz)
    assert np.array_equal(got_e, e)
    assert np.abs(np.stack([xi, eta], -1) - loc).max() < 1e-11
    one = P._locate_in_quad9(mesh, *xz[7])
    assert one[0] == e[7] and abs(one[1] - xi[7]) < 1e-12 and abs(one[2] - eta[7]) < 1e-12


def test_batched_hex27_locate_recovers_known_points():
    mesh = _hex27()
    e, loc, xyz = _known_points(mesh.control_xyz, 200, 1, 3)
    got_e, xi, eta, gam = P._locate_in_hex27_many(mesh, xyz)
    assert np.array_equal(got_e, e)
    assert np.abs(np.stack([xi, eta, gam], -1) - loc).max() < 1e-11


def test_points_on_shared_edges_and_the_surface_locate():
    """Every GLL node -- element edges, corners, the curved surface -- lands in
    an element whose closure holds it, at its own position."""
    mesh = _quad9(torch.float64)
    nodes = np.unique(np.round(np.stack([mesh.x_e.numpy().ravel(), mesh.z_e.numpy().ravel()], -1), 9), axis=0)
    e, xi, eta = P._locate_in_quad9_many(mesh, nodes)
    assert np.abs(xi).max() <= 1.0 and np.abs(eta).max() <= 1.0
    back = np.stack([P._q2_eval_one(mesh.control_xy[int(k)], float(a), float(b)).numpy()
                     for k, a, b in zip(e, xi, eta)])
    assert np.abs(back - nodes).max() < 1e-9


def test_batched_stamps_are_the_per_point_stamps():
    """The vectorised weights are the scalar formulas' products in their order
    (the same numbers); the inverse Jacobian is that of the Q2 map."""
    mesh = _quad9(torch.float64)
    _, _, xz = _known_points(mesh.control_xy, 40, 2, 2)
    stamps = build_point_stamps(mesh, xz)
    for (x, z), s in zip(xz, stamps):
        e, xi, eta = P._locate_in_quad9(mesh, x, z)
        assert s.elem_id == e
        assert torch.equal(s.w_eta, lagrange_basis_at(mesh.xi, eta))
        assert torch.equal(s.w_xi, lagrange_basis_at(mesh.xi, xi))
        assert torch.equal(s.dw_eta, lagrange_basis_deriv_at(mesh.xi, eta))
        assert torch.equal(s.dw_xi, lagrange_basis_deriv_at(mesh.xi, xi))
        _, inv_J, _ = evaluate_q2_jacobian(mesh.control_xy[e:e + 1], torch.tensor([xi], dtype=torch.float64),
                                           torch.tensor([eta], dtype=torch.float64))
        want = inv_J[0, 0, 0].numpy()                 # [[∂ξ/∂x, ∂ξ/∂z], [∂η/∂x, ∂η/∂z]]
        np.testing.assert_allclose([s.ixx, s.ixz, s.iex, s.iez], want.ravel(), rtol=1e-12, atol=1e-15)


def test_a_repeated_receiver_is_not_located_again(monkeypatch):
    """A second call at the same receivers locates only its new source, and
    hands back the same stamps."""
    mesh = _quad9(torch.float64)
    located = []
    real = P._newton_q2
    monkeypatch.setattr(P, "_newton_q2", lambda c, t, *a, **k: (located.append(len(t)), real(c, t, *a, **k))[1])
    rec = [(30.0 + 20.0 * j, 120.0) for j in range(25)]
    first = build_point_stamps(mesh, rec + [(55.5, 150.0)])
    n_first = sum(located)
    second = build_point_stamps(mesh, rec + [(75.5, 150.0)])
    assert all(a is b for a, b in zip(first[:25], second[:25]))
    assert 0 < sum(located) - n_first <= 8              # one point, at most 8 candidate rows
    located.clear()
    assert locate_points(mesh, rec)[3] == locate_points(mesh, [rec[3]])[0]
    assert sum(located) == 0


def test_the_point_record_is_bounded(monkeypatch):
    """Least recently used out: a streamer's ever-new receivers do not grow it
    without end, and an evicted point locates again, to the same answer."""
    monkeypatch.setattr(P, "POINT_RECORD_SIZE", 8)
    mesh = _quad9(torch.float64)
    _, _, xz = _known_points(mesh.control_xy, 20, 3, 2)
    got = locate_points(mesh, xz)
    assert len(mesh.__dict__["_located"]) == 8
    stamps = build_point_stamps(mesh, xz)
    assert len(mesh.__dict__["_stamps"]) == 8 and len(stamps) == 20
    assert locate_points(mesh, xz[:3]) == got[:3]                  # evicted, located again


def _shot(impl, device, src):
    nz, nx = 25, 41
    x = np.arange(nx)
    topo = 3.0 - 3.0 * np.exp(-((x - 20) / 7.0) ** 2)
    dtype = torch.float64 if device == "cpu" else torch.float32
    prop = PropSEM(ElasticSEM2DDeformed, shape=(nz, nx), dh=5.0, dt=4e-4, n_order=4, abcn=8,
                   free_surface=True, topography=topo, f_dominant=15.0, impl=impl, device=device,
                   dtype=dtype, source_type=["sxx", "szz"], receiver_type=["vx", "vz"])
    nt = 150
    t = np.arange(nt) * 4e-4 - 0.08
    a = (np.pi * 15 * t) ** 2
    w = torch.tensor((1 - 2 * a) * np.exp(-a), dtype=dtype, device=device)
    rx = np.arange(3, 38, 3.0)
    rec = np.stack([rx, np.interp(rx, x, topo)], -1)[None]
    ms = [torch.full((nz, nx), v, dtype=dtype, device=device) for v in (2400.0, 1300.0, 2000.0)]

    def run(p, s):
        if impl == "eager":
            s, r = torch.tensor(s, dtype=torch.float64), torch.tensor(rec.repeat(len(s), 0))
        else:
            r = rec.repeat(len(s), 0)
        with torch.no_grad():
            out = p(w, s, r, models=ms)
        return out[0] if isinstance(out, (tuple, list)) else out
    return prop, run


@pytest.mark.parametrize("impl,device", [
    ("eager", "cpu"),
    pytest.param("c", "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")),
])
def test_records_do_not_depend_on_the_record(impl, device):
    """Shots run after others (their receivers' and one source's stamps from
    the record) give the records the same shots give on a fresh propagator.
    Bit for bit on the CPU; the CUDA kernels assemble with atomics, so there
    to their run-to-run noise (~1e-5 of the peak: a wrong stamp is O(1))."""
    shots = np.array([[8.0, 7.0], [20.0, 8.5], [31.0, 7.0]])
    prop, run = _shot(impl, device, shots)
    run(prop, shots[:2])
    later = run(prop, shots[1:])                                    # shot 1 again, shot 2 new
    fresh_prop, fresh = _shot(impl, device, shots)
    again = fresh(fresh_prop, shots[1:])
    if device == "cpu":
        assert torch.equal(later, again)
    else:
        torch.testing.assert_close(later, again, rtol=0, atol=1e-4 * float(again.abs().max()))


# ------------------------------------------------------------------------------------------ #
# a point on a face two elements share: the higher element, in either dtype
# ------------------------------------------------------------------------------------------ #
def _grid_prop(eq, shape, dh, dtype):
    return PropSEM(eq, shape=shape, dh=dh, dt=1e-4, nt=4, n_order=4, f_dominant=10.0,
                   free_surface=False, abcn=8, dev="cpu", dtype=dtype, impl="eager")


@pytest.mark.parametrize("dh", [10.0, 0.1, 7.3])
@pytest.mark.parametrize("eq,shape", [
    (AcousticSEM2DDeformed, (17, 21)), (AcousticSEM3DDeformed, (9, 9, 13)),
    (AcousticSEM2D, (17, 21)), (AcousticSEM3D, (9, 9, 13))],
    ids=["quad9", "hex27", "quad4", "hex8"])
def test_a_grid_point_on_an_element_face_takes_the_higher_element_in_either_dtype(eq, shape, dh):
    """A receiver on an element edge, face or corner records the element-local fields (a
    Biot stress or flux) of the element it is located in. The locator took whichever side
    it tried first: on a Quad9 / Hex27 mesh an order set by the element centres' round-off,
    which the float32 and the float64 mesh of one model broke the opposite ways (205 of a
    2-D model's 633 edge points, every y face in 3-D); on a Quad4 / Hex8 mesh
    ``int(x / dx_e)``, which a grid spacing float64 does not hold (0.1, 7.3) rounds to the
    lower side. Every model grid point on a face now takes the element that starts at it
    along each axis (right, behind, below), at local coordinate -1 there, in both dtypes."""
    no, elems = 4, {}
    for dtype in (torch.float32, torch.float64):
        p = _grid_prop(eq, shape, dh, dtype)
        # the model grid points on a face, (z, [y,] x)
        idx = np.array([i for i in np.ndindex(*shape) if any(k % no == 0 for k in i)])
        g = idx + np.array(p._pad0)                       # the padded grid's indices
        loc = np.array(locate_points(p.mesh, [p._coords(list(map(float, i[::-1]))) for i in idx]))
        k = g // no
        want = (k[:, 0] * p.mesh.nex + k[:, 1] if len(shape) == 2
                else (k[:, 0] * p.mesh.ney + k[:, 1]) * p.mesh.nex + k[:, 2])
        np.testing.assert_array_equal(loc[:, 0].astype(np.int64), want)
        local = loc[:, :0:-1]                              # (ξ, η[, γ]) -> (z, [y,] x)
        assert np.all(local[g % no == 0] == -1.0)
        elems[dtype] = loc[:, 0]
    np.testing.assert_array_equal(elems[torch.float32], elems[torch.float64])


def _gll_nodes_and_their_elements(mesh):
    """Every GLL node of every element (the copies on shared faces too), ``(points (N, d) in
    (x, [y,] z), element (N,), local (N, d) in (ξ, η[, γ]))``, element and local coordinates
    by the rule: along each axis, the element that starts at the node, at -1 there (the last
    element's far face keeps +1)."""
    ngll = mesh.ngll
    no, gll = ngll - 1, mesh.xi.double().numpy()
    if mesh.z_e.dim() == 3:                                    # Quad9: arrays [e, η, ξ]
        counts, strides = (mesh.nex, mesh.nez), (1, mesh.nex)
        pos = np.stack([mesh.x_e.double().numpy(), mesh.z_e.double().numpy()], -1)
    else:                                                      # Hex27: arrays [e, γ, η, ξ]
        counts, strides = (mesh.nex, mesh.ney, mesh.nez), (1, mesh.nex, mesh.nex * mesh.ney)
        pos = np.stack([mesh.x_e.double().numpy(), mesh.y_e.double().numpy(),
                        mesh.z_e.double().numpy()], -1)
    d, E = len(counts), pos.shape[0]
    j = np.stack(np.meshgrid(*[np.arange(ngll)] * d, indexing="ij")[::-1], -1)   # (ξ, η[, γ])
    j = np.broadcast_to(j, (E,) + j.shape).reshape(-1, d)
    e = np.repeat(np.arange(E), ngll ** d)
    k = np.stack([(e // s) % c for s, c in zip(strides, counts)], -1)
    up = (j == no) & (k < np.array(counts) - 1)
    want_t = np.where(j == 0, -1.0, np.where(j == no, np.where(up, -1.0, 1.0), gll[j]))
    want_e = ((k + up) * np.array(strides)).sum(-1)
    return pos.reshape(-1, d), want_e, want_t


@pytest.mark.parametrize("build", [_quad9, _hex27], ids=["quad9", "hex27"])
def test_a_node_on_a_curved_face_takes_the_higher_element_in_either_dtype(build):
    """Under topography the faces are curved and a row's centre depth changes from column
    to column. Every GLL node of the float64 mesh -- inside an element, on an edge or a
    face, at a corner, on the surface -- is located by the rule on the float64 mesh and on
    the float32 one, whose nodes round ~1e-6 of an element away."""
    pts, want_e, want_t = _gll_nodes_and_their_elements(build(torch.float64))
    on = np.abs(want_t) == 1.0
    for dtype, atol in ((torch.float64, 1e-9), (torch.float32, 1e-4)):
        loc = np.array(locate_points(build(dtype), [tuple(p) for p in pts]))
        np.testing.assert_array_equal(loc[:, 0].astype(np.int64), want_e)
        assert np.all(loc[:, 1:][on] == want_t[on])
        np.testing.assert_allclose(loc[:, 1:][~on], want_t[~on], rtol=0, atol=atol)


def test_a_long_float32_line_still_takes_the_higher_element():
    """float32 rounds a node by up to half an ulp of its coordinate, on a long line a good
    part of an element: 2000 elements of 29.2 m (a 7.3 m grid over 58 km) leave the points of
    their edges up to 1.3e-4 off the edges in local units, past a fixed band of 1e-4. The band
    grows with the largest coordinate over the element size, and these points too take the
    element to their right, as on the float64 mesh."""
    nex, nez, h = 2000, 2, 29.2
    i = np.arange(3)
    control = np.zeros((nez, nex, 3, 3, 2))
    control[..., 0] = ((2 * np.arange(nex)[:, None] + i) * (h / 2))[None, :, None, :]
    control[..., 1] = ((2 * np.arange(nez)[:, None] + i) * (h / 2))[:, None, :, None]
    pts = np.stack([np.arange(1, nex) * h, np.full(nex - 1, 0.5 * h)], -1)
    for dtype in (torch.float64, torch.float32):
        mesh = quad9_from_control_nodes(torch.tensor(control), n_order=4, dtype=dtype)
        e, xi, _ = P._locate_in_quad9_many(mesh, pts)
        np.testing.assert_array_equal(e, np.arange(1, nex))
        assert np.all(xi == -1.0)
    # the float32 nodes do put some of these points past 1e-4 off the edges
    got, ok = P._newton_q2(P._locate_geometry(mesh)["control"][np.arange(1, nex)], pts,
                           P._newton_tol(pts), np.zeros_like(pts))
    assert ok.all() and np.abs(got[:, 0] + 1.0).max() > 1e-4


@pytest.mark.parametrize("eq", [AcousticSEM2DDeformed, AcousticSEM2D], ids=["quad9", "quad4"])
def test_a_point_just_off_an_edge_stays_in_its_element(eq):
    """The band is round-off, not a snap to the grid: a point 1e-3 of an element off an edge
    (2 cm of a 40 m element) stays in the element that holds it, in either dtype."""
    for dtype in (torch.float32, torch.float64):
        p = _grid_prop(eq, (17, 21), 10.0, dtype)
        (above, _, eta_a), (below, _, eta_b) = locate_points(
            p.mesh, [p._coords([10.0, 8.0 - 0.002]), p._coords([10.0, 8.0 + 0.002])])
        ez = (8 + p._pad0[0]) // 4                         # the row that starts at z = 8
        assert (above // p.mesh.nex, below // p.mesh.nex) == (ez - 1, ez)
        assert eta_a == pytest.approx(1.0 - 1e-3, abs=1e-5)
        assert eta_b == pytest.approx(-1.0 + 1e-3, abs=1e-5)
