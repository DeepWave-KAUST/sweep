"""The unstructured hex mesh (sweep.sem.mesh.hexn): geometry from GLL nodes,
connectivity from coincident nodes, faces, sub-meshes and point location."""

import numpy as np
import pytest
import torch

from sweep.sem.mesh.hex27 import build_topography_hex27
from sweep.sem.mesh.hexn import (hex_mesh_from_control_nodes, hex_mesh_from_nodes,
                                 locate_hex_points, match_faces, merge_coincident_points,
                                 submesh)


def _hex27(nex=3, ney=2, nez=3):
    return build_topography_hex27(
        nex, ney, nez, 300.0 * nex, 300.0 * ney, 300.0 * nez,
        lambda x, y: 40.0 * torch.sin(x / 150.0) * torch.cos(y / 110.0) + 60.0,
        n_order=4, dtype=torch.float64)


def _from27(m27):
    xyz = torch.stack([m27.x_global, m27.y_global, m27.z_global], -1)
    return hex_mesh_from_nodes(m27.ibool, xyz)


def test_metric_from_gll_nodes_is_the_q2_metric():
    """The degree-N map of the GLL nodes of a Q2 element is the Q2 map itself."""
    m27 = _hex27()
    h = _from27(m27)
    assert torch.allclose(h.inv_J, m27.inv_J, rtol=0, atol=1e-12 * float(m27.inv_J.abs().max()))
    assert torch.allclose(h.det_J, m27.det_J, rtol=1e-12, atol=0)
    assert torch.equal(h.control_xyz, m27.control_xyz)


def test_connectivity_from_control_nodes():
    """Merging coincident GLL nodes rebuilds the structured numbering's node set."""
    m27 = _hex27()
    h = hex_mesh_from_control_nodes(m27.control_xyz, n_order=4)
    assert h.n_global == m27.n_global
    assert torch.allclose(h.w_jac, m27.w_jac, rtol=1e-12, atol=0)
    # every element sees the same coordinates as the structured mesh
    assert torch.allclose(h.x_global[h.ibool], m27.x_e, rtol=0, atol=1e-9)


def test_merge_survives_a_rounding_straddle():
    """Two copies a hair apart merge even when a grid would split them."""
    base = np.array([[0.5e-6, 0.0, 0.0], [10.0, 0.0, 0.0]])
    pts = np.concatenate([base, base + [[1e-12, 0, 0], [0, 1e-12, 0]]])   # straddles 1e-6 bins
    label, n = merge_coincident_points(pts, 1e-9)
    assert n == 2 and label[0] == label[2] and label[1] == label[3]


def test_faces_of_a_box():
    nex, ney, nez = 3, 2, 3
    pairs, boundary = match_faces(_from27(_hex27(nex, ney, nez)))
    assert len(pairs) == (nex - 1) * ney * nez + nex * (ney - 1) * nez + nex * ney * (nez - 1)
    assert len(boundary) == 2 * (nex * ney + ney * nez + nex * nez)


def test_locate_round_trip():
    h = _from27(_hex27())
    g = np.random.default_rng(0)
    pts = np.stack([g.uniform(10, 890, 20), g.uniform(10, 590, 20), g.uniform(200, 890, 20)], -1)
    elem, loc, dist = locate_hex_points(h, pts)
    assert (np.abs(loc) <= 1.0).all()
    assert dist.max() < 1e-9 * 1000


def test_located_points_are_kept_on_the_mesh(monkeypatch):
    """The same points asked again come back without the search, as copies."""
    import sweep.sem.mesh.hexn as hexn
    h = _from27(_hex27())
    pts = np.array([[300.0, 200.0, 400.0], [700.0, 450.0, 800.0]])
    first = locate_hex_points(h, pts)
    first[1][:] = 0.0                                      # the caller may write into it
    monkeypatch.setattr(hexn, "_locate_hex_points", lambda *a: pytest.fail("searched again"))
    again = locate_hex_points(h, pts)
    assert np.abs(again[1]).max() > 0
    assert np.array_equal(again[0], locate_hex_points(h, pts)[0])


def test_submesh_slices_the_metric():
    h = _from27(_hex27())
    sub, node_of = submesh(h, torch.arange(0, h.n_elements, 2))
    assert torch.equal(sub.w_jac, h.w_jac[::2])
    assert torch.equal(sub.x_global[sub.ibool], h.x_e[::2])
    assert sub.n_global == int(torch.unique(h.ibool[::2]).numel())


def test_inverted_element_refused():
    m27 = _hex27(1, 1, 1)
    xyz = torch.stack([m27.x_global, m27.y_global, m27.z_global], -1)
    with pytest.raises(ValueError, match="non-positive Jacobian"):
        hex_mesh_from_nodes(m27.ibool.flip(-1), xyz)        # mirror: left-handed


def test_existing_equation_runs_on_a_hexmesh():
    """An equation built for Hex27 runs on the same mesh given as a HexMesh, through
    SEMPropagator's own locating and stamping -- a moment tensor on an element face
    shared between the two elements by solid angle -- with the same records."""
    from sweep.sem.equations.elastic3d_deformed import ElasticSEM3DDeformed
    from sweep.sem.propagator import SEMPropagator
    m27 = _hex27()
    h = _from27(m27)
    out = []
    for mesh in (m27, h):
        sh = mesh.x_e.shape
        f = lambda v: torch.full(sh, v, dtype=torch.float64)
        eq = ElasticSEM3DDeformed.build(mesh, f(3000.0), f(1700.0), f(2200.0))
        prop = SEMPropagator.build(
            eq, dt=4e-4, nt=300, source_xz=[(300.0, 170.0, 450.0), (520.0, 330.0, 600.0)],
            receiver_xz=[(100.0, 100.0, 300.0), (800.0, 500.0, 850.0)],
            source_kinds=["moment_tensor", "force"],
            source_payloads=[(1.0, 2.0, -1.5, 0.3, 0.1, -0.2), (0.0, 0.0, 1.0)])
        t = torch.arange(300, dtype=torch.float64) * 4e-4 - 0.03
        out.append(prop.forward((1 - 2 * (np.pi * 40 * t) ** 2) * torch.exp(-(np.pi * 40 * t) ** 2)))
    assert float((out[0] - out[1]).norm() / out[0].norm()) < 1e-10


def test_fluid_solid_faces_found_without_the_grid():
    from sweep.sem.coupling import FluidSolidInterface3D
    m27 = _hex27(3, 2, 4)
    h = _from27(m27)
    fluid = torch.zeros(h.n_elements, dtype=torch.bool)
    fluid[6:12] = True                                     # the second layer of elements
    a = FluidSolidInterface3D.detect(m27, fluid)
    b = FluidSolidInterface3D.detect(h, fluid)
    key = lambda ifc: sorted(zip(ifc.node_idx.reshape(-1).tolist(),
                                 [round(float(v), 6) for v in ifc.weight.reshape(-1)],
                                 [round(float(v), 9) for v in ifc.nz.reshape(-1)]))
    assert a.n_face == b.n_face == 12 and key(a) == key(b)
