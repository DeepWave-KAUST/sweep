"""Meshes with explicit connectivity (``sweep.sem.mesh.conforming``).

A structured mesh's elements, handed over in shuffled order and numbered as a
conforming mesh, are the same discretisation: everything that read the rows
and columns -- the model read, locating sources and receivers (a moment
source on an element corner included), the boundary edges, the C-PML's
slopes -- has a general path, and through it the records and the gradient
come back as on the structured mesh, to rounding. What does not have one
yet refuses the mesh by name.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from sweep.propagator import EagerOptions
from sweep.sem import AcousticSEM2DDeformed, ElasticVSSEM2DDeformed, PropSEM
from sweep.sem.mesh.conforming import (StructuredMeshRequired, as_conforming,
                                       conforming_quad9, is_conforming)
from sweep.sem.mesh.quad9 import boundary_element_edges, build_topography_quad9
from sweep.sem.plane_wave import PlaneWave

F64 = torch.float64
SHAPE, DH, N = (25, 41), 10.0, 4
HILL = 2.0 + 1.5 * np.sin(np.arange(SHAPE[1]) / 6.0)          # rows, z down
ROWS = torch.arange(SHAPE[0], dtype=F64)[:, None]
COLS = torch.arange(SHAPE[1], dtype=F64)[None, :]
VP = 1800.0 + 30.0 * ROWS + 60.0 * torch.sin(COLS / 5.0)
VS, RHO = VP / 1.8, 1000.0 + 0.3 * VP


def _prop(eq, **kw):
    kw = {"abcn": 8, "free_surface": True, "dt": 8e-4, "f_dominant": 12.0, **kw}
    return PropSEM(eq, shape=SHAPE, dh=DH, n_order=N, dev="cpu", dtype=F64, impl="eager",
                   eager_options=EagerOptions(use_compile=False), **kw)


def _shuffled(mesh, seed=0):
    """The structured ``mesh``'s elements in a random order, numbered as a
    conforming mesh."""
    perm = torch.randperm(mesh.n_elements, generator=torch.Generator().manual_seed(seed))
    return conforming_quad9(mesh.control_xy[perm], n_order=mesh.n_order,
                            dx_band=mesh.dx_e, dz_band=mesh.dz_e, dtype=mesh.xi.dtype)


def _shot(prop, models, src, nt=300):
    f0 = prop.f_dominant
    t = np.arange(nt) * prop.dt - 1.2 / f0
    a = (math.pi * f0 * t) ** 2
    w = torch.from_numpy((1 - 2 * a) * np.exp(-a))
    rx = np.arange(2.0, 39.0, 3.0)
    rec = np.stack([rx, np.full_like(rx, 6.0)], 1)
    return prop(w, np.array([src]), rec[None], models=models)


def _record_and_gradient(prop, values, src):
    ms = [values[n].clone().requires_grad_(True) for n in prop.model_names]
    d = _shot(prop, ms, src)
    (d ** 2).sum().backward()
    return d.detach(), [m.grad for m in ms]


def test_a_structured_mesh_numbered_as_conforming():
    m = build_topography_quad9(7, 5, 700.0, 500.0, lambda x: 20 + 15 * torch.sin(x / 90.0),
                               n_order=N, dtype=F64)
    c = as_conforming(m)
    assert is_conforming(c) and not is_conforming(m)
    assert c.n_global == m.n_global and torch.equal(c.x_e, m.x_e) and torch.equal(c.z_e, m.z_e)
    # one node for one node, the same on every element copy
    to_c = torch.full((m.n_global,), -1, dtype=torch.long)
    to_c[m.ibool.reshape(-1)] = c.ibool.reshape(-1)
    assert torch.equal(to_c[m.ibool], c.ibool)
    assert torch.equal(torch.sort(to_c).values, torch.arange(c.n_global))
    assert torch.equal(c.x_global[c.ibool], c.x_e) and torch.equal(c.z_global[c.ibool], c.z_e)
    edges = boundary_element_edges(m)
    for side in ("left", "right", "top", "bottom"):
        assert torch.equal(torch.sort(getattr(edges, side)).values, getattr(c.boundary, side))
    for e in range(m.n_elements):                    # (top, bottom, left, right)
        ez, ex = divmod(e, m.nex)
        assert c.neighbors[e].tolist() == [e - m.nex if ez else -1,
                                           e + m.nex if ez < m.nez - 1 else -1,
                                           e - 1 if ex else -1,
                                           e + 1 if ex < m.nex - 1 else -1]
    assert (c.dx_e, c.dz_e) == (m.dx_e, m.dz_e)
    with pytest.raises(StructuredMeshRequired, match="rows and columns"):
        c.nex
    assert getattr(c, "layout", None) is None


@pytest.mark.parametrize("kw", [{}, dict(topography=HILL),
                                dict(interfaces=[10.0 + np.sin(np.arange(SHAPE[1]) / 4.0)],
                                     interface_elements=[2, 2])],
                         ids=["flat", "topography", "graded"])
def test_the_general_read_is_the_structured_read(kw):
    p = _prop(AcousticSEM2DDeformed, **kw)
    grid = VP + 200.0 * torch.rand(SHAPE, dtype=F64, generator=torch.Generator().manual_seed(3))
    want = p._interp_to_gll(grid)
    p.mesh = as_conforming(p.mesh)
    got = p._interp_to_gll(grid)
    assert float((got - want).abs().max() / want.abs().max()) < 1e-14


@pytest.mark.parametrize("case", ["acoustic topography", "elastic explosion on a corner"])
def test_shuffled_conforming_mesh_gives_the_structured_records_and_gradient(case):
    if case == "acoustic topography":
        eq, kw, src = AcousticSEM2DDeformed, dict(topography=HILL), [21.0, 9.0]
    else:                    # (20, 8) is the corner of four elements: an EdgeStamp
        eq, kw, src = ElasticVSSEM2DDeformed, dict(source_type=["sxx", "szz"]), [20.0, 8.0]
    values = {"vp": VP, "vs": VS, "rho": RHO}
    d0, g0 = _record_and_gradient(_prop(eq, **kw), values, src)
    p = _prop(eq, **kw)
    p.mesh = _shuffled(p.mesh)
    d1, g1 = _record_and_gradient(p, values, src)
    assert float((d1 - d0).norm() / d0.norm()) < 1e-12
    for a, b in zip(g1, g0):
        assert float((a - b).norm() / b.norm()) < 1e-10


def test_a_mesh_that_does_not_conform_is_refused():
    m = build_topography_quad9(4, 3, 400.0, 300.0, lambda x: 10 + 0 * x, n_order=N, dtype=F64)
    c = m.control_xy.clone()
    c[0, 1, 2, 0] += 1.0                  # element 0's right face bows; its neighbour's does not
    with pytest.raises(ValueError, match="not conforming"):
        conforming_quad9(c, n_order=N, dtype=F64)
    c = m.control_xy.clone()
    c[0] = c[0].flip(1)                   # element 0 mirrored: ξ runs towards -x
    with pytest.raises(ValueError, match="not upright"):
        conforming_quad9(c, n_order=N, dtype=F64)


def test_paths_without_a_general_version_refuse_the_mesh():
    p = _prop(ElasticVSSEM2DDeformed)
    p.mesh = as_conforming(p.mesh)
    values = [VP, VS, RHO]
    w = torch.zeros(300, dtype=F64)
    rec = np.array([[[10.0, 6.0]]])
    with pytest.raises(NotImplementedError, match="explicit connectivity"):
        p(w, np.array([[20.0, 9.0]]), rec, models=values, return_wavefield=True)
    with pytest.raises(NotImplementedError, match="explicit connectivity"):
        p(w, PlaneWave("P", 10.0), rec, models=values)
