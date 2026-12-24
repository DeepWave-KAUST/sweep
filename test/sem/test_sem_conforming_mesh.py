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
from sweep.equations.biot import biot_from_rock
from sweep.sem import (AcousticElasticSEM2D, AcousticPotentialSEM2D, AcousticSEM2DDeformed,
                       ElasticVSSEM2DDeformed, PropSEM)
from sweep.sem.equations import find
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
    c = mesh.control_xy
    return conforming_quad9(c[perm.to(c.device)], n_order=mesh.n_order, dx_band=mesh.dx_e,
                            dz_band=mesh.dz_e, dtype=mesh.xi.dtype, device=c.device)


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
    # an element's own copy of a shared node: equal to rounding, which depends on the CPU
    for at_node, copies in ((c.x_global, c.x_e), (c.z_global, c.z_e)):
        assert (at_node[c.ibool] - copies).abs().max() < 1e-12 * 700.0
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


def _grid_models(prop):
    """Grid models of every parameter ``prop`` takes, by name; a Biot rock (two layers)
    from :func:`biot_from_rock`."""
    vals = {"vp": VP, "vs": VS, "rho": RHO, "epsilon": 0.12, "delta": 0.05, "theta": 0.3,
            "Qk": 60.0, "Qmu": 40.0, "Qp": 60.0, "Qs": 40.0}
    if "H" in prop.model_names:
        deep = (ROWS > 12).to(F64)
        biot = biot_from_rock(k_s=36e9, rho_s=2650.0, k_f=2.25e9, rho_f=1000.0, eta=1e-3,
                              k_d=8e9 + 6e9 * deep, mu=6e9 + 5e9 * deep, phi=0.25 - 0.1 * deep,
                              kappa=1e-13, tortuosity=2.0)
        vals.update(zip(["H", "mu", "C", "M", "rho", "rho_f", "m", "b"], biot))
        vals.update(b_xx=vals["b"], b_xz=0.2 * vals["b"], b_zz=1.5 * vals["b"])
    return [torch.as_tensor(vals[n], dtype=F64).expand(SHAPE).contiguous()
            for n in prop.model_names]


@pytest.mark.parametrize("eq", [c for c in find(ndim=2, mesh="curved")
                                if c is not AcousticElasticSEM2D], ids=lambda c: c.__name__)
def test_every_curved_2d_class_runs_on_a_shuffled_mesh(eq):
    """Each 2-D class that takes a curved mesh builds and steps on one with explicit
    connectivity: the structured mesh's elements, shuffled, give its records. (The
    fluid-solid class sources and records in its water, which a grid model cannot hand
    it element by element; it has a test of its own below.)"""
    p0, p1 = _prop(eq, topography=HILL), _prop(eq, topography=HILL)
    p1.mesh = _shuffled(p0.mesh)
    models = _grid_models(p0)
    a, b = (_shot(p, models, [21.0, 12.0], nt=150) for p in (p0, p1))
    assert float(a.abs().max()) > 0
    assert float((b - a).norm() / a.norm()) < 1e-12     # measured 6e-16 to 6e-15


def test_a_shuffled_mesh_couples_fluid_and_solid_as_the_structured_one():
    """The fluid-solid faces are found through the neighbours, not the rows: the same
    records, and the same gradient at every node (an element-wise model: the fluid
    elements are those above 80 m, as the class takes them)."""
    p0 = _prop(AcousticElasticSEM2D, topography=HILL)
    m0 = p0.mesh
    fl = (m0.z_e.flatten(1).mean(1) < 8 * DH).reshape(-1, 1, 1).expand(m0.x_e.shape)
    vals = [torch.where(fl, 1500.0, p0._interp_to_gll(VP).detach()),
            torch.where(fl, 0.0, p0._interp_to_gll(VS).detach()),
            torch.where(fl, 1000.0, p0._interp_to_gll(RHO).detach())]
    perm = torch.randperm(m0.n_elements, generator=torch.Generator().manual_seed(0))
    p1 = _prop(AcousticElasticSEM2D, topography=HILL)
    p1.mesh = conforming_quad9(m0.control_xy[perm], n_order=N, dx_band=m0.dx_e,
                               dz_band=m0.dz_e, dtype=F64)
    out = []
    for p, ms in ((p0, vals), (p1, [v[perm] for v in vals])):
        ms = [v.clone().requires_grad_(True) for v in ms]
        d = _shot(p, ms, [21.0, 12.0])
        (d ** 2).sum().backward()
        node = [torch.zeros(p.mesh.n_global, dtype=F64).index_add_(
            0, p.mesh.ibool.reshape(-1), v.grad.reshape(-1)) for v in ms]
        out.append((d.detach(), node))
    to_c = torch.full((m0.n_global,), -1, dtype=torch.long)
    to_c[m0.ibool[perm].reshape(-1)] = p1.mesh.ibool.reshape(-1)
    (d0, g0), (d1, g1) = out
    assert float((d1 - d0).norm() / d0.norm()) < 1e-12
    for a, b in zip(g0, g1):
        assert float((b[to_c] - a).norm() / a.norm()) < 1e-10


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the CUDA kernels")
@pytest.mark.parametrize("eq", [AcousticPotentialSEM2D, ElasticVSSEM2DDeformed],
                         ids=lambda c: c.__name__)
def test_cuda_runs_a_shuffled_mesh_as_the_structured_one(eq):
    """impl='c' reads the mesh through its connectivity only: the structured mesh's
    elements in a random order give its records and gradient."""
    out = []
    for shuffle in (False, True):
        p = PropSEM(eq, shape=SHAPE, dh=DH, n_order=N, dev="cuda", impl="c", abcn=8,
                    free_surface=True, dt=8e-4, f_dominant=12.0, topography=HILL)
        if shuffle:
            p.mesh = _shuffled(p.mesh)
        ms = [m.float().cuda().requires_grad_(True) for m in (VP, VS, RHO)][:len(p.model_names)]
        d = _shot(p, ms, [21.0, 12.0])
        d.square().sum().backward()
        out.append((d.detach(), [m.grad for m in ms]))
    (d0, g0), (d1, g1) = out
    assert float((d1 - d0).norm() / d0.norm()) < 2e-5          # measured 1.2e-6, 3.9e-7
    for a, b in zip(g1, g0):
        assert float((a - b).norm() / b.norm()) < 2e-5         # 2.9e-6, 1.1e-6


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
