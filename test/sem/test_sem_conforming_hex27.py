"""Hex27 meshes numbered from their elements alone (``ConformingHex27Mesh``), the 3-D twin
of ``test_sem_conforming_mesh.py``: no rows or columns, the nodes shared where the
elements meet.

A structured Hex27 mesh numbered this way is the same mesh (one node for one node, the
same sides and neighbours), and its elements in a random order give its records and
gradient, on every 3-D class that takes a curved mesh.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from sweep.equations.biot import biot_from_rock
from sweep.propagator import EagerOptions
from sweep.sem import AcousticSEM3DDeformed, ElasticSEM3DDeformed, ElasticVSSEM3DDeformed, PropSEM
from sweep.sem.equations import find
from sweep.sem.mesh.conforming import (FACES3, StructuredMeshRequired, as_conforming,
                                       conforming_hex27, is_conforming)
from sweep.sem.mesh.hex8 import boundary_element_faces
from sweep.sem.mesh.hex27 import build_topography_hex27

F64 = torch.float64
SHAPE, DH, N = (13, 17, 17), 10.0, 4                       # (z, y, x)
YY, XX = np.meshgrid(np.arange(17.0), np.arange(17.0), indexing="ij")
HILL = 2.0 + 1.0 * np.sin(XX / 5.0) * np.cos(YY / 6.0)     # rows, z down
ROWS = torch.arange(SHAPE[0], dtype=F64)[:, None, None]
VP = (1800.0 + 30.0 * ROWS
      + 60.0 * torch.sin(torch.arange(SHAPE[2], dtype=F64) / 5.0)).expand(SHAPE).contiguous()
VS, RHO = VP / 1.8, 1000.0 + 0.3 * VP


def _prop(eq, **kw):
    kw = {"abcn": 8, "free_surface": True, "dt": 5e-4, "f_dominant": 12.0, **kw}
    return PropSEM(eq, shape=SHAPE, dh=DH, n_order=N, dev="cpu", dtype=F64, impl="eager",
                   eager_options=EagerOptions(use_compile=False), **kw)


def _shuffled(mesh, seed=0):
    """The structured ``mesh``'s elements in a random order, numbered as a
    conforming mesh."""
    perm = torch.randperm(mesh.n_elements, generator=torch.Generator().manual_seed(seed))
    c = mesh.control_xyz
    return conforming_hex27(c[perm.to(c.device)], n_order=mesh.n_order,
                            dx_band=float(mesh.dx_e), dy_band=float(mesh.dy_e),
                            dz_band=float(mesh.dz_e), dtype=mesh.xi.dtype, device=c.device)


def _shot(prop, models, src, nt=200):
    f0 = prop.f_dominant
    t = np.arange(nt) * prop.dt - 1.2 / f0
    a = (math.pi * f0 * t) ** 2
    w = torch.from_numpy((1 - 2 * a) * np.exp(-a))
    g = np.arange(2.0, 16.0, 4.0)
    X, Y = np.meshgrid(g, g)
    rec = np.stack([X.ravel(), Y.ravel(), np.full(X.size, 5.0)], 1)
    return prop(w, np.array([src]), rec[None], models=models)


def test_a_structured_hex27_mesh_numbered_as_conforming():
    m = build_topography_hex27(6, 5, 4, 600.0, 500.0, 400.0,
                               lambda x, y: 20 + 10 * torch.sin(x / 90) * torch.cos(y / 70),
                               n_order=N, dtype=F64)
    c = as_conforming(m)
    assert is_conforming(c) and not is_conforming(m)
    assert c.n_global == m.n_global and torch.equal(c.x_e, m.x_e) and torch.equal(c.z_e, m.z_e)
    to_c = torch.full((m.n_global,), -1, dtype=torch.long)  # one node for one node
    to_c[m.ibool.reshape(-1)] = c.ibool.reshape(-1)
    assert torch.equal(to_c[m.ibool], c.ibool)
    assert torch.equal(torch.sort(to_c).values, torch.arange(c.n_global))
    assert torch.equal(c.y_global[c.ibool], c.y_e) and torch.equal(c.z_global[c.ibool], c.z_e)
    faces = boundary_element_faces(m)
    for side in FACES3:
        assert torch.equal(torch.sort(getattr(faces, side)).values, getattr(c.boundary, side))
    for e in range(m.n_elements):                # (top, bottom, front, back, left, right)
        ez, r = divmod(e, m.ney * m.nex)
        ey, ex = divmod(r, m.nex)
        lay = m.ney * m.nex
        assert c.neighbors[e].tolist() == [e - lay if ez else -1,
                                           e + lay if ez < m.nez - 1 else -1,
                                           e - m.nex if ey else -1,
                                           e + m.nex if ey < m.ney - 1 else -1,
                                           e - 1 if ex else -1,
                                           e + 1 if ex < m.nex - 1 else -1]
    with pytest.raises(StructuredMeshRequired, match="rows and columns"):
        c.ney


@pytest.mark.parametrize("kw", [{}, dict(topography=HILL),
                                dict(interfaces=[6.0 + np.sin(XX / 4.0)],
                                     interface_elements=[2, 2])],
                         ids=["flat", "topography", "graded"])
def test_the_general_read_is_the_structured_read(kw):
    """Measured 7.6e-16 to 9.5e-16."""
    p = _prop(AcousticSEM3DDeformed, **kw)
    grid = VP + 200.0 * torch.rand(SHAPE, dtype=F64, generator=torch.Generator().manual_seed(3))
    want = p._interp_to_gll(grid)
    p.mesh = as_conforming(p.mesh)
    got = p._interp_to_gll(grid)
    assert float((got - want).abs().max() / want.abs().max()) < 1e-14


@pytest.mark.parametrize("case", ["acoustic topography", "elastic explosion on a corner"])
def test_shuffled_conforming_mesh_gives_the_structured_records_and_gradient(case):
    """Measured: records 9.3e-16 and 1.4e-15, gradients 4.4e-15 and 1.6e-15 to 2.3e-15."""
    if case == "acoustic topography":
        eq, kw, src = AcousticSEM3DDeformed, dict(topography=HILL), [9.0, 7.0, 7.0]
    else:                    # (8, 8, 8) is the corner of eight elements: an EdgeStamp
        eq, kw, src = (ElasticVSSEM3DDeformed, dict(source_type=["sxx", "syy", "szz"]),
                       [8.0, 8.0, 8.0])
    values = {"vp": VP, "vs": VS, "rho": RHO}
    out = []
    for shuffle in (False, True):
        p = _prop(eq, **kw)
        if shuffle:
            p.mesh = _shuffled(p.mesh)
        ms = [values[n].clone().requires_grad_(True) for n in p.model_names]
        d = _shot(p, ms, src, nt=150)
        d.square().sum().backward()
        out.append((d.detach(), [m.grad for m in ms]))
    (d0, g0), (d1, g1) = out
    assert float((d1 - d0).norm() / d0.norm()) < 1e-12
    for a, b in zip(g1, g0):
        assert float((a - b).norm() / b.norm()) < 1e-10


def _grid_models(prop):
    """Grid models of every parameter ``prop`` takes, by name; a Biot rock (two layers)
    from :func:`biot_from_rock`."""
    vals = {"vp": VP, "vs": VS, "rho": RHO, "epsilon": 0.12, "delta": 0.05, "gamma": 0.08,
            "theta": 0.3, "phi": 0.2, "Qp": 60.0, "Qs": 40.0}
    if "H" in prop.model_names:
        deep = (ROWS > 6).to(F64).expand(SHAPE)
        biot = biot_from_rock(k_s=36e9, rho_s=2650.0, k_f=2.25e9, rho_f=1000.0, eta=1e-3,
                              k_d=8e9 + 6e9 * deep, mu=6e9 + 5e9 * deep, phi=0.25 - 0.1 * deep,
                              kappa=1e-13, tortuosity=2.0)
        vals.update(zip(["H", "mu", "C", "M", "rho", "rho_f", "m", "b"], biot))
    return [torch.as_tensor(vals[n], dtype=F64).expand(SHAPE).contiguous()
            for n in prop.model_names]


@pytest.mark.parametrize("eq", find(ndim=3, mesh="curved"), ids=lambda c: c.__name__)
def test_every_curved_3d_class_runs_on_a_shuffled_mesh(eq):
    """Each 3-D class that takes a curved mesh builds and steps on one with explicit
    connectivity: the structured mesh's elements, shuffled, give its records (measured
    2.0e-16 to 1.4e-15). The displacement class takes no absorbing layer."""
    kw = dict(topography=HILL, abcn=0 if eq is ElasticSEM3DDeformed else 8)
    p0, p1 = _prop(eq, **kw), _prop(eq, **kw)
    p1.mesh = _shuffled(p0.mesh)
    models = _grid_models(p0)
    a, b = (_shot(p, models, [9.0, 7.0, 7.0], nt=100) for p in (p0, p1))
    assert float(a.abs().max()) > 0
    assert float((b - a).norm() / a.norm()) < 1e-12


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the CUDA kernels")
def test_cuda_runs_a_shuffled_mesh_as_eager_runs_the_structured_one():
    """impl='c' reads the mesh through its connectivity only: on the structured mesh's
    elements in a random order (float32) it gives eager's records and gradient on the
    structured mesh (float64). Measured: records 5.3e-7, gradients 1.8e-6, 7.5e-7,
    8.3e-7 (impl='c' on the structured mesh: 4.2e-7; 1.8e-6, 7.5e-7, 8.4e-7)."""
    out = []
    for impl, dt in (("c", torch.float32), ("eager", F64)):
        kw = {"eager_options": EagerOptions(use_compile=False)} if impl == "eager" else {}
        p = PropSEM(ElasticVSSEM3DDeformed, shape=SHAPE, dh=DH, n_order=N, dt=5e-4, abcn=8,
                    free_surface=True, f_dominant=12.0, dev="cuda", dtype=dt, impl=impl,
                    topography=HILL, **kw)
        if impl == "c":
            p.mesh = _shuffled(p.mesh)
        ms = [m.to(dtype=dt, device="cuda").requires_grad_(True) for m in (VP, VS, RHO)]
        d = _shot(p, ms, [9.0, 7.0, 7.0])
        d.square().sum().backward()
        out.append((d.detach().double().cpu(), [m.grad.double().cpu() for m in ms]))
    (dc, gc), (de, ge) = out
    assert float((dc - de).norm() / de.norm()) < 1e-5
    for a, b in zip(gc, ge):
        assert float((a - b).norm() / b.norm()) < 2e-5


def test_a_mesh_that_does_not_conform_is_refused():
    m = build_topography_hex27(3, 3, 2, 300.0, 300.0, 200.0, lambda x, y: 10 + 0 * x,
                               n_order=N, dtype=F64)
    c = m.control_xyz.clone()
    c[0, 1, 1, 2, 0] += 1.0      # element 0's right face bows; its neighbour's does not
    with pytest.raises(ValueError, match="not conforming"):
        conforming_hex27(c, n_order=N, dtype=F64)
    c = m.control_xyz.clone()
    c[0] = c[0].flip(1)          # element 0 upside down: γ runs towards -z
    with pytest.raises(ValueError, match="not upright"):
        conforming_hex27(c, n_order=N, dtype=F64)


def test_return_wavefield_refuses_the_mesh():
    p = _prop(AcousticSEM3DDeformed)
    p.mesh = as_conforming(p.mesh)
    with pytest.raises(NotImplementedError, match="explicit connectivity"):
        p(torch.zeros(50, dtype=F64), np.array([[8.0, 8.0, 6.0]]), np.array([[[8.0, 8.0, 1.0]]]),
          models=[VP], return_wavefield=True)
