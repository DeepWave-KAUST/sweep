"""Doubling layers in 3-D (``sweep.sem.mesh.doubling.build_doubled_hex27``, PropSEM's
``interface_coarsening`` on the Hex27 classes): a doubling widens the elements along x
in one element row and along y in the next.

The checks of ``test_sem_doubling.py`` with a y axis. The mesh as a discretisation: the
patch test (a linear field has no residual away from the boundary, which a node left
hanging would fail), a symmetric stiffness with the constants in its null space, the
elements filling the box and its sides, one node per position. Then as a propagator: in
a homogeneous model, where the doubling is a mesh surface and nothing else, the records
are the uniform mesh's; the gradient is the derivative, and boundary saving and
checkpointing give Full's.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from sweep.propagator import BoundarySaving, Ckpt, EagerOptions
from sweep.sem import (AcousticSEM3DDeformed, BiotVSSEM3DDeformed, ElasticSEM3DDeformed,
                       ElasticTTISEM3DDeformed, ElasticVSSEM3DDeformed, PropSEM, suggest_grading)
from sweep.sem.coupling import FluidSolidInterface3D, _hex_face
from sweep.sem.equations.acoustic3d_deformed import AcousticSEM3DDeformed as _AcousticEq
from sweep.sem.mesh.conforming import _FACE3, FACES3, is_conforming
from sweep.sem.mesh.doubling import build_doubled_hex27
from sweep.sem.mesh.hex27 import build_layered_hex27

F64 = torch.float64
WAVY = [lambda x, y: 30.0 + 20.0 * torch.sin(x / 300.0) * torch.cos(y / 400.0),
        lambda x, y: 400.0 + 60.0 * torch.cos(x / 500.0) + 30.0 * torch.sin(y / 350.0),
        lambda x, y: 900.0 + 40.0 * torch.sin((x + y) / 700.0)]


def _flat(z):
    return lambda x, y: z + 0.0 * x


def test_widths_of_one_are_the_layered_mesh():
    s = build_layered_hex27(8, 8, 800.0, 800.0, 1600.0, WAVY, [2, 3, 4], n_order=4, dtype=F64)
    d = build_doubled_hex27(8, 8, 800.0, 800.0, 1600.0, WAVY, [2, 3, 4], [1, 1, 1],
                            n_order=4, dtype=F64)
    assert torch.equal(d.control_xyz, s.control_xyz) and d.n_global == s.n_global


def test_the_bricks_fill_the_box():
    # widths 1, 2, 4 and back to 2: two brick rows at the top of layers 1 and 2, two
    # upside down at the bottom of layer 2
    m = build_doubled_hex27(16, 16, 1600.0, 1600.0, 2000.0,
                            [_flat(0.0), _flat(400.0), _flat(900.0), _flat(1500.0)],
                            [2, 4, 4, 2], [1, 2, 4, 2], n_order=4, dtype=F64)
    assert is_conforming(m)
    # plain rows: (16 / width)^2; a brick row along x: six per four narrow columns along x,
    # over the narrow columns along y; along y: the same, over the wide columns along x
    assert torch.bincount(m.layer).tolist() == [2 * 256,
                                                24 * 16 + 24 * 8 + 2 * 64,
                                                12 * 8 + 12 * 4 + 12 * 4 + 12 * 8,
                                                2 * 64]
    assert float(m.det_J.min()) > 0.0
    box = 1600.0 * 1600.0 * 2000.0
    assert abs(float(m.w_jac.sum()) - box) < 1e-10 * box
    area = {"top": 1600.0 ** 2, "bottom": 1600.0 ** 2, "front": 1600.0 * 2000.0,
            "back": 1600.0 * 2000.0, "left": 1600.0 * 2000.0, "right": 1600.0 * 2000.0}
    for side, (a, e) in zip(FACES3, _FACE3):              # each side covered, once
        el = getattr(m.boundary, side)
        got = float(_hex_face(m, el, 2 - a, -1 if e == 0 else 1)[1].sum())
        assert abs(got - area[side]) < 1e-10 * area[side], side
    assert int(m.boundary.bottom.numel()) == 64
    xyz = torch.stack([m.x_global, m.y_global, m.z_global], -1)      # one node per place
    assert torch.unique(torch.round(xyz * 1e6).long(), dim=0).shape[0] == m.n_global


@pytest.mark.parametrize("widths, rows", [([1, 2, 4], [3, 4, 2]), ([2, 1, 2], [2, 4, 2]),
                                          ([4, 2, 1], [2, 2, 2])],
                         ids=["1-2-4", "2-1-2", "4-2-1"])
def test_a_linear_field_has_no_residual_inside(widths, rows):
    """The patch test, on curved layers: K u = 0 at every node off the mesh's boundary
    for a linear u, which a non-conforming join (a hanging node) fails; K symmetric,
    K 1 = 0. Measured: residuals 5e-16 to 9e-16 of the boundary's, K 1 1e-19,
    symmetry 1e-16 to 9e-16."""
    m = build_doubled_hex27(16, 16, 1600.0, 1600.0, 1600.0, WAVY, rows, widths, n_order=4,
                            dtype=F64)
    K = _AcousticEq.build(m, torch.ones_like(m.x_e), dirichlet=()).stiffness_apply
    on_edge = torch.zeros(m.n_global, dtype=torch.bool)
    for side, (a, e) in zip(FACES3, _FACE3):
        el = getattr(m.boundary, side)
        on_edge[m.ibool[el].select(a + 1, 0 if e == 0 else -1).reshape(-1)] = True
    u = 0.3 * m.x_global - 0.2 * m.y_global + 0.7 * m.z_global
    r = K(u)
    scale = float(K(torch.where(on_edge, u, torch.zeros_like(u))).abs().max())
    assert float(r[~on_edge].abs().max()) < 1e-12 * scale
    assert float(r[on_edge].abs().max()) > 1e-3 * scale       # the boundary's flux is there
    assert float(K(torch.ones_like(u)).abs().max()) < 1e-14 * scale
    g = torch.Generator().manual_seed(0)
    a, b = (torch.randn(m.n_global, generator=g, dtype=F64) for _ in range(2))
    kab, kba = float(torch.dot(a, K(b))), float(torch.dot(b, K(a)))
    assert abs(kab - kba) < 1e-12 * abs(kab)


def test_a_fluid_solid_face_on_a_brick_meets_the_side_it_touches():
    """Fluid above 200 m and in the four narrow elements of every brick of the first row:
    the outer two's slanted bottoms meet the trapezoids' sides, not their tops. The
    interface is found and paired and its quadrature adds up to its area; the normals
    point into the solid."""
    m = build_doubled_hex27(8, 8, 800.0, 800.0, 400.0, [_flat(0.0), _flat(200.0)], [2, 2],
                            [1, 2], n_order=4, dtype=F64)
    fluid = m.layer == 0
    first = int(fluid.sum())                     # the x-brick row starts the next layer
    n_row = 6 * 2 * 8                            # six elements, two periods, eight y columns
    fluid[first:first + n_row] = torch.arange(n_row) % 6 < 4
    ifc = FluidSolidInterface3D.detect(m, fluid)
    # per period and y column (100 m): two flat bottoms 100 m wide, two slanted ones
    # sqrt(100^2 + 50^2)
    area = 2 * 8 * 100.0 * (2 * 100.0 + 2 * math.hypot(100.0, 50.0))
    assert ifc.n_face == 2 * 8 * 4
    assert abs(float(ifc.weight.sum()) - area) < 1e-9 * area
    assert bool((ifc.nz > 0).all())              # nothing points up: the solid is below
    assert bool((ifc.nx.abs() > 0.4).any()) and float(ifc.ny.abs().max()) < 1e-12


# --------------------------------------------------------------------------------------- #
# PropSEM
# --------------------------------------------------------------------------------------- #
SHAPE, DH, N, DT = (13, 17, 17), 10.0, 4, 4e-4   # (z, y, x): 3 x 4 x 4 model elements,
IFACE = [np.full(SHAPE[1:], 4.0)]                # 2 pad on each absorbing side; 40 m
VP3 = (2000.0 + 60.0 * torch.arange(SHAPE[0], dtype=F64)[:, None, None]
       + 50.0 * torch.sin(torch.arange(SHAPE[2], dtype=F64) / 4.0)).expand(SHAPE).contiguous()
# (the bricks' half rows set dt: 5.2e-4 at the Courant limit, 4.7e-4 with 10% margin)


def _prop(widths, rows, eq=AcousticSEM3DDeformed, **kw):
    kw = {"abcn": 8, "free_surface": True, "f_dominant": 12.0, **kw}
    return PropSEM(eq, shape=SHAPE, dh=DH, n_order=N, dt=DT, dev="cpu", dtype=F64,
                   impl="eager", eager_options=EagerOptions(use_compile=False),
                   interfaces=IFACE, interface_elements=rows, interface_coarsening=widths, **kw)


def _shot(p, models, nt=500, src=(8.0, 8.0, 6.0)):
    t = np.arange(nt) * p.dt - 1.2 / p.f_dominant
    a = (math.pi * p.f_dominant * t) ** 2
    w = torch.from_numpy((1 - 2 * a) * np.exp(-a))
    g = np.arange(1.0, 16.0, 3.0)
    X, Y = np.meshgrid(g, g)
    rec = np.stack([X.ravel(), Y.ravel(), np.full(X.size, 1.0)], 1)
    models = list(models) if isinstance(models, (list, tuple)) else [models]
    return p(w, np.array([src]), rec[None], models=models)


@pytest.mark.parametrize("eq, tol", [(AcousticSEM3DDeformed, 2e-4),
                                     (ElasticVSSEM3DDeformed, 3e-3),
                                     (ElasticSEM3DDeformed, 2e-3)],
                         ids=["acoustic", "elastic_vs", "elastic"])
def test_a_doubling_in_a_homogeneous_model_is_the_uniform_mesh(eq, tol):
    """In a reflecting box, the source in the bricks along x: the wave crosses the
    doubling up to the receivers and back and forth from the walls. The records differ
    by the wide elements' discretisation, which falls fast with the frequency: measured at
    6, 8, 12 Hz 3.4e-5, 5.8e-5, 6.0e-4 (acoustic) and 5.5e-4, 1.9e-3, 1.2e-2 (elastic,
    velocity-stress); 2.8e-4 at 6 Hz (elastic, displacement). No absorbing layer: its
    band in the wide layer is one wide element for two narrow ones on the uniform mesh,
    which absorbs differently -- 1.9e-3 at 8 Hz with abcn=8, 1.0e-4 with abcn=16
    (acoustic)."""
    u = _prop([1, 1], [1, 2], eq, abcn=0, f_dominant=6.0)
    d = _prop([1, 2], [1, 2], eq, abcn=0, f_dominant=6.0)     # 80 m elements under 40 m
    assert is_conforming(d.mesh) and not is_conforming(u.mesh)
    full = lambda v: torch.full(SHAPE, v, dtype=F64)
    models = [full(3000.0), full(1700.0), full(2200.0)][:len(u.model_names)]
    a, b = _shot(u, models, nt=825), _shot(d, models, nt=825)
    assert float((b - a).norm() / a.norm()) < tol


def test_the_gradient_on_a_doubled_mesh_is_the_derivative():
    p = _prop([1, 2], [1, 2])
    g = torch.Generator().manual_seed(1)
    rows = torch.arange(SHAPE[0], dtype=F64)[:, None, None]
    vp0 = 2000.0 + 60.0 * rows + 50.0 * torch.rand(SHAPE, generator=g, dtype=F64)
    vp = vp0.clone().requires_grad_(True)
    loss = lambda m: _shot(p, m, nt=320).square().sum()
    loss(vp).backward()
    d = torch.zeros(SHAPE, dtype=F64)            # off the edge, which the absorbing pad reads
    d[1:-1, 1:-1, 1:-1] = torch.randn(SHAPE[0] - 2, SHAPE[1] - 2, SHAPE[2] - 2, generator=g,
                                      dtype=F64)
    analytic = float((vp.grad * d).sum())
    with torch.no_grad():
        fd = [float(loss(vp0 + h * d) - loss(vp0 - h * d)) / (2 * h) for h in (1.0, 0.5)]
    rich = (4 * fd[1] - fd[0]) / 3              # measured 1.3e-12 (h = 1: 7.3e-7)
    assert abs(rich - analytic) < 1e-9 * abs(analytic)


def test_boundary_saving_and_checkpointing_give_full():
    vp = (2000.0 + 60.0 * torch.arange(SHAPE[0], dtype=F64)[:, None, None]).expand(
        SHAPE).contiguous()
    out = []
    for mem in (None, BoundarySaving(), Ckpt(chunks=3)):
        p = _prop([1, 2], [1, 2], **({} if mem is None else {"memory": mem}))
        m = vp.clone().requires_grad_(True)
        _shot(p, m, nt=200).square().sum().backward()
        out.append(m.grad)
    for gr in out[1:]:                           # measured 1.4e-15 and 2.6e-16
        assert float((gr - out[0]).norm() / out[0].norm()) < 1e-13


def test_layers_on_a_doubled_mesh():
    p = _prop([1, 2], [1, 2])
    lay = p.element_layer
    assert lay.shape == (p.mesh.n_elements,) and set(lay.tolist()) == {0, 1}
    # layer 0: one row of 8 x 8; layer 1: the two brick rows (6 per 4 columns, along x over
    # 8 narrow columns along y, along y over 4 wide ones along x) and two rows of 4 x 4
    # (with the bottom pad)
    assert torch.bincount(lay).tolist() == [64, 12 * 8 + 12 * 4 + 2 * 16]
    vp = p.layered_model([1500.0, 3000.0])
    assert vp.shape == p.mesh.x_e.shape
    assert set(vp[lay == 1].unique().tolist()) == {3000.0}


def test_the_widths_are_checked():
    with pytest.raises(ValueError, match="change nx, ny or abcn"):
        PropSEM(AcousticSEM3DDeformed, shape=(13, 13, 17), dh=DH, n_order=N, dt=DT, abcn=8,
                interfaces=[np.full((13, 17), 4.0)], interface_elements=[1, 2],
                interface_coarsening=[1, 2])        # 7 elements along y: not in fours
    with pytest.raises(ValueError, match="takes 2 element rows"):
        PropSEM(AcousticSEM3DDeformed, shape=(17, 17, 17), dh=DH, n_order=N, dt=DT, abcn=8,
                interfaces=[np.full((17, 17), 4.0), np.full((17, 17), 8.0)],
                interface_elements=[1, 1, 2], interface_coarsening=[1, 2, 2])


def test_suggest_grading_widens_the_fast_layers():
    z = np.arange(17)[:, None, None] * np.ones((1, 17, 17))
    vp = np.where(z < 4, 1500.0, 3200.0)
    g = suggest_grading(vp, DH, coarsen=True)
    assert g.widths == [1, 2] and g.interface_elements[1] >= 2   # two rows for the doubling
    p = PropSEM(AcousticSEM3DDeformed, shape=vp.shape, dh=DH, n_order=N, dt=DT, abcn=8,
                free_surface=True, dtype=F64, **g.kwargs)
    assert is_conforming(p.mesh)
    # a fast layer one element row thick (grid rows 4-8) is too thin for the four rows of
    # its two 3-D doublings and stays narrow; the thick one from row 12 down widens
    z = np.arange(25)[:, None, None] * np.ones((1, 17, 17))
    vp = np.where(((z >= 4) & (z <= 8)) | (z >= 12), 3200.0, 1500.0)
    g = suggest_grading(vp, DH, coarsen=True)
    assert g.widths == [1, 2] and float(g.interfaces[0].mean()) == 12.0
    p = PropSEM(AcousticSEM3DDeformed, shape=vp.shape, dh=DH, n_order=N, dt=DT, abcn=8,
                free_surface=True, dtype=F64, **g.kwargs)
    assert is_conforming(p.mesh)


# --------------------------------------------------------------------------------------- #
# impl='c'
# --------------------------------------------------------------------------------------- #
@pytest.mark.skipif(not torch.cuda.is_available(), reason="the CUDA kernels")
@pytest.mark.parametrize("eq, abcn, scale, tol", [
    (ElasticVSSEM3DDeformed, 8, 1.0, 2e-5),
    (ElasticTTISEM3DDeformed, 8, 1.0, 3e-4),
    (ElasticSEM3DDeformed, 0, 1e12, 2e-5),
    (AcousticSEM3DDeformed, 0, 1.0, 2e-5)],
    ids=["elastic_vs", "elastic_tti", "elastic", "acoustic"])
def test_cuda_matches_eager_on_a_doubled_mesh(eq, abcn, scale, tol):
    """impl='c' (float32) against eager float64 on the doubled mesh, the records and each
    gradient. Measured, c (eager float32 in brackets): records 4.6e-7 (4.4e-7), 5.2e-7
    (5.0e-7), 1.7e-6 (1.5e-6), 1.7e-6 (2.0e-6); gradients up to 2.5e-6 (1.4e-6), 7.9e-5
    (7.9e-5, vp, through the Thomsen parameters; the others up to 1.0e-5), 3.4e-6
    (3.3e-6), 2.5e-7 (3.6e-7). The displacement class records ~1e-13 m for a unit
    source, and its gradient's increments fall below float32's smallest normal number,
    which the CUDA core flushes to zero (on a structured mesh alike): its source is 1e12.
    The acoustic class without a C-PML: with one, impl='c' is the DD strip driver."""
    grid = {"vp": VP3, "vs": VP3 / 1.8, "rho": 1000.0 + 0.3 * VP3, "epsilon": 0.12,
            "delta": 0.05, "gamma": 0.08, "theta": 0.3, "phi": 0.2}
    out = []
    for impl, dt in (("c", torch.float32), ("eager", F64)):
        kw = {"eager_options": EagerOptions(use_compile=False)} if impl == "eager" else {}
        p = PropSEM(eq, shape=SHAPE, dh=DH, n_order=N, dt=DT, abcn=abcn, free_surface=True,
                    f_dominant=12.0, dev="cuda", dtype=dt, impl=impl, interfaces=IFACE,
                    interface_elements=[1, 2], interface_coarsening=[1, 2], **kw)
        assert p.impl == impl
        ms = [torch.as_tensor(grid[n], dtype=F64).expand(SHAPE).to(dtype=dt, device="cuda")
              .contiguous().requires_grad_(True) for n in p.model_names]
        t = np.arange(400) * DT - 0.1
        a = (math.pi * 12.0 * t) ** 2
        w = (scale * torch.from_numpy((1 - 2 * a) * np.exp(-a))).to(dtype=dt, device="cuda")
        g = np.arange(1.0, 16.0, 3.0)
        X, Y = np.meshgrid(g, g)
        rec = np.stack([X.ravel(), Y.ravel(), np.full(X.size, 1.0)], 1)
        d = p(w, np.array([[8.0, 8.0, 6.0]]), rec[None], models=ms)
        d.square().sum().backward()
        out.append((d.detach().double().cpu(), [m.grad.double().cpu() for m in ms]))
    (dc, gc), (de, ge) = out
    assert float((dc - de).norm() / de.norm()) < 1e-5
    for name, a, b in zip(p.model_names, gc, ge):
        assert float((a - b).norm() / b.norm()) < tol, name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the CUDA kernels")
def test_cuda_refuses_the_classes_it_has_no_kernels_for():
    kw = dict(shape=SHAPE, dh=DH, n_order=N, dt=DT, dev="cuda", interfaces=IFACE,
              interface_elements=[1, 2], interface_coarsening=[1, 2])
    with pytest.raises(NotImplementedError, match="four groups"):
        PropSEM(BiotVSSEM3DDeformed, impl="c", abcn=8, **kw)
    with pytest.raises(NotImplementedError, match="DD strip driver"):
        PropSEM(AcousticSEM3DDeformed, impl="c", abcn=8, **kw)
    assert PropSEM(AcousticSEM3DDeformed, impl=None, abcn=8, **kw).impl == "eager"
    assert PropSEM(AcousticSEM3DDeformed, impl=None, abcn=0, **kw).impl == "c"
