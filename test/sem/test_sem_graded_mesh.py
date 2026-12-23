"""Element rows graded with depth: PropSEM(interfaces=..., interface_elements=...) with counts
summing to other than the model's rows, :func:`suggest_grading` and
:meth:`PropSEM.check_discretization`.

The mesh is checked as a mesh (positive Jacobians, the absorbing layer at the model's element
height, a linear field's derivative exact), the operator as an operator (symmetric stiffness
with constants in its null space), the model transfer (a linear model read at the share boxes'
centres, every model row in the gradient), and the physics against the uniform mesh (records, a finite-difference
gradient); the CUDA kernels against eager where there is a GPU.
"""
import math
import warnings

import numpy as np
import pytest
import torch

from sweep.propagator import EagerOptions
from sweep.sem import (AcousticPotentialSEM2D, AcousticSEM2DDeformed, AcousticSEM3DDeformed,
                       BiotVSSEM2DDeformed, ElasticSEM2DDeformed, ElasticVSSEM3DDeformed, PropSEM,
                       suggest_grading)

F64 = torch.float64
SHAPE, DH, N = (81, 161), 10.0, 4            # 20 element rows of 40 m in the model
FLAT = np.zeros(SHAPE[1])
GRADED = dict(interfaces=[FLAT + 40.0], interface_elements=[10, 5])   # rows 40-80 at 80 m
VP = torch.linspace(1500.0, 3000.0, SHAPE[0], dtype=F64)[:, None].repeat(1, SHAPE[1])


def _prop(eq=AcousticSEM2DDeformed, **kw):
    kw = {"abcn": 16, "free_surface": True, "dt": 1e-3, "f_dominant": 8.0, **kw}
    return PropSEM(eq, shape=SHAPE, dh=DH, n_order=N, dev="cpu", dtype=F64, impl="eager",
                   eager_options=EagerOptions(use_compile=False), **kw)


def _rows(mesh):
    """Each element row's height (m), from the element corners of the first column."""
    z = mesh.z_e.reshape(mesh.nez, mesh.nex, N + 1, N + 1)[:, 0, :, 0]
    return (z[:, -1] - z[:, 0]).tolist()


def _shot(prop, models, nt=700):
    f0 = prop.f_dominant
    t = np.arange(nt) * prop.dt - 1.2 / f0
    a = (math.pi * f0 * t) ** 2
    w = torch.from_numpy((1 - 2 * a) * np.exp(-a))
    rx = np.arange(8.0, 153.0, 8.0)
    return prop(w, np.array([[80.0, 4.0]]), np.stack([rx, np.full_like(rx, 2.0)], 1)[None],
                models=models)


def test_graded_rows_and_their_absorbing_layer():
    p = _prop(**GRADED)
    m = p.mesh
    assert p._graded and m.nez == 10 + 5 + 4                  # + the 4-row bottom pad
    assert np.allclose(_rows(m), [40.0] * 10 + [80.0] * 5 + [40.0] * 4)
    assert m.dz_e == N * DH                                    # the C-PML's element height
    assert bool((m.det_J > 0).all())
    assert p.element_layer.max() == 1                          # the pad is in the last layer
    u = _prop(interfaces=[FLAT + 40.0], interface_elements=[10, 10])   # sums to the model's
    assert not u._graded and u.mesh.dz_band is None and np.allclose(_rows(u.mesh), 40.0)


def test_a_linear_field_has_its_exact_derivative():
    m = _prop(**GRADED).mesh
    u = 0.3 * m.x_e + 1.7 * m.z_e                              # (E, ngll, ngll)
    d_xi = torch.einsum("bg,eag->eab", m.deriv, u)             # along xi (last axis)
    d_eta = torch.einsum("ag,egb->eab", m.deriv, u)            # along eta
    J = m.inv_J                                                # [..., ref, phys]
    du_dx = J[..., 0, 0] * d_xi + J[..., 1, 0] * d_eta
    du_dz = J[..., 0, 1] * d_xi + J[..., 1, 1] * d_eta
    assert float((du_dx - 0.3).abs().max()) < 1e-12
    assert float((du_dz - 1.7).abs().max()) < 1e-12


def test_the_stiffness_is_symmetric_with_constants_in_its_null_space():
    p = _prop(**GRADED)
    eq = p._build_eq([VP])
    eq = eq[0] if isinstance(eq, tuple) else eq
    g = torch.Generator().manual_seed(0)
    u = torch.randn(p.mesh.n_global, generator=g, dtype=F64)
    v = torch.randn(p.mesh.n_global, generator=g, dtype=F64)
    Ku, Kv = eq.stiffness_apply(u), eq.stiffness_apply(v)
    assert abs(float(u @ Kv - v @ Ku)) < 1e-12 * float(u.abs().sum() * Kv.abs().max())
    one = torch.ones(p.mesh.n_global, dtype=F64)
    assert float(eq.stiffness_apply(one).abs().max()) < 1e-12 * float(Ku.abs().max())
    assert bool((eq.mass > 0).all())


def test_the_model_is_read_without_gaps():
    p = _prop(**GRADED)
    vp = VP.clone().requires_grad_(True)
    g = p._interp_to_gll(vp)
    z = (p.mesh.z_e.reshape(-1) / DH - p._pad0[0]).clamp(0, SHAPE[0] - 1)
    exact = 1500.0 + 1500.0 * z / (SHAPE[0] - 1)
    # a linear model, at the share boxes' centres: within 0.01344 of the tallest rows,
    # 80 m, of the node, where the box is inside the model
    inside = z < SHAPE[0] - 2
    err = (g.detach().reshape(-1) - exact).abs()
    assert float(err[inside].max()) < 0.0135 * 8 * 1500.0 / (SHAPE[0] - 1)
    g.sum().backward()
    assert bool((vp.grad.sum(1) > 0).all())                  # every model row is in the gradient


def _linear_at_nodes(p):
    """VP, the linear model, at the mesh's GLL nodes: a GLL-native model, read by neither."""
    z = (p.mesh.z_e / DH - p._pad0[0]).clamp(0, SHAPE[0] - 1)
    return 1500.0 + 1500.0 * z / (SHAPE[0] - 1)


def test_graded_records_match_the_uniform_mesh():
    # 5 Hz: the coarse rows still get 9 GLL points per wavelength (5.2e-6 measured; at
    # 8 Hz, 5.6 points, the difference is 2.3e-4 -- the coarse rows' discretization error)
    u, g = _prop(f_dominant=5.0), _prop(f_dominant=5.0, **GRADED)
    d_u, d_g = _shot(u, [_linear_at_nodes(u)]), _shot(g, [_linear_at_nodes(g)])
    assert float((d_g - d_u).norm() / d_u.norm()) < 2e-5
    # read from the grid, each mesh reads the model at its boxes' centres, up to 0.0134 of
    # its rows off the nodes: 0.5 m in the 40 m rows, 1.1 m in the 80 m ones (2.1e-4)
    d_u, d_g = _shot(u, [VP]), _shot(g, [VP])
    assert float((d_g - d_u).norm() / d_u.norm()) < 4e-4


def test_the_graded_gradient_matches_finite_differences():
    shape = (41, 81)                                           # small: six runs
    p = PropSEM(AcousticSEM2DDeformed, shape=shape, dh=DH, n_order=N, dev="cpu", dtype=F64,
                impl="eager", eager_options=EagerOptions(use_compile=False), abcn=8,
                free_surface=True, dt=1e-3, f_dominant=8.0,
                interfaces=[np.full(shape[1], 20.0)], interface_elements=[5, 3])
    vp0 = torch.linspace(1500.0, 3000.0, shape[0], dtype=F64)[:, None].repeat(1, shape[1])
    t = np.arange(400) * 1e-3 - 0.15
    w = torch.from_numpy((1 - 2 * (math.pi * 8.0 * t) ** 2) * np.exp(-(math.pi * 8.0 * t) ** 2))
    rx = np.arange(4.0, 77.0, 6.0)
    geom = (np.array([[40.0, 4.0]]), np.stack([rx, np.full_like(rx, 2.0)], 1)[None])
    obs = p(w, *geom, models=[vp0 * 1.01])
    zz, xx = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
    # in the coarse rows and clear of the model's edge: the absorbing layer reads the edge
    # row, a dependence the gradient leaves out by design (test_sem_pad_gradient), so a blob
    # whose tail reaches it (row 30 here) parts from central differences by 4e-7
    blob = torch.from_numpy(np.exp(-(((zz - 25.0) / 4.0) ** 2 + ((xx - 40.0) / 8.0) ** 2)))
    loss = lambda vp: 0.5 * ((p(w, *geom, models=[vp]) - obs) ** 2).sum()
    vp = vp0.clone().requires_grad_(True)
    loss(vp).backward()
    ad = float((vp.grad * blob).sum())                         # the blob in the coarse rows
    fd = lambda h: (float(loss(vp0 + h * blob)) - float(loss(vp0 - h * blob))) / (2 * h)
    f2, f1 = fd(2.0), fd(1.0)                                  # m/s at the blob's peak
    assert abs(f1 - ad) < 0.3 * abs(f2 - ad)                   # the O(h^2) truncation
    rich = (4.0 * f1 - f2) / 3.0                               # Richardson: O(h^4)
    assert abs(rich - ad) < 1e-8 * abs(ad), (f2, f1, rich, ad)   # 7.7e-11 measured


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the CUDA kernels")
@pytest.mark.parametrize("eq", [AcousticPotentialSEM2D, ElasticSEM2DDeformed])
def test_cuda_matches_eager_on_a_graded_mesh(eq):
    """impl='c' against eager in float64: float32 rounding."""
    common = dict(shape=SHAPE, dh=DH, n_order=N, dt=1e-3, abcn=16, free_surface=True,
                  f_dominant=8.0, dev="cuda", **GRADED)
    out = {}
    for impl, dtype in (("c", torch.float32), ("eager", F64)):
        vals = {"vp": VP, "vs": VP / 1.8, "rho": torch.full(SHAPE, 2000.0)}
        p = PropSEM(eq, impl=impl, dtype=dtype, **common)
        ms = [vals[n].to(device="cuda", dtype=dtype).requires_grad_(True)
              for n in p.model_names]
        d = _shot(p, ms)
        (d ** 2).sum().backward()
        out[impl] = (d.detach(), [m.grad for m in ms])
    rel = lambda a, b: float((a.double() - b).norm() / b.norm())
    # measured: records 2.2e-6 (acoustic), 3.5e-6 (elastic); gradients 5.4e-6, and 8.3e-6,
    # 1.0e-5, 4.6e-6 (eager in float32 against float64: up to 3.4e-6 and 5.2e-6)
    assert rel(out["c"][0], out["eager"][0]) < 2e-5
    for name, a, b in zip(p.model_names, out["c"][1], out["eager"][1]):
        assert rel(a, b) < 5e-5, name


SHAPE3 = (41, 17, 17)                        # 10 element rows of 40 m in the model
GRADED3 = dict(interfaces=[np.full(SHAPE3[1:], 20.0)], interface_elements=[5, 3])


def _shot3(eq, dev, impl, dtype, grad=True, nt=300, **kw):
    if impl == "eager":
        kw["eager_options"] = EagerOptions(use_compile=False)
    p = PropSEM(eq, shape=SHAPE3, dh=DH, n_order=N, dt=1e-3, abcn=8, free_surface=True,
                f_dominant=5.0, dev=dev, dtype=dtype, impl=impl, **kw)
    vp = torch.linspace(1500.0, 3000.0, SHAPE3[0], dtype=dtype)[:, None, None].repeat(
        1, *SHAPE3[1:])
    vals = {"vp": vp, "vs": vp / 1.8, "rho": torch.full(SHAPE3, 2000.0, dtype=dtype)}
    ms = [vals[n].to(dev).clone().requires_grad_(grad) for n in p.model_names]
    t = np.arange(nt) * 1e-3 - 0.24
    w = torch.from_numpy((1 - 2 * (math.pi * 5.0 * t) ** 2) * np.exp(-(math.pi * 5.0 * t) ** 2))
    g = np.arange(2.0, 15.0, 3.0)
    X, Y = np.meshgrid(g, g)
    rec = np.stack([X.ravel(), Y.ravel(), np.full(X.size, 1.0)], 1)[None]
    d = p(w.to(device=dev, dtype=dtype), np.array([[8.0, 8.0, 2.0]]), rec, models=ms)
    if not grad:
        return p, d.detach().cpu().double(), None
    (d ** 2).sum().backward()
    return p, d.detach().cpu().double(), [m.grad.cpu().double() for m in ms]


def test_a_graded_hex27_mesh():
    pu, du, _ = _shot3(AcousticSEM3DDeformed, "cpu", "eager", F64, grad=False, nt=200)
    pg, dg, _ = _shot3(AcousticSEM3DDeformed, "cpu", "eager", F64, grad=False, nt=200, **GRADED3)
    assert pg.mesh.nez == 5 + 3 + 2 and pg.mesh.dz_e == N * DH
    assert pg.mesh.n_elements < pu.mesh.n_elements
    assert float((dg - du).norm() / du.norm()) < 1e-5
    vp = torch.linspace(1500.0, 3000.0, SHAPE3[0], dtype=F64)[:, None, None].repeat(
        1, *SHAPE3[1:]).requires_grad_(True)
    pg._interp_to_gll(vp).sum().backward()
    assert bool((vp.grad.sum((1, 2)) > 0).all())              # every model row read


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the CUDA kernels")
@pytest.mark.parametrize("eq", [AcousticSEM3DDeformed, ElasticVSSEM3DDeformed])
def test_cuda_matches_eager_on_a_graded_hex27_mesh(eq):
    """impl='c' against eager in float64 (the 3-D acoustic classes run impl='c' through
    one SEM DD strip)."""
    p, dc, gc = _shot3(eq, "cuda", "c", torch.float32, **GRADED3)
    _, de, ge = _shot3(eq, "cuda", "eager", F64, **GRADED3)
    # measured: records 5.4e-7 (acoustic), 4.3e-7 (elastic); gradients 8.7e-7, and 1.2e-6,
    # 3.8e-7, 3.4e-7 (eager in float32 against float64: up to 4.6e-7 and 1.3e-6)
    assert float((dc - de).norm() / de.norm()) < 5e-6
    for name, a, b in zip(p.model_names, gc, ge):
        assert float((a - b).norm() / b.norm()) < 1e-5, name


def test_suggest_grading():
    v = np.linspace(1500.0, 4500.0, 361)[:, None].repeat(201, 1)
    g = suggest_grading(v, 5.0)
    assert g.n_rows < g.n_rows_uniform and g.heights[0] == 20.0          # the slowest rows keep dh's
    for (r0, r1), h in zip(g.rows, g.heights):                          # each row as resolved as
        assert h <= 20.0 * v[r0:r1 + 1].min() / 1500.0 + 1e-9            # the top one
    assert all(b / a <= 2.0 + 1e-9 for a, b in zip(g.heights, g.heights[1:]))
    assert all(r0 % 4 == 0 for r0, _ in g.rows)
    p = PropSEM(AcousticSEM2DDeformed, shape=v.shape, dh=5.0, dt=4e-4, dev="cpu",
                free_surface=True, **g.kwargs)
    assert p.mesh.nez == g.n_rows + 10                                   # + the default pad
    assert suggest_grading(np.full((81, 161), 2000.0), 10.0).kwargs == {}
    slow = v.copy()
    slow[200:240] = 1600.0                                               # a low-velocity zone
    lv = suggest_grading(slow, 5.0)
    assert any(r0 <= 200 and r1 >= 240 and h == 20.0 for (r0, r1), h in zip(lv.rows, lv.heights))
    topo = 10.0 + 6.0 * np.sin(np.arange(201) / 30.0)
    assert suggest_grading(v, 5.0, topography=topo).rows[0][1] > topo.max()
    with pytest.warns(UserWarning, match="points per wavelength"):
        suggest_grading(v, 5.0, f_max=80.0)                              # dh too coarse for 80 Hz
    with pytest.raises(ValueError, match="slowest wave speed"):
        suggest_grading(np.zeros((81, 161)), 10.0)


def test_check_discretization():
    p = _prop(dt=4e-4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = p.check_discretization([VP])                                 # nothing to report
    assert r.warnings == [] and r.courant < 0.9 * r.courant_limit
    with pytest.warns(UserWarning, match="Courant"):
        _prop(dt=4e-3).check_discretization([VP])
    with pytest.warns(UserWarning, match="points per shortest wavelength"):
        _prop(dt=4e-4, f_dominant=40.0).check_discretization([VP])
    g = _prop(dt=4e-4, **GRADED).check_discretization([VP])
    assert g.courant == pytest.approx(r.courant, rel=1e-6)               # the dt bound is lateral
    with pytest.raises(NotImplementedError, match="vp"):
        PropSEM(BiotVSSEM2DDeformed, shape=SHAPE, dh=DH, dt=1e-4,
                dev="cpu").check_discretization([VP] * 8)


def test_what_is_refused():
    with pytest.raises(ValueError, match="needs interfaces"):
        _prop(interface_elements=[20])
    with pytest.raises(ValueError, match="one per layer"):
        _prop(interfaces=[FLAT + 40.0], interface_elements=[10, 0])
    from sweep.sem.dd import SEMModelParallel, StripTopology
    with pytest.raises(NotImplementedError, match="graded"):     # one strip only, so far
        SEMModelParallel(_prop(AcousticPotentialSEM2D, **GRADED), StripTopology(px=2))
