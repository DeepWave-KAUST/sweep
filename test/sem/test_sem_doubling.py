"""Doubling layers: layers of wider elements, joined by SPECFEM3D's doubling brick
(``sweep.sem.mesh.doubling``, PropSEM's ``interface_coarsening``).

The mesh is checked as a discretisation -- a linear field has no residual away from
the boundary (the patch test, which a node left hanging would fail), the stiffness is
symmetric with the constants in its null space, the elements tile the box -- and then
as a propagator: in a homogeneous model, where the doubling is a mesh line and nothing
else, the records are the uniform mesh's; the gradient is the derivative, and boundary
saving and checkpointing give Full's.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from sweep.propagator import BoundarySaving, Ckpt, EagerOptions
from sweep.sem import (AcousticElasticSEM2D, AcousticPotentialSEM2D, AcousticSEM2DDeformed,
                       AcousticSEM3DDeformed, BiotVSSEM2DDeformed, ElasticSEM2DDeformed,
                       ElasticVSSEM2DDeformed, PropSEM, suggest_grading)
from sweep.sem.equations.acoustic2d_deformed import AcousticSEM2DDeformed as _AcousticEq
from sweep.sem.mesh.conforming import is_conforming
from sweep.sem.mesh.doubling import build_doubled_quad9
from sweep.sem.mesh.quad9 import build_layered_quad9
from sweep.sem.prop_c import sem_c_available

F64 = torch.float64
WAVY = [lambda x: 30.0 + 20.0 * torch.sin(x / 300.0),
        lambda x: 400.0 + 60.0 * torch.cos(x / 500.0),
        lambda x: 900.0 + 40.0 * torch.sin(x / 700.0),
        lambda x: 1500.0 + 0.0 * x]


def _flat(z):
    return lambda x: z + 0.0 * x


def test_widths_of_one_are_the_layered_mesh():
    s = build_layered_quad9(24, 2400.0, 1600.0, WAVY[:3], [4, 5, 6], n_order=4, dtype=F64)
    d = build_doubled_quad9(24, 2400.0, 1600.0, WAVY[:3], [4, 5, 6], [1, 1, 1], n_order=4,
                            dtype=F64)
    assert torch.equal(d.control_xy, s.control_xy) and d.n_global == s.n_global


def test_the_bricks_tile_the_box():
    # widths 1, 2, 4 and back to 2: a brick at the top of layers 1 and 2, one upside down
    # at the bottom of layer 2
    m = build_doubled_quad9(32, 3200.0, 2000.0, [_flat(0.0), _flat(400.0), _flat(900.0),
                                                 _flat(1500.0)], [4, 4, 4, 3], [1, 2, 4, 2],
                            n_order=4, dtype=F64)
    assert is_conforming(m)
    # plain rows: 32 / width elements; a brick row: six per four narrow columns
    assert torch.bincount(m.layer).tolist() == [4 * 32, 48 + 3 * 16, 24 + 2 * 8 + 24, 3 * 16]
    assert float(m.det_J.min()) > 0.0
    assert abs(float(m.w_jac.sum()) - 3200.0 * 2000.0) < 1e-6 * 3200.0 * 2000.0
    assert [int(getattr(m.boundary, s).numel()) for s in ("top", "bottom", "left", "right")] \
        == [32, 16, 15, 15]


@pytest.mark.parametrize("widths, rows", [([1, 2, 4, 2], [4, 3, 3, 2]), ([2, 1, 2, 4], [2, 3, 2, 2])],
                         ids=["1-2-4-2", "2-1-2-4"])
def test_a_linear_field_has_no_residual_inside(widths, rows):
    """The patch test, on curved layers: K u = 0 at every node off the mesh's boundary for
    a linear u, which a non-conforming join (a hanging node) fails; K symmetric, K 1 = 0."""
    m = build_doubled_quad9(32, 3200.0, 2000.0, WAVY, rows, widths, n_order=4, dtype=F64)
    eq = _AcousticEq.build(m, torch.ones_like(m.x_e), dirichlet=())
    K = eq.stiffness_apply
    on_edge = torch.zeros(m.n_global, dtype=torch.bool)
    ib = m.ibool
    for side, (dim, idx) in {"top": (1, 0), "bottom": (1, -1), "left": (2, 0),
                             "right": (2, -1)}.items():
        e = getattr(m.boundary, side)
        on_edge[ib[e].select(dim, idx).reshape(-1)] = True
    u = 0.3 * m.x_global + 0.7 * m.z_global
    r = K(u)
    scale = float(K(torch.where(on_edge, u, torch.zeros_like(u))).abs().max())
    assert float(r[~on_edge].abs().max()) < 1e-11 * scale
    assert float(r[on_edge].abs().max()) > 1e-3 * scale       # the boundary's flux is there
    assert float(K(torch.ones_like(u)).abs().max()) < 1e-12 * scale
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(m.n_global, generator=g, dtype=F64), torch.randn(m.n_global, generator=g, dtype=F64)
    kab, kba = float(torch.dot(a, K(b))), float(torch.dot(b, K(a)))
    assert abs(kab - kba) < 1e-12 * abs(kab)


def test_a_fluid_solid_face_on_a_brick_meets_the_side_it_touches():
    """Fluid above 200 m and in the four narrow elements of the first brick: the outer
    two's slanted bottoms meet the trapezoids' sides, not their tops. The interface is
    found and paired (node for node, either way round) and its quadrature adds up to
    its length; the normals point into the solid."""
    from sweep.sem.coupling import FluidSolidInterface
    from sweep.sem.mesh.domains import DomainMask
    m = build_doubled_quad9(8, 800.0, 400.0, [_flat(0.0), _flat(200.0)], [2, 2], [1, 2],
                            n_order=4, dtype=F64)
    fluid = m.layer == 0
    first = int(fluid.sum())                     # the brick row starts the next layer
    fluid[first:first + 4] = True                # the first brick's narrow elements
    ifc = FluidSolidInterface.detect(m, DomainMask.from_element_flags(m, fluid))
    # e1, e2 bottoms 100 m each; e0, e3 slanted bottoms sqrt(100^2 + 50^2); e3's right
    # side against the next brick 100 m; the fluid layer over the next brick 400 m
    length = 100.0 + 100.0 + 2 * math.hypot(100.0, 50.0) + 100.0 + 400.0
    assert ifc.n_face == 2 + 2 + 1 + 4
    assert abs(float(ifc.weight.sum()) - length) < 1e-9 * length
    assert bool((ifc.nz >= -1e-12).all())        # nothing points up: the solid is below
    assert bool((ifc.nx.abs() > 0.4).any())      # the slanted faces and the vertical one


# --------------------------------------------------------------------------------------- #
# PropSEM
# --------------------------------------------------------------------------------------- #
SHAPE, DH, N, DT = (41, 81), 10.0, 4, 5e-4      # 20 x 10 model elements, 4 pad on each side
IFACE = [np.full(SHAPE[1], 16.0)]                # 160 m


def _prop(widths, rows, eq=AcousticSEM2DDeformed, **kw):
    kw = {"abcn": 16, "free_surface": True, "f_dominant": 8.0, **kw}
    return PropSEM(eq, shape=SHAPE, dh=DH, n_order=N, dt=DT, dev="cpu",
                   dtype=F64, impl="eager", eager_options=EagerOptions(use_compile=False),
                   interfaces=IFACE, interface_elements=rows, interface_coarsening=widths, **kw)


def _shot(p, models, nt=900, src=(40.0, 4.0)):
    t = np.arange(nt) * p.dt - 1.2 / p.f_dominant
    a = (math.pi * p.f_dominant * t) ** 2
    w = torch.from_numpy((1 - 2 * a) * np.exp(-a))
    rx = np.arange(2.0, 79.0, 4.0)
    rec = np.stack([rx, np.full_like(rx, 2.0)], 1)
    models = list(models) if isinstance(models, (list, tuple)) else [models]
    return p(w, np.array([src]), rec[None], models=models)


@pytest.mark.parametrize("eq", [AcousticSEM2DDeformed, ElasticSEM2DDeformed,
                                ElasticVSSEM2DDeformed, AcousticElasticSEM2D],
                         ids=["acoustic", "elastic", "elastic_vs", "water_over_rock"])
def test_a_doubling_in_a_homogeneous_model_is_the_uniform_mesh(eq):
    kw = {"receiver_type": ["p"]} if eq is AcousticElasticSEM2D else {}
    u = _prop([1, 1], [4, 6], eq, **kw)
    d = _prop([1, 2], [4, 3], eq, **kw)          # 80 m elements under 160 m: 10 ppw at 20 Hz
    assert is_conforming(d.mesh) and (d.mesh.n_elements, u.mesh.n_elements) == (238, 392)
    if eq is AcousticElasticSEM2D:               # water down to 160 m: the sea floor runs
        values = ([1500.0, 3000.0], [0.0, 1700.0], [1000.0, 2200.0])   # over the bricks
        a, b = (_shot(p, [p.layered_model(v) for v in values], src=(40.0, 6.0)) for p in (u, d))
    else:
        full = lambda v: torch.full(SHAPE, v, dtype=F64)
        models = [full(3000.0), full(1700.0), full(2200.0)][:len(u.model_names)]
        a, b = _shot(u, models), _shot(d, models)
    assert float((b - a).norm() / a.norm()) < 1e-3   # measured 1.6e-4, 3.5e-5, 8.2e-5, 9.9e-5


def test_the_gradient_on_a_doubled_mesh_is_the_derivative():
    p = _prop([1, 2], [4, 3])
    g = torch.Generator().manual_seed(1)
    rows = torch.arange(SHAPE[0], dtype=F64)[:, None]
    vp0 = 2000.0 + 40.0 * rows + 50.0 * torch.rand(SHAPE, generator=g, dtype=F64)
    vp = vp0.clone().requires_grad_(True)
    loss = lambda m: _shot(p, m, nt=500).square().sum()
    loss(vp).backward()
    d = torch.zeros(SHAPE, dtype=F64)            # off the edge, which the absorbing pad reads
    d[1:-1, 1:-1] = torch.randn(SHAPE[0] - 2, SHAPE[1] - 2, generator=g, dtype=F64)
    analytic = float((vp.grad * d).sum())
    with torch.no_grad():
        fd = [float(loss(vp0 + h * d) - loss(vp0 - h * d)) / (2 * h) for h in (1.0, 0.5)]
    rich = (4 * fd[1] - fd[0]) / 3
    assert abs(rich - analytic) < 1e-7 * abs(analytic)


def test_boundary_saving_and_checkpointing_give_full():
    vp = (2000.0 + 40.0 * torch.arange(SHAPE[0], dtype=F64)[:, None]).expand(SHAPE).contiguous()
    out = []
    for mem in (None, BoundarySaving(), Ckpt(chunks=3)):
        p = _prop([1, 2], [4, 3], **({} if mem is None else {"memory": mem}))
        m = vp.clone().requires_grad_(True)
        _shot(p, m, nt=400).square().sum().backward()
        out.append(m.grad)
    for gr in out[1:]:
        assert float((gr - out[0]).norm() / out[0].norm()) < 1e-13


def test_layers_on_a_doubled_mesh():
    p = _prop([1, 2], [4, 3])
    lay = p.element_layer
    assert lay.shape == (p.mesh.n_elements,) and set(lay.tolist()) == {0, 1}
    # layer 0: 4 rows of 28; layer 1: a brick row (6 per 4 columns), 2 rows of 14, and the
    # bottom pad (4 rows of the model's height, 14 wide) in the layer it borders
    assert torch.bincount(lay).tolist() == [4 * 28, 42 + 2 * 14 + 4 * 14]
    vp = p.layered_model([1500.0, 3000.0])
    assert vp.shape == p.mesh.x_e.shape
    assert set(vp[lay == 1].unique().tolist()) == {3000.0}


def test_the_widths_are_checked():
    with pytest.raises(ValueError, match="powers of two"):
        _prop([1, 3], [4, 3])
    with pytest.raises(ValueError, match="one doubling"):
        PropSEM(AcousticSEM2DDeformed, shape=SHAPE, dh=DH, n_order=N, dt=DT, abcn=16,
                interfaces=[np.full(SHAPE[1], 8.0), np.full(SHAPE[1], 24.0)],
                interface_elements=[2, 2, 2], interface_coarsening=[1, 4, 4])
    with pytest.raises(ValueError, match="change nx or abcn"):
        _prop([1, 2], [4, 3], abcn=12)           # 26 elements wide: not in fours
    with pytest.raises(ValueError, match="one per layer"):
        _prop([1, 2, 2], [4, 3])
    with pytest.raises(ValueError, match="needs interfaces"):
        PropSEM(AcousticSEM2DDeformed, shape=SHAPE, dh=DH, n_order=N, dt=DT,
                interface_coarsening=[1, 2])
    with pytest.raises(NotImplementedError, match="2-D only"):
        PropSEM(AcousticSEM3DDeformed, shape=(17, 17, 33), dh=DH, n_order=N, dt=DT, abcn=16,
                interfaces=[np.full((17, 33), 8.0)], interface_elements=[2, 2],
                interface_coarsening=[1, 2])


def test_suggest_grading_widens_the_fast_layers():
    z = np.arange(SHAPE[0])[:, None] * np.ones((1, SHAPE[1]))
    vp = np.where(z < 16, 1500.0, 3200.0)
    g = suggest_grading(vp, DH, coarsen=True)
    assert g.widths == [1, 2] and g.kwargs["interface_coarsening"] == [1, 2]
    p = PropSEM(AcousticSEM2DDeformed, shape=SHAPE, dh=DH, n_order=N, dt=DT, abcn=16,
                free_surface=True, dtype=F64, **g.kwargs)
    assert is_conforming(p.mesh)
    assert "interface_coarsening" not in suggest_grading(vp, DH).kwargs
    with pytest.raises(ValueError, match="growth=2"):
        suggest_grading(vp, DH, coarsen=True, growth=1.5)


needs_cuda = pytest.mark.skipif(not (torch.cuda.is_available() and sem_c_available()),
                                reason="needs CUDA and the compiled SEM kernels")


@needs_cuda
@pytest.mark.parametrize("eq, memory", [(AcousticPotentialSEM2D, BoundarySaving()),
                                        (ElasticVSSEM2DDeformed, Ckpt(chunks=4)),
                                        (AcousticElasticSEM2D, None)],
                         ids=["acoustic_bs", "elastic_vs_ckpt", "water_over_rock"])
def test_cuda_matches_eager_on_a_doubled_mesh(eq, memory):
    """impl='c' takes the bricks as any other elements: its records and gradient are
    eager's in float64 to float32 rounding, with the kernels' boundary saving and
    checkpointing, and with the sea floor on the bricks' slanted sides."""
    kw = {"receiver_type": ["p"]} if eq is AcousticElasticSEM2D else {}
    out = []
    for impl, mem, dtype in (("c", memory, torch.float32), ("eager", None, F64)):
        p = PropSEM(eq, shape=SHAPE, dh=DH, n_order=N, dt=DT, abcn=16, free_surface=True,
                    f_dominant=8.0, dev="cuda", impl=impl, interfaces=IFACE, dtype=dtype,
                    interface_elements=[4, 3], interface_coarsening=[1, 2],
                    **({} if mem is None else {"memory": mem}),
                    **({"eager_options": EagerOptions(use_compile=False)} if impl == "eager"
                       else {}), **kw)
        assert p.impl == impl
        if eq is AcousticElasticSEM2D:
            base = [p.layered_model(v) for v in ([1500.0, 3000.0], [0.0, 1700.0],
                                                 [1000.0, 2200.0])]
            src = (40.0, 6.0)
        else:
            vp = (2000.0 + 30.0 * torch.arange(SHAPE[0])[:, None]
                  + 60.0 * torch.sin(torch.arange(SHAPE[1]) / 7.0)[None, :])
            base = [vp, vp / 1.8, 1000.0 + 0.3 * vp][:len(p.model_names)]
            src = (40.0, 4.0)
        ms = [m.to(device="cuda", dtype=dtype).requires_grad_(True) for m in base]
        d = _shot(p, ms, nt=700, src=src)
        d.square().sum().backward()
        out.append((d.detach(), [m.grad for m in ms]))
    (dc, gc), (de, ge) = out
    rel = lambda a, b: float((a.double() - b).norm() / b.norm())
    # measured: records 2.8e-6, 1.1e-6, 3.5e-6; each gradient 1.8e-6 to 8.2e-6 (eager in
    # float32 against float64: records 1.1e-6 to 3.7e-6, gradients up to 6.6e-6)
    assert rel(dc, de) < 2e-5
    for name, a, b in zip(p.model_names, gc, ge):
        assert rel(a, b) < 5e-5, name


@needs_cuda
def test_impl_c_leaves_the_2d_biot_classes_on_doubling_layers_to_eager():
    """The 2-D Biot kernels keep four flux copies of a node, as many as a structured
    mesh has; a brick's corners are in six elements."""
    kw = dict(shape=SHAPE, dh=DH, n_order=N, dt=DT, abcn=16, dev="cuda", interfaces=IFACE,
              interface_elements=[4, 3], interface_coarsening=[1, 2])
    with pytest.raises(NotImplementedError, match="doubling layers"):
        PropSEM(BiotVSSEM2DDeformed, impl="c", **kw)
    assert PropSEM(BiotVSSEM2DDeformed, **kw).impl == "eager"
    assert PropSEM(BiotVSSEM2DDeformed, **{**kw, "interface_coarsening": [2, 2]}).impl == "c"
