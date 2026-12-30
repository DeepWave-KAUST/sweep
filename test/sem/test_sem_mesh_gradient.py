"""The gradient in the control nodes of a deformed mesh.

The metric of a mesh built from control nodes that require grad carries their graph into
the run. ``PropSEM`` returned that gradient times the power of two its backward runs at
(it divided the models' gradients by it, not the mesh's), boundary saving something else
altogether, the CUDA kernels none, or the part of it that runs through the mass, and
none of it said so. The eager gradient is held to central differences
here, and what has none is held to refuse.
"""
from __future__ import annotations

import math

import pytest
import torch

import sweep.sem as S
from sweep.sem.prop_c import C_SUPPORTED, SEMCudaPropagator, sem_c_available
from sweep.propagator import BoundarySaving, Ckpt, EagerOptions, Full
from sweep.sem.mesh.quad9 import quad9_from_control_nodes

NZ, NX, DH, NT, DT, F0 = 25, 33, 10.0, 140, 1e-3, 25.0


def _run(cls, h, memory, dtype=torch.float64, impl="eager", device="cpu", amp=1e9):
    """The record with the interior control nodes moved by ``h`` times a smooth bump, the
    models given on the GLL nodes (a grid model would be read again where they moved)."""
    kw = dict(eager_options=EagerOptions(use_compile=False)) if impl == "eager" else {}
    p = S.PropSEM(cls, shape=(NZ, NX), dh=DH, dt=DT, nt=NT, n_order=4, free_surface=("top",),
                  abcn=8, f_dominant=F0, dev=device, dtype=dtype, impl=impl, memory=memory, **kw)
    m = p.mesh
    c = m.control_xy.reshape(m.nez, m.nex, 3, 3, 2).clone()
    x, z = c[..., 0], c[..., 1]
    b = torch.exp(-((x - x.max() / 2) / 50.0) ** 2 - ((z - 130.0) / 30.0) ** 2)
    c[..., 1] = z + h * torch.where(b > 1e-3, b, torch.zeros_like(b))
    p.mesh = quad9_from_control_nodes(c, n_order=4, dtype=dtype, device=device)
    vs = (1200.0 + 1.5 * m.z_e).detach().requires_grad_(True)
    t = torch.arange(NT, dtype=dtype) * DT - 0.04
    a = (math.pi * F0) ** 2
    w = amp * (1 - 2 * a * t * t) * torch.exp(-a * t * t)
    out = p(w, torch.tensor([[16, 2]]), torch.tensor([[[i, 0] for i in range(4, 29, 4)]]),
            models=[1.8 * vs, vs, torch.full_like(vs, 2000.0)])
    return out, vs


@pytest.mark.parametrize("memory", [Full(), Ckpt(chunks=20)], ids=["full", "ckpt"])
@pytest.mark.parametrize("cls", [S.ElasticSEM2DDeformed, S.ElasticVSSEM2DDeformed],
                         ids=["displacement", "velocity-stress"])
def test_the_control_node_gradient_is_the_central_difference(cls, memory):
    h = torch.zeros((), dtype=torch.float64, requires_grad=True)
    out, _ = _run(cls, h, memory)
    scale = float(out.detach().abs().max())
    loss = lambda o: (o / scale).square().sum()
    loss(out).backward()
    with torch.no_grad():
        up, down = (_run(cls, e, Full())[0] for e in (0.02, -0.02))
        fd = float(loss(up) - loss(down)) / 0.04
    assert float(h.grad) == pytest.approx(fd, rel=1e-5)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs CUDA"))])
def test_small_float32_model_gradients_survive_a_mesh_that_requires_grad(device):
    """A record of 1e-17 puts the gradients of the moduli below the smallest normal float32,
    and only the backward's power of two keeps them. Run unscaled, as a mesh that requires
    grad first had it, vp's gradient lost 6 % there on a GPU."""
    grads = {}
    for dtype in (torch.float64, torch.float32):
        h = torch.zeros((), dtype=dtype, device=device, requires_grad=True)
        out, vs = _run(S.ElasticSEM2DDeformed, h, Full(), dtype=dtype, device=device, amp=1e-6)
        out.square().sum().backward()
        grads[dtype] = vs.grad.double(), h.grad.double()
    for got, want in zip(grads[torch.float32], grads[torch.float64]):
        assert float((got - want).norm()) < 1e-3 * float(want.norm())


def test_a_second_call_on_the_same_mesh_has_a_graph_of_its_own():
    h = torch.zeros((), dtype=torch.float64, requires_grad=True)
    for memory in (Full(), Ckpt(chunks=20)):
        prop = S.PropSEM(S.ElasticSEM2DDeformed, shape=(17, 17), dh=DH, dt=DT, nt=20, n_order=4,
                         abcn=8, f_dominant=F0, dev="cpu", dtype=torch.float64, impl="eager",
                         memory=memory, eager_options=EagerOptions(use_compile=False))
        c = prop.mesh.control_xy.reshape(prop.mesh.nez, prop.mesh.nex, 3, 3, 2)
        models = [torch.full((17, 17), v, dtype=torch.float64) for v in (2000.0, 1100.0, 2000.0)]
        got = []
        prop.mesh = mesh = quad9_from_control_nodes(c * (1.0 + h), n_order=4, dtype=torch.float64)
        for _ in range(2):
            out = prop(torch.ones(20, dtype=torch.float64), torch.tensor([[8, 8]]),
                       torch.tensor([[[4, 8]]]), models=models)
            got += torch.autograd.grad(out.square().sum(), h, retain_graph=True)
        assert prop.mesh is mesh
        assert float(got[0]) != 0.0 and float(got[1]) == pytest.approx(float(got[0]), rel=1e-12)


def test_boundary_saving_refuses_a_mesh_that_requires_grad():
    h = torch.zeros((), dtype=torch.float64, requires_grad=True)
    with pytest.raises(NotImplementedError, match="no gradient in the mesh"):
        _run(S.ElasticVSSEM2DDeformed, h, BoundarySaving())
    with torch.no_grad():                 # nothing to refuse: no backward will run
        _run(S.ElasticVSSEM2DDeformed, h, BoundarySaving())


needs_c = pytest.mark.skipif(not (torch.cuda.is_available() and sem_c_available()),
                             reason="needs CUDA + the compiled sweep._C SEM binding")


@needs_c
@pytest.mark.parametrize("cls", C_SUPPORTED, ids=[c.__name__ for c in C_SUPPORTED])
def test_impl_c_refuses_a_mesh_that_requires_grad(cls):
    ndim = 3 if "3D" in cls.__name__ else 2
    n = 17
    p = S.PropSEM(cls, shape=(n,) * ndim, dh=DH, dt=DT, nt=4, n_order=4, abcn=0,
                  f_dominant=F0, dev="cuda", impl="c")
    p.mesh.x_e = p.mesh.x_e.detach().clone().requires_grad_(True)
    models = [torch.full((n,) * ndim, 1000.0) for _ in p.model_names]
    point = torch.full((1, 1, ndim), n // 2)
    with pytest.raises(NotImplementedError, match="impl='c' has no gradient in the mesh"):
        p(torch.ones(4), point[0], point, models=models)


@needs_c
def test_the_low_level_cuda_propagator_refuses_it_and_no_grad_runs():
    h = torch.zeros((), requires_grad=True)
    f32c = dict(dtype=torch.float32, impl="c", device="cuda")
    with torch.no_grad():
        out, _ = _run(S.ElasticSEM2DDeformed, h, Full(), **f32c)
    assert bool(torch.isfinite(out).all()) and float(out.abs().max()) > 0

    p = S.PropSEM(S.ElasticSEM2DDeformed, shape=(NZ, NX), dh=DH, dt=DT, nt=NT, n_order=4,
                  abcn=8, f_dominant=F0, dev="cuda", impl="c")
    p.mesh.w_jac = p.mesh.w_jac.detach().clone().requires_grad_(True)
    eq = p._build_eq([torch.full((NZ, NX), v) for v in (2000.0, 1100.0, 2000.0)])
    low = SEMCudaPropagator.build(eq, dt=DT, nt=NT, source_xz=[(200.0, 200.0)],
                                  receiver_xz=[(250.0, 200.0)],
                                  source_kinds=["force"], source_payloads=[(0.0, 1.0)])
    with pytest.raises(NotImplementedError, match="impl='c' has no gradient in the mesh"):
        low.forward(torch.ones(NT))
