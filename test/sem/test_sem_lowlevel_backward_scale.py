"""The low-level SEM entries run their backward at a power of two too.

PropSEM.forward scales its backward (``sweep.sem.backward_scale``): the CUDA kernels
flush float32 below FLT_MIN to zero, where the moduli gradients of a unit wavelet
live. ``SEMCudaPropagator``, ``SEMGraphGradRunner`` and ``SEMModelParallel`` drive
the kernels without PropSEM.forward; they scale each driver call instead
(``cdrive.apply_recorded``, ``SEMModelParallel.run``). Before they did, at a unit
Ricker against eager float64 (RTX 6000 Ada), ``SEMCudaPropagator`` was off by
5.6e-3 / 1.0e-2 / 9.3e-3 / 4.7e-2 in a Biot rock's H / mu / C / M and by 3.5e-4 to
6.0e-4 under a velocity-stress explosion, and all three entries by 0.88 to 0.96 in
vp / vs / rho under a displacement explosion; after, by 3e-6 to 1.6e-5, as PropSEM.

The sources are explosions (a moment tensor in the Biot rock) whose moment is a unit
Ricker integrated in time, as PropSEM integrates the wavelet of a moment source. Each
test compares an entry's gradient at that wavelet with the one at ``2**20`` times it,
divided by ``2**40``: a power of two scales the forward exactly and ``sum(d**2)`` is
quadratic in it, so where nothing is flushed the two differ only by the run-to-run
floor of the kernels' atomic assembly. The unit run is where the flush was. The
bounds (``TOL``) are 2.7 to 20 times the largest of five runs on an RTX 6000 Ada and
on an A100, and 40 times or more below the errors before the change; both are in the
comment above them.

The graph runner also changes the amplitude from one replay to the next (its scale is
picked in the captured backward, at every replay), and the domain decomposition runs
two strips in one process (one scale over both; across processes the ranks agree on
it by an all-reduce, which ``test/sem/dd_bwd_scale_check.py`` checks under torchrun).
The receiver illumination of a driver call takes the call's own scale back out.
"""
from __future__ import annotations

import types

import numpy as np
import pytest
import torch

from sweep.equations.biot import biot_from_rock
from sweep.sem import PropSEM, cdrive
from sweep.sem.cpml.acoustic import build_cpml
from sweep.sem.cpml.elastic import build_elastic_cpml
from sweep.sem.cpml.elastic_vs import build_simple_elastic_cpml
from sweep.sem.dd import SEMModelParallel, StripTopology
from sweep.sem.equations.acoustic_potential2d import AcousticPotentialSEM2D
from sweep.sem.equations.biot_vs_deformed import BiotVSSEM2DDeformed
from sweep.sem.equations.elastic2d_deformed import ElasticSEM2DDeformed
from sweep.sem.equations.elastic_vs_deformed import ElasticVSSEM2DDeformed
from sweep.sem.graph_runner import SEMGraphGradRunner
from sweep.sem.illumination import Illumination
from sweep.sem.mesh.quad9 import build_axis_aligned_quad9
from sweep.sem.prop_c import SEMCudaPropagator, sem_c_available

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and sem_c_available()),
    reason="needs CUDA + the compiled sweep._C SEM binding")

NEX, NEZ, XMAX, ZMAX = 18, 13, 900.0, 650.0
NT, F0, TSH = 240, 13.0, 0.10
DT = {"elastic": 7e-4, "vs": 5e-4, "biot": 5e-4, "acoustic": 7e-4}
SRC = (452.0, 81.0)                         # inside an element
REC = [(float(x), 122.0) for x in np.linspace(280.0, XMAX - 280.0, 12)]
A = 2.0 ** 20

# Bounds on rel_l2(g(1), g(A) / A**2), per model. The largest of five runs (RTX 6000
# Ada, A100) was 1.9e-6 (elastic), 5.1e-7 (vs), 2.1e-6 (graph), 3.7e-6 (dd); in the
# Biot rock 1.8e-6 in all but M and m, 1.2e-4 and 8.0e-6 -- their own run-to-run
# floor, which the cancellations in them make the largest. Before the change: 1.0 in
# vp, vs, rho (elastic, graph), 6.2e-4 to 9.4e-4 (vs), 2.0e-2 to 3.2e-2 (dd), and
# 2.2e-3 / 2.4e-3 / 8.1e-3 / 0.48 in the Biot H / mu / C / M.
TOL = {"elastic": [1e-5] * 3, "vs": [1e-5] * 3, "graph": [1e-5] * 3, "dd": [1e-5] * 3,
       "biot": [1e-5, 1e-5, 1e-5, 4e-4, 1e-5, 1e-5, 3e-5, 1e-5]}   # H mu C M rho rho_f m b


def _ricker(dt, amp):
    t = np.arange(NT) * dt
    a = (np.pi * F0 * (t - TSH)) ** 2
    return torch.tensor((amp * (1 - 2 * a) * np.exp(-a)).astype(np.float32), device="cuda")


def _moment(dt, amp):
    """The moment of an explosion whose moment rate is ``amp`` times a unit Ricker:
    its running sum times dt, as PropSEM integrates the wavelet of a moment source."""
    return torch.cumsum(_ricker(dt, amp), 0) * dt


def _mesh():
    return build_axis_aligned_quad9(nex=NEX, nez=NEZ, x_max=XMAX, z_max=ZMAX, n_order=4,
                                    dtype=torch.float32, device="cuda")


def _leaves(mesh, kind):
    """The models, element arrays that require grad, layered in depth."""
    zf = mesh.z_e / ZMAX
    if kind == "biot":
        deep = (zf > 0.5).float()
        rock = dict(k_s=36e9, rho_s=2650.0, k_f=2.25e9, rho_f=1000.0, eta=1e-3,
                    k_d=8e9 + 6e9 * deep, mu=6e9 + 5e9 * deep, phi=0.25 - 0.1 * deep,
                    kappa=1e-10, tortuosity=2.0)
        return [torch.as_tensor(c, dtype=torch.float32, device="cuda")
                .expand(zf.shape).contiguous().requires_grad_(True)
                for c in biot_from_rock(**rock)]
    vp = 2400.0 * (1 + 0.25 * zf)
    return [m.contiguous().requires_grad_(True)
            for m in (vp, vp / 1.9, 2000.0 * (1 + 0.15 * zf))]


def _prop(mesh, kind, ms):
    """A unit explosion (a moment tensor in the Biot rock), the default records."""
    dt = DT[kind]
    if kind == "elastic":
        cpml = build_elastic_cpml(mesh, dt=dt, pml_thickness_elements=5, c_max=3000.0,
                                  f_dominant=F0)
        eq = ElasticSEM2DDeformed.build(mesh, *ms, cpml=cpml)
    elif kind == "vs":
        cpml = build_simple_elastic_cpml(mesh, dt=dt, pml_thickness_elements=5,
                                         c_max=3000.0, f_dominant=F0)
        eq = ElasticVSSEM2DDeformed.build(mesh, *ms, cpml=cpml)
    else:
        cpml = build_simple_elastic_cpml(mesh, dt=dt, pml_thickness_elements=5,
                                         c_max=4000.0, f_dominant=F0)
        eq = BiotVSSEM2DDeformed.build(mesh, *ms, cpml=cpml)
    kinds, pay = (["moment_tensor"], [(1.0, 1.0, 0.0)]) if kind == "biot" else (
        ["explosion"], [(1.0,)])
    return eq, SEMCudaPropagator.build(eq, dt=dt, nt=NT, source_xz=[SRC], receiver_xz=REC,
                                       source_kinds=kinds, source_payloads=pay)


def _rel(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm())


def _invariance(grads):
    """Per model, rel_l2 of the unit run's gradient against the 2**20 run's / 2**40."""
    g1, ga = grads(1.0), grads(A)
    assert all(float(g.abs().max()) > 0 for g in ga)
    return [_rel(a, b / A**2) for a, b in zip(g1, ga)]


def _check(errs, tols):
    assert all(e < t for e, t in zip(errs, tols)), list(zip(errs, tols))


def cuda_propagator_error(kind):
    mesh = _mesh()

    def grads(amp):
        ms = _leaves(mesh, kind)
        _, P = _prop(mesh, kind, ms)
        P.forward(_moment(DT[kind], amp)).square().sum().backward()
        return [m.grad for m in ms]

    return _invariance(grads)


@pytest.mark.parametrize("kind", ["elastic", "vs", "biot"])
def test_cuda_propagator(kind):
    _check(cuda_propagator_error(kind), TOL[kind])


def graph_runner_error():
    mesh = _mesh()
    ms = _leaves(mesh, "elastic")
    _, P = _prop(mesh, "elastic", ms)
    runner = SEMGraphGradRunner(P)

    def grads(amp):
        ms = _leaves(mesh, "elastic")
        eq, _ = _prop(mesh, "elastic", ms)
        runner(_moment(DT["elastic"], amp), eq=eq).square().sum().backward()
        return [m.grad for m in ms]

    ga = grads(A)
    g1 = grads(1.0)
    return [_rel(a, b / A**2) for a, b in zip(g1, ga)]


def test_graph_runner_between_replays():
    """One capture, replayed at 2**20 and then at 1 times the wavelet: the scale is
    picked in the captured backward at every replay, not once at the capture."""
    _check(graph_runner_error(), TOL["graph"])


def _node(mesh, x, z):
    """The global id of the GLL node nearest to (x, z)."""
    d = (mesh.x_e - x) ** 2 + (mesh.z_e - z) ** 2
    return int(mesh.ibool.reshape(-1)[int(d.reshape(-1).argmin())])


def model_parallel_error():
    nz, nx = 37, 73                       # with the absorbing layer: 15 x 24 elements
    p = PropSEM(ElasticSEM2DDeformed, shape=(nz, nx), dh=12.5, dt=DT["elastic"], nt=NT,
                n_order=4, abcn=12, free_surface=False, f_dominant=F0, dev="cuda",
                impl="c")
    mesh = p.mesh
    ng = mesh.n_global
    pats = (torch.zeros(ng, device="cuda"), torch.zeros(ng, device="cuda"))
    # beside the cut (the middle of the mesh), inside the absorbing layer's frame
    x0, z0 = 0.5 * float(mesh.x_e.max()) + 75.0, 0.35 * float(mesh.z_e.max())
    # an explosion: four unit forces pointing out, one element row apart
    for k, (dx, dz, s) in enumerate(((25.0, 0, 1.0), (-25.0, 0, -1.0),
                                     (0, 25.0, 1.0), (0, -25.0, -1.0))):
        pats[0 if dz == 0 else 1][_node(mesh, x0 + dx, z0 + dz)] += s
    rec = torch.tensor([_node(mesh, float(x), z0 + 60.0)
                        for x in np.linspace(0.3, 0.7, 12) * float(mesh.x_e.max())],
                       device="cuda")
    dd = SEMModelParallel(p, StripTopology(2))
    zz = torch.linspace(0, 1, nz, device="cuda")[:, None].expand(nz, nx)

    def grads(amp):
        vp = 2400.0 * (1 + 0.25 * zz)
        ms = [m.contiguous().requires_grad_(True)
              for m in (vp, vp / 1.9, 2000.0 * (1 + 0.15 * zz))]
        dd(_moment(DT["elastic"], amp), pats, rec, ms).square().sum().backward()
        return [m.grad for m in ms]

    return _invariance(grads)


def test_model_parallel_two_strips():
    """Two strips in one process: one backward, one scale over both."""
    _check(model_parallel_error(), TOL["dd"])


def illumination_errors(monkeypatch):
    mesh = _mesh()

    def run():
        vp = (1800.0 + 900.0 * mesh.z_e / ZMAX).contiguous().requires_grad_(True)
        cpml = build_cpml(mesh, dt=DT["acoustic"], pml_thickness_elements=5,
                          c_max=2700.0, f_dominant=F0)
        eq = AcousticPotentialSEM2D.build(mesh, vp, torch.full_like(vp, 1000.0),
                                          cpml=cpml)
        P = SEMCudaPropagator.build(eq, dt=DT["acoustic"], nt=NT, source_xz=[SRC],
                                    receiver_xz=REC)
        P.illumination = Illumination(types.SimpleNamespace(mesh=mesh), gll_native=True)
        P.forward(_ricker(DT["acoustic"], 1.0)).square().sum().mul(1e3).backward()
        return P.illumination.source(), P.illumination.receiver()

    boxes, real = [], cdrive.call_scale

    def kept(need_bwd):
        boxes.append(real(need_bwd))
        return boxes[-1]

    monkeypatch.setattr(cdrive, "call_scale", kept)
    s1, r1 = run()
    assert float(boxes[-1].scale) != 1.0       # else the test could not see it
    monkeypatch.setattr(cdrive, "call_scale", lambda need_bwd: None)
    s0, r0 = run()
    return _rel(s1, s0), _rel(r1, r0)


def test_receiver_illumination_takes_the_calls_scale_out(monkeypatch):
    """A driver call outside PropSEM.forward runs its adjoint at its own power of two;
    the receiver illumination it accumulates is that of the unscaled adjoint (the
    same as with the scaling switched off), the source one does not move."""
    es, er = illumination_errors(monkeypatch)
    assert es < 1.5e-5 and er < 1.5e-5, (es, er)      # largest of five: 2.4e-6, 4.2e-6
