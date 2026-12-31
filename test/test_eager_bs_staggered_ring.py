"""Boundary saving (eager and JAX) is exact in the interior once the
wavefield has crossed into the PML.

The reconstruction zeroes the CPML memory, so every physical cell whose update
reads it has to come back from the saved ring instead of being rebuilt:

* staggered ('substep'): a field at index ``i`` lives at ``i + 1/2``, so on the
  high side of every axis the last physical cell holds half-grid values that
  sit in the first half cell of the PML (``azh``/``axh`` nonzero there); and
  each sub-step's fields have to be restored as soon as it is inverted (the
  inverted velocity half reads the ring's stresses).
* second order ('swap2nd'): the CPML term differentiates ``a * psi``, which
  reaches into the box -- M cells with the equation's FD-order kernels
  (Acoustic, VRZ, VRR, qP Tariq), one with ``torch.gradient``
  (``_memory_reach`` measures it on the equation).

Neither was done: from the steps in which the wavefield reached the PML the
error crept inward, and the interior gradients drifted off the full tape (fp64,
NT=300: 1.6e-5 Acoustic1st, 3.7e-4 Elastic; paper configuration, fp64:
5e-6 Acoustic, 1.5e-5 AcousticVRR).  The interior now matches to round-off; the
outermost cells next to an absorbing layer keep the near-PML error of the design
(their update and imaging read CPML memory that is not stored) -- a sigma=0
``boundary_buffer`` of 2M+1 cells removes it (fp64 1e-15 everywhere).

CPU, fp32 (the eager propagator steps in fp32).  Max error beyond 2 cells of
the physical boundary, relative to the gradient's max, measured before / after
the fix: Acoustic1st 1.3e-5 / <=3.8e-7, Elastic 5.1e-5 / <=3.6e-6, Elastic with
a free surface 4.4e-5 / <=1.3e-6, JAX Acoustic1st 1.6e-5 / 5.1e-8, JAX Elastic
3.6e-4 / 1.7e-5 (fp32 rounding: in x64 the JAX interior matches to 1e-15).
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from conftest import requires_compile, ricker
from sweep.equations import Acoustic, Acoustic1st, AcousticVRR, DASMu, Elastic, ElasticBorn, ElasticVRR
from sweep.propagator._ring_geometry import memory_reach, ring_inner_cells
from sweep.propagator.options import BoundaryOptions, CkptOptions, EagerOptions, MemoryOptions
from sweep.propagator.torch import PropTorch

DT, DH, NT, SO, ABCN = 0.0015, 10.0, 300, 4, 20
SHAPE = (32, 40)
INSET = 2            # cells of the physical boundary left out of the comparison
BOUNDARY = MemoryOptions(strategy="boundary", boundary=BoundaryOptions(storage="gpu"))
TOL_SWAP2ND = 1e-6

# tol: eager; jax_tol: JAX, whose scan autodiff and per-step VJP round apart
CASES = {
    "acoustic1st": dict(cls=Acoustic1st, st=["p"], rt=["p"], kind="acoustic1st", fs=False,
                        tol=4e-6, jax_tol=4e-6),
    "elastic2d": dict(cls=Elastic, st=["sxx", "szz"], rt=["vx", "vz"], kind="elastic", fs=False,
                      tol=1.5e-5, jax_tol=5e-5),
    "elastic2d_fs": dict(cls=Elastic, st=["sxx", "szz"], rt=["vx", "vz"], kind="elastic", fs=True,
                         tol=1.5e-5),
    "acoustic2d": dict(cls=Acoustic, st=["h1"], rt=["h1"], kind="acoustic", fs=False,
                       tol=TOL_SWAP2ND, jax_tol=TOL_SWAP2ND),
    "vrr2d": dict(cls=AcousticVRR, st=["h1"], rt=["h1"], kind="vrr", fs=False,
                  tol=TOL_SWAP2ND, jax_tol=TOL_SWAP2ND),
}


def _models(kind):
    nz, nx = SHAPE
    ramp = lambda top, bot: np.broadcast_to(
        np.linspace(top, bot, nz, dtype=np.float32)[:, None], SHAPE).copy()
    vp = ramp(1800.0, 2400.0)
    true_vp = vp.copy()
    true_vp[nz // 3:2 * nz // 3, nx // 4:3 * nx // 4] += 180.0
    rho = ramp(1000.0, 1200.0)
    if kind == "acoustic1st":
        return [true_vp, rho], [vp, rho]
    if kind == "acoustic":
        return [true_vp], [vp]
    if kind == "vrr":
        r = np.full(SHAPE, 1e-4, np.float32)
        return [true_vp, r, r], [vp, r, r]
    if kind == "elastic_vrr":
        r = np.full(SHAPE, 1e-5, np.float32)
        return [true_vp, true_vp / 1.73, r, r, r, r], [vp, vp / 1.73, r, r, r, r]
    if kind == "born":
        bg, up = [vp, vp / 1.73, rho], np.ones(SHAPE, np.float32)
        return ([*bg, true_vp - vp + 20 * up, (true_vp - vp) / 1.73 + 10 * up, 0 * up],
                [*bg, 15 * up, 8 * up, 5 * up])
    return [true_vp, true_vp / 1.73, rho], [vp, vp / 1.73, rho]


def _geometry():
    nz, nx = SHAPE
    src = np.array([[nx // 2, nz // 4]], dtype=np.int32)
    rx = np.arange(2, nx - 2, 6, dtype=np.int32)
    rec = np.stack([rx, np.full(rx.size, SO // 2, np.int32)], -1)[None]
    return src, rec


def _interior_error(g_ref, g):
    g_ref, g = np.asarray(g_ref, np.float64), np.asarray(g, np.float64)
    inner = (slice(INSET, -INSET),) * g.ndim
    return float(np.abs(g - g_ref)[inner].max() / np.abs(g_ref).max())


def _eager_grads(cfg, memory, init_m, obs, w, src, rec, eager=None, nt=NT, **call):
    eq = cfg["cls"](spatial_order=SO, device="cpu", backend="torch")
    prop = PropTorch(eq, impl="eager", eager_options=eager or EagerOptions(use_compile=False),
                     memory=memory, shape=SHAPE, dev="cpu", dh=DH, dt=DT,
                     source_type=cfg["st"], receiver_type=cfg["rt"], abcn=cfg.get("abcn", ABCN),
                     pml_type=eq.default_pml_type, free_surface=cfg["fs"], nt=nt, B=1)
    ms = [torch.tensor(a, requires_grad=True) for a in init_m]
    out = prop(w, src.copy(), rec.copy(), models=ms, **call)
    if obs is None:
        return out[1] if call.get("return_final_state") else out.detach()
    (out - obs).pow(2).sum().backward()
    return [m.grad for m in ms]


def _check_eager(name, eager=None):
    cfg = CASES[name]
    true_m, init_m = _models(cfg["kind"])
    w = torch.tensor(ricker(NT, DT))
    src, rec = _geometry()
    with torch.no_grad():
        obs = _eager_grads(cfg, None, true_m, None, w, src, rec)
    full = _eager_grads(cfg, None, init_m, obs, w, src, rec, eager)
    bs = _eager_grads(cfg, BOUNDARY, init_m, obs, w, src, rec, eager)
    for k, (g_full, g_bs) in enumerate(zip(full, bs)):
        err = _interior_error(g_full, g_bs)
        assert err < cfg["tol"], f"{name} model {k}: interior error {err:.2e}"


@pytest.mark.parametrize("name", list(CASES))
def test_eager_boundary_saving_interior_matches_full_tape(name):
    _check_eager(name)


@requires_compile
@pytest.mark.parametrize("name", ["elastic2d", "acoustic2d"])
@pytest.mark.parametrize("fused", [False, True], ids=["two_calls", "fused"])
def test_eager_boundary_saving_steps_per_call_interior_matches_full_tape(monkeypatch, name, fused):
    """The k-step backward (``_BoundarySaveSteps``: ``steps_rev``, alone or in
    ``steps_back``) restores the ring the way the one-step driver does.  The
    full tape it is held to runs the same way: compiled, the CPML derivative
    is tap slices instead of a conv2d, which alone moves the acoustic gradient
    by 3e-6 here, against 1e-7 between the two compiled runs."""
    import sweep.propagator._eager_boundary_saving as EBS
    monkeypatch.setattr(EBS, "FUSED_BS_BACKWARD", fused)
    _check_eager(name, EagerOptions(use_compile=True, compile_backend="aot_eager", steps_per_call=4))


def _outer_line_errors(g_ref, g):
    """Relative error of each outermost line (3-D: plane) of cells, the cells it
    shares with another one left out."""
    g_ref, g = np.asarray(g_ref, np.float64), np.asarray(g, np.float64)
    errors = {}
    for axis in range(g.ndim):
        for side, at in (("low", 0), ("high", -1)):
            i = tuple(at if a == axis else slice(INSET, -INSET) for a in range(g.ndim))
            ref = np.linalg.norm(g_ref[i])
            if ref:
                errors[f"{side} side of axis {axis}"] = float(np.linalg.norm((g - g_ref)[i]) / ref)
    return errors


def _symbolic_acoustic1st(**kwargs):
    """Acoustic1st written with sweep.symbolic."""
    from sweep.symbolic import PDE, Eq, Field, Model
    vp, rho = Model("vp"), Model("rho")
    p = Field("p", time_order=1, source=True, receiver=True)
    vx, vz = (Field(f"v{a}", time_order=1, stagger=f"-{a}") for a in "xz")
    pde = PDE([Eq(vz.dt, -p.dz / rho), Eq(vx.dt, -p.dx / rho), Eq(p.dt, -rho * vp**2 * (vx.dx + vz.dz))],
              name="SymAcoustic1stRing")
    return pde.build(2)(**kwargs)


STRESS, STRESS3 = ["sxx", "szz"], ["sxx", "syy", "szz"]
OUTER = {
    "acoustic1st": dict(cls=Acoustic1st, st=["p"], rt=["p"], kind="acoustic1st"),
    "symbolic": dict(cls=_symbolic_acoustic1st, st=["p"], rt=["p"], kind="acoustic1st"),
    "elastic": dict(cls=Elastic, st=STRESS, rt=["vx", "vz"], kind="elastic"),
    "elastic_fs": dict(cls=Elastic, st=STRESS, rt=["vx", "vz"], kind="elastic", fs=True),
    "elastic_born": dict(cls=ElasticBorn, st=STRESS, rt=["svx", "svz"], kind="born"),
    "elastic_vrr": dict(cls=ElasticVRR, st=STRESS, rt=["px", "pz"], kind="elastic_vrr"),
    "dasmu": dict(cls=DASMu, st=STRESS, rt=["exx", "ezz", "exz"], kind="elastic"),
}


def _outer_errors(cfg, abcn, eager=None, nt=600, fm=2.5):
    """Each model's ``_outer_line_errors`` against the full tape."""
    true_m, init_m = _models(cfg["kind"])
    cfg = {"fs": False, "abcn": abcn, **cfg}
    w = torch.tensor(ricker(nt, DT, fm=fm, delay=1.0 / fm))
    src, rec = _geometry()
    with torch.no_grad():
        obs = _eager_grads(cfg, None, true_m, None, w, src, rec, nt=nt)
    full = _eager_grads(cfg, None, init_m, obs, w, src, rec, eager, nt=nt)
    bs = _eager_grads(cfg, BOUNDARY, init_m, obs, w, src, rec, eager, nt=nt)
    return [_outer_line_errors(a, b) for a, b in zip(full, bs)]


# The velocity's gradient is at rounding whatever the PML.  The other models' miss
# the CPML memory the high side's cells read, which falls with the cube of the
# PML's width: at most 1.3e-2 at 10 cells and 1.6e-3 at 20 (ElasticBorn, drho).
OUTER_TOL = {10: 2e-2, 20: 2.5e-3}
VELOCITY = {"elastic_born": (0, 3)}


def _check_outer(name, abcn, eager=None):
    for k, errors in enumerate(_outer_errors(OUTER[name], abcn, eager)):
        tol = 2e-4 if k in VELOCITY.get(name, (0,)) else OUTER_TOL[abcn]
        for where, err in errors.items():
            assert err < tol, f"{name} model {k}, {where}, {abcn}-cell PML: {err:.2e}"


@pytest.mark.parametrize("name, abcn", [(name, 20) for name in OUTER] + [("acoustic1st", 10), ("elastic_born", 10)])
def test_eager_boundary_saving_outermost_cells_at_low_frequency(name, abcn):
    """The outermost physical cells' model gradient at 2.5 Hz.  Their second
    half step reads the first one's result in the ring, which the re-run got
    wrong: the velocity's gradient was 1 to 10 % off there (ElasticVRR: several
    times the gradient itself), the more the lower the frequency.  It gets that
    result from the fields after the step now (``_invariants.at_half_step``)."""
    _check_outer(name, abcn)


@pytest.mark.parametrize("name, source", [("acoustic1st", ["p"]), ("elastic", ["vz"]), ("elastic", STRESS)],
                         ids=["acoustic1st_p", "elastic_vz", "elastic_stress"])
def test_eager_boundary_saving_outermost_cells_from_a_given_state(name, source):
    """The same cells when the forward starts from a wavefield that is in them
    and in the PML, whose backward takes step 0 from that wavefield, against
    checkpoints.  The source is on the bottom row, in a field of the first half
    step (``vz``) or of the second.  (``Acoustic1st`` takes a source in ``p``
    only.)  Two steps, for the first one to count, and forty."""
    cfg = {"fs": False, "abcn": ABCN, **OUTER[name], "st": source}
    init_m, before = _models(cfg["kind"])[1], 500
    (nz, nx), w = SHAPE, torch.tensor(ricker(before, DT, fm=2.5, delay=0.4, scale=1e6))
    src = np.array([[nx // 2, nz - 1]], dtype=np.int32)
    rec = np.stack(np.meshgrid(np.arange(0, nx, 3), np.arange(0, nz, 3)), -1).reshape(1, -1, 2).astype(np.int32)
    with torch.no_grad():
        state = _eager_grads(cfg, None, init_m, None, w, src, rec, nt=before, return_final_state=True)
    for f in cfg["cls"](spatial_order=SO, device="cpu", backend="torch").wavefields[:3]:
        box = state[f].reshape(state[f].shape[-2:])
        pad = (box.shape[0] - nz) // 2
        box = box[pad:pad + nz, pad:pad + nx]
        assert min(float(line.abs().max()) for line in (box[0], box[-1], box[:, 0], box[:, -1])) > 0, f
    for nt in (2, 40):
        ckpt, bs = (_eager_grads(cfg, memory, init_m, 0.0, w[300:300 + nt], src, rec, nt=nt, initial_state=state)
                    for memory in (MemoryOptions(strategy="ckpt", ckpt=CkptOptions(chunks=7)), BOUNDARY))
        for k, (a, b) in enumerate(zip(ckpt, bs)):
            for where, err in _outer_line_errors(a, b).items():
                assert err < (OUTER_TOL[ABCN] if k else 2e-4), f"{name} model {k}, {where}, {nt} steps: {err:.2e}"


@requires_compile
def test_eager_boundary_saving_steps_per_call_outermost_cells(monkeypatch):
    import sweep.propagator._eager_boundary_saving as EBS
    monkeypatch.setattr(EBS, "FUSED_BS_BACKWARD", True)
    _check_outer("elastic_fs", 20, EagerOptions(use_compile=True, compile_backend="aot_eager", steps_per_call=4))


def test_eager_boundary_saving_outermost_cells_with_cpml_strips():
    """Strips move the scattered fields of ElasticBorn in the state: the re-run
    was not given its half step."""
    _check_outer("elastic_born", 20, EagerOptions(use_compile=False, cpml_strips=True))


@pytest.mark.parametrize("strips", [False, True], ids=["full_grid", "strips"])
def test_first_order_equations_take_the_first_half_step(strips, monkeypatch):
    """Every equation boundary saving can run by sub-steps says which fields its
    ``func(half=...)`` takes, and they are the ones it is given, wherever the
    layout of the CPML memories puts them in the state."""
    import sweep.propagator._eager_boundary_saving as EBS
    from sweep.equations import Acoustic1st3D, DASMu3D, Elastic3D
    find, found = EBS._substep_restore_plan, []

    def plan(*args):
        found.append(find(*args)[1])
        return find(*args)

    monkeypatch.setattr(EBS, "_substep_restore_plan", plan)
    for cls in (Acoustic1st, Acoustic1st3D, Elastic, Elastic3D, ElasticBorn, ElasticVRR, DASMu, DASMu3D,
                _symbolic_acoustic1st):
        eq = cls(spatial_order=SO, device="cpu", backend="torch")
        shape = (14,) * eq.ndim
        models = [torch.full(shape, v, requires_grad=True)
                  for v in (2000.0, 1000.0, 1500.0, 1.0, 1.0, 1.0)[:len(eq.models)]]
        name = eq.wavefields[0]
        prop = PropTorch(eq, shape=shape, dh=DH, dt=DT, dev="cpu", source_type=[name], receiver_type=[name], abcn=4,
                         impl="eager", memory=BOUNDARY, nt=2, B=1,
                         eager_options=EagerOptions(use_compile=False, cpml_strips=strips))
        assert (prop._strips is not None) == strips
        at = np.full((1, 1, eq.ndim), 7)
        found.clear()
        prop(torch.ones(2), at.copy(), at.copy(), models=models).sum().backward()
        assert eq.HALF_STEP_FIELDS and found and set(found) == {prop._half_step_slots()}, f"{cls.__name__}: {found}"


@pytest.mark.parametrize("cls, so, reach", [(Acoustic, 4, 2), (Acoustic, 8, 4), (AcousticVRR, 2, 1),
                                            (AcousticVRR, 4, 2), (AcousticVRR, 8, 4)])
def test_swap2nd_ring_takes_in_the_cells_that_read_cpml_memory(cls, so, reach):
    """The 'swap2nd' ring takes in the physical cells whose update reads the
    CPML memory: a*psi is differentiated with the equation's FD-order kernels,
    M cells deep (Acoustic took torch.gradient on a CPU, one cell)."""
    import sweep.propagator._eager_boundary_saving as EBS
    eq = cls(spatial_order=so, device="cpu", backend="torch")
    prop = PropTorch(eq, impl="eager", eager_options=EagerOptions(use_compile=False), memory=BOUNDARY,
                     shape=SHAPE, dev="cpu", dh=DH, dt=DT, abcn=ABCN, nt=4, B=1)
    seen = []
    probe = EBS._memory_reach
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(EBS, "_memory_reach", lambda *a, **k: seen.append(probe(*a, **k)) or seen[-1])
        models = [torch.full(SHAPE, v, requires_grad=True) for v in (2500.0, 1e-4, 1e-4)[:len(eq.models)]]
        src, rec = _geometry()
        prop(torch.tensor(ricker(4, DT)), src.copy(), rec.copy(), models=models)
    assert seen == [reach]
    assert ring_inner_cells("swap2nd", reach) == reach and ring_inner_cells("substep") == 1


def test_memory_reach_counts_physical_cells_only():
    # axis 0: 4 cells of PML+halo each side of a 16-cell box; changes in the
    # PML/ring (index < 4 or >= 20) do not count, one cell in on the low side
    # and two on the high side do
    assert memory_reach([[1, 2, 3, 4], [5]], (24, 30), 2, (4, 5)) == 1
    assert memory_reach([[0, 18, 19], []], (24, 30), 2, (4, 5)) == 2
    assert memory_reach([[], []], (24, 30), 2, (4, 5)) == 0
    # one offset per face, a thinner PML on the high side of axis 0: its box
    # is [4, 22), and a change at 20 is two cells in from that face
    assert memory_reach([[4, 21], []], (24, 30), 2, (4, 2, 5, 5)) == 1
    assert memory_reach([[20], []], (24, 30), 2, (4, 2, 5, 5)) == 2


@pytest.mark.parametrize("name", ["acoustic1st", "elastic2d", "acoustic2d"])
def test_jax_boundary_saving_interior_matches_autodiff(name):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from sweep.propagator.jax import PropJax

    cfg = CASES[name]
    true_m, init_m = _models(cfg["kind"])
    # a unit stress source's velocities sit near the fp32 floor (see
    # test_jax_boundary_saving)
    w = ricker(NT, DT, scale=1e6 if cfg["kind"] == "elastic" else 1.0)[None, :]
    src, rec = _geometry()

    def build(memory=None):
        eq = cfg["cls"](spatial_order=SO, device="cpu", backend="jax")
        return PropJax(eq, SHAPE, memory=memory, dh=DH, dt=DT, source_type=cfg["st"],
                       receiver_type=cfg["rt"], abcn=ABCN, pml_type=eq.default_pml_type,
                       nt=NT, B=1)

    obs = build()(w, src[None], rec, models=[jnp.asarray(a) for a in true_m])

    def grad(prop):
        rest = [jnp.asarray(a) for a in init_m[1:]]

        def loss(m0):
            return jnp.sum((prop(w, src[None], rec, models=[m0] + rest) - obs) ** 2)

        return jax.grad(loss)(jnp.asarray(init_m[0]))

    err = _interior_error(grad(build()), grad(build(BOUNDARY)))
    assert err < cfg["jax_tol"], f"{name}: interior error {err:.2e}"
