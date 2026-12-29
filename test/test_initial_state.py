"""A forward started from a given wavefield state (``initial_state=``,
``return_final_state=``, ``sweep.initial_state.at_rest``) on impl='eager'.

The finite-difference eager backend runs in float32 (no float64 option yet).
The element-wise gradient check maps it to float64 for the test, as
test_eager_dd.py does (``eager_fp64``): the state -> record map is linear, so
the gradient at a cell is <J e_i, r>, a forward from a unit state, with no
truncation error.  The other gradient checks run in float32 as the backend
does: dot-product tests <J v, r> = <v, J^T r> accumulated in float64, and the
memory strategies against each other.
"""
import numpy as np
import pytest
import torch

from sweep.equations import Acoustic, Acoustic1st, Acoustic3D, AcousticCurvilinear, Elastic
from sweep.initial_state import WavefieldState, at_rest
from sweep.propagator import BoundarySaving, Ckpt, EagerOptions, Full, PropTorch

from conftest import ricker

# canonical gradient-test model (2-D 48 x 56, 3-D 24 x 20 x 24)
DT, DH, SO = 0.0015, 10.0, 4
SHAPE2, NT2, ABCN2 = (48, 56), 120, 30
SHAPE3, NT3, ABCN3 = (24, 20, 24), 60, 10
SRC2 = np.array([[SHAPE2[1] // 2, SHAPE2[0] // 4]])
_RX = np.arange(0, SHAPE2[1], 6)
REC2 = np.stack([_RX, np.full(_RX.size, 2)], -1)[None]
_r3x = np.arange(2, SHAPE3[2] - 2, 6)
_gy, _gx = np.meshgrid(np.arange(2, SHAPE3[1] - 2, 6), _r3x, indexing="ij")
SRC3 = np.array([[SHAPE3[2] // 2, SHAPE3[1] // 2, SHAPE3[0] // 4]])
REC3 = np.stack([_gx.ravel(), _gy.ravel(), np.full(_gx.size, 2)], -1)[None]

MEMORIES = {"full": Full, "ckpt": lambda: Ckpt(chunks=7), "boundary": BoundarySaving}
# Comparing strategies: eager boundary saving leaves a float32-level error on
# the outermost M..M+1 model cells next to an absorbing face (with or without
# a state; docs/user-guide/memory.md), which a buffer of M + 1 cells moves
# onto cropped cells -- on every strategy, so all of them solve one grid.
RIM = SO // 2 + 1


def _wavelet(nt):
    return torch.as_tensor(ricker(nt, DT, 10.0, 0.06), dtype=torch.float32)


def _vp(shape=SHAPE2):
    ramp = torch.linspace(1800.0, 2400.0, shape[0]).reshape((-1,) + (1,) * (len(shape) - 1))
    vp = ramp.expand(shape).clone()
    box = tuple(slice(s // 3, 2 * s // 3) for s in shape)
    vp[box] += 180.0
    return vp


def _prop(memory="full", eq=None, shape=SHAPE2, abcn=ABCN2, **kw):
    eq = eq if eq is not None else Acoustic(spatial_order=SO)
    mem = MEMORIES[memory]() if isinstance(memory, str) else memory
    kw.setdefault("eager_options", EagerOptions(use_compile=False))
    return PropTorch(eq, impl="eager", shape=shape, dev="cpu", dh=DH, dt=DT, abcn=abcn, memory=mem, **kw)


def _bump(shape=SHAPE2, seed=0):
    """A smooth random field, zero on the model's outer cells."""
    g = torch.Generator().manual_seed(seed)
    f = torch.randn((1, 1) + shape, generator=g)
    f = torch.nn.functional.avg_pool2d(f, 5, 1, 2) if len(shape) == 2 else f
    f = f[0, 0]
    edge = tuple(slice(3, s - 3) for s in shape)
    out = torch.zeros(shape)
    out[edge] = f[edge]
    return out


def _dot(a, b):
    return float((a.double() * b.double()).sum())


def _rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm())


# ---------------------------------------------------------------------------
# 1. a zero state is no state
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("memory", list(MEMORIES))
def test_zero_state_is_bit_identical_to_no_state(memory):
    prop = _prop(memory)
    out = []
    for state in (None, {"p": torch.zeros(SHAPE2), "pressure_prev": torch.zeros(SHAPE2)}):
        vp = _vp().requires_grad_()
        kw = {} if state is None else {"initial_state": state}
        rec = prop(_wavelet(NT2), SRC2, REC2, models=[vp], **kw)
        rec.square().sum().backward()
        out.append((rec.detach(), vp.grad))
    assert torch.equal(out[0][0], out[1][0])
    assert torch.equal(out[0][1], out[1][1])


# ---------------------------------------------------------------------------
# 2. one rollout = two rollouts, the second from the first's final state
# ---------------------------------------------------------------------------

def _resume(prop, wavelet, src, rec, vp, k):
    full, final = prop(wavelet, src, rec, models=[vp], return_final_state=True)
    r1, f1 = prop(wavelet[:k], src, rec, models=[vp], return_final_state=True)
    r2, f2 = prop(wavelet[k:], src, rec, models=[vp], initial_state=f1, return_final_state=True)
    return full, final, torch.cat([r1, r2], dim=1), f2


def test_resume_is_bit_exact_2d():
    prop = _prop("full")
    full, final, joined, f2 = _resume(prop, _wavelet(NT2), SRC2, REC2, _vp(), 47)
    assert set(final) == set(prop.wavefield_names)
    assert all(tuple(t.shape) == (1,) + tuple(prop._runtime_shape()) for t in final.values())
    assert torch.equal(joined, full)
    assert all(torch.equal(f2[n], final[n]) for n in final)


def test_resume_is_bit_exact_3d_on_cpml_strips():
    prop = _prop("full", eq=Acoustic3D(spatial_order=SO), shape=SHAPE3, abcn=ABCN3)
    full, final, joined, f2 = _resume(prop, _wavelet(NT3), SRC3, REC3, _vp(SHAPE3), 23)
    assert prop._backend_impl._strips is not None       # the 3-D default
    assert torch.equal(joined, full)
    assert all(torch.equal(f2[n], final[n]) for n in final)


def test_final_state_with_snapshots_and_snapshot_grid():
    """``(record, snapshots, final_state)``; the last snapshot is the final
    state with its halo cropped, and a snapshot-grid state is accepted."""
    prop = _prop("full")
    vp = _vp()
    rec, snaps, final = prop(_wavelet(40), SRC2, REC2, models=[vp], return_wavefield=True,
                             return_final_state=True)
    last = snaps[-1, 0, :, 0]
    assert torch.equal(last, prop._crop_runtime_halo(final["h1"]).detach())
    # snapshot 19 is the state after step 19: steps 20.. continue from it, bit
    # for bit, as the halo it has cropped is held at zero
    r2 = prop(_wavelet(40)[20:], SRC2, REC2, models=[vp],
              initial_state={n: snaps[19, i, :, 0] for i, n in enumerate(prop.wavefield_names)})
    assert torch.equal(r2, rec[:, 20:])


# ---------------------------------------------------------------------------
# 3. against the analytic solution: a Gaussian at rest in a homogeneous medium
# ---------------------------------------------------------------------------

C, SIGMA, T_END, HALF, RADIUS = 2000.0, 40.0, 0.04, 280.0, 200.0


def _hankel_solution(r, t):
    """p(r, t) = int_0^inf k A(k) cos(c k t) J0(k r) dk, A(k) = sigma^2
    exp(-sigma^2 k^2 / 2) the Hankel transform of exp(-r^2 / 2 sigma^2)."""
    from scipy.special import j0
    k = np.linspace(0.0, 12.0 / SIGMA, 6001)
    f = k * SIGMA**2 * np.exp(-0.5 * (SIGMA * k) ** 2) * np.cos(C * k * t)
    vals = f[None] * j0(k[None] * r[:, None])
    return ((vals[:, 1:] + vals[:, :-1]) * 0.5 * np.diff(k)[None]).sum(1)


def _gaussian_error(h, start, eq=None):
    n = int(round(2 * HALF / h)) + 1
    nt = int(round(T_END / (0.25 * h / C)))
    x = (np.arange(n) - (n - 1) / 2) * h
    r = np.hypot(*np.meshgrid(x, x))
    p0 = torch.tensor(np.exp(-0.5 * (r / SIGMA) ** 2), dtype=torch.float32)
    eq = Acoustic(spatial_order=8) if eq is None else eq
    prop = PropTorch(eq, impl="eager", shape=(n, n), dev="cpu", dh=h,
                     dt=T_END / nt, abcn=20, memory=Full(), eager_options=EagerOptions(use_compile=False))
    models = [torch.full((n, n), v) for v in (C, 1000.0)[:len(eq.models)]]
    state = at_rest(prop, p0, models, start=start)
    _, final = prop(None, None, np.array([[[0, 0]]]), models=models, nt=nt,
                    initial_state=state, return_final_state=True)
    p = prop._wavefield_spec_index["pressure"].name
    u = prop.crop(prop._crop_runtime_halo(final[p][0])).numpy()
    inside = r < RADIUS
    ref = _hankel_solution(r[inside], T_END)
    return np.abs(u[inside] - ref).max() / np.abs(ref).max()


def test_at_rest_against_hankel_solution():
    """Grid and time step halved together at a fixed CFL number (so = 8, so
    the time step dominates): the Taylor start converges at second order,
    repeating u^0 as u^-1 at first order (its p_t(0) is O(dt))."""
    pytest.importorskip("scipy")
    taylor = [_gaussian_error(h, "taylor") for h in (8.0, 4.0)]
    repeat = [_gaussian_error(h, "repeat") for h in (8.0, 4.0)]
    order_taylor = np.log2(taylor[0] / taylor[1])
    order_repeat = np.log2(repeat[0] / repeat[1])
    assert 1.8 < order_taylor < 2.3, (taylor, order_taylor)
    assert 0.8 < order_repeat < 1.2, (repeat, order_repeat)
    assert taylor[1] < 0.05 * repeat[1]
    assert taylor[1] < 5e-4


def test_first_order_at_rest_against_hankel_solution():
    """Acoustic1st from its pressure with the velocities at zero: they live
    half a step before t = 0, so it converges at first order in dt."""
    pytest.importorskip("scipy")
    err = [_gaussian_error(h, None, Acoustic1st(spatial_order=8)) for h in (8.0, 4.0)]
    assert 0.8 < np.log2(err[0] / err[1]) < 1.2, err
    assert err[1] < 0.02, err


# ---------------------------------------------------------------------------
# 3b. calls without a source, zeros by number, what a state remembers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("memory", list(MEMORIES))
def test_no_source_is_a_zero_wavelet(memory):
    """wavelet=None, sources=None, nt=: record and state gradient of a zero
    wavelet, bit for bit; the shots are the receivers' leading axis."""
    prop = _prop(memory)
    rec2 = np.repeat(REC2, 2, axis=0)
    out = []
    for w, src, kw in ((torch.zeros(NT2), np.repeat(SRC2, 2, axis=0), {}), (None, None, {"nt": NT2})):
        p0 = torch.stack([_bump(seed=1), _bump(seed=2)]).requires_grad_()
        rec = prop(w, src, rec2, models=[_vp()], initial_state={"p": p0, "pressure_prev": 0}, **kw)
        rec.square().sum().backward()
        out.append((rec.detach(), p0.grad))
    assert out[0][0].shape == (2, NT2, REC2.shape[1], 1) and out[0][0].abs().max() > 0
    assert torch.equal(out[0][0], out[1][0]) and torch.equal(out[0][1], out[1][1])


def test_no_source_with_off_grid_receivers():
    prop = _prop(location_interp="linear")
    rec = REC2[:, 1:3] + np.array([0.5, 0.0])
    state = {"p": _bump(seed=1), "h2": 0}
    a = prop(None, None, rec, models=[_vp()], initial_state=state, nt=40)
    b = prop(torch.zeros(40), SRC2, rec, models=[_vp()], initial_state=state)
    assert torch.equal(a, b) and a.abs().max() > 0


@pytest.mark.parametrize("wavelet, sources, kw, match", [
    (None, None, {}, "needs nt="),
    (None, None, {"nt": 0}, "needs nt="),
    (None, None, {"nt": 20.0}, "needs nt="),
    (None, None, {"nt": 20, "initial_state": None}, "nothing to propagate"),
    (None, SRC2, {"nt": 20}, "sources without wavelet"),
    ("w", None, {}, "a wavelet without sources"),
    ("w", SRC2, {"nt": 20}, "Leave nt out"),
])
def test_half_given_sources_are_refused(wavelet, sources, kw, match):
    kw = {"initial_state": {"p": _bump(), "h2": 0}, **kw}
    with pytest.raises(ValueError, match=match):
        _prop()(_wavelet(20) if wavelet else None, sources, REC2, models=[_vp()], **kw)


def test_the_number_zero_is_a_zero_field():
    prop = _prop()
    p0 = _bump(seed=1)
    a = _call(prop, initial_state={"p": p0, "h2": 0})
    b = _call(prop, initial_state={"p": p0, "h2": torch.zeros(SHAPE2), "psix": 0.0})
    assert torch.equal(a, b)
    assert torch.equal(_call(prop, initial_state={"p": 0, "h2": 0}), _call(prop))


def test_a_final_state_knows_its_time_step_and_spacing(tmp_path):
    prop = _prop()
    vp = _vp().requires_grad_()
    _, final = prop(_wavelet(20), SRC2, REC2, models=[vp], return_final_state=True)
    off = final.detach()
    assert final["h1"].requires_grad and not any(t.requires_grad for t in off.values())
    torch.save(off, tmp_path / "state.pt")
    loaded, unpickled = (torch.load(tmp_path / "state.pt", weights_only=w) for w in (True, False))
    rest = at_rest(prop, _bump(), [_vp()])
    for state in (off, loaded, unpickled, rest):
        assert isinstance(state, WavefieldState) and state.dt == DT and state.spacing == (DH, DH)
    # a saved state resumes as the one kept in memory
    resumed = _call(prop, initial_state=off)
    for state in (loaded, unpickled):
        assert list(state) == list(off) and all(torch.equal(state[k], off[k]) for k in off)
        assert torch.equal(_call(prop, initial_state=state), resumed)
    for kw, match in (({"dt": DT / 2}, "computed with dt"), ({"dh": 2 * DH}, "computed with dh")):
        other = PropTorch(Acoustic(spatial_order=SO), impl="eager", shape=SHAPE2, dev="cpu", abcn=ABCN2,
                          memory=Full(), eager_options=EagerOptions(use_compile=False),
                          **{"dh": DH, "dt": DT, **kw})
        for state in (loaded, rest):
            with pytest.raises(ValueError, match=match):
                _call(other, initial_state=state)
        _call(other, initial_state=dict(off))        # a plain dict is not checked


def test_a_state_cut_at_the_model_edge_warns():
    """Only a field on the model grid, on an absorbing face, above 5 % of its
    peak there."""
    import warnings
    ramp = torch.zeros(SHAPE2)
    ramp[:25, 20:30] = 1.0                            # up to the top edge
    small = ramp.clone()
    small[:3] *= 0.04
    prop, free = _prop(), _prop(free_surface=True)
    with pytest.warns(UserWarning, match="'p' above 5% of its peak on the edge of the model grid"):
        _call(prop, initial_state={"p": ramp, "h2": 0})
    with pytest.warns(UserWarning, match="'p0'"):
        at_rest(prop, ramp, [_vp()])
    pml = torch.zeros(prop.shape)
    pml[:ABCN2 + 25, ABCN2 + 20:ABCN2 + 30] = 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _call(prop, initial_state={"p": small, "h2": 0})
        _call(prop, initial_state={"p": pml, "h2": 0})
        _call(free, initial_state={"p": ramp, "h2": 0})


# ---------------------------------------------------------------------------
# 4. gradients
# ---------------------------------------------------------------------------

def _to64(obj, seen):
    """Every float32 tensor an equation holds, as float64 (test_eager_dd.py)."""
    if torch.is_tensor(obj):
        return obj.double() if obj.dtype == torch.float32 else obj
    if isinstance(obj, (list, tuple)) and not hasattr(obj, "_fields"):
        return type(obj)(_to64(o, seen) for o in obj)
    if isinstance(obj, dict):
        return {k: _to64(v, seen) for k, v in obj.items()}
    if hasattr(obj, "__dict__") and type(obj).__module__.startswith("sweep.") and id(obj) not in seen:
        seen.add(id(obj))
        for k, v in list(vars(obj).items()):
            nv = _to64(v, seen)
            if nv is not v:
                setattr(obj, k, nv)
    return obj


@pytest.fixture
def eager_fp64(monkeypatch):
    """The FD eager path hard-codes float32; map it to float64 for this test
    (same discrete operator, double arithmetic), as test_eager_dd.py does."""
    import sweep.propagator._torch_eager as te

    class _Torch64:
        float32 = torch.float64

        def __getattr__(self, n):
            return getattr(torch, n)
    monkeypatch.setattr(te, "torch", _Torch64())


def test_state_gradient_element_wise_in_float64(eager_fp64):
    """d<record, r>/d state at single cells -- in the model, next to its edge,
    in the PML -- of h1 and h2, against <J e_i, r>."""
    prop = _prop("full")
    _to64(prop._backend_impl.equation, set())
    vp = _vp().double()
    rt = tuple(prop._runtime_shape())
    zero = torch.zeros(NT2, dtype=torch.float64)
    r = torch.randn((1, NT2, REC2.shape[1], 1), generator=torch.Generator().manual_seed(8), dtype=torch.float64)
    u = {n: torch.zeros(rt, dtype=torch.float64, requires_grad=True) for n in ("h1", "h2")}
    rec = prop(zero, SRC2, REC2, models=[vp], initial_state=u)
    assert rec.dtype == torch.float64
    (rec * r).sum().backward()
    halo, pad = prop._runtime_fd_halo(), ABCN2
    cells = [(halo + pad + 20, halo + pad + 30), (halo + pad, halo + pad + 5),
             (halo + 10, halo + pad + 28)]
    for name in u:
        for cell in cells:
            e = torch.zeros(rt, dtype=torch.float64)
            e[cell] = 1.0
            ref = float((prop(zero, SRC2, REC2, models=[vp], initial_state={"h1": 0, "h2": 0, name: e}) * r).sum())
            got = float(u[name].grad[cell])
            assert ref != 0.0 and abs(got - ref) <= 1e-12 * abs(ref), (name, cell, got, ref)


@pytest.mark.parametrize("memory", list(MEMORIES))
def test_state_gradient_is_the_adjoint(memory):
    """<J v, r> = <v, J^T r> for J: (h1, h2) -> record, the source off."""
    prop = _prop(memory)
    vp = _vp()
    v = {"h1": _bump(seed=1), "h2": _bump(seed=2)}
    jv = prop(torch.zeros(NT2), SRC2, REC2, models=[vp], initial_state=v)
    r = torch.randn(jv.shape, generator=torch.Generator().manual_seed(3))
    u = {n: torch.zeros(SHAPE2, requires_grad=True) for n in v}
    (prop(torch.zeros(NT2), SRC2, REC2, models=[vp], initial_state=u) * r).sum().backward()
    lhs = _dot(jv, r)
    rhs = sum(_dot(v[n], u[n].grad) for n in v)
    assert abs(lhs - rhs) / abs(lhs) < 1e-5, (lhs, rhs)


def test_at_rest_gradient_is_the_adjoint():
    """The Taylor state is linear in p0 as well: the same check through it."""
    prop = _prop("full")
    vp = _vp()
    v = _bump(seed=4)
    jv = prop(torch.zeros(NT2), SRC2, REC2, models=[vp], initial_state=at_rest(prop, v, [vp]))
    r = torch.randn(jv.shape, generator=torch.Generator().manual_seed(5))
    p0 = torch.zeros(SHAPE2, requires_grad=True)
    (prop(torch.zeros(NT2), SRC2, REC2, models=[vp], initial_state=at_rest(prop, p0, [vp])) * r).sum().backward()
    lhs, rhs = _dot(jv, r), _dot(v, p0.grad)
    assert abs(lhs - rhs) / abs(lhs) < 1e-5, (lhs, rhs)


def test_wavelet_gradient_from_a_given_state():
    """The record is the state's plus the wavelet's: started from a state, the
    wavelet's gradient is the adjoint of the run without one, and the state's
    that of the run without a source."""
    prop, vp = _prop("full"), [_vp()]
    w, dw = _wavelet(NT2).requires_grad_(), _wavelet(NT2).roll(9)
    p0, dp = (5.0 * _bump(seed=6)).requires_grad_(), _bump(seed=7)
    rec = prop(w, SRC2, REC2, models=vp, initial_state={"p": p0, "h2": 0})
    r = torch.randn(rec.shape, generator=torch.Generator().manual_seed(9))
    (rec * r).sum().backward()
    with torch.no_grad():
        from_w = _dot(prop(dw, SRC2, REC2, models=vp), r)
        from_p = _dot(prop(None, None, REC2, models=vp, nt=NT2, initial_state={"p": dp, "h2": 0}), r)
    assert abs(_dot(dw, w.grad) - from_w) < 1e-5 * abs(from_w)
    assert abs(_dot(dp, p0.grad) - from_p) < 1e-5 * abs(from_p)


def test_a_compiled_rollout_takes_and_returns_a_state():
    """The calls of the compiled path, several steps each, traced without
    generating code (aot_eager), against the uncompiled ones."""
    k, w, out = 10, _wavelet(22), []
    for eager in (EagerOptions(use_compile=False),
                  EagerOptions(use_compile=True, compile_backend="aot_eager", steps_per_call=4)):
        prop, vp = _prop("full", eager_options=eager), [_vp()]
        p0 = _bump(seed=6).requires_grad_()
        first, state = prop(w[:k], SRC2, REC2, models=vp, initial_state={"p": p0, "h2": 0},
                            return_final_state=True)
        second = prop(w[k:], SRC2, REC2, models=vp, initial_state=state.detach())
        first.square().sum().backward()
        out.append((first.detach(), second, p0.grad))
    for a, b in zip(*out):
        assert _rel(b, a) < 1e-6


def _joint_gradient(memory):
    prop = _prop(memory, boundary_buffer=RIM)
    vp = _vp().requires_grad_()
    p0 = (5.0 * _bump(seed=6)).requires_grad_()
    rec = prop(_wavelet(NT2), SRC2, REC2, models=[vp], initial_state=at_rest(prop, p0, [vp]))
    rec.square().sum().backward()
    return rec.detach(), vp.grad, p0.grad


def test_memory_strategies_agree_on_state_and_model_gradients():
    ref = _joint_gradient("full")
    for memory in ("ckpt", "boundary"):
        rec, g_vp, g_p0 = _joint_gradient(memory)
        assert torch.equal(rec, ref[0]), memory
        assert _rel(g_p0, ref[2]) < 1e-5, (memory, _rel(g_p0, ref[2]))
        assert _rel(g_vp, ref[1]) < 1e-5, (memory, _rel(g_vp, ref[1]))


@pytest.mark.parametrize("free_surface", [False, True], ids=["pml", "free_surface"])
def test_state_reaching_the_model_edge_under_boundary_saving(free_surface):
    """A state that is non-zero up to the model edge, its two levels
    different there (the boundary-saving ring takes in model cells next to the
    PML, and lies inside the model below a free surface).  The state's
    gradient is the full tape's; the model's too, away from the rim of M + 1
    cells that boundary saving leaves at float32 level next to an absorbing
    face (docs/user-guide/memory.md), as without a state."""
    g = torch.Generator().manual_seed(11)
    f = 5.0 * torch.nn.functional.avg_pool2d(torch.randn((1, 1) + SHAPE2, generator=g), 7, 1, 3)[0, 0]
    grads = {}
    for memory in ("full", "boundary"):
        prop = _prop(memory, free_surface=free_surface)
        vp = _vp().requires_grad_()
        h1, h2 = f.clone().requires_grad_(), (0.9 * f).requires_grad_()
        with pytest.warns(UserWarning, match="edge of the model grid"):
            rec = prop(_wavelet(NT2), SRC2, REC2, models=[vp], initial_state={"h1": h1, "h2": h2})
        rec.square().sum().backward()
        grads[memory] = (vp.grad, h1.grad, h2.grad)
    (vp_bs, *state_bs), (vp_full, *state_full) = grads["boundary"], grads["full"]
    for a, b in zip(state_bs, state_full):
        assert _rel(a, b) < 1e-6, _rel(a, b)
    inner = (slice(RIM, -RIM),) * 2
    assert _rel(vp_bs[inner], vp_full[inner]) < 1e-5, _rel(vp_bs[inner], vp_full[inner])


def _elastic_case():
    vp = _vp()
    return dict(eq=Elastic(spatial_order=SO), pml_type=Elastic(spatial_order=SO).default_pml_type,
                source_type=["sxx", "szz"], receiver_type=["vx", "vz"]), [vp, vp / 1.73, torch.full(SHAPE2, 1000.0)]


@pytest.mark.parametrize("case", ["acoustic", "elastic"])
def test_boundary_saving_takes_a_state_in_the_pml(case):
    """The state of a wave that is in the PML, its CPML memory included: the
    gradients of every field of it, and of the models up to the model's edge
    (behind the buffer cells), are the full tape's."""
    kw, models = _elastic_case() if case == "elastic" else ({}, [_vp()])
    grads, state = {}, None
    for memory in ("full", "boundary"):
        prop = _prop(memory, boundary_buffer=RIM, **kw)
        if state is None:
            state = prop(_wavelet(NT2), SRC2, REC2, models=models, return_final_state=True)[1]
            inside = _state_in_the_pml(prop, state)
            assert inside == [k for k, v in state.items() if v.any()]
            assert any(prop._wavefield_spec_index[k].boundary_related for k in inside)
        ms = [m.clone().requires_grad_() for m in models]
        s = {k: v.clone().requires_grad_(k in inside) for k, v in state.items()}
        rec = prop(_wavelet(60), SRC2, REC2, models=ms, initial_state=s)
        rec.square().sum().backward()
        grads[memory] = rec.detach(), [s[k].grad for k in inside], [m.grad for m in ms]
    (rec_bs, s_bs, m_bs), (rec, s_full, m_full) = grads["boundary"], grads["full"]
    assert torch.equal(rec_bs, rec)
    for name, a, b in zip(inside, s_bs, s_full):
        assert _rel(a, b) < 1e-6, (name, _rel(a, b))
    for a, b in zip(m_bs, m_full):
        assert _rel(a, b) < 1e-5, _rel(a, b)


def _state_in_the_pml(prop, state):
    """The names of the fields that are non-zero outside the model grid."""
    pad = (state[next(iter(state))].shape[-1] - SHAPE2[-1]) // 2
    inner = (Ellipsis, slice(pad, -pad), slice(pad, -pad))
    out = []
    for name, f in state.items():
        f = f.detach().clone()
        f[inner] = 0
        if bool(f.ne(0).any()):
            out.append(name)
    return out


@pytest.mark.parametrize("memory", ["ckpt", "boundary"])
def test_gradient_through_two_segments(memory):
    """One shot in two calls, cut after the wave has reached the PML, the
    second from the first's final state: the gradient of the joint record is
    that of the single call on the full tape."""
    def grad(prop, k):
        vp, w = _vp().requires_grad_(), _wavelet(160).requires_grad_()
        if k is None:
            rec = prop(w, SRC2, REC2, models=[vp])
        else:
            a, state = prop(w[:k], SRC2, REC2, models=[vp], return_final_state=True)
            assert _state_in_the_pml(prop, state)
            rec = torch.cat([a, prop(w[k:], SRC2, REC2, models=[vp], initial_state=state)], dim=1)
        rec.square().sum().backward()
        return rec.detach(), vp.grad, w.grad
    rec, *ref = grad(_prop("full", boundary_buffer=RIM), None)
    rec2, *got = grad(_prop(memory, boundary_buffer=RIM), 110)
    assert torch.equal(rec2, rec)
    for a, b in zip(got, ref):
        assert _rel(a, b) < 1e-5, _rel(a, b)


@pytest.mark.parametrize("memory", list(MEMORIES))
def test_editing_the_final_state_leaves_the_backward_alone(memory):
    """Boundary saving's backward starts from the last fields; the state handed
    back is a copy of them."""
    prop, grads = _prop(memory), []
    for edit in (False, True):
        vp = _vp().requires_grad_()
        rec, state = prop(_wavelet(NT2), SRC2, REC2, models=[vp], return_final_state=True)
        if edit:
            for f in state.detach().values():
                f.zero_()
        rec.square().sum().backward()
        grads.append(vp.grad)
    assert torch.equal(*grads)


def test_state_alone_records_the_rollout():
    """Neither model nor wavelet requires grad: the state alone makes the
    rollout one autograd records, under every strategy."""
    for memory in MEMORIES:
        prop = _prop(memory)
        p0 = _bump(seed=7).requires_grad_()
        rec = prop(_wavelet(NT2), SRC2, REC2, models=[_vp()], initial_state={"p": p0, "h2": 0})
        assert rec.requires_grad, memory
        rec.square().sum().backward()
        assert p0.grad is not None and p0.grad.abs().max() > 0, memory


# ---------------------------------------------------------------------------
# 5. refusals
# ---------------------------------------------------------------------------

def _call(prop, **kw):
    return prop(_wavelet(20), SRC2, REC2, models=[_vp()], **kw)


@pytest.mark.parametrize("state, match", [
    ({"nope": torch.zeros(SHAPE2)}, "not a wavefield"),
    ({"p": torch.zeros(SHAPE2), "h1": torch.zeros(SHAPE2)}, "twice"),
    ({"p": torch.zeros((10, 10))}, "has shape"),
    ({"p": torch.zeros((3,) + SHAPE2)}, "3 shots"),
    ({"p": torch.zeros(SHAPE2, dtype=torch.int32)}, "floating-point"),
    ({"p": None}, "give 0"),
    ({"p": 1.0, "h2": 0}, "only number it takes is 0"),
    ({"p": torch.full(SHAPE2, float("nan")), "h2": 0}, "NaN or Inf"),
    ({"p": torch.zeros(SHAPE2)}, r"leaves out h2 \(pressure_prev\)"),
    ({"psix": 0}, "leaves out h1"),
    ({}, "leaves out h1"),
    ([torch.zeros(SHAPE2)], "must be a dict"),
])
def test_bad_state_is_refused(state, match):
    with pytest.raises((ValueError, TypeError), match=match):
        _call(_prop(), initial_state=state)


def test_return_final_state_must_be_a_bool():
    with pytest.raises(TypeError, match="True or False"):
        _call(_prop(), return_final_state=1)


def test_state_between_the_cpml_strips_is_refused():
    prop = _prop("full", eq=Acoustic3D(spatial_order=SO), shape=SHAPE3, abcn=ABCN3)
    psi = torch.zeros(prop.shape)
    psi[tuple(s // 2 for s in prop.shape)] = 1.0
    name = next(n for n, ax in zip(prop.wavefield_names, prop._backend_impl._strips.axes) if ax is not None)
    with pytest.raises(ValueError, match="between the CPML strips"):
        prop(_wavelet(10), SRC3, REC3, models=[_vp(SHAPE3)], initial_state={"h1": 0, "h2": 0, name: psi})


@pytest.mark.parametrize("free_surface", [False, True], ids=["pml", "free_surface"])
@pytest.mark.parametrize("cell", [(0, 20), (-1, 20), (20, 0)], ids=["top", "bottom", "left"])
def test_a_state_in_the_halo_is_refused(free_surface, cell):
    """Every step zeroes h1 on the grid-edge halo, next to a free surface or
    a PML; the previous level there is overwritten unread."""
    prop = _prop(free_surface=free_surface)
    grid = torch.zeros(prop._runtime_shape())
    grid[cell] = 1.0
    with pytest.raises(ValueError, match="1 cell.* holds at zero"):
        _call(prop, initial_state={"p": grid, "h2": 0})
    p = _bump()
    if not free_surface:
        assert torch.equal(_call(prop, initial_state={"p": p, "h2": grid}),
                           _call(prop, initial_state={"p": p, "h2": 0}))
    _call(prop, initial_state={"p": p, "h2": 0})        # the model grid has no halo


# A velocity-stress free surface (image method): each step zeroes the normal
# stress on the surface row (szz on the top face, sxx on a left face), and the
# halo on every face.
def _elastic(memory="full", faces=True):
    eq = Elastic(spatial_order=SO)
    return _prop(memory, eq=eq, free_surface=faces, pml_type=eq.default_pml_type,
                 source_type=["sxx", "szz"], receiver_type=["vx", "vz"])


def _elastic_models():
    return [_vp(), _vp() / 1.73, torch.full(SHAPE2, 1000.0)]


def _elastic_state(seed):
    """A smooth state on every non-CPML field, zero on the outer model cells
    (so on the surface row, and inside the boundary-saving box)."""
    return {n: 1e-3 * _bump(seed=seed + i) for i, n in enumerate(("vx", "vz", "sxx", "szz", "sxz"))}


@pytest.mark.parametrize("faces", [True, ("top", "left")], ids=["top", "top_left"])
def test_velocity_stress_free_surface(faces):
    prop = _elastic(faces=faces)
    w, k = _wavelet(NT2), NT2 // 2
    with torch.no_grad():
        straight = prop(w, SRC2, REC2, models=_elastic_models())
        first, final = prop(w[:k], SRC2, REC2, models=_elastic_models(), return_final_state=True)
        second = prop(w[k:], SRC2, REC2, models=_elastic_models(), initial_state=final)
    assert torch.equal(torch.cat([first, second], 1), straight)
    pad = prop._backend_impl._runtime_padding()      # (x low, x high, z low, z high)
    top, left = int(pad[2]), int(pad[0])               # model row 0 / column 0 on the runtime grid
    # the normal stress on the surface row and every field on the halo are held
    # at zero: a state there is refused
    assert not any(bool(final[n][:, :top].any()) for n in ("vx", "vz", "sxx", "szz", "sxz"))
    held = [("szz", (top, 20)), ("sxx", (top - 1, 20)), ("vx", (20, -1))]
    if isinstance(faces, tuple):
        held.append(("sxx", (20, left)))
    for name, cell in held:
        bad = {n: t.clone() for n, t in final.items()}
        bad[name][(slice(None),) + cell] = 1.0
        with pytest.raises(ValueError, match="holds at zero"):
            prop(w[k:], SRC2, REC2, models=_elastic_models(), initial_state=bad)


def test_velocity_stress_free_surface_state_gradient():
    """The state gradient under a velocity-stress free surface: a dot-product
    test on Full, and Ckpt and boundary saving against Full."""
    zw = torch.zeros(60)
    r = torch.randn(_elastic()(zw, SRC2, REC2, models=_elastic_models()).shape,
                    generator=torch.Generator().manual_seed(5))
    grads = {}
    for memory in MEMORIES:
        state = {n: t.requires_grad_() for n, t in _elastic_state(0).items()}
        (_elastic(memory)(zw, SRC2, REC2, models=_elastic_models(), initial_state=state) * r).sum().backward()
        grads[memory] = {n: t.grad for n, t in state.items()}
    v = _elastic_state(10)
    with torch.no_grad():
        jv = _elastic()(zw, SRC2, REC2, models=_elastic_models(), initial_state=v)
    lhs, rhs = _dot(jv, r), sum(_dot(v[n], grads["full"][n]) for n in v)
    assert abs(lhs - rhs) <= 1e-5 * abs(lhs)
    for memory in ("ckpt", "boundary"):
        for n in v:
            assert _rel(grads[memory][n], grads["full"][n]) < 1e-5, (memory, n)


@pytest.mark.parametrize("name", ["AcousticVTI", "AcousticTTI"])
@pytest.mark.parametrize("mode", ["adjoint", "frozen"])
def test_qp_state_gradient_needs_the_exact_mode(name, mode):
    """The qP step is nonlinear in the field, and the 'adjoint' / 'frozen'
    backwards are not its derivative in the field (83% / 69% off a central
    difference on AcousticVTI / AcousticTTI 'adjoint'): a state that requires
    grad is refused; detached, or under no_grad, it runs."""
    from sweep.equations import _registry
    eq = _registry.get_equation(name)(spatial_order=SO, s_gradient=mode)
    prop = _prop(eq=eq)
    models = [_vp()] + [torch.full(SHAPE2, v) for v in (0.1, 0.05, 0.3)][:len(eq.models) - 1]
    state = {"h1": _bump().requires_grad_(), "h2": 0}
    with pytest.raises(NotImplementedError, match="s_gradient='exact'"):
        prop(_wavelet(10), SRC2, REC2, models=models, initial_state=state)
    prop(_wavelet(10), SRC2, REC2, models=models, initial_state={"h1": state["h1"].detach(), "h2": 0})
    with torch.no_grad():
        prop(_wavelet(10), SRC2, REC2, models=models, initial_state=state)


def test_qp_exact_state_gradient_against_central_difference(eager_fp64):
    """AcousticVTI(s_gradient='exact'): <d record / d state, v> against a
    central difference of the record along v, in float64."""
    from sweep.equations import AcousticVTI
    prop = _prop(eq=AcousticVTI(spatial_order=SO, s_gradient="exact"))
    _to64(prop._backend_impl.equation, set())
    models = [_vp().double(), torch.full(SHAPE2, 0.1, dtype=torch.float64),
              torch.full(SHAPE2, 0.05, dtype=torch.float64)]
    g = torch.Generator().manual_seed(4)
    u = {n: _bump(seed=s).double() for n, s in (("h1", 1), ("h2", 2))}
    v = {n: _bump(seed=s).double() for n, s in (("h1", 3), ("h2", 4))}
    zero = torch.zeros(60, dtype=torch.float64)
    r = torch.randn((1, 60, REC2.shape[1], 1), generator=g, dtype=torch.float64)
    x = {n: t.clone().requires_grad_() for n, t in u.items()}
    (prop(zero, SRC2, REC2, models=models, initial_state=x) * r).sum().backward()
    got = sum(float((x[n].grad * v[n]).sum()) for n in u)
    eps = 1e-5
    with torch.no_grad():
        fp = prop(zero, SRC2, REC2, models=models, initial_state={n: u[n] + eps * v[n] for n in u})
        fm = prop(zero, SRC2, REC2, models=models, initial_state={n: u[n] - eps * v[n] for n in u})
    ref = float(((fp - fm) * r).sum()) / (2 * eps)
    assert abs(got - ref) <= 1e-5 * abs(ref), (got, ref)   # measured 2e-7; adjoint mode 0.36


def test_custom_gradient_is_refused():
    prop = _prop()
    prop.register_gradient("vp", lambda fwd, adj, models, dt, dh: torch.zeros_like(models[0]))
    with pytest.raises(NotImplementedError, match="custom gradient"):
        prop(_wavelet(10), SRC2, REC2, models=[_vp().requires_grad_()], return_final_state=True)


def test_curvilinear_grid_is_refused():
    eq = AcousticCurvilinear(spatial_order=SO, device="cpu", backend="torch")
    prop = PropTorch(eq, shape=SHAPE2, free_surface=True, abcn=20, dh=DH, dt=0.001, memory=Full(),
                     impl="eager", eager_options=EagerOptions(use_compile=False))
    with pytest.raises(NotImplementedError, match="curvilinear"):
        _call(prop, initial_state={"p": torch.zeros(SHAPE2)})


def test_at_rest_fields():
    """What at_rest fills in and what it refuses, on both kinds of equation."""
    p, prop = _bump(), _prop()
    a, b = at_rest(prop, {"pressure": p}, [_vp()]), at_rest(prop, p, [_vp()])
    assert set(a) == {"h1", "h2"} and all(torch.equal(a[n], b[n]) for n in a)
    elastic = _elastic(faces=False)
    state = at_rest(elastic, {"stress_xx": p, "szz": p})
    assert state["sxx"] is p and state["szz"] is p and [state[n] for n in ("vx", "vz", "sxz")] == [0, 0, 0]
    rec = elastic(None, None, REC2, models=_elastic_models(), initial_state=state, nt=60)
    assert rec.isfinite().all() and rec.abs().max() > 0
    for prop_, given, kw, error, match in (
            (prop, p, {"start": "euler"}, ValueError, "taylor"),
            (prop, {"pressure_prev": p}, {}, ValueError, "takes the one field h1"),
            (prop, {"nope": p}, {}, ValueError, "not a wavefield"),
            (elastic, p, {}, TypeError, "takes a dict"),
            (elastic, {"vx": p}, {}, ValueError, "sets the velocities to zero"),
            (elastic, {"sxx": p, "stress_xx": p}, {}, ValueError, "twice"),
            (elastic, {"sxx": p}, {"start": "taylor"}, ValueError, "first order")):
        with pytest.raises(error, match=match):
            at_rest(prop_, given, **kw)


def test_at_rest_refuses_a_displacement_equation():
    """ElasticTTI2nd is of the first-order class but steps (now, previous)
    displacements: zeroing ``ux_pre`` would not be a medium at rest."""
    from sweep.equations import _registry
    prop = _prop(eq=_registry.get_equation("ElasticTTI2nd")(spatial_order=SO))
    with pytest.raises(NotImplementedError, match="ux_pre"):
        at_rest(prop, {"ux": _bump()})


def test_impl_c_refuses_even_the_defaults():
    prop = PropTorch(Acoustic(spatial_order=SO), impl="c", shape=SHAPE2, dev="cpu", dh=DH, dt=DT,
                     abcn=ABCN2)
    if prop.impl != "c":
        pytest.skip("no compiled core here")
    for kw in ({"initial_state": None}, {"return_final_state": False}):
        with pytest.raises(NotImplementedError, match="impl='eager'"):
            _call(prop, **kw)
    with pytest.raises(NotImplementedError, match="impl='eager'"):
        prop(None, None, REC2, models=[_vp()], initial_state={"p": _bump(), "h2": 0}, nt=20)
    with pytest.raises(NotImplementedError, match="impl='eager'"):
        at_rest(prop, _bump(), [_vp()])


@pytest.mark.parametrize("where", ["jax", "sem", "model_parallel", "eager_dd"])
def test_other_backends_refuse(where):
    """Refused first thing in the entry point, before it reads any state of
    its own (so an unbuilt instance shows it)."""
    if where == "jax":
        pytest.importorskip("jax")
        from sweep.propagator.jax import PropJax as cls
        call = cls.__call__
    elif where == "sem":
        from sweep.sem.prop_base import PropSEM as cls
        call = cls.forward
    elif where == "model_parallel":
        from sweep.parallel.dd_propagator import ModelParallel as cls
        call = cls.__call__
    else:
        from sweep.parallel.eager_dd import EagerModelParallel as cls
        call = cls.forward
    with pytest.raises(NotImplementedError, match="initial_state="):
        call(object.__new__(cls), _wavelet(10), SRC2, REC2, initial_state={})
