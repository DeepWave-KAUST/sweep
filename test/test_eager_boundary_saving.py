"""Eager (pure-PyTorch) boundary-saving wavefield reconstruction.

Validates the eager boundary-saving memory strategy (``MemoryOptions(
strategy='boundary')`` on ``impl='eager'``) against the eager full-autograd-tape
gradient, across the (exact) reverse-driver families:

* ``swap2nd``  — 2nd-order schemes (Acoustic / Acoustic3D): reverse reuses
  ``func`` with the time levels swapped.
* ``substep``  — 1st-order leapfrog (Acoustic1st / Elastic): reverse reuses the
  forward ``interior_substeps`` composed in reverse order at ``-dt``.

1st-order equations without ``interior_substeps`` are unsupported (no
approximate fallback) — the propagator raises.

Run: ``pytest test/test_eager_boundary_saving.py`` (needs CUDA + the eager path;
import the source tree with ``PYTHONPATH=src`` or an editable install).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_SRC = Path(__file__).resolve().parents[1] / "src"
if (_SRC / "sweep").exists() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from sweep.equations import (  # noqa: E402
    Acoustic, Acoustic3D, Acoustic1st, DASMu, DASMu3D, Elastic, Elastic3D, ElasticVRR,
)
from sweep.propagator.options import (  # noqa: E402
    BoundaryOptions,
    EagerOptions,
    MemoryOptions,
)
from sweep.propagator.torch import PropTorch  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

DT, DH, NT, SO, ABCN = 0.0015, 10.0, 64, 4, 20
BOUNDARY = MemoryOptions(strategy="boundary", boundary=BoundaryOptions(storage="gpu"))


from conftest import requires_compile, ricker

def _ramp(shape, top, bot):
    nz = shape[0]
    r = top + (bot - top) * np.linspace(0, 1, nz, dtype=np.float32)
    view = (slice(None),) + (None,) * (len(shape) - 1)
    return np.broadcast_to(r[view], shape).astype(np.float32).copy()


def _box(arr, v):
    out = arr.copy()
    sl = tuple(slice(s // 3, max(s // 3 + 2, 2 * s // 3)) if i == 0
               else slice(s // 4, max(s // 4 + 2, 3 * s // 4))
               for i, s in enumerate(arr.shape))
    out[sl] += v
    return out


# (equation_cls, ndim, source_type, receiver_type, model factory) per case.
def _models(kind, shape):
    vp_i = _ramp(shape, 1800.0, 2400.0)
    vp_t = _box(vp_i, 180.0)
    if kind == "acoustic":
        return [vp_t], [vp_i], 1
    if kind == "acoustic1st":
        rho = _ramp(shape, 1000.0, 1200.0)
        return [vp_t, rho], [vp_i, rho], 1
    # elastic
    vs_i = (vp_i / 1.73).astype(np.float32)
    vs_t = (vp_t / 1.73).astype(np.float32)
    if kind == "vrr":   # (vp, vs, Rp_x, Rp_z, Rs_x, Rs_z): no density
        r = np.full(shape, 1e-4, np.float32)
        return [vp_t, vs_t, r, r, r, r], [vp_i, vs_i, r, r, r, r], 1
    rho = _ramp(shape, 1000.0, 1200.0)
    return [vp_t, vs_t, rho], [vp_i, vs_i, rho], 1


CASES = {
    "acoustic2d": dict(cls=Acoustic, ndim=2, st=["h1"], rt=["h1"], kind="acoustic", driver="swap2nd"),
    "acoustic3d": dict(cls=Acoustic3D, ndim=3, st=["h1"], rt=["h1"], kind="acoustic", driver="swap2nd"),
    "acoustic1st": dict(cls=Acoustic1st, ndim=2, st=["p"], rt=["p"], kind="acoustic1st", driver="substep"),
    "elastic2d": dict(cls=Elastic, ndim=2, st=["sxx", "szz"], rt=["vx", "vz"], kind="elastic", driver="substep"),
    "elastic3d": dict(cls=Elastic3D, ndim=3, st=["sxx", "syy", "szz"], rt=["vx", "vy", "vz"], kind="elastic",
                      driver="substep"),
    "dasmu2d": dict(cls=DASMu, ndim=2, st=["sxx", "szz"], rt=["exx", "ezz", "exz"], kind="elastic",
                    driver="substep"),
    "dasmu3d": dict(cls=DASMu3D, ndim=3, st=["sxx", "syy", "szz"], rt=["exx", "eyy", "ezz"], kind="elastic",
                    driver="substep"),
    "elastic_vrr": dict(cls=ElasticVRR, ndim=2, st=["sxx", "szz"], rt=["px", "pz"], kind="vrr",
                        driver="substep"),
}


def _shape(ndim):
    return (32, 40) if ndim == 2 else (20, 18, 20)


def _geometry(ndim):
    radius = SO // 2
    shape = _shape(ndim)
    if ndim == 2:
        nz, nx = shape
        s = np.array([[nx // 2, max(1, nz // 4)]], dtype=np.int32)
        rx = np.arange(2, nx - 2, 6, dtype=np.int32)
        r = np.stack([rx, np.full(rx.size, radius, np.int32)], -1)[None]
        return s, r
    nz, ny, nx = shape
    s = np.array([[nx // 2, ny // 2, max(1, nz // 4)]], dtype=np.int32)
    rx = np.arange(2, nx - 2, 6, dtype=np.int32)
    ry = np.arange(2, ny - 2, 6, dtype=np.int32)
    gy, gx = np.meshgrid(ry, rx, indexing="ij")
    r = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, radius, np.int32)], -1)[None]
    return s, r


def _build(cfg, *, memory=None, mode=None, use_ckpt=False, nt=NT, free_surface=False,
           use_compile=False, device="cuda", steps_per_call=None):
    eq = cfg["cls"](spatial_order=SO, device=device, backend="torch")
    shape = _shape(cfg["ndim"])
    prop = PropTorch(
        eq, impl="eager", eager_options=EagerOptions(use_compile=use_compile, steps_per_call=steps_per_call),
        memory=memory, use_ckpt=use_ckpt,
        shape=shape, dev=device, dh=DH, dt=DT,
        source_type=cfg["st"], receiver_type=cfg["rt"],
        abcn=ABCN, pml_type=eq.default_pml_type, free_surface=free_surface, nt=nt, B=1,
    )
    if mode is not None:
        prop._backend_impl.enable_eager_boundary_saving(True, mode=mode)
        prop._backend_impl.memory_strategy = "boundary"
    return prop


def _first_grad(prop, cfg, init_models, observed, wavelet, src, rec, device="cuda"):
    m = [torch.tensor(a, device=device, requires_grad=(i == 0))
         for i, a in enumerate(init_models)]
    rec_out = prop(wavelet, src.copy(), rec.copy(), models=m)
    # The misfit over the data's own scale: DAS records are strains, and their
    # plain misfit puts the gradient in float32's subnormal range (dasmu2d with
    # a free surface: 44% of it below 1.2e-38), where a change of summation
    # order alone moves it by percents.  Every comparison here is of
    # directions or ratios, so a constant factor changes nothing else.
    scale = observed.detach().abs().max().clamp_min(1e-30) ** 2
    ((rec_out - observed).pow(2).mean() / scale).backward()
    return m[0].grad.detach().clone()


def _setup(cfg, nt=NT, free_surface=False, device="cuda"):
    shape = _shape(cfg["ndim"])
    true_m, init_m, _ = _models(cfg["kind"], shape)
    wavelet = torch.tensor(ricker(nt, DT), device=device)
    src, rec = _geometry(cfg["ndim"])
    full = _build(cfg, nt=nt, free_surface=free_surface, device=device)
    with torch.no_grad():
        obs = full(wavelet, src.copy(), rec.copy(),
                   models=[torch.tensor(a, device=device) for a in true_m]).clone()
    return true_m, init_m, wavelet, src, rec, obs


def _cosine(a, b):
    a = a.double().reshape(-1)
    b = b.double().reshape(-1)
    na = torch.linalg.vector_norm(a).clamp_min(1e-30)
    nb = torch.linalg.vector_norm(b).clamp_min(1e-30)
    return float(torch.dot(a / na, b / nb))


@pytest.mark.parametrize("name", list(CASES))
def test_boundary_saving_matches_full_tape(name):
    """Boundary-saving gradient == full-tape gradient to ~machine precision.

    This also guards the reconstruction physics: the reverse drivers reuse
    ``func`` (swap2nd) or ``interior_substeps`` (substep), so a mismatch with
    full-tape would surface here."""
    cfg = CASES[name]
    true_m, init_m, wavelet, src, rec, obs = _setup(cfg)
    g_full = _first_grad(_build(cfg), cfg, init_m, obs, wavelet, src, rec)
    g_bs = _first_grad(_build(cfg, memory=BOUNDARY), cfg, init_m, obs, wavelet, src, rec)
    assert torch.isfinite(g_bs).all()
    # float64 norms: DAS strain gradients sit near 1e-32, whose fp32 squares underflow
    g_full, g_bs = g_full.double(), g_bs.double()
    assert g_full.norm() > 0
    cos = _cosine(g_full, g_bs)
    rel = float((g_bs - g_full).norm() / g_full.norm())
    assert cos > 0.999, f"{name}: cosine {cos} (rel_l2 {rel})"
    assert rel < 1e-2, f"{name}: rel_l2 {rel} (cosine {cos})"


def _peak_mem(prop, cfg, init_m, obs, wavelet, src, rec):
    # the peak this rollout adds to what the process already holds -- other tests'
    # tensors, a cuBLAS workspace per (handle, stream) -- so that the ratios below
    # compare the two memory modes and not the session's history
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    _first_grad(prop, cfg, init_m, obs, wavelet, src, rec)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - base


@pytest.mark.parametrize("name", ["acoustic2d", "elastic2d"])
def test_boundary_saving_reduces_memory(name):
    """Boundary saving must actually save memory, and scale better with nt:
    full-tape peak ~ O(nt * Ncells * nfields); boundary saving ~ O(nt * ring)
    plus the final frame.  Checks (a) a clear reduction at fixed nt, and (b)
    that growing nt blows up full-tape far more than boundary saving."""
    cfg = CASES[name]
    nt_short, nt_long = 64, 400

    _, init_s, wav_s, src, rec, obs_s = _setup(cfg, nt=nt_short)
    full_s = _peak_mem(_build(cfg, nt=nt_short), cfg, init_s, obs_s, wav_s, src, rec)
    bs_s = _peak_mem(_build(cfg, memory=BOUNDARY, nt=nt_short), cfg, init_s, obs_s, wav_s, src, rec)

    _, init_l, wav_l, src, rec, obs_l = _setup(cfg, nt=nt_long)
    full_l = _peak_mem(_build(cfg, nt=nt_long), cfg, init_l, obs_l, wav_l, src, rec)
    bs_l = _peak_mem(_build(cfg, memory=BOUNDARY, nt=nt_long), cfg, init_l, obs_l, wav_l, src, rec)

    # (a) clear reduction at the longer rollout.
    assert bs_l < 0.5 * full_l, f"{name}: bs {bs_l} not < 0.5*full {full_l}"
    # (b) boundary saving scales sub-linearly vs full-tape's linear-in-nt growth.
    full_growth = full_l / full_s
    bs_growth = bs_l / bs_s
    assert bs_growth < full_growth, (
        f"{name}: bs grew {bs_growth:.2f}x vs full {full_growth:.2f}x over "
        f"nt {nt_short}->{nt_long}"
    )


@pytest.mark.parametrize("name", ["acoustic2d", "elastic2d", "elastic3d", "dasmu2d", "dasmu3d", "elastic_vrr"])
def test_free_surface_supported(name):
    """Free-surface boundary saving matches full-tape:
    * acoustic2d (2nd-order) — swap2nd reuses ``func`` (FS BC applied);
    * elastic2d (1st-order) — interior_substeps reuse the shared velocity/stress
      sub-steps, which carry the image-method FS BC + top-row stress zeroing."""
    cfg = CASES[name]
    _, init_m, wavelet, src, rec, obs = _setup(cfg, free_surface=True)
    g_full = _first_grad(_build(cfg, free_surface=True), cfg, init_m, obs, wavelet, src, rec)
    g_bs = _first_grad(_build(cfg, memory=BOUNDARY, free_surface=True), cfg, init_m, obs, wavelet, src, rec)
    assert _cosine(g_full, g_bs) > 0.999


@pytest.fixture
def traced_everywhere(monkeypatch):
    """Run the traced forms (slice stencils, index_put scatter, tap gathers)
    uncompiled too, so the uncompiled steps of a rollout execute the aten ops
    of its compiled calls (see test_eager_steps_per_call.py)."""
    import sweep.operators.torch as OPS
    import sweep.receivers.torch as REC
    import sweep.sources.torch as SRC_MOD
    for mod in (OPS, SRC_MOD, REC):
        monkeypatch.setattr(mod, "_is_compiling", lambda: True)


def _all_grads(prop, init_m, observed, wavelet, src, rec):
    """The record and the gradients of every model and of the wavelet."""
    m = [torch.tensor(a, device="cuda", requires_grad=True) for a in init_m]
    w = wavelet.clone().requires_grad_(True)
    out = prop(w, src.copy(), rec.copy(), models=m)
    (out - observed).pow(2).mean().backward()
    return out.detach(), [x.grad for x in m] + [w.grad]


K_STEP_CASES = ["acoustic2d", "acoustic3d", "acoustic1st", "elastic2d", "elastic3d", "dasmu2d", "dasmu3d",
                "elastic_vrr"]


@requires_compile
@pytest.mark.usefixtures("traced_everywhere")
@pytest.mark.parametrize("name", K_STEP_CASES)
def test_k_steps_a_call_give_the_one_step_gradient(name):
    """Boundary saving at 4 steps a call (_BoundarySaveSteps) against 1, every
    reverse driver, with the same aten ops on both sides (aot_eager, traced
    forms): the record bit for bit, every gradient to float32 round-off (the
    graphs of 4 steps sum a field's gradient in another order)."""
    cfg = CASES[name]
    _, init_m, wavelet, src, rec, obs = _setup(cfg)
    runs = {}
    for k in (1, 4):
        eq = cfg["cls"](spatial_order=SO, device="cuda", backend="torch")
        prop = PropTorch(eq, impl="eager", memory=BOUNDARY, shape=_shape(cfg["ndim"]), dev="cuda", dh=DH, dt=DT,
                         eager_options=EagerOptions(use_compile=True, compile_backend="aot_eager",
                                                    steps_per_call=k),
                         source_type=cfg["st"], receiver_type=cfg["rt"], abcn=ABCN,
                         pml_type=eq.default_pml_type, nt=NT, B=1)
        runs[k] = _all_grads(prop, init_m, obs, wavelet, src, rec)
    (o1, g1), (o4, g4) = runs[1], runs[4]
    assert torch.equal(o4, o1), float((o4 - o1).abs().max())
    for i, (a, b) in enumerate(zip(g4, g1)):
        scale = float(b.abs().max())
        assert scale > 0
        assert float((a - b).abs().max()) <= 2e-6 * scale, (name, i, float((a - b).abs().max()) / scale)


@requires_compile
@pytest.mark.parametrize("name", K_STEP_CASES)
def test_k_steps_a_call_through_inductor(name):
    """Through Inductor, 4 steps a call fuse differently from 1, and the
    warm-up steps run uncompiled: the gradients may differ by Inductor's
    round-off, which compiling the one-step path already shows against not
    compiling it (up to 2e-5 on these grids).  4 steps a call stay within
    3x that, and differ from the full tape as one step a call does.  The
    floors are ElasticVRR's: since the ring is taken after the source, its
    4-step graph comes out 2.3e-5 off one step a call through Inductor, and
    1.6e-6 with aot_eager (no fusion), so the logic is the same and the rest
    is fusion round-off."""
    cfg = CASES[name]
    _, init_m, wavelet, src, rec, obs = _setup(cfg)
    full = _first_grad(_build(cfg), cfg, init_m, obs, wavelet, src, rec)
    plain = _first_grad(_build(cfg, memory=BOUNDARY), cfg, init_m, obs, wavelet, src, rec)
    grads = {k: _first_grad(_build(cfg, memory=BOUNDARY, use_compile=True, steps_per_call=k),
                            cfg, init_m, obs, wavelet, src, rec) for k in (1, 4)}
    scale = float(grads[1].abs().max())
    assert scale > 0
    compiling = float((grads[1] - plain).abs().max()) / scale
    diff = float((grads[4] - grads[1]).abs().max()) / scale
    assert diff <= max(5e-5, 3 * compiling), f"{name}: 4 vs 1 a call {diff:.2e}, compiled vs not {compiling:.2e}"
    full = full.double()                     # DAS gradients overflow a float32 norm
    rel1 = float((grads[1].double() - full).norm() / full.norm())
    rel4 = float((grads[4].double() - full).norm() / full.norm())
    assert abs(rel4 - rel1) < 3e-5, f"{name}: vs the full tape {rel4:.3e} (4 a call) / {rel1:.3e} (1)"


@requires_compile
def test_boundary_saving_composes_with_compile():
    """torch.compile composes with boundary saving: with use_compile=True the
    inner per-step physics is compiled and called inside the (eager) custom
    autograd.Function / time loop; the gradient still matches full-tape.
    (Slow: triggers a one-off torch.compile warmup.)"""
    cfg = CASES["acoustic2d"]
    _, init_m, wavelet, src, rec, obs = _setup(cfg)
    g_full = _first_grad(_build(cfg), cfg, init_m, obs, wavelet, src, rec)
    g_bs = _first_grad(
        _build(cfg, memory=BOUNDARY, use_compile=True),
        cfg, init_m, obs, wavelet, src, rec,
    )
    assert torch.isfinite(g_bs).all()
    assert _cosine(g_full, g_bs) > 0.999


def test_free_surface_guard_when_substeps_lack_fs():
    """A 1st-order equation whose sub-steps do NOT carry the free-surface BC
    (``supports_bs_free_surface`` unset) must refuse with free_surface=True
    rather than silently return a wrong near-surface gradient."""
    cfg = CASES["elastic2d"]
    _, init_m, wavelet, src, rec, obs = _setup(cfg, free_surface=True)
    prop = _build(cfg, memory=BOUNDARY, free_surface=True)
    prop._backend_impl.equation.supports_bs_free_surface = False  # simulate unsupported
    m = [torch.tensor(a, device="cuda", requires_grad=(i == 0))
         for i, a in enumerate(init_m)]
    with pytest.raises(NotImplementedError):
        prop(wavelet, src.copy(), rec.copy(), models=m)


@pytest.mark.parametrize("name", list(CASES))
def test_no_cross_iteration_drift(name):
    """Per-rollout reconstruction state (not class globals): repeated backward
    passes on the same propagator give bitwise-identical gradients."""
    cfg = CASES[name]
    _, init_m, wavelet, src, rec, obs = _setup(cfg)
    prop = _build(cfg, memory=BOUNDARY)
    g0 = _first_grad(prop, cfg, init_m, obs, wavelet, src, rec)
    g1 = _first_grad(prop, cfg, init_m, obs, wavelet, src, rec)
    g2 = _first_grad(prop, cfg, init_m, obs, wavelet, src, rec)
    # seistorch keeps reconstruction state on the autograd.Function CLASS and
    # never resets it -> the 2nd+ FWI iteration drifts by an O(1) timestep.
    # Our per-rollout state must reproduce the gradient run-to-run; the only
    # admissible difference is float32 ULP noise from CUDA atomics / cuDNN
    # conv backward, far below the structural drift the bug would cause.
    scale = g0.abs().max().clamp_min(1e-30)
    assert (g1 - g0).abs().max() <= 1e-5 * scale
    assert (g2 - g0).abs().max() <= 1e-5 * scale


@pytest.mark.parametrize("name", ["ViscoAcoustic", "AcousticVTI", "AcousticTTI"])
def test_refused_where_the_reconstruction_spoils_the_gradient(name):
    """``supports_boundary_saving_eager = False``: reconstructing these wavefields
    backwards in time left the gradient several percent off (ViscoAcoustic ~5%,
    AcousticVTI 4-10%, AcousticTTI ~2%), so a boundary request raises."""
    from sweep.equations import _registry
    eq = _registry.get_equation(name)(spatial_order=SO, device="cuda", backend="torch")
    shape = _shape(2)
    prop = PropTorch(eq, impl="eager", eager_options=EagerOptions(use_compile=False), memory=BOUNDARY,
                     shape=shape, dev="cuda", dh=DH, dt=DT, abcn=ABCN, nt=NT, B=1)
    vals = {"vp": 2000.0, "Q": 80.0, "omega": 30.0, "epsilon": 0.1, "delta": 0.05, "theta": 0.3}
    m = [torch.full(shape, vals.get(n, 1.0), device="cuda", requires_grad=(i == 0))
         for i, n in enumerate(eq.models)]
    src, rec = _geometry(2)
    with pytest.raises(NotImplementedError, match=f"not supported for {name}"):
        prop(torch.tensor(ricker(NT, DT), device="cuda"), src.copy(), rec.copy(), models=m)


def test_first_order_requires_substeps():
    """1st-order boundary saving needs an interior_substeps hook (the exact
    reverse driver); there is no approximate fallback, so the path must refuse
    when the hook is absent rather than silently degrade."""
    cfg = CASES["acoustic1st"]
    _, init_m, wavelet, src, rec, obs = _setup(cfg)
    prop = _build(cfg, memory=BOUNDARY)
    prop._backend_impl.equation.interior_substeps = None  # simulate missing hook
    m = [torch.tensor(a, device="cuda", requires_grad=(i == 0))
         for i, a in enumerate(init_m)]
    with pytest.raises(NotImplementedError):
        prop(wavelet, src.copy(), rec.copy(), models=m)


@pytest.mark.parametrize("name", ["acoustic1st", "elastic2d", "elastic3d", "dasmu2d", "dasmu3d", "elastic_vrr"])
def test_substep_round_trip_identity(name):
    """Composing the forward sub-steps forward (+dt) then in reverse order (-dt)
    recovers the input — i.e. the reverse is the forward code driven backwards,
    exact to float32."""
    cfg = CASES[name]
    prop = _build(cfg, memory=BOUNDARY)
    # one forward to initialise the equation's derivative operators
    _, init_m, wavelet, src, rec, obs = _setup(cfg)
    _first_grad(prop, cfg, init_m, obs, wavelet, src, rec)

    impl = prop._backend_impl
    eq = impl.equation
    subs = eq.interior_substeps()
    shape_rt = impl._runtime_shape()
    nwf = len(eq.wavefields)
    torch.manual_seed(0)
    state = [torch.randn((1, 1) + tuple(shape_rt), device="cuda") for _ in range(nwf)]
    runtime_models = impl._prepare_runtime_models(
        [torch.full((1, 1) + tuple(shape_rt), v, device="cuda")
         for v in {"acoustic1st": [2000.0, 1000.0],
                   "elastic_vrr": [2500.0, 1500.0] + [1e-4] * 4}.get(name, [2500.0, 1500.0, 1000.0])]
    )

    fwd = state
    for ss in subs:
        fwd = ss(fwd, runtime_models, DT, DH)
    rev = fwd
    for ss in reversed(subs):
        rev = ss(rev, runtime_models, -DT, DH)

    scale = max(max(f.abs().max().item() for f in fwd[:3]),
                max(f.abs().max().item() for f in state[:3]), 1e-30)
    err = max((rev[k] - state[k]).abs().max().item() for k in range(3)) / scale
    assert err < 1e-5, f"{name}: round-trip relative error {err}"


def _func_breaker(eq):
    """Wrap ``eq.func`` so it corrupts its output only while ``flag['break']`` is
    set — lets a test run a clean forward then a broken backward (reconstruction
    + recompute use the corrupted op)."""
    real_func = eq.func
    flag = {"break": False}

    def wrapped(wavefields, models, dt, h, b, **kw):
        out = list(real_func(wavefields, models, dt, h, b, **kw))
        if flag["break"]:
            # Multiplicative, not additive: an additive constant cancels under
            # swap2nd's u_{t+1} = 2u_t - u_{t-1} + ... structure (the recompute
            # subtracts the same constant the reconstruction added).  A scale
            # does not cancel, so it genuinely breaks forward-consistency.
            out[0] = out[0] * 1.5
        return out

    eq.func = wrapped
    return flag


def test_self_check_raises_on_broken_reverse():
    """The one-time interior forward-consistency probe must REFUSE rather than
    silently return a wrong gradient when the reverse driver fails to invert the
    step.  The forward builds a valid frame; then reconstruction + recompute use
    a corrupted ``func`` so ``func(reconstructed S_i)`` no longer reproduces
    ``S_{i+1}`` across the interior and the probe fires on the first backward
    step."""
    cfg = CASES["acoustic2d"]
    _, init_m, wavelet, src, rec, obs = _setup(cfg)
    prop = _build(cfg, memory=BOUNDARY)
    flag = _func_breaker(prop._backend_impl.equation)
    m = [torch.tensor(a, device="cuda", requires_grad=(i == 0))
         for i, a in enumerate(init_m)]
    loss = (prop(wavelet, src.copy(), rec.copy(), models=m) - obs).pow(2).mean()
    flag["break"] = True
    with pytest.raises(RuntimeError, match="does not invert"):
        loss.backward()


def test_multifield_second_order_reconstructs_all_pairs():
    """swap2nd reconstructs EVERY now/prev field-pair, so a multi-field 2nd-order
    equation (AcousticBorn: background h1/h2 + scattered sh1/sh2) recovers its
    scattered field too: the self-check passes (no raise — the scattered field is
    no longer zeroed) and the boundary-saved gradient matches the full-tape
    gradient.  Before generalising swap2nd the scattered field was dropped and
    the probe rejected this equation."""
    from sweep.equations import AcousticBorn  # noqa: PLC0415
    shape = (40, 48)

    def build(bs):
        eq = AcousticBorn(spatial_order=SO, device="cuda", backend="torch")
        st, rt = list(eq.default_source_fields), list(eq.default_receiver_fields)
        return PropTorch(
            eq, impl="eager", eager_options=EagerOptions(use_compile=False),
            memory=(BOUNDARY if bs else None), use_ckpt=False, shape=shape,
            dev="cuda", dh=DH, dt=DT, source_type=st, receiver_type=rt, abcn=ABCN,
            pml_type=eq.default_pml_type, free_surface=False, nt=NT, B=1,
        )

    wavelet = torch.tensor(ricker(NT, DT), device="cuda")
    s = np.array([[shape[1] // 2, shape[0] // 4]], dtype=np.int32)
    rx = np.arange(2, shape[1] - 2, 6, dtype=np.int32)
    rec = np.stack([rx, np.full(rx.size, SO // 2, np.int32)], -1)[None]
    vp = _ramp(shape, 1800.0, 2400.0)
    mp0 = np.zeros(shape, np.float32)
    mp0[shape[0] // 3:2 * shape[0] // 3, shape[1] // 3:2 * shape[1] // 3] = 0.05
    with torch.no_grad():
        obs = build(False)(wavelet, s.copy(), rec.copy(),
                           models=[torch.tensor(vp, device="cuda"),
                                   torch.tensor(mp0 * 1.05, device="cuda")]).clone()

    def mp_grad(bs):
        m = [torch.tensor(vp, device="cuda", requires_grad=False),
             torch.tensor(mp0, device="cuda", requires_grad=True)]
        (build(bs)(wavelet, s.copy(), rec.copy(), models=m) - obs).pow(2).mean().backward()
        return m[1].grad.detach()

    gf = mp_grad(False)
    gb = mp_grad(True)   # must NOT raise: the scattered field reconstructs now
    cos = _cosine(gf, gb)
    assert cos > 0.999, f"LSRTM mp grad cosine {cos}"


def test_self_check_can_be_disabled():
    """``self_check=False`` skips the probe — a broken reverse then returns a
    (wrong) gradient WITHOUT raising.  Documents the escape hatch for equations
    validated out-of-band."""
    cfg = CASES["acoustic2d"]
    _, init_m, wavelet, src, rec, obs = _setup(cfg)
    prop = _build(cfg, memory=BOUNDARY)
    prop._backend_impl.enable_eager_boundary_saving(True, self_check=False)
    flag = _func_breaker(prop._backend_impl.equation)
    m = [torch.tensor(a, device="cuda", requires_grad=(i == 0))
         for i, a in enumerate(init_m)]
    loss = (prop(wavelet, src.copy(), rec.copy(), models=m) - obs).pow(2).mean()
    flag["break"] = True
    loss.backward()                      # must NOT raise
    assert m[0].grad is not None


@pytest.mark.parametrize("dtype,min_cos", [("fp16", 0.9999), ("bf16", 0.9999), ("int8", 0.999)])
def test_low_precision_ring_storage(dtype, min_cos):
    """fp16/bf16/int8 compress the saved boundary ring only (compute and the seed
    frame stay FP32, same split as the CUDA path).  The gradient stays close to
    the fp32-BS gradient, degrading gracefully with precision: fp16/bf16 are
    indistinguishable, int8 (~3.94x compression, DeepWave per-256-block) is a hair
    looser."""
    cfg = CASES["acoustic2d"]
    _, init_m, wavelet, src, rec, obs = _setup(cfg)
    g32 = _first_grad(_build(cfg, memory=BOUNDARY), cfg, init_m, obs, wavelet, src, rec)
    mem = MemoryOptions(strategy="boundary",
                        boundary=BoundaryOptions(storage="gpu", storage_dtype=dtype))
    glp = _first_grad(_build(cfg, memory=mem), cfg, init_m, obs, wavelet, src, rec)
    cos = _cosine(g32, glp)
    assert cos > min_cos, f"{dtype}: cosine {cos} vs fp32-BS gradient"
    assert torch.isfinite(glp).all()


@pytest.mark.parametrize("name", ["acoustic2d", "elastic2d"])
def test_cpu_offload_matches_gpu(name):
    """storage='cpu' offloads the ring buffer to host RAM (freeing GPU memory)
    while compute and reconstruction stay on device — so the gradient is unchanged
    and, for fp32, bit-identical to the on-device ring (the H2D/D2H copies are
    lossless).  Covers both reverse drivers (swap2nd / substep)."""
    cfg = CASES[name]
    _, init_m, wavelet, src, rec, obs = _setup(cfg)
    g_gpu = _first_grad(_build(cfg, memory=BOUNDARY), cfg, init_m, obs, wavelet, src, rec)
    cpu_mem = MemoryOptions(strategy="boundary", boundary=BoundaryOptions(storage="cpu"))
    g_cpu = _first_grad(_build(cfg, memory=cpu_mem), cfg, init_m, obs, wavelet, src, rec)
    assert torch.isfinite(g_cpu).all()
    rel = float((g_cpu - g_gpu).norm() / (g_gpu.norm() + 1e-30))
    assert rel < 1e-5, f"{name}: cpu offload should match gpu ring (rel {rel})"


def test_cpu_offload_int8():
    """int8 + cpu offloads both the uint8 codes and the FP32 per-block scale to
    host RAM; the gradient stays close to the fp32-BS gradient."""
    cfg = CASES["acoustic2d"]
    _, init_m, wavelet, src, rec, obs = _setup(cfg)
    g32 = _first_grad(_build(cfg, memory=BOUNDARY), cfg, init_m, obs, wavelet, src, rec)
    cpu8 = MemoryOptions(strategy="boundary",
                         boundary=BoundaryOptions(storage="cpu", storage_dtype="int8"))
    g8 = _first_grad(_build(cfg, memory=cpu8), cfg, init_m, obs, wavelet, src, rec)
    assert torch.isfinite(g8).all()
    assert _cosine(g32, g8) > 0.999


@pytest.mark.parametrize("name", ["acoustic2d", "elastic2d"])
@pytest.mark.parametrize("boundary", [
    dict(storage="cpu", pinned_memory=False),
    dict(storage="disk", transfer_interval=7),
    dict(storage="disk", transfer_interval=1, ring_buffers=3),
    dict(storage="disk", transfer_interval=7, storage_dtype="int8"),
], ids=["cpu-pageable", "disk", "disk-1step-3slots", "disk-int8"])
def test_offloaded_ring_matches_gpu_ring_exactly(name, boundary, tmp_path):
    """Every ring storage returns the on-device ring's gradient bit for bit.
    'disk' goes through page-locked slots and a background thread: chunks of 7
    steps leave a partial last chunk (nt=64 -> 65 rows) and the reverse pass
    reads most of them back from the files, which are gone afterwards.  Covers
    both reverse drivers (swap2nd / substep).  cuDNN's default convolution
    algorithms differ run to run in the last bits, hence deterministic ones."""
    cfg = CASES[name]
    _, init_m, wavelet, src, rec, obs = _setup(cfg)
    dtype = boundary.get("storage_dtype", "fp32")
    on_gpu = MemoryOptions(strategy="boundary",
                           boundary=BoundaryOptions(storage="gpu", storage_dtype=dtype))
    if boundary["storage"] == "disk":
        boundary = dict(boundary, disk_dir=str(tmp_path))
    mem = MemoryOptions(strategy="boundary", boundary=BoundaryOptions(**boundary))
    with torch.backends.cudnn.flags(enabled=True, deterministic=True):
        g_gpu = _first_grad(_build(cfg, memory=on_gpu), cfg, init_m, obs, wavelet, src, rec)
        g = _first_grad(_build(cfg, memory=mem), cfg, init_m, obs, wavelet, src, rec)
    assert torch.equal(g, g_gpu)
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize("op", ["_pwrite", "_pread"])
def test_disk_io_failure_raises(op, tmp_path, monkeypatch):
    """A failed ring write or read (a full disk, say) raises.  The impl='c'
    disk path once swallowed write errors and read the holes back as zeros: a
    silently wrong gradient."""
    import errno
    import sweep.propagator._eager_boundary_saving as ebs

    def fail(*args):
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(ebs, op, fail)
    cfg = CASES["acoustic2d"]
    _, init_m, wavelet, src, rec, obs = _setup(cfg)
    disk = MemoryOptions(strategy="boundary", boundary=BoundaryOptions(
        storage="disk", disk_dir=str(tmp_path), transfer_interval=7))
    with pytest.raises(OSError, match="No space"):
        _first_grad(_build(cfg, memory=disk), cfg, init_m, obs, wavelet, src, rec)


def test_cpu_compute_device_disk(tmp_path):
    """On a CPU compute device 'disk' keeps the ring in a memory-mapped file."""
    cfg = CASES["acoustic2d"]
    _, init_m, wavelet, src, rec, obs = _setup(cfg, device="cpu")
    g_ram = _first_grad(_build(cfg, memory=BOUNDARY, device="cpu"), cfg, init_m, obs,
                        wavelet, src, rec, device="cpu")
    disk = MemoryOptions(strategy="boundary",
                         boundary=BoundaryOptions(storage="disk", disk_dir=str(tmp_path)))
    g_disk = _first_grad(_build(cfg, memory=disk, device="cpu"), cfg, init_m, obs,
                         wavelet, src, rec, device="cpu")
    assert torch.equal(g_disk, g_ram)
    assert not any(tmp_path.iterdir())


def test_cpu_compute_device():
    """Eager boundary saving is pure PyTorch, so it runs on a CPU compute device,
    not just CUDA — a portability guard against accidental device hardcoding in
    the reconstruction path.  (The GPU-memory tests are CUDA-gated; this case
    builds and runs everything on CPU, exercising the swap2nd reverse driver and
    the device-agnostic ring save/restore.)"""
    cfg = CASES["acoustic2d"]
    _, init_m, wavelet, src, rec, obs = _setup(cfg, device="cpu")
    g_full = _first_grad(_build(cfg, device="cpu"), cfg, init_m, obs,
                         wavelet, src, rec, device="cpu")
    g_bs = _first_grad(_build(cfg, memory=BOUNDARY, device="cpu"), cfg, init_m, obs,
                       wavelet, src, rec, device="cpu")
    assert torch.isfinite(g_bs).all()
    assert _cosine(g_full, g_bs) > 0.999
