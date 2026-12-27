"""Test the register_gradient public API (eager path).

  1. gradient mode + standard imaging condition → vp.grad matches autograd (cos≈1)
  2. gradient mode + raw uf*ub → a different gradient (the customization works)
  3. imaging mode → prop.imaging() returns an image, param.grad untouched
  4. memory=BoundarySaving() → the conditions run in the boundary-saving
     backward and give what the full tape gives inside the model
  5. several shots in one call → summed over the shots (shared model) or kept
     per shot (per-shot model)
"""
import gc
import os
import subprocess
import sys
import textwrap
import warnings
import weakref
import functools

import numpy as np
import pytest
import torch

import sweep
from sweep.equations import Acoustic, Acoustic1st, Elastic
from sweep.equations import Acoustic, Acoustic1st, Elastic, ElasticBorn
from sweep.propagator import BoundarySaving, Ckpt, Full, PropTorch
from sweep.propagator.options import EagerOptions


from conftest import requires_compile, ricker

def cosine(a, b):
    a = a.flatten().double(); b = b.flatten().double()
    return (a @ b / (a.norm() * b.norm() + 1e-30)).item()


def build(device, nz=48, nx=56, abcn=30, M=2, dt=0.0015, dh=10.0, nt=120,
          memory=None, **kw):
    eq = Acoustic(spatial_order=2 * M, device=device, backend="torch")
    prop = PropTorch(eq, shape=(nz, nx), abcn=abcn, dh=dh, dt=dt, nt=nt,
                     dev=device, impl="eager", use_compile=False,
                     memory=Full() if memory is None else memory, **kw)
    return eq, prop


def standard_imaging(eq):
    def fn(forward, adjoint, models, dt, h):
        vp = models[0]
        hz, hx = eq._spacings_2d(h)
        lz, lx = eq.separable_d2_2d(forward['h1'], eq.laplace_kernels, hz, hx)
        return 2.0 * dt * dt * vp * (lz + lx) * adjoint['h1']
    return fn


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    nt = 120
    vp_np = np.full((48, 56), 2000.0, dtype=np.float32)
    vp_np[16:, :] += 200.0
    wavelet = torch.as_tensor(ricker(nt, 0.0015, 10.0, 0.06), device=device)
    sources = torch.as_tensor([[[28, 2]]], device=device)
    receivers = torch.as_tensor([[[rx, 2] for rx in range(0, 56, 4)]], device=device)

    # ---------- reference: pure autograd gradient ----------
    eq, prop = build(device)
    vp = torch.as_tensor(vp_np, device=device).requires_grad_(True)
    rec = prop(wavelet, sources, receivers, models=[vp])
    (0.5 * rec.pow(2).sum()).backward()
    ref_grad = vp.grad.detach().clone()
    print(f"[ref] autograd grad norm={ref_grad.norm().item():.4e}")

    # ---------- 1. gradient mode + standard imaging ----------
    eq, prop = build(device)
    prop.register_gradient("vp", standard_imaging(eq), mode="gradient")
    vp = torch.as_tensor(vp_np, device=device).requires_grad_(True)
    rec_c = prop(wavelet, sources, receivers, models=[vp])
    (0.5 * rec_c.pow(2).sum()).backward()
    g_custom = vp.grad.detach().clone()
    print(f"\n[1] gradient mode, standard imaging:")
    print(f"    record match vs autograd fwd: max|Δ|={(rec_c - rec).abs().max().item():.2e}")
    print(f"    grad norm={g_custom.norm().item():.4e}  "
          f"cosine vs autograd = {cosine(g_custom, ref_grad):.4f}")

    # ---------- 2. gradient mode + raw uf*ub ----------
    eq, prop = build(device)
    prop.register_gradient("vp", lambda fwd, adj, m, dt, h: fwd['h1'] * adj['h1'], mode="gradient")
    vp = torch.as_tensor(vp_np, device=device).requires_grad_(True)
    rec_x = prop(wavelet, sources, receivers, models=[vp])
    (0.5 * rec_x.pow(2).sum()).backward()
    g_xcorr = vp.grad.detach().clone()
    print(f"\n[2] gradient mode, raw uf*ub:")
    print(f"    grad norm={g_xcorr.norm().item():.4e}  "
          f"cosine vs autograd = {cosine(g_xcorr, ref_grad):.4f}  (expected != 1)")

    # ---------- 3. imaging mode ----------
    eq, prop = build(device)
    prop.register_gradient("vp", lambda fwd, adj, m, dt, h: fwd['h1'] * adj['h1'], mode="imaging")
    vp = torch.as_tensor(vp_np, device=device).requires_grad_(True)
    images = prop.imaging(wavelet, sources, receivers, models=[vp])
    print(f"\n[3] imaging mode:")
    print(f"    returned keys: {list(images.keys())}")
    print(f"    image['vp'] shape={tuple(images['vp'].shape)} "
          f"norm={images['vp'].norm().item():.4e}")
    print(f"    vp.grad is None (untouched): {vp.grad is None}")


def test_gradient_mode_under_a_free_surface_is_cropped_like_autograd():
    """A free surface has no pad on top, so the runtime pads are not centred:
    the registered gradient is cropped per face, as EdgePadding crops the
    autograd one (a centred crop put it half the bottom pad too deep)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    nt = 120
    vp_np = np.full((48, 56), 2000.0, dtype=np.float32)
    vp_np[16:, :] += 200.0
    wavelet = torch.as_tensor(ricker(nt, 0.0015, 10.0, 0.06), device=device)
    sources = torch.as_tensor([[[28, 2]]], device=device)
    receivers = torch.as_tensor([[[rx, 2] for rx in range(0, 56, 4)]], device=device)
    grads = []
    for custom in (False, True):
        eq, prop = build(device, free_surface=True)
        if custom:
            prop.register_gradient("vp", standard_imaging(eq), mode="gradient")
        vp = torch.as_tensor(vp_np, device=device).requires_grad_(True)
        (0.5 * prop(wavelet, sources, receivers, models=[vp]).pow(2).sum()).backward()
        grads.append(vp.grad.detach())
    assert cosine(*grads) > 0.99, cosine(*grads)


# --------------------------------------------------------------------------- #
# When the registration applies. On CPU: these check routing and plumbing.
# --------------------------------------------------------------------------- #
def _acquisition(device="cpu", nt=120):
    vp = np.full((48, 56), 2000.0, dtype=np.float32)
    vp[16:, :] += 200.0
    wavelet = torch.as_tensor(ricker(nt, 0.0015, 10.0, 0.06), dtype=torch.float32,
                              device=device)
    sources = torch.as_tensor([[[28, 2]]], device=device)
    receivers = torch.as_tensor([[[rx, 2] for rx in range(0, 56, 4)]], device=device)
    return torch.as_tensor(vp, device=device), wavelet, sources, receivers


def _rel(a, b):
    return float((a - b).norm() / b.norm())


def test_a_gradient_registration_refuses_chunk_checkpointing():
    """Chunk checkpointing ignored the registration and gave autograd's
    gradient."""
    eq, prop = build("cpu", memory=Ckpt())
    with pytest.raises(ValueError, match=r"memory=Full\(\) or\s+memory=BoundarySaving\(\)"):
        prop.register_gradient("vp", standard_imaging(eq), mode="gradient")
    # imaging() runs its own full tape under Ckpt()
    prop.register_gradient("vp", standard_imaging(eq), mode="imaging")
    _, prop = build("cpu", memory=BoundarySaving())
    prop.register_gradient("vp", standard_imaging(eq), mode="gradient")


def test_a_recording_call_refuses_a_strategy_set_after_the_registration():
    eq, prop = build("cpu")
    prop.register_gradient("vp", standard_imaging(eq), mode="gradient")
    prop._backend_impl.memory_strategy = "ckpt"
    vp, wavelet, sources, receivers = _acquisition()
    vp.requires_grad_(True)
    with pytest.raises(ValueError, match=r"memory=Ckpt\(\)"):
        prop(wavelet, sources, receivers, models=[vp])
    with torch.no_grad():                    # nothing to replace: runs
        prop(wavelet, sources, receivers, models=[vp])


@pytest.mark.parametrize("kw", [{"adj": True}, {"return_wavefield": True}],
                         ids=["adj", "return_wavefield"])
def test_a_recording_adjoint_or_snapshot_call_refuses_a_registration(kw):
    """Both ran the standard path and gave autograd's gradient."""
    eq, prop = build("cpu")
    prop.register_gradient("vp", standard_imaging(eq), mode="gradient")
    vp, wavelet, sources, receivers = _acquisition()
    vp.requires_grad_(True)
    with pytest.raises(ValueError, match="register_gradient"):
        prop(wavelet, sources, receivers, models=[vp], **kw)
    with torch.no_grad():
        prop(wavelet, sources, receivers, models=[vp], **kw)


def test_a_call_that_records_no_registered_model_takes_the_standard_path(monkeypatch):
    """The hooked path ran (per-step snapshots, a record that requires grad)
    when nothing was recorded at all."""
    vp, wavelet, sources, receivers = _acquisition()
    _, plain = build("cpu")
    with torch.no_grad():
        ref = plain(wavelet, sources, receivers, models=[vp])
    w_ref = wavelet.clone().requires_grad_(True)
    plain(w_ref, sources, receivers, models=[vp]).square().sum().backward()

    eq, prop = build("cpu")
    prop.register_gradient("vp", standard_imaging(eq), mode="gradient")
    impl = type(prop._backend_impl)
    hooked = []
    real = impl._run_with_hooks
    monkeypatch.setattr(impl, "_run_with_hooks",
                        lambda self, *a, **k: hooked.append(1) or real(self, *a, **k))

    out = prop(wavelet, sources, receivers, models=[vp])        # grad on, no leaf
    assert not out.requires_grad
    assert torch.equal(out, ref)
    with torch.no_grad():
        out = prop(wavelet, sources, receivers, models=[vp.clone().requires_grad_(True)])
    assert not out.requires_grad
    w = wavelet.clone().requires_grad_(True)                    # an unregistered leaf
    prop(w, sources, receivers, models=[vp]).square().sum().backward()
    assert torch.equal(w.grad, w_ref.grad)
    assert not hooked


def _zero(fwd, adj, m, dt, h):
    return torch.zeros_like(next(iter(fwd.values())))


@pytest.mark.parametrize("memory", [Full, BoundarySaving], ids=["full", "boundary"])
@pytest.mark.parametrize("equation,source_type,receiver_type,values", [
    (Acoustic1st, ["p"], ["p"], (2000.0, 1000.0)),
    (Elastic, ["sxx", "szz"], ["vz"], (2500.0, 1400.0, 2000.0)),
], ids=["acoustic1st", "elastic_two_source_fields"])
def test_the_hooked_path_keeps_the_rest_of_autograd(equation, source_type,
                                                    receiver_type, values, memory):
    """With vp registered, rho / vs and the wavelet had no gradient, and the
    record injected the source into ``source_type[0]`` alone: the Elastic
    one with ``['sxx', 'szz']`` differed from the standard record by as much
    as the record itself.  Under boundary saving the backward leaves out the
    runtime models only vp reaches (Elastic's vp, not its Lame parameters,
    which vs and rho reach too)."""
    shape, nt, dt = (32, 40), 64, 0.001
    t = np.arange(nt) * dt - 0.04
    a = (np.pi * 15 * t) ** 2
    wav = torch.tensor(((1 - 2 * a) * np.exp(-a)).astype(np.float32))
    src = torch.tensor([[20, 8]])
    rx = torch.arange(2, 38, 6)
    rec = torch.stack([rx, torch.full_like(rx, 2)], -1)[None]
    runs = []
    for registered in (False, True):
        eq = equation(spatial_order=4, device="cpu", backend="torch")
        prop = PropTorch(eq, impl="eager", shape=shape, dev="cpu", dh=10.0, dt=dt,
                         abcn=20, nt=nt, memory=memory(), use_compile=False,
                         source_type=source_type, receiver_type=receiver_type)
        if registered:
            prop.register_gradient("vp", _zero, mode="gradient")
        ms = [torch.full(shape, v, requires_grad=True) for v in values]
        w = wav.clone().requires_grad_(True)
        out = prop(w, src, rec, models=ms)
        out.square().sum().backward()
        runs.append((out.detach(), [m.grad for m in ms], w.grad))
    (r0, g0, w0), (r1, g1, w1) = runs
    assert _rel(r1, r0) < 1e-6
    assert torch.count_nonzero(g1[0]) == 0               # the registration applies
    for name, a_, b_ in zip(prop.model_names[1:], g1[1:], g0[1:]):
        assert a_ is not None, f"{name} lost its gradient"
        assert _rel(a_, b_) < 1e-6, name
    assert w1 is not None, "the wavelet lost its gradient"
    assert _rel(w1, w0) < 1e-6


def test_imaging_under_no_grad():
    eq, prop = build("cpu")
    prop.register_gradient("vp", lambda fwd, adj, m, dt, h: fwd["h1"] * adj["h1"],
                           mode="imaging")
    vp, wavelet, sources, receivers = _acquisition()
    image = prop.imaging(wavelet, sources, receivers, models=[vp])["vp"]
    with torch.no_grad():
        again = prop.imaging(wavelet, sources, receivers, models=[vp])["vp"]
    assert image.abs().max() > 0
    assert torch.equal(again, image)


def _live_tensors():
    gc.collect()
    with warnings.catch_warnings():          # isinstance wakes deprecated lazy attributes
        warnings.simplefilter("ignore")
        return [o for o in gc.get_objects() if isinstance(o, torch.Tensor)]


def _bytes_of_tensors_born_since(before):
    """Bytes of the live tensors that are not in ``before`` (id -> weak
    reference).  What the process held already is left out: in a test session
    that is other tests' tensors, among them the placeholders torch.compile
    keeps for every step it has compiled, which have no memory behind them,
    may have symbolic shapes, and are dropped whenever its caches like."""
    def born_since(o):
        ref = before.get(id(o))
        return ref is None or ref() is not o        # an id is reused once its tensor is gone

    return sum(o.numel() * o.element_size() for o in _live_tensors() if born_since(o))


@pytest.mark.parametrize("case", ["imaging", "gradient", "gradient_without_backward"])
def test_the_full_tape_hooks_free_their_tape(case):
    """Every imaging() call under memory=Full() kept its tape, and so did every
    recorded forward of a gradient-mode registration, backward or not: the
    hooks of register_multi_grad_hook hold the graph nodes they are registered
    on, a cycle the collector cannot see.  AcousticTTI on 161x301 with nt=1300,
    a call: 2.6 GB on MPS, so a 27-shot loop ran out of memory; on CUDA 5 MB
    once the backward has run and the whole tape, 6.9 GB, when none has.
    What is counted is the tensors Python still holds that the calls made:
    each leaked step keeps some (all of its fields when no backward ran to
    release them)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    eq, prop = build(device)
    xcorr = lambda fwd, adj, m, dt, h: fwd["h1"] * adj["h1"]
    prop.register_gradient("vp", xcorr, mode="imaging" if case == "imaging" else "gradient")
    vp, wavelet, sources, receivers = _acquisition(device)

    def call():
        if case == "imaging":
            assert prop.imaging(wavelet, sources, receivers, models=[vp])["vp"].abs().max() > 0
            return
        model = vp.clone().requires_grad_(True)
        record = prop(wavelet, sources, receivers, models=[model])
        if case == "gradient":
            record.square().sum().backward()
            assert model.grad.abs().max() > 0

    before = {id(o): weakref.ref(o) for o in _live_tensors()}
    call()
    after_one = _bytes_of_tensors_born_since(before)
    for _ in range(3):
        call()
    assert _bytes_of_tensors_born_since(before) == after_one


def test_two_recorded_forwards_before_their_backwards():
    """Freeing the tape must not cost a graph whose backward has not run yet:
    each of two forwards recorded before either backward gets its own
    gradient."""
    eq, prop = build("cpu")
    prop.register_gradient("vp", standard_imaging(eq), mode="gradient")
    vp, wavelet, sources, receivers = _acquisition()
    other = torch.as_tensor([[[14, 2]]])

    def recorded(src):
        model = vp.clone().requires_grad_(True)
        return model, prop(wavelet, src, receivers, models=[model]).square().sum()

    alone = []
    for src in (sources, other):
        model, loss = recorded(src)
        loss.backward()
        alone.append(model.grad)
    (m0, l0), (m1, l1) = recorded(sources), recorded(other)
    gc.collect()
    l1.backward()
    l0.backward()
    assert _rel(alone[0], alone[1]) > 0.1
    assert torch.equal(m0.grad, alone[0]) and torch.equal(m1.grad, alone[1])


def test_a_second_backward_through_a_retained_graph_raises():
    """The hooks hand the condition its forward snapshots once.  A second
    backward through a retained graph says so; it used to call the condition
    with an empty forward dict (a KeyError in a condition that reads a field)."""
    eq, prop = build("cpu")
    prop.register_gradient("vp", standard_imaging(eq), mode="gradient")
    vp, wavelet, sources, receivers = _acquisition()
    model = vp.clone().requires_grad_(True)
    loss = prop(wavelet, sources, receivers, models=[model]).square().sum()
    loss.backward(retain_graph=True)
    with pytest.raises(RuntimeError, match="second backward"):
        loss.backward()


_RAISE_THEN_EXIT = textwrap.dedent("""
    import sys
    import torch
    from sweep.equations import Acoustic
    from sweep.propagator import Full, PropTorch

    mode = sys.argv[1]
    eq = Acoustic(spatial_order=4, device="cpu", backend="torch")
    prop = PropTorch(eq, shape=(24, 32), abcn=10, dh=10.0, dt=0.001, nt=64, dev="cpu",
                     impl="eager", use_compile=False, memory=Full())

    def fn(forward, adjoint, models, dt, h):
        raise KeyError("raised by the registered condition")

    prop.register_gradient("vp", fn, mode=mode)
    vp = torch.full((24, 32), 2000.0, requires_grad=mode == "gradient")
    wavelet = torch.sin(0.3 * torch.arange(64.0))
    sources = torch.tensor([[[12, 2]]])
    receivers = torch.tensor([[[x, 2] for x in range(0, 32, 4)]])
    try:
        if mode == "imaging":
            prop.imaging(wavelet, sources, receivers, models=[vp])
        else:
            prop(wavelet, sources, receivers, models=[vp]).square().sum().backward()
    except KeyError:
        print("caught")
""")


def test_an_exception_in_the_registered_condition_exits_cleanly():
    """The exception reached the caller, but the backward steps it left queued
    on the CPU kept a NumPy-backed receiver index until the interpreter had
    finalized, and the process aborted at exit (Fatal Python error:
    gilstate_tss_set, exit code 134). One process per mode, run side by side
    on one thread each: a second backward in the same process would release
    the first one's."""
    src = os.path.dirname(os.path.dirname(os.path.abspath(sweep.__file__)))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
               PYTHONPATH=os.pathsep.join(filter(None, [src, os.environ.get("PYTHONPATH")])))
    procs = {mode: subprocess.Popen([sys.executable, "-c", _RAISE_THEN_EXIT, mode], env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
             for mode in ("gradient", "imaging")}
    for mode, proc in procs.items():
        out, err = proc.communicate(timeout=300)
        assert (proc.returncode, out.strip()) == (0, "caught"), (mode, err[-2000:])


# --------------------------------------------------------------------------- #
# memory=BoundarySaving(): the conditions run in the boundary-saving backward.
# --------------------------------------------------------------------------- #
BS_SHAPE, BS_NT, BS_DT, BS_ABCN, BS_INSET = (32, 40), 150, 0.0015, 12, 2
BORN_FIELDS = ["vx", "vz", "svx", "svz"]


def _pair(a, b):
    return lambda fwd, adj, m, dt, h: fwd[a] * adj[b]


def _acoustic_regs(eq):
    return {"vp": (standard_imaging(eq), None)}


def _elastic_regs(eq):
    # the velocities' adjoints include the same step's stress update
    return {"vp": (lambda f, a, m, dt, h: f["vx"] * a["vx"] + f["vz"] * a["vz"] + f["sxx"] * a["szz"],
                   ["vx", "vz", "sxx", "szz"])}


def _born_regs(eq):
    # each of the four adjoints on its own
    return {"dvp": (_pair("vx", "svx"), BORN_FIELDS), "dvs": (_pair("vz", "svz"), BORN_FIELDS),
            "drho": (_pair("svx", "vx"), BORN_FIELDS), "rho": (_pair("svz", "vz"), BORN_FIELDS)}


BS_CASES = {
    "acoustic_swap2nd": (Acoustic, ["h1"], ["h1"], _acoustic_regs),
    "elastic_substep": (Elastic, ["sxx", "szz"], ["vx", "vz"], _elastic_regs),
    "elastic_born_substep": (ElasticBorn, ["sxx", "szz"], ["svx", "svz"], _born_regs),
}


def _bs_models(equation):
    nz, nx = BS_SHAPE
    vp = np.broadcast_to(np.linspace(1800.0, 2400.0, nz, dtype=np.float32)[:, None], BS_SHAPE).copy()
    vp[nz // 3:2 * nz // 3, nx // 4:3 * nx // 4] += 180.0
    rho = np.broadcast_to(np.linspace(1000.0, 1200.0, nz, dtype=np.float32)[:, None], BS_SHAPE).copy()
    if equation is Acoustic:
        return [vp]
    if equation is Elastic:
        return [vp, vp / 1.73, rho]
    d = np.zeros(BS_SHAPE, np.float32)
    d[nz // 2:] = 60.0
    return [vp, vp / 1.73, rho, d, 0.5 * d, 0.2 * d]


def _bs_run(name, memory, mode, eager=None):
    """The registered gradients (all models' gradients) or images of one
    case.  The wavelet's first sample and the residual's last are zero: the
    full-tape hooks skip the steps at which a requested field is not yet in
    the graph (step 0, imaging) or one of their adjoints is None (the last
    step, for a field nothing reads after it), while the boundary-saving
    backward evaluates every step, those adjoints zero; with these two
    samples zero the terms the full tape skips are zero."""
    equation, st, rt, regs = BS_CASES[name]
    eq = equation(spatial_order=4, device="cpu", backend="torch")
    prop = PropTorch(eq, impl="eager", eager_options=eager or EagerOptions(use_compile=False),
                     memory=memory, shape=BS_SHAPE, dev="cpu", dh=10.0, dt=BS_DT,
                     source_type=st, receiver_type=rt, abcn=BS_ABCN, nt=BS_NT, B=1)
    for param, (fn, imaging_type) in regs(eq).items():
        prop.register_gradient(param, fn, mode=mode, imaging_type=imaging_type)
    nz, nx = BS_SHAPE
    src = np.array([[nx // 2, nz // 4]], dtype=np.int32)
    rx = np.arange(2, nx - 2, 3, dtype=np.int32)
    rec = np.stack([rx, np.full(rx.size, 2, np.int32)], -1)[None]
    w = torch.tensor(ricker(BS_NT, BS_DT))
    w[0] = 0.0
    ms = [torch.tensor(a) for a in _bs_models(equation)]
    weights = torch.randn((1, BS_NT, rx.size, len(rt)), generator=torch.Generator().manual_seed(0))
    weights[:, -1] = 0.0
    if mode == "imaging":
        return prop.imaging(w, src, rec, models=ms, adjoint_source=weights)
    ms = [m.requires_grad_(True) for m in ms]
    (prop(w, src, rec, models=ms) * weights).sum().backward()
    return {n: m.grad for n, m in zip(prop.model_names, ms)}


@functools.lru_cache(maxsize=None)
def _full_tape(name, mode):
    """The full-tape reference of a case (shared by the tests below)."""
    return _bs_run(name, Full(), mode)


def _interior_error(ref, got):
    inner = (slice(BS_INSET, -BS_INSET),) * 2
    ref, got = ref.double(), got.double()
    return float((got - ref)[inner].abs().max() / ref.abs().max())


@pytest.mark.parametrize("mode", ["gradient", "imaging"])
@pytest.mark.parametrize("name", list(BS_CASES))
def test_boundary_saving_hooks_match_the_full_tape(name, mode):
    """Under memory=BoundarySaving() the registered conditions are evaluated
    in the backward, on each step's reconstructed state and its adjoint, and
    give the full tape's images and gradients inside the model.  What is
    left is fp32 round-off: 9e-14 of the maximum with the arithmetic in
    float64, up to 4.7e-5 (ElasticBorn drho) in fp32 on one CPU and 7.6e-5
    on another, against the 2e-4 allowed here.  The adjoint of a field
    is that of the step's output tensor: a staggered velocity's includes the
    same step's stress update reading it, which the gradient of the state
    alone left out (Elastic images then 5e-2 off).  The outermost cells next
    to an absorbing face may differ, as the boundary-saving gradient does."""
    full = _full_tape(name, mode)
    bs = _bs_run(name, BoundarySaving(), mode)
    for param, ref in full.items():
        if ref is None:
            continue
        assert bs[param] is not None, param
        err = _interior_error(ref, bs[param])
        assert err < 2e-4, f"{name} {mode} {param}: interior error {err:.2e}"


@requires_compile
@pytest.mark.parametrize("name,mode", [("acoustic_swap2nd", "imaging"), ("elastic_substep", "gradient")])
def test_boundary_saving_hooks_at_steps_per_call(name, mode):
    """The k-step backward (_BoundarySaveSteps) with registered conditions:
    the steps' inputs reconstructed in one compiled call (steps_rev), each
    step then re-run alone for its outputs' adjoints, whatever
    FUSED_BS_BACKWARD says."""
    full = _full_tape(name, mode)
    bs = _bs_run(name, BoundarySaving(), mode,
                 EagerOptions(use_compile=True, compile_backend="aot_eager", steps_per_call=4))
    for param, ref in full.items():
        if ref is not None:
            err = _interior_error(ref, bs[param])
            assert err < 5e-5, f"{name} {mode} {param}: interior error {err:.2e}"


def test_boundary_saving_hooks_keep_no_tape(monkeypatch):
    """Under boundary saving neither the gradient nor imaging() takes the
    full-tape hooked rollout, and fn is called once a step."""
    eq, prop = build("cpu", memory=BoundarySaving())
    impl = type(prop._backend_impl)
    monkeypatch.setattr(impl, "_run_with_hooks", lambda *a, **k: pytest.fail("full tape"))
    calls = []

    def fn(fwd, adj, m, dt, h):
        calls.append(1)
        return fwd["h1"] * adj["h1"]

    vp, wavelet, sources, receivers = _acquisition()
    prop.register_gradient("vp", fn, mode="gradient")
    vp.requires_grad_(True)
    prop(wavelet, sources, receivers, models=[vp]).square().sum().backward()
    assert len(calls) == 120 and vp.grad.abs().max() > 0
    prop.clear_gradients()
    prop.register_gradient("vp", fn, mode="imaging")
    assert prop.imaging(wavelet, sources, receivers, models=[vp])["vp"].abs().max() > 0
    assert len(calls) == 240


def test_boundary_saving_hooks_refuse_a_cpml_memory_field():
    """The reconstruction zeroes the CPML memory: no condition may read it."""
    eq, prop = build("cpu", memory=BoundarySaving())
    prop.register_gradient("vp", lambda f, a, m, dt, h: f["psix"] * a["h1"], mode="imaging",
                           imaging_type=["h1", "psix"])
    vp, wavelet, sources, receivers = _acquisition()
    with pytest.raises(ValueError, match="CPML memory"):
        prop.imaging(wavelet, sources, receivers, models=[vp])


# --------------------------------------------------------------------------- #
# Several shots in one call.
# --------------------------------------------------------------------------- #
MS_SHOTS, MS_NT = 2, 80
MEMORIES = {"full": Full, "boundary_saving": BoundarySaving}


def _ms_acquisition():
    """Shots along the top, the same receivers, a random adjoint source each."""
    nz, nx = BS_SHAPE
    src = np.array([[(i + 1) * nx // (MS_SHOTS + 1), nz // 4] for i in range(MS_SHOTS)], np.int32)
    rx = np.arange(2, nx - 2, 3, dtype=np.int32)
    rec = np.repeat(np.stack([rx, np.full(rx.size, 2, np.int32)], -1)[None], MS_SHOTS, 0)
    weights = torch.randn((MS_SHOTS, MS_NT, rx.size, 1), generator=torch.Generator().manual_seed(1))
    return src, rec, weights


def _ms_run(memory, mode, shots, per_shot=False, fn=None):
    """The registered vp gradient (or image) of ``shots`` (a slice) in one call."""
    eq = Acoustic(spatial_order=4, device="cpu", backend="torch")
    prop = PropTorch(eq, impl="eager", eager_options=EagerOptions(use_compile=False),
                     memory=MEMORIES[memory](), shape=BS_SHAPE, dev="cpu", dh=10.0, dt=BS_DT,
                     abcn=BS_ABCN, nt=MS_NT)
    prop.register_gradient("vp", fn or standard_imaging(eq), mode=mode)
    src, rec, weights = _ms_acquisition()
    vp = torch.tensor(_bs_models(Acoustic)[0])
    if per_shot:
        vp = vp.expand(shots.stop - shots.start, *BS_SHAPE).clone()
    w = torch.tensor(ricker(MS_NT, BS_DT))
    if mode == "imaging":
        return prop.imaging(w, src[shots], rec[shots], models=[vp], adjoint_source=weights[shots])["vp"]
    vp.requires_grad_(True)
    (prop(w, src[shots], rec[shots], models=[vp]) * weights[shots]).sum().backward()
    return vp.grad


@functools.lru_cache(maxsize=None)
def _ms_single(memory, mode, i):
    return _ms_run(memory, mode, slice(i, i + 1))


@pytest.mark.parametrize("mode", ["gradient", "imaging"])
@pytest.mark.parametrize("memory", list(MEMORIES))
def test_several_shots_in_one_call_sum_over_the_shots(memory, mode):
    """A model the shots share gets the sum of their terms, as one shot per
    call does with the gradient accumulating; the per-shot terms used to fail
    to reshape to the model."""
    got = _ms_run(memory, mode, slice(0, MS_SHOTS))
    ref = sum(_ms_single(memory, mode, i) for i in range(MS_SHOTS))
    assert got.shape == BS_SHAPE
    assert _rel(got, ref) < 1e-5


@pytest.mark.parametrize("mode", ["gradient", "imaging"])
@pytest.mark.parametrize("memory", list(MEMORIES))
def test_a_per_shot_model_gets_each_shots_term(memory, mode):
    """A per-shot model (shots, nz, nx) gets each shot's own term; the
    full-tape hooks used to run it without the per-shot layout and fail."""
    got = _ms_run(memory, mode, slice(0, MS_SHOTS), per_shot=True)
    assert got.shape == (MS_SHOTS,) + BS_SHAPE
    for i in range(MS_SHOTS):
        assert _rel(got[i], _ms_single(memory, mode, i)) < 1e-5, i


def test_a_term_summed_over_the_shots_raises():
    """With several shots a term without the shot axis would be added once
    per shot, so it raises; with one shot any term that broadcasts to the
    field is taken, as before.  (Checked on the accumulator itself: an
    exception raised inside a backward leaves the interpreter to crash at
    exit, also on origin/dev, which would fail the run after the tests.)"""
    from sweep.propagator._eager_boundary_saving import _add_image_term
    many = {0: torch.zeros(3, 1, 6, 7)}
    _add_image_term(many, 0, torch.ones(3, 1, 6, 7))
    assert float(many[0].sum()) == 3 * 6 * 7
    for bad in (torch.ones(1, 1, 6, 7), torch.ones(6, 7), torch.ones(3, 1, 6, 8)):
        with pytest.raises(ValueError, match="keeping the shot axis|broadcast"):
            _add_image_term(many, 0, bad)
    one = {0: torch.zeros(1, 1, 6, 7)}
    _add_image_term(one, 0, torch.ones(6, 7))
    _add_image_term(one, 0, 2.0)
    assert one[0].shape == (1, 1, 6, 7) and float(one[0].max()) == 3.0
    with pytest.raises(ValueError, match="broadcast"):
        _add_image_term(one, 0, torch.ones(2, 1, 6, 7))

if __name__ == "__main__":
    main()
