"""ViscoAcoustic on ``impl='c'`` -- the CUDA core and the host (CPU) core,
every test once per device (the ``DEV`` fixture below; eager on the same
device) -- forward + gradients vs the eager reference, per-edge free surfaces
included, across full / ckpt / recursive checkpoint memory modes.

Geometry DISCRIMINATES (central source, receiver grid over the physical
interior, long NT — see test_free_surface_per_edge_cuda.py for why), and the
models are heterogeneous in BOTH vp and Q (uniform models mask gradient
defects).

The closed-box config (all 4 faces free, no PML anywhere) isolates the
stencil + FFT damping from the pre-existing eager-vs-c PML-region divergence:
there c must match eager to ~1e-5, while PML configs sit at the same ~2e-3
level as plain Acoustic.

``omega`` is a real model parameter ((vp/omega)^(2*gamma) anchors the power
law); its gradient is compared like every other model gradient.
"""
import numpy as np
import pytest
import torch

from sweep.equations import ViscoAcoustic
from sweep.propagator.torch import PropTorch
from sweep.propagator.options import (
    CUDAOptions, MemoryOptions, BoundaryOptions, CkptOptions,
)
from sweep.signal import ricker



def _host_core():
    import os
    if os.environ.get("SWEEP_TEST_HOST_CORE", "1").lower() in ("0", "false", "no", "off"):
        return False
    from sweep.backend.c import hostcore
    return hostcore.available()


DEVICES = [pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")),
           pytest.param("cpu", marks=pytest.mark.skipif(not _host_core(), reason="no host (CPU) core at hand"))]
DEV = "cuda"


@pytest.fixture(params=DEVICES, autouse=True)
def _device(request):
    """Every test runs on each device; the helpers read the module's DEV."""
    global DEV
    DEV = request.param
    yield DEV
    DEV = "cuda"


def _cpu_runs(case, keep):
    """The host core runs the CUDA core's kernels, so on the CPU (where eager,
    the reference, costs 3-4x the compiled run) one case per code path is
    enough: ``keep`` lists the cases the CPU runs; CUDA runs the whole matrix."""
    if DEV == "cpu" and case not in keep:
        pytest.skip("the CPU runs a representative subset of this matrix (CI time); CUDA runs all of it")
NZ, NX, DH, DT, NT, SO, ABCN = 64, 64, 8.0, 1.0e-3, 450, 4, 16
PHYS = NZ - 2 * (ABCN + SO)
F0 = 10.0


def _wav():
    t = np.arange(NT, dtype=np.float32) * DT - 0.05
    return torch.tensor((1e3 * ricker(t, f=F0)).astype(np.float32), device=DEV)


def _src_rec():
    src = np.array([[PHYS // 2, PHYS // 2]], dtype=np.int64)
    g = np.arange(2, PHYS - 1, 4, dtype=np.int64)
    rx, rz = np.meshgrid(g, g, indexing="xy")
    rec = np.stack([rx.ravel(), rz.ravel()], -1)[None]
    return src, rec


def _models(req=False):
    d = np.linspace(0, 1, NZ, dtype=np.float32)
    vp = np.broadcast_to((2200 + 700 * d)[:, None], (NZ, NX)).astype(np.float32).copy()
    Q = np.broadcast_to((25 + 30 * d)[:, None], (NZ, NX)).astype(np.float32).copy()
    return [torch.tensor(vp, device=DEV, requires_grad=req),
            torch.tensor(Q, device=DEV, requires_grad=req),
            torch.full((NZ, NX), float(2 * np.pi * F0), device=DEV,
                       requires_grad=req)]


def _prop(fs, mode, phase=True, amp=True):
    prop = _build(fs, mode, phase, amp)
    want = "eager" if mode == "eager" else "c"
    assert prop.impl == want, f"impl={want!r} resolved to {prop.impl!r}"   # no silent fallback
    return prop


def _build(fs, mode, phase=True, amp=True):
    eq = ViscoAcoustic(spatial_order=SO, device=DEV, backend="torch",
                       phase_shift=phase, amplitude_damping=amp)
    common = dict(shape=(NZ, NX), free_surface=fs, abcn=ABCN, dh=DH, dt=DT)
    if mode == "eager":
        # use_compile=False: the compiled eager step is the IMPRECISE side —
        # inductor's fused pow/ln backward perturbs the Q-gradient cotangents
        # at ~1e-6, which the ln(vp/omega)-weighted dB2/dQ chain amplifies to
        # ~5e-3 (NCQ).  The plain eager step matches the hand-written CUDA
        # adjoint at ~5e-7, so it is the reference.
        return PropTorch(eq, backend="torch", impl="eager", use_ckpt=False,
                         use_compile=False, **common)
    if mode == "full":
        return PropTorch(eq, backend="torch", impl="c", use_ckpt=False,
                         boundary_saving_config={"enabled": False}, **common)
    if mode == "default":
        return PropTorch(eq, backend="torch", impl="c", **common)
    if mode == "ckpt":
        return PropTorch(eq, backend="torch", impl="c",
                         cuda_options=CUDAOptions(memory=MemoryOptions(
                             strategy="ckpt", ckpt=CkptOptions(mode="chunk", chunks=10))),
                         **common)
    if mode == "rec":
        return PropTorch(eq, backend="torch", impl="c",
                         cuda_options=CUDAOptions(memory=MemoryOptions(
                             strategy="ckpt", ckpt=CkptOptions(mode="recursive", count=8))),
                         **common)
    raise ValueError(mode)


def _rel(a, b):
    a = a.detach().flatten().double(); b = b.detach().flatten().double()
    return ((a - b).norm() / (b.norm() + 1e-30)).item()


def _cos(a, b):
    a = a.detach().flatten().double(); b = b.detach().flatten().double()
    return (torch.dot(a, b) / (a.norm() * b.norm() + 1e-30)).item()


def _record(fs, mode, phase=True, amp=True):
    src, rec = _src_rec()
    return _prop(fs, mode, phase, amp)(_wav(), src, rec,
                                       models=_models(False)).detach()


def _grads(fs, mode, phase=True, amp=True):
    src, rec = _src_rec()
    p = _prop(fs, mode, phase, amp)
    m = _models(True)
    w = _wav().requires_grad_(True)
    (p(w, src, rec, models=m) ** 2).sum().backward()

    def g(x):  # unused params (e.g. omega with amp off) have grad None
        return (x.grad if x.grad is not None else torch.zeros_like(x)).detach().clone()
    return [g(w)] + [g(x) for x in m]


ALL4 = ["top", "bottom", "left", "right"]


@pytest.mark.parametrize("fs,tag", [
    (False, "noFS"), (True, "top"), (["left"], "left"), (ALL4, "all4")])
@pytest.mark.parametrize("phase,amp", [
    (True, True), (True, False), (False, True), (False, False)])
def test_forward_matches_eager(fs, tag, phase, amp):
    # CPU: the closed box (tightest) with both terms, each term alone with PML
    _cpu_runs((tag, phase, amp), {("all4", True, True), ("noFS", False, True), ("left", True, False)})
    e = _record(fs, "eager", phase, amp)
    c = _record(fs, "full", phase, amp)
    tol = 1e-4 if tag == "all4" else 6e-3   # PML band = pre-existing c-vs-eager floor
    assert _rel(c, e) < tol, (tag, phase, amp, _rel(c, e))


def test_forward_discriminates():
    _cpu_runs("eager only", ())   # no compiled core involved
    assert _rel(_record(["left"], "eager"), _record(True, "eager")) > 0.10


@pytest.mark.parametrize("fs,tag", [(True, "top"), (["left"], "left"), (ALL4, "all4")])
def test_gradients_match_eager(fs, tag):
    # CPU: covered by the closed box (test_ncq_closed_box_grads_tight) and the
    # damping-only toggle with PML (test_gradients_match_eager_toggles)
    _cpu_runs(tag, ())
    ge = _grads(fs, "eager")
    gc = _grads(fs, "full")
    # NCQ: the reference frequency omega is a REAL parameter of the
    # constant-Q model ((vp/omega)^(2*gamma)); its gradient is genuine, so it
    # is compared like every other model gradient.
    for name, a, b in zip(["wavelet", "vp", "Q", "omega"], gc, ge[:4]):
        assert _cos(a, b) > 0.9999, (tag, name, _cos(a, b))
        assert _rel(a, b) < 6e-3, (tag, name, _rel(a, b))


@pytest.mark.parametrize("phase,amp", [(True, True), (False, True)])
@pytest.mark.parametrize("mode", ["ckpt", "rec", "default"])
def test_ckpt_modes_match_full(mode, phase, amp):
    # CPU: chunked replay, which also binds the damping's UPREV slot (the
    # schedulers themselves are test_host_core's)
    _cpu_runs((mode, phase, amp), {("ckpt", True, True)})
    gf = _grads(True, "full", phase, amp)
    gm = _grads(True, mode, phase, amp)
    for name, a, b in zip(["wavelet", "vp", "Q", "omega"], gm, gf):
        assert _rel(a, b) < 1e-5, (mode, phase, amp, name, _rel(a, b))


def test_default_strategy_is_full():
    # implicit default must silently fall back to FULL storage (visco has no
    # BS; ckpt stays available as an explicit request)
    p = _prop(True, "default")
    b = p._backend_impl
    assert getattr(b, "use_ckpt", None) is False
    assert not dict(getattr(b, "boundary_saving_config", {})).get("enabled", False)


def test_explicit_boundary_raises():
    eq = ViscoAcoustic(spatial_order=SO, device=DEV, backend="torch")
    with pytest.raises(NotImplementedError):
        PropTorch(eq, backend="torch", impl="c", shape=(NZ, NX),
                  free_surface=True, abcn=ABCN, dh=DH, dt=DT,
                  cuda_options=CUDAOptions(memory=MemoryOptions(
                      strategy="boundary",
                      boundary=BoundaryOptions(storage="gpu"))))


# ``test_rtm_runs_on_full_storage`` removed with the rtm() API itself
# (295858c on this branch): solver.rtm() had no caller left, production RTM
# runs forward+backward with compute_illumination, and no bit-exact gate ever
# covered it.  The same commit deleted acoustic2d_rtm_layered_smoke.py.


# --------------------------------------------------------------------------
# toggle matrix: records + gradients for every (phase_shift, amplitude_damping)
# --------------------------------------------------------------------------
TOGGLES = [(True, True), (True, False), (False, True), (False, False)]


@pytest.mark.parametrize("phase,amp", TOGGLES)
def test_gradients_match_eager_toggles(phase, amp):
    """c-vs-eager gradient consistency for each attenuation-term combo.

    Every combo sits at float32 rounding (~1e-6); 1e-4 leaves room across
    GPUs.  The bound used to be 6e-3, which hid a race in the damping-only
    adjoint (phase off, amp on: up to ~1.5% off, different on every run).

    Physical structure asserted too: with phase AND amp off it degenerates to
    acoustic, so the Q and omega gradients are exactly zero on BOTH backends.
    Otherwise both are compared like vp (omega is a real parameter, module
    docstring)."""
    _cpu_runs((phase, amp), {(False, True)})   # CPU: the damping-only adjoint
    ge = _grads(True, "eager", phase, amp)
    gc = _grads(True, "full", phase, amp)
    for name, a, b in zip(["wavelet", "vp"], gc[:2], ge[:2]):
        assert _cos(a, b) > 0.9999, (phase, amp, name, _cos(a, b))
        assert _rel(a, b) < 1e-4, (phase, amp, name, _rel(a, b))
    if phase or amp:
        for name, a, b in zip(["Q", "omega"], gc[2:4], ge[2:4]):
            assert _cos(a, b) > 0.9999, (phase, amp, name, _cos(a, b))
            assert _rel(a, b) < 1e-4, (phase, amp, name, _rel(a, b))
    else:
        assert ge[2].norm() == 0 and gc[2].norm() == 0      # Q dead
        assert ge[3].norm() == 0 and gc[3].norm() == 0      # omega dead


@pytest.mark.parametrize("phase,amp", TOGGLES)
def test_c_gradients_repeat_bitwise(phase, amp):
    """Two identical impl='c' backward passes give the same bits (the race
    above made the damping-only gradients change from run to run)."""
    _cpu_runs((phase, amp), {(False, True)})
    g1 = _grads(True, "full", phase, amp)
    g2 = _grads(True, "full", phase, amp)
    for name, a, b in zip(["wavelet", "vp", "Q", "omega"], g1, g2):
        assert torch.equal(a, b), (phase, amp, name, _rel(a, b))


def test_toggles_discriminate_on_c():
    """Each toggle must genuinely change the impl='c' record (guards against a
    silently-ignored toggle passing the c-vs-eager comparisons trivially)."""
    r = {t: _record(True, "full", *t) for t in TOGGLES}
    assert _rel(r[(True, True)], r[(False, False)]) > 0.05
    assert _rel(r[(True, False)], r[(False, False)]) > 0.02   # phase alone moves it
    assert _rel(r[(False, True)], r[(False, False)]) > 0.02   # damping alone moves it


def test_toggles_off_matches_acoustic_c():
    """(phase off, amp off) must reproduce Acoustic impl='c' BIT-EXACTLY:
    same CPML kernels, vp_step is the vp tensor itself, no damping launch.
    Mirrors the eager anchor test_both_toggles_off_matches_acoustic."""
    from sweep.equations import Acoustic
    src, rec = _src_rec()
    m = _models(True)

    pv = _prop(True, "full", phase=False, amp=False)
    wv = _wav().requires_grad_(True)
    rv = pv(wv, src, rec, models=m)

    ea = Acoustic(spatial_order=SO, device=DEV, backend="torch")
    pa = PropTorch(ea, backend="torch", impl="c", use_ckpt=False,
                   boundary_saving_config={"enabled": False},
                   shape=(NZ, NX), free_surface=True, abcn=ABCN, dh=DH, dt=DT)
    va = m[0].detach().clone().requires_grad_(True)
    wa = _wav().requires_grad_(True)
    ra = pa(wa, src, rec, models=[va])

    assert torch.equal(rv.detach(), ra.detach())
    (rv ** 2).sum().backward()
    (ra ** 2).sum().backward()
    assert torch.equal(wv.grad, wa.grad)
    assert torch.equal(m[0].grad, va.grad)


def test_ncq_closed_box_grads_tight():
    """The sharp NCQ assertion: with no PML (closed box) the hand-written CUDA
    adjoint must match the UNCOMPILED eager autograd at float precision for
    every gradient including Q (wavelet/vp ~1e-6, Q ~1e-6; the compiled eager
    step would sit ~5e-3 away on Q — see _prop)."""
    ge = _grads(ALL4, "eager")
    gc = _grads(ALL4, "full")
    for name, a, b in zip(["wavelet", "vp", "Q"], gc[:3], ge[:3]):
        assert _cos(a, b) > 0.999999, (name, _cos(a, b))
        assert _rel(a, b) < 5e-5, (name, _rel(a, b))
