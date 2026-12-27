"""A compiler that cannot build the SEM step costs speed, not the run.

The compiled step on CPU goes through Inductor, which calls g++ with
``-std=c++20``; g++ 9 (Ubuntu 20.04) rejects it and every compiled step raised
``InductorError: CppCompileError``. As on the FD eager path, the step now runs
uncompiled, warns once, and returns exactly what ``use_compile=False`` does --
for the single-shot loop, boundary saving and the vmapped multi-shot path.
"""
import warnings

import pytest
import torch

CppCompileError = pytest.importorskip("torch._inductor.exc").CppCompileError

import sweep._compile as C
import sweep.propagator._torch_eager as TE
from sweep.propagator import BoundarySaving, EagerOptions
from sweep.sem import PropSEM, AcousticSEM2D

SHAPE, NT = (21, 33), 60
SRC1 = torch.tensor([[16, 2]])
SRC2 = torch.tensor([[10, 2], [22, 2]])
REC = torch.stack([torch.arange(2, 31, 4), torch.full((8,), 2)], 1)[None]


def _wavelet():
    t = torch.arange(NT, dtype=torch.float64) * 1e-3 - 0.04
    a = (torch.pi * 15.0 * t) ** 2
    return (1 - 2 * a) * torch.exp(-a)


def _run(compile, memory=None, sources=SRC1):
    kw = {} if memory is None else {"memory": memory}
    prop = PropSEM(AcousticSEM2D, shape=SHAPE, dh=10.0, dt=1e-3, n_order=4, abcn=8,
                   free_surface=True, f_dominant=15.0, dev="cpu", dtype=torch.float64,
                   impl="eager", eager_options=EagerOptions(use_compile=compile), **kw)
    vp = torch.full(SHAPE, 2000.0, dtype=torch.float64, requires_grad=True)
    rec = REC.expand(sources.shape[0], -1, -1)
    out = prop(_wavelet(), sources, rec, models=[vp])
    out.square().sum().backward()
    return out.detach(), vp.grad


@pytest.fixture(autouse=True)
def one_thread():
    """Bitwise comparisons on CPU: SEM scatters sum in a varying order on several threads."""
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


@pytest.fixture
def compiler_cannot_build(monkeypatch):
    """torch.compile whose compiled function fails the way g++ 9 does; counts the tries."""
    calls = []

    def fake_compile(fn, **kwargs):
        def compiled(*args, **kw):
            calls.append(1)
            raise CppCompileError(["g++"], "g++: error: unrecognized command line option '-std=c++20'")
        return compiled

    monkeypatch.setattr(C, "_FAILED", {})
    monkeypatch.setattr(TE, "INDUCTOR_23", False)   # torch 2.3 would not try on CPU
    monkeypatch.setattr(torch, "compile", fake_compile)
    return calls


@pytest.mark.parametrize("memory, sources", [(None, SRC1), (BoundarySaving(), SRC1), (None, SRC2)],
                         ids=["loop", "boundary_saving", "vmapped"])
def test_falls_back_to_the_uncompiled_step(compiler_cannot_build, memory, sources):
    ref_out, ref_grad = _run(False, memory, sources)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out, grad = _run(True, memory, sources)
        again, grad2 = _run(True, memory, sources)       # a second build skips the attempt
    assert compiler_cannot_build == [1], "the compiled step is tried once per process, then never again"
    msgs = [str(w.message) for w in caught if "torch.compile could not build" in str(w.message)]
    assert len(msgs) == 1 and "torch._inductor.config.cpp.cxx" in msgs[0]
    assert all(issubclass(w.category, RuntimeWarning) for w in caught
               if "torch.compile could not build" in str(w.message))
    for o, g in ((out, grad), (again, grad2)):
        assert torch.equal(o, ref_out) and torch.equal(g, ref_grad)


def test_step_errors_still_propagate(monkeypatch):
    """Only compiler failures fall back: an error of the step itself is the caller's."""
    monkeypatch.setattr(C, "_FAILED", {})
    monkeypatch.setattr(TE, "INDUCTOR_23", False)

    def fake_compile(fn, **kwargs):
        def compiled(*args, **kw):
            raise ValueError("a bug in the step")
        return compiled

    monkeypatch.setattr(torch, "compile", fake_compile)
    with pytest.raises(ValueError, match="a bug in the step"):
        _run(True)


# ---- the guards PropSEM's compile keeps (PropTorch's step needs torch 2.6 instead) ----

def _recording_compile(calls):
    def fake_compile(fn, **kwargs):
        calls.append(kwargs)
        return fn
    return fake_compile


def _step(x):
    return x + 1


def _notices(caught, text):
    return [w for w in caught if text in str(w.message) and issubclass(w.category, RuntimeWarning)]


def test_a_torch_without_compile_runs_uncompiled_and_says_so_once(monkeypatch):
    """torch < 2.0 has no torch.compile at all."""
    monkeypatch.setattr(C, "_FAILED", {})
    monkeypatch.setattr(TE, "_NO_COMPILE_WARNED", False)
    monkeypatch.delattr(torch, "compile")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = C.compile_or_fallback(_step, "cpu", "the step", EagerOptions())
        C.compile_or_fallback(_step, "cpu", "the step", EagerOptions())
    assert out is _step
    assert len(_notices(caught, "has no torch.compile")) == 1, "once per process"


def test_torch_23_runs_uncompiled_on_cpu_and_says_so_once(monkeypatch):
    """torch 2.3's Inductor miscompiles the step on CPU (an assertion, mostly
    while compiling the backward, where no fallback catches it)."""
    calls = []
    monkeypatch.setattr(C, "_FAILED", {})
    monkeypatch.setattr(TE, "INDUCTOR_23", True)
    monkeypatch.setattr(TE, "_NO_COMPILE_WARNED", False)
    monkeypatch.setattr(torch, "compile", _recording_compile(calls))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = C.compile_or_fallback(_step, "cpu", "the step", EagerOptions())
        C.compile_or_fallback(_step, "cpu", "the step", EagerOptions())
    assert out is _step and calls == []
    assert len(_notices(caught, "fixed in torch 2.4")) == 1, "once per process"


def test_torch_23_on_cpu_still_compiles_for_other_backends(monkeypatch):
    calls = []
    monkeypatch.setattr(C, "_FAILED", {})
    monkeypatch.setattr(TE, "INDUCTOR_23", True)
    monkeypatch.setattr(torch, "compile", _recording_compile(calls))
    C.compile_or_fallback(_step, "cpu", "the step", EagerOptions(compile_backend="aot_eager"))
    assert len(calls) == 1 and calls[0]["backend"] == "aot_eager" and "options" not in calls[0]


def test_torch_23_compiles_on_gpu_with_buffer_reuse_off(monkeypatch):
    """Buffer reuse hands a complex result still read through ``.real`` to the
    next FFT (ViscoAcoustic's forward turned NaN); with reuse off the GPU step
    still compiles.  Only the compile's keywords are read: no GPU is needed."""
    calls = []
    monkeypatch.setattr(C, "_FAILED", {})
    monkeypatch.setattr(TE, "INDUCTOR_23", True)
    monkeypatch.setattr(torch, "compile", _recording_compile(calls))
    C.compile_or_fallback(_step, "cuda", "the step", EagerOptions())
    assert len(calls) == 1 and calls[0]["options"] == {"allow_buffer_reuse": False}
    assert "mode" not in calls[0]


def test_mps_kernels_are_kept_within_metals_buffers(monkeypatch):
    """Metal binds 31 buffers to a kernel and Inductor fuses past that unless told; the
    other devices keep the mode. Only the compile's keywords are read: no Mac is needed."""
    config = pytest.importorskip("torch._inductor.config")
    if not hasattr(config, "max_fusion_unique_io_buffers"):
        pytest.skip("this torch's Inductor has no buffer limit")
    calls = []
    monkeypatch.setattr(C, "_FAILED", {})
    monkeypatch.setattr(TE, "INDUCTOR_23", False)
    monkeypatch.setattr(torch, "compile", _recording_compile(calls))
    options = EagerOptions()
    C.compile_or_fallback(_step, "mps", "the step", options)
    C.compile_or_fallback(_step, "cpu", "the step", options)
    mps, cpu = calls
    assert mps["options"]["max_fusion_unique_io_buffers"] < 31 and "mode" not in mps
    assert (TE._mode_options(options.compile_mode, options.compile_dynamic).items()
            <= mps["options"].items()), "the mode's own settings are kept"
    assert "options" not in cpu and cpu["mode"] == options.compile_mode


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
@pytest.mark.parametrize("case", ["attenuation", "gradient"])
def test_globe_step_compiles_on_mps(monkeypatch, case):
    """The two steps Metal refused ("number of constant buffers exceeds maximum supported
    (31)"): the whole Earth with memory variables, and the elastic one's gradient."""
    from sweep.sem.globe import (CMTSolution, GlobeSEM3D, Station, cubed_sphere_mesh, prem_on_mesh,
                                 q_attenuation, simulate, specfem_period_band)
    monkeypatch.setattr(C, "_FAILED", {})
    mesh, region = cubed_sphere_mesh(4, dtype=torch.float32, device="mps")
    fluid = torch.as_tensor(region == 2, device="mps")
    p = prem_on_mesh(mesh)
    att = (q_attenuation(p["qmu"][~fluid], specfem_period_band(4)) if case == "attenuation" else None)
    cmt = CMTSolution("x", 0.0, 60.0, -13.82, -67.25, 647.1,
                      *(1e20 * m for m in (-7.59e27, 7.75e27, -1.6e26, -2.503e28, 4.2e26, -2.48e27)))
    out = []
    for compiled in (False, True):
        mu = p["mu"].clone().requires_grad_(case == "gradient")
        eq = GlobeSEM3D.build(mesh, fluid, p["rho"], p["kappa"], mu, attenuation=att)
        rec = simulate(eq, [cmt], [Station("XX", "A", -13.0, -67.0, 0.0, 0.0)], dt=0.09, nt=30,
                       eager_options=EagerOptions(use_compile=compiled)).seis
        if case == "gradient":
            rec.square().sum().backward()
        out.append((mu.grad if case == "gradient" else rec).detach().cpu().double())
    assert not C._FAILED
    assert float((out[1] - out[0]).norm() / out[0].norm()) < 1e-4


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
@pytest.mark.parametrize("physics", ["elastic", "attenuation", "transverse", "gravity", "rotation", "ocean"])
def test_globe_gradients_with_default_options_on_mps(monkeypatch, physics):
    """The record and every model gradient of the default (compiled) run against the
    uncompiled one. A step may fall back (Inductor 2.11 fails on some of the backwards); one
    that compiles must be right: ``BiotVSSEM3DDeformed``'s was 12% off without an error."""
    from sweep.sem.globe import (CMTSolution, GlobeSEM3D, Station, cubed_sphere_mesh, ocean_load,
                                 prem_on_mesh, prem_ti_on_mesh, q_attenuation, simulate,
                                 specfem_period_band)
    monkeypatch.setattr(C, "_FAILED", {})
    mesh, region = cubed_sphere_mesh(4, dtype=torch.float32, device="mps")
    fluid = torch.as_tensor(region == 2, device="mps")
    ti = physics == "transverse"
    p = (prem_ti_on_mesh if ti else prem_on_mesh)(mesh)
    names = ("rho", "kappa", "mu") + (("kappah", "muh", "eta") if ti else ())
    cmt = CMTSolution("x", 0.0, 60.0, -13.82, -67.25, 647.1,
                      *(1e20 * m for m in (-7.59e27, 7.75e27, -1.6e26, -2.503e28, 4.2e26, -2.48e27)))
    out = []
    for compiled in (False, True):
        m = {k: p[k].clone().requires_grad_() for k in names}
        kw = {"attenuation": lambda: q_attenuation(p["qmu"][~fluid], specfem_period_band(4)),
              "transverse": lambda: {"elements": p["tiso"], **{k: m[k] for k in names[3:]}},
              "gravity": lambda: True, "rotation": lambda: True, "ocean": lambda: ocean_load(mesh)}
        eq = GlobeSEM3D.build(mesh, fluid, *(m[k] for k in names[:3]),
                              **({physics: kw[physics]()} if physics in kw else {}))
        rec = simulate(eq, [cmt], [Station("XX", "A", -13.0, -67.0, 0.0, 0.0)], dt=0.09, nt=30,
                       eager_options=EagerOptions(use_compile=compiled)).seis
        (rec / float(rec.detach().abs().max())).square().sum().backward()
        out.append([t.detach().cpu().double() for t in (rec, *(m[k].grad for k in names))])
    for name, plain, comp in zip(("record", *names), *out):
        assert float(plain.norm()) > 0, name
        assert float((comp - plain).norm() / plain.norm()) < 1e-4, name
