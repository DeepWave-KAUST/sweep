"""Every deprecated gradient-memory entry point warns, and still does its job.

Three properties per entry point:

* the old spelling emits ONE ``DeprecationWarning`` that names the current
  spelling and is attributed to the caller's line (not to a line inside the
  package, which is what a fixed ``stacklevel`` gives once the internal call
  chain changes depth);
* the current spelling is silent;
* both spellings compute the same gradient.

``test_memory_legacy_spellings.py`` pins which constructor spellings are still
READ; this file is about the warning itself and about the entry points that
file does not build (``use_ckpt=``, the per-call keywords of ``forward()``, the
old package name).
"""
from __future__ import annotations

import subprocess
import sys
import warnings

import numpy as np
import pytest
import torch

import sweep.core.arguments as _args
from sweep.equations.acoustic import Acoustic
from sweep.propagator.options import (
    BoundaryOptions,
    BoundarySaving,
    Ckpt,
    CkptOptions,
    EagerOptions,
    Full,
    MemoryOptions,
)
from sweep.propagator.torch import PropTorch

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

NZ, NX, NT = 40, 48, 60


@pytest.fixture(autouse=True)
def _reset_warned():
    """The warning fires once per process per spelling; each test starts clean."""
    _args._WARNED_SPELLINGS.clear()
    yield
    _args._WARNED_SPELLINGS.clear()


def _deprecations(fn):
    """Run ``fn`` and return (result, the DeprecationWarnings it emitted)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fn()
    return result, [w for w in caught if issubclass(w.category, DeprecationWarning)]


def _build(impl, device, **kw):
    if impl == "eager":
        kw.setdefault("eager_options", EagerOptions(use_compile=False))
    return PropTorch(Acoustic(spatial_order=4, device=device, backend="torch"),
                     backend="torch", impl=impl, shape=(NZ, NX), device=device,
                     dh=10.0, dt=1e-3, source_type=["p"], receiver_type=["p"],
                     abcn=10, nt=NT, B=1, **kw)


def _gradient(prop, device, **call_kw):
    t = torch.arange(NT, dtype=torch.float32) * 1e-3 - 0.02
    a = (np.pi * 25.0 * t) ** 2
    wavelet = ((1 - 2 * a) * torch.exp(-a)).to(device)
    sources = np.array([[NX // 2, 4]], dtype=np.int64)
    receivers = np.stack([np.arange(4, NX - 4, 4), np.full((NX - 8 + 3) // 4, 6)],
                         axis=-1).astype(np.int64)[None]
    vp = torch.full((NZ, NX), 2000.0, device=device)
    vp[NZ // 2:] = 2500.0
    vp.requires_grad_(True)
    out = prop(wavelet, sources, receivers, models=[vp], **call_kw)
    rec = out[0] if isinstance(out, tuple) else out
    rec.pow(2).sum().backward()
    assert torch.isfinite(vp.grad).all() and vp.grad.abs().max() > 0
    return vp.grad.detach().cpu()


# --------------------------------------------------------------------------- #
# constructor entry points: old spelling, the current one, resolved strategy
# --------------------------------------------------------------------------- #
CONSTRUCTOR = [
    ("use_ckpt=True", dict(use_ckpt=True), dict(memory=Ckpt()), "ckpt", "Ckpt("),
    ("use_ckpt=False", dict(use_ckpt=False), dict(memory=Full()), "full", "Full()"),
    ("boundary_saving_config",
     dict(boundary_saving_config={"enabled": True, "storage": "gpu"}),
     dict(memory=BoundarySaving(storage="gpu")), "boundary", "BoundarySaving("),
    ("MemoryOptions boundary",
     dict(memory=MemoryOptions(strategy="boundary", boundary=BoundaryOptions(storage="gpu"))),
     dict(memory=BoundarySaving(storage="gpu")), "boundary", "BoundarySaving("),
    ("MemoryOptions ckpt",
     dict(memory=MemoryOptions(strategy="ckpt", ckpt=CkptOptions(mode="chunk", chunks=20))),
     dict(memory=Ckpt(mode="chunk", chunks=20)), "ckpt", "Ckpt("),
    ("nested strategy dict",
     dict(memory={"strategy": "ckpt", "ckpt": {"mode": "chunk", "chunks": 20}}),
     dict(memory={"kind": "ckpt", "mode": "chunk", "chunks": 20}), "ckpt", "'kind'"),
    ("loose transfer_interval",
     dict(boundary_saving_config={"enabled": True, "storage": "cpu"}, transfer_interval=4),
     dict(memory=BoundarySaving(storage="cpu", transfer_interval=4)), "boundary",
     "BoundarySaving("),
    ("loose boundary_on_cpu",
     dict(boundary_saving_config={"enabled": True}, boundary_on_cpu=True),
     dict(memory=BoundarySaving(storage="cpu")), "boundary", "BoundarySaving("),
    ("loose use_pinned_memory",
     dict(boundary_saving_config={"enabled": True, "storage": "cpu"}, use_pinned_memory=False),
     dict(memory=BoundarySaving(storage="cpu", pinned_memory=False)), "boundary",
     "BoundarySaving("),
]
_IDS = [c[0] for c in CONSTRUCTOR]


@needs_cuda
@pytest.mark.parametrize("label,old,new,want,names", CONSTRUCTOR, ids=_IDS)
def test_constructor_spelling_warns_once_at_the_call_site(label, old, new, want, names):
    prop, warned = _deprecations(lambda: _build("c", "cuda", **old))
    assert prop.memory_strategy == want
    assert warned, f"{label}: no DeprecationWarning"
    assert any(names in str(w.message) for w in warned), (
        f"{label}: the warning does not name {names!r}: {[str(w.message) for w in warned]}")
    assert all(w.filename == __file__ for w in warned), (
        f"{label}: attributed to {[w.filename for w in warned]}")
    # same entry point again in the same process: silent
    _, again = _deprecations(lambda: _build("c", "cuda", **old))
    assert not again


@needs_cuda
@pytest.mark.parametrize("label,old,new,want,names", CONSTRUCTOR, ids=_IDS)
def test_constructor_current_spelling_is_silent_and_equal(label, old, new, want, names):
    new_prop, warned = _deprecations(lambda: _build("c", "cuda", **new))
    assert not warned, f"the current spelling warned: {[str(w.message) for w in warned]}"
    assert new_prop.memory_strategy == want
    g_new = _gradient(new_prop, "cuda")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        g_old = _gradient(_build("c", "cuda", **old), "cuda")
    assert torch.equal(g_old, g_new)


@pytest.mark.parametrize("flag,memory,want", [
    (True, Ckpt(), "ckpt"), (False, Full(), "full")], ids=["True", "False"])
def test_use_ckpt_warns_on_eager_cpu(flag, memory, want):
    """No CUDA needed: the warning belongs to PropTorch, not to a backend."""
    prop, warned = _deprecations(lambda: _build("eager", "cpu", use_ckpt=flag))
    assert prop.memory_strategy == want
    assert len(warned) == 1 and "use_ckpt=" in str(warned[0].message)
    assert "memory=Ckpt(" in str(warned[0].message)
    assert "memory=Full()" in str(warned[0].message)
    assert warned[0].filename == __file__
    new_prop, silent = _deprecations(lambda: _build("eager", "cpu", memory=memory))
    assert not silent and new_prop.memory_strategy == want


@pytest.mark.parametrize("flag,memory", [(True, Ckpt()), (False, Full())],
                         ids=["True", "False"])
def test_use_ckpt_and_memory_give_the_same_eager_gradient(flag, memory):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        g_old = _gradient(_build("eager", "cpu", use_ckpt=flag), "cpu")
    g_new = _gradient(_build("eager", "cpu", memory=memory), "cpu")
    assert torch.equal(g_old, g_new)


def test_use_ckpt_none_and_no_argument_are_silent():
    _, warned = _deprecations(lambda: _build("eager", "cpu", use_ckpt=None))
    assert not warned
    _, warned = _deprecations(lambda: _build("eager", "cpu"))
    assert not warned


def test_use_ckpt_warns_on_propjax():
    pytest.importorskip("jax")
    from sweep.propagator.jax import PropJax

    def build(**kw):
        return PropJax(Acoustic(spatial_order=4, backend="jax"), shape=(NZ, NX),
                       dh=10.0, dt=1e-3, source_type=["p"], receiver_type=["p"],
                       abcn=10, nt=NT, B=1, **kw)

    prop, warned = _deprecations(lambda: build(use_ckpt=False))
    assert prop.memory_strategy == "full"
    assert len(warned) == 1 and "use_ckpt=" in str(warned[0].message)
    assert warned[0].filename == __file__
    prop, silent = _deprecations(lambda: build(memory=Full()))
    assert not silent and prop.memory_strategy == "full"


# --------------------------------------------------------------------------- #
# per-call keywords of forward()
# --------------------------------------------------------------------------- #
CALL = [
    ("transfer_interval", dict(transfer_interval=4),
     BoundarySaving(storage="cpu", transfer_interval=4), "transfer_interval=..."),
    ("boundary_on_cpu", dict(boundary_on_cpu=True),
     BoundarySaving(storage="cpu"), "storage=..."),
    ("use_pinned_memory", dict(use_pinned_memory=False),
     BoundarySaving(storage="cpu", pinned_memory=False), "pinned_memory=..."),
    ("boundary_ring_buffers", dict(boundary_ring_buffers=2),
     BoundarySaving(storage="cpu", ring_buffers=2), "ring_buffers=..."),
    ("boundary_disk_async_read", dict(boundary_disk_async_read=True), None,
     "disk_async_read=..."),
]


@needs_cuda
@pytest.mark.parametrize("key,call_kw,new_memory,names", CALL, ids=[c[0] for c in CALL])
@pytest.mark.parametrize("how", ["call", "forward"])
def test_forward_keyword_warns_once_at_the_call_site(key, call_kw, new_memory, names, how):
    if key == "boundary_disk_async_read":
        import tempfile
        tmp = tempfile.TemporaryDirectory()
        base = BoundarySaving(storage="disk", disk_dir=tmp.name)
    else:
        base = BoundarySaving(storage="gpu" if key == "boundary_on_cpu" else "cpu")
    prop = _build("c", "cuda", memory=base)
    if how == "forward":
        prop_call = prop.forward
    else:
        prop_call = prop

    class _P:
        def __call__(self, *a, **k):
            return prop_call(*a, **k)

    g_old, warned = _deprecations(lambda: _gradient(_P(), "cuda", **call_kw))
    assert len(warned) == 1, [str(w.message) for w in warned]
    msg = str(warned[0].message)
    assert f"{key}=" in msg and f"BoundarySaving({names})" in msg
    assert warned[0].filename == __file__
    _, again = _deprecations(lambda: _gradient(_P(), "cuda", **call_kw))
    assert not again

    if new_memory is not None:
        new_prop = _build("c", "cuda", memory=new_memory)
        g_new, silent = _deprecations(lambda: _gradient(new_prop, "cuda"))
        assert not silent
        assert torch.equal(g_old, g_new)


# --------------------------------------------------------------------------- #
# the old package name
# --------------------------------------------------------------------------- #
def _run(code, *flags):
    return subprocess.run([sys.executable, *flags, "-c", code],
                          capture_output=True, text=True)


def test_importing_the_old_package_name_warns_and_still_works():
    code = ("import warnings\n"
            "with warnings.catch_warnings(record=True) as w:\n"
            "    warnings.simplefilter('always')\n"
            "    import geophyai\n"
            "    import geophyai as again\n"
            "import sweep\n"
            "assert geophyai is sweep\n"
            "d = [x for x in w if issubclass(x.category, DeprecationWarning)\n"
            "     and 'geophyai' in str(x.message)]\n"
            "assert len(d) == 1, d\n"
            "assert \"import 'sweep'\" in str(d[0].message)\n"
            "assert d[0].filename == '<string>', d[0].filename\n"
            "from geophyai.propagator.options import Full\n")
    res = _run(code)
    assert res.returncode == 0, res.stderr


def test_importing_sweep_does_not_warn_about_the_old_name():
    res = _run("import sweep, sweep.propagator", "-W", "error::DeprecationWarning:geophyai")
    assert res.returncode == 0, res.stderr
    res = _run("import sys, sweep; assert 'geophyai' not in sys.modules")
    assert res.returncode == 0, res.stderr
