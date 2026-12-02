"""A compiler that cannot build the eager step costs speed, not the run.

``EagerOptions.use_compile`` defaults to True, so a plain CPU forward goes
through torch.compile, and Inductor's CPU backend shells out to g++. With g++ 9
(Ubuntu 20.04) it fails on ``-std=c++20`` and the very first forward raised
``InductorError: CppCompileError``. The step now falls back to running
uncompiled, warns once, and returns exactly what ``use_compile=False`` does.
"""
import warnings
from functools import lru_cache

import numpy as np
import pytest
import torch
CppCompileError = pytest.importorskip("torch._inductor.exc").CppCompileError   # torch < 2.0: nothing to fall back from

from sweep.equations import Acoustic
from sweep.propagator import BoundarySaving
from sweep.propagator.options import EagerOptions
from sweep.propagator.torch import PropTorch

DEV = torch.device("cpu")
SHAPE = (40, 48)
ABCN = 10   # not the default 50: the fallback does not depend on it
WAVELET = np.zeros(120, dtype=np.float32)
WAVELET[5] = 1.0
SRC = np.array([[20, 4]])
REC = np.array([[[ix, 4] for ix in range(0, 48, 4)]])


def _compile_that_cannot_build(calls):
    def fake_compile(fn, **kwargs):
        def compiled(*args, **kw):
            calls.append(1)
            raise CppCompileError(["g++"], "g++: error: unrecognized command line option '-std=c++20'")
        return compiled
    return fake_compile


def _run(use_compile, memory=None):
    kw = {} if memory is None else {"memory": memory}
    solver = PropTorch(Acoustic(device=DEV), shape=SHAPE, dh=10.0, dt=1e-3, dev=DEV, impl="eager", abcn=ABCN,
                       eager_options=EagerOptions(use_compile=use_compile), **kw)
    vp = torch.full(SHAPE, 2000.0, requires_grad=True)
    out = solver(WAVELET, SRC, REC, models=[vp])
    out.square().sum().backward()
    return solver, out.detach(), vp.grad


@lru_cache(maxsize=None)
def _reference(boundary_saving, hoist=True):
    """``(record, gradient)`` of the plain uncompiled run every fallback must
    reproduce, per memory mode: deterministic, so one run serves every test.
    ``hoist=False``: the step's time-invariant coefficients computed in place,
    as a rollout that started compiled computes them (``_hoists_invariants``)."""
    import sweep.propagator._torch_eager as TE
    before, TE.HOIST_INVARIANTS = TE.HOIST_INVARIANTS, hoist
    try:
        _, out, grad = _run(False, BoundarySaving() if boundary_saving else None)
    finally:
        TE.HOIST_INVARIANTS = before
    return out, grad


@pytest.fixture
def compiles_on_cpu(monkeypatch):
    """These tests stand in their own torch.compile; on a torch older than 2.6
    the step would not compile at all (DYNAMO_TOO_OLD)."""
    import sweep.propagator._torch_eager as TE
    monkeypatch.setattr(TE, "DYNAMO_TOO_OLD", False)


@pytest.mark.usefixtures("compiles_on_cpu")
@pytest.mark.parametrize("memory", [None, BoundarySaving()], ids=["full", "boundary_saving"])
def test_falls_back_to_the_uncompiled_step(monkeypatch, memory):
    # The rollout started compiled: its coefficients stay computed in place.
    ref_out, ref_grad = _reference(memory is not None, hoist=False)

    calls = []
    monkeypatch.setattr(torch, "compile", _compile_that_cannot_build(calls))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solver, out, grad = _run(True, memory)

    assert calls == [1], "the compiled step is tried once, then never again"
    assert solver.use_compile is False
    fallback = [w for w in caught if "torch.compile could not build" in str(w.message)]
    assert len(fallback) == 1 and issubclass(fallback[0].category, RuntimeWarning)
    assert "CppCompileError" in str(fallback[0].message)
    torch.testing.assert_close(out, ref_out, rtol=0, atol=0)
    torch.testing.assert_close(grad, ref_grad, rtol=0, atol=0)


@pytest.mark.usefixtures("compiles_on_cpu")
def test_an_error_in_the_step_itself_is_not_swallowed(monkeypatch):
    def fake_compile(fn, **kwargs):
        def compiled(*args, **kw):
            raise ValueError("bad model")
        return compiled
    monkeypatch.setattr(torch, "compile", fake_compile)
    with pytest.raises(ValueError, match="bad model"):
        _run(True)


def _compile_never_called(calls):
    def fake_compile(fn, **kwargs):
        calls.append(kwargs)
        return fn
    return fake_compile


@pytest.mark.parametrize("memory", [None, BoundarySaving()], ids=["full", "boundary_saving"])
def test_a_torch_older_than_2_6_runs_uncompiled_and_says_so_once(monkeypatch, memory):
    """Dynamo before torch 2.6 breaks the step's graph at every stencil
    (DYNAMO_TOO_OLD); torch < 2.0 has no torch.compile at all.  There the
    step is uncompiled from construction --
    one step a call whatever steps_per_call asks, hoisted coefficients, the
    records and gradients of use_compile=False -- and says so once, on a flag
    of its own: a PropSEM notice given before does not hide it."""
    import sweep.propagator._torch_eager as TE
    ref_out, ref_grad = _reference(memory is not None)

    calls = []
    monkeypatch.setattr(TE, "DYNAMO_TOO_OLD", True)
    monkeypatch.setattr(TE, "_TOO_OLD_WARNED", False)
    monkeypatch.setattr(TE, "_NO_COMPILE_WARNED", True)        # PropSEM's notice was given
    monkeypatch.setattr(torch, "compile", _compile_never_called(calls))
    kw = {} if memory is None else {"memory": memory}

    def build():
        return PropTorch(Acoustic(device=DEV), shape=SHAPE, dh=10.0, dt=1e-3, dev=DEV, impl="eager",
                         abcn=ABCN, eager_options=EagerOptions(use_compile=True, steps_per_call=4), **kw)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solver = build()
        notices = [w for w in caught if "predates 2.6.0" in str(w.message)]
        assert len(notices) == 1 and issubclass(notices[0].category, RuntimeWarning)
        impl = solver._backend_impl
        assert impl.use_compile is False
        assert impl._resolved_steps_per_call() == 1
        assert impl._hoists_invariants()
        vp = torch.full(SHAPE, 2000.0, requires_grad=True)
        out = solver(WAVELET, SRC, REC, models=[vp])
        out.square().sum().backward()
        build()
    assert calls == []
    assert len([w for w in caught if "predates 2.6.0" in str(w.message)]) == 1, \
        "once per process, not per propagator or rollout"
    torch.testing.assert_close(out.detach(), ref_out, rtol=0, atol=0)
    torch.testing.assert_close(vp.grad, ref_grad, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["default", None, "max-autotune"])
def test_torch_23_options_keep_the_mode_and_turn_reuse_off(mode):
    """``_no_buffer_reuse``: the Inductor options PropSEM's compile takes on
    torch 2.3 (sweep._compile, INDUCTOR_23), the mode spelled out."""
    from sweep.propagator._torch_eager import _no_buffer_reuse
    options = _no_buffer_reuse(mode, None)
    assert options.pop("allow_buffer_reuse") is False
    if mode == "max-autotune":
        assert options.get("max_autotune") is True
    else:
        assert options == {}
