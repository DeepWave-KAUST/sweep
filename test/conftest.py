"""Shared test setup.

Also home to ``requires_binding``: the one place that decides whether a test
needing the compiled extension should skip, run, or FAIL.
"""
import os
import sys
from pathlib import Path

import pytest


def _fp32_reference():
    """The eager backend is the reference the compiled core is compared to.
    On Ampere and newer, torch lets cuDNN run convolutions in TF32 by
    default (10-bit mantissa), which moves eager 3-D forwards by ~1e-4 and
    their gradients by 1e-2..1e-1 relative -- every 3-D c-vs-eager test
    went red on an A100 for that reason alone while passing on an Ada.
    A reference must be FP32: force it for the whole session."""
    try:
        import torch
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    except Exception:  # no torch: nothing to force
        pass


_fp32_reference()


def _no_jax_preallocation():
    """torch and jax share this process. On its first op JAX's GPU client
    takes 75% of the device up front and keeps it, so one jax test early in a
    run (the parity check in test_acoustic_vti_1st) left torch ~7.5 GiB of a
    32 GiB V100 for the rest of the session, and the 3-D elastic c tests after
    it OOMed -- a slightly different set every run, none of them alone. JAX
    reads this when it creates the GPU client, not at import, so setting it
    here is in time as long as no jax op has run yet."""
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"


_no_jax_preallocation()

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
# ...and this directory, so a test module can `from conftest import
# requires_binding`. pytest imports conftest as a plugin, which does not put it
# on the import path for the modules it collects.
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def _require_cuda_env() -> bool:
    """``SWEEP_TEST_REQUIRE_CUDA=1`` turns "no GPU" from a skip into a failure.

    A skip is not a failure, and roughly half this suite is gated on CUDA or on
    a compiled binding, so a run with no GPU prints a green summary over half
    the suite. On a machine that HAS a GPU that is a lie worth catching, which
    is what this switch is for; the bit-exactness gate sets it.
    """
    return os.environ.get("SWEEP_TEST_REQUIRE_CUDA", "").lower() in ("1", "true", "yes", "on")


def binding_status(*symbols):
    """``(ok, reason)`` for the compiled extension and the named symbols.

    Deliberately NOT ``try: import sweep._C; hasattr(...) except Exception``.
    ``sweep._C`` is a lazy shim whose attribute access triggers a JIT compile,
    so that spelling turns a COMPILE FAILURE into a skip: nvcc dies, torch
    raises, the except swallows it, and the tests report green on a build that
    does not exist. ``is_torch_binding_available`` answers from the filesystem
    and the toolchain without compiling anything.
    """
    import torch

    if not torch.cuda.is_available():
        return False, "CUDA device required"
    from sweep import is_torch_binding_available

    if not is_torch_binding_available():
        return False, "compiled sweep._C required (none built, and it cannot be built here)"
    if not symbols:
        return True, ""
    # Past this point the extension exists, so a missing symbol is a STALE or
    # PARTIAL build -- a real problem to report, not a reason to skip.
    from sweep import _C

    missing = [s for s in symbols if not hasattr(_C, s)]
    if missing:
        raise AssertionError(
            f"sweep._C is built but lacks {', '.join(missing)}. That is a stale "
            "or partial build, not a missing capability: rebuild the extension "
            "(delete the TORCH_EXTENSIONS_DIR tree if the sources changed)."
        )
    return True, ""


def requires_binding(*symbols):
    """A ``skipif`` mark for tests that need the compiled extension.

    Three outcomes, deliberately different:

    * the binding is there (with every named symbol) -- the mark does nothing;
    * it is not there -- skip, with a reason that says which part is missing;
    * it is there but a named symbol is not -- raise, because that is a stale
      or partial build rather than a missing capability, and
    * ``SWEEP_TEST_REQUIRE_CUDA=1`` turns the skip into a collection error, so
      a machine that is supposed to have a GPU cannot report green over half
      the suite.
    """
    ok, reason = binding_status(*symbols)          # raises on a stale build
    if ok:
        return pytest.mark.skipif(False, reason="")
    if _require_cuda_env():
        raise RuntimeError(
            f"SWEEP_TEST_REQUIRE_CUDA=1, but {reason}. Unset it to let these "
            "tests skip, or fix the environment."
        )
    return pytest.mark.skipif(True, reason=reason)


def _has_torch_compile():
    try:
        import torch
    except ImportError:
        return False
    return hasattr(torch, "compile")


def _eager_step_compiles():
    try:
        from sweep.propagator._torch_eager import DYNAMO_TOO_OLD
    except ImportError:
        return False
    return _has_torch_compile() and not DYNAMO_TOO_OLD


# PropTorch's eager step compiles from torch 2.6 (DYNAMO_TOO_OLD): before, it
# runs uncompiled, and a test of the compiled step has nothing to test.
requires_compile = pytest.mark.skipif(not _eager_step_compiles(),
                                      reason="PropTorch's eager step compiles from torch 2.6")
# torch < 2.0 has no torch.compile at all (PropSEM's eager step compiles from
# torch 2.0).
requires_torch_compile = pytest.mark.skipif(not _has_torch_compile(), reason="this torch has no torch.compile")


# ``@pytest.mark.slow``: long-run stability gates and the long validations
# against analytic / external references -- the minutes of a full run, guarding
# what an everyday change rarely moves. Skipped unless ``--runslow`` (or
# ``SWEEP_TEST_SLOW=1``); the CI runs them, and so should anything before a
# release or a change to an absorbing layer, a coupling or a long-run path.
def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", default=False,
                     help="also run the tests marked slow")


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "slow: long-run gates and long validations; run with --runslow")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow") or os.environ.get(
            "SWEEP_TEST_SLOW", "").lower() in ("1", "true", "yes", "on"):
        return
    skip = pytest.mark.skip(reason="slow: run with --runslow or SWEEP_TEST_SLOW=1")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


def ricker(nt, dt, fm=10.0, delay=0.06, scale=1.0):
    """The sampled Ricker wavelet the suite uses, in one place.

    Seventeen test modules carried their own copy of this under four different
    signatures -- ``(nt, dt, fm, delay)``, ``(nt, dt, freq, delay)``,
    ``(nt, dt, fm, delay, scale)``, ``(nt, dt, freq, delay, amp)``. Every one of
    them was checked to produce a **bit-identical** array to this body before
    being migrated (three parameter sets each); the ones that were not are still
    local, because they are a different wavelet:

    * ``ricker(t, fm)`` in test_sweep_pytorch / test_elastic_tti_2nd /
      test_elastic_tti_sg3d takes a time ARRAY and uses the
      ``(1 - 0.5 x^2) exp(-0.25 x^2)`` form with ``x = 2*pi*f*t``;
    * ``_ricker(nt, dt, f0)`` in test_visco_acoustic has its own delay rule.

    Do not "simplify" the expression. ``np.arange(nt, dtype=np.float32) * dt``
    promotes to float64 and the cast at the end is what the callers' recorded
    baselines were produced with, so the order of operations is load-bearing.
    """
    import numpy as np

    t = np.arange(nt, dtype=np.float32) * dt - delay
    arg = np.pi * fm * t
    return (scale * (1.0 - 2.0 * arg ** 2) * np.exp(-arg ** 2)).astype(np.float32)


# --------------------------------------------------------------------------- #
# Capturing the raw compiled-call inputs
# --------------------------------------------------------------------------- #
# Ten identical copies of `capture`, plus two each of `capture_backward` and
# `capture_both`, were spread across the suite. They are here once now.
#
# NOT pytest fixtures, deliberately. A fixture's natural shape is
# ``yield cap`` + restore, and these DO NOT RESTORE -- the wrapper stays on the
# propagator for the rest of its life. That is load-bearing for two reasons:
#
#   * ``_c.py`` snapshots backward_func / backward_bs_func / backward_ckpt_func
#     onto the autograd ctx at FORWARD time, so `capture_backward` only works if
#     it is installed before the forward call, and a teardown that ran between
#     forward and backward would put the unwrapped function back;
#   * ``parallel/dd_propagator.py`` does its own save/wrap/restore of the same
#     attributes for its one-time DD capture, so the two nest, and the order
#     they unwind in is not something a fixture should start deciding.
#
# Making them fixtures would therefore be a behaviour change wearing the costume
# of a refactor. Consolidating them as plain functions is not: the bodies are
# closed -- no module globals -- so this is a textual move.


def capture(prop):
    """Wrap the compiled forward so the populated ForwardInput is kept.

    The entry returns nothing: what the core wrote is in the tensors bound on
    ``cap["params"]`` (``record_out``, ``u_allt_out``, ``last_two``).
    """
    cap = {}
    impl = prop._backend_impl
    orig = impl.forward_func

    def wrapper(params):
        orig(params)
        cap["params"] = params

    impl.forward_func = wrapper
    cap["func"] = orig
    return cap


def capture_backward(prop):
    """Wrap every compiled backward so the populated BackwardInput is kept.

    ``Wrapper.apply`` reads the attributes at FORWARD time, so this has to be
    installed before the forward call, not between it and ``.backward()``.
    """
    cap = {}
    impl = prop._backend_impl
    for name in ("backward_func", "backward_bs_func", "backward_ckpt_func"):
        orig = getattr(impl, name, None)
        if orig is None:
            continue

        def make(orig, name):
            def wrapper(params):
                orig(params)
                cap["params"] = params
                cap["func"] = orig
                cap["mode"] = name
            return wrapper

        setattr(impl, name, make(orig, name))
    return cap


def capture_both(prop):
    """Wrap forward_func + backward_bs_func so both raw inputs survive one run
    (the record the public run produced is ``cap["fp"].record_out``)."""
    cap = {}
    impl = prop._backend_impl

    fwd_orig = impl.forward_func

    def fwd_wrapper(params):
        fwd_orig(params)
        cap["fp"] = params
        cap["fwd_func"] = fwd_orig

    impl.forward_func = fwd_wrapper

    bwd_orig = impl.backward_bs_func

    def bwd_wrapper(params):
        bwd_orig(params)
        cap["bp"] = params
        cap["bwd_func"] = bwd_orig

    impl.backward_bs_func = bwd_wrapper
    return cap


@pytest.fixture(autouse=True)
def _propsem_test_defaults(monkeypatch):
    """PropSEM compiles its eager step by default, as PropTorch does. A PropSEM a
    test builds without ``eager_options=`` runs uncompiled here instead: compiling
    every propagator of test/sem would take the CPU CI from minutes to hours. The
    tests of the compiled step pass ``eager_options=EagerOptions(use_compile=True)``
    themselves, and test_sem_eager_options checks the real default. (A conftest in
    test/sem would shadow this module for the ``from conftest import ...`` lines.)"""
    import importlib
    globe_simulate = importlib.import_module("sweep.sem.globe.simulate")   # the module, not the function
    import sweep.sem.prop_base as prop_base
    from sweep.propagator import EagerOptions, Full
    monkeypatch.setattr(prop_base, "_DEFAULT_EAGER_OPTIONS", EagerOptions(use_compile=False))
    # the same for the whole Earth's simulate(impl='eager')
    monkeypatch.setattr(globe_simulate, "_DEFAULT_EAGER_OPTIONS", EagerOptions(use_compile=False))
    # and, as when the SEM tests were written, memory=None is the full tape there
    # (PropSEM's own default is PropTorch's strategy: test_sem_memory_api checks it)
    monkeypatch.setattr(prop_base, "_DEFAULT_MEMORY", Full())
