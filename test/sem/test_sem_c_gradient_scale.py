"""impl='c' SEM gradients hold at the scales a fixed test set misses.

For months the CUDA core flushed every float32 below FLT_MIN = 1.18e-38 to zero
(``--use_fast_math``) and no test saw it. The impl='c' tests compared with eager float32
by a cosine, at sources of 1e10 to 1e12 picked to keep the fields "O(1)", and the first
version of test_sem_backend_parity, which saw a 60% gradient disagreement at a unit
source, put it down to that source. In SI units a unit source is where the moduli
gradients live (about 1e-33 per pascal) and a larger model lowers them further: the
flush lost 0.4% to 100% of them (``sweep.sem.backward_scale``, ``test_sem_c_denormals``).

Every class PropSEM routes to impl='c' (test_sem_backend_parity.ROUTABLE, read from
``C_SUPPORTED``, so a newly wired class is covered without editing this file) runs on
that file's mesh and models with a unit Ricker and ``sum(d**2)``, and its gradient in
every model is compared with eager float64 by the relative L2 error:

* the wavelet as it is: within ``TOL``;
* the wavelet at 2**50; the model 2**7 times larger (dh and dt times it, f0 over it)
  with the wavelet at 2**-14 and the misfit times 2**40 -- the caller's way back into
  the float32 range: within ``max(4 * eager float32's error, TOL)``. Where the exact
  gradient is out of the float32 range both impls fail alike and the bound follows
  eager; where impl='c' fails alone, the failure is c's.

A difference between the impls that changes with the scale is a bug to find, not an
artefact to scale away.
"""
from __future__ import annotations

import functools

import numpy as np
import pytest
import torch

import sweep.sem as S
from sweep.propagator import EagerOptions
from sweep.sem.prop_c import sem_c_available

import test_sem_backend_parity as P

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and sem_c_available()),
    reason="needs CUDA + the compiled sweep._C SEM binding")

# Relative L2 error of impl='c' (float32) against eager float64, measured on an RTX 6000
# Ada (the test passes on an A100 too): at the unit wavelet at most 1.6e-5
# (BiotVSSEM3DDeformed's rho; the assembly adds atomically, so c is not
# bit-reproducible), at 2**50 at most 1.3e-5, in the large model at most eager float32's
# own error except in the classes of C_ONLY_FAILS.
TOL = 5e-5
STRONG, WEAK, XBIG, MISFIT = 2.0 ** 50, 2.0 ** -14, 2.0 ** 7, 2.0 ** 40

# The displacement imaging kernels of the 3-D elastic classes multiply the quadrature
# weight in after the products of the two fields, so their partial sums sit about 3000
# times below eager's. PropSEM normalises the incoming gradient to [0.5, 1), which puts
# them under FLT_MIN in the large model: c is off by 2.5e-4 (vp) where eager float32 is
# at 3.7e-7. Normalising to 2**20 instead brings c to 3.6e-7 but turns the Biot m
# gradient of the large model into 2e3 times its size (both impls lose it now, 1.0), so
# the fix is still open.
C_ONLY_FAILS = {"ElasticSEM3D": "the displacement imaging kernels underflow (see above)",
                "ElasticSEM3DDeformed": "the displacement imaging kernels underflow (see above)"}

_t = np.arange(P.NT) * P.DT
_arg = (np.pi * P.F0 * (_t - 1.5 / P.F0)) ** 2
# The same samples at every model scale: dt times x and f0 over x leave t * f0 unchanged.
WAVELET = torch.tensor((1 - 2 * _arg) * np.exp(-_arg), dtype=torch.float64)


def _grads(cls, impl, dtype, x=1.0, a=1.0, misfit=1.0):
    """Gradient in every model of ``sum(d**2) * misfit``, the wavelet times ``a``, the
    model ``x`` times larger; divided by ``a**2 * misfit`` (float64, on the CPU)."""
    ndim = 3 if "3D" in cls.__name__ else 2
    shape = P._grid(ndim)
    src, rec = P._acq(ndim, shape)
    kw = dict(eager_options=EagerOptions(use_compile=False)) if impl == "eager" else {}
    prop = S.PropSEM(cls, shape=shape, dh=P.DH * x, dt=P.DT * x, nt=P.NT, n_order=P.NO,
                     free_surface=("top",), abcn=P._ABCN.get(cls, 3) * P.NO,
                     f_dominant=P.F0 / x, dev="cuda", impl=impl, dtype=dtype, **kw)
    models = [m.detach().to(dtype).contiguous().requires_grad_(True)
              for m in P._models(cls, shape, grad=False)]
    rec_out = prop(WAVELET.to("cuda", dtype) * a, src, rec, models=models)
    (rec_out.square().sum() * misfit).backward()
    return {n: m.grad.double().cpu() / (a * a * misfit)
            for n, m in zip(P._model_names(cls), models)}


@functools.lru_cache(maxsize=None)
def _reference(cls, x):
    """Eager float64 at the unit wavelet: the reference at every wavelet and misfit
    scale (a power of two scales its gradient exactly in float64)."""
    return _grads(cls, "eager", torch.float64, x)


def _rel(a, b):
    return float((a - b).norm() / b.norm()) if float(b.norm()) > 0 else float(a.norm() > 0)


def _errors(cls, impl, x=1.0, a=1.0, misfit=1.0):
    ref = _reference(cls, x)
    got = _grads(cls, impl, torch.float32, x, a, misfit)
    return {n: _rel(got[n], ref[n]) for n in ref}


def _assert_within(c, e=None):
    bound = {n: max(4 * e[n], TOL) if e else TOL for n in c}
    bad = {n: f"{c[n]:.1e} > {bound[n]:.1e}" for n in c if not c[n] <= bound[n]}
    assert not bad, (f"impl='c' against eager float64: {bad}; all c {_fmt(c)}"
                     + (f", eager float32 {_fmt(e)}" if e else ""))


def _fmt(d):
    return "{" + ", ".join(f"{n} {v:.1e}" for n, v in d.items()) + "}"


@pytest.mark.parametrize("cls", P.ROUTABLE, ids=P.IDS)
def test_unit_wavelet(cls):
    _assert_within(_errors(cls, "c"))


@pytest.mark.parametrize("cls", P.ROUTABLE, ids=P.IDS)
def test_strong_wavelet(cls):
    _assert_within(_errors(cls, "c", a=STRONG), _errors(cls, "eager", a=STRONG))


@pytest.mark.parametrize("cls", [pytest.param(c, marks=pytest.mark.xfail(
    c.__name__ in C_ONLY_FAILS, reason=C_ONLY_FAILS.get(c.__name__, ""), strict=True))
    for c in P.ROUTABLE], ids=P.IDS)
def test_large_model_weak_wavelet(cls):
    kw = dict(x=XBIG, a=WEAK, misfit=MISFIT)
    _assert_within(_errors(cls, "c", **kw), _errors(cls, "eager", **kw))
