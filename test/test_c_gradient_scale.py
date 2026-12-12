"""impl='c' FD gradients scale with the wavelet as eager's do.

The FD side of test/sem/test_sem_c_gradient_scale.py (see its docstring for why: the
CUDA core flushed float32 below FLT_MIN to zero for months, and no test was run at the
scales where it mattered). Eager FD runs in float32 only, so each impl is held to itself:
the propagators are linear in the wavelet, a power of two scales a float exactly, and
the gradient of ``sum(d**2)`` with the wavelet times ``a`` is ``a**2`` times the one at
the unit wavelet, unless something falls below FLT_MIN or above FLT_MAX. For every FD
equation registered with a C path (``C_NAME``; read from the registry, so a newly wired
equation is covered without editing this file), at ``a`` = 2**-30 and at the largest
power in ``STRONG`` at which eager's gradients are all finite, impl='c' may move by at
most ``max(4 * eager's move, TOL)`` per model (relative L2). Where eager moves too -- the
exact gradient out of the float32 range, or the qP classes, whose S_n turns with the
direction of the field's own gradient and so is not homogeneous in the wavelet in
float32 -- the bound follows eager.

Born classes hold their background fixed (impl='c' refuses its gradient) and take the
gradient of the perturbation; ViscoAcoustic holds its reference frequency.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from conftest import requires_binding
from gradient_cases import model_arrays
from sweep.equations import get_equation, list_equations
from sweep.propagator import Full
from sweep.propagator.options import EagerOptions
from sweep.propagator.torch import PropTorch

# Measured on an A100 (measure_fd_scale_ladder.py), memory=Full(), apart from the cells
# below: at 2**-30 impl='c' moved at most 1.5 times eager's move (DASZhao vs, 0.47
# against 0.31), at the strong wavelet at most 1.9 times (AcousticTTIBorn at 2**32,
# 8.8e-5 against 4.6e-5) and at most 3.3e-5 where eager moved less than 1e-5
# (AcousticTTI vp at 2**26). On the core that flushed below FLT_MIN nine equations moved
# by 1.0 at 2**-30.
FACTOR, TOL = 4.0, 5e-5
WEAK = -30
# With these models (SI impedances of 4.6e6) eager's gradients overflow below 2**50 in
# several equations (from 2**32 in the qP ones); impl='c' has to keep up with eager as
# far as eager stays in range.
STRONG = (50, 44, 38, 32, 26, 20)
# Cells where impl='c' is known to fail, "weak" or "strong" and the model; each must
# still fail, so that its entry goes when it is fixed.
# * AcousticTTI strong/epsilon, delta and theta: at 2**26 they move by 4.5e-4, 2.3e-3 and
#   2.1e-3, eager's by 3.0e-5, 1.8e-4 and 1.6e-4. One draw, not a fault found in
#   impl='c': S_n and its derivatives follow the direction of grad p, which turns
#   abruptly where grad p nearly vanishes, and these gradients move with the wavelet's
#   scale in eager too. Over 15 source positions (A100) impl='c''s move is a median 1.0
#   to 1.2 times eager's per model and from 0.04 to 15 times it, and eager's own move
#   spans a factor of 100 to 160. Correctly rounded divisions in the qP kernels brought
#   this position to 1.2 to 2.0 times eager's but made the move smaller at only 7 of the
#   15 positions in vp, epsilon and delta (11 in theta), for 15% to 70% more step time.
KNOWN_C_ONLY = {"AcousticTTI": {"strong/epsilon", "strong/delta", "strong/theta"}}
# AcousticVTI's moves are draws of the same kind, 3.3 to 3.7 times eager's at 2**26 on
# this setup: these cells may pass or fail.
NEAR_BOUND = {"AcousticVTI": {"strong/vp", "strong/epsilon", "strong/delta"}}
DH, DT, NT, F0, DELAY, ABCN = 10.0, 1e-3, 160, 15.0, 0.08, 10
SHAPE2, SHAPE3 = (64, 72), (28, 26, 30)
# Values for the models model_arrays has no recipe for (they need only be plausible).
EXTRA = {"Q": 60.0, "omega": 2 * np.pi * 10.0, "Qp": 100.0, "Qs": 50.0, "Rp_x": 0.0,
         "Rp_z": 0.01, "Rs_x": 0.0, "Rs_z": 0.01, "dvp": 40.0, "dvs": 20.0, "drho": 30.0}
PERTURBATION = {"mp", "dvp", "dvs", "drho"}
HELD = {"omega"}

C_EQUATIONS = [n for n in list_equations("fd") if getattr(get_equation(n), "C_NAME", None)]


def _ricker():
    t = np.arange(NT, dtype=np.float64) * DT - DELAY
    arg = (np.pi * F0 * t) ** 2
    return torch.tensor(((1 - 2 * arg) * np.exp(-arg)).astype(np.float32), device="cuda")


def _setup(name, impl):
    eq = get_equation(name)(spatial_order=4, device="cuda", backend="torch")
    shape = SHAPE2 if eq.ndim == 2 else SHAPE3
    kw = dict(eager_options=EagerOptions(use_compile=False)) if impl == "eager" else {}
    prop = PropTorch(eq, shape=shape, dh=DH, dt=DT, nt=NT, abcn=ABCN, dev="cuda", impl=impl,
                     memory=Full(), **kw)
    assert prop.impl == impl
    names = list(eq.models)
    known = model_arrays([n for n in names if n not in EXTRA], shape)
    arrays = [np.full(shape, EXTRA[n], np.float32) if n in EXTRA else known.pop(0) for n in names]
    born = any(n in PERTURBATION for n in names)
    grad = [(n in PERTURBATION) if born else n not in HELD for n in names]
    if eq.ndim == 2:
        src = np.array([[shape[1] // 2, 20]], np.int32)
        rec = np.array([[[ix, 14] for ix in range(10, shape[1] - 10, 4)]], np.int32)
    else:
        src = np.array([[shape[2] // 2, shape[1] // 2, 10]], np.int32)
        rec = np.array([[[ix, shape[1] // 2, 7] for ix in range(6, shape[2] - 6, 3)]], np.int32)
    return prop, names, arrays, grad, src, rec


class _Gradients:
    """One impl's gradients of ``sum(d**2)`` against those at the unit wavelet."""

    def __init__(self, name, impl):
        self.impl = impl
        self.prop, self.names, self.arrays, self.grad, self.src, self.rec = _setup(name, impl)
        self.wavelet = _ricker()
        self.unit = self._at(1.0)
        assert all(float(g.norm()) > 0 for g in self.unit.values()), f"{impl}: a zero gradient at the unit wavelet"

    def _at(self, a):
        models = [torch.tensor(m, device="cuda", requires_grad=g) for m, g in zip(self.arrays, self.grad)]
        self.prop(self.wavelet * a, self.src, self.rec, models=models).square().sum().backward()
        return {n: m.grad.double().cpu() / (a * a) for n, m, g in zip(self.names, models, self.grad) if g}

    def moves(self, k):
        """Per model, rel(g(2**k) / 4**k, g(1))."""
        return {n: float((g - self.unit[n]).norm() / self.unit[n].norm()) for n, g in self._at(2.0 ** k).items()}


def _cells(name):
    """{"weak"|"strong": (k, c's moves, eager's moves)}."""
    c, e = _Gradients(name, "c"), _Gradients(name, "eager")
    cells = {"weak": (WEAK, c.moves(WEAK), e.moves(WEAK))}
    for k in STRONG:
        em = e.moves(k)
        if all(math.isfinite(v) for v in em.values()):
            cells["strong"] = (k, c.moves(k), em)
            break
    assert "strong" in cells, f"eager's gradients are not finite even at 2**{STRONG[-1]}"
    return cells


@requires_binding()
@pytest.mark.parametrize("name", C_EQUATIONS)
def test_c_gradient_scales_with_the_wavelet(name):
    bad = {f"{cell}/{n}": f"2**{k}: c {cm[n]:.1e}, eager {em[n]:.1e}"
           for cell, (k, cm, em) in _cells(name).items() for n in cm
           if not cm[n] <= max(FACTOR * em[n], TOL)}
    known = KNOWN_C_ONLY.get(name, set())
    unexpected = {k: v for k, v in bad.items() if k not in known | NEAR_BOUND.get(name, set())}
    assert not unexpected, f"impl='c' moves with the wavelet's scale where eager does not: {unexpected}"
    fixed = known - set(bad)
    assert not fixed, f"{sorted(fixed)} pass now: take them out of KNOWN_C_ONLY"
