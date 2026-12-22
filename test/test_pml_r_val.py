"""The C-PML target reflection ``r_val`` is a call argument, ``pml_r_val``.

The damping amplitude is d0 = -(n+1) max_vel ln(r_val) / (2 L). The default
r_val stays 1e-3, so a wide layer is damped no harder in total than a thin one
and its reflection stays near the 1e-3 design value. ``forward(...,
pml_r_val=...)`` sets it; ``suggested_r_val(kind, width)`` gives a value that
follows the width, measured for use with ``max_vel`` = the model's maximum.
"""
from __future__ import annotations

import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from conftest import ricker
from sweep.equations.acoustic import Acoustic
from sweep.equations.elastic import Elastic
from sweep.equations.pml import (PML_R_VAL_DEFAULT, PML_R_VAL_SUGGESTED, set_cpml_profiles_r,
                                 set_cpml_profiles_s, setup_pml, suggested_r_val)
from sweep.propagator.base import PropBase
from sweep.propagator.options import EagerOptions
from sweep.propagator.torch import PropTorch

DH, DT, ORDER = 10.0, 5e-4, 4
IMPLS = ["eager", "c"]
KIND = {Acoustic: "cpmlr", Elastic: "cpmls"}


@pytest.mark.parametrize("kind", ["cpmls", "cpmlr"])
def test_suggested_r_val_interpolates_the_table_and_is_flat_outside(kind):
    widths, logs = PML_R_VAL_SUGGESTED[kind]
    for w, l in zip(widths, logs):
        assert suggested_r_val(kind, w) == pytest.approx(10.0 ** -l, rel=1e-12)
    mid = 0.5 * (widths[0] + widths[1])
    assert np.log10(suggested_r_val(kind, mid)) == pytest.approx(-0.5 * (logs[0] + logs[1]))
    assert suggested_r_val(kind, 1) == suggested_r_val(kind, widths[0])
    assert suggested_r_val(kind, 10 * widths[-1]) == suggested_r_val(kind, widths[-1])


def _profile_args(pml_width, shape):
    ndim = len(shape)
    return dict(pml_width=pml_width, accuracy=ORDER, fd_pad=[ORDER // 2] * (2 * ndim), dt=DT,
                grid_spacing=[DH] * ndim, max_vel=4500.0, dtype=np.float32, pml_freq=25.0,
                shape=shape)


@pytest.mark.parametrize("builder,per_axis", [(set_cpml_profiles_s, 4), (set_cpml_profiles_r, 3)])
@pytest.mark.parametrize("r_val", [None, 1e-8])
def test_profiles_use_r_val_on_every_axis(builder, per_axis, r_val):
    """z has 0 (free surface) and 20 cells, x has 8 and 12. Unset, both axes
    take the default 1e-3 (the value before the argument existed); set, both
    take it."""
    pml_width, shape = [0, 20, 8, 12], (60, 64)
    args = _profile_args(pml_width, shape)
    got = builder(**args) if r_val is None else builder(**args, r_val=r_val)
    expect_r = 0.001 if r_val is None else r_val
    assert PML_R_VAL_DEFAULT == 0.001
    for dim, width in ((0, 20), (1, 12)):
        start = [ORDER // 2 + pml_width[2 * dim],
                 shape[dim] - 1 - ORDER // 2 - pml_width[2 * dim + 1]]
        a, b = setup_pml(pml_width[2 * dim:2 * dim + 2], start, width * DH, DT, shape[dim],
                         4500.0, np.float32, 25.0, r_val=expect_r)
        np.testing.assert_array_equal(got[per_axis * dim].ravel(), a)
        np.testing.assert_array_equal(got[per_axis * dim + 1].ravel(), b)


@pytest.mark.parametrize("r_val", [0.0, 1.0, -1e-3, 2.0])
def test_r_val_outside_zero_one_is_refused(r_val):
    with pytest.raises(ValueError, match="pml_r_val"):
        set_cpml_profiles_s(**_profile_args([10, 10, 10, 10], (40, 40)), r_val=r_val)


def _prop(equation, impl, n, abcn, nt):
    eq = equation(spatial_order=ORDER, device="cpu")
    extra = {} if impl == "c" else {"eager_options": EagerOptions(use_compile=False)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PropTorch(eq, impl=impl, shape=(n, n), dh=DH, dt=DT, nt=nt, abcn=abcn,
                         dev="cpu", **extra)


def _ring(n, off):
    lo, hi = 2, n - 3
    pts = [(i, lo) for i in range(lo, hi + 1, 3)] + [(i, hi) for i in range(lo, hi + 1, 3)]
    pts += [(lo, j) for j in range(lo + 3, hi - 2, 3)] + [(hi, j) for j in range(lo + 3, hi - 2, 3)]
    return np.array([[[x + off, z + off] for x, z in pts]], np.int64)


def _record(equation, impl, v, n, off, abcn, nt, **call):
    prop = _prop(equation, impl, n, abcn, nt)
    models = {"vp": v, "vs": v / 1.8, "rho": 2000.0}
    ms = [torch.full((n, n), models[name]) for name in prop.equation.models]
    src = np.array([[[off + 20, off + 20]]], np.int64)  # centre of the 40 x 40 window
    with torch.no_grad():
        return prop(torch.tensor(ricker(nt, DT, fm=10.0, delay=0.12), dtype=torch.float32),
                    src, _ring(40, off), models=ms, **call).double()


@pytest.mark.parametrize("impl", IMPLS)
def test_unset_and_explicit_default_give_the_same_record(impl):
    """Leaving pml_r_val out is the r_val=1e-3 the profiles always had."""
    a = _record(Acoustic, impl, 2500.0, 40, 0, 10, 200)
    b = _record(Acoustic, impl, 2500.0, 40, 0, 10, 200, pml_r_val=1e-3)
    assert torch.equal(a, b)


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("equation", [Acoustic, Elastic])
def test_suggested_r_val_absorbs_a_wide_layer_better(equation, impl):
    """40 x 40 cells, 20-cell PML, 4500 m/s medium, max_vel = 4500 (the model
    maximum): the suggested r_val reflects at most a fifth of what the default
    1e-3 does.  The record runs three crossings of the grid, long enough for
    the wave that went through the layer to come back off its outer wall (what
    r_val controls); the reference is the same grid grown by E cells per side."""
    v, n = 4500.0, 40
    nt = int(round((3 * n * DH / v + 0.15) / DT))
    E = int(np.ceil((v * nt * DT + n * DH / 2) / (2 * DH))) + 10
    ref = _record(equation, impl, v, n + 2 * E, E, 10, nt, max_vel=v)
    refl = {}
    suggested = {"pml_r_val": suggested_r_val(KIND[equation], 20)}
    for label, call in (("default", {}), ("suggested", suggested)):
        d = _record(equation, impl, v, n, 0, 20, nt, max_vel=v, **call)
        refl[label] = float((d - ref).norm() / ref.norm())
    assert refl["suggested"] < 0.2 * refl["default"], refl


@pytest.mark.parametrize("impl", IMPLS)
def test_a_new_r_val_rebuilds_the_cached_profiles(impl):
    """The profile cache key carries pml_r_val: alternating values on one
    propagator gives each value's own record, every time."""
    prop = _prop(Acoustic, impl, 40, 10, 200)
    ms = [torch.full((40, 40), 2500.0)]
    src = np.array([[[20, 20]]], np.int64)
    w = torch.tensor(ricker(200, DT, fm=10.0, delay=0.12), dtype=torch.float32)
    run = lambda **k: prop(w, src, _ring(40, 0), models=ms, max_vel=4500.0, **k).clone()  # noqa: E731
    with torch.no_grad():
        a, b, a2, b2 = run(), run(pml_r_val=1e-8), run(), run(pml_r_val=1e-8)
    assert not torch.equal(a, b)
    assert torch.equal(a, a2) and torch.equal(b, b2)


def test_spml_refuses_pml_r_val():
    """The split PML has its own fixed coefficient; a pml_r_val there would be
    ignored, so init_abc refuses it before touching anything else.  (An 'spml'
    propagator cannot currently be built with any source field, so the check
    runs init_abc on a stand-in carrying only what it reads first.)"""
    stand_in = SimpleNamespace(_INIT_ABC_KEYS=PropBase._INIT_ABC_KEYS, pml_type="spml")
    with pytest.raises(ValueError, match="spml"):
        PropBase.init_abc(stand_in, pml_r_val=1e-3)
