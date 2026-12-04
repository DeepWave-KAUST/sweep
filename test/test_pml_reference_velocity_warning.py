"""The PML reference velocity is a fixed call-time default, not the model's.

``forward(..., max_vel=...)`` defaults to 4500 m/s whatever the model holds,
and the damping amplitude scales with it. A model well above the default is
therefore absorbed less than the profile was designed for, silently. The
default stays (changing it moves every record), but a call that leaves
``max_vel`` unset on such a model now says so, once per propagator.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

from sweep.equations.acoustic import Acoustic
from sweep.equations.elastic import Elastic
from sweep.propagator.base import PropBase
from sweep.propagator.options import EagerOptions
from sweep.propagator.torch import PropTorch

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SHAPE = (48, 56)
IMPLS = ["eager"] + (["c"] if DEV == "cuda" else [])
LIMIT = PropBase._PML_MAX_VEL_WARN_RATIO * PropBase._PML_DEFAULT_MAX_VEL
MATCH = "default PML reference velocity"


def _build(impl, equation=Acoustic, source_type=("p",), receiver_type=("p",)):
    eq = equation(spatial_order=4, device=DEV, backend="torch")
    extra = {} if impl == "c" else {"eager_options": EagerOptions(use_compile=False)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PropTorch(eq, backend="torch", impl=impl, shape=SHAPE, dev=DEV,
                         dh=10.0, dt=5e-4, source_type=list(source_type),
                         receiver_type=list(receiver_type), abcn=20, nt=20, B=1,
                         **extra)


def _run(prop, *values, requires_grad=False, **kwargs):
    wavelet = torch.zeros(20, device=DEV)
    src = np.array([[[24, 28]]], dtype=np.int64)
    rec = np.array([[[10, 28]]], dtype=np.int64)
    models = [torch.full(SHAPE, float(v), device=DEV, requires_grad=requires_grad)
              for v in values]
    return prop(wavelet, src, rec, models=models, **kwargs)


def _pml_warnings(record):
    return [w for w in record if MATCH in str(w.message)]


def test_threshold_is_the_documented_number():
    assert PropBase._PML_DEFAULT_MAX_VEL == 4500.0
    assert LIMIT == 5625.0


@pytest.mark.parametrize("impl", IMPLS)
def test_fast_model_without_max_vel_warns_once(impl):
    prop = _build(impl)
    with pytest.warns(UserWarning, match=MATCH) as record:
        _run(prop, 6500.0)
    message = str(_pml_warnings(record)[0].message)
    assert "6500" in message and "5625" in message and "max_vel=" in message
    with warnings.catch_warnings(record=True) as again:
        warnings.simplefilter("always")
        _run(prop, 6500.0)
    assert not _pml_warnings(again)


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("vmax", [1500.0, 4500.0, LIMIT])
def test_model_at_or_below_the_threshold_is_silent(impl, vmax):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        _run(_build(impl), vmax)
    assert not _pml_warnings(record)


@pytest.mark.parametrize("impl", IMPLS)
def test_explicit_max_vel_is_silent(impl):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        _run(_build(impl), 6500.0, max_vel=6500.0)
    assert not _pml_warnings(record)


def test_only_velocity_models_are_read():
    """Elastic density 7000 kg/m^3 is not a velocity; vp 3000 m/s is below the
    threshold, so nothing is reported."""
    prop = _build("eager", equation=Elastic, source_type=("sxx", "szz"),
                  receiver_type=("vz",))
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        _run(prop, 3000.0, 1500.0, 7000.0)
    assert not _pml_warnings(record)


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("vmax", [3000.0, 6500.0])
def test_reading_a_model_that_requires_grad_adds_no_warning(impl, vmax):
    """The check reads the model's maximum as a Python float. On a model that
    requires grad (every inversion) that conversion makes PyTorch warn unless
    the tensor is detached first. PyTorch issues that warning once per process,
    so only the first case to run can see it."""
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        _run(_build(impl), vmax, requires_grad=True)
    assert not [w for w in record if "requires_grad=True to a scalar" in str(w.message)]
    assert len(_pml_warnings(record)) == (1 if vmax > LIMIT else 0)
