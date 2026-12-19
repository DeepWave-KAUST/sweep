"""A receiver on the top free-surface row (z = 0) recording a field the free
surface holds at zero there is refused, instead of returning an all-zero record.

``WaveEquation.free_surface_zero_fields`` lists those fields per equation. The
first test measures them: with the refusal switched off, every receiver field
of every flat-free-surface equation is recorded on row 0 and must be zero
exactly when it is listed (and not zero when it is not). The acoustic pressure
is the counter-example: it is not zero on row 0, so acoustic receivers and
sources there are accepted.
"""
import warnings

import numpy as np
import pytest
import torch

import sweep.equations as E
from sweep.equations.biot import biot_from_rock
from sweep.propagator.options import EagerOptions, Full
from sweep.propagator.torch import PropTorch

DT, DH, NT = 1e-3, 10.0, 70
SHAPE = {2: (18, 22), 3: (14, 10, 12)}
VALUE = {"vp": 2000.0, "vs": 1150.0, "rho": 2000.0, "z": 4.0e6, "mp": 0.01,
         "Q": 50.0, "omega": 2 * np.pi * 15.0, "Qp": 50.0, "Qs": 30.0,
         "dvp": 20.0, "dvs": 10.0, "drho": 20.0,
         "rx": 0.0, "rz": 0.0, "Rp_x": 0.0, "Rp_z": 0.0, "Rs_x": 0.0, "Rs_z": 0.0}

# every equation with a flat free surface on a regular grid
FS_EQUATIONS = ["Acoustic", "Acoustic3D", "AcousticBorn", "AcousticVRR", "AcousticVRZ",
                "AcousticVRZ3D", "ViscoAcoustic", "Elastic", "Elastic3D", "ViscoElastic",
                "DASMu", "DASMu3D", "ElasticBorn", "ElasticVRR", "Biot", "PseudoelasticP"]
COVERED = [n for n in FS_EQUATIONS if E.get_equation(n).free_surface_zero_fields]


def _eq(name, dev="cpu"):
    return E.get_equation(name)(spatial_order=4, device=dev, backend="torch")


def _models(eq, shape, dev="cpu"):
    name = type(eq).__name__
    if name == "Biot":
        coef = biot_from_rock(k_s=36e9, rho_s=2650.0, k_f=2.25e9, rho_f=1000.0, eta=1e-3,
                              k_d=8e9, mu=6e9, phi=0.25, kappa=1e-13, tortuosity=2.0)
        return [torch.full(shape, float(c), device=dev) for c in coef]
    out = []
    for n in eq.models:
        m = torch.full(shape, VALUE.get(n, 2000.0), device=dev)
        if n in ("vp", "vs"):
            m[shape[0] // 2:] *= 1.15
        if n == "vs" and name == "PseudoelasticP":
            m[:3] = 0.0                       # the class needs water at the surface
        out.append(m)
    return out


def _point(shape, x, z):
    return [x, z] if len(shape) == 2 else [x, shape[1] // 2, z]


def _prop(eq, shape, impl="eager", dev="cpu", **kw):
    if impl == "eager":
        kw["eager_options"] = EagerOptions(use_compile=False)
    return PropTorch(eq, impl=impl, shape=shape, dh=DH, dt=DT, nt=NT, abcn=8, dev=dev,
                     free_surface=True, memory=Full(), **kw)


def _wavelet(dev="cpu"):
    t = np.arange(NT) * DT - 0.03
    a = (np.pi * 25.0 * t) ** 2
    return torch.tensor((1 - 2 * a) * np.exp(-a), dtype=torch.float32, device=dev)


def _run(p, eq, shape, src_z, rec_z, dev="cpu"):
    nx = shape[-1]
    src = np.array([[_point(shape, nx // 2, src_z)]], np.int64)
    rec = np.array([[_point(shape, x, rec_z) for x in range(3, nx - 3, 4)]], np.int64)
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = p(_wavelet(dev), src, rec, models=_models(eq, shape, dev))
    return out[0] if isinstance(out, (tuple, list)) else out


def _receiver_fields(eq):
    return [s.name for s in eq.field_specs if s.supports_receiver]


@pytest.mark.parametrize("name", FS_EQUATIONS)
def test_listed_fields_are_the_ones_zero_on_the_surface_row(name):
    """Measured, with the refusal off: a receiver field is all zeros on row 0
    exactly when ``free_surface_zero_fields`` lists it."""
    eq = _eq(name)
    listed = set(type(eq).free_surface_zero_fields)
    eq.free_surface_zero_fields = ()             # record them anyway
    fields = _receiver_fields(eq)
    assert listed <= set(fields)
    shape = SHAPE[eq.ndim]
    out = _run(_prop(eq, shape, receiver_type=fields), eq, shape, src_z=3, rec_z=0)
    assert out.shape[-1] == len(fields)
    for k, f in enumerate(fields):
        peak = float(out[..., k].abs().max())
        if f in listed:
            assert peak == 0.0, f"{name} {f}: listed as zero on row 0, records {peak:g}"
        else:
            assert peak > 0.0, f"{name} {f}: not listed, but records zeros on row 0"


@pytest.mark.parametrize("name", COVERED)
def test_receiver_of_a_zero_field_on_the_surface_row_is_refused(name):
    eq = _eq(name)
    shape = SHAPE[eq.ndim]
    field = type(eq).free_surface_zero_fields[0]
    p = _prop(eq, shape, receiver_type=[field])
    with pytest.raises(ValueError, match=rf"free-surface row z = 0 and records '{field}'"):
        _run(p, eq, shape, src_z=3, rec_z=0)
    assert float(_run(p, eq, shape, src_z=3, rec_z=1).abs().max()) > 0.0


@pytest.mark.parametrize("name", COVERED)
def test_source_on_the_surface_row_is_accepted(name):
    """Only receivers are refused: a source injected into a listed field on
    row 0 still radiates."""
    eq = _eq(name)
    shape = SHAPE[eq.ndim]
    srcs = [s.name for s in eq.field_specs if s.supports_source]
    field = next((f for f in type(eq).free_surface_zero_fields if f in srcs), srcs[0])
    ok = next(f for f in _receiver_fields(eq) if f not in type(eq).free_surface_zero_fields)
    p = _prop(eq, shape, source_type=[field], receiver_type=[ok])
    assert float(_run(p, eq, shape, src_z=0, rec_z=3).abs().max()) > 0.0


def test_acoustic_pressure_on_the_surface_row_is_accepted():
    """The acoustic pressure is not zero on row 0 (the pressure release zeroes
    the halo above it): source and receivers there run and record."""
    eq = _eq("Acoustic")
    shape = SHAPE[2]
    out = _run(_prop(eq, shape), eq, shape, src_z=0, rec_z=0)
    assert float(out.abs().max()) > 0.0


def test_mixed_fields_and_message():
    """One listed field among several is enough; the message names the point
    and the fields that can be recorded there."""
    eq = _eq("Elastic")
    shape = SHAPE[2]
    p = _prop(eq, shape, receiver_type=["vx", "szz"])
    rec = np.array([[[3, 1], [7, 0], [11, 0]]], np.int64)
    with pytest.raises(ValueError) as err, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p(_wavelet(), np.array([[[10, 3]]]), rec, models=_models(eq, shape))
    msg = str(err.value)
    assert "receiver 1 of shot 0 at (x, z) = (7, 0)" in msg
    assert "2 receivers are on that row" in msg
    assert "(vx, vz, sxx)" in msg


def test_no_free_surface_or_off_grid_is_not_refused():
    eq = _eq("Elastic")
    shape = SHAPE[2]
    p = PropTorch(eq, impl="eager", eager_options=EagerOptions(use_compile=False), shape=shape,
                  dh=DH, dt=DT, nt=NT, abcn=8, dev="cpu", free_surface=False, memory=Full(),
                  receiver_type=["szz"])
    assert float(_run(p, eq, shape, src_z=3, rec_z=0).abs().max()) > 0.0
    # a fractional z in (0, 1) also reads row 1
    p = _prop(eq, shape, receiver_type=["szz"], location_interp="linear")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = p(_wavelet(), np.array([[[10, 3]]]), np.array([[[5.0, 0.5], [9.0, 1.0]]]),
                models=_models(eq, shape))
    assert float(out.abs().max()) > 0.0
    # ... but a point exactly on row 0 is refused on that path too
    with pytest.raises(ValueError, match="free-surface row z = 0"):
        p(_wavelet(), np.array([[[10, 3]]]), np.array([[[5.0, 0.0], [9.5, 1.0]]]),
          models=_models(eq, shape))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="impl='c' needs CUDA")
@pytest.mark.parametrize("name", ["Elastic", "Elastic3D", "ElasticBorn", "ViscoElastic", "DASMu"])
def test_c_refuses_too(name):
    eq = _eq(name, dev="cuda")
    shape = SHAPE[eq.ndim]
    field = type(eq).free_surface_zero_fields[0]
    p = _prop(eq, shape, impl="c", dev="cuda", receiver_type=[field])
    with pytest.raises(ValueError, match="free-surface row z = 0"):
        _run(p, eq, shape, src_z=3, rec_z=0, dev="cuda")
    assert float(_run(p, eq, shape, src_z=3, rec_z=1, dev="cuda").abs().max()) > 0.0


def test_jax_refuses_too():
    pytest.importorskip("jax")
    from sweep.propagator.jax import PropJax
    eq = E.Elastic(spatial_order=4, device="cpu", backend="jax")
    shape = SHAPE[2]
    p = PropJax(eq, shape, receiver_type=["szz"], abcn=8, dh=DH, dt=DT, nt=NT, device="cpu",
                free_surface=True, memory=Full())
    m = [np.full(shape, v, np.float32) for v in (2000.0, 1150.0, 2000.0)]
    with pytest.raises(ValueError, match="free-surface row z = 0"):
        p(np.asarray(_wavelet()), np.array([[[10, 3]]]), np.array([[[5, 0], [9, 1]]]), models=m)
