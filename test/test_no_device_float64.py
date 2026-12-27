"""No float64 on the compute device: what keeps sweep running on Apple MPS.

MPS has no float64, CUDA and the CPU do, so a float64 tensor on the device only
fails on a Mac.  ``device_dtype_guard.NoDeviceFloat64`` makes it fail anywhere.

* The guard's own tests run on ``meta`` tensors, so a CPU-only runner checks
  that it catches each pattern (and leaves CPU float64 alone).
* The equation sweep builds every finite-difference equation on the first GPU
  it finds (CUDA, else MPS) and runs a few eager steps forward and backward
  under the guard.  With no GPU it skips: a CPU run cannot tell device float64
  from host float64.
"""
import numpy as np
import pytest
import torch

from conftest import ricker
from device_dtype_guard import DeviceFloat64Error, NoDeviceFloat64
from sweep.equations import get_equation, list_equations
from sweep.propagator.options import EagerOptions
from sweep.propagator.torch import PropTorch
from sweep.propagator.options import Full


# --------------------------------------------------------------------------- #
# the guard itself (meta device: runs anywhere)
# --------------------------------------------------------------------------- #
# Made outside the guard: a binary op must be caught by its float64 OUTPUT.
# (torch.tensor(..., device="meta") skips the dispatcher on some torch
# versions, so it cannot stand in for a device float64 operand.)
_META_F64 = torch.zeros(3, device="meta", dtype=torch.float64)


@pytest.mark.parametrize("make", [
    lambda: torch.zeros(3, device="meta", dtype=torch.float64),           # factory on the device
    lambda: torch.arange(4, device="meta", dtype=torch.float64),
    lambda: torch.zeros(3, device="meta").double(),                       # cast on the device
    lambda: torch.zeros(3, device="meta").to(torch.float64),
    lambda: torch.zeros(3, device="meta").to("cpu", torch.float64),       # cast on the device, THEN move
    lambda: torch.zeros(3, dtype=torch.float64).to("meta"),               # move float64 to the device
    lambda: torch.zeros(3, device="meta") * _META_F64,                   # float32 x float64 -> float64
], ids=["zeros", "arange", "double", "to_dtype", "to_cpu_and_dtype", "move_f64", "binary_op"])
def test_guard_catches(make):
    with NoDeviceFloat64(), pytest.raises(DeviceFloat64Error, match="float64"):
        make()


def test_guard_allows_cpu_float64_and_device_float32():
    with NoDeviceFloat64():
        host = torch.linspace(0, 1, 5, dtype=torch.float64).sum()          # host-side float64 setup
        dev = torch.zeros(3, device="meta") * 2.0 + torch.ones(3, device="meta", dtype=torch.float16).float()
        cast_on_cpu = torch.ones(3, dtype=torch.float32).to(torch.float64)
    assert host.dtype == torch.float64 and dev.dtype == torch.float32 and cast_on_cpu.dtype == torch.float64


def test_guard_names_the_sweep_line():
    """The message points at the line that made the tensor, not into torch."""
    with NoDeviceFloat64(), pytest.raises(DeviceFloat64Error) as info:
        torch.zeros(2, device="meta").double()
    assert __file__ in str(info.value) or "test_no_device_float64" in str(info.value)


# --------------------------------------------------------------------------- #
# every FD equation on a real GPU
# --------------------------------------------------------------------------- #
def _gpu():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return None


GPU = _gpu()
needs_gpu = pytest.mark.skipif(GPU is None, reason="needs a CUDA or MPS device")

NT, DT = 8, 1e-3
# One plausible value per model name; each run varies it by 2% so no field is uniform.
VALUES = {"vp": 2200, "vs": 1200, "rho": 2100, "vp0": 2200, "vs0": 1200, "vh": 2400, "vv": 2400, "v": 2200,
          "epsilon": 0.08, "delta": 0.03, "eta": 0.05, "gamma": 0.05, "theta": 0.25, "phi": 0.15,
          "Q": 60, "Qp": 60, "Qs": 40, "omega": 2 * np.pi * 15, "mp": 0.01, "dvp": 20, "dvs": 10, "drho": 10,
          "rx": 0.01, "rz": 0.01, "z": 0.01, "Rp_x": 0.01, "Rp_z": 0.01, "Rs_x": 0.01, "Rs_z": 0.01}
# Dai, Vafidis & Kanasewich (1995), Table 1, layer 1, as in test_biot.py.
DAI1 = dict(P=2.0332e10, Q=0.0953e10, R=0.0331e10, N=0.684e10, rho11=2167.0, rho12=-83.0, rho22=191.0)


def _models(name, cls, shape):
    g = torch.Generator().manual_seed(0)
    if name == "Biot":
        from sweep.equations.biot import biot_from_biot_constants
        values = [float(c) for c in biot_from_biot_constants(**DAI1, b=0.0, phi=0.3)]
    else:
        missing = [s.name for s in cls.MODEL_SPECS if s.name not in VALUES]
        assert not missing, f"add a value for {missing} ({name}) to VALUES"
        values = [VALUES[s.name] for s in cls.MODEL_SPECS]
    return [v * (1 + 0.02 * torch.rand(shape, generator=g)) for v in values]


@needs_gpu
@pytest.mark.parametrize("name", list_equations("fd"))
def test_equation_runs_without_device_float64(name):
    cls = get_equation(name)
    with NoDeviceFloat64():
        eq = cls(4, device=GPU, backend="torch")
        shape = (20, 24) if eq.ndim == 2 else (10, 11, 12)
        prop = PropTorch(eq, impl="eager", shape=shape, dh=10.0, dt=DT, nt=NT, abcn=6, dev=GPU,
                         memory=Full(), eager_options=EagerOptions(use_compile=False))
        models = [m.to(GPU).requires_grad_(True) for m in _models(name, cls, shape)]
        if eq.ndim == 2:
            src = np.array([[shape[1] // 2, 4]])
            rec = np.array([[[ix, 4] for ix in range(1, shape[1] - 1, 3)]])
        else:
            src = np.array([[shape[2] // 2, shape[1] // 2, 4]])
            rec = np.array([[[ix, shape[1] // 2, 4] for ix in range(1, shape[2] - 1, 3)]])
        wavelet = torch.from_numpy(ricker(NT, DT, fm=30.0, delay=0.03).astype(np.float32))
        out = prop(wavelet, src, rec, models=models)
        record = out[0] if isinstance(out, tuple) else out
        record.square().sum().backward()
    assert torch.isfinite(record).all()


# --------------------------------------------------------------------------- #
# every SEM equation on a real GPU (eager)
# --------------------------------------------------------------------------- #
import sweep.sem.equations as _sem_eqs  # noqa: E402

SEM_EQUATIONS = sorted(_sem_eqs.__all__)
SEM_VALUES = {"vp": 2400.0, "vs": 1250.0, "rho": 2000.0, "epsilon": 0.2, "delta": 0.1, "gamma": 0.15,
              "theta": 0.4, "phi": 0.6, "Qp": 40.0, "Qs": 30.0, "Qk": 40.0, "Qmu": 30.0}


def _sem_values(names):
    if "M" in names:                          # Biot: its own mu and rho (test_sem_backend_parity)
        from sweep.equations.biot import biot_from_rock
        c = [float(x) for x in biot_from_rock(k_s=36e9, rho_s=2650.0, k_f=2.25e9, rho_f=1000.0, eta=1e-3,
                                              k_d=9e9, mu=7e9, phi=0.2, kappa=1e-10, tortuosity=2.0)]
        v = dict(zip(("H", "mu", "C", "M", "rho", "rho_f", "m", "b"), c))
        v.update(b_xx=c[7], b_xz=0.3 * c[7], b_zz=2.0 * c[7], Qp=40.0, Qs=30.0)
        return [v[n] for n in names]
    return [SEM_VALUES[n] for n in names]


@needs_gpu
@pytest.mark.parametrize("topo", [False, True], ids=["flat", "topography"])
@pytest.mark.parametrize("name", SEM_EQUATIONS)
def test_sem_equation_runs_without_device_float64(name, topo):
    import sweep.sem as S
    from sweep.sem.prop_base import propsem_models
    cls = getattr(_sem_eqs, name)
    three_d = "3D" in name
    if topo and not name.endswith("Deformed"):
        pytest.skip("topography needs a deformed-mesh equation")
    no, dh, f0, nt = 2, 25.0, 8.0, 6
    dt = 0.30 * (0.172 * no * dh) / (2400.0 * 1.2)
    shape = (9, 9, 9) if three_d else (9, 13)          # (n - 1) divisible by n_order
    nx = shape[-1]
    if three_d:
        src = np.array([[nx // 2, shape[1] // 2, 3]])
        rec = np.array([[[ix, shape[1] // 2, 2] for ix in range(2, nx - 2)]])
        top = (1.0 + 0.5 * np.sin(np.linspace(0, np.pi, nx)))[None].repeat(shape[1], 0) if topo else None
    else:
        src = np.array([[nx // 2, 3]])
        rec = np.array([[[ix, 2] for ix in range(2, nx - 2)]])
        top = 1.0 + 0.5 * np.sin(np.linspace(0, np.pi, nx)) if topo else None
    t = np.arange(nt) * dt
    a = (np.pi * f0 * (t - 1.5 / f0)) ** 2
    wav = torch.tensor(((1 - 2 * a) * np.exp(-a) * 1e9).astype(np.float32), device=GPU)
    with NoDeviceFloat64():
        kw = dict(shape=shape, dh=dh, dt=dt, nt=nt, n_order=no, free_surface=("top",), topography=top,
                  f_dominant=f0, dev=GPU, impl="eager")
        try:
            prop = S.PropSEM(cls, abcn=2 * no, **kw)
        except NotImplementedError as e:          # an equation with no CPML: a bare box
            if "cpml" not in str(e):
                raise
            try:
                prop = S.PropSEM(cls, abcn=0, **kw)
            except NotImplementedError as e2:
                pytest.skip(str(e2)[:120])
        models = [torch.full(shape, v, device=GPU).requires_grad_(True)
                  for v in _sem_values(propsem_models(cls))]
        seis = prop(wav, src, rec, models=models)
        seis.square().sum().backward()
    assert torch.isfinite(seis).all()


@needs_gpu
def test_sem_illumination_runs_without_device_float64():
    """PropSEM.compute_illumination sums squares on the device every step; it
    did so in float64 (MPS has none). It now sums in float64 where the device
    has it and float32 where it does not."""
    import sweep.sem as S
    no, dh, f0, nt = 2, 25.0, 8.0, 6
    dt = 0.30 * (0.172 * no * dh) / (2400.0 * 1.2)
    shape = (9, 13)
    t = np.arange(nt) * dt
    a = (np.pi * f0 * (t - 1.5 / f0)) ** 2
    wav = torch.tensor(((1 - 2 * a) * np.exp(-a) * 1e9).astype(np.float32), device=GPU)
    with NoDeviceFloat64():
        prop = S.PropSEM(_sem_eqs.AcousticSEM2D, shape=shape, dh=dh, dt=dt, nt=nt, n_order=no,
                         free_surface=("top",), abcn=2 * no, f_dominant=f0, dev=GPU, impl="eager")
        prop.compute_illumination = True
        vp = torch.full(shape, 2400.0, device=GPU).requires_grad_(True)
        seis = prop(wav, np.array([[6, 3]]), np.array([[[ix, 2] for ix in range(2, 11)]]), models=[vp])
        seis.square().sum().backward()
        src, rec = prop.source_illumination, prop.receiver_illumination
    assert torch.isfinite(src).all() and src.abs().max() > 0
    assert rec is not None and torch.isfinite(rec).all()


@needs_gpu
def test_sem_check_discretization_runs_without_device_float64():
    """PropSEM.check_discretization measures the elements in float64: on the host where
    the device has none, with the answer the device's own float64 gives."""
    import sweep.sem as S
    shape = (9, 13)
    prop = S.PropSEM(_sem_eqs.ElasticSEM2DDeformed, shape=shape, dh=25.0, dt=1e-3, nt=6, n_order=2,
                     abcn=4, f_dominant=8.0, dev=GPU, impl="eager")
    models = [torch.full(shape, v, device=GPU) for v in (2400.0, 1250.0, 2000.0)]
    with NoDeviceFloat64():
        report = prop.check_discretization(models, f_max=5.0)
    if GPU == "cuda":
        ref = prop.check_discretization(models, f_max=5.0)
        assert report.courant == pytest.approx(ref.courant, rel=1e-12)
        assert report.points_per_wavelength == pytest.approx(ref.points_per_wavelength, rel=1e-12)


@needs_gpu
@pytest.mark.parametrize("wave", ["SV", "SH"])
def test_sem_plane_wave_runs_without_device_float64(wave):
    """The plane wave's loads and its free field are made in float64, on the host where the
    device has none; the run, its gradients and the free field are then the device's."""
    import sweep.sem as S
    from sweep.sem.plane_wave import PlaneWave
    shape, dt, nt, f0 = (17, 33), 1e-3, 180, 12.0
    a = (np.pi * f0 * (np.arange(nt) * dt - 2.0 / f0)) ** 2
    wav = torch.tensor(((1 - 2 * a) * np.exp(-a)).astype(np.float32), device=GPU)
    cls = _sem_eqs.ElasticSHSEM2DDeformed if wave == "SH" else _sem_eqs.ElasticSEM2DDeformed
    values = (1250.0, 2000.0) if wave == "SH" else (2400.0, 1250.0, 2000.0)
    points = torch.tensor([[12.0, 0.0], [16.0, 4.0]])

    def run():
        prop = S.PropSEM(cls, shape=shape, dh=10.0, dt=dt, n_order=4, abcn=8, f_dominant=f0, dev=GPU,
                         free_surface=True, receiver_type=["u_y"] if wave == "SH" else ["u_x", "u_z"],
                         impl="eager", eager_options=EagerOptions(use_compile=False), memory=Full())
        models = [torch.full(shape, v, device=GPU).requires_grad_(True) for v in values]
        w = PlaneWave(wave, 20.0)
        rec = prop(wav, w, points[None], models=models)
        rec.square().sum().backward()
        return [rec.detach(), *(m.grad for m in models), prop.free_field(wav, w, points, models)]

    with NoDeviceFloat64():
        out = run()
    assert all(torch.isfinite(t).all() and float(t.abs().max()) > 0 for t in out)
    if GPU == "cuda":
        for t, ref in zip(out, run()):
            assert float((t.cpu() - ref.cpu()).norm() / ref.cpu().norm()) < 1e-5


@needs_gpu
@pytest.mark.parametrize("name", ["external", "sh", "visco", "stacey"])
def test_sem_specfem_import_runs_without_device_float64(name):
    """A SPECFEM2D case with its absorbing layer (elastic, SH, viscoelastic, fluid-solid) on
    the device: the layer's profile and the reading at the stations are float64 work."""
    from pathlib import Path
    from sweep.sem.io import read_specfem2d
    path = Path(__file__).parent / "sem" / "specfem_compare" / "import_cases" / name
    run = read_specfem2d(path, **({"stacey": "cpml"} if name == "stacey" else {})).to_sweep()
    assert int((run.pml.region > 0).sum()) > 0
    run.wavelet = run.wavelet[:, :40]
    kw = dict(impl="eager", device=GPU, eager_options={"use_compile": False})
    with NoDeviceFloat64():
        _, out = run.seismograms(**kw)
    assert all(np.isfinite(np.asarray(v)).all() for v in out.values())
    assert max(float(np.abs(np.asarray(v)).max()) for v in out.values()) > 0
    if GPU == "cuda":
        _, ref = run.seismograms(**kw)
        for k in out:
            a, b = np.asarray(out[k]), np.asarray(ref[k])
            assert np.linalg.norm(a - b) <= 1e-4 * np.linalg.norm(b)


# --------------------------------------------------------------------------- #
# the whole Earth on a real GPU (eager)
# --------------------------------------------------------------------------- #

def _globe(device, dtype, physics):
    """``(mesh, eq, leaves)``: PREM at nex = 4, elastic or with every physics term."""
    from sweep.sem.globe import (EarthShape, GlobeSEM3D, cubed_sphere_mesh, ocean_load,
                                 prem_ti_on_mesh, q_attenuation, specfem_period_band)
    full = physics == "full"
    mesh, region = cubed_sphere_mesh(4, dtype=dtype, device=device,
                                     shape=EarthShape(ellipticity=True) if full else None)
    fluid = torch.as_tensor(region == 2, device=device)
    p = prem_ti_on_mesh(mesh)
    kw = {}
    if full:
        kw = dict(attenuation=q_attenuation(p["qmu"][~fluid], specfem_period_band(4)),
                  transverse={"elements": p["tiso"], "kappah": p["kappah"], "muh": p["muh"],
                              "eta": p["eta"]},
                  gravity=True, rotation=True, ocean=ocean_load(mesh))
    leaves = [p[k].clone().requires_grad_() for k in ("rho", "kappa", "mu")]
    return mesh, GlobeSEM3D.build(mesh, fluid, *leaves, **kw), leaves


def _globe_run(eq, nt, **kw):
    """A station above a deep source, its moment 1e20 times a real one: 60 steps in, the
    record of a real one is 1e-21 m, and its gradient underflows fp32."""
    from sweep.sem.globe import CMTSolution, Station, simulate
    cmt = CMTSolution("x", 0.0, 60.0, -13.82, -67.25, 647.1,
                      *(1e20 * m for m in (-7.59e27, 7.75e27, -1.6e26, -2.503e28, 4.2e26, -2.48e27)))
    return simulate(eq, [cmt], [Station("XX", "A", -13.0, -67.0, 0.0, 0.0)], dt=0.09, nt=nt,
                    eager_options=EagerOptions(use_compile=False), **kw)


@needs_gpu
@pytest.mark.parametrize("physics", ["elastic", "full"])
def test_globe_runs_without_device_float64(physics):
    """``∇ln ρ``, the rotation's step count and the illumination were float64 on the device."""
    with NoDeviceFloat64():
        _, eq, leaves = _globe(GPU, torch.float32, physics)
        with torch.no_grad():
            rec, snaps = _globe_run(eq, 6, illumination=True, snapshot_times=[5],
                                    snapshot_field="velocity")
        _globe_run(eq, 6).seis.square().sum().backward()
    assert torch.isfinite(rec.seis).all() and torch.isfinite(snaps).all()
    assert rec.illumination.max() > 0
    assert all(torch.isfinite(m.grad).all() for m in leaves)


@needs_gpu
@pytest.mark.parametrize("physics", ["elastic", "full"])
def test_globe_on_the_gpu_matches_the_cpu(physics):
    """fp32 on the GPU against fp64 on the CPU: the record and all three gradients. The
    gradient with respect to rho was 31% off on MPS (see the test below)."""
    out = []
    for device, dtype in (("cpu", torch.float64), (GPU, torch.float32)):
        _, eq, leaves = _globe(device, dtype, physics)
        rec = _globe_run(eq, 60)
        rec.seis.square().sum().backward()
        out.append([t.detach().cpu().double() for t in (rec.seis, *(m.grad for m in leaves))])
    for name, want, got in zip(("record", "rho", "kappa", "mu"), *out):
        assert float((got - want).norm() / want.norm()) < 1e-2, name


def test_globe_inverse_mass_gradient_keeps_heavy_nodes():
    """A node of a coarse whole Earth weighs 1e19 to 1e21 kg. ``d(1/M)/dM`` by autograd squares
    ``1/M``, which is subnormal in fp32: MPS flushes it to zero, as the CPU does here."""
    from sweep.sem.globe.solver import _Reciprocal
    mass = torch.tensor([1e15, 1e19, 1e20, 1e21], requires_grad=True)
    if not torch.set_flush_denormal(True):
        pytest.skip("this CPU cannot flush subnormal numbers")
    try:
        (naive,) = torch.autograd.grad((1e25 * (1.0 / mass)).sum(), mass)
        (got,) = torch.autograd.grad((1e25 * _Reciprocal.apply(mass)).sum(), mass)
    finally:
        torch.set_flush_denormal(False)
    want = -1e25 / mass.detach().double() ** 2
    assert (naive[1:] == 0).all()                         # what the rule is there for
    assert torch.allclose(got.double(), want, rtol=1e-6, atol=0)
    m = torch.tensor([0.5, 2.0, 7.0], dtype=torch.float64, requires_grad=True)
    assert torch.equal(_Reciprocal.apply(m), 1.0 / m)
    assert torch.autograd.gradcheck(_Reciprocal.apply, m)
    assert torch.autograd.gradgradcheck(_Reciprocal.apply, m)


@needs_gpu
def test_globe_source_gradient_on_the_gpu_matches_the_cpu():
    """The gradient with respect to a CMT source, fp32 on the GPU against fp64 on the CPU. The
    source's parameters are float64 on the CPU: backward asked MPS for a float64 copy of the
    load's gradient. A shallow source under its station, so that 100 steps record its signal."""
    from sweep.sem.globe import (CMTParameters, CMTSolution, GlobeSEM3D, Station,
                                 cubed_sphere_mesh, prem_on_mesh, simulate, time_step)
    cmt = CMTSolution("x", 0.0, 8.0, -13.82, -67.25, 60.0,
                      -7.59e27, 7.75e27, -1.6e26, -2.503e28, 4.2e26, -2.48e27)
    stations = [Station("XX", "A", -13.3, -66.9, 0.0, 0.0), Station("XX", "B", -14.5, -67.6, 0.0, 0.0)]
    out, dt = [], None
    for device, dtype in (("cpu", torch.float64), (GPU, torch.float32)):
        mesh, region = cubed_sphere_mesh(4, n_order=2, dtype=dtype, device=device)
        p = prem_on_mesh(mesh)
        eq = GlobeSEM3D.build(mesh, torch.as_tensor(region == 2, device=device),
                              p["rho"], p["kappa"], p["mu"])
        dt = dt or float(time_step(mesh, torch.sqrt((p["kappa"] + 4 / 3 * p["mu"]) / p["rho"])))
        src = CMTParameters(cmt)
        with torch.no_grad():
            src.offset.copy_(torch.tensor([15e3, -12e3, 8e3]))
        rec = simulate(eq, [src], stations, dt=dt, nt=100,
                       eager_options=EagerOptions(use_compile=False)).seis
        assert float(rec.detach().abs().max()) > 1e-6                  # metres: a signal, not rounding
        rec.square().sum().backward()
        out.append([rec.detach().cpu().double(), *(q.grad for q in src.parameters())])
    for name, want, got in zip(("record", "moment", "time shift", "half duration", "offset"), *out):
        assert float((got - want).norm() / want.norm()) < 1e-3, name
