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


# --------------------------------------------------------------------------- #
# the guard itself (meta device: runs anywhere)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("make", [
    lambda: torch.zeros(3, device="meta", dtype=torch.float64),           # factory on the device
    lambda: torch.arange(4, device="meta", dtype=torch.float64),
    lambda: torch.zeros(3, device="meta").double(),                       # cast on the device
    lambda: torch.zeros(3, device="meta").to(torch.float64),
    lambda: torch.zeros(3, device="meta").to("cpu", torch.float64),       # cast on the device, THEN move
    lambda: torch.zeros(3, dtype=torch.float64).to("meta"),               # move float64 to the device
    lambda: torch.zeros(3, device="meta") * torch.tensor(2.0, dtype=torch.float64, device="meta"),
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
                         use_ckpt=False, eager_options=EagerOptions(use_compile=False))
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
