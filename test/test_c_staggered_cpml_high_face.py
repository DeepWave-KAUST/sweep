"""impl='c' runs the CPML branch of its staggered-grid kernels on the cell just
before a high-face band.

A field on the half node i + 1/2 takes the half-node profile there, and on a
high face that profile is already nonzero one cell before the band.  The
compiled kernels used to start their CPML branch one cell too late on those
faces, which dropped the memory variable on that cell: the record then left
eager's by up to ~1e-3 on a thin pad, growing as the pad thinned, and only for
waves reaching the right or bottom face.  This compares impl='c' with eager on a
6-cell pad, source and receivers next to the two high faces, for every
staggered-grid class with a compiled kernel (the host core on the CPU, and CUDA
when there is a GPU).

DASZhao and DASZhao3D also check their deeper grid-edge wall: their compiled
update does not step the outermost 2M cells, and eager used to (5.9e-4 .. 2.8e-3
here; ``FirstOrderEquation.HALO_WALL_STENCILS``).  ElasticVRR runs with zero
reflectivity: its reflectivity terms leave eager's by ~1e-5 near a thin
high-face pad, which is not this gate either.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from sweep.equations import get_equation
from sweep.propagator.options import EagerOptions
from sweep.propagator.torch import PropTorch

from conftest import ricker

ABCN = 6
ORDER = 4
DH = 10.0
DT = 1.0e-3
NT = 260
SHAPE = {2: (32, 36), 3: (14, 16, 18)}
CLASSES_2D = ["Elastic", "ElasticBorn", "ElasticVRR", "ElasticTTISG", "ViscoElastic", "DASMu",
              "AcousticVTI1st", "DASZhao"]
CLASSES_3D = ["AcousticVTI1st3D", "DASZhao3D"]
# c against eager float32 on this setup, relative L2 of the record.  Before the
# fix 5e-3 .. 3e-2; after it 4e-7 .. 3e-6 (the float32 floor).
TOL = 2e-5


def _devices():
    out = ["cpu"]
    if torch.cuda.is_available():
        out.append("cuda")
    return out


def _models(names, shape, device):
    depth = torch.linspace(0.0, 1.0, shape[0], dtype=torch.float32).view(-1, *([1] * (len(shape) - 1)))
    depth = depth.expand(*shape)
    base = {
        "vp": 2000.0 + 600.0 * depth, "vp0": 2000.0 + 600.0 * depth,
        "vs": 1150.0 + 350.0 * depth, "vs0": 1150.0 + 350.0 * depth,
        "rho": 1900.0 + 300.0 * depth,
        "dvp": 20.0 * depth, "dvs": 10.0 * depth, "drho": 5.0 * depth,
        "Rp_x": 0.0 * depth, "Rp_z": 0.0 * depth, "Rs_x": 0.0 * depth, "Rs_z": 0.0 * depth,
        "Qp": 60.0 + 0.0 * depth, "Qs": 40.0 + 0.0 * depth,
        "epsilon": 0.1 + 0.0 * depth, "delta": 0.05 + 0.0 * depth, "gamma": 0.05 + 0.0 * depth,
        "theta": 0.3 + 0.0 * depth, "phi": 0.0 * depth,
    }
    return [base[n].contiguous().to(device) for n in names]


def _geometry(shape):
    if len(shape) == 2:
        nz, nx = shape
        src = np.array([[nx - 4, nz - 5]], dtype=np.int64)
        rec = np.array([[[ix, nz - 3] for ix in range(2, nx - 1, 3)]], dtype=np.int64)
    else:
        nz, ny, nx = shape
        src = np.array([[nx - 4, ny - 4, nz - 5]], dtype=np.int64)
        rec = np.array([[[ix, iy, nz - 3] for ix in range(2, nx - 1, 4) for iy in range(2, ny - 1, 4)]],
                       dtype=np.int64)
    return src, rec


def _wavelet(device):
    return torch.tensor(ricker(NT, DT, 20.0, 0.05), device=device)


def _record(name, impl, device):
    cls = get_equation(name)
    eq = cls(spatial_order=ORDER, device=device, backend="torch")
    shape = SHAPE[eq.ndim]
    kw = {"eager_options": EagerOptions(use_compile=False)} if impl == "eager" else {}
    p = PropTorch(eq, shape=shape, dh=DH, dt=DT, nt=NT, abcn=ABCN, dev=device, impl=impl, **kw)
    if impl == "c" and p.impl != "c":
        pytest.skip(f"no compiled {name} on {device}")
    src, rec = _geometry(shape)
    with torch.no_grad():
        return p(_wavelet(device), src, rec, models=_models(list(eq.models), shape, device)).double().cpu()


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("name", CLASSES_2D + CLASSES_3D)
def test_c_matches_eager_on_a_thin_pad_at_the_high_faces(name, device):
    if device == "cpu":
        from sweep.backend.c import hostcore
        if not hostcore.available():
            pytest.skip("no host (CPU) core at hand")
    c = _record(name, "c", device)
    e = _record(name, "eager", device)
    assert float(e.abs().max()) > 0
    rel = float((c - e).norm() / e.norm())
    assert rel < TOL, f"{name} on {device}: c vs eager {rel:.2e} (pad {ABCN})"
