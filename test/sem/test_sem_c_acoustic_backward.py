"""Phase 1 grad parity: CUDA (impl='c') acoustic adjoint vs eager full-tape autograd.

For a weighted-sum loss on the seismogram, dL/dvp_e, dL/drho_e, dL/dwavelet from the
CUDA adjoint Function must match eager PyTorch autograd. The CUDA backward returns
grads w.r.t. inv_M/inv_rho/wavelet; PyTorch chains inv_M/inv_rho through build() to
vp_e/rho_e. Heterogeneous rho + topography + free-surface exercise every grad path.

impl='c' in float32 against eager in float64, by the relative L2 error of every
gradient (bounds and measured values at ``GRAD_TOL`` / ``WAVELET_TOL``). The float64
reference runs the float32 models, cast, on a float64 mesh.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from sweep.sem import SEMPropagator
from sweep.sem.mesh.quad9 import build_axis_aligned_quad9, build_topography_quad9
from sweep.sem.equations.acoustic_potential2d import AcousticPotentialSEM2D
from sweep.sem.prop_c import SEMCudaPropagator, sem_c_available

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and sem_c_available()),
    reason="needs CUDA + compiled sweep._C SEM binding")

NEX, NEZ, XMAX, ZMAX = 20, 14, 1000.0, 700.0
DT, NT, F0, TSH = 8e-4, 160, 14.0, 0.09
VP0, RHO0 = 2000.0, 1000.0
SRC = (XMAX * 0.44, 110.0)
REC = [(float(x), 55.0) for x in np.linspace(130.0, XMAX - 130.0, 14)]

# Bounds on the relative L2 error of impl='c' (float32) against eager float64, about 3x
# the largest of five c runs (not bit-reproducible: the assembly adds atomically) over
# the four cases, on an RTX 6000 Ada and an A100; eager float32 against float64 -- the
# float32 floor -- in brackets:
#
#                     RTX 6000 Ada        A100
#   dL/dvp, dL/drho   5.3e-6 (5.1e-6)     5.6e-6 (5.1e-6)
#   dL/dwavelet       1.1e-6 (1.1e-6)     1.4e-6 (1.1e-6)
#
# The wavelet scaled by 2**-20 and 2**20 moves neither c nor eager float32.
GRAD_TOL = 2e-5
WAVELET_TOL = 5e-6


def _hill(x):
    return 50.0 * (1.0 - torch.exp(-((x - XMAX / 2) ** 2) / (2 * 130.0 ** 2)))


def _mesh(kind, dtype=torch.float32):
    if kind == "flat":
        return build_axis_aligned_quad9(nex=NEX, nez=NEZ, x_max=XMAX, z_max=ZMAX,
                                        n_order=4, dtype=dtype)
    return build_topography_quad9(nex=NEX, nez=NEZ, x_max=XMAX, z_bottom=ZMAX,
                                  z_top_fn=_hill, n_order=4, dtype=dtype)


def _wavelet():
    t = np.arange(NT) * DT
    a = (np.pi * F0 * (t - TSH)) ** 2
    return torch.tensor((1 - 2 * a) * np.exp(-a), dtype=torch.float32)


def _rel(a, b):
    """Relative L2 error of ``a`` against the reference ``b``, in float64."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _grads(kind, fs, use_cuda, dtype=torch.float32):
    """dL/d(vp, rho, wavelet) on a mesh in ``dtype``, with the float32 mesh's models
    (cast), so that a float64 reference runs the same model."""
    m32 = _mesh(kind)
    mesh = m32 if dtype == torch.float32 else _mesh(kind, dtype)
    shp = (mesh.n_elements, mesh.ngll, mesh.ngll)
    vp = torch.full(shp, VP0, dtype=dtype).requires_grad_(True)
    rho = (RHO0 * (1.0 + 0.4 * (m32.z_e / ZMAX))).to(torch.float32).to(dtype)
    rho = rho.requires_grad_(True)
    wav = _wavelet().to(dtype).requires_grad_(True)
    eq = AcousticPotentialSEM2D.build(mesh, vp, rho, dirichlet=("top",) if fs else ())
    prop = (SEMCudaPropagator if use_cuda else SEMPropagator).build(
        eq, dt=DT, nt=NT, source_xz=[SRC], receiver_xz=REC)
    seis = prop.forward(wav)[..., 0].T
    W = torch.linspace(0.3, 1.7, seis.numel(), dtype=dtype,
                       device=seis.device).reshape(seis.shape)
    (W * seis).sum().backward()
    return vp.grad.cpu(), rho.grad.cpu(), wav.grad.cpu()


@pytest.mark.parametrize("mesh_kind", ["flat", "topo"])
@pytest.mark.parametrize("fs", [True, False])
def test_acoustic_grads_match_eager(mesh_kind, fs):
    ge = _grads(mesh_kind, fs, use_cuda=False, dtype=torch.float64)
    gc = _grads(mesh_kind, fs, use_cuda=True)
    for name, c, e, tol in zip(("vp", "rho", "wavelet"), gc, ge,
                               (GRAD_TOL, GRAD_TOL, WAVELET_TOL)):
        assert _rel(c, e) <= tol, f"grad {name} rel {_rel(c, e):.2e}"
