"""PropSEM 3-D impl='c' (CUDA) vs impl='eager' for AcousticSEM3D: grid-index
sources/receivers, grid vp model + gradient, CPML (abcn, added outside the
model).

impl='c' in float32 against eager in float64, by the relative L2 error of the records
and of dL/dvp with ``sum(d**2)`` (bounds and measured values at ``REC_TOL`` /
``GRAD_TOL``):

* the wavelet scaled to records of unit RMS;
* 1e-4 of a unit wavelet, whose gradient increments a core that flushed float32
  subnormals to zero lost below FLT_MIN before PropSEM scaled its backward by a power of
  two (``sweep.sem.backward_scale``). A unit wavelet stayed clear of the flush in this
  class.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from sweep.propagator import EagerOptions
from sweep.sem import PropSEM
from sweep.sem.equations.acoustic3d import AcousticSEM3D
from sweep.sem.prop_c import sem_c_available

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and sem_c_available()),
    reason="needs CUDA + compiled sweep._C SEM binding")

NZ, NY, NX = 25, 21, 29
DH, DT, NT, F0, ABCN = 20.0, 1.5e-3, 250, 8.0, 3

# Bounds on the relative L2 error of impl='c' (float32) against eager float64, about 3x
# the largest of five c runs (25 with 1e-4 of a unit wavelet; they are not
# bit-reproducible: the assembly adds atomically), measured on an A100 80GB PCIe; eager
# float32 against float64 -- the float32 floor -- in brackets:
#
#   records, unit-RMS records             5.4e-7 (5.9e-7)
#     1e-4 of a unit wavelet              6.3e-7 (5.6e-7)
#   gradient in vp, unit-RMS records      1.4e-6 (1.3e-6)
#     1e-4 of a unit wavelet              1.7e-6 (1.4e-6)
#
# Before PropSEM scaled its backward by a power of two, on a core that flushed float32
# subnormals to zero, the gradient with 1e-4 of a unit wavelet was off by 9.8e-5 (eager
# float32 1.5e-6); the unit-RMS records were not affected.
REC_TOL = 2e-6
GRAD_TOL = 5e-6


def _vp():
    z = np.arange(NZ)[:, None, None]
    x = np.arange(NX)[None, None, :]
    return (1800 + 15.0 * z + 40 * np.sin(x / 5.0)
            + 0 * np.arange(NY)[None, :, None]).astype(np.float32)


def _wav(dev):
    t = np.arange(NT, dtype=np.float32) * DT
    a = (np.pi * F0 * (t - 0.15)) ** 2
    return torch.tensor(((1 - 2 * a) * np.exp(-a)).astype(np.float32), device=dev)


def _rel(a, b):
    """Relative L2 error of ``a`` against the reference ``b``, in float64."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _mk(impl, dtype=torch.float32):
    return PropSEM(AcousticSEM3D, shape=(NZ, NY, NX), dh=DH, dt=DT, nt=NT,
                   n_order=4, free_surface=False,
                   abcn=ABCN * 4, f_dominant=F0, dev="cuda",
                   dtype=dtype, impl=impl,
                   **({"eager_options": EagerOptions(use_compile=False)} if impl == "eager" else {}))


SRC = np.array([[14, 10, 3]], dtype=np.int64)       # (x, y, z) grid indices
_rix = np.arange(3, NX - 3, 2)
REC = np.stack([_rix, np.full_like(_rix, 10), np.full_like(_rix, 4)], -1)[None]


def _run(impl, dtype, wav, rec):
    """The records and dL/dvp of ``sum(d**2)``."""
    vp = torch.tensor(_vp(), device="cuda").to(dtype).requires_grad_(True)
    s = _mk(impl, dtype)(wav.to(dtype), SRC, rec, models=[vp])
    (s ** 2).sum().backward()
    return s.detach().cpu().numpy(), vp.grad.cpu().numpy()


def test_propsem_c_3d_matches_eager():
    wav0 = _wav("cuda")
    with torch.no_grad():
        o0 = _mk("eager")(wav0, SRC, REC, models=[torch.tensor(_vp(), device="cuda")])
    wav = wav0 * (1.0 / float(o0.pow(2).mean().sqrt()))
    se, ge = _run("eager", torch.float64, wav, REC)
    sc, gc = _run("c", torch.float32, wav, REC)
    assert _rel(sc, se) <= REC_TOL, f"forward rel {_rel(sc, se):.2e}"
    assert _rel(gc, ge) <= GRAD_TOL, f"grad rel {_rel(gc, ge):.2e}"


# every receiver inside an element (elements are 4 cells, the pads whole elements)
_six = np.arange(3, NX - 3, 4)
SREC = np.stack([_six, np.full_like(_six, 10), np.full_like(_six, 5)], -1)[None]


def test_small_wavelet_matches_float64():
    """1e-4 of a unit wavelet: from about there down the C kernels flushed the gradient
    increments to zero before PropSEM scaled its backward by a power of two; the comment
    at the bounds gives the errors without it."""
    wav = _wav("cuda") * 1e-4
    se, ge = _run("eager", torch.float64, wav, SREC)
    sc, gc = _run("c", torch.float32, wav, SREC)
    assert _rel(sc, se) <= REC_TOL, f"forward rel {_rel(sc, se):.2e}"
    assert _rel(gc, ge) <= GRAD_TOL, f"grad rel {_rel(gc, ge):.2e}"
