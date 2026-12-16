"""Boundary saving for AcousticPotentialSEM2D on BOTH impls, via
PropSEM(memory=BoundarySaving()).

eager: swap2nd reverse + exact-band ring (chi + the 4 CPML memories saved on
the full band, so the reconstruction is exact and the BS gradient equals the
full-tape gradient — including with a 4-sided band, no free surface).
cuda:  reverse chi march in the reversible interior + exact band restore from
the per-step band histories (grad identical to save-all).

Boundary saving against the full tape of the same impl, and impl='c' + boundary
saving (float32) against eager's full tape in float64, by the relative L2 error of
the records and of dL/dvp (bounds and measured values at the ``*_TOL`` below, 2-D
and 3-D apart).
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from sweep.propagator import BoundarySaving, EagerOptions, Full
from sweep.sem import PropSEM
from sweep.sem.equations.acoustic_potential2d import AcousticPotentialSEM2D
from sweep.sem.equations.acoustic3d import AcousticSEM3D
from sweep.sem.prop_c import sem_c_available

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and sem_c_available()),
    reason="needs CUDA + compiled sweep._C SEM binding")

NZ, NX, DH, DT, NT, F0, ABCN = 49, 65, 20.0, 2e-3, 300, 8.0, 6

# Bounds on the relative L2 error of the records (REC) and of dL/dvp (GRAD), 2-D here
# and 3-D (``*3_*``, below the 3-D helpers):
#   BS_*   boundary saving against the full tape of the same impl (float32 both)
#   C_*    impl='c' + boundary saving (float32) against eager's full tape in float64
# About 3x the largest of five c runs (not bit-reproducible: the assembly adds
# atomically), with and without the free surface, on an RTX 6000 Ada and an A100;
# eager float32 against float64 -- the float32 floor -- in brackets:
#
#                          RTX 6000 Ada        A100
#   BS, records            2.0e-6              1.3e-6
#   BS, gradient           2.1e-6              3.9e-6
#   c + BS, records        2.0e-6 (1.7e-6)     1.9e-6 (1.9e-6)
#   c + BS, gradient       3.8e-6 (4.3e-6)     4.7e-6 (3.6e-6)
#
# The wavelet scaled by 2**-20 and 2**20 moves neither c nor eager float32.
BS_REC_TOL = 6e-6
BS_GRAD_TOL = 1.2e-5
C_REC_TOL = 6e-6
C_GRAD_TOL = 1.5e-5


def _vp():
    z = np.arange(NZ)[:, None]
    x = np.arange(NX)[None, :]
    return (1800 + 8.0 * z + 150 * np.sin(x / 9.0)).astype(np.float32)


def _wav(dev):
    t = np.arange(NT, dtype=np.float32) * DT
    a = (np.pi * F0 * (t - 0.15)) ** 2
    return torch.tensor(((1 - 2 * a) * np.exp(-a)).astype(np.float32), device=dev)


def _rel(a, b):
    """Relative L2 error of ``a`` against the reference ``b``, in float64."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _eager_kw(impl, dtype):
    """The float64 reference runs eager uncompiled."""
    return ({"eager_options": EagerOptions(use_compile=False)}
            if impl == "eager" and dtype == torch.float64 else {})


def _run(impl, fs, mem, dtype=torch.float32):
    p = PropSEM(AcousticPotentialSEM2D, shape=(NZ, NX), dh=DH, dt=DT, nt=NT,
                n_order=4, free_surface=fs, abcn=ABCN * 4,
                f_dominant=F0, dev="cuda", dtype=dtype, impl=impl,
                memory=mem, **_eager_kw(impl, dtype))
    src = np.array([[32, 2]], dtype=np.int64)
    rix = np.arange(3, NX - 3, 2)
    rec = np.stack([rix, np.full_like(rix, 2)], -1)[None]
    vp = torch.tensor(_vp(), device="cuda").to(dtype).requires_grad_(True)
    s = p(_wav("cuda").to(dtype), src, rec, models=[vp])
    (s ** 2).sum().backward()
    return s.detach().cpu().numpy(), vp.grad.cpu().numpy()


@pytest.mark.parametrize("impl", ["eager", "c"])
@pytest.mark.parametrize("fs", [False, True], ids=["nofs", "fs"])
def test_boundary_saving_matches_full(impl, fs):
    sf, gf = _run(impl, fs, Full())
    sb, gb = _run(impl, fs, BoundarySaving())
    assert _rel(sb, sf) <= BS_REC_TOL, f"fwd rel {_rel(sb, sf):.2e}"
    assert _rel(gb, gf) <= BS_GRAD_TOL, f"grad rel {_rel(gb, gf):.2e}"


@pytest.mark.parametrize("fs", [False, True], ids=["nofs", "fs"])
def test_cuda_bs_matches_eager_full(fs):
    se, ge = _run("eager", fs, Full(), torch.float64)
    sc, gc = _run("c", fs, BoundarySaving())
    assert _rel(sc, se) <= C_REC_TOL, f"fwd rel {_rel(sc, se):.2e}"
    assert _rel(gc, ge) <= C_GRAD_TOL, f"grad rel {_rel(gc, ge):.2e}"


# --------------------------- 3-D (AcousticSEM3D) --------------------------- #
NZ3, NY3, NX3 = 25, 21, 29

# As BS_* / C_* above, for the 3-D cases (C-PML with and without the free surface, and
# bare); measured the same way:
#
#                          RTX 6000 Ada        A100
#   BS, records            7.8e-7              8.7e-7
#   BS, gradient           5.8e-7              7.1e-7
#   c + BS, records        6.6e-7 (5.3e-7)     5.9e-7 (5.6e-7)
#   c + BS, gradient       1.4e-6 (1.4e-6)     1.3e-6 (1.3e-6)
BS3_REC_TOL = 3e-6
BS3_GRAD_TOL = 2.5e-6
C3_REC_TOL = 2e-6
C3_GRAD_TOL = 5e-6


def _vp3():
    z = np.arange(NZ3)[:, None, None]
    x = np.arange(NX3)[None, None, :]
    return (1800 + 15.0 * z + 40 * np.sin(x / 5.0)
            + 0 * np.arange(NY3)[None, :, None]).astype(np.float32)


def _run3(impl, fs, mem, wav, dtype=torch.float32):
    p = PropSEM(AcousticSEM3D, shape=(NZ3, NY3, NX3), dh=20.0, dt=1.5e-3, nt=250,
                n_order=4, free_surface=fs, abcn=3 * 4, f_dominant=8.0,
                dev="cuda", dtype=dtype, impl=impl, memory=mem,
                **_eager_kw(impl, dtype))
    src = np.array([[14, 10, 3]], dtype=np.int64)
    rix = np.arange(3, NX3 - 3, 2)
    rec = np.stack([rix, np.full_like(rix, 10), np.full_like(rix, 4)], -1)[None]
    vp = torch.tensor(_vp3(), device="cuda").to(dtype).requires_grad_(True)
    s = p(wav.to(dtype), src, rec, models=[vp])
    (s ** 2).sum().backward()
    return s.detach().cpu().numpy(), vp.grad.cpu().numpy()


def _wav3():
    t = np.arange(250, dtype=np.float32) * 1.5e-3
    a = (np.pi * 8.0 * (t - 0.15)) ** 2
    w0 = torch.tensor(((1 - 2 * a) * np.exp(-a)).astype(np.float32),
                      device="cuda")
    p = PropSEM(AcousticSEM3D, shape=(NZ3, NY3, NX3), dh=20.0, dt=1.5e-3, nt=250,
                n_order=4, free_surface=False, abcn=3 * 4, f_dominant=8.0,
                dev="cuda", dtype=torch.float32, impl="eager")
    src = np.array([[14, 10, 3]], dtype=np.int64)
    rix = np.arange(3, NX3 - 3, 2)
    rec = np.stack([rix, np.full_like(rix, 10), np.full_like(rix, 4)], -1)[None]
    with torch.no_grad():
        o0 = p(w0, src, rec, models=[torch.tensor(_vp3(), device="cuda")])
    return w0 * (1.0 / float(o0.pow(2).mean().sqrt()))   # records of unit RMS


@pytest.mark.parametrize("impl", ["eager", "c"])
@pytest.mark.parametrize("fs", [False, True], ids=["nofs", "fs"])
def test_boundary_saving_3d_matches_full(impl, fs):
    wav = _wav3()
    sf, gf = _run3(impl, fs, Full(), wav)
    sb, gb = _run3(impl, fs, BoundarySaving(), wav)
    assert _rel(sb, sf) <= BS3_REC_TOL, f"fwd rel {_rel(sb, sf):.2e}"
    assert _rel(gb, gf) <= BS3_GRAD_TOL, f"grad rel {_rel(gb, gf):.2e}"


@pytest.mark.parametrize("fs", [False, True], ids=["nofs", "fs"])
def test_cuda_bs_3d_matches_eager_full(fs):
    """Direct cross-impl check: impl='c' + boundary saving vs eager full tape."""
    wav = _wav3()
    se, ge = _run3("eager", fs, Full(), wav, torch.float64)
    sc, gc = _run3("c", fs, BoundarySaving(), wav)
    assert _rel(sc, se) <= C3_REC_TOL, f"fwd rel {_rel(sc, se):.2e}"
    assert _rel(gc, ge) <= C3_GRAD_TOL, f"grad rel {_rel(gc, ge):.2e}"


def _run3_bare(impl, mem, wav, dtype=torch.float32):
    p = PropSEM(AcousticSEM3D, shape=(NZ3, NY3, NX3), dh=20.0, dt=1.5e-3, nt=250,
                n_order=4, free_surface=True, abcn=0, f_dominant=8.0,
                dev="cuda", dtype=dtype, impl=impl, memory=mem,
                **_eager_kw(impl, dtype))
    src = np.array([[14, 10, 3]], dtype=np.int64)
    rix = np.arange(3, NX3 - 3, 2)
    rec = np.stack([rix, np.full_like(rix, 10), np.full_like(rix, 4)], -1)[None]
    vp = torch.tensor(_vp3(), device="cuda").to(dtype).requires_grad_(True)
    s = p(wav.to(dtype), src, rec, models=[vp])
    (s ** 2).sum().backward()
    return s.detach().cpu().numpy(), vp.grad.cpu().numpy()


def test_cuda_bs_3d_bare_matches_full_and_eager():
    """Bare 3-D (abcn=0, free surface): c-BS vs c-save-all AND vs eager full."""
    wav = _wav3()          # calibration reuses the CPML config; amplitude-only
    sf, gf = _run3_bare("c", Full(), wav)
    sb, gb = _run3_bare("c", BoundarySaving(), wav)
    se, ge = _run3_bare("eager", Full(), wav, torch.float64)
    assert _rel(gb, gf) <= BS3_GRAD_TOL, f"c-BS vs c-full grad rel {_rel(gb, gf):.2e}"
    assert _rel(gb, ge) <= C3_GRAD_TOL, f"c-BS vs eager grad rel {_rel(gb, ge):.2e}"
    assert _rel(sb, se) <= C3_REC_TOL, f"fwd rel {_rel(sb, se):.2e}"
