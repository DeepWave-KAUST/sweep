"""A wavelet per source on impl='c': the loops read the caller's (nsrc, nt) wavelets,
a block of steps at a time turned time-major (``src_blk``, sem2d/src_refresh.h), and
keep no copy of them."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from sweep.propagator import BoundarySaving, EagerOptions
from sweep.sem import PropSEM
from sweep.sem.cdrive import SRC_BLOCK
from sweep.sem.equations.acoustic3d import AcousticSEM3D
from sweep.sem.equations.acoustic_potential2d import AcousticPotentialSEM2D
from sweep.sem.equations.elastic3d import ElasticSEM3D
from sweep.sem.prop_c import sem_c_available

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and sem_c_available()),
    reason="needs CUDA + compiled sweep._C SEM binding")

# grid indices inside elements (4 cells each), 2-D (x, z) and 3-D (x, y, z)
PTS2 = np.array([[[10, 6], [15, 9], [6, 10]]], dtype=np.int64)
PTS3 = np.array([[[10, 6, 6], [14, 9, 5], [6, 10, 9]]], dtype=np.int64)
CASES = {  # equation, abcn (0: bare), memory
    "2d-cpml": (AcousticPotentialSEM2D, 12, None),
    "2d-cpml-bs": (AcousticPotentialSEM2D, 12, "boundary"),
    "3d-elastic-bare": (ElasticSEM3D, 0, None),
    # stepped from Python, one C call a step: the refill follows from the step index
    "3d-cpml": (AcousticSEM3D, 12, None),
    "3d-cpml-bs": (AcousticSEM3D, 12, "boundary"),
}


def _run(case, nt, impl, dtype, wavelet):
    """The record at the sources, and the models it depends on."""
    equation, abcn, memory = CASES[case]
    three = equation is not AcousticPotentialSEM2D
    shape, pts = ((21, 17, 25), PTS3) if three else ((21, 25), PTS2)
    kw = {"eager_options": EagerOptions(use_compile=False)} if impl == "eager" else {}
    if equation is ElasticSEM3D:
        kw["source_type"] = ["vz"]
    p = PropSEM(equation, shape=shape, dh=20.0, dt=1e-3, nt=nt, n_order=4, abcn=abcn,
                free_surface=False, f_dominant=8.0, dev="cuda", dtype=dtype, impl=impl,
                memory=BoundarySaving() if memory else None, **kw)
    z = torch.arange(shape[0], dtype=torch.float64).reshape((-1,) + (1,) * (len(shape) - 1))
    vp = (2200.0 + 15.0 * z).expand(shape)
    ms = [vp] if equation is not ElasticSEM3D else [vp, vp / 1.8, 0.0 * vp + 2100.0]
    ms = [m.to("cuda", dtype).contiguous().requires_grad_(True) for m in ms]
    return p(wavelet, pts, pts, models=ms), ms


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("nt", [SRC_BLOCK - 12, 2 * SRC_BLOCK, 2 * SRC_BLOCK + 1])
def test_a_run_may_end_anywhere_in_a_block(case, nt):
    """Less than a block, whole blocks, one step more. White wavelets: a sample
    read one step or one source off would show."""
    g = torch.Generator().manual_seed(3)
    W = torch.randn(3, nt, generator=g, dtype=torch.float64)
    out = {}
    for impl, dtype in (("eager", torch.float64), ("c", torch.float32)):
        d, ms = _run(case, nt, impl, dtype, W.to("cuda", dtype))
        if impl == "eager":
            r = torch.randn(d.shape, generator=g, dtype=torch.float64).cuda()
        gs = torch.autograd.grad((d.double() * r).sum(), ms)
        out[impl] = d.detach().double(), [x.double() for x in gs]
    (d_e, g_e), (d_c, g_c) = out["eager"], out["c"]
    assert float((d_c - d_e).abs().max()) <= 1e-4 * float(d_e.abs().max())
    for a, b in zip(g_c, g_e):
        assert float(b.norm()) > 0 and float((a - b).norm() / b.norm()) < 1e-3


@pytest.mark.parametrize("case", ["2d-cpml", "3d-cpml"])
def test_a_wavelet_changed_before_the_backward_is_refused(case):
    """The backward reads the caller's wavelets again: changed in place since the
    forward they would give a wrong gradient without a word."""
    W = torch.randn(3, 40, generator=torch.Generator().manual_seed(3))
    w = W.cuda()
    d, ms = _run(case, 40, "c", torch.float32, w)
    w.mul_(2.0)
    with pytest.raises(RuntimeError, match="changed in place"):
        d.sum().backward()
    # a wavelet that had to be moved is the run's own: the caller's may change
    w = W.clone()
    d, ms = _run(case, 40, "c", torch.float32, w)
    w.mul_(2.0)
    d.sum().backward()
    assert float(ms[0].grad.abs().max()) > 0


@pytest.mark.parametrize("case", ["2d-cpml", "3d-cpml"])
def test_the_run_keeps_no_copy_of_the_wavelets(case):
    """The forward's peak over what the caller holds, his wavelets included, does
    not grow with their length (a copy adds nsrc values a step)."""
    n, short, long = 4000, 500, 1000
    equation, abcn, _ = CASES[case]
    shape = (21, 17, 25) if equation is AcousticSEM3D else (21, 25)
    rng = np.random.default_rng(0)
    pts = np.stack([rng.uniform(2, s - 3, (1, n)) for s in shape[::-1]], -1)
    vp = torch.full(shape, 2400.0, device="cuda")
    requested = lambda k: torch.cuda.memory_stats()[f"requested_bytes.all.{k}"]
    peak = {}
    for nt in (short, long):
        p = PropSEM(equation, shape=shape, dh=20.0, dt=1e-3, nt=nt, n_order=4, abcn=abcn,
                    free_surface=False, f_dominant=8.0, dev="cuda", dtype=torch.float32,
                    impl="c")
        w = torch.randn(n, nt, device="cuda")
        with torch.no_grad():
            p(w, pts, pts[:, :2], models=[vp])           # builds the source table
            torch.cuda.reset_peak_memory_stats()
            at = requested("current")
            p(w, pts, pts[:, :2], models=[vp])
        peak[nt] = requested("peak") - at
        del p, w
    assert peak[long] - peak[short] < 0.1 * n * (long - short) * 4
