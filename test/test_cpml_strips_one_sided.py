"""CPML strips when an axis has an absorbing layer on one side only.

With a free surface (or a zero-width PML) on one face of an axis, the axis has one absorbing
band, and on a grid shallower than the band it reaches past mid-axis.  The strips must still
hold the whole band in one strip: grad(a psi) of a second-order CPML reads psi across the band,
so a band cut in two loses its neighbours' psi at the cut.  Uncompiled, the strips give the
full-grid numbers bit for bit (as in test_eager_cpml_strips_default.py), here too.
"""
import numpy as np
import pytest
import torch

from sweep.equations import Acoustic, Acoustic3D, AcousticBorn3D, Elastic3D
from sweep.equations._cpml import _extent
from sweep.propagator.options import EagerOptions, Full
from sweep.propagator.torch import PropTorch

from conftest import ricker

NT, DT, ABCN = 40, 1e-3, 6


def _wavelet(nt, dt, f0=25.0):
    return torch.tensor(ricker(nt, dt, f0, 1.2 / f0))


@pytest.mark.parametrize("live, widths", [
    ([0] * 6 + [1] * 12, (0, 12)),            # one band past mid-axis: one strip
    ([1] * 12 + [0] * 6, (12, 0)),
    ([1] * 4 + [0] * 6 + [1] * 8, (4, 8)),    # two bands: unchanged
    ([1] * 3 + [0] * 2 + [1] * 13, (3, 13)),  # two bands, gap off-centre
])
def test_extent_keeps_a_band_whole(live, widths):
    assert _extent(torch.tensor(live, dtype=torch.bool)) == widths


CASES = {
    "acoustic3d_fs": (Acoustic3D, (6, 9, 10), dict(free_surface=True), 1),
    "born3d_fs": (AcousticBorn3D, (6, 9, 10), dict(free_surface=True), 2),
    "elastic3d_fs": (Elastic3D, (6, 9, 10), dict(free_surface=True, source_type=["sxx", "syy", "szz"],
                                                 receiver_type=["vz"]), 3),
    "acoustic2d_bottom": (Acoustic, (6, 20), dict(free_surface=("bottom",)), 1),
    "acoustic2d_pml0": (Acoustic, (20, 6), dict(abcn=(ABCN, ABCN, 0, ABCN)), 1),
}


def _run(name, strips, grad):
    cls, shape, kw, nmodel = CASES[name]
    kw = dict(kw)
    abcn = kw.pop("abcn", ABCN)
    p = PropTorch(cls(4, device="cpu"), impl="eager", shape=shape, dh=10.0, dt=DT, nt=NT, abcn=abcn, dev="cpu",
                  memory=Full(), eager_options=EagerOptions(use_compile=False, cpml_strips=strips), **kw)
    g = torch.Generator().manual_seed(0)
    vp = 2000 + 300 * torch.rand(shape, generator=g)
    if cls is Elastic3D:
        models = [vp, vp / 1.8, 1800 + 200 * torch.rand(shape, generator=g)]
    else:
        models = [vp] + [0.1 * torch.randn(shape, generator=g) for _ in range(nmodel - 1)]
    models = [m.requires_grad_(grad) for m in models]
    nd = len(shape)
    if nd == 3:
        src = np.array([[shape[2] // 2, shape[1] // 2, 2]])
        rec = np.array([[[ix, shape[1] // 2, iz] for ix in range(1, shape[2] - 1, 2) for iz in range(shape[0])]])
    else:
        src = np.array([[shape[1] // 2, shape[0] // 2]])
        rec = np.array([[[ix, iz] for ix in range(shape[1]) for iz in range(shape[0])]])
    d = p(_wavelet(NT, DT), src, rec, models=models)
    if not grad:
        return d.detach(), None
    d.square().sum().backward()
    return d.detach(), [m.grad for m in models]


@pytest.mark.parametrize("name", sorted(CASES))
def test_one_sided_axis_strips_give_the_full_grid_numbers(name):
    d_s, g_s = _run(name, True, True)
    d_f, g_f = _run(name, False, True)
    assert d_f.abs().max() > 0
    assert torch.equal(d_s, d_f)
    for a, b in zip(g_s, g_f):
        assert torch.equal(a, b)
