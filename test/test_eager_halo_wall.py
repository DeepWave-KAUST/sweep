"""The eager step keeps the next wavefield of a second-order equation zero on the grid-edge halo.

The compiled kernels never step the outermost ``so // 2`` cells of the runtime grid, so the
wavefield stays zero there, a ``u = 0`` wall one halo out.  The eager step used to update those
cells like any other, and through a thin absorbing pad the record came out different from
``impl='c'``.  Now ``h1`` (and the scattered ``sh1``) stays zero on that halo on every face:
free-surface faces, absorbing faces and faces with a pad of width 0 alike, with the full grid or
CPML strips, and under boundary saving with the same record as ``memory=Full()``.
"""
import numpy as np
import pytest
import torch

from sweep.equations import Acoustic, Acoustic3D, AcousticBorn, AcousticBorn3D, AcousticVRZ
from sweep.propagator.options import BoundarySaving, EagerOptions, Full
from sweep.propagator.torch import PropTorch

from conftest import ricker

NT, DT, ABCN, ORDER = 120, 1e-3, 3, 4


def _wavelet(nt, dt, f0=30.0):
    return torch.tensor(ricker(nt, dt, f0, 1.2 / f0))


CASES = {
    "acoustic2d": (Acoustic, (16, 18), {}),
    "acoustic2d_fs": (Acoustic, (16, 18), dict(free_surface=True)),
    "acoustic2d_pml0": (Acoustic, (16, 18), dict(abcn=(ABCN, ABCN, 0, ABCN))),
    "born2d": (AcousticBorn, (16, 18), {}),
    "vrz2d": (AcousticVRZ, (16, 18), {}),
    "acoustic3d": (Acoustic3D, (10, 11, 12), {}),
    "born3d_fs": (AcousticBorn3D, (10, 11, 12), dict(free_surface=True)),
}


def _models(cls, shape):
    g = torch.Generator().manual_seed(0)
    vp = 2000 + 300 * torch.rand(shape, generator=g)
    if cls in (AcousticBorn, AcousticBorn3D):
        return [vp, 0.1 * torch.randn(shape, generator=g)]
    if cls is AcousticVRZ:
        return [vp, 1800 * vp]
    return [vp]


def _run(name, memory=None, strips=None):
    cls, shape, kw = CASES[name]
    kw = dict(kw)
    abcn = kw.pop("abcn", ABCN)
    p = PropTorch(cls(ORDER, device="cpu"), impl="eager", shape=shape, dh=10.0, dt=DT, nt=NT, abcn=abcn, dev="cpu",
                  memory=memory or Full(),
                  eager_options=EagerOptions(use_compile=False, cpml_strips=strips, store_last_wavefield=True), **kw)
    nd = len(shape)
    if nd == 3:
        src = np.array([[shape[2] // 2, shape[1] // 2, shape[0] // 2]])
        rec = np.array([[[ix, shape[1] // 2, 0] for ix in range(shape[2])]])
    else:
        src = np.array([[shape[1] // 2, shape[0] // 2]])
        rec = np.array([[[ix, 0] for ix in range(shape[1])]])
    d = p(_wavelet(NT, DT), src, rec, models=_models(cls, shape))
    impl = p._backend_impl
    return d.detach(), {n: f.detach() for n, f in zip(impl.wavefield_names, impl.last_wavefields)}


def _halo_and_inside(u, halo):
    """The largest |u| on the outermost ``halo`` cells of any face, and on the cell just inside."""
    nd = u.dim() - 2
    on, inside = 0.0, 0.0
    for axis in range(-nd, 0):
        n = u.shape[axis]
        for band, cell in ((slice(0, halo), halo), (slice(n - halo, n), n - halo - 1)):
            on = max(on, float(u.narrow(axis, band.start, band.stop - band.start).abs().max()))
            inside = max(inside, float(u.select(axis, cell).abs().max()))
    return on, inside


@pytest.mark.parametrize("name", sorted(CASES))
def test_next_wavefield_stays_zero_on_the_grid_edge_halo(name):
    _, fields = _run(name)
    for field in ("h1", "sh1"):
        if field in fields:
            on, inside = _halo_and_inside(fields[field], ORDER // 2)
            assert inside > 0, f"{field}: the wave has not reached the edge, the test says nothing"
            assert on == 0, f"{field} is {on:.3e} on the grid-edge halo"


@pytest.mark.parametrize("strips", [False, True])
def test_strips_keep_the_halo_wall(strips):
    d_s, f_s = _run("acoustic3d", strips=strips)
    d_f, _ = _run("acoustic3d", strips=False)
    assert _halo_and_inside(f_s["h1"], ORDER // 2)[0] == 0
    assert torch.equal(d_s, d_f)


@pytest.mark.parametrize("name", ["acoustic2d", "born2d", "acoustic3d"])
def test_boundary_saving_steps_the_same_wall(name):
    d_full, _ = _run(name, memory=Full())
    d_bs, _ = _run(name, memory=BoundarySaving())
    torch.testing.assert_close(d_bs, d_full, rtol=0, atol=1e-6 * float(d_full.abs().max()))
