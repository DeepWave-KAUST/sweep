"""The compiled core's space-lag cube pairs the adjoint with the forward field
of the same time sample: it equals the space-lag gathers summed by a condition
registered on the eager backend, whose forward field at step ``t`` is the one the
record's sample ``t`` was read off.

The cube used to take the forward field two steps earlier (the level the
reconstruction had just written, without that step's source in 3-D): 0.18 to
0.24 off the eager gathers, relative, on these cases' larger twins.  Turning
the cube on leaves the gradient bit-identical.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sweep.equations import Acoustic, Acoustic3D
from sweep.propagator import BoundarySaving, PropTorch

from conftest import ricker

DEV = "cuda"
ORDER, DH, DT, NT, ABCN, LAG = 4, 10.0, 1e-3, 300, 16, 4
CASES = {"acoustic2d": (Acoustic, (48, 64)), "acoustic3d": (Acoustic3D, (28, 24, 36))}


def _binding_ready():
    if not torch.cuda.is_available():
        return False
    try:
        from sweep import is_torch_binding_available
        return bool(is_torch_binding_available())
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _binding_ready(), reason="needs the CUDA binding")


def _survey(shape):
    nz, nx = shape[0], shape[-1]
    mid = [] if len(shape) == 2 else [shape[1] // 2]
    vp = np.full(shape, 2000.0, np.float32)
    vp[nz // 2:] = 2500.0
    src = np.array([[nx // 2, *mid, 3]], np.int64)
    rec = np.array([[[x, *mid, 3] for x in range(4, nx - 4, 3)]], np.int64)
    wavelet = ricker(NT, DT, 20.0, 0.05).astype(np.float32)
    adjoint = torch.randn((1, NT, rec.shape[1], 1), generator=torch.Generator().manual_seed(3))
    # Three-sample running mean: the cube is compared in the band the grid carries.
    adjoint = (adjoint + adjoint.roll(1, 1) + adjoint.roll(2, 1)) / 3.0
    return vp, wavelet, src, rec, adjoint.to(DEV)


def _compiled(name, adcig=True):
    cls, shape = CASES[name]
    vp, wavelet, src, rec, adjoint = _survey(shape)
    prop = PropTorch(cls(spatial_order=ORDER, device=DEV), backend="torch", impl="c",
                     shape=shape, dh=DH, dt=DT, nt=NT, abcn=ABCN, B=1, dev=DEV,
                     memory=BoundarySaving(storage="gpu"))
    prop.compute_adcig = adcig
    prop.adcig_max_lag = LAG
    model = torch.tensor(vp, device=DEV, requires_grad=True)
    (prop(wavelet, src[None], rec, models=[model]) * adjoint).sum().backward()
    cube = prop.adcig.detach().reshape(2 * LAG + 1, *shape) if adcig else None
    return cube, model.grad.detach().clone()


class _SpaceLag:
    """``E(h, ..., x) = sum_t u_s(x - h, t) u_r(x + h, t)`` on the model cells;
    fields outside the model count as zero."""

    def __init__(self, shape):
        self.shape = shape
        self.gathers = 0.0

    def _model_cells(self, fields):
        (u,) = fields.values()
        pad = [(n - m) // 2 for n, m in zip(u.shape[-len(self.shape):], self.shape)]
        return u.detach()[(0, 0, *(slice(p, p + m) for p, m in zip(pad, self.shape)))]

    def __call__(self, forward, adjoint, models, dt, dh):
        us, ur = self._model_cells(forward), self._model_cells(adjoint)
        nx = us.shape[-1]
        cube = us.new_zeros((2 * LAG + 1, *us.shape))
        for i, lag in enumerate(range(-LAG, LAG + 1)):
            a = abs(lag)
            cube[i][..., a:nx - a] = (us[..., a - lag:nx - a - lag] * ur[..., a + lag:nx - a + lag])
        self.gathers = self.gathers + cube
        (uf,), (ub,) = forward.values(), adjoint.values()
        return uf * ub


def _eager(name):
    cls, shape = CASES[name]
    vp, wavelet, src, rec, adjoint = _survey(shape)
    tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    try:
        prop = PropTorch(cls(spatial_order=ORDER, device=DEV, backend="torch"), shape=shape,
                         dh=DH, dt=DT, nt=NT, abcn=ABCN, dev=DEV, impl="eager",
                         use_compile=False, memory=BoundarySaving())
        cond = _SpaceLag(shape)
        prop.register_gradient("vp", cond, mode="imaging")
        prop.imaging(torch.tensor(wavelet, device=DEV), src, rec,
                     models=[torch.tensor(vp, device=DEV)], adjoint_source=adjoint)
    finally:
        torch.backends.cudnn.allow_tf32 = tf32
    return cond.gathers


@pytest.mark.parametrize("name", list(CASES))
def test_the_cube_is_the_same_sample_cross_correlation(name):
    """Away from the model edges, where the compiled cube also reads the
    absorbing layers that the eager gathers take as zero."""
    cube, _ = _compiled(name)
    gathers = _eager(name)
    inner = (slice(None),) * (cube.dim() - 1) + (slice(LAG, -LAG),)
    a, b = gathers[inner].double(), cube[inner].double()
    assert b.abs().max() > 0
    assert float((a - b).norm() / b.norm()) < 2e-3


@pytest.mark.parametrize("name", list(CASES))
def test_the_cube_does_not_touch_the_gradient(name):
    _, with_cube = _compiled(name)
    _, without = _compiled(name, adcig=False)
    assert torch.equal(with_cube, without)
