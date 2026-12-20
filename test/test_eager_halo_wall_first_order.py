"""The eager first-order steps keep every field zero on the grid-edge halo, between the half steps too.

The compiled velocity and stress kernels both skip the outermost ``so // 2`` cells of the runtime
grid, so every staggered-grid stencil there reads zeros.  The eager step used to update those cells,
and the stress half read the velocities it had just written into them: in a fast medium, whose
waves cross the absorbing pad with little loss, the record came out different from ``impl='c'``
(Elastic 2-D at 4500 m/s, pad 20: 2e-4 relative).  A class with
``FirstOrderEquation.HALO_WALL_IN_STEP`` now zeroes the velocities after the velocity half step and
the stresses after the stress half step, so no derivative ever sees a nonzero halo cell.
"""
import numpy as np
import pytest
import torch

from sweep.equations import get_equation
from sweep.operators.general import StaggeredDerivative
from sweep.propagator.options import BoundarySaving, EagerOptions, Full
from sweep.propagator.torch import PropTorch

from conftest import ricker

NT, DT, ABCN, ORDER, VP = 100, 1e-3, 3, 4, 4500.0
SHAPE = {2: (16, 18), 3: (10, 11, 12)}
CLASSES = ["Elastic", "ElasticBorn", "ElasticVRR", "ElasticTTISG", "ViscoElastic", "DASMu",
           "AcousticVTI1st", "Elastic3D", "DASMu3D", "AcousticVTI1st3D", "ElasticTTISG3D"]
FREE_SURFACE = ["Elastic", "ElasticVRR", "ViscoElastic", "DASMu", "Elastic3D"]
# the fields a staggered derivative reads (memory variables and DAS strains are pointwise)
STENCIL_FIELDS = {"vx", "vy", "vz", "px", "pz", "sxx", "syy", "szz", "sxy", "sxz", "syz", "sH", "sV",
                  "svx", "svz", "ssxx", "sszz", "ssxz"}


def _wavelet():
    return torch.tensor(ricker(NT, DT, 30.0, 0.04))


def _models(names, shape):
    one = torch.ones(shape)
    base = {"vp": VP, "vp0": VP, "vs": VP / 1.8, "vs0": VP / 1.8, "rho": 2000.0,
            "dvp": 20.0, "dvs": 10.0, "drho": 5.0, "Rp_x": 0.0, "Rp_z": 0.0, "Rs_x": 0.0, "Rs_z": 0.0,
            "Qp": 60.0, "Qs": 40.0, "epsilon": 0.1, "delta": 0.05, "gamma": 0.05, "theta": 0.3, "phi": 0.0}
    return [base[n] * one for n in names]


def _prop(name, memory=None, **kw):
    eq = get_equation(name)(spatial_order=ORDER, device="cpu")
    shape = SHAPE[eq.ndim]
    p = PropTorch(eq, impl="eager", shape=shape, dh=10.0, dt=DT, nt=NT, abcn=ABCN, dev="cpu",
                  memory=memory or Full(),
                  eager_options=EagerOptions(use_compile=False, store_last_wavefield=True), **kw)
    c = [s // 2 for s in shape[::-1]]
    src = np.array([c])
    rec = np.array([[[ix] + c[1:-1] + [shape[0] - 2] for ix in range(shape[-1])]])
    return p, eq, src, rec, shape


@pytest.fixture
def stencil_inputs(monkeypatch):
    """Every grid-shaped field a staggered derivative reads during the run: the largest |u| on the
    outermost ``ORDER // 2`` cells, and on the cell just inside.  Above a free surface the image
    method fills those rows with the mirrored field on purpose; ``skip_top`` leaves them out."""
    seen = {"halo": 0.0, "inside": 0.0, "skip_top": False}
    orig = StaggeredDerivative._apply
    halo = ORDER // 2

    def _apply(self, u, kernels, h=None, axis=None):
        nd = self.ndim
        if u.dim() >= nd and min(u.shape[-nd:]) > 2 * halo + 2:
            for ax in range(-nd, 0):
                n = u.shape[ax]
                for band, cell in ((0, halo), (n - halo, n - halo - 1)):
                    if seen["skip_top"] and ax == -nd and band == 0:
                        continue   # the free-surface image rows, which the compiled kernels mirror too
                    seen["halo"] = max(seen["halo"], float(u.narrow(ax, band, halo).abs().max()))
                    seen["inside"] = max(seen["inside"], float(u.select(ax, cell).abs().max()))
        return orig(self, u, kernels, h=h, axis=axis)

    monkeypatch.setattr(StaggeredDerivative, "_apply", _apply)
    return seen


@pytest.mark.parametrize("fs", [False, True])
@pytest.mark.parametrize("name", CLASSES)
def test_no_stencil_reads_a_nonzero_halo_cell(name, fs, stencil_inputs):
    if fs and name not in FREE_SURFACE:
        pytest.skip("no free surface for this class")
    p, eq, src, rec, shape = _prop(name, free_surface=fs)
    assert eq.HALO_WALL_IN_STEP
    stencil_inputs["skip_top"] = fs
    with torch.no_grad():
        p(_wavelet(), src, rec, models=_models(list(eq.models), shape))
    assert stencil_inputs["inside"] > 0, "the wave has not reached the grid edge, the test says nothing"
    assert stencil_inputs["halo"] == 0, f"a stencil read {stencil_inputs['halo']:.3e} on the grid-edge halo"
    impl = p._backend_impl
    for n, f in zip(impl.wavefield_names, impl.last_wavefields):
        if n not in STENCIL_FIELDS:
            continue
        assert float(f[..., ~eq.halo_keep].abs().max()) == 0, f"{n} is nonzero on the grid-edge halo"


@pytest.mark.parametrize("name", ["Elastic", "ElasticVRR", "DASMu", "Elastic3D"])
def test_boundary_saving_gives_the_full_record_and_gradient(name):
    """Boundary saving runs the walled forward step and reconstructs the interior without it.  The
    gradient is compared inside the outermost two physical cells: on them boundary saving differs
    from the full tape by ~1e-3 of the maximum with or without the wall (the reconstruction shell
    on this thin pad)."""
    out = []
    for memory in (Full(), BoundarySaving()):
        p, eq, src, rec, shape = _prop(name, memory=memory)
        models = [m.clone().requires_grad_(True) for m in _models(list(eq.models), shape)]
        d = p(_wavelet(), src, rec, models=models)
        d.square().sum().backward()
        out.append((d.detach(), models[0].grad.clone()))
    (d_full, g_full), (d_bs, g_bs) = out
    torch.testing.assert_close(d_bs, d_full, rtol=0, atol=1e-6 * float(d_full.abs().max()))
    inner = (Ellipsis,) + (slice(2, -2),) * g_full.dim()
    torch.testing.assert_close(g_bs[inner], g_full[inner], rtol=0, atol=1e-4 * float(g_full.abs().max()))
