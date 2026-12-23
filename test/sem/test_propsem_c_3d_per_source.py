"""PropSEM 3-D impl='c' with a wavelet per source: the loops rewrite each step's
source pattern from every source's stamp and wavelet sample (sem2d/src_refresh.h on
the sem3d loops), in the forward, the adjoint and the boundary-saving reverse march.
Three sources, each its own time function (and on the elastics its own type), against
eager float64."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from sweep.propagator import BoundarySaving, EagerOptions
from sweep.sem import PropSEM
from sweep.sem.equations.acoustic3d import AcousticSEM3D
from sweep.sem.equations.acoustic3d_deformed import AcousticSEM3DDeformed
from sweep.sem.equations.elastic3d import ElasticSEM3D
from sweep.sem.equations.elastic3d_deformed import ElasticSEM3DDeformed
from sweep.sem.equations.elastic_vs3d import ElasticVSSEM3D
from sweep.sem.equations.elastic_tti_vs3d import ElasticTTISEM3DDeformed
from sweep.sem.equations.elastic_vs3d_deformed import ElasticVSSEM3DDeformed
from sweep.sem.equations.visco_elastic_vs3d import ViscoElasticVSSEM3DDeformed
from sweep.sem.prop_c import sem_c_available

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and sem_c_available()),
    reason="needs CUDA + compiled sweep._C SEM binding")

NZ, NY, NX = 21, 17, 25
DH, DT, NT, F0 = 20.0, 1.0e-3, 200, 8.0
# (x, y, z) grid indices, every point inside an element (elements are 4 cells)
PTS = np.array([[[10, 6, 6], [14, 9, 5], [6, 10, 9]]], dtype=np.int64)
_rix = np.arange(3, 23, 4)
REC = np.stack([_rix, np.full_like(_rix, 9), np.full_like(_rix, 3)], -1)[None]
# a force along z, an explosion, a force along x
EL_EACH = [["vz"], ["sxx", "syy", "szz"], ["vx"]]

CASES = [  # equation, source_type, abcn (grid cells), memory
    (AcousticSEM3D, None, 12, None),            # C-PML: the one-strip driver
    (AcousticSEM3D, None, 12, "boundary"),      # its reverse march
    (AcousticSEM3D, None, 0, None),             # bare
    (ElasticSEM3D, EL_EACH, 0, None),           # bare (no C-PML kernel)
    (ElasticVSSEM3D, EL_EACH, 12, None),        # velocity-stress, C-PML
    # under a topography (Hex27): the deformed stiffnesses, the same loops
    (AcousticSEM3DDeformed, None, 12, None),
    (ElasticSEM3DDeformed, EL_EACH, 0, None),
    (ElasticVSSEM3DDeformed, EL_EACH, 12, None),
    # the velocity-stress loop's anisotropic and attenuating forms
    (ElasticTTISEM3DDeformed, EL_EACH, 12, None),
    (ViscoElasticVSSEM3DDeformed, EL_EACH, 12, None),
]
ACOUSTIC = (AcousticSEM3D, AcousticSEM3DDeformed)


def _ztop_rows():
    """The surface row of each model column, (NY, NX): a 3-row hill."""
    y, x = np.meshgrid(np.arange(NY) * DH, np.arange(NX) * DH, indexing="ij")
    return 3.0 * np.exp(-(((x - NX * DH * 0.5) / 160.0) ** 2
                          + ((y - NY * DH * 0.5) / 140.0) ** 2))


def _wavelets():
    """Three time functions: a Ricker, minus it a little later, half of it."""
    t = np.arange(NT) * DT
    a = (np.pi * F0 * (t - 0.06)) ** 2
    w = torch.tensor((1 - 2 * a) * np.exp(-a), dtype=torch.float64)
    return torch.stack([w, -torch.roll(w, 17), 0.5 * w])


def _models(equation, dtype):
    z = torch.arange(NZ, dtype=torch.float64)[:, None, None]
    x = torch.arange(NX, dtype=torch.float64)[None, None, :]
    vp = (2200.0 + 15.0 * z + 120.0 * torch.sin(x / 7.0)).expand(NZ, NY, NX)
    ones = torch.ones(NZ, NY, NX, dtype=torch.float64)
    ms = [vp] if equation in ACOUSTIC else [vp, vp / 1.8, 2100.0 * ones]
    if equation is ElasticTTISEM3DDeformed:     # epsilon, delta, gamma, two angles
        ms += [0.2 * ones, 0.1 + 0.002 * x * ones, 0.12 * ones, 0.4 + 0.01 * z * ones,
               0.6 + 0.01 * x * ones]
    if equation is ViscoElasticVSSEM3DDeformed:  # Qp, Qs
        ms += [40.0 + 1.0 * z * ones, 25.0 + 0.5 * x * ones]
    return [m.to("cuda", dtype).contiguous().requires_grad_(True) for m in ms]


def _prop(equation, source_type, abcn, memory, impl, dtype):
    kw = {"eager_options": EagerOptions(use_compile=False)} if impl == "eager" else {}
    if source_type is not None:
        kw["source_type"] = source_type
    if equation not in (AcousticSEM3D, ElasticSEM3D, ElasticVSSEM3D):
        kw["topography"] = _ztop_rows()
    return PropSEM(equation, shape=(NZ, NY, NX), dh=DH, dt=DT, nt=NT, n_order=4,
                   free_surface=equation is not AcousticSEM3D, abcn=abcn,
                   f_dominant=F0, dev="cuda", dtype=dtype, impl=impl,
                   memory=BoundarySaving() if memory else None, **kw)


@pytest.mark.parametrize("equation, source_type, abcn, memory", CASES,
                         ids=["acoustic-cpml", "acoustic-cpml-bs", "acoustic-bare",
                              "elastic-bare", "elastic-vs-cpml", "acoustic-topo-cpml",
                              "elastic-topo-bare", "elastic-vs-topo-cpml", "tti-topo-cpml",
                              "visco-topo-cpml"])
def test_impl_c_takes_a_wavelet_per_source(equation, source_type, abcn, memory):
    W = _wavelets()
    out = {}
    for impl, dtype in (("eager", torch.float64), ("c", torch.float32)):
        p = _prop(equation, source_type, abcn, memory, impl, dtype)
        assert p.impl == impl
        ms = _models(equation, dtype)
        d = p(W.to("cuda", dtype), PTS, REC, models=ms)
        if impl == "eager":
            r = torch.randn(d.shape, generator=torch.Generator().manual_seed(1),
                            dtype=torch.float64).cuda()
        g = torch.autograd.grad((d.double() * r).sum(), ms)
        out[impl] = d.detach().double().cpu(), [x.double().cpu() for x in g]
    (d_e, g_e), (d_c, g_c) = out["eager"], out["c"]
    scale = float(d_e.abs().max())
    assert scale > 0
    err = float((d_c - d_e).abs().max())
    assert err <= 1e-4 * scale, f"records: c vs eager {err / scale:.2e}"
    for a, b in zip(g_c, g_e):
        rel = float((a - b).norm() / b.norm())
        assert rel < 1e-3, f"gradient: c vs eager {rel:.2e}"


def test_the_sources_keep_their_own_wavelets():
    """The per-source run is the sum of three one-source runs on impl='c' (to the
    atomics' noise), and not the shared-wavelet run of the first source's wavelet."""
    W = _wavelets().float().cuda()
    with torch.no_grad():
        p = _prop(AcousticSEM3D, None, 12, None, "c", torch.float32)
        ms = [m.detach() for m in _models(AcousticSEM3D, torch.float32)]
        one = p(W, PTS, REC, models=ms)
        alone = sum(_prop(AcousticSEM3D, None, 12, None, "c", torch.float32)(
            W[k], PTS[:, k:k + 1], REC, models=ms) for k in range(3))
        shared = p(W[0], PTS, REC, models=ms)
    scale = float(alone.abs().max())
    assert scale > 0
    assert float((one - alone).abs().max()) <= 1e-5 * scale
    assert float((one - shared).abs().max()) > 0.1 * scale


def test_one_propagator_runs_again_and_again():
    """One low-level propagator: two per-source runs before either backward, a
    shared run between them. The loops write every step's pattern into one
    buffer (no copy of it a run), so each run and gradient has to be the one a
    fresh propagator gives (to the atomics' noise)."""
    from sweep.sem import build_hex8_mesh
    from sweep.sem.prop_c import SEMCudaPropagator
    L = [(n - 1) * DH for n in (NX, NY, NZ)]
    mesh = build_hex8_mesh((NX - 1) // 4, (NY - 1) // 4, (NZ - 1) // 4, *L, n_order=4,
                           dtype=torch.float32)
    vp = torch.full_like(mesh.z_e, 2400.0).requires_grad_(True)
    ms = [vp, torch.full_like(vp, 1300.0), torch.full_like(vp, 2100.0)]
    eq = ElasticSEM3D.build(mesh, *ms)
    pts = [tuple(float(v) * DH for v in p) for p in PTS[0]]
    build = lambda: SEMCudaPropagator.build(
        eq, dt=DT, nt=NT, source_xz=pts, receiver_xz=[(9 * DH + 3.0, 9 * DH + 3.0, 50.0)],
        source_kinds=["force"] * 3, source_payloads=[(0.0, 0.0, 1.0), (1.0, 0.0, 0.0),
                                                     (0.0, 1.0, 0.5)])
    W = _wavelets().float().cuda()
    waves = (W, W[0], W.flip(0))
    r = torch.linspace(0.4, 1.6, NT)[:, None, None]
    grad = lambda d: torch.autograd.grad((d.cpu() * r).sum(), vp,
                                         retain_graph=True)[0].double()
    prop = build()
    runs = [prop.forward(w) for w in waves]
    got = [grad(d) for d in runs]                # all forwards first, then the backwards
    for w, d, g in zip(waves, runs, got):
        d1 = build().forward(w)
        g1 = grad(d1)
        assert float(d1.detach().abs().max()) > 0 and float(g1.abs().max()) > 0
        assert float((d - d1).detach().norm() / d1.detach().norm()) < 1e-5
        assert float((g - g1).norm() / g1.norm()) < 1e-5


def test_impl_c_refuses_what_a_wavelet_per_source_does_not_carry():
    from sweep.sem.dd import SEMModelParallel, StripTopology
    W = _wavelets().float().cuda()
    ms = [m.detach() for m in _models(AcousticSEM3D, torch.float32)]
    p = _prop(AcousticSEM3D, None, 12, None, "c", torch.float32)
    with pytest.raises(NotImplementedError, match="gradient of a wavelet per source"):
        p(W.clone().requires_grad_(True), PTS, REC, models=ms)
    # two strips: the table's rows would be split across the cut
    dd = SEMModelParallel(p, StripTopology(2))
    with pytest.raises(NotImplementedError, match="a wavelet per source"):
        dd(W, 0, [1, 2], ms)
