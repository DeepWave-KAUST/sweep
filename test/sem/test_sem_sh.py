"""ElasticSHSEM2DDeformed: SH waves (SPECFEM2D's P_SV = .false.).

test/sem/specfem_compare/run_compare_box.py checks it against SPECFEM2D; here: its surface is
traction-free (a free top doubles the field instead of zeroing it), it is the potential form's
operators with ``vp = vs`` and the density ``1 / (rho vs^2)``, and the gradients in ``vs`` and
``rho`` exist. Its boundary-saved gradients are the full tape's to 1e-12 in
test_sem_acoustic_bs_exact.py.

On CUDA, impl='c' runs it on the potential form's kernels, its own row of the dispatch: the
records ``u_y`` and ``vy`` and the gradients in ``vs`` and ``rho`` against eager in float64,
with a C-PML and in the bare box; the shot batch and per-shot models against the per-shot
loop; boundary saving against the full tape, with fp32, bf16 and int8 rings; the graphed
gradient against the plain call. Its illumination against eager is in
test_sem_illumination.py.
"""
import numpy as np
import pytest
import torch

from sweep.propagator import BoundarySaving, EagerOptions, Full
from sweep.sem import AcousticPotentialSEM2D, ElasticSHSEM2DDeformed, PropSEM, prop_c
from sweep.sem.prop_c import sem_c_available

SHAPE, DT, NT = (41, 81), 6e-4, 400
F64 = torch.float64

needs_c = pytest.mark.skipif(not (torch.cuda.is_available() and sem_c_available()),
                             reason="needs CUDA + the compiled sweep._C SEM binding")


def _prop(equation=ElasticSHSEM2DDeformed, **kw):
    kw = {"memory": Full(), "eager_options": EagerOptions(use_compile=False), "abcn": 16,
          "free_surface": True, **kw}
    return PropSEM(equation, shape=SHAPE, dh=10.0, dt=DT, n_order=4, f_dominant=10.0, dev="cpu",
                   dtype=F64, impl="eager", **kw)


def _shot(prop, models, z_rec=0.0):
    t = np.arange(NT) * DT - 0.1
    a = (np.pi * 10.0 * t) ** 2
    w = torch.from_numpy((1 - 2 * a) * np.exp(-a))
    rx = np.arange(10.0, 71.0, 10.0)
    rec = np.stack([rx, np.full_like(rx, z_rec)], 1)[None]
    return prop(w, np.array([[40.3, 20.6]]), rec, models=models)


def _models(grad=False):
    z = torch.linspace(0.0, 1.0, SHAPE[0], dtype=F64)[:, None].expand(SHAPE)
    return [(1300.0 + 200.0 * z).clone().requires_grad_(grad),
            torch.full(SHAPE, 2100.0, dtype=F64, requires_grad=grad)]


def test_the_surface_is_traction_free():
    # on the free top the SH field is not zero (as an acoustic pressure-release surface is)
    seis = _shot(_prop(receiver_type=["u_y"]), _models(), z_rec=0.0)
    assert seis.abs().max() > 0
    # and it is the potential form's operators, with no Dirichlet nodes
    vs, rho = _models()
    sh = _prop()._build_eq([vs, rho])
    pot = AcousticPotentialSEM2D.build(sh.mesh, sh.vp_e, sh.rho_e, dirichlet=(), cpml=sh.cpml)
    assert sh.dirichlet_idx.numel() == 0
    assert torch.equal(sh._inv_M, pot._inv_M) and torch.equal(sh._inv_rho, pot._inv_rho)


# --------------------------------------------------------------------------- #
# impl='c': the potential form's kernels
# --------------------------------------------------------------------------- #
# A unit force leaves u_y near 1e-10 here; scaled, the float32 fields are O(1).
SRC_AMP = 1e9
SRCS = np.array([[30.3, 20.6], [40.3, 20.6], [50.3, 20.6]])
REC_X = np.arange(10.0, 71.0, 5.0)
# 0.6 s: the direct wave crosses the receiver row and runs into the C-PML (in the bare box,
# comes back from the free sides and bottom); in 0.24 s (NT) it only reaches the receivers.
NT_C = 1000
# Bars on the relative L2 difference, each 9x to 40x what an A100 measured (in brackets, the
# largest over the cases below). impl='c' (float32) against eager (float64) [records 1.7e-5,
# gradients 4.9e-6; eager in float32 is as far, 1.9e-5 and 5.0e-6]. Two runs of the same
# kernels that differ in launch layout or in the order of the atomic sums only -- the shot
# batch and the per-shot loop, the fp32 boundary ring and the full tape, the graphed and the
# plain call [records 2.3e-5, gradients 5.5e-6; two identical calls, 2.3e-5 and 6.2e-6]. The
# bf16 and int8 rings [gradients 1.6e-4 and 1.8e-3]. A class on another equation's kernels is
# off by O(0.1) to O(1) (the visco classes on their parents': 0.30 and 0.55).
TOL_EAGER = 2e-4
TOL_SAME = 2e-4
TOL_RING = {"bf16": 2e-3, "int8": 2e-2}


def _wav(dtype=torch.float32):
    t = np.arange(NT_C) * DT - 0.1
    a = (np.pi * 10.0 * t) ** 2
    return torch.tensor((1 - 2 * a) * np.exp(-a) * SRC_AMP, dtype=dtype, device="cuda")


def _rec(nshots):
    r = np.stack([REC_X, np.zeros_like(REC_X)], 1)      # on the free top
    return np.repeat(r[None], nshots, 0)


def _models_c(dtype, nshots=None):
    """``vs`` graded in depth, ``rho`` varying along x; with ``nshots``, ``vs`` per shot."""
    z = torch.linspace(0.0, 1.0, SHAPE[0], dtype=dtype)[:, None]
    x = torch.arange(SHAPE[1], dtype=dtype)[None, :]
    vs = (1300.0 + 200.0 * z).expand(SHAPE)
    rho = (2100.0 + 150.0 * torch.sin(x / 7.0)).expand(SHAPE)
    if nshots is not None:
        vs = torch.stack([vs * (1.0 + 0.03 * b) for b in range(nshots)])
    return [m.to("cuda").clone().requires_grad_(True) for m in (vs, rho)]


def _solver(impl, **kw):
    kw = {"abcn": 16, "free_surface": True, "receiver_type": ["u_y", "vy"], "memory": Full(),
          **kw}
    if impl == "eager":
        kw.update(dtype=F64, eager_options=EagerOptions(use_compile=False))
    else:
        kw.update(dtype=torch.float32)
    p = PropSEM(ElasticSHSEM2DDeformed, shape=SHAPE, dh=10.0, dt=DT, n_order=4,
                f_dominant=10.0, dev="cuda", impl=impl, **kw)
    assert p.impl == impl
    return p


def _energy(seis):
    """The records' scale-free energy. Its adjoint source is the records, band-limited as a
    residual is. A broadband one brings the float32 round-off of the reverse march into the
    boundary-saved gradients: a white-noise weighting of the records, or records that end
    inside the arrival (``vy`` after 400 steps), leaves them about 1e-4 from the full tape,
    on impl='c' and on eager alike, against 5e-6 here."""
    return (seis ** 2).sum() / seis.detach().pow(2).sum()


def _run(solver, models, src):
    """The records and the gradients of their energy, both in float64."""
    seis = solver(_wav(models[0].dtype), src, _rec(len(src)), models=models)
    _energy(seis).backward()
    return seis.detach().double(), [m.grad.detach().double() for m in models]


def _rel(a, b):
    return float((a - b).norm() / b.norm())


@needs_c
@pytest.mark.parametrize("abcn", [16, 0], ids=["cpml", "bare"])
def test_impl_c_matches_eager(abcn):
    """``u_y``, ``vy`` and the gradients in ``vs`` and ``rho``: impl='c' against eager in
    float64, with a C-PML (free top) and in the bare box (every side free)."""
    sc, gc = _run(_solver("c", abcn=abcn), _models_c(torch.float32), SRCS[1:2])
    se, ge = _run(_solver("eager", abcn=abcn), _models_c(F64), SRCS[1:2])
    assert sc.shape == se.shape == (1, NT_C, len(REC_X), 2)
    for k, name in enumerate(("u_y", "vy")):
        assert _rel(sc[..., k], se[..., k]) < TOL_EAGER, (name, _rel(sc[..., k], se[..., k]))
    for name, a, b in zip(("vs", "rho"), gc, ge):
        assert _rel(a, b) < TOL_EAGER, (name, _rel(a, b))


def _spy_batch(monkeypatch):
    """Record each batched call: did it carry per-shot materials?"""
    calls, real = [], prop_c.sem_c_forward_shot_batch

    def spy(*a, **k):
        calls.append(k.get("materials") is not None)
        return real(*a, **k)

    monkeypatch.setattr(prop_c, "sem_c_forward_shot_batch", spy)
    return calls


@needs_c
@pytest.mark.parametrize("pershot", [False, True], ids=["shared_model", "pershot_vs"])
def test_the_shot_batch_matches_the_loop(monkeypatch, pershot):
    """Three shots over one receiver row run as one batched kernel sequence -- a per-shot
    ``vs`` as per-shot materials (Bm == B) -- and give the per-shot loop's records and
    gradients."""
    calls = _spy_batch(monkeypatch)
    nsh = len(SRCS) if pershot else None
    sb, gb = _run(_solver("c"), _models_c(torch.float32, nsh), SRCS)
    assert calls == [pershot], calls
    monkeypatch.setattr(prop_c, "sem_c_shot_batchable", lambda eq: False)
    sl, gl = _run(_solver("c"), _models_c(torch.float32, nsh), SRCS)
    assert calls == [pershot], "the loop took the batch"
    assert _rel(sb, sl) < TOL_SAME, _rel(sb, sl)
    for name, a, b in zip(("vs", "rho"), gb, gl):
        assert _rel(a, b) < TOL_SAME, (name, _rel(a, b))


@needs_c
@pytest.mark.parametrize("store,nshots", [(None, 1), (None, 3), ("bf16", 3), ("int8", 3)],
                         ids=["fp32", "fp32_batch", "bf16_batch", "int8_batch"])
def test_boundary_saving_matches_the_full_tape(monkeypatch, store, nshots):
    """BoundarySaving() on impl='c': the C-PML band ring, single shot and batched. The fp32
    ring gives the full tape's gradients to the run-to-run floor, bf16 and int8 rings stay
    close, and the kernels are handed the ring and the precision asked for."""
    flags, real = [], prop_c._bs_flags
    monkeypatch.setattr(prop_c, "_bs_flags",
                        lambda *a: flags.append(real(*a)) or flags[-1])
    src = SRCS if nshots > 1 else SRCS[1:2]
    sf, gf = _run(_solver("c"), _models_c(torch.float32), src)
    mem = BoundarySaving() if store is None else BoundarySaving(storage_dtype=store)
    flags.clear()
    sb, gb = _run(_solver("c", memory=mem), _models_c(torch.float32), src)
    kind = {None: 0, "bf16": 1, "int8": 2}[store]
    assert flags and all(f["bs"] and f["bs_kind"] == kind for f in flags), flags
    assert _rel(sb, sf) < TOL_SAME, _rel(sb, sf)
    for name, a, b in zip(("vs", "rho"), gb, gf):
        assert _rel(a, b) < (TOL_SAME if store is None else TOL_RING[store]), (name, _rel(a, b))


@needs_c
def test_the_graphed_gradient_matches_the_call():
    """SEMGraphGradRunner replays the potential form's C-PML kernels for the SH form: its
    records and gradients are the plain call's."""
    from sweep.sem.cpml.acoustic import build_cpml
    from sweep.sem.graph_runner import SEMGraphGradRunner
    from sweep.sem.mesh.quad9 import build_axis_aligned_quad9
    from sweep.sem.prop_c import SEMCudaPropagator

    mesh = build_axis_aligned_quad9(nex=12, nez=8, x_max=600.0, z_max=400.0, n_order=4,
                                    dtype=torch.float32, device="cuda")
    cp = build_cpml(mesh, dt=DT, sides=("left", "right", "bottom"), pml_thickness_elements=2,
                    c_max=1500.0, f_dominant=10.0)
    kw = dict(dt=DT, nt=NT_C, source_xz=[(300.0, 150.0)],
              receiver_xz=[(x, 0.0) for x in range(150, 451, 50)])

    def equation():
        vs = (1300.0 + 0.5 * mesh.z_e).requires_grad_(True)
        rho = (2100.0 + 0.2 * mesh.x_e).requires_grad_(True)
        return ElasticSHSEM2DDeformed.build(mesh, vs, rho, cpml=cp), (vs, rho)

    def run(call):
        eq, models = equation()
        out = call(eq)
        _energy(out).backward()
        return out.detach().double(), [m.grad.double() for m in models]

    runner = SEMGraphGradRunner(SEMCudaPropagator.build(equation()[0], **kw))
    assert runner._recv_names == ("u_y",)
    wav = _wav()
    so, go = run(lambda eq: SEMCudaPropagator.build(eq, **kw).forward(wav))
    sg, gg = run(lambda eq: runner(wav, eq).clone())
    assert sg.shape == so.shape == (NT_C, 7, 1)
    assert _rel(sg, so) < TOL_SAME, _rel(sg, so)
    for name, a, b in zip(("vs", "rho"), gg, go):
        assert _rel(a, b) < TOL_SAME, (name, _rel(a, b))
