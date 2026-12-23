"""The potential form's C-PML with its flux memories on the band elements
(``cpml_form="element"``, AcousticPotentialSEM2D and ElasticSHSEM2DDeformed's default;
SEM DD builds the nodal form): where the memories live, the records before the layer is
reached, the gradient against central differences, boundary saving and checkpointing
against the full tape, the shot batch against single shots, and impl='c' against eager and
its GPU memory against the nodal form's.

Its agreement with SPECFEM2D is in test_sem_specfem_import.py.
"""
import numpy as np
import pytest
import torch

from sweep.propagator import BoundarySaving, Ckpt, EagerOptions, Full
from sweep.sem import AcousticElasticSEM2D, AcousticPotentialSEM2D, ElasticSHSEM2DDeformed, PropSEM

F64 = torch.float64
SHAPE, DH, DT, NT, F0, ABCN = (25, 41), 10.0, 6e-4, 300, 15.0, 8
ELEMENT = {"cpml_form": "element"}


def _prop(eq, form="element", memory=None, **kw):
    kw = {"memory": memory or Full(), "eager_options": EagerOptions(use_compile=False),
          "abcn": ABCN, "free_surface": True, "f_dominant": F0, "dev": "cpu", "dtype": F64,
          "impl": "eager", "equation_options": {"cpml_form": form}, **kw}
    if eq is ElasticSHSEM2DDeformed:
        kw.setdefault("receiver_type", ["u_y"])
    return PropSEM(eq, shape=SHAPE, dh=DH, dt=DT, n_order=4, **kw)


def _models(eq, grad=False):
    z = torch.linspace(0.0, 1.0, SHAPE[0], dtype=F64)[:, None]
    x = torch.arange(SHAPE[1], dtype=F64)[None, :]
    if eq is AcousticPotentialSEM2D:
        ms = [(1500.0 + 300.0 * z + 40.0 * torch.sin(x / 5.0)).expand(SHAPE)]
    else:
        ms = [(1200.0 + 200.0 * z + 30.0 * torch.sin(x / 5.0)).expand(SHAPE),
              (2100.0 + 150.0 * torch.cos(x / 7.0) + 0.0 * z).expand(SHAPE)]
    return [m.clone().requires_grad_(grad) for m in ms]


def _wav(nt=NT):
    t = np.arange(nt) * DT - 1.2 / F0
    a = (np.pi * F0 * t) ** 2
    return torch.from_numpy((1 - 2 * a) * np.exp(-a))


SRCS = np.array([[12.0, 6.0], [20.0, 8.0], [30.0, 5.0]])      # grid cells (x, z)


def _rec(n=1):
    rx = np.arange(2.0, 40.0, 4.0)
    return np.repeat(np.stack([rx, np.full_like(rx, 1.0)], 1)[None], n, 0)


def _loss(prop, models, src=SRCS[1:2], nt=NT):
    d = prop(_wav(nt).to(models[0]), src, _rec(len(src)), models=models)
    return 0.5 * (d * d).sum(), d


@pytest.mark.parametrize("eq", [AcousticPotentialSEM2D, ElasticSHSEM2DDeformed])
def test_the_memories_live_on_the_band_elements(eq):
    p = _prop(eq)
    built = p._build_eq([m.detach() for m in _models(eq)])
    assert built.cpml_form == "element"
    band, E, g = built.band_elements, built.mesh.n_elements, built.mesh.ngll
    assert 0 < band.numel() < E
    # every element where the layer's recursion acts, and no other
    ib = built.mesh.ibool
    act = ((built.cpml.b_x[ib] != 0) | (built.cpml.b_z[ib] != 0)).reshape(E, -1).any(1)
    assert torch.equal(torch.nonzero(act).reshape(-1), band)
    state = built.init_state(DT, "cpu", F64)
    names = [s.name for s in built.field_specs]
    for k in ("psi_x", "psi_z"):
        assert state[names.index(k)].shape == (band.numel(), g, g)
    for k in ("zeta_x", "zeta_z"):
        assert state[names.index(k)].shape == (built.mesh.n_global,)
    # the class's own layout is untouched
    assert all(s.layout == "global" for s in eq.field_specs)


@pytest.mark.parametrize("eq", [AcousticPotentialSEM2D, ElasticSHSEM2DDeformed])
def test_the_records_are_the_nodal_forms_until_the_layer_answers(eq):
    """The forms differ only in the layer: the records agree to round-off until the layer's
    echo reaches the surface, and part after it."""
    with torch.no_grad():
        a = _loss(_prop(eq, "element"), _models(eq), nt=700)[1][0, :, :, 0]
        b = _loss(_prop(eq, "nodal"), _models(eq), nt=700)[1][0, :, :, 0]
    pk = b.abs().max()
    early = 120                     # the direct wave is in, the echo not yet
    assert float((a[:early] - b[:early]).abs().max() / pk) < 1e-12
    assert float((a - b).abs().max() / pk) > 1e-6


@pytest.mark.parametrize("eq", [AcousticPotentialSEM2D, ElasticSHSEM2DDeformed])
def test_the_gradient_is_the_finite_difference(eq):
    """Each model along its own random direction off the grid's outermost ring, in float64.
    The layer's models are that ring's, carried outward, and acoustic ``vp`` also sets the
    layer's damping (its largest value): perturbing the ring moves both forms' gradient off
    the finite difference alike (1e-3 on vp here), the interior to 5e-9."""
    p = _prop(eq)
    ms = _models(eq, grad=True)
    grads = torch.autograd.grad(_loss(p, ms)[0], ms)
    gen = torch.Generator().manual_seed(0)
    for k, m in enumerate(_models(eq)):
        h = 1e-6 * float(m.abs().max()) * torch.randn(SHAPE, generator=gen, dtype=F64)
        h[0], h[-1], h[:, 0], h[:, -1] = 0.0, 0.0, 0.0, 0.0
        with torch.no_grad():
            up = _loss(p, [x + h if j == k else x for j, x in enumerate(_models(eq))])[0]
            dn = _loss(p, [x - h if j == k else x for j, x in enumerate(_models(eq))])[0]
        fd, ad = float(up - dn) / 2.0, float((grads[k] * h).sum())
        assert abs(fd - ad) < 1e-6 * abs(ad), (p.model_names[k], fd, ad)


@pytest.mark.parametrize("eq", [AcousticPotentialSEM2D, ElasticSHSEM2DDeformed])
@pytest.mark.parametrize("memory", [BoundarySaving(), "rim", Ckpt(chunks=4)],
                         ids=["bs_full", "bs_rim", "ckpt"])
def test_saving_less_gives_the_full_tapes_gradient(eq, memory):
    kw = {}
    if memory == "rim":
        memory, kw = BoundarySaving(), {"bs_band_mode": "rim"}
    ms = _models(eq, grad=True)
    ref = torch.autograd.grad(_loss(_prop(eq), ms)[0], ms)
    ms = _models(eq, grad=True)
    got = torch.autograd.grad(_loss(_prop(eq, memory=memory, **kw), ms)[0], ms)
    for a, b in zip(got, ref):
        assert float((a - b).norm() / b.norm()) < 1e-10


@pytest.mark.parametrize("eq", [AcousticPotentialSEM2D, ElasticSHSEM2DDeformed])
def test_the_shot_batch_is_the_single_shots(eq):
    p = _prop(eq)
    ms = _models(eq, grad=True)
    loss, d = _loss(p, ms, SRCS)
    gb = torch.autograd.grad(loss, ms)
    d = d.detach()
    ms = _models(eq, grad=True)
    parts = [_loss(p, ms, SRCS[i:i + 1]) for i in range(len(SRCS))]
    gl = torch.autograd.grad(sum(x[0] for x in parts), ms)
    dl = torch.cat([x[1] for x in parts]).detach()
    assert float((d - dl).abs().max() / dl.abs().max()) < 1e-12, "records"
    for a, b in zip(gb, gl):
        assert float((a - b).norm() / b.norm()) < 1e-12


def _c_available():
    if not torch.cuda.is_available():
        return False
    from sweep.sem.prop_c import sem_c_available
    return sem_c_available()


# impl='c' (float32) against eager float64, relative L2, about 3x the largest of the
# runs on an RTX 6000 Ada (nt 700, Full / boundary saving full, rim, bf16, int8 / a
# 3-shot batch): records 5.4e-6, acoustic gradient 4.0e-5, SH 2.5e-4 (int8 rings
# 2.2e-3) -- the nodal form's levels (7.3e-6, 4.2e-5, 2.9e-4). The forms themselves
# are 6e-4 (records) and 4e-3 to 1e-2 (gradients) apart.
C_REC_TOL, C_GRAD_TOL = 2e-5, {AcousticPotentialSEM2D: 1.5e-4, ElasticSHSEM2DDeformed: 1e-3}


@pytest.mark.skipif(not _c_available(), reason="needs CUDA + the compiled SEM core")
@pytest.mark.parametrize("eq", [AcousticPotentialSEM2D, ElasticSHSEM2DDeformed])
@pytest.mark.parametrize("memory,nsrc", [(Full(), 1), (BoundarySaving(), 1), (Full(), 3)],
                         ids=["full", "bs", "batch"])
def test_impl_c_matches_eager(eq, memory, nsrc):
    src = SRCS[1:2] if nsrc == 1 else SRCS
    ms = _models(eq, grad=True)
    de, ge = (lambda r: (r[1].detach(), torch.autograd.grad(r[0], ms)))(_loss(_prop(eq), ms, src))
    pc = _prop(eq, memory=memory, impl=None, dev="cuda", dtype=torch.float32,
               eager_options=None)
    assert pc.impl == "c"
    mc = [m.detach().float().cuda().requires_grad_(True) for m in _models(eq)]
    loss, dc = _loss(pc, mc, src)
    gc = torch.autograd.grad(loss, mc)
    rel = lambda a, b: float((a.double().cpu() - b).norm() / b.norm())
    assert rel(dc.detach(), de) < C_REC_TOL, rel(dc.detach(), de)
    for a, b in zip(gc, ge):
        assert rel(a, b) < C_GRAD_TOL[eq], rel(a, b)


@pytest.mark.skipif(not _c_available(), reason="needs CUDA + the compiled SEM core")
@pytest.mark.parametrize("memory,nsrc", [(Full(), 1), (BoundarySaving(), 1), (BoundarySaving(), 3)],
                         ids=["full", "bs", "batch"])
def test_impl_c_takes_no_more_memory_than_the_nodal_form(memory, nsrc):
    """The faster form does not pay in GPU memory: the mesh-wide buffers only the nodal
    form's kernels read (psi, and four of the six assemblies) are not allocated. By the
    bytes requested, which the allocator's block sizes do not blur."""
    eq = AcousticPotentialSEM2D
    src = SRCS[1:2] if nsrc == 1 else SRCS
    ms = [m.detach().float().cuda().requires_grad_(True) for m in _models(eq)]
    peak = {}
    for form in ("nodal", "element"):
        p = _prop(eq, form=form, memory=memory, impl="c", dev="cuda", dtype=torch.float32,
                  eager_options=None)
        fwd = lambda: _loss(p, [m.detach() for m in ms], src)
        both = lambda: torch.autograd.grad(_loss(p, ms, src)[0], ms)
        for name, run in (("forward", fwd), ("forward + backward", both)):
            run()
            torch.cuda.reset_peak_memory_stats()
            at = torch.cuda.memory_stats()["requested_bytes.all.current"]
            run()
            peak[form, name] = torch.cuda.memory_stats()["requested_bytes.all.peak"] - at
    for name in ("forward", "forward + backward"):
        assert 0 < peak["element", name] < peak["nodal", name], (name, peak)


def test_an_unknown_form_and_the_coupled_form_are_refused():
    with pytest.raises(ValueError, match="cpml_form"):
        p = _prop(AcousticPotentialSEM2D, form="rows")
        p._build_eq([m.detach() for m in _models(AcousticPotentialSEM2D)])
    with pytest.raises(TypeError, match="cpml_form"):
        PropSEM(AcousticElasticSEM2D, shape=SHAPE, dh=DH, dt=DT, n_order=4, abcn=ABCN,
                dev="cpu", impl="eager", equation_options=ELEMENT)


def test_the_strips_refuse_it():
    from sweep.sem.dd import SEMModelParallel, StripTopology
    with pytest.raises(NotImplementedError, match="cpml_form='element'"):
        SEMModelParallel(_prop(AcousticPotentialSEM2D), StripTopology(1))


@pytest.mark.parametrize("eq", [AcousticPotentialSEM2D, ElasticSHSEM2DDeformed])
def test_the_element_form_is_the_default(eq):
    p = _prop(eq, equation_options=None)
    assert p._build_eq([m.detach() for m in _models(eq)]).cpml_form == "element"


@pytest.mark.skipif(not _c_available(), reason="needs CUDA + the compiled SEM core")
def test_the_strips_build_the_nodal_form_when_none_is_named():
    from sweep.sem.dd import SEMModelParallel, StripTopology
    eq = AcousticPotentialSEM2D
    p = _prop(eq, equation_options=None)
    dd = SEMModelParallel(p, StripTopology(1))
    built = []
    dd.run = lambda eq_g, *a, **k: built.append(eq_g.cpml_form)
    dd(_wav(), 0, torch.zeros(1, dtype=torch.long), [m.detach() for m in _models(eq)])
    assert built == ["nodal"]
    assert "cpml_form" not in p._eq_options          # the propagator keeps its default
    assert p._build_eq([m.detach() for m in _models(eq)]).cpml_form == "element"
