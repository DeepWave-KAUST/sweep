"""impl='c' runs an equation only on the kernels of its own row of the CUDA dispatch.

``SEMCudaPropagator`` used to pick its forward method by ``isinstance`` over
``_C_ROUTES``, so a class that subclasses a row without having one of its own --
ViscoAcousticPotentialSEM2D (row AcousticPotentialSEM2D), ViscoElasticSEM2DDeformed
(row ElasticSEM2DDeformed) -- ran its parent's kernels when the propagator was called
directly, and the records came back without an error and without their attenuation,
0.30 and 0.55 relative L2 from eager on an A100 (PropSEM gates on the exact class and
never went there). The lookup is by the exact class now, in the dispatch and in the
shot-batch, CUDA-graph, boundary-saving, checkpoint and ``impl='auto'`` predicates;
the refusals come before anything runs, so they are checked here without a GPU. The
classes with a row of their own (the 3-D VTI / TTI and visco-elastic ones among them)
keep their kernels: their records against eager are in test_sem_tti3d.py,
test_sem_c_visco3d.py and test_sem_backend_parity.py. ElasticSHSEM2DDeformed, the
potential form on other numbers, has its parent's pair as its own row; its records,
gradients, batches and boundary saving against eager are in test_sem_sh.py.
"""
import importlib
import inspect
import pkgutil

import numpy as np
import pytest
import torch

import sweep.sem as S
import sweep.sem.equations as E
from sweep.sem import prop_c
from sweep.sem.cpml.acoustic import build_cpml
from sweep.sem.cpml.elastic import build_elastic_cpml
from sweep.sem.graph_runner import _graphable_call
from sweep.sem.mesh.quad9 import build_axis_aligned_quad9
from sweep.sem.prop_c import (C_SUPPORTED, SEMCudaPropagator, _C_ROUTES,
                              c_boundary_saving_supported, c_checkpoint_supported,
                              c_route, make_sem_propagator, sem_c_available,
                              sem_c_forward_shot_batch, sem_c_model_batchable,
                              sem_c_shot_batchable)
from sweep.sem.propagator import SEMPropagator

# the subclasses without a row, and the row isinstance took them to
ORPHANS = {S.ViscoAcousticPotentialSEM2D: S.AcousticPotentialSEM2D,
           S.ViscoElasticSEM2DDeformed: S.ElasticSEM2DDeformed}
# subclasses of a row WITH a row of their own: they keep their kernels
OWN_ROW_3D = (S.ElasticTTISEM3D, S.ElasticVTISEM3D, S.ViscoElasticVSSEM3D,
              S.ElasticTTISEM3DDeformed, S.ElasticVTISEM3DDeformed,
              S.ViscoElasticVSSEM3DDeformed)

NEX, NEZ, XMAX, ZMAX = 8, 6, 400.0, 300.0
DT, NT, F0 = 5e-4, 20, 15.0
SRC = [(200.0, 80.0)]
REC = [(x, 60.0) for x in (150.0, 200.0, 250.0)]


def _equation_classes():
    """Every class the SEM equation modules define or ``sweep.sem`` exports."""
    mods = [importlib.import_module(f"{E.__name__}.{m.name}")
            for m in pkgutil.iter_modules(E.__path__)]
    return {obj for mod in mods + [S] for obj in vars(mod).values()
            if inspect.isclass(obj) and obj.__module__.startswith("sweep.sem")}


def _eq(cls, cpml=True, dev="cpu", grad=False):
    mesh = build_axis_aligned_quad9(nex=NEX, nez=NEZ, x_max=XMAX, z_max=ZMAX, n_order=4,
                                    dtype=torch.float32, device=dev)
    one = torch.ones_like(mesh.z_e)
    vp, vs, rho, q = (v * one for v in (2000.0, 1100.0, 2000.0, 30.0))
    if grad:
        vp, vs, rho = (t.requires_grad_(True) for t in (vp, vs, rho))
    elastic = issubclass(cls, S.ElasticSEM2DDeformed)
    cp = None
    if cpml:
        make = build_elastic_cpml if elastic else build_cpml
        cp = make(mesh, dt=DT, sides=("left", "right", "bottom"), pml_thickness_elements=2,
                  c_max=2400.0, f_dominant=F0)
    if cls is S.ElasticSHSEM2DDeformed:
        return cls.build(mesh, vs, rho, cpml=cp)
    if cls is S.ViscoAcousticPotentialSEM2D:
        return cls.build(mesh, vp, rho, q, cpml=cp, f_ref=F0)
    if cls is S.ViscoElasticSEM2DDeformed:
        return cls.build(mesh, vp, vs, rho, q, q, cpml=cp, f_ref=F0)
    if cls is S.AcousticPotentialSEM2D:
        return cls.build(mesh, vp, rho, cpml=cp)
    return cls.build(mesh, vp, vs, rho, cpml=cp)                 # ElasticSEM2DDeformed


def _kw():
    return dict(dt=DT, nt=NT, source_xz=SRC, receiver_xz=REC, pml_guard="off")


def test_a_subclass_without_a_row_has_no_route():
    """Every class that subclasses a row but has none: no route either way, and no
    boundary saving or checkpointing on impl='c'. The two known ones must be among
    them, so the scan cannot pass by finding nothing."""
    orphans = {cls for cls in _equation_classes() if cls not in C_SUPPORTED
               and any(issubclass(cls, k) for k in C_SUPPORTED)}
    assert set(ORPHANS) <= orphans, sorted(c.__name__ for c in orphans)
    for cls in orphans:
        assert c_route(cls, True) is None and c_route(cls, False) is None, cls.__name__
        assert not c_boundary_saving_supported(cls, True), cls.__name__
        assert not c_checkpoint_supported(cls), cls.__name__


def test_a_row_is_found_by_its_exact_class():
    kinds = [kind for kind, _, _ in _C_ROUTES]
    assert len(set(kinds)) == len(kinds), "a class with two rows: the later one wins"
    for kind, with_cpml, bare in _C_ROUTES:
        assert (c_route(kind, True), c_route(kind, False)) == (with_cpml, bare), kind.__name__
    for cls in OWN_ROW_3D:          # the GSLS / Voigt kernels, not ElasticVSSEM3D's
        assert cls in C_SUPPORTED and c_route(cls, True) == "_forward_elastic_vs3d"


def test_the_sh_form_has_the_potential_forms_row():
    """ElasticSHSEM2DDeformed is the potential form built with vp = vs and the density
    1 / (rho vs^2), so its own row is its parent's pair, and the shot-batch, per-shot model
    and boundary-saving predicates take it as they take the potential form (the graphed
    gradient needs CUDA: test_sem_sh.py)."""
    sh = S.ElasticSHSEM2DDeformed
    assert sh in C_SUPPORTED
    pair = ("_forward_acoustic_cpml", "_forward_acoustic")
    assert (c_route(sh, True), c_route(sh, False)) == pair
    assert (c_route(S.AcousticPotentialSEM2D, True),
            c_route(S.AcousticPotentialSEM2D, False)) == pair
    assert c_boundary_saving_supported(sh, True)
    assert not c_boundary_saving_supported(sh, False)    # the ring is the C-PML band
    assert not c_checkpoint_supported(sh)
    eq = _eq(sh)
    assert sem_c_shot_batchable(eq) and sem_c_model_batchable(eq)
    bare = _eq(sh, cpml=False)
    assert not sem_c_shot_batchable(bare) and not sem_c_model_batchable(bare)


@pytest.mark.parametrize("cpml", [True, False], ids=["cpml", "bare"])
@pytest.mark.parametrize("cls", list(ORPHANS), ids=[c.__name__ for c in ORPHANS])
def test_the_cuda_propagator_refuses_a_subclass_without_a_row(cls, cpml):
    p = SEMCudaPropagator.build(_eq(cls, cpml), **_kw())
    parent = ORPHANS[cls].__name__
    with pytest.raises(NotImplementedError,
                       match=rf"{cls.__name__} has no impl='c' kernel\. It subclasses "
                             rf"{parent}, but only the exact classes.*impl='eager'"):
        p.forward(torch.zeros(NT))


@pytest.mark.parametrize("cls", list(ORPHANS), ids=[c.__name__ for c in ORPHANS])
def test_the_batched_and_graphed_paths_refuse_it(cls):
    eq = _eq(cls)
    p = SEMCudaPropagator.build(eq, **_kw())
    assert not sem_c_shot_batchable(eq) and not sem_c_model_batchable(eq)
    with pytest.raises(NotImplementedError, match="no shot-batched impl='c' kernel"):
        sem_c_forward_shot_batch([p, p], torch.zeros(NT))
    with pytest.raises(NotImplementedError, match=f"not wired for {cls.__name__}"):
        _graphable_call(p)
    parent = ORPHANS[cls]
    assert sem_c_shot_batchable(_eq(parent))              # the parent's batch stays on


@pytest.mark.parametrize("cls", list(ORPHANS), ids=[c.__name__ for c in ORPHANS])
def test_auto_takes_eager_for_it(cls, monkeypatch):
    """make_sem_propagator(impl='auto') on a box with the kernels: the parent takes
    them, the subclass stays eager."""
    monkeypatch.setattr(prop_c, "sem_c_available", lambda: True)
    assert type(make_sem_propagator(_eq(cls), impl="auto", **_kw())) is SEMPropagator
    parent = ORPHANS[cls]
    assert type(make_sem_propagator(_eq(parent), impl="auto", **_kw())) is SEMCudaPropagator


@pytest.mark.skipif(not (torch.cuda.is_available() and sem_c_available()),
                    reason="needs CUDA + the compiled sweep._C SEM binding")
def test_the_graphed_runner_refuses_another_class_at_call_time():
    """SEMGraphGradRunner takes a rebuilt equation per call; one of another class
    would run on the kernels it graphed for the first."""
    from sweep.sem.graph_runner import SEMGraphGradRunner
    eq = _eq(S.AcousticPotentialSEM2D, dev="cuda", grad=True)
    runner = SEMGraphGradRunner(SEMCudaPropagator.build(eq, **_kw()))
    wav = torch.zeros(NT, device="cuda")
    wav[2] = 1.0
    out = runner(wav, _eq(S.AcousticPotentialSEM2D, dev="cuda", grad=True))
    assert out.shape == (NT, len(REC), 1)
    with pytest.raises(ValueError, match="ViscoAcousticPotentialSEM2D equation cannot run"):
        runner(wav, _eq(S.ViscoAcousticPotentialSEM2D, dev="cuda", grad=True))
