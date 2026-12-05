"""Every implemented equation is reachable as ``sweep.sem.<Name>``.

The export list used to be hand-kept in four places (two lists in
``sweep/sem/__init__.py``, two in ``sweep/sem/equations/__init__.py``). Three
equations had been implemented and never added: ``AcousticPotentialSEM2D``,
``AcousticElasticSEM2D`` and ``ElasticSEM3DDeformed``. Nothing failed -- they
were simply invisible, and callers reached into the private module path
(``sweep.sem.equations.acoustic_potential2d``) to get at them.

The package now discovers equations by scanning its own modules. These tests
pin that, because the failure mode of a registry is silence: a missing entry
raises nothing, it just makes a working equation unreachable.
"""
from __future__ import annotations

import importlib
import pkgutil

import pytest

import sweep.sem as S
import sweep.sem.equations as EQ


def _defined_equations():
    """Scan the package independently of the package's own discovery."""
    found = {}
    for info in pkgutil.iter_modules(EQ.__path__):
        mod = importlib.import_module(f"sweep.sem.equations.{info.name}")
        for name, obj in vars(mod).items():
            if (isinstance(obj, type) and hasattr(obj, "field_specs")
                    and getattr(obj, "__module__", None) == mod.__name__):
                found[name] = info.name
    return found


def test_every_equation_is_reachable_from_sweep_sem():
    missing = sorted(n for n in _defined_equations() if not hasattr(S, n))
    assert not missing, f"defined but unreachable as sweep.sem.X: {missing}"


def test_every_equation_is_in_all():
    missing = sorted(set(_defined_equations()) - set(S.__all__))
    assert not missing, f"defined but absent from sweep.sem.__all__: {missing}"


def test_discovery_agrees_with_an_independent_scan():
    """The package's own discovery must find exactly what a fresh scan finds --
    otherwise the filter (``__module__`` check) is silently dropping or
    double-counting something."""
    assert set(EQ.equation_classes()) == set(_defined_equations())


def test_no_duplicate_exports():
    """Splicing two lists together is how duplicates appear; they shadow
    silently and make ``__all__`` a poor contract."""
    dupes = sorted({n for n in S.__all__ if S.__all__.count(n) > 1})
    assert not dupes, f"duplicated in sweep.sem.__all__: {dupes}"


def test_the_three_previously_missing_ones_specifically():
    """Named explicitly so a future re-introduction of a hand-kept list cannot
    quietly drop the same three again."""
    for name in ("AcousticPotentialSEM2D", "AcousticElasticSEM2D",
                 "ElasticSEM3DDeformed"):
        assert hasattr(S, name), name
        assert name in S.__all__, name


def test_each_equation_is_attributed_to_the_module_that_defines_it():
    """Three equation modules import another equation class into their own
    namespace (``acoustic_elastic2d`` pulls in ``AcousticPotentialSEM2D`` and
    ``ElasticSEM2DDeformed``; ``elastic_vti_vs_deformed`` subclasses
    ``ElasticVSSEM2DDeformed``). Discovery must therefore filter on
    ``__module__``.

    A set comparison CANNOT catch that filter being dropped -- the leaked class
    is already found via its own module, so the set is unchanged and only the
    attribution moves. This asserts the attribution, which is the part that
    actually breaks.
    """
    for name, cls in EQ.equation_classes().items():
        owner = cls.__module__.rsplit(".", 1)[-1]
        assert EQ._MODULE_OF[name] == owner, (
            f"{name} attributed to {EQ._MODULE_OF[name]}, defined in {owner}")


def test_everything_exported_is_actually_an_equation():
    """The reverse direction: discovery must not export a helper class that
    happens to live in an equation module."""
    for name in EQ.__all__:
        cls = getattr(S, name)
        assert isinstance(cls, type) and hasattr(cls, "field_specs"), name
        assert cls.field_specs, f"{name} declares an empty field_specs"


def test_describe_covers_every_equation():
    text = EQ.describe()
    for name in EQ.__all__:
        assert name in text, f"{name} missing from describe()"


@pytest.mark.parametrize("name", sorted(_defined_equations()))
def test_each_equation_declares_a_usable_field_layout(name):
    """Every field's ``layout`` must be one the state allocator understands --
    a typo would only surface as a crash inside init_state at run time."""
    from sweep.sem.fields import LAYOUTS
    for spec in getattr(S, name).field_specs:
        assert spec.layout in LAYOUTS, f"{name}.{spec.name}: {spec.layout!r}"


def test_describe_reports_the_facts_a_user_picks_on():
    """None of mesh family / topography / C-PML support is inferable from the
    class name -- AcousticPotentialSEM2D has no "Deformed" in its name and does
    support topography; ElasticVSSEM3D has none either and does not. describe()
    is the place those are answerable without reading the source."""
    import inspect

    from sweep.sem.fields import mesh_kind
    from sweep.sem.mesh import MESH_BUILDERS

    text = EQ.describe()
    for name in EQ.__all__:
        cls = getattr(S, name)
        kind = mesh_kind(cls)
        line = next(l for l in text.splitlines() if l.strip().startswith(name))
        assert kind in line, f"{name}: mesh family missing from describe()"
        # topography column must match the builder table
        has_topo = MESH_BUILDERS[kind][1] is not None
        assert (" yes " in line) == has_topo or not has_topo, name
        # a C-PML-less equation must not be reported as having one
        params = inspect.signature(cls.build).parameters
        if "cpml" not in params and not any(k.startswith("cpml_") for k in params):
            assert " NO " in line, f"{name} has no C-PML but describe() hides it"


def test_describe_marks_the_three_equations_without_any_cpml():
    """ElasticSEM2D and the two 3-D displacement elastic equations model no
    absorbing layer in either backend. That is the single most surprising fact
    in the package -- PropSEM refuses an abcn for them."""
    text = EQ.describe()
    for name in ("ElasticSEM2D", "ElasticSEM3D", "ElasticSEM3DDeformed"):
        line = next(l for l in text.splitlines() if l.strip().startswith(name))
        assert " NO " in line, f"{name} should be flagged as having no C-PML"


# --------------------------------------------------------------------------- #
# traits and find(): what a class name does not say, as data
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", sorted(_defined_equations()))
def test_each_equation_states_its_traits(name):
    """``traits()`` raises on a missing trait or a value outside TRAIT_VALUES,
    so a new equation cannot be discovered without stating its physics."""
    t = EQ.traits(getattr(S, name))
    assert list(t) == list(EQ.TRAIT_VALUES)


def test_no_two_equations_share_traits_and_mesh():
    """A subclass inherits its bases' traits, so one that states nothing of its
    own on the same mesh family would be indistinguishable from its parent to
    ``find`` -- BiotAnisoPermSEM2DDeformed over BiotVSSEM2DDeformed is the case
    that needs a trait of its own."""
    seen = {}
    for name in EQ.__all__:
        s = EQ.summary(getattr(S, name))
        key = tuple(s[k] for k in (*EQ.TRAIT_VALUES, "mesh"))
        assert key not in seen, f"{name} and {seen[key]} both are {key}"
        seen[key] = name


def test_traits_are_the_ones_the_class_names_hide():
    """The anisotropic classes carry no ``VS`` in their names and are
    velocity-stress; the SH class subclasses the acoustic potential form and is
    neither acoustic nor a potential."""
    for name in ("ElasticVTISEM3D", "ElasticTTISEM3DDeformed",
                 "ElasticTTISEM2DDeformed"):
        assert EQ.traits(getattr(S, name))["formulation"] == "velocity-stress"
    assert EQ.traits(S.ElasticVTISEM3D)["symmetry"] == "vti"      # over its TTI base
    assert EQ.traits(S.ElasticVTISEM3DDeformed)["symmetry"] == "vti"
    sh = EQ.traits(S.ElasticSHSEM2DDeformed)
    assert (sh["physics"], sh["formulation"]) == ("sh", "displacement")
    assert EQ.traits(S.ViscoElasticVSSEM3DDeformed)["attenuation"] == "gsls"
    assert EQ.traits(S.ViscoElasticSEM2DDeformed)["attenuation"] == "specfem"


def test_find_filters_on_traits_and_on_what_summary_derives():
    assert EQ.find(physics="elastic", symmetry="tti", ndim=3, topography=True,
                   cpml=True) == [S.ElasticTTISEM3DDeformed]
    # isotropic elastic in 3-D with a topography: two formulations, and only
    # one of them takes an absorbing layer -- find lists both, it does not pick
    both = EQ.find(physics="elastic", symmetry="iso", attenuation=None, ndim=3,
                   topography=True)
    assert both == [S.ElasticSEM3DDeformed, S.ElasticVSSEM3DDeformed]
    assert EQ.find(physics="elastic", symmetry="iso", attenuation=None, ndim=3,
                   topography=True, cpml=True) == [S.ElasticVSSEM3DDeformed]
    assert EQ.find(cpml=False) == [S.ElasticSEM2D, S.ElasticSEM3D,
                                   S.ElasticSEM3DDeformed]
    assert set(EQ.find(mesh="flat")) == set(EQ.find(mesh="quad4") + EQ.find(mesh="hex8"))
    assert len(EQ.find(mesh="flat")) + len(EQ.find(mesh="curved")) == len(EQ.__all__)
    assert EQ.find(permeability="anisotropic") == [S.BiotAnisoPermSEM2DDeformed]
    # the split C-PML of the fluid-solid form is an absorbing layer
    assert S.AcousticElasticSEM2D in EQ.find(cpml=True)


def test_find_assumes_nothing_about_a_condition_left_out():
    """No condition, every class; ``physics`` alone keeps the anisotropic and
    the attenuating classes."""
    assert EQ.find() == [getattr(S, n) for n in EQ.__all__]
    elastic = EQ.find(physics="elastic")
    assert S.ElasticTTISEM3D in elastic and S.ViscoElasticVSSEM3D in elastic
    assert EQ.find(physics="elastic", symmetry="tti", formulation="displacement") == []


def test_find_prints_the_describe_rows_of_what_it_found():
    found = EQ.find(physics="elastic", ndim=3, symmetry="iso", attenuation=None)
    lines = str(found).splitlines()
    assert lines[0] == EQ.describe().splitlines()[0]
    assert [l.split()[0] for l in lines[2:]] == [c.__name__ for c in found]


def test_find_refuses_an_unknown_condition_or_value():
    with pytest.raises(TypeError, match=r"unknown condition\(s\) \['grid'\]"):
        EQ.find(grid="sg")
    with pytest.raises(ValueError, match="symmetry is one of"):
        EQ.find(symmetry="TI")
    with pytest.raises(ValueError, match="ndim is one of"):
        EQ.find(ndim=True)
    with pytest.raises(ValueError, match="cpml is one of"):
        EQ.find(cpml=1)


def test_traits_refuses_a_class_that_states_none_or_a_wrong_one():
    class Bare:
        pass

    with pytest.raises(ValueError, match="declares no"):
        EQ.traits(Bare)

    class Wrong(S.ElasticVSSEM3D):
        traits = dict(symmetry="hti")

    with pytest.raises(ValueError, match="it is one of"):
        EQ.traits(Wrong)

    class Typo(S.ElasticVSSEM3D):
        traits = dict(symetry="vti")

    with pytest.raises(ValueError, match="unknown key"):
        EQ.traits(Typo)


# --------------------------------------------------------------------------- #
# select(): one class or an error, never a pick
# --------------------------------------------------------------------------- #
def test_select_returns_the_class_when_the_conditions_leave_one():
    assert EQ.select(physics="elastic", symmetry="tti", ndim=3,
                     topography=True, cpml=True) is S.ElasticTTISEM3DDeformed
    # the dimension from the model's shape
    assert EQ.select(physics="elastic", shape=(9, 9, 9), cpml=True,
                     mesh="curved") is S.ElasticVSSEM3DDeformed
    assert EQ.select(physics="elastic", ndim=3, formulation="displacement",
                     mesh="flat") is S.ElasticSEM3D
    assert EQ.select(physics="fluid-solid", ndim=2) is S.AcousticElasticSEM2D
    assert EQ.select(physics="sh", ndim=2) is S.ElasticSHSEM2DDeformed


def test_select_defaults_describe_the_medium_only():
    """Isotropic, lossless, an isotropic permeability: the plain medium. Without
    them ``physics="elastic"`` would never be one class."""
    assert EQ.select(physics="poroelastic", ndim=2) is S.BiotVSSEM2DDeformed
    assert EQ.select(physics="poroelastic", ndim=2,
                     permeability="anisotropic") is S.BiotAnisoPermSEM2DDeformed
    assert EQ.select(physics="poroelastic", ndim=2,
                     attenuation="gsls") is S.ViscoBiotVSSEM2DDeformed
    assert EQ.select(physics="elastic", ndim=2, attenuation="specfem"
                     ) is S.ViscoElasticSEM2DDeformed
    assert EQ.select(physics="elastic", ndim=2, symmetry="vti"
                     ) is S.ElasticVTISEM2DDeformed


@pytest.mark.parametrize("conditions, differ, names", [
    # the two 3-D elastic forms on a topography: only one has a C-PML, and
    # select must not let "has a C-PML" decide the formulation by itself
    (dict(physics="elastic", ndim=3, topography=True), "formulation, cpml",
     ["ElasticSEM3DDeformed", "ElasticVSSEM3DDeformed"]),
    # flat or curved without a topography
    (dict(physics="acoustic", ndim=3), "mesh, topography",
     ["AcousticSEM3D", "AcousticSEM3DDeformed"]),
    (dict(physics="elastic", ndim=2, cpml=True), "formulation",
     ["ElasticSEM2DDeformed", "ElasticVSSEM2DDeformed"]),
])
def test_select_refuses_to_pick_among_discretisations(conditions, differ, names):
    with pytest.raises(EQ.AmbiguousEquation) as err:
        EQ.select(**conditions)
    text = str(err.value)
    assert f"which differ in {differ}:" in text
    for name in names:
        assert name in text
    assert "do not give the same numbers" in text


def test_select_says_which_condition_leaves_nothing():
    with pytest.raises(EQ.NoEquation) as err:
        EQ.select(physics="elastic", symmetry="tti", ndim=3,
                  formulation="displacement")
    text = str(err.value)
    assert "without formulation='displacement': ElasticTTISEM3D " in text
    assert "without symmetry='tti': ElasticSEM3D " in text
    # what the caller did not write is spelled as a default
    assert "symmetry='tti', attenuation=None (default), formulation=" in text
    with pytest.raises(EQ.NoEquation, match="without mesh='quad4': ElasticVSSEM3D "):
        EQ.select(physics="elastic", ndim=3, formulation="velocity-stress",
                  mesh="quad4")
    with pytest.raises(EQ.NoEquation, match="No single condition"):
        EQ.select(physics="sh", ndim=3)


def test_select_refuses_what_it_would_have_to_guess_or_ignore():
    with pytest.raises(TypeError, match="needs the dimension"):
        EQ.select(physics="elastic")
    with pytest.raises(TypeError, match=r"unknown condition\(s\) \['grid'\]"):
        EQ.select(physics="elastic", ndim=3, grid="sg")
    with pytest.raises(ValueError, match="the shape is 2-D"):
        EQ.select(physics="elastic", ndim=3, shape=(9, 9))
    # False is not "I have none": that would drop the curved classes
    with pytest.raises(ValueError, match="leave it out otherwise"):
        EQ.select(physics="elastic", ndim=3, cpml=False)
    with pytest.raises(ValueError, match="physics is one of"):
        EQ.select(physics="Elastic", ndim=3)


def test_select_and_find_stay_out_of_the_star_export():
    """``from sweep.sem import *`` exports the equation classes only."""
    for name in ("find", "select", "traits", "alternatives", "named"):
        assert name not in EQ.__all__


# --------------------------------------------------------------------------- #
# PropSEM's refusals name the classes that would do
# --------------------------------------------------------------------------- #
def _refusal(equation, **kwargs):
    with pytest.raises((ValueError, NotImplementedError)) as err:
        S.PropSEM(equation, dh=10.0, dt=1e-3, device="cpu", **kwargs)
    return str(err.value)


def test_propsem_refusing_an_abcn_names_the_classes_with_a_cpml():
    text = _refusal(S.ElasticSEM3D, shape=(9, 9, 9), abcn=8)
    assert "takes no `cpml` argument" in text
    assert ("ElasticVSSEM3D (velocity-stress, hex8), "
            "ElasticVSSEM3DDeformed (velocity-stress, hex27)") in text
    assert "does not give the same numbers" in text
    text = _refusal(S.ElasticSEM2D, shape=(9, 9), abcn=8)
    assert "ElasticSEM2DDeformed (displacement, quad9)" in text


def test_propsem_refusing_a_topography_names_the_curved_class():
    import torch
    text = _refusal(S.ElasticVSSEM3D, shape=(9, 9, 9), abcn=0,
                    topography=torch.zeros(9, 9))
    assert text.endswith("That is: ElasticVSSEM3DDeformed (velocity-stress, hex27).")
    # the anisotropic class's curved form, not the isotropic one's
    text = _refusal(S.ElasticTTISEM3D, shape=(9, 9, 9), abcn=0,
                    topography=torch.zeros(9, 9))
    assert text.endswith("That is: ElasticTTISEM3DDeformed (velocity-stress, hex27).")


def test_propsem_refusing_a_shape_names_the_other_dimension():
    text = _refusal(S.ElasticSEM3D, shape=(9, 9), abcn=0)
    assert "shape (9, 9) is 2-D. Its 2-D counterparts: ElasticSEM2D (" in text
    # no 3-D SH class: the message stays as it was
    assert _refusal(S.ElasticSHSEM2DDeformed, shape=(9, 9, 9), abcn=0
                    ).endswith("is 3-D.")
