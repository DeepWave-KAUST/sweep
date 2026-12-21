"""``sweep.equations.find`` / ``select``: a finite-difference class by what it
solves. The spectral-element twins are in ``test/sem/test_sem_equation_registry.py``;
both run on ``sweep._equation_select``.
"""
from __future__ import annotations

import pytest

import sweep.equations as eq
from sweep.equations import _find


def _classes():
    return _find._classes()


def test_the_catalogue_is_the_registry_without_aliases():
    assert sorted(_classes()) == eq.list_equations("fd")
    # the 3-D elastic class is called Elastic; its row is its registered name
    assert _classes()["Elastic3D"].__name__ == "Elastic"
    assert "Elastic3D " in str(eq.find(physics="elastic", ndim=3, purpose="forward"))


@pytest.mark.parametrize("name", sorted(_find._classes()))
def test_each_equation_states_its_traits(name):
    assert list(eq.traits(_classes()[name])) == list(eq.TRAIT_VALUES)


def test_no_two_equations_share_their_traits():
    seen = {}
    for name, cls in _classes().items():
        key = tuple(eq.traits(cls).values())
        assert key not in seen, f"{name} and {seen[key]} both are {key}"
        seen[key] = name


def test_traits_follow_the_class_not_its_base():
    """ElasticTTISG subclasses the rotated-grid ElasticTTI; PseudoelasticP
    subclasses Elastic and is not the elastic equation."""
    c = _classes()
    assert eq.traits(c["ElasticTTI"])["grid"] == "rsg"
    assert eq.traits(c["ElasticTTISG"])["grid"] == "sg"
    assert eq.traits(c["PseudoelasticP"])["physics"] == "pseudoelastic"
    assert eq.traits(c["Elastic"])["ndim"] == 2 and eq.traits(c["Elastic3D"])["ndim"] == 3


def test_summary_reads_the_capabilities_off_the_class():
    c = _classes()
    s = eq.summary(c["Acoustic"])
    assert (s["c"], s["free_surface"], s["topography"], s["models"]) == (
        True, True, True, ["vp"])
    s = eq.summary(c["ElasticTTI"])
    assert (s["c"], s["free_surface"], s["topography"]) == (False, False, False)
    assert eq.summary(c["ElasticCurvilinear"])["topography"] is True
    for name, cls in c.items():
        assert eq.summary(cls)["c"] == cls.supports_torch_binding(), name


def test_describe_has_a_row_per_equation():
    rows = [l.split()[0] for l in eq.describe().splitlines()[2:]]
    assert rows == sorted(_classes())


def test_find_lists_and_assumes_nothing():
    c = _classes()
    assert eq.find(physics="elastic", symmetry="tti", ndim=3) == [c["ElasticTTISG3D"]]
    assert eq.find(physics="elastic", symmetry="tti", ndim=2) == [
        c["ElasticTTI"], c["ElasticTTI2nd"], c["ElasticTTISG"]]
    assert eq.find(grid="curvilinear") == [c["AcousticCurvilinear"],
                                           c["ElasticCurvilinear"]]
    assert eq.find() == list(c.values())
    # physics alone keeps the Born and the DAS classes
    elastic = eq.find(physics="elastic")
    assert c["ElasticBorn"] in elastic and c["DASMu"] in elastic


def test_find_refuses_an_unknown_condition_or_value():
    with pytest.raises(TypeError, match=r"unknown condition\(s\) \['mesh'\]"):
        eq.find(mesh="flat")
    with pytest.raises(ValueError, match="physics is one of"):
        eq.find(physics="sh")
    with pytest.raises(ValueError, match="c is one of"):
        eq.find(c=1)


def test_select_returns_the_class_when_one_is_left():
    c = _classes()
    assert eq.select(physics="elastic", symmetry="tti", ndim=3) is c["ElasticTTISG3D"]
    assert eq.select(physics="elastic", shape=(8, 8, 8)) is c["Elastic3D"]
    assert eq.select(physics="acoustic", symmetry="vti", ndim=3) is c["AcousticVTI1st3D"]
    assert eq.select(physics="elastic", ndim=2, attenuation="gsls") is c["ViscoElastic"]
    assert eq.select(physics="elastic", ndim=2, purpose="born") is c["ElasticBorn"]
    assert eq.select(physics="acoustic", ndim=2,
                     parameterization="impedance") is c["AcousticVRZ"]
    assert eq.select(physics="poroelastic", ndim=2) is c["Biot"]
    # a stated requirement may leave one
    assert eq.select(physics="elastic", ndim=2, topography=True) is c["ElasticCurvilinear"]
    assert eq.select(physics="elastic", symmetry="tti", ndim=2, grid="sg") is c["ElasticTTISG"]
    Eq = eq.select(physics="elastic", symmetry="tti", ndim=3)
    assert Eq(spatial_order=4).models[:3] == ["vp0", "vs0", "rho"]


@pytest.mark.parametrize("conditions, differ, names", [
    # three 2-D elastic TTI discretisations, one of them with other models
    (dict(physics="elastic", symmetry="tti", ndim=2), "formulation, grid, c",
     ["ElasticTTI ", "ElasticTTI2nd", "ElasticTTISG"]),
    # c=True still leaves two: the backend does not decide the scheme
    (dict(physics="elastic", symmetry="tti", ndim=2, c=True), "formulation, grid",
     ["ElasticTTI2nd", "ElasticTTISG"]),
    # the three anisotropic acoustic equations AcousticAniso dispatches among
    (dict(physics="acoustic", symmetry="vti", ndim=2), "formulation, grid, c",
     ["AcousticTariq", "AcousticVTI ", "AcousticVTI1st"]),
    (dict(physics="elastic", ndim=2), "grid, c, topography",
     ["Elastic ", "ElasticCurvilinear"]),
    (dict(physics="elastic", ndim=2, purpose="das"), "formulation, free_surface",
     ["DASMu", "DASZhao"]),
])
def test_select_refuses_to_pick_among_discretisations(conditions, differ, names):
    with pytest.raises(eq.AmbiguousEquation) as err:
        eq.select(**conditions)
    text = str(err.value)
    assert f"which differ in {differ}:" in text
    for name in names:
        assert name in text
    assert "do not give the same numbers" in text


def test_select_says_which_condition_leaves_nothing():
    with pytest.raises(eq.NoEquation,
                       match=r"without topography=True: ElasticTTISG3D \(topography=False\)"):
        eq.select(physics="elastic", symmetry="tti", ndim=3, topography=True)
    with pytest.raises(eq.NoEquation, match=r"without purpose='born': .*Elastic3D "):
        eq.select(physics="elastic", ndim=3, purpose="born")


def test_select_refuses_what_it_would_have_to_guess_or_ignore():
    with pytest.raises(TypeError, match="needs the dimension"):
        eq.select(physics="elastic")
    with pytest.raises(TypeError, match=r"unknown condition\(s\) \['mesh'\]"):
        eq.select(physics="elastic", ndim=2, mesh="flat")
    with pytest.raises(ValueError, match="leave it out otherwise"):
        eq.select(physics="elastic", ndim=2, c=False)


def test_the_sem_and_fd_errors_are_one_class():
    import sweep.sem.equations as sem
    assert sem.AmbiguousEquation is eq.AmbiguousEquation
    assert sem.NoEquation is eq.NoEquation


def test_find_and_select_are_not_registered_as_equations():
    for name in ("find", "select", "traits", "summary", "describe"):
        assert name not in eq.equation_classes()


# --------------------------------------------------------------------------- #
# sweep find
# --------------------------------------------------------------------------- #
def test_cli_find_searches_both_families(capsys):
    from sweep.cli import main
    assert main(["find", "physics=elastic", "symmetry=tti", "ndim=3"]) == 0
    out = capsys.readouterr().out
    assert "ElasticTTISG3D" in out and "ElasticTTISEM3DDeformed" in out


def test_cli_find_says_what_a_family_could_not_search(capsys):
    from sweep.cli import main
    # grid is a finite-difference condition, sh a spectral-element physics
    assert main(["find", "physics=elastic", "grid=rsg"]) == 0
    out = capsys.readouterr().out
    assert "ElasticTTI " in out and "not searched: find() got unknown condition(s) ['grid']" in out
    assert main(["find", "physics=sh"]) == 0
    out = capsys.readouterr().out
    assert "ElasticSHSEM2DDeformed" in out and "not searched: find(physics='sh')" in out


def test_cli_find_reads_none_true_and_integers(capsys):
    from sweep.cli import main
    assert main(["find", "--family", "fd", "physics=acoustic", "ndim=2",
                 "attenuation=none", "c=true", "purpose=forward",
                 "symmetry=iso", "parameterization=none"]) == 0
    rows = [l.split()[0] for l in capsys.readouterr().out.splitlines()[4:] if l.strip()]
    assert rows == ["Acoustic", "Acoustic1st"]


def test_cli_find_fails_on_a_query_nothing_can_run(capsys):
    from sweep.cli import main
    assert main(["find", "bogus"]) == 2
    assert main(["find", "nosuch=1"]) == 2
    assert main(["find", "--family", "sem", "grid=sg"]) == 2
    capsys.readouterr()


# --------------------------------------------------------------------------- #
# sweep select
# --------------------------------------------------------------------------- #
def test_cli_select_names_the_class_and_how_to_get_it(capsys):
    from sweep.cli import main
    assert main(["select", "physics=elastic", "symmetry=tti", "ndim=3",
                 "topography=true"]) == 0
    out = capsys.readouterr().out
    # the SEM has one; the FD family says what is in its way
    assert "from sweep.sem import ElasticTTISEM3DDeformed" in out
    assert "run with PropSEM; details: sweep show ElasticTTISEM3DDeformed" in out
    assert "without topography=True: ElasticTTISG3D" in out
    # the registered name, not the class's own (Elastic3D is a class Elastic)
    assert main(["select", "--family", "fd", "physics=elastic", "ndim=3"]) == 0
    out = capsys.readouterr().out
    assert "from sweep.equations import Elastic3D" in out
    assert "models: ['vp', 'vs', 'rho']" in out


def test_cli_select_prints_the_candidates_and_exits_1_when_not_one(capsys):
    from sweep.cli import main
    assert main(["select", "--family", "sem", "physics=elastic", "ndim=3",
                 "topography=true"]) == 1
    out = capsys.readouterr().out
    assert "leaves 2 classes, which differ in formulation, cpml" in out
    assert "ElasticSEM3DDeformed" in out and "ElasticVSSEM3DDeformed" in out
    assert main(["select", "--family", "fd", "physics=elastic", "ndim=3",
                 "purpose=born"]) == 1
    assert "matches no class" in capsys.readouterr().out


def test_cli_select_fails_on_a_query_nothing_can_run(capsys):
    from sweep.cli import main
    assert main(["select", "physics=elastic"]) == 2          # no dimension
    assert "needs the dimension" in capsys.readouterr().out
    assert main(["select", "ndim=3"]) == 2                   # no physics
    assert main(["select", "--family", "fd", "physics=sh", "ndim=2"]) == 2
    assert main(["select", "bogus"]) == 2
    capsys.readouterr()
