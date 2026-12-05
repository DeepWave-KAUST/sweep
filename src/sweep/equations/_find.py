"""``find`` and ``select`` for the finite-difference equations.

Every registered class states what it solves in a ``traits`` class attribute
(a subclass only what differs from its bases); the rest of a row -- whether the
compiled kernels exist, a free surface, a topography -- is read off the class.
The spectral-element package has the same two functions over its own classes
(``sweep.sem.equations``); neither looks into the other.
"""
from __future__ import annotations

import inspect

from .._equation_select import (AmbiguousEquation, Catalogue,  # noqa: F401
                                NoEquation, merged_traits)
from ._registry import _CANONICAL, _METHOD

#: What a finite-difference equation states in its ``traits`` and the values
#: each may take.
#:
#: ``formulation``: ``"pressure"`` is the 2nd-order equation in one pressure
#: field, ``"velocity-pressure"`` and ``"velocity-stress"`` the 1st-order
#: systems, ``"pure-qp"`` the pure quasi-P anisotropic equation (Liang et al.
#: 2023), ``"eta"`` Alkhalifah's (2000), ``"displacement"`` the 2nd-order
#: elastic one, ``"momentum-stress"`` the vector-reflectivity elastic system
#: and ``"stress-strain-rate"`` Zhao's DAS system. ``grid``: ``"node"`` has
#: every field on the nodes, ``"sg"`` is the standard staggered grid, ``"rsg"``
#: the rotated one, ``"curvilinear"`` the boundary-fitted grid of a topography.
#: ``purpose``: ``"born"`` is the linearised (LSRTM) pair of a forward class,
#: ``"das"`` reads strain rates out. ``parameterization``: ``None`` is
#: velocities and density; ``"impedance"`` and ``"reflectivity"`` take the
#: density contrast as an impedance or as a vector reflectivity.
#: ``attenuation``: ``"constant-q"`` is Zhu & Harris (2014), ``"gsls"`` the
#: generalized standard linear solid.
TRAIT_VALUES: dict[str, tuple] = {
    "physics": ("acoustic", "elastic", "pseudoelastic", "poroelastic"),
    "symmetry": ("iso", "vti", "tti"),
    "attenuation": (None, "constant-q", "gsls"),
    "formulation": ("pressure", "velocity-pressure", "velocity-stress",
                    "pure-qp", "eta", "displacement", "momentum-stress",
                    "stress-strain-rate"),
    "grid": ("node", "sg", "rsg", "curvilinear"),
    "purpose": ("forward", "born", "das"),
    "parameterization": (None, "impedance", "reflectivity"),
    "ndim": (2, 3),
}


def _classes() -> dict:
    """``{canonical name: class}`` of the finite-difference equations, sorted."""
    return {name: cls for cls, name in sorted(_CANONICAL.items(),
                                              key=lambda kv: kv[1])
            if _METHOD.get(cls, "fd") == "fd"}


def traits(cls) -> dict:
    """The class's ``traits``: its bases' merged, the class's own last.

    A subclass states only what differs (``ElasticTTISG`` says ``grid="sg"``
    over the rotated-grid ``ElasticTTI``). A missing trait or a value outside
    :data:`TRAIT_VALUES` raises.
    """
    return merged_traits(cls, TRAIT_VALUES)


def _models(cls):
    """The class's ``models`` list where it is readable without an instance."""
    try:
        attr = inspect.getattr_static(cls, "models")
    except AttributeError:
        return None
    if isinstance(attr, property):
        try:
            attr = attr.fget(cls)
        except Exception:
            return None
    return list(attr) if isinstance(attr, (list, tuple)) else None


def summary(cls) -> dict:
    """What picks an equation, as data -- the columns of :func:`describe`.

    The class's :func:`traits`, then ``c`` (the compiled ``impl="c"`` kernels
    exist), ``free_surface`` (it takes one), ``topography`` (it takes a
    ``topography=``: the image-method staircase on ``impl="eager"``, or the
    curvilinear grid) and ``models``.
    """
    t = traits(cls)
    return {
        **t,
        "c": bool(cls.supports_torch_binding()),
        "free_surface": bool(cls.supports_free_surface),
        "topography": bool(cls.supports_image_topography
                           or t["grid"] == "curvilinear"),
        "models": _models(cls),
    }


def _table(names) -> str:
    classes = _classes()
    head = (f"  {'equation':19s} {'physics':13s} {'sym':3s} {'atten':10s} "
            f"{'formulation':18s} {'grid':11s} {'purpose':7s} {'param':12s} "
            f"{'D':>1s} {'c':>3s} {'fs':>3s} {'topo':>4s}  models")
    rows = [head, "  " + "-" * (len(head) - 2)]
    yn = lambda flag: "yes" if flag else "no"            # noqa: E731
    for name in names:
        s = summary(classes[name])
        rows.append(
            f"  {name:19s} {s['physics']:13s} {s['symmetry']:3s} "
            f"{s['attenuation'] or '-':10s} {s['formulation']:18s} "
            f"{s['grid']:11s} {s['purpose']:7s} "
            f"{s['parameterization'] or '-':12s} {s['ndim']:>1d} "
            f"{yn(s['c']):>3s} {yn(s['free_surface']):>3s} "
            f"{yn(s['topography']):>4s}  "
            f"{', '.join(s['models']) if s['models'] else '?'}")
    return "\n".join(rows)


def describe() -> str:
    """One line per finite-difference equation: everything needed to pick one.

    ``physics``, ``sym`` (symmetry), ``atten`` (attenuation), ``formulation``,
    ``grid``, ``purpose`` and ``param`` (parameterization) are the class's
    :func:`traits`, with the values of :data:`TRAIT_VALUES`; ``c`` says the
    compiled kernels exist, ``fs`` that the class takes a free surface,
    ``topo`` a ``topography=``. :func:`find` gives the rows that meet
    conditions.
    """
    return _table(list(_classes()))


def find(**conditions) -> list:
    """The finite-difference equation classes that meet every condition.

    The conditions are the columns of :func:`describe`: the traits
    (``physics``, ``symmetry``, ``attenuation``, ``formulation``, ``grid``,
    ``purpose``, ``parameterization``, ``ndim``; values in
    :data:`TRAIT_VALUES`) and ``c``, ``free_surface``, ``topography``
    (``True`` or ``False``). A condition left out does not filter: nothing is
    assumed, so ``find(physics="elastic")`` lists the Born, the DAS and the
    anisotropic classes too. An unknown condition or value raises.

    >>> import sweep.equations as eq
    >>> eq.find(physics="elastic", symmetry="tti", ndim=3)
    [<class 'sweep.equations.elastic_tti_sg3d.ElasticTTISG3D'>]
    >>> print(eq.find(physics="elastic", symmetry="tti", ndim=2))
    ... # ElasticTTI (rsg), ElasticTTI2nd (displacement), ElasticTTISG (sg)

    It only lists; the choice among several rows (a rotated or a standard
    staggered grid, a 1st- or a 2nd-order system) changes the numbers and is
    the caller's.
    """
    return _catalogue.find(**conditions)


def select(*, physics, ndim=None, shape=None, **conditions) -> type:
    """THE finite-difference equation class that meets the conditions; raises
    unless it is one.

    ``physics`` and the dimension (``ndim``, or the model's ``shape``) are
    required. What describes the problem has the plain one as its default:
    ``symmetry="iso"``, ``attenuation=None``, ``purpose="forward"`` and
    ``parameterization=None``. What picks an implementation -- ``formulation``
    and ``grid`` -- has NO default: left out, it does not filter. ``c=True``,
    ``free_surface=True`` and ``topography=True`` require a class with the
    compiled kernels, a free surface or a topography; leave them out
    otherwise. The values are :func:`find`'s.

    >>> import sweep.equations as eq
    >>> Eq = eq.select(physics="elastic", symmetry="tti", ndim=3)
    >>> Eq.__name__, Eq(spatial_order=8).models[:3]
    ('ElasticTTISG3D', ['vp0', 'vs0', 'rho'])

    It returns the class; construct it as usual (``Eq(spatial_order=...,
    device=...)``). Several classes left raise
    :class:`~sweep.equations.AmbiguousEquation`, which lists them and the
    columns they differ in: they are different discretisations whose numbers
    differ, so the choice is stated, never defaulted. None left raises
    :class:`~sweep.equations.NoEquation`, which names the conditions whose
    removal leaves some. A class added later can make a call that had one
    answer ambiguous; a configuration that must keep running names the class.
    """
    return _catalogue.select(physics=physics, ndim=ndim, shape=shape,
                             **conditions)


_catalogue = Catalogue(
    classes=_classes, info=summary, table=_table,
    name_of=lambda cls: _CANONICAL[cls],
    allowed=lambda: {**TRAIT_VALUES, "c": (True, False),
                     "free_surface": (True, False),
                     "topography": (True, False)},
    defaults=lambda physics: {"symmetry": "iso", "attenuation": None,
                              "purpose": "forward", "parameterization": None},
    implementation=("formulation", "grid"),
    capabilities=("c", "free_surface", "topography"),
)
