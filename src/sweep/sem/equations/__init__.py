"""SEM equation kernels (weak-form time-step functions).

Every module in this package that defines a class with ``field_specs`` is an
equation, and this package DISCOVERS them rather than listing them. Three
equations had been implemented but never added to the hand-kept export list
(``AcousticPotentialSEM2D``, ``AcousticElasticSEM2D``, ``ElasticSEM3DDeformed``),
so they were unreachable as ``sweep.sem.X`` and callers had to reach into the
private module path. Discovery makes that failure impossible: dropping a new
equation module into this directory exports it.

The listing below is likewise generated (see ``describe()``), so it cannot drift
from the code the way the previous hand-written table did. What a class cannot
derive from its mesh and its ``build`` -- the physics, the symmetry, the
attenuation, the formulation -- it states in a ``traits`` class attribute, and
``find()`` lists the classes that meet conditions on any of these.
"""

from __future__ import annotations

import importlib
import pkgutil

_EQUATIONS: dict[str, type] = {}
_MODULE_OF: dict[str, str] = {}

for _info in pkgutil.iter_modules(__path__):
    _mod = importlib.import_module(f"{__name__}.{_info.name}")
    for _name, _obj in vars(_mod).items():
        # An equation is a class that declares field_specs and is DEFINED here
        # (not merely imported into the module's namespace).
        if (isinstance(_obj, type) and hasattr(_obj, "field_specs")
                and getattr(_obj, "__module__", None) == _mod.__name__):
            _EQUATIONS[_name] = _obj
            _MODULE_OF[_name] = _info.name
            globals()[_name] = _obj

del _info, _mod, _name, _obj

__all__ = sorted(_EQUATIONS)


def equation_classes() -> dict[str, type]:
    """``{class name: class}`` for every equation in this package."""
    return dict(_EQUATIONS)


#: The physics an equation states about itself in its ``traits`` class attribute
#: and the values each may take. ``physics``, ``symmetry``, ``attenuation`` and
#: ``formulation`` are required of every class; ``permeability`` is the
#: poroelastic classes' own and ``None`` elsewhere.
#:
#: ``formulation``: ``"scalar"`` is the constant-density wave equation in one
#: field, ``"potential"`` SPECFEM's variable-density potential,
#: ``"displacement"`` the 2nd-order (Newmark) scheme and ``"velocity-stress"``
#: the 1st-order one. ``attenuation``: ``"gsls"`` is the velocity-stress
#: classes' generalized standard linear solid (``Qp``, ``Qs``), ``"specfem"``
#: SPECFEM2D's scheme on the displacement and potential forms (``Qk``, ``Qmu``).
TRAIT_VALUES: dict[str, tuple] = {
    "physics": ("acoustic", "elastic", "sh", "poroelastic", "fluid-solid"),
    "symmetry": ("iso", "vti", "tti"),
    "attenuation": (None, "gsls", "specfem"),
    "formulation": ("scalar", "potential", "displacement", "velocity-stress",
                    "potential-displacement"),
    "permeability": (None, "isotropic", "anisotropic"),
}
_OPTIONAL_TRAITS = ("permeability",)
_FLAT_MESH = ("quad4", "hex8")


def traits(cls) -> dict:
    """The class's ``traits``: its bases' merged, the class's own last.

    A subclass therefore states only what differs (``ElasticVTISEM3D`` says
    ``symmetry="vti"`` over ``ElasticTTISEM3D``). A missing required trait or a
    value outside :data:`TRAIT_VALUES` raises.
    """
    merged = {k: None for k in _OPTIONAL_TRAITS}
    for base in reversed(cls.__mro__):
        merged.update(vars(base).get("traits", {}))
    unknown = sorted(set(merged) - set(TRAIT_VALUES))
    if unknown:
        raise ValueError(
            f"{cls.__name__}.traits has unknown key(s) {unknown}; the traits "
            f"are {sorted(TRAIT_VALUES)}")
    missing = sorted(set(TRAIT_VALUES) - set(merged))
    if missing:
        raise ValueError(f"{cls.__name__} declares no {missing} in its traits")
    for key, value in merged.items():
        if value not in TRAIT_VALUES[key]:
            raise ValueError(
                f"{cls.__name__}.traits[{key!r}] = {value!r}; it is one of "
                f"{TRAIT_VALUES[key]}")
    return {key: merged[key] for key in TRAIT_VALUES}


def summary(cls) -> dict:
    """What picks an equation, as data -- the columns of :func:`describe`.

    The class's :func:`traits` (``physics``, ``symmetry``, ``attenuation``,
    ``formulation``, ``permeability``), then ``mesh`` (``"quad4"``, ``"quad9"``, ``"hex8"`` or ``"hex27"``), ``ndim``,
    ``topography`` (the mesh family admits one), ``cpml`` (``"yes"``,
    ``"split"`` or ``"NO"``, see :func:`describe`), ``fields`` (the state, in
    order), ``sources`` and ``receivers`` (the fields a source drives and the
    receivers sample) and ``derived`` (the receiver components computed from
    those, such as ``p``). ``sweep show`` prints it.
    """
    import inspect

    from ..fields import MESH_NDIM, mesh_kind
    from ..mesh import MESH_BUILDERS

    kind = mesh_kind(cls)
    params = inspect.signature(cls.build).parameters
    # "split" = the fluid-solid form, which takes cpml_ac AND cpml_el
    # rather than one cpml. PropSEM supplies both via the equation's
    # cpml_builders declaration, so "split" is informational, not a gap.
    cpml = ("yes" if "cpml" in params
            else "split" if any(k.startswith("cpml_") for k in params)
            else "NO")
    return {
        **traits(cls),
        "mesh": kind,
        "ndim": MESH_NDIM[kind],
        "topography": MESH_BUILDERS[kind][1] is not None,
        "cpml": cpml,
        "fields": [s.name for s in cls.field_specs],
        "sources": [s.name for s in cls.field_specs if s.supports_source],
        "receivers": [s.name for s in cls.field_specs if s.supports_receiver],
        "derived": list(getattr(cls, "derived_receiver_types", {})),
    }


def _table(names) -> str:
    """The :func:`describe` rows of the classes named."""
    head = (f"  {'equation':27s} {'physics':11s} {'sym':3s} {'atten':7s} "
            f"{'formulation':22s} {'mesh':6s} {'D':>1s} {'topo':>5s} "
            f"{'cpml':>5s} {'flds':>5s}  records")
    rows = [head, "  " + "-" * (len(head) - 2)]
    for name in names:
        s = summary(_EQUATIONS[name])
        topo = "yes" if s["topography"] else "no"
        rows.append(f"  {name:27s} {s['physics']:11s} {s['symmetry']:3s} "
                    f"{s['attenuation'] or '-':7s} {s['formulation']:22s} "
                    f"{s['mesh']:6s} {s['ndim']:>1d} {topo:>5s} "
                    f"{s['cpml']:>5s} {len(s['fields']):>5d}  "
                    f"{', '.join(s['receivers'])}")
    return "\n".join(rows)


def describe() -> str:
    """One line per equation: everything needed to pick one.

    The columns exist because none of this is inferable from the class name.
    ``AcousticPotentialSEM2D`` has no "Deformed" in its name yet runs on a
    curved mesh and supports topography; ``ElasticVSSEM3D`` has none either and
    does not. And ``VS`` (velocity-stress) is a different FORMULATION, not a
    different mesh, which the anisotropic classes' names do not carry at all
    (``ElasticTTISEM3D`` is velocity-stress): read it off the ``formulation``
    column.

    ``physics``, ``sym`` (symmetry), ``atten`` (attenuation) and
    ``formulation`` are the class's :func:`traits`. ``topo`` says the mesh
    family admits a ``topography``; ``cpml`` says ``build()`` accepts an
    absorbing profile at all. An equation with ``cpml no`` is a reflecting box:
    PropSEM refuses an ``abcn`` for it. :func:`find` gives the rows that meet
    conditions.
    """
    return _table(__all__)


class _Found(list):
    """The classes :func:`find` returns; ``print`` gives their :func:`describe` rows."""

    def __str__(self):
        return _table([cls.__name__ for cls in self])


def find(**conditions) -> list:
    """The equation classes that meet every condition, as a list.

    The conditions are the columns of :func:`describe`: the traits
    (``physics``, ``symmetry``, ``attenuation``, ``formulation``,
    ``permeability``; values in :data:`TRAIT_VALUES`), ``ndim`` (2 or 3),
    ``mesh`` (``"flat"``, ``"curved"`` or a family, ``"quad4"``, ``"quad9"``,
    ``"hex8"``, ``"hex27"``), ``topography`` (the class takes one) and ``cpml``
    (it takes an absorbing layer). A condition left out does not filter: nothing
    is assumed, so ``find(physics="elastic")`` lists the anisotropic and the
    attenuating classes too. An unknown condition or value raises.

    >>> import sweep.sem.equations as eq
    >>> eq.find(physics="elastic", symmetry="tti", ndim=3, topography=True)
    [<class 'sweep.sem.equations.elastic_tti_vs3d.ElasticTTISEM3DDeformed'>]
    >>> print(eq.find(physics="elastic", symmetry="iso", attenuation=None, ndim=3))
    ... # the four classes, one per row: displacement or velocity-stress, flat or curved

    It only lists; the choice among several rows (displacement or
    velocity-stress, flat or curved) changes the numbers and is the caller's.
    """
    from ..fields import MESH_NDIM

    allowed = {
        **TRAIT_VALUES,
        "ndim": (2, 3),
        "mesh": ("flat", "curved") + tuple(sorted(MESH_NDIM)),
        "topography": (True, False),
        "cpml": (True, False),
    }
    unknown = sorted(set(conditions) - set(allowed))
    if unknown:
        raise TypeError(
            f"find() got unknown condition(s) {unknown}; it takes "
            f"{list(allowed)}")
    for key, value in conditions.items():
        # bool is an int: ndim=True must not pass as 1, nor cpml=1 as True
        if not any(value is v or (type(value) is type(v) and value == v)
                   for v in allowed[key]):
            raise ValueError(
                f"find({key}={value!r}): {key} is one of {allowed[key]}")

    def meets(info, key, value):
        if key == "mesh" and value in ("flat", "curved"):
            return (info["mesh"] in _FLAT_MESH) == (value == "flat")
        if key == "cpml":
            return (info["cpml"] != "NO") == value
        return info[key] == value

    found = _Found()
    for name in __all__:
        info = summary(_EQUATIONS[name])
        if all(meets(info, k, v) for k, v in conditions.items()):
            found.append(_EQUATIONS[name])
    return found


class NoEquation(LookupError):
    """:func:`select` found no class that meets the conditions."""


class AmbiguousEquation(LookupError):
    """:func:`select` found several classes and will not pick among them."""


def _spell(conditions, defaulted=()) -> str:
    # the permeability nobody asked about is noise outside the Biot classes
    return ", ".join(f"{k}={v!r}" + (" (default)" if k in defaulted else "")
                     for k, v in conditions.items()
                     if not (k == "permeability" and v is None and k in defaulted))


def select(*, physics, ndim=None, shape=None, **conditions) -> type:
    """THE equation class that meets the conditions; raises unless it is one.

    ``physics`` and the dimension (``ndim``, or the model's ``shape``) are
    required. What describes the medium has the plain medium as its default:
    ``symmetry="iso"``, ``attenuation=None`` and, for
    ``physics="poroelastic"``, ``permeability="isotropic"``. What picks an
    implementation -- ``formulation`` and ``mesh`` (``"flat"``, ``"curved"`` or
    a family) -- has NO default: left out, it does not filter. ``topography=True``
    and ``cpml=True`` require a class that takes a topography or an absorbing
    layer; leave them out otherwise. The values are :func:`find`'s.

    >>> import sweep.sem.equations as eq
    >>> eq.select(physics="elastic", symmetry="tti", ndim=3, topography=True)
    <class 'sweep.sem.equations.elastic_tti_vs3d.ElasticTTISEM3DDeformed'>

    Several classes left raise :class:`AmbiguousEquation`, which lists them and
    the columns they differ in: they are different discretisations (the
    displacement and the velocity-stress forms, a flat and a curved mesh) whose
    numbers differ, so the choice is stated, never defaulted. None left raises
    :class:`NoEquation`, which names the conditions whose removal leaves some.
    A class added later can make a call that had one answer ambiguous; a
    configuration that must keep running names the class, which is what this
    returns (``select(...).__name__``).
    """
    from ..fields import MESH_NDIM

    if shape is not None:
        n = len(tuple(shape))
        if ndim is not None and ndim != n:
            raise ValueError(f"select(ndim={ndim!r}, shape={tuple(shape)!r}): "
                             f"the shape is {n}-D")
        ndim = n
    if ndim is None:
        raise TypeError("select() needs the dimension: ndim=2 or 3, or shape=")
    takes = ("symmetry", "attenuation", "permeability", "formulation", "mesh",
             "topography", "cpml")
    unknown = sorted(set(conditions) - set(takes))
    if unknown:
        raise TypeError(
            f"select() got unknown condition(s) {unknown}; it takes "
            f"{['physics', 'ndim', 'shape', *takes]}")
    for key in ("topography", "cpml"):
        if key in conditions and conditions[key] is not True:
            raise ValueError(
                f"select({key}={conditions[key]!r}): {key}=True requires a "
                f"class that takes one; leave it out otherwise (mesh='flat' "
                f"asks for the flat mesh)")
    defaults = {"symmetry": "iso", "attenuation": None,
                "permeability": "isotropic" if physics == "poroelastic" else None}
    defaulted = [k for k in defaults if k not in conditions]
    asked = {"physics": physics, "ndim": ndim, **defaults, **conditions}
    found = find(**asked)          # validates every value
    call = f"select({_spell(asked, defaulted)})"
    if len(found) == 1:
        return found[0]
    if found:
        rows = [summary(c) for c in found]
        differ = [k for k in ("formulation", "mesh", "topography", "cpml")
                  if len({r[k] for r in rows}) > 1]
        free = [k for k in differ if k in ("formulation", "mesh")
                and k not in conditions]
        need = [k + "=True" for k in differ if k in ("topography", "cpml")
                and k not in conditions]
        raise AmbiguousEquation(
            f"{call} leaves {len(found)} classes, which differ in "
            f"{', '.join(differ)}:\n{found}\n"
            f"These are different discretisations and do not give the same "
            f"numbers; state {' or '.join(k + '=' for k in free) or 'the class'}"
            + (f" (or require {' / '.join(need)})" if need else "") + ".")
    # nothing: which single condition, taken away, leaves classes?
    hints = []
    for key in asked:
        if key in ("physics", "ndim"):
            continue
        rest = find(**{k: v for k, v in asked.items() if k != key})
        if rest:
            was = f"{key}={asked[key]!r}" + (" (default)" if key in defaulted else "")
            hints.append(f"  without {was}: " + ", ".join(
                f"{c.__name__} ({key}={_condition_value(c, key)!r})" for c in rest))
    if hints:
        tail = "\n" + "\n".join(hints)
    elif find(physics=physics):
        tail = (f" No single condition is in the way; "
                f"print(find(physics={physics!r})) lists what there is.")
    else:
        tail = f" There is no {physics!r} class."
    raise NoEquation(f"{call} matches no class.{tail}")


def _condition_value(cls, key):
    """What ``cls`` has for the :func:`find` condition ``key``."""
    info = summary(cls)
    if key == "cpml":
        return info["cpml"] != "NO"
    return info[key]


def alternatives(cls, **changes) -> list:
    """The classes of ``cls``'s physics, symmetry, attenuation, permeability
    and dimension that meet ``changes`` (:func:`find` conditions), ``cls``
    excluded -- what an error about ``cls`` can point to. The formulation is
    not held: an alternative may be another discretisation, which
    :func:`named` says."""
    info = summary(cls)
    keep = {k: info[k] for k in ("physics", "symmetry", "attenuation",
                                 "permeability", "ndim")}
    return [c for c in find(**{**keep, **changes}) if c is not cls]


def named(classes) -> str:
    """``"A (formulation, mesh), B (...)"`` for an error message."""
    return ", ".join(
        f"{c.__name__} ({summary(c)['formulation']}, {summary(c)['mesh']})"
        for c in classes)
