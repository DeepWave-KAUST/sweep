"""Looking an equation class up by what it does: the code ``find`` and
``select`` share between ``sweep.equations`` (finite differences) and
``sweep.sem.equations`` (spectral elements).

Each package keeps its own classes, its own ``traits`` vocabulary and its own
table; a :class:`Catalogue` holds those and gives the two functions. It imports
nothing of either, so neither package pulls in the other.
"""
from __future__ import annotations


class NoEquation(LookupError):
    """``select`` found no class that meets the conditions."""


class AmbiguousEquation(LookupError):
    """``select`` found several classes and will not pick among them."""


def merged_traits(cls, values: dict, optional=()) -> dict:
    """``cls``'s ``traits``: its bases' merged, the class's own last, checked
    against ``values`` (``{trait: allowed values}``). A subclass therefore
    states only what differs. A missing trait (``optional`` ones are ``None``),
    an unknown one or a value outside ``values`` raises."""
    merged = {k: None for k in optional}
    for base in reversed(cls.__mro__):
        merged.update(vars(base).get("traits", {}))
    unknown = sorted(set(merged) - set(values))
    if unknown:
        raise ValueError(
            f"{cls.__name__}.traits has unknown key(s) {unknown}; the traits "
            f"are {sorted(values)}")
    missing = sorted(set(values) - set(merged))
    if missing:
        raise ValueError(f"{cls.__name__} declares no {missing} in its traits")
    for key, value in merged.items():
        if value not in values[key]:
            raise ValueError(
                f"{cls.__name__}.traits[{key!r}] = {value!r}; it is one of "
                f"{values[key]}")
    return {key: merged[key] for key in values}


class Found(list):
    """The classes ``find`` returns; ``print`` gives their table rows."""

    _table = _name_of = None

    def __str__(self):
        return self._table([self._name_of(cls) for cls in self])


class Catalogue:
    """One package's equations, as ``find`` and ``select`` see them.

    ``classes()`` is ``{name: class}`` in listing order; ``info(cls)`` the
    class's value for every condition; ``allowed()`` ``{condition: values}``;
    ``table(names)`` the rows to print. ``defaults(physics)`` are the
    conditions ``select`` assumes (the plain medium); ``implementation`` the
    ones it never assumes; ``capabilities`` the ones it takes as ``True`` only,
    with ``capability_note`` closing the refusal of a ``False``. ``meets(info,
    key, value)`` overrides plain equality, ``value_of(cls, key)`` what an
    error prints for a class and ``name_of(cls)`` its public name (the FD
    registry's ``Elastic3D`` is a class called ``Elastic``).
    """

    def __init__(self, *, classes, info, allowed, table, defaults,
                 implementation, capabilities, capability_note="",
                 meets=None, value_of=None, name_of=None):
        self.classes, self.info, self.allowed = classes, info, allowed
        self.table, self.defaults = table, defaults
        self.implementation, self.capabilities = implementation, capabilities
        self.capability_note = capability_note
        self.meets = meets or (lambda info, key, value: info[key] == value)
        self.value_of = value_of or (lambda cls, key: self.info(cls)[key])
        self.name_of = name_of or (lambda cls: cls.__name__)

    # ------------------------------------------------------------------ #
    def find(self, **conditions) -> list:
        allowed = self.allowed()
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
        found = Found()
        found._table, found._name_of = self.table, self.name_of
        for cls in self.classes().values():
            info = self.info(cls)
            if all(self.meets(info, k, v) for k, v in conditions.items()):
                found.append(cls)
        return found

    # ------------------------------------------------------------------ #
    def select(self, *, physics, ndim=None, shape=None, **conditions) -> type:
        if shape is not None:
            n = len(tuple(shape))
            if ndim is not None and ndim != n:
                raise ValueError(
                    f"select(ndim={ndim!r}, shape={tuple(shape)!r}): "
                    f"the shape is {n}-D")
            ndim = n
        if ndim is None:
            raise TypeError(
                "select() needs the dimension: ndim=2 or 3, or shape=")
        takes = [k for k in self.allowed() if k not in ("physics", "ndim")]
        unknown = sorted(set(conditions) - set(takes))
        if unknown:
            raise TypeError(
                f"select() got unknown condition(s) {unknown}; it takes "
                f"{['physics', 'ndim', 'shape', *takes]}")
        for key in self.capabilities:
            if key in conditions and conditions[key] is not True:
                raise ValueError(
                    f"select({key}={conditions[key]!r}): {key}=True requires "
                    f"a class that has it; leave it out otherwise"
                    + self.capability_note)
        defaults = self.defaults(physics)
        defaulted = [k for k in defaults if k not in conditions]
        asked = {"physics": physics, "ndim": ndim, **defaults, **conditions}
        found = self.find(**asked)          # validates every value
        call = f"select({_spell(asked, defaulted)})"
        if len(found) == 1:
            return found[0]
        if found:
            columns = (*self.implementation, *self.capabilities)
            differ = [k for k in columns
                      if len({_hashable(self.value_of(c, k)) for c in found}) > 1]
            free = [k for k in differ if k in self.implementation
                    and k not in conditions]
            need = [k + "=True" for k in differ if k in self.capabilities
                    and k not in conditions]
            raise AmbiguousEquation(
                f"{call} leaves {len(found)} classes, which differ in "
                f"{', '.join(differ) or 'nothing select takes'}:\n{found}\n"
                f"These are different discretisations and do not give the same "
                f"numbers; state "
                f"{' or '.join(k + '=' for k in free) or 'the class'}"
                + (f" (or require {' / '.join(need)})" if need else "") + ".")
        # nothing: which single condition, taken away, leaves classes?
        hints = []
        for key in asked:
            if key in ("physics", "ndim"):
                continue
            rest = self.find(**{k: v for k, v in asked.items() if k != key})
            if rest:
                was = f"{key}={asked[key]!r}" + (
                    " (default)" if key in defaulted else "")
                hints.append(f"  without {was}: " + ", ".join(
                    f"{self.name_of(c)} ({key}={self.value_of(c, key)!r})"
                    for c in rest))
        if hints:
            tail = "\n" + "\n".join(hints)
        elif self.find(physics=physics):
            tail = (f" No single condition is in the way; "
                    f"print(find(physics={physics!r})) lists what there is.")
        else:
            tail = f" There is no {physics!r} class."
        raise NoEquation(f"{call} matches no class.{tail}")


def _hashable(value):
    return tuple(value) if isinstance(value, list) else value


def _spell(conditions, defaulted=()) -> str:
    # a default of None nobody asked about (the permeability outside the Biot
    # classes, the parameterization) is noise; the medium's own stay
    quiet = ("permeability", "parameterization")
    return ", ".join(f"{k}={v!r}" + (" (default)" if k in defaulted else "")
                     for k, v in conditions.items()
                     if not (k in quiet and v is None and k in defaulted))
