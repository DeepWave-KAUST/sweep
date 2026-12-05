"""sweep CLI — engine introspection (`list equations`, `show <Eq>`,
`find` / `select` an equation by what it solves), the
benchmark datasets and the Agent Skill installer (`skill install`).

Both solver families answer: the finite-difference equations of
`sweep.equations` and the spectral-element ones of `sweep.sem`.

The task-running / FWI / LSRTM YAML driver is in `sweepx`:
`pip install sweepx` and use `sweep-tasks run task.yaml`.
"""

import argparse
import sys
import difflib
import inspect


def _format_yes_no(value):
    return "yes" if value else "no"


def _format_models(models):
    return str(models) if models is not None else "N/A"


def _read_class_metadata(cls, name):
    try:
        descriptor = inspect.getattr_static(cls, name)
    except AttributeError:
        return None

    if isinstance(descriptor, property):
        try:
            return descriptor.fget(cls)
        except Exception:
            return None

    return descriptor


def _iter_equation_rows():
    import sweep
    import sweep.equations as eq

    torch_binding_available = sweep.is_torch_binding_available()
    rows = []

    for name, obj in sorted(eq.equation_classes().items()):
        models = _read_class_metadata(obj, "models")
        binding_supported = eq.supports_torch_binding(obj)
        rows.append(
            {
                "name": name,
                "models": _format_models(models),
                "torch_binding_support": _format_yes_no(binding_supported),
                "torch_binding_available": _format_yes_no(
                    binding_supported and torch_binding_available
                ),
            }
        )

    return rows


def _sem_registry():
    """``{name: class}`` of the spectral-element equations (``sweep.sem``).

    They are not in the FD registry: they do not subclass ``WaveEquation``
    and run with ``PropSEM``, not ``PropTorch``.
    """
    from sweep.sem.equations import equation_classes

    return equation_classes()


def _iter_sem_rows():
    import sweep
    from sweep.sem.equations import summary
    from sweep.sem.prop_base import propsem_models
    from sweep.sem.prop_c import C_SUPPORTED

    torch_binding_available = sweep.is_torch_binding_available()
    rows = []

    for name, cls in sorted(_sem_registry().items()):
        info = summary(cls)
        binding_supported = cls in C_SUPPORTED
        rows.append(
            {
                "name": name,
                "mesh": f"{info['mesh']} {info['ndim']}-D"
                        + (", topography" if info["topography"] else ""),
                "models": _format_models(propsem_models(cls)),
                "torch_binding_support": _format_yes_no(binding_supported),
                "torch_binding_available": _format_yes_no(
                    binding_supported and torch_binding_available
                ),
            }
        )

    return rows


def _print_table(rows, headers):
    widths = {
        key: max([len(header)] + [len(row[key]) for row in rows])
        for header, key in headers
    }
    print(
        "  "
        + "  ".join(header.ljust(widths[key]) for header, key in headers)
    )
    print(
        "  "
        + "  ".join("-" * widths[key] for _, key in headers)
    )

    for row in rows:
        print(
            "  "
            + "  ".join(row[key].ljust(widths[key]) for _, key in headers)
        )


def list_equations():
    print("Available equations:\n")
    print("Finite difference (sweep.equations, run with PropTorch):\n")
    _print_table(_iter_equation_rows(), [
        ("Equation", "name"),
        ("Models", "models"),
        ("Torch Binding", "torch_binding_support"),
        ("Binding Ready", "torch_binding_available"),
    ])
    print("\nSpectral element (sweep.sem, run with PropSEM):\n")
    _print_table(_iter_sem_rows(), [
        ("Equation", "name"),
        ("Mesh", "mesh"),
        ("Models", "models"),
        ("Torch Binding", "torch_binding_support"),
        ("Binding Ready", "torch_binding_available"),
    ])


#: Not equations, but the names users most plausibly type at ``sweep show``:
#: they live in ``sweep.equations`` and dispatch to real equation classes.
_FACADES = ("DAS", "AcousticAniso")


def list_wavefields(class_name):
    """Print one equation's wavefields and models. Returns a process exit code.

    Resolution goes through the registry, not ``getattr(sweep.equations, ...)``.
    The module namespace also holds ``FieldSpec``, ``WaveEquation``, the facades
    and every imported symbol, so the attribute lookup answered for names that
    are not equations at all -- and then described them as facades.
    """
    import sweep
    import sweep.equations as eq

    registry = eq.equation_classes()
    cls = registry.get(class_name)

    if cls is None:
        sem = _sem_registry()
        if class_name in sem:
            return _show_sem_equation(class_name, sem[class_name])
        if class_name in _FACADES:
            print(f"\n=== {class_name} ===")
            print(f"  {class_name} is a facade/dispatcher, not a wave equation:")
            print(f"  it selects a raw equation class from its constructor "
                  f"arguments.")
            print(f"  Use `sweep show <RawClass>` on the one it dispatches to.")
            return 1
        print(f"No such wave equation: {class_name}")
        near = difflib.get_close_matches(class_name, sorted(registry) + sorted(sem),
                                         n=3)
        if near:
            print(f"  Did you mean: {', '.join(near)}?")
        print("  `sweep list equations` names all "
              f"{len(registry)} finite-difference and {len(sem)} spectral-element "
              f"equations.")
        return 1

    wavefields = _read_class_metadata(cls, "wavefields")
    models = _read_class_metadata(cls, "models")

    print(f"\n=== {class_name} ===")
    binding_supported = eq.supports_torch_binding(cls)
    binding_available = binding_supported and sweep.is_torch_binding_available()

    if wavefields is not None:
        print(f"  Wavefields: {wavefields}")
    else:
        print("  Wavefields: N/A")

    if models is not None:
        print(f"  Needed models: {models}")
    else:
        print("  Needed models: N/A")

    print(f"  Torch binding support: {_format_yes_no(binding_supported)}")
    print(f"  Torch binding available: {_format_yes_no(binding_available)}")
    return 0


#: What ``summary()["cpml"]`` means for a caller of PropSEM.
_SEM_CPML = {
    "yes": "yes",
    "split": "yes (an acoustic and an elastic profile)",
    "NO": "no -- a reflecting box, abcn=0 only",
}


def _show_sem_equation(class_name, cls):
    """``sweep show`` for a spectral-element equation (``sweep.sem``)."""
    import sweep
    from sweep.sem.equations import summary
    from sweep.sem.prop_base import propsem_models
    from sweep.sem.prop_c import C_SUPPORTED

    info = summary(cls)
    binding_supported = cls in C_SUPPORTED
    binding_available = binding_supported and sweep.is_torch_binding_available()

    print(f"\n=== {class_name} ===")
    print("  Spectral element: sweep.sem, run with PropSEM")
    print(f"  Mesh: {info['mesh']}, {info['ndim']}-D, "
          f"topography: {_format_yes_no(info['topography'])}")
    print(f"  C-PML: {_SEM_CPML[info['cpml']]}")
    print(f"  Wavefields: {info['fields']}")
    # an equation that names its PropSEM sources (Biot) takes exactly those
    names = list(getattr(cls, "propsem_source_names", None) or ())
    if names:
        print(f"  Source types: {names}")
    else:
        print(f"  Source fields: {info['sources']}")
    print(f"  Receiver types: {info['receivers'] + info['derived']}")
    print(f"  Needed models: {propsem_models(cls)}")
    print(f"  Torch binding support: {_format_yes_no(binding_supported)}")
    print(f"  Torch binding available: {_format_yes_no(binding_available)}")
    return 0


def _parse_condition(text):
    """``key=value`` of ``sweep find``: ``none``, ``true``, ``false`` and
    integers are read as such, anything else is the string."""
    key, sep, value = text.partition("=")
    if not sep or not key:
        raise ValueError(f"{text!r} is not key=value")
    low = value.lower()
    if low in ("none", "true", "false"):
        return key, {"none": None, "true": True, "false": False}[low]
    return key, int(value) if value.lstrip("-").isdigit() else value


def find_equations(conditions, family=None):
    """``sweep find``: the classes of each family that meet the conditions.

    A family that has no such condition (``grid`` is the finite-difference
    one, ``mesh`` the spectral-element one) or no such value (``physics=sh``)
    is reported as not searched, with the reason; a query no family can run
    fails.
    """
    import sweep.equations as fd

    try:
        asked = dict(_parse_condition(c) for c in conditions)
    except ValueError as err:
        print(f"sweep find: {err}", file=sys.stderr)
        return 2
    families = [("fd", "Finite difference (sweep.equations, run with PropTorch)",
                 lambda: fd.find)]
    families.append(("sem", "Spectral element (sweep.sem.equations, run with PropSEM)",
                     lambda: __import__("sweep.sem.equations",
                                        fromlist=["find"]).find))
    searched = 0
    for key, title, get in families:
        if family not in (None, key):
            continue
        print(f"{title}:\n")
        try:
            found = get()(**asked)
        except (TypeError, ValueError) as err:
            # a condition or a value this family does not have
            print(f"  not searched: {err}\n")
            continue
        searched += 1
        print(str(found) if found else "  none")
        print()
    # a query no family could run is a mistake in the query
    return 0 if searched else 2


def select_equation(conditions, family=None):
    """``sweep select``: the one class of each family the conditions leave,
    with the import that gets it and the models it takes -- or why there is
    not exactly one (the candidates, or the condition in the way).

    Exit 0 when a family gives a class, 1 when none does, 2 for a query no
    family can run.
    """
    import sweep.equations as fd
    from sweep._equation_select import AmbiguousEquation, NoEquation

    try:
        asked = dict(_parse_condition(c) for c in conditions)
    except ValueError as err:
        print(f"sweep select: {err}", file=sys.stderr)
        return 2

    def fd_select():
        cls = fd.select(**asked)
        name = fd._find._CANONICAL[cls]
        return (name, f"from sweep.equations import {name}",
                fd.summary(cls)["models"], "PropTorch")

    def sem_select():
        import sweep.sem.equations as sem
        from sweep.sem.prop_base import propsem_models
        cls = sem.select(**asked)
        return (cls.__name__, f"from sweep.sem import {cls.__name__}",
                propsem_models(cls), "PropSEM")

    families = [("fd", "Finite difference", fd_select),
                ("sem", "Spectral element", sem_select)]
    searched = selected = 0
    for key, title, pick in families:
        if family not in (None, key):
            continue
        print(f"{title}:\n")
        try:
            name, how, models, prop = pick()
        except (AmbiguousEquation, NoEquation) as err:
            searched += 1
            print("  " + str(err).replace("\n", "\n  ") + "\n")
            continue
        except (TypeError, ValueError) as err:
            # a condition or a value this family does not have
            print(f"  not searched: {err}\n")
            continue
        searched += 1
        selected += 1
        print(f"  {name}")
        print(f"    {how}")
        print(f"    models: {models}")
        print(f"    run with {prop}; details: sweep show {name}\n")
    if not searched:
        return 2
    return 0 if selected else 1


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='sweep',
        description='SWEEP (Seismic Wave Equation Exploration Platform) — engine introspection. '
                    'For YAML-driven FWI / LSRTM runs, install `sweepx` and use `sweep-tasks run`.',
    )
    subparsers = parser.add_subparsers(dest='command')

    list_parser = subparsers.add_parser('list', help='List components')
    show_parser = subparsers.add_parser('show', help='Show details for a wave equation class')
    find_parser = subparsers.add_parser(
        'find', help='Find equation classes by what they solve',
        description='List the equation classes that meet conditions on the columns '
                    'printed, e.g. `sweep find physics=elastic symmetry=tti ndim=3`. '
                    'Values: none, true, false, integers, else text.')
    find_parser.add_argument('conditions', nargs='*', metavar='key=value')
    find_parser.add_argument('--family', choices=['fd', 'sem'],
                             help='search one family only (default: both)')
    select_parser = subparsers.add_parser(
        'select', help='Name the one equation class that meets conditions',
        description='Like `sweep find`, but answers with the single class the '
                    'conditions leave in each family (physics= and ndim= are '
                    'required), or says why there is not exactly one. e.g. '
                    '`sweep select physics=elastic symmetry=tti ndim=3 topography=true`.')
    select_parser.add_argument('conditions', nargs='*', metavar='key=value')
    select_parser.add_argument('--family', choices=['fd', 'sem'],
                               help='ask one family only (default: both)')
    datasets_parser = subparsers.add_parser(
        'datasets', help='Benchmark velocity models (list/info/download/where)')

    list_parser.add_argument('component', choices=['equations'], help='Component type to list')
    show_parser.add_argument('component', help='Wave equation class name to show wavefields for')
    datasets_parser.add_argument('args', nargs=argparse.REMAINDER,
                                 help='subcommand + args (see `sweep datasets -h`)')
    from sweep.skill import add_parser as add_skill_parser
    add_skill_parser(subparsers)

    args = parser.parse_args(argv)

    if args.command == 'list' and args.component == 'equations':
        list_equations()
        return 0
    if args.command == 'show':
        return list_wavefields(args.component)
    if args.command == 'find':
        return find_equations(args.conditions, args.family)
    if args.command == 'select':
        return select_equation(args.conditions, args.family)
    if args.command == 'datasets':
        from sweep.datasets.cli import main as datasets_main
        return datasets_main(args.args)
    if args.command == 'skill':
        from sweep.skill import run as run_skill
        return run_skill(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main() or 0)
