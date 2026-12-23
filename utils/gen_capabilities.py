#!/usr/bin/env python
"""Generate ``docs/user-guide/capabilities.md`` from the equations' declarations.

    python utils/gen_capabilities.py            # rewrite the page
    python utils/gen_capabilities.py --check    # exit 1 if the page is stale

Every cell is read from what the code declares (class attributes,
``cuda_layout``, the ``c_refuse_grads`` hooks, the SEM dispatch tables), on a
CPU device and without the compiled core. The few facts no declaration carries
are the ``HAND_*`` tables below, each with its source; the page prints them in
a section of their own. ``test/test_capabilities_page.py`` fails when the page
and this script disagree.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
PAGE = REPO / "docs" / "user-guide" / "capabilities.md"

YES, NO, NA, WARN = "✅", "❌", "–", "⚠️"

# --------------------------------------------------------------------------
# Hand-written facts (no declaration to read them from).
# --------------------------------------------------------------------------
# impl='c' checkpointing refused by the compiled core at forward time: the qP
# adjoint needs the forward state of step it+1, which the chunk replay does
# not keep (comment on C_HAS_RECURSIVE_CKPT in equations/qP_vti.py, qP_tti.py).
HAND_C_NO_CKPT = ("AcousticVTI", "AcousticTTI", "AcousticVTIBorn", "AcousticTTIBorn")

# Domain decomposition of the eager propagator admits by a run-time probe of
# the step, not by declaration. Exceptions as stated in
# docs/user-guide/parallel.md ("The eager propagator") and exercised in
# test/test_eager_dd.py; every other FD class is admitted.
HAND_EAGER_DD = {
    "ViscoAcoustic": (NO, "each step uses the whole grid"),
    "PseudoelasticP": (NO, "each step uses the whole grid"),
    "AcousticVTI": ("⚠️", "set `s_gradient='frozen'` or `'exact'`"),
    "AcousticTTI": ("⚠️", "set `s_gradient='frozen'` or `'exact'`"),
    "AcousticVTIBorn": ("⚠️", "set `s_gradient='frozen'` or `'exact'`"),
    "AcousticTTIBorn": ("⚠️", "set `s_gradient='frozen'` or `'exact'`"),
}

FAMILIES = (
    ("Acoustic", lambda n: n.startswith(("Acoustic", "Visco", "Pseudo")) and "Elastic" not in n
        and not any(k in n for k in ("VTI", "TTI", "Tariq"))),
    ("Anisotropic acoustic", lambda n: n.startswith("Acoustic")),
    ("Elastic, visco-elastic and poroelastic", lambda n: n.startswith(("Elastic", "ViscoElastic", "Biot"))),
    ("DAS", lambda n: n.startswith("DAS")),
)


def _raises(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except NotImplementedError:
        return True
    return False


def _mark(flag):
    return YES if flag else NO


def _code_list(names):
    return ", ".join(f"`{n}`" for n in names)


def _name(name):
    """A class name that stays on one line in a table cell."""
    return f'<code style="white-space: nowrap">{name}</code>'


def _table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(" --- " for _ in header) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


# --------------------------------------------------------------------------
# FD
# --------------------------------------------------------------------------
def _dd_spec(eq, layout):
    """The schedule ``ModelParallel`` picks (parallel/dd_propagator.py)."""
    from sweep.equations.slot_table import slot_table_of
    from sweep.parallel.dd_spec import ACOUSTIC_DD, BORN_DD, ELASTIC_DD, VRZ_DD, VRZ_DD_TILED

    table = slot_table_of(eq)
    return (ELASTIC_DD if not table.u_blocks
            else BORN_DD if len(table.u_blocks) > 1
            else ACOUSTIC_DD if not layout.dd_coupling_nvar
            else VRZ_DD_TILED if eq.so in layout.dd_tiled_gradient_orders
            else VRZ_DD)


def _compiled_dd(eq, layout):
    from sweep.parallel.dd_propagator import check_dd_admission

    if not layout.stepped or layout.slots is None:
        return NO, "use `impl='eager'`"
    try:
        check_dd_admission(eq, layout, _dd_spec(eq, layout))
    except NotImplementedError:
        return NO, "use `impl='eager'`"
    return YES, ""


def _model_grads(eq, mode):
    """Models whose impl='c' gradient the equation's hook does not refuse."""
    hook = getattr(eq, "c_refuse_grads", None)
    names = list(eq.models)
    if not callable(hook):
        return names
    keep = []
    for i, n in enumerate(names):
        mask = [j == i for j in range(len(names))]
        if not _raises(hook, False, mask, boundary_saving=(mode == "bs"),
                       boundary_dtype="fp32", checkpoint=(mode == "ckpt")):
            keep.append(n)
    return keep


def _at_rest(eq):
    """Whether ``sweep.initial_state.at_rest`` builds a state for the class: a
    (now, previous) pair of a second-order equation, or fields next to
    velocities that it can zero."""
    from sweep.equations.base import SecondOrderEquation
    from sweep.initial_state import _RATE_ALIASES

    fields = [f for f in eq.field_specs if not f.boundary_related]
    if isinstance(eq, SecondOrderEquation):
        return len(fields) == 2
    return any(a.startswith(_RATE_ALIASES) for f in fields for a in f.aliases)


def fd_rows():
    """One dict per FD equation class (aliases merged), in registry order."""
    import torch

    import sweep.equations as E
    from sweep.equations import _registry as R

    by_cls = {}
    for name, cls in E.equation_classes(method="fd").items():
        by_cls.setdefault(cls, []).append(name)
    canon = {cls: R._CANONICAL[cls] for cls in by_cls}
    names = set(canon.values())
    rows = []
    for cls in sorted(by_cls, key=lambda c: canon[c]):
        name = canon[cls]
        eq = cls(device=torch.device("cpu"))
        has_c = bool(E.supports_torch_binding(cls))
        layout = eq.cuda_layout if has_c else None
        r = {
            "name": name,
            "aliases": sorted(a for a in by_cls[cls] if a != name),
            "ndim": int(eq.ndim),
            "models": list(eq.models),
            "c": has_c,
            "fs": bool(getattr(eq, "supports_free_surface", True)),
            "curvilinear": bool(getattr(eq, "is_curvilinear", False)),
            "topo_eager": bool(getattr(eq, "supports_image_topography", False)),
            "topo_c": has_c and bool(getattr(eq, "supports_image_topography_c", False)),
            "edge_fs_c": has_c and bool(getattr(eq, "supports_per_edge_free_surface_c", False)),
            "shot_models": eq.ndim == 2 and bool(getattr(eq, "supports_batched_models", False)),
            "bs_eager": bool(getattr(eq, "supports_boundary_saving_eager", True)),
            "at_rest": not getattr(eq, "is_curvilinear", False) and _at_rest(eq),
            "s_exact": getattr(eq, "s_gradient", None) not in (None, "exact"),
            "born": next((b for b in (name + "Born", name.replace("3D", "") + "Born3D")
                          if b in names and b != name), None),
        }
        if has_c:
            hook = getattr(eq, "c_refuse_grads", None)
            bs = bool(getattr(eq, "supports_boundary_saving_c", True))
            ckpt = name not in HAND_C_NO_CKPT
            r.update(
                bs=bs,
                bs_no_int8=bs and callable(hook) and _raises(
                    hook, False, [False] * len(eq.models), boundary_saving=True,
                    boundary_dtype="int8", checkpoint=False),
                ckpt=ckpt,
                recursive=ckpt and bool(eq.C_HAS_RECURSIVE_CKPT),
                compress=bs and bool(layout.supports_boundary_compress),
                tail=bs and bool(layout.supports_boundary_tail_steps),
                wavelet=bool(layout.grads_out_has_wavelet and layout.grads_out_wavelet_written)
                and not (callable(hook) and _raises(hook, True, [False] * len(eq.models))),
                grads={m: _model_grads(eq, m) for m in ("full", "bs", "ckpt")},
                dd=_compiled_dd(eq, layout),
            )
        rows.append(r)
    return rows


def _family_split(rows):
    left = list(rows)
    for title, pred in FAMILIES:
        take = [r for r in left if pred(r["name"])]
        left = [r for r in left if not pred(r["name"])]
        if take:
            yield title, take
    if left:
        yield "Other", left


def _name_cell(r):
    return _name(r["name"])


def _topo_cell(r):
    if r["curvilinear"]:
        return YES + " curved grid"
    if not r["topo_eager"]:
        return NO
    return YES if (r["topo_c"] or not r["c"]) else WARN + " eager only"


def _grads_cell(r):
    full, bs, ck = (r["grads"][m] for m in ("full", "bs", "ckpt"))
    allm = r["models"]

    def say(g):
        return "all" if g == allm else (_code_list(g) + " only" if g else "none")
    cell = say(full)
    if r["bs"] and bs != full:
        cell += f"; with `BoundarySaving()`: {say(bs)}"
    if r["ckpt"] and ck != full:
        cell += f"; with `Ckpt`: {say(ck)}"
    return cell


def _only_or_except(rows, flag):
    """'every class' / 'every class except ...' / '... only', whichever is shorter."""
    yes = [r["name"] for r in rows if flag(r)]
    no = [r["name"] for r in rows if not flag(r)]
    if not no:
        return "all classes"
    if not yes:
        return "none"
    if len(no) <= len(yes):
        return "all except " + _code_list(no)
    return _code_list(yes) + " only"


def fd_overview(rows):
    head = ["Equation", "Models", "Compiled", "Free surface", "Topography"]
    for r in rows:
        if (r["ndim"] == 3) != r["name"].endswith("3D"):
            raise AssertionError(
                f"{r['name']}: the name no longer tells 2-D from 3-D; give the FD "
                "tables a Dim column back")
    born = "; ".join(f"`{r['name']}` → `{r['born']}`" for r in rows if r["born"])
    out = ["Not in the tables:\n\n"
           "- Names ending in `3D` are 3-D; the rest are 2-D.\n"
           "- Born / LSRTM: " + born + ".\n"
           "- `BoundarySaving()` on `impl='eager'`: "
           + _only_or_except(rows, lambda r: r["bs_eager"]) + ".\n"
           "- Per-shot models: " + _only_or_except(rows, lambda r: r["shot_models"]) + ".\n"
           "- `initial_state=` / `return_final_state=` ([details](propagators.md#initial-state)), "
           "on `impl='eager'`: " + _only_or_except(rows, lambda r: not r["curvilinear"])
           + "; the state's gradient needs `s_gradient='exact'` on "
           + _code_list([r["name"] for r in rows if r["s_exact"]])
           + ". `at_rest`: " + _only_or_except(rows, lambda r: r["at_rest"]) + "."]
    for title, fam in _family_split(rows):
        body = [[_name_cell(r), _code_list(r["models"]), _mark(r["c"]), _mark(r["fs"]),
                 _topo_cell(r)] for r in fam]
        out.append(f"### {title}\n\n" + _table(head, body))
    return "\n\n".join(out)


def fd_memory(rows):
    head = ["Equation", "Boundary saving", "Compress", "Tail steps", "Ckpt", "Wavelet gradient"]
    crows = [r for r in rows if r["c"]]
    body = []
    for r in crows:
        bs = (WARN + " no int8") if r.get("bs_no_int8") else _mark(r["bs"])
        ck = YES if r["recursive"] else (WARN + " chunk only") if r["ckpt"] else NO
        body.append([_name_cell(r), bs, _mark(r["compress"]), _mark(r["tail"]), ck,
                     _mark(r["wavelet"])])
    partial = [f"- `{r['name']}`: {_grads_cell(r)}" for r in crows if _grads_cell(r) != "all"]
    notes = ["**Model gradients:** all parameters, except:\n\n" + "\n".join(partial),
             "**Free surface on side or bottom faces:** "
             + _only_or_except(crows, lambda r: r["edge_fs_c"]) + "."]
    return _table(head, body) + "\n\n" + "\n\n".join(notes)


def fd_dd(rows):
    head = ["Equation", "Compiled", "Eager"]
    why = {}
    for mark, text in HAND_EAGER_DD.values():
        if why.setdefault(mark, text) != text:
            raise AssertionError(f"two different notes for {mark} in HAND_EAGER_DD")
    body = [[_name_cell(r), r["dd"][0] if r["c"] else NA,
             HAND_EAGER_DD.get(r["name"], (YES, ""))[0]] for r in rows]
    notes = " ".join(f"Eager {mark}: {text}." for mark, text in sorted(why.items()))
    return _table(head, body) + "\n\n" + notes


def fd_aliases(rows):
    body = [[_name_cell(r), _code_list(r["aliases"])] for r in rows if r["aliases"]]
    return _table(["Class", "Also available as"], body)


# --------------------------------------------------------------------------
# SEM
# --------------------------------------------------------------------------
def sem_rows():
    import sweep.sem.equations as S
    from sweep.sem import prop_c
    from sweep.sem.dd import _FAMILIES as DD

    rows = []
    for name, cls in sorted(S.equation_classes().items()):
        s = S.summary(cls)
        in_c = cls in prop_c.C_SUPPORTED
        bs_any = in_c and prop_c.c_boundary_saving_supported(cls, False)
        bs_cpml = in_c and prop_c.c_boundary_saving_supported(cls, True)
        rows.append({
            "name": name, "ndim": s["ndim"], "mesh": s["mesh"], "topo": s["topography"],
            "cpml": s["cpml"], "c": in_c,
            "c_cpml": in_c and prop_c.c_route(cls, True) is not None,
            "bs": YES if bs_any else (WARN + " with C-PML") if bs_cpml else NO,
            "ckpt": in_c and prop_c.c_checkpoint_supported(cls),
            "dd": cls in DD,
        })
    return rows


# Element of each class, read off the Topography column instead of taking a
# column of its own; sem_tables() checks that the two still agree.
SEM_ELEMENT = {(2, True): "quad9", (2, False): "quad4", (3, True): "hex27", (3, False): "hex8"}


def _sem_memory_cell(r):
    """What keeps the gradient memory down on impl='c' (Full() always works)."""
    ways = []
    if r["bs"] != NO:
        ways.append(_name("BoundarySaving()") + (" " + WARN if r["bs"] != YES else ""))
    if r["ckpt"]:
        ways.append("`Ckpt`")
    return ", ".join(ways) if ways else NO


def sem_tables(rows):
    head = ["Equation", "Topography", "C-PML", "Low-memory gradient", "Multi-GPU"]
    eager_only = [r["name"] for r in rows if not r["c"]]
    no_cpml_c = [r["name"] for r in rows
                 if r["c"] and not (r["c_cpml"] or r["cpml"] == "NO")]
    out = ["No compiled version (–): "
           + _code_list(eager_only) + "."
           + (" Compiled only without C-PML: " + _code_list(no_cpml_c) + "." if no_cpml_c else "")]
    for ndim in (2, 3):
        body = []
        for r in rows:
            if r["ndim"] != ndim:
                continue
            if r["mesh"] != SEM_ELEMENT[ndim, bool(r["topo"])]:
                raise AssertionError(
                    f"{r['name']}: element {r['mesh']} no longer follows from the "
                    "Topography column; give the SEM tables an Element column back")
            cpml = {"yes": YES, "split": YES, "NO": NO}[r["cpml"]]
            dash = (lambda v: v) if r["c"] else (lambda v: NA)
            body.append([_name(r["name"]), _mark(r["topo"]), cpml,
                         dash(_sem_memory_cell(r)), dash(_mark(r["dd"]))])
        out.append(f"### {ndim}-D\n\n" + _table(head, body))
    return "\n\n".join(out)


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------
INTRO = """\
# Capability matrix

<!-- GENERATED by utils/gen_capabilities.py from the equations' declarations.
     Do not edit by hand: change the script (or the declaration) and re-run
     `python utils/gen_capabilities.py`. -->

What works with what, generated from the code.

| Symbol | Meaning |
| --- | --- |
| ✅ | works |
| ❌ | not available (raises an error) |
| ⚠️ | works with a restriction |
| – | no compiled version |

`impl='c'` is the compiled backend (CUDA or CPU); `impl='eager'` is the
PyTorch backend and runs every class.

## Pick by task

| Task | Class | Backend | Gradient memory |
| --- | --- | --- | --- |
| Acoustic FWI | `Acoustic`, `Acoustic3D` | `'c'` | <code style="white-space: nowrap">BoundarySaving()</code> |
| Acoustic + density | `AcousticVRZ`, `AcousticVRZ3D` | `'c'` | <code style="white-space: nowrap">BoundarySaving()</code> |
| Elastic FWI | `Elastic`, `Elastic3D` | `'c'` | <code style="white-space: nowrap">BoundarySaving()</code> |
| VTI / TTI acoustic | `AcousticVTI`, `AcousticTTI` | `'c'` | <code style="white-space: nowrap">BoundarySaving()</code> |
| TTI elastic | `ElasticTTISG`, `ElasticTTISG3D` | `'c'` | <code style="white-space: nowrap">BoundarySaving()</code> |
| Attenuation (Q) | `ViscoAcoustic`, `ViscoElastic` | `'c'` | `Ckpt` |
| LSRTM / Born | `AcousticBorn`, `AcousticBorn3D`, `ElasticBorn` | `'c'` | <code style="white-space: nowrap">BoundarySaving()</code> |
| Acoustic + topography | `Acoustic`, `Acoustic3D` | `'c'` | `Ckpt` |
| Elastic + topography | `ElasticCurvilinear` or [SEM](#spectral-elements) | `'eager'` | – |
| Anisotropic + free surface | [SEM](#spectral-elements) | `PropSEM` | – |
| Several GPUs | see [Multi-GPU](#multi-gpu) | `'c'` or `'eager'` | – |
| Source wavelet inversion | any | `'eager'` | – |

## Finite differences

Classes of `sweep.equations`, used with `PropTorch`.

| Column | Meaning |
| --- | --- |
| Models | model parameters |
| Compiled | runs with `impl='c'` |
| Free surface | `free_surface=True` (flat top) |
| Topography | `topography=`; "eager only" needs `impl='eager'` |
"""

MEMORY = """\
## Gradient memory on `impl='c'`

How the forward wavefield is kept for the gradient.

| Column | Meaning |
| --- | --- |
| Boundary saving | `BoundarySaving()`, the default: least memory; "no int8" excludes int8 storage |
| Compress | `compress=`: compressed boundaries (CUDA only) |
| Tail steps | `tail_steps=`: gradient from the last N steps only |
| Ckpt | `Ckpt`: snapshots plus recomputation; "chunk only" excludes `mode='recursive'` |
| Wavelet gradient | gradient of the source wavelet |

`Full()` stores every step and works for every class. With `topography=`, use
`Full()` or `Ckpt`.
"""

DD = """\
## Multi-GPU

One model split over several GPUs with `ModelParallel(prop, topo)`
([Domain decomposition](parallel.md)).

| | Compiled | Eager |
| --- | --- | --- |
| Gradient memory | `BoundarySaving()` | `Full()`, `Ckpt` |
| Wavelet gradient | ❌ | ✅ |
| Free surface | top only | top only |
| `topography=` | ❌ | ✅ |
| 3-D | ✅ | ⚠️ `cpml_strips=False` |
"""

HAND = """\
## Entries kept by hand

Not readable from the code; listed in `utils/gen_capabilities.py`.

| Entry | Classes | Why |
| --- | --- | --- |
| `Ckpt` ❌ on `impl='c'` | {no_ckpt} | refused when the run starts |
| Multi-GPU, eager | {eager_dd} | checked at the first call ([details](parallel.md#the-eager-propagator)) |
| Born / LSRTM | all | matched by name (`X` → `XBorn`) |
"""

SEM = """\
## Spectral elements

Classes of `sweep.sem.equations`, used with [`PropSEM`](sem.md). Model
parameters: see [Equations](equations.md#sem-family-spectral-elements).

| Column | Meaning |
| --- | --- |
| Topography | uneven surface (curved elements quad9 / hex27; otherwise quad4 / hex8) |
| C-PML | absorbing boundary |
| Low-memory gradient | on `impl='c'`, besides `Full()`; ⚠️ needs C-PML; ❌ is `Full()` only |
| Multi-GPU | on `impl='c'` |
"""

ALIASES = """\
## Other names for the same class

`AcousticAniso(method=...)` and `DAS(method=...)` pick one of the classes above
for you.
"""


def render() -> str:
    fd = fd_rows()
    eager_dd = _code_list(HAND_EAGER_DD)
    parts = [
        INTRO, fd_overview(fd),
        MEMORY, fd_memory(fd),
        DD, fd_dd(fd),
        SEM, sem_tables(sem_rows()),
        ALIASES, fd_aliases(fd),
        HAND.format(no_ckpt=_code_list(HAND_C_NO_CKPT), eager_dd=eager_dd),
    ]
    return "\n\n".join(p.strip("\n") for p in parts) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="exit 1 if the page is stale")
    args = ap.parse_args(argv)
    text = render()
    if args.check:
        if not PAGE.exists() or PAGE.read_text(encoding="utf-8") != text:
            print(f"{PAGE.relative_to(REPO)} is stale: run python utils/gen_capabilities.py",
                  file=sys.stderr)
            return 1
        return 0
    PAGE.write_text(text, encoding="utf-8")
    print(f"wrote {PAGE.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
