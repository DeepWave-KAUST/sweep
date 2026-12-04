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

YES, NO, NA = "✅", "❌", "–"

# --------------------------------------------------------------------------
# Hand-written facts (no declaration to read them from).
# --------------------------------------------------------------------------
# impl='c' checkpointing refused by the compiled core at forward time: the qP
# adjoint needs the forward state of step it+1, which the chunk replay does
# not keep (comment on C_HAS_RECURSIVE_CKPT in equations/qP_vti.py, qP_tti.py).
HAND_C_NO_CKPT = ("AcousticVTI", "AcousticTTI", "AcousticVTIBorn", "AcousticTTIBorn")

# impl='c' Ckpt(mode='recursive') bound but a stub in the core ("not yet
# implemented", csrc/cuda/equations/acoustic_vti_1st_{2d,3d}/backward.cu); the
# classes still declare C_HAS_RECURSIVE_CKPT = True, so the first backward
# raises a RuntimeError instead of the construction refusing.
HAND_C_NO_RECURSIVE = ("AcousticVTI1st", "AcousticVTI1st3D")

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
        # backend="torch": Acoustic1st defaults to backend='jax'.
        eq = cls(device=torch.device("cpu"), backend="torch")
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
                recursive=ckpt and bool(eq.C_HAS_RECURSIVE_CKPT) and name not in HAND_C_NO_RECURSIVE,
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
    return f"`{r['name']}`"


def _topo_cell(r, impl):
    if r["curvilinear"]:
        return YES + " (curved grid)" if impl == "eager" else NO
    return _mark(r["topo_eager"] if impl == "eager" else r["topo_c"])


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


def fd_overview(rows):
    head = ["Equation", "Dim", "Model parameters", "Compiled version (`impl='c'`)", "Free surface",
            "Topography with `impl='eager'`", "Topography with `impl='c'`",
            "`BoundarySaving()` with `impl='eager'`", "Different model per shot",
            "Born / LSRTM version"]
    out = []
    for title, fam in _family_split(rows):
        body = [[_name_cell(r), f"{r['ndim']}D", _code_list(r["models"]), _mark(r["c"]),
                 _mark(r["fs"]), _topo_cell(r, "eager"), _topo_cell(r, "c") if r["c"] else NA,
                 _mark(r["bs_eager"]), _mark(r["shot_models"]),
                 f"`{r['born']}`" if r["born"] else NA]
                for r in fam]
        out.append(f"### {title}\n\n" + _table(head, body))
    return "\n\n".join(out)


def fd_memory(rows):
    head = ["Equation", "`Full()`", "`BoundarySaving()`", "`compress=`", "`tail_steps=`",
            "`Ckpt(mode='chunk')`", "`Ckpt(mode='recursive')`", "Source wavelet gradient",
            "Model gradients", "Free surface on side / bottom faces"]
    body = []
    for r in rows:
        if not r["c"]:
            continue
        bs = (YES + " (not with int8 storage)") if r.get("bs_no_int8") else _mark(r["bs"])
        body.append([_name_cell(r), YES, bs, _mark(r["compress"]), _mark(r["tail"]),
                     _mark(r["ckpt"]), _mark(r["recursive"]), _mark(r["wavelet"]),
                     _grads_cell(r), _mark(r["edge_fs_c"])])
    return _table(head, body)


def fd_dd(rows):
    head = ["Equation", "Dim", "Multi-GPU with `impl='c'`", "Multi-GPU with `impl='eager'`"]
    body = []
    for r in rows:
        if r["c"]:
            mark, why = r["dd"]
            c = mark + (f" {why}" if why else "")
        else:
            c = NA
        emark, ewhy = HAND_EAGER_DD.get(r["name"], (YES, ""))
        body.append([_name_cell(r), f"{r['ndim']}D", c, emark + (f" {ewhy}" if ewhy else "")])
    return _table(head, body)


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
            "bs": YES if bs_any else (YES + " (needs the absorbing boundary)") if bs_cpml else NO,
            "ckpt": in_c and prop_c.c_checkpoint_supported(cls),
            "dd": cls in DD,
        })
    return rows


def sem_table(rows):
    head = ["Equation", "Dim", "Element", "Topography", "Absorbing boundary (C-PML)",
            "Compiled version (`impl='c'`)", "`BoundarySaving()` with `impl='c'`",
            "`Ckpt` with `impl='c'`", "Multi-GPU"]
    body = []
    for r in rows:
        cpml = {"yes": YES, "split": YES, "NO": NO}[r["cpml"]]
        c = NO if not r["c"] else YES if (r["c_cpml"] or r["cpml"] == "NO") else YES + " (without absorbing boundary)"
        dash = (lambda v: v) if r["c"] else (lambda v: NA)
        body.append([f"`{r['name']}`", f"{r['ndim']}D", r["mesh"], _mark(r["topo"]), cpml, c,
                     dash(r["bs"]), dash(_mark(r["ckpt"])), dash(_mark(r["dd"]))])
    return _table(head, body)


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------
INTRO = """\
# Capability matrix

<!-- GENERATED by utils/gen_capabilities.py from the equations' declarations.
     Do not edit by hand: change the script (or the declaration) and re-run
     `python utils/gen_capabilities.py`. -->

What works with what. This page is generated from the code, so it matches what
the library accepts.

| Symbol | Meaning |
| --- | --- |
| ✅ | works |
| ❌ | not available: you get an error message |
| ⚠️ | works with the setting shown |
| – | does not apply (the class has no compiled version) |

`impl='c'` is the compiled backend (fastest, CUDA or CPU); `impl='eager'` is
the pure-PyTorch backend, which runs every class.

## Pick by task

| I want to do | Equation class | Backend | Gradient memory |
| --- | --- | --- | --- |
| 2-D / 3-D acoustic FWI | `Acoustic` / `Acoustic3D` | `'c'` | `BoundarySaving()` |
| Acoustic FWI with density | `AcousticVRZ` / `AcousticVRZ3D` | `'c'` | `BoundarySaving()` |
| Elastic FWI | `Elastic` / `Elastic3D` | `'c'` | `BoundarySaving()` |
| A 3-D model too large for one GPU | `Acoustic3D`, `AcousticVRZ3D`, `Elastic3D`, `AcousticBorn3D` | `'c'` + `ModelParallel` | `BoundarySaving()` |
| Any other class on several GPUs | see [Multi-GPU](#multi-gpu) | `'eager'` + `ModelParallel` | `Full()` or `Ckpt` |
| Attenuation (Q) | `ViscoAcoustic`, `ViscoElastic` | `'c'` | `Ckpt` or `Full()` |
| Anisotropic acoustic (VTI / TTI) | `AcousticVTI`, `AcousticTTI` | `'c'` | `BoundarySaving()` or `Full()` |
| Anisotropic elastic | `ElasticTTISG` / `ElasticTTISG3D` | `'c'` | `BoundarySaving()` |
| LSRTM / Born modelling | `AcousticBorn` / `AcousticBorn3D`, `ElasticBorn`, `AcousticVTIBorn`, `AcousticTTIBorn` | `'c'` | `BoundarySaving()` |
| Acoustic with surface topography | `Acoustic` / `Acoustic3D` with `topography=` | `'c'` | `Ckpt` or `Full()` |
| Elastic with surface topography | `ElasticCurvilinear` (2-D) or [spectral elements](#spectral-elements) | `'eager'` / `PropSEM` | – |
| Free surface in an anisotropic model | [spectral-element](#spectral-elements) VTI / TTI classes | `PropSEM` | – |
| Invert for the source wavelet | `Acoustic`, `Acoustic3D`, `AcousticVTI`, `AcousticTTI`, `ViscoAcoustic` on `'c'`; any class on `'eager'` | – | – |

## Finite differences

Classes of `sweep.equations`, used with `PropTorch`.

| Column | Meaning |
| --- | --- |
| Free surface | flat surface at the top, `free_surface=True` |
| Topography | an uneven surface, `topography=` |
| `BoundarySaving()` with `impl='eager'` | the least-memory gradient strategy on the PyTorch backend (for `impl='c'` see the next section) |
| Different model per shot | each shot in a batch has its own model (2-D only) |
| Born / LSRTM version | the class to use for Born modelling or LSRTM with this equation |
"""

MEMORY = """\
## Gradient memory on `impl='c'`

How the forward wavefield is kept for the gradient. Each strategy trades
memory against time.

| Option | What it does |
| --- | --- |
| `Full()` | stores every time step: most memory, no recomputation |
| `BoundarySaving()` | stores only the boundaries and rebuilds the wavefield backwards: least memory (the default) |
| `compress=` | also compresses the stored boundaries (CUDA only) |
| `tail_steps=` | back-propagates through the last N steps only |
| `Ckpt(mode='chunk')` | stores a snapshot every few steps and recomputes in between |
| `Ckpt(mode='recursive')` | fewer snapshots, more recomputation |
| Source wavelet gradient | the gradient with respect to the source wavelet is returned |
| Model gradients | which model parameters get a gradient |

With `topography=` on `impl='c'`, use `Full()` or `Ckpt`. On `impl='eager'`
every class returns every gradient with `Full()` and `Ckpt(mode='chunk')`.
"""

DD = """\
## Multi-GPU

One model split over several GPUs with `ModelParallel(prop, topo)`
([Domain decomposition](parallel.md)). `impl='c'` is faster; `impl='eager'`
covers more classes.

| | with `impl='c'` | with `impl='eager'` |
| --- | --- | --- |
| Gradient memory | `BoundarySaving()` | `Full()`, `Ckpt` |
| Source wavelet gradient | ❌ | ✅ |
| Free surface | top only | top only |
| `topography=` | ❌ | ✅ |
| 3-D | ✅ | ✅ with `cpml_strips=False` |
"""

HAND = """\
## Entries kept by hand

The script cannot read these from the code; they are listed in
`utils/gen_capabilities.py`.

| Entry | Classes | Why |
| --- | --- | --- |
| `Ckpt` ❌ on `impl='c'` | {no_ckpt} | the compiled code refuses it when the run starts |
| `Ckpt(mode='recursive')` ❌ on `impl='c'` | {no_rec} | not implemented in the compiled code |
| Multi-GPU with `impl='eager'` | {eager_dd} | decided by a check at the first call, see [Domain decomposition](parallel.md#the-eager-propagator) |
| Born / LSRTM version | all | matched by class name (`X` and `XBorn`) |
"""

SEM = """\
## Spectral elements

Classes of `sweep.sem.equations`, used with [`PropSEM`](sem.md). For the model
parameters of each class see [Equations](equations.md#sem-family-spectral-elements).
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
        SEM, sem_table(sem_rows()),
        ALIASES, fd_aliases(fd),
        HAND.format(no_ckpt=_code_list(HAND_C_NO_CKPT), no_rec=_code_list(HAND_C_NO_RECURSIVE),
                    eager_dd=eager_dd),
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
