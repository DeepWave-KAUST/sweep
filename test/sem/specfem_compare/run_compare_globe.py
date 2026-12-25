"""sweep's whole-Earth solver on a SPECFEM3D_GLOBE run: its mesh, its model, its source and
its stations, and the seismograms of the two compared.

    PYTHONPATH=src python test/sem/specfem_compare/run_compare_globe.py RUN_DIR OUT.npz \\
        [--mode compat|native] [--impl eager|c] [--device cuda] [--nt N]
        [--devices cuda:0 cuda:1 ...]      # the Earth cut into one part per device
    torchrun --standalone --nproc-per-node=P test/sem/specfem_compare/run_compare_globe.py \\
        RUN_DIR OUT.npz --dist ...         # one part per rank; rank 0 writes OUT.npz

``RUN_DIR`` is the directory SPECFEM3D_GLOBE ran in, with its databases
(``sweep.sem.globe.read_specfem_globe`` reads it):
``DATA/{Par_file, CMTSOLUTION or FORCESOLUTION, STATIONS}`` (and ``DATA/topo_bathy/`` with
topography or oceans), ``DATABASES_MPI/proc*_reg{1,2,3}_solver_data.bin`` (with attenuation
the ``*_attenuation.bin`` files too, with oceans ``*_reg1_boundary.bin``),
``OUTPUT_FILES/{output_solver.txt, *.sem.ascii}``. The mesh is read as it is, all slices merged (``read_specfem_mesh``); what
the Par_file switches on is switched on here: attenuation, transverse isotropy or full
anisotropy (whichever arrays the databases hold), gravity, rotation, the ocean load,
ellipticity and topography.

``--mode compat`` takes SPECFEM's side wherever the two codes choose differently, so that the
records can be compared sample by sample:

* the model stored in the databases (``rho``, ``kappav``, ``muv``, the TI arrays or ``c_ij``,
  the relaxation times and ``Q`` of its attenuation);
* the source's inverse Jacobian interpolated from the GLL nodes;
* the constant CMB / ICB densities of the reference model in the fluid-solid coupling;
* the outer core's ``d ln(rho)/dr`` from its radial table;
* the stations in the elements SPECFEM picks, extrapolated where it extrapolates.

``--mode native`` runs the same mesh the way sweep runs its own: PREM evaluated at the nodes,
``Q`` fitted over SPECFEM's band for the mesh, the exact Jacobian, the fluid's own density on
the interfaces, ``ln(rho)`` differentiated on the mesh, each station in the element that holds
it. ``--swap`` makes single choices of a compat run native (``prem``, ``att``, ``src``,
``gl``, ``ifc``, ``rec``), to see what each one is worth.

Conventions. sweep's record ``k`` is SPECFEM's sample ``k + 1`` (``simulate`` records after
the step; SPECFEM writes the state before it), on the same time axis ``(k + 1) dt - t0``; the
components are North, East, up, in metres, as the ``.sem.ascii`` files. The time step is the
seismograms' (``output_solver.txt`` prints it in single precision).

``OUT.npz``: ``sweep``, ``specfem`` ``(nrec, nt, 3)``, ``time``, ``rel`` ``(nrec, 3)`` the
relative L2 difference per trace, ``stations``, and ``summary`` (JSON: the median and the
largest ``rel`` over the traces with a peak above 1e-3 of the largest, the worst trace, the
timings). ``--stability`` also compares the ``check_stability`` lines of
``output_solver.txt`` (the largest displacement in the solid, the largest deviatoric strain
in the crust and mantle).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time

import numpy as np
import torch

from sweep.propagator.options import EagerOptions
from sweep.sem.globe import read_solver_output, read_specfem_globe
from sweep.sem.globe.specfem_run import SPECFEM_CONVENTIONS

SWAPS = ("prem", "att", "src", "gl", "ifc", "rec")


#: --swap's names and the conventions of to_sweep they make native
SWAPPED = {"src": "source_jacobian", "gl": "grad_ln_rho", "ifc": "interface_rho", "rec": "receivers"}


def load_run(run, mode="compat", device="cuda", swap=(), attenuation=True, log=print):
    """``read_specfem_globe(run).to_sweep(...)`` for a mode of this script (the module docstring): compat is
    SPECFEM's conventions and the stored model, less what ``swap`` names; native sweep's
    conventions and PREM evaluated by sweep."""
    swap = set(swap)
    if mode == "compat":
        conventions = [c for c in SPECFEM_CONVENTIONS if c not in {SWAPPED.get(x) for x in swap}]
        model = "prem" if "prem" in swap else "stored"
        att = "prem" if "att" in swap else "stored"
    else:
        conventions, model, att = "sweep", "prem", "prem"
    case = read_specfem_globe(run)
    log(repr(case))
    run = case.to_sweep(conventions=conventions, model=model,
                        attenuation=att if attenuation else False, device=device)
    for key in ("ellipticity", "topography", "gravity", "rotation", "ocean", "attenuation",
                "transverse", "anisotropy", "receivers_extrapolated"):
        if run.info.get(key):
            log(f"{key}: {run.info[key]}")
    return run


def to_single(eq):
    """``eq`` with every floating-point tensor in fp32 (built in fp64, then cast)."""
    def cast(x):
        if torch.is_tensor(x) and x.is_floating_point():
            return x.float()
        if dataclasses.is_dataclass(x) and not isinstance(x, type):
            return type(x)(**{f.name: cast(getattr(x, f.name)) for f in dataclasses.fields(x)})
        return x
    return cast(eq)


def stability_rows(eq, sm, snaps, lines, device):
    """sweep's largest displacement and deviatoric strain next to SPECFEM's
    ``check_stability`` lines; ``snaps[k]`` is the state the line ``lines[k]`` reports."""
    crust_mantle = torch.as_tensor(sm.region[sm.solid] == 1, device=device)
    rows = []
    for u, line in zip(snaps, lines):
        umax = float(torch.sqrt((u * u).sum(0)).max())
        row = {"it": line["it"], "max_u": umax, "max_u_specfem": line["max_u"],
               "rel_u": abs(umax / line["max_u"] - 1) if line["max_u"] else None}
        if line["max_strain"] is not None:
            strain = eq.solid_force(u[0], u[1], u[2], want_strain=True)[3]
            emax = float(strain[:, crust_mantle].abs().max())
            row.update(max_strain=emax, max_strain_specfem=line["max_strain"],
                       rel_strain=abs(emax / line["max_strain"] - 1))
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run", help="the SPECFEM3D_GLOBE run directory")
    ap.add_argument("out", help="the .npz to write")
    ap.add_argument("--mode", default="compat", choices=["compat", "native"])
    ap.add_argument("--impl", default="eager", choices=["eager", "c"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--nt", type=int, default=None, help="steps to run (default: the run's)")
    ap.add_argument("--swap", default="", help="compat with these choices native, comma separated: "
                    + ",".join(SWAPS))
    ap.add_argument("--no-attenuation", action="store_true", help="elastic, whatever the run had")
    ap.add_argument("--eager-fp32", action="store_true", help="eager in fp32 (built in fp64, then cast)")
    ap.add_argument("--compiled", action="store_true", help="eager with the step compiled (torch.compile)")
    ap.add_argument("--stability", action="store_true", help="also compare the check_stability lines (eager)")
    ap.add_argument("--devices", nargs="+", default=None, help="one part of the Earth per device")
    ap.add_argument("--dist", action="store_true", help="under torchrun: one part per rank")
    a = ap.parse_args()
    swap = [x for x in a.swap.split(",") if x]
    if set(swap) - set(SWAPS):
        ap.error(f"--swap takes {', '.join(SWAPS)}")

    rank, dist = 0, None
    if a.dist:
        import torch.distributed as dist
        dist.init_process_group("nccl")
        local = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local)
        a.device, rank = f"cuda:{local}", dist.get_rank()
    log = (lambda *x: print(*x, flush=True)) if rank == 0 else (lambda *x: None)

    t = time.time()
    run = load_run(a.run, a.mode, a.device, swap, not a.no_attenuation, log)
    if a.eager_fp32:
        run.eq = to_single(run.eq)
    t_build = time.time() - t
    eq, sm, stations, dt = run.eq, run.specfem_mesh, run.stations, run.dt
    nt = a.nt or run.nt
    info = dict(run.info, mode=a.mode, swap=sorted(swap))
    solver = read_solver_output(os.path.join(a.run, "OUTPUT_FILES", "output_solver.txt"))
    # check_stability at step `it` prints u^{it-2}: the state after sweep's step it - 3
    lines = (sorted((x for x in solver["stability"] if 0 <= x["it"] - 3 < nt), key=lambda x: x["it"])
             if a.stability else [])
    kw = {"devices": "dist"} if a.dist else ({"devices": a.devices} if a.devices else {})
    if a.impl == "eager":
        kw["eager_options"] = EagerOptions() if a.compiled else EagerOptions(use_compile=False)
    if lines:
        kw["snapshot_times"] = [x["it"] - 3 for x in lines]
    t = time.time()
    with torch.no_grad():
        out = run.simulate(nt=nt, impl=a.impl, **kw)
        rec, snaps = out if lines else (out, None)
        rows = stability_rows(eq, sm, snaps, lines, a.device) if lines else []
        del snaps
    if a.device.startswith("cuda"):
        torch.cuda.synchronize()
    t_run = time.time() - t
    if rank != 0:
        dist.destroy_process_group()
        return

    # sweep's record k is SPECFEM's sample k + 1
    specfem = run.specfem_seismograms(nt)                                               # (nrec, nt, 3)
    sweep = rec.data
    t_ref = run.case.time
    assert np.allclose(rec.time, t_ref[1:nt + 1], atol=1e-9 * abs(t_ref).max()), "time axes differ"
    norm = np.sqrt((specfem ** 2).sum(1))
    rel = np.sqrt(((sweep - specfem) ** 2).sum(1)) / np.where(norm > 0, norm, 1.0)   # (nrec, 3)
    peak = np.abs(specfem).max(1)
    signal = peak > 1e-3 * peak.max()
    worst = np.unravel_index(np.argmax(np.where(signal, rel, 0)), rel.shape)
    summary = dict(
        info, dt=dt, nt=nt, n_stations=len(stations), n_traces_with_signal=int(signal.sum()),
        rel_l2_median=float(np.median(rel[signal])), rel_l2_max=float(rel[signal].max()),
        max_abs_diff_over_peak=float((np.abs(sweep - specfem).max(1)[signal] / peak[signal]).max()),
        worst=f"{stations[worst[0]].key} {'NEZ'[worst[1]]}",
        source_loc_sweep=[float(v) for v in rec.info["sources"][0]["loc"]],
        source_loc_specfem=list(solver["sources"][0]["loc"]) if solver.get("sources") else None,
        t0_sweep=rec.t0, t0_specfem=solver.get("t0"),
        build_s=t_build, run_s=t_run, s_per_step=t_run / nt, impl=a.impl, device=a.device,
        devices="dist" if a.dist else a.devices, torch=torch.__version__)
    if rows:
        summary["stability_rel_u_max"] = max(r["rel_u"] for r in rows if r["rel_u"] is not None)
        if any("rel_strain" in r for r in rows):
            summary["stability_rel_strain_max"] = max(r["rel_strain"] for r in rows if "rel_strain" in r)
        summary["stability"] = rows
    np.savez_compressed(a.out, sweep=sweep, specfem=specfem, time=rec.time, rel=rel,
                        stations=np.array([s.key for s in stations]), summary=json.dumps(summary))
    print(json.dumps(summary, indent=1))
    if a.dist:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
