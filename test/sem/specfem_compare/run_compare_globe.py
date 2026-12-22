"""sweep's whole-Earth solver on a SPECFEM3D_GLOBE run: its mesh, its model, its source and
its stations, and the seismograms of the two compared.

    PYTHONPATH=src python test/sem/specfem_compare/run_compare_globe.py RUN_DIR OUT.npz \\
        [--mode compat|native] [--impl eager|c] [--device cuda] [--nt N]
        [--devices cuda:0 cuda:1 ...]      # the Earth cut into one part per device
    torchrun --standalone --nproc-per-node=P test/sem/specfem_compare/run_compare_globe.py \\
        RUN_DIR OUT.npz --dist ...         # one part per rank; rank 0 writes OUT.npz

``RUN_DIR`` is the directory SPECFEM3D_GLOBE ran in, with its databases:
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
from sweep.sem.globe import (GlobeSEM3D, latlon_to_xyz, ocean_load, prem_on_mesh,
                             prem_ti_on_mesh, q_attenuation, read_cmtsolution,
                             read_forcesolution, read_par_file, read_seismograms,
                             read_solver_output, read_specfem_mesh, read_stations, simulate,
                             specfem_attenuation, specfem_grad_ln_rho, specfem_interface_radii,
                             specfem_interface_rho, specfem_locate, specfem_ocean_load,
                             specfem_period_band, specfem_shape, specfem_transverse)
from sweep.sem.globe.shape import mesh_shape

SWAPS = ("prem", "att", "src", "gl", "ifc", "rec")


def flag(par, key):
    """A logical of the Par_file (``.true.`` / ``.false.``)."""
    return par.get(key, ".false.").lower().startswith(".t")


def load_run(run, mode="compat", device="cuda", swap=(), attenuation=True, log=print):
    """The equation of a SPECFEM3D_GLOBE run directory on its own mesh.

    Returns ``(eq, sm, par, info)``: the :class:`GlobeSEM3D`, the merged
    :class:`~sweep.sem.globe.specfem.SpecfemMesh`, the Par_file as a dict, and what was
    switched on. ``mode`` and ``swap`` as in the module docstring."""
    swap = set(swap)
    T = lambda x: torch.as_tensor(x, dtype=torch.float64, device=device)
    par = read_par_file(os.path.join(run, "DATA", "Par_file"))
    solver = read_solver_output(os.path.join(run, "OUTPUT_FILES", "output_solver.txt"))
    shape = specfem_shape(run)
    sm = read_specfem_mesh(os.path.join(run, "DATABASES_MPI"), device=device, shape=shape)
    mesh, stored = sm.mesh, sm.specfem
    compat = mode == "compat"
    info = {"mode": mode, "swap": sorted(swap), "ellipticity": shape.ellipticity,
            "topography": shape.topography is not None}
    if not shape.spherical:
        log(f"shape: ellipticity={shape.ellipticity} topography={shape.topography is not None}")

    # attenuation: SPECFEM's own relaxation times and Q, or PREM's Q fitted over its band
    att = None
    info["attenuation"] = None
    if attenuation and solver["attenuation"]:
        memory = not solver["partial_phys_dispersion_only"]
        if compat and "att" not in swap:
            att = specfem_attenuation(sm, memory=memory)
            info["attenuation"] = f"SPECFEM's tau and Q arrays, memory={memory}"
        else:
            nex = int(par["NEX_XI"])
            qmu = prem_on_mesh(mesh)["qmu"][torch.as_tensor(sm.solid, device=device)]
            att = q_attenuation(qmu, specfem_period_band(nex), memory=memory)
            info["attenuation"] = f"PREM's Q fitted over the NEX={nex} band, memory={memory}"
        log("attenuation: " + info["attenuation"])

    # what the databases hold decides: TI arrays (kappah, muh, eta) or the 21 c_ij
    is_ti, is_aniso = "tiso" in stored, "cij" in stored
    info["gravity"], info["rotation"] = flag(par, "GRAVITY"), flag(par, "ROTATION")
    info["ocean"] = flag(par, "OCEANS")
    if info["rotation"] and flag(par, "EXACT_MASS_MATRIX_FOR_ROTATION"):
        raise SystemExit("EXACT_MASS_MATRIX_FOR_ROTATION = .true. is not reproduced")
    ocean = None
    if info["ocean"]:
        ocean = specfem_ocean_load(sm, device=device) if compat else ocean_load(mesh, shape.topography)
        log(f"ocean load: {ocean.nodes.numel()} surface nodes")

    transverse, anisotropy = None, None
    if compat and "prem" not in swap:
        rho, kappa, mu = T(stored["rho"]), T(stored["kappa"]), T(stored["mu"])
        if is_ti:
            transverse = specfem_transverse(sm)
    else:
        p = prem_ti_on_mesh(mesh) if is_ti else prem_on_mesh(mesh)
        rho, kappa, mu = p["rho"], p["kappa"], p["mu"]
        if is_ti:
            transverse = {"elements": p["tiso"], "kappah": p["kappah"], "muh": p["muh"],
                          "eta": p["eta"]}
    if compat and is_aniso:
        anisotropy = {"elements": stored["aniso"], "cij": T(stored["cij"])}
    info["transverse"] = (f"{int(np.asarray(transverse['elements']).sum())} TI elements"
                          if transverse is not None else None)
    info["anisotropy"] = (f"{int(np.asarray(stored['aniso']).sum())} elements with c_ij"
                          if anisotropy is not None else None)
    for key in ("transverse", "anisotropy"):
        if info[key]:
            log(f"{key}: {info[key]}")

    if compat:
        grad_ln_rho = "mesh" if "gl" in swap else T(specfem_grad_ln_rho(
            mesh.xyz_global.cpu().numpy(), ellipticity=shape.ellipticity))
        interface_rho = "fluid" if "ifc" in swap else specfem_interface_rho(par["MODEL"])
    else:
        grad_ln_rho, interface_rho = "mesh", "fluid"
    eq = GlobeSEM3D.build(mesh, sm.fluid, rho, kappa, mu, grad_ln_rho=grad_ln_rho,
                          interface_rho=interface_rho, attenuation=att, transverse=transverse,
                          anisotropy=anisotropy, gravity=info["gravity"],
                          rotation=info["rotation"], ocean=ocean,
                          interface_radii=specfem_interface_radii(par["MODEL"]))
    info["source_jacobian"] = "interpolated" if compat and "src" not in swap else "exact"
    info["specfem_receivers"] = compat and "rec" not in swap
    info["solver_output"] = solver
    return eq, sm, par, info


def sources_and_stations(run, par, reference):
    """The run's sources (``CMTSOLUTION``, or ``FORCESOLUTION`` with
    ``USE_FORCE_POINT_SOURCE``) and the stations of ``STATIONS`` it wrote a seismogram for."""
    if flag(par, "USE_FORCE_POINT_SOURCE"):
        sources = read_forcesolution(os.path.join(run, "DATA", "FORCESOLUTION"))
    else:
        sources = read_cmtsolution(os.path.join(run, "DATA", "CMTSOLUTION"))
    stations = [s for s in read_stations(os.path.join(run, "DATA", "STATIONS")) if s.key in reference]
    return sources, stations


def specfem_receivers(sm, stations, log=print):
    """The stations in the elements SPECFEM takes them in (``specfem_locate``: the element of
    the nearest inner GLL point, extrapolated up to its bound), as ``simulate``'s
    ``receivers_located``."""
    shape = mesh_shape(sm.mesh)            # the run's, kept on the mesh by read_specfem_mesh
    lat = np.array([s.latitude for s in stations])
    lon = np.array([s.longitude for s in stations])
    burial = np.array([s.burial for s in stations])
    if shape.spherical:
        xyz = latlon_to_xyz(lat, lon, burial)
    else:
        xyz = shape.point_xyz(lat, lon, burial, source=False)
    elem, loc = specfem_locate(sm, xyz)
    solid_index = np.cumsum(sm.solid) - 1          # the element's index in the solid sub-mesh
    log(f"receivers SPECFEM extrapolates: {int((np.abs(loc) > 1 + 1e-12).any(1).sum())}")
    return solid_index[elem], loc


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
    eq, sm, par, info = load_run(a.run, a.mode, a.device, swap, not a.no_attenuation, log)
    if a.eager_fp32:
        eq = to_single(eq)
    t_build = time.time() - t

    reference = read_seismograms(os.path.join(a.run, "OUTPUT_FILES"))
    t_ref = next(iter(reference.values()))[0]
    dt = float(np.round(np.median(np.diff(t_ref)), 12))
    nt = a.nt or len(t_ref) - 1
    sources, stations = sources_and_stations(a.run, par, reference)
    located = specfem_receivers(sm, stations, log) if info["specfem_receivers"] else None

    solver = info.pop("solver_output")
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
        out = simulate(eq, sources, stations, dt=dt, nt=nt, impl=a.impl,
                       source_jacobian=info["source_jacobian"], receivers_located=located, **kw)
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
    specfem = np.stack([reference[s.key][1][1:nt + 1] for s in stations])     # (nrec, nt, 3)
    sweep = rec.data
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
