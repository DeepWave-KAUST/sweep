"""A SPECFEM3D_GLOBE run directory as a sweep simulation.

:func:`read_specfem_run` reads the directory SPECFEM3D_GLOBE ran in -- ``DATA/Par_file``, the
source and the stations, the mesh and the model of ``DATABASES_MPI/``, the seismograms of
``OUTPUT_FILES/`` when there are any -- and returns a :class:`SpecfemRun`: the
:class:`~sweep.sem.globe.solver.GlobeSEM3D` with what the Par_file switches on switched on,
and the arguments of :func:`~sweep.sem.globe.simulate.simulate` that go with it::

    run = read_specfem_run("/path/to/the/run", device="cuda")
    rec = run.simulate(impl="c")          # the run's source, stations, time step and length
    theirs = run.reference()              # SPECFEM's seismograms on rec's samples
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import torch

from .attenuation import q_attenuation, specfem_period_band
from .geo import latlon_to_xyz
from .ocean import ocean_load
from .prem import prem_on_mesh, prem_ti_on_mesh
from .shape import mesh_shape
from .simulate import simulate
from .solver import GlobeSEM3D, specfem_grad_ln_rho
from .sources import read_cmtsolution, read_forcesolution, read_stations
from .specfem import (SpecfemMesh, read_par_file, read_seismograms, read_specfem_mesh,
                      specfem_attenuation, specfem_interface_radii, specfem_interface_rho,
                      specfem_locate, specfem_ocean_load, specfem_shape, specfem_transverse)

#: the places where SPECFEM3D_GLOBE and sweep choose differently on one mesh
#: (``conventions=`` of :func:`read_specfem_run`)
SPECFEM_CONVENTIONS = ("source_jacobian", "grad_ln_rho", "interface_rho", "receivers")

#: the Par_file ``MODEL`` values sweep evaluates itself (``model="prem"``)
_PREM_MODELS = ("1d_isotropic_prem", "1d_transversely_isotropic_prem")


@dataclass
class SpecfemRun:
    """A SPECFEM3D_GLOBE run read by :func:`read_specfem_run`."""

    eq: GlobeSEM3D                    # the equation on the run's mesh
    specfem_mesh: SpecfemMesh         # the merged mesh and SPECFEM's arrays on it
    par: dict                         # the Par_file, {key: str}
    sources: list                     # CMTSOLUTION (or FORCESOLUTION)
    stations: list                    # STATIONS; with seismograms, the stations that have one
    dt: float | None                  # the seismograms' time step (None without seismograms)
    nt: int | None                    # their samples after the first
    seismograms: dict = field(default_factory=dict)   # {"NET.STA": (time (n,), (n, 3) N, E, up)}
    source_jacobian: str = "exact"    # simulate's, by ``conventions``
    receivers_located: tuple | None = None            # simulate's, by ``conventions``
    info: dict = field(default_factory=dict)          # what was switched on, in words

    def simulate(self, *, dt=None, nt=None, impl: str = "eager", **options):
        """:func:`~sweep.sem.globe.simulate.simulate` with the run's sources, stations, time
        step and number of steps, and the source and station placement of its
        ``conventions``. ``dt``, ``nt`` and any other argument of ``simulate`` given here
        take their place (``nt`` for a shorter record, ``devices`` for several GPUs)."""
        dt = self.dt if dt is None else dt
        nt = self.nt if nt is None else nt
        if dt is None or nt is None:
            raise ValueError("the run has no seismograms to take the time step and the number "
                             "of steps from: pass dt= and nt=")
        options.setdefault("source_jacobian", self.source_jacobian)
        options.setdefault("receivers_located", self.receivers_located)
        return simulate(self.eq, self.sources, self.stations, dt=dt, nt=nt, impl=impl, **options)

    def reference(self, nt=None) -> np.ndarray:
        """SPECFEM's seismograms ``(nrec, nt, 3)`` (North, East, up; m), station by station
        as ``stations`` and sample by sample as a record of :meth:`simulate`: sweep's sample
        ``k`` is SPECFEM's ``k + 1`` (``simulate`` records after the step, SPECFEM writes
        the state before it)."""
        if not self.seismograms:
            raise ValueError("the run has no seismograms (OUTPUT_FILES/*.sem.ascii)")
        nt = self.nt if nt is None else nt
        return np.stack([self.seismograms[s.key][1][1:nt + 1] for s in self.stations])


def _specfem_side(conventions) -> set:
    if isinstance(conventions, str):
        if conventions not in ("specfem", "sweep"):
            raise ValueError(f"conventions must be 'specfem', 'sweep' or some of "
                             f"{SPECFEM_CONVENTIONS}, not {conventions!r}")
        return set(SPECFEM_CONVENTIONS) if conventions == "specfem" else set()
    side = set(conventions)
    if side - set(SPECFEM_CONVENTIONS):
        raise ValueError(f"conventions takes {SPECFEM_CONVENTIONS}, "
                         f"not {sorted(side - set(SPECFEM_CONVENTIONS))}")
    return side


def _specfem_receivers(sm: SpecfemMesh, stations):
    """The stations in the elements SPECFEM takes them in, as ``simulate``'s
    ``receivers_located``, and how many of them it extrapolates."""
    shape = mesh_shape(sm.mesh)
    lat = np.array([s.latitude for s in stations])
    lon = np.array([s.longitude for s in stations])
    burial = np.array([s.burial for s in stations])
    if shape.spherical:
        xyz = latlon_to_xyz(lat, lon, burial)
    else:
        xyz = shape.point_xyz(lat, lon, burial, source=False)
    elem, loc = specfem_locate(sm, xyz)
    solid_index = np.cumsum(sm.solid) - 1          # the element's index in the solid sub-mesh
    return (solid_index[elem], loc), int((np.abs(loc) > 1 + 1e-12).any(1).sum())


def read_specfem_run(run_dir: str, *, conventions="specfem", model: str = "stored",
                     attenuation=True, device="cpu") -> SpecfemRun:
    """The SPECFEM3D_GLOBE run of ``run_dir`` as a :class:`SpecfemRun`, built in fp64 on
    ``device``.

    Read: ``DATA/Par_file``, ``DATA/CMTSOLUTION`` (``FORCESOLUTION`` with
    ``USE_FORCE_POINT_SOURCE``), ``DATA/STATIONS``, ``DATABASES_MPI/proc*_reg{1,2,3}_solver_data.bin``
    (with attenuation their ``*_attenuation.bin``, with oceans ``*_reg1_boundary.bin``, with
    topography or oceans ``DATA/topo_bathy/``), and ``OUTPUT_FILES/*.sem.ascii`` when the
    solver has run: they give the time step, the number of steps and the stations to record
    at. The mesh is the run's, all slices merged (:func:`read_specfem_mesh`). The Par_file's
    ``ATTENUATION`` (with ``PARTIAL_PHYS_DISPERSION_ONLY``), ``GRAVITY``, ``ROTATION``,
    ``OCEANS``, ``ELLIPTICITY`` and ``TOPOGRAPHY`` are switched on as they are there;
    transverse isotropy and full anisotropy follow the arrays the databases hold.

    ``conventions`` -- the two codes choose differently in four places on one mesh:

    * ``"source_jacobian"``: SPECFEM interpolates the source's inverse Jacobian from the GLL
      nodes, sweep inverts the element map's at the point;
    * ``"grad_ln_rho"``: SPECFEM reads the outer core's ``d ln(rho)/dr`` from a radial table,
      sweep differentiates ``ln(rho)`` on the mesh;
    * ``"interface_rho"``: SPECFEM couples the outer core with its reference model's CMB / ICB
      densities, sweep with the fluid's own at each node;
    * ``"receivers"``: SPECFEM records a station in the element of the nearest inner GLL
      point, extrapolating up to 10 % past its faces (:func:`specfem_locate`), sweep in the
      element that holds it.

    ``"specfem"`` takes SPECFEM's side in all four, and the records then agree with its
    seismograms sample by sample (to rounding in fp64 for an elastic, transversely isotropic
    or rotating Earth; the user guide has the table); ``"sweep"`` takes sweep's, as on a mesh of
    its own; a collection of the names above takes SPECFEM's side in those only.

    ``model`` -- ``"stored"``: the values the mesher wrote on the GLL nodes (``rho``,
    ``kappav``, ``muv``, the TI arrays or the ``c_ij``, the ocean load). ``"prem"``: PREM
    evaluated by sweep at the nodes and the ocean load from the topography, for a run
    whose ``MODEL`` is ``1D_isotropic_prem`` or ``1D_transversely_isotropic_prem``.

    ``attenuation`` -- ``True``: the run's, as ``model`` (``"stored"``: its relaxation
    times and ``Q`` per node, :func:`specfem_attenuation`; ``"prem"``: PREM's ``Q`` fitted
    over SPECFEM's band for the mesh); ``"stored"`` or ``"prem"`` to choose apart from
    ``model``; ``False`` for an elastic run whatever the Par_file says.

    Not read: fewer than six chunks (there is no absorbing boundary) and
    ``EXACT_MASS_MATRIX_FOR_ROTATION``."""
    side = _specfem_side(conventions)
    if model not in ("stored", "prem"):
        raise ValueError(f"model must be 'stored' or 'prem', not {model!r}")
    if attenuation is True:
        attenuation = model
    if attenuation not in (False, "stored", "prem"):
        raise ValueError(f"attenuation must be True, False, 'stored' or 'prem', not {attenuation!r}")

    par = read_par_file(os.path.join(run_dir, "DATA", "Par_file"))
    on = lambda key: par.get(key, ".false.").lower().startswith(".t")
    if int(par.get("NCHUNKS", 6)) != 6:
        raise NotImplementedError(f"NCHUNKS = {par['NCHUNKS']}: only the whole Earth (six chunks) is read")
    if on("ROTATION") and on("EXACT_MASS_MATRIX_FOR_ROTATION"):
        raise NotImplementedError("EXACT_MASS_MATRIX_FOR_ROTATION = .true. is not read")
    name = par.get("MODEL", "")
    if "prem" in (model, attenuation) and name.lower() not in _PREM_MODELS:
        raise ValueError(f"MODEL = {name}: sweep evaluates PREM only for "
                         "1D_isotropic_prem and 1D_transversely_isotropic_prem")

    shape = specfem_shape(run_dir)
    sm = read_specfem_mesh(os.path.join(run_dir, "DATABASES_MPI"), device=device, shape=shape)
    mesh, stored = sm.mesh, sm.specfem
    T = lambda x: torch.as_tensor(x, dtype=torch.float64, device=device)
    is_ti, is_aniso = "tiso" in stored, "cij" in stored
    info = {"conventions": sorted(side), "model": model, "ellipticity": shape.ellipticity,
            "topography": shape.topography is not None, "gravity": on("GRAVITY"),
            "rotation": on("ROTATION"), "ocean": on("OCEANS"), "attenuation": None,
            "transverse": None, "anisotropy": None}

    att = None
    if attenuation and on("ATTENUATION"):
        memory = not on("PARTIAL_PHYS_DISPERSION_ONLY")
        if attenuation == "stored":
            att = specfem_attenuation(sm, memory=memory)
            info["attenuation"] = f"SPECFEM's tau and Q arrays, memory={memory}"
        else:
            nex = int(par["NEX_XI"])
            qmu = prem_on_mesh(mesh)["qmu"][torch.as_tensor(sm.solid, device=device)]
            att = q_attenuation(qmu, specfem_period_band(nex), memory=memory)
            info["attenuation"] = f"PREM's Q fitted over the NEX={nex} band, memory={memory}"

    transverse, anisotropy, ocean = None, None, None
    if model == "stored":
        rho, kappa, mu = T(stored["rho"]), T(stored["kappa"]), T(stored["mu"])
        if is_ti:
            transverse = specfem_transverse(sm)
        if is_aniso:
            anisotropy = {"elements": stored["aniso"], "cij": T(stored["cij"])}
            info["anisotropy"] = f"{int(np.asarray(stored['aniso']).sum())} elements with c_ij"
        if on("OCEANS"):
            ocean = specfem_ocean_load(sm, device=device)
    else:
        if is_aniso:
            raise ValueError("model='prem' on a run with c_ij in its databases")
        p = prem_ti_on_mesh(mesh) if is_ti else prem_on_mesh(mesh)
        rho, kappa, mu = p["rho"], p["kappa"], p["mu"]
        if is_ti:
            transverse = {"elements": p["tiso"], "kappah": p["kappah"], "muh": p["muh"],
                          "eta": p["eta"]}
        if on("OCEANS"):
            ocean = ocean_load(mesh, shape.topography)
    if transverse is not None:
        info["transverse"] = f"{int(np.asarray(transverse['elements']).sum())} TI elements"

    grad_ln_rho = (T(specfem_grad_ln_rho(mesh.xyz_global.cpu().numpy(), ellipticity=shape.ellipticity))
                   if "grad_ln_rho" in side else "mesh")
    interface_rho = specfem_interface_rho(name) if "interface_rho" in side else "fluid"
    eq = GlobeSEM3D.build(mesh, sm.fluid, rho, kappa, mu, grad_ln_rho=grad_ln_rho,
                          interface_rho=interface_rho, attenuation=att, transverse=transverse,
                          anisotropy=anisotropy, gravity=info["gravity"],
                          rotation=info["rotation"], ocean=ocean,
                          interface_radii=specfem_interface_radii(name))

    data = os.path.join(run_dir, "DATA")
    if on("USE_FORCE_POINT_SOURCE"):
        sources = read_forcesolution(os.path.join(data, "FORCESOLUTION"))
    else:
        sources = read_cmtsolution(os.path.join(data, "CMTSOLUTION"),
                                   monochromatic=on("USE_MONOCHROMATIC_CMT_SOURCE"))
    stations = read_stations(os.path.join(data, "STATIONS"))
    seismograms = read_seismograms(os.path.join(run_dir, "OUTPUT_FILES"))
    dt = nt = None
    if seismograms:
        stations = [s for s in stations if s.key in seismograms]
        time = next(iter(seismograms.values()))[0]
        # the files' own step: output_solver.txt prints DT in single precision
        dt, nt = float(np.round(np.median(np.diff(time)), 12)), len(time) - 1

    located = None
    if "receivers" in side and stations:
        located, info["receivers_extrapolated"] = _specfem_receivers(sm, stations)
    return SpecfemRun(eq=eq, specfem_mesh=sm, par=par, sources=sources, stations=stations,
                      dt=dt, nt=nt, seismograms=seismograms,
                      source_jacobian="interpolated" if "source_jacobian" in side else "exact",
                      receivers_located=located, info=info)
