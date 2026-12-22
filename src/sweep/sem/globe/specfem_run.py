"""A SPECFEM3D_GLOBE run directory as a sweep simulation.

:func:`read_specfem_globe` reads what the directory SPECFEM3D_GLOBE ran in says about the run
-- ``DATA/Par_file``, the source, the stations, the seismograms of ``OUTPUT_FILES/`` when
there are any -- into a :class:`SpecfemGlobeCase`, and refuses a Par_file that asks for
something sweep does not run. :meth:`SpecfemGlobeCase.to_sweep` then reads the mesh and the
model of ``DATABASES_MPI/`` and builds the :class:`~sweep.sem.globe.solver.GlobeSEM3D`::

    case = read_specfem_globe("/path/to/the/run")
    run = case.to_sweep(device="cuda")
    rec = run.simulate(impl="c")          # the run's source, stations, time step and length
    theirs = run.specfem_seismograms()              # SPECFEM's seismograms on rec's samples
"""

from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass, field

import numpy as np
import torch

from .attenuation import q_attenuation, specfem_period_band
from .geo import latlon_to_xyz
from .ocean import ocean_load
from .prem import prem_on_mesh, prem_ti_on_mesh
from .shape import mesh_shape
from .simulate import GlobeProp
from .solver import GlobeSEM3D, specfem_grad_ln_rho
from .sources import read_cmtsolution, read_forcesolution, read_stations
from .specfem import (SpecfemMesh, SpecfemUnsupported, read_par_file, read_seismograms,
                      read_specfem_mesh, specfem_attenuation, specfem_interface_radii,
                      specfem_interface_rho, specfem_locate, specfem_ocean_load, specfem_shape,
                      specfem_transverse)

#: the places where SPECFEM3D_GLOBE and sweep choose differently on one mesh
#: (``conventions=`` of :meth:`SpecfemGlobeCase.to_sweep`)
SPECFEM_CONVENTIONS = ("source_jacobian", "grad_ln_rho", "interface_rho", "receivers")

#: the Par_file ``MODEL`` values sweep evaluates itself (``model="prem"``)
_PREM_MODELS = ("1d_isotropic_prem", "1d_transversely_isotropic_prem")

# Every Par_file parameter (SPECFEM3D_GLOBE v8.1) is one of three kinds. Acted on:
_HONOURED = frozenset({
    "NCHUNKS", "NEX_XI", "NEX_ETA", "NPROC_XI", "NPROC_ETA", "MODEL", "OCEANS", "ELLIPTICITY",
    "TOPOGRAPHY", "GRAVITY", "ROTATION", "ATTENUATION", "PARTIAL_PHYS_DISPERSION_ONLY",
    "EXACT_MASS_MATRIX_FOR_ROTATION", "RECORD_LENGTH_IN_MINUTES", "LOCAL_PATH",
    "USE_FORCE_POINT_SOURCE", "USE_MONOCHROMATIC_CMT_SOURCE", "SUPPRESS_CRUSTAL_MESH"})
# without effect on the records of a forward run on the whole Earth (output, kernels, the
# machine, a regional mesh's geometry, what only a refused switch reads), or already in what
# the mesher wrote (USE_FULL_TISO_MANTLE):
_NO_EFFECT = frozenset({
    "SAVE_FORWARD", "ANGULAR_WIDTH_XI_IN_DEGREES", "ANGULAR_WIDTH_ETA_IN_DEGREES",
    "CENTER_LATITUDE_IN_DEGREES", "CENTER_LONGITUDE_IN_DEGREES", "GAMMA_ROTATION_AZIMUTH",
    "REGIONAL_MESH_CUTOFF_DEPTH", "REGIONAL_MESH_ADD_2ND_DOUBLING", "SPONGE_LATITUDE_IN_DEGREES",
    "SPONGE_LONGITUDE_IN_DEGREES", "SPONGE_RADIUS_IN_DEGREES", "UNDO_ATTENUATION",
    "MEMORY_INSTALLED_PER_CORE_IN_GB", "PERCENT_OF_MEM_TO_USE_PER_CORE", "INCREASE_CFL_FOR_LDDRK",
    "RATIO_BY_WHICH_TO_INCREASE_IT", "MOVIE_COARSE", "NTSTEP_BETWEEN_FRAMES", "HDUR_MOVIE",
    "MOVIE_VOLUME_TYPE", "MOVIE_TOP_KM", "MOVIE_BOTTOM_KM", "MOVIE_WEST_DEG", "MOVIE_EAST_DEG",
    "MOVIE_NORTH_DEG", "MOVIE_SOUTH_DEG", "MOVIE_START", "MOVIE_STOP", "SAVE_MESH_FILES",
    "LOCAL_TMP_PATH", "NTSTEP_BETWEEN_OUTPUT_INFO", "PRINT_SOURCE_TIME_FUNCTION",
    "NTSTEP_BETWEEN_OUTPUT_SEISMOS", "SAVE_SEISMOGRAMS_STRAIN", "SAVE_SEISMOGRAMS_IN_ADJOINT_RUN",
    "OUTPUT_SEISMOS_ASCII_TEXT", "OUTPUT_SEISMOS_SAC_ALPHANUM", "OUTPUT_SEISMOS_SAC_BINARY",
    "OUTPUT_SEISMOS_ASDF", "OUTPUT_SEISMOS_3D_ARRAY", "WRITE_SEISMOGRAMS_BY_MAIN",
    "SAVE_ALL_SEISMOS_IN_ONE_FILE", "USE_BINARY_FOR_LARGE_FILE", "NTSTEP_BETWEEN_READ_ADJSRC",
    "READ_ADJSRC_ASDF", "ANISOTROPIC_KL", "SAVE_TRANSVERSE_KL_ONLY",
    "SAVE_AZIMUTHAL_ANISO_KL_ONLY", "APPROXIMATE_HESS_KL", "USE_FULL_TISO_MANTLE",
    "SAVE_SOURCE_MASK", "SAVE_REGULAR_KL", "STEADY_STATE_LENGTH_IN_MINUTES",
    "BROADCAST_SAME_MESH_AND_MODEL", "GPU_MODE", "GPU_RUNTIME", "GPU_PLATFORM", "GPU_DEVICE",
    "ADIOS_FOR_FORWARD_ARRAYS", "ADIOS_FOR_MPI_ARRAYS", "ADIOS_FOR_ARRAYS_SOLVER",
    "ADIOS_FOR_SOLVER_MESHFILES", "ADIOS_FOR_AVS_DX", "ADIOS_FOR_KERNELS", "ADIOS_FOR_MODELS",
    "ADIOS_FOR_UNDO_ATTENUATION"})
# or one that must keep this value, with why another is not run:
_DEFAULTS = {
    "SIMULATION_TYPE": (1, "only the forward run is read; gradients come from backward()"),
    "NOISE_TOMOGRAPHY": (0, "noise simulations are not read"),
    "REGIONAL_MESH_CUTOFF": (False, "only the whole Earth is read"),
    "ABSORBING_CONDITIONS": (False, "the solver has no absorbing boundary"),
    "ABSORB_USING_GLOBAL_SPONGE": (False, "the solver has no sponge"),
    "USE_LDDRK": (False, "the time scheme is Newmark's"),
    "MOVIE_SURFACE": (False, "a movie run lengthens the source's half duration by HDUR_MOVIE"),
    "MOVIE_VOLUME": (False, "a movie run lengthens the source's half duration by HDUR_MOVIE"),
    "NUMBER_OF_RUNS": (1, "a run in several parts is not read"),
    "NUMBER_OF_THIS_RUN": (1, "a run in several parts is not read"),
    "NUMBER_OF_SIMULTANEOUS_RUNS": (1, "simultaneous runs are not read"),
    "NTSTEP_BETWEEN_OUTPUT_SAMPLE": (1, "the time step is taken from the seismograms' samples"),
    "ROTATE_SEISMOGRAMS_RT": (False, "the seismograms are read as North, East and up"),
    "RECEIVERS_CAN_BE_BURIED": (True, "stations are placed at their burial depth"),
    "STEADY_STATE_KERNEL": (False, "steady-state kernels are not read"),
    "ADIOS_ENABLED": (False, "the databases are read from SPECFEM's binary files"),
}


def _par_value(text: str):
    """A Par_file value as a bool, a float or the string it is."""
    t = text.strip()
    if t.lower() in (".true.", ".false."):
        return t.lower() == ".true."
    try:
        return float(t.lower().replace("d", "e"))
    except ValueError:
        return t


def check_par_file(par: dict, path="Par_file"):
    """Refuse (:class:`~sweep.sem.globe.specfem.SpecfemUnsupported`) a SPECFEM3D_GLOBE
    Par_file sweep would not run as SPECFEM does: a parameter this reader does not know, one
    whose only supported value is its default set to another, fewer than six chunks, or
    ``EXACT_MASS_MATRIX_FOR_ROTATION`` with ``ROTATION``."""
    unknown = sorted(set(par) - _HONOURED - _NO_EFFECT - set(_DEFAULTS))
    if unknown:
        raise SpecfemUnsupported(
            f"{path}: parameter(s) {unknown} are unknown to this reader (SPECFEM3D_GLOBE "
            "v8.1's are read); it runs no parameter it does not know")
    for key, (default, why) in _DEFAULTS.items():
        if key in par and _par_value(par[key]) != default:
            raise SpecfemUnsupported(f"{path}: {key} = {par[key]} is not supported: {why}")
    if _par_value(par.get("NCHUNKS", "6")) != 6:
        raise SpecfemUnsupported(f"{path}: NCHUNKS = {par['NCHUNKS']}: only the whole Earth "
                                 "(six chunks) is read")
    on = lambda key: _par_value(par.get(key, ".false.")) is True
    if on("ROTATION") and on("EXACT_MASS_MATRIX_FOR_ROTATION"):
        raise SpecfemUnsupported(f"{path}: EXACT_MASS_MATRIX_FOR_ROTATION = .true. is not read")


_SEISMOGRAM = re.compile(r"([^/.]+)\.([^/.]+)\.\w\w([NEZ])\.sem\.ascii$")


@dataclass
class SpecfemGlobeCase:
    """A SPECFEM3D_GLOBE run as :func:`read_specfem_globe` reads it: its inputs and, when the
    solver has run, the time axis of its seismograms."""

    root: str                         # the run directory
    par: dict                         # the Par_file, {key: str}
    databases: str                    # the directory of the mesher's files
    sources: list                     # CMTSOLUTION (or FORCESOLUTION)
    stations: list                    # STATIONS; with seismograms, the stations that have one
    time: np.ndarray | None = None    # the seismograms' time axis (None without seismograms)
    _reference: dict | None = field(default=None, repr=False)

    def on(self, key: str) -> bool:
        """A logical of the Par_file."""
        return _par_value(self.par.get(key, ".false.")) is True

    @property
    def dt(self):
        """The seismograms' time step (``output_solver.txt`` prints it in single precision);
        ``None`` without seismograms."""
        return None if self.time is None else float(np.round(np.median(np.diff(self.time)), 12))

    @property
    def nt(self):
        """The seismograms' samples after the first: the steps of a run that gives them."""
        return None if self.time is None else len(self.time) - 1

    def __repr__(self):
        what = [k.lower() for k in ("ATTENUATION", "GRAVITY", "ROTATION", "OCEANS", "ELLIPTICITY",
                                    "TOPOGRAPHY") if self.on(k)]
        run = "no seismograms" if self.time is None else f"{self.nt} steps of {self.dt:g} s"
        return (f"SpecfemGlobeCase({os.path.basename(os.path.normpath(self.root))}: "
                f"NEX {self.par.get('NEX_XI')}, MODEL {self.par.get('MODEL')}"
                f"{''.join(', ' + w for w in what)}; {len(self.sources)} source(s), "
                f"{len(self.stations)} station(s), {run})")

    def specfem_seismograms(self, nt=None) -> np.ndarray:
        """SPECFEM's seismograms ``(nrec, nt, 3)`` (North, East, up; m), station by station
        as ``stations`` and sample by sample as a record of sweep: sweep's sample ``k`` is
        SPECFEM's ``k + 1`` (sweep records after the step, SPECFEM writes the state before
        it)."""
        if self.time is None:
            raise ValueError("the run has no seismograms (OUTPUT_FILES/*.sem.ascii)")
        if self._reference is None:
            self._reference = read_seismograms(os.path.join(self.root, "OUTPUT_FILES"),
                                               network_station={s.key for s in self.stations})
        nt = self.nt if nt is None else nt
        return np.stack([self._reference[s.key][1][1:nt + 1] for s in self.stations])

    def to_sweep(self, *, conventions="specfem", model: str = "stored", attenuation=True,
                 device="cpu") -> "SpecfemGlobeRun":
        """See :func:`to_sweep`."""
        return to_sweep(self, conventions=conventions, model=model, attenuation=attenuation,
                        device=device)


@dataclass
class SpecfemGlobeRun:
    """A :class:`SpecfemGlobeCase` on sweep's solver (:func:`to_sweep`)."""

    case: SpecfemGlobeCase
    eq: GlobeSEM3D                    # the equation on the run's mesh
    specfem_mesh: SpecfemMesh         # the merged mesh and SPECFEM's arrays on it
    source_jacobian: str = "exact"    # the solver's, by ``conventions``
    receivers_located: tuple | None = None            # the stations' elements, by ``conventions``
    info: dict = field(default_factory=dict)          # what was switched on, in words

    sources = property(lambda self: self.case.sources)
    stations = property(lambda self: self.case.stations)
    dt = property(lambda self: self.case.dt)
    nt = property(lambda self: self.case.nt)

    def propagator(self, *, dt=None, **options) -> GlobeProp:
        """The :class:`~sweep.sem.globe.simulate.GlobeProp` of the case: its equation and time
        step and the source placement of its ``conventions``; ``options`` are GlobeProp's
        (``impl``, ``devices``, ``checkpoint_chunk``, ``eager_options``). Called as
        ``prop(run.sources, run.stations, nt=run.nt, receivers_located=run.receivers_located)``
        it runs the case."""
        dt = self.dt if dt is None else dt
        if dt is None:
            raise ValueError("the run has no seismograms to take the time step from: pass dt=")
        options.setdefault("source_jacobian", self.source_jacobian)
        return GlobeProp(self.eq, dt=dt, **options)

    def simulate(self, *, dt=None, nt=None, snapshot_times=None, snapshot_field=None,
                 **options):
        """Run the case: :meth:`propagator` called on its sources and stations for its number
        of steps, the stations in the elements of its ``conventions``. Returns the
        :class:`~sweep.sem.globe.simulate.GlobeRecord` (North, East, up on SPECFEM's time
        axis). ``nt`` for a shorter record; ``options`` go to :meth:`propagator`."""
        nt = self.nt if nt is None else nt
        if nt is None:
            raise ValueError("the run has no seismograms to take the time step and the number "
                             "of steps from: pass dt= and nt=")
        return self.propagator(dt=dt, **options)(
            self.sources, self.stations, nt=nt, receivers_located=self.receivers_located,
            snapshot_times=snapshot_times, snapshot_field=snapshot_field)

    def specfem_seismograms(self, nt=None) -> np.ndarray:
        """SPECFEM's own seismograms on the samples of :meth:`simulate`'s record
        (:meth:`SpecfemGlobeCase.specfem_seismograms`)."""
        return self.case.specfem_seismograms(nt)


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


def read_specfem_globe(run_dir: str) -> SpecfemGlobeCase:
    """Read the SPECFEM3D_GLOBE run of ``run_dir`` (the directory that holds ``DATA/``):
    ``DATA/Par_file``, ``DATA/CMTSOLUTION`` (``FORCESOLUTION`` with ``USE_FORCE_POINT_SOURCE``),
    ``DATA/STATIONS`` and, when the solver has run, the names and the time axis of
    ``OUTPUT_FILES/*.sem.ascii``: they give the time step, the number of steps and the
    stations to record at. Nothing of the mesh is read yet (:meth:`SpecfemGlobeCase.to_sweep`).

    Every Par_file parameter is one this reader acts on, one that does not change the records
    of a forward run, or one that must keep its default: another value of the last kind, or a
    parameter the reader does not know, raises
    :class:`~sweep.sem.globe.specfem.SpecfemUnsupported` naming it
    (:func:`check_par_file`)."""
    data = os.path.join(run_dir, "DATA")
    par_path = os.path.join(data, "Par_file")
    par = read_par_file(par_path)
    check_par_file(par, par_path)
    on = lambda key: _par_value(par.get(key, ".false.")) is True
    if on("USE_FORCE_POINT_SOURCE"):
        sources = read_forcesolution(os.path.join(data, "FORCESOLUTION"))
    else:
        sources = read_cmtsolution(os.path.join(data, "CMTSOLUTION"),
                                   monochromatic=on("USE_MONOCHROMATIC_CMT_SOURCE"))
    stations = read_stations(os.path.join(data, "STATIONS"))
    # LOCAL_PATH is the mesher's; a run moved from where it was made keeps DATABASES_MPI
    local = par.get("LOCAL_PATH", "./DATABASES_MPI")
    databases = local if os.path.isabs(local) else os.path.join(run_dir, local)
    if not os.path.isdir(databases):
        databases = os.path.join(run_dir, "DATABASES_MPI")

    files = {}
    for f in glob.glob(os.path.join(run_dir, "OUTPUT_FILES", "*.sem.ascii")):
        m = _SEISMOGRAM.search(f)
        if m:
            files.setdefault(f"{m.group(1)}.{m.group(2)}", {})[m.group(3)] = f
    have = {k: v for k, v in files.items() if set(v) == {"N", "E", "Z"}}
    time = None
    if have:
        stations = [s for s in stations if s.key in have]
        time = np.loadtxt(next(iter(have.values()))["Z"])[:, 0]
    return SpecfemGlobeCase(root=str(run_dir), par=par, databases=os.path.normpath(databases),
                            sources=sources, stations=stations, time=time)


def to_sweep(case: SpecfemGlobeCase, *, conventions="specfem", model: str = "stored",
             attenuation=True, device="cpu") -> SpecfemGlobeRun:
    """``case`` on sweep's solver, built in fp64 on ``device``: the run's mesh, all slices
    merged (:func:`read_specfem_mesh` on ``proc*_reg{1,2,3}_solver_data.bin``; with
    attenuation their ``*_attenuation.bin``, with oceans ``*_reg1_boundary.bin``, with
    topography or oceans ``DATA/topo_bathy/``), and the equation with the Par_file's
    ``ATTENUATION`` (with ``PARTIAL_PHYS_DISPERSION_ONLY``), ``GRAVITY``, ``ROTATION``,
    ``OCEANS``, ``ELLIPTICITY`` and ``TOPOGRAPHY`` as they are there; transverse isotropy and
    full anisotropy follow the arrays the databases hold.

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
    ``model``; ``False`` for an elastic run whatever the Par_file says."""
    side = _specfem_side(conventions)
    if model not in ("stored", "prem"):
        raise ValueError(f"model must be 'stored' or 'prem', not {model!r}")
    if attenuation is True:
        attenuation = model
    if attenuation not in (False, "stored", "prem"):
        raise ValueError(f"attenuation must be True, False, 'stored' or 'prem', not {attenuation!r}")
    par, on = case.par, case.on
    name = par.get("MODEL", "")
    if "prem" in (model, attenuation) and name.lower() not in _PREM_MODELS:
        raise ValueError(f"MODEL = {name}: sweep evaluates PREM only for "
                         "1D_isotropic_prem and 1D_transversely_isotropic_prem")

    shape = specfem_shape(case.root)
    sm = read_specfem_mesh(case.databases, device=device, shape=shape)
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


    located = None
    if "receivers" in side and case.stations:
        located, info["receivers_extrapolated"] = _specfem_receivers(sm, case.stations)
    return SpecfemGlobeRun(case=case, eq=eq, specfem_mesh=sm,
                           source_jacobian="interpolated" if "source_jacobian" in side else "exact",
                           receivers_located=located, info=info)
