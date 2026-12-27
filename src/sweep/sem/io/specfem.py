"""Read a SPECFEM2D case: ``DATA/Par_file``, ``DATA/SOURCE``, ``DATA/STATIONS`` and the files
they name, into a :class:`SpecfemCase`.

This module only parses and checks; :mod:`sweep.sem.io.specfem_sweep` turns a case into a
mesh, models, sources and receivers for :meth:`sweep.sem.PropSEM.from_mesh`.

The internal mesher's mesh is rebuilt here by meshfem2D's rules: interfaces that are cubic
splines with the end slopes of their first and last segments, layers from the bottom up, ``x`` evenly spaced, ``z`` linear
between a layer's bottom and top interfaces, a grid doubled for ``NGNOD = 9`` whose points are
the control nodes. External meshes are read from ``mesh_file``, ``nodes_coords_file``,
``materials_file``, ``free_surface_file``, ``absorbing_surface_file`` and
``absorbing_cpml_file``, with 4- or 9-node elements.

Every ``Par_file`` and ``SOURCE`` parameter is either one this reader acts on, one that does
not change the wavefield (output, display, partitioning), or one that must keep its default
value: a non-default value of the last kind, and any parameter this reader does not know,
raises :class:`SpecfemUnsupported` naming it, rather than being run without.

Coordinates are SPECFEM2D's here (``z`` up); the sweep side converts them.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch


class SpecfemUnsupported(NotImplementedError):
    """A SPECFEM input (SPECFEM2D, SPECFEM3D_GLOBE) its reader cannot reproduce, named in the
    message."""


# ---------------------------------------------------------------------------------------- #
# Par_file vocabulary
# ---------------------------------------------------------------------------------------- #
# what the reader acts on
_HONOURED = frozenset({
    "NSTEP", "DT", "NGNOD", "MODEL", "nbmodels", "TOMOGRAPHY_FILE", "read_external_mesh",
    "mesh_file", "nodes_coords_file", "materials_file", "free_surface_file",
    "absorbing_surface_file", "absorbing_cpml_file", "interfacesfile", "xmin", "xmax", "nx",
    "absorbbottom", "absorbright", "absorbtop", "absorbleft", "nbregions",
    "PML_BOUNDARY_CONDITIONS", "NELEM_PML_THICKNESS", "damping_change_factor_acoustic",
    "damping_change_factor_elastic", "STACEY_ABSORBING_CONDITIONS", "NSOURCES", "USER_T0",
    "use_existing_STATIONS", "nreceiversets", "nrec", "xdeb", "zdeb", "xfin", "zfin",
    "record_at_surface_same_vertical", "seismotype", "P_SV", "NPROC",
    "ATTENUATION_VISCOELASTIC", "N_SLS", "ATTENUATION_f0_REFERENCE", "READ_VELOCITIES_AT_f0",
    "USE_SOLVOPT",
})
# parameters that do not change the wavefield SPECFEM2D computes (output, display, run setup,
# or options read only by a mode that must be off, which _DEFAULTS checks)
_NO_EFFECT = frozenset({
    "title", "SAVE_MODEL", "PARTITIONING_TYPE", "partitioning_method",
    "setup_with_binary_database", "NTSTEP_BETWEEN_OUTPUT_SEISMOS",
    "NTSTEP_BETWEEN_OUTPUT_SAMPLE", "NSTEP_BETWEEN_OUTPUT_SEISMOS", "subsamp_seismos",
    "save_ASCII_seismograms", "save_binary_seismograms_single",
    "save_binary_seismograms_double", "SU_FORMAT", "save_ASCII_kernels",
    "NTSTEP_BETWEEN_COMPUTE_KERNELS", "NSTEP_BETWEEN_COMPUTE_KERNELS", "APPROXIMATE_HESS_KL",
    "NTSTEP_BETWEEN_OUTPUT_INFO", "NSTEP_BETWEEN_OUTPUT_INFO", "output_grid_Gnuplot",
    "output_grid_ASCII", "OUTPUT_ENERGY", "NTSTEP_BETWEEN_OUTPUT_ENERGY",
    "COMPUTE_INTEGRATED_ENERGY_FIELD", "NTSTEP_BETWEEN_OUTPUT_IMAGES",
    "NSTEP_BETWEEN_OUTPUT_IMAGES", "cutsnaps", "output_color_image", "imagetype_JPEG",
    "factor_subsample_image", "USE_CONSTANT_MAX_AMPLITUDE", "CONSTANT_MAX_AMPLITUDE_TO_USE",
    "POWER_DISPLAY_COLOR", "DRAW_SOURCES_AND_RECEIVERS", "DRAW_WATER_IN_BLUE",
    "USE_SNAPSHOT_NUMBER_IN_FILENAME", "output_postscript_snapshot", "imagetype_postscript",
    "meshvect", "modelvect", "boundvect", "interpol", "pointsdisp", "subsamp_postscript",
    "sizemax_arrows", "US_LETTER", "output_wavefield_dumps", "imagetype_wavefield_dumps",
    "use_binary_for_wavefield_dumps", "BROADCAST_SAME_MESH_AND_MODEL", "GPU_MODE",
    "SAVE_FORWARD", "NO_BACKWARD_RECONSTRUCTION", "NT_DUMP_ATTENUATION",
    # read only with poroelastic attenuation / noise / periodic / rotated PML / axisymmetry /
    # acoustic forcing / normal-to-surface, each off by _DEFAULTS
    "Q0_poroelastic",
    "freq0_poroelastic", "noise_source_time_function_type", "PERIODIC_HORIZ_DIST",
    "ROTATE_PML_ANGLE", "axial_elements_file", "acoustic_forcing_surface_file",
    "tangential_detection_curve_file",
})
# parameters that must keep SPECFEM2D's default: the paths they switch on are not reproduced
_DEFAULTS = {
    "SIMULATION_TYPE": 1, "NOISE_TOMOGRAPHY": 0, "time_stepping_scheme": 1, "AXISYM": False,
    "ATTENUATION_VISCOACOUSTIC": False, "ATTENUATION_PORO_FLUID_PART": False,
    "UNDO_ATTENUATION_AND_OR_PML": False, "initialfield": False,
    "add_Bielak_conditions_bottom": False, "add_Bielak_conditions_right": False,
    "add_Bielak_conditions_top": False, "add_Bielak_conditions_left": False,
    "ACOUSTIC_FORCING": False, "force_normal_to_surface": False,
    "rec_normal_to_surface": False, "anglerec": 0.0, "USE_TRICK_FOR_BETTER_PRESSURE": False,
    "ROTATE_PML_ACTIVATE": False, "K_MIN_PML": 1.0, "K_MAX_PML": 1.0,
    "PML_PARAMETER_ADJUSTMENT": False, "ADD_PERIODIC_CONDITIONS": False,
    "NUMBER_OF_SIMULTANEOUS_RUNS": 1, "write_moving_sources_database": False,
}
_REPEATED = frozenset({"nrec", "xdeb", "zdeb", "xfin", "zfin",
                       "record_at_surface_same_vertical"})

# SOURCE vocabulary
_SOURCE_KEYS = frozenset({
    "source_surf", "xs", "zs", "source_type", "time_function_type", "name_of_source_file",
    "burst_band_width", "f0", "tshift", "anglesource", "Mxx", "Mzz", "Mxz", "factor",
    "vx", "vz"})
_SOURCE_TYPES = {1: "force", 2: "moment tensor"}
_TIME_FUNCTIONS = {1: "Ricker", 2: "first derivative of a Gaussian", 3: "Gaussian",
                   4: "Dirac (a Gaussian)", 5: "Heaviside (smoothed)", 8: "read from a file"}
_SOURCE_DECAY_MIMIC_TRIANGLE = 1.628           # SPECFEM2D constants.h

# the records of a seismotype (1 the displacement, 2 the velocity, 4 the pressure), P-SV then
# SH: their names here -> the end of SPECFEM2D's file of each, network.station.<end>
# (write_seismograms.F90)
_RECORDS = {True: {1: {"BXX_d": "BXX.semd", "BXZ_d": "BXZ.semd"},
                   2: {"BXX": "BXX.semv", "BXZ": "BXZ.semv"}, 4: {"PRE": "PRE.semp"}},
            False: {1: {"BXY_d": "BXY.semd"}, 2: {"BXY": "BXY.semv"}}}

# SPECFEM2D's element edges: 1 bottom (nodes 1-2), 2 right (2-3), 3 top (3-4), 4 left (4-1)
EDGE_CORNERS = {1: (0, 1), 2: (1, 2), 3: (2, 3), 4: (3, 0)}


# ---------------------------------------------------------------------------------------- #
# the case
# ---------------------------------------------------------------------------------------- #
@dataclass
class SpecfemMaterial:
    """One line of the ``Par_file`` material table (``nbmodels``): an isotropic material
    (``kind`` 1; ``vs == 0`` a fluid) or a tomographic one (``kind`` -1, whose ``vs`` is the
    line's ``A``: > 0 a solid, 0 a fluid; the tomography file gives its values)."""
    number: int
    kind: int
    rho: float = 0.0
    vp: float = 0.0
    vs: float = 0.0
    q_kappa: float = 9999.0
    q_mu: float = 9999.0

    @property
    def fluid(self) -> bool:
        return self.vs == 0.0


@dataclass
class SpecfemAttenuation:
    """``ATTENUATION_VISCOELASTIC = .true.``: ``n_sls`` mechanisms (``N_SLS``) fitted for
    constant Q around ``f0``, the reference frequency SPECFEM2D uses (the first source's
    ``f0`` unless its time function is a Dirac or a Heaviside, else
    ``ATTENUATION_f0_REFERENCE``); the velocities read at ``f0`` (``READ_VELOCITIES_AT_f0``)
    or unrelaxed; the fit SPECFEM2D's linear one or ``USE_SOLVOPT``'s."""
    n_sls: int
    f0: float
    velocities_at_f0: bool = False
    solvopt: bool = False

    def equation_options(self) -> dict:
        """:class:`~sweep.sem.equations.visco_elastic2d_deformed.ViscoElasticSEM2DDeformed`'s
        options for these settings."""
        return dict(f_ref=self.f0, n_sls=self.n_sls,
                    velocities="real_modulus" if self.velocities_at_f0 else "unrelaxed",
                    fit="nonlinear" if self.solvopt else "linear")


@dataclass
class SpecfemSource:
    """One source of ``DATA/SOURCE`` (SPECFEM2D coordinates, ``z`` up; ``angle`` in
    degrees)."""
    x: float
    z: float
    source_type: int
    time_function: int
    f0: float
    tshift: float = 0.0
    angle: float = 0.0
    mxx: float = 0.0
    mzz: float = 0.0
    mxz: float = 0.0
    factor: float = 1.0
    source_file: Path | None = None
    surface: bool = False


@dataclass
class SpecfemStation:
    name: str
    network: str
    x: float
    z: float


@dataclass
class SpecfemMesh:
    """The mesh SPECFEM2D runs on, in its coordinates (``z`` up).

    ``nodes`` ``(N, 2)``; ``elements`` ``(E, 4 or 9)`` 0-based node numbers in SPECFEM2D's
    order (corners counter-clockwise from the bottom left, then the bottom, right, top and
    left mid-edge nodes, then the centre); ``material`` ``(E,)`` 1-based material numbers;
    ``free_edges`` / ``absorbing_edges`` ``(F, 2)`` (element, edge 1 bottom, 2 right, 3 top,
    4 left: :data:`EDGE_CORNERS`); ``pml_region`` ``(E,)`` 0 or SPECFEM2D's CPML flag.

    With a layer added outside the case's elements (``stacey='cpml'`` on the internal
    mesher), ``parent`` ``(E,)`` is the case's element (in SPECFEM2D's numbering) each
    element takes its model from, itself for the case's own, and ``pad_dir`` ``(E, 2)``
    where it lies: ``-1``, ``0`` or ``+1`` in ``x`` and in ``z`` (up), ``(0, 0)`` for the
    case's own. Both are ``None`` otherwise."""
    nodes: np.ndarray
    elements: np.ndarray
    material: np.ndarray
    free_edges: np.ndarray
    absorbing_edges: np.ndarray
    pml_region: np.ndarray
    internal: bool
    # the internal mesher's top interface, its points (npoints, 2) (see interface_z)
    top_interface: np.ndarray | None = None
    parent: np.ndarray | None = None
    pad_dir: np.ndarray | None = None


@dataclass
class SpecfemCase:
    """A SPECFEM2D case, as read by :func:`read_specfem2d`."""
    root: Path
    par: dict                        # every Par_file parameter as read (repeated ones as lists)
    nstep: int
    dt: float
    ngnod: int
    model: str                       # 'default', 'tomo' (a -1 material) or 'gll'
    materials: dict                  # number -> SpecfemMaterial
    mesh: SpecfemMesh
    sources: list
    stations: list
    pml: bool
    pml_thickness_elements: int
    damping_factor_acoustic: float
    damping_factor_elastic: float
    seismotype: tuple
    user_t0: float = 0.0
    stacey_as_cpml: bool = False     # a C-PML on the Par_file's Stacey sides (stacey='cpml')
    tomography_file: Path | None = None
    gll_files: dict = field(default_factory=dict)
    p_sv: bool = True                # False: SH waves (P_SV = .false.)
    attenuation: SpecfemAttenuation | None = None   # ATTENUATION_VISCOELASTIC's settings

    def __repr__(self):
        kinds = sorted({("force", "moment tensor")[s.source_type - 1] for s in self.sources})
        return (f"SpecfemCase({self.root.name}: {len(self.mesh.elements)} elements "
                f"(NGNOD {self.ngnod}, {'internal' if self.mesh.internal else 'external'} mesh), "
                f"MODEL {self.model}, {len(self.materials)} material(s), "
                f"{len(self.sources)} source(s) ({', '.join(kinds)}), {len(self.stations)} station(s), "
                f"NSTEP {self.nstep} x DT {self.dt:g} s, PML "
                f"{self._pml_text()}{'' if self.p_sv else ', SH'}"
                f"{'' if self.attenuation is None else ', attenuation'})")

    def _pml_text(self):
        if not self.stacey_as_cpml:
            return "on" if self.pml else "off"
        return ("in place of Stacey, grown outside" if self.mesh.pad_dir is not None
                else "in place of Stacey")

    # -- time ---------------------------------------------------------------------------- #
    def t0(self) -> float:
        """SPECFEM2D's ``t0``: its time at the first step is ``-t0``
        (``set_source_parameters.f90``)."""
        return _t0_and_shifts(self)[0]

    def times(self) -> np.ndarray:
        """``(NSTEP,)`` SPECFEM2D's time at every step, ``(it - 1) DT - t0``."""
        return np.arange(self.nstep) * self.dt - self.t0()

    def source_time_function(self, i: int = 0) -> np.ndarray:
        """``(NSTEP,)`` the source time function of source ``i`` at every step, sign and
        ``factor`` included, as SPECFEM2D applies it (``prepare_source_time_function.f90``)."""
        t0, shifts = _t0_and_shifts(self)
        s = self.sources[i]
        t = np.arange(self.nstep) * self.dt - t0 - shifts[i]
        return _stf(s, t, self.nstep, self.root)

    # -- records ------------------------------------------------------------------------ #
    def record_files(self) -> dict:
        """The records of the case's ``seismotype``: ``{name: end of SPECFEM2D's file}``, e.g.
        ``{"BXZ_d": "BXZ.semd"}`` for ``OUTPUT_FILES/network.station.BXZ.semd``."""
        return {k: v for st in self.seismotype for k, v in _RECORDS[self.p_sv][st].items()}

    def specfem_seismograms(self):
        """SPECFEM2D's own records, read from the text files its run left in
        ``OUTPUT_FILES/``; nothing is computed. ``(times, {name: (n, nrec)})``, with the names,
        the station order and the types of
        :meth:`~sweep.sem.io.specfem_sweep.SpecfemSweep.seismograms`, which gives sweep's.

        The samples are those both codes have. sweep's first is SPECFEM2D's step 2, so the
        initial state SPECFEM2D writes first is left out, and sweep's last is one step past
        SPECFEM2D's: ``n`` is ``NSTEP - 1``, and sample ``k`` here is sweep's sample ``k``.
        With ``NTSTEP_BETWEEN_OUTPUT_SAMPLE`` above 1 only the steps written are here;
        ``numpy.searchsorted(t, times)`` gives their places on sweep's times ``t``.

        Raises ``FileNotFoundError`` without the files (SPECFEM2D has not run, or
        ``save_ASCII_seismograms`` is off or ``SU_FORMAT`` on) and ``ValueError`` when their
        times are not steps of this ``Par_file`` (another run's output)."""
        out_dir = self.root / "OUTPUT_FILES"
        traces = {}
        for name, end in self.record_files().items():
            traces[name] = []
            for s in self.stations:
                f = out_dir / f"{s.network}.{s.name}.{end}"
                if not f.is_file():
                    raise FileNotFoundError(
                        f"{f}: no such SPECFEM2D record. Run SPECFEM2D on the case first, with "
                        f"save_ASCII_seismograms = .true. and SU_FORMAT = .false.")
                traces[name].append(np.loadtxt(f, ndmin=2))
        t = next(iter(traces.values()))[0][:, 0]
        if any(len(c) != len(t) for cols in traces.values() for c in cols):
            raise ValueError(f"{out_dir}: the records differ in length (an unfinished run?)")
        axis = self.times()
        step = (t - axis[0]) / self.dt               # SPECFEM2D's steps, 0 the initial state
        k = np.rint(step).astype(int)
        if np.abs(step - k).max() > 0.01:
            raise ValueError(
                f"{out_dir}: the records' times are not steps of this Par_file (DT {self.dt:g} s "
                f"from {axis[0]:g} s): they are another run's")
        keep = (k >= 1) & (k <= self.nstep)
        return ((axis + self.dt)[k[keep] - 1],
                {name: torch.as_tensor(np.stack([c[keep, 1] for c in cols], -1))
                 for name, cols in traces.items()})

    # -- sweep -------------------------------------------------------------------------- #
    def to_sweep(self, **kw):
        """See :func:`sweep.sem.io.specfem_sweep.to_sweep`."""
        from .specfem_sweep import to_sweep
        return to_sweep(self, **kw)


# ---------------------------------------------------------------------------------------- #
# parsing helpers
# ---------------------------------------------------------------------------------------- #
def _fortran_value(text: str):
    """A Par_file value: logical, integer, double (``1.d-3``) or a string."""
    v = text.strip()
    low = v.lower()
    if low in (".true.", "true", "t"):
        return True
    if low in (".false.", "false", "f"):
        return False
    num = re.sub(r"(?<=[0-9.])[dD](?=[+-]?[0-9])", "e", v)
    try:
        return int(num)
    except ValueError:
        pass
    try:
        return float(num)
    except ValueError:
        return v


def _strip(line: str) -> str:
    return line.split("#", 1)[0].strip()


def _parse_par_file(path: Path):
    """``(params, materials_lines, region_lines)``: every ``key = value`` (repeated keys
    as lists), the material table lines after ``nbmodels`` and the region lines after
    ``nbregions``."""
    params, mats, regions = {}, [], []
    want_mats = want_regions = 0
    for raw in path.read_text().splitlines():
        line = _strip(raw)
        if not line:
            continue
        if "=" in line:
            if want_mats or want_regions:
                which = "material" if want_mats else "region"
                raise SpecfemUnsupported(
                    f"{path}: {want_mats or want_regions} {which} line(s) missing before "
                    f"{line!r}")
            key, val = (s.strip() for s in line.split("=", 1))
            val = _fortran_value(val)
            if key in _REPEATED:
                params.setdefault(key, []).append(val)
            elif key in params:
                raise SpecfemUnsupported(f"{path}: parameter {key!r} is given twice")
            else:
                params[key] = val
            if key == "nbmodels":
                want_mats = int(val)
            elif key == "nbregions":
                want_regions = int(val)
            continue
        if want_mats:
            mats.append(line.split())
            want_mats -= 1
        elif want_regions:
            regions.append(line.split())
            want_regions -= 1
        else:
            raise SpecfemUnsupported(f"{path}: cannot read the line {raw!r}")
    if want_mats or want_regions:
        raise SpecfemUnsupported(f"{path}: the material table or the regions end early")
    return params, mats, regions


def _check_vocabulary(params: dict, path: Path):
    if "f0_attenuation" in params:
        raise ValueError(f"{path}: f0_attenuation is now ATTENUATION_f0_REFERENCE (SPECFEM2D "
                         f"stops on the old name)")
    known = _HONOURED | _NO_EFFECT | set(_DEFAULTS)
    unknown = sorted(set(params) - known)
    if unknown:
        raise SpecfemUnsupported(
            f"{path}: Par_file parameter(s) {unknown} are unknown to this reader; it runs no "
            f"parameter it does not know (a newer SPECFEM2D's, or a misspelling)")
    for key, default in _DEFAULTS.items():
        if key not in params:
            continue
        v = params[key]
        same = (abs(float(v) - float(default)) <= 1e-12 * max(1.0, abs(float(default)))
                if isinstance(default, float) and not isinstance(v, bool) else v == default)
        if not same:
            raise SpecfemUnsupported(
                f"{path}: {key} = {v!r} is not supported (only its default, {default!r}): "
                f"sweep does not reproduce the path it switches on")
    if params.get("STACEY_ABSORBING_CONDITIONS", False):
        raise SpecfemUnsupported(
            f"{path}: STACEY_ABSORBING_CONDITIONS = .true.: sweep's SEM has no Stacey "
            f"boundary; read_specfem2d(..., stacey='cpml') runs a C-PML on the same sides "
            f"instead, or set PML_BOUNDARY_CONDITIONS")


def _material(tokens, path):
    num, kind = int(tokens[0]), int(tokens[1])
    vals = [float(_fortran_value(t)) for t in tokens[2:]]
    if kind == 1:
        if len(vals) < 7:
            raise SpecfemUnsupported(f"{path}: material {num} has too few values")
        rho, vp, vs, _, _, qk, qmu = vals[:7]
        if vs != 0.0 and vp <= vs:
            raise ValueError(f"{path}: material {num} has vp <= vs")
        return SpecfemMaterial(num, kind, rho, vp, vs, qk, qmu)
    if kind == -1:
        # "n -1 0 0 A 0 ...": A > 0 a solid, 0 a fluid (SPECFEM2D's mu, which sets the
        # elements' domain before the tomography file fills them)
        if len(vals) < 3:
            raise SpecfemUnsupported(f"{path}: material {num} has too few values")
        return SpecfemMaterial(num, kind, vs=float(vals[2]))
    name = {2: "anisotropic", 3: "poroelastic"}.get(kind, f"type {kind}")
    raise SpecfemUnsupported(f"{path}: material {num} is {name}; only isotropic (1) and "
                             f"tomographic (-1) materials are read")


def _records(path: Path, width: int, count: int | None = None):
    """``(count, rows)`` of a SPECFEM2D ASCII mesh file, read as meshfem2D's list-directed
    reads take it: the count from the first line (unless given), then each row from the next
    line on, ``width`` values that may run over lines, the rest of a row's last line left
    unread (some writers put the node count there or a marker after a row)."""
    lines = (ln.split() for ln in path.read_text().splitlines())
    if count is None:
        head = next((t for t in lines if t), None)
        if head is None:
            raise ValueError(f"{path}: empty")
        count = int(head[0])
    rows = []
    for _ in range(count):
        row = []
        for tok in lines:
            row.extend(tok[:width - len(row)])
            if len(row) == width:
                break
        if len(row) < width:
            raise ValueError(f"{path}: {count} rows of {width} values expected, "
                             f"the file ends at row {len(rows) + 1}")
        rows.append(row)
    return count, rows


# ---------------------------------------------------------------------------------------- #
# the internal mesher
# ---------------------------------------------------------------------------------------- #
def interface_z(points: np.ndarray, x) -> np.ndarray:
    """``z`` of a meshfem2D interface at ``x``: the cubic spline through the interface's
    points ``(npoints, 2)`` whose slopes at the two ends are those of its first and last
    segments, held at its end values beyond its ends."""
    from scipy.interpolate import CubicSpline
    px, pz = points[:, 0], points[:, 1]
    ends = ((1, (pz[1] - pz[0]) / (px[1] - px[0])), (1, (pz[-1] - pz[-2]) / (px[-1] - px[-2])))
    return CubicSpline(px, pz, bc_type=ends)(np.clip(np.asarray(x, dtype=np.float64),
                                                     px[0], px[-1]))


def _read_interfaces(path: Path):
    """``(interfaces, nz_layer)``: each interface's ``(npoints, 2)`` points, bottom up, and
    each layer's element rows (``read_interfaces_file.f90``)."""
    vals = []
    for raw in path.read_text().splitlines():
        line = _strip(raw)
        if line:
            vals.extend(line.split())
    it = iter(vals)
    try:
        n_if = int(next(it))
        if n_if < 2:
            raise SpecfemUnsupported(f"{path}: fewer than two interfaces")
        interfaces = []
        for _ in range(n_if):
            npt = int(next(it))
            if npt < 2:
                raise SpecfemUnsupported(f"{path}: an interface needs at least two points")
            pts = np.array([[float(_fortran_value(next(it))), float(_fortran_value(next(it)))]
                            for _ in range(npt)])
            if np.any(np.diff(pts[:, 0]) <= 0):
                raise ValueError(f"{path}: interface x coordinates must increase")
            interfaces.append(pts)
        nz_layer = [int(next(it)) for _ in range(n_if - 1)]
    except StopIteration:
        raise ValueError(f"{path}: the interfaces file ends early") from None
    if any(n < 1 for n in nz_layer):
        raise ValueError(f"{path}: a layer needs at least one element row")
    return interfaces, nz_layer


def internal_mesh(par: dict, data: Path, materials: dict, region_lines,
                  pad: int = 0) -> SpecfemMesh:
    """meshfem2D's mesh from the ``Par_file`` (``read_mesh_nodes_coords_from_interfaces``,
    ``read_regions``, ``determine_acoustic_surface`` and the absorbing edges). ``pad > 0``
    adds that many elements outside it on each absorbing side (:func:`_pad_grid`), and they
    are the C-PML."""
    ngnod = int(par["NGNOD"])
    interfaces, nz_layer = _read_interfaces(data / str(par["interfacesfile"]))
    nxread, nzread = int(par["nx"]), int(sum(nz_layer))
    mult = 2 if ngnod == 9 else 1
    nxe = mult * nxread
    xmin, xmax = float(par["xmin"]), float(par["xmax"])
    # x evenly spaced; in each layer, z linear between its bottom and top interfaces
    absx = xmin + (xmax - xmin) * np.arange(nxe + 1) / nxe
    rows = []
    for layer, nz in enumerate(nz_layer):
        bot = interface_z(interfaces[layer], absx)
        top = interface_z(interfaces[layer + 1], absx)
        g = np.arange(mult * nz)[:, None] / (mult * nz)
        rows.append((1.0 - g) * bot + g * top)
    rows.append(interface_z(interfaces[-1], absx)[None])
    gz = np.concatenate(rows)                                      # (2 nzread + 1, nxe + 1) for NGNOD 9
    # regions: later lines override earlier ones
    mat = np.zeros(nxread * nzread, dtype=np.int64)
    for tok in region_lines:
        ix0, ix1, iz0, iz1, m = (int(t) for t in tok[:5])
        if m not in materials:
            raise ValueError(f"region {tok}: material {m} is not in the table")
        if not (1 <= ix0 <= ix1 <= nxread and 1 <= iz0 <= iz1 <= nzread):
            raise ValueError(f"region {tok} is outside the {nxread} x {nzread} elements")
        for j in range(iz0 - 1, iz1):
            mat[j * nxread + ix0 - 1: j * nxread + ix1] = m
    if (mat == 0).any():
        raise ValueError(f"{int((mat == 0).sum())} element(s) are in no region")
    any_abs = bool(par.get("PML_BOUNDARY_CONDITIONS", False))
    absorb = {side: any_abs and bool(par.get("absorb" + side, False))
              for side in ("bottom", "right", "top", "left")}
    parent = pad_dir = None
    if pad:
        absx, gz, mat, parent, pad_dir = _pad_grid(absx, gz, mat.reshape(nzread, nxread),
                                                   mult, pad, absorb)
        nzread, nxread = (len(gz) - 1) // mult, (len(absx) - 1) // mult
        nxe = mult * nxread
    gx = np.broadcast_to(absx, gz.shape)
    # elements, j (rows from the bottom) outer and i inner: ielem = j * nxread + i
    nodes = np.stack([gx.reshape(-1), gz.reshape(-1)], 1)          # node = iz * (nxe+1) + ix
    nid = lambda ix, iz: iz * (nxe + 1) + ix
    elems = []
    for j in range(nzread):
        for i in range(nxread):
            a, b = mult * i, mult * j
            if ngnod == 4:
                elems.append([nid(a, b), nid(a + 1, b), nid(a + 1, b + 1), nid(a, b + 1)])
            else:
                elems.append([nid(a, b), nid(a + 2, b), nid(a + 2, b + 2), nid(a, b + 2),
                              nid(a + 1, b), nid(a + 2, b + 1), nid(a + 1, b + 2),
                              nid(a, b + 1), nid(a + 1, b + 1)])
    elems = np.asarray(elems, dtype=np.int64)
    # boundary edges: absorbing on the absorbing sides (when any absorbing condition is on),
    # pressure-free on the others for fluid elements
    sides = {"bottom": (list(range(nxread)), 1),
             "top": ([(nzread - 1) * nxread + i for i in range(nxread)], 3),
             "left": ([j * nxread for j in range(nzread)], 4),
             "right": ([j * nxread + nxread - 1 for j in range(nzread)], 2)}
    free, absorbing = [], []
    fluid = np.array([materials[int(m)].fluid for m in mat])
    for side, (elist, edge) in sides.items():
        for e in elist:
            if absorb[side]:
                absorbing.append((e, edge))
            elif fluid[e]:
                free.append((e, edge))
    pml = np.zeros(nxread * nzread, dtype=np.int64)
    if any_abs:
        pml = _internal_pml_regions(nxread, nzread,
                                    pad or int(par.get("NELEM_PML_THICKNESS", 3)), absorb)
    return SpecfemMesh(nodes=nodes, elements=elems, material=mat,
                       free_edges=np.asarray(free, dtype=np.int64).reshape(-1, 2),
                       absorbing_edges=np.asarray(absorbing, dtype=np.int64).reshape(-1, 2),
                       pml_region=pml, internal=True, top_interface=interfaces[-1],
                       parent=parent, pad_dir=pad_dir)


def _pad_grid(x, gz, mat, mult, t, absorb):
    """``t`` elements outside the mesher's grid on each absorbing side, as sweep's grid SEM
    adds its layer outside the model: columns of the grid's width, every control-node row
    carried on flat beyond the sides; below (above), rows from the grid's bottom (top) to a
    level line ``t`` times its lowest (highest) element row's mean height beyond its lowest
    (highest) point, evenly spaced along each column. Returns the control-node ``x`` and
    ``z`` (rows from the bottom), each element's material, the case's element nearest it
    (``parent``) and where it lies (``pad_dir``, see :class:`SpecfemMesh`)."""
    nz, nx = mat.shape
    nl, nr = (t if absorb["left"] else 0), (t if absorb["right"] else 0)
    nb, nt = (t if absorb["bottom"] else 0), (t if absorb["top"] else 0)
    h_bot = float(np.mean(gz[mult] - gz[0]))
    h_top = float(np.mean(gz[-1] - gz[-1 - mult]))
    h = (x[-1] - x[0]) / (len(x) - 1)                               # control-node spacing
    x = np.concatenate([x[0] - h * np.arange(mult * nl, 0, -1), x,
                        x[-1] + h * np.arange(1, mult * nr + 1)])
    gz = np.concatenate([np.repeat(gz[:, :1], mult * nl, 1), gz,
                         np.repeat(gz[:, -1:], mult * nr, 1)], 1)
    if nb:
        b = gz[0]
        k = np.arange(mult * nb, 0, -1)[:, None] / (mult * nb)
        gz = np.concatenate([b + (b.min() - nb * h_bot - b) * k, gz])
    if nt:
        top = gz[-1]
        k = np.arange(1, mult * nt + 1)[:, None] / (mult * nt)
        gz = np.concatenate([gz, top + (top.max() + nt * h_top - top) * k])
    ii, jj = np.arange(nl + nx + nr), np.arange(nb + nz + nt)
    i0, j0 = np.clip(ii - nl, 0, nx - 1), np.clip(jj - nb, 0, nz - 1)
    parent = (j0[:, None] * nx + i0[None, :]).reshape(-1)
    dx = np.where(ii < nl, -1, np.where(ii >= nl + nx, 1, 0))
    dz = np.where(jj < nb, -1, np.where(jj >= nb + nz, 1, 0))
    pad_dir = np.stack(np.broadcast_arrays(dx[None, :], dz[:, None]), -1).reshape(-1, 2)
    return x, gz, mat.reshape(-1)[parent], parent, pad_dir.astype(np.int64)


def _internal_pml_regions(nx, nz, thickness, absorb):
    """``pml_init.F90``'s flags for an internal mesh: ``thickness`` element rows or columns
    on each absorbing side (its growth by shared corners is that on this grid), X_ONLY on
    the left/right bands, Z_ONLY on the top/bottom ones, XZ where they cross; one element
    in both the left and right (or the top and bottom) bands is refused, as SPECFEM2D
    leaves it undamped."""
    i = np.tile(np.arange(nx), nz)
    j = np.repeat(np.arange(nz), nx)
    t = max(int(thickness), 1)
    band = {"left": absorb["left"] & (i < t), "right": absorb["right"] & (i >= nx - t),
            "bottom": absorb["bottom"] & (j < t), "top": absorb["top"] & (j >= nz - t)}
    x = band["left"] | band["right"]
    z = band["bottom"] | band["top"]
    if (band["left"] & band["right"]).any() or (band["bottom"] & band["top"]).any():
        raise SpecfemUnsupported("the PML bands of two opposite sides overlap "
                                 f"(NELEM_PML_THICKNESS = {thickness} on {nx} x {nz} elements)")
    return np.where(x & z, 3, np.where(x, 1, np.where(z, 2, 0))).astype(np.int64)


# ---------------------------------------------------------------------------------------- #
# external meshes (meshfem2D read_external_mesh_files.F90)
# ---------------------------------------------------------------------------------------- #
def _edge_of(elem_nodes, n1, n2, where):
    for code, (a, b) in EDGE_CORNERS.items():
        if {int(elem_nodes[a]), int(elem_nodes[b])} == {n1, n2}:
            return code
    raise ValueError(f"{where}: nodes {n1 + 1}, {n2 + 1} are not an edge of the element")


def external_mesh(par: dict, root: Path, materials: dict) -> SpecfemMesh:
    ngnod = int(par["NGNOD"])
    rel = lambda key: root / str(par[key])
    ne, rows = _records(rel("mesh_file"), ngnod)
    el = np.asarray(rows, dtype=np.int64).reshape(ne, ngnod)
    shift = int(el.min())                        # SPECFEM2D's remove_min_to_start_at_zero
    el = el - shift
    nn, rows = _records(rel("nodes_coords_file"), 2)
    nodes = np.asarray([[float(_fortran_value(t)) for t in r] for r in rows]).reshape(nn, 2)
    if el.max() >= nn:
        raise ValueError("mesh_file names a node beyond nodes_coords_file")
    _, rows = _records(rel("materials_file"), 1, count=ne)
    mat = np.asarray(rows, dtype=np.int64).reshape(ne)
    if (mat == 0).any():
        raise ValueError(f"{rel('materials_file')}: one material number (>= 1) per element")
    bad = sorted(set(mat.tolist()) - set(materials))
    if bad:
        raise ValueError(f"materials_file names material(s) {bad} not in the table")
    fluid = np.array([materials[int(m)].fluid for m in mat])

    free = []
    fpath = rel("free_surface_file")
    if fpath.exists():
        n, rows = _records(fpath, 4)
        for e, k, a, b in np.asarray(rows, dtype=np.int64).reshape(n, 4):
            e0 = e - shift
            if k != 2:
                continue            # a single point carries no weight (SPECFEM2D's note)
            if fluid[e0]:           # read_external_acoustic_surface keeps fluid elements
                free.append((e0, _edge_of(el[e0], a - shift, b - shift, str(fpath))))
    absorbing = []
    any_abs = bool(par.get("PML_BOUNDARY_CONDITIONS", False))
    apath = rel("absorbing_surface_file")
    if any_abs:
        n, rows = _records(apath, 5)
        for e, k, a, b, _side in np.asarray(rows, dtype=np.int64).reshape(n, 5):
            if k != 2:
                raise ValueError(f"{apath}: only two nodes per absorbing edge")
            e0 = e - shift
            absorbing.append((e0, _edge_of(el[e0], a - shift, b - shift, str(apath))))
    pml = np.zeros(ne, dtype=np.int64)
    if any_abs:
        n, rows = _records(rel("absorbing_cpml_file"), 2)
        rows = np.asarray(rows, dtype=np.int64).reshape(n, 2)
        if np.any((rows[:, 1] < 1) | (rows[:, 1] > 3)):
            raise ValueError("absorbing_cpml_file: a CPML flag must be 1, 2 or 3")
        pml[rows[:, 0] - 1] = rows[:, 1]          # element numbers are 1-based here
    return SpecfemMesh(nodes=nodes, elements=el, material=mat,
                       free_edges=np.asarray(free, dtype=np.int64).reshape(-1, 2),
                       absorbing_edges=np.asarray(absorbing, dtype=np.int64).reshape(-1, 2),
                       pml_region=pml, internal=False)


# ---------------------------------------------------------------------------------------- #
# SOURCE, STATIONS
# ---------------------------------------------------------------------------------------- #
def _read_sources(path: Path, nsources: int, root: Path):
    blocks, cur = [], {}
    for raw in path.read_text().splitlines():
        line = _strip(raw)
        if not line or "=" not in line:
            if line:
                raise SpecfemUnsupported(f"{path}: cannot read the line {raw!r}")
            continue
        key, val = (s.strip() for s in line.split("=", 1))
        if key not in _SOURCE_KEYS:
            raise SpecfemUnsupported(f"{path}: SOURCE parameter {key!r} is unknown to this "
                                     f"reader")
        if key == "source_surf" and cur:
            blocks.append(cur)
            cur = {}
        cur[key] = _fortran_value(val)
    if cur:
        blocks.append(cur)
    if len(blocks) != nsources:
        raise ValueError(f"{path}: {len(blocks)} source(s), NSOURCES = {nsources}")
    out = []
    for i, b in enumerate(blocks):
        st, tf = int(b.get("source_type", 1)), int(b.get("time_function_type", 1))
        if st not in _SOURCE_TYPES:
            raise SpecfemUnsupported(f"{path}: source {i + 1}: source_type {st} (only 1, a "
                                     f"force, and 2, a moment tensor)")
        if tf not in _TIME_FUNCTIONS:
            raise SpecfemUnsupported(
                f"{path}: source {i + 1}: time_function_type {tf} (read: "
                f"{', '.join(f'{k} {v}' for k, v in _TIME_FUNCTIONS.items())})")
        if float(b.get("vx", 0.0)) != 0.0 or float(b.get("vz", 0.0)) != 0.0:
            raise SpecfemUnsupported(f"{path}: source {i + 1}: a moving source (vx, vz)")
        src_file = None
        if tf == 8:
            src_file = Path(str(b["name_of_source_file"]))
            if not src_file.is_absolute():
                src_file = root / src_file
        out.append(SpecfemSource(
            x=float(b["xs"]), z=float(b["zs"]), source_type=st, time_function=tf,
            f0=float(b.get("f0", 0.0)), tshift=float(b.get("tshift", 0.0)),
            angle=float(b.get("anglesource", 0.0)), mxx=float(b.get("Mxx", 0.0)),
            mzz=float(b.get("Mzz", 0.0)), mxz=float(b.get("Mxz", 0.0)),
            factor=float(b.get("factor", 1.0)), source_file=src_file,
            surface=bool(b.get("source_surf", False))))
        if tf != 8 and not out[-1].f0 > 0.0:
            raise ValueError(f"{path}: source {i + 1}: f0 must be positive")
    return out


def _read_stations(path: Path):
    out = []
    for raw in path.read_text().splitlines():
        t = raw.split()
        if not t or t[0].startswith("#"):
            continue
        out.append(SpecfemStation(t[0], t[1], float(_fortran_value(t[2])),
                                  float(_fortran_value(t[3]))))
    return out


def _generated_stations(par: dict, mesh: SpecfemMesh):
    """meshfem2D's ``save_stations_file``: the receiver sets of the Par_file, their surface
    ones on the top interface, written with seven decimals (``f20.7``)."""
    out, k = [], 0
    nsets = int(par.get("nreceiversets", 0))
    for s in range(nsets):
        n = int(par["nrec"][s])
        x0, z0 = float(par["xdeb"][s]), float(par["zdeb"][s])
        x1, z1 = float(par["xfin"][s]), float(par["zfin"][s])
        surf = bool(par["record_at_surface_same_vertical"][s])
        if surf and not mesh.internal:
            raise SpecfemUnsupported("record_at_surface_same_vertical with an external mesh "
                                     "(SPECFEM2D refuses it too)")
        for r in range(n):
            x = x0 + r * (x1 - x0) / (n - 1) if n > 1 else x0
            z = z0 + r * (z1 - z0) / (n - 1) if n > 1 else z0
            if surf:
                z = float(interface_z(mesh.top_interface, x))
            k += 1
            out.append(SpecfemStation(f"S{k:04d}", "AA", round(x, 7), round(z, 7)))
    return out


# ---------------------------------------------------------------------------------------- #
# source time functions
# ---------------------------------------------------------------------------------------- #
def _t0_and_shifts(case: SpecfemCase):
    """``(t0, shifts)``: the run starts at ``-t0`` and source ``i``'s time function is centred
    at ``shifts[i]``. A source needs a lead of 1.2 periods ``1 / f0`` (2 for the smoothed
    Heaviside) before its centre, after its ``tshift``. The run starts at the earliest onset,
    the others moved by how much later theirs is, so a lone source is centred at 0; with
    ``USER_T0`` it starts there and every source keeps its own ``tshift``."""
    tshift = np.array([s.tshift for s in case.sources])
    lead = np.array([(2.0 if s.time_function == 5 else 1.2) * (1.0 / s.f0 if s.f0 > 0 else 0.0)
                     for s in case.sources])
    onset = lead + tshift
    t0 = float(onset.min())
    if case.user_t0 == 0.0:
        return t0, (onset - t0).tolist()
    if case.user_t0 < 0.0:
        raise ValueError("USER_T0 must not be negative")
    if t0 > case.user_t0 + tshift.min():
        raise ValueError("USER_T0 is set but too small (SPECFEM2D stops here too)")
    return case.user_t0, tshift.tolist()


def _stf(s: SpecfemSource, t: np.ndarray, nstep: int, root: Path) -> np.ndarray:
    tf, f0 = s.time_function, s.f0
    if tf == 8:
        rows = np.loadtxt(s.source_file, ndmin=2)
        if rows.shape[0] < nstep:
            raise ValueError(f"{s.source_file}: {rows.shape[0]} lines, NSTEP = {nstep}")
        return s.factor * rows[:nstep, 1]
    a = (math.pi * f0) ** 2
    if tf == 1:
        return -s.factor * (1.0 - 2.0 * a * t * t) * np.exp(-a * t * t)
    if tf == 2:
        return -s.factor * t * np.exp(-a * t * t)
    if tf in (3, 4):
        return -s.factor * (-np.exp(-a * t * t) / (2.0 * a))
    if tf == 5:
        from scipy.special import erf
        hdur = 1.0 / f0 * 5.0 / 3.0 / _SOURCE_DECAY_MIMIC_TRIANGLE
        return -s.factor * 0.5 * (1.0 + erf(t / hdur))
    raise SpecfemUnsupported(f"time_function_type {tf}")


# ---------------------------------------------------------------------------------------- #
# entry point
# ---------------------------------------------------------------------------------------- #
def read_specfem2d(path, *, stacey: str = "refuse") -> SpecfemCase:
    """Read the SPECFEM2D case in ``path``: the run directory (holding ``DATA/``), ``DATA``
    itself, or its ``Par_file``. Relative file names in the ``Par_file`` are taken from the
    run directory, as SPECFEM2D does (``interfacesfile`` from ``DATA/``).

    ``stacey`` says what to do with ``STACEY_ABSORBING_CONDITIONS = .true.``, a boundary
    sweep's SEM does not have. ``"refuse"`` raises :class:`SpecfemUnsupported`. ``"cpml"``
    runs a C-PML ``NELEM_PML_THICKNESS`` elements thick on the same sides instead. On the
    internal mesher it is grown outside the case, as sweep's grid SEM adds its layer outside
    the model: columns as wide as the case's, every row carried on flat beyond the sides, rows
    below (above) as tall as its lowest (highest) one on average, each new element the model
    of the nearest edge held constant across it; the case's own elements are SPECFEM2D's, and
    ``case.mesh.pad_dir`` marks the others. An external mesh cannot be grown: the C-PML is the
    elements its ``absorbing_cpml_file`` flags, inside the model as SPECFEM2D's own C-PML is,
    and one without that file is refused. The records then differ from SPECFEM2D's Stacey run
    by what the two boundaries reflect. ``case.par`` keeps the ``Par_file`` as read;
    ``case.stacey_as_cpml`` says the layer stands in for Stacey."""
    if stacey not in ("refuse", "cpml"):
        raise ValueError(f"stacey = {stacey!r}: 'refuse' or 'cpml'")
    p = Path(path)
    if p.is_file():
        par_path = p
    elif (p / "Par_file").is_file():
        par_path = p / "Par_file"
    else:
        par_path = p / "DATA" / "Par_file"
    if not par_path.is_file():
        raise FileNotFoundError(f"no Par_file at {path}")
    data = par_path.parent
    root = data.parent if data.name == "DATA" else data
    params, mat_lines, region_lines = _parse_par_file(par_path)
    if params.get("STACEY_ABSORBING_CONDITIONS", False) and \
            params.get("PML_BOUNDARY_CONDITIONS", False):
        raise ValueError(f"{par_path}: STACEY_ABSORBING_CONDITIONS and PML_BOUNDARY_CONDITIONS "
                         f"are both on (SPECFEM2D runs one of them)")
    stacey_as_cpml = stacey == "cpml" and bool(params.get("STACEY_ABSORBING_CONDITIONS", False))
    run = params                     # what the meshers read: the Par_file, Stacey made a C-PML
    if stacey_as_cpml:
        run = dict(params, STACEY_ABSORBING_CONDITIONS=False, PML_BOUNDARY_CONDITIONS=True)
        cpml_file = params.get("absorbing_cpml_file")
        if params.get("read_external_mesh", False) and \
                (cpml_file is None or not (root / str(cpml_file)).is_file()):
            raise SpecfemUnsupported(
                f"{par_path}: stacey='cpml' on an external mesh needs absorbing_cpml_file, the "
                f"C-PML elements with their flags, and there is none at "
                f"{root / str(cpml_file) if cpml_file is not None else '(not named)'}: the "
                f"mesher that wrote the mesh writes it")
    _check_vocabulary(run, par_path)
    for key in ("NSTEP", "DT", "NGNOD", "nbmodels"):
        if key not in params:
            raise ValueError(f"{par_path}: {key} is missing")
    ngnod = int(params["NGNOD"])
    if ngnod not in (4, 9):
        raise SpecfemUnsupported(f"{par_path}: NGNOD = {ngnod} (4 or 9)")
    materials = {}
    for tok in mat_lines:
        m = _material(tok, par_path)
        materials[m.number] = m
    model = str(params.get("MODEL", "default")).strip().lower()
    if model == "binary":
        model = "gll"                  # SPECFEM2D reads the same proc*_{rho,vp,vs}.bin files
    if model not in ("default", "gll"):
        raise SpecfemUnsupported(
            f"{par_path}: MODEL = {model!r} (read: default, gll / binary; a tomographic model "
            f"is a material of type -1 with MODEL = default, as SPECFEM2D takes it)")
    if any(m.kind == -1 for m in materials.values()):
        if model != "default":
            raise SpecfemUnsupported(f"{par_path}: a tomographic material (-1) with MODEL = "
                                     f"{model} (SPECFEM2D then reads the tomography file)")
        if sum(m.kind == -1 for m in materials.values()) > 1:
            raise SpecfemUnsupported(f"{par_path}: more than one tomographic material (-1)")
        if "TOMOGRAPHY_FILE" not in params:
            raise ValueError(f"{par_path}: a tomographic material (-1) needs TOMOGRAPHY_FILE")
        model = "tomo"
    if params.get("read_external_mesh", False):
        mesh = external_mesh(run, root, materials)
    else:
        mesh = internal_mesh(run, data, materials, region_lines,
                             pad=int(params.get("NELEM_PML_THICKNESS", 3)) if stacey_as_cpml
                             else 0)
    pml = bool(run.get("PML_BOUNDARY_CONDITIONS", False))
    if pml and not (mesh.pml_region > 0).any():
        what = ("STACEY_ABSORBING_CONDITIONS (run as a C-PML)" if stacey_as_cpml
                else "PML_BOUNDARY_CONDITIONS")
        raise ValueError(f"{par_path}: {what} is on but no element is in the layer")
    nsrc = int(params.get("NSOURCES", 1))
    sources = _read_sources(data / "SOURCE", nsrc, root)
    for s in sources:
        if s.surface:
            if not mesh.internal:
                raise SpecfemUnsupported("source_surf with an external mesh")
            s.z = float(interface_z(mesh.top_interface, s.x))
    if params.get("use_existing_STATIONS", False):
        stations = _read_stations(data / "STATIONS")
    else:
        stations = _generated_stations(params, mesh)
    st = params.get("seismotype", 1)
    seismotype = tuple(int(v) for v in str(st).replace(" ", "").split(",") if v)
    bad = [v for v in seismotype if v not in (1, 2, 4)]
    if bad:
        raise SpecfemUnsupported(f"{par_path}: seismotype {bad} (read: 1 displacement, "
                                 f"2 velocity, 4 pressure)")
    if model == "gll" and int(params.get("NPROC", 1)) != 1:
        raise SpecfemUnsupported(f"{par_path}: MODEL = gll with NPROC > 1 (one proc000000 "
                                 f"file set is read)")
    p_sv = bool(params.get("P_SV", True))
    attenuation = None
    if params.get("ATTENUATION_VISCOELASTIC", False):
        if not p_sv:
            raise SpecfemUnsupported(f"{par_path}: ATTENUATION_VISCOELASTIC with SH waves "
                                     f"(SPECFEM2D adds no attenuation to the SH stresses)")
        if model != "default":
            raise SpecfemUnsupported(f"{par_path}: ATTENUATION_VISCOELASTIC with MODEL = "
                                     f"{model}: the Q of a material table is read, not a "
                                     f"model's")
        for key in ("N_SLS", "ATTENUATION_f0_REFERENCE"):
            if key not in params:
                raise ValueError(f"{par_path}: {key} is missing (SPECFEM2D stops)")
        n_sls = int(params["N_SLS"])
        if n_sls < 1:
            raise ValueError(f"{par_path}: N_SLS = {n_sls}")
        # prepare_attenuation.f90: the first source's f0 unless it is a Dirac or a Heaviside
        f0 = (float(params["ATTENUATION_f0_REFERENCE"])
              if sources[0].time_function in (4, 5) else float(sources[0].f0))
        attenuation = SpecfemAttenuation(
            n_sls=n_sls, f0=f0,
            velocities_at_f0=bool(params.get("READ_VELOCITIES_AT_f0", False)),
            solvopt=bool(params.get("USE_SOLVOPT", False)))
        if 4 in seismotype:
            raise SpecfemUnsupported(f"{par_path}: seismotype 4 (the pressure) of an "
                                     f"attenuating solid is not read")
    if not p_sv:
        if 4 in seismotype:
            raise SpecfemUnsupported(f"{par_path}: seismotype 4 (the pressure) with SH waves")
        if any(s.source_type != 1 for s in sources):
            raise ValueError(f"{par_path}: a moment tensor with SH waves (SPECFEM2D stops)")
    case = SpecfemCase(
        root=root, par=params, nstep=int(params["NSTEP"]), dt=float(params["DT"]),
        ngnod=ngnod, model=model, materials=materials, mesh=mesh, sources=sources,
        stations=stations, pml=pml,
        pml_thickness_elements=int(params.get("NELEM_PML_THICKNESS", 3)),
        damping_factor_acoustic=float(params.get("damping_change_factor_acoustic", 0.5)),
        damping_factor_elastic=float(params.get("damping_change_factor_elastic", 1.0)),
        seismotype=seismotype, user_t0=float(params.get("USER_T0", 0.0)),
        stacey_as_cpml=stacey_as_cpml, p_sv=p_sv, attenuation=attenuation)
    if model == "tomo":
        case.tomography_file = root / str(params["TOMOGRAPHY_FILE"])
    if model == "gll":
        case.gll_files = {k: data / f"proc000000_{k}.bin" for k in ("rho", "vp", "vs")}
    return case
