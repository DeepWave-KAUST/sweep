"""The small SPECFEM2D cases ``test_sem_specfem_import.py`` reads with
``sweep.sem.io.read_specfem2d`` and checks against SPECFEM2D's own seismograms. Every input
file is written here.

* ``internal``: SPECFEM2D's mesher (``NGNOD = 9``), 16 x 12 elements of 250 m between four
  interfaces: a solid under topography, a fluid layer with a solid block in it, a solid below;
  the fluid's top interface is given up to x = 3600 m of the 4000 m. A force at 30 degrees in
  the upper solid and a pressure source in the fluid, no absorbing layer (both codes then
  solve the same problem, the edge echoes included), displacement and pressure at a surface
  line and a vertical line through the fluid.
* ``external``: a mesh given as files (``NGNOD = 4``) of 16 x 12 elements whose inner nodes
  are moved by up to 20 % of an element and whose corner lists start at a random corner, two
  solids (a disk in a background), a moment tensor with all three components, C-PML elements
  flagged on the left, right and bottom, stations read from ``STATIONS``; displacement and
  velocity.
* ``external_free``: that mesh, model and source with no absorbing layer (every edge free).
* ``tomo``: the ``internal`` case with its lowest layer a tomographic material (SPECFEM2D's
  ``-1`` line, ``MODEL = default``) read from a 13 x 16 point file that covers x <= 3000 m of
  the 4000 m wide model (SPECFEM2D holds the values beyond its edge).
* ``stacey``: the ``internal`` case with Stacey edges on the left, right and bottom,
  stations off the element edges. ``read_specfem2d(..., stacey='cpml')`` grows it by three
  elements of C-PML on those sides. Notebook 64 runs it.
* ``sh`` and ``sh_free``: SH waves (``P_SV = .false.``) on the ``external`` mesh and model,
  with and without its C-PML, a force (its angle, 30 degrees, is not read for SH); the
  displacement and velocity BXY.
* ``visco`` and ``visco_free``: the ``external`` mesh and model attenuating
  (``ATTENUATION_VISCOELASTIC``, three mechanisms; the background Qkappa 40, Qmu 25, the disk
  Qkappa 9999, Qmu 15), with and without its C-PML, a force at 30 degrees of f0 8 Hz, which
  SPECFEM2D takes as the reference frequency over ``ATTENUATION_f0_REFERENCE``; ``visco_free``
  reads the velocities at that frequency (``READ_VELOCITIES_AT_f0``), ``visco`` as unrelaxed.
* ``stacey_bigbox``: the ``stacey`` case grown by 12 elements (3000 m at the sides) as
  ``stacey='cpml'`` grows it, written as an external mesh with no absorbing edges, so that no
  echo comes back within its 2 s; its ``specfem_ref.npz`` goes to the ``stacey`` case as
  ``bigbox_ref.npz``, the echo-free records its C-PML is held to.

    python make_specfem_import_cases.py make <out> [case ...]
    (run xmeshfem2D and xspecfem2D in each case directory of <out>)
    python make_specfem_import_cases.py collect <out> [case ...]

``collect`` keeps every fifth sample of the seismograms in ``<case>/specfem_ref.npz``, from
SPECFEM2D's second (its sample ``n + 1`` is sweep's sample ``n``), so that reference sample
``k`` is sweep's sample ``5 k``. The double-precision SPECFEM2D 8.1.0 build
gives the stored references.
"""
import shutil
import sys
from pathlib import Path

import numpy as np

KEEP = 5                    # every KEEP-th sample of the seismograms is kept
CASES = ("internal", "external", "external_free", "tomo", "stacey", "sh", "sh_free",
         "visco", "visco_free")

# ---- Par_file: SPECFEM2D stops when one of these is missing ------------------------------- #
RUN = {"title": "a test case of the SPECFEM2D reader", "SIMULATION_TYPE": 1, "NPROC": 1,
       "P_SV": True, "time_stepping_scheme": 1, "USER_T0": 0.0, "PARTITIONING_TYPE": 3,
       "MODEL": "default", "SAVE_MODEL": "default", "TOMOGRAPHY_FILE": "none"}
RECORDS = {"save_ASCII_seismograms": True, "NTSTEP_BETWEEN_OUTPUT_SAMPLE": 1,
           "NTSTEP_BETWEEN_OUTPUT_SEISMOS": 100000}
ABSORBING = {"PML_BOUNDARY_CONDITIONS": False, "STACEY_ABSORBING_CONDITIONS": False,
             "NELEM_PML_THICKNESS": 3, "K_MIN_PML": 1.0, "K_MAX_PML": 1.0,
             "damping_change_factor_acoustic": 0.5, "damping_change_factor_elastic": 1.0}
ATTENUATION = {"ATTENUATION_VISCOELASTIC": False, "N_SLS": 3, "ATTENUATION_f0_REFERENCE": 5.0,
               "READ_VELOCITIES_AT_f0": False, "USE_SOLVOPT": False}
# what the cases leave off, and the numbers that go with it
OFF = """AXISYM SAVE_FORWARD GPU_MODE ATTENUATION_VISCOACOUSTIC ATTENUATION_PORO_FLUID_PART
    UNDO_ATTENUATION_AND_OR_PML NO_BACKWARD_RECONSTRUCTION force_normal_to_surface
    initialfield add_Bielak_conditions_bottom add_Bielak_conditions_right
    add_Bielak_conditions_top add_Bielak_conditions_left ACOUSTIC_FORCING
    write_moving_sources_database USE_TRICK_FOR_BETTER_PRESSURE save_binary_seismograms_single
    save_binary_seismograms_double SU_FORMAT save_ASCII_kernels APPROXIMATE_HESS_KL
    ROTATE_PML_ACTIVATE PML_PARAMETER_ADJUSTMENT ADD_PERIODIC_CONDITIONS output_grid_Gnuplot
    output_grid_ASCII OUTPUT_ENERGY COMPUTE_INTEGRATED_ENERGY_FIELD output_color_image
    USE_CONSTANT_MAX_AMPLITUDE DRAW_SOURCES_AND_RECEIVERS DRAW_WATER_IN_BLUE
    USE_SNAPSHOT_NUMBER_IN_FILENAME output_postscript_snapshot meshvect modelvect boundvect
    interpol US_LETTER output_wavefield_dumps use_binary_for_wavefield_dumps
    BROADCAST_SAME_MESH_AND_MODEL""".split()
UNUSED = {"NOISE_TOMOGRAPHY": 0, "noise_source_time_function_type": 0,
          "setup_with_binary_database": 0, "Q0_poroelastic": 1.0, "freq0_poroelastic": 1.0,
          "NT_DUMP_ATTENUATION": 100, "anglerec": 0.0, "NTSTEP_BETWEEN_COMPUTE_KERNELS": 1,
          "ROTATE_PML_ANGLE": 0.0, "PERIODIC_HORIZ_DIST": 1.0, "NTSTEP_BETWEEN_OUTPUT_INFO": 100,
          "NTSTEP_BETWEEN_OUTPUT_ENERGY": 100, "NTSTEP_BETWEEN_OUTPUT_IMAGES": 100000,
          "cutsnaps": 1.0, "imagetype_JPEG": 1, "factor_subsample_image": 1.0,
          "CONSTANT_MAX_AMPLITUDE_TO_USE": 1.0, "POWER_DISPLAY_COLOR": 1.0,
          "imagetype_postscript": 1, "pointsdisp": 2, "subsamp_postscript": 1,
          "sizemax_arrows": 1.0, "imagetype_wavefield_dumps": 1, "NUMBER_OF_SIMULTANEOUS_RUNS": 1}
# with read_external_mesh, in place of the mesher's
MESH_FILES = {"read_external_mesh": True, "mesh_file": "MESH/mesh",
              "nodes_coords_file": "MESH/nodes", "materials_file": "MESH/materials",
              "free_surface_file": "MESH/free", "absorbing_surface_file": "MESH/absorbing",
              "absorbing_cpml_file": "MESH/cpml", "axial_elements_file": "none",
              "acoustic_forcing_surface_file": "none", "tangential_detection_curve_file": "none"}


def entry(key, value):
    if isinstance(value, bool):
        value = ".true." if value else ".false."
    return f"{key:<32}= {value}"


def write_par(path, params, materials, regions=(), receiver_sets=()):
    """A ``Par_file``: the defaults above under ``params``, the material table, the mesher's
    regions and the receiver sets ``(nrec, xdeb, zdeb, xfin, zfin, at the surface)`` after the
    counts that announce them (SPECFEM2D reads the sets from the ``rec_normal_to_surface``
    line on)."""
    par = {**RUN, **RECORDS, **ABSORBING, **ATTENUATION, **UNUSED, **dict.fromkeys(OFF, False),
           "nreceiversets": len(receiver_sets) or 1, **params}
    rows = ["# written by make_specfem_import_cases.py"]
    rows += [entry(k, v) for k, v in par.items()] + [entry("rec_normal_to_surface", False)]
    for s in receiver_sets or [(1, 0.0, 0.0, 0.0, 0.0, False)]:
        rows += [entry(k, v) for k, v in zip(
            ("nrec", "xdeb", "zdeb", "xfin", "zfin", "record_at_surface_same_vertical"), s)]
    rows += [entry("nbmodels", len(materials)), *materials]
    if regions:
        rows += [entry("nbregions", len(regions)), *regions]
    path.write_text("\n".join(rows) + "\n")


def write_sources(path, *sources):
    """``SOURCE``: a block per source, a force down (angle 0) by default."""
    base = {"source_surf": False, "xs": 0.0, "zs": 0.0, "source_type": 1,
            "time_function_type": 1, "name_of_source_file": "none", "burst_band_width": 0.0,
            "f0": 1.0, "tshift": 0.0, "anglesource": 0.0, "Mxx": 0.0, "Mzz": 0.0, "Mxz": 0.0,
            "factor": "1.d10", "vx": 0.0, "vz": 0.0}
    path.write_text("".join(entry(k, v) + "\n" for s in sources for k, v in {**base, **s}.items()))


# ---- the mesher's cases ------------------------------------------------------------------- #
# z (m, up) of each interface at its points, bottom to top
INTERFACES = (
    ((0, 0), (4000, 0)),
    ((0, 1060), (700, 1000), (1300, 1090), (2100, 1210), (2800, 1150), (3400, 1040), (4200, 1010)),
    ((0, 1950), (600, 1990), (1200, 2080), (1700, 2040), (2300, 1930), (3000, 1890), (3600, 1960)),
    ((0, 3020), (500, 3060), (900, 3180), (1400, 3290), (2000, 3210), (2600, 3070), (3100, 3000),
     (3700, 3050), (4300, 3120)))
LAYER_ROWS = (4, 4, 4)
# number, type, rho, vp, vs, 0 0, Qkappa Qmu, 0 0 0 0 0 0: below, fluid, above, the fluid's block
LOWER = "1 1 2650.d0 3300.d0 1900.d0 0 0 9999 9999 0 0 0 0 0 0"
LAYERS = [LOWER,
          "2 1 1050.d0 2100.d0 0 0 0 9999 9999 0 0 0 0 0 0",
          "3 1 2150.d0 2600.d0 1400.d0 0 0 9999 9999 0 0 0 0 0 0",
          "4 1 2250.d0 2400.d0 1200.d0 0 0 9999 9999 0 0 0 0 0 0"]
REGIONS = ["1 16  1  4 1", "1 16  5  8 2", "1 16  9 12 3", "12 14 5  8 4"]
SURFACE_LINE, WELL = (6, 310.0, 0.0, 3710.0, 0.0, True), (6, 1840.0, 2900.0, 1840.0, 100.0, False)
LAYERED = {"NSTEP": 500, "DT": "4.d-3", "NGNOD": 9, "seismotype": "1,4", "NSOURCES": 2,
           "use_existing_STATIONS": False}


def make_internal(out, name="internal", lower=LOWER, stations=(SURFACE_LINE, WELL), **params):
    d = out / name / "DATA"
    d.mkdir(parents=True)
    mesher = {"read_external_mesh": False, "interfacesfile": "interfaces.dat", "xmin": "0.d0",
              "xmax": "4000.d0", "nx": 16, "absorbbottom": True, "absorbright": True,
              "absorbtop": False, "absorbleft": True}
    write_par(d / "Par_file", {**LAYERED, **mesher, **params}, [lower] + LAYERS[1:], REGIONS,
              stations)
    rows = [str(len(INTERFACES))]
    for pts in INTERFACES:
        rows += [str(len(pts))] + [f"{x} {z}" for x, z in pts]
    (d / "interfaces.dat").write_text("\n".join(rows + [str(n) for n in LAYER_ROWS]) + "\n")
    write_sources(d / "SOURCE",
                  {"xs": 2390.0, "zs": 2540.0, "f0": 3.0, "anglesource": 30.0},
                  {"xs": 1370.0, "zs": 1520.0, "f0": 3.0, "tshift": 0.05})


def make_tomo(out):
    """The internal case, its lowest layer (material 1) read from a tomography file."""
    make_internal(out, "tomo", lower="1 -1 0 0 1 0 0 0 0 0 0 0 0 0 0",          # A = 1: a solid
                  TOMOGRAPHY_FILE="./DATA/tomo.xyz")
    x, z = np.arange(0.0, 3001.0, 250.0), np.arange(0.0, 1501.0, 100.0)
    X, Z = np.meshgrid(x, z)
    vp = 3000 + 0.15 * X - 0.25 * Z + 120 * np.sin(X / 400.0) * np.cos(Z / 300.0)
    vs, rho = vp / 1.75, 2400 + 0.1 * vp
    rows = [f"{X[j, i]} {Z[j, i]} {vp[j, i]:.6f} {vs[j, i]:.6f} {rho[j, i]:.6f}"
            for j in range(len(z)) for i in range(len(x))]
    (out / "tomo" / "DATA" / "tomo.xyz").write_text(
        "# a test tomography: x z vp vs rho, x fastest\n"
        f"{x[0]} {z[0]} {x[-1]} {z[-1]}\n250. 100.\n{len(x)} {len(z)}\n"
        f"{vp.min()} {vp.max()} {vs.min()} {vs.max()} {rho.min()} {rho.max()}\n"
        + "\n".join(rows) + "\n")


def make_stacey(out, name="stacey", **params):
    """The internal case with Stacey edges on the left, right and bottom, its stations off
    the element edges."""
    make_internal(out, name, stations=((6, 1010.0, 0.0, 2990.0, 0.0, True),
                                       (6, 1840.0, 2900.0, 1840.0, 1000.0, False)),
                  STACEY_ABSORBING_CONDITIONS=True, **params)


def write_mesh(d, nodes, elements, materials, free, absorbing=(), cpml=()):
    """SPECFEM2D's mesh files in ``d / "MESH"``; ``free`` ``(element, a, b)`` and ``absorbing``
    ``(element, a, b, side)`` edges and ``cpml`` ``(element, flag)``, numbered from 1."""
    (d / "MESH").mkdir()
    np.savetxt(d / "MESH" / "nodes", nodes, fmt="%.10f", header=str(len(nodes)), comments="")
    np.savetxt(d / "MESH" / "mesh", elements, fmt="%d", header=str(len(elements)), comments="")
    np.savetxt(d / "MESH" / "materials", materials, fmt="%d")
    for name, rows in (("free", [(e, 2, a, b) for e, a, b in free]),
                       ("absorbing", [(e, 2, a, b, s) for e, a, b, s in absorbing]),
                       ("cpml", cpml)):
        (d / "MESH" / name).write_text(f"{len(rows)}\n" + "".join(
            " ".join(map(str, r)) + "\n" for r in rows))


def write_stations(path, xz, digits=7):
    path.write_text("".join(f"S{k + 1:04d} AA {x:.{digits}f} {z:.{digits}f} 0.0 0.0\n"
                            for k, (x, z) in enumerate(xz)))


def make_stacey_bigbox(out, npad=12):
    """The ``stacey`` case grown by ``npad`` elements on its Stacey sides as
    ``read_specfem2d(..., stacey='cpml')`` grows it (rows carried on flat beyond the sides,
    rows as tall as the lowest below it, each new element the material of the nearest), as an
    external mesh with no absorbing edges and the case's stations in a ``STATIONS`` file."""
    from sweep.sem.io import read_specfem2d
    from sweep.sem.io.specfem import EDGE_CORNERS
    d = out / "stacey_bigbox"
    make_stacey(out, d.name, NELEM_PML_THICKNESS=npad)
    case = read_specfem2d(d, stacey="cpml")
    m = case.mesh
    write_mesh(d, m.nodes, m.elements + 1, m.material,
               [(e + 1, *(m.elements[e][list(EDGE_CORNERS[k])] + 1)) for e, k in m.free_edges])
    write_par(d / "DATA" / "Par_file", {**LAYERED, **MESH_FILES, "use_existing_STATIONS": True},
              LAYERS)
    write_stations(d / "DATA" / "STATIONS", [(s.x, s.z) for s in case.stations], digits=12)


# ---- the external mesh's cases ------------------------------------------------------------ #
def external_mesh(seed=0):
    """Nodes (n, 2) z up, corner lists (E, 4) counter-clockwise from a random corner, and the
    element grid (row, column) of each element."""
    rng = np.random.default_rng(seed)
    nx, nz, L, H = 16, 12, 2000.0, 1500.0
    h = L / nx
    xs, zs = np.meshgrid(np.linspace(0.0, L, nx + 1), np.linspace(0.0, H, nz + 1))
    inner = (xs > 0) & (xs < L) & (zs > 0) & (zs < H)
    xs = xs + np.where(inner, rng.uniform(-0.2, 0.2, xs.shape) * h, 0.0)
    zs = zs + np.where(inner, rng.uniform(-0.2, 0.2, zs.shape) * h, 0.0)
    nodes = np.stack([xs.ravel(), zs.ravel()], 1)
    nid = np.arange((nx + 1) * (nz + 1)).reshape(nz + 1, nx + 1)
    elems, rc = [], []
    for r in range(nz):
        for c in range(nx):
            q = [nid[r, c], nid[r, c + 1], nid[r + 1, c + 1], nid[r + 1, c]]
            elems.append(np.roll(q, -int(rng.integers(4))))
            rc.append((r, c))
    return nodes, np.array(elems), np.array(rc), (nx, nz)



SOLIDS = ["1 1 2400.d0 3000.d0 1700.d0 0 0 9999 9999 0 0 0 0 0 0",
          "2 1 2100.d0 2500.d0 1300.d0 0 0 9999 9999 0 0 0 0 0 0"]
MOMENT = {"source_type": 2, "Mxx": 1.0, "Mzz": 0.5, "Mxz": 0.3}
FORCE = {"anglesource": 30.0}


def make_external(out, name="external", pml=True, source=MOMENT, materials=SOLIDS, **params):
    d = out / name
    (d / "DATA").mkdir(parents=True)
    nodes, elems, rc, (nx, nz) = external_mesh()
    cen = nodes[elems].mean(1)
    disk = np.hypot(cen[:, 0] - 1100.0, cen[:, 1] - 700.0) < 300.0
    # the top row's top edges are free, the other outer edges absorbing (1 bottom, 2 right,
    # 4 left): an edge is the element's two corners on that side
    free, absorbing = [], []
    for e, q in enumerate(elems):
        z, x = nodes[q, 1], nodes[q, 0]
        for side, mask in ((3, np.isclose(z, 1500.0)), (1, np.isclose(z, 0.0)),
                           (2, np.isclose(x, 2000.0)), (4, np.isclose(x, 0.0))):
            if mask.sum() == 2:
                a, b = q[mask] + 1
                if side == 3:
                    free.append((e + 1, a, b))
                else:
                    absorbing.append((e + 1, a, b, side))
    xb = (rc[:, 1] < 2) | (rc[:, 1] >= nx - 2)
    zb = rc[:, 0] < 2
    flag = np.where(xb & zb, 3, np.where(xb, 1, np.where(zb, 2, 0)))
    write_mesh(d, nodes, elems + 1, np.where(disk, 2, 1), free, absorbing,
               [(e + 1, f) for e, f in enumerate(flag) if f])
    write_par(d / "DATA" / "Par_file",
              {"NSTEP": 800 if pml else 600, "DT": "1.d-3", "NGNOD": 4, "seismotype": "1,2",
               "NSOURCES": 1, "use_existing_STATIONS": True, "PML_BOUNDARY_CONDITIONS": pml,
               **MESH_FILES, **params}, materials)
    write_sources(d / "DATA" / "SOURCE", {"xs": 1010.0, "zs": 830.0, "f0": 8.0, **source})
    write_stations(d / "DATA" / "STATIONS",
                   [(530.0, 1490.0), (800.0, 1200.0), (1500.0, 1100.0), (1300.0, 400.0),
                    (700.0, 600.0), (1010.0, 1300.0), (1150.0, 800.0), (1850.0, 900.0)])


def make_sh(out, name="sh", pml=True):
    """The external case's mesh and model with SH waves and a force."""
    make_external(out, name, pml, FORCE, P_SV=False)


def make_visco(out, name="visco", pml=True):
    """The external case's mesh and model attenuating, with a force."""
    q = [SOLIDS[0].replace("9999 9999", "40 25"), SOLIDS[1].replace("9999 9999", "9999 15")]
    make_external(out, name, pml, FORCE, q, ATTENUATION_VISCOELASTIC=True,
                  READ_VELOCITIES_AT_f0=not pml)


MAKERS = {"internal": make_internal, "tomo": make_tomo, "stacey": make_stacey,
          "stacey_bigbox": make_stacey_bigbox, "external": make_external,
          "external_free": lambda out: make_external(out, "external_free", pml=False),
          "sh": make_sh, "sh_free": lambda out: make_sh(out, "sh_free", pml=False),
          "visco": make_visco, "visco_free": lambda out: make_visco(out, "visco_free", pml=False)}


def collect(out, cases=CASES):
    for case in cases:
        o = Path(out) / case / "OUTPUT_FILES"
        refs = {}
        for f in sorted(o.glob("AA.S*.sem*")):
            _, sta, comp, ext = f.name.split(".")
            # sweep's names: displacement BXX_d / BXZ_d (BXY_d), velocity BXX / BXZ (BXY),
            # pressure PRE
            name = comp + {"semd": "_d", "semv": "", "semp": ""}[ext]
            refs.setdefault(name, {})[sta] = np.loadtxt(f)[:, 1]
        stations = sorted(next(iter(refs.values())))
        # SPECFEM2D's sample n + 1 is sweep's sample n (t + dt): reference sample k is
        # sweep's sample KEEP * k
        arrays = {comp: np.stack([v[s] for s in stations], 1)[1::KEEP]
                  for comp, v in refs.items()}
        np.savez_compressed(Path(out) / case / "specfem_ref.npz", keep=KEEP,
                            stations=np.array(stations), **arrays)
        print(case, {k: v.shape for k, v in arrays.items()})



if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("make", "collect"):
        raise SystemExit(__doc__)
    where, cases = Path(sys.argv[2]), sys.argv[3:] or CASES
    if sys.argv[1] == "collect":
        collect(where, cases)
    else:
        for c in cases:
            shutil.rmtree(where / c, ignore_errors=True)
            MAKERS[c](where)
