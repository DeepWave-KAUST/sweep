"""Reading SPECFEM3D_GLOBE runs: the mesh databases, the run inputs and the
seismograms -- for importing its cubed-sphere mesh and for checking sweep against
it on the very same GLL points.

``DATABASES_MPI/proc{rank:06d}_reg{1,2,3}_solver_data.bin`` (``save_arrays_solver``):
Fortran sequential records ``nspec, nglob, x, y, z (nglob), ibool (125 nspec),
idoubling, ispec_is_tiso (nspec), xix .. gammaz, rho, kappav, [muv], ..., rmassz
(nglob)``, all in SPECFEM's non-dimensional units (radius 1, density / RHOAV, time
* sqrt(pi G RHOAV)). :func:`read_specfem_mesh` reads every slice of the three
regions (crust-mantle, outer core, inner core), drops the inner core's fictitious
elements (``idoubling == 11``) and merges the slices into one :class:`HexMesh` in
SI units: copies of a node in different slices -- and the two sides of the CMB and
the ICB -- become one node. Nothing here is needed to run sweep; it is the import
and the cross-check.
"""

from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass, field

import numpy as np
import torch

from ..mesh.hexn import HexMesh, hex_mesh_from_nodes, merge_coincident_points
from .constants import EARTH_R, GRAV, RHOAV

class SpecfemUnsupported(NotImplementedError):
    """A SPECFEM input that asks for something sweep does not run as SPECFEM does."""


#: SPECFEM's region codes and the inner core's fictitious-element flag
IREGION_CRUST_MANTLE, IREGION_OUTER_CORE, IREGION_INNER_CORE = 1, 2, 3
IFLAG_IN_FICTITIOUS_CUBE = 11

#: Scales from SPECFEM's non-dimensional units to SI
SCALE_T = 1.0 / np.sqrt(np.pi * GRAV * RHOAV)              # time
SCALE_V = EARTH_R / SCALE_T                                # velocity
SCALE_MODULUS = RHOAV * SCALE_V ** 2                       # kappa, mu


class _Records:
    """Fortran unformatted sequential records, read one by one."""

    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            self.buf = f.read()
        self.pos = 0

    def next(self, dtype):
        head = int(np.frombuffer(self.buf, np.int32, 1, self.pos)[0])
        data = np.frombuffer(self.buf, dtype, head // np.dtype(dtype).itemsize, self.pos + 4)
        tail = int(np.frombuffer(self.buf, np.int32, 1, self.pos + 4 + head)[0])
        if head != tail:
            raise ValueError(f"{self.path}: corrupt record at byte {self.pos}")
        self.pos += head + 8
        return data

    def done(self):
        return self.pos >= len(self.buf)


def read_solver_data(path, region: int):
    """One ``solver_data.bin`` as a dict of numpy arrays (SPECFEM units, ``ibool``
    0-based ``(nspec, 5, 5, 5)``). ``rmassz`` is the slice's own assembled mass."""
    r = _Records(path)
    nspec = int(r.next(np.int32)[0])
    nglob = int(r.next(np.int32)[0])
    real = np.float64 if _record_bytes(r) == 8 * nglob else np.float32   # fp64 build?
    out = {"nspec": nspec, "nglob": nglob}
    for k in ("x", "y", "z"):
        out[k] = r.next(real)
    out["ibool"] = r.next(np.int32)
    ngll3 = out["ibool"].size // nspec
    n = round(ngll3 ** (1 / 3))
    out["ibool"] = out["ibool"].reshape(nspec, n, n, n) - 1
    out["idoubling"] = r.next(np.int32)
    out["ispec_is_tiso"] = r.next(np.int32).astype(bool)
    for k in ("xix", "xiy", "xiz", "etax", "etay", "etaz", "gammax", "gammay", "gammaz",
              "rho", "kappav"):
        out[k] = r.next(real).reshape(nspec, n, n, n)
    if region != IREGION_OUTER_CORE:
        out["muv"] = r.next(real).reshape(nspec, n, n, n)
    rest = []
    while not r.done():
        rest.append(r.next(real))
    # the element-length records before the masses tell the anisotropy: in the
    # crust-mantle mu0 alone (isotropic), kappah muh eta + mu0 (TRANSVERSE_ISOTROPY), or
    # c11 .. c66 + mu0 (ANISOTROPIC_3D_MANTLE); in the inner core c11 c12 c13 c33 c44
    # (ANISOTROPIC_INNER_CORE) or none (save_arrays_solver.f90)
    n_el = 0
    while n_el < len(rest) and rest[n_el].size == nspec * n ** 3 and rest[n_el].size != nglob:
        n_el += 1
    el = [a.reshape(nspec, n, n, n) for a in rest[:n_el]]
    if region == IREGION_CRUST_MANTLE:
        if n_el == 4:
            out["kappah"], out["muh"], out["eta"] = el[:3]
        elif n_el == 22:
            out["cij"] = np.stack(el[:21])
        elif n_el > 1:              # 1: mu0 (0: a file written without it)
            raise NotImplementedError(f"{path}: {n_el} element records in the crust-mantle")
    elif region == IREGION_INNER_CORE:
        if n_el == 5:
            out["cij_ic"] = np.stack(el)              # c11 c12 c13 c33 c44
        elif n_el != 0:
            raise NotImplementedError(f"{path}: {n_el} element records in the inner core")
    rest = rest[n_el:]
    # the trailing records depend on the run's flags: mu0 (crust-mantle), the inner
    # core's anisotropy, then the masses -- rmassz, and in the crust-mantle with OCEANS
    # the ocean-load mass after it (rmassx / rmassy of EXACT_MASS_MATRIX_FOR_ROTATION
    # or of absorbing boundaries would come first: not read)
    glob_len = [i for i, a in enumerate(rest) if a.size == nglob]
    if len(glob_len) > 2 or (len(glob_len) == 2 and region != IREGION_CRUST_MANTLE):
        raise NotImplementedError(f"{path}: {len(glob_len)} node-length records after the "
                                  "model (rmassx/rmassy are not read)")
    out["rmassz"] = rest[glob_len[0]] if glob_len else None
    out["rmass_ocean_load"] = rest[glob_len[1]] if len(glob_len) == 2 else None
    out["extra"] = rest
    return out


def read_boundary(path, real=np.float64, ngll: int = 5):
    """A ``boundary.bin``: the top surface's elements ``ibelm_top`` (0-based) and its
    normals ``normal_top (NSPEC2D_TOP, NGLLY, NGLLX, 3)`` (``save_arrays_solver``;
    ``real`` the build's CUSTOM_REAL)."""
    r = _Records(path)
    counts = [int(r.next(np.int32)[0]) for _ in range(6)]        # xmin xmax ymin ymax bottom top
    ib = [r.next(np.int32) for _ in range(6)]
    ntop = counts[5]
    nrm = [r.next(real) for _ in range(6)]
    top = nrm[5][:3 * ngll * ngll * ntop]
    return {"ibelm_top": ib[5][:ntop] - 1, "normal_top": top.reshape(ntop, ngll, ngll, 3)}


def _record_bytes(r: _Records):
    return int(np.frombuffer(r.buf, np.int32, 1, r.pos)[0])


@dataclass
class SpecfemMesh:
    """A merged SPECFEM3D_GLOBE mesh (SI units) and SPECFEM's own arrays on it."""

    mesh: HexMesh                     # all three regions, one node numbering
    region: np.ndarray                # (E,) 1 crust-mantle, 2 outer core, 3 inner core
    idoubling: np.ndarray             # (E,)
    proc: np.ndarray                  # (E,) the slice each element came from
    ispec: np.ndarray                 # (E,) its index in that slice (0-based)
    specfem: dict = field(default_factory=dict)   # per-element SPECFEM arrays, SI

    @property
    def solid(self) -> np.ndarray:
        return self.region != IREGION_OUTER_CORE

    @property
    def fluid(self) -> np.ndarray:
        return self.region == IREGION_OUTER_CORE


def read_specfem_mesh(databases: str, *, keep_specfem_arrays: bool = True,
                      dtype: torch.dtype = torch.float64, device="cpu",
                      shape=None) -> SpecfemMesh:
    """Read and merge every ``proc*_reg{1,2,3}_solver_data.bin`` under ``databases``.

    Nodes closer than 1e-9 of the Earth radius (6 mm) are one node. The returned
    ``specfem`` dict holds SPECFEM's per-element arrays in SI (``inv_J`` from its
    ``xix..gammaz``, ``rho``, ``kappa``, ``mu``) and its slice masses assembled per
    medium (``mass_solid``, ``mass_fluid`` on the merged nodes), for checking.
    ``shape`` -- the run's :class:`~sweep.sem.globe.shape.EarthShape`
    (:func:`specfem_shape`), kept on the mesh for placing sources and stations.
    """
    files = sorted(glob.glob(os.path.join(databases, "proc*_reg[123]_solver_data.bin")))
    if not files:
        raise FileNotFoundError(f"no proc*_reg*_solver_data.bin under {databases}")
    pat = re.compile(r"proc(\d+)_reg(\d)_solver_data\.bin$")
    parts, offset = [], 0
    for path in files:
        proc, reg = map(int, pat.search(path).groups())
        d = read_solver_data(path, reg)
        keep = np.ones(d["nspec"], bool)
        if reg == IREGION_INNER_CORE:
            keep = d["idoubling"] != IFLAG_IN_FICTITIOUS_CUBE
        d.update(proc=proc, reg=reg, keep=keep, offset=offset)
        offset += d["nglob"]
        parts.append(d)

    xyz = np.concatenate([np.stack([d["x"], d["y"], d["z"]], -1) for d in parts]) * EARTH_R
    label, n_unique = merge_coincident_points(xyz, 1e-9 * EARTH_R)
    ib = np.concatenate([label[d["ibool"][d["keep"]] + d["offset"]] for d in parts])
    used, compact = np.unique(ib, return_inverse=True)
    first = np.full(n_unique, -1, dtype=np.int64)
    first[label[::-1]] = np.arange(len(label))[::-1]
    nodes_xyz = xyz[first[used]]
    ibool = compact.reshape(ib.shape)

    cat = lambda key: np.concatenate([d[key][d["keep"]] for d in parts])
    region = np.concatenate([np.full(int(d["keep"].sum()), d["reg"]) for d in parts])
    labels = {"region": region, "idoubling": cat("idoubling"),
              "proc": np.concatenate([np.full(int(d["keep"].sum()), d["proc"]) for d in parts]),
              "ispec": np.concatenate([np.nonzero(d["keep"])[0] for d in parts])}
    if shape is not None:
        labels["earth_shape"] = shape
    mesh = hex_mesh_from_nodes(ibool, nodes_xyz, dtype=dtype, device=device, labels=labels)

    specfem = {}
    if any(d.get("rmass_ocean_load") is not None for d in parts):
        # OCEANS: per crust-mantle slice its top surface and masses, for specfem_ocean_load
        slices = []
        for d in parts:
            if d["reg"] != IREGION_CRUST_MANTLE:
                continue
            b = read_boundary(os.path.join(databases, f"proc{d['proc']:06d}_reg1_boundary.bin"),
                              d["x"].dtype, d["ibool"].shape[1])
            slices.append({"offset": d["offset"], "nglob": d["nglob"], "ibool": d["ibool"],
                           "rmassz": d["rmassz"], "rmass_ocean_load": d["rmass_ocean_load"],
                           **b})
        specfem["ocean_slices"] = slices
    att = [os.path.join(databases, f"proc{d['proc']:06d}_reg{d['reg']}_attenuation.bin")
           for d in parts]
    if keep_specfem_arrays and all(os.path.exists(f) for f in att):
        # tau_e / Qmu per GLL node (SPECFEM's 3-D attenuation storage), written per
        # element as (N_SLS, ngll^3) blocks; tau_s and f_c_source are run constants
        tau_e, qmu = [], []
        for d, f in zip(parts, att):
            a = read_attenuation_bin(f, d["x"].dtype)
            n_sls = a["tau_s"].size
            te = a["tau_e"].reshape(d["nspec"], n_sls, *d["ibool"].shape[1:])
            tau_e.append(te[d["keep"]])
            qmu.append(a["Qmu"].reshape(d["ibool"].shape)[d["keep"]])
        specfem["tau_s"] = a["tau_s"]                  # as in the file (see the spec of its units)
        specfem["tau_e"] = np.concatenate(tau_e)
        specfem["Qmu"] = np.concatenate(qmu)
        specfem["f_c_source"] = a["f_c_source"]
    if keep_specfem_arrays:
        inv = np.stack([np.stack([cat(a + "x"), cat(a + "y"), cat(a + "z")], -1)
                        for a in ("xi", "eta", "gamma")], -2) / EARTH_R
        mu = np.concatenate([d["muv"][d["keep"]] if "muv" in d else
                             np.zeros_like(d["rho"][d["keep"]]) for d in parts])
        specfem.update({"inv_J": inv, "rho": cat("rho") * RHOAV,
                        "kappa": cat("kappav") * SCALE_MODULUS, "mu": mu * SCALE_MODULUS})
        if any("cij" in d or "cij_ic" in d for d in parts):
            # full anisotropy: the 21 c_ij (crust-mantle) or the inner core's hexagonal five
            # spread onto the 21 (c22 = c11, c23 = c13, c55 = c44, c66 = (c11 - c12)/2)
            def cij_of(d):
                ne = int(d["keep"].sum())
                if "cij" in d:
                    return d["cij"][:, d["keep"]], np.ones(ne, bool)
                if "cij_ic" in d:
                    c11, c12, c13, c33, c44 = d["cij_ic"][:, d["keep"]]
                    z = np.zeros_like(c11)
                    full = {(0, 0): c11, (0, 1): c12, (0, 2): c13, (1, 1): c11, (1, 2): c13,
                            (2, 2): c33, (3, 3): c44, (4, 4): c44, (5, 5): 0.5 * (c11 - c12)}
                    from .anisotropy import CIJ
                    return np.stack([full.get(ij, z) for ij in CIJ]), np.ones(ne, bool)
                shape = (21, ne) + d["rho"].shape[1:]
                return np.zeros(shape), np.zeros(ne, bool)
            got = [cij_of(d) for d in parts]
            specfem["cij"] = np.concatenate([g[0] for g in got], axis=1) * SCALE_MODULUS
            specfem["aniso"] = np.concatenate([g[1] for g in got])
        if any("kappah" in d for d in parts):
            # transverse isotropy: kappah, muh, eta (the vertical moduli are kappa, mu);
            # elements without TI values carry the isotropic ones
            def ti(key, iso):
                return np.concatenate([d[key][d["keep"]] if key in d else iso(d) for d in parts])
            specfem["kappah"] = ti("kappah", lambda d: d["kappav"][d["keep"]]) * SCALE_MODULUS
            specfem["muh"] = ti("muh", lambda d: (d["muv"] if "muv" in d else
                                                   np.zeros_like(d["rho"]))[d["keep"]]) * SCALE_MODULUS
            specfem["eta"] = ti("eta", lambda d: np.ones_like(d["rho"][d["keep"]]))
            specfem["tiso"] = np.concatenate([d["ispec_is_tiso"][d["keep"]] for d in parts])
        node_of = np.full(len(label), -1, dtype=np.int64)            # slice node -> mesh node
        node_of_unique = np.full(n_unique, -1, dtype=np.int64)
        node_of_unique[used] = np.arange(len(used))
        node_of = node_of_unique[label]
        specfem["node_of"] = node_of
        for name, regs, scale in (("mass_solid", (1, 3), RHOAV * EARTH_R ** 3),
                                  ("mass_fluid", (2,), EARTH_R / (np.pi * GRAV * RHOAV))):
            m = np.zeros(len(used))
            for d in parts:
                if d["reg"] in regs and d["rmassz"] is not None:
                    idx = node_of[d["offset"]:d["offset"] + d["nglob"]]
                    ok = idx >= 0
                    np.add.at(m, idx[ok], d["rmassz"][ok] * scale)
            specfem[name] = m
    return SpecfemMesh(mesh=mesh, region=region, idoubling=labels["idoubling"],
                       proc=labels["proc"], ispec=labels["ispec"], specfem=specfem)


def specfem_ocean_load(sm: SpecfemMesh, *, dtype: torch.dtype = torch.float64, device="cpu"):
    """SPECFEM's ocean load on its merged mesh (:class:`~sweep.sem.globe.ocean.GlobeOcean`):
    the water mass per node is its assembled ``rmass_ocean_load`` minus ``rmassz``; the
    normal is ``prepare_oceans``' -- in each slice the ``normal_top`` of the first top
    element (in ``ibelm_top`` order) holding the node, and at a node several slices share
    the sum of theirs over its norm rounded to single precision, as there."""
    from .ocean import GlobeOcean
    if "ocean_slices" not in sm.specfem:
        raise ValueError("no ocean load in this run (OCEANS was off)")
    node_of = sm.specfem["node_of"]
    ng = sm.mesh.n_global
    water = np.zeros(ng)
    nsum = np.zeros((ng, 3))
    first = np.zeros((ng, 3))
    valence = np.zeros(ng, np.int64)
    on_top = np.zeros(ng, bool)
    scale = RHOAV * EARTH_R ** 3
    for sl in sm.specfem["ocean_slices"]:
        nmap = node_of[sl["offset"]:sl["offset"] + sl["nglob"]]
        if (nmap < 0).any():
            raise ValueError("a crust-mantle node missing from the merged mesh")
        valence[nmap] += 1                                # assemble_MPI_scalar(valence = 1)
        np.add.at(water, nmap, (sl["rmass_ocean_load"] - sl["rmassz"]) * scale)
        top = sl["ibool"][sl["ibelm_top"], -1]            # (ntop, j, i) at k = NGLLZ
        g, at = np.unique(top.reshape(-1), return_index=True)   # each node's first top face
        nrm = sl["normal_top"].reshape(-1, 3)[at]
        np.add.at(nsum, nmap[g], nrm)
        first[nmap[g]] = nrm
        on_top[nmap[g]] = True
    nodes = np.nonzero(on_top)[0]
    # prepare_oceans declares the norm a default (single-precision) real
    norm = np.sqrt((nsum[nodes] ** 2).sum(1)).astype(np.float32).astype(np.float64)
    normal = np.where((valence[nodes] > 1)[:, None], nsum[nodes] / norm[:, None], first[nodes])
    T = lambda a, dt=dtype: torch.as_tensor(a, dtype=dt, device=device)
    return GlobeOcean(nodes=T(nodes, torch.long), normal=T(normal), water=T(water[nodes]))


#: the outer core's densities at the CMB and the ICB SPECFEM couples with, per reference
#: 1-D model (``get_model_parameters.F90``, v8.1), and whether its literal is a default real
#: (float32-rounded) or a double; a reference model without its own pair (SEA1D, PREM2) keeps PREM's
_RHO_OC = {"prem": (9903.4384, 12166.5888, True), "1dref": (9903.48, 12166.35, True),
           "iasp91": (9900.2379, 12168.6383, True), "ak135f": (9914.5000, 12139.1000, True),
           "1066a": (9917.4500, 12160.6500, True), "ccrem": (9913.1, 12147.8, False)}


def specfem_interface_rho(model: str):
    """``(rho_cmb, rho_icb)`` (kg/m³) SPECFEM3D_GLOBE couples the outer core with for a
    Par_file ``MODEL``: its reference 1-D model's -- 1D_REF for the s362ani family, IASP91's
    for IASP91 and JP1D (jp3d), AK135F's, 1066A's, CCREM's; PREM's otherwise, SEA1D (the
    sea99 models) included, which sets no pair of its own."""
    key = _reference_model(model)
    key = "prem" if key == "sea1d" else key           # SEA1D sets no pair of its own
    cmb, icb, single = _RHO_OC[key]
    return tuple(float(np.float32(v)) if single else float(v) for v in (cmb, icb))


#: the CMB and ICB radii (m) of SPECFEM's reference 1-D models (get_model_parameters.F90, v8.1)
_R_CORE = {"prem": (3480000.0, 1221500.0), "1dref": (3479958.0, 1221491.0),
           "iasp91": (3482000.0, 1217000.0), "ak135f": (3479500.0, 1217500.0),
           "1066a": (3484300.0, 1229480.0), "sea1d": (3485700.0, 1217100.0),
           "ccrem": (6371000.0 - 2891000.0, 6371000.0 - 5153500.0)}


def _reference_model(model: str) -> str:
    m = model.lower()
    for suffix in ("_aic", "_acm"):
        m = m[:-4] if m.endswith(suffix) else m
    for suffix, _ in _CRUST_SUFFIXES:              # a crust suffix leaves the reference model alone
        if m.endswith(suffix):
            m = m[:-len(suffix)]
            break
    if m == "s362ani_prem":                         # the s362ani mantle on PREM (no reference model of its own)
        return "prem"
    if m.startswith("s362") or m.startswith("s29ea") or m in ("1d_ref", "1d_ref_iso"):
        return "1dref"
    if "iasp91" in m or m in ("1d_jp3d", "jp3d1994"):
        return "iasp91"          # JP1D has IASP91's core
    if "ak135" in m:
        return "ak135f"
    if "1066a" in m:
        return "1066a"
    if "ccrem" in m:
        return "ccrem"
    if "sea99" in m:
        return "sea1d"
    return "prem"


def specfem_interface_radii(model: str):
    """``(r_cmb, r_icb)`` (m) of the reference 1-D model of a Par_file ``MODEL``: where
    SPECFEM3D_GLOBE's mesh puts the core boundaries, and the radii its gravity reads ``g`` at
    and clamps the fluid's ``−g/vp²`` around (``GlobeSEM3D.build(interface_radii=)``)."""
    return _R_CORE[_reference_model(model)]


# models whose case in get_model_parameters.F90 (v8.1) sets ONE_CRUST = .true.
_ONE_CRUST_MODELS = frozenset({
    "1d_case65tay_3d_crust", "1d_mars_3d_crust", "1d_sohl_3d_crust", "1d_sohl_b_3d_crust",
    "3d_anisotropic", "3d_attenuation", "full_sh", "gapp2", "glad_bkmns", "gll", "gll_azi",
    "gll_iso", "gll_mars", "gll_mars_case65tay_3d_crust", "gll_qmu", "gll_tiso", "heterogen",
    "jp3d1994", "mars_1d_3d_crust", "mars_full_sh", "mars_sh_model", "moon_full_sh", "ppm",
    "s20rts", "s20rts_paper", "s29ea", "s362ani", "s362ani_3dq", "s362ani_azi", "s362ani_prem",
    "s362iso", "s362iso_3dq", "s362wmani", "s40rts", "s40rts_paper", "sea99", "sea99_jp3d1994",
    "sgloberani_aniso", "sgloberani_iso", "spiral", "transversely_isotropic_prem2_plus_3d",
    "transversely_isotropic_prem2_plus_3d_crust_1.0", "transversely_isotropic_prem2_plus_3d_crust_2.0",
    "transversely_isotropic_prem_plus_3d", "transversely_isotropic_prem_plus_3d_crust_1.0",
    "transversely_isotropic_prem_plus_3d_crust_2.0"})
_CRUST_SUFFIXES = (("_onecrust", -1), ("_1dcrust", -2), ("_crustmaps", 1), ("_crust1.0", 1),
                   ("_crust2.0", 1), ("_epcrust", 1), ("_eucrust", 1), ("_crustsh", 1),
                   ("_sglobecrust", 1), ("_crustspiral", 1), ("_crustshmars", 1))


def specfem_one_crust(model: str, *, suppress_crustal_mesh: bool = False) -> bool:
    """SPECFEM3D_GLOBE's ``ONE_CRUST`` for a Par_file ``MODEL`` (``get_model_parameters``):
    on for every model with a 3-D crust and for a ``_onecrust`` suffix, off for 1-D models,
    a ``_1dcrust`` suffix and ``SUPPRESS_CRUSTAL_MESH``. With it SPECFEM's PREM density
    gives the lower crust the upper crust's value in its gravity and ellipticity profiles
    (:class:`~sweep.sem.globe.shape.EarthShape` ``one_crust``)."""
    root = model.strip().lower()
    for end in ("_aic", "_acm"):
        if len(root) > len(end) and root.endswith(end):
            root = root[:-len(end)]
    impose = 0
    for end, flag in _CRUST_SUFFIXES:
        if len(root) > len(end) and root.endswith(end):
            impose, root = flag, root[:-len(end)]
    one = root in _ONE_CRUST_MODELS
    if impose < 0:
        one = impose == -1
    elif impose > 0:
        one = True
    return one and not suppress_crustal_mesh


def specfem_shape(run_dir: str):
    """The :class:`~sweep.sem.globe.shape.EarthShape` of a SPECFEM run (its Par_file's
    ``ELLIPTICITY`` and ``TOPOGRAPHY``; the topography from its ETOPO4 file; ``one_crust``
    from its ``MODEL``, :func:`specfem_one_crust`). The ellipticity is sweep's own ``ε(r)``
    (:func:`~sweep.sem.globe.shape.ellipticity`), not the profile SPECFEM moved the mesh's
    nodes with (flattening 1/301.53 against 1/301.77): the stations and sources placed on
    this shape are up to 11 m lower than SPECFEM's at the poles and 6 m higher at the equator."""
    from .shape import EarthShape, read_topography
    par = read_par_file(os.path.join(run_dir, "DATA", "Par_file"))
    on = lambda k: par.get(k, ".false.").lower().startswith(".t")
    topo = None
    if on("TOPOGRAPHY") or on("OCEANS"):
        path = os.path.join(run_dir, "DATA", "topo_bathy", "topo_bathy_etopo4_smoothed_window_7.bin")
        topo = read_topography(path, resolution=4.0)
    one = specfem_one_crust(par.get("MODEL", ""), suppress_crustal_mesh=on("SUPPRESS_CRUSTAL_MESH"))
    return EarthShape(ellipticity=on("ELLIPTICITY"), topography=topo if on("TOPOGRAPHY") else None,
                      one_crust=one)


def specfem_attenuation(sm: SpecfemMesh, *, memory: bool, dtype: torch.dtype = torch.float64,
                        device=None):
    """The solid's :class:`~sweep.sem.globe.attenuation.GlobeAttenuation` from the run's
    ``attenuation.bin`` files (read by :func:`read_specfem_mesh`): SPECFEM's ``tau_s``,
    per-node ``tau_e`` and ``Q_mu``, and band centre, in the solid sub-mesh's order.
    ``memory`` -- not the run's ``PARTIAL_PHYS_DISPERSION_ONLY``."""
    from .attenuation import GlobeAttenuation
    s = sm.specfem
    if "tau_e" not in s:
        raise ValueError("this mesh was read without attenuation.bin files")
    solid = sm.solid
    device = sm.mesh.x_e.device if device is None else device
    return GlobeAttenuation.from_arrays(s["tau_s"], np.moveaxis(s["tau_e"][solid], 1, 0),
                                        s["Qmu"][solid], float(s["f_c_source"]), memory=memory,
                                        dtype=dtype, device=device)


def specfem_transverse(sm: SpecfemMesh) -> dict:
    """The ``transverse=`` argument of :meth:`GlobeSEM3D.build` from a TI run's files:
    SPECFEM's ``ispec_is_tiso`` elements (it flags every element above 220 km, the
    crust too) and its ``kappah``, ``muh``, ``eta`` (SI)."""
    s = sm.specfem
    if "tiso" not in s:
        raise ValueError("this mesh has no transverse isotropy (or was read without its arrays)")
    t = lambda a: torch.as_tensor(a, dtype=sm.mesh.x_e.dtype, device=sm.mesh.x_e.device)
    return {"elements": s["tiso"], "kappah": t(s["kappah"]), "muh": t(s["muh"]), "eta": t(s["eta"])}


# --------------------------------------------------------------------------- #
# Run inputs and outputs
# --------------------------------------------------------------------------- #
def read_par_file(path) -> dict:
    """``Par_file`` as ``{key: str value}`` (comments dropped)."""
    out = {}
    for line in open(path):
        line = line.split("#", 1)[0].strip()
        if "=" in line:
            k, v = (s.strip() for s in line.split("=", 1))
            out[k] = v
    return out


def read_solver_output(path) -> dict:
    """What ``OUTPUT_FILES/output_solver.txt`` reports that a comparison needs:
    ``NSTEP``, ``t0`` (the run starts at ``-t0``), per source the slice, the element
    (0-based) and ``(xi, eta, gamma)`` it was located at, the attenuation flags, and the
    ``stability`` lines (step, max displacement norm, max deviatoric strain). (Its ``time step``
    line is printed in single precision; take ``DT`` from the seismograms.)"""
    txt = open(path).read()
    num = r"([-+0-9.EeDd]+)"
    f = lambda g: float(g.replace("D", "E"))
    out = {}
    m = re.search(r"number of time steps:\s*(\d+)", txt)
    if m:
        out["NSTEP"] = int(m.group(1))
    m = re.search(r"start time\s*:\s*" + num, txt)
    if m:
        out["t0"] = -f(m.group(1))
    out["attenuation"] = "incorporating attenuation" in txt
    m = re.search(r"partial attenuation, physical dispersion only:\s*([TF])", txt)
    out["partial_phys_dispersion_only"] = bool(m) and m.group(1) == "T"
    # check_stability at the top of step `it`: the state at the end of step it-1, i.e.
    # displacement u^{it-2} and deviatoric strain e(u^{it-2}) of the crust/mantle
    out["stability"] = [
        {"it": int(it), "max_u": f(u), "max_strain": f(e) if e else None}
        for it, u, e in re.findall(
            r"Time step #\s*(\d+).*?Max norm displacement vector U in solid in all slices"
            r"[^=]*=\s*" + num + r"(?:(?:(?!Time step #).)*?Max of strain, epsilondev_crust_mantle"
            r"\s*=\s*" + num + r")?", txt, re.S)]
    out["sources"] = [
        {"slice": int(a), "ispec": int(b) - 1, "loc": (f(x), f(y), f(z))}
        for a, b, x, y, z in re.findall(
            r"source located in slice\s+(\d+)\s+in element\s+(\d+).*?"
            r"xi coordinate of source in that element:\s*" + num + r".*?"
            r"eta coordinate of source in that element:\s*" + num + r".*?"
            r"gamma coordinate of source in that element:\s*" + num, txt, re.S)]
    return out


def read_seismograms(output_files, network_station=None):
    """``{"NET.STA": (time (nt,), data (nt, 3) [N, E, Z] metres)}`` from SPECFEM's
    ``*.sem.ascii`` files (``NET.STA.<band>{N,E,Z}.sem.ascii``)."""
    files = glob.glob(os.path.join(output_files, "*.sem.ascii"))
    pat = re.compile(r"([^/.]+)\.([^/.]+)\.(\w\w)([NEZ])\.sem\.ascii$")
    by = {}
    for f in files:
        m = pat.search(f)
        if not m:
            continue
        key = f"{m.group(1)}.{m.group(2)}"
        if network_station is not None and key not in network_station:
            continue
        by.setdefault(key, {})[m.group(4)] = f
    out = {}
    for key, comp in by.items():
        if set(comp) != {"N", "E", "Z"}:
            continue
        cols = [np.loadtxt(comp[c]) for c in "NEZ"]
        out[key] = (cols[0][:, 0], np.stack([c[:, 1] for c in cols], -1))
    return out


# --------------------------------------------------------------------------- #
# SPECFEM's point location, for a like-for-like comparison
# --------------------------------------------------------------------------- #
def _q2(t):
    return (np.stack([0.5 * t * (t - 1.0), 1.0 - t * t, 0.5 * t * (t + 1.0)], -1),
            np.stack([t - 0.5, -2.0 * t, t + 0.5], -1))


def _anchor_map(ctrl, loc):
    """Position and Jacobian ``J[d, m]`` of the 27-anchor Q2 map at ``loc (ξ, η, γ)``."""
    (px, dpx), (pe, dpe), (pg, dpg) = (_q2(np.asarray(v, dtype=np.float64)) for v in loc)
    pos = np.einsum("k,j,i,kjid->d", pg, pe, px, ctrl)
    J = np.stack([np.einsum("k,j,i,kjid->d", pg, pe, dpx, ctrl),
                  np.einsum("k,j,i,kjid->d", pg, dpe, px, ctrl),
                  np.einsum("k,j,i,kjid->d", dpg, pe, px, ctrl)], -1)
    return pos, J


def specfem_locate(sm: SpecfemMesh, xyz, *, region: int = IREGION_CRUST_MANTLE,
                   tie_m: float = 1e-6):
    """``(elem (P,), loc (P, 3))`` where SPECFEM3D_GLOBE locates points ``xyz (P, 3)``
    (m) for a mesh of at most 100 elements per chunk side: in each slice the element
    of the nearest inner GLL point, five Newton steps on its 27-anchor Q2 map from
    that point with the local coordinates clamped to ±1.1 after each -- so a point
    near an element face can be taken in the neighbour and *extrapolated* -- and the
    slice whose answer lands closest. The five-step budget and the clamp are SPECFEM's
    settings, kept because they decide which element takes a point near a face; the
    iteration is sweep's. ``elem`` indexes ``sm.mesh``. Points that need SPECFEM's
    neighbour search (some |ξ| > 1.099) are refused.

    A point on a slice boundary is reached by two or more slices to rounding (1e-9 m),
    one holding it and the others extrapolating past a face, and SPECFEM records in
    whichever its arithmetic puts a few 1e-10 m closer -- a choice nothing can
    reproduce. Among the slices within ``tie_m`` (m) of the closest, this takes the one
    that extrapolates least (the smallest ``max |ξ, η, γ|``, then the lowest rank); the
    two candidates' polynomials differ at the point by the inter-element jump, about
    1e-4 of the record on a NEX = 64 mesh."""
    from scipy.spatial import cKDTree
    mesh = sm.mesh
    n = mesh.ngll
    xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    X = torch.stack([mesh.x_e, mesh.y_e, mesh.z_e], -1).detach().cpu().double().numpy()
    ctrl_all = mesh.control_xyz.detach().cpu().double().numpy()
    nodes = mesh.xi.detach().cpu().double().numpy()
    inner = X[:, 1:n - 1, 1:n - 1, 1:n - 1]                     # (E, n-2, n-2, n-2, 3)
    cands = [[] for _ in range(len(xyz))]                      # (dist, rank, elem, loc) per slice
    for proc in np.unique(sm.proc):
        elems = np.flatnonzero((sm.proc == proc) & (sm.region == region))
        if elems.size == 0:
            continue
        pts = inner[elems].reshape(-1, 3)
        _, idx = cKDTree(pts).query(xyz)
        m3 = (n - 2) ** 3
        for p, ix in enumerate(idx):
            e = int(elems[ix // m3])
            k, j, i = np.unravel_index(ix % m3, (n - 2,) * 3)
            loc = np.array([nodes[i + 1], nodes[j + 1], nodes[k + 1]])
            ctrl = ctrl_all[e]
            for _ in range(5):
                pos, J = _anchor_map(ctrl, loc)
                step = np.linalg.solve(J, xyz[p] - pos)
                size = np.sqrt((step ** 2).sum())
                if size > 1.0:                 # more than an element away: a unit step
                    step = step / size
                loc = np.clip(loc + step, -1.10, 1.10)
            pos, _ = _anchor_map(ctrl, loc)
            dist = float(np.sqrt(((xyz[p] - pos) ** 2).sum()))
            cands[p].append((dist, int(proc), e, loc.copy()))
    best = []
    for c in cands:
        dmin = min(x[0] for x in c)
        best.append(min((x for x in c if x[0] <= dmin + tie_m),
                        key=lambda x: (float(np.abs(x[3]).max()), x[1])))
    elem = np.array([b[2] for b in best])
    loc = np.stack([b[3] for b in best])
    if (np.abs(loc) > 1.099).any():
        raise NotImplementedError("a point needs SPECFEM's neighbour search (|xi| > 1.099)")
    return elem, loc


def read_attenuation_bin(path, real=np.float64):
    """One ``proc*_reg*_attenuation.bin`` (``save_arrays_solver`` with ATTENUATION):
    ``dict(tau_s (N_SLS,), tau_e (flat), Qmu (flat), f_c_source)`` in SPECFEM's units,
    the per-node arrays as written (reshape with the slice's ``nspec``). ``real``: the
    build's CUSTOM_REAL, in which ``tau_e`` and ``Qmu`` are written; ``tau_s`` and
    ``f_c_source`` are double precision in either build (their size cannot tell the
    build)."""
    r = _Records(path)
    out = {"tau_s": r.next(np.float64).copy(), "tau_e": r.next(real).copy(),
           "Qmu": r.next(real).copy()}
    out["f_c_source"] = float(r.next(np.float64)[0])
    return out
