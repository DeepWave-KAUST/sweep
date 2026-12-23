"""SPECFEM2D cases read as they are (``sweep.sem.io.read_specfem2d`` -> ``to_sweep`` ->
``PropSEM.from_mesh``) against SPECFEM2D's own seismograms, and what the reader refuses.

The cases and their references are in ``specfem_compare/import_cases``
(``specfem_compare/make_specfem_import_cases.py`` writes them; the double-precision SPECFEM2D
8.1.0 ran them). Reference sample ``k`` is sweep's sample ``5 k``.
"""
import dataclasses
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from sweep.propagator.options import Ckpt, Full
from sweep.sem import PropSEM
from sweep.sem.basis.quad9 import q2_basis_at
from sweep.sem.io import SpecfemUnsupported, read_specfem2d
from sweep.sem.io.specfem_sweep import locate_stations

CASES = Path(__file__).parent / "specfem_compare" / "import_cases"
EAGER = dict(impl="eager", dtype=torch.float64, device="cpu",
             eager_options={"use_compile": False})


def _errors(path, **kw):
    """Per record, per station: max |sweep - SPECFEM2D| / max |SPECFEM2D| over the trace."""
    case = read_specfem2d(path)
    run = case.to_sweep()
    ref = np.load(Path(path) / "specfem_ref.npz")
    keep = int(ref["keep"])
    _, ours = run.seismograms(**(kw or EAGER))
    err = {}
    for name in run.record_names:
        b = ref[name]
        a = np.asarray(ours[name])[::keep][:len(b)]
        err[name] = np.abs(a - b).max(0) / np.abs(b).max(0)
    return case, run, err


def test_internal_mesh_with_topography_and_a_fluid_layer_is_specfem2ds():
    # SPECFEM2D's mesher (NGNOD 9, curved interfaces), a fluid layer between solids, a force
    # at 30 degrees and a pressure source, no absorbing layer: the whole records
    case, run, err = _errors(CASES / "internal")
    assert run.equation.__name__ == "AcousticElasticSEM2D" and case.ngnod == 9
    assert set(err) == {"BXX_d", "BXZ_d", "PRE"}
    for name, e in err.items():
        assert e.max() < 1e-11, (name, e)


def test_a_tomographic_material_is_specfem2ds():
    # the lowest layer from a tomography file that ends 1000 m before the model does
    case, run, err = _errors(CASES / "tomo")
    assert case.model == "tomo"
    vp = run.models[0]
    assert float(vp.max() - vp.min()) > 500.0              # the file's values, not one value
    for name, e in err.items():
        assert e.max() < 1e-11, (name, e)


def test_an_external_mesh_turned_every_way_is_specfem2ds():
    # NGNOD 4, inner nodes moved, corner lists from a random corner, a moment tensor with all
    # three components. sweep takes the exact inverse Jacobian at the source, SPECFEM2D the
    # interpolation of its GLL values (compute_arrays_source.f90): 5e-6 on these elements (its
    # interpolation in sweep gives 1e-13)
    case, run, err = _errors(CASES / "external_free")
    assert case.ngnod == 4 and not run.mesh.upright
    for name, e in err.items():
        assert e.max() < 2e-5, (name, e)


def test_an_external_mesh_with_cpml_flags_is_specfem2ds():
    # the flags of absorbing_cpml_file; the two C-PMLs part after the first echo (5e-5 at the
    # interior stations, 3e-4 in the layer, S0008)
    case, run, err = _errors(CASES / "external")
    assert int((run.pml.region > 0).sum()) == 72
    for name, e in err.items():
        assert e[:7].max() < 2e-4 and e[7] < 1e-3, (name, e)


def test_sh_waves_on_an_external_mesh_are_specfem2ds():
    # P_SV = .false. on the external mesh, every edge free: a force along y (SPECFEM2D reads no
    # angle for SH; 30 degrees here) and BXY, the whole records
    case, run, err = _errors(CASES / "sh_free")
    assert run.equation.__name__ == "ElasticSHSEM2DDeformed" and not case.p_sv
    assert set(err) == {"BXY_d", "BXY"}
    for name, e in err.items():
        assert e.max() < 1e-12, (name, e)


def test_sh_waves_with_cpml_flags_are_close_to_specfem2ds():
    # the SH layer is the potential form's C-PML (its memories at the nodes), SPECFEM2D's the
    # SH branch of its elastic one (per element), damped for the largest vp: the records part
    # as the waves reach the layer, 2.7e-3 at the interior stations, 1.4e-2 at S0008 in it.
    # The same three-element layer on the stacey case made solid sits 1.5e-4 from SPECFEM2D's
    # (the nodal form; the default is the element one, below)
    case, run, err = _errors(CASES / "sh", equation_options={"cpml_form": "nodal"}, **EAGER)
    assert run.pml.vp_max_solid == 3000.0
    for name, e in err.items():
        assert e[:7].max() < 5e-3 and e[7] < 3e-2, (name, e)


def test_sh_waves_with_the_element_forms_cpml_are_closer_to_specfem2ds():
    # cpml_form="element" keeps the layer's flux memories per element, as SPECFEM2D does:
    # 1.2e-3 at the interior stations against the nodal form's 2.3e-3 (1.3e-2 at S0008 in
    # the layer, as before). The rest is common to both forms: the layer's outer memories
    # and their time sampling. On SPECFEM2D's Tape (2007) example, 12 km elements and a
    # 3-element layer, the element form is SPECFEM2D's to 9e-5, the nodal one to 3.6e-3.
    _, _, err = _errors(CASES / "sh", equation_options={"cpml_form": "element"}, **EAGER)
    for name, e in err.items():
        assert e[:7].max() < 2.5e-3 and e[7] < 3e-2, (name, e)
    assert err["BXY_d"][:7].max() < 1.5e-3, err["BXY_d"]


def test_the_cpml_step_divides_by_the_lumped_mass_where_the_material_changes():
    # the potential form's C-PML step (SH's) multiplies by kappa at a node over the geometric
    # mass, the plain step divides by the lumped mass: where two materials meet on an element
    # edge kappa there is the harmonic mean that makes the two the same, so the C-PML run is the
    # plain one inside the model (one element's kappa parted the records from 7e-12 of the
    # peak before any wave reached the layer)
    from sweep.sem.equations.elastic_sh2d import ElasticSHSEM2DDeformed
    run = read_specfem2d(CASES / "sh_free").to_sweep()
    mesh = run.mesh
    eq = ElasticSHSEM2DDeformed.build(mesh, *run.models)
    k_e = (eq.rho_e * eq.vp_e * eq.vp_e).reshape(-1)          # the potential form's kappa
    ib = mesh.ibool.reshape(-1)
    lo = torch.full((mesh.n_global,), float("inf"), dtype=k_e.dtype).scatter_reduce(
        0, ib, k_e, reduce="amin")
    hi = torch.zeros(mesh.n_global, dtype=k_e.dtype).scatter_reduce(0, ib, k_e, reduce="amax")
    mixed = hi > lo * (1 + 1e-12)
    assert int(mixed.sum()) > 20
    assert torch.allclose(eq.kappa_node * eq._inv_M_geo, eq._inv_M, rtol=1e-13, atol=0)
    assert torch.allclose(eq.kappa_node[~mixed], hi[~mixed], rtol=1e-14, atol=0)
    assert bool((eq.kappa_node[mixed] < hi[mixed]).all() & (eq.kappa_node[mixed] > lo[mixed]).all())


def test_attenuation_on_an_external_mesh_is_specfem2ds():
    # ATTENUATION_VISCOELASTIC, three mechanisms, Qkappa / Qmu 40 / 25 and 9999 / 15 in the disk
    # (a bulk Q of 9999, fitted as SPECFEM2D fits it), the reference frequency the source's
    # 8 Hz (SPECFEM2D's for a Ricker, not ATTENUATION_f0_REFERENCE), the velocities read at
    # it, every edge free: the whole records
    case, run, err = _errors(CASES / "visco_free")
    assert run.equation.__name__ == "ViscoElasticSEM2DDeformed"
    assert run.equation_options == {"f_ref": 8.0, "n_sls": 3, "velocities": "real_modulus",
                                    "fit": "linear"}
    for name, e in err.items():
        assert e.max() < 1e-12, (name, e)


def test_attenuation_with_cpml_flags_is_specfem2ds():
    # an attenuating C-PML: SPECFEM2D's expands the relaxation and the stretching in partial
    # fractions, sweep relaxes the stretched strains: 3e-5 at the interior stations, 2.7e-4 at
    # S0008 in the layer
    case, run, err = _errors(CASES / "visco")
    assert run.equation_options["velocities"] == "unrelaxed"
    for name, e in err.items():
        assert e[:7].max() < 1e-4 and e[7] < 1e-3, (name, e)


def _copy(tmp_path, name):
    shutil.copytree(CASES / name, tmp_path / name)
    return tmp_path / name


@pytest.mark.parametrize("name", ["internal", "external"])
def test_a_station_is_read_in_the_element_it_lies_in(name):
    # the neighbour across a side reaches a station within 1 % of it to rounding: the station
    # is read in its own element, and one on the side in the first of the two, whatever the last
    # digits of its coordinates are
    mesh = read_specfem2d(CASES / name).to_sweep().mesh
    ctrl, corners = mesh.control_xy.double(), mesh.ibool[:, [0, 0, -1, -1], [0, -1, 0, -1]]
    # (eta, xi) near and on each side, and the two corners (of the four above) that end it
    sides = [((-1.0, 0.3), (0, 1)), ((1.0, -0.6), (2, 3)), ((0.3, -1.0), (0, 2)),
             ((-0.6, 1.0), (1, 3))]
    for e in range(0, len(ctrl), 7):
        for (eta, xi), ends in sides:
            def at(f):              # the side scaled in by f
                a = eta * (f if abs(eta) == 1 else 1)
                b = xi * (f if abs(xi) == 1 else 1)
                h = [q2_basis_at(torch.tensor([v], dtype=torch.float64))[0] for v in (a, b)]
                return (a, b), torch.einsum("i,j,ijk->k", *h, ctrl[e]).numpy()
            local, inside = at(0.993)
            st = locate_stations(mesh, [inside])
            assert st.elem[0] == e
            np.testing.assert_allclose((st.eta[0], st.xi[0]), local, atol=1e-9)
            pair = [int(c) for c in corners[e, list(ends)]]
            own = [k for k in range(len(ctrl)) if set(pair) <= set(corners[k].tolist())]
            _, on = at(1.0)
            near = [on, np.nextafter(on, np.inf), np.nextafter(on, -np.inf)]
            assert locate_stations(mesh, near).elem.tolist() == [min(own)] * 3


def test_the_corner_a_list_starts_at_does_not_change_the_records(tmp_path):
    d = _copy(tmp_path, "external_free")
    case = read_specfem2d(d)
    case.nstep = 200
    _, a = case.to_sweep().seismograms(**EAGER)
    # every element's corners from its lowest-left one (still counter-clockwise)
    nodes = np.loadtxt(d / "MESH" / "nodes", skiprows=1)
    el = np.loadtxt(d / "MESH" / "mesh", skiprows=1, dtype=int)
    start = np.argmin((nodes[el - 1] @ np.array([1.0, 1.0 + 1e-6])), axis=1)
    el = np.stack([np.roll(q, -k) for q, k in zip(el, start)])
    np.savetxt(d / "MESH" / "mesh", el, fmt="%d", header=str(len(el)), comments="")
    case = read_specfem2d(d)
    case.nstep = 200
    _, b = case.to_sweep().seismograms(**EAGER)
    for name in a:
        x, y = np.asarray(a[name]), np.asarray(b[name])
        assert np.abs(x - y).max() <= 1e-12 * np.abs(x).max(), name


def test_the_mesh_files_are_read_line_by_line_as_meshfem2d_reads_them(tmp_path):
    # meshfem2D reads a count, then each row from a new line: what follows a count or a row on
    # its line is not read (SPECFEM2D's fluid_solid_external_mesh writes "nelem ngnod", its
    # salt dome a marker after one absorbing edge), and a row may run over two lines
    d = _copy(tmp_path, "external")
    a = read_specfem2d(d).mesh
    mesh = (d / "MESH" / "mesh").read_text().splitlines()
    mesh[0] += " 4"
    mesh[1] = mesh[1].replace(" ", "\n", 1)
    (d / "MESH" / "mesh").write_text("\n".join(mesh) + "\n")
    absorbing = (d / "MESH" / "absorbing").read_text().splitlines()
    absorbing[1] += " 999999999999999999999999"
    (d / "MESH" / "absorbing").write_text("\n".join(absorbing) + "\n")
    b = read_specfem2d(d).mesh
    for f in ("nodes", "elements", "material", "free_edges", "absorbing_edges", "pml_region"):
        assert np.array_equal(getattr(a, f), getattr(b, f)), f


def _edit(path, key, value):
    import re
    p = path / "DATA" / "Par_file"
    text = p.read_text()
    pat = re.compile(rf"^({re.escape(key)}\s*=\s*)(\S+)", re.M)
    p.write_text(pat.sub(lambda m: m.group(1) + value, text, count=1) if pat.search(text)
                 else text + f"{key} = {value}\n")


@pytest.mark.parametrize("key, value, match", [
    ("STACEY_ABSORBING_CONDITIONS", ".true.", "Stacey"),
    ("ATTENUATION_VISCOACOUSTIC", ".true.", "ATTENUATION_VISCOACOUSTIC"),
    ("MODEL", "tomo", "MODEL"),
    ("NGNOD", "8", "NGNOD"),
    ("seismotype", "3", "seismotype"),
    ("A_SWITCH_OF_A_NEWER_SPECFEM2D", "1", "unknown"),
])
def test_what_the_reader_does_not_reproduce_is_refused(tmp_path, key, value, match):
    d = _copy(tmp_path, "internal")
    _edit(d, key, value)
    with pytest.raises(SpecfemUnsupported, match=match):
        read_specfem2d(d)


@pytest.mark.parametrize("key", ["P_SV", "ATTENUATION_VISCOELASTIC"])
def test_sh_waves_or_attenuation_with_a_fluid_are_refused(tmp_path, key):
    d = _copy(tmp_path, "internal")
    _edit(d, key, ".false." if key == "P_SV" else ".true.")
    _edit(d, "seismotype", "1")
    with pytest.raises(SpecfemUnsupported, match="fluid elements"):
        read_specfem2d(d).to_sweep()


@pytest.mark.parametrize("case, edits, err, match", [
    ("sh_free", {"ATTENUATION_VISCOELASTIC": ".true."}, SpecfemUnsupported, "with SH waves"),
    ("sh_free", {"seismotype": "1,4"}, SpecfemUnsupported, "pressure"),
    ("visco_free", {"seismotype": "1,4"}, SpecfemUnsupported, "pressure"),
    ("visco_free", {"MODEL": "gll"}, SpecfemUnsupported, "MODEL"),
    ("visco_free", {"f0_attenuation": "5."}, ValueError, "ATTENUATION_f0_REFERENCE"),
])
def test_what_sh_and_attenuation_do_not_reproduce_is_refused(tmp_path, case, edits, err, match):
    d = _copy(tmp_path, case)
    for k, v in edits.items():
        _edit(d, k, v)
    with pytest.raises(err, match=match):
        read_specfem2d(d)


def test_a_moment_tensor_with_sh_waves_is_refused(tmp_path):
    d = _copy(tmp_path, "sh_free")
    src = d / "DATA" / "SOURCE"
    src.write_text(src.read_text().replace("source_type                     = 1",
                                           "source_type                     = 2", 1))
    with pytest.raises(ValueError, match="moment tensor with SH"):
        read_specfem2d(d)


def test_one_quality_factor_at_9999_in_a_cpml_element_is_refused(tmp_path):
    # SPECFEM2D runs its elastic C-PML in an element where either Q is 9999 (and attenuates
    # inside the model with the other): sweep's layer would attenuate
    d = _copy(tmp_path, "visco")
    p = d / "DATA" / "Par_file"
    p.write_text(p.read_text().replace("1 1 2400.d0 3000.d0 1700.d0 0 0 40 25",
                                       "1 1 2400.d0 3000.d0 1700.d0 0 0 9999 25"))
    with pytest.raises(SpecfemUnsupported, match="one of Qkappa, Qmu = 9999"):
        read_specfem2d(d).to_sweep()


def test_stacey_on_an_external_mesh_read_as_a_cpml_is_its_cpml_elements(tmp_path):
    # an external mesh cannot be grown: the C-PML is the elements its absorbing_cpml_file
    # flags, as with PML_BOUNDARY_CONDITIONS
    name = "external"
    a, b = _copy(tmp_path / "stacey", name), _copy(tmp_path / "pml", name)
    _edit(a, "STACEY_ABSORBING_CONDITIONS", ".true.")
    _edit(a, "PML_BOUNDARY_CONDITIONS", ".false.")
    _edit(b, "STACEY_ABSORBING_CONDITIONS", ".false.")
    _edit(b, "PML_BOUNDARY_CONDITIONS", ".true.")
    ca, cb = read_specfem2d(a, stacey="cpml"), read_specfem2d(b)
    assert ca.stacey_as_cpml and not cb.stacey_as_cpml
    assert ca.par["STACEY_ABSORBING_CONDITIONS"] and not ca.par["PML_BOUNDARY_CONDITIONS"]
    assert ca.pml and (ca.mesh.pml_region > 0).any()
    for f in ("pml", "pml_thickness_elements", "damping_factor_acoustic",
              "damping_factor_elastic"):
        assert getattr(ca, f) == getattr(cb, f), f
    for f in ("nodes", "elements", "material", "free_edges", "absorbing_edges", "pml_region"):
        assert np.array_equal(getattr(ca.mesh, f), getattr(cb.mesh, f)), f


def test_stacey_on_the_internal_mesher_adds_a_cpml_outside_the_model(tmp_path):
    # NELEM_PML_THICKNESS elements on each Stacey side (left, right, bottom): the case's
    # elements as they are, the rows carried on flat beyond the sides, rows as tall as the
    # lowest below it, each new element the material of the nearest of the case's; the new
    # elements are the C-PML and their outer edges its wall
    a, b = _copy(tmp_path / "a", "stacey"), _copy(tmp_path / "b", "stacey")
    _edit(b, "STACEY_ABSORBING_CONDITIONS", ".false.")
    ca, cb = read_specfem2d(a, stacey="cpml"), read_specfem2d(b)
    ma, mb = ca.mesh, cb.mesh
    t, nx = ca.pml_thickness_elements, int(ca.par["nx"])
    nz = len(mb.elements) // nx
    NX, NZ = nx + 2 * t, nz + t
    assert t == 3 and ca.pml and ca.stacey_as_cpml and len(ma.elements) == NX * NZ
    i, j = np.tile(np.arange(NX), NZ), np.repeat(np.arange(NZ), NX)
    inside = (i >= t) & (i < t + nx) & (j >= t)
    nearest = np.clip(j - t, 0, nz - 1) * nx + np.clip(i - t, 0, nx - 1)
    assert np.array_equal(ma.nodes[ma.elements[inside]], mb.nodes[mb.elements])
    assert np.array_equal(ma.material, mb.material[nearest])
    assert np.array_equal(ma.parent, nearest)
    xs, zs = (i < t) | (i >= t + nx), j < t
    assert np.array_equal(ma.pml_region, np.where(xs & zs, 3, np.where(xs, 1, np.where(zs, 2, 0))))
    assert np.array_equal(ma.pad_dir, np.stack([np.where(i < t, -1, np.where(xs, 1, 0)),
                                                np.where(zs, -1, 0)], 1))
    g = ma.nodes.reshape(2 * NZ + 1, 2 * NX + 1, 2)                 # control nodes, z up
    gb = mb.nodes.reshape(2 * nz + 1, 2 * nx + 1, 2)
    assert np.allclose(np.diff(g[..., 0], axis=1), gb[0, 1, 0] - gb[0, 0, 0])
    assert np.array_equal(g[2 * t:, :2 * t, 1], np.repeat(gb[:, :1, 1], 2 * t, 1))
    assert np.array_equal(g[2 * t:, -2 * t:, 1], np.repeat(gb[:, -1:, 1], 2 * t, 1))
    hb = np.mean(gb[2, :, 1] - gb[0, :, 1])
    assert np.allclose(g[:2 * t + 1, :, 1], gb[0, 0, 1] - hb * np.arange(t, -0.5, -0.5)[:, None])
    wall = ({(e, 1) for e in range(NX)} | {(k * NX, 4) for k in range(NZ)}
            | {(k * NX + NX - 1, 2) for k in range(NZ)})
    assert {tuple(e) for e in ma.absorbing_edges.tolist()} == wall
    top = {(int(e), int(k)) for e, k in mb.free_edges if k == 3}      # a fluid's top
    assert {(int(e), int(k)) for e, k in ma.free_edges} == \
        {((NZ - 1) * NX + t + e % nx, k) for e, k in top}


def test_the_cpml_grown_outside_a_stacey_case_is_close_to_an_echo_free_run():
    # bigbox_ref.npz: SPECFEM2D's run of the case grown by 12 elements the same way (3000 m at
    # the sides),
    # no absorbing edges, no echo within its 2 s; the three elements of C-PML stacey='cpml'
    # grows give it to 9.1e-4 of each station's peak (SPECFEM2D's Stacey run: 9.0e-2; the
    # C-PML in the case's own three outer elements: 1.7e-1)
    run = read_specfem2d(CASES / "stacey", stacey="cpml").to_sweep()
    ref = np.load(CASES / "stacey" / "bigbox_ref.npz")
    keep = int(ref["keep"])
    _, ours = run.seismograms(**EAGER)
    for name in run.record_names:
        b = ref[name]
        a = np.asarray(ours[name])[::keep][:len(b)]
        assert (np.abs(a - b).max(0) / np.abs(b).max(0)).max() < 3e-3, name


def test_a_gll_model_is_carried_on_from_the_edge_into_the_layer_outside(tmp_path):
    # MODEL = gll gives the case's elements; the added layer's take the nearest edge's
    # values, constant across them: on vp linear in x and z in the solids (the fluid's,
    # with its pressure source, as it is), vp at the point clamped to the case's box
    a, b = _copy(tmp_path / "a", "stacey"), _copy(tmp_path / "b", "stacey")
    _edit(b, "STACEY_ABSORBING_CONDITIONS", ".false.")
    plain = read_specfem2d(b).to_sweep()
    X = plain.mesh.x_e.numpy() + plain.origin[0]
    Z = plain.origin[1] - plain.mesh.z_e.numpy()
    vp = lambda x, z, run: np.where(run.models[1].numpy() > 0, 2600.0 + 0.1 * x + 0.05 * z,
                                    run.models[0].numpy())
    vals = {"vp": vp(X, Z, plain), "vs": plain.models[1].numpy(),
            "rho": plain.models[2].numpy()}
    for k, v in vals.items():                       # (ispec, j up, i), a Fortran record
        body = np.ascontiguousarray(v[:, ::-1, :], dtype=np.float64).tobytes()
        n = np.array([len(body)], dtype=np.int32).tobytes()
        (a / "DATA" / f"proc000000_{k}.bin").write_bytes(n + body + n)
    default = read_specfem2d(a, stacey="cpml").to_sweep()
    _edit(a, "MODEL", "gll")
    run = read_specfem2d(a, stacey="cpml").to_sweep()
    x = run.mesh.x_e.numpy() + run.origin[0]
    z = run.origin[1] - run.mesh.z_e.numpy()
    assert x.min() < X.min() and x.max() > X.max() and z.min() < Z.min()
    xc, zc = np.clip(x, X.min(), X.max()), np.maximum(z, Z.min())
    assert np.allclose(run.models[0].numpy(), vp(xc, zc, default), rtol=0, atol=1e-9)
    inside = (run.case.mesh.pad_dir == 0).all(1)
    assert np.array_equal(run.models[1].numpy()[inside], vals["vs"])


def test_stacey_as_a_cpml_needs_the_cpml_elements_of_an_external_mesh(tmp_path):
    d = _copy(tmp_path, "external")
    _edit(d, "STACEY_ABSORBING_CONDITIONS", ".true.")
    _edit(d, "PML_BOUNDARY_CONDITIONS", ".false.")
    (d / "MESH" / "cpml").unlink()
    with pytest.raises(SpecfemUnsupported, match="absorbing_cpml_file"):
        read_specfem2d(d, stacey="cpml")


def test_stacey_with_the_cpml_or_an_unknown_stacey_choice_raises(tmp_path):
    d = _copy(tmp_path, "external")
    with pytest.raises(ValueError, match="'refuse' or 'cpml'"):
        read_specfem2d(d, stacey="pml")
    _edit(d, "STACEY_ABSORBING_CONDITIONS", ".true.")      # with its PML_BOUNDARY_CONDITIONS
    for choice in ("refuse", "cpml"):
        with pytest.raises(ValueError, match="both on"):
            read_specfem2d(d, stacey=choice)


def test_a_moment_tensor_in_a_fluid_solid_model_is_refused(tmp_path):
    d = _copy(tmp_path, "internal")
    src = (d / "DATA" / "SOURCE").read_text()
    (d / "DATA" / "SOURCE").write_text(src.replace("source_type                     = 1",
                                                   "source_type                     = 2", 1))
    with pytest.raises(SpecfemUnsupported, match="moment tensor"):
        read_specfem2d(d).to_sweep()


def test_a_tomography_that_contradicts_its_material_line_is_refused(tmp_path):
    d = _copy(tmp_path, "tomo")
    p = d / "DATA" / "Par_file"
    p.write_text(p.read_text().replace("1 -1 0 0 1 0", "1 -1 0 0 0 0"))   # declared a fluid
    with pytest.raises(ValueError, match="declared fluid"):
        read_specfem2d(d).to_sweep()


def test_a_fluid_tomographic_material_has_a_pressure_free_top(tmp_path):
    # a tomographic material declared fluid (A = 0) on the top layer, as SPECFEM2D's
    # tomographic_ocean_model has it: its top edges are pressure-free like an isotropic fluid's
    d = _copy(tmp_path, "tomo")
    p = d / "DATA" / "Par_file"
    p.write_text(p.read_text().replace("1 -1 0 0 1 0", "1 -1 0 0 0 0")
                 .replace("1 16  1  4 1", "1 16  1  4 3").replace("1 16  9 12 3", "1 16  9 12 1"))
    t = d / "DATA" / "tomo.xyz"
    lines = t.read_text().splitlines()
    head = 1 + next(i for i, ln in enumerate(lines) if len(ln.split()) == 6)
    vmm = lines[head - 1].split()
    lines[head - 1] = " ".join(vmm[:2] + ["0", "0"] + vmm[4:])
    lines[head:] = [" ".join(r[:3] + ["0"] + r[4:]) for r in (ln.split() for ln in lines[head:])]
    t.write_text("\n".join(lines) + "\n")
    case = read_specfem2d(d)
    # the same layer as an isotropic fluid
    p.write_text(p.read_text().replace("1 -1 0 0 0 0 0 0 0 0 0 0 0 0 0",
                                       "1 1 1000.d0 1500.d0 0 0 0 9999 9999 0 0 0 0 0 0"))
    ref = read_specfem2d(d).mesh.free_edges
    assert {(11 * 16 + i, 3) for i in range(16)} <= set(map(tuple, ref.tolist()))
    assert np.array_equal(case.mesh.free_edges, ref)


@pytest.mark.parametrize("name, types", [
    ("external_free", [["sxx"], ["szz"], ["sxz"]]),
    ("internal", [["u_x"], ["u_z"], ["chi"]])])
def test_the_case_is_one_call_the_sum_of_its_sources_runs(name, types):
    # every SPECFEM2D source is one sweep source per field it loads -- a moment tensor's
    # three stress components, a force's two components and a fluid source's chi beside
    # it -- all fired in one run, as SPECFEM2D runs them; linear, so the run is the sum of
    # one run per source. Its fields at the stations are SPECFEM2D's displacement records
    # (z down, sweep's locator).
    run = read_specfem2d(CASES / name).to_sweep()
    assert run.source_type == types
    assert run.wavelet.shape == (len(types), run.case.nstep)
    assert run.sources.shape == (1, len(types), 2)
    d = run.propagator(**EAGER)(run.wavelet, run.sources, run.receivers, models=run.models)
    assert d.shape == (1, run.case.nstep, run.receivers.shape[1], len(run.receiver_type))
    alone = sum(dataclasses.replace(run, source_type=[t], wavelet=run.wavelet[k:k + 1],
                                    sources=run.sources[:, k:k + 1]).propagator(**EAGER)(
                    run.wavelet[k:k + 1], run.sources[:, k:k + 1], run.receivers,
                    models=run.models)
                for k, t in enumerate(types))
    assert torch.allclose(d, alone, rtol=0, atol=1e-12 * alone.abs().max())
    if name == "external_free":
        _, ref = run.seismograms(**EAGER)
        peak = ref["BXZ_d"].abs().max()
        assert torch.allclose(d[0, ..., 0], ref["BXX_d"], rtol=0, atol=1e-10 * peak)
        assert torch.allclose(-d[0, ..., 1], ref["BXZ_d"], rtol=0, atol=1e-10 * peak)


def test_from_mesh_refuses_what_reads_a_model_grid():
    run = read_specfem2d(CASES / "external_free").to_sweep()
    with pytest.raises(NotImplementedError, match="from_mesh runs"):
        PropSEM.from_mesh(type("ElasticVSSEM2DDeformed", (), {}), run.mesh, dt=1e-3)
    prop = run.propagator(**EAGER)
    with pytest.raises(NotImplementedError, match="model grid"):
        prop.check_discretization(run.models)
    with pytest.raises(ValueError):
        prop._interp_to_gll(torch.ones(30, 40, dtype=torch.float64))


def _misfit(run, models, memory=None, nstep=150, **kw):
    prop = run.propagator(memory=memory, **(kw or EAGER))    # nt: the wavelet's
    dev = (kw or EAGER)["device"]
    dtype = (kw or EAGER)["dtype"]
    wav = run.wavelet[:, :nstep].to(dtype=dtype, device=dev)
    d = prop(wav, run.sources, run.receivers, models=models, pml_guard="off")
    return 0.5 * (d * d).sum()


def test_the_gradient_on_an_imported_mesh_is_the_finite_difference():
    run = read_specfem2d(CASES / "external").to_sweep()
    g = torch.Generator().manual_seed(0)
    E, ng = run.mesh.n_elements, run.mesh.ngll
    inside = (run.pml.region <= 0).reshape(-1, 1, 1).double()
    ms = [m.clone().requires_grad_(True) for m in run.models]
    grads = torch.autograd.grad(_misfit(run, ms, Full()), ms)
    ms = [m.clone().requires_grad_(True) for m in run.models]
    ck = torch.autograd.grad(_misfit(run, ms, Ckpt(chunks=4)), ms)
    for k, m in enumerate(run.models):
        assert torch.allclose(ck[k], grads[k], rtol=0, atol=1e-12 * grads[k].abs().max())
        h = torch.randn(E, 1, 1, generator=g, dtype=torch.float64).expand(-1, ng, ng)
        h = 1e-5 * m.abs().max() * h * inside
        with torch.no_grad():
            up = _misfit(run, [x + h if j == k else x for j, x in enumerate(run.models)])
            dn = _misfit(run, [x - h if j == k else x for j, x in enumerate(run.models)])
        fd, ad = float(up - dn) / 2.0, float((grads[k] * h).sum())
        assert abs(fd - ad) < 1e-6 * abs(ad), (run.model_names[k], fd, ad)


@pytest.mark.parametrize("name, nstep", [("internal", 250), ("external_free", 300),
                                         ("sh", 300), ("visco_free", 300)])
def test_the_records_differentiate_to_the_finite_difference(name, nstep):
    # seismograms() keeps the graph to the models through every source's run and the reading
    # at the stations: grad(chi) / rho and -chi_tt in the fluid and the strain's trace in the
    # solids (internal), the velocity's difference (external_free); SH in its C-PML, and the
    # attenuating solid with its quality factors
    case = read_specfem2d(CASES / name)
    case.nstep = nstep
    run = case.to_sweep()
    ms = [m.clone().requires_grad_(True) for m in run.models]
    _, rec = run.seismograms(ms, **EAGER)
    scale = {n: 1.0 / float(v.abs().max()) for n, v in rec.items()}
    misfit = lambda rec: sum(0.5 * ((v * scale[n]) ** 2).sum() for n, v in rec.items())
    grads = torch.autograd.grad(misfit(rec), ms)
    # every model at once, each along its own random direction (vs in the solids only)
    g = torch.Generator().manual_seed(0)
    E, ng = run.mesh.n_elements, run.mesh.ngll
    solid = (~run.fluid).reshape(-1, 1, 1).double()
    hs = [1e-5 * m.abs().max() * torch.randn(E, 1, 1, generator=g, dtype=torch.float64)
          .expand(-1, ng, ng) * (solid if n == "vs" else 1.0)
          for m, n in zip(run.models, run.model_names)]
    with torch.no_grad():
        up = misfit(run.seismograms([m + h for m, h in zip(run.models, hs)], **EAGER)[1])
        dn = misfit(run.seismograms([m - h for m, h in zip(run.models, hs)], **EAGER)[1])
    fd = float(up - dn) / 2.0
    ad = sum(float((gk * h).sum()) for gk, h in zip(grads, hs))
    assert abs(fd - ad) < 1e-6 * abs(ad), (fd, ad)


@pytest.mark.parametrize("name, nstep", [("internal", 250), ("external_free", 300)])
def test_the_last_sample_of_a_derived_record_is_close_to_a_longer_runs(name, nstep):
    # the fluid's pressure (internal) and the velocity (external_free) are time differences;
    # at the last sample, which needs the step after it, a backward difference stands in:
    # within 3e-2 of the trace's peak of what a run one step longer gives (1.1e-2 and 8.9e-3
    # here), every other sample equal to it
    recs = []
    for n in (nstep, nstep + 1):
        case = read_specfem2d(CASES / name)
        case.nstep = n
        recs.append(case.to_sweep().seismograms(**EAGER)[1])
    short, long = recs
    for k, a in short.items():
        b = long[k][:nstep]
        peak = b.abs().max(0).values
        assert torch.equal(a[:-1], b[:-1]), k
        assert float(((a[-1] - b[-1]).abs() / peak).max()) < 3e-2, k


def _write_specfem_seismograms(root, case, value, every=1, dt=None):
    """The records of ``case`` as SPECFEM2D writes them (write_seismograms.F90: steps 1,
    1 + every, ... in list-directed text): ``value(name, station, step)``, step 0 the
    initial state."""
    ends = {"BXX_d": "BXX.semd", "BXZ_d": "BXZ.semd", "BXX": "BXX.semv", "BXZ": "BXZ.semv",
            "PRE": "PRE.semp", "BXY_d": "BXY.semd", "BXY": "BXY.semv"}
    (root / "OUTPUT_FILES").mkdir()
    for name in case.record_files():
        for r, s in enumerate(case.stations):
            f = root / "OUTPUT_FILES" / f"{s.network}.{s.name}.{ends[name]}"
            f.write_text("".join(
                f" {k * (dt or case.dt) - case.t0():.16E}  {value(name, r, k):.16E}     \n"
                for k in range(0, case.nstep, every)))


def test_specfem_seismograms_are_specfem2ds_records_on_seismograms_samples(tmp_path):
    # SPECFEM2D's records at every fifth step from its second (the reference), in its files:
    # sample k is sweep's sample k, its initial state left out, the stations in order
    d = _copy(tmp_path, "internal")
    case = read_specfem2d(d)
    ref = np.load(d / "specfem_ref.npz")
    known = lambda n, r, k: ref[n][(k - 1) // 5, r] if k % 5 == 1 else 0.0
    _write_specfem_seismograms(d, case, known)
    run = case.to_sweep()
    t, ours = run.seismograms(**EAGER)
    times, theirs = run.specfem_seismograms()
    assert list(theirs) == list(ours) == ["BXX_d", "BXZ_d", "PRE"]
    assert np.array_equal(times, t[:-1])
    for name, b in theirs.items():
        a = ours[name]
        assert b.dtype == a.dtype and b.shape == (case.nstep - 1, len(case.stations))
        assert float((a[:-1] - b)[::5].abs().max()) < 1e-11 * float(b.abs().max()), name


@pytest.mark.parametrize("name", ["internal", "external_free", "sh"])
def test_specfem_seismograms_read_what_was_written_every_few_steps(tmp_path, name):
    # each record's own file and column; with NTSTEP_BETWEEN_OUTPUT_SAMPLE = 4 the steps
    # written, at their times; of a case cut short, the samples its records have
    d = _copy(tmp_path, name)
    _edit(d, "NTSTEP_BETWEEN_OUTPUT_SAMPLE", "4")
    case = read_specfem2d(d)
    names = list(case.record_files())
    code = lambda n, r, k: 1e6 * names.index(n) + 1e4 * r + k
    _write_specfem_seismograms(d, case, code, every=4)
    axis, written = case.times() + case.dt, case.nstep
    for nstep in (written, 101):
        case.nstep = nstep
        times, rec = case.specfem_seismograms()
        k = np.searchsorted(axis, times)
        assert np.array_equal(axis[k], times) and list(rec) == names
        assert np.array_equal(k + 1, np.arange(4, min(nstep + 1, written), 4))
        for n in names:
            want = [[code(n, r, j + 1) for r in range(len(case.stations))] for j in k]
            assert np.array_equal(rec[n].numpy(), want), n


def test_specfem_seismograms_refuse_missing_files_and_another_runs(tmp_path):
    d = _copy(tmp_path, "internal")
    case = read_specfem2d(d)
    with pytest.raises(FileNotFoundError, match="save_ASCII_seismograms"):
        case.specfem_seismograms()
    _write_specfem_seismograms(d, case, lambda n, r, k: 0.0, dt=1.1 * case.dt)
    with pytest.raises(ValueError, match="another run"):
        case.specfem_seismograms()
    f = next((d / "OUTPUT_FILES").glob("*.semp"))
    f.write_text("".join(f.read_text().splitlines(True)[:50]))
    with pytest.raises(ValueError, match="length"):
        case.specfem_seismograms()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the CUDA kernels")
@pytest.mark.parametrize("name, kw", [("external", {}), ("internal", {}), ("sh", {}),
                                      ("stacey", {"stacey": "cpml"})])
def test_cuda_runs_an_imported_mesh_as_eager(name, kw):
    # every source of the case in one call, a wavelet each: the elastic C-PML (a moment
    # tensor), the fluid-solid kernels bare and in their C-PML (a force beside a fluid
    # source), SH in the acoustic C-PML
    run = read_specfem2d(CASES / name, **kw).to_sweep()
    out = {}
    for impl in ("eager", "c"):
        opts = dict(impl=impl, dtype=torch.float32, device="cuda")
        if impl == "eager":
            opts["eager_options"] = {"use_compile": False}
        ms = [m.float().cuda().requires_grad_(True) for m in run.models]
        loss = _misfit(run, ms, nstep=300, **opts)
        out[impl] = (float(loss), [x.double().cpu() for x in torch.autograd.grad(loss, ms)])
    assert abs(out["c"][0] - out["eager"][0]) < 1e-4 * out["eager"][0]
    for a, b in zip(out["c"][1], out["eager"][1]):
        assert float((a - b).norm() / b.norm()) < 1e-3
