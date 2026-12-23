"""The vectorised Quad9 mesh builders reproduce the per-element loops they
replaced bit for bit.

``build_axis_aligned_quad9`` and ``build_topography_quad9`` used to fill the
``(nez, nex, 3, 3, 2)`` control-node tensor one scalar at a time, which took
~25 s on the CPU (and longer on a GPU) for a 310 x 515 element mesh. The
reference builders below are those loops, copied verbatim; every tensor of
the resulting meshes must be identical.
"""

import math

import pytest
import torch

from sweep.sem.mesh.quad9 import (
    build_axis_aligned_quad9,
    build_layered_quad9,
    build_topography_quad9,
    quad9_from_control_nodes,
)

F32, F64 = torch.float32, torch.float64


def _old_axis_aligned_control(nex, nez, x_max, z_max, dtype):
    dx_e = x_max / nex
    dz_e = z_max / nez
    control = torch.zeros(nez, nex, 3, 3, 2, dtype=dtype)
    for ez in range(nez):
        for ex in range(nex):
            x0 = ex * dx_e
            z0 = ez * dz_e
            for i in range(3):
                for j in range(3):
                    control[ez, ex, i, j, 0] = x0 + 0.5 * j * dx_e
                    control[ez, ex, i, j, 1] = z0 + 0.5 * i * dz_e
    return control


def _old_topography_control(nex, nez, x_max, z_bottom, z_top_fn, dtype):
    nc_x = 2 * nex + 1
    nc_z = 2 * nez + 1
    x_axis = torch.linspace(0.0, x_max, nc_x, dtype=dtype)
    z_top = z_top_fn(x_axis)
    frac_z = torch.linspace(0.0, 1.0, nc_z, dtype=dtype)
    z_grid = z_top[None, :] + frac_z[:, None] * (z_bottom - z_top[None, :])
    x_grid = x_axis[None, :].expand_as(z_grid)
    control = torch.zeros(nez, nex, 3, 3, 2, dtype=dtype)
    for ez in range(nez):
        for ex in range(nex):
            for i in range(3):
                for j in range(3):
                    i_z = 2 * ez + i
                    i_x = 2 * ex + j
                    control[ez, ex, i, j, 0] = x_grid[i_z, i_x]
                    control[ez, ex, i, j, 1] = z_grid[i_z, i_x]
    return control


def _old_layered_control(nex, x_max, z_bottom, surfaces, rows, dtype):
    nc_x = 2 * nex + 1
    x_axis = torch.linspace(0.0, x_max, nc_x, dtype=dtype)
    tops = [torch.as_tensor(f(x_axis), dtype=dtype) for f in surfaces]
    tops.append(torch.full_like(x_axis, float(z_bottom)))
    z_rows = []
    for k, n in enumerate(rows):
        frac = torch.linspace(0.0, 1.0, 2 * int(n) + 1, dtype=dtype)
        z = tops[k][None, :] + frac[:, None] * (tops[k + 1] - tops[k])[None, :]
        z_rows.append(z if k == 0 else z[1:])
    z_grid = torch.cat(z_rows, 0)
    nez = sum(int(n) for n in rows)
    x_grid = x_axis[None, :].expand_as(z_grid)
    iz = 2 * torch.arange(nez)[:, None] + torch.arange(3)[None, :]
    ix = 2 * torch.arange(nex)[:, None] + torch.arange(3)[None, :]
    take = lambda g: g[iz[:, None, :, None], ix[None, :, None, :]]
    return torch.stack([take(x_grid), take(z_grid)], -1)


_FIELDS = ("control_xy", "inv_J", "det_J", "w_jac", "ibool", "x_global", "z_global",
           "x_e", "z_e")


def _assert_same_mesh(new, ref):
    assert (new.nex, new.nez, new.n_global) == (ref.nex, ref.nez, ref.n_global)
    assert new.x_max == ref.x_max and new.z_max == ref.z_max
    for name in _FIELDS:
        a, b = getattr(new, name), getattr(ref, name)
        assert a.dtype == b.dtype and a.shape == b.shape, name
        assert torch.equal(a, b), (name, (a.double() - b.double()).abs().max().item())


def _hill(x):
    # a non-flat top, irrational in x so the grading exercises rounding
    return 40.0 + 25.0 * torch.sin(x / 97.0) + 0.013 * x


@pytest.mark.parametrize("dtype", [F32, F64])
@pytest.mark.parametrize("nex,nez,x_max,z_max", [
    (7, 5, 700.0, 500.0),
    # dx_e = 1/7: the two float64 copies of one shared node (ex dx_e + dx_e
    # and (ex + 1) dx_e) differ in the last bit; a single global grid would not
    (7, 5, 1.0, 0.3),
    (11, 13, 11 * 4 * 1666.6667, 13 * 4 * 1666.6667),
    (1, 1, 1.0, 3.0),
])
def test_axis_aligned_matches_loop(nex, nez, x_max, z_max, dtype):
    new = build_axis_aligned_quad9(nex, nez, x_max, z_max, n_order=4, dtype=dtype)
    ctrl = _old_axis_aligned_control(nex, nez, x_max, z_max, dtype)
    ref = quad9_from_control_nodes(ctrl, n_order=4, dtype=dtype)
    _assert_same_mesh(new, ref)


@pytest.mark.parametrize("dtype", [F32, F64])
@pytest.mark.parametrize("nex,nez,x_max,z_bottom", [
    (7, 5, 700.0, 500.0),
    (13, 6, 1300.0 / 3.0, 600.0 / 7.0 + 90.0),
])
def test_topography_matches_loop(nex, nez, x_max, z_bottom, dtype):
    new = build_topography_quad9(nex, nez, x_max, z_bottom, _hill, n_order=4, dtype=dtype)
    ctrl = _old_topography_control(nex, nez, x_max, z_bottom, _hill, dtype)
    ref = quad9_from_control_nodes(ctrl, n_order=4, dtype=dtype)
    _assert_same_mesh(new, ref)
    # the top really is curved: the surface row is not flat
    assert float(new.control_xy[:nex, 0, :, 1].std()) > 1.0


def test_topography_float64_surface_on_float32_mesh():
    """A surface function that returns float64 for a float32 mesh is rounded
    to float32 node by node, as the loop's element assignment did."""
    top = lambda x: _hill(x.double())
    new = build_topography_quad9(7, 5, 700.0, 500.0, top, n_order=4, dtype=F32)
    ctrl = _old_topography_control(7, 5, 700.0, 500.0, top, F32)
    ref = quad9_from_control_nodes(ctrl, n_order=4, dtype=F32)
    _assert_same_mesh(new, ref)


@pytest.mark.parametrize("dtype", [F32, F64])
def test_layered_matches_indexing(dtype):
    surfaces = [_hill, lambda x: 230.0 + 30.0 * torch.cos(x / 61.0)]
    rows = [3, 4]
    new = build_layered_quad9(9, 900.0, 520.0, surfaces, rows, n_order=4, dtype=dtype)
    ctrl = _old_layered_control(9, 900.0, 520.0, surfaces, rows, dtype)
    ref = quad9_from_control_nodes(ctrl, n_order=4, dtype=dtype)
    _assert_same_mesh(new, ref)


def test_control_layout():
    """Element (ez, ex)'s control node (i, j): x steps with j, z with i, and
    neighbouring elements share their common edge."""
    m = build_topography_quad9(4, 3, 400.0, 300.0, _hill, n_order=4, dtype=F64)
    c = m.control_xy.reshape(3, 4, 3, 3, 2)
    assert torch.all(c[:, :, :, 1:, 0] > c[:, :, :, :-1, 0])     # x grows with j
    assert torch.all(c[:, :, 1:, :, 1] > c[:, :, :-1, :, 1])     # z grows with i
    assert torch.equal(c[:, 1:, :, 0], c[:, :-1, :, 2])           # shared vertical edge
    assert torch.equal(c[1:, :, 0], c[:-1, :, 2])                 # shared horizontal edge
    assert math.isclose(float(c[0, 0, 0, 0, 1]), float(_hill(torch.zeros(1, dtype=F64))))
