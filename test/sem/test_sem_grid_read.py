"""A grid model is read onto the GLL nodes as the mean of its multilinear
interpolant over each node's share of the mesh (``prop_base._axis_taps``), boxes
that tile each line of nodes, each as wide as its node's quadrature weight:

* through the read's transpose, the gradient's route back to the grid, every
  grid sample collects exactly its share of the quadrature weight on a flat
  mesh, whatever the size of the elements. Read at the nodes, the sample
  mid-element took 1.42 times its share per axis and its neighbours 0.75 times
  (0.57 to 2.0 in 2-D), the checkerboard of the element size the gradient came
  back with; with boxes centred on the nodes, 0.98 to 1.04 on elements four
  cells wide but 0.68 to 1.22 on elements twelve cells tall;
* a constant model is read exactly, and a linear one at the boxes' centres,
  within 0.01344 of an element of the node at n_order 4; past the model's edge
  a box reads the model's edge value, as the absorbing pad does;
* a free surface's nodes, a topography's included, read the model at the
  node, not above it, where a grid model holds air.

The DD strips' copy of the read (dd.py) is pinned bitwise by
``test_sem_dd_consts_contract.py``.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from sweep.sem import PropSEM
from sweep.sem.equations import AcousticSEM2D, AcousticSEM2DDeformed
from sweep.sem.equations.acoustic3d import AcousticSEM3D
from sweep.sem.equations.acoustic3d_deformed import AcousticSEM3DDeformed
from sweep.sem.prop_base import _grid_to_nodes

F64, DH = torch.float64, 10.0
EAGER = dict(impl="eager", eager_options=dict(use_compile=False), dev="cpu", dtype=F64)
HILL = 1.0 + 0.6 * np.sin(np.arange(21) / 3.0)            # rows, z down
CASES = {
    "quad4": (AcousticSEM2D, (17, 21), {}),
    "quad9 topography": (AcousticSEM2DDeformed, (17, 21),
                         dict(topography=HILL, free_surface=True)),
    "hex8": (AcousticSEM3D, (9, 9, 13), {}),
    "hex27 topography": (AcousticSEM3DDeformed, (9, 9, 21),
                         dict(topography=HILL[None, :] * np.ones((9, 1)), free_surface=True)),
}


def _prop(eq, shape, abcn=8, **kw):
    return PropSEM(eq, shape=shape, dh=DH, dt=1e-3, nt=4, n_order=4, abcn=abcn,
                   f_dominant=8.0, **EAGER, **kw)


def _coords(mesh, ndim):
    return [mesh.z_e, mesh.x_e] if ndim == 2 else [mesh.z_e, mesh.y_e, mesh.x_e]


@pytest.mark.parametrize("case", list(CASES))
def test_a_linear_model_is_read_at_the_boxes_centres(case):
    eq, shape, kw = CASES[case]
    p = _prop(eq, shape, **kw)
    ndim = len(shape)
    assert float((p._interp_to_gll(torch.full(shape, 2000.0, dtype=F64)) - 2000.0)
                 .abs().max()) < 1e-9 * 2000.0
    coef = (3.0, 2.0) if ndim == 2 else (3.0, 1.0, 2.0)        # per grid row / column
    axes = torch.meshgrid(*[torch.arange(n, dtype=F64) for n in shape], indexing="ij")
    grid = 2000.0 + sum(c * a for c, a in zip(coef, axes))
    got = p._interp_to_gll(grid)
    at = [ce.double() / DH - p._pad0[ax] for ax, ce in enumerate(_coords(p.mesh, ndim))]
    want = 2000.0 + sum(c * x for c, x in zip(coef, at))   # at the node, in grid units
    # nodes whose boxes are inside the model: the box's centre is within 0.01344 of
    # an element of the node along each axis, and the elements are at most 4 cells
    inside = torch.ones_like(got, dtype=torch.bool)
    for ax, x in enumerate(at):
        inside &= (x > 1.0) & (x < shape[ax] - 2.0)
    err = float((got - want)[inside].abs().max())
    bound = 0.01344 * 4 * sum(coef)
    assert 0.5 * bound < err < bound, (err, bound)


def _sample_weights(p):
    """Each grid sample's quadrature weight through the read's transpose, over its cell."""
    m = p.mesh
    ndim = len(p.shape)
    w = m.w_ref.double()
    if ndim == 3:
        w_node = (w[:, None, None] * w[None, :, None] * w) * (0.5 * 4 * DH) ** 3
    elif torch.is_tensor(getattr(m, "det_J", None)) and m.det_J.dim() == 3:
        w_node = w[:, None] * w[None, :] * m.det_J.double()          # w |J|, per element
    else:
        w_node = w[:, None] * w[None, :] * (0.5 * 4 * DH) ** 2       # elements of 4 cells
    grid = torch.zeros(p.shape, dtype=F64, requires_grad=True)
    (g,) = torch.autograd.grad((w_node * p._interp_to_gll(grid)).sum(), grid)
    return g / DH ** ndim


@pytest.mark.parametrize("case", ["quad4", "hex8", "graded quad9"])
def test_every_sample_collects_its_share(case):
    """Exactly, away from the edge, on flat meshes of any element size: elements of 4
    cells (read at the nodes 0.57 to 2.02 in 2-D, 0.42 to 2.9 in 3-D; boxes centred on
    the nodes 0.96 to 1.09 and 0.95 to 1.15) and rows of 12 cells (centred boxes 0.68
    to 1.22: the stripes a graded mesh's gradient came back with)."""
    if case == "quad4":
        p = _prop(AcousticSEM2D, (41, 41), abcn=0)
    elif case == "hex8":
        p = _prop(AcousticSEM3D, (21, 21, 21), abcn=0)
    else:
        p = _prop(AcousticSEM2DDeformed, (49, 41), abcn=0, interfaces=[np.full(41, 12.0)],
                  interface_elements=[3, 3])             # rows of 4 cells, then of 12
    inner = _sample_weights(p)[(slice(8, -8),) * len(p.shape)]
    assert float((inner - 1.0).abs().max()) < 1e-12


def test_a_doubling_brick_row_collects_close_to_its_share():
    """Where a doubling brick's elements slant, boxes along the axes only approximate
    the nodes' shares: 0.89 to 1.09 in the brick row, exactly 1 elsewhere."""
    p = _prop(AcousticSEM2DDeformed, (49, 65), abcn=0, interfaces=[np.full(65, 16.0)],
              interface_elements=[4, 4], interface_coarsening=[1, 2])
    g = _sample_weights(p)[8:-8, 8:-8]                   # rows 8 to 40, away from the edge
    brick = g[16 - 8:24 - 8 + 1]                         # the brick row: 160 m to 240 m
    assert 0.85 < float(brick.min()) and float(brick.max()) < 1.12
    rest = torch.cat([g[:16 - 8], g[24 - 8 + 1:]])
    assert float((rest - 1.0).abs().max()) < 1e-12


def test_the_surface_reads_at_the_node():
    """Above a topography the grid holds air; down the column the surface's nodes
    read the model at the node, no mean that would reach above it."""
    eq, shape, kw = CASES["quad9 topography"]
    p = _prop(eq, shape, **kw)
    # random down the column, constant along it: the lateral mean is then the identity
    # and the surface's nodes show the z read alone
    col = 2000.0 + 300.0 * torch.rand(shape[0], generator=torch.Generator().manual_seed(0),
                                      dtype=F64)
    grid = col[:, None].expand(shape).contiguous()
    p._build_grid_to_gll()
    top = _grid_to_nodes(grid, p._g_map)[0]                 # the surface's row of nodes
    m = p.mesh
    nx_g = m.nex * m.n_order + 1
    cz = (m.z_global[:nx_g].double() / DH - p._pad0[0]).clamp(0.0, shape[0] - 1)
    iz = cz.floor().long().clamp(max=shape[0] - 2)
    want = col[iz] + (cz - iz) * (col[iz + 1] - col[iz])   # linear in z at the node
    assert bool((cz > 0.3).any())                           # the surface is inside the grid
    assert float((top - want).abs().max()) < 1e-9 * 2000.0
