"""A grid model is read onto the GLL nodes as the mean of its multilinear
interpolant over each node's share of the mesh (``prop_base._axis_taps``):

* a model linear along each axis is read exactly, on the flat and the curved
  meshes, 2-D and 3-D: the share is symmetric about the node;
* through the read's transpose, the gradient's route back to the grid, every
  grid sample collects close to its share of the quadrature weight. Read at
  the nodes, the sample mid-element took 1.42 times its share per axis and
  its neighbours 0.75 times (0.57 to 2.0 in 2-D): the checkerboard of the
  element size the gradient came back with;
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
def test_a_linear_model_is_read_exactly(case):
    eq, shape, kw = CASES[case]
    p = _prop(eq, shape, **kw)
    ndim = len(shape)
    coef = (3.0, 2.0) if ndim == 2 else (3.0, 1.0, 2.0)        # per grid row / column
    axes = torch.meshgrid(*[torch.arange(n, dtype=F64) for n in shape], indexing="ij")
    grid = 2000.0 + sum(c * a for c, a in zip(coef, axes))
    got = p._interp_to_gll(grid)
    # at the node, in grid units; the absorbing pad reads the model's edge
    want = 2000.0 + sum(
        c * (ce.double() / DH - p._pad0[ax]).clamp(0.0, shape[ax] - 1)
        for ax, (c, ce) in enumerate(zip(coef, _coords(p.mesh, ndim))))
    assert float((got - want).abs().max()) < 1e-9 * 2000.0


@pytest.mark.parametrize("ndim, lo, hi", [(2, 0.95, 1.10), (3, 0.94, 1.16)])
def test_every_sample_collects_its_share(ndim, lo, hi):
    """Each grid sample's quadrature weight through the transpose, over its cell
    (measured 0.96 to 1.09 in 2-D, 0.95 to 1.15 in 3-D; read at the nodes,
    0.57 to 2.02 and 0.42 to 2.9)."""
    eq, shape = (AcousticSEM2D, (41, 41)) if ndim == 2 else (AcousticSEM3D, (21, 21, 21))
    p = _prop(eq, shape, abcn=0)
    w = p.mesh.w_ref.double()
    w_node = w[:, None] * w[None, :] if ndim == 2 else w[:, None, None] * w[None, :, None] * w
    w_node = w_node * (0.5 * 4 * DH) ** ndim                  # w |J|, elements of 4 cells
    grid = torch.zeros(shape, dtype=F64, requires_grad=True)
    (g,) = torch.autograd.grad((w_node * p._interp_to_gll(grid)).sum(), grid)
    g = g / DH ** ndim
    inner = g[(slice(8, -8),) * ndim]                       # whole elements, away from the edge
    assert lo < float(inner.min()) and float(inner.max()) < hi, (
        float(inner.min()), float(inner.max()))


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
