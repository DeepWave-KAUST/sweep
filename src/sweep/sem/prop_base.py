"""PropBase-compatible torch propagator for the SEM backend.

An adapter that drives the SEM solver with the *same constructor and call* as
the FD ``sweep.propagator.PropTorch``::

    prop = PropSEM(AcousticSEM2D, shape=(nz, nx), dh=DH, dt=DT,
                   free_surface=True)
    seis = prop(wavelet, sources, receivers, models=[vp_grid])   # (nshots, nt, nrec, 1)

    # 3-D: same call, a (nz, ny, nx) grid model.
    prop = PropSEM(AcousticSEM3D, shape=(nz, ny, nx), dh=DH, dt=DT)
    seis = prop(wavelet, sources, receivers, models=[vp_grid])

It builds on :class:`SEMPropagator` and shares PropTorch's option types (the
free-surface edge spec and ``Full`` / ``BoundarySaving`` / ``Ckpt``).

Conventions matched to ``PropTorch``
------------------------------------
* ``shape`` is the model; the absorbing layer -- ``abcn`` grid cells, whole
  elements -- is added outside it on every side without a free surface, and
  the model is edge-extended into it. Its gradient stops at the model edge,
  as FD's ``EdgePadding`` does.
* ``free_surface`` -- ``True`` (the top), edge names, a per-edge mask or a
  ``{edge: bool}`` dict; default ``False``. ``topography`` -- the surface row
  of every column, ``(nx,)`` / ``(ny, nx)``, fractional allowed -- puts one on
  top, and the curved mesh follows it.
* ``sources`` / ``receivers`` — grid indices, column order ``[ix, iz]``
  in 2-D and ``[ix, iy, iz]`` in 3-D (same as the FD backends). ``sources`` is
  ``(nshots, ndim)`` (one source per shot) or ``(1, nsrc, ndim)`` (source
  encoding); ``receivers`` is ``(nshots, nrec, ndim)`` or ``(1, nrec, ndim)``.
  Indices are converted to physical metres via ``i*dh``.
* ``wavelet`` — ``(nt,)`` shared across shots, ``(nshots, nt)`` per-shot, or (in
  source-encoding mode) ``(nsrc, nt)`` per superposed source. Its length is
  ``nt``; the constructor's ``nt`` is optional and, when given, checked.
* ``models`` — FD-style grid tensor ``(nz, nx)`` / ``(nz, ny, nx)``. It is
  multilinearly and *differentiably* interpolated to the SEM GLL nodes, so
  ``loss.backward()`` returns ``d loss / d model`` on the grid — directly
  comparable to the FD gradient. A GLL-native ``(E, ngll, ...)`` tensor is also
  accepted and used as-is.
* returns the seismogram tensor ``(nshots, nt, nrec, ncomp)`` -- the SAME
  layout as the FD ``PropTorch``, with ``ncomp = 1`` for acoustic. With
  ``nshots > 1`` the
  shots run as a real ``torch.vmap`` batch (one batched kernel per step), not a
  Python loop; a single shot uses the plain single-shot path. Gradients flow
  through the batch.
* ``source_type`` -- the FD names as well as the equation's own: on the 2-D
  elastics ``["vz"]`` is a vertical force and ``["sxx", "szz"]`` an explosion,
  as on ``PropTorch`` (see :func:`_resolve_vector_source`).
* ``return_wavefield=True`` (eager) -- ``(seis, snapshots)``, the snapshots
  ``(nsnap, nfield, nshots, 1, *grid)`` on the grid of the model and its
  absorbing layer, PropTorch's layout: the SEM field evaluated at every grid
  point through its element's basis, zero above a topography.
* ``memory`` -- ``Full()`` (the default), ``BoundarySaving(storage_dtype=...)``
  or ``Ckpt(chunks=...)``, given to the constructor.
* ``impl`` -- ``None`` (``'auto'``) runs the CUDA kernels where the equation has
  them and the device is CUDA, eager otherwise; ``'eager'`` / ``'c'`` choose.

Scope
-----
2-D: constant-density acoustic on a flat Quad4 mesh (:class:`AcousticSEM2D`) or a
Quad9 deformed mesh that follows a ``topography``
(:class:`AcousticSEM2DDeformed`), and the 2-D elastics. 3-D: acoustic on Hex8 /
Hex27 meshes and the 3-D elastics. The same
``solver(wavelet, sources, receivers, models)`` call drives all of them.
Autograd gradients (no manual ``adj``); boundary saving + gradient
checkpointing supported.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import math
import numbers

import torch
import torch.utils.checkpoint

from .._compile import SettledSteps, compile_or_fallback, init_cuda_before_checkpoint
from .mesh import MESH_BUILDERS
from .mesh.hex8 import hex8_layout
from .mesh.conforming import is_conforming
from .mesh.nodes import mesh_requires_grad, refuse_c_mesh_gradient
from .cpml.acoustic import build_cpml
from .cpml.acoustic3d import build_cpml3d
from .backward_scale import BackwardScale, scaled_above
from .cdrive import backward_will_run
from .cpml.elastic_vs import refuse_free_waveguide
from .equations.acoustic2d import AcousticSEM2D
from .equations.acoustic3d import AcousticSEM3D
from .equations.acoustic3d_deformed import AcousticSEM3DDeformed
from .equations.acoustic_potential2d import AcousticPotentialSEM2D
from .fields import (MESH_NDIM, format_field_specs, mesh_kind, model_names,
                     resolve_field_types)
from .propagator import SEMPropagator, field_layouts, receiver_gather
from .receivers import recipe_axes, recipe_fields



# Hex27 (deformed / topography) 3-D equations — the only 3-D ones accepting
# ``topography``; on a flat mesh they reduce to their axis-aligned twins.




# Side names in ``shape`` axis order: 2-D shape is (z, x), 3-D is (z, y, x), and
# each axis has a low and a high side. ``top`` is z-low, which is why it is the
# side that is not padded when it carries the free surface.
_SIDES = {2: (("top", 0, 0), ("bottom", 0, 1),
              ("left", 1, 0), ("right", 1, 1)),
          3: (("top", 0, 0), ("bottom", 0, 1),
              ("front", 1, 0), ("back", 1, 1),
              ("left", 2, 0), ("right", 2, 1))}


def _outside_model(raw, n):
    """Which nodes lie OUTSIDE the model grid ``[0, n-1]`` along one axis,
    from their grid coordinate ``raw`` (before the clamp).

    By position, so a node on the model edge is inside on BOTH elements that
    share it -- the rule the node-grid strip interpolation (dd.py) needs, and
    hence the one that keeps eager and impl='c' gradients equal. The
    tolerance only has to absorb round-off of an edge node's coordinate: the
    nearest GLL node off the edge is a sizeable fraction of a cell away
    (0.69 of one at n_order=4).
    """
    tol = 1e-3
    return (raw < -tol) | (raw > (n - 1) + tol)


# ---------------------------------------------------------------------------- #
# Grid model -> GLL nodes. Each node takes the mean of the grid's multilinear
# interpolant over a box around it -- its share of the mesh along each axis --
# rather than the interpolant's value at the node. Along a line of nodes the
# boxes tile the line, each as wide as its node's quadrature weight: two
# neighbours' boxes meet where the weight summed from the element's start
# reaches the first one's. Through the transpose, the gradient's route back to
# the grid, every grid sample then collects its share of the quadrature weight
# exactly on a flat mesh, whatever the size of the elements. The point read
# weighted the samples where the nodes crowd, towards the element faces, ~40%
# more than those mid-element (n_order 4): a checkerboard of the element size in
# the gradient; boxes centred on their nodes, halfway to the neighbours, still
# did on elements several cells wide (0.52 to 1.24 at sixteen cells), stripes
# in the gradient on a graded or doubled mesh. The price: a box is not centred
# on its node (off by up to 0.0134 of the element at n_order 4), so a model
# linear along an axis is read at the boxes' centres. The two ends of a line --
# the free surface, a topography's included -- read at the node. The map is
# separable on the structured meshes (their nodes move in z only): 1-D tables
# per axis, the z ones per column of nodes where the mesh is curved.
# ---------------------------------------------------------------------------- #
def _box_fractions(n_order):
    """Where the boxes of an element's GLL nodes ``j`` and ``j + 1`` meet, as a fraction
    of the way from ``j`` to ``j + 1``: the point where the quadrature weight summed from
    the element's start reaches node ``j``'s. ``(n_order,)``, float64; the separation
    property of the Gauss-Lobatto weights keeps each strictly between 0 and 1."""
    from .basis.gll import gll_nodes_weights
    xi, w = gll_nodes_weights(n_order, dtype=torch.float64)
    meet = -1.0 + torch.cumsum(w, 0)[:-1]
    return (meet - xi[:-1]) / (xi[1:] - xi[:-1])


def _line_boxes(p, n_order):
    """Each node's box ``(lo, hi)`` on a line of GLL nodes ``p`` along dim 0 (``(m,)``,
    or ``(m, ncol)``, one line per column; ``m = elements * n_order + 1``): from where
    it meets its neighbour before to where it meets the one after
    (:func:`_box_fractions`). The line's two end nodes read at the node (``lo = hi``)."""
    m = p.shape[0]
    s = _box_fractions(n_order)[torch.arange(m - 1) % n_order]
    s = s.reshape((m - 1,) + (1,) * (p.dim() - 1))
    meet = p[:-1] + s * (p[1:] - p[:-1])
    lo, hi = p.clone(), p.clone()
    lo[1:-1], hi[1:-1] = meet[:-1], meet[1:]
    return torch.minimum(lo, hi), torch.maximum(lo, hi)


def _interval_taps(c, d, n):
    """The mean of the linear interpolant of a line of ``n`` grid samples over
    ``[c - d, c + d]`` (grid units) as weights on the samples: ``(rows, w)``, both
    ``(K,) + c.shape``, ``rows`` clamped to ``n - 1`` (a row past it has weight 0).
    Past ``[0, n - 1]`` the interpolant is its edge value, as the absorbing pad
    reads it. An empty interval reads the interpolant at ``c``, which must then be
    inside. float64 in, float64 out."""
    lo, hi = c - d, c + d
    row0 = lo.floor().long().clamp(0, max(n - 2, 0))
    K = max(int((hi.ceil().long().clamp(max=n - 1) - row0).max()) + 1, 2)
    k = torch.arange(K).reshape((K,) + (1,) * c.dim())
    rows = row0[None] + k
    r = rows.double()
    a, b = lo[None], hi[None]
    # the hat of row r rises on [r - 1, r] and falls on [r, r + 1]: over each
    # piece its integral is the overlap's length times the hat at the overlap's
    # midpoint (no difference of squares to cancel on a short interval). The
    # first row's hat is 1 all the way below it and the last's all the way
    # above: nothing on an interval inside [0, n - 1]
    first, last = rows == 0, rows == n - 1
    x0, x1 = torch.where(first, a, torch.maximum(a, r - 1.0)), torch.minimum(b, r)
    up = (x1 - x0).clamp(min=0.0) * torch.where(first, 1.0, 0.5 * (x0 + x1) - (r - 1.0))
    x0, x1 = torch.maximum(a, r), torch.where(last, b, torch.minimum(b, r + 1.0))
    down = (x1 - x0).clamp(min=0.0) * torch.where(last, 1.0, (r + 1.0) - 0.5 * (x0 + x1))
    width = hi - lo
    point = width < 1e-12
    w = (up + down) / torch.where(point, torch.ones_like(width), width)[None]
    f = (c - row0.double())[None]            # the point read: rows row0, row0 + 1
    wp = torch.where(k == 0, 1.0 - f, torch.where(k == 1, f, torch.zeros_like(r)))
    w = torch.where(point[None], wp, w)
    w = torch.where(rows <= n - 1, w, torch.zeros_like(w))
    return rows.clamp(max=n - 1), w


def _box_taps(lo, hi, dh, origin, n, dev, dtype):
    """The read's weights for boxes ``[lo, hi]`` (metres along one axis, any shape):
    ``(rows, w)``, each ``(K,) + lo.shape``. Past the model's edge the model is its edge
    value, as the absorbing pad reads it: the part of a box outside weighs on the edge
    sample, and a box wholly outside reads the edge."""
    a, b = lo / dh - origin, hi / dh - origin
    c = 0.5 * (a + b)
    c = torch.where(b - a < 1e-12, c.clamp(0.0, n - 1), c)    # a point reads inside
    rows, w = _interval_taps(c, 0.5 * (b - a), n)
    return rows.to(dev), w.to(device=dev, dtype=dtype)


def _axis_taps(coords, dh, origin, n, dev, dtype, n_order):
    """One axis of the grid -> node map: ``(rows, w, outside)`` for nodes at
    ``coords`` (metres along that axis, laid out along dim 0: ``(m,)``, or
    ``(m, ncol)`` for the z of a curved mesh's columns), each reading the mean
    over its box (:func:`_line_boxes`, :func:`_box_taps`). ``outside`` marks the
    nodes outside the model (:func:`_outside_model`). The tables are built in
    float64 on the host: the same coordinates give the same tables on every
    caller."""
    p = coords.detach().cpu().double()
    outside = _outside_model(p / dh - origin, n)
    lo, hi = _line_boxes(p, n_order)
    rows, w = _box_taps(lo, hi, dh, origin, n, dev, dtype)
    return rows, w, outside.to(dev)


def _apply_taps(t, dim, rows, w):
    """``sum_k w[k] * t.index_select(dim, rows[k])`` for 1-D tables ``(K, m)``
    (broadcast along ``dim``); for ``(K, m, ncol)`` tables (``dim`` 0) each column
    of ``t.reshape(n, ncol)`` has its own rows and weights."""
    out = None
    if rows.dim() == 2:
        shape = [1] * t.dim()
        shape[dim] = -1
        for k in range(rows.shape[0]):
            term = w[k].reshape(shape) * t.index_select(dim, rows[k])
            out = term if out is None else out + term
        return out
    tf = t.reshape(t.shape[0], -1)
    for k in range(rows.shape[0]):
        term = w[k] * torch.gather(tf, 0, rows[k])
        out = term if out is None else out + term
    return out.reshape(rows.shape[1], *t.shape[1:])


def _grid_to_nodes(grid, taps):
    """The grid model on a structured mesh's node grid ``(nz_g, [ny_g,] nx_g)``:
    the axis tables ``taps`` (z, [y,] x order, :func:`_axis_taps`) applied x
    first, then y, then z. Elementwise in a fixed order, so a slice of the x
    tables gives that slice of the result bitwise -- the DD strips' material
    (dd.py) is the propagator's."""
    t = grid
    for ax in range(grid.dim() - 1, -1, -1):
        rows, w = taps[ax]
        t = _apply_taps(t, ax, rows, w)
    return t


def _node_axes(mesh, ndim):
    """A structured mesh's node coordinates per axis, z, [y,] x. The lateral ones
    are 1-D -- the meshes move nodes in z only -- and so is z where every column
    of nodes is the same (a flat mesh, graded or not); a curved mesh's z is
    ``(nz_g, ncol)``. The flat hex8 mesh answers from its layout's axes, which is
    what the DD strips read."""
    lay = getattr(mesh, "layout", None)
    if lay is not None:
        return [lay.z_axis, lay.y_axis, lay.x_axis]
    no = mesh.n_order
    dims = ([mesh.nez * no + 1] + ([mesh.ney * no + 1] if ndim == 3 else [])
            + [mesh.nex * no + 1])
    axes = [mesh.x_global.reshape(dims)[(0,) * (ndim - 1)]]
    if ndim == 3:
        axes.insert(0, mesh.y_global.reshape(dims)[0, :, 0])
    z = mesh.z_global.reshape(dims[0], -1)
    if bool((z == z[:, :1]).all()):
        z = z[:, 0]
    return [z] + axes


def _node_share_boxes(mesh, ndim):
    """A conforming mesh's nodes, no lines of nodes to share along: per axis
    (z, [y,] x), each global node's box ``(lo, hi)``, the union of its boxes on the
    element GLL lines through it along that axis (η lines for z, ξ lines for x), each
    made on the element's own line as :func:`_line_boxes` makes it on a line of the
    structured mesh. A node with a box on one side only -- on the mesh's boundary
    along that axis -- reads at the node. On a structured mesh these are
    :func:`_axis_taps`' boxes, bitwise. float64 on the host."""
    ib = mesh.ibool.detach().cpu()
    ng = ib.shape[1]
    names = ["z_global", "x_global"] if ndim == 2 else ["z_global", "y_global", "x_global"]
    out = []
    for ax, name in enumerate(names):
        c = getattr(mesh, name).detach().cpu().double()
        p = c[ib]                                    # each element's nodes
        shape = [1] * p.dim()
        shape[1 + ax] = ng - 1
        a, b = p.narrow(1 + ax, 0, ng - 1), p.narrow(1 + ax, 1, ng - 1)
        meet = a + _box_fractions(ng - 1).reshape(shape) * (b - a)
        lo, hi = p.clone(), p.clone()                # an element's end nodes: up to the node
        lo.narrow(1 + ax, 1, ng - 1).copy_(meet)
        hi.narrow(1 + ax, 0, ng - 1).copy_(meet)
        lo, hi = torch.minimum(lo, hi).reshape(-1), torch.maximum(lo, hi).reshape(-1)
        lo = c.clone().scatter_reduce_(0, ib.reshape(-1), lo, "amin")
        hi = c.clone().scatter_reduce_(0, ib.reshape(-1), hi, "amax")
        end = (lo == c) | (hi == c)
        out.append((torch.where(end, c, lo), torch.where(end, c, hi)))
    return out


def _grid_to_points(grid, taps):
    """The grid model at points with their own boxes: ``taps`` (z, [y,] x order,
    :func:`_box_taps`) as a product of the axes' weights over the box's grid
    samples, ``(P,)``."""
    flat = grid.reshape(-1)
    strides = [1] * grid.dim()
    for ax in range(grid.dim() - 2, -1, -1):
        strides[ax] = strides[ax + 1] * grid.shape[ax + 1]
    terms = [(0, None)]                       # (flat index, weight) over the taps so far
    for ax, (rows, w) in enumerate(taps):
        terms = [(idx + rows[k] * strides[ax], w[k] if wt is None else wt * w[k])
                 for idx, wt in terms for k in range(rows.shape[0])]
    out = None
    for idx, wt in terms:
        term = wt * flat.index_select(0, idx)
        out = term if out is None else out + term
    return out


def propsem_models(equation) -> list:
    """The ``models=`` list PropSEM takes for ``equation``, in order.

    The positional models of ``build()``, minus the ones PropSEM supplies
    itself: the acoustic potential form takes ``(vp, rho)``, but ``density=``
    exists so that callers pass ``models=[vp]`` and rho is a constant the
    adapter fills in. ``sweep show`` reads the same list.
    """
    supplied = {"rho"} if getattr(equation, "takes_density", False) else set()
    return [n for n in model_names(equation) if n not in supplied]


def _resolve_free_surface(free_surface, ndim, topography):
    """``free_surface`` as PropTorch takes it -> the tuple of side names that
    carry one.

    A bool (``True`` is the top), an edge name or names, a per-edge mask in
    the edge order, or an ``{edge: bool}`` dict -- PropTorch's own parser. A
    topography is a free surface on top, as it is there. The solver itself
    knows no sides -- a free surface is a node set the step zeroes, or the
    weak form's natural condition on a side with no absorbing layer.
    """
    from sweep.equations._edges import normalize_free_surface
    faces = normalize_free_surface(free_surface, ndim)
    sides = [nm for (nm, _, _), on in zip(_SIDES[ndim], faces) if on]
    if topography and "top" not in sides:
        sides.insert(0, "top")
    return tuple(sides)


def _resolve_abcn(abcn, n_order):
    """``abcn`` -> the absorbing layer in grid cells: one width for every side
    without a free surface, in whole elements; ``None`` is ten elements."""
    if abcn is None:
        return 10 * n_order
    if isinstance(abcn, (tuple, list, dict)):
        raise NotImplementedError(
            f"PropSEM takes one abcn for every absorbing side; got {abcn!r}.")
    if isinstance(abcn, bool) or not isinstance(abcn, numbers.Integral):
        raise TypeError(f"abcn is a number of grid cells; got {abcn!r}")
    abcn = int(abcn)
    if abcn < 0:
        raise ValueError(f"abcn must be >= 0; got {abcn}")
    if abcn % n_order:
        up = -(-abcn // n_order) * n_order
        raise ValueError(
            f"abcn={abcn} is not a whole number of elements: the absorbing "
            f"layer is made of elements of n_order={n_order} cells, so abcn "
            f"must be a multiple of {n_order} (e.g. {up}).")
    return abcn


def _resolve_topography(topography, shape):
    """``topography`` -> the surface rows, float64 on the host: one per
    column, ``(nx,)`` in 2-D and ``(ny, nx)`` in 3-D, PropTorch's form.
    Fractional rows are kept: a curved mesh needs no staircase."""
    if topography is None:
        return None
    if callable(topography):
        raise TypeError(
            "topography is the surface row of every column, as on PropTorch "
            "-- an (nx,) array, (ny, nx) in 3-D, fractional rows allowed -- "
            "not a function: sample it, e.g. z_top(np.arange(nx) * dh) / dh.")
    t = torch.as_tensor(topography).detach().cpu().to(torch.float64)
    want = tuple(shape[1:])
    if tuple(t.shape) != want:
        raise ValueError(
            f"topography needs one surface row per column, shape {want}; "
            f"got {tuple(t.shape)}")
    if not bool(torch.isfinite(t).all()):
        raise ValueError("topography holds non-finite rows")
    if float(t.min()) < 0 or float(t.max()) >= shape[0] - 1:
        raise ValueError(
            f"topography rows must lie in [0, {shape[0] - 1}) -- inside the "
            f"model, above its last row; got [{float(t.min()):g}, "
            f"{float(t.max()):g}]")
    return t


def _resolve_interfaces(interfaces, shape, topography):
    """``interfaces`` -> the internal interfaces' rows, float64 on the host, top-down: one
    ``(nx,)`` (2-D) or ``(ny, nx)`` (3-D) array of fractional rows per interface, each below
    the surface (row 0, or the topography) and the one above, and above the model's last
    row."""
    if interfaces is None:
        return None
    rows = [_resolve_topography(r, shape) for r in interfaces]
    if not rows:
        return None
    top = (topography if topography is not None
           else torch.zeros(tuple(shape[1:]), dtype=torch.float64))
    for k, r in enumerate(rows):
        above = top if k == 0 else rows[k - 1]
        if not bool((r > above).all()):
            raise ValueError(f"interface {k} must lie below the "
                             f"{'surface' if k == 0 else f'interface {k - 1}'} in every column")
    return rows


def _layer_elements(bounds, total, given):
    """Element rows per layer, top-down: ``given`` checked, or ``total`` shared by the
    layers' mean thicknesses (``bounds``: the surface, the interfaces and the last row, in
    rows), at least one each, by largest remainders. ``given`` may sum to other than
    ``total``: then the rows are thicker or thinner than the model's element height, a
    graded mesh."""
    n_layers = len(bounds) - 1
    if given is not None:
        given = [int(n) for n in given]
        if len(given) != n_layers or min(given) < 1:
            raise ValueError(f"interface_elements must give {n_layers} positive element-row "
                             f"counts, one per layer; got {given}")
        return given
    thick = [float((bounds[k + 1] - bounds[k]).mean()) for k in range(n_layers)]
    if total < n_layers:
        raise ValueError(f"{n_layers} layers need at least {n_layers} element rows; the model "
                         f"has {total}")
    share = [max(1.0, total * t / sum(thick)) for t in thick]
    out = [max(1, int(x)) for x in share]
    for k in sorted(range(n_layers), key=lambda k: share[k] - out[k], reverse=True):
        if sum(out) >= total:
            break
        out[k] += 1
    while sum(out) > total:                       # the floor of 1 overshot: take from the largest
        out[out.index(max(out))] -= 1
    return out


class _SurfaceRows:
    """The ``z_top`` a curved mesh is built from: the topography rows in
    metres, linear between columns -- so exact on them, which is where an
    even ``n_order`` puts the mesh's control nodes -- and flat across the
    absorbing layer. A class rather than a closure, so a propagator stays
    picklable."""

    def __init__(self, rows, dh, origin):
        self.z = rows * float(dh)                  # metres, (nx,) or (ny, nx)
        self.dh = float(dh)
        self.origin = tuple(origin)                # model's first (y,) x column

    def _axis(self, p, origin, n):
        c = (p.double() / self.dh - origin).clamp(0.0, n - 1)
        i0 = c.floor().long().clamp(max=n - 1)
        return i0, (i0 + 1).clamp(max=n - 1), c - i0

    def __call__(self, x, y=None):
        # float64 on the host (MPS has no float64): the coordinates move to the
        # CPU, the surface comes back in x's device and dtype.
        device, dtype = x.device, x.dtype
        z = self.z.cpu()
        x0, x1, fx = self._axis(x.cpu(), self.origin[-1], z.shape[-1])
        if y is None:
            out = z[x0] + fx * (z[x1] - z[x0])
        else:
            y0, y1, fy = self._axis(y.cpu(), self.origin[0], z.shape[0])
            lo = z[y0, x0] + fx * (z[y0, x1] - z[y0, x0])
            hi = z[y1, x0] + fx * (z[y1, x1] - z[y1, x0])
            out = lo + fy * (hi - lo)
        return out.to(device=device, dtype=dtype)


class _FlatTop:
    """A flat top at z = 0 for :func:`build_layered_quad9` and :func:`build_layered_hex27`
    (a class, so a propagator stays picklable)."""

    def __call__(self, x, y=None):
        return torch.zeros_like(x)


def _resolve_device(device, dev):
    """``device`` or ``dev``, as PropTorch takes them; the CPU when neither."""
    from sweep.core.arguments import resolve_device
    return resolve_device(device, dev, None) or "cpu"


def _lagrange(nodes, x):
    """The Lagrange basis on ``nodes`` at the points ``x``: ``(len(x),
    len(nodes))``, exactly 1/0 at a node."""
    out = torch.ones(x.numel(), nodes.numel(), dtype=torch.float64)
    for j in range(nodes.numel()):
        for k in range(nodes.numel()):
            if k != j:
                out[:, j] *= (x - nodes[k]) / (nodes[j] - nodes[k])
    return out


# --------------------------------------------------------------------------- #
# FD source names on the vector (elastic) equations. PropTorch injects a source
# by adding the wavelet to the named fields every step: into a velocity that is
# a body force along its axis, into a stress a moment-tensor component whose
# RATE is the wavelet. A SEM elastic equation has neither as a source field of
# its own -- its sources are the weak-form loads on u / v -- so the names are
# translated into the load that does the same thing.
# --------------------------------------------------------------------------- #
_FD_FORCE = {2: ("vx", "vz"), 3: ("vx", "vy", "vz")}
_FD_STRESS = {2: ("sxx", "szz", "sxz"),
              3: ("sxx", "syy", "szz", "sxy", "sxz", "syz")}
# The slot of each stress name in the moment tensor, in the order
# moment_tensor_stamp takes it: 2-D (Mxx, Mzz, Mxz), 3-D (Mxx, Myy, Mzz, Mxy,
# Mxz, Myz); a shear name drives both of its symmetric components
_MOMENT_SLOT = {2: {"sxx": 0, "szz": 1, "sxz": 2},
                3: {"sxx": 0, "syy": 1, "szz": 2, "sxy": 3, "sxz": 4, "syz": 5}}


def _pressure_to_potential_wavelet(wavelet, dt):
    """The chi source that makes ``p = -d2(chi)/dt2`` the pressure a
    pressure-form run (and PropTorch's ``Acoustic``) records for
    ``wavelet``: minus its double running sum times dt^2, one step late.
    Only a snapshot run is driven by it; seismograms come from the run the
    wavelet drives (``PropSEM.forward``), which is the same record.

    The potential form evolves chi by the same leapfrog the pressure form
    evolves its field by, so -chi_ddot obeys it with the source's negated
    second difference; the one-step lag centres that difference on the
    wavelet's own sample. Exact to round-off on a homogeneous model, up to
    the scale kappa = rho*c^2 at the source the potential form carries. A
    wavelet with a non-zero mean (or first moment) leaves chi a static (or
    ramping) offset that p does not see.
    """
    s = torch.cumsum(torch.cumsum(wavelet, dim=-1), dim=-1) * (-dt * dt)
    return torch.nn.functional.pad(s[..., :-1], (1, 0))


def _resolve_vector_source(equation, source_type, ndim):
    """``source_type`` on an elastic equation -> ``(names, force_axes, moment)``.

    Three vocabularies, all FD-shaped lists of names:

    * the equation's own source fields (``u_z``, ``v_x``, ...) and the FD
      velocity names (``vx``, ``vz``, ``vy``): a body force, one unit component
      per name -- so ``["vx", "vz"]`` is a diagonal force, not an explosion;
    * the FD stress names (``sxx``, ``szz``, ``sxz``; 3-D also ``syy``,
      ``sxy``, ``syz``): the moment tensor with a unit entry per name --
      ``["sxx", "szz"]`` is FD's 2-D explosion, ``["sxx", "syy", "szz"]`` the 3-D one.

    Returns the validated names, the force axes (``None`` for a moment
    source) and the moment tensor (``(Mxx, Mzz, Mxz)`` / ``(Mxx, Myy, Mzz, Mxy,
    Mxz, Myz)``; ``None`` for a force). A force and a moment cannot be mixed:
    they take the wavelet differently (see :class:`_Acq`), and one call drives
    one time function.
    """
    own = [s.name for s in equation.field_specs if s.supports_source]
    if not source_type:
        names = resolve_field_types(equation, None, "source")
        return names, frozenset(own.index(n) for n in names), None
    fd_force, fd_stress = _FD_FORCE[ndim], _FD_STRESS[ndim]
    name = equation.__name__
    out, axes, moment = [], {}, [0.0] * len(_MOMENT_SLOT[ndim])
    for want in source_type:
        if want in out:
            raise ValueError(f"duplicate source_type entry '{want}'")
        if want in own or want in fd_force:
            ax = own.index(want) if want in own else fd_force.index(want)
            if ax in axes:
                raise ValueError(
                    f"source_type entries '{axes[ax]}' and '{want}' are the "
                    f"same force component on {name}")
            axes[ax] = want
        elif want in fd_stress:
            moment[_MOMENT_SLOT[ndim][want]] = 1.0
        else:
            avail = [s for s in equation.field_specs if s.supports_source]
            raise ValueError(
                f"Unknown source_type entry '{want}' for {name}. Available "
                f"source_type values:\n{format_field_specs(avail)}"
                f"\nFD names: {', '.join(fd_force)} (force), "
                f"{', '.join(fd_stress)} (stress)")
        out.append(want)
    if axes and any(moment):
        raise ValueError(
            f"source_type {list(source_type)} mixes a force with a stress "
            f"source: the force takes the wavelet as itself, the stress as its "
            f"rate (as FD does), so they need two time functions. Run them as "
            f"two calls and add the records.")
    if any(moment):
        return out, None, tuple(moment)
    return out, frozenset(axes), None


def _per_source_types(source_type):
    """``source_type`` as one list of names per source (``[["u_x"], ["sxx"]]``),
    or ``None`` when it is the one list every source shares (``["u_x"]``)."""
    if (isinstance(source_type, (list, tuple)) and len(source_type) > 0
            and all(isinstance(t, (list, tuple)) for t in source_type)):
        return [list(t) for t in source_type]
    if (isinstance(source_type, (list, tuple))
            and any(isinstance(t, (list, tuple)) for t in source_type)):
        raise ValueError(
            f"source_type {source_type} mixes names with lists of names: give one "
            f"list for every source, or one list of names for all of them")
    return None


def _resolve_named_source(equation, source_type):
    """``source_type`` on an equation that declares its PropSEM source names
    (``propsem_source_names``; Biot) -> ``(names, payload, moment, mode)``.

    A name is ``(kind, values)``: ``"moment"`` adds ``(Mxx, Mzz, Mxz)`` to the
    moment tensor; the other kinds add a payload over the source fields --
    ``"velocity"`` injects into the field (the equation's ``source_mode
    "velocity"``), ``"force"`` loads its equations (``source_mode "load"``),
    ``"injection"`` goes with either. A moment takes the wavelet's integral and
    the rest the wavelet itself, so they do not mix in one call, nor do an
    injection and a load into the same fields. A name the equation lists in
    ``propsem_source_refused`` raises with its reason.
    """
    vocab = equation.propsem_source_names
    refused = getattr(equation, "propsem_source_refused", {})
    name = equation.__name__
    fields = [s.name for s in equation.field_specs if s.supports_source]
    out, payload, moment, kinds, owner = [], None, None, set(), {}
    for want in (source_type or equation.default_source_type):
        if want in out:
            raise ValueError(f"duplicate source_type entry '{want}'")
        if want in refused:
            raise NotImplementedError(
                f"source_type '{want}' on {name}: {refused[want]}")
        if want not in vocab:
            raise ValueError(
                f"Unknown source_type entry '{want}' for {name}. Available "
                f"source_type values: {', '.join(vocab)}")
        kind, val = vocab[want]
        if kind == "moment":
            moment = val if moment is None else tuple(
                a + b for a, b in zip(moment, val))
        else:
            for i, a in enumerate(val):
                if a:
                    if i in owner:
                        raise ValueError(
                            f"source_type entries '{owner[i]}' and '{want}' "
                            f"both drive {fields[i]} on {name}")
                    owner[i] = want
            payload = val if payload is None else tuple(
                a + b for a, b in zip(payload, val))
        kinds.add(kind)
        out.append(want)
    if moment is not None and payload is not None:
        raise ValueError(
            f"source_type {out} mixes a stress source with an injected field or "
            f"a force: the stress source takes the wavelet's integral (a "
            f"moment-tensor load), the others the wavelet itself, so they need "
            f"two time functions. Run them as two calls and add the records.")
    if {"velocity", "force"} <= kinds:
        raise ValueError(
            f"source_type {out} mixes an injected velocity with a force: one "
            f"moves its field after the update, the other loads the equations. "
            f"Run them as two calls and add the records.")
    mode = "load" if (moment is not None or "force" in kinds) else "velocity"
    return out, payload, moment, mode


def _resolve_snapshot_steps(nt, return_wavefield, snapshot_times,
                            snapshot_interval):
    """The steps to copy the wavefield at -- ``PropTorch``'s rule: the named
    ``snapshot_times``, every ``snapshot_interval``-th step, or every step;
    ``None`` when no wavefield is asked for."""
    if not return_wavefield:
        return None
    if snapshot_times is not None and snapshot_interval is not None:
        raise ValueError("Use either snapshot_times or snapshot_interval, not both.")
    if snapshot_times is not None:
        steps = sorted({int(t) for t in snapshot_times})
    elif snapshot_interval is not None:
        if int(snapshot_interval) < 1:
            raise ValueError("snapshot_interval must be >= 1.")
        steps = list(range(0, nt, int(snapshot_interval)))
    else:
        steps = list(range(nt))
    bad = [t for t in steps if not 0 <= t < nt]
    if bad:
        raise ValueError(
            f"Snapshot time(s) {bad} outside the valid range [0, {nt - 1}].")
    return steps


# --------------------------------------------------------------------------- #
# The unknown-option hint table. Module level because it is a constant of the
# signature, not of a call: a **kwargs catch-all silently swallowed ANY unknown
# option on both backends -- including a misspelt memory= (which then ran the
# full tape while the caller believed boundary saving was on).
# --------------------------------------------------------------------------- #
_OPTION_HINTS = {
    "record_field_every": " (PropSEM takes return_wavefield=True with "
                          "snapshot_interval= or snapshot_times=, as PropTorch "
                          "does)",
    "memory": " (a constructor option, as on PropTorch: PropSEM(..., "
              "memory=BoundarySaving(...)) or memory=Ckpt(chunks=...))",
    "bs_store_dtype": " (the constructor's memory=BoundarySaving("
                      "storage_dtype=...))",
    "bs_store_dtype_elem": " (a constructor option)",
    "checkpoint_chunk": " (the constructor's memory=Ckpt(chunks=...))",
    "compile_step": " (a constructor option, as on PropTorch: PropSEM(..., "
                    "eager_options=EagerOptions(use_compile=...)); the step is "
                    "compiled by default)",
}

# The chunk of the default memory on impl='eager', Ckpt(chunks=_DEFAULT_CKPT_CHUNK);
# see PropSEM._default_memory. Measured on an A100, one forward+backward call of
# 2-D elastic at 201x401, nt=1000: chunks 8 / 32 / 100 take 0.51 / 0.61 / 0.81 s
# (the full tape 1.24 s); at 801x1601, nt=500: 1.27 / 1.47 / 2.16 s (full 1.13 s).
_DEFAULT_CKPT_CHUNK = 8

# The memory strategy a PropSEM built without memory= takes in place of
# _default_memory's; None keeps that. test/conftest.py sets Full(): the suite's
# memory=None meant the full tape when it was written.
_DEFAULT_MEMORY = None

# The EagerOptions a PropSEM built without eager_options= runs with; None is
# EagerOptions()'s defaults, PropTorch's. test/conftest.py sets an uncompiled
# one: compiling every propagator of the suite would cost CI hours on CPU.
_DEFAULT_EAGER_OPTIONS = None

# Constructor keywords that were renamed or removed, with what replaces them:
# a TypeError naming the replacement instead of Python's bare one.
_CTOR_HINTS = {
    "abcn_elements": "abcn= in grid cells (abcn_elements * n_order)",
    "use_compile": "eager_options=EagerOptions(use_compile=...), as on PropTorch",
    "compile_step": "eager_options=EagerOptions(use_compile=...), as on PropTorch",
    "model_padding": "nothing: the absorbing layer is always added outside "
                     "the model, as on PropTorch",
}


def _reject_unsupported(self, kwargs, *, adj,
                        return_wavefield, models,
                        snapshot_times=None, snapshot_interval=None):
    """The argument rejections of one ``_forward_fields`` call, IN ORDER.

    The order is contract: each raise has (or could have) a test pinning its
    exception type and message, and several can fire on the same call. Kept as
    one straight-line helper for exactly that reason: a dict-driven table would
    make the winner depend on iteration order.
    """
    if kwargs:
        det = "; ".join(k + _OPTION_HINTS.get(k, "") for k in sorted(kwargs))
        raise TypeError(
            f"PropSEM.forward got unknown option(s): {det}. Every "
            f"supported option is a named parameter -- check the "
            f"signature; a typo here used to be silently ignored.")
    if adj:
        raise NotImplementedError(
            "PropSEM produces gradients via autograd; adj=True is not supported.")
    if return_wavefield:
        if self._use_c:
            raise NotImplementedError(
                "return_wavefield needs impl='eager': the CUDA kernels run the "
                "whole time loop inside one call and keep no intermediate "
                "state to copy out.")
        # the default strategy gives way: snapshots run the full tape
        if self._memory == "boundary" and self._memory_explicit:
            raise ValueError(
                "return_wavefield is not available with memory=BoundarySaving() "
                "-- the forward state is discarded and reconstructed.")
        if self._ckpt_chunk and self._memory_explicit:
            raise ValueError(
                "return_wavefield is not available with memory=Ckpt() -- the "
                "checkpointed rollout keeps one state per chunk, not per step.")
    elif snapshot_times is not None or snapshot_interval is not None:
        # PropTorch ignores these without return_wavefield; here they are
        # refused, since a caller who passed them expects snapshots back
        raise ValueError(
            "snapshot_times / snapshot_interval need return_wavefield=True.")
    # `not models` on a multi-element tensor raises RuntimeError first -- that
    # is why a bare-tensor `models` never reaches the tensor branches of
    # _resolve_model_batch / _dd3d_route. Keep the expression as written.
    if not models or len(models) != len(self.model_names):
        raise ValueError(f"this equation needs models={self.model_names}.")


# --------------------------------------------------------------------------- #
# One call's acquisition. Built once so the two backends cannot disagree on
# any of it -- the shot count, the source coordinates in metres, which wavelet
# each shot gets and the receiver batch are read by the DD route, the CUDA
# route and the eager factory alike, and a second normalisation is how they
# would drift. The dd._StripCtx placement and shape (slots, one __init__ that
# validates, no compute).
# --------------------------------------------------------------------------- #
class _Acq:
    """Sources, receivers and wavelet of one ``_forward_fields`` call,
    normalised into ``(nshots, shot_src, wav_per_shot, receivers)``.

    Source acquisition mirrors the FD ``PropTorch`` (``_normalize_io``):

    * **A** ``sources=(nshots, nd)`` -- naive multi-shot, 1 source/shot;
      ``wavelet=(nt,)`` shared [A1] or ``(nshots, nt)`` per-shot [A2].
    * **B** ``sources=(1, nsrc, nd)`` -- source encoding, 1 super-shot of
      ``nsrc`` superposed sources; ``wavelet=(nt,)`` shared or ``(nsrc, nt)``
      per-source, threaded down 2-D and injected as
      ``sum_k stamp_k(x) * wavelet[k, n]`` (single super-shot wavefield).

    ``wav_per_shot`` for A1 is ``[wavelet] * nshots`` -- the SAME object per
    shot, not a comprehension: ``_forward_c`` reads that object identity to
    choose the shared ``(nt,)`` C entry over the stacked ``(B, nt)`` one.
    """

    # No back-reference to the propagator and no spare copies of the inputs:
    # everything a caller reads is below, and dead state on a context object
    # is how two readers start disagreeing about which copy is current.
    __slots__ = ("sv", "receivers", "nshots", "shot_src", "wav_per_shot")

    def __init__(self, prop, wavelet, sources, receivers, source_vector,
                 potential_wavelet=False):
        nd = prop.ndim
        # elastic body-force direction (default unit vertical force, z = last).
        # FIRST, before any coercion: a bad source_vector override must keep
        # raising ahead of a bad sources/receivers shape, as it does today.
        self.sv = prop._source_vector(source_vector)

        sources = torch.as_tensor(sources)
        receivers = torch.as_tensor(receivers)
        if not torch.is_tensor(wavelet):
            wavelet = torch.as_tensor(wavelet)
        # sources/receivers stay where they are -- _coords reads them host-side
        wavelet = wavelet.to(device=prop.dev, dtype=prop.dtype)
        each = prop._src_each
        if each is not None:
            # a source_type per source: one super-shot of exactly those sources
            if not (sources.dim() == 3 and tuple(sources.shape[:2]) == (1, len(each))
                    and sources.shape[2] == nd):
                raise ValueError(
                    f"source_type gives {len(each)} sources a type each, so sources "
                    f"must be (1, {len(each)}, {nd}), the sources of one run; got "
                    f"{tuple(sources.shape)}")
            moment = [e[2] for e in each]
            if any(moment):
                # the stress sources' moment rates -> moments (as below), row by row
                if wavelet.dim() == 1:
                    wavelet = wavelet.expand(len(each), -1)
                rows = torch.tensor(moment, device=wavelet.device)[:, None]
                wavelet = torch.where(rows, torch.cumsum(wavelet, dim=-1) * prop.dt,
                                      wavelet)
        if prop._src_moment is not None:
            # A stress source_type means what it means on PropTorch, which adds
            # the wavelet to the stress every step: the wavelet is the moment
            # RATE. The moment-tensor load is driven by the moment, its time
            # integral -- without it the record is one time derivative off
            # FD's. Done here, once, so every backend sees the same series.
            wavelet = torch.cumsum(wavelet, dim=-1) * prop.dt
        if potential_wavelet:
            # a snapshot run: the fields themselves must be chi / u
            wavelet = _pressure_to_potential_wavelet(wavelet, prop.dt)

        if sources.dim() == 2 and sources.shape[1] == nd:              # mode A
            nshots = sources.shape[0]
            shot_src = [[xz] for xz in prop._coords_rows(sources)]
            if wavelet.dim() == 1:
                wav_per_shot = [wavelet] * nshots
            elif wavelet.dim() == 2 and wavelet.shape[0] == nshots:
                wav_per_shot = [wavelet[b] for b in range(nshots)]
            else:
                raise ValueError(
                    f"multi-shot wavelet must be (nt,) or (nshots={nshots}, nt); "
                    f"got {tuple(wavelet.shape)}")
        elif sources.dim() == 3 and sources.shape[0] == 1 and sources.shape[2] == nd:
            nshots, nsrc = 1, sources.shape[1]                         # mode B
            shot_src = [prop._coords_rows(sources[0])]
            if wavelet.dim() == 1 or (wavelet.dim() == 2 and wavelet.shape[0] == nsrc):
                wav_per_shot = [wavelet]      # 1-D shared; (nsrc, nt) per-source
            else:
                raise ValueError(
                    f"source-encoding wavelet must be (nt,) or (nsrc={nsrc}, nt); "
                    f"got {tuple(wavelet.shape)}")
        else:
            raise ValueError(
                f"sources must be (nshots, {nd}) [multi-shot] or (1, nsrc, {nd}) "
                f"[source encoding]; got {tuple(sources.shape)}")
        self.nshots, self.shot_src, self.wav_per_shot = (
            nshots, shot_src, wav_per_shot)

        if receivers.dim() != 3 or receivers.shape[-1] != nd:
            raise ValueError(
                f"receivers must be (B, nrec, {nd}); got {tuple(receivers.shape)}")
        if receivers.shape[0] == 1 and nshots > 1:
            # a VIEW: every shot then shares one receiver row, which is what
            # makes _forward_c's row dedupe (and so its shot batch) fire
            receivers = receivers.expand(nshots, -1, -1)
        elif receivers.shape[0] != nshots:
            raise ValueError(
                f"receivers batch {receivers.shape[0]} must be 1 or match "
                f"nshots {nshots}.")
        self.receivers = receivers
        prop._refuse_above_surface(sources, "source")
        prop._refuse_above_surface(receivers, "receiver")

    def check_pershot(self, pershot_eqs):
        """Per-shot models must carry one equation per shot."""
        if pershot_eqs is not None and len(pershot_eqs) != self.nshots:
            raise ValueError(
                f"per-shot models carry B={len(pershot_eqs)} but the sources "
                f"define nshots={self.nshots}; they must match (or drop the "
                f"model batch axis to share one model).")




class _PlaneWaveShot:
    """The acquisition of a plane-wave call, as the eager runners read an :class:`_Acq`:
    one shot, the band's loads its per-source wavelet."""

    __slots__ = ("receivers", "nshots", "wav_per_shot")

    def __init__(self, receivers, loads):
        self.receivers, self.nshots, self.wav_per_shot = receivers, 1, [loads]


def _minus_kappa(eq):
    """``-(lambda + 2 mu / 3)`` on a solid's elements: the factor of ``div u`` in the pressure
    SPECFEM's seismograms take (plane strain in 2-D). The moduli the step uses, else from the
    velocities (the fluid-solid form's solid is ``eq.el``)."""
    el = getattr(eq, "el", eq)
    if hasattr(el, "_lam") and hasattr(el, "_mu"):
        return -(el._lam + (2.0 / 3.0) * el._mu)
    return -el.rho_e * (el.vp_e ** 2 - (4.0 / 3.0) * el.vs_e ** 2)


@dataclasses.dataclass(frozen=True)
class _Imported:
    """What :meth:`PropSEM.from_mesh` was given beside the mesh."""
    mesh: object
    pml: object
    wall: tuple          # the face set of the absorbing layer's outer wall, if any


def mesh_on(mesh, device, dtype):
    """``mesh`` with its tensors on ``device``, its floating ones in ``dtype`` (the same
    object when they already are)."""
    dev = torch.device(device)
    if mesh.x_e.device == dev and mesh.x_e.dtype == dtype:
        return mesh
    out = {}
    for f in dataclasses.fields(mesh):
        v = getattr(mesh, f.name)
        if torch.is_tensor(v):
            out[f.name] = v.to(device=dev, dtype=dtype if v.is_floating_point() else v.dtype)
        elif isinstance(v, dict):
            out[f.name] = {k: t.to(dev) if torch.is_tensor(t) else t for k, t in v.items()}
        elif dataclasses.is_dataclass(v) and not isinstance(v, type):
            out[f.name] = type(v)(**{g.name: getattr(v, g.name).to(dev)
                                     if torch.is_tensor(getattr(v, g.name))
                                     else getattr(v, g.name) for g in dataclasses.fields(v)})
    return dataclasses.replace(mesh, **out)


class PropSEM:
    """SEM propagator with the FD ``PropTorch`` constructor and call.

    The options PropTorch has mean what they mean there: ``shape`` is the
    model and ``abcn`` (grid cells, whole elements: a multiple of
    ``n_order``; default ten elements) the absorbing layer added outside it;
    ``free_surface`` takes PropTorch's edge spec (default ``False``) and
    ``topography`` its per-column surface rows; ``interfaces`` are internal
    interfaces given the same way, top-down, which the curved mesh (Quad9 in
    2-D, Hex27 in 3-D) follows in ``interface_elements`` element rows (layers)
    per layer (default: by the layers' mean thicknesses), see
    :meth:`layered_model` -- counts summing to other than the model's
    ``(nz - 1) / n_order`` rows grade the mesh (taller or shorter rows than the
    model's, see :func:`~sweep.sem.suggest_grading`), and in 2-D
    ``interface_coarsening`` widens a layer's elements to that many of the
    model's (1, 2, 4, ...; neighbouring layers equal or a factor 2 apart),
    joined through doubling layers (:mod:`sweep.sem.mesh.doubling`); ``memory`` is ``Full()``,
    ``BoundarySaving(storage_dtype=...)`` or ``Ckpt(chunks=...)``; ``impl``
    ``None`` is ``'auto'``; ``eager_options`` is an ``EagerOptions`` (or its dict)
    for ``impl='eager'``, the step compiled unless ``use_compile=False``; ``nt``
    may be left to the wavelet; ``device`` or ``dev``. The rest is the SEM's
    own: the equation class and ``n_order``, ``f_dominant`` (the C-PML's
    frequency), ``density`` (the fixed density of
    :class:`AcousticPotentialSEM2D`), ``bs_band_mode`` and
    ``bs_store_dtype_elem`` (what boundary saving keeps of the C-PML band,
    and at what precision its element histories on ``impl='c'``), and
    ``equation_options``, the equation's own ``build`` keywords (e.g. Biot's
    ``viscous_q``).
    """

    def __init__(
        self,
        equation=AcousticSEM2D,
        *,
        shape,
        dh,
        dt,
        nt=None,
        n_order: int = 4,
        abcn=None,
        free_surface=False,
        topography=None,
        interfaces=None,
        interface_elements=None,
        interface_coarsening=None,
        memory=None,
        f_dominant: float = 10.0,
        impl=None,
        eager_options=None,
        device=None,
        dev=None,
        dtype: torch.dtype = torch.float32,
        density: float = 1000.0,
        bs_band_mode: str = "full",
        bs_store_dtype_elem=None,
        source_type=None,
        receiver_type=None,
        equation_options=None,
        **kwargs,
    ):
        if kwargs:
            det = "; ".join(k + (f" (now {_CTOR_HINTS[k]})" if k in _CTOR_HINTS else "")
                            for k in sorted(kwargs))
            raise TypeError(f"PropSEM got unknown option(s): {det}")
        if bs_band_mode not in ("full", "rim"):
            raise ValueError(
                f"bs_band_mode must be 'full' or 'rim', got {bs_band_mode!r}")
        # What boundary saving stores of the C-PML region: the whole band
        # ("full") or only its first element layer, the one touching the model
        # ("rim", one element thick instead of abcn). Both give the full-tape
        # gradient over the whole model; the band beyond that layer is not in
        # the gradient (_interp_to_gll). See
        # sweep.sem.boundary_saving.band_from_active.
        self.bs_band_mode = bs_band_mode
        shape = tuple(int(s) for s in shape)
        self.n_order = int(n_order)
        self.abcn = _resolve_abcn(abcn, self.n_order)
        # the C-PML builders and the DD strips count the layer in elements
        self.abcn_elements = self.abcn // self.n_order
        self._resolve_equation(equation, shape, self.abcn_elements,
                               source_type, receiver_type, equation_options)

        if any((n - 1) % self.n_order for n in shape):
            raise ValueError(
                f"every (n-1) in shape {shape} must be divisible by "
                f"n_order = {self.n_order} to tile the grid exactly.")

        self.equation = equation
        self.shape = shape                        # the model grid
        self.dh = float(dh)
        self.dt = float(dt)
        # the wavelet's length, set by every call; a given nt is checked
        self._nt_given = None if nt is None else int(nt)
        self.nt = self._nt_given
        self.topography = _resolve_topography(topography, shape)
        self.interfaces = _resolve_interfaces(interfaces, shape, self.topography)
        if interface_elements is not None and self.interfaces is None:
            raise ValueError("interface_elements gives the element rows of the layers that "
                             "interfaces cut; it needs interfaces")
        self._interface_elements = interface_elements
        if interface_coarsening is not None and self.interfaces is None:
            raise ValueError("interface_coarsening gives the element widths of the layers "
                             "that interfaces cut; it needs interfaces")
        self._interface_coarsening = interface_coarsening
        # resolved to a tuple of side names; an empty tuple is falsey, so the
        # places that ask "is there a free surface at all" keep working
        self.free_surface = _resolve_free_surface(
            free_surface, self.ndim, self.topography is not None)
        self.f_dominant = float(f_dominant)
        self.dev = _resolve_device(device, dev)
        self.dtype = dtype

        from sweep.propagator.options import as_memory_strategy
        memory = as_memory_strategy(memory)
        doubled = interface_coarsening is not None and len(set(interface_coarsening)) > 1
        self._select_backend(equation, impl, self.dev, density, memory, doubled)
        self.eager_options = self._resolve_eager_options(eager_options)
        self._resolve_memory(memory, bs_store_dtype_elem)
        self._check_compile_mode()
        if self._use_c:
            # from the ORDER, not from the mesh: PropSEM.mesh is lazy on
            # purpose (the DD ranks must never materialise the global one --
            # test_sem_dd_consts_contract pins that), and the bound is on
            # ngll**ndim, which needs neither
            from .prop_c import check_block_size
            check_block_size(self.n_order, self.ndim)

        self._construct_mesh(equation, shape, self.n_order, self.topography,
                             dtype, self.dev)
        # PropTorch's illumination switch (sweep.sem.illumination): off by
        # default; when on, each call's source / receiver illumination is read
        # back from source_illumination / receiver_illumination
        self.compute_illumination = False
        self._illumination = None

    # the mesh a propagator was given (from_mesh), or None for one built from a grid
    _imported = None

    #: the equations :meth:`from_mesh` runs: on a mesh whose elements are turned any way,
    #: their boundary conditions are given by named sets of faces
    FROM_MESH_EQUATIONS = ("AcousticPotentialSEM2D", "ElasticSEM2DDeformed",
                           "AcousticElasticSEM2D", "ElasticSHSEM2DDeformed",
                           "ViscoElasticSEM2DDeformed")

    @classmethod
    def from_mesh(cls, equation, mesh, *, dt, nt=None, free_surface=(), pml=None,
                  f_dominant: float = 10.0, memory=None, impl=None, eager_options=None,
                  device=None, dev=None, dtype: torch.dtype = torch.float32,
                  bs_band_mode: str = "full", bs_store_dtype_elem=None, source_type=None,
                  receiver_type=None, equation_options=None, pressure_wavelet=None):
        """A propagator on a mesh given as it is, rather than built from a model grid.

        ``mesh`` is a 2-D :class:`~sweep.sem.mesh.conforming.ConformingQuad9Mesh` (from
        :func:`~sweep.sem.mesh.conforming.conforming_quad9`, its elements turned any way
        with ``upright=False``; or :func:`sweep.sem.io.specfem_sweep.to_sweep` for a
        SPECFEM2D case). The models are given on its GLL nodes, ``(E, ngll, ngll)``, and
        sources and receivers in its coordinates (metres, ``x`` then ``z``, ``z`` down).

        ``free_surface`` names the mesh's face sets (``mesh.faces``) that are
        pressure-release (``chi = 0``) in a fluid; a solid's free faces need nothing (the
        weak form leaves them traction-free), and so does every face named nowhere.
        ``pml`` is SPECFEM2D's absorbing layer, element by element
        (:class:`~sweep.sem.cpml.specfem.PMLElements`): the damping is SPECFEM2D's, with
        ``f_dominant`` its largest source frequency (``ALPHA_MAX_PML = pi f0_max``), and
        the layer's outer faces are a rigid wall (``u = 0``, ``chi = 0``).

        The equation is one of :attr:`FROM_MESH_EQUATIONS`; their models are
        ``[vp, rho]`` (:class:`AcousticPotentialSEM2D`, variable density), ``[vs, rho]``
        (:class:`ElasticSHSEM2DDeformed`, SH waves), ``[vp, vs, rho, Qkappa, Qmu]``
        (:class:`ViscoElasticSEM2DDeformed`, whose fit and reading of the velocities are its
        ``equation_options``) and ``[vp, vs, rho]``. On the fluid-solid equation
        ``source_type`` may name the solid's ``u_x`` / ``u_z`` (a force) as well as ``chi``.
        The layer's damping in a solid is designed for its largest ``vp`` (SPECFEM2D's), or
        ``pml.vp_max_solid`` when given: an SH model has no ``vp``, and without it the
        damping takes its ``vs``.

        ``pressure_wavelet``: the potential forms take the wavelet as the pressure source
        by default, as the constructor's do (``None`` keeps the equation's convention);
        ``False`` drives the source fields with the wavelet itself (``chi``'s load, a
        force), as SPECFEM2D does. The rest of the options are the constructor's. What
        reads a model grid -- grid models, snapshots on the grid, plane waves,
        illumination, domain decomposition -- is refused.
        """
        from .mesh.conforming import ConformingQuad9Mesh, face_nodes
        if equation.__name__ not in cls.FROM_MESH_EQUATIONS:
            raise NotImplementedError(
                f"PropSEM.from_mesh runs {', '.join(cls.FROM_MESH_EQUATIONS)}; "
                f"{equation.__name__} reads the boundary by the sides of a box (or is not "
                f"checked on a mesh turned any way)")
        if not isinstance(mesh, ConformingQuad9Mesh):
            raise TypeError("PropSEM.from_mesh takes a ConformingQuad9Mesh "
                            "(sweep.sem.mesh.conforming.conforming_quad9)")
        if isinstance(free_surface, str):
            free_surface = (free_surface,)
        free_surface = tuple(free_surface)
        unknown = [n for n in free_surface if n not in mesh.faces]
        if unknown:
            raise ValueError(f"free_surface {unknown} are not face sets of the mesh "
                             f"({sorted(mesh.faces)})")
        if bs_band_mode not in ("full", "rim"):
            raise ValueError(f"bs_band_mode must be 'full' or 'rim', got {bs_band_mode!r}")
        self = cls.__new__(cls)
        self.bs_band_mode = bs_band_mode
        self.n_order = int(mesh.n_order)
        has_pml = pml is not None and pml.any
        if pml is not None and pml.region.numel() != mesh.n_elements:
            raise ValueError(f"pml flags {pml.region.numel()} elements, the mesh has "
                             f"{mesh.n_elements}")
        # whole elements of absorbing layer, as a flag: the layer is pml's, not abcn wide
        self.abcn_elements = 1 if has_pml else 0
        self.abcn = self.abcn_elements * self.n_order
        coupled = getattr(equation, "propsem_source", None) is not None
        self._resolve_equation(equation, (2, 2), self.abcn_elements,
                               None if coupled else source_type, receiver_type,
                               equation_options)
        if coupled and source_type is not None:
            # a payload over every source field: a force into the solid as well as
            # the scalar into the fluid (the stamp meets the fields one by one)
            names = [f.name for f in equation.field_specs if f.supports_source]

            def payload(entry):
                bad = [n for n in entry if n not in names]
                if bad or not entry:
                    raise ValueError(f"source_type {list(entry)} on {equation.__name__}: "
                                     f"the source fields are {names}")
                if "chi" in entry and len(entry) > 1:
                    # a point is in the fluid or in the solid: one of the two
                    # loads would be on nodes its field does not move
                    raise ValueError("source_type mixes the fluid's chi with the solid's "
                                     "displacement at one source: give them as two "
                                     "sources, a source_type each")
                return tuple(1.0 if n in entry else 0.0 for n in names)

            per = _per_source_types(source_type)
            if per is None:
                self.source_type = list(source_type)
                self._src_payload = payload(source_type)
            else:
                self.source_type = per
                self._src_each = [("force", payload(e), False) for e in per]
        if pressure_wavelet is not None:
            if pressure_wavelet and not self._pressure_wavelet:
                raise ValueError(f"{equation.__name__} has no pressure-source convention: "
                                 f"its wavelet drives its source fields")
            self._pressure_wavelet = bool(pressure_wavelet)
            self._recv_identity = (
                not self._pressure_wavelet and not self._spatial
                and self._recv_base == self.receiver_type
                and all(op is None for _, op in self._recv_plan))
        if getattr(equation, "takes_density", False):
            self.model_names = ["vp", "rho"]          # the density is a model here
        self.equation = equation
        self.shape = None
        self.dh = None
        self.dt = float(dt)
        self._nt_given = None if nt is None else int(nt)
        self.nt = self._nt_given
        self.topography = self.interfaces = None
        self._interface_elements = self._interface_coarsening = None
        self.free_surface = free_surface
        self.f_dominant = float(f_dominant)
        self.dev = _resolve_device(device, dev)
        self.dtype = dtype
        from sweep.propagator.options import as_memory_strategy
        memory = as_memory_strategy(memory)
        # nodes of an unstructured mesh are shared by any number of elements, as in a
        # doubling layer's bricks: the kernels that take those
        self._select_backend(equation, impl, self.dev, 1000.0, memory, doubled=True)
        self.eager_options = self._resolve_eager_options(eager_options)
        self._resolve_memory(memory, bs_store_dtype_elem)
        self._check_compile_mode()
        if self._use_c:
            from .prop_c import check_block_size
            check_block_size(self.n_order, self.ndim)
        mesh = mesh_on(mesh, self.dev, dtype)
        wall = ()
        if has_pml:
            # the layer's outer wall as a face set of its own: chi = 0 there in a fluid
            # (pml_init.F90 pins its fluid and solid outer nodes alike)
            if "pml_outer" in mesh.faces:
                raise ValueError("the mesh already has a face set 'pml_outer'")
            f = pml.outer_faces.to(mesh.ibool.device)
            f = f[pml.region.to(f.device)[f[:, 0]] > 0] if f.numel() else f
            mesh = dataclasses.replace(mesh, faces={**mesh.faces, "pml_outer": f})
            wall = ("pml_outer",)
        self._imported = _Imported(mesh=mesh, pml=pml if has_pml else None, wall=wall)
        self._mesh_kind = mesh_kind(equation)
        self._mesh_build = None
        self._mesh = mesh
        self._layout = None
        self._g_map = None
        self._g_pad = None
        self._gll_shape = tuple(mesh.x_e.shape)
        self._pad0 = [0, 0]
        self._elems_pad = None
        self._layer_rows = None
        self.compute_illumination = False
        self._illumination = None
        return self

    @property
    def source_illumination(self):
        """The last call's ``sum_t |a|^2`` in its models' shape, or ``None``
        (see :mod:`sweep.sem.illumination`)."""
        return None if self._illumination is None else self._illumination.source()

    @property
    def receiver_illumination(self):
        """The last call's ``sum_t |lambda|^2`` once its backward has run, or
        ``None`` (see :mod:`sweep.sem.illumination`)."""
        return None if self._illumination is None else self._illumination.receiver()

    def _resolve_memory(self, memory, bs_store_dtype_elem):
        """``memory`` as PropTorch takes it -> the three run knobs the paths
        read: ``_memory`` (``None`` or ``'boundary'``), ``_bs_store`` (the
        ring's storage dtype; ``None`` keeps the compute precision) and
        ``_ckpt_chunk`` (steps per checkpointed chunk). What PropSEM cannot
        do is refused, never dropped. ``memory=None`` takes PropTorch's default
        strategy (see ``_default_memory``); ``memory_strategy`` names the one
        in force, as on PropTorch."""
        from sweep.propagator.options import (BoundarySaving, Ckpt, Full,
                                              as_memory_strategy)
        m = as_memory_strategy(memory)
        self._memory_explicit = m is not None
        self.memory = m if m is not None else self._default_memory()
        m = self.memory
        self.memory_strategy = ("boundary" if isinstance(m, BoundarySaving) else
                                "ckpt" if isinstance(m, Ckpt) else "full")
        self._memory = self._bs_store = self._ckpt_chunk = None
        refusal = getattr(self.equation, "bs_refusal", None)
        if isinstance(m, BoundarySaving) and refusal:
            raise NotImplementedError(refusal)

        def unsupported(obj, keep):
            return [f.name for f in dataclasses.fields(obj)
                    if f.name not in keep and getattr(obj, f.name) != f.default]

        if isinstance(m, BoundarySaving):
            bad = unsupported(m, ("storage_dtype",))
            if bad:
                raise NotImplementedError(
                    f"PropSEM's boundary saving keeps its ring on the device "
                    f"and takes storage_dtype only; BoundarySaving("
                    f"{', '.join(b + '=...' for b in bad)}) is not supported.")
            if m.storage_dtype == "fp16":
                raise NotImplementedError(
                    "PropSEM's boundary rings take storage_dtype 'fp32', 'bf16' or "
                    "'int8'; fp16 is not supported (a plain fp16 cast flushes the "
                    "SEM's small field values to zero; bf16 has fp32's range).")
            self._memory = "boundary"
            # 'fp32', the default, is "no compression": the compute dtype
            self._bs_store = None if m.storage_dtype == "fp32" else m.storage_dtype
        elif isinstance(m, Ckpt):
            bad = unsupported(m, ("chunks",))
            if bad:
                raise NotImplementedError(
                    f"PropSEM checkpoints in chunks of steps on the device and "
                    f"takes chunks only; Ckpt({', '.join(b + '=...' for b in bad)}) "
                    f"is not supported.")
            if self._use_c:
                from .prop_c import c_checkpoint_supported
                if not c_checkpoint_supported(self.equation):
                    raise NotImplementedError(
                        "Ckpt chunks the eager autograd tape; impl='c' keeps the "
                        f"whole history for {self.equation.__name__} or saves the "
                        "boundary (BoundarySaving()), and has no tape to chunk. "
                        "The velocity-stress classes checkpoint on impl='c' too.")
            self._ckpt_chunk = int(m.chunks)
        if self.bs_band_mode != "full" and self._memory != "boundary":
            raise ValueError(
                f"bs_band_mode={self.bs_band_mode!r} sets what boundary saving "
                f"keeps of the C-PML band; it needs memory=BoundarySaving().")
        if bs_store_dtype_elem is not None:
            if self._memory != "boundary" or not self._use_c:
                raise ValueError(
                    "bs_store_dtype_elem is the precision of the element "
                    "histories impl='c' boundary saving keeps; it needs "
                    "impl='c' and memory=BoundarySaving().")
        self._bs_store_elem = bs_store_dtype_elem

    def _default_memory(self):
        """PropTorch's default strategy: boundary saving on ``impl='c'`` where its
        kernels run it, else checkpoints in chunks of ``C_CHECKPOINT_CHUNK`` steps
        where they take them (the velocity-stress classes), else the full tape;
        checkpointing on eager -- in chunks of
        ``_DEFAULT_CKPT_CHUNK`` steps, which the CUDA-graph rollout runs faster
        than ``Ckpt()``'s 100 (it rebuilds its graphs per call, at a cost that
        grows with the chunk). A CUDA-graph compile mode on CUDA takes the full
        tape, the one memory mode it works with (``_check_compile_mode``)."""
        from sweep.propagator.options import BoundarySaving, Ckpt, Full
        if _DEFAULT_MEMORY is not None:
            return dataclasses.replace(_DEFAULT_MEMORY)
        if self._use_c:
            from .prop_c import (C_CHECKPOINT_CHUNK, c_boundary_saving_supported,
                                 c_checkpoint_supported)
            if c_boundary_saving_supported(self.equation, self.abcn_elements > 0):
                return BoundarySaving()
            # the velocity-stress kernels keep their histories per chunk: the
            # save-all of a long record outgrows the device (sweep.sem.drivers.vs_chunks)
            if c_checkpoint_supported(self.equation):
                return Ckpt(chunks=C_CHECKPOINT_CHUNK)
            return Full()
        if (self.eager_options.use_compile
                and self.eager_options.compile_mode in ("reduce-overhead", "max-autotune")
                and torch.device(self.dev).type == "cuda"):
            return Full()
        return Ckpt(chunks=_DEFAULT_CKPT_CHUNK)

    @staticmethod
    def _absorbing_alternatives(equation):
        """For the refusal of an ``abcn``: the classes of the same medium that
        take an absorbing layer. They are not ``equation`` with a C-PML -- the
        3-D ones are the velocity-stress form -- and the message says so."""
        from .equations import alternatives, named
        other = alternatives(equation, cpml=True)
        if not other:
            return ""
        return (f" The classes of this medium that take an absorbing layer: "
                f"{named(other)}. A class of another formulation or mesh is "
                f"another discretisation and does not give the same numbers.")

    @staticmethod
    def _topography_alternatives(equation):
        """For the refusal of a ``topography``: the curved-mesh classes of the
        same medium and formulation, else of the same medium."""
        from .equations import alternatives, named, summary
        same = alternatives(equation, topography=True,
                            formulation=summary(equation)["formulation"])
        if same:
            return f" That is: {named(same)}."
        other = alternatives(equation, topography=True)
        if other:
            return (f" There is none of this formulation; the classes of this "
                    f"medium that take a topography: {named(other)}.")
        return ""

    def _resolve_equation(self, equation, shape, abcn_elements, source_type, receiver_type,
                          equation_options=None):
        """Derive and validate everything PropSEM needs from the equation:
        mesh family vs shape, the model list, what build()'s signature can
        carry, the calling convention, and the field-role selections.
        Raises at construction for anything the first forward would
        otherwise turn into a confusing error."""
        self.ndim = len(shape)
        # Support is a PROPERTY of the equation, not membership of a list here.
        # There used to be five hand-kept tuples (_ACOUSTIC_2D, _ACOUSTIC,
        # _ELASTIC_2D, _ELASTIC_3D, _DEFORMED_3D) answering overlapping
        # questions, and an equation missing from one of them failed in a
        # different way than missing from another. Two derived facts replace
        # them: which mesh family build() takes, and which models it wants.
        kind = mesh_kind(equation)
        if MESH_NDIM[kind] != self.ndim:
            from .equations import alternatives, named
            other = alternatives(equation, ndim=self.ndim)
            raise ValueError(
                f"{equation.__name__} builds on a {kind} mesh "
                f"({MESH_NDIM[kind]}-D); shape {shape} is {self.ndim}-D."
                + (f" Its {self.ndim}-D counterparts: {named(other)}."
                   if other else ""))
        # Positional models of build(), MINUS the ones PropSEM supplies
        # itself (see propsem_models). Deriving the raw signature here would
        # be more faithful to build() and would break the density= contract.
        self.model_names = propsem_models(equation)
        # PropSEM drives build() one generic way: positional models, plus
        # `dirichlet` for the acoustic forms and a single `cpml`. An equation
        # whose signature needs something else (the fluid-solid form wants
        # cpml_ac AND cpml_el) cannot be driven through it. Detect that from
        # the signature HERE, so it is a clear refusal at construction rather
        # than a TypeError from inside the first forward.
        import inspect as _inspect
        _params = _inspect.signature(equation.build).parameters
        _kw = {q.name for q in _params.values() if q.kind is q.KEYWORD_ONLY}
        _split = set(getattr(equation, "cpml_builders", None) or ())
        # the rest of build()'s keywords are the equation's own options, which
        # ``equation_options`` sets (Biot's viscous_q); a required one PropSEM
        # cannot supply is refused
        _own = _kw - {"cpml", "dirichlet", "domain", "free_top"} - _split
        self._eq_options = dict(equation_options or {})
        _bad = sorted(set(self._eq_options) - _own)
        if _bad:
            raise TypeError(
                f"equation_options {_bad} are not options of "
                f"{equation.__name__}.build; it takes {sorted(_own) or 'none'}")
        _unsupported = {k for k in _own - set(self._eq_options)
                        if _params[k].default is _params[k].empty}
        if _unsupported:
            raise NotImplementedError(
                f"{equation.__name__}.build takes keyword argument(s) "
                f"{sorted(_unsupported)} that PropSEM does not supply. Use "
                f"SEMPropagator directly for this equation.")
        if abcn_elements and "cpml" not in _kw and not _split:
            raise NotImplementedError(
                f"{equation.__name__}.build takes no `cpml` argument, so it "
                f"cannot carry PropSEM's absorbing layer. Pass "
                f"abcn=0 for a bare reflecting box, or use "
                f"SEMPropagator directly."
                + self._absorbing_alternatives(equation))

        # "acoustic" here means the FD-facing calling convention: ONE source
        # field, so a scalar source and a single receiver component. Read off
        # field_specs rather than a name-based tuple -- AcousticPotentialSEM2D
        # takes (vp, rho) and is still acoustic in this sense.
        self.is_acoustic = sum(
            f.supports_source for f in equation.field_specs) == 1

        # Which fields the sources drive and the receivers sample, by name --
        # the FD ``source_type`` / ``receiver_type`` convention.
        _stamp = getattr(equation, "propsem_source", None)
        n_src = sum(f.supports_source for f in equation.field_specs)
        # a plane wave carries its own load, which a source_type would not reach
        self._source_type_given = source_type is not None
        # the vector equations (a force with one component per axis) also
        # take the FD names; see _resolve_vector_source
        self._src_force_axes, self._src_moment = None, None
        self._src_payload, self._src_mode = None, None
        self._n_src = n_src
        # one list of names per source (_resolve_per_source): the shared
        # attributes keep the equation's defaults, _src_each says the rest
        per = _per_source_types(source_type)
        one = None if per is not None else source_type
        self._src_each = None
        if getattr(equation, "propsem_source_names", None):
            (self.source_type, self._src_payload, self._src_moment,
             self._src_mode) = _resolve_named_source(equation, one)
        elif not self.is_acoustic and _stamp is None and n_src == self.ndim:
            (self.source_type, self._src_force_axes,
             self._src_moment) = _resolve_vector_source(
                 equation, one, self.ndim)
        else:
            self.source_type = resolve_field_types(equation, one,
                                                   "source")
        if per is not None:
            self._resolve_per_source(equation, per)
        if (_stamp is not None and one is not None
                and self.source_type != list(equation.default_source_type)):
            raise NotImplementedError(
                f"{equation.__name__} injects its PropSEM source as "
                f"{_stamp[0]!r} into {equation.default_source_type}; other "
                f"source_type selections would be positionally mis-mapped by "
                f"the stamp layout. Use SEMPropagator with explicit "
                f"source_kinds/source_payloads.")
        if not receiver_type:
            # PropSEM's own default where it differs from the fields' (the
            # potential forms record the pressure, as PropTorch does; the
            # low-level propagators keep recording chi)
            receiver_type = getattr(equation, "propsem_default_receiver_type",
                                    None)
        self.receiver_type = resolve_field_types(equation, receiver_type,
                                                 "receiver")
        # Derived receiver components (p = -chi_ddot, vx = u_x_dot, ...):
        # the LOW-LEVEL propagators record the BASE fields; the requested
        # components are produced from those traces on the way out (see
        # _apply_derived_receivers). _recv_base is the deduped base-field
        # list handed down; _recv_plan maps each requested component to its
        # base column and transform.
        derived = getattr(equation, "derived_receiver_types", {})
        spatial = getattr(equation, "spatial_receiver_types", {})
        self._recv_base, self._recv_plan, self._spatial = [], [], {}
        for nm in self.receiver_type:
            if nm in spatial:
                # a spatial derivative (sweep.sem.receivers): its fields are recorded
                # at the receivers' gradient stamps too (_with_gradients)
                self._spatial[nm] = spatial[nm]
                for base in recipe_fields(spatial[nm]):
                    if base not in self._recv_base:
                        self._recv_base.append(base)
                self._recv_plan.append((None, ("spatial", nm)))
                continue
            base, op = derived.get(nm, (nm, None))
            if base not in self._recv_base:
                self._recv_base.append(base)
            self._recv_plan.append((self._recv_base.index(base), op))
        # the potential forms take the wavelet as the PRESSURE source (see
        # _pressure_to_potential_wavelet): their seismograms are converted on
        # the way out even when nothing derived is asked for
        self._pressure_wavelet = bool(
            getattr(equation, "propsem_pressure_wavelet", False))
        self._grad_axes = tuple(sorted(set().union(
            *(recipe_axes(r) for r in self._spatial.values()))))
        self._recv_identity = (
            not self._pressure_wavelet and not self._spatial
            and self._recv_base == self.receiver_type
            and all(op is None for _, op in self._recv_plan))
        # what return_wavefield=True copies out: the fields the receivers
        # record from (the BASE fields behind a derived p / vx), in that order
        self.snapshot_fields = list(self._recv_base)
        self.snapshot_times_last = ()

    def _resolve_per_source(self, equation, per):
        """``source_type`` given as one list of names per source: each source's
        ``(kind, payload, moment)`` in ``_src_each`` -- what the eager build and
        the C stamps take per source -- and ``source_type`` that list of lists.

        Each entry is read as ``source_type`` itself is (:func:`_resolve_vector_source`
        on the elastics: a force component, or a stress name for a unit moment
        tensor), so a force and a moment tensor, or forces along different axes,
        fire in one run. Amplitudes are the wavelet's: a force at an angle is two
        sources at one point, ``["u_x"]`` and ``["u_z"]``, each with its component
        of the time function; a general moment tensor three, ``["sxx"]``,
        ``["szz"]`` and ``["sxz"]``. A stress source takes its wavelet's running
        integral, as a stress ``source_type`` does (:class:`_Acq`).
        """
        name = equation.__name__
        if getattr(equation, "propsem_source_names", None):
            raise NotImplementedError(
                f"a source_type per source is not wired on {name}'s named sources; "
                f"give one source_type for every source")
        if getattr(equation, "propsem_source", None) is not None:
            raise NotImplementedError(
                f"{name} takes a source_type per source on PropSEM.from_mesh")
        vector = not self.is_acoustic and self._n_src == self.ndim
        if not (vector or self.is_acoustic):
            raise NotImplementedError(
                f"a source_type per source is not wired on {name}; give one "
                f"source_type for every source")
        each, names = [], []
        for entry in per:
            if not entry:
                raise ValueError(f"source_type {per}: every source needs a field")
            if vector:
                nm, axes, moment = _resolve_vector_source(equation, entry, self.ndim)
                each.append(("moment_tensor", moment, True) if moment is not None else
                            ("force", tuple(1.0 if a in axes else 0.0
                                            for a in range(self.ndim)), False))
            else:
                nm = resolve_field_types(equation, entry, "source")
                each.append(("scalar", (1.0,), False))
            names.append(list(nm))
        self._src_each, self.source_type = each, names

    def _resolve_eager_options(self, eager_options):
        """``eager_options`` as on PropTorch: an ``EagerOptions`` or its dict, for
        ``impl='eager'`` only; ``None`` takes its defaults, so the step is compiled.
        The PropTorch options the SEM step has no counterpart for are refused when
        they differ from their defaults."""
        from sweep.propagator.options import EAGER_DEFAULTS, EagerOptions, options_to_dict
        if eager_options is None:
            base = _DEFAULT_EAGER_OPTIONS or EagerOptions()
            return dataclasses.replace(base)
        if self._use_c:
            raise ValueError(
                "eager_options can only be used with impl='eager'; this PropSEM runs "
                "impl='c' (pass impl='eager' to run the eager step).")
        opts = EagerOptions(**options_to_dict(eager_options))
        if opts.store_last_wavefield != EAGER_DEFAULTS.store_last_wavefield:
            raise NotImplementedError(
                "EagerOptions(store_last_wavefield=...) is PropTorch's; PropSEM returns "
                "wavefields through return_wavefield=True and snapshot_times=.")
        if opts.cpml_strips != EAGER_DEFAULTS.cpml_strips:
            raise NotImplementedError(
                "EagerOptions(cpml_strips=...) is PropTorch's strip layout; the SEM's "
                "C-PML runs on the band elements by mesh size, and "
                "equation_options={'band_split': True | False} chooses it.")
        if opts.steps_per_call != EAGER_DEFAULTS.steps_per_call:
            raise NotImplementedError(
                "EagerOptions(steps_per_call=...) is PropTorch's; PropSEM compiles one "
                "step a call.")
        for name in ("compile_cpp_wrapper", "compile_combo_kernels"):
            if getattr(opts, name) != getattr(EAGER_DEFAULTS, name):
                raise NotImplementedError(
                    f"EagerOptions({name}=...) is an Inductor option of PropTorch's step; "
                    "PropSEM compiles its step without it.")
        return opts

    def _check_compile_mode(self):
        """The CUDA-graph compile modes replay the compiled step with its outputs
        in buffers the next replay reuses. Boundary saving and Ckpt step again
        from states they keep, which those replays overwrite (torch: "accessing
        tensor output of CUDAGraphs that has been overwritten"), so the two are
        refused together here instead."""
        mode = self.eager_options.compile_mode
        if (self._use_c or not self.eager_options.use_compile
                or mode not in ("reduce-overhead", "max-autotune")
                or torch.device(self.dev).type != "cuda"):
            return
        if self._memory == "boundary" or self._ckpt_chunk:
            what = "BoundarySaving()" if self._memory == "boundary" else "Ckpt()"
            raise ValueError(
                f"EagerOptions(compile_mode={mode!r}) replays the compiled step as CUDA "
                f"graphs that reuse their output buffers, which memory={what} needs "
                "kept: use compile_mode='default' or 'max-autotune-no-cudagraphs' "
                "(memory=Ckpt() replays its chunks as CUDA graphs itself), or "
                "memory=Full().")

    def _compile_options(self):
        """The ``EagerOptions`` the eager step is compiled with, or ``None``."""
        if self._use_c or not self.eager_options.use_compile:
            return None
        return self.eager_options

    def _guard_compiled_create_graph(self, tensors):
        """Route those of ``tensors`` (the call's wavelet, source vector and
        models) that require grad through a ``CreateGraphGuard`` when the eager
        step is compiled through AOTAutograd, whose backward has no double
        backward. Returns the list with them replaced, or ``None`` when there is
        nothing to guard.

        Under ``create_graph=True`` the first backward then refuses, naming the
        uncompiled step, as the FD eager step does. Without it the first backward
        ran and the second raised torch's own "torch.compile with aot_autograd
        does not currently support double backward", which does not say that
        ``use_compile=False`` is twice-differentiable. The guard is on the input
        side, so a backward reaches it last (see ``sweep.propagator._second_order``).
        Every named backend but 'eager' goes through AOTAutograd; a backend
        callable is left to torch's own error."""
        options = self._compile_options()
        if options is None or not torch.is_grad_enabled():
            return None
        backend = options.compile_backend
        if not (backend is None or (isinstance(backend, str) and backend != "eager")):
            return None
        idx = [i for i, t in enumerate(tensors) if torch.is_tensor(t) and t.requires_grad]
        if not idx:
            return None
        from sweep.propagator._second_order import (SEM_HESSIAN_ALTERNATIVES, CreateGraphGuard,
                                                    refuse_create_graph)

        def check(ctx):
            refuse_create_graph(
                "PropSEM impl='eager' with torch.compile",
                "AOTAutograd builds the compiled step's backward without a double backward",
                instead=SEM_HESSIAN_ALTERNATIVES)

        out = list(tensors)
        for i, t in zip(idx, CreateGraphGuard.apply(check, *[tensors[i] for i in idx])):
            out[i] = t
        return out

    def _select_backend(self, equation, impl, dev, density, memory=None, doubled=False):
        """impl=None / 'auto' / 'eager' / 'c', as on PropTorch: the CUDA
        backend serves exactly the equations its dispatch implements, read
        from prop_c.C_SUPPORTED, and 'auto' takes it wherever it can run --
        for ``memory=BoundarySaving()``, wherever its kernels save the boundary
        (prop_c.c_boundary_saving_supported), and on a mesh with doubling layers
        (``doubled``), wherever its kernels take the bricks
        (prop_c.c_doubling_supported). ``self.impl`` is the one chosen."""
        # impl='c': route through the CUDA SEM backend. It implements the 2-D
        # AcousticPotentialSEM2D (variable-density potential form); vp is the FWI
        # model and ``density`` is the fixed density. impl='eager' and impl='c'
        # use the SAME equation so their forward + gradient match to fp32.
        impl = "auto" if impl is None else impl
        if impl not in ("auto", "eager", "c"):
            raise ValueError(
                f"impl must be None, 'auto', 'eager' or 'c'; got {impl!r}")
        self._use_c = False
        self._c_density = float(density)
        if impl in ("c", "auto"):
            # Every equation the CUDA dispatch in prop_c handles. It used to be
            # only the acoustic three, so five equations HAD a CUDA kernel that
            # the solver could not reach -- callers had to drop to
            # SEMCudaPropagator and assemble the call themselves, and the same
            # PropSEM call meant different things on the two backends.
            from .prop_c import C_SUPPORTED, c_route, sem_c_available
            has_cpml = self.abcn_elements > 0
            if equation in C_SUPPORTED and c_route(equation, has_cpml) is None:
                # e.g. ElasticSEM3D with a C-PML: 'auto' stays eager
                if impl == "c":
                    raise NotImplementedError(
                        f"impl='c' has no CUDA kernel for {equation.__name__} "
                        f"{'with' if has_cpml else 'without'} a C-PML "
                        f"(abcn={self.abcn}). Use impl='eager'.")
            elif equation in C_SUPPORTED:
                if sem_c_available() and str(dev).startswith("cuda"):
                    self._use_c = True
                    from sweep.propagator.options import BoundarySaving
                    from .prop_c import _BS_NEEDS_CPML, c_boundary_saving_supported
                    if (isinstance(memory, BoundarySaving)
                            and not c_boundary_saving_supported(equation, has_cpml)):
                        # 'auto' saves the boundary on eager; impl='c' refuses it
                        # here -- both used to take the kernels and refuse at the
                        # first call
                        if impl == "c":
                            where = (" without a C-PML"
                                     if equation in _BS_NEEDS_CPML else "")
                            raise NotImplementedError(
                                getattr(equation, "bs_refusal", None)
                                or f"memory=BoundarySaving() has no impl='c' kernels for "
                                f"{equation.__name__}{where}: use impl='eager', or "
                                "impl=None, which runs it there.")
                        self._use_c = False
                    from .prop_c import BIOT2D_MAX_COPIES, c_doubling_supported
                    if self._use_c and doubled and not c_doubling_supported(equation):
                        if impl == "c":
                            raise NotImplementedError(
                                f"impl='c' has no kernels for {equation.__name__} on doubling "
                                f"layers: a brick's corners are in six elements, the 2-D Biot "
                                f"kernels take {BIOT2D_MAX_COPIES}. Use impl='eager', or "
                                "impl=None, which runs it there.")
                        self._use_c = False
                elif impl == "c":
                    raise RuntimeError(
                        "impl='c' needs CUDA (dev='cuda') and a sweep core "
                        "built with the SEM entry points.")
            elif impl == "c":
                raise NotImplementedError(
                    f"impl='c' has no CUDA kernel for {equation.__name__}; "
                    f"available: {sorted(c.__name__ for c in C_SUPPORTED)}. "
                    f"Use impl='eager'.")
        self.impl = "c" if self._use_c else "eager"

    def _construct_mesh(self, equation, shape, n_order, topography, dtype, dev):
        """Per-side padding (a free surface is never padded) and the mesh,
        flat or topography-fitted, from the equation's mesh family."""
        # As on the FD ``PropTorch``: ``shape`` is the model and the
        # ``abcn``-cell absorbing layer is added OUTSIDE it on every absorbing
        # side. Sources/receivers are model coordinates, shifted into the
        # padded grid internally; the velocity is edge-extended into the pad.
        #
        # Axis order in ``shape`` is (z, [y,] x).
        pad = self.abcn_elements
        elems_int = [(n - 1) // n_order for n in shape]          # per shape-axis
        # A side carrying the free surface is NOT padded -- there is no absorbing
        # layer there -- so the pad is resolved per side, not per axis.
        low_pad = [pad] * self.ndim
        high_pad = [pad] * self.ndim
        for nm, ax, hi in _SIDES[self.ndim]:
            if nm in self.free_surface:
                (high_pad if hi else low_pad)[ax] = 0
        elems_pad = [e + lo + hi
                     for e, lo, hi in zip(elems_int, low_pad, high_pad)]
        self._pad0 = [lo * n_order for lo in low_pad]            # interior origin
        self._elems_pad = elems_pad
        maxes = [ep * n_order * self.dh for ep in elems_pad]     # physical extents

        # Which mesh family, and flat or topography-fitted: both come from the
        # equation's own build() signature (fields.mesh_kind) and the presence
        # of ``topography``. This replaced two parallel if-chains -- one per
        # dimension -- that tested equation identity against hand-kept tuples.
        kind = mesh_kind(equation)
        flat_builder, topo_builder = MESH_BUILDERS[kind]
        if topography is not None and topo_builder is None:
            raise ValueError(
                f"topography needs a curved-element mesh; "
                f"{equation.__name__} builds on a {kind} mesh. Use the "
                f"'Deformed' variant of this equation."
                + self._topography_alternatives(equation))
        # Both dimensions build the same call; 3-D only has a y axis to add.
        # ``shape`` and ``elems_pad`` are (z, [y,] x), so index 0 is z and -1
        # is x in either.
        common = dict(nez=elems_pad[0], nex=elems_pad[-1], x_max=maxes[-1],
                      n_order=n_order, dtype=dtype, device=dev)
        if self.ndim == 3:
            common.update(ney=elems_pad[1], y_max=maxes[1])
        self._layer_rows = [elems_pad[0]]
        self._graded = False                     # element rows of different heights
        self._dz_band = None                     # their absorbing layers' element height
        if self.interfaces is not None:
            if kind not in ("quad9", "hex27"):
                raise ValueError(
                    f"interfaces need a curved-element mesh (Quad9, Hex27); "
                    f"{equation.__name__} builds on a {kind} mesh. Use the 'Deformed' "
                    f"variant of this equation.")
            from .mesh.hex27 import build_layered_hex27
            from .mesh.quad9 import build_layered_quad9
            top = (self.topography if topography is not None
                   else torch.zeros(tuple(shape[1:]), dtype=torch.float64))
            bounds = [top, *self.interfaces, torch.full_like(top, float(shape[0] - 1))]
            rows = _layer_elements(bounds, elems_int[0], self._interface_elements)
            self._graded = sum(rows) != elems_int[0]
            rows[0] += low_pad[0]                 # the layers take the pads at their sides
            rows[-1] += high_pad[0]
            self._layer_rows = rows
            # the mesh's top: the topography (never padded), or flat with any top pad
            # inside the first layer; the interfaces shift down by that pad
            z_pad = float(self._pad0[0])
            surfaces = [_SurfaceRows(top, self.dh, self._pad0[1:]) if topography is not None
                        else _FlatTop()]
            surfaces += [_SurfaceRows(r + z_pad, self.dh, self._pad0[1:])
                         for r in self.interfaces]
            if self._graded:
                # The absorbing layers keep the model's element height: the bottom pad
                # becomes a layer of its own below the model's last row (the top pad stays
                # in the first layer, as the C-PML is laid out by distance), and the C-PML
                # builders read that height as the mesh's dz_e.
                rows = list(rows)
                if high_pad[0]:
                    rows[-1] -= high_pad[0]
                    rows.append(high_pad[0])
                    surfaces.append(_SurfaceRows(torch.full_like(top, float(shape[0] - 1))
                                                 + z_pad, self.dh, self._pad0[1:]))
                self._dz_band = float(n_order * self.dh)
            widths = self._layer_widths(len(self._layer_rows), kind, elems_pad[-1],
                                        self._layer_rows)
            if widths is not None:
                from .mesh.doubling import build_doubled_quad9
                if len(rows) > len(widths):          # the bottom pad's own layer
                    widths = widths + widths[-1:]
                band = float(n_order * self.dh)
                build = (build_doubled_quad9,
                         dict(nex=elems_pad[-1], x_max=maxes[-1], z_bottom=maxes[0],
                              surfaces=surfaces, rows=rows, factors=widths,
                              n_order=n_order, dx_band=band, dz_band=band, dtype=dtype,
                              device=dev))
            elif kind == "quad9":
                build = (build_layered_quad9,
                         dict(nex=elems_pad[-1], x_max=maxes[-1], z_bottom=maxes[0],
                              surfaces=surfaces, rows=rows, n_order=n_order, dtype=dtype,
                              device=dev))
            else:
                build = (build_layered_hex27,
                         dict(nex=elems_pad[-1], ney=elems_pad[1], x_max=maxes[-1],
                              y_max=maxes[1], z_bottom=maxes[0], surfaces=surfaces, rows=rows,
                              n_order=n_order, dtype=dtype, device=dev))
        elif topography is None:
            build = (flat_builder, dict(z_max=maxes[0], **common))
        else:
            # the model's first column (and row of columns, in 3-D) sits at
            # the lateral pads: the surface is extended flat across them
            z_top = _SurfaceRows(topography, self.dh, self._pad0[1:])
            build = (topo_builder,
                     dict(z_bottom=maxes[0], z_top_fn=z_top, **common))
        # The mesh is built on first access (the ``mesh`` property below), not
        # here: its per-element-node arrays are 50.7 B/node, and a domain-
        # decomposition rank never needs them -- it reads ``hex8_layout()``
        # and builds only its own strip. Same object, same numbers, later.
        # A topography mesh is built right away regardless, so an inverted
        # element is still refused at construction and not at the first
        # forward.
        self._mesh_kind = kind
        self._mesh_build = build
        self._mesh = None
        self._layout = None
        # the grid -> GLL tables are built on first use (see _interp_to_gll);
        # the GLL shape is free and some callers read it directly
        self._g_map = None
        n_el = 1
        for e in [sum(self._layer_rows), *elems_pad[1:]]:   # a graded mesh has its own rows
            n_el *= e
        self._gll_shape = (n_el,) + (n_order + 1,) * self.ndim
        if topography is not None or self.interfaces is not None:
            self.mesh
            # a doubled mesh's element count is its own
            self._gll_shape = tuple(self._mesh.x_e.shape)

    def _layer_widths(self, n_layers, kind, nex, rows):
        """``interface_coarsening`` checked against the padded mesh (``nex`` model-wide
        columns, ``rows`` per layer with the pads), or None when every layer keeps the
        model's element width."""
        widths = self._interface_coarsening
        if widths is None:
            return None
        widths = [int(f) for f in widths]
        if len(widths) != n_layers:
            raise ValueError(f"interface_coarsening must give {n_layers} element widths, one "
                             f"per layer; got {list(self._interface_coarsening)}")
        if all(f == 1 for f in widths):
            return None
        if kind != "quad9":
            raise NotImplementedError(
                "interface_coarsening (doubling layers) is 2-D only so far: the Quad9 mesh of "
                "the 'Deformed' 2-D classes")
        from .mesh.doubling import check_layer_widths
        try:
            check_layer_widths(nex, rows, widths)
        except ValueError as err:
            raise ValueError(
                f"{err}. The mesh is {nex} elements wide with its absorbing layers "
                f"((nx - 1) / n_order + the abcn / n_order elements on each absorbing side): "
                f"change nx or abcn") from None
        return widths

    @property
    def element_layer(self):
        """``(E,)`` long: each element's layer, 0 at the top -- the layers ``interfaces``
        cut, the absorbing pads in the layer they border; all zeros without interfaces."""
        self._grid_only("element_layer")
        layer = getattr(self._mesh, "layer", None)
        if layer is not None:                         # a doubled mesh numbers its own
            n_model = len(self._layer_rows)           # (a graded bottom pad: its last layer)
            return layer.cpu().clamp(max=n_model - 1)
        per_layer = 1
        for n in self._elems_pad[1:]:                 # the elements of one layer: (ny,) nx
            per_layer *= n
        ez = torch.arange(self._gll_shape[0]) // per_layer
        edges = torch.cumsum(torch.tensor(self._layer_rows), 0)
        return torch.bucketize(ez, edges, right=True)

    def layered_model(self, values):
        """A GLL-native model, ``(E, ngll, ngll)`` (3-D ``(E, ngll, ngll, ngll)``), of one
        value per layer (top-down;
        floats or 0-d tensors, which keep their gradients): the material steps at the
        interfaces, as the mesh does, where a grid model would be interpolated across them."""
        self._grid_only("layered_model")
        n_layers = len(self._layer_rows)
        if len(values) != n_layers:
            raise ValueError(f"one value per layer: {n_layers} layers, {len(values)} values")
        v = torch.stack([torch.as_tensor(x, dtype=self.dtype) for x in values]).to(self.dev)
        idx = self.element_layer.to(self.dev)
        return v[idx].view(-1, *([1] * self.ndim)).expand(self._gll_shape).contiguous()

    @property
    def mesh(self):
        """The full mesh, built on first access and then shared -- the same
        object on every read, so ``id(self.mesh)``-keyed caches behave as
        they did when the constructor built it."""
        m = self._mesh
        if m is None:
            builder, kw = self._mesh_build
            m = self._mesh = builder(**kw)
            if getattr(self, "_dz_band", None) is not None:
                m.dz_band = self._dz_band
        return m

    @mesh.setter
    def mesh(self, m):
        self._mesh = m
        self._layout = None          # the layout follows the mesh (below)
        self._g_map = None           # and so do the grid -> GLL tables

    def hex8_layout(self):
        """The mesh's O(nx + ny + nz) description -- axes and scalars, no
        arrays -- for a consumer that must not materialise the mesh (the DD
        strips). Only the flat hex8 family has one; every other family keeps
        the real mesh.

        Follows the MESH, not the constructor: while no mesh exists it is
        derived from the stored build arguments (so a DD rank never builds
        the mesh), and once one exists -- built lazily, or assigned by the
        caller -- it is that mesh's own layout, so the compact DD path and
        the fused path can never describe two different geometries."""
        self._grid_only("hex8_layout")
        if self._mesh_kind != "hex8":
            raise TypeError(
                f"hex8_layout() is for the flat hex8 family; this propagator "
                f"builds a {self._mesh_kind} mesh")
        lay = self._layout
        if lay is None:
            m = self._mesh
            if m is None:
                _, kw = self._mesh_build
                lay = hex8_layout(**kw)
            else:
                lay = getattr(m, "layout", None)
                if lay is None:
                    raise TypeError(
                        "prop.mesh was replaced by a mesh that carries no "
                        "Hex8Layout, so the compact DD path cannot describe "
                        "it; build the replacement with build_hex8_mesh")
            self._layout = lay
        return lay

    # ------------------------------------------------------------------ #
    # Differentiable grid -> GLL map: each node reads the mean of the grid's
    # multilinear interpolant over its share of the mesh (see _axis_taps).
    # ------------------------------------------------------------------ #
    def _build_grid_to_gll(self):
        mesh = self.mesh
        # The pad's element-nodes, which _interp_to_gll cuts out of the
        # gradient; None when there is no pad (abcn=0, or no absorbing side).
        # By position, per axis, on the element copies themselves.
        coords_e = ([mesh.z_e, mesh.x_e] if self.ndim == 2
                    else [mesh.z_e, mesh.y_e, mesh.x_e])
        outside = None
        for ax, ce in enumerate(coords_e):
            off = _outside_model(ce.reshape(-1) / self.dh - self._pad0[ax],
                                 self.shape[ax])
            outside = off if outside is None else outside | off
        self._g_pad = outside if bool(outside.any()) else None
        self._gll_shape = mesh.x_e.shape
        if is_conforming(mesh):
            # no lines of nodes: each node carries its own box ("points")
            self._g_map = ("points", [
                _box_taps(lo, hi, self.dh, self._pad0[ax], self.shape[ax],
                          self.dev, self.dtype)
                for ax, (lo, hi) in enumerate(_node_share_boxes(mesh, self.ndim))])
            return
        self._g_map = [_axis_taps(c, self.dh, self._pad0[ax], self.shape[ax],
                                  self.dev, self.dtype, mesh.n_order)[:2]
                       for ax, c in enumerate(_node_axes(mesh, self.ndim))]

    def _interp_to_gll(self, grid: torch.Tensor) -> torch.Tensor:
        # Lazy, though the tables are small now: per axis O(n) numbers, and
        # K x n_global for the z of a curved mesh. The DD path maps per strip
        # (dd.py) and never calls this.
        if self._imported is not None:
            gll_native = tuple(self.mesh.x_e.shape)
            if tuple(grid.shape) != gll_native:
                raise ValueError(
                    f"a propagator on a given mesh (PropSEM.from_mesh) takes its models on "
                    f"the mesh's GLL nodes, {gll_native}; got {tuple(grid.shape)}")
            return grid
        if getattr(self, "_g_map", None) is None:
            self._build_grid_to_gll()
        ng = self.mesh.ngll
        gll_native = (self.mesh.n_elements,) + (ng,) * self.ndim
        if tuple(grid.shape) == gll_native:
            return grid                              # already GLL-native
        if tuple(grid.shape) != self.shape:
            raise ValueError(
                f"model shape {tuple(grid.shape)} is neither the grid "
                f"{self.shape} nor the GLL shape {gll_native}.")
        if isinstance(self._g_map, tuple):            # a conforming mesh's own boxes
            nodes = _grid_to_points(grid, self._g_map[1])
        else:
            nodes = _grid_to_nodes(grid, self._g_map)
        out = nodes.reshape(-1).index_select(0, self.mesh.ibool.reshape(-1))
        if self._g_pad is not None and out.requires_grad:
            # The pad reads the clamped model edge, so through the map the
            # whole C-PML band's sensitivity would land on the outermost ring
            # of cells -- measured 24% of the gradient's L2 there, against
            # 4.2% for FD, whose EdgePadding backward drops the pad instead.
            # Same here: the pad's values are a constant of the model. The
            # forward values are untouched.
            out = torch.where(self._g_pad, out.detach(), out)
        return out.reshape(self._gll_shape)

    def check_discretization(self, models, *, f_max=None, ppw=5.0):
        """Check the mesh and ``dt`` against ``models`` before a run: the fewest GLL
        points per shortest wavelength in any element (at ``f_max``, default
        ``2.5 * f_dominant``, the Ricker's band; fewer than ``ppw`` warns) and the
        largest Courant number on an element's smallest GLL spacing (above 90% of the
        leapfrog's measured limit warns). The slowest speed is ``vs``, or ``vp`` where
        there is no ``vs`` or it is zero (a fluid); the fastest is ``vp``, the horizontal
        P speed ``vp sqrt(1 + 2 epsilon)`` on the VTI / TTI classes. Returns a
        :class:`~sweep.sem.discretization.SEMCheck` and issues its warnings."""
        self._grid_only("check_discretization")
        import warnings
        from .discretization import check_discretization
        names = list(self.model_names)
        if "vp" not in names:
            raise NotImplementedError(
                f"check_discretization reads the vp (and vs) models; {self.equation.__name__} "
                f"takes {names}")
        if torch.is_tensor(models):
            models = [models]
        if len(models) != len(names):
            raise ValueError(f"this equation needs models={names}.")
        with torch.no_grad():
            g = {n: self._interp_to_gll(torch.as_tensor(m).to(device=self.dev, dtype=self.dtype))
                 for n, m in zip(names, models)}
            v_fast = g["vp"]
            if "epsilon" in g:
                v_fast = v_fast * torch.sqrt(1.0 + 2.0 * g["epsilon"].clamp(min=0.0))
            v_slow = g["vp"]
            if "vs" in g:
                v_slow = torch.where(g["vs"] > 0, torch.minimum(g["vs"], g["vp"]), g["vp"])
            mesh = self.mesh
            coords = ([mesh.z_e, mesh.x_e] if self.ndim == 2
                      else [mesh.z_e, mesh.y_e, mesh.x_e])
            report = check_discretization(
                coords, v_slow, v_fast, n_order=self.n_order, dt=self.dt,
                f_max=float(f_max if f_max is not None else 2.5 * self.f_dominant),
                ppw=float(ppw), origin=list(self._pad0), dh=self.dh)
        for msg in report.warnings:
            warnings.warn(msg, stacklevel=2)
        return report

    def _absorbing_sides(self):
        return tuple(nm for nm, _, _ in _SIDES[self.ndim]
                     if nm not in self.free_surface)

    def _resolve_model_batch(self, models):
        """Split ``models`` into equation(s): shared or per-shot.

        A model entry with a leading shot axis -- ``(B, *shape)`` instead of
        ``shape`` -- gives every shot its own material model; entries without
        one are broadcast, so ``models=[vp_B, rho]`` mixes freely. Returns
        ``(eq, pershot_eqs)`` where ``pershot_eqs`` is ``None`` in the shared
        case (then ``eq`` is THE equation) or the per-shot list (then ``eq``
        is its first element, which carries the shared geometry).

        Two batch-wide conventions, both needed so impl='c' (one batched
        kernel sequence) and eager (a per-shot loop) return the same numbers:

        * ONE C-PML profile for the whole batch, built with the batch-max vp
          (the profile is per-mesh in the batched kernels, so eager must not
          give each shot its own damping strength);
        * gradients of a BROADCAST model are summed over shots -- the same
          semantics autograd gives a tensor reused across a loop.

        Also stashes ``self._c_materials`` for the impl='c' batched fast path
        (stacked ``(B, ...)`` material arrays, Bm == B) -- ``None`` whenever
        the equation cannot take them batched.
        """
        if torch.is_tensor(models):
            models = [models]
        nd1 = self.ndim + 1
        ps = lambda m: torch.is_tensor(m) and m.dim() == nd1 \
            and tuple(m.shape[1:]) == self.shape
        self._c_materials = None
        if models is None or not any(ps(m) for m in models):
            return self._build_eq(models), None
        sizes = {m.shape[0] for m in models if ps(m)}
        if len(sizes) != 1:
            raise ValueError(
                f"per-shot models disagree on the batch size: {sorted(sizes)}")
        B = sizes.pop()
        c_max = self._pml_speed(models)                            # batch-max vp
        eqs = [self._build_eq([m[b] if ps(m) else m for m in models],
                              c_max=c_max) for b in range(B)]
        if self._use_c:
            from .prop_c import sem_c_model_batchable
            if sem_c_model_batchable(eqs[0]):
                self._c_materials = tuple(
                    torch.stack(ts) for ts in zip(
                        *[(e._inv_rho, e._inv_M, e.kappa_node) for e in eqs]))
        return eqs[0], eqs

    def _build_eq(self, models, c_max=None):
        eq = self._build_eq_raw(models, c_max=c_max)
        if getattr(eq, "free_plate_unstable", False):
            # a solid between two free faces of a C-PML side's band is a plate, whose
            # backward modes the layer amplifies; the equations' build() leaves that to
            # its caller (the absorption gates run side layers alone, for 1.1 s)
            refuse_free_waveguide(eq.mesh, eq.cpml, self.equation.__name__)
        eq.bs_band_mode = self.bs_band_mode
        if self._src_mode is not None:
            # injected fields, or loads (a force, a moment tensor); see
            # _resolve_named_source
            eq.source_mode = self._src_mode
        return eq

    def _pml_speed(self, models):
        """The speed the C-PML is designed for: the largest ``vp`` (the first
        model), or what the equation declares (``pml_speed``; Biot's fast P
        wave of its eight coefficients)."""
        speed = getattr(self.equation, "pml_speed", None)
        if speed is None:
            return float(torch.as_tensor(models[0]).max().detach())
        return float(speed(models))

    def _cpml_cached(self, tag, make, *key):
        """Memoise one C-PML profile on an EXACT key.

        The profile was rebuilt on every forward call, and it is the single
        largest cost in ``_resolve_model_batch``: measured 7.16 ms of 11.46 at
        275k nodes and 41.97 of 54.50 at 2.1M (62-77%), while the whole of
        ``_resolve_model_batch`` is roughly half of a DD forward call at
        nt=60. It is also why domain decomposition did not scale -- the rebuild
        is O(n_global) and every rank repeats it, so it is a serial fraction
        that more GPUs cannot shrink.

        The profile depends only on ``(mesh, dt, sides, thickness, f_dominant,
        c_max)``. The key is those values EXACTLY -- no tolerance on ``c_max``
        -- so a changed model still rebuilds and the result is bit-identical to
        building every time. What this buys is the shot loop: one FWI iteration
        calls forward once per shot with the same model, so the profile is
        built once and reused for the rest.
        """
        k = (tag, id(self.mesh), float(self.dt), tuple(key))
        if getattr(self, "_cpml_key", None) == k:
            return self._cpml_val
        val = make()
        self._cpml_key, self._cpml_val = k, val
        return val

    def _build_eq_raw(self, models, c_max=None):
        if torch.is_tensor(models):                  # accept a single vp tensor
            models = [models]
        grids = [self._interp_to_gll(m.to(device=self.dev, dtype=self.dtype))
                 for m in models]
        if self._imported is not None:
            return self._build_eq_imported(grids)
        if c_max is None:
            c_max = self._pml_speed(grids)           # vp drives the PML profile
        sides = self._absorbing_sides()
        if self.is_acoustic:
            dirichlet = self.free_surface
            if self.abcn_elements == 0:      # bare (a 0-thick CPML divides by 0)
                cpml = None
            else:
                _bld = build_cpml if self.ndim == 2 else build_cpml3d
                cpml = self._cpml_cached(
                    "acoustic",
                    lambda: _bld(self.mesh, dt=self.dt, sides=sides,
                                 pml_thickness_elements=self.abcn_elements,
                                 c_max=c_max, f_dominant=self.f_dominant),
                    sides, self.abcn_elements, c_max, self.f_dominant)
            if getattr(self.equation, "takes_density", False):  # vp + constant density
                rho = torch.full_like(grids[0], self._c_density)
                return self.equation.build(
                    self.mesh, grids[0], rho, *grids[1:], dirichlet=dirichlet, cpml=cpml,
                    **self._eq_options)
            return self.equation.build(self.mesh, *grids,
                                       dirichlet=dirichlet, cpml=cpml,
                                       **self._eq_options)
        # elastic: vp/vs/rho and a NATURAL free surface -- traction-free is what
        # the weak form does on a side with no absorbing layer, so there is no
        # dirichlet set to build. ``free_surface`` therefore acts only by
        # removing that side from ``sides``.
        # One elastic route for 2-D and 3-D alike. Equations that never take
        # a C-PML declare no cpml_builder and no ``cpml`` keyword; the
        # construction-time signature check already refused abcn > 0
        # for them, so the builder branches are only reached where they exist.
        import inspect as _inspect
        kw = {}
        params = _inspect.signature(self.equation.build).parameters
        if self._use_c and "band_split" in params and "band_split" not in self._eq_options:
            kw["band_split"] = False      # the CUDA kernels split on their own; the eager one is unused
        if "dirichlet" in params:
            # the fluid-solid form carries a pressure-release surface on its
            # FLUID side; route the same free_surface the acoustic branch uses
            kw["dirichlet"] = self.free_surface
        if self.abcn_elements:
            split = getattr(self.equation, "cpml_builders", None)
            if split:                        # e.g. fluid-solid: cpml_ac + cpml_el
                built = self._cpml_cached(
                    "split",
                    lambda: {n: b(self.mesh, dt=self.dt, sides=sides,
                                  pml_thickness_elements=self.abcn_elements,
                                  c_max=c_max, f_dominant=self.f_dominant)
                             for n, b in split.items()},
                    sides, self.abcn_elements, c_max, self.f_dominant,
                    tuple(split))
                kw.update(built)
            else:
                kw["cpml"] = self._cpml_cached(
                    "single",
                    lambda: self.equation.cpml_builder(
                        self.mesh, dt=self.dt, sides=sides,
                        pml_thickness_elements=self.abcn_elements,
                        c_max=c_max, f_dominant=self.f_dominant),
                    sides, self.abcn_elements, c_max, self.f_dominant)
        return self.equation.build(self.mesh, *grids, **kw, **self._eq_options)

    def _build_eq_imported(self, grids):
        """The equation on a given mesh (:meth:`from_mesh`): its C-PML from the layer's
        element flags, with SPECFEM2D's damping for the fluid and the solid elements
        (each kind's largest vp over the layer), and its pressure-release faces plus the
        layer's outer wall as the fluid's ``chi = 0`` nodes."""
        from .cpml.specfem import (build_cpml_specfem, build_elastic_cpml_specfem,
                                   layer_vp_max)
        imp, mesh, eq = self._imported, self.mesh, self.equation
        n_models = len(self.model_names)
        if len(grids) != n_models:
            raise ValueError(f"{eq.__name__} on a given mesh takes {n_models} models "
                             f"{self.model_names}; got {len(grids)}")
        vp = grids[0]                         # an SH model's vs
        sh = eq.__name__ == "ElasticSHSEM2DDeformed"
        fluid = None
        if eq.__name__ == "AcousticPotentialSEM2D":
            fluid = torch.ones(mesh.n_elements, dtype=torch.bool, device=vp.device)
        elif eq.__name__ == "AcousticElasticSEM2D":
            fluid = (grids[1].flatten(1) == 0).all(1)
        dirichlet = tuple(self.free_surface) + tuple(imp.wall)
        kw = {}
        if imp.pml is not None:
            vp_f, vp_s = layer_vp_max(imp.pml, vp, fluid)
            if imp.pml.vp_max_solid is not None:
                vp_s = float(imp.pml.vp_max_solid)
            want = []
            if sh:                            # the potential form's layer, a solid's damping
                want.append(("cpml_sh", vp_s))
            elif fluid is not None:
                want.append(("cpml_ac", vp_f))
            if eq.__name__ not in ("AcousticPotentialSEM2D", "ElasticSHSEM2DDeformed"):
                want.append(("cpml_el", vp_s))

            def make():
                out = {}
                for name, v in want:
                    if name in ("cpml_ac", "cpml_sh"):
                        out[name] = build_cpml_specfem(
                            mesh, imp.pml, dt=self.dt, f_dominant=self.f_dominant, vp_max=v,
                            solid=name == "cpml_sh")
                    else:
                        out[name] = build_elastic_cpml_specfem(
                            mesh, imp.pml, dt=self.dt, f_dominant=self.f_dominant, vp_max=v,
                            solid=None if fluid is None else ~fluid)
                return out

            kw = self._cpml_cached("specfem", make, tuple(want), self.f_dominant)
        if eq.__name__ == "AcousticPotentialSEM2D":
            return eq.build(mesh, vp, grids[1], dirichlet=dirichlet, cpml=kw.get("cpml_ac"),
                            **self._eq_options)
        if sh:                                # traction-free; the layer's outer wall rigid
            opts = dict(self._eq_options)
            rigid = tuple(opts.pop("rigid", ())) + tuple(imp.wall)
            return eq.build(mesh, *grids, cpml=kw.get("cpml_sh"), rigid=rigid, **opts)
        if eq.__name__ in ("ElasticSEM2DDeformed", "ViscoElasticSEM2DDeformed"):
            return eq.build(mesh, *grids, cpml=kw.get("cpml_el"), **self._eq_options)
        return eq.build(mesh, *grids, dirichlet=dirichlet, **kw, **self._eq_options)

    # receiver field indices (1 for acoustic, 3 components for elastic)
    def _recv_idxs(self, eq):
        """Field indices the seismogram components come from -- the BASE
        fields backing ``receiver_type`` (derived components like ``p`` /
        ``vx`` are produced from these traces on the way out)."""
        by_name = {s.name: i for i, s in enumerate(eq.field_specs)}
        return [by_name[n] for n in self._recv_base]

    # ------------------------------------------------------------------ #
    # Derived receiver components: matched-stencil time differences of the
    # recorded base traces. Pointwise-in-space relations (p = -chi_ddot,
    # v = u_dot) commute with the linear receiver gather, so differentiating
    # the TRACE equals recording the derived quantity -- and the central
    # stencils below are exactly the leapfrog's own discrete derivatives.
    # Fields are quiescent before t=0, so the left pad is a true zero. The
    # record ends mid-signal, so the right pad u(nt) is extrapolated by the
    # polynomial through the last samples: the central stencil then becomes
    # the second-order one-sided difference there -- (3u1 - 4u2 + u3)/2dt
    # and (2u1 - 5u2 + 4u3 - u4)/dt^2. (Repeating u(nt-1) instead made the
    # last pressure sample a first difference over dt^2: a spike.)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _trace_end_pad(x, degree):
        """u(nt) of ``(nshots, nt, ...)`` traces: the degree-``degree``
        polynomial through the last ``degree + 1`` samples (lower when the
        trace is shorter), extrapolated one step."""
        k = min(degree, x.shape[1] - 1) + 1
        # u(n) = sum_j (-1)^(j+1) C(k, j) u(n-j), j = 1..k
        return sum((-1) ** (j + 1) * math.comb(k, j) * x[:, -j:x.shape[1] - j + 1]
                   for j in range(1, k + 1))

    @staticmethod
    def _trace_ddt(x, dt):
        """du/dt along dim 1 of ``(nshots, nt, nrec, ...)`` traces."""
        z = torch.zeros_like(x[:, :1])
        pad = torch.cat([z, x, PropSEM._trace_end_pad(x, 2)], 1)   # u(-dt)=0
        return (pad[:, 2:] - pad[:, :-2]) / (2.0 * dt)

    @staticmethod
    def _trace_neg_d2dt2(x, dt):
        """-d2u/dt2 along dim 1 (the pressure from a chi trace)."""
        z = torch.zeros_like(x[:, :1])
        pad = torch.cat([z, x, PropSEM._trace_end_pad(x, 3)], 1)
        return -(pad[:, 2:] - 2.0 * x + pad[:, :-2]) / (dt * dt)

    @staticmethod
    def _trace_from_pressure_run(x, op, dt):
        """A potential-form component from the trace ``x`` of the run driven
        by the wavelet itself, whose chi is the pressure (see :meth:`forward`).
        The base fields are that trace under the conversion the wavelet would
        take, ``-dt^2`` times the double running sum one step late; ``p`` is
        the trace; ``v``, the central difference of the base field, is
        ``-dt (sum - x/2)``."""
        if op == "pressure":
            return x
        c = torch.cumsum(x, 1)
        if op == "velocity":
            return -dt * (c - 0.5 * x)
        if op is not None:
            raise AssertionError(f"unknown derived receiver op {op!r}")
        s = torch.cumsum(c, 1) * (-dt * dt)
        return torch.cat([torch.zeros_like(s[:, :1]), s[:, :-1]], 1)

    def _apply_derived_receivers(self, out, pressure_run=False):
        """(nshots, nt, nrec, n_base) -> (nshots, nt, nrec, n_requested). With spatial
        components the propagators recorded ``nrec`` more receivers per derivative axis
        (:meth:`_with_gradients`), which these combine. ``pressure_run``: ``out`` is the
        potential-form run driven by the wavelet itself (:meth:`forward`)."""
        if self._recv_identity:
            return out                    # bit-untouched default path
        k = 2 ** self.ndim
        nrec = out.shape[2] // (1 + len(self._grad_axes) * k)
        real = out[:, :, :nrec]
        grads = {}
        if self._grad_axes:
            receivers, eq, pershot = self._spatial_call
            S = out.shape[0]
            w = torch.stack([self._gradient_weights(
                self._rec_row(receivers, b if receivers.shape[0] > 1 else 0),
                pershot[b] if pershot is not None else eq) for b in range(S)]).to(out)
            for i, a in enumerate(self._grad_axes):
                blk = out[:, :, nrec * (1 + i * k):nrec * (1 + (i + 1) * k)]
                blk = blk.reshape(S, out.shape[1], k, nrec, out.shape[3])
                grads[a] = torch.einsum("stqjc,sjq->stjc", blk, w)
        comps = []
        for col, op in self._recv_plan:
            if isinstance(op, tuple):
                comps.append(self._spatial_component(op[1], real, grads, pressure_run))
                continue
            x = real[..., col]
            if pressure_run:
                x = self._trace_from_pressure_run(x, op, self.dt)
            elif op == "velocity":
                x = self._trace_ddt(x, self.dt)
            elif op == "pressure":
                x = self._trace_neg_d2dt2(x, self.dt)
            elif op is not None:
                raise AssertionError(f"unknown derived receiver op {op!r}")
            comps.append(x)
        return torch.stack(comps, -1)

    def _spatial_component(self, name, real, grads, pressure_run=False):
        """One spatial receiver component ``(nshots, nt, nrec)`` from the recorded fields
        (``real``) and their derivatives (``grads``), with its material factor at every
        receiver and its time operator (see :mod:`sweep.sem.receivers`). ``pressure_run``:
        the fields are those of the run the wavelet drives (:meth:`forward`), so the time
        operator is composed with their conversion to the base fields
        (:meth:`_trace_from_pressure_run`) -- no difference of a double integral."""
        from .propagator import build_point_stamps
        receivers, eq, pershot = self._spatial_call
        nshots = real.shape[0]
        stamps = [build_point_stamps(self.mesh, self._rec_row(
            receivers, b if receivers.shape[0] > 1 else 0)) for b in range(nshots)]
        eqs = pershot if pershot is not None else [eq] * nshots

        def shot_values(field_of):
            # an element-local array at every receiver of every shot: (nshots, nrec)
            return torch.stack([torch.stack([st.gather(field_of(e)[st.elem_id]) for st in sts])
                                for e, sts in zip(eqs, stamps)])

        def evaluate(r):
            if r is None:
                return torch.zeros_like(real[..., 0])
            x = 0.0
            for field, axis, coef in r["terms"]:
                col = self._recv_base.index(field)
                x = x + coef * (real if axis is None else grads[axis])[..., col]
            scale = r.get("scale")
            if scale == "inv_rho":
                x = x * shot_values(lambda e: getattr(e, "ac", e)._inv_rho)[:, None, :].to(x)
            elif scale == "minus_kappa":
                x = x * shot_values(_minus_kappa)[:, None, :].to(x)
            elif scale is not None:
                raise AssertionError(f"unknown spatial receiver scale {scale!r}")
            time = r.get("time")
            if pressure_run:
                if time in (None, "velocity"):
                    x = self._trace_from_pressure_run(x, time, self.dt)
                elif time == "acceleration":
                    x = -x
                elif time == "integral":
                    x = torch.cumsum(self._trace_from_pressure_run(x, None, self.dt),
                                     dim=1) * self.dt
                elif time != "neg_acceleration":
                    raise AssertionError(f"unknown spatial receiver time operator {time!r}")
            elif time == "velocity":
                x = self._trace_ddt(x, self.dt)
            elif time == "acceleration":
                x = -self._trace_neg_d2dt2(x, self.dt)
            elif time == "neg_acceleration":
                x = self._trace_neg_d2dt2(x, self.dt)
            elif time == "integral":
                x = torch.cumsum(x, dim=1) * self.dt
            elif time is not None:
                raise AssertionError(f"unknown spatial receiver time operator {time!r}")
            return x

        recipe = self._spatial[name]
        if "terms" in recipe:
            return evaluate(recipe)
        fluid = torch.stack([torch.tensor([not bool(e.domain.is_elastic[st.elem_id]) for st in sts])
                             for e, sts in zip(eqs, stamps)]).to(real.device)
        return torch.where(fluid[:, None, :], evaluate(recipe.get("fluid")),
                           evaluate(recipe.get("solid")))

    def _default_source(self):
        """Is the source the equation's default -- the unit vertical force on
        the elastics, the one source field elsewhere? (What a bare node id
        means to the DD driver.)"""
        if (self._src_moment is not None or self._src_payload is not None
                or self._src_each is not None):
            return False
        if self._src_force_axes is None:      # scalar / equation-declared
            return True
        return self._src_force_axes == frozenset({self.ndim - 1})

    def _source_vector(self, override=None):
        """Body-force direction implied by ``source_type``, or an override.

        ``source_type=["u_z"]`` (or FD's ``["vz"]``) means "drive the z
        displacement", i.e. a vertical force. Naming several force components
        drives them together with equal weight -- a diagonal force; FD's
        explosion is the stress pair ``["sxx", "szz"]``, a moment tensor, for
        which there is no force vector (``None``). A per-call
        ``source_vector`` wins over a force ``source_type``, since it can
        express directions no field list can (e.g. 30 deg).
        """
        nd = self.ndim
        if self._src_each is not None:
            if override is not None:
                raise ValueError(
                    f"source_vector sets one body-force direction for every "
                    f"source, but source_type={self.source_type} gives each "
                    f"source its own fields: a force at an angle is two sources "
                    f"at one point, ['u_x'] and ['u_z'], with the wavelet scaled "
                    f"by each component.")
            return None
        if self._src_moment is not None:
            if override is not None:
                raise ValueError(
                    f"source_vector sets a body-force direction, but "
                    f"source_type={self.source_type} is a stress (moment-"
                    f"tensor) source; give a force source_type to use it.")
            return None
        if override is not None:
            vec = tuple(float(c) for c in override)
            if self._src_payload is not None and len(vec) != self._n_src:
                own = [s.name for s in self.equation.field_specs
                       if s.supports_source]
                raise ValueError(
                    f"source_vector on {self.equation.__name__} has one entry "
                    f"per source field ({', '.join(own)}); got {len(vec)}")
            return vec
        if self._src_payload is not None:      # an equation's named sources
            return tuple(self._src_payload)
        if self._src_force_axes is not None:
            return tuple(1.0 if a in self._src_force_axes else 0.0
                         for a in range(nd))
        names = [s.name for s in self.equation.field_specs if s.supports_source]
        return tuple(1.0 if n in self.source_type else 0.0 for n in names[:nd])

    # ------------------------------------------------------------------ #
    # interior index -> physical coords (metres) in the padded grid.
    # 2-D index row [ix, iz] -> (x, z); 3-D [ix, iy, iz] -> (x, y, z).
    # ------------------------------------------------------------------ #
    def _coords(self, idx_row) -> tuple:
        if self._imported is not None:            # metres on the given mesh
            return tuple(float(idx_row[k]) for k in range(self.ndim))
        # idx_row is in FD column order (x first, z last); ``self._pad0`` /
        # ``self.shape`` are in (z, [y,] x) order — reverse to align.
        rev_pad = self._pad0[::-1]                # (x, [y,] z)
        return tuple((float(idx_row[k]) + rev_pad[k]) * self.dh
                     for k in range(self.ndim))

    def _coords_rows(self, rows) -> list:
        """:meth:`_coords` of every row of an ``(n, ndim)`` array: one host
        read and one array op instead of a tensor index and a ``float()`` per
        entry (a tenth of a second per call at 10 000 sources). The same
        float64 sum and product per entry, so the same coordinates bitwise."""
        vals = torch.as_tensor(rows).detach().cpu().to(torch.float64)
        vals = vals.reshape(-1, self.ndim)
        if self._imported is None:
            pad = torch.tensor(self._pad0[::-1], dtype=torch.float64)
            vals = (vals + pad) * self.dh
        return [tuple(r) for r in vals.tolist()]

    def _refuse_above_surface(self, idx, role):
        """Refuse grid points ``[ix, [iy,] iz]`` above the topography.

        The curved mesh starts at the surface, so such a point is in no
        element, and the locator would only say it found none. The surface
        row of a fractional column is the one the mesh is built from
        (:class:`_SurfaceRows`: linear between columns); a point on it, up to
        round-off, is in the model.
        """
        if self.topography is None:
            return                # (a mesh given as it is: its locator refuses a point outside)
        c = idx.detach().cpu().double().reshape(-1, self.ndim)
        rows = self.topography

        def axis(p, n):
            p = p.clamp(0.0, n - 1)
            i0 = p.floor().long().clamp(max=n - 1)
            return i0, (i0 + 1).clamp(max=n - 1), p - i0

        x0, x1, fx = axis(c[:, 0], rows.shape[-1])
        if self.ndim == 2:
            surf = rows[x0] + fx * (rows[x1] - rows[x0])
        else:
            y0, y1, fy = axis(c[:, 1], rows.shape[0])
            lo = rows[y0, x0] + fx * (rows[y0, x1] - rows[y0, x0])
            hi = rows[y1, x0] + fx * (rows[y1, x1] - rows[y1, x0])
            surf = lo + fy * (hi - lo)
        bad = (c[:, -1] < surf - 1e-3).nonzero().flatten()
        if bad.numel():
            i = int(bad[0])
            where = ", ".join(f"{v:g}" for v in c[i].tolist())
            col = ", ".join(f"{v:g}" for v in c[i, :-1].tolist())
            raise ValueError(
                f"{bad.numel()} {role}(s) above the topography, e.g. "
                f"[{where}] where the surface of column [{col}] is row "
                f"{float(surf[i]):.2f}. Sources and receivers are model grid "
                f"indices [ix, {'iy, ' if self.ndim == 3 else ''}iz], iz in "
                f"rows of dh from the top of the model: put them at or below "
                f"the surface row of their column.")

    # ------------------------------------------------------------------ #
    # forward — PropTorch-compatible signature
    # ------------------------------------------------------------------ #
    # ------------------------------------------------------------------ #
    # forward
    # ------------------------------------------------------------------ #
    def forward(self, wavelet, sources, receivers, models=None, **kw):
        """See :meth:`_forward_fields` for the full option reference. This
        wrapper adds the derived receiver components: requested ``p`` /
        ``vx`` / ``vy`` / ``vz`` are produced from the recorded base traces
        (p = -chi_ddot, v = u_dot) so callers get FD-aligned pressure /
        particle-velocity data without converting anything themselves.

        On the potential forms the wavelet is the pressure source: what is
        recorded is the run driven by minus its double time integral (see
        :func:`_pressure_to_potential_wavelet`). Without snapshots that run is
        not made: the system is linear and time-invariant, so the run driven
        by the wavelet itself records ``p`` sample for sample, and ``chi`` /
        ``u`` / ``v`` are its running integrals -- no difference of a float32
        double integral, and no one-sided end sample.

        The backward runs on the incoming gradient times a power of two, and the
        gradients it returns are divided by it again (:mod:`.backward_scale`):
        exact, and it keeps the float32 sums of the moduli gradients -- per
        pascal, ~1e-34 under a unit wavelet -- above the flush to zero.
        A mesh that requires grad is an input too: the call runs on a copy of it whose
        tensors are divided as well (:meth:`_scaled_mesh`)."""
        from sweep.initial_state import refuse_state_keys
        refuse_state_keys(kw, "PropSEM", instead="Use the finite-difference PropTorch(..., "
                          "impl='eager'), the one backend that starts from a given state.")
        in_mesh = mesh_requires_grad(self._mesh)
        if self._use_c:
            refuse_c_mesh_gradient(self._mesh)
        if in_mesh and self._memory == "boundary":
            raise NotImplementedError(
                "BoundarySaving() has no gradient in the mesh, whose tensors require grad: "
                "use memory=Full() or Ckpt(), or detach the mesh for the model gradients "
                "alone.")
        scale = BackwardScale() if torch.is_grad_enabled() else None
        if scale is not None:
            wavelet, sources, receivers, models = (
                scale.input(x) for x in (wavelet, sources, receivers, models))
            kw = {k: scale.input(v) for k, v in kw.items()}
        # the CUDA driver calls inside run at this call's scale, not at their own
        with (scaled_above() if scale is not None else contextlib.nullcontext()), \
                (self._scaled_mesh(scale) if in_mesh else contextlib.nullcontext()):
            out = self._forward_fields(wavelet, sources, receivers,
                                       models=models, **kw)
        if scale is not None and self._illumination is not None:
            self._illumination.backward_scale = scale    # R adds the unscaled adjoint
        if isinstance(out, tuple):                       # return_wavefield
            seis, snaps = out
            seis = self._apply_derived_receivers(seis)
            return (seis if scale is None else scale.watch(seis)), snaps
        seis = self._apply_derived_receivers(
            out, pressure_run=self._pressure_wavelet)
        return seis if scale is None else scale.watch(seis)

    @contextlib.contextmanager
    def _scaled_mesh(self, scale):
        """Run on a copy of the mesh whose tensors that require grad are inputs of the call's
        backward scale. The C-PML profile built on it carries this call's graph, so it is
        not kept for the next."""
        mesh = self._mesh
        self._mesh = copy.copy(mesh)
        for name, t in vars(mesh).items():
            object.__setattr__(self._mesh, name, scale.input(t))
        try:
            yield
        finally:
            self._mesh, self._cpml_key, self._cpml_val = mesh, None, None

    def _set_nt(self, wavelet):
        """This call's ``nt``: the wavelet's length, which a ``nt`` given to
        the constructor must match. A new length drops the strip driver,
        whose consts carry the old one."""
        shape = getattr(wavelet, "shape", None)
        n = int((shape if shape is not None else torch.as_tensor(wavelet).shape)[-1])
        if self._nt_given is not None and n != self._nt_given:
            raise ValueError(
                f"the wavelet has {n} samples but this propagator was built "
                f"with nt={self._nt_given}")
        if n != self.nt:
            self.nt = n
            self._dd1 = None

    def _forward_fields(self, wavelet, sources, receivers, models=None,
                        adj=False, return_wavefield=False,
                        source_vector=None,
                        pml_guard="warn", snapshot_times=None,
                        snapshot_interval=None, **kwargs):
        """``return_wavefield=True`` (eager only) returns ``(seis, snapshots)``
        as ``PropTorch`` does, with the same ``snapshot_times`` /
        ``snapshot_interval`` rule (default: every step) and the same layout:
        ``snapshots`` is ``(nsnap, nfield, nshots, 1, *grid)``, detached and on
        the host, the grid being the model and its absorbing layer; ``nfield``
        runs over :attr:`snapshot_fields` (the fields the receivers record
        from) and the steps are :attr:`snapshot_times_last`. Each grid point
        takes the SEM field through its element's basis (zero above a
        topography). The shots then run one by one.

        The gradient memory is the constructor's ``memory``:
        ``BoundarySaving()`` runs the backward pass with boundary-saving
        wavefield reconstruction (peak memory ~flat in ``nt``), at the cost of
        one extra forward per step in backward; seismograms unchanged, model
        gradient exact in the lossless interior. ``Full()`` keeps the full
        autograd tape; ``Ckpt(chunks=k)`` checkpoints it in ``k``-step chunks.

        The eager step is compiled as the constructor's ``eager_options`` say: by
        default it is (``EagerOptions(use_compile=False)`` runs it as it is).

        ``models`` is ``[vp]`` for acoustic and ``[vp, vs, rho]`` for elastic.
        ``source_vector`` (elastic only) is the body-force direction; default is
        a unit vertical force (a stress ``source_type`` refuses it). The
        seismogram is ``(nshots, nt, nrec, ncomp)``
        for both, matching the FD ``PropTorch``: ``ncomp = 1`` for acoustic and
        the receiver-field components for elastic.

        Source acquisition mirrors the FD ``PropTorch`` (three modes, picked by
        ``sources``/``wavelet`` shape):

        * **A1** ``wavelet=(nt,)``, ``sources=(nshots, nd)`` — multi-shot, shared
          wavelet (vmap-batched over shots).
        * **A2** ``wavelet=(nshots, nt)``, ``sources=(nshots, nd)`` — multi-shot,
          per-shot wavelet.
        * **B**  ``wavelet=(nt,)`` or ``(nsrc, nt)``, ``sources=(1, nsrc, nd)``,
          ``receivers=(1, nrec, nd)`` — source encoding: one super-shot of
          ``nsrc`` superposed point sources. ``(nsrc, nt)`` gives each source its
          own time function (polarity / amplitude / time-shift encoding); the
          gradient is the true cross-talk source-encoded gradient. Output is
          ``(1, nt, nrec, ncomp)``.

        Which path a call takes (the eager rows are ``_forward_eager``'s):

        ===========================  ==================================
        3-D acoustic C-PML on CUDA   ``_forward_c_dd3d`` (one strip,
                                     before any global equation)
        other equations on CUDA      ``_forward_c``: batched when
                                     ``_c_batchable``, else its loop
        eager, boundary saving       ``_forward_bs_single``, that
                                     looped, or ``_forward_bs_batched``
        eager, full tape             ``props[0].forward``, that looped,
                                     or ``_run_batched``
        ===========================  ==================================
        """
        _reject_unsupported(self, kwargs, adj=adj,
                            return_wavefield=return_wavefield, models=models,
                            snapshot_times=snapshot_times,
                            snapshot_interval=snapshot_interval)
        # A dual tensor (forward-mode AD): the compiled step, the default, drops
        # its tangent (the record's came back as zero) and no SEM path is
        # checked to carry one, so it is refused on every path.
        from sweep.propagator._second_order import has_tangent, refuse_forward_ad
        if has_tangent(wavelet, *(models or ())):
            refuse_forward_ad(
                "PropSEM", "no SEM path is checked to carry a tangent, and the compiled step "
                "drops it (the tangent came back as zero)",
                instead="Take J h from the finite-difference PropTorch(impl='eager') with "
                        "memory=Full() and EagerOptions(use_compile=False), or as a central "
                        "difference of two forwards.")
        # create_graph=True through the compiled step: refused in the first
        # backward, naming use_compile=False (_guard_compiled_create_graph)
        guarded = self._guard_compiled_create_graph([wavelet, source_vector, *models])
        if guarded is not None:
            wavelet, source_vector, *models = guarded
        self._set_nt(wavelet)
        snap_steps = _resolve_snapshot_steps(self.nt, return_wavefield,
                                             snapshot_times, snapshot_interval)
        from .plane_wave import PlaneWave
        if isinstance(sources, PlaneWave):
            return self._forward_plane_wave(wavelet, sources, receivers, models, snap_steps,
                                            source_vector=source_vector, pml_guard=pml_guard)
        acq = _Acq(self, wavelet, sources, receivers, source_vector,
                   potential_wavelet=self._pressure_wavelet and return_wavefield)
        self._illumination = self._illumination_for(models, snap_steps)

        # 3-D acoustic on CUDA: the single-strip DD driver, BEFORE any global
        # equation is built (that build is what it saves) -- see _forward_c_dd3d
        if self._use_c and self._dd3d_route(models):
            if self._illumination is not None:
                raise NotImplementedError(
                    "compute_illumination is not wired on the 3-D acoustic strip "
                    "driver; use impl='eager'.")
            if self._spatial:
                raise NotImplementedError(
                    f"receiver_type {sorted(self._spatial)} records spatial derivatives, "
                    f"which the 3-D acoustic strip driver does not; use impl='eager'.")
            # NOTE bs_store_dtype_elem is not forwarded: this route rings
            # nodes only, and the element knob is refused there
            return self._forward_c_dd3d(acq.shot_src, acq.receivers,
                                        acq.wav_per_shot, models, pml_guard)

        eq, pershot_eqs = self._resolve_model_batch(models)
        acq.check_pershot(pershot_eqs)
        # what the spatial receivers' material factors are taken from (forward)
        self._spatial_call = (acq.receivers, eq, pershot_eqs) if self._spatial else None

        if self._use_c:                                  # CUDA SEM backend
            # NOTE pml_guard is not forwarded: the C route locates its
            # stamps through build_point_stamp, which has no placement
            # guard (the eager SEMPropagator.build does). Deliberate.
            return self._forward_c(eq, acq.shot_src, acq.receivers,
                                   acq.wav_per_shot, memory=self._memory,
                                   store_dtype=self._bs_store,
                                   store_dtype_elem=self._bs_store_elem,
                                   sv=acq.sv, pershot_eqs=pershot_eqs)

        # Eager: build the per-shot propagators, then run them. The build
        # locates every point stamp and runs the PML placement guard, so it
        # stays AHEAD of the runner choice -- a source in the absorbing band
        # must be reported before a checkpoint/nshots quarrel is.
        props = self._build_props(eq, pershot_eqs, acq, pml_guard)
        compile_options = self._compile_options()
        if snap_steps is not None:
            return self._forward_snapshots(props, acq, snap_steps,
                                           compile_options=compile_options)
        return self._forward_eager(eq, pershot_eqs, props, acq,
                                   memory=self._memory,
                                   compile_options=compile_options,
                                   checkpoint_chunk=self._ckpt_chunk,
                                   store_dtype=self._bs_store,
                                   illumination=self._illumination,
                                   records=backward_will_run(
                                       models, acq.wav_per_shot, acq.sv))

    def _structured_only(self, what):
        """Refuse ``what`` on a mesh with explicit connectivity (doubling layers, or a
        mesh given as it is): it reads the mesh by element rows and columns, or is not
        checked there yet."""
        self._grid_only(what)
        # a conforming mesh is always built (set, or built at construction); the
        # structured ones may not be yet, and need not be for this test
        if self._mesh is not None and is_conforming(self._mesh):
            raise NotImplementedError(
                f"{what} is not available on a mesh with explicit connectivity (doubling "
                f"layers) yet; it runs on the structured meshes")

    def _grid_only(self, what):
        """Refuse ``what`` on a propagator built on a given mesh (:meth:`from_mesh`): it
        reads the model grid, which that propagator does not have."""
        if self._imported is not None:
            raise NotImplementedError(
                f"{what} reads the model grid; a propagator on a given mesh "
                f"(PropSEM.from_mesh) has none")

    # ------------------------------------------------------------------ #
    # Plane-wave incidence (sweep.sem.plane_wave): one shot whose source is the
    # band's nodal loads, a time series per node and component
    # ------------------------------------------------------------------ #
    def _plane_wave_band(self, eq, wave):
        """The injection band of ``wave`` on ``eq``: its box (model grid units, on element
        edges; default one element in from the model's edges, from the top down when the
        top is free) as element ranges of the padded mesh."""
        from .plane_wave import injection_band
        if self.ndim != 2:
            raise NotImplementedError("plane-wave incidence is wired for the 2-D SEM")
        self._structured_only("plane-wave incidence")
        no, (pz, px), (nz, nx) = self.n_order, self._pad0, self.shape
        # the top is free unless an absorbing layer sits on it (abcn=0: every side is)
        top_free = "top" in self.free_surface or self.abcn_elements == 0
        if wave.box is None:
            (x0, z0), (x1, z1) = (no, 0 if top_free else no), (nx - 1 - no, nz - 1 - no)
        else:
            (x0, z0), (x1, z1) = wave.box

        def edge(v, pad, name):
            k = (float(v) + pad) / no
            if abs(k - round(k)) > 1e-9:
                raise ValueError(
                    f"the plane wave's box has {name} = {v}, not on an element edge (a "
                    f"multiple of n_order = {no} in model grid units)")
            return int(round(k))

        ex0, ex1 = edge(x0, px, "x0"), edge(x1, px, "x1")
        ez0, ez1 = edge(z0, pz, "z0"), edge(z1, pz, "z1")
        # the model's elements, [lo, hi) per axis: the band must lie among them
        lo_x, lo_z = px // no, pz // no
        hi_x, hi_z = lo_x + (nx - 1) // no, lo_z + (nz - 1) // no
        if not (ex0 - 1 >= lo_x and ex1 + 1 <= hi_x and ez1 + 1 <= hi_z
                and (ez0 == 0 or ez0 - 1 >= lo_z) and ex0 < ex1 and ez0 < ez1):
            raise ValueError(
                f"the plane wave's box {((x0, z0), (x1, z1))} leaves no room for its band "
                f"(one element around it) inside the model {self.shape}")
        origin = None if wave.origin is None else self._coords(wave.origin)
        return injection_band(eq, wave, rows=(ez0, ez1), cols=(ex0, ex1),
                              nex=self._elems_pad[-1], top_free=top_free, origin=origin)

    def free_field(self, wavelet, wave, points, models):
        """The plane wave ``wave`` of the background ``models`` have outside its box --
        what the records inside the box would be with nothing there to scatter -- at
        ``points`` ``(n, 2)`` (model grid units, x first): the displacement ``(n, nt, 2)``
        (z down; SH's ``u_y``: ``(n, nt, 1)``; float64, on the CPU for MPS) at the records'
        times."""
        if self._use_c:
            raise NotImplementedError("plane-wave incidence runs on impl='eager'")
        from sweep._float64 import float64_device
        self._set_nt(wavelet)
        eq, pershot = self._resolve_model_batch(models)
        if pershot is not None:
            raise ValueError("free_field takes one model, not a per-shot batch")
        free = self._plane_wave_band(eq, wave).free
        xz = torch.tensor([self._coords(q) for q in torch.as_tensor(points).reshape(-1, 2)],
                          dtype=torch.float64)
        w = torch.as_tensor(wavelet).to(float64_device(self.dev))
        # the record of step n is the state it makes, at (n + 1) dt
        u = free.displacement(xz[:, 0], xz[:, 1], w, self.dt, self.nt, t0=self.dt)
        return u.transpose(1, 2)

    def _forward_plane_wave(self, wavelet, wave, receivers, models, snap_steps, *,
                            source_vector=None, pml_guard="warn"):
        """``_forward_fields`` for a :class:`~sweep.sem.plane_wave.PlaneWave`: one shot,
        the band's loads as per-source series on its nodes, through the eager runners."""
        from .plane_wave import band_injection
        from .propagator import _check_pml_placement, build_point_stamps, locate_points
        if self._use_c:
            raise NotImplementedError(
                "plane-wave incidence runs on impl='eager': its loads are a time series per "
                "band node, and the C kernels take one shared wavelet")
        if source_vector is not None:
            raise ValueError("source_vector is a point force's direction; a plane wave "
                             "carries its own load")
        if self._source_type_given:
            raise ValueError(
                f"source_type={self.source_type} is what a point source drives; a plane wave "
                "carries its own load (forces on its band): build the propagator without "
                "source_type for it")
        wavelet = torch.as_tensor(wavelet)
        if wavelet.dim() != 1:
            raise ValueError(f"a plane wave takes one (nt,) wavelet; got "
                             f"{tuple(wavelet.shape)}")
        receivers = torch.as_tensor(receivers)
        if receivers.dim() != 3 or receivers.shape[0] != 1 or receivers.shape[2] != 2:
            raise ValueError(f"a plane wave is one shot: receivers must be (1, nrec, 2); "
                             f"got {tuple(receivers.shape)}")
        eq, pershot = self._resolve_model_batch(models)
        if pershot is not None and len(pershot) != 1:
            raise ValueError(f"a plane wave is one shot; the per-shot models carry "
                             f"B={len(pershot)}")
        inj = band_injection(eq, self._plane_wave_band(eq, wave), wavelet, self.dt, self.nt)

        self._refuse_above_surface(receivers, "receiver")     # as _Acq does
        xz = self._rec_row(receivers, 0)
        _check_pml_placement(eq, [], xz, pml_guard)
        locate_points(eq.mesh, xz)
        prop = inj.propagator(eq, self.dt, self.nt,
                              self._with_gradients(build_point_stamps(eq.mesh, xz), xz),
                              receiver_type=list(self._recv_base))
        prop.grid_label = self._grid_label()
        acq = _PlaneWaveShot(receivers, inj.wavelet(self.dtype).to(self.dev))
        self._spatial_call = (receivers, eq, pershot) if self._spatial else None
        self._illumination = self._illumination_for(models, snap_steps)
        compile_options = self._compile_options()
        if snap_steps is not None:
            return self._forward_snapshots([prop], acq, snap_steps,
                                           compile_options=compile_options)
        return self._forward_eager(eq, pershot, [prop], acq, memory=self._memory,
                                   compile_options=compile_options,
                                   checkpoint_chunk=self._ckpt_chunk,
                                   store_dtype=self._bs_store,
                                   illumination=self._illumination,
                                   records=backward_will_run(models, acq.wav_per_shot))

    def _illumination_for(self, models, snap_steps):
        """This call's illumination holder, or ``None`` when it is off."""
        if not self.compute_illumination:
            return None
        if snap_steps is not None:
            raise ValueError("compute_illumination and return_wavefield are exclusive.")
        if self._imported is not None:
            raise NotImplementedError("compute_illumination on a given mesh "
                                      "(PropSEM.from_mesh) is not checked yet")
        from .illumination import Illumination
        s = tuple(models[0].shape)
        grid = s == tuple(self.shape) or s[1:] == tuple(self.shape)
        return Illumination(self, gll_native=not grid)

    # ------------------------------------------------------------------ #
    # The eager propagator factory: acquisition -> one SEMPropagator per shot
    # ------------------------------------------------------------------ #
    def _rec_row(self, receivers, b):
        """Shot ``b``'s receiver row in metres. The interior->padded shift
        lives in ``_coords``; this is the row loop that stood open-coded in
        the eager build, in ``_forward_c``'s stamp cache and in
        ``_forward_c_dd3d``."""
        return self._coords_rows(receivers[b])


    def _eager_source_stamp(self, sv):
        """The ``(kind, payload)`` the EAGER build stamps at every source point,
        or ``None`` for the acoustic single-source-field case (where
        ``SEMPropagator.build``'s own default -- scalar, unit -- is what the
        caller wants and passing it explicitly would only be a second copy of it).

        NOTE this is NOT the same expression as ``_forward_c``'s: the eager build
        first honours an equation-declared ``propsem_source`` (fluid-solid: a
        scalar injected into chi), where impl='c' hard-codes scalar/force and
        relies on its positional zip to land the stamp. They agree for every
        equation that is both C-supported and stamp-carrying; unifying them is a
        behaviour change on the C side and is deliberately NOT done here.
        """
        if self.is_acoustic:
            return None
        stamp = getattr(self.equation, "propsem_source", None)
        if stamp is not None and self._src_payload is None:
            kind, payload = stamp         # equation-declared injection (arity pinned)
            return kind, payload
        if self._src_moment is not None:
            return "moment_tensor", self._src_moment
        return "force", sv


    def _build_props(self, eq, pershot_eqs, acq, pml_guard):
        """One :class:`SEMPropagator` per shot, built from the acquisition.

        Rebuilt on EVERY call by design: ``build`` is where the point stamps are
        located and where ``pml_guard`` runs, and both have to see this call's
        coordinates and this call's equation (a cache keyed on less than that is
        how a reused propagator would answer with the previous model's mesh).
        """
        stamp = self._eager_source_stamp(acq.sv)
        props = []
        for b in range(acq.nshots):
            nsrc = len(acq.shot_src[b])
            if self._src_each is not None:          # a source_type per source
                extra = dict(source_kinds=[e[0] for e in self._src_each],
                             source_payloads=[e[1] for e in self._src_each])
            else:
                extra = ({} if stamp is None else
                         dict(source_kinds=[stamp[0]] * nsrc,
                              source_payloads=[stamp[1]] * nsrc))
            props.append(SEMPropagator.build(
                pershot_eqs[b] if pershot_eqs is not None else eq,
                dt=self.dt, nt=self.nt,
                source_xz=acq.shot_src[b],
                receiver_xz=self._rec_row(acq.receivers, b),
                receiver_type=self._recv_base,
                pml_guard=pml_guard, **extra))
            props[-1].receivers = self._with_gradients(props[-1].receivers,
                                                       self._rec_row(acq.receivers, b))
            props[-1].grid_label = self._grid_label()
        return props

    def _with_gradients(self, stamps, xz):
        """The receivers' stamps followed, axis by axis, by their gradient stamps when a
        spatial receiver component is asked for (see :mod:`sweep.sem.receivers`): the
        propagators record every base field there as at any receiver, and
        :meth:`_apply_derived_receivers` combines the derivatives. A field's gradient jumps
        across element edges, so a receiver on one takes every element there, as a moment
        source is stamped in each (:class:`~sweep.sem.propagator.EdgeStamp`): ``2**ndim``
        slots per receiver and axis, the parts after the first repeated with no weight
        (:meth:`_gradient_weights`), so that every shot has the same number."""
        if not self._grad_axes:
            return stamps
        from .propagator import GradientStamp
        parts = [self._edge_parts(c)[0] for c in xz]
        k = 2 ** self.ndim
        parts = [ps + [ps[-1]] * (k - len(ps)) for ps in parts]
        return list(stamps) + [GradientStamp(ps[q], a) for a in self._grad_axes
                               for q in range(k) for ps in parts]

    def _edge_parts(self, xz):
        """``(stamps, shares)`` of a receiver point: one stamp in its element inside it,
        one in every element that meets at it on an edge or corner (their sector shares)."""
        from .propagator import EdgeStamp, build_moment_stamp
        st = build_moment_stamp(self.mesh, *xz)
        if isinstance(st, EdgeStamp):
            return list(st.parts), [float(w) for w in st.weights]
        return [st], [1.0]

    def _gradient_weights(self, xz, eq):
        """``(nrec, 2**ndim)``: each gradient slot's share in its receiver's derivative. On
        an edge, the elements of the receiver's own medium only (a fluid-solid form's other
        field is dead there), renormalised."""
        k = 2 ** self.ndim
        domain = getattr(eq, "domain", None)
        rows = []
        for c, home in zip(xz, self._located(xz)):
            parts, shares = self._edge_parts(c)
            if domain is not None:
                same = [bool(domain.is_elastic[p.elem_id]) == bool(domain.is_elastic[home])
                        for p in parts]
                shares = [w if ok else 0.0 for w, ok in zip(shares, same)]
                total = sum(shares)
                shares = [w / total for w in shares]
            rows.append(shares + [0.0] * (k - len(shares)))
        return torch.tensor(rows, dtype=torch.float64)

    def _located(self, xz):
        """The element every receiver point is located in (its plain stamp's)."""
        from .propagator import build_point_stamps
        return [st.elem_id for st in build_point_stamps(self.mesh, xz)]

    def _grid_label(self):
        """How compile notices name this problem's size: the model grid."""
        if self._imported is not None:
            return f"a {self.mesh.n_elements}-element mesh"
        return "a " + "x".join(str(n) for n in self.shape) + " grid"

    def _forward_snapshots(self, props, acq, steps, *, compile_options=None):
        """``return_wavefield=True``: each shot's full-tape forward with its
        snapshots -> ``(seis, snaps)``, seis as ``_forward_eager`` returns it
        and snaps ``(nsnap, nfield, nshots, 1, *grid)`` on the host.

        One shot at a time, the per-shot-model loop's form: the vmapped batch
        keeps no per-step state to copy out, and snapshots are for looking at,
        not for speed. The seismogram is the same number either way (the loop
        and the vmap are bit-identical; see _run_batched).
        """
        self._structured_only("return_wavefield (snapshots on the grid)")
        seis, snaps = [], []
        for b in range(acq.nshots):
            s, w = props[b].forward(acq.wav_per_shot[b],
                                    compile_options=compile_options,
                                    snapshot_times=steps)
            seis.append(s)
            w = w.detach().cpu()                # (nsnap, nfield, n_global)
            snaps.append(self._on_grid(w.reshape(-1, w.shape[-1]))
                         .reshape(w.shape[:2] + self._grid_shape()))
        self.snapshot_times_last = tuple(steps)
        return torch.stack(seis, 0), torch.stack(snaps, 2).unsqueeze(3)

    # ------------------------------------------------------------------ #
    # GLL -> grid for return_wavefield: every grid point of the model and its
    # absorbing layer takes the SEM field through its element's basis
    # ------------------------------------------------------------------ #
    def _grid_shape(self):
        """The snapshot grid, (z, [y,] x): the model and its absorbing layer,
        the grid PropTorch's snapshots are on."""
        return tuple(e * self.n_order + 1 for e in self._elems_pad)

    def _grid_points(self):
        """``(elem, wz, col, col_w)`` over the snapshot grid's points in
        (z, [y,] x) order: each point's element, its basis weights along z
        (0 above a topography) and its lateral column, whose basis weights
        over an element face are ``col_w[col]``.

        The lateral axes are uniform in every mesh PropSEM builds, so a
        column's element and local coordinate follow from its index. Along z
        the element rows are found on the mesh's own element faces -- flat,
        or graded under a topography, where z is linear in the element's eta
        on every column -- so this is exact for both. Cached per mesh.
        """
        cached = getattr(self, "_grid_pts", None)
        mesh = self.mesh
        if cached is not None and cached[0] is mesh:
            return cached[1]
        from .basis.gll import gll_nodes_weights
        no, ng = self.n_order, self.n_order + 1
        nodes = gll_nodes_weights(no, dtype=torch.float64)[0]
        grid = self._grid_shape()

        def lateral(n_pts, n_el):
            i = torch.arange(n_pts)
            e = (i // no).clamp(max=n_el - 1)
            return e, _lagrange(nodes, 2.0 * (i - e * no).double() / no - 1.0)

        ex, wx = lateral(grid[-1], self._elems_pad[-1])
        if self.ndim == 2:
            col_e, col_w = ex, wx                              # (Ncol,), (Ncol, ng)
        else:
            ey, wy = lateral(grid[1], self._elems_pad[1])
            col_e = (ey[:, None] * self._elems_pad[-1] + ex[None, :]).reshape(-1)
            col_w = (wy[:, None, :, None] * wx[None, :, None, :]).reshape(
                col_e.numel(), ng * ng)
        n_lat = 1
        for e in self._elems_pad[1:]:
            n_lat *= e
        nez = mesh.nez                    # the mesh's rows (a graded mesh has its own)
        z_e = mesh.z_e.detach().cpu().double().reshape(mesh.n_elements, ng, -1)
        top, bot = z_e[:, 0], z_e[:, -1]                       # (E, ng_lat)
        z0 = torch.stack([(top[ez * n_lat + col_e] * col_w).sum(-1)
                          for ez in range(nez)], 1)            # (Ncol, nez)
        z1 = torch.stack([(bot[ez * n_lat + col_e] * col_w).sum(-1)
                          for ez in range(nez)], 1)
        zq = (torch.arange(grid[0], dtype=torch.float64) * self.dh).expand(
            col_e.numel(), grid[0]).contiguous()               # (Ncol, Nz)
        # the element whose rows hold the point; only the surface gets a
        # tolerance (float32 mesh coordinates) -- inside, a point a hair above
        # an element edge belongs to the element above it
        row = torch.searchsorted(z0, zq, right=True) - 1
        air = zq < z0[:, :1] - 1e-4 * self.dh
        row = row.clamp(0, nez - 1)
        a, b = z0.gather(1, row), z1.gather(1, row)
        eta = (2.0 * (zq - a) / (b - a) - 1.0).clamp(-1.0, 1.0)
        wz = _lagrange(nodes, eta.reshape(-1)).reshape(eta.shape + (ng,))
        wz[air] = 0.0
        elem = row * n_lat + col_e[:, None]
        # (Ncol, Nz) -> the grid's (z, column) order
        tables = (elem.T.reshape(-1), wz.transpose(0, 1).reshape(-1, ng),
                  torch.arange(col_e.numel()).repeat(grid[0]), col_w)
        self._grid_pts = (mesh, tables)
        return tables

    def _on_grid(self, vals):
        """GLL values ``(K, n_global)`` -> ``(K, npoints)`` at the snapshot
        grid's points, in chunks of points. A product and a sum over the
        element's nodes, not a matrix product: every point then sums in the
        same order however many snapshots come along, so a snapshot is the
        same bits whichever others were asked for."""
        elem, wz, col, col_w = self._grid_points()
        ng = self.n_order + 1
        ib = self.mesh.ibool.detach().cpu().long().reshape(-1, ng, col_w.shape[1])
        out = vals.new_zeros(vals.shape[0], elem.numel())
        step = max(1, (1 << 24) // max(1, vals.shape[0] * ib[0].numel()))
        for s in range(0, elem.numel(), step):
            sl = slice(s, s + step)
            w = (wz[sl, :, None] * col_w[col[sl], None, :]).to(vals.dtype)
            out[:, sl] = (vals[:, ib[elem[sl]]] * w).sum((-2, -1))
        return out

    # ------------------------------------------------------------------ #
    # The one eager entry: built props + mode -> seismogram
    # ------------------------------------------------------------------ #
    def _forward_eager(self, eq, pershot_eqs, props, acq, *, memory=None,
                       compile_options=None, checkpoint_chunk=None,
                       store_dtype=None, illumination=None, records=True):
        """Run the built props under one memory mode -> ``(nshots, nt, nrec,
        ncomp)``. Reads like ``prop_c.sem_c_forward_shot_batch``: the props carry
        the acquisition, the keywords carry the mode, and the body is the runner
        table.

        Four runners, in the order the conditions are tested:

        ==========================  ================================================
        memory='boundary',          single shot -> ``_forward_bs_single``
        a call that records         per-shot models -> the same, looped (the
                                    vmapped rollout closure-captures ONE
                                    equation's coefficients)
                                    shared model, nshots>1 -> ``_forward_bs_batched``
        memory=None/'full'/Ckpt,    single shot -> ``props[0].forward`` (no vmap
        or a call that records      overhead)
        nothing                     per-shot models -> that, looped
                                    shared model, nshots>1 -> ``_run_batched``
                                    (vmapped)
        ==========================  ================================================

        ``records`` (``cdrive.backward_will_run`` over the call's models,
        wavelet and source vector) is whether a backward can run through the
        call. One that cannot has no boundary to save, and the full-tape
        runner then keeps nothing either: boundary saving used to build its
        reconstruction state and save the band every step under ``no_grad``.

        ``checkpoint_chunk`` (``Ckpt(chunks=...)``) reaches all three full-tape
        branches: ``props[b].forward`` runs the checkpointed rollout of
        :mod:`sweep.sem.ckpt_rollout` (CUDA graphs on CUDA), ``_run_batched``
        checkpoints its vmapped chunks with ``torch.utils.checkpoint``.
        ``compile_options`` (the ``EagerOptions`` to compile with, or ``None``)
        reaches every runner but the vmapped boundary-saving batch, whose
        reverse march runs uncompiled.
        """
        recv_idxs = self._recv_idxs(eq)
        nshots = acq.nshots

        if illumination is not None:
            # the adjoint wavefield is read off the tape: the full one, shot by
            # shot. The default strategy gives way, as for snapshots.
            if (memory == "boundary" or checkpoint_chunk) and self._memory_explicit:
                raise ValueError(
                    "compute_illumination on impl='eager' reads the adjoint wavefield "
                    "off the full tape: it is not available with memory="
                    f"{'BoundarySaving' if memory == 'boundary' else 'Ckpt'}() there "
                    "(impl='c' keeps it under boundary saving).")
            return torch.stack([props[b].forward(acq.wav_per_shot[b],
                                                 compile_options=compile_options,
                                                 illumination=illumination)
                                for b in range(nshots)], 0)

        if memory == "boundary" and records:
            if nshots == 1:                          # single shot: no vmap overhead
                return self._forward_bs_single(
                    eq, props[0], acq.wav_per_shot[0], recv_idxs,
                    compile_options=compile_options, store_dtype=store_dtype).unsqueeze(0)
            if pershot_eqs is not None:
                # per-shot models: the vmapped rollout closure-captures ONE
                # equation's coefficients, so batch by looping instead.
                return torch.stack([self._forward_bs_single(
                    pershot_eqs[b], props[b], acq.wav_per_shot[b], recv_idxs,
                    compile_options=compile_options,
                    store_dtype=store_dtype) for b in range(nshots)], 0)
            return self._forward_bs_batched(eq, props, acq, recv_idxs,
                                            store_dtype=store_dtype)

        if nshots == 1:                              # single shot: no vmap overhead
            # (nt, nrec, ncomp) from the low level -> (1, nt, nrec, ncomp);
            # Ckpt runs the checkpointed rollout (sweep.sem.ckpt_rollout)
            return props[0].forward(acq.wav_per_shot[0], compile_options=compile_options,
                                    checkpoint_chunk=checkpoint_chunk).unsqueeze(0)
        if pershot_eqs is not None:
            # per-shot models: vmap's mapped-step closure captures ONE
            # equation's coefficient tensors, so run the shots as a loop. A
            # broadcast (shared) model still reaches the vmapped path below.
            return torch.stack([props[b].forward(acq.wav_per_shot[b],
                                                 compile_options=compile_options,
                                                 checkpoint_chunk=checkpoint_chunk)
                                for b in range(nshots)], 0)
        return self._run_batched(eq, props, acq.wav_per_shot, recv_idxs,
                                 chunk_size=checkpoint_chunk,
                                 compile_options=compile_options)

    # ------------------------------------------------------------------ #
    # The receiver gather, in ONE place: it was written out verbatim in
    # _forward_bs_single, the batched BS block and _run_batched (and reads the
    # same two things every time -- the global node ids behind a stamp's element
    # and the stamp's Lagrange weights).
    # ------------------------------------------------------------------ #
    def _gather_rows(self, mesh, prop, layout="global"):
        """One shot's ``(rec_G, rec_W)`` -- see ``propagator.receiver_gather``,
        which this and the C consts builder share."""
        return receiver_gather(mesh, prop.receivers, layout)


    def _on_dev(self, G, W):
        return G.to(self.dev), W.to(device=self.dev, dtype=self.dtype)


    def _gather_batch(self, mesh, props, layout="global"):
        """The same, stacked over shots: ``(B, nrec, ngll^d)``."""
        G, W = zip(*(self._gather_rows(mesh, p, layout) for p in props))
        return self._on_dev(torch.stack(G), torch.stack(W))

    # ------------------------------------------------------------------ #
    # The four eager runners
    # ------------------------------------------------------------------ #
    def _forward_bs_single(self, eq, prop, wav, recv_idxs, *,
                           compile_options=None, store_dtype=None):
        """Single-shot boundary-saved rollout -> ``(nt, nrec, ncomp)``."""
        from .boundary_saving import run_boundary_saved
        mesh = eq.mesh
        if wav.dim() == 2:                          # FD mode-B per-source wavelet
            source_spec = prop._build_per_source_patterns(self.dev, self.dtype)
        else:
            source_spec = prop._build_source_patterns(mesh.n_global, self.dev,
                                                      self.dtype)
        rec_G, rec_W = self._on_dev(*self._gather_rows(mesh, prop))
        out = run_boundary_saved(eq, source_spec, wav, rec_G, rec_W,
                                 self.dt, self.nt, compile_options=compile_options,
                                 compile_size=self._grid_label(),
                                 store_dtype=store_dtype, recv_idx=recv_idxs)
        return torch.stack(out, -1).transpose(0, 1)


    def _forward_bs_batched(self, eq, props, acq, recv_idxs, *, store_dtype=None):
        """Multi-shot boundary-saved rollout: ONE vmapped reverse march over all
        shots -> ``(nshots, nt, nrec, ncomp)``. Shared model only -- the mapped
        closure captures one equation's coefficients (the per-shot-model case
        loops :func:`_forward_bs_single` instead).

        It runs uncompiled whatever ``eager_options`` say:
        ``run_boundary_saved_batched`` has no compiled form (compile(vmap) of the
        BS step is a separate lever).
        """
        from .boundary_saving import run_boundary_saved_batched
        mesh = eq.mesh
        pats = [pr._build_source_patterns(mesh.n_global, self.dev, self.dtype)
                for pr in props]
        src_pats = [torch.stack([pl[f] for pl in pats])
                    for f in range(len(pats[0]))]                 # per source field
        rec_G, rec_W = self._gather_batch(mesh, props)
        wav_B = torch.stack(acq.wav_per_shot)                     # (B, nt)
        out = run_boundary_saved_batched(
            eq, src_pats, wav_B, rec_G, rec_W, self.dt, self.nt,
            store_dtype=store_dtype, recv_idx=recv_idxs)
        return torch.stack(out, -1).transpose(1, 2)


    def _run_batched(self, eq, props, wav_per_shot, recv_idxs, *,
                     chunk_size=None, compile_options=None):
        """vmap-batched multi-shot time loop — runs all shots in parallel.

        ``torch.vmap`` vectorises the *single-shot* ``eq.step`` over the shot
        dimension with no kernel changes: the dynamic wavefields are mapped
        (``in_dims=0``) and the constant coefficients are closure-captured.
        Bit-for-bit identical to the per-shot loop; autograd flows to the model.

        ``compile_options`` (an ``EagerOptions``) compiles the vmapped step.
        """
        dev, dtype, dt, nt = self.dev, self.dtype, self.dt, self.nt
        B = len(props)
        mesh = eq.mesh
        n_global = mesh.n_global

        pat_list = [p._build_source_patterns(n_global, dev, dtype) for p in props]
        patterns = [torch.stack([pl[f] for pl in pat_list])
                    for f in range(len(pat_list[0]))]            # (B, n_global)
        rec_G, rec_W = self._gather_batch(mesh, props)           # (B, nrec, ngll^d)
        # an element-local field (Biot's flux, stresses) is gathered from its
        # own layout
        rec_GI = {ri: rec_G if lay == "global" else
                  self._gather_batch(mesh, props, lay)[0]
                  for ri, lay in zip(recv_idxs, field_layouts(eq, recv_idxs))}
        wav_B = torch.stack(wav_per_shot)                        # (B, nt)

        st0 = eq.init_state(dt, dev, dtype)                      # tuple
        dyn = tuple(f.unsqueeze(0).repeat(B, *([1] * f.dim())) for f in st0)
        vstep_plain = torch.vmap(lambda fields, src: eq.step(fields, src, dt),
                                 in_dims=(0, 0))
        vstep = compile_or_fallback(vstep_plain, dev, f"the vmapped {type(eq).__name__} step",
                                    compile_options, size=f"{B} shots on {self._grid_label()}",
                                    captured=eq)
        # The first steps run uncompiled while the fields pick up requires_grad,
        # and a checkpointed chunk's recompute takes the path its forward took
        # (SettledSteps, keyed on the step index).
        settled = SettledSteps()

        ar = torch.arange(B, device=dev)[:, None, None]

        def advance(n0, k, dyn_in):
            d = dyn_in
            chunk = []
            for j in range(k):
                sval = wav_B[:, n0 + j]
                src = [pat * sval[:, None] for pat in patterns]
                d = (vstep if settled.compiled(n0 + j, d) else vstep_plain)(d, src)
                comps = [(d[ri].reshape(B, -1)[ar, rec_GI[ri]] * rec_W).sum(-1)
                         for ri in recv_idxs]
                chunk.append(torch.stack(comps, -1))           # (B, nrec, ncomp)
            return d, torch.stack(chunk, dim=1)                # (B, k, nrec, ncomp)

        if not chunk_size:                            # full graph (short nt)
            _, seis = advance(0, nt, dyn)
            return seis                                    # (B, nt, nrec, ncomp)

        n_dyn = len(st0)

        def chunk_fn(n0, k, *dyn_in):
            d, sc = advance(n0, k, dyn_in)
            return (*d, sc)

        if vstep is not vstep_plain:
            # The first compile of the process initializes CUDA, which the
            # checkpointed forward it runs in refuses (sweep._compile).
            init_cuda_before_checkpoint()
        parts, n = [], 0
        while n < nt:
            k = min(chunk_size, nt - n)
            out = torch.utils.checkpoint.checkpoint(
                chunk_fn, n, k, *dyn, use_reentrant=False)
            dyn = out[:n_dyn]
            parts.append(out[-1])
            n += k
        return torch.cat(parts, dim=1)                     # (B, nt, nrec, ncomp)

    # ------------------------------------------------------------------ #
    # 3-D acoustic on CUDA: one driver, the strip one
    # ------------------------------------------------------------------ #
    def _dd3d_route(self, models):
        """The 3-D acoustic C-PML families run on the DD driver with a single
        strip. Measured against the fused single-domain driver it replaced
        (129^3, nt=60, RTX 6000 Ada): backward 15-22% faster, peak memory
        43-52% smaller -- the fused path built the global equation (its
        (E, ngll^3) material copies and the model interpolation whose autograd
        backward was 7% of device time) where the strip driver interpolates on
        the node grid and never holds anything (E, ngll^3)-sized. Per-shot
        models (a leading batch axis) keep the equation path."""
        if self.equation not in (AcousticSEM3D, AcousticSEM3DDeformed):
            return False
        if self.abcn_elements <= 0:
            return False
        m = models[0] if isinstance(models, (list, tuple)) else models
        return (torch.is_tensor(m) and tuple(m.shape) == tuple(self.shape)
                and (not isinstance(models, (list, tuple)) or len(models) == 1))

    def _stamp3d(self, x, y, z):
        """A point's element and Lagrange weights. On the flat hex8 mesh from
        the layout (no global mesh is ever built on this route); on a
        deformed one from the mesh, which topography builds anyway."""
        from .propagator import build_point_stamp, PointStamp3D, lagrange_basis_at
        if self.equation is AcousticSEM3DDeformed:
            return build_point_stamp(self.mesh, x, y, z)
        lay = self.hex8_layout()
        if not (0.0 <= x <= lay.x_max and 0.0 <= y <= lay.y_max and 0.0 <= z <= lay.z_max):
            raise ValueError(f"point ({x}, {y}, {z}) outside domain")
        ex = min(int(x / lay.dx_e), lay.nex - 1)
        ey = min(int(y / lay.dy_e), lay.ney - 1)
        ez = min(int(z / lay.dz_e), lay.nez - 1)
        return PointStamp3D(
            elem_id=(ez * lay.ney + ey) * lay.nex + ex,
            w_gamma=lagrange_basis_at(lay.xi, 2.0 * (z - ez * lay.dz_e) / lay.dz_e - 1.0),
            w_eta=lagrange_basis_at(lay.xi, 2.0 * (y - ey * lay.dy_e) / lay.dy_e - 1.0),
            w_xi=lagrange_basis_at(lay.xi, 2.0 * (x - ex * lay.dx_e) / lay.dx_e - 1.0))

    # ------------------------------------------------------------------ #
    # The C routes: reproduced unchanged EXCEPT for the _rec_row call that falls
    # out of the factory (marked below). Nothing else in them moves -- the stamp
    # caches, the identity test that gates the shot batch and the (kind, payload)
    # derivation are all the C path's own contract.
    # ------------------------------------------------------------------ #
    def _forward_c_dd3d(self, shot_src, receivers, wav_per_shot, models,
                        pml_guard):
        """Per shot: stamp the sources and receivers, run the single-strip DD
        driver, stack to ``(nshots, nt, nrec, 1)``. Stamps are cached on the
        (source, receiver) key like the fused path's point stamps were."""
        from types import SimpleNamespace
        from .dd import SEMModelParallel, StripTopology, _Stamps
        from .propagator import _check_pml_placement, locate_points
        dev = torch.device("cuda")
        dd = getattr(self, "_dd1", None)
        if dd is None:
            dd = self._dd1 = SEMModelParallel(self, StripTopology(1))
        cache = getattr(self, "_dd_stamps", None)
        if cache is None:
            cache = self._dd_stamps = {}

        def stamps(pts):
            key = tuple(tuple(map(float, xz)) for xz in pts)
            hit = cache.get(key)
            if hit is None:
                if self.equation is AcousticSEM3DDeformed:
                    locate_points(self.mesh, pts)
                hit = cache[key] = _Stamps.of([self._stamp3d(*xz) for xz in pts], dev)
            return hit

        lay = self.hex8_layout() if self.equation is AcousticSEM3D else self.mesh
        guard_eq = SimpleNamespace(mesh=lay, cpml=SimpleNamespace(
            sides=tuple(self._absorbing_sides()),
            pml_thickness=self.abcn_elements * max(float(lay.dx_e), float(lay.dy_e),
                                                   float(lay.dz_e))))
        seis = []
        for b, srcs in enumerate(shot_src):
            # (nt,) shared, or (nsrc, nt): the strip loop then rewrites its
            # pattern from each source's stamp and wavelet every step
            w = wav_per_shot[b]
            rec_xz = self._rec_row(receivers, b)                      # was inline
            _check_pml_placement(guard_eq, srcs, rec_xz, pml_guard)
            out = dd(w, stamps(srcs), stamps(rec_xz), models)   # (nt, nrec)
            seis.append(out.unsqueeze(-1))
        return torch.stack(seis, 0)                                 # (nshots, nt, nrec, 1)


    def _c_batchable(self, eq, nsh, same_rec, wav_per_shot, memory, pershot_eqs):
        """Does this call take the shot batch? The five conditions of the
        "Shot batching on impl='c'" section of docs/user-guide/sem-memory.md, in one
        place. ``nsh`` and ``same_rec`` are derived from the stamp cache, so
        this runs AFTER it, never before.

        The batchable test is looked up on the module here rather than imported
        at the top: three shot-batch tests force the per-shot loop by patching
        ``prop_c.sem_c_shot_batchable``.
        """
        from . import prop_c
        return (nsh > 1 and memory in (None, "boundary") and same_rec
                and prop_c.sem_c_shot_batchable(eq)
                # per-shot models ride the batch only where the kernels take
                # them (Bm == B, acoustic); elsewhere fall to the per-shot loop
                and (pershot_eqs is None or self._c_materials is not None)
                and all(w.dim() == 1 for w in wav_per_shot))


    def _forward_c(self, eq, shot_src, receivers, wav_per_shot, memory=None,
                   store_dtype=None, store_dtype_elem=None, sv=None,
                   pershot_eqs=None):
        """CUDA SEM backend: one :class:`SEMCudaPropagator` per shot (save-all
        forward + adjoint), stacked to ``(nshots, nrec, nt)``. The autograd
        Function chains gradients through ``build()`` to the (interpolated) vp,
        then ``_interp_to_gll`` chains to the grid model.

        The point stamps (source/receiver mesh locate + basis evaluation) are
        pure geometry and are CACHED across calls — rebuilding them cost
        ~2.7 ms/receiver (per-point mesh search with GPU syncs) and dominated
        the per-shot runtime before the CUDA loop even started."""
        self._c_cache_stamps(shot_src, receivers)
        nsh = len(shot_src)
        same_rec = all(s is self._c_rec_stamps[0] for s in self._c_rec_stamps)
        if self._c_batchable(eq, nsh, same_rec, wav_per_shot, memory, pershot_eqs):
            return self._forward_c_batched(eq, nsh, wav_per_shot, sv, memory,
                                           store_dtype, store_dtype_elem)
        seis = []
        for b in range(nsh):
            # a (nsrc, nt) wavelet: the propagator takes it on the 2-D kernels
            # that rewrite the patterns per step, and refuses it elsewhere
            prop = self._c_prop(eq if pershot_eqs is None else pershot_eqs[b],
                                b, sv)
            seis.append(prop.forward(wav_per_shot[b], memory=memory,
                                     bs_store_dtype=store_dtype,
                                     bs_store_dtype_elem=store_dtype_elem,
                                     ckpt_chunk=self._ckpt_chunk))
        return torch.stack(seis, 0)                          # (nshots, nt, nrec, ncomp)

    def _c_cache_stamps(self, shot_src, receivers):
        """Fill ``_c_src_stamps`` / ``_c_rec_stamps`` for this geometry, reusing
        them when the geometry has not moved."""
        from .propagator import build_moment_stamp, build_point_stamps, locate_points
        src_key = tuple(tuple(map(float, xz)) for s in shot_src for xz in s)
        rec_rows = [tuple(receivers[b].reshape(-1).tolist())
                    for b in range(receivers.shape[0])]
        key = (src_key, tuple(rec_rows))
        if getattr(self, "_c_stamp_key", None) == key:
            return
        first = {row: b for b, row in reversed(list(enumerate(rec_rows)))}
        locate_points(self.mesh, [xz for s in shot_src for xz in s]
                      + [xz for b in first.values() for xz in self._rec_row(receivers, b)])
        # a moment tensor is stamped in every element at an edge (EdgeStamp),
        # exactly as the eager build does it
        if self._src_each is not None:
            # a source_type per source: each stamped as the eager build stamps
            # its kind (SEMPropagator.build; the per-source equations have no
            # source_field_elements)
            from .propagator import _DERIVATIVE_KINDS, build_point_stamp
            self._c_src_stamps = [
                [(build_moment_stamp if e[0] in _DERIVATIVE_KINDS
                  else build_point_stamp)(self.mesh, *xz)
                 for xz, e in zip(s, self._src_each)] for s in shot_src]
        elif self._src_moment is not None:
            self._c_src_stamps = [[build_moment_stamp(self.mesh, *xz) for xz in s] for s in shot_src]
        else:
            self._c_src_stamps = [build_point_stamps(self.mesh, s) for s in shot_src]
        row_cache = {row: self._with_gradients(
                         build_point_stamps(self.mesh, self._rec_row(receivers, b)),
                         self._rec_row(receivers, b))
                     for row, b in first.items()}     # dedupe expanded receiver rows
        self._c_rec_stamps = [row_cache[row] for row in rec_rows]
        # each shot's summed source rows or impl='c' table, kept while this
        # geometry stands (SEMPropagator._source_fingerprint checks the rest)
        self._c_src_cache = [{} for _ in shot_src]
        self._c_stamp_key = key

    def _c_prop(self, eq, b, sv):
        """Shot ``b``'s :class:`SEMCudaPropagator`, from the cached stamps.

        ONE place derives (kind, payload). The eager path derives them from
        ``source_type``; impl='c' used to hard-code a scalar source, which is
        why it could only ever serve the acoustic equations. Both the batched
        entry and the per-shot loop come here, so batched == loop stamp for
        stamp -- they used to each carry the derivation with a comment saying
        it matched the other. (fs: "force" + the source_type vector lands the
        unit stamp on chi via the positional zip.)
        """
        from .prop_c import SEMCudaPropagator
        srcs = self._c_src_stamps[b]
        if self.is_acoustic:
            kind, payload = "scalar", (1.0,)
        elif self._src_moment is not None:
            # the kernels only ever see the assembled per-field patterns, so a
            # moment tensor needs nothing from them that a force does not
            kind, payload = "moment_tensor", self._src_moment
        else:
            kind, payload = "force", sv
        kinds, payloads = [kind] * len(srcs), [payload] * len(srcs)
        if self._src_each is not None:              # a source_type per source
            kinds = [e[0] for e in self._src_each]
            payloads = [e[1] for e in self._src_each]
        prop = SEMCudaPropagator(
            eq=eq, dt=self.dt, nt=self.nt, sources=srcs,
            receivers=self._c_rec_stamps[b],
            source_kinds=kinds,
            source_payloads=payloads,
            receiver_type=self._recv_base)
        prop.illumination = self._illumination
        caches = getattr(self, "_c_src_cache", None)
        prop._src_cache = caches[b] if caches is not None else None
        return prop

    def _forward_c_batched(self, eq, nsh, wav_per_shot, sv, memory,
                           store_dtype, store_dtype_elem):
        """B shots in ONE kernel sequence instead of B serial loops.

        The backend is launch-bound, so B x nt separate launches are exactly
        the overhead worth amortising. ``_c_batchable`` has already checked the
        conditions -- among them that every shot's receiver row is the SAME
        stamp object, which is why ``_c_prop`` may read ``_c_rec_stamps[b]``
        here as it does in the loop. ``memory='boundary'`` batches too: the
        band ring is (nt, B, nband), so large-B fwd+bwd stays affordable where
        the (nt, B, ng) save-all histories would not.
        """
        from .prop_c import sem_c_forward_shot_batch
        props = [self._c_prop(eq, b, sv) for b in range(nsh)]
        if all(w is wav_per_shot[0] for w in wav_per_shot):
            wav = wav_per_shot[0]                                  # (nt,) shared
        else:
            wav = torch.stack(list(wav_per_shot))                  # (B, nt)
        out = sem_c_forward_shot_batch(props, wav,
                                       materials=self._c_materials,
                                       memory=memory,
                                       bs_store_dtype=store_dtype,
                                       bs_store_dtype_elem=store_dtype_elem)
        if out.dim() == 3:                    # single-component acoustic
            out = out.unsqueeze(-1)           # (B, nrec, nt, 1)
        return out.transpose(1, 2)            # (B, nt, nrec, ncomp)

    __call__ = forward
