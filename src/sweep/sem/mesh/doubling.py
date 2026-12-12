"""Layered Quad9 meshes whose element columns widen with depth (doubling layers).

A layer between two interfaces (SPECFEM2D's ``interfaces.dat``, as in
:func:`~sweep.sem.mesh.quad9.build_layered_quad9`) gets its own element width:
``factors[k]`` times the narrowest, a power of two, neighbouring layers equal or
one doubling apart. Where the width doubles going down, the first element row
of the wider layer is split into two half rows and laid with the 2-D section of
SPECFEM3D's doubling brick (``define_superbrick``): over every four narrow
columns, four narrow elements (the outer two reach down to the corners of the
row) above two trapezoids whose bottoms are two wide edges::

    |    |    |    |    |      four narrow elements; the outer two run down
    |    +----+----+    |      to the brick's corners (slanted bottoms)
    |   /     |     \\   |
    |  /      |      \\  |      two trapezoids
    +---------+---------+      the wide rows start here

Where the width halves going down (a slow layer under a fast one), the last
row of the wider layer holds the brick upside down. Every element is upright,
and the mesh is a :class:`~sweep.sem.mesh.conforming.ConformingQuad9Mesh`.

In 3-D (:func:`build_doubled_hex27`) a doubling widens the elements along x
and along y, over two element rows of the wider layer: the first holds the
brick in ``(x, z)``, drawn out along y over the narrow columns, so that its
bottom is wide in x and still narrow in y; the second holds the brick in
``(y, z)``, drawn out along x over the wide columns. Four narrow faces meet
one wide face below the pair of rows, and every element is a hexahedron of
the section's shape and an upright one. Upside down, the two rows come in
the reverse order.

Elements are laid in each layer's own coordinates ``(x, t)``, ``t`` the fraction
of the way from the layer's top surface down to its bottom, and mapped to
``z = top(x) + t (bottom(x) - top(x))``: each control column is graded between
the layer's two surfaces, as :func:`~sweep.sem.mesh.quad9.build_layered_quad9`
grades it, and with every width 1 the mesh is that builder's, control node for
control node. A brick element's control nodes are its corners and the
midpoints of its edges and its centre, in ``(x, t)``.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from .conforming import (ConformingHex27Mesh, ConformingQuad9Mesh, conforming_hex27,
                         conforming_quad9)

# The brick over one period of four narrow columns: each element's corners (top-left,
# top-right, bottom-left, bottom-right) as (x in narrow widths 0..4, line 0..2), line 0
# the row's top, 1 its middle, 2 its bottom.
_BRICK = (
    ((0, 0), (1, 0), (0, 2), (1, 1)),
    ((1, 0), (2, 0), (1, 1), (2, 1)),
    ((2, 0), (3, 0), (2, 1), (3, 1)),
    ((3, 0), (4, 0), (3, 1), (4, 2)),
    ((1, 1), (2, 1), (0, 2), (2, 2)),
    ((2, 1), (3, 1), (2, 2), (4, 2)),
)
# upside down: line 0 <-> 2, the top corners become the bottom ones
_BRICK_UP = tuple(((bl[0], 2 - bl[1]), (br[0], 2 - br[1]), (tl[0], 2 - tl[1]),
                   (tr[0], 2 - tr[1])) for tl, tr, bl, br in _BRICK)

_UV = np.array([0.0, 0.5, 1.0])


def check_layer_widths(nex: int, rows, factors, ney: int | None = None) -> None:
    """Raise unless ``factors`` (one per layer) can widen ``nex`` narrowest
    columns (and ``ney`` along y, in 3-D) layer by layer: powers of two,
    neighbours equal or a factor 2 apart, every layer a whole number of
    columns, four narrow columns to each doubling brick, and the rows the
    bricks take (one per doubling in 2-D, two in 3-D) in each layer."""
    factors = [int(f) for f in factors]
    axes = [("x", nex)] + ([] if ney is None else [("y", ney)])
    per = 1 if ney is None else 2
    if any(f < 1 or f & (f - 1) for f in factors):
        raise ValueError(f"layer widths must be powers of two (1, 2, 4, ...), got {factors}")
    for k in range(len(factors) - 1):
        a, b = factors[k], factors[k + 1]
        if max(a, b) > 2 * min(a, b):
            raise ValueError(f"layers {k} and {k + 1} have widths {a} and {b}: neighbouring "
                             f"layers may differ by one doubling (a factor 2) at most")
        for name, n_ax in axes:
            if a != b and n_ax % (4 * min(a, b)):
                raise ValueError(
                    f"the doubling between layers {k} and {k + 1} needs the mesh's "
                    f"{'width' if name == 'x' else 'depth along y'} in multiples of four "
                    f"columns {min(a, b)} wide, {4 * min(a, b)} narrowest columns; it has "
                    f"{n_ax}")
    for name, n_ax in axes:
        if n_ax % max(factors):
            raise ValueError(f"{n_ax} narrowest columns along {name} do not divide into "
                             f"columns {max(factors)} wide")
    for k in range(len(factors)):
        top = k > 0 and factors[k] == 2 * factors[k - 1]
        bot = k < len(factors) - 1 and factors[k] == 2 * factors[k + 1]
        need = per * (int(top) + int(bot))
        if int(rows[k]) < need:
            where = ("at its top and at its bottom" if top and bot
                     else "at its top" if top else "at its bottom")
            raise ValueError(f"layer {k} holds a doubling {where}, which takes {need} "
                             f"element rows ({per} per doubling{' in 3-D' if per == 2 else ''})"
                             f"; it has {rows[k]}")


def build_doubled_quad9(
    nex: int, x_max: float, z_bottom: float,
    surfaces: list[Callable[[torch.Tensor], torch.Tensor]], rows: list[int],
    factors: list[int],
    *,
    n_order: int = 4,
    dx_band: float | None = None,
    dz_band: float | None = None,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> ConformingQuad9Mesh:
    """Build a layered Quad9 mesh with doubling layers.

    ``nex`` is the number of narrowest columns (width ``x_max / nex``);
    ``surfaces``, ``rows`` and the flat bottom ``z_bottom`` are those of
    :func:`~sweep.sem.mesh.quad9.build_layered_quad9`; ``factors[k]`` is layer
    ``k``'s element width in narrowest widths (:func:`check_layer_widths`).
    The mesh carries each element's layer in ``layer``.
    """
    n_layers = len(surfaces)
    if not (len(rows) == len(factors) == n_layers) or any(int(r) < 1 for r in rows):
        raise ValueError(f"one positive row count and one width per layer: {n_layers} "
                         f"surfaces, rows {list(rows)}, widths {list(factors)}")
    rows = [int(r) for r in rows]
    factors = [int(f) for f in factors]
    check_layer_widths(nex, rows, factors)

    # surfaces on the control nodes' x: the half-column grid the structured builder
    # uses, and a quarter-column one for the brick's off-grid centres
    f64 = torch.float64
    X2 = torch.linspace(0.0, x_max, 2 * nex + 1, dtype=f64)
    X4 = torch.linspace(0.0, x_max, 4 * nex + 1, dtype=f64)
    S2 = torch.stack([torch.as_tensor(f(X2), dtype=f64).reshape(-1) for f in surfaces]
                     + [torch.full_like(X2, float(z_bottom))])
    S4 = torch.stack([torch.as_tensor(f(X4), dtype=f64).reshape(-1) for f in surfaces]
                     + [torch.full_like(X4, float(z_bottom))])
    for k in range(n_layers):
        if not bool((S4[k + 1] > S4[k]).all()):
            raise ValueError(f"layer {k} is not below the surface above it everywhere: the "
                             "interfaces must not touch or cross")

    # one number per corner line: (layer, half line); a layer's top line is the bottom
    # line of the layer above
    line_ids = {}

    def line_id(k, h):
        key = (k - 1, 2 * rows[k - 1]) if (h == 0 and k > 0) else (k, h)
        return line_ids.setdefault(key, len(line_ids))

    Q, T, L, C = [], [], [], []          # x in quarter columns, t, layer, corner keys
    for k in range(n_layers):
        r, f = rows[k], factors[k]
        frac = torch.linspace(0.0, 1.0, 2 * r + 1, dtype=f64).numpy()
        split_top = k > 0 and f == 2 * factors[k - 1]
        split_bot = k < n_layers - 1 and f == 2 * factors[k + 1]
        for i in range(r):
            brick = (_BRICK if (i == 0 and split_top)
                     else _BRICK_UP if (i == r - 1 and split_bot) else None)
            if brick is None:            # a row of plain elements, f narrowest columns wide
                c = np.arange(0, nex, f)
                q = np.broadcast_to(4 * c[:, None, None] + 2 * f * np.arange(3)[None, None, :],
                                    (c.size, 3, 3))
                t = np.broadcast_to(frac[2 * i + np.arange(3)][None, :, None], (c.size, 3, 3))
                top, bot = line_id(k, 2 * i), line_id(k, 2 * i + 2)
                keys = np.stack([top * (nex + 1) + c, top * (nex + 1) + c + f,
                                 bot * (nex + 1) + c, bot * (nex + 1) + c + f], 1)
            else:                        # a row of bricks, the narrow width f // 2
                unit = f // 2
                x0 = np.arange(0, nex, 4 * unit)
                cx = np.array([[cc[0] for cc in el] for el in brick])          # (6, 4)
                cl = np.array([[cc[1] for cc in el] for el in brick])
                xc = (x0[:, None, None] + unit * cx[None]).reshape(-1, 4)       # narrowest
                hc = (2 * i + cl)[None].repeat(x0.size, 0).reshape(-1, 4)      # half lines
                tc = frac[hc]
                # bilinear in (x, t) over the corners (TL, TR, BL, BR) at u (ξ), v (η)
                u, v = _UV[None, None, :], _UV[None, :, None]
                bil = lambda a: ((1 - u) * (1 - v) * a[:, 0, None, None] + u * (1 - v) * a[:, 1, None, None]
                                 + (1 - u) * v * a[:, 2, None, None] + u * v * a[:, 3, None, None])
                q = np.rint(4 * bil(xc.astype(np.float64))).astype(np.int64)
                t = bil(tc)
                ids = np.vectorize(lambda h: line_id(k, int(h)))(hc)
                keys = ids * (nex + 1) + xc
            Q.append(np.ascontiguousarray(q, dtype=np.int64))
            T.append(np.ascontiguousarray(t, dtype=np.float64))
            L.append(np.full(q.shape[0], k, dtype=np.int64))
            C.append(keys.astype(np.int64))
    Q, T, L, C = (np.concatenate(a) for a in (Q, T, L, C))

    q = torch.from_numpy(Q)
    t = torch.from_numpy(T)
    lay = torch.from_numpy(L)[:, None, None].expand_as(q)
    # a node on an interface is the layer above's bottom (t = 1 there), from either side,
    # as in the structured builder
    shared = (t == 0) & (lay > 0)
    lay = torch.where(shared, lay - 1, lay)
    t = torch.where(shared, torch.ones_like(t), t)
    even = q % 2 == 0
    q2, q4 = (q // 2).clamp(max=2 * nex), q.clamp(max=4 * nex)
    x = torch.where(even, X2[q2], X4[q4])
    top = torch.where(even, S2[lay, q2], S4[lay, q4])
    bot = torch.where(even, S2[lay + 1, q2], S4[lay + 1, q4])
    z = top + t * (bot - top)
    control = torch.stack([x, z], -1)
    mesh = conforming_quad9(control, torch.from_numpy(C), n_order=n_order, dx_band=dx_band,
                            dz_band=dz_band, dtype=dtype, device=device)
    mesh.layer = torch.from_numpy(L).to(device)
    return mesh


def _section(brick, starts, unit, line0, frac):
    """The bricks of one row in their section ``(u, t)``, ``u`` the axis they widen:
    per element (periods of four columns ``unit`` wide from ``starts``, six elements
    each) its Q2 control nodes' ``u`` in quarter columns and ``t`` (``(N, 3, 3)``,
    indexed (along t, along u)) and its corners' ``u`` in narrowest columns and half
    lines (``(N, 4)``: top-left, top-right, bottom-left, bottom-right)."""
    cu = np.array([[cc[0] for cc in el] for el in brick])                # (6, 4)
    cl = np.array([[cc[1] for cc in el] for el in brick])
    uc = (starts[:, None, None] + unit * cu[None]).reshape(-1, 4)          # narrowest
    hc = np.broadcast_to(line0 + cl[None], (starts.size, 6, 4)).reshape(-1, 4)
    u, v = _UV[None, None, :], _UV[None, :, None]
    bil = lambda a: ((1 - u) * (1 - v) * a[:, 0, None, None] + u * (1 - v) * a[:, 1, None, None]
                     + (1 - u) * v * a[:, 2, None, None] + u * v * a[:, 3, None, None])
    q = np.rint(4 * bil(uc.astype(np.float64))).astype(np.int64)
    return q, bil(frac[hc]), uc, hc


def build_doubled_hex27(
    nex: int, ney: int, x_max: float, y_max: float, z_bottom: float,
    surfaces: list[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]], rows: list[int],
    factors: list[int],
    *,
    n_order: int = 4,
    dx_band: float | None = None,
    dy_band: float | None = None,
    dz_band: float | None = None,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> ConformingHex27Mesh:
    """Build a layered Hex27 mesh with doubling layers: :func:`build_doubled_quad9`
    with a y axis.

    ``nex``/``ney`` are the numbers of narrowest columns along x and y;
    ``surfaces`` (each mapping two equal-shaped tensors of (x, y) to the depth
    there), ``rows`` and the flat bottom ``z_bottom`` are those of
    :func:`~sweep.sem.mesh.hex27.build_layered_hex27`; ``factors[k]`` is layer
    ``k``'s element width along x and y in narrowest widths
    (:func:`check_layer_widths`; a doubling takes two element rows). The mesh
    carries each element's layer in ``layer``.
    """
    n_layers = len(surfaces)
    if not (len(rows) == len(factors) == n_layers) or any(int(r) < 1 for r in rows):
        raise ValueError(f"one positive row count and one width per layer: {n_layers} "
                         f"surfaces, rows {list(rows)}, widths {list(factors)}")
    rows = [int(r) for r in rows]
    factors = [int(f) for f in factors]
    check_layer_widths(nex, rows, factors, ney=ney)

    # surfaces on the half-column grid the structured builder uses, and a quarter-column
    # one for the bricks' off-grid nodes
    f64 = torch.float64
    X2 = torch.linspace(0.0, x_max, 2 * nex + 1, dtype=f64)
    Y2 = torch.linspace(0.0, y_max, 2 * ney + 1, dtype=f64)
    X4 = torch.linspace(0.0, x_max, 4 * nex + 1, dtype=f64)
    Y4 = torch.linspace(0.0, y_max, 4 * ney + 1, dtype=f64)

    def on(Y, X):
        YY, XX = torch.meshgrid(Y, X, indexing="ij")
        return torch.stack([torch.as_tensor(f(XX, YY), dtype=f64).reshape(XX.shape)
                            for f in surfaces] + [torch.full_like(XX, float(z_bottom))])

    S2, S4 = on(Y2, X2), on(Y4, X4)
    for k in range(n_layers):
        if not bool((S4[k + 1] > S4[k]).all()):
            raise ValueError(f"layer {k} is not below the surface above it everywhere: the "
                             "interfaces must not touch or cross")

    line_ids = {}

    def line_id(k, h):
        key = (k - 1, 2 * rows[k - 1]) if (h == 0 and k > 0) else (k, h)
        return line_ids.setdefault(key, len(line_ids))

    line_of = np.vectorize(lambda k, h: line_id(int(k), int(h)))
    key = lambda lid, iy, ix: (lid * (ney + 1) + iy) * (nex + 1) + ix
    j3 = np.arange(3)
    QX, QY, T, L, C = [], [], [], [], []
    for k in range(n_layers):
        r, f = rows[k], factors[k]
        frac = torch.linspace(0.0, 1.0, 2 * r + 1, dtype=f64).numpy()
        top = k > 0 and f == 2 * factors[k - 1]
        bot = k < n_layers - 1 and f == 2 * factors[k + 1]
        kinds = ["plain"] * r
        if top:
            kinds[0], kinds[1] = "x", "y"
        if bot:
            kinds[r - 2], kinds[r - 1] = "y_up", "x_up"
        for i, kind in enumerate(kinds):
            if kind == "plain":          # f narrowest columns wide along x and y
                cy, cx = np.arange(0, ney, f), np.arange(0, nex, f)
                cy, cx = np.repeat(cy, cx.size), np.tile(cx, cy.size)       # y outer
                shape = (cx.size, 3, 3, 3)
                qx = np.broadcast_to(4 * cx[:, None, None, None]
                                     + 2 * f * j3[None, None, None, :], shape)
                qy = np.broadcast_to(4 * cy[:, None, None, None]
                                     + 2 * f * j3[None, None, :, None], shape)
                t = np.broadcast_to(frac[2 * i + j3][None, :, None, None], shape)
                lid = np.array([line_id(k, 2 * i), line_id(k, 2 * i + 2)])
                corner = [key(lid[c >> 2], cy + f * ((c >> 1) & 1), cx + f * (c & 1))
                          for c in range(8)]
            elif kind in ("x", "x_up"):  # the section in (x, t), along y over narrow columns
                unit = f // 2
                q2, t2, uc, hc = _section(_BRICK if kind == "x" else _BRICK_UP,
                                          np.arange(0, nex, 4 * unit), unit, 2 * i, frac)
                cy = np.arange(0, ney, unit)
                nb = q2.shape[0]
                q2, t2, uc, hc = (np.tile(a, (cy.size,) + (1,) * (a.ndim - 1))
                                  for a in (q2, t2, uc, hc))
                cy = np.repeat(cy, nb)
                qx = np.broadcast_to(q2[:, :, None, :], (cy.size, 3, 3, 3))
                qy = np.broadcast_to(4 * cy[:, None, None, None]
                                     + 2 * unit * j3[None, None, :, None], (cy.size, 3, 3, 3))
                t = np.broadcast_to(t2[:, :, None, :], (cy.size, 3, 3, 3))
                lid = line_of(k, hc)
                corner = [key(lid[:, 2 * (c >> 2) + (c & 1)], cy + unit * ((c >> 1) & 1),
                              uc[:, 2 * (c >> 2) + (c & 1)]) for c in range(8)]
            else:                        # the section in (y, t), along x over wide columns
                unit = f // 2
                q2, t2, uc, hc = _section(_BRICK if kind == "y" else _BRICK_UP,
                                          np.arange(0, ney, 4 * unit), unit, 2 * i, frac)
                cx = np.arange(0, nex, f)
                nb = q2.shape[0]
                q2, t2, uc, hc = (np.tile(a, (cx.size,) + (1,) * (a.ndim - 1))
                                  for a in (q2, t2, uc, hc))
                cx = np.repeat(cx, nb)
                qy = np.broadcast_to(q2[:, :, :, None], (cx.size, 3, 3, 3))
                qx = np.broadcast_to(4 * cx[:, None, None, None]
                                     + 2 * f * j3[None, None, None, :], (cx.size, 3, 3, 3))
                t = np.broadcast_to(t2[:, :, :, None], (cx.size, 3, 3, 3))
                lid = line_of(k, hc)
                corner = [key(lid[:, 2 * (c >> 2) + ((c >> 1) & 1)],
                              uc[:, 2 * (c >> 2) + ((c >> 1) & 1)], cx + f * (c & 1))
                          for c in range(8)]
            n_row = qx.shape[0]
            QX.append(np.ascontiguousarray(qx, dtype=np.int64))
            QY.append(np.ascontiguousarray(qy, dtype=np.int64))
            T.append(np.ascontiguousarray(t, dtype=np.float64))
            L.append(np.full(n_row, k, dtype=np.int64))
            C.append(np.stack([np.broadcast_to(c, (n_row,)) for c in corner], 1))
    QX, QY, T, L, C = (np.concatenate(a) for a in (QX, QY, T, L, C))

    qx, qy, t = torch.from_numpy(QX), torch.from_numpy(QY), torch.from_numpy(T)
    lay = torch.from_numpy(L)[:, None, None, None].expand_as(qx)
    # a node on an interface is the layer above's bottom (t = 1 there), from either side
    shared = (t == 0) & (lay > 0)
    lay = torch.where(shared, lay - 1, lay)
    t = torch.where(shared, torch.ones_like(t), t)
    even = (qx % 2 == 0) & (qy % 2 == 0)
    hx, hy = (qx // 2).clamp(max=2 * nex), (qy // 2).clamp(max=2 * ney)
    x = torch.where(qx % 2 == 0, X2[hx], X4[qx])
    y = torch.where(qy % 2 == 0, Y2[hy], Y4[qy])
    top = torch.where(even, S2[lay, hy, hx], S4[lay, qy, qx])
    bot = torch.where(even, S2[lay + 1, hy, hx], S4[lay + 1, qy, qx])
    z = top + t * (bot - top)
    control = torch.stack([x, y, z], -1)
    mesh = conforming_hex27(control, torch.from_numpy(C), n_order=n_order, dx_band=dx_band,
                            dy_band=dy_band, dz_band=dz_band, dtype=dtype, device=device)
    mesh.layer = torch.from_numpy(L).to(device)
    return mesh
