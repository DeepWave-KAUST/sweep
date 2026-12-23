"""Quad9 meshes with explicit connectivity.

The structured meshes (:mod:`.quad9`) number their elements and nodes by row
and column, and parts of the solver read that layout directly. A mesh whose
element columns do not line up from one row to the next -- a doubling layer,
where two elements sit above one, or a mesh read from a file -- carries its
connectivity instead: the GLL node numbering (``ibool``), the element across
each face, and the elements on each side of the domain.

Elements must be upright: local ξ runs towards +x and η towards +z (down) in
every element, so that a face on the domain boundary is the element's face of
that side, as on the structured meshes (the top boundary is made of the
elements' top faces, and so on). Interior faces may join any two faces.

The node numbering is topological. Corner vertices are numbered once, the
interior nodes of each edge once (in one direction along the edge, from its
lower-numbered vertex), and the interior nodes of each element once; nodes are
then renumbered in the order the elements first reach them. The copies of a
node in different elements must agree in their coordinates, which the build
checks: two elements that share a face must share its middle control node.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import torch

from .nodes import first_copy_slot, node_values
from .quad4 import BoundaryEdges

from ..basis.gll import gll_nodes_weights, lagrange_derivative_matrix
from ..basis.quad9 import evaluate_q2_jacobian, evaluate_q2_map

# Element faces in the order of ``neighbors``' columns, and each face's two corners in
# the direction its GLL line runs (ξ for top/bottom, η for left/right), as indices into
# the corners (top-left, top-right, bottom-left, bottom-right).
FACES = ("top", "bottom", "left", "right")
_FACE_CORNERS = ((0, 1), (2, 3), (0, 2), (1, 3))
# corner (TL, TR, BL, BR) -> its Q2 control node (i, j) = (η index, ξ index)
_CORNER_CONTROL = ((0, 0), (0, 2), (2, 0), (2, 2))

# attributes of the structured meshes that a conforming mesh cannot answer
_STRUCTURED_ONLY = frozenset({"nex", "nez", "ney", "layout"})


class StructuredMeshRequired(AttributeError):
    """Code that reads a mesh's rows and columns was handed a mesh with explicit
    connectivity (a subclass of ``AttributeError``, so ``getattr(mesh, name, None)``
    still answers ``None``)."""


@dataclass
class ConformingQuad9Mesh:
    """A conforming Q2 mesh of upright quadrilaterals with explicit connectivity.

    The geometry fields are those of :class:`~sweep.sem.mesh.quad9.Quad9Mesh`,
    with the same shapes and meanings; ``nex``/``nez`` do not exist (reading
    them raises :class:`StructuredMeshRequired`).
    """

    n_order: int
    x_max: float                      # bounding box; the mesh starts at x = 0
    z_max: float

    xi: torch.Tensor                  # (ngll,)
    w_ref: torch.Tensor               # (ngll,)
    deriv: torch.Tensor               # (ngll, ngll)

    control_xy: torch.Tensor          # (E, 3, 3, 2) Q2 control nodes, (η, ξ, xz)
    inv_J: torch.Tensor               # (E, ngll, ngll, 2, 2)
    det_J: torch.Tensor               # (E, ngll, ngll)
    w_jac: torch.Tensor               # (E, ngll, ngll)

    ibool: torch.Tensor               # (E, ngll, ngll) int64
    x_global: torch.Tensor            # (n_global,)
    z_global: torch.Tensor
    n_global: int

    x_e: torch.Tensor                 # (E, ngll, ngll)
    z_e: torch.Tensor

    corners: torch.Tensor             # (E, 4) int64 vertex numbers: TL, TR, BL, BR
    neighbors: torch.Tensor           # (E, 4) int64 element across each face of FACES; -1 none
    boundary: BoundaryEdges           # the elements on each side, by their face of that side

    # The absorbing layers' element width and height: the C-PML builders take their
    # thickness as ``elements * dx_e`` (``dz_e``), which these answer.
    dx_band: float
    dz_band: float

    # each element's layer (0 at the top) when the mesh was built in layers
    layer: torch.Tensor | None = None

    structured: ClassVar[bool] = False

    @property
    def ngll(self) -> int:
        return self.n_order + 1

    @property
    def n_elements(self) -> int:
        return int(self.ibool.shape[0])

    @property
    def dx_e(self) -> float:
        return self.dx_band

    @property
    def dz_e(self) -> float:
        return self.dz_band

    def __getattr__(self, name):
        # only reached for attributes the instance does not have
        if name in _STRUCTURED_ONLY:
            raise StructuredMeshRequired(
                f"this part of sweep.sem reads the mesh's element rows and columns "
                f"({name!r}); a mesh with explicit connectivity (doubling layers) has none. "
                f"See 'Doubling layers' in the SEM user guide for what runs on one.")
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")


def is_conforming(mesh) -> bool:
    """True for a mesh with explicit connectivity, False for a structured one."""
    return not getattr(type(mesh), "structured", True)


def _match_vertices(points: np.ndarray, tol: float) -> np.ndarray:
    """One number per distinct point of ``points`` ``(P, 2)``, points closer than
    ``tol`` being the same vertex: each takes the lowest index within ``tol``."""
    from scipy.spatial import cKDTree

    tree = cKDTree(points)
    rep = np.array([min(ball) for ball in tree.query_ball_point(points, r=tol)])
    _, ids = np.unique(rep, return_inverse=True)
    return ids.reshape(-1)


def _first_appearance(prov: np.ndarray) -> tuple[np.ndarray, int]:
    """Renumber the provisional node numbers ``prov`` (E, ngll, ngll) in the order a
    sweep over the elements, and over each element's nodes row by row, first
    reaches them."""
    flat = prov.reshape(-1)
    uniq, first, inverse = np.unique(flat, return_index=True, return_inverse=True)
    rank = np.empty(uniq.size, dtype=np.int64)
    rank[np.argsort(first, kind="stable")] = np.arange(uniq.size)
    return rank[inverse].reshape(prov.shape), int(uniq.size)


def conforming_quad9(
    control_xy: torch.Tensor,
    corners: torch.Tensor | np.ndarray | None = None,
    *,
    n_order: int = 4,
    dx_band: float | None = None,
    dz_band: float | None = None,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> ConformingQuad9Mesh:
    """Build a :class:`ConformingQuad9Mesh` from each element's Q2 control nodes.

    Parameters
    ----------
    control_xy
        ``(E, 3, 3, 2)``: ``control_xy[e, i, j]`` is the (x, z) of control node
        (i, j) of element ``e``, ``i`` down the element (η) and ``j`` across it
        (ξ), as in :func:`~sweep.sem.mesh.quad9.quad9_from_control_nodes`. The
        elements must be upright (``x`` grows with ``j``, ``z`` with ``i``).
    corners
        ``(E, 4)`` vertex numbers of the corners (top-left, top-right,
        bottom-left, bottom-right); matched from the corner coordinates when
        ``None``.
    dx_band, dz_band
        The absorbing layers' element width and height (see the class); by
        default the narrowest element on the left side and the shortest on the
        bottom.
    """
    control_xy = torch.as_tensor(control_xy)
    if control_xy.ndim != 4 or tuple(control_xy.shape[1:]) != (3, 3, 2):
        raise ValueError(f"control_xy must have shape (E, 3, 3, 2), got "
                         f"{tuple(control_xy.shape)}")
    n_el = int(control_xy.shape[0])
    c64 = control_xy.detach().cpu().double().numpy()
    cpts = np.stack([c64[:, i, j] for i, j in _CORNER_CONTROL], 1)          # (E, 4, 2)
    edge_len = np.linalg.norm(cpts[:, [1, 3, 2, 3]] - cpts[:, [0, 2, 0, 1]], axis=-1)
    h_min = float(edge_len.min())
    if not h_min > 0.0:
        raise ValueError("an element has two corners at the same point")
    tol = 1e-6 * h_min

    # upright elements: ξ towards +x and η towards +z
    bad = ~((cpts[:, 1, 0] > cpts[:, 0, 0]) & (cpts[:, 3, 0] > cpts[:, 2, 0])
            & (cpts[:, 2, 1] > cpts[:, 0, 1]) & (cpts[:, 3, 1] > cpts[:, 1, 1]))
    if bad.any():
        e = int(np.flatnonzero(bad)[0])
        raise ValueError(
            f"element {e} is not upright (corners {cpts[e].tolist()}): local ξ must run "
            f"towards +x and η towards +z (down) in every element")

    if corners is None:
        corners_np = _match_vertices(cpts.reshape(-1, 2), tol).reshape(n_el, 4)
    else:
        corners_np = np.asarray(torch.as_tensor(corners).cpu(), dtype=np.int64)
        if corners_np.shape != (n_el, 4):
            raise ValueError(f"corners must have shape ({n_el}, 4), got {corners_np.shape}")
        _, corners_np = np.unique(corners_np, return_inverse=True)
        corners_np = corners_np.reshape(n_el, 4).astype(np.int64)
    n_vert = int(corners_np.max()) + 1
    vpos = np.zeros((n_vert, 2))
    vpos[corners_np.reshape(-1)] = cpts.reshape(-1, 2)
    off = np.abs(vpos[corners_np] - cpts).max()
    if off > tol:
        raise ValueError(f"two corners numbered as one vertex are {off:.3g} apart")

    # faces: (E, 4) vertex pairs in each face's local direction
    a = np.stack([corners_np[:, p] for p, _ in _FACE_CORNERS], 1)
    b = np.stack([corners_np[:, q] for _, q in _FACE_CORNERS], 1)
    if (a == b).any():
        raise ValueError("an element face joins a vertex to itself")
    key = np.minimum(a, b) * n_vert + np.maximum(a, b)
    face_keys, face_id, face_count = np.unique(key.reshape(-1), return_inverse=True,
                                               return_counts=True)
    face_id = face_id.reshape(n_el, 4)
    if (face_count > 2).any():
        k = int(face_keys[np.flatnonzero(face_count > 2)[0]])
        raise ValueError(f"the face between vertices {k // n_vert} and {k % n_vert} "
                         f"belongs to more than two elements")
    rev = a > b                                    # the face runs against its canonical direction
    n_face = face_keys.size

    # provisional node numbers: vertices, then edge interiors, then element interiors
    n, ng = n_order, n_order + 1
    m = n - 1
    prov = np.empty((n_el, ng, ng), dtype=np.int64)
    if m > 0:
        inner = np.arange(m)
        prov[:, 1:-1, 1:-1] = (n_vert + n_face * m + np.arange(n_el)[:, None, None] * m * m
                               + inner[None, :, None] * m + inner[None, None, :])
    for f, (jz, jx) in enumerate(((0, None), (n, None), (None, 0), (None, n))):
        if m == 0:
            break
        t = np.arange(1, n)                                  # position along the local line
        k = np.where(rev[:, f, None], n - t[None, :], t[None, :])        # (E, m) canonical
        ids = n_vert + face_id[:, f, None] * m + (k - 1)
        if jz is not None:
            prov[:, jz, 1:-1] = ids
        else:
            prov[:, 1:-1, jx] = ids
    for c, (i, j) in enumerate(_CORNER_CONTROL):
        prov[:, i * n // 2, j * n // 2] = corners_np[:, c]
    ibool_np, n_global = _first_appearance(prov)

    # geometry at the GLL nodes
    control = control_xy.to(dtype=dtype, device=device)
    xi, w_ref = gll_nodes_weights(n_order, dtype=dtype, device=device)
    deriv = lagrange_derivative_matrix(xi)
    phys = evaluate_q2_map(control, xi, xi)                          # (E, ngll, ngll, 2)
    _, inv_J, det_J = evaluate_q2_jacobian(control, xi, xi)
    if (det_J <= 0).any():
        bad_at = (det_J <= 0).nonzero(as_tuple=False)[0].tolist()
        raise ValueError(f"Negative or zero Jacobian determinant at element/GLL {bad_at} -- "
                         "element is inverted or degenerate")
    w_jac = (w_ref[:, None] * w_ref[None, :]) * det_J
    x_e = phys[..., 0].contiguous()
    z_e = phys[..., 1].contiguous()

    # the copies of every node must agree (float64, whatever the mesh dtype)
    xi64, _ = gll_nodes_weights(n_order, dtype=torch.float64)
    p64 = evaluate_q2_map(control_xy.detach().cpu().double(), xi64, xi64).numpy()
    flat_ib = ibool_np.reshape(-1)
    pf = p64.reshape(-1, 2)
    ref = np.zeros((n_global, 2))
    ref[flat_ib[::-1]] = pf[::-1]                                    # the first copy wins
    dev_ = np.abs(pf - ref[flat_ib]).max(-1)
    if dev_.max() > tol:
        s = int(np.argmax(dev_))
        raise ValueError(
            f"element {s // (ng * ng)} places a shared GLL node {dev_.max():.3g} away from "
            f"another element's copy: the mesh is not conforming (elements sharing a face "
            f"must share its corners and its middle control node)")

    ibool = torch.as_tensor(ibool_np, dtype=torch.long, device=device)
    x_global, z_global = node_values(first_copy_slot(ibool, n_global), x_e, z_e)

    # neighbours and the boundary
    owner = np.full((n_face, 2), -1, dtype=np.int64)
    flat_face = face_id.reshape(-1)
    order = np.argsort(flat_face, kind="stable")
    starts = np.searchsorted(flat_face[order], np.arange(n_face))
    slot = np.arange(order.size) - starts[flat_face[order]]
    owner[flat_face[order], slot] = order // 4
    other = np.where(owner[face_id, 0] == np.arange(n_el)[:, None],
                     owner[face_id, 1], owner[face_id, 0])
    neighbors = torch.as_tensor(other, dtype=torch.long, device=device)

    x_lo, x_hi = float(p64[..., 0].min()), float(p64[..., 0].max())
    z_hi = float(p64[..., 1].max())
    if abs(x_lo) > tol:
        raise ValueError(f"the mesh must start at x = 0 (it starts at {x_lo})")
    sides = {}
    for f, name in enumerate(FACES):
        elems = np.flatnonzero(other[:, f] < 0)
        if name != "top" and elems.size:
            if name == "bottom":
                at = p64[elems, -1, :, 1] - z_hi
            else:
                at = p64[elems, :, 0 if name == "left" else -1, 0] - (x_lo if name == "left"
                                                                        else x_hi)
            if np.abs(at).max() > tol:
                e = int(elems[np.argmax(np.abs(at).max(-1))])
                raise ValueError(
                    f"element {e}'s {name} face has no neighbour but is off the domain's "
                    f"{name} side: the mesh has a hole or a face that does not conform")
        sides[name] = torch.as_tensor(elems, dtype=torch.long, device=device)
    boundary = BoundaryEdges(**sides)

    if dx_band is None:
        el = sides["left"].cpu().numpy()
        dx_band = float((p64[el, :, -1, 0] - p64[el, :, 0, 0]).min()) if el.size else h_min
    if dz_band is None:
        el = sides["bottom"].cpu().numpy()
        dz_band = float((p64[el, -1, :, 1] - p64[el, 0, :, 1]).min()) if el.size else h_min

    return ConformingQuad9Mesh(
        n_order=n_order, x_max=float(x_global.max().item()),
        z_max=float(z_global.max().item()),
        xi=xi, w_ref=w_ref, deriv=deriv, control_xy=control,
        inv_J=inv_J, det_J=det_J, w_jac=w_jac,
        ibool=ibool, x_global=x_global, z_global=z_global, n_global=n_global,
        x_e=x_e, z_e=z_e,
        corners=torch.as_tensor(corners_np, dtype=torch.long, device=device),
        neighbors=neighbors, boundary=boundary,
        dx_band=float(dx_band), dz_band=float(dz_band),
    )


def as_conforming(mesh, *, dx_band: float | None = None,
                  dz_band: float | None = None) -> ConformingQuad9Mesh:
    """The same elements as the structured Quad9 ``mesh``, numbered as a conforming
    mesh -- for checking that the general code paths agree with the structured ones."""
    dx = float(mesh.dx_e) if dx_band is None else dx_band
    dz = float(mesh.dz_e) if dz_band is None else dz_band
    return conforming_quad9(mesh.control_xy, n_order=mesh.n_order, dx_band=dx, dz_band=dz,
                            dtype=mesh.xi.dtype, device=mesh.xi.device)
