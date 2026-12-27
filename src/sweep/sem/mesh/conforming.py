"""Quad9 and Hex27 meshes with explicit connectivity.

The structured meshes (:mod:`.quad9`, :mod:`.hex27`) number their elements and
nodes by row and column, and parts of the solver read that layout directly. A
mesh whose element columns do not line up from one row to the next -- a
doubling layer, where two elements sit above one (four above one in 3-D), or a
mesh read from a file -- carries its connectivity instead: the GLL node
numbering (``ibool``), the element across each face, and the elements on each
side of the domain.

By default the elements are upright: local ξ runs towards +x and η towards +z
(down) in every element, so that a face on the domain boundary is the element's
face of that side, as on the structured meshes (the top boundary is made of the
elements' top faces, and so on), and the domain is the box the sides bound.
Interior faces may join any two faces. A hexahedral mesh is upright too, with η
towards +y and the last local axis towards +z; its interior faces may join in any
orientation. In 2-D ``upright=False`` takes elements turned
any way (a mesh read from a file: Gmsh, SPECFEM2D's external meshes), only
requiring a positive Jacobian, and a domain of any shape; its boundary has no
sides, only the faces with no neighbour and the named sets of them the caller
gives (``face_sets``: a free surface, the absorbing edges).

Each mesh names sets of boundary faces (``faces``: name -> ``(F, 2)`` element and
local face, an index into :data:`FACES`): ``"boundary"``, every face with no
neighbour; on an upright mesh ``"top"``, ``"bottom"``, ``"left"`` and ``"right"``,
the faces on each side of the box; and the caller's ``face_sets``. What reads the
boundary by face (a pressure-release surface, the outer edge of an absorbing
layer) reads these sets and runs on either kind of mesh.

The node numbering is topological. Corner vertices are numbered once, the
interior nodes of each edge once (in one direction along the edge, from its
lower-numbered vertex), the interior nodes of each face of a hexahedron once
(on axes that start at its lowest-numbered vertex and run first towards the
lower-numbered of that vertex's two neighbours on the face), and the interior
nodes of each element once; nodes are then renumbered in the order the elements
first reach them. The copies of a node in different elements must agree in
their coordinates, which the build checks: two elements that share a face must
share its control nodes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
import torch

from .hex8 import BoundaryFaces
from .nodes import first_copy_slot, node_values
from .quad4 import BoundaryEdges

from ..basis.gll import gll_nodes_weights, lagrange_derivative_matrix
from ..basis.hex27 import evaluate_hex27_jacobian, evaluate_hex27_map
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


class UprightMeshRequired(ValueError):
    """Code that reads the boundary by the sides of a box (each side made of the
    elements' faces of that side) was handed a mesh whose elements are turned any
    way (``upright=False``)."""


class _ExplicitConnectivity:
    """What the two conforming meshes share: no rows and columns to read."""

    structured: ClassVar[bool] = False

    @property
    def ngll(self) -> int:
        return self.n_order + 1

    @property
    def n_elements(self) -> int:
        return int(self.ibool.shape[0])

    def __getattr__(self, name):
        # only reached for attributes the instance does not have
        if name in _STRUCTURED_ONLY:
            raise StructuredMeshRequired(
                f"this part of sweep.sem reads the mesh's element rows and columns "
                f"({name!r}); a mesh with explicit connectivity (doubling layers) has none. "
                f"See 'Doubling layers' in the SEM user guide for what runs on one.")
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")


@dataclass
class ConformingQuad9Mesh(_ExplicitConnectivity):
    """A conforming Q2 mesh of quadrilaterals with explicit connectivity: upright
    (``upright``) or turned any way.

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
    # the elements on each side, by their face of that side; None when the elements are
    # turned any way (upright=False), whose boundary has no sides
    boundary: BoundaryEdges | None

    # The absorbing layers' element width and height: the C-PML builders take their
    # thickness as ``elements * dx_e`` (``dz_e``), which these answer.
    dx_band: float
    dz_band: float

    # each element's layer (0 at the top) when the mesh was built in layers
    layer: torch.Tensor | None = None

    # named sets of boundary faces: name -> (F, 2) int64 (element, index into FACES)
    faces: dict = field(default_factory=dict)
    # local ξ towards +x and η towards +z in every element, the domain a box
    upright: bool = True

    @property
    def dx_e(self) -> float:
        return self.dx_band

    @property
    def dz_e(self) -> float:
        return self.dz_band


@dataclass
class ConformingHex27Mesh(_ExplicitConnectivity):
    """A conforming Q2 mesh of upright hexahedra with explicit connectivity: the 3-D
    :class:`ConformingQuad9Mesh`. The geometry fields are those of
    :class:`~sweep.sem.mesh.hex27.Hex27Mesh`, with the same shapes and meanings;
    ``nex``/``ney``/``nez`` do not exist (reading them raises
    :class:`StructuredMeshRequired`).
    """

    n_order: int
    x_max: float                      # bounding box; the mesh starts at x = y = 0
    y_max: float
    z_max: float

    xi: torch.Tensor                  # (ngll,)
    w_ref: torch.Tensor               # (ngll,)
    deriv: torch.Tensor               # (ngll, ngll)

    control_xyz: torch.Tensor         # (E, 3, 3, 3, 3) Q2 control nodes, (γ, η, ξ, xyz)
    inv_J: torch.Tensor               # (E, ngll, ngll, ngll, 3, 3)
    det_J: torch.Tensor               # (E, ngll, ngll, ngll)
    w_jac: torch.Tensor               # (E, ngll, ngll, ngll)

    ibool: torch.Tensor               # (E, ngll, ngll, ngll) int64
    x_global: torch.Tensor            # (n_global,)
    y_global: torch.Tensor
    z_global: torch.Tensor
    n_global: int

    x_e: torch.Tensor                 # (E, ngll, ngll, ngll)
    y_e: torch.Tensor
    z_e: torch.Tensor

    corners: torch.Tensor             # (E, 8) int64 vertex numbers, corner 4 c_γ + 2 c_η + c_ξ
    neighbors: torch.Tensor           # (E, 6) int64 element across each face of FACES3; -1 none
    boundary: BoundaryFaces           # the elements on each side, by their face of that side

    # the absorbing layers' element width, depth and height (see ConformingQuad9Mesh)
    dx_band: float
    dy_band: float
    dz_band: float

    layer: torch.Tensor | None = None

    @property
    def dx_e(self) -> float:
        return self.dx_band

    @property
    def dy_e(self) -> float:
        return self.dy_band

    @property
    def dz_e(self) -> float:
        return self.dz_band


def is_conforming(mesh) -> bool:
    """True for a mesh with explicit connectivity, False for a structured one."""
    return not getattr(type(mesh), "structured", True)


def sided_boundary(mesh, who: str) -> BoundaryEdges:
    """The elements on each side of ``mesh`` (a :class:`BoundaryEdges`), or a clear
    refusal naming ``who`` on a mesh whose elements are turned any way."""
    if mesh.boundary is None:
        raise UprightMeshRequired(
            f"{who} reads the boundary by the sides of a box, each made of the elements' "
            f"faces of that side; this mesh's elements are turned any way (upright=False), "
            f"so its boundary has no sides, only named sets of faces "
            f"({sorted(mesh.faces)})")
    return mesh.boundary


def face_nodes(mesh, faces: torch.Tensor) -> torch.Tensor:
    """``(F, ngll)`` global nodes along the faces ``faces`` (``(F, 2)``: element, index
    into :data:`FACES`), each in its face's local direction (ξ for top/bottom, η for
    left/right)."""
    ib = mesh.ibool
    elem = faces[:, 0].to(device=ib.device, dtype=torch.long)
    side = faces[:, 1].to(device=ib.device, dtype=torch.long)
    rows = torch.stack([ib[elem, 0, :], ib[elem, -1, :], ib[elem, :, 0], ib[elem, :, -1]], 1)
    return rows[torch.arange(elem.numel(), device=ib.device), side]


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
    upright: bool = True,
    face_sets: dict | None = None,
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
        elements must be upright (``x`` grows with ``j``, ``z`` with ``i``) unless
        ``upright=False``, which only asks for a positive Jacobian.
    corners
        ``(E, 4)`` vertex numbers of the corners (top-left, top-right,
        bottom-left, bottom-right); matched from the corner coordinates when
        ``None``.
    dx_band, dz_band
        The absorbing layers' element width and height (see the class); by
        default the narrowest element on the left side and the shortest on the
        bottom (the shortest element edge without sides, ``upright=False``).
    upright
        ``False`` takes elements turned any way and a domain of any shape; the
        boundary then has no sides (``boundary`` is ``None``), only ``faces``.
    face_sets
        Named sets of boundary faces, ``name -> (F, 2)`` (element, index into
        :data:`FACES`), kept in ``faces`` beside the mesh's own; every face must be
        one with no neighbour.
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
    if upright and bad.any():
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
    open_faces = np.argwhere(other < 0)                       # (F, 2): element, face
    faces = {"boundary": torch.as_tensor(open_faces, dtype=torch.long, device=device)}
    boundary = None
    if upright:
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
            faces[name] = torch.stack([sides[name], torch.full_like(sides[name], f)], 1)
        boundary = BoundaryEdges(**sides)
    open_set = {(int(e), int(f)) for e, f in open_faces}
    for name, fs in (face_sets or {}).items():
        if name in faces:
            raise ValueError(f"face set {name!r} is one of the mesh's own ({sorted(faces)})")
        fs = np.asarray(torch.as_tensor(fs).cpu(), dtype=np.int64).reshape(-1, 2)
        if fs.size and ((fs[:, 0] < 0).any() or (fs[:, 0] >= n_el).any()
                        or (fs[:, 1] < 0).any() or (fs[:, 1] > 3).any()):
            raise ValueError(f"face set {name!r} names an element or face out of range")
        inner = [tuple(r) for r in fs.tolist() if tuple(r) not in open_set]
        if inner:
            e, f = inner[0]
            raise ValueError(f"face set {name!r}: element {e}'s {FACES[f]} face has a "
                             f"neighbour (element {int(other[e, f])}); a boundary set takes "
                             f"faces with none")
        faces[name] = torch.as_tensor(fs, dtype=torch.long, device=device)

    if dx_band is None:
        el = boundary.left.cpu().numpy() if boundary is not None else np.zeros(0, np.int64)
        dx_band = float((p64[el, :, -1, 0] - p64[el, :, 0, 0]).min()) if el.size else h_min
    if dz_band is None:
        el = boundary.bottom.cpu().numpy() if boundary is not None else np.zeros(0, np.int64)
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
        faces=faces, upright=bool(upright),
    )


# --------------------------------------------------------------------------------------- #
# Hex27
# --------------------------------------------------------------------------------------- #
# Element faces in the order of ``neighbors``' columns, each the face where one local axis
# (0 γ, 1 η, 2 ξ: ibool's dimensions 1, 2, 3) is at its first (0) or last (1) node.
FACES3 = ("top", "bottom", "front", "back", "left", "right")
_FACE3 = ((0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1))
# the physical coordinate each local axis runs along (γ: z, η: y, ξ: x), as xyz indices
_AXIS_COORD = (2, 1, 0)


def _corner3(ends) -> int:
    """The corner (``corners``' column) at the local axis ends ``(γ, η, ξ)``, each 0/1."""
    return 4 * ends[0] + 2 * ends[1] + ends[2]


def _face3_corners(axis: int, end: int) -> np.ndarray:
    """``(2, 2)`` corners of the face ``axis = end``, indexed by the ends of its two
    free axes (in ibool's order)."""
    b, c = (d for d in range(3) if d != axis)
    out = np.empty((2, 2), dtype=np.int64)
    for eb in (0, 1):
        for ec in (0, 1):
            ends = [0, 0, 0]
            ends[axis], ends[b], ends[c] = end, eb, ec
            out[eb, ec] = _corner3(ends)
    return out


def _hex_edges():
    """The 12 edges: ``(axis, b, end_b, c, end_c, first corner, last corner)``, the edge
    running along ``axis`` with the other two axes at the given ends."""
    out = []
    for a in range(3):
        b, c = (d for d in range(3) if d != a)
        for eb in (0, 1):
            for ec in (0, 1):
                ends = [0, 0, 0]
                ends[b], ends[c] = eb, ec
                lo = _corner3(ends)
                ends[a] = 1
                out.append((a, b, eb, c, ec, lo, _corner3(ends)))
    return tuple(out)


_EDGES3 = _hex_edges()


def conforming_hex27(
    control_xyz: torch.Tensor,
    corners: torch.Tensor | np.ndarray | None = None,
    *,
    n_order: int = 4,
    dx_band: float | None = None,
    dy_band: float | None = None,
    dz_band: float | None = None,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> ConformingHex27Mesh:
    """Build a :class:`ConformingHex27Mesh` from each element's Q2 control nodes.

    Parameters
    ----------
    control_xyz
        ``(E, 3, 3, 3, 3)``: ``control_xyz[e, k, i, j]`` is the (x, y, z) of control
        node (k, i, j) of element ``e``, ``k`` down the element (γ), ``i`` along y
        (η) and ``j`` along x (ξ), as in
        :func:`~sweep.sem.mesh.hex27.hex27_from_control_nodes`. The elements must
        be upright (``x`` grows with ``j``, ``y`` with ``i``, ``z`` with ``k``).
    corners
        ``(E, 8)`` vertex numbers of the corners, corner ``4 c_γ + 2 c_η + c_ξ``
        at the ends ``c`` (0 first, 1 last) of the three axes; matched from the
        corner coordinates when ``None``.
    dx_band, dy_band, dz_band
        The absorbing layers' element width, depth and height; by default the
        narrowest element on the left side, the shallowest along y on the front
        side and the shortest on the bottom.
    """
    control_xyz = torch.as_tensor(control_xyz)
    if control_xyz.ndim != 5 or tuple(control_xyz.shape[1:]) != (3, 3, 3, 3):
        raise ValueError(f"control_xyz must have shape (E, 3, 3, 3, 3), got "
                         f"{tuple(control_xyz.shape)}")
    n_el = int(control_xyz.shape[0])
    c64 = control_xyz.detach().cpu().double().numpy()
    ck = [2 * ((c >> 2) & 1) for c in range(8)]
    ci = [2 * ((c >> 1) & 1) for c in range(8)]
    cj = [2 * (c & 1) for c in range(8)]
    cpts = c64[:, ck, ci, cj]                                        # (E, 8, 3)
    lo_c = np.array([e[5] for e in _EDGES3])
    hi_c = np.array([e[6] for e in _EDGES3])
    edge_len = np.linalg.norm(cpts[:, hi_c] - cpts[:, lo_c], axis=-1)       # (E, 12)
    h_min = float(edge_len.min())
    if not h_min > 0.0:
        raise ValueError("an element has two corners at the same point")
    tol = 1e-6 * h_min

    # upright elements: each edge runs up its own coordinate
    coord = np.array([_AXIS_COORD[e[0]] for e in _EDGES3])
    run = (np.take_along_axis(cpts[:, hi_c], coord[None, :, None], 2)[..., 0]
           - np.take_along_axis(cpts[:, lo_c], coord[None, :, None], 2)[..., 0])
    bad = ~(run > 0).all(1)
    if bad.any():
        e = int(np.flatnonzero(bad)[0])
        raise ValueError(
            f"element {e} is not upright (corners {cpts[e].tolist()}): local ξ must run "
            f"towards +x, η towards +y and γ towards +z (down) in every element")

    if corners is None:
        corners_np = _match_vertices(cpts.reshape(-1, 3), tol).reshape(n_el, 8)
    else:
        corners_np = np.asarray(torch.as_tensor(corners).cpu(), dtype=np.int64)
        if corners_np.shape != (n_el, 8):
            raise ValueError(f"corners must have shape ({n_el}, 8), got {corners_np.shape}")
        _, corners_np = np.unique(corners_np, return_inverse=True)
        corners_np = corners_np.reshape(n_el, 8).astype(np.int64)
    n_vert = int(corners_np.max()) + 1
    vpos = np.zeros((n_vert, 3))
    vpos[corners_np.reshape(-1)] = cpts.reshape(-1, 3)
    off = np.abs(vpos[corners_np] - cpts).max()
    if off > tol:
        raise ValueError(f"two corners numbered as one vertex are {off:.3g} apart")

    # edges: (E, 12) by their two vertices
    va, vb = corners_np[:, lo_c], corners_np[:, hi_c]
    if (va == vb).any():
        raise ValueError("an element edge joins a vertex to itself")
    ekey = np.minimum(va, vb) * n_vert + np.maximum(va, vb)
    edge_keys, edge_id = np.unique(ekey.reshape(-1), return_inverse=True)
    edge_id = edge_id.reshape(n_el, 12)
    n_edge = edge_keys.size

    # faces: (E, 6) by their four vertices
    fcorn = [_face3_corners(a, e) for a, e in _FACE3]
    fverts = np.stack([corners_np[:, fc.reshape(-1)] for fc in fcorn], 1)       # (E, 6, 4)
    fkey = np.sort(fverts, axis=-1).reshape(-1, 4)
    face_keys, face_id, face_count = np.unique(fkey, axis=0, return_inverse=True,
                                               return_counts=True)
    face_id = face_id.reshape(n_el, 6)
    if (face_count > 2).any():
        k = face_keys[np.flatnonzero(face_count > 2)[0]].tolist()
        raise ValueError(f"the face with vertices {k} belongs to more than two elements")
    n_face = face_keys.shape[0]

    # provisional node numbers: vertices, edge interiors, face interiors, element interiors
    n, ng = n_order, n_order + 1
    m = n - 1
    base_e, base_f = n_vert, n_vert + n_edge * m
    base_i = base_f + n_face * m * m
    prov = np.empty((n_el, ng, ng, ng), dtype=np.int64)
    if m > 0:
        r = np.arange(m)
        prov[:, 1:-1, 1:-1, 1:-1] = (base_i + np.arange(n_el)[:, None, None, None] * m ** 3
                                     + r[None, :, None, None] * m * m
                                     + r[None, None, :, None] * m + r[None, None, None, :])
        pos = np.arange(1, n)
        P, Q = pos[:, None], pos[None, :]                   # along the face's free axes
        rows = np.arange(n_el)
        for f, (a, e) in enumerate(_FACE3):
            V = fverts[:, f]                                # (E, 4): (end_b, end_c) row-major
            k0 = V.argmin(1)
            p0, q0 = k0 // 2, k0 % 2
            along_q = V[rows, 2 * p0 + 1 - q0] < V[rows, 2 * (1 - p0) + q0]
            dp = np.where((p0 == 0)[:, None, None], P[None], n - P[None])
            dq = np.where((q0 == 0)[:, None, None], Q[None], n - Q[None])
            s_, t_ = (np.where(along_q[:, None, None], dq, dp),
                      np.where(along_q[:, None, None], dp, dq))
            sl = [slice(None)] * 4
            sl[a + 1] = 0 if e == 0 else n
            prov[tuple(sl)][:, 1:-1, 1:-1] = (base_f + face_id[:, f, None, None] * m * m
                                             + (s_ - 1) * m + (t_ - 1))
        for slot, (a, b, eb, c, ec, lo, hi) in enumerate(_EDGES3):
            k = np.where((va[:, slot] > vb[:, slot])[:, None], n - pos[None, :], pos[None, :])
            sl = [slice(None)] * 4
            sl[b + 1], sl[c + 1], sl[a + 1] = (0 if eb == 0 else n), (0 if ec == 0 else n), \
                slice(1, n)
            prov[tuple(sl)] = base_e + edge_id[:, slot, None] * m + (k - 1)
    for c in range(8):
        prov[:, ck[c] // 2 * n, ci[c] // 2 * n, cj[c] // 2 * n] = corners_np[:, c]
    ibool_np, n_global = _first_appearance(prov)

    # geometry at the GLL nodes
    control = control_xyz.to(dtype=dtype, device=device)
    xi, w_ref = gll_nodes_weights(n_order, dtype=dtype, device=device)
    deriv = lagrange_derivative_matrix(xi)
    phys = evaluate_hex27_map(control, xi, xi, xi)                 # (E, ng, ng, ng, 3)
    _, inv_J, det_J = evaluate_hex27_jacobian(control, xi, xi, xi)
    if (det_J <= 0).any():
        bad_at = (det_J <= 0).nonzero(as_tuple=False)[0].tolist()
        raise ValueError(f"Negative or zero Jacobian determinant at element/GLL {bad_at} -- "
                         "element is inverted or degenerate")
    w3 = w_ref[:, None, None] * w_ref[None, :, None] * w_ref[None, None, :]
    w_jac = w3 * det_J
    x_e, y_e, z_e = (phys[..., d].contiguous() for d in range(3))

    # the copies of every node must agree (float64, whatever the mesh dtype), a chunk of
    # elements at a time: the first copy of each node sets it
    xi64, _ = gll_nodes_weights(n_order, dtype=torch.float64)
    ref = np.zeros((n_global, 3))
    seen = np.zeros(n_global, dtype=bool)
    worst, worst_at = 0.0, -1
    step = max(1, 2 ** 18 // ng ** 3)
    for e0 in range(0, n_el, step):
        p64 = evaluate_hex27_map(torch.from_numpy(c64[e0:e0 + step]), xi64, xi64,
                                 xi64).numpy().reshape(-1, 3)
        ib = ibool_np[e0:e0 + step].reshape(-1)
        new = ~seen[ib]
        ref[ib[new][::-1]] = p64[new][::-1]                        # the first copy wins
        seen[ib] = True
        dev_ = np.abs(p64 - ref[ib]).max(-1)
        if dev_.max() > worst:
            worst, worst_at = float(dev_.max()), e0 + int(np.argmax(dev_)) // ng ** 3
    if worst > tol:
        raise ValueError(
            f"element {worst_at} places a shared GLL node {worst:.3g} away from another "
            f"element's copy: the mesh is not conforming (elements sharing a face must share "
            f"its control nodes)")

    ibool = torch.as_tensor(ibool_np, dtype=torch.long, device=device)
    x_global, y_global, z_global = node_values(first_copy_slot(ibool, n_global),
                                               x_e, y_e, z_e)

    # neighbours and the boundary
    owner = np.full((n_face, 2), -1, dtype=np.int64)
    flat_face = face_id.reshape(-1)
    order = np.argsort(flat_face, kind="stable")
    starts = np.searchsorted(flat_face[order], np.arange(n_face))
    slot = np.arange(order.size) - starts[flat_face[order]]
    owner[flat_face[order], slot] = order // 6
    other = np.where(owner[face_id, 0] == np.arange(n_el)[:, None],
                     owner[face_id, 1], owner[face_id, 0])
    neighbors = torch.as_tensor(other, dtype=torch.long, device=device)

    # a side face is flat, and on the domain's side when its nine control nodes are
    lo_xyz, hi_xyz = c64.reshape(-1, 3).min(0), c64.reshape(-1, 3).max(0)
    if abs(lo_xyz[0]) > tol or abs(lo_xyz[1]) > tol:
        raise ValueError(f"the mesh must start at x = y = 0 (it starts at "
                         f"{lo_xyz[:2].tolist()})")
    sides = {}
    for f, name in enumerate(FACES3):
        elems = np.flatnonzero(other[:, f] < 0)
        a, e = _FACE3[f]
        if name != "top" and elems.size:
            d = _AXIS_COORD[a]
            sl = [elems] + [slice(None)] * 3 + [d]
            sl[a + 1] = 0 if e == 0 else 2
            at = c64[tuple(sl)].reshape(elems.size, -1) - (lo_xyz[d] if e == 0 else hi_xyz[d])
            if np.abs(at).max() > tol:
                el = int(elems[np.argmax(np.abs(at).max(-1))])
                raise ValueError(
                    f"element {el}'s {name} face has no neighbour but is off the domain's "
                    f"{name} side: the mesh has a hole or a face that does not conform")
        sides[name] = torch.as_tensor(elems, dtype=torch.long, device=device)
    boundary = BoundaryFaces(**sides)

    def extent(side, a, default):
        el = sides[side].cpu().numpy()
        if not el.size:
            return default
        d = _AXIS_COORD[a]
        sl0, sl1 = [el] + [slice(None)] * 3 + [d], [el] + [slice(None)] * 3 + [d]
        sl0[a + 1], sl1[a + 1] = 0, 2
        return float((c64[tuple(sl1)] - c64[tuple(sl0)]).min())

    if dx_band is None:
        dx_band = extent("left", 2, h_min)
    if dy_band is None:
        dy_band = extent("front", 1, h_min)
    if dz_band is None:
        dz_band = extent("bottom", 0, h_min)

    return ConformingHex27Mesh(
        n_order=n_order, x_max=float(x_global.max().item()),
        y_max=float(y_global.max().item()), z_max=float(z_global.max().item()),
        xi=xi, w_ref=w_ref, deriv=deriv, control_xyz=control,
        inv_J=inv_J, det_J=det_J, w_jac=w_jac,
        ibool=ibool, x_global=x_global, y_global=y_global, z_global=z_global,
        n_global=n_global, x_e=x_e, y_e=y_e, z_e=z_e,
        corners=torch.as_tensor(corners_np, dtype=torch.long, device=device),
        neighbors=neighbors, boundary=boundary,
        dx_band=float(dx_band), dy_band=float(dy_band), dz_band=float(dz_band),
    )


def as_conforming(mesh, *, dx_band: float | None = None, dy_band: float | None = None,
                  dz_band: float | None = None):
    """The same elements as the structured Quad9 or Hex27 ``mesh``, numbered as a
    conforming mesh -- for checking that the general code paths agree with the
    structured ones."""
    dx = float(mesh.dx_e) if dx_band is None else dx_band
    dz = float(mesh.dz_e) if dz_band is None else dz_band
    if mesh.ibool.dim() == 4:
        dy = float(mesh.dy_e) if dy_band is None else dy_band
        return conforming_hex27(mesh.control_xyz, n_order=mesh.n_order, dx_band=dx,
                                dy_band=dy, dz_band=dz, dtype=mesh.xi.dtype,
                                device=mesh.xi.device)
    return conforming_quad9(mesh.control_xy, n_order=mesh.n_order, dx_band=dx, dz_band=dz,
                            dtype=mesh.xi.dtype, device=mesh.xi.device)
