"""Unstructured hexahedral SEM mesh: any conforming hex mesh as element-to-node
connectivity ``ibool (E, n, n, n)`` plus node positions.

:class:`~sweep.sem.mesh.hex27.Hex27Mesh` numbers its nodes from one structured
``(nez, ney, nex)`` element grid. A cubed sphere (six chunks, a central cube,
mesh doubling), SPECFEM's databases or an external mesher has no such grid, so
:class:`HexMesh` takes the connectivity as given. The equation kernels never
needed the grid -- they read ``ibool``, ``inv_J``, ``w_jac`` and ``deriv`` only
-- so a ``HexMesh`` drops into them unchanged.

Geometry. The element map is the degree-``N`` Lagrange interpolant of the
element's own GLL node positions, and ``inv_J`` / ``det_J`` are its derivatives at
the GLL nodes -- what SPECFEM3D_GLOBE's ``recalc_jacobian_gll3D`` computes. For a
Q2 element (GLL nodes placed by a 27-node map, as every SPECFEM and Hex27 element
is) the interpolant IS that map (Q2 lies in Q_N for N >= 2), so the metric agrees
with :class:`Hex27Mesh` to rounding.

Axis order follows the rest of ``sweep.sem``: ``ibool[e, k, j, i]`` with ``k`` along
γ (third reference axis), ``j`` along η, ``i`` along ξ -- the same memory order as
SPECFEM's Fortran ``ibool(i, j, k, ispec)``, so a SPECFEM ``ibool`` reshaped to
``(nspec, n, n, n)`` is already in it. ``inv_J[..., m, d] = ∂ξ_m/∂x_d``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from ..basis.gll import gll_nodes_weights, lagrange_derivative_matrix


@dataclass
class HexMesh:
    """Conforming hex mesh of order ``n_order`` with arbitrary connectivity."""

    n_order: int
    xi: torch.Tensor                  # (n,) GLL nodes
    w_ref: torch.Tensor               # (n,) GLL weights
    deriv: torch.Tensor               # (n, n)  D[i, j] = l'_j(xi_i)

    ibool: torch.Tensor               # (E, n, n, n) int64, axes (γ, η, ξ)
    x_global: torch.Tensor            # (n_global,)
    y_global: torch.Tensor
    z_global: torch.Tensor
    n_global: int

    x_e: torch.Tensor                 # (E, n, n, n)
    y_e: torch.Tensor
    z_e: torch.Tensor
    inv_J: torch.Tensor               # (E, n, n, n, 3, 3)
    det_J: torch.Tensor               # (E, n, n, n) > 0
    w_jac: torch.Tensor               # (E, n, n, n) = w³ |J|

    # Element labels the mesh came with (SPECFEM region / idoubling, a material
    # id, ...): free-form, carried through submesh().
    labels: dict = field(default_factory=dict)

    @property
    def ngll(self) -> int:
        return self.n_order + 1

    @property
    def n_elements(self) -> int:
        return int(self.ibool.shape[0])

    @property
    def xyz_global(self) -> torch.Tensor:
        return torch.stack([self.x_global, self.y_global, self.z_global], -1)

    @property
    def control_xyz(self) -> torch.Tensor:
        """``(E, 3, 3, 3, 3)`` the 27 anchor nodes -- the GLL nodes at
        ``ξ, η, γ ∈ {-1, 0, 1}`` (SPECFEM's ``anchor_iax``), ``[:, k, j, i, xyz]``. The
        exact element map when the geometry is Q2; needs an even order."""
        if self.n_order % 2:
            raise ValueError("anchor nodes need an even polynomial order")
        a = [0, self.n_order // 2, self.n_order]
        pick = lambda t: t[:, a][:, :, a][:, :, :, a]
        return torch.stack([pick(self.x_e), pick(self.y_e), pick(self.z_e)], -1)


    def with_nodes(self, xyz) -> "HexMesh":
        """This mesh with its nodes at ``xyz (n_global, 3)``: same elements, node numbers and
        labels, the metric recomputed. Differentiable: with an ``xyz`` that requires grad the
        metric carries autograd to the node positions, so a boundary's depth, a topography or
        an ellipticity written as a displacement of the nodes has a gradient."""
        return hex_mesh_from_nodes(self.ibool.cpu(), xyz, n_order=self.n_order,
                                   dtype=self.x_e.dtype, device=self.x_e.device, labels=self.labels)


# --------------------------------------------------------------------------- #
# Metric
# --------------------------------------------------------------------------- #
def hex_metric_from_nodes(x_e, y_e, z_e, deriv):
    """``(inv_J, det_J)`` of the degree-N isoparametric map at the GLL nodes.

    The covariant vectors ``g_m = ∂x/∂ξ_m`` come from the derivative matrix applied
    along each reference axis of the element node positions; ``det_J = g_ξ · (g_η × g_γ)``
    and the rows of ``inv_J`` (``inv_J[..., m, d] = ∂ξ_m/∂x_d``) are the contravariant
    vectors ``∇ξ, ∇η, ∇γ = (g_η × g_γ, g_γ × g_ξ, g_ξ × g_η) / det_J``.
    """
    D = deriv

    def d_xi(f):  return torch.einsum("xX,ezyX->ezyx", D, f)
    def d_eta(f): return torch.einsum("yY,ezYx->ezyx", D, f)
    def d_gam(f): return torch.einsum("zZ,eZyx->ezyx", D, f)

    g_xi, g_eta, g_gam = (torch.stack([d(x_e), d(y_e), d(z_e)], -1) for d in (d_xi, d_eta, d_gam))
    adj = torch.stack([torch.cross(g_eta, g_gam, dim=-1), torch.cross(g_gam, g_xi, dim=-1),
                       torch.cross(g_xi, g_eta, dim=-1)], -2)                  # (..., 3, 3)
    det = (g_xi * adj[..., 0, :]).sum(-1)
    safe = torch.where(det.abs() > 0, det, torch.ones_like(det))
    inv_J = adj / safe[..., None, None]
    return inv_J, det


def hex_mesh_from_nodes(ibool, xyz, *, n_order: int | None = None,
                        dtype: torch.dtype = torch.float64,
                        device: torch.device | str = "cpu",
                        labels: dict | None = None) -> HexMesh:
    """A :class:`HexMesh` from connectivity ``ibool (E, n, n, n)`` (or ``(E, n³)``)
    and node positions ``xyz (n_global, 3)``. Every node must be used; the
    Jacobian must be positive at every GLL node (an inverted or degenerate
    element is refused, naming it)."""
    ibool = torch.as_tensor(np.asarray(ibool), dtype=torch.long)
    if n_order is None:
        ngll = round(ibool[0].numel() ** (1.0 / 3.0))
        n_order = ngll - 1
    ngll = n_order + 1
    ibool = ibool.reshape(-1, ngll, ngll, ngll).to(device)
    if not (torch.is_tensor(xyz) and xyz.requires_grad):
        xyz = np.asarray(xyz.detach().cpu() if torch.is_tensor(xyz) else xyz)
    xyz = torch.as_tensor(xyz, dtype=dtype, device=device).reshape(-1, 3)
    n_global = int(xyz.shape[0])
    lo, hi = int(ibool.min()), int(ibool.max())
    if lo < 0 or hi >= n_global:
        raise ValueError(f"ibool indices span [{lo}, {hi}] but there are {n_global} nodes")
    used = torch.zeros(n_global, dtype=torch.bool, device=device)
    used[ibool.reshape(-1)] = True
    if not bool(used.all()):
        raise ValueError(f"{int((~used).sum())} of {n_global} nodes belong to no element; "
                         "compact the node list first")
    xi, w = gll_nodes_weights(n_order, dtype=dtype, device=device)
    D = lagrange_derivative_matrix(xi)
    x_e, y_e, z_e = (xyz[:, c][ibool] for c in range(3))
    inv_J, det_J = hex_metric_from_nodes(x_e, y_e, z_e, D)
    if bool((det_J <= 0).any()):
        bad = (det_J <= 0).nonzero(as_tuple=False)[0].tolist()
        raise ValueError(f"non-positive Jacobian at element/GLL {bad}: the element is "
                         "inverted (left-handed node order) or degenerate")
    w3 = w[:, None, None] * w[None, :, None] * w[None, None, :]
    return HexMesh(n_order=n_order, xi=xi, w_ref=w, deriv=D, ibool=ibool,
                   x_global=xyz[:, 0].contiguous(), y_global=xyz[:, 1].contiguous(),
                   z_global=xyz[:, 2].contiguous(), n_global=n_global,
                   x_e=x_e, y_e=y_e, z_e=z_e, inv_J=inv_J, det_J=det_J,
                   w_jac=w3 * det_J, labels=dict(labels or {}))


# --------------------------------------------------------------------------- #
# Building the connectivity
# --------------------------------------------------------------------------- #
def merge_coincident_points(xyz, tol: float):
    """``(label (P,), n_unique)``: points within ``tol`` of each other share a
    label (transitively), labels numbered by first occurrence.

    A KD-tree finds the close pairs and connected components merge them, so two
    copies of a node that differ by rounding always meet -- unlike rounding the
    coordinates to a grid, which splits a pair that straddles a cell edge.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    n = len(xyz)
    pairs = cKDTree(xyz).query_pairs(tol, output_type="ndarray")
    if len(pairs) == 0:
        return np.arange(n), n
    g = coo_matrix((np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])),
                   shape=(n, n))
    n_comp, comp = connected_components(g, directed=False)
    _, first = np.unique(comp, return_index=True)
    remap = np.empty(n_comp, dtype=np.int64)
    remap[np.argsort(first, kind="stable")] = np.arange(n_comp)
    return remap[comp], int(n_comp)


def hex_mesh_from_element_nodes(xyz_e, *, tol: float | None = None, **kw) -> HexMesh:
    """A :class:`HexMesh` from per-element GLL node positions ``(E, n, n, n, 3)``:
    copies of a node closer than ``tol`` (default ``1e-9`` of the mesh extent) are
    one node. For meshes built element by element (a mesher, Q2 control nodes)."""
    xyz_e = np.asarray(xyz_e, dtype=np.float64)
    E, n = xyz_e.shape[0], xyz_e.shape[1]
    pts = xyz_e.reshape(-1, 3)
    if tol is None:
        tol = 1e-9 * float(np.ptp(pts, axis=0).max())
    label, n_unique = merge_coincident_points(pts, tol)
    first = np.full(n_unique, -1, dtype=np.int64)
    first[label[::-1]] = np.arange(len(label))[::-1]          # lowest copy wins
    return hex_mesh_from_nodes(label.reshape(E, n, n, n), pts[first], n_order=n - 1, **kw)


def hex_mesh_from_control_nodes(control_xyz, *, n_order: int = 4, **kw) -> HexMesh:
    """A :class:`HexMesh` of Q2 elements from their 27 control nodes
    ``(E, 3, 3, 3, 3)`` (``[:, k, j, i, xyz]``, as :mod:`sweep.sem.basis.hex27`); the
    connectivity is found by merging coincident GLL nodes."""
    from ..basis.hex27 import evaluate_hex27_map
    ctrl = torch.as_tensor(np.asarray(control_xyz), dtype=torch.float64)
    xi, _ = gll_nodes_weights(n_order, dtype=torch.float64)
    return hex_mesh_from_element_nodes(evaluate_hex27_map(ctrl, xi, xi, xi).numpy(), **kw)


def submesh(mesh: HexMesh, elements) -> tuple[HexMesh, torch.Tensor]:
    """``(sub, node_of)``: the mesh restricted to ``elements`` (indices or an
    ``(E,)`` mask) with its own compact node numbering, and ``node_of (n_sub,)``
    the parent node of each sub-mesh node. The metric is sliced, not recomputed,
    so it is the parent's to the bit."""
    elements = torch.as_tensor(elements, device=mesh.ibool.device)
    if elements.dtype == torch.bool:
        elements = elements.nonzero(as_tuple=False).reshape(-1)
    ib = mesh.ibool[elements]
    node_of, local = torch.unique(ib.reshape(-1), return_inverse=True)
    labels = {k: (v[elements.cpu().numpy()] if isinstance(v, np.ndarray) else v)
              for k, v in mesh.labels.items()}
    sub = HexMesh(n_order=mesh.n_order, xi=mesh.xi, w_ref=mesh.w_ref, deriv=mesh.deriv,
                  ibool=local.reshape(ib.shape), x_global=mesh.x_global[node_of],
                  y_global=mesh.y_global[node_of], z_global=mesh.z_global[node_of],
                  n_global=int(node_of.numel()), x_e=mesh.x_e[elements],
                  y_e=mesh.y_e[elements], z_e=mesh.z_e[elements],
                  inv_J=mesh.inv_J[elements], det_J=mesh.det_J[elements],
                  w_jac=mesh.w_jac[elements], labels=labels)
    return sub, node_of


# --------------------------------------------------------------------------- #
# Faces
# --------------------------------------------------------------------------- #
#: The six faces as ``(m, s)``: the face ``ξ_m = s`` (m 0 ξ, 1 η, 2 γ).
FACES = ((0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1))


def _face_slice(n_order, m, s):
    """Index into the ``(n, n, n)`` axes ``(γ, η, ξ)`` picking face ``ξ_m = s``."""
    sl = [slice(None)] * 3
    sl[2 - m] = 0 if s < 0 else n_order
    return tuple(sl)


def face_corners(mesh: HexMesh) -> np.ndarray:
    """``(E, 6, 4)`` the corner node ids of every element face, in :data:`FACES`
    order, each row sorted (a face's key, whatever the element's orientation)."""
    ib = mesh.ibool.cpu().numpy()
    N = mesh.n_order
    out = np.empty((ib.shape[0], 6, 4), dtype=np.int64)
    for f, (m, s) in enumerate(FACES):
        face = ib[(slice(None),) + _face_slice(N, m, s)]           # (E, n, n)
        out[:, f] = face[:, [0, 0, N, N], [0, N, 0, N]]
    out.sort(-1)
    return out


def match_faces(mesh: HexMesh):
    """``(pairs, boundary)``. ``pairs (P, 4)`` = ``(e1, f1, e2, f2)`` for every face two
    elements share (``f`` indexes :data:`FACES`); ``boundary (B, 2)`` = ``(e, f)`` for
    every face no other element has -- the mesh's outer surface. A face held by
    three or more elements (a non-manifold mesh) is refused."""
    keys = face_corners(mesh).reshape(-1, 4)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    if counts.max() > 2:
        raise ValueError(f"{int((counts > 2).sum())} faces belong to three or more "
                         "elements: not a conforming hex mesh")
    order = np.argsort(inv, kind="stable")
    grp = inv[order]
    two = counts[grp] == 2
    first = order[two][0::2]
    second = order[two][1::2]
    pairs = np.stack([first // 6, first % 6, second // 6, second % 6], 1)
    one = order[counts[grp] == 1]
    boundary = np.stack([one // 6, one % 6], 1)
    return pairs, boundary


def face_quadrature(mesh, elems, m: int, s: int):
    """``(node, weight, normal)`` on the face ``ξ_m = s`` of ``elems``: global nodes
    ``(n_e, n²)``, the surface weight ``w_a w_b |J| |∇ξ_m|`` (Nanson) and the unit
    normal outward from the element ``s ∇ξ_m / |∇ξ_m|`` ``(n_e, n², 3)``."""
    sel = (elems,) + _face_slice(mesh.n_order, m, s)
    node = mesh.ibool[sel].reshape(len(elems), -1)
    grad = mesh.inv_J[sel + (m,)].reshape(len(elems), -1, 3)        # ∂ξ_m/∂x_d
    norm = torch.linalg.vector_norm(grad, dim=-1)
    w2 = (mesh.w_ref[:, None] * mesh.w_ref[None, :]).reshape(1, -1)
    weight = w2 * mesh.det_J[sel].reshape(len(elems), -1) * norm
    return node, weight, s * grad / norm[..., None]


# --------------------------------------------------------------------------- #
# Locating points
# --------------------------------------------------------------------------- #
def lagrange_np(nodes, t):
    """``(l_j(t), l'_j(t))``, each ``(P, n)``, of the Lagrange basis on ``nodes``
    (float64) at every entry of ``t`` ``(P,)``."""
    nodes = np.asarray(nodes, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64).reshape(-1)
    n = nodes.size
    val = np.ones((t.size, n))
    der = np.zeros((t.size, n))
    for j in range(n):
        for k in range(n):
            if k != j:
                val[:, j] *= (t - nodes[k]) / (nodes[j] - nodes[k])
        for m in range(n):
            if m == j:
                continue
            term = np.full(t.size, 1.0 / (nodes[j] - nodes[m]))
            for k in range(n):
                if k != j and k != m:
                    term *= (t - nodes[k]) / (nodes[j] - nodes[k])
            der[:, j] += term
    return val, der


def _map_and_jacobian(xyz_e, nodes, loc):
    """Position ``(P, 3)`` and ``J[p, d, m] = ∂x_d/∂ξ_m`` ``(P, 3, 3)`` of the degree-N
    map of element nodes ``xyz_e (P, n, n, n, 3)`` (axes γ, η, ξ) at ``loc (P, 3)``
    in ``(ξ, η, γ)`` order."""
    (hx, dx), (he, de), (hg, dg) = (lagrange_np(nodes, loc[:, c]) for c in range(3))
    pos = np.einsum("pk,pj,pi,pkjid->pd", hg, he, hx, xyz_e)
    J = np.stack([np.einsum("pk,pj,pi,pkjid->pd", hg, he, dx, xyz_e),
                  np.einsum("pk,pj,pi,pkjid->pd", hg, de, hx, xyz_e),
                  np.einsum("pk,pj,pi,pkjid->pd", dg, he, hx, xyz_e)], -1)
    return pos, J


def _newton_gll(xyz_e, nodes, target, start, *, max_iter=100):
    """Newton on the degree-N element map for ``P`` (point, element) pairs at once.
    Returns ``(loc (P, 3), converged (P,))``; no clamping (an overshoot past ±1 says
    the point lies elsewhere), a ±3 guard against runaway, and steps longer than
    0.5 in the reference cube shortened to 0.5 (strongly curved, thin elements --
    a coarse cubed sphere's crust -- otherwise throw the iterate out)."""
    loc = np.array(start, dtype=np.float64)
    tol = 32.0 * np.finfo(np.float64).eps * (np.abs(target).sum(-1) + 1.0)
    done = np.zeros(len(target), bool)
    ok = np.zeros(len(target), bool)
    for _ in range(max_iter):
        act = np.flatnonzero(~done)
        if act.size == 0:
            break
        pos, J = _map_and_jacobian(xyz_e[act], nodes, loc[act])
        resid = target[act] - pos
        conv = np.sqrt((resid ** 2).sum(-1)) < tol[act]
        ok[act[conv]] = done[act[conv]] = True
        go = ~conv
        act, resid, J = act[go], resid[go], J[go]
        if act.size == 0:
            break
        det = np.linalg.det(J)
        good = np.isfinite(det) & (det != 0.0)
        delta = np.zeros_like(resid)
        if good.any():
            delta[good] = np.linalg.solve(J[good], resid[good][..., None])[..., 0]
        step = np.abs(delta).max(-1, keepdims=True)
        delta = np.where(step > 0.5, delta * (0.5 / np.maximum(step, 1e-300)), delta)
        done[act[~good]] = True
        loc[act] = np.clip(loc[act] + delta, -3.0, 3.0)
    return loc, ok


def _locator(mesh: HexMesh):
    """KD-tree of the nodes and the node -> element incidence, kept on the mesh."""
    geo = mesh.__dict__.get("_hex_locator")
    if geo is None:
        from scipy.spatial import cKDTree
        xyz = mesh.xyz_global.detach().cpu().double().numpy()
        ib = mesh.ibool.reshape(mesh.n_elements, -1).cpu().numpy()
        flat = ib.reshape(-1)
        order = np.argsort(flat, kind="stable")
        start = np.searchsorted(flat[order], np.arange(mesh.n_global + 1))
        elem_of = order // ib.shape[1]
        xyz_e = torch.stack([mesh.x_e, mesh.y_e, mesh.z_e], -1).detach().cpu().double().numpy()
        geo = {"tree": cKDTree(xyz), "start": start, "elem_of": elem_of, "xyz_e": xyz_e,
               "nodes": mesh.xi.detach().cpu().double().numpy(), "ib": ib}
        mesh.__dict__["_hex_locator"] = geo
    return geo


def locate_hex_points(mesh: HexMesh, xyz, *, k_nodes: int = 4, max_overshoot: float = 0.05,
                      clamp: float = 1.0):
    """``(elem (P,), loc (P, 3) in (ξ, η, γ), dist (P,))`` of points ``xyz (P, 3)``.

    The candidates are the elements around the ``k_nodes`` nearest mesh nodes; each
    is tried by Newton on its degree-N map from that node's local coordinates, and
    the first (nearest node first) whose reference cube holds the point within
    1e-9 is taken -- else the one with the least overshoot, if below
    ``max_overshoot``. ``loc`` is clamped to ``[-clamp, clamp]``: 1 moves a point
    just outside the mesh onto it, a larger bound extrapolates the element there
    (SPECFEM keeps up to 1.1); ``dist`` is the distance from the point to where
    ``loc`` maps (0 up to rounding when nothing was clamped). The answers are kept on
    the mesh: the same points asked again (a simulation's stations, run after run)
    come back without the search.
    """
    geo = _locator(mesh)
    xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    key = (xyz.tobytes(), int(k_nodes), float(max_overshoot), float(clamp))
    found = mesh.__dict__.setdefault("_hex_located", {})
    if key in found:
        return tuple(a.copy() for a in found[key])
    out = _locate_hex_points(mesh, geo, xyz, k_nodes, max_overshoot, clamp)
    found[key] = tuple(a.copy() for a in out)
    return out


def _locate_hex_points(mesh, geo, xyz, k_nodes, max_overshoot, clamp):
    """The search of :func:`locate_hex_points`."""
    P = len(xyz)
    n = mesh.ngll
    elem = np.full(P, -1, dtype=np.int64)
    loc = np.zeros((P, 3))
    best = np.full(P, np.inf)
    # the nearest nodes can all belong to finer elements next to the one holding the point
    # (a thin layer over a thick one): a point no candidate holds is tried again with more
    for k in (k_nodes, 64, 256):
        todo = np.flatnonzero(best > max_overshoot)
        if todo.size == 0:
            break
        _locate_pass(geo, xyz, todo, min(k, mesh.n_global), n, elem, loc, best)
        if k >= mesh.n_global:
            break
    if (best > max_overshoot).any():
        bad = int(np.flatnonzero(best > max_overshoot)[0])
        raise RuntimeError(f"point {xyz[bad].tolist()} is not inside the mesh "
                           f"(nearest element overshoot {best[bad]:.3g})")
    loc = np.clip(loc, -clamp, clamp)
    pos, _ = _map_and_jacobian(geo["xyz_e"][elem], geo["nodes"], loc)
    return elem, loc, np.sqrt(((pos - xyz) ** 2).sum(-1))


def _locate_pass(geo, xyz, todo, k_nodes, n, elem, loc, best):
    """One pass of :func:`locate_hex_points` over the points ``todo`` with the elements
    around their ``k_nodes`` nearest nodes as candidates (updates in place)."""
    _, near = geo["tree"].query(xyz[todo], k=k_nodes)
    near = np.asarray(near).reshape(len(todo), -1)
    for q, p in enumerate(todo):
        cand = []
        for node in near[q]:
            for e in geo["elem_of"][geo["start"][node]:geo["start"][node + 1]]:
                if e not in cand:
                    cand.append(int(e))
        cand = np.array(cand)
        # start each from its nearest node's local coordinates (the centre if it has none)
        slots = [int(np.flatnonzero(geo["ib"][e] == near[q][0])[0])
                 if (geo["ib"][e] == near[q][0]).any() else n ** 3 // 2 for e in cand]
        kk, j, i = np.unravel_index(np.array(slots), (n, n, n))
        start = np.stack([geo["nodes"][i], geo["nodes"][j], geo["nodes"][kk]], -1)
        got, ok = _newton_gll(geo["xyz_e"][cand], geo["nodes"], np.repeat(xyz[p:p + 1], len(cand), 0),
                              start)
        over = np.where(ok, np.maximum(np.abs(got) - 1.0, 0.0).max(-1), np.inf)
        inside = np.flatnonzero(over <= 1e-9)
        pick = inside[0] if inside.size else int(np.argmin(over))
        if over[pick] < best[p]:
            best[p] = over[pick]
            elem[p], loc[p] = cand[pick], got[pick]


def radial_derivative(mesh: HexMesh, f: torch.Tensor) -> torch.Tensor:
    """``∂f/∂r`` (per metre from the mesh's origin) of a nodal field ``f`` ``(..., E, n, n, n)``,
    by each element's own polynomial: a jump between two elements is not in it. A model carried
    outward by a small ``δr`` is ``m - δr * radial_derivative(mesh, m)`` with every jump left
    where the mesh has it; :meth:`HexMesh.with_nodes` moves the jumps as well."""
    D = mesh.deriv.to(f.dtype).to(f.device)
    df = torch.stack([torch.einsum("il,...kjl->...kji", D, f),
                      torch.einsum("jl,...kli->...kji", D, f),
                      torch.einsum("kl,...lji->...kji", D, f)], -1)          # d/dξ, d/dη, d/dγ
    x = torch.stack([mesh.x_e, mesh.y_e, mesh.z_e], -1)
    rh = x / torch.sqrt((x * x).sum(-1, keepdim=True)).clamp_min(1.0)
    return torch.einsum("...m,...md,...d->...", df, mesh.inv_J.to(f.dtype).to(f.device),
                        rh.to(f.dtype).to(f.device))


def differentiable_local(mesh: HexMesh, elem, loc, x):
    """The local coordinates ``loc (P, 3)`` of the points ``x (P, 3)`` (a float64 CPU tensor,
    located in ``elem (P,)``) as a tensor with their derivatives: the values are ``loc``, and
    ``dξ = J⁻¹ (dx − dX(ξ))``, the inverse of the element map ``X``'s Jacobian, ``dX`` the
    motion of the map at fixed ``ξ`` when the mesh's nodes carry a gradient."""
    loc = np.asarray(loc, dtype=np.float64).reshape(-1, 3)
    inv = torch.as_tensor(np.linalg.inv(element_jacobian_at(mesh, elem, loc)))   # [p, m, d]
    dx = x - x.detach()
    if mesh.x_e.requires_grad:
        nodes = _locator(mesh)["nodes"]
        hx, he, hg = (torch.as_tensor(lagrange_np(nodes, loc[:, c])[0]) for c in range(3))
        X = torch.einsum("pk,pj,pi,pkjid->pd", hg, he, hx, element_nodes(mesh, elem))
        dx = dx - (X - X.detach())
    return torch.as_tensor(loc) + torch.einsum("pmd,pd->pm", inv, dx)


def element_nodes(mesh: HexMesh, elem):
    """``(P, n, n, n, 3)`` float64 CPU node positions of the elements ``elem``, with autograd's
    graph when the mesh's nodes have one."""
    e = torch.as_tensor(np.asarray(elem), device=mesh.x_e.device)
    return torch.stack([mesh.x_e[e], mesh.y_e[e], mesh.z_e[e]], -1).cpu().double()


def element_jacobian_at(mesh: HexMesh, elem, loc):
    """``J[p, d, m] = ∂x_d/∂ξ_m`` ``(P, 3, 3)`` of the degree-N map at ``loc (P, 3)``."""
    geo = _locator(mesh)
    return _map_and_jacobian(geo["xyz_e"][np.asarray(elem)], geo["nodes"],
                             np.asarray(loc, dtype=np.float64).reshape(-1, 3))[1]
