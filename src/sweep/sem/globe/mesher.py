"""A cubed-sphere mesh of the whole Earth: six chunks of an equiangular cubed
sphere around a central cube, every PREM discontinuity an element boundary.

Without doubling the lateral element size shrinks with depth like the radius, so
a mesh is much larger than SPECFEM's at the same ``nex`` (and finer at depth).
``doubling`` halves the lateral resolution at given radii on the way down, as
SPECFEM does three times (:data:`SPECFEM_DOUBLINGS`): the element layer under such
a radius is a conforming 2:1 transition, tiled over the chunk by a template of
28 hexahedra per 2 x 2 coarse cells (4 x 4 fine faces on its top). Each side face
of the template carries the same quadrilateral pattern (2 fine edges over 1
coarse edge), symmetric about its middle, so templates meet each other, and the
chunks meet at their edges whatever their orientation.

Element geometry is Q2: the control nodes lie on the spheres (or the cube), the
GLL nodes come from the 27-node map, as in SPECFEM. Chunk ``c`` maps
``(α, β) ∈ [−π/4, π/4]²`` to the direction ``normalize(n_c + tan α t1_c + tan β t2_c)``
(``t1_c × t2_c = n_c``); the central cube of half side ``a`` has its nodes at
``a (tan α_i, tan α_j, tan α_k)``, so its faces carry the chunks' ``(α, β)`` grid, and
``n_transition`` element layers blend each cube face into the sphere of radius
``RICB`` (or the innermost radius given).
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import torch

from ..mesh.hexn import HexMesh, hex_mesh_from_control_nodes
from .constants import (EARTH_R, R80, R220, R400, R600, R670, R771, RCMB, RICB,
                        R_MIDDLE_CRUST, R_MOHO, R_TOP_DDOUBLEPRIME)

#: radii every layer must meet (m), centre outwards
PREM_DISCONTINUITIES = (RICB, RCMB, R_TOP_DDOUBLEPRIME, R771, R670, R600, R400, R220, R80,
                        R_MOHO, R_MIDDLE_CRUST, EARTH_R)

#: the crust and upper-mantle element faces of SPECFEM's global meshes of models with a 3-D crust
#: (``CASE_3D`` and ``CRUSTAL``, not ``HONOR_1D_SPHERICAL_MOHO``; get_model_parameters.F90): its
#: fictitious Moho ``RMOHO_FICTITIOUS_IN_MESHER = (R80 + R) / 2`` moved up by its
#: ``RMOHO_STRETCH_ADJUSTMENT`` (5 km), 35 km deep, and its 80-km face moved down by its
#: ``R80_STRETCH_ADJUSTMENT`` (-40 km), 120 km deep. A mesh with these faces in place of PREM's
#: Moho and 80 km ones (``honor_moho=False``) puts its crust elements where SPECFEM's are, and
#: :class:`~sweep.sem.globe.shape.MohoStretching` ``(mesh_moho=SPECFEM_RMOHO_FICTITIOUS)`` moves
#: them as SPECFEM does.
SPECFEM_RMOHO_FICTITIOUS = 0.5 * (R80 + EARTH_R) + 5e3
SPECFEM_R80_FICTITIOUS = R80 - 40e3


def specfem_crust_faces(ner: int = 2, *, top: float = EARTH_R, bottom: float = SPECFEM_RMOHO_FICTITIOUS,
                        max_ratio: float = 0.75, step: float = 1e-3):
    """The radii (m, top down, ``ner + 1`` of them) of the crust element faces of SPECFEM's global
    mesh of a 3-D crust model, the surface to its fictitious Moho in ``ner`` element layers
    (``NER_CRUST``, which SPECFEM makes at least 2 for these models) whose thicknesses grow
    linearly downwards: as fractions of the crust, ``1/ner + k·step·(i − (ner−1)/2)`` for
    layer ``i`` (0 at the top), with ``k`` the smallest integer that brings the ratio of the
    top layer's thickness to the bottom one's to ``max_ratio`` or under (SPECFEM's
    ``MAX_RATIO_CRUST_STRETCHING``, 0.75 for the Earth, and its step 0.001). ``ner = 2`` puts the
    face at 14.9975 km depth, SPECFEM's ``RMIDDLE_CRUST`` for these models (the radius the Moho
    stretching's shallow branch moves, :class:`~sweep.sem.globe.shape.MohoStretching`
    ``middle_crust``)."""
    if ner < 2:
        raise ValueError("ner >= 2")
    half = 0.5 * (ner - 1)
    ratio = lambda k: (1.0 / ner - k * step * half) / (1.0 / ner + k * step * half)
    k = max(0, math.ceil((1.0 - max_ratio) / ((1.0 + max_ratio) * ner * step * half)) - 1)
    while ratio(k) > max_ratio:
        k += 1
    frac = 1.0 / ner + k * step * (np.arange(ner) - half)
    below = np.concatenate([np.cumsum(frac[::-1])[::-1], [0.0]])     # crust fraction under face i
    return [top] + [bottom + (top - bottom) * f for f in below[1:-1]] + [bottom]


#: SPECFEM's crust faces with ``NER_CRUST = 2`` (its global meshes of 3-D crust models up to NEX 80 at least)
SPECFEM_RMIDDLE_CRUST_FICTITIOUS = specfem_crust_faces(2)[1]

#: SPECFEM3D_GLOBE's doublings of its global mesh (m): under the Moho, 1650 km deep
#: and 3860 km deep (in the outer core); with all three ``nex`` must be a multiple of 16
SPECFEM_DOUBLINGS = (R_MOHO, EARTH_R - 1650e3, EARTH_R - 3860e3)

#: the six chunks as (n, t1, t2) with t1 x t2 = n (right-handed elements)
_CHUNKS = (((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
           ((0, 1, 0), (0, 0, 1), (1, 0, 0)), ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
           ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (0, 1, 0), (1, 0, 0)))

#: hexahedron corners (u, v, w), corner index u + 2 v + 4 w
_CORNERS = np.array([(u, v, w) for w in (0, 1) for v in (0, 1) for u in (0, 1)])


def doubling_template(hp: float = 0.38, hm: float = 0.34, hi1: float = 0.70,
                      hi2: float = 0.68, hi3: float = 0.65, z1: float = 0.30,
                      z2: float = 0.32):
    """``(nodes (58, 3), hexes (28, 8))``: the 2:1 doubling template over
    ``[0, 2]² × [0, 1]`` in ``(ξ, η, r)`` -- 2 x 2 coarse cells of side 1 on the
    bottom (``r = 0``), 4 x 4 fine faces on the top (``r = 1``); corners in the
    order ``u + 2 v + 4 w``, every hexahedron right-handed. The connectivity is that
    of SPECFEM3D_GLOBE's one-layer doubling brick (with ξ and η exchanged); the
    construction, node order and heights are sweep's own.

    Construction: a surface ``S`` of 5 x 5 nodes under the fine top carries the 16
    fine hexahedra; on each side face it runs ``0, hp, hm, hp, 0`` high, down to the
    bottom corners, so each side face is the 2-D pattern of 6 quadrilaterals (the
    two fine elements at each end reach the bottom corner, two trapezoids sit on
    the coarse edges). Under ``S``: four hexahedra on the coarse faces up to a 3 x 3
    grid ``M`` (its outer columns are the ``S`` nodes on the faces ``ξ = 0, 2``, the
    middle ones at heights ``z1, z2, z1``), four between ``M`` and the central
    ``S`` quads (whose side faces take the ``S`` quads next to ``ξ = 0, 2``), and
    one under each pair of ``S`` quads at the ends of the faces ``η = 0, 2``. The
    defaults (heights in units of the template) maximise the least scaled Jacobian
    (0.48) with no edge shorter than 0.3."""
    nodes, index, hexes = [], {}, []
    side = (0.0, hp, hm, hp, 0.0)

    def node(key, xyz):
        if key not in index:
            index[key] = len(nodes)
            nodes.append(xyz)
        return index[key]

    def h_s(a, b):
        if a in (0, 4):
            return side[b]
        if b in (0, 4):
            return side[a]
        if (a, b) == (2, 2):
            return hi3
        return hi1 if a % 2 and b % 2 else hi2

    def S(a, b):
        return node(("S", a, b), (a / 2, b / 2, h_s(a, b)))

    def top(a, b):
        return node(("T", a, b), (a / 2, b / 2, 1.0))

    def bot(c, d):
        if c in (0, 2) and d in (0, 2):
            return S(2 * c, 2 * d)                     # the bottom corners are S's
        return node(("B", c, d), (float(c), float(d), 0.0))

    def M(k, l):
        if k in (0, 2):
            return S(2 * k, l + 1)
        return node(("M", l), (1.0, 0.5 + 0.5 * l, z2 if l == 1 else z1))

    def hexa(c):
        hexes.append([c[tuple(k)] for k in _CORNERS])

    for a in range(1, 5):                              # fine hexahedra under the top
        for b in range(1, 5):
            hexa({(0, 0, 0): S(a - 1, b - 1), (1, 0, 0): S(a, b - 1), (0, 1, 0): S(a - 1, b),
                  (1, 1, 0): S(a, b), (0, 0, 1): top(a - 1, b - 1), (1, 0, 1): top(a, b - 1),
                  (0, 1, 1): top(a - 1, b), (1, 1, 1): top(a, b)})
    for k in (0, 1):
        for l in (0, 1):                               # coarse faces to M, M to S
            hexa({(0, 0, 0): bot(k, l), (1, 0, 0): bot(k + 1, l), (0, 1, 0): bot(k, l + 1),
                  (1, 1, 0): bot(k + 1, l + 1), (0, 0, 1): M(k, l), (1, 0, 1): M(k + 1, l),
                  (0, 1, 1): M(k, l + 1), (1, 1, 1): M(k + 1, l + 1)})
            hexa({(0, 0, 0): M(k, l), (1, 0, 0): M(k + 1, l), (0, 1, 0): M(k, l + 1),
                  (1, 1, 0): M(k + 1, l + 1), (0, 0, 1): S(1 + k, 1 + l),
                  (1, 0, 1): S(2 + k, 1 + l), (0, 1, 1): S(1 + k, 2 + l),
                  (1, 1, 1): S(2 + k, 2 + l)})
    for mx in (0, 1):                                  # the ends of the faces eta = 0, 2
        for my in (0, 1):
            fa = (lambda a: 4 - a) if mx else (lambda a: a)
            fb = (lambda b: 4 - b) if my else (lambda b: b)
            s = lambda a, b: S(fa(a), fb(b))
            hexa({(0, 0, 0): s(0, 0), (0, 0, 1): bot(fa(2) // 2, fb(0) // 2), (0, 1, 1): s(2, 0),
                  (0, 1, 0): s(1, 0), (1, 1, 0): s(1, 1), (1, 1, 1): s(2, 1),
                  (1, 0, 0): s(0, 1), (1, 0, 1): M(1, fb(1) - 1)})
    nodes = np.array(nodes, dtype=np.float64)
    hexes = np.array(hexes, dtype=np.int64)
    for e in range(len(hexes)):                        # right-handed: mirror u if needed
        if _trilinear_det(nodes[hexes[e]]) < 0:
            hexes[e] = hexes[e][[1, 0, 3, 2, 5, 4, 7, 6]]
    return nodes, hexes


def _trilinear_det(X):
    """det of the trilinear map of the corners ``X (8, 3)`` at the centre."""
    s = np.where(_CORNERS == 1, 1.0, -1.0) * 0.25      # d/du, d/dv, d/dw weights at the centre
    return float(np.linalg.det(X.T @ s))


def _trilinear(X, uvw):
    """Points of the trilinear map of the corners ``X (..., 8, 3)`` at ``uvw (P, 3)``:
    ``(..., P, 3)``."""
    f = np.where(_CORNERS[None] == 1, uvw[:, None], 1.0 - uvw[:, None]).prod(-1)   # (P, 8)
    return np.einsum("pk,...kd->...pd", f, X)


def radial_layers(nex: int, radii=PREM_DISCONTINUITIES, *, aspect: float = 1.0,
                  doubling=()):
    """The layer radii (m) from ``radii[0]`` up: each interval between two given radii
    (and the ``doubling`` radii) is split into layers about as thick as the lateral
    element size there (``aspect`` times ``r π / (2 nex')``, ``nex' = nex / 2^d`` under
    ``d`` doublings), at least one."""
    dbl = sorted(float(r) for r in doubling)
    cuts = sorted(set(float(r) for r in radii) | set(dbl))
    out = [cuts[0]]
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        d = sum(r >= hi - 1.0 for r in dbl)
        lateral = 0.5 * (lo + hi) * math.pi / (2 * (nex / 2 ** d)) * aspect
        n = max(1, int(round((hi - lo) / lateral)))
        out += list(np.linspace(lo, hi, n + 1)[1:])
    return np.array(out)


def cubed_sphere_mesh(nex: int, *, layers=None, doubling=(), cube_half_side: float | None = None,
                      n_transition: int | None = None, n_order: int = 4,
                      dtype: torch.dtype = torch.float64, device="cpu", shape=None,
                      honor_moho: bool = True):
    """``(mesh, region)``: a whole-Earth :class:`HexMesh` with ``nex`` elements along a
    chunk side at the surface, and each element's region -- 1 crust and mantle,
    2 outer core, 3 inner core (SPECFEM's codes; ``region == 2`` is the fluid).

    ``doubling`` -- radii (m) under which the lateral resolution halves: the element
    layer under each is a 2:1 transition (:func:`doubling_template`), so ``nex``
    must be a multiple of ``2^(k+1)`` for ``k`` doublings; :data:`SPECFEM_DOUBLINGS`
    are SPECFEM's three. ``layers`` -- the shell radii (m) from the inner-core
    sphere up (default :func:`radial_layers` through every PREM discontinuity and
    the doubling radii; given, it must contain the doubling radii).
    ``cube_half_side`` defaults to half the innermost radius, ``n_transition`` (cube
    to sphere layers) to keep those elements about as thick as wide. ``shape`` -- an
    :class:`~sweep.sem.globe.shape.EarthShape` the mesh carries (``labels['earth_shape']``:
    sources, stations and gravity read it): the GLL nodes are moved onto it (internal
    and surface topography, then ellipticity, as SPECFEM's mesher) and the metric
    recomputed; the mesh keeps the spherical radii and PREM layers (``labels['r_ref']``,
    ``labels['prem_layer']``, each element's anchors' mean radius) for evaluating 1-D
    and 3-D models where SPECFEM does, before the stretching -- so an internal
    topography (the 410/650 km one of the s362ani family) moves the model's
    discontinuities with the element faces. A Moho stretching (``shape.moho``) is the
    exception, as in SPECFEM: ``labels['r_ref']`` is the radius after it (the crust and
    upper-mantle nodes it moves; the spherical radius elsewhere), and
    ``labels['elem_in_crust']``, ``labels['elem_in_mantle']`` are SPECFEM's element flags
    (:class:`~sweep.sem.globe.shape.MohoStretching`). The layers may leave out PREM's
    15 km discontinuity (one crust element layer from the Moho up, as SPECFEM meshes
    models with ``ONE_CRUST``): PREM on such a mesh needs ``one_crust=True``.
    ``honor_moho=False``: the layers need not meet PREM's Moho and 80 km radii -- SPECFEM's
    meshes of models with a 3-D crust put their faces at :data:`SPECFEM_RMOHO_FICTITIOUS`
    and :data:`SPECFEM_R80_FICTITIOUS` instead (``labels['honors_moho']``); the crust and
    upper-mantle elements may then span PREM's Moho and 80 km depth, and a model is
    evaluated there as SPECFEM evaluates it on such a mesh, each node's radius kept inside its
    element's mesh layer (``labels['layer_bounds']``, ``(E, 2)``: the bottom and top radius
    of each element's layer, before any stretching; 0 and the innermost radius for the
    central cube and its transition), not inside a PREM layer.
    """
    if nex < 1:
        raise ValueError("nex >= 1")
    dbl = sorted((float(r) for r in doubling), reverse=True)
    if dbl and nex % 2 ** (len(dbl) + 1):
        raise ValueError(f"nex must be a multiple of {2 ** (len(dbl) + 1)} for {len(dbl)} doublings")
    layers = (radial_layers(nex, doubling=dbl) if layers is None
              else np.asarray(layers, dtype=np.float64))
    for r in dbl:
        if not np.isclose(layers, r, rtol=0, atol=1.0).any() or r <= layers[0] + 1.0:
            raise ValueError(f"doubling radius {r} m must be a layer radius above the innermost")
    if honor_moho:
        for r in (R_MOHO, R80):
            if layers[0] < r < layers[-1] and not np.isclose(layers, r, rtol=0, atol=1.0).any():
                raise ValueError(f"the layers miss PREM's {(EARTH_R - r) / 1e3:g} km face "
                                 "(honor_moho=False: a mesh of a 3-D crust model)")
    r1 = float(layers[0])
    nex_b = nex >> len(dbl)                            # elements along a side at the bottom
    a = 0.5 * r1 if cube_half_side is None else float(cube_half_side)
    if not 0 < a * math.sqrt(3) < r1:
        raise ValueError("the central cube must fit inside the innermost sphere")
    if n_transition is None:
        n_transition = max(1, int(round((r1 - a) / (r1 * math.pi / (2 * nex_b)))))
    ctrl, region, bounds = [], [], []
    tq = np.linspace(0.0, 1.0, 3)
    uvw = np.stack(np.meshgrid(tq, tq, tq, indexing="ij"), -1)[..., ::-1].reshape(-1, 3)  # [w, v, u]
    tpl_nodes, tpl_hexes = doubling_template()
    tpl_ctrl = _trilinear(tpl_nodes[tpl_hexes], uvw)   # (28, 27, 3) in (xi, eta, r)

    def pack(P, ne, nr, reg, lohi):
        """Element control nodes from a control grid P[(2nr+1), (2ne+1), (2ne+1), 3]
        indexed [r, β, α]: (E, 3, 3, 3, 3) as [k(γ=r), j(η=β), i(ξ=α)]."""
        for kr in range(nr):
            for jb in range(ne):
                for ia in range(ne):
                    ctrl.append(P[2 * kr:2 * kr + 3, 2 * jb:2 * jb + 3, 2 * ia:2 * ia + 3])
                    region.append(reg)
                    bounds.append(lohi)

    def grid(ne):
        return np.tan(np.linspace(-math.pi / 4, math.pi / 4, 2 * ne + 1))

    # the central cube: [k, j, i] = (z, y, x)
    t = grid(nex_b)
    Z, Y, X = np.meshgrid(a * t, a * t, a * t, indexing="ij")
    cube = np.stack([X, Y, Z], -1)
    for kz in range(nex_b):
        for jy in range(nex_b):
            for ix in range(nex_b):
                ctrl.append(cube[2 * kz:2 * kz + 3, 2 * jy:2 * jy + 3, 2 * ix:2 * ix + 3])
                region.append(3)
                bounds.append((0.0, r1))
    s_tr = np.linspace(0.0, 1.0, 2 * n_transition + 1)
    for n, t1, t2 in _CHUNKS:
        n, t1, t2 = (np.asarray(v, dtype=np.float64) for v in (n, t1, t2))

        def directions(ne):
            t = grid(ne)
            B, A = np.meshgrid(t, t, indexing="ij")    # [β, α]
            face = n + A[..., None] * t1 + B[..., None] * t2
            return face, face / np.linalg.norm(face, axis=-1, keepdims=True)

        # transition: cube face (s=0) to the sphere r1 (s=1)
        face, d = directions(nex_b)
        P = (1 - s_tr)[:, None, None, None] * (a * face)[None] + s_tr[:, None, None, None] * (r1 * d)[None]
        pack(P, nex_b, n_transition, 3, (0.0, r1))
        # the shells, control layers at the radii and their midpoints
        for lo, hi in zip(layers[:-1], layers[1:]):
            reg = 3 if hi <= RICB + 1.0 else (2 if hi <= RCMB + 1.0 else 1)
            ne = nex >> sum(r >= hi - 1.0 for r in dbl)
            if any(abs(r - hi) <= 1.0 for r in dbl):   # a 2:1 transition, ne coarse cells
                dalpha = (math.pi / 2) / ne
                for q in range(ne // 2):
                    for p in range(ne // 2):
                        al = -math.pi / 4 + (2 * p + tpl_ctrl[..., 0]) * dalpha
                        be = -math.pi / 4 + (2 * q + tpl_ctrl[..., 1]) * dalpha
                        rr = lo + tpl_ctrl[..., 2] * (hi - lo)
                        v = n + np.tan(al)[..., None] * t1 + np.tan(be)[..., None] * t2
                        xyz = rr[..., None] * v / np.linalg.norm(v, axis=-1, keepdims=True)
                        ctrl.extend(xyz.reshape(-1, 3, 3, 3, 3))
                        region.extend([reg] * len(xyz))
                        bounds.extend([(lo, hi)] * len(xyz))
                continue
            _, d = directions(ne)
            rr = np.array([lo, 0.5 * (lo + hi), hi])
            pack(rr[:, None, None, None] * d[None], ne, 1, reg, (lo, hi))
    control = np.stack(ctrl)
    mesh = hex_mesh_from_control_nodes(control, n_order=n_order, tol=1e-6 * EARTH_R,
                                       dtype=dtype, device=device)
    region = np.asarray(region)
    mesh.labels["region"] = region
    mesh.labels["layer_bounds"] = np.asarray(bounds, dtype=np.float64)
    mesh.labels["honors_moho"] = bool(honor_moho)
    if shape is not None and shape.spherical:
        mesh.labels["earth_shape"] = shape        # its one_crust, for gravity
    elif shape is not None:
        from ..mesh.hexn import hex_mesh_from_nodes
        from .prem import layer_of_elements
        from .shape import stretch_points
        # one_crust: a crust element may span 15 km depth (whether PREM's two crust layers
        # may be evaluated on the mesh is checked where they are, prem_on_mesh)
        layer = layer_of_elements(mesh, one_crust=True)
        xyz = torch.stack([mesh.x_global, mesh.y_global, mesh.z_global], -1).detach().cpu().double().numpy()
        ibool = mesh.ibool.cpu().numpy()
        labels = dict(mesh.labels, earth_shape=shape, prem_layer=layer)
        if shape.moho is None:
            r_ref = torch.sqrt(mesh.x_e ** 2 + mesh.y_e ** 2 + mesh.z_e ** 2).detach().cpu().double().numpy()
        else:                                     # the models are read after the Moho stretching
            if not np.isclose(layers, shape.moho.mesh_moho, rtol=0, atol=1.0).any():
                raise ValueError(f"the Moho stretching moves the face at {shape.moho.mesh_moho} m, "
                                 "which is not a layer radius of the mesh")
            if n_order % 2:
                raise ValueError("the Moho stretching flags elements by their 27 anchors: n_order must be even")
            xyz, flags = _moho_stretch(xyz, ibool, n_order, region, layer, shape.moho)
            labels.update(flags)
            shape_rest = dataclasses.replace(shape, moho=None)
            xe = torch.as_tensor(xyz)[torch.as_tensor(ibool)]
            r_ref = torch.sqrt(xe[..., 0] ** 2 + xe[..., 1] ** 2 + xe[..., 2] ** 2).numpy()
        labels["r_ref"] = r_ref
        mesh = hex_mesh_from_nodes(ibool, stretch_points(xyz, shape if shape.moho is None else shape_rest),
                                   n_order=n_order, dtype=dtype, device=device, labels=labels)
    return mesh, region


def _moho_stretch(xyz, ibool, n_order, region, layer, moho):
    """``(xyz, flags)``: the global nodes ``(N, 3)`` moved by the Moho stretching as SPECFEM
    moves them -- its 27 anchors (GLL nodes 0, n/2, n: the Q2 control nodes) moved, the
    other nodes by the Q2 interpolation of the anchors' displacements (a node whose anchors
    do not move keeps its bits) -- and SPECFEM's element flags
    ``dict(elem_in_crust, elem_in_mantle)`` ``(E,)`` from the moved anchors and the clamped
    Moho above them."""
    from ..basis.hex27 import evaluate_hex27_map
    from ..basis.gll import gll_nodes_weights
    from .prem import LAYER_INDEX
    from .shape import stretch_moho
    a = [0, n_order // 2, n_order]
    E = ibool.shape[0]
    n = n_order + 1
    ib = ibool.reshape(E, n, n, n)
    anc = ib[:, a][:, :, a][:, :, :, a]                     # (E, 3, 3, 3): [k, j, i] as the control nodes
    u, inv = np.unique(anc, return_inverse=True)
    inv = inv.reshape(anc.shape)
    moved, r_moho = stretch_moho(xyz[u], moho)
    delta = moved - xyz[u]
    sel = np.flatnonzero((delta[inv] != 0.0).any(-1).reshape(E, -1).any(1))
    out = xyz.copy()
    if sel.size:
        xi, _ = gll_nodes_weights(n_order, dtype=torch.float64)
        for c in range(0, sel.size, 65536):
            s_ = sel[c:c + 65536]
            d_e = evaluate_hex27_map(torch.as_tensor(delta[inv[s_]]), xi, xi, xi).numpy()
            out[ib[s_]] = xyz[ib[s_]] + d_e
    ra = np.sqrt((moved[inv] ** 2).sum(-1)).reshape(E, 27)
    rm = r_moho[inv].reshape(E, 27)
    cm = np.asarray(region) == 1
    above = cm & np.isin(layer, [LAYER_INDEX[k] for k in ("lvz_220_80", "lid_80_moho",
                                                         "lower_crust", "upper_crust")])
    if np.isnan(rm[above]).any():
        raise ValueError("an element above the Moho stretching's bottom reaches under it")
    with np.errstate(invalid="ignore"):
        in_crust = above & (ra >= 0.9999 * rm).all(1)
        in_mantle = cm & (~above | (ra <= 1.0001 * rm).all(1))
    return out, {"elem_in_crust": in_crust, "elem_in_mantle": in_mantle}


def time_step(mesh: HexMesh, vp, *, courant: float = 0.4) -> float:
    """A stable step for ``mesh`` with P speed ``vp`` (``(E, n, n, n)`` or a number):
    ``courant`` times the smallest ``Δx / vp`` over the GLL node pairs adjacent along
    an element axis. 0.4 is on the safe side of the explicit leapfrog's limit for
    degree 4 (SPECFEM's estimate takes about 0.4-0.5 of the same ratio)."""
    X = torch.stack([mesh.x_e, mesh.y_e, mesh.z_e], -1)
    d = [torch.linalg.vector_norm(X.diff(dim=a), dim=-1) for a in (1, 2, 3)]
    vp = torch.as_tensor(vp, dtype=X.dtype, device=X.device)
    ratios = []
    for a, dd in zip((1, 2, 3), d):
        v = vp if vp.dim() == 0 else torch.maximum(vp.narrow(a, 0, vp.shape[a] - 1),
                                                   vp.narrow(a, 1, vp.shape[a] - 1))
        ratios.append(float((dd / v).min()))
    return courant * min(ratios)
