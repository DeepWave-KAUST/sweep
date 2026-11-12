"""A cubed-sphere mesh of the whole Earth: six chunks of an equiangular cubed
sphere around a central cube, every PREM discontinuity an element boundary.

This first version has no mesh doubling: the lateral element size shrinks with
depth like the radius (SPECFEM halves the lateral resolution twice on the way
down), so a mesh is larger than SPECFEM's at the same ``nex`` and its time step
is set by the crust either way. Element geometry is Q2: the control nodes lie on
the spheres (or the cube), the GLL nodes come from the 27-node map, as in SPECFEM.

Chunk ``c`` maps ``(α, β) ∈ [−π/4, π/4]²`` to the direction
``normalize(n_c + tan α t1_c + tan β t2_c)`` (``t1_c × t2_c = n_c``); the central cube
of half side ``a`` has its nodes at ``a (tan α_i, tan α_j, tan α_k)``, so its faces
carry the chunks' ``(α, β)`` grid, and ``n_transition`` element layers blend each
cube face into the sphere of radius ``RICB`` (or the innermost radius given).
"""

from __future__ import annotations

import math

import numpy as np
import torch

from ..mesh.hexn import HexMesh, hex_mesh_from_control_nodes
from .constants import (EARTH_R, R80, R220, R400, R600, R670, R771, RCMB, RICB,
                        R_MIDDLE_CRUST, R_MOHO, R_TOP_DDOUBLEPRIME)

#: radii every layer must meet (m), centre outwards
PREM_DISCONTINUITIES = (RICB, RCMB, R_TOP_DDOUBLEPRIME, R771, R670, R600, R400, R220, R80,
                        R_MOHO, R_MIDDLE_CRUST, EARTH_R)

#: the six chunks as (n, t1, t2) with t1 x t2 = n (right-handed elements)
_CHUNKS = (((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
           ((0, 1, 0), (0, 0, 1), (1, 0, 0)), ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
           ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (0, 1, 0), (1, 0, 0)))


def radial_layers(nex: int, radii=PREM_DISCONTINUITIES, *, aspect: float = 1.0):
    """The layer radii (m) from ``radii[0]`` up: each interval between two given radii
    is split into layers about as thick as the lateral element size there
    (``aspect`` times ``r π / (2 nex)``), at least one."""
    out = [float(radii[0])]
    for lo, hi in zip(radii[:-1], radii[1:]):
        lateral = 0.5 * (lo + hi) * math.pi / (2 * nex) * aspect
        n = max(1, int(round((hi - lo) / lateral)))
        out += list(np.linspace(lo, hi, n + 1)[1:])
    return np.array(out)


def cubed_sphere_mesh(nex: int, *, layers=None, cube_half_side: float | None = None,
                      n_transition: int | None = None, n_order: int = 4,
                      dtype: torch.dtype = torch.float64, device="cpu", shape=None):
    """``(mesh, region)``: a whole-Earth :class:`HexMesh` with ``nex`` elements along a
    chunk side, and each element's region -- 1 crust and mantle, 2 outer core,
    3 inner core (SPECFEM's codes; ``region == 2`` is the fluid).

    ``layers`` -- the shell radii (m) from the inner-core sphere up (default
    :func:`radial_layers` through every PREM discontinuity). ``cube_half_side``
    defaults to half the innermost radius, ``n_transition`` (cube to sphere
    layers) to keep those elements about as thick as wide. ``shape`` -- an
    :class:`~sweep.sem.globe.shape.EarthShape`: the GLL nodes are moved onto it
    (topography, then ellipticity, as SPECFEM's mesher) and the metric recomputed;
    the mesh keeps the spherical radii and PREM layers (``labels['r_ref']``,
    ``labels['prem_layer']``) for evaluating 1-D models where SPECFEM does, before
    the stretching.
    """
    if nex < 1:
        raise ValueError("nex >= 1")
    layers = radial_layers(nex) if layers is None else np.asarray(layers, dtype=np.float64)
    r1 = float(layers[0])
    a = 0.5 * r1 if cube_half_side is None else float(cube_half_side)
    if not 0 < a * math.sqrt(3) < r1:
        raise ValueError("the central cube must fit inside the innermost sphere")
    if n_transition is None:
        n_transition = max(1, int(round((r1 - a) / (r1 * math.pi / (2 * nex)))))
    nc = 2 * nex + 1                                   # control nodes along a side
    t = np.tan(np.linspace(-math.pi / 4, math.pi / 4, nc))       # tan of the angles
    ctrl, region = [], []

    def pack(P, ne, nr, reg):
        """Element control nodes from a control grid P[(2nr+1), (2ne+1), (2ne+1), 3]
        indexed [r, β, α]: (E, 3, 3, 3, 3) as [k(γ=r), j(η=β), i(ξ=α)]."""
        for kr in range(nr):
            for jb in range(ne):
                for ia in range(ne):
                    ctrl.append(P[2 * kr:2 * kr + 3, 2 * jb:2 * jb + 3, 2 * ia:2 * ia + 3])
                    region.append(reg)

    # the central cube: [k, j, i] = (z, y, x)
    Z, Y, X = np.meshgrid(a * t, a * t, a * t, indexing="ij")
    cube = np.stack([X, Y, Z], -1)
    for kz in range(nex):
        for jy in range(nex):
            for ix in range(nex):
                ctrl.append(cube[2 * kz:2 * kz + 3, 2 * jy:2 * jy + 3, 2 * ix:2 * ix + 3])
                region.append(3)
    # the six chunks
    B, A = np.meshgrid(t, t, indexing="ij")                      # [β, α]
    s_tr = np.linspace(0.0, 1.0, 2 * n_transition + 1)
    for n, t1, t2 in _CHUNKS:
        n, t1, t2 = (np.asarray(v, dtype=np.float64) for v in (n, t1, t2))
        face = n + A[..., None] * t1 + B[..., None] * t2         # (nc, nc, 3) on the unit cube
        d = face / np.linalg.norm(face, axis=-1, keepdims=True)
        # transition: cube face (s=0) to the sphere r1 (s=1)
        P = (1 - s_tr)[:, None, None, None] * (a * face)[None] + s_tr[:, None, None, None] * (r1 * d)[None]
        pack(P, nex, n_transition, 3)
        # the shells, control layers at the radii and their midpoints
        for lo, hi in zip(layers[:-1], layers[1:]):
            rr = np.array([lo, 0.5 * (lo + hi), hi])
            P = rr[:, None, None, None] * d[None]
            reg = 3 if hi <= RICB + 1.0 else (2 if hi <= RCMB + 1.0 else 1)
            pack(P, nex, 1, reg)
    control = np.stack(ctrl)
    mesh = hex_mesh_from_control_nodes(control, n_order=n_order, tol=1e-6 * EARTH_R,
                                       dtype=dtype, device=device)
    region = np.asarray(region)
    mesh.labels["region"] = region
    if shape is not None and not shape.spherical:
        from ..mesh.hexn import hex_mesh_from_nodes
        from .prem import layer_of_elements
        from .shape import stretch_points
        layer = layer_of_elements(mesh)
        r_ref = torch.sqrt(mesh.x_e ** 2 + mesh.y_e ** 2 + mesh.z_e ** 2).detach().cpu().double().numpy()
        xyz = torch.stack([mesh.x_global, mesh.y_global, mesh.z_global], -1).detach().cpu().double().numpy()
        labels = dict(mesh.labels, earth_shape=shape, prem_layer=layer, r_ref=r_ref)
        mesh = hex_mesh_from_nodes(mesh.ibool.cpu().numpy(), stretch_points(xyz, shape),
                                   n_order=n_order, dtype=dtype, device=device, labels=labels)
    return mesh, region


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
