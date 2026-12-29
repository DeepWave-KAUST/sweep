"""The ocean load of SPECFEM3D_GLOBE (``OCEANS``): the oceans are not meshed; their
water rides on the surface nodes as extra mass that moves with the normal motion only.

At a surface node with mass ``M``, water mass ``m_w`` and unit normal ``n`` the solid's
acceleration keeps its tangential part and takes the normal part with the larger mass
(``compute_coupling_ocean``, after the Coriolis term):

    a ← a + (1/(M + m_w) − 1/M) (M a·n) n

The water per node is ``Σ w_a w_b |J_2D| ρ_w h`` over the surface faces holding it,
``ρ_w = 1020 kg/m³``, ``h`` the depth of the ocean there from the topography grid (no
water where it is less than 50 m deep), or PREM's 3 km everywhere without topography
(``create_mass_matrices_ocean_load``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from .constants import EARTH_R

RHO_OCEANS = 1020.0                       # kg/m^3 (PREM_RHO_OCEANS)
THICKNESS_OCEANS_PREM = 3000.0            # m, the water everywhere without topography
MINIMUM_THICKNESS_3D_OCEANS = 50.0        # m, shallower water is ignored


@dataclass
class GlobeOcean:
    """The ocean load on nodes of the full mesh: ``nodes (P,)``, unit ``normal (P, 3)``
    and the ``water (P,)`` mass (kg) each carries: area times ``ρ_w h``. Tensors like the
    model's: with a ``water`` that requires grad a record is differentiable in it (the depth's
    gradient is ``water.grad * water / h``)."""
    nodes: torch.Tensor
    normal: torch.Tensor
    water: torch.Tensor


def surface_faces(mesh):
    """``(elem, m, s)`` of the mesh's boundary faces (the faces no other element shares):
    on a whole Earth, its surface."""
    from ..mesh.hexn import FACES, match_faces
    pairs, _ = match_faces(mesh)
    E = mesh.n_elements
    shared = np.zeros((E, 6), bool)
    shared[pairs[:, 0], pairs[:, 1]] = True
    shared[pairs[:, 2], pairs[:, 3]] = True
    e, f = np.nonzero(~shared)
    return e, f


def water_height(xyz, topography=None):
    """The ocean depth (m) above surface points ``xyz (..., 3)`` (m): from the
    topography grid as SPECFEM reads it (geocentric to geographic latitude, no water
    above −50 m), or PREM's 3 km without one."""
    xyz = np.asarray(xyz, dtype=np.float64)
    if topography is None:
        return np.full(xyz.shape[:-1], THICKNESS_OCEANS_PREM)
    from .shape import geographic_latlon
    lat, lon = geographic_latlon(xyz)
    elev = topography.elevation(lat, lon)
    return np.where(elev >= -MINIMUM_THICKNESS_3D_OCEANS, 0.0, np.abs(elev))


def ocean_load(mesh, topography=None, *, elements=None, dtype=None,
               device=None) -> GlobeOcean:
    """The ocean load on ``mesh`` (a whole Earth: its boundary is the surface), on the
    boundary faces of ``elements`` (an ``(E,)`` bool, default all; the load must sit on
    solid elements). The water depth comes from ``topography`` (a
    :class:`~sweep.sem.globe.shape.Topography`) or is PREM's 3 km; the normal at a node
    is the normalised mean of its faces' normals."""
    from ..mesh.hexn import FACES, face_quadrature
    dtype = dtype or mesh.x_e.dtype
    device = device or mesh.x_e.device
    e_all, f_all = surface_faces(mesh)
    if elements is not None:
        keep = np.asarray(torch.as_tensor(elements).cpu())[e_all]
        e_all, f_all = e_all[keep], f_all[keep]
    ng = mesh.n_global
    water = np.zeros(ng)
    nsum = np.zeros((ng, 3))
    used = np.zeros(ng, bool)
    moving = mesh.x_e.requires_grad and torch.is_grad_enabled()       # keep autograd's graph
    if moving:
        water_t, nsum_t = torch.zeros(ng, dtype=torch.float64), torch.zeros((ng, 3), dtype=torch.float64)
    xyz = torch.stack([mesh.x_global, mesh.y_global, mesh.z_global], -1).detach().cpu().double().numpy()
    for f, (m, s) in enumerate(FACES):
        sel = e_all[f_all == f]
        if sel.size == 0:
            continue
        node, w, nrm = face_quadrature(mesh, torch.as_tensor(sel, device=mesh.ibool.device), m, s)
        node = node.cpu().numpy().reshape(-1)
        if moving:
            i = torch.as_tensor(node)
            h = torch.as_tensor(RHO_OCEANS * water_height(xyz[node], topography))
            water_t = water_t.index_add(0, i, w.cpu().double().reshape(-1) * h)
            nsum_t = nsum_t.index_add(0, i, nrm.cpu().double().reshape(-1, 3))
        w = w.detach().cpu().double().numpy().reshape(-1)
        nrm = nrm.detach().cpu().double().numpy().reshape(-1, 3)
        h = water_height(xyz[node], topography)
        np.add.at(water, node, w * RHO_OCEANS * h)
        np.add.at(nsum, node, nrm)
        used[node] = True
    nodes = np.nonzero(used)[0]
    if moving:
        i = torch.as_tensor(nodes)
        to = lambda t: t.to(dtype).to(device)
        return GlobeOcean(nodes=i.to(device), water=to(water_t[i]),
                          normal=to(nsum_t[i] / torch.linalg.vector_norm(nsum_t[i], dim=1, keepdim=True)))
    normal = nsum[nodes] / np.linalg.norm(nsum[nodes], axis=1, keepdims=True)
    T = lambda a, dt=dtype: torch.as_tensor(a, dtype=dt, device=device)
    return GlobeOcean(nodes=T(nodes, torch.long), normal=T(normal), water=T(water[nodes]))
