"""Earthquake sources (CMTSOLUTION), point forces (FORCESOLUTION) and seismic stations
(STATIONS) on a global mesh, with SPECFEM3D_GLOBE's conventions.

A CMT source is a moment tensor ``M`` (given in the local ``(r, θ, φ)`` frame, in
dyne·cm) whose moment grows as a smooth step ``H(t) = ½(1 + erf(t / h))`` with
``h = hdur / 1.628``; its load on the solid is ``+M : ∇φ_a(x_s)`` (the physical
sign; ``PointStamp3D.moment_tensor_stamp`` returns ``−M : ∇φ_a``). A point force is
``f d φ_a(x_s)`` (``d`` its unit direction from East, North and up) times one of
SPECFEM's force time functions. A station records the displacement at its position
rotated to North, East and up.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.special import erf

from ..mesh.hexn import (HexMesh, differentiable_local, element_jacobian_at, element_nodes, lagrange_np,
                         locate_hex_points)
from ..propagator import PointStamp3D
from .constants import SOURCE_DECAY_MIMIC_TRIANGLE

_TAPER_MONOCHROMATIC_SOURCE = 200.0       # SPECFEM's taper of a monochromatic source (s)
from .geo import angles, latlon_to_xyz, local_nez, moment_tensor_to_cartesian, radial_frame
from .shape import mesh_shape


@dataclass
class CMTSolution:
    """One CMTSOLUTION entry (moment tensor in dyne·cm, depth in km)."""
    event_name: str
    time_shift: float
    half_duration: float
    latitude: float
    longitude: float
    depth_km: float
    Mrr: float
    Mtt: float
    Mpp: float
    Mrt: float
    Mrp: float
    Mtp: float
    header: str = ""
    monochromatic: bool = False   # SPECFEM's USE_MONOCHROMATIC_CMT_SOURCE: half_duration is a period

    def moment_tensor_nm(self):
        """``(Mrr, Mtt, Mpp, Mrt, Mrp, Mtp)`` in N·m."""
        return tuple(1e-7 * v for v in (self.Mrr, self.Mtt, self.Mpp,
                                        self.Mrt, self.Mrp, self.Mtp))


def read_cmtsolution(path, *, monochromatic: bool = False) -> list[CMTSolution]:
    """Every source of a CMTSOLUTION file (13 lines each). ``monochromatic``: SPECFEM's
    ``USE_MONOCHROMATIC_CMT_SOURCE`` -- each source's time function is a sine of period
    ``half duration`` (tapered in over the first ``200 s``), the run starting at ``t = 0``."""
    lines = [ln.rstrip("\n") for ln in open(path) if ln.strip()]
    if len(lines) % 13:
        raise ValueError(f"{path}: {len(lines)} lines, not a multiple of 13")
    out = []
    for k in range(0, len(lines), 13):
        block = lines[k:k + 13]
        val = lambda i: block[i].split(":", 1)[1].strip()
        f = lambda i: float(val(i))
        out.append(CMTSolution(event_name=val(1), time_shift=f(2), half_duration=f(3),
                               latitude=f(4), longitude=f(5), depth_km=f(6),
                               Mrr=f(7), Mtt=f(8), Mpp=f(9), Mrt=f(10), Mrp=f(11),
                               Mtp=f(12), header=block[0], monochromatic=monochromatic))
    return out


@dataclass
class ForceSolution:
    """One FORCESOLUTION entry: a point force of ``factor`` newtons along the direction
    (``east``, ``north``, ``up``) (normalised), at ``depth_km``, with SPECFEM's time
    function ``stf``: 0 Gaussian (``half_duration`` in s), 1 Ricker (``half_duration``
    is its frequency in Hz, as SPECFEM reads it), 2 the CMT's erf step, 3 a tapered
    sine (``half_duration`` its period), 4 the second Gaussian."""
    name: str
    time_shift: float
    half_duration: float
    latitude: float
    longitude: float
    depth_km: float
    stf: int
    factor: float
    east: float
    north: float
    up: float


def read_forcesolution(path) -> list[ForceSolution]:
    """Every force of a FORCESOLUTION file (11 lines each: the header, time shift, half
    duration, latitude, longitude, depth, time function, factor, E, N, Z_UP)."""
    lines = [ln.rstrip("\n") for ln in open(path) if ln.strip()]
    if len(lines) % 11:
        raise ValueError(f"{path}: {len(lines)} lines, not a multiple of 11")
    out = []
    for k in range(0, len(lines), 11):
        b = lines[k:k + 11]
        f = lambda i: float(b[i].split(":", 1)[1].split()[0].lower().replace("d", "e"))
        out.append(ForceSolution(name=b[0].strip(), time_shift=f(1), half_duration=f(2),
                                 latitude=f(3), longitude=f(4), depth_km=f(5),
                                 stf=int(f(6)), factor=f(7), east=f(8), north=f(9), up=f(10)))
    return out


def source_timing(cmts, dt):
    """``(t0, hdur, tshift)`` as SPECFEM sets them up: time shifts made relative to the
    earliest; CMTs: half durations below ``5 dt`` raised to it (``get_cmt``) and the run
    starting at ``-t0``, ``t0 = -1.5 min(tshift - hdur)``; forces (``get_force``): the
    Gaussians' and the step's half durations raised to ``5 dt``, and ``t0`` the largest
    of ``1.5 (hdur - tshift)`` (Gaussians, step), ``1.2 (1/f0 - tshift)`` (Ricker), 0."""
    forces = [isinstance(c, ForceSolution) for c in cmts]
    tshift = np.array([c.time_shift for c in cmts], dtype=np.float64)
    tshift = tshift - tshift.min()
    if not any(forces):
        hdur = np.array([max(c.half_duration, 5.0 * dt) for c in cmts])
        mono = {bool(c.monochromatic) for c in cmts}
        if len(mono) > 1:
            raise ValueError("SPECFEM's CMT sources are all monochromatic or none")
        t0 = 0.0 if mono.pop() else -1.5 * float(np.min(tshift - hdur))
        return t0, hdur, tshift
    if not all(forces):
        raise ValueError("SPECFEM runs either CMTSOLUTION sources or FORCESOLUTION forces, "
                         "not both")
    hdur, t0 = [], 0.0
    for c, ts in zip(cmts, tshift):
        h = c.half_duration
        if c.stf in (0, 2, 4):
            h = max(h, 5.0 * dt)
            t0 = min(t0, 1.5 * (ts - h))
        elif c.stf == 1:
            h = max(h, 1e-9)
            t0 = min(t0, 1.2 * (ts - 1.0 / h))
        elif c.stf == 3:
            if not h > 0:
                raise ValueError("a monochromatic force needs a period > 0")
        else:
            raise ValueError(f"unsupported force time function {c.stf}")
        hdur.append(h)
    return -t0, np.array(hdur), tshift


def source_time_function(src, t, hdur):
    """The time function of a source at times ``t`` (relative to its own origin):
    the CMT's erf step, or a force's SPECFEM time function."""
    t = np.asarray(t, dtype=np.float64)
    if not isinstance(src, ForceSolution) and src.monochromatic:
        return _mono_stf(t, 1.0 / hdur)            # SPECFEM: the half duration read as a period
    if not isinstance(src, ForceSolution) or src.stf == 2:
        return heaviside_stf(t, hdur)
    if src.stf == 0:                             # comp_source_time_function_gauss
        h = hdur / SOURCE_DECAY_MIMIC_TRIANGLE
        return np.exp(-(1.0 / h ** 2) * t ** 2) / (np.sqrt(np.pi) * h)
    if src.stf == 1:                             # comp_source_time_function_rickr, f0 = hdur
        a = np.pi * np.pi * hdur * hdur
        return (1.0 - 2.0 * a * t * t) * np.exp(-a * t * t)
    if src.stf == 3:                             # a tapered sine, f0 = 1/hdur
        return _mono_stf(t, 1.0 / hdur)
    if src.stf == 4:                             # comp_source_time_function_gauss_2
        return np.sqrt(np.pi / hdur ** 2) * np.exp(-np.pi ** 2 * t ** 2 / hdur ** 2)
    raise ValueError(f"unsupported force time function {src.stf}")


def _mono_stf(t, f0):
    """A sine of frequency ``f0`` whose amplitude rises as half a raised cosine over the
    first ``ceil(200 f0)`` periods and stays at one after (SPECFEM's monochromatic time
    function)."""
    n = np.ceil(_TAPER_MONOCHROMATIC_SOURCE * f0)                 # periods of the rise
    rise = 0.5 * (1.0 - np.cos(np.pi * f0 * t / n))
    return np.sin(2.0 * np.pi * f0 * t) * np.where(t < n / f0, rise, 1.0)


def force_source_array(mesh: HexMesh, force: ForceSolution, *, located=None):
    """``(elem, F, info)``: the element holding the force and its load ``F (3, n, n, n)``
    (newtons per unit of the time function): ``factor`` times the Lagrange weights at the
    point times the unit direction, its East/North/up rotated as SPECFEM's ``nu_source``.
    ``located`` -- ``(elem, (ξ, η, γ))`` on ``mesh`` to use instead of locating the point (a
    point on an element face belongs to either side; SPECFEM's choice:
    :func:`~sweep.sem.globe.specfem.specfem_locate`)."""
    shape = mesh_shape(mesh)
    if shape.spherical:
        xyz = latlon_to_xyz(force.latitude, force.longitude, force.depth_km * 1000.0)
    else:
        xyz = shape.point_xyz(force.latitude, force.longitude, force.depth_km * 1000.0,
                              source=True)
    elem, loc, dist = _locate(mesh, xyz, located)
    e, (xi, eta, gam) = int(elem[0]), loc[0]
    nodes = mesh.xi.detach().cpu().double().numpy()
    hx, he, hg = (lagrange_np(nodes, [v])[0][0] for v in (xi, eta, gam))
    d = np.array([force.north, force.east, force.up], dtype=np.float64)
    norm = np.sqrt((d ** 2).sum())
    if norm < 1e-9:
        raise ValueError("a force needs a direction")
    d = d / norm
    nez = local_nez(force.latitude, force.longitude)        # rows N, E, Z
    f = force.factor * (nez[0] * d[0] + nez[1] * d[1] + nez[2] * d[2])
    F = f[:, None, None, None] * np.einsum("k,j,i->kji", hg, he, hx)[None]
    info = {"xyz_target": xyz, "elem": e, "loc": (xi, eta, gam), "located_misfit_m": float(dist[0]),
            "force_cartesian": f}
    return e, torch.as_tensor(F, dtype=mesh.x_e.dtype, device=mesh.x_e.device), info


def heaviside_stf(t, hdur):
    """SPECFEM's CMT time function ``½(1 + erf(t / (hdur / 1.628)))``."""
    return 0.5 * (1.0 + erf(np.asarray(t, dtype=np.float64) / (hdur / SOURCE_DECAY_MIMIC_TRIANGLE)))


def _locate(mesh, xyz, located):
    if located is None:
        return locate_hex_points(mesh, xyz[None])
    e, loc = located
    return np.array([int(e)]), np.asarray(loc, dtype=np.float64).reshape(1, 3), np.array([np.nan])


def cmt_source_array(mesh: HexMesh, cmt: CMTSolution, *, jacobian: str = "exact", located=None):
    """``(elem, F, info)``: the element holding the source and its load
    ``F (3, n, n, n)`` (``+M : ∇φ``, newtons per unit moment rate of the time function,
    axes ``(γ, η, ξ)``) on the solid mesh.

    ``jacobian`` -- the inverse Jacobian at the source point in ``∇φ``: ``"exact"``
    inverts the element map's Jacobian there; ``"interpolated"`` interpolates the
    GLL nodes' inverse Jacobians, as SPECFEM's ``compute_arrays_source`` does. They
    differ by the element's distortion, a discretisation-level amount. ``located`` --
    ``(elem, (ξ, η, γ))`` on ``mesh`` to use instead of locating the point: a source on an
    element face (a layer boundary) belongs to either side, and the side's moduli set the
    radiation; SPECFEM keeps the element of the nearest GLL node and extrapolates
    (:func:`~sweep.sem.globe.specfem.specfem_locate`).
    """
    shape = mesh_shape(mesh)
    if shape.spherical:
        xyz = latlon_to_xyz(cmt.latitude, cmt.longitude, cmt.depth_km * 1000.0)
    else:                          # below the topography, on the ellipsoid (locate_sources)
        xyz = shape.point_xyz(cmt.latitude, cmt.longitude, cmt.depth_km * 1000.0, source=True)
    elem, loc, dist = _locate(mesh, xyz, located)
    e, (xi, eta, gam) = int(elem[0]), loc[0]
    th, ph = angles(cmt.latitude, cmt.longitude)
    Mxx, Myy, Mzz, Mxy, Mxz, Myz = moment_tensor_to_cartesian(*cmt.moment_tensor_nm(), th, ph)
    nodes = mesh.xi.detach().cpu().double().numpy()
    (hx, dx), (he, de), (hg, dg) = (lagrange_np(nodes, [t]) for t in (xi, eta, gam))
    hx, dx, he, de, hg, dg = (a[0] for a in (hx, dx, he, de, hg, dg))
    if jacobian == "interpolated":
        invJ = mesh.inv_J[e].detach().cpu().double().numpy()           # (k, j, i, m, d)
        inv = np.einsum("k,j,i,kjimd->md", hg, he, hx, invJ)
    elif jacobian == "exact":
        inv = np.linalg.inv(element_jacobian_at(mesh, [e], [[xi, eta, gam]])[0])
    else:
        raise ValueError(f"jacobian must be 'exact' or 'interpolated', not {jacobian!r}")
    d_ref = (np.einsum("k,j,i->kji", hg, he, dx), np.einsum("k,j,i->kji", hg, de, hx),
             np.einsum("k,j,i->kji", dg, he, hx))
    grad = [sum(d_ref[m] * inv[m, d] for m in range(3)) for d in range(3)]
    M = ((Mxx, Mxy, Mxz), (Mxy, Myy, Myz), (Mxz, Myz, Mzz))
    F = np.stack([M[i][0] * grad[0] + M[i][1] * grad[1] + M[i][2] * grad[2] for i in range(3)])
    info = {"xyz_target": xyz, "elem": e, "loc": (xi, eta, gam), "located_misfit_m": float(dist[0]),
            "M_cartesian": (Mxx, Myy, Mzz, Mxy, Mxz, Myz)}
    return e, torch.as_tensor(F, dtype=mesh.x_e.dtype, device=mesh.x_e.device), info


class CMTParameters:
    """A CMT source whose parameters are float64 tensors, for the gradient of a record with
    respect to the source: :func:`~sweep.sem.globe.simulate.simulate` takes it where it takes a
    :class:`CMTSolution`.

    The reference solution ``cmt`` fixes three things the parameters are measured in: the point
    the position is measured from (its latitude, longitude and depth, placed as
    :func:`cmt_source_array` places them), the local frame at that point, and the time axis of
    the run (the run starts as it would for ``cmt``, whatever the time shift becomes). The
    parameters:

    * ``moment`` ``(6,)`` -- ``(Mrr, Mtt, Mpp, Mrt, Mrp, Mtp)`` in N·m, in the ``(r, θ, φ)``
      frame of the reference point;
    * ``time_shift`` (s) -- the centroid time, on the reference's clock (``cmt.time_shift``);
    * ``half_duration`` (s) -- raised to ``5 dt`` as SPECFEM does (no gradient below it);
    * ``offset`` ``(3,)`` (m) -- the position, North, East and up of the reference point along
      that point's unit vectors (:func:`~sweep.sem.globe.geo.local_nez`).

    The position enters through the source's element and its reference coordinates there:
    each run locates the point anew and differentiates the coordinates by the inverse of the
    element map's Jacobian, so the gradient is the derivative inside the element holding the
    point. Across an element face the load changes basis functions, a step of the
    discretisation's size, which no derivative sees. At the reference values the run is the
    one of ``cmt`` (to rounding).
    """

    def __init__(self, cmt: CMTSolution, *, requires_grad: bool = True):
        if cmt.monochromatic:
            raise ValueError("CMTParameters takes the erf step of a CMT, not a monochromatic source")
        self.cmt = cmt
        leaf = lambda v: torch.tensor(v, dtype=torch.float64, requires_grad=requires_grad)
        self.moment = leaf(list(cmt.moment_tensor_nm()))
        self.time_shift = leaf(float(cmt.time_shift))
        self.half_duration = leaf(float(cmt.half_duration))
        self.offset = leaf([0.0, 0.0, 0.0])

    def parameters(self):
        """``[moment, time_shift, half_duration, offset]``."""
        return [self.moment, self.time_shift, self.half_duration, self.offset]

    def needs_load_gradient(self) -> bool:
        """Does a gradient reach the load (``moment`` or ``offset``)?"""
        return bool(self.moment.requires_grad or self.offset.requires_grad)

    def needs_gradient(self) -> bool:
        """Does a gradient reach any parameter?"""
        return any(p.requires_grad for p in self.parameters())


def _lagrange_t(nodes, t):
    """``(l_j(t), l'_j(t))``, each ``(n,)``, of the Lagrange basis on ``nodes`` ``(n,)`` at the
    0-d tensor ``t`` (or ``(n, ...)`` at one of any shape), differentiable in ``t`` (the products of :func:`lagrange_np`)."""
    n = nodes.numel()
    val, der = [], []
    for j in range(n):
        v = torch.ones_like(t)
        for k in range(n):
            if k != j:
                v = v * ((t - nodes[k]) / (nodes[j] - nodes[k]))
        d = torch.zeros_like(t)
        for m in range(n):
            if m == j:
                continue
            term = torch.ones_like(t) * (1.0 / (nodes[j] - nodes[m]))
            for k in range(n):
                if k != j and k != m:
                    term = term * ((t - nodes[k]) / (nodes[j] - nodes[k]))
            d = d + term
        val.append(v)
        der.append(d)
    return torch.stack(val), torch.stack(der)


def _parameters_position(mesh, src, offset, located):
    """``(elem, ξ, ξ₀, x, dist)`` of a source whose position is ``offset`` (N, E, up; m) from
    the point of the solution ``src``: ``ξ (3,)`` a float64 tensor equal to ``ξ₀`` that
    carries the graph to ``offset`` (and to the mesh's nodes, when they have one)."""
    shape = mesh_shape(mesh)
    if shape.spherical:
        x_ref = latlon_to_xyz(src.latitude, src.longitude, src.depth_km * 1000.0)
    else:
        x_ref = shape.point_xyz(src.latitude, src.longitude, src.depth_km * 1000.0, source=True)
    f64 = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64))
    nez = f64(local_nez(src.latitude, src.longitude))           # rows N, E, up
    x = f64(x_ref).reshape(3) + offset.cpu() @ nez
    if located is not None and bool((offset.detach() != 0).any()):
        raise ValueError("sources_located fixes the reference point's element and coordinates; "
                         "a source with an offset is located instead (sources_located=None)")
    xd = x.detach().numpy()
    elem, loc, dist = _locate(mesh, xd, located)
    e, xi0 = int(elem[0]), np.asarray(loc[0], dtype=np.float64)
    return e, differentiable_local(mesh, [e], xi0, x[None])[0], xi0, xd, dist


class ForceParameters:
    """A point force whose parameters are float64 tensors, as :class:`CMTParameters` is of a
    CMT: ``force`` ``(3,)`` (N; its North, East and up components at the reference point) and
    ``offset`` ``(3,)`` (m; North, East, up of the point of ``solution``). The time function is
    the solution's (or ``simulate``'s ``time_functions``)."""

    def __init__(self, solution: ForceSolution, *, requires_grad: bool = True):
        self.solution = solution
        d = np.array([solution.north, solution.east, solution.up], dtype=np.float64)
        if np.sqrt((d ** 2).sum()) < 1e-9:
            raise ValueError("a force needs a direction")
        leaf = lambda v: torch.tensor(v, dtype=torch.float64, requires_grad=requires_grad)
        self.force = leaf((solution.factor * d / np.sqrt((d ** 2).sum())).tolist())
        self.offset = leaf([0.0, 0.0, 0.0])

    def parameters(self):
        """``[force, offset]``."""
        return [self.force, self.offset]

    def needs_load_gradient(self) -> bool:
        """Does a gradient reach the load?"""
        return bool(self.force.requires_grad or self.offset.requires_grad)

    needs_gradient = needs_load_gradient


def force_parameters_source_array(mesh: HexMesh, params: ForceParameters, *, located=None):
    """``(elem, F, info)`` as :func:`force_source_array`, of a :class:`ForceParameters`: ``F``
    carries autograd's graph back to ``params.force`` and ``params.offset``."""
    src = params.solution
    e, xi, xi0, xd, dist = _parameters_position(mesh, src, params.offset, located)
    nodes = mesh.xi.detach().cpu().double()
    hx, he, hg = (_lagrange_t(nodes, xi[c])[0] for c in range(3))
    f = params.force.cpu() @ torch.as_tensor(local_nez(src.latitude, src.longitude))
    F = f[:, None, None, None] * torch.einsum("k,j,i->kji", hg, he, hx)[None]
    info = {"xyz_target": xd, "elem": e, "loc": tuple(xi0), "located_misfit_m": float(dist[0]),
            "force_cartesian": f.detach().numpy()}
    return e, F.to(mesh.x_e.dtype).to(mesh.x_e.device), info


def cmt_parameters_source_array(mesh: HexMesh, params: CMTParameters, *, jacobian: str = "exact",
                                located=None):
    """``(elem, F, info)`` as :func:`cmt_source_array`, of a :class:`CMTParameters`: ``F``
    ``(3, n, n, n)`` carries autograd's graph back to ``params.moment`` and ``params.offset``.

    The point ``x = x_ref + offset · (N, E, up)`` is located as a number; its reference
    coordinates are then ``ξ = ξ₀ + J(ξ₀)⁻¹ (x − x₀)`` with ``x₀`` the value of ``x`` -- equal
    to ``ξ₀``, with the derivative ``∂ξ/∂x = J⁻¹`` of the element map's inverse. ``located``
    (``(elem, (ξ, η, γ))``, see :func:`cmt_source_array`) fixes the element and the
    coordinates of the reference point, so it needs a zero offset."""
    cmt = params.cmt
    e, xi, xi0, xd, dist = _parameters_position(mesh, cmt, params.offset, located)
    f64 = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64))
    nodes = mesh.xi.detach().cpu().double()
    (hx, dx), (he, de), (hg, dg) = (_lagrange_t(nodes, xi[c]) for c in range(3))
    if jacobian == "interpolated":
        invJ = mesh.inv_J[e].cpu().double()                                # (k, j, i, m, d)
        inv = torch.einsum("k,j,i,kjimd->md", hg, he, hx, invJ)
    elif jacobian == "exact":
        xyz_e = element_nodes(mesh, [e])[0]                                # (k, j, i, 3)
        J = torch.stack([torch.einsum("k,j,i,kjid->d", hg, he, dx, xyz_e),
                         torch.einsum("k,j,i,kjid->d", hg, de, hx, xyz_e),
                         torch.einsum("k,j,i,kjid->d", dg, he, hx, xyz_e)], -1)
        inv = torch.linalg.inv(J)
    else:
        raise ValueError(f"jacobian must be 'exact' or 'interpolated', not {jacobian!r}")
    d_ref = (torch.einsum("k,j,i->kji", hg, he, dx), torch.einsum("k,j,i->kji", hg, de, hx),
             torch.einsum("k,j,i->kji", dg, he, hx))
    grad = [sum(d_ref[m] * inv[m, d] for m in range(3)) for d in range(3)]
    th, ph = angles(cmt.latitude, cmt.longitude)
    R = f64(np.stack(radial_frame(th, ph), -1))                            # columns r̂ θ̂ φ̂
    m6 = params.moment.cpu()
    Mrr, Mtt, Mpp, Mrt, Mrp, Mtp = (m6[i] for i in range(6))
    Ml = torch.stack([torch.stack([Mrr, Mrt, Mrp]), torch.stack([Mrt, Mtt, Mtp]),
                      torch.stack([Mrp, Mtp, Mpp])])
    Mc = R @ Ml @ R.T
    Mxx, Myy, Mzz, Mxy, Mxz, Myz = Mc[0, 0], Mc[1, 1], Mc[2, 2], Mc[0, 1], Mc[0, 2], Mc[1, 2]
    M = ((Mxx, Mxy, Mxz), (Mxy, Myy, Myz), (Mxz, Myz, Mzz))
    F = torch.stack([M[i][0] * grad[0] + M[i][1] * grad[1] + M[i][2] * grad[2] for i in range(3)])
    info = {"xyz_target": xd, "elem": e, "loc": tuple(xi0), "located_misfit_m": float(dist[0]),
            "M_cartesian": tuple(float(v.detach()) for v in (Mxx, Myy, Mzz, Mxy, Mxz, Myz))}
    # the cast before the move: backward then leaves the device in its own dtype (MPS has no float64)
    return e, F.to(mesh.x_e.dtype).to(mesh.x_e.device), info


def cmt_parameters_wavelet(params: CMTParameters, t, ts_ref, dt):
    """The erf step of :func:`heaviside_stf` of a :class:`CMTParameters` at the run's times ``t``
    (on the reference clock less ``ts_ref``, the earliest reference time shift of the run),
    differentiable in ``time_shift`` and ``half_duration`` (float64, on the CPU)."""
    hdur = torch.clamp_min(params.half_duration.cpu(), 5.0 * dt)
    ts = params.time_shift.cpu() - ts_ref
    tt = torch.as_tensor(np.asarray(t, dtype=np.float64)) - ts
    return 0.5 * (1.0 + torch.erf(tt / (hdur / SOURCE_DECAY_MIMIC_TRIANGLE)))


@dataclass
class Station:
    network: str
    name: str
    latitude: float
    longitude: float
    elevation: float
    burial: float

    @property
    def key(self) -> str:
        return f"{self.network}.{self.name}"


def read_stations(path) -> list[Station]:
    """A STATIONS file: ``name network lat lon elevation burial`` per line."""
    out = []
    for ln in open(path):
        p = ln.split()
        if len(p) >= 6:
            out.append(Station(network=p[1], name=p[0], latitude=float(p[2]),
                               longitude=float(p[3]), elevation=float(p[4]), burial=float(p[5])))
    return out


def station_receivers(mesh: HexMesh, stations, *, extrapolate: float = 1.1, located=None):
    """``(stamps, nez, info)``: one :class:`PointStamp3D` of Lagrange weights per
    station (at its burial depth below the surface of the mesh's
    :class:`~sweep.sem.globe.shape.EarthShape`), the ``(nrec, 3, 3)``
    North/East/up rows, and where each was found. A station just outside the
    curved mesh surface is extrapolated from the element below up to
    ``|ξ| <= extrapolate`` (SPECFEM's ``locate_point`` allows 1.1, and clamps a point
    farther out, which is refused here); 1.0 moves a point within 0.05 onto the mesh
    instead. ``located`` -- ``(elem, loc)`` found elsewhere (e.g.
    :func:`~sweep.sem.globe.specfem.specfem_locate`) -- skips the search."""
    lat = np.array([s.latitude for s in stations])
    lon = np.array([s.longitude for s in stations])
    shape = mesh_shape(mesh)
    if shape.spherical:
        xyz = latlon_to_xyz(lat, lon, np.array([s.burial for s in stations]))
    else:                          # the surface of the mesh's shape (locate_receivers)
        xyz = shape.point_xyz(lat, lon, np.array([s.burial for s in stations]), source=False)
    if located is None:
        elem, loc, dist = locate_hex_points(mesh, xyz, clamp=extrapolate,
                                            max_overshoot=max(extrapolate - 1.0, 0.05))
    else:
        elem, loc = (np.asarray(v) for v in located)
        dist = np.full(len(elem), np.nan)
    nodes = mesh.xi.detach().cpu().double().numpy()
    W = [lagrange_np(nodes, loc[:, c])[0] for c in range(3)]            # ξ, η, γ
    T = lambda a: torch.as_tensor(a, dtype=mesh.x_e.dtype, device=mesh.x_e.device)
    stamps = [PointStamp3D(elem_id=int(elem[p]), w_gamma=T(W[2][p]), w_eta=T(W[1][p]),
                           w_xi=T(W[0][p])) for p in range(len(stations))]
    info = {"elem": elem, "loc": loc, "located_misfit_m": dist, "xyz_target": xyz}
    return stamps, local_nez(lat, lon), info


class StationParameters:
    """Stations whose position and orientation are float64 tensors, for the gradient of a
    record with respect to them: :func:`~sweep.sem.globe.simulate.simulate` takes it where it
    takes the list of :class:`Station`. As :class:`CMTParameters`, it measures them from
    reference values, the ``stations``:

    * ``offset`` ``(nrec, 3)`` (m) -- each position, North, East and up of the station's own
      along its unit vectors (up is minus the burial);
    * ``azimuth`` ``(nrec,)`` (degrees) -- the direction of the sensor's North component,
      clockwise from true North; its East component is 90 degrees on. The record's first two
      components are the sensor's.

    The displacement is a polynomial inside each element and continuous across its faces, so
    the position's gradient is exact inside the element that holds the station and one-sided
    on a face. The components stay those of the reference point's frame while a station moves.
    """

    def __init__(self, stations, *, requires_grad: bool = True):
        self.stations = list(stations)
        leaf = lambda *n: torch.zeros(n, dtype=torch.float64, requires_grad=requires_grad)
        self.offset = leaf(len(self.stations), 3)
        self.azimuth = leaf(len(self.stations))

    def parameters(self):
        """``[offset, azimuth]``."""
        return [self.offset, self.azimuth]


def station_parameters_receivers(mesh: HexMesh, params: StationParameters, *,
                                 extrapolate: float = 1.1, located=None):
    """``(stamps, nez, info)`` as :func:`station_receivers`, of a :class:`StationParameters`:
    the weights carry autograd's graph to ``params.offset``, the rows ``nez`` (a tensor) to
    ``params.azimuth``."""
    st = params.stations
    stamps, nez, info = station_receivers(mesh, st, extrapolate=extrapolate, located=located) \
        if not bool((params.offset.detach() != 0).any()) else (None, None, None)
    if stamps is None:
        if located is not None:
            raise ValueError("receivers_located fixes the stations' elements and coordinates; "
                             "stations with an offset are located instead (receivers_located=None)")
        lat, lon = (np.array([getattr(s, k) for s in st]) for k in ("latitude", "longitude"))
        depth, shape = np.array([s.burial for s in st]), mesh_shape(mesh)
        ref = (latlon_to_xyz(lat, lon, depth) if shape.spherical else
               shape.point_xyz(lat, lon, depth, source=False))
        nez = local_nez(lat, lon)
        xyz = ref + np.einsum("ri,rid->rd", params.offset.detach().cpu().numpy(), nez)
        elem, loc, dist = locate_hex_points(mesh, xyz, clamp=extrapolate,
                                            max_overshoot=max(extrapolate - 1.0, 0.05))
        info = {"elem": elem, "loc": loc, "located_misfit_m": dist, "xyz_target": xyz}
    nez = torch.as_tensor(nez)
    if torch.is_grad_enabled() and (params.offset.requires_grad or mesh.x_e.requires_grad):
        if (np.abs(info["loc"]) >= extrapolate).any():
            raise ValueError("a station was moved onto the mesh's surface (extrapolate="
                             f"{extrapolate}): its position has no gradient; use a larger extrapolate")
    x = params.offset.cpu()
    x = torch.as_tensor(info["xyz_target"]) + torch.einsum("ri,rid->rd", x - x.detach(), nez)
    xi = differentiable_local(mesh, info["elem"], info["loc"], x)
    nodes = mesh.xi.detach().cpu().double()
    T = lambda a: a.to(mesh.x_e.dtype).to(mesh.x_e.device)
    W = [T(torch.stack(_lagrange_t(nodes, xi[:, c])[0].unbind(0), -1)) for c in range(3)]
    stamps = [PointStamp3D(elem_id=int(e), w_gamma=W[2][p], w_eta=W[1][p], w_xi=W[0][p])
              for p, e in enumerate(info["elem"])]
    az = torch.deg2rad(params.azimuth.cpu())
    c, s = torch.cos(az)[:, None], torch.sin(az)[:, None]
    return stamps, torch.stack([c * nez[:, 0] + s * nez[:, 1], c * nez[:, 1] - s * nez[:, 0],
                                nez[:, 2]], 1), info
