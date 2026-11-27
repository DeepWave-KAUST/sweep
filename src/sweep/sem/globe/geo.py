"""Geographic coordinates on SPECFEM3D_GLOBE's Earth.

Cartesian frame: ``x = r sinθ cosφ``, ``y = r sinθ sinφ``, ``z = r cosθ`` with θ the
geocentric colatitude and φ the longitude. Geographic latitudes are converted to
geocentric ones with the surface flattening, ``tan(lat_c) = (1 - f)² tan(lat)``,
always -- SPECFEM does it whether or not the mesh is elliptical
(``ASSUME_PERFECT_SPHERE = .false.``).
"""

from __future__ import annotations

import numpy as np

from .constants import EARTH_R, ONE_MINUS_F_SQUARED


def geocentric_colatitude(lat_deg):
    """θ (rad) of geographic latitude ``lat_deg`` -- ``lat_2_geocentric_colat_dble``."""
    lat = np.radians(np.asarray(lat_deg, dtype=np.float64))
    return np.pi / 2 - np.arctan(ONE_MINUS_F_SQUARED * np.tan(lat))


def reduce_angles(theta, phi, *, specfem_nudge: bool = False):
    """SPECFEM's ``reduce``: θ into [0, π], φ into [0, 2π). SPECFEM's version first moves
    a point on the polar axis (``|θ| < 1e-9``) or on the prime meridian (``|φ| < 1e-9``)
    by 1e-7 rad -- 0.64 m -- "to avoid roundoff problems"; a station at longitude 0 or at
    the north pole is therefore recorded 0.64 m east (north pole: off the pole) of where it
    was asked for, a source there radiates from 0.64 m aside. sweep places such points
    where they are asked for; ``specfem_nudge=True`` reproduces SPECFEM's move (a
    comparison on the same mesh needs it: the records 11 km from a source differ by 4e-5
    without it, 1e-7 farther away)."""
    theta = np.asarray(theta, dtype=np.float64).copy()
    phi = np.asarray(phi, dtype=np.float64).copy()
    if specfem_nudge:
        theta = np.where(np.abs(theta) < 1e-9, theta + 1e-7, theta)
        phi = np.where(np.abs(phi) < 1e-9, phi + 1e-7, phi)
    th = np.mod(theta, 2 * np.pi)
    flip = th > np.pi
    theta = np.where(flip, 2 * np.pi - th, th)
    phi = np.where(flip, phi + np.pi, phi)
    phi = np.mod(phi, 2 * np.pi)
    return theta, phi


def angles(lat_deg, lon_deg):
    """``(θ, φ)`` (rad) of geographic latitude/longitude, reduced as SPECFEM does."""
    lon = np.asarray(lon_deg, dtype=np.float64)
    lon = np.where(lon < 0.0, lon + 360.0, lon)
    return reduce_angles(geocentric_colatitude(lat_deg), np.radians(lon))


def latlon_to_xyz(lat_deg, lon_deg, depth_m=0.0, *, r_surface: float = EARTH_R):
    """``(..., 3)`` Cartesian position (m) of a point ``depth_m`` below the surface."""
    th, ph = angles(lat_deg, lon_deg)
    r = r_surface - np.asarray(depth_m, dtype=np.float64)
    return np.stack([r * np.sin(th) * np.cos(ph), r * np.sin(th) * np.sin(ph),
                     r * np.cos(th)], -1)


def radial_frame(theta, phi):
    """``(r̂, θ̂, φ̂)``, each ``(..., 3)``: the unit vectors of the local spherical frame at
    colatitude ``theta`` and longitude ``phi`` (rad), in Cartesian components."""
    theta, phi = np.broadcast_arrays(np.asarray(theta, np.float64), np.asarray(phi, np.float64))
    st, ct, sp, cp = np.sin(theta), np.cos(theta), np.sin(phi), np.cos(phi)
    r_hat = np.stack([st * cp, st * sp, ct], -1)
    t_hat = np.stack([ct * cp, ct * sp, -st], -1)
    p_hat = np.stack([-sp, cp, np.zeros_like(sp)], -1)
    return r_hat, t_hat, p_hat


def local_nez(lat_deg, lon_deg):
    """``(..., 3, 3)``: rows = the unit North, East and up (Z) vectors at a point --
    North = −θ̂, East = φ̂, Z = r̂ -- the rotation that takes a Cartesian record to N, E, Z."""
    r_hat, t_hat, p_hat = radial_frame(*angles(lat_deg, lon_deg))
    return np.stack([-t_hat, p_hat, r_hat], -2)


def moment_tensor_to_cartesian(Mrr, Mtt, Mpp, Mrt, Mrp, Mtp, theta, phi):
    """``(Mxx, Myy, Mzz, Mxy, Mxz, Myz)`` of a moment tensor given in the local
    ``(r, θ, φ)`` frame at ``(θ, φ)``: the tensor rotation ``M_xyz = R M_rθφ Rᵀ``, the
    columns of ``R`` the frame's unit vectors."""
    Mrr, Mtt, Mpp, Mrt, Mrp, Mtp, theta, phi = np.broadcast_arrays(
        *(np.asarray(v, np.float64) for v in (Mrr, Mtt, Mpp, Mrt, Mrp, Mtp, theta, phi)))
    R = np.stack(radial_frame(theta, phi), -1)                   # (..., 3, 3), columns r̂ θ̂ φ̂
    M = np.stack([np.stack(row, -1) for row in ((Mrr, Mrt, Mrp), (Mrt, Mtt, Mtp), (Mrp, Mtp, Mpp))], -2)
    Mc = R @ M @ np.swapaxes(R, -1, -2)
    return Mc[..., 0, 0], Mc[..., 1, 1], Mc[..., 2, 2], Mc[..., 0, 1], Mc[..., 0, 2], Mc[..., 1, 2]
