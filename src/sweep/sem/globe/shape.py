"""The shape of the Earth's surface as SPECFEM3D_GLOBE sees it: its ellipticity
(``ELLIPTICITY``) and its topography and bathymetry (``TOPOGRAPHY``).

* Ellipticity: ``ε(r)`` of PREM's hydrostatic Earth by Radau's approximation to Clairaut's
  equation (:func:`ellipticity`, as SPECFEM's ``ELLIPTICITY``; with ``ONE_CRUST``, set by
  every 3-D crust model, the lower crust takes the upper crust's density); a
  point of a spherical Earth at radius ``r`` and geocentric colatitude ``θ`` moves to
  ``r (1 − 2/3 ε(r) P2(cos θ))`` (Dahlen & Tromp 1998, eq. 14.4).
  :func:`revert_ellipticity` is the inverse SPECFEM applies before reading its radial
  tables (gravity, ``∇ln ρ``).
* Topography: SPECFEM's ETOPO grid (``DATA/topo_bathy/*.bin``: a two-byte byte-order
  marker, then ``NY`` rows of ``NX`` 16-bit integers in metres, north to south from
  longitude 0) read by :func:`read_topography`, and :meth:`Topography.elevation`, its
  ``get_topo_bathy`` (bilinear between the four grid corners).

* Internal topography: SPECFEM's ``add_topography_410_650`` moves the 400 and 670 km
  element faces of the s362ani family of models by the models' own 410/650 topography
  (:class:`InternalTopography`); the models are still read at the spherical radii.

:class:`EarthShape` bundles the three; the mesher stretches its nodes by it, and
sources and stations are placed on it as ``locate_sources`` / ``locate_receivers`` do.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np

from .constants import EARTH_R, GRAV, R220, R_MIDDLE_CRUST, R_MOHO, RHOAV
from .gravity import _density_layers, gravity_nd, radial_moment

#: Earth's rotation rate as SPECFEM takes it for the ellipticity (one revolution in 24 h), rad/s
_OMEGA_ELL = 2.0 * math.pi / 86400.0


def _radau_eta(x, one_crust: bool = False):
    """``η = d ln ε / d ln r`` of Radau's approximation to Clairaut's equation (Dahlen &
    Tromp 1998, §14.1): ``η = 25/4 (1 − 3/2 ζ)² − 1`` with ``ζ = (2/3) I / (m r²)``,
    ``I = ∫ρ s⁴ ds``, ``m = ∫ρ s² ds`` (PREM, exact); 0 at the centre."""
    x = np.asarray(x, dtype=np.float64)
    m = radial_moment(x, 2, one_crust)
    inertia = radial_moment(x, 4, one_crust)
    safe = np.where(x > 0.0, x, 1.0)
    zeta = np.where(x > 0.0, (2.0 / 3.0) * inertia / np.where(m > 0.0, m, 1.0) / safe ** 2, 0.4)
    return 6.25 * (1.0 - 1.5 * zeta) ** 2 - 1.0


class _Ellipticity:
    """``ε(r)`` of PREM's hydrostatic Earth: ``ε(a) = 5 q / (2 (η(a) + 2))`` at the surface,
    ``q = Ω² a / g(a)``, and ``ε(r) = ε(a) exp(−∫_r^a η(s)/s ds)`` below (and above, the
    integral then negative). The integral is Gauss-Legendre between the nodes of a grid with
    nodes at PREM's discontinuities (``η`` is smooth between them); between the nodes ``ε`` is
    the cubic Hermite interpolant of ``ε`` and ``dε/dr = η ε / r`` (relative error under 1e-12)."""

    _GL = np.polynomial.legendre.leggauss(10)

    def __init__(self, one_crust: bool):
        self.one_crust = one_crust
        top = 1.0 + 20e3 / EARTH_R                  # stations and topography above the surface
        breaks = sorted({0.0, 1.0, top} | {hi for lo, hi, _ in _density_layers(one_crust) if hi < top})
        nodes = [np.linspace(lo, hi, max(2, int(np.ceil((hi - lo) / 5e-4)) + 1))[:-1]
                 for lo, hi in zip(breaks[:-1], breaks[1:])]
        x = np.concatenate(nodes + [np.array([top])])
        seg = self._integral(x[:-1], x[1:])
        above = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])      # ∫ from x_j to top
        at_1 = float(above[np.flatnonzero(x == 1.0)[0]])     # the surface, a node
        g_a, _ = gravity_nd(np.array([1.0]), one_crust)
        q = _OMEGA_ELL ** 2 / (math.pi * GRAV * RHOAV) / g_a[0]
        eta = _radau_eta(x, one_crust)
        eps_a = 2.5 * q / (float(_radau_eta(np.array([1.0]), one_crust)[0]) + 2.0)
        self.x = x
        self.eps = eps_a * np.exp(-(above - at_1))
        self.deps = np.where(x > 0.0, eta * self.eps / np.where(x > 0.0, x, 1.0), 0.0)

    def _integral(self, lo, hi):
        """``∫_lo^hi η(s)/s ds`` elementwise (one Gauss-Legendre rule per pair)."""
        t, w = self._GL
        half, mid = 0.5 * (hi - lo), 0.5 * (hi + lo)
        s = mid[..., None] + half[..., None] * t
        f = _radau_eta(s, self.one_crust) / np.where(s > 0.0, s, 1.0)
        return half * (f * w).sum(-1)

    def __call__(self, x):
        x = np.clip(np.asarray(x, dtype=np.float64), 0.0, self.x[-1])
        j = np.clip(np.searchsorted(self.x, x, side="right") - 1, 0, self.x.size - 2)
        h = self.x[j + 1] - self.x[j]
        t = (x - self.x[j]) / h
        h00, h10 = (1 + 2 * t) * (1 - t) ** 2, t * (1 - t) ** 2
        h01, h11 = t * t * (3 - 2 * t), t * t * (t - 1)
        return (h00 * self.eps[j] + h10 * h * self.deps[j]
                + h01 * self.eps[j + 1] + h11 * h * self.deps[j + 1])


_ELL = {}


def ellipticity(r_nd, one_crust: bool = False):
    """``ε`` (flattening of the level surfaces) of PREM's hydrostatic Earth at
    non-dimensional radii, elementwise (``one_crust``: the lower crust with the upper
    crust's density)."""
    if one_crust not in _ELL:
        _ELL[one_crust] = _Ellipticity(one_crust)
    return _ELL[one_crust](r_nd)


def ellipticity_factor(r_nd, theta, one_crust: bool = False):
    """``1 − 2/3 ε(r) P2(cos θ)``, the factor a spherical radius takes."""
    cost = np.cos(np.asarray(theta, dtype=np.float64))
    p20 = 0.5 * (3.0 * cost * cost - 1.0)
    return 1.0 - (2.0 / 3.0) * ellipticity(r_nd, one_crust) * p20


def revert_ellipticity(r_nd, theta, one_crust: bool = False):
    """The spherical radius of an elliptical point (``revert_ellipticity_rtheta``:
    ``ε`` read at the elliptical radius itself)."""
    return np.asarray(r_nd, dtype=np.float64) / ellipticity_factor(r_nd, theta, one_crust)


@dataclass
class Topography:
    """A SPECFEM topography / bathymetry grid: ``grid (NY, NX)`` in metres, row 0 at
    the north pole, column 0 at longitude 0, ``resolution`` minutes of arc."""
    grid: np.ndarray
    resolution: float = 4.0

    def elevation(self, lat, lon):
        """Elevation (m) at geographic ``lat``, ``lon`` (degrees), read as SPECFEM's
        ``get_topo_bathy`` reads its grid -- the same cell and weight conventions, so that
        the same grid file gives the same elevation in both codes (an interoperability
        choice; the code is sweep's). With ``d`` the spacing in degrees, a point lies in
        the cell of row ``i = 1 + ⌊(90 − lat)/d⌋`` and column ``j = ⌊lon/d⌋`` (1-based,
        ``lon`` taken into [0, 360], ``j`` outside ``1..NX`` becoming ``NX``), at fractions
        ``u = (lon − j d)/d`` and ``v = (lat − (90 − i d))/d`` clamped to [0, 1]; the value
        is the bilinear blend of ``(i, j)``, ``(i, j+1)``, ``(i+1, j+1)``, ``(i+1, j)`` with
        weights ``(1−u)(1−v)``, ``u(1−v)``, ``uv``, ``(1−u)v`` (column ``NX + 1`` is column
        1), or the value at ``(i, j)`` alone on the last row."""
        ny, nx = self.grid.shape
        d = float(self.resolution) / 60.0
        lat = np.asarray(lat, dtype=np.float64)
        lon = np.asarray(lon, dtype=np.float64)
        lon = lon + 360.0 * (lon < 0.0) - 360.0 * (lon > 360.0)
        row = np.clip(1 + np.floor((90.0 - lat) / d).astype(np.int64), 1, ny)
        col = np.floor(lon / d).astype(np.int64)
        col = np.where((col >= 1) & (col <= nx), col, nx)
        u = np.clip(lon / d - col, 0.0, 1.0)
        v = np.clip((lat - 90.0) / d + row, 0.0, 1.0)
        z = self.grid.astype(np.float64)
        at = lambda i, j: z[i - 1, (j - 1) % nx]
        blend = ((1.0 - v) * ((1.0 - u) * at(row, col) + u * at(row, col + 1))
                 + v * (u * at(np.minimum(row + 1, ny), col + 1)
                        + (1.0 - u) * at(np.minimum(row + 1, ny), col)))
        return np.where(row < ny, blend, at(row, col))


def read_topography(path, *, resolution: float = 4.0, nx: Optional[int] = None,
                    ny: Optional[int] = None) -> Topography:
    """A SPECFEM ``topo_bathy_*.bin`` file (default ETOPO4: 4 minutes, 5400 x 2700)."""
    nx = nx or int(round(360 * 60 / resolution))
    ny = ny or int(round(180 * 60 / resolution))
    raw = np.fromfile(path, dtype=np.uint8)
    if raw.size != 2 * nx * ny + 2:
        raise ValueError(f"{path}: {raw.size} bytes, expected {2 * nx * ny + 2} for "
                         f"{nx} x {ny} at {resolution} minutes")
    marker = np.frombuffer(raw[:2].tobytes(), dtype="<i2")[0]
    order = "<i2" if marker == 0x1234 else ">i2"          # the marker reads 0x3412 swapped
    grid = np.frombuffer(raw[2:].tobytes(), dtype=order).reshape(ny, nx).astype(np.int16)
    return Topography(grid=grid, resolution=float(resolution))


@dataclass
class InternalTopography:
    """A radial stretch of the mesh that moves internal discontinuities, SPECFEM's
    ``add_topography_410_650``: between the radii ``bottom`` and ``top`` (m; no
    displacement at either) a node of spherical radius ``r`` moves radially by the
    piecewise-linear interpolation, in ``r``, through ``(radii[i], elevation_i)`` -- the
    element faces of the spherical mesh at ``radii[i]`` land at ``radii[i] + elevation_i``.
    ``elevation(lat, lon)`` returns ``(len(radii), N)`` metres, positive outward, at
    geographic latitude and longitude (degrees; SPECFEM reads its 410/650 topography at
    the geographic colatitude). The mesher keeps the spherical radii (``labels['r_ref']``)
    and 1-D / 3-D models are read there, so a discontinuity of the model moves with its
    face. ``radii`` increase; ``bottom < radii[0]``, ``radii[-1] < top``."""
    radii: Sequence[float]
    elevation: Callable
    bottom: float
    top: float

    def __post_init__(self):
        r = [float(x) for x in self.radii]
        if not r or any(b <= a for a, b in zip(r[:-1], r[1:])):
            raise ValueError("radii must increase")
        if not float(self.bottom) < r[0] or not r[-1] < float(self.top):
            raise ValueError("bottom < radii[0] and radii[-1] < top")
        self.radii = tuple(r)

    @classmethod
    def from_interfaces(cls, interfaces, *, bottom: float, top: float):
        """``[(r, f), ...]`` (any order): ``f(lat, lon)`` the elevation (m, positive
        outward) of the interface at spherical radius ``r`` (m)."""
        pairs = sorted(((float(r), f) for r, f in interfaces), key=lambda x: x[0])

        def elevation(lat, lon):
            return np.stack([np.asarray(f(lat, lon), dtype=np.float64) for _, f in pairs])
        return cls([r for r, _ in pairs], elevation, bottom, top)

    @classmethod
    def transition_zone(cls, subtopo):
        """SPECFEM's stretch of the 220-771 km elements for the s362ani family
        (``add_topography_410_650``; the s362ani, s362wmani, s362ani_prem, s29ea and
        bkmns_glad models): the 400 km face moves to ``400 km + topo410``, the 670 km face
        to ``670 km + topo650``, linearly in between, to zero at 220 and 771 km.
        ``subtopo(colat, lon)`` is the model's ``model_s362ani_subtopo``: ``(topo410, topo650)``
        in km, positive for a depression, at geographic colatitude and longitude in
        degrees (SPECFEM passes them in single precision; the evaluator casts)."""
        from .constants import R220, R400, R670, R771

        def elevation(lat, lon):
            colat = 90.0 - np.asarray(lat, dtype=np.float64)
            t410, t650 = subtopo(colat, np.asarray(lon, dtype=np.float64))
            return -1000.0 * np.stack([np.asarray(t650, dtype=np.float64),
                                       np.asarray(t410, dtype=np.float64)])
        return cls((R670, R400), elevation, R771, R220)

    def displacement(self, r, lat, lon):
        """``(N,)`` radial displacement (m) of nodes at spherical radii ``r`` (m) and
        geographic ``lat``, ``lon``; zero outside ``[bottom, top]``. The elevation is
        evaluated for the nodes inside only."""
        r = np.asarray(r, dtype=np.float64)
        d = np.zeros(r.shape)
        inside = (r >= self.bottom) & (r <= self.top)
        if not inside.any():
            return d
        lat, lon = (np.broadcast_to(np.asarray(v, dtype=np.float64), r.shape)[inside]
                    for v in (lat, lon))
        e = np.asarray(self.elevation(lat, lon), dtype=np.float64)
        if e.shape != (len(self.radii), int(inside.sum())):
            raise ValueError(f"elevation returned {e.shape}, expected "
                             f"{(len(self.radii), int(inside.sum()))}")
        knots_r = (float(self.bottom),) + self.radii + (float(self.top),)
        knots_e = [np.zeros(e.shape[1])] + list(e) + [np.zeros(e.shape[1])]
        ri = r[inside]
        di = np.zeros(ri.shape)
        for ra, ea, rb, eb in zip(knots_r[:-1], knots_e[:-1], knots_r[1:], knots_e[1:]):
            seg = (ri >= ra) & (ri <= rb)       # SPECFEM's gamma within each segment
            g = (ri[seg] - ra) / (rb - ra)
            di[seg] = ea[seg] + g * (eb[seg] - ea[seg])
        d[inside] = di
        return d


@dataclass
class EarthShape:
    """SPECFEM's surface: ``ellipticity`` (``ELLIPTICITY``) and ``topography``
    (``TOPOGRAPHY``, a :class:`Topography`), both off by default (a sphere), and its
    moving internal discontinuities, ``internal_topography`` (an
    :class:`InternalTopography`, the 410/650 km topography of the s362ani family;
    none by default). ``one_crust``: the PREM density SPECFEM's ellipticity and gravity
    profiles integrate has one crust (its ``ONE_CRUST``, set by every model with a 3-D
    crust; :func:`~sweep.sem.globe.specfem.specfem_one_crust`)."""
    ellipticity: bool = False
    topography: Optional[Topography] = None
    one_crust: bool = False
    internal_topography: Optional[InternalTopography] = None

    @property
    def spherical(self) -> bool:
        """No node of a mesh moves: the surface is a sphere and no internal discontinuity
        moves (``one_crust`` is kept for the gravity)."""
        return (not self.ellipticity and self.topography is None
                and self.internal_topography is None)

    def surface_radius(self, lat, lon, theta, depth_m=None):
        """The non-dimensional radius of the surface above geographic ``lat``, ``lon``
        (geocentric colatitude ``theta``): ``1`` plus the topography, times the
        ellipticity factor -- read at ``r0 − depth`` for a source (``depth_m``), at
        ``r0`` for a station (``None``), as SPECFEM does."""
        r0 = np.ones(np.broadcast(np.asarray(lat), np.asarray(theta)).shape)
        if self.topography is not None:
            r0 = r0 + self.topography.elevation(lat, lon) / EARTH_R
        if self.ellipticity:
            r_eval = r0 if depth_m is None else r0 - np.asarray(depth_m, np.float64) / EARTH_R
            cost = np.cos(theta)
            p20 = 0.5 * (3.0 * cost * cost - 1.0)
            r0 = r0 * (1.0 - (2.0 / 3.0) * ellipticity(r_eval, self.one_crust) * p20)
        return r0

    def point_xyz(self, lat, lon, depth_m, *, source: bool):
        """``(..., 3)`` position (m) ``depth_m`` below the surface, SPECFEM's
        ``locate_sources`` (``source``) / ``locate_receivers`` target."""
        from .geo import angles
        th, ph = angles(lat, lon)
        d = np.asarray(depth_m, dtype=np.float64)
        r0 = self.surface_radius(lat, lon, th, d if source else None)
        r = r0 * EARTH_R - d          # m: a flat sphere's point is latlon_to_xyz's to the bit
        return np.stack([r * np.sin(th) * np.cos(ph), r * np.sin(th) * np.sin(ph),
                         r * np.cos(th)], -1)


def geographic_latlon(xyz):
    """Geographic latitude and longitude (degrees) of points ``(..., 3)``, SPECFEM's
    ``xyz_2_rlatlon_dble`` (geocentric colatitude to geographic with ``1/(1 − f)²``)."""
    from .anisotropy import radial_angles
    from .constants import ONE_MINUS_F_SQUARED
    from .geo import reduce_angles
    th, ph = radial_angles(xyz)
    th, ph = reduce_angles(th, ph)
    thg = 0.5 * np.pi - np.arctan((1.0 / ONE_MINUS_F_SQUARED) * np.cos(th)
                                  / np.maximum(1e-9, np.sin(th)))
    return (0.5 * np.pi - thg) * (180.0 / np.pi), ph * (180.0 / np.pi)


def stretch_points(xyz, shape: EarthShape):
    """Points ``(..., 3)`` (m) of a spherical Earth moved onto ``shape``, as SPECFEM's
    mesher (``compute_element_properties``, after the model is read at the spherical
    positions): the internal topography (``add_topography_410_650``, between 220 and
    771 km) and the surface topography (``add_topography``: above 220 km by the fraction
    ``(r − R220)/(R − R220)`` of the elevation) -- disjoint, both from the spherical
    radius -- then the ellipticity (``get_ellipticity``) of the points so moved. The GLL
    nodes themselves are moved (SPECFEM moves the 27 anchors and interpolates)."""
    from .anisotropy import radial_angles
    from .constants import R220
    p = np.asarray(xyz, dtype=np.float64)   # m; a point that does not move keeps its bits
    if shape.internal_topography is not None:
        r = np.sqrt((p * p).sum(-1))
        lat, lon = geographic_latlon(p)
        d = shape.internal_topography.displacement(r, lat, lon)
        moved = d != 0.0
        fac = np.ones_like(r)
        fac[moved] = 1.0 + d[moved] / r[moved]
        p = p * fac[..., None]
    if shape.topography is not None:
        r = np.sqrt((p * p).sum(-1)) / EARTH_R
        lat, lon = geographic_latlon(p)
        elev = shape.topography.elevation(lat, lon) / EARTH_R
        rb = R220 / EARTH_R
        above = r >= rb                     # only the crust and upper-mantle elements move
        fac = np.ones_like(r)
        fac[above] = 1.0 + (r[above] - rb) / (1.0 - rb) * elev[above] / r[above]
        p = p * fac[..., None]
    if shape.ellipticity:
        th, _, r = radial_angles(p, with_radius=True)
        p = p * ellipticity_factor(r, th, shape.one_crust)[..., None]
    return p


def mesh_shape(mesh) -> EarthShape:
    """The :class:`EarthShape` a mesh was built on (``labels['earth_shape']``; a sphere
    when absent)."""
    s = getattr(mesh, "labels", {}).get("earth_shape")
    return s if s is not None else EarthShape()
