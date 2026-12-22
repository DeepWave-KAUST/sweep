"""Self-gravitation in the Cowling approximation, as SPECFEM3D_GLOBE uses it
(``GRAVITY``): the background field ``g(r)`` of PREM's density acts on the
displacement; the perturbation of the gravitational potential is neglected.

``g(r) = 4πG m(r) / r²`` with ``m(r) = ∫₀ʳ ρ s² ds`` integrated exactly over PREM's density
polynomials (:func:`gravity_nd`; SPECFEM integrates a spline through 640 samples of the
same density, which is up to 1.8e-3 of ``g`` from this just above the CMB and 7e-4 at the
surface). The solver reads it from 70 000 tabulated radii at the nearest entry, as SPECFEM
does (:func:`gravity_tables`; an entry is within 7e-6 of ``g`` at a radius of the mantle):

* solid nodes: ``ρ_t (−g) r̂`` and the 6 entries of ``ρ_t H``, ``H`` the gradient of
  ``−g r̂`` (``−dg/dr`` along ``r̂``, ``−g/r`` across), ``ρ_t`` the table's density;
* fluid nodes: ``(−g / vp²) r̂`` (``ρ g / κ``), within 3 km of the CMB / ICB the value
  3 km inside the core;
* the CMB / ICB: ``g`` there, for the pressure ``p = ρ (−χ̈ − g u_r)``, ``u_r`` the
  radial displacement of the solid (SPECFEM dots with the upward normal on both
  interfaces: at the ICB that is minus the normal out of the fluid).

Units are SPECFEM's non-dimensional ones (radius ``R``, density ``ρ̄``, ``4πG → 4``); the
arrays of :class:`GlobeGravity` are SI. ``one_crust``: SPECFEM's ``ONE_CRUST``, set by every
model with a 3-D crust (:func:`~sweep.sem.globe.specfem.specfem_one_crust`): the lower crust
then has the upper crust's density (2.6 for 2.9 g/cm³ between 15 and 24.4 km deep), in
``g(r)`` and in the tables alike.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from .constants import EARTH_R, GRAV, RCMB, RHOAV, RICB, TOPO_MAXIMUM, NRAD_GRAVITY
from .prem import LAYER_INDEX, LAYERS, layer_of_radius, prem_iso

_SCALE_T_INV2 = math.pi * GRAV * RHOAV            # (1/s^2): g_SI = g_nd * R * this


def _density_layers(one_crust: bool = False):
    """PREM's density as ``[(x_bottom, x_top, coeffs)]``: polynomials in ``x = r / R`` of
    ``ρ / RHOAV``, layer by layer from the centre (``one_crust``: the lower crust with the
    upper crust's density); the top layer runs on above the surface."""
    out = []
    for name, rb, rt, rho, *_ in LAYERS:
        if one_crust and name == "lower_crust":
            rho = LAYERS[LAYER_INDEX["upper_crust"]][3]
        out.append((rb / EARTH_R, rt / EARTH_R, np.asarray(rho, np.float64) * (1000.0 / RHOAV)))
    return out


def radial_moment(x, p: int, one_crust: bool = False):
    """``∫₀ˣ ρ(s) sᵖ ds`` (``ρ / RHOAV``, ``x = r / R``) by the exact integral of PREM's
    polynomials, ``Σ_k a_k s^(k+p+1) / (k+p+1)`` layer by layer."""
    x = np.asarray(x, dtype=np.float64)
    total = np.zeros_like(x)
    for lo, hi, a in _density_layers(one_crust):
        e = np.arange(a.size) + p + 1
        prim = lambda s: (a * np.power.outer(s, e) / e).sum(-1)
        upto = np.clip(x, lo, hi)
        total = total + np.where(x > lo, prim(upto) - prim(np.full_like(x, lo)), 0.0)
    return total


def enclosed_mass(x, one_crust: bool = False):
    """``∫₀ˣ ρ s² ds`` (:func:`radial_moment` with ``p = 2``)."""
    return radial_moment(x, 2, one_crust)


def density_nd(x, one_crust: bool = False):
    """``ρ / RHOAV`` of PREM at ``x = r / R`` (the layer the radius falls in, ``(bottom, top]``)."""
    x = np.asarray(x, dtype=np.float64)
    layer = layer_of_radius(x * EARTH_R)
    out = np.zeros_like(x)
    for i, (_, _, a) in enumerate(_density_layers(one_crust)):
        out = np.where(layer == i, np.polynomial.polynomial.polyval(x, a), out)
    return out


def gravity_nd(x, one_crust: bool = False):
    """``(g, dg/dx)`` of PREM's spherical Earth at ``x = r / R``, in units of ``R π G ρ̄``
    (so ``4πG → 4``): ``g = 4 m(x) / x²``, ``dg/dx = 4 ρ − 2 g / x``; at the centre ``g → 0``,
    ``dg/dx → 4 ρ(0) / 3``."""
    x = np.asarray(x, dtype=np.float64)
    m = enclosed_mass(x, one_crust)
    rho = density_nd(x, one_crust)
    safe = np.where(x > 0.0, x, 1.0)
    g = np.where(x > 0.0, 4.0 * m / safe ** 2, 0.0)
    dg = np.where(x > 0.0, 4.0 * rho - 2.0 * g / safe, 4.0 * rho / 3.0)
    return g, dg


@dataclass
class GravityTables:
    """SPECFEM's 70 000-entry tables (non-dimensional): ``r``, ``minus_g``,
    ``minus_dg``, ``rho``, ``minus_rho_g_over_kappa`` (fluid, clamped near the
    CMB/ICB), and ``g_cmb``, ``g_icb``."""
    r: np.ndarray
    minus_g: np.ndarray
    minus_dg: np.ndarray
    rho: np.ndarray
    minus_rho_g_over_kappa: np.ndarray
    g_cmb: float
    g_icb: float
    range_max: float

    def index(self, r_nd):
        """SPECFEM's nearest entry (0-based) for non-dimensional radii."""
        i = np.floor(np.asarray(r_nd) / self.range_max * float(NRAD_GRAVITY) + 0.5).astype(np.int64)
        return np.clip(i, 1, NRAD_GRAVITY) - 1


def gravity_tables(one_crust: bool = False, *, cmb: float = RCMB, icb: float = RICB) -> GravityTables:
    """Radial tables of ``NRAD_GRAVITY`` entries up to ``TOPO_MAXIMUM`` above the surface,
    read at the nearest entry as SPECFEM's ``prepare_gravity`` reads its own: ``g`` and
    ``dg/dr`` of PREM (:func:`gravity_nd`, the exact integral of its density), its density,
    and ``−g/vp²`` for the fluid, which within 3 km of the CMB / ICB takes the value of the
    entry 3 km inside the core, and ``g`` at the CMB and the ICB for the coupling. Non-dimensional
    (radii in earth radii, ``g`` in units of ``R π G ρ̄``: multiply by ``EARTH_R · π · G · RHOAV``
    for m/s²); ``one_crust``: the lower crust with the upper crust's density. ``cmb``, ``icb``
    (m): where the mesh's core boundaries are -- PREM's by default; a mesh of another 1-D
    reference model (IASP91's CMB at 3482 km, say) has its own, and SPECFEM clamps and reads
    ``g`` at those (:func:`~sweep.sem.globe.specfem.specfem_interface_radii`)."""
    top = 1.0 + TOPO_MAXIMUM / EARTH_R
    n = NRAD_GRAVITY
    x = top * np.arange(1, n + 1, dtype=np.float64) / n
    g, dg = gravity_nd(x, one_crust)
    r_m = x * EARTH_R
    model = prem_iso(r_m, layer_of_radius(np.minimum(r_m, EARTH_R)), one_crust=one_crust)
    v_unit = EARTH_R * math.sqrt(_SCALE_T_INV2)
    fluid = -g / (model["vp"] / v_unit) ** 2
    tab = GravityTables(r=x, minus_g=-g, minus_dg=-dg, rho=model["rho"] / RHOAV,
                        minus_rho_g_over_kappa=fluid, g_cmb=0.0, g_icb=0.0, range_max=top)
    near_cmb = fluid[tab.index(np.array([(cmb - 3e3) / EARTH_R]))[0]]
    near_icb = fluid[tab.index(np.array([(icb + 3e3) / EARTH_R]))[0]]
    fluid = np.where(r_m > cmb - 3e3, near_cmb, np.where(r_m < icb + 3e3, near_icb, fluid))
    g_ifc, _ = gravity_nd(np.array([cmb, icb]) / EARTH_R, one_crust)
    tab.minus_rho_g_over_kappa = fluid
    tab.g_cmb, tab.g_icb = float(g_ifc[0]), float(g_ifc[1])
    return tab


@dataclass
class GlobeGravity:
    """Cowling gravity on the solver's nodes (SI): ``solid_g`` ``(3, n_solid)`` =
    ``ρ (−g) r̂``, ``solid_H`` ``(6, n_solid)`` (xx yy zz xy xz yz) = ``ρ H``,
    ``fluid_g`` ``(3, n_fluid)`` = ``(−g/vp²) r̂``, and per CMB/ICB point
    ``ifc_minus_g`` ``(P,)``, the factor of ``u·n`` (``n`` out of the fluid) in the
    pressure: ``−g`` at the CMB, ``+g`` at the ICB (there ``u·n = −u_r``)."""
    solid_g: torch.Tensor
    solid_H: torch.Tensor
    fluid_g: torch.Tensor
    ifc_minus_g: torch.Tensor

    @classmethod
    def specfem(cls, solid_xyz, solid_is_ic, fluid_xyz, ifc_is_cmb, *, dtype=torch.float64,
                device="cpu", ellipticity: bool = False, one_crust: bool = False,
                interface_radii=None) -> "GlobeGravity":
        """SPECFEM's arrays for nodes at ``solid_xyz`` ``(n_s, 3)`` (m; ``solid_is_ic``
        the inner-core ones), ``fluid_xyz`` ``(n_f, 3)``, and CMB/ICB points. With
        ``ellipticity`` the tables are read at the spherical radius of each node
        (``revert_ellipticity_rtheta``), the ``1/r`` of ``H`` keeps the node's own;
        ``one_crust`` SPECFEM's ``ONE_CRUST`` (tables and ellipticity); ``interface_radii``
        ``(r_cmb, r_icb)`` (m) the mesh's core boundaries (:func:`gravity_tables`), PREM's if ``None``."""
        from .anisotropy import radial_angles
        from .geo import radial_frame
        from .shape import revert_ellipticity
        cmb, icb = interface_radii if interface_radii is not None else (RCMB, RICB)
        tab = gravity_tables(one_crust, cmb=float(cmb), icb=float(icb))
        out = {}
        sx = np.asarray(solid_xyz, dtype=np.float64)
        th, ph, rr = radial_angles(sx, with_radius=True)
        rr = np.where(np.asarray(solid_is_ic) & (rr < 100.0 / EARTH_R), 100.0 / EARTH_R, rr)
        i = tab.index(revert_ellipticity(rr, th, one_crust) if ellipticity else rr)
        rho, mg, mdg = tab.rho[i], tab.minus_g[i], tab.minus_dg[i]
        r_hat = radial_frame(th, ph)[0].T                                    # (3, n_s)
        gs = (rho * mg) * r_hat
        # the Hessian of a radial potential: H = (−dg) r̂r̂ᵀ + (−g/r)(I − r̂r̂ᵀ)
        P = r_hat[:, None] * r_hat[None, :]                                   # (3, 3, n_s)
        H = rho * (mdg * P + (mg / rr) * (np.eye(3)[:, :, None] - P))
        H = np.stack([H[0, 0], H[1, 1], H[2, 2], H[0, 1], H[0, 2], H[1, 2]])
        # SI: rho g in (kg/m^3)(m/s^2), rho H in (kg/m^3)(1/s^2)
        out["solid_g"] = gs * (RHOAV * EARTH_R * _SCALE_T_INV2)
        out["solid_H"] = H * (RHOAV * _SCALE_T_INV2)
        fx = np.asarray(fluid_xyz, dtype=np.float64)
        th, ph, rr = radial_angles(fx, with_radius=True)
        fac = tab.minus_rho_g_over_kappa[tab.index(revert_ellipticity(rr, th, one_crust)
                                                   if ellipticity else rr)]
        out["fluid_g"] = fac * radial_frame(th, ph)[0].T / EARTH_R
        mgi = np.where(np.asarray(ifc_is_cmb), -tab.g_cmb, tab.g_icb)    # -g u_r, both
        out["ifc_minus_g"] = mgi * (EARTH_R * _SCALE_T_INV2)
        t = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=device)
        return cls(**{k: t(v) for k, v in out.items()})
