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

These are constants of the run: no gradient reaches ``g``, and the ``ρ`` of the gravity terms is
the table's, not the model's. :class:`RadialGravity` is the differentiable form: a profile
``g(r)`` that is a tensor of its own, or the integral of the model's own density
(:meth:`RadialGravity.from_density`), with the model's ``ρ`` and ``κ`` in the terms.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from ..._float64 import float64_device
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
    pressure: ``−g`` at the CMB, ``+g`` at the ICB (there ``u·n = −u_r``). :meth:`radial`'s
    ``solid_g`` and ``fluid_g`` are ``(3, E, n, n, n)``, on the elements, whose density jumps."""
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

    @classmethod
    def radial(cls, profile, solid, fluid, ifc, rho_s, rho_f, kappa_f) -> "GlobeGravity":
        """The arrays of a :class:`RadialGravity` and the model's own density, differentiable
        in all of them (and in the nodes' positions). ``g`` is read at each node's radius, an
        elliptical mesh's brought back to the sphere as SPECFEM does. ``ρ g`` keeps each
        element's own density; ``ρ H`` enters the step only through its assembled product with
        ``w|J|``, so its nodal value is the ``w|J|``-weighted mean of the elements'."""
        from .shape import mesh_shape
        def field(mesh):
            work = float64_device(mesh.x_e.device)
            x = torch.stack([mesh.x_e, mesh.y_e, mesh.z_e]).to(work).double()
            r = torch.sqrt((x * x).sum(0).clamp_min(1.0))
            f = _spherical_factor(mesh, mesh_shape(mesh))
            layer = np.asarray(mesh.labels["layer_bounds"]) if "layer_bounds" in mesh.labels else None
            g, dg = profile.at(r if f is None else r / f, layer, mesh.labels.get("r_ref"))
            return x / r, r, g, dg
        on = lambda t, like: t.to(like.dtype).to(like.device)
        rh, r, g, dg = field(solid)
        rho = rho_s.to(r.device).double()
        out = {"solid_g": on(-(rho * g) * rh, rho_s)}
        g_r = g / r
        wJ = solid.w_jac.to(r.device).double()
        idx = solid.ibool.to(r.device).reshape(-1)
        node = lambda v: torch.zeros(solid.n_global, dtype=torch.float64, device=r.device).index_add(
            0, idx, (wJ * v).reshape(-1))
        W = node(torch.ones_like(wJ))
        rows = []
        for a, b in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)):
            H = (g_r - dg) * rh[a] * rh[b] - (g_r if a == b else 0.0)
            rows.append(node(rho * H) / W)
        out["solid_H"] = on(torch.stack(rows), rho_s)
        if fluid is None:
            out["fluid_g"], out["ifc_minus_g"] = rho_s.new_zeros((3, 0)), rho_s.new_zeros(0)
            return cls(**out)
        rh, r, g, _ = field(fluid)
        out["fluid_g"] = on(-(g * (rho_f / kappa_f).to(r.device).double()) * rh, rho_s)
        pick = lambda t: t.flatten(-3)[..., ifc.fluid_elem.to(r.device), ifc.fluid_slot.to(r.device)]
        out_r = (ifc.normal.detach().to(r.device).double() * pick(rh).detach().T).sum(-1) > 0
        gi = pick(g)
        out["ifc_minus_g"] = on(torch.where(out_r, -gi, gi), rho_s)
        return cls(**out)


def _spherical_factor(mesh, shape):
    """What an elliptical mesh multiplied its nodes' radii by, or ``None``: ``1 − ⅔ ε P2``, ``ε``
    at the undeformed radius (so a node that moves keeps it), ``P2`` at the node's own colatitude."""
    if not shape.ellipticity:
        return None
    from .shape import ellipticity
    x, y, z = (t.to(float64_device(t.device)).double() for t in (mesh.x_e, mesh.y_e, mesh.z_e))
    r2 = (x * x + y * y + z * z).clamp_min(1.0)
    r0 = mesh.labels.get("r_ref")
    r0 = torch.sqrt(r2).detach().cpu().numpy() if r0 is None else np.asarray(r0, dtype=np.float64)
    eps = torch.as_tensor(np.asarray(ellipticity(r0 / EARTH_R, shape.one_crust))).to(r2.device)
    return 1.0 - (2.0 / 3.0) * eps * (1.5 * z * z / r2 - 0.5)


class RadialGravity:
    """A radial gravity ``g(r)`` (m/s²) for ``GlobeSEM3D.build(gravity=...)``, differentiable.

    ``RadialGravity(r, g)``: linear between the radii ``r`` ``(K,)`` (m, increasing, from the
    centre or below the innermost node to the surface or above; constant slope beyond the
    ends), ``g`` ``(K,)`` a tensor, a parameter independent of the density. ``dg/dr`` is the
    slope of the interval on the element's side of a node, so put the radii of the density's
    jumps among ``r``. :meth:`prem` samples PREM's."""

    def __init__(self, r, g):
        self.r = torch.as_tensor(r, dtype=torch.float64).detach().cpu()
        self.g = torch.as_tensor(g, dtype=torch.float64) if not torch.is_tensor(g) else g
        if self.r.dim() != 1 or self.r.shape != self.g.shape or self.r.numel() < 2:
            raise ValueError("r and g must be 1-D, of one length, at least 2")
        if bool((self.r.diff() <= 0).any()):
            raise ValueError("r must increase")

    @classmethod
    def prem(cls, r=None, *, one_crust: bool = False, requires_grad: bool = False):
        """PREM's ``g`` at the radii ``r`` (default: PREM's discontinuities and every 20 km or
        less between them)."""
        if r is None:
            cuts = [lo * EARTH_R for lo, _, _ in _density_layers(one_crust)] + [EARTH_R]
            r = np.unique(np.concatenate([np.linspace(a, b, int(np.ceil((b - a) / 20e3)) + 1)
                                          for a, b in zip(cuts[:-1], cuts[1:])]))
        r = np.asarray(r, dtype=np.float64)
        g = gravity_nd(r / EARTH_R, one_crust)[0] * EARTH_R * _SCALE_T_INV2
        return cls(r, torch.tensor(g, dtype=torch.float64, requires_grad=requires_grad))

    @staticmethod
    def from_density(mesh, rho) -> "_DensityGravity":
        """``g(r) = 4πG/r² ∫₀ʳ ρ̄ s² ds`` of a model's density ``rho`` ``(E, n, n, n)`` on
        ``mesh`` (a :func:`~sweep.sem.globe.mesher.cubed_sphere_mesh`, all media)."""
        return _DensityGravity(mesh, rho)

    def at(self, r, layer=None, r_ref=None):
        """``(g, dg/dr)`` at the radii ``r`` ``(E, n, n, n)`` (m, a tensor). ``r_ref``, the
        nodes' radii on the undeformed mesh, picks their intervals, so that a node that moves
        keeps its side of a knot (a boundary carries the kink of ``g`` with it)."""
        with torch.no_grad():             # the side of a knot an element lies on
            q = r if r_ref is None else torch.as_tensor(np.asarray(r_ref)).to(r)
            mid = q.flatten(1).mean(1).view((-1,) + (1,) * (q.dim() - 1))
            i = torch.searchsorted(self.r.to(r.device), (q + 1e-6 * (mid - q)).contiguous())
            i = i.clamp(1, self.r.numel() - 1)
        rk, gk = self.r.to(r.device), self.g.to(float64_device(self.g.device)).double().to(r.device)
        slope = (gk[i] - gk[i - 1]) / (rk[i] - rk[i - 1])
        return gk[i - 1] + slope * (r - rk[i - 1]), slope


class _DensityGravity(RadialGravity):
    """:meth:`RadialGravity.from_density`. In each layer of the mesh the spherical mean ``ρ̄(r)``
    is the ``w|J|``-weighted least-squares polynomial of the layer's nodal densities (cubic, or
    the elements' order if lower); its mass is integrated exactly, ``dg/dr = 4πG ρ̄ − 2g/r``."""

    def __init__(self, mesh, rho):
        from .shape import mesh_shape
        if "layer_bounds" not in mesh.labels:
            raise ValueError("gravity='density' needs a mesh of cubed_sphere_mesh (its layers); "
                             "give another mesh's g as a RadialGravity(r, g)")
        work = float64_device(mesh.x_e.device)
        bounds = np.asarray(mesh.labels["layer_bounds"])
        self.bounds, inv = np.unique(bounds, axis=0, return_inverse=True)
        lay = torch.as_tensor(inv.reshape(-1), device=work)
        r = torch.sqrt(mesh.x_e ** 2 + mesh.y_e ** 2 + mesh.z_e ** 2).detach().to(work).double()
        f = _spherical_factor(mesh, mesh_shape(mesh))
        s = self._local(r if f is None else r / f.detach(), lay)
        n, wJ = min(3, mesh.n_order) + 1, mesh.w_jac.detach().to(work).double()
        P = torch.stack([s ** k for k in range(n)], -1)
        wP = (wJ[..., None] * P).flatten(1, 3)
        L = len(self.bounds)
        add = lambda v: torch.zeros((L,) + v.shape[1:], dtype=torch.float64, device=work).index_add(0, lay, v)
        G = add(torch.einsum("epk,epl->ekl", wP, P.flatten(1, 3)))
        b = add(torch.einsum("epk,ep->ek", wP, rho.to(work).double().flatten(1)))
        self.coef = torch.linalg.solve(G, b[..., None])[..., 0]                 # (L, n)
        top = self._mass(torch.ones(L, dtype=torch.float64, device=work), torch.arange(L, device=work))
        self.below = torch.cat([top.new_zeros(1), torch.cumsum(top, 0)[:-1]])

    def _ch(self, lay):
        b = torch.as_tensor(self.bounds, device=lay.device)
        return 0.5 * (b[:, 0] + b[:, 1])[lay], 0.5 * (b[:, 1] - b[:, 0])[lay]

    def _local(self, r, lay):
        c, h = self._ch(lay)
        v = (-1,) + (1,) * (r.dim() - 1)
        return (r - c.view(v)) / h.view(v)

    def _mass(self, s, lay):
        """``∫ ρ̄ r² dr`` from the bottom of layer ``lay`` to its local coordinate ``s``."""
        v = (-1,) + (1,) * (s.dim() - 1)
        c, h = (t.view(v) for t in self._ch(lay))
        a = self.coef[lay]
        I = lambda k: (s ** (k + 1) - (-1.0) ** (k + 1)) / (k + 1)
        return h * sum(a[:, k].view(v) * (c * c * I(k) + 2.0 * c * h * I(k + 1) + h * h * I(k + 2))
                       for k in range(a.shape[1]))

    def at(self, r, layer=None, r_ref=None):
        lay = torch.as_tensor(np.array([np.flatnonzero((self.bounds == b).all(1))[0]
                                        for b in layer]), device=r.device)
        s = self._local(r, lay)
        a, v = self.coef[lay], (-1,) + (1,) * (r.dim() - 1)
        rho = sum(a[:, k].view(v) * s ** k for k in range(a.shape[1]))
        fpg = 4.0 * math.pi * GRAV
        g = fpg * (self.below[lay].view(v) + self._mass(s, lay)) / r ** 2
        dg = fpg * rho - 2.0 * g / r
        near = r < 1e4                         # the centre: the limits of both
        return torch.where(near, fpg * rho * r / 3.0, g), torch.where(near, fpg * rho / 3.0, dg)
