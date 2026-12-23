"""Element-local SEM operators for 2-D elastic on a Quad9 deformed mesh.

Mathematically identical to ``ElasticSEM2D`` on a :class:`Quad4Mesh`:

    ρ ∂²u/∂t² = ∇ · σ + f
    σ        = C : ε(u)

The only structural difference is the mesh geometry: Quad9 elements have
per-GLL Jacobian ``J(ξ, η)`` and its inverse, so every spatial-derivative
chain rule gains cross terms

    ∂/∂x = (∂ξ/∂x) ∂/∂ξ + (∂η/∂x) ∂/∂η
    ∂/∂z = (∂ξ/∂z) ∂/∂ξ + (∂η/∂z) ∂/∂η .

Boundaries
----------
- Traction-free top surface is a *natural* BC (the boundary integral drops).
- Outgoing waves: **C-PML** (``cpml`` set) — the 2nd-order displacement form of
  Xie, Komatitsch, Martin & Matzen (2014), the scheme SPECFEM2D runs, with
  (a) asymmetric strain stretching, (b) a non-symmetric stress divergence, and
  (c) the acceleration/mass damping contribution.  This
  last LHS term is what makes the 2nd-order displacement CPML stable; see
  :mod:`sweep.sem.cpml.elastic`.  With ``cpml=None`` the domain is a bare
  reflecting box.

Index convention (matches :mod:`sweep.sem.basis.quad9`):
    inv_J[..., 0, 0] = ∂ξ/∂x       inv_J[..., 0, 1] = ∂ξ/∂z
    inv_J[..., 1, 0] = ∂η/∂x       inv_J[..., 1, 1] = ∂η/∂z
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Optional

import torch

from .._assembly import assemble, contract, phys_grads
from ..cpml.band import active_elements, element_split
from ..cpml.elastic import ElasticCPMLProfile, build_elastic_cpml
from ..fields import DerivedInitState, FieldSpec, check_element_arrays
from ..mesh.domains import DomainMask, masked_inv_mass
from ..mesh.quad9 import Quad9Mesh
from ..receivers import solid_receivers


_S_NAMES = ("Sx0", "Sx1", "Sx2", "Sz0", "Sz1", "Sz2", "La1", "La2", "La3", "La4")
_TRIPLES = ("zx1", "zx2", "xz1", "xz2", "l1", "l2")


def layer_coefficients(get):
    """The C-PML coefficients of a profile grouped for the step (``get(name)`` returns the
    field ``name`` on the elements the step runs on):

    * ``along_x``, ``along_z``: for the derivatives along that axis, the three coefficients
      of the stretch ratio ``s_b / s_a`` (``b`` the other axis) and the three
      recursive-convolution weights of its two memories, each weight ``(..., 2)`` over the
      poles of the ratio -- ``(ratio, weights)``;
    * ``displ``: the weights of the two displacement memories, each ``(..., 2)``;
    * ``inertia``: the four coefficients of ``s_x s_z`` on the inertia.
    """
    poles = lambda *names: tuple(torch.stack([get(n)[j] for n in names], dim=-1)
                                 for j in range(3))
    ratio = lambda axis: tuple(get(f"S{axis}{j}") for j in range(3))
    return {
        "along_x": (ratio("x"), poles("zx1", "zx2")),
        "along_z": (ratio("z"), poles("xz1", "xz2")),
        "displ": poles("l1", "l2"),
        "inertia": tuple(get(f"La{j}") for j in (1, 2, 3, 4)),
    }


def _band_split(mesh, cp, mask_e, split):
    """The C-PML band split of ``cp`` (see :mod:`sweep.sem.cpml.band`): the
    dataclass fields ``band_elements``, ``interior_elements``, ``_band`` (the
    geometry and every C-PML coefficient on the band) and ``_inner`` (the
    geometry on the interior). Unsplit, ``_band`` holds the full arrays."""
    E = mesh.n_elements
    coefs = ([(getattr(cp, n), 1.0 if n in ("Sx0", "Sz0") else 0.0) for n in _S_NAMES]
             + [(t, 0.0) for n in _TRIPLES for t in getattr(cp, n)])
    band, inner = element_split(active_elements(coefs, E), split)
    geom = {"ibool": mesh.ibool, "w_J": mesh.w_jac,
            "ixx": mesh.inv_J[..., 0, 0], "ixz": mesh.inv_J[..., 0, 1],
            "iex": mesh.inv_J[..., 1, 0], "iez": mesh.inv_J[..., 1, 1], "mask": mask_e}
    every = inner.numel() == 0
    take = lambda rows: {k: (v if v is None or every else v[rows]) for k, v in geom.items()}
    pick = (lambda t: t) if every else (lambda t: t[band])
    on_band = take(band)
    on_band.update({n: pick(getattr(cp, n)) for n in _S_NAMES})
    on_band.update({n: tuple(pick(t) for t in getattr(cp, n)) for n in _TRIPLES})
    on_band.update(layer_coefficients(on_band.__getitem__))
    return dict(band_elements=band, interior_elements=inner, _band=on_band,
                _inner=None if every else {k: (None if v is None else v[inner])
                                           for k, v in geom.items()})


@dataclass
class ElasticSEM2DDeformed(DerivedInitState):
    """Elastic SEM on a deformed Quad9 mesh."""

    # what picks this class: see sweep.sem.equations.find; a subclass states
    # only what differs from its bases
    traits = dict(physics="elastic", symmetry="iso", attenuation=None, formulation="displacement")

    # ---- Field specification: the positional state layout (see fields.py) ---- #
    # Memory layout: 4 displacement levels + 4 strain-memory + 2 displ-memory.
    # The 6 memory fields each carry their two recursive convolutions in a
    # trailing length-2 axis, on the C-PML band elements only (``band2``: they
    # are identically zero everywhere else); none without a ``cpml``.
    field_specs: ClassVar[list] = [
        FieldSpec("u_x", supports_source=True, supports_receiver=True,
                  seis_key="seis_x", snap_key="snapshots_x"),
        FieldSpec("u_z", supports_source=True, supports_receiver=True,
                  seis_key="seis_z", snap_key="snapshots_z"),
        FieldSpec("u_x_prev", internal=True),
        FieldSpec("u_z_prev", internal=True),
        FieldSpec("r_dux_dx", internal=True, boundary_related=True, layout="band2"),
        FieldSpec("r_dux_dz", internal=True, boundary_related=True, layout="band2"),
        FieldSpec("r_duz_dx", internal=True, boundary_related=True, layout="band2"),
        FieldSpec("r_duz_dz", internal=True, boundary_related=True, layout="band2"),
        FieldSpec("r_displ_x", internal=True, boundary_related=True, layout="band2"),
        FieldSpec("r_displ_z", internal=True, boundary_related=True, layout="band2"),
    ]

    # FD-aligned receiver components: particle velocity from the displacement trace: v = u_dot.
    derived_receiver_types: ClassVar[dict] = {"vx": ("u_x", "velocity"), "vz": ("u_z", "velocity")}
    # strain, rotation, pressure / particle motion at a point (sweep.sem.receivers)
    spatial_receiver_types: ClassVar[dict] = solid_receivers(("u_x", "u_z"))

    mesh: Quad9Mesh
    vp_e: torch.Tensor                # (E, ngll, ngll)
    vs_e: torch.Tensor
    rho_e: torch.Tensor

    mass: torch.Tensor                # (n_global,) — Σ_e ρ · w_α w_β · |J(ξ, η)|
    _inv_M: torch.Tensor              # (n_global,) — 1 / (mass + the C-PML's dt/2 term)
    cpml: Optional[ElasticCPMLProfile]  # displacement C-PML, opt-in

    # Element-local Lamé and Jacobian-weight bundles precomputed once.
    _D: torch.Tensor                  # (ngll, ngll)
    _lam: torch.Tensor                # (E, ngll, ngll)
    _mu: torch.Tensor
    _lam2mu: torch.Tensor
    _w_J: torch.Tensor                # w_α w_β · |J|
    _w_rho_J: torch.Tensor            # w_α w_β · |J| · ρ  (element mass, CPML accel)
    _ixx: torch.Tensor                # inv_J[..., 0, 0]  ≡  ∂ξ/∂x
    _ixz: torch.Tensor                # ∂ξ/∂z
    _iex: torch.Tensor                # ∂η/∂x
    _iez: torch.Tensor                # ∂η/∂z

    # Domain restriction (fluid–solid coupling): assemble over the solid elements
    # only; **u** on nodes outside them is a dead DOF pinned to exactly 0.
    # ``None`` = the whole mesh is solid (the standalone behaviour).
    domain: Optional[DomainMask] = None
    _mask_e: Optional[torch.Tensor] = None    # (E, 1, 1) 0/1
    _alive: Optional[torch.Tensor] = None     # (n_global,) bool

    # The C-PML band split (with a ``cpml``; see sweep.sem.cpml.band): the
    # elements any C-PML coefficient reaches, ascending -- the rows of the six
    # band2 memory fields -- and the interior ones, with the geometry and C-PML
    # coefficients the step needs on each. The model arrays are taken in the
    # step instead, so autograd (and every swap of them for leaves) sees them.
    band_elements: Optional[torch.Tensor] = None
    interior_elements: Optional[torch.Tensor] = None
    _band: Optional[dict] = None
    _inner: Optional[dict] = None

    @classmethod
    def build(
        cls,
        mesh: Quad9Mesh,
        vp_e: torch.Tensor,
        vs_e: torch.Tensor,
        rho_e: torch.Tensor,
        *,
        cpml: Optional[ElasticCPMLProfile] = None,
        domain: Optional[DomainMask] = None,
        band_split: Optional[bool] = None,
    ) -> "ElasticSEM2DDeformed":
        """``domain`` restricts the solid to its elastic elements (fluid–solid
        coupling): the operators are assembled over those only and **u** outside
        them is a dead DOF pinned to exactly 0. ``None`` = the whole mesh.
        ``band_split`` runs the C-PML terms on the absorbing band elements only
        (``None``: when the mesh is large enough to pay; see
        :mod:`sweep.sem.cpml.band`)."""
        check_element_arrays(mesh, vp_e=vp_e, vs_e=vs_e, rho_e=rho_e)
        device, dtype = vp_e.device, vp_e.dtype

        mu  = rho_e * vs_e * vs_e
        lam = rho_e * (vp_e * vp_e - 2.0 * vs_e * vs_e)
        lam2mu = lam + 2.0 * mu

        if domain is None:
            mask_e = torch.ones((mesh.n_elements, 1, 1), dtype=dtype, device=device)
            alive = torch.ones(mesh.n_global, dtype=torch.bool, device=device)
        else:
            if cpml is not None:
                # freeze every CPML memory recursion on the fluid elements —
                # see cpml.elastic.mask_elastic_profile. (The corner-PML-on-
                # interface restriction is enforced by the COUPLED equation's
                # build, which knows the interface.)
                from ..cpml.elastic import mask_elastic_profile
                cpml = mask_elastic_profile(cpml, domain.is_elastic)
            mask_e = domain.elem_weight("elastic", vp_e)
            alive = domain.node_in_elastic

        # Mass: M[g] = Σ_{e ∈ solid} ρ · w_α w_β · |J(ξ, η)| — per-GLL Jacobian.
        m_e = mesh.w_jac * rho_e * mask_e
        mass = torch.zeros(mesh.n_global, dtype=dtype, device=device)
        mass.index_add_(0, mesh.ibool.reshape(-1), m_e.reshape(-1))
        # dt/2 times the velocity coefficient of the layer's inertia term
        # (La1 = d_x + d_z) goes into the mass the step divides by, as SPECFEM2D's
        # Newmark scheme has it: with the step's La1·v on the backward-difference velocity, the
        # damping is centred in time -- second order, no CFL lost to the layer.
        step_mass = mass
        if cpml is not None:
            pml = torch.zeros_like(mass).index_add_(
                0, mesh.ibool.reshape(-1), (m_e * cpml.La1).reshape(-1))
            step_mass = mass + 0.5 * cpml.dt * pml

        return cls(
            mesh=mesh, vp_e=vp_e, vs_e=vs_e, rho_e=rho_e,
            mass=mass, _inv_M=masked_inv_mass(step_mass, alive), cpml=cpml,
            domain=domain, _mask_e=mask_e, _alive=alive,
            _D=mesh.deriv,
            _lam=lam, _mu=mu, _lam2mu=lam2mu,
            _w_J=mesh.w_jac, _w_rho_J=m_e,
            _ixx=mesh.inv_J[..., 0, 0], _ixz=mesh.inv_J[..., 0, 1],
            _iex=mesh.inv_J[..., 1, 0], _iez=mesh.inv_J[..., 1, 1],
            **(_band_split(mesh, cpml, mask_e, band_split) if cpml is not None else {}),
        )

    # ------------------------------------------------------------------ #
    # Bare (no-CPML) stiffness K · (u_x, u_z) → (R_x, R_z)
    # ------------------------------------------------------------------ #
    def stiffness_apply(
        self,
        u_x_global: torch.Tensor,
        u_z_global: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        d_ux_dx, d_ux_dz, d_uz_dx, d_uz_dz = self._element_derivatives(
            u_x_global, u_z_global)

        sigma_xx = self._lam2mu * d_ux_dx + self._lam   * d_uz_dz
        sigma_zz = self._lam   * d_ux_dx + self._lam2mu * d_uz_dz
        sigma_xz = self._mu * (d_ux_dz + d_uz_dx)
        # symmetric: σ_zx == σ_xz
        return self._assemble_stress(sigma_xx, sigma_zz, sigma_xz, sigma_xz,
                                     u_x_global)

    def _element_derivatives(self, u_x_global, u_z_global):
        """Element-local physical derivatives ∂u/∂x, ∂u/∂z at every GLL."""
        return tuple(phys_grads(self._D, self.mesh.ibool, self._ixx, self._ixz,
                                self._iex, self._iez, u_x_global, u_z_global))

    def _assemble_stress(self, sigma_xx, sigma_zz, sigma_xz, sigma_zx, like_x):
        """Weak-form flux ∫ ∇v : σ + assembly (possibly non-symmetric stress).

        ``accel_x`` is the divergence of the row ``[σ_xx (x-flux), σ_zx (z-flux)]``
        and ``accel_z`` of ``[σ_xz (x-flux), σ_zz (z-flux)]`` (the C-PML's flux is
        not symmetric); for symmetric σ pass ``σ_zx = σ_xz``.
        """
        g = {"w_J": self._w_J, "ixx": self._ixx, "ixz": self._ixz,
             "iex": self._iex, "iez": self._iez, "mask": self._mask_e}
        return assemble(self._divergence_e(sigma_xx, sigma_zz, sigma_xz, sigma_zx, g),
                        self.mesh.ibool, like_x)

    def _divergence_e(self, sigma_xx, sigma_zz, sigma_xz, sigma_zx, g):
        """The element-local weak-form divergence ``(E_s, ngll, ngll, 2)`` of
        :meth:`_assemble_stress` on the elements whose geometry is ``g``."""
        w_J, ixx, ixz, iex, iez = g["w_J"], g["ixx"], g["ixz"], g["iex"], g["iez"]
        F_x_beta  = w_J * (sigma_xx * ixx + sigma_zx * ixz)
        F_x_alpha = w_J * (sigma_xx * iex + sigma_zx * iez)
        F_z_beta  = w_J * (sigma_xz * ixx + sigma_zz * ixz)
        F_z_alpha = w_J * (sigma_xz * iex + sigma_zz * iez)
        # batched D^T contraction (2 einsums vs 4) + single scatter for R_x,R_z.
        F_beta  = torch.stack([F_x_beta, F_z_beta], dim=-1)        # (E,ngll,ngll,2)
        F_alpha = torch.stack([F_x_alpha, F_z_alpha], dim=-1)
        R_e = (contract("db,eadk->eabk", self._D, F_beta)
               + contract("ga,egbk->eabk", self._D, F_alpha))  # (E,ngll,ngll,2)
        if g["mask"] is not None:               # domain restriction (see build)
            R_e = R_e * g["mask"].unsqueeze(-1)
        return R_e

    def _grads(self, U_e, g):
        """``(∂/∂x, ∂/∂z)`` of the element-gathered fields ``U_e``
        ``(E_s, ngll, ngll, K)`` on the elements whose geometry is ``g``."""
        dU_dxi  = contract("bg,eagk->eabk", self._D, U_e)
        dU_deta = contract("ag,egbk->eabk", self._D, U_e)
        ixx, ixz, iex, iez = (g[k].unsqueeze(-1) for k in ("ixx", "ixz", "iex", "iez"))
        return ixx * dU_dxi + iex * dU_deta, ixz * dU_dxi + iez * dU_deta

    # ================================================================== #
    # The displacement C-PML step (Xie, Komatitsch, Martin & Matzen 2014).
    # ================================================================== #
    @staticmethod
    def _convolve(mem, weights, f, f_old):
        """One step of the two memories ``mem (..., 2)`` of ``f``: each a recursive
        convolution over ``f`` now and a step back."""
        keep, now, old = weights
        return keep * mem + now * f.unsqueeze(-1) + old * f_old.unsqueeze(-1)

    def _ratio_on(self, d, d_old, mem, along):
        """``(s_b / s_a) d`` for a derivative ``d`` along axis ``a`` (``b`` the other
        axis): ``d`` plus its two memories, one per pole of the ratio. Returns it with
        the memories stepped (the stepped ones are the ones used)."""
        (q_now, q_first, q_second), weights = along
        mem = self._convolve(mem, weights, d, d_old)
        return q_now * d + q_first * mem[..., 0] + q_second * mem[..., 1], mem

    def _layer_terms(self, d_x, d_z, U, mem, cp, lam, mu, lam2mu, w_rho_J, dt):
        """The stretched equation on the layer's elements. With ``s_a(w) = 1 + d_a /
        (alpha_a + i w)`` the stretch of axis ``a`` and ``b`` the other axis, multiplying
        ``rho (i w)^2 u_c = sum_a (1 / s_a) d_a sigma_ca`` by ``s_x s_z`` gives

            rho s_x s_z (i w)^2 u_c = sum_a d_a P_ca,     P_ca = s_b sigma_ca,

        and Hooke's law on the stretched strains ``(1 / s_a) d_a u_c`` makes the flux

            P_cc = (lam + 2 mu) Q_cc + lam G_bb,          P_cb = mu (G_bc + Q_cb),

        ``G_ca = d_a u_c`` the gradient and ``Q_ca = (s_b / s_a) G_ca`` the gradient with
        the stretch ratio on it (:meth:`_ratio_on`). ``P`` is not symmetric: ``P_xz``
        loads ``u_x`` and ``P_zx`` loads ``u_z``. The inertia's ``s_x s_z`` leaves, beside
        the acceleration the step takes, a velocity term, a displacement term and two
        memories of the displacement.

        ``d_x, d_z, U (..., 4)``: the derivatives and values of ``(u_x, u_z)`` now, then a
        step back; ``mem`` the six memory fields in the state's order; ``cp`` the groups
        of :func:`layer_coefficients`. Returns ``((P_xx, P_xz, P_zx, P_zz), inertia,
        memories)``, the inertia term ``(..., 2)`` weighted by ``w_rho_J``."""
        m_xx, m_xz, m_zx, m_zz, m_x, m_z = mem
        G_xx, G_zx, G_xz, G_zz = d_x[..., 0], d_x[..., 1], d_z[..., 0], d_z[..., 1]
        Q_xx, m_xx = self._ratio_on(G_xx, d_x[..., 2], m_xx, cp["along_x"])
        Q_zx, m_zx = self._ratio_on(G_zx, d_x[..., 3], m_zx, cp["along_x"])
        Q_xz, m_xz = self._ratio_on(G_xz, d_z[..., 2], m_xz, cp["along_z"])
        Q_zz, m_zz = self._ratio_on(G_zz, d_z[..., 3], m_zz, cp["along_z"])
        P = (lam2mu * Q_xx + lam * G_zz, mu * (G_zx + Q_xz),
             mu * (G_xz + Q_zx), lam2mu * Q_zz + lam * G_xx)

        c_vel, c_displ, c_first, c_second = cp["inertia"]
        terms = []
        for c, m in ((0, m_x), (1, m_z)):
            u, u_old = U[..., c], U[..., 2 + c]
            m = self._convolve(m, cp["displ"], u, u_old)
            terms.append((w_rho_J * (c_vel * ((u - u_old) / dt) + c_displ * u
                                     + c_first * m[..., 0] + c_second * m[..., 1]), m))
        (a_x, m_x), (a_z, m_z) = terms
        return P, torch.stack([a_x, a_z], dim=-1), (m_xx, m_xz, m_zx, m_zz, m_x, m_z)

    def _step_cpml(self, u_x_now, u_z_now, u_x_prev, u_z_prev,
                   r_dux_dx, r_dux_dz, r_duz_dx, r_duz_dz,
                   r_displ_x, r_displ_z, b_x, b_z, dt):
        """One C-PML step, split by element (see :mod:`sweep.sem.cpml.band`): the
        bare stiffness on the interior, the stretched equation (:meth:`_layer_terms`)
        on the band.

        The six memories are this equation's ``band2`` fields, on the band rows.
        A caller that keeps them on every element (``AcousticElasticSEM2D``)
        passes those and gets them back with the band rows updated."""
        mem = (r_dux_dx, r_dux_dz, r_duz_dx, r_duz_dz, r_displ_x, r_displ_z)
        eb = self.band_elements
        every = mem[0].shape[0] != eb.numel()
        R_b, new = self._band_residual(u_x_now, u_z_now, u_x_prev, u_z_prev,
                                       tuple(m[eb] for m in mem) if every else mem, dt)
        acc = torch.zeros_like(u_x_now).unsqueeze(-1).repeat(1, 2)
        if self._inner is not None:                    # split: the interior's bare share
            R_i = self._interior_residual(u_x_now, u_z_now)
            acc = acc.index_add(0, self._inner["ibool"].reshape(-1), R_i.reshape(-1, 2))
        acc = acc.index_add(0, self._band["ibool"].reshape(-1), R_b.reshape(-1, 2))
        R_x, R_z = acc.unbind(-1)

        # leap-frog update (kappa = 1: the raw mass; R carries the layer's inertia term)
        dt2, inv_M = dt * dt, self._inv_M
        u_x_next = 2.0 * u_x_now - u_x_prev + dt2 * inv_M * (-R_x + b_x)
        u_z_next = 2.0 * u_z_now - u_z_prev + dt2 * inv_M * (-R_z + b_z)
        if every:
            new = tuple(m.index_copy(0, eb, n) for m, n in zip(mem, new))
        return (u_x_next, u_z_next, *new)

    def _interior_residual(self, u_x, u_z):
        """``K u`` on the interior elements, element-local ``(E_i, ngll, ngll, 2)``:
        every C-PML coefficient is a no-op there, so this is the bare stiffness."""
        g, ei = self._inner, self.interior_elements
        dU_dx, dU_dz = self._grads(torch.stack([u_x, u_z], dim=-1)[g["ibool"]], g)
        dux_dx, duz_dx = dU_dx[..., 0], dU_dx[..., 1]
        dux_dz, duz_dz = dU_dz[..., 0], dU_dz[..., 1]
        lam, mu, lam2mu = self._lam[ei], self._mu[ei], self._lam2mu[ei]
        sig_xx = lam2mu * dux_dx + lam * duz_dz
        sig_zz = lam * dux_dx + lam2mu * duz_dz
        sig_xz = mu * (dux_dz + duz_dx)
        return self._divergence_e(sig_xx, sig_zz, sig_xz, sig_xz, g)

    def _band_residual(self, u_x_now, u_z_now, u_x_prev, u_z_prev, mem, dt):
        """The C-PML step on the band elements: ``(R, memories)``, ``R`` element-local
        ``(E_b, ngll, ngll, 2)`` with the layer's inertia term included."""
        cp, eb = self._band, self.band_elements
        pick = (lambda t: t) if self._inner is None else (lambda t: t[eb])
        # the displacement now and a step back, gathered once: (E_b, ngll, ngll, 4)
        U = torch.stack([u_x_now, u_z_now, u_x_prev, u_z_prev], dim=-1)[cp["ibool"]]
        d_x, d_z = self._grads(U, cp)
        (P_xx, P_xz, P_zx, P_zz), inertia, mem = self._layer_terms(
            d_x, d_z, U, mem, cp,
            pick(self._lam), pick(self._mu), pick(self._lam2mu), pick(self._w_rho_J), dt)
        R = self._divergence_e(P_xx, P_zz, P_zx, P_xz, cp)
        return R + inertia, mem

    # ================================================================== #
    # SEMPropagator interface: positional init_state + step.
    # State layout = (u_x, u_z, u_x_prev, u_z_prev, r_dux_dx, r_dux_dz,
    #                 r_duz_dx, r_duz_dz, r_displ_x, r_displ_z) per field_specs.
    # ================================================================== #
    def step(self, fields: tuple, src, dt: float) -> tuple:
        (u_x_now, u_z_now, u_x_prev, u_z_prev,
         r_dux_dx, r_dux_dz, r_duz_dx, r_duz_dz, r_displ_x, r_displ_z) = fields
        b_x, b_z = src[0], src[1]                   # source -> fields 0, 1

        if self.cpml is not None:
            (u_x_next, u_z_next, r_dux_dx, r_dux_dz, r_duz_dx, r_duz_dz,
             r_displ_x, r_displ_z) = self._step_cpml(
                u_x_now, u_z_now, u_x_prev, u_z_prev,
                r_dux_dx, r_dux_dz, r_duz_dx, r_duz_dz, r_displ_x, r_displ_z,
                b_x, b_z, dt)
            # Rigid-wall PML termination: pin u=0 on the outer PML boundary.
            # Without it the α→0 outer-edge convolution memory is an undamped
            # integrator (coef0→1) times a ~d_max stretch coefficient and the
            # layer blows up (see cpml.elastic.outer_pml_edge_nodes). Static
            # index_fill is autograd-safe (zeros the adjoint at the wall too).
            oi = self.cpml.outer_edge_idx
            u_x_next = u_x_next.index_fill(0, oi, 0.0)
            u_z_next = u_z_next.index_fill(0, oi, 0.0)
        else:
            dt2, inv_M = dt * dt, self._inv_M
            Kux, Kuz = self.stiffness_apply(u_x_now, u_z_now)
            u_x_next = 2.0 * u_x_now - u_x_prev + dt2 * inv_M * (-Kux + b_x)
            u_z_next = 2.0 * u_z_now - u_z_prev + dt2 * inv_M * (-Kuz + b_z)

        return (u_x_next, u_z_next, u_x_now, u_z_now,
                r_dux_dx, r_dux_dz, r_duz_dx, r_duz_dz, r_displ_x, r_displ_z)

    # ================================================================== #
    # Boundary-saving hooks (swap2nd reverse). The interior 2nd-order
    # displacement leapfrog is exactly time-reversible, so only the two
    # displacement components are ring-saved on the full CPML band; the six
    # CPML memory fields (4-9) are element-local (E, ngll, ngll, 2), exactly
    # zero outside the band, and the reverse march simply zeroes them.
    #
    # The band memories ARE ring-saved on the band elements. They look
    # negligible on short records (the band is barely excited, so zeroing them
    # costs <1e-8), but once surface waves load the PML the band carries a
    # large share of the gradient (measured: 22% of |g| at nt=1200) and the
    # zeroed memories corrupt the adjoint entering the INTERIOR too — interior
    # cos fell to 0.988, and re-anchoring the reverse march does not help
    # because the error is systematic per step, not accumulated roundoff.
    # The memory recursion cannot be inverted in reverse instead: r_old =
    # (r_new - z1*d - z2*d_old)/z0 with z0 < 1 amplifies exponentially.
    # ================================================================== #
    # The C-PML builder this equation's ``cpml=`` argument expects.
    # Declared on the class rather than in a lookup table inside the
    # propagator: the profile dataclasses are NOT interchangeable, and
    # the equation is what knows which one it takes.
    cpml_builder: ClassVar[object] = staticmethod(build_elastic_cpml)

    bs_ring_save: ClassVar[list] = [0, 1]
    bs_ring_restore: ClassVar[list] = [(0, 0, 0), (1, 1, 0), (2, 0, -1), (3, 1, -1)]
    # Thread the adjoint through the CPML memories too (the ring reconstructs
    # them exactly): their recursion carries real adjoint once the band is loaded.
    bs_grad_fields: ClassVar[list] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    bs_elem_ring_save: ClassVar[list] = [4, 5, 6, 7, 8, 9]
    bs_elem_ring_restore: ClassVar[list] = [(4, 0, 0), (5, 1, 0), (6, 2, 0),
                                            (7, 3, 0), (8, 4, 0), (9, 5, 0)]

    def reverse_step(self, fields, src, dt):
        ux1, uz1, ux0, uz0 = fields[0], fields[1], fields[2], fields[3]
        ze = tuple(torch.zeros_like(m) for m in fields[4:])
        out = self.step((ux0, uz0, ux1, uz1, *ze), src, dt)
        return (ux0, uz0, out[0], out[1], *ze)

    def bs_model_tensors(self) -> dict:
        """Model-dependent leaves ``step`` reads: the Lamé bundles (stiffness),
        the mass inverse (leap-frog) and the CPML element mass ``w_rho_J`` (the
        acceleration/mass PML term — carries the ρ gradient in the band)."""
        return {"lam": self._lam, "mu": self._mu, "lam2mu": self._lam2mu,
                "inv_M": self._inv_M, "w_rho_J": self._w_rho_J}

    def bs_recompute(self, fields, src, dt, leaves):
        saved = (self._lam, self._mu, self._lam2mu, self._inv_M, self._w_rho_J)
        self._lam, self._mu, self._lam2mu = (leaves["lam"], leaves["mu"],
                                             leaves["lam2mu"])
        self._inv_M, self._w_rho_J = leaves["inv_M"], leaves["w_rho_J"]
        try:
            return self.step(fields, src, dt)
        finally:
            (self._lam, self._mu, self._lam2mu,
             self._inv_M, self._w_rho_J) = saved
