"""C-PML for the 2nd-order *displacement* elastic SEM on Quad9, after Xie, Komatitsch,
Martin & Matzen (2014): the scheme SPECFEM2D runs, which
``test/sem/specfem_compare/run_compare_absorb.py`` compares the records against.

Each axis stretches its coordinate by ``s_x(w) = 1 + d_x / (alpha_x + i w)`` (``kappa = 1``:
no real stretching), the damping ``d_x`` rising into the layer and the frequency shift
``alpha_x`` falling to zero at its outer edge (Komatitsch & Martin 2007). Written for the
displacement, the stretched equation needs three things, which this profile precomputes at
every element GLL node:

1. **Stretched strains.** In the stress the x-derivatives ``dux/dx, duz/dx`` carry the ratio
   ``s_z / s_x`` and the z-derivatives ``s_x / s_z``. In partial fractions a ratio is
   ``1 + R_1 / (i w + p_1) + R_2 / (i w + p_2)``: the derivative plus two memories, each the
   recursive convolution of the derivative with ``exp(-p t)``. ``(Sx0, Sx1, Sx2) = (1, R_1,
   R_2)`` with the convolution weights ``zx1, zx2`` for the x-derivatives, ``(Sz0, Sz1, Sz2)``
   and ``xz1, xz2`` for the z-derivatives (``_ratio_residues``).
2. **Non-symmetric stress** (in the equation, not here): each normal stress takes its own
   derivative stretched and the other raw, and of the two shear stresses, ``sigma_zx`` into
   ``accel_x`` and ``sigma_xz`` into ``accel_z``, each stretches one of its two derivatives, so
   ``sigma_xz != sigma_zx`` in the layer and the divergence is assembled from four stresses.
3. **Damping of the acceleration.** The inertia is multiplied by ``s_x s_z``, whose partial
   fractions and ``(i w)^2 / (i w + p) = i w - p + p^2 / (i w + p)`` give the term
   ``w rho |J| (La1 v + La2 u + La3 m_1 + La4 m_2)`` with two memories of the displacement
   (weights ``l1, l2``; ``_inertia_residues``); ``La1 = d_x + d_z``. Without it the
   displacement form is unstable: it blows up after a few thousand steps even on a flat mesh.

The mass the step divides by takes the Newmark half of that damping, ``dt/2 * w rho |J| *
La1``, which with the step's ``La1 * v`` on the backward-difference velocity centres the
damping in time (the equation's ``build``; the profile keeps ``dt``).

The recursive convolution is the second-order one of Xie et al. (2014, eq. 60 and appendix
D), ``recursive_convolution_weights``. In the corner elements, where both axes damp, the
residues divide by differences between the poles of the two axes; ``build_elastic_cpml``
moves poles that fall within ``pole_gap`` of each other apart first.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from ..mesh.quad9 import Quad9Mesh
from ._axis import inner_edge_tol


def recursive_convolution_weights(rate, dt: float):
    """Weights of the second-order recursive convolution with ``exp(-rate t)`` (Xie et al.
    2014, eq. 60 and D6): a memory ``m`` of the field ``f`` advances as ``m' = w0 m + w1 f' +
    w2 f``. With ``h = rate dt / 2``::

        w0 = exp(-2 h),   w1 = dt/2 * (1 - exp(-h)) / h,   w2 = w1 exp(-h)

    and ``w1 = w2 = dt/2`` at ``rate = 0``, the integrator."""
    h = 0.5 * dt * rate
    nz = h != 0
    phi = torch.where(nz, -torch.expm1(-h) / torch.where(nz, h, torch.ones_like(h)),
                      torch.ones_like(h))
    w1 = 0.5 * dt * phi
    return torch.exp(-2.0 * h), w1, w1 * torch.exp(-h)


def _build_damping_axis(coord, lo, hi, *, side_low, side_high,
                        pml_L, d_max, alpha_max, poly, dtype):
    """Damping (polynomial) and frequency shift (linear, to zero at the outer edge) along
    one axis. A node within round-off of the inner edge is outside, on both sides
    (``inner_edge_tol``)."""
    d = torch.zeros_like(coord)
    alpha = torch.zeros_like(coord)
    tol = inner_edge_tol(lo, hi, coord.dtype)
    if side_low:
        depth = lo + pml_L - coord
        in_lo = depth > tol
        s = (depth / pml_L).clamp(min=0.0, max=1.0)
        d = d + in_lo.to(dtype) * d_max * s.pow(poly)
        alpha = alpha + in_lo.to(dtype) * alpha_max * (1.0 - s)
    if side_high:
        depth = coord - (hi - pml_L)
        in_hi = depth > tol
        s = (depth / pml_L).clamp(min=0.0, max=1.0)
        d = d + in_hi.to(dtype) * d_max * s.pow(poly)
        alpha = alpha + in_hi.to(dtype) * alpha_max * (1.0 - s)
    return d, alpha


def outer_pml_edge_nodes(mesh, sides) -> torch.Tensor:
    """Global node indices on the OUTER boundary of the PML (the domain edge on
    each absorbing side): the rigid-wall termination.

    A C-PML must be closed by a Dirichlet (u=0) wall at its outer edge. There
    the damping profile's frequency shift α→0, so the recursive-convolution
    memory coefficient ``coef0 = exp(-α·Δt) → 1`` — an *undamped integrator* —
    while its paired stretch coefficient is ``~d_max`` (largest at the outer
    edge). Left free (Neumann), that integrator accumulates the outer-edge
    field without bound and the layer blows up (worst at a free-surface∩PML
    corner). Pinning u=0 there (the usual C-PML termination; SPECFEM2D does the same) keeps
    the field, hence the integrator input, at zero. Excludes the ``top`` free
    surface even if the profile does not damp it."""
    xg, zg = mesh.x_global, mesh.z_global
    tol = max(1e-9, 1e-6 * max(float(mesh.x_max), float(mesh.z_max)))
    mask = torch.zeros(mesh.n_global, dtype=torch.bool, device=xg.device)
    if "left" in sides:
        mask |= xg.abs() < tol
    if "right" in sides:
        mask |= (xg - mesh.x_max).abs() < tol
    if "top" in sides:
        mask |= zg.abs() < tol
    if "bottom" in sides:
        mask |= (zg - mesh.z_max).abs() < tol
    return torch.nonzero(mask, as_tuple=False).reshape(-1)


def _ratio_residues(d_n, a_n, b_n, d_d, a_d, b_d, corner):
    """Partial fractions of the ratio of two axes' stretches, ``s_n / s_d`` with ``s = 1 + d /
    (alpha + i w) = (i w + beta) / (i w + alpha)``, ``beta = alpha + d``::

        s_n / s_d = 1 + R_n / (i w + alpha_n) + R_d / (i w + beta_d)

    Where one axis alone damps the other factor is 1: ``R_n = d_n`` (``d_d = 0``) or ``R_d =
    -d_d`` (``d_n = 0``). In the ``corner`` both act and the residues couple through ``beta_d -
    alpha_n``, which the pole separation keeps away from zero."""
    den = torch.where(corner, b_d - a_n, torch.ones_like(a_n))
    r_n = torch.where(corner, d_n * (a_d - a_n) / den, d_n)
    r_d = torch.where(corner, d_d * (b_n - b_d) / den, -d_d)
    return r_n, r_d


def _inertia_residues(d_x, a_x, b_x, d_z, a_z, b_z, corner):
    """Partial fractions of the product of the two stretches, ``s_x s_z = 1 + P_x / (i w +
    alpha_x) + P_z / (i w + alpha_z)``: ``P_x = d_x`` where z does not damp, in the ``corner``
    ``P_x = d_x (beta_z - alpha_x) / (alpha_z - alpha_x)`` and ``P_z`` by symmetry; ``P_x + P_z
    = d_x + d_z`` always."""
    den = torch.where(corner, a_z - a_x, torch.ones_like(a_x))
    p_x = torch.where(corner, d_x * (b_z - a_x) / den, d_x)
    p_z = torch.where(corner, -d_z * (b_x - a_z) / den, d_z)
    return p_x, p_z


def _separate_poles(alpha_x, d_x, alpha_z, d_z, corner, gap):
    """The corner residues divide by ``alpha_z - alpha_x``, ``beta_x - alpha_z`` and ``beta_z
    - alpha_x``. Where two of those poles lie within ``gap`` of each other the second is moved
    to ``2 gap`` above the first: of the two frequency shifts the larger one, then each
    ``beta`` against the other axis's ``alpha``, the damping following (``d = beta - alpha``).
    Only the ``corner`` is touched. Returns ``(alpha_x, beta_x, d_x, alpha_z, beta_z, d_z)``."""
    def apart(p, q):
        return torch.where(corner & ((p - q).abs() < gap), q + 2.0 * gap, p)

    x_up = alpha_x > alpha_z
    ax = torch.where(x_up, apart(alpha_x, alpha_z), alpha_x)
    az = torch.where(x_up, alpha_z, apart(alpha_z, alpha_x))
    bx, bz = apart(ax + d_x, az), apart(az + d_z, ax)
    return (ax, bx, torch.where(corner, bx - ax, d_x),
            az, bz, torch.where(corner, bz - az, d_z))


@dataclass
class ElasticCPMLProfile:
    """The C-PML coefficients of the 2nd-order displacement elastic SEM at every element GLL node.

    Every field has shape ``(E, ngll, ngll)``.  Outside the PML the strain
    coefficients reduce to a no-op (``S?0 = 1``, ``S?1 = S?2 = 0``) and the
    accel coefficients vanish, so the recursions are safe to run everywhere.
    The recursive-convolution coefficients are masked to zero outside the PML so
    the (unused) memory branches never accumulate.
    """
    sides: tuple
    pml_thickness: float
    node_in_pml: torch.Tensor          # (E, ngll, ngll) bool — d_x>0 or d_z>0

    # 1) the x-derivatives (dux_dx, duz_dx) stretched by s_z / s_x: derivative, two residues
    Sx0: torch.Tensor
    Sx1: torch.Tensor
    Sx2: torch.Tensor
    zx1: tuple                         # the memories' (w0, w1, w2), poles alpha_z, beta_x
    zx2: tuple

    # 1) the z-derivatives (dux_dz, duz_dz) stretched by s_x / s_z
    Sz0: torch.Tensor
    Sz1: torch.Tensor
    Sz2: torch.Tensor
    xz1: tuple                         # poles alpha_x, beta_z
    xz2: tuple

    # 3) the damping of the acceleration: v, u and two memories of u
    La1: torch.Tensor
    La2: torch.Tensor
    La3: torch.Tensor
    La4: torch.Tensor
    l1: tuple                         # pole alpha_x
    l2: tuple                         # pole alpha_z

    # global node indices of the rigid-wall PML termination (see
    # outer_pml_edge_nodes); the equation pins u=0 here every step.
    outer_edge_idx: torch.Tensor

    # Multiaxial-PML cross-damping fraction (0 = classical uniaxial C-PML).
    mpml_ratio: float = 0.0
    # The time step the coefficients were built for (the mass term's dt/2),
    # and the per-axis damping and frequency shift they were built from (after
    # the corner separation and any M-PML cross-damping), which the fluid-solid
    # coupling stretches its interface load with.
    dt: Optional[float] = None
    d_x: Optional[torch.Tensor] = None
    alpha_x: Optional[torch.Tensor] = None
    d_z: Optional[torch.Tensor] = None
    alpha_z: Optional[torch.Tensor] = None


def build_elastic_cpml(
    mesh: Quad9Mesh,
    *,
    dt: float,
    sides: tuple = ("left", "right", "bottom"),
    pml_thickness_elements: int = 8,
    c_max: float,
    f_dominant: float,
    reflection_target: float = 1e-3,
    poly: float = 2.0,
    mpml_ratio: float = 0.0,
    pole_gap: Optional[float] = None,
) -> ElasticCPMLProfile:
    """The C-PML coefficients at every GLL node (see the module).

    The profiles (Komatitsch & Martin 2007; Martin, Komatitsch & Gedney 2008), ``s`` the
    depth into a layer of thickness ``L``::

        d(s) = d_max (s/L)^p,   d_max = -ln(R) (p+1) c_max / (2 L)
        alpha(s) = alpha_max (1 - s/L),   alpha_max = pi f_dominant
        beta = alpha + d

    ``pole_gap``: the least distance kept between the poles of the two axes in the corner
    elements (``_separate_poles``). Default: an eighth of the change of ``alpha`` over the
    smallest GLL spacing, ``alpha_max / 8 * dx_min / max(Lx, Lz)``, the setting SPECFEM2D
    uses, so that the records match SPECFEM2D's to round-off.

    ``mpml_ratio`` (``p`` in Meza-Fajardo & Papageorgiou 2008): the **Multiaxial
    PML** cross-damping fraction.  Classical (uniaxial) C-PML damps only normal
    to each boundary (``d_x`` in the left/right bands, ``d_z`` in the bottom band),
    which is weakly reflective/unstable for grazing and surface (Rayleigh) waves in
    elastic media.  ``mpml_ratio > 0`` adds a small fraction of the normal damping
    in the tangential direction — ``d_x += p·d_z⁰``, ``d_z += p·d_x⁰`` — so every
    band becomes multiaxial (a "corner" in the region sense).  This stabilises the
    surface-wave absorption at the cost of the layer no longer being perfectly
    matched (a small reflection).  Typical ``p ∈ [0.1, 0.3]``; ``0`` = classical
    C-PML (default).
    """
    dtype, device = mesh.x_e.dtype, mesh.x_e.device

    Lx = pml_thickness_elements * mesh.dx_e
    Lz = pml_thickness_elements * mesh.dz_e
    d_max_x = -np.log(reflection_target) * (poly + 1.0) * c_max / (2.0 * Lx)
    d_max_z = -np.log(reflection_target) * (poly + 1.0) * c_max / (2.0 * Lz)
    alpha_max = float(np.pi * f_dominant)

    d_x, alpha_x = _build_damping_axis(
        mesh.x_e, 0.0, mesh.x_max,
        side_low=("left" in sides), side_high=("right" in sides),
        pml_L=Lx, d_max=float(d_max_x), alpha_max=alpha_max, poly=poly, dtype=dtype)
    d_z, alpha_z = _build_damping_axis(
        mesh.z_e, 0.0, mesh.z_max,
        side_low=("top" in sides), side_high=("bottom" in sides),
        pml_L=Lz, d_max=float(d_max_z), alpha_max=alpha_max, poly=poly, dtype=dtype)

    # Multiaxial (M-PML) cross-damping: add p·(other-axis normal damping) so a
    # left/right band (classically X-only) also damps z and vice versa. This turns
    # every band into a multiaxial "corner" (has_dx & has_dz), which the region
    # logic + corner formulas below handle; the α frequency-shift stays per-axis
    # (0 on the non-normal axis), and the pole separation guards the corner residues
    # where the augmented β crosses the other axis's α.
    if mpml_ratio > 0.0:
        d_x0, d_z0 = d_x.clone(), d_z.clone()
        d_x = d_x0 + mpml_ratio * d_z0
        d_z = d_z0 + mpml_ratio * d_x0

    has_dx, has_dz = d_x > 0, d_z > 0
    if pole_gap is None:
        gll_gap = float((mesh.xi[1:] - mesh.xi[:-1]).abs().min()) * 0.5   # ref [-1,1]
        dx_min = gll_gap * min(float(mesh.dx_e), float(mesh.dz_e))
        pole_gap = alpha_max / 8.0 * dx_min / max(float(Lx), float(Lz))
    return elastic_profile_from_damping(
        d_x, alpha_x, d_z, alpha_z, corner=has_dx & has_dz, in_pml=has_dx | has_dz,
        dt=dt, pole_gap=float(pole_gap), sides=sides, pml_thickness=float(max(Lx, Lz)),
        outer_edge_idx=outer_pml_edge_nodes(mesh, sides), mpml_ratio=mpml_ratio)


def elastic_profile_from_damping(d_x, alpha_x, d_z, alpha_z, *, corner, in_pml, dt, pole_gap,
                                 sides, pml_thickness, outer_edge_idx,
                                 mpml_ratio=0.0) -> ElasticCPMLProfile:
    """The :class:`ElasticCPMLProfile` of the damping ``d_x``, ``d_z`` and frequency shifts
    ``alpha_x``, ``alpha_z`` at every element GLL node (``(E, ngll, ngll)``). ``in_pml``
    marks the layer's nodes and ``corner`` those both axes damp, whose poles are kept
    ``pole_gap`` apart (``_separate_poles``): :func:`build_elastic_cpml` takes them from
    where the damping is non-zero, :func:`~sweep.sem.cpml.specfem.build_elastic_cpml_specfem`
    from element flags. ``outer_edge_idx`` are the nodes of the rigid outer wall."""
    alpha_x, beta_x, d_x, alpha_z, beta_z, d_z = _separate_poles(
        alpha_x, d_x, alpha_z, d_z, corner, float(pole_gap))

    weights = lambda pole: recursive_convolution_weights(pole, dt)
    one = torch.ones_like(d_x)

    # 1) the stretched strains: s_z / s_x on the x-derivatives, s_x / s_z on the z-derivatives
    Sx1, Sx2 = _ratio_residues(d_z, alpha_z, beta_z, d_x, alpha_x, beta_x, corner)
    zx1, zx2 = weights(alpha_z), weights(beta_x)
    Sz1, Sz2 = _ratio_residues(d_x, alpha_x, beta_x, d_z, alpha_z, beta_z, corner)
    xz1, xz2 = weights(alpha_x), weights(beta_z)

    # 3) the damping of the acceleration, from s_x s_z on the inertia
    P_x, P_z = _inertia_residues(d_x, alpha_x, beta_x, d_z, alpha_z, beta_z, corner)
    La1 = d_x + d_z
    La2 = -(P_x * alpha_x + P_z * alpha_z)
    La3, La4 = P_x * alpha_x ** 2, P_z * alpha_z ** 2
    l1, l2 = weights(alpha_x), weights(alpha_z)

    # Mask the recursive-convolution coefficients to zero outside the PML so the
    # (unused) memory branches never accumulate over the large-strain interior.
    m = in_pml.to(d_x.dtype)

    def _mask(c):
        c0, c1, c2 = c
        return (c0 * m, c1 * m, c2 * m)

    return ElasticCPMLProfile(
        sides=tuple(sides), pml_thickness=float(pml_thickness),
        node_in_pml=in_pml,
        Sx0=one, Sx1=Sx1, Sx2=Sx2, zx1=_mask(zx1), zx2=_mask(zx2),
        Sz0=one, Sz1=Sz1, Sz2=Sz2, xz1=_mask(xz1), xz2=_mask(xz2),
        La1=La1, La2=La2, La3=La3, La4=La4, l1=_mask(l1), l2=_mask(l2),
        outer_edge_idx=outer_edge_idx,
        mpml_ratio=float(mpml_ratio), dt=float(dt),
        d_x=d_x, alpha_x=alpha_x, d_z=d_z, alpha_z=alpha_z,
    )


def mask_elastic_profile(profile: ElasticCPMLProfile,
                         is_elastic: "torch.Tensor") -> ElasticCPMLProfile:
    """Domain-restrict a profile: freeze every memory recursion on NON-elastic
    elements (fluid-solid coupling).

    Multiplying all six convolution-coefficient triples by the elastic element
    mask turns their recursions into ``r' = 0·r + 0·d + 0·d_old ≡ 0`` there, so
    a cross-interface fluid element (whose edge nodes carry a live solid
    displacement) can never accumulate dead elastic memory. The stress-stretch
    ``S*`` fields are left untouched — their output is killed downstream by the
    equation's element mask — and ``La*`` are masked as hygiene (their output
    already dies with the ρ-mass weight). ``node_in_pml`` is intersected with
    the mask so boundary saving attributes the fluid part of the bands to the
    acoustic profile only.
    """
    m3 = is_elastic.reshape(-1, 1, 1)
    mf = m3.to(profile.La1.dtype)
    mask_t = lambda tri: tuple(c * mf for c in tri)
    return ElasticCPMLProfile(
        sides=profile.sides, pml_thickness=profile.pml_thickness,
        node_in_pml=profile.node_in_pml & m3,
        Sx0=profile.Sx0, Sx1=profile.Sx1, Sx2=profile.Sx2,
        zx1=mask_t(profile.zx1), zx2=mask_t(profile.zx2),
        Sz0=profile.Sz0, Sz1=profile.Sz1, Sz2=profile.Sz2,
        xz1=mask_t(profile.xz1), xz2=mask_t(profile.xz2),
        La1=profile.La1 * mf, La2=profile.La2 * mf,
        La3=profile.La3 * mf, La4=profile.La4 * mf,
        l1=mask_t(profile.l1), l2=mask_t(profile.l2),
        outer_edge_idx=profile.outer_edge_idx,
        mpml_ratio=profile.mpml_ratio, dt=profile.dt,
        d_x=profile.d_x, alpha_x=profile.alpha_x,
        d_z=profile.d_z, alpha_z=profile.alpha_z,
    )
