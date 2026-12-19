"""Elastic vector-reflectivity 2D wave equation (1st-order momentum-stress).

Soares & Sacchi 2025 (SEG, doi 10.1190/image2025-4316471.1) replace the
particle velocity ``v_i`` with the particle momentum ``p_i = rho * v_i``
as the state variable. The momentum equation then collapses to the
standard Virieux form ``d_t p_i = d_j sigma_ij`` with NO rho dependence.
All complexity moves into the constitutive equation, parameterised by
``(V_P, V_S, R_P, R_S)`` where ``R_alpha,i = (1/2) Z_alpha^{-1} d_i Z_alpha``
is the vector reflectivity of impedance ``Z_alpha = rho * V_alpha``.

State (per Virieux 1986 staggered grid):

* ``px`` -- particle momentum x (lives where vx lives in Virieux SSG)
* ``pz`` -- particle momentum z (lives where vz lives in Virieux SSG)
* ``sxx, szz, sxz`` -- physical Cartesian stress (same locations as Elastic)
* 10 CPML memory variables (same layout as :class:`Elastic`)

Models: ``vp, vs, Rp_x, Rp_z, Rs_x, Rs_z`` -- NO density.

Per-step update (Soares & Sacchi 2025 Eq. 23-26, 2D expansion):

::

  gamma_alpha_ij = V_alpha * (d_i V_alpha) * p_j           [velocity-gradient]
                 - 2 * V_alpha**2 * R_alpha_i * p_j        [reflectivity]
                 + V_alpha**2 * d_i p_j                    [divergence-of-p]

  d_t sxx = (gamma_P_xx + gamma_P_zz) - 2 * gamma_S_zz       <- NB: -2 gamma_S_zz
  d_t szz = (gamma_P_xx + gamma_P_zz) - 2 * gamma_S_xx       <- swap zz <-> xx
  d_t sxz = gamma_S_xz + gamma_S_zx                          <- S-only, symmetric
  d_t p_i = d_j sigma_ij                                     <- standard Virieux

The ``-2 gamma_S_zz`` (not ``-2 gamma_S_xx``) in the sigma_xx update is the
sign-bug trap; it comes from ``lambda = rho(V_P^2 - 2 V_S^2)`` contributing
a ``-2 mu eps_zz`` deviatoric term to sigma_xx through delta_ij.

Reference: Soares, A. S. Q. and Sacchi, M. D. (2025). "Vector-reflectivity
Elastic Wave Equation with First-order formulation", SEG Technical Program
Expanded Abstracts, doi 10.1190/image2025-4316471.1.
"""

from __future__ import annotations

import numpy as np

from .base import FirstOrderEquation
from .cuda_layout import CUDALayoutSpec, history_fields, record_multi

from .fields import FieldSpec, ModelSpec
from ._free_surface import (
    FS_NEARSURF_O2,
    zero_top_row,
    fs_deriv as _fs_deriv,
    get_o2_pd as _get_o2_pd,
    near_surface_o2_count as _near_surface_o2_count,
    fs_sxx_correction as _fs_sxx_correction,
)
from sweep.operators.torch import _is_compiling
from sweep.scalars import fd_coefficients


# ---------------------------------------------------------------------------
# Centered first derivatives for the smooth model fields (velocity gradients
# vp_x/vp_z/vs_x/vs_z and the log-impedance gradient in the R helper).
#
# Coefficients come from the canonical ``sweep.scalars.fd_coefficients`` --
# the same source the Laplacian and the regular-grid gradient kernels use --
# so there are no hand-rolled stencil constants and the accuracy order is
# whatever the caller passes. ``fd_coefficients(1, order)`` returns the
# positive-offset half of the centered first-derivative stencil
# (e.g. order 4 -> ``[8/12, -1/12]`` at offsets +1, +2); the negative side is
# the antisymmetric mirror. ``order`` must match the CUDA ``evr_model_grad_*``
# template order so impl='eager' and impl='c' agree.
# ---------------------------------------------------------------------------

from ._registry import register_equation
from ._cpml import cpml_update
from ._invariants import once
from ._halo_wall import halo_wall

# Python floats, built here: inside the compiled step Dynamo traces numpy as
# tensors, so a numpy table read there turned every ``float(coef)`` into a
# data-dependent graph break.
_GRAD_COEFS = {order: tuple(float(c) for c in fd_coefficients(1, order)) for order in (2, 4, 6, 8)}


def _grad_coefs(order):
    if order in _GRAD_COEFS:
        return _GRAD_COEFS[order]
    return tuple(float(c) for c in fd_coefficients(1, order))   # public helper, any order


def _take(u, axis, start, stop):
    idx = [slice(None)] * u.ndim
    idx[axis] = slice(start, stop)
    return u[tuple(idx)]


def _pad_axis_zeros(c, axis, n, ref):
    """Zero-pad ``c`` by ``n`` cells on each side of ``axis`` to match ``ref``."""
    ax = axis if axis >= 0 else ref.ndim + axis
    try:
        import torch
        if isinstance(c, torch.Tensor):
            import torch.nn.functional as F
            pad = []
            for d in range(ref.ndim - 1, -1, -1):
                pad += [n, n] if d == ax else [0, 0]
            return F.pad(c, pad)
    except ImportError:
        pass
    widths = [(0, 0)] * ref.ndim
    widths[ax] = (n, n)
    if type(c).__module__.startswith("jax"):
        import jax.numpy as jnp
        return jnp.pad(c, widths)
    return np.pad(c, widths)


def _centered_first_derivative(u, h, axis, order):
    """Order-``order`` centered first derivative of ``u`` along ``axis``.

    ``n = order // 2`` boundary cells on each side of ``axis`` are left zero
    (matching the staggered-stencil halo handling). Works for numpy arrays
    and torch tensors of any rank.
    """
    coefs = _grad_coefs(order)
    n = len(coefs)
    L = u.shape[axis]
    acc = None
    for k in range(1, n + 1):
        plus = _take(u, axis, n + k, L - n + k)
        minus = _take(u, axis, n - k, L - n - k)
        term = float(coefs[k - 1]) * (plus - minus)
        acc = term if acc is None else acc + term
    acc = acc / h
    return _pad_axis_zeros(acc, axis, n, u)


def compute_vector_reflectivity(vp, vs, rho, h, *, order=4, eps=1e-30):
    """Helper -- compute ``(Rp_x, Rp_z, Rs_x, Rs_z)`` from
    ``(vp, vs, rho)`` via the impedance gradient definition

    ``R_alpha,i = (1/2) Z_alpha^{-1} d_i Z_alpha = (1/2) d_i ln(Z_alpha)``

    where ``Z_P = rho * vp`` and ``Z_S = rho * vs``. Uses an order-``order``
    centered FD (default 4) sourced from :func:`sweep.scalars.fd_coefficients`;
    the ``order // 2`` boundary cells on each side get zero. ``h`` is the
    grid spacing (scalar; for non-isotropic dh pass a 2-tuple ``(dz, dx)``).
    """
    if np.isscalar(h):
        hz = hx = float(h)
    else:
        hz, hx = float(h[0]), float(h[1])

    zp = rho * vp
    zs = rho * vs
    # log( ) for stable formulation; eps to guard if anyone passes a
    # zero-impedance layer.
    try:
        import torch
        if isinstance(vp, torch.Tensor):
            lnzp = torch.log(zp + eps)
            lnzs = torch.log(zs + eps)
        else:
            lnzp = np.log(zp + eps)
            lnzs = np.log(zs + eps)
    except ImportError:
        lnzp = np.log(zp + eps)
        lnzs = np.log(zs + eps)

    Rp_x = 0.5 * _centered_first_derivative(lnzp, hx, axis=-1, order=order)
    Rp_z = 0.5 * _centered_first_derivative(lnzp, hz, axis=-2, order=order)
    Rs_x = 0.5 * _centered_first_derivative(lnzs, hx, axis=-1, order=order)
    Rs_z = 0.5 * _centered_first_derivative(lnzs, hz, axis=-2, order=order)
    return Rp_x, Rp_z, Rs_x, Rs_z


def vr_momentum_substep(
    px, pz, sxx, szz, sxz,
    m_pxx, m_pxz, m_pzx, m_pzz,
    m_sxxx, m_sxxz, m_szzx, m_szzz, m_sxzx, m_sxzz,
    *,
    dt, pd, pml,
    free_surface=False,
):
    """First half of :func:`elastic_vr_step_core`: the stress derivatives
    (and their CPML memories), then the momenta. Returns all 15 fields."""
    az, bz, azh, bzh, ax, bx, axh, bxh = pml
    top_halo = pd.coes.shape[0]
    # Near-surface order reduction (matches the shared CUDA helper, which reduces
    # these same four FS z-derivatives): order-2 image stencil in the top band.
    _n_o2 = _near_surface_o2_count(top_halo, FS_NEARSURF_O2) if free_surface else 0
    _pd2 = _get_o2_pd(pd) if _n_o2 else None

    # ---- 1. Stress spatial derivatives (from incoming stress) ----
    dsxx_dx = pd.x_forward(sxx)    # sxx (i, j)          -> (i+1/2, j)   feeds px
    dsxz_dx = pd.x_backward(sxz)   # sxz (i+1/2, j+1/2)  -> (i, j+1/2)   feeds pz
    # z-derivatives of stress: image-method mirror at the top free surface
    # (odd parity, mirroring _elastic_step_core txz_z/tzz_z), else plain FD.
    # sxz sits at z=+h/2, so its image reflects about halo-1/2 (half=True);
    # szz is on the surface plane and keeps the integer-grid mirror.
    if free_surface:
        dszz_dz = _fs_deriv(szz, pd.z_forward, _pd2.z_forward if _pd2 else None, top_halo, True, -2, _n_o2)
        dsxz_dz = _fs_deriv(sxz, pd.z_backward, _pd2.z_backward if _pd2 else None, top_halo, True, -2, _n_o2,
                            half=True)
    else:
        dszz_dz = pd.z_forward(szz)    # szz (i, j)          -> (i, j+1/2)   feeds pz
        dsxz_dz = pd.z_backward(sxz)   # sxz (i+1/2, j+1/2)  -> (i+1/2, j)   feeds px

    # ---- 2. CPML accumulation on stress derivatives ----
    dsxx_dx, m_sxxx = cpml_update(dsxx_dx, m_sxxx, axh, bxh, (sxx, pd.kxf, pd._spacing["x"]))
    dszz_dz, m_szzz = cpml_update(dszz_dz, m_szzz, azh, bzh, (szz, pd.kzf, pd._spacing["z"]))
    dsxz_dz, m_sxzz = cpml_update(dsxz_dz, m_sxzz, az, bz, (sxz, pd.kzb, pd._spacing["z"]))
    dsxz_dx, m_sxzx = cpml_update(dsxz_dx, m_sxzx, ax, bx, (sxz, pd.kxb, pd._spacing["x"]))

    # ---- 3. Momentum update (S&S Eq. 23) -- NO division by rho ----
    # p_i = rho v_i absorbs the density, so d_t p_i = d_j sigma_ij is exact.
    px = px + dt * (dsxx_dx + dsxz_dz)
    pz = pz + dt * (dsxz_dx + dszz_dz)

    return (
        px, pz, sxx, szz, sxz,
        m_pxx, m_pxz, m_pzx, m_pzz,
        m_sxxx, m_sxxz, m_szzx, m_szzz, m_sxzx, m_sxzz,
    )


def vr_stress_substep(
    px, pz, sxx, szz, sxz,
    m_pxx, m_pxz, m_pzx, m_pzz,
    m_sxxx, m_sxxz, m_szzx, m_szzz, m_sxzx, m_sxzz,
    *,
    vp, vs,
    Rp_x, Rp_z, Rs_x, Rs_z,
    vp_x, vp_z, vs_x, vs_z,
    dt, pd, pml,
    free_surface=False,
    invariants=None,
):
    """Second half of :func:`elastic_vr_step_core`: the momentum derivatives
    (and their CPML memories), then the stresses and the free-surface rows."""
    az, bz, azh, bzh, ax, bx, axh, bxh = pml
    top_halo = pd.coes.shape[0]
    # Near-surface order reduction (matches the shared CUDA helper, which reduces
    # these same four FS z-derivatives): order-2 image stencil in the top band.
    _n_o2 = _near_surface_o2_count(top_halo, FS_NEARSURF_O2) if free_surface else 0
    _pd2 = _get_o2_pd(pd) if _n_o2 else None

    vp2 = once(invariants, "vp2", lambda: vp * vp)
    vs2 = once(invariants, "vs2", lambda: vs * vs)

    # ---- 4. Momentum spatial derivatives (from the UPDATED momentum) ----
    # Same stagger pattern as standard Elastic. Each output lives at the
    # location of the corresponding sigma component it feeds:
    dpx_dx = pd.x_backward(px)     # px (i+1/2, j)   -> (i, j)         feeds sigma_xx
    dpz_dx = pd.x_forward(pz)      # pz (i, j+1/2)   -> (i+1/2, j+1/2) feeds sigma_xz
    # z-derivatives of momentum: image-method mirror at the top free surface
    # (pz odd like vz, px even like vx; mirrors _elastic_step_core), else plain.
    # pz sits at z=+h/2 like vz -> half-cell mirror.
    if free_surface:
        dpz_dz = _fs_deriv(pz, pd.z_backward, _pd2.z_backward if _pd2 else None, top_halo, True, -2, _n_o2,
                           half=True)
        dpx_dz = _fs_deriv(px, pd.z_forward, _pd2.z_forward if _pd2 else None, top_halo, False, -2, _n_o2)
    else:
        dpz_dz = pd.z_backward(pz)     # pz (i, j+1/2)   -> (i, j)         feeds sigma_zz
        dpx_dz = pd.z_forward(px)      # px (i+1/2, j)   -> (i+1/2, j+1/2) feeds sigma_xz

    # ---- 5. CPML accumulation on momentum derivatives ----
    # Pattern from _elastic_step_core: half-grid axis uses (axh, bxh)
    # or (azh, bzh); node-centred axis uses (ax, bx) or (az, bz).
    dpx_dx, m_pxx = cpml_update(dpx_dx, m_pxx, ax, bx, (px, pd.kxb, pd._spacing["x"]))
    dpz_dz, m_pzz = cpml_update(dpz_dz, m_pzz, az, bz, (pz, pd.kzb, pd._spacing["z"]))
    dpx_dz, m_pxz = cpml_update(dpx_dz, m_pxz, azh, bzh, (px, pd.kzf, pd._spacing["z"]))
    dpz_dx, m_pzx = cpml_update(dpz_dx, m_pzx, axh, bxh, (pz, pd.kxf, pd._spacing["x"]))

    # ---- 6. 8 gamma components (S&S Eq. 25-26), from updated momentum ----
    # gamma_alpha_ij = V_alpha (d_i V_alpha) p_j - 2 V_alpha^2 R_alpha_i p_j
    #                + V_alpha^2 (d_i p_j)
    # Index pairing (i = derivative axis, j = momentum component):
    #   xx -> dpx_dx        zz -> dpz_dz        xz -> dpz_dx        zx -> dpx_dz
    inv = invariants
    gamma_P_xx = (once(inv, "vp*vp_x", lambda: vp * vp_x) * px
                  - once(inv, "2vp2*Rp_x", lambda: 2.0 * vp2 * Rp_x) * px + vp2 * dpx_dx)
    gamma_P_zz = (once(inv, "vp*vp_z", lambda: vp * vp_z) * pz
                  - once(inv, "2vp2*Rp_z", lambda: 2.0 * vp2 * Rp_z) * pz + vp2 * dpz_dz)
    gamma_S_xx = (once(inv, "vs*vs_x", lambda: vs * vs_x) * px
                  - once(inv, "2vs2*Rs_x", lambda: 2.0 * vs2 * Rs_x) * px + vs2 * dpx_dx)
    gamma_S_zz = (once(inv, "vs*vs_z", lambda: vs * vs_z) * pz
                  - once(inv, "2vs2*Rs_z", lambda: 2.0 * vs2 * Rs_z) * pz + vs2 * dpz_dz)
    gamma_S_xz = (once(inv, "vs*vs_x", lambda: vs * vs_x) * pz
                  - once(inv, "2vs2*Rs_x", lambda: 2.0 * vs2 * Rs_x) * pz + vs2 * dpz_dx)
    gamma_S_zx = (once(inv, "vs*vs_z", lambda: vs * vs_z) * px
                  - once(inv, "2vs2*Rs_z", lambda: 2.0 * vs2 * Rs_z) * px + vs2 * dpx_dz)

    # ---- 7. Stress update (S&S Eq. 24, 2D expansion) ----
    # Trap: sigma_xx gets -2 gamma_S_zz, NOT -2 gamma_S_xx. Comes from
    # delta_ij in lambda * eps_kk delta_ij; sigma_xx picks up
    # lambda * eps_kk = lambda (eps_xx + eps_zz), and -2 mu eps_zz is
    # the deviatoric S contribution. See module docstring.
    gamma_P_kk = gamma_P_xx + gamma_P_zz
    sxx_pre = sxx
    sxx = sxx + dt * (gamma_P_kk - 2.0 * gamma_S_zz)
    szz = szz + dt * (gamma_P_kk - 2.0 * gamma_S_xx)
    sxz = sxz + dt * (gamma_S_xz + gamma_S_zx)

    if free_surface:
        # Robertsson surface sigma_xx -- same shared correction as Elastic/DASMu.
        # VR-native form: physical 4 mu (lam+mu)/(lam+2mu) * d vx/dx becomes
        # 4 vs^2 (vp^2-vs^2)/vp^2 * d px/dx (px = rho*vx cancels the rho).
        sxx = _fs_sxx_correction(
            sxx, sxx_pre, dt, once(invariants, "fs_coef", lambda: 4.0 * vs2 * (vp2 - vs2) / vp2),
            dpx_dx, top_halo, axis=-2
        )
        # Only the normal stress is zeroed: sxz's surface-row node sits +h/2
        # inside the medium, and forcing it to zero is the over-constraint
        # Elastic dropped (Kristek, Moczo & Archuleta 2002, Table 1) -- it
        # slowed the Rayleigh wave by up to ~7 %.
        szz = zero_top_row(szz, top_halo, axis=-2)

    return (
        px, pz, sxx, szz, sxz,
        m_pxx, m_pxz, m_pzx, m_pzz,
        m_sxxx, m_sxxz, m_szzx, m_szzz, m_sxzx, m_sxzz,
    )


def elastic_vr_step_core(
    px, pz, sxx, szz, sxz,
    m_pxx, m_pxz, m_pzx, m_pzz,
    m_sxxx, m_sxxz, m_szzx, m_szzz, m_sxzx, m_sxzz,
    *,
    vp, vs,
    Rp_x, Rp_z, Rs_x, Rs_z,
    vp_x, vp_z, vs_x, vs_z,
    dt, h, b, pd, pml,
    free_surface=False,
    invariants=None,
    halo_keep=None,
):
    """One leapfrog step of the Soares & Sacchi 2025 elastic vector
    reflectivity equation on a Virieux SSG.

    No post-step BC enforcement (callers handle image-method top-row
    zeroing). Same staggered-CPML layout as :func:`elastic_step_core`
    -- 8 profile arrays ``(az, bz, azh, bzh, ax, bx, axh, bxh)`` --
    so the propagator's CPML setup is reused verbatim.

    For terms with mismatched stagger (``V (dV) p_j`` and ``R p_j`` --
    cell-centred model factors multiplied by ``p_j`` at its half-grid
    stagger), we follow the same convention as standard Elastic
    (``mu_xz * (vx_z + vz_x)`` in :func:`elastic_step_core`): naive
    multiplication, accepting the O(h) staggered-interpolation noise
    that S&S 2025 Fig 2 explicitly tolerates.

    Composed as :func:`vr_momentum_substep`, then :func:`vr_stress_substep`
    (``ElasticVRR.interior_substeps`` reuses the two halves).
    """
    # IMPORTANT -- update order is momentum-FIRST, then stress, matching both
    # standard ``Elastic`` (``_elastic_step_core`` updates velocity then
    # stress) and the CUDA ``forward.cu`` (LAUNCH_EVR_MOMENTUM then
    # LAUNCH_EVR_STRESS). The gamma terms must consume the JUST-UPDATED
    # momentum p^{it}, not the incoming p^{it-1}. The two sub-step orderings
    # give the same recorded momentum (so the forward records agree either
    # way), but they are DIFFERENT discrete operators whose model gradients
    # differ at O(dt) -- so eager and the CUDA adjoint only agree when both
    # use this same order.

    #
    # ``halo_keep`` (FirstOrderEquation.HALO_WALL_IN_STEP): the momenta are
    # zeroed outside it after the momentum half, the stresses after the stress
    # half, as the compiled kernels leave the grid-edge halo.
    fields = list(vr_momentum_substep(
        px, pz, sxx, szz, sxz,
        m_pxx, m_pxz, m_pzx, m_pzz,
        m_sxxx, m_sxxz, m_szzx, m_szzz, m_sxzx, m_sxzz,
        dt=dt, pd=pd, pml=pml, free_surface=free_surface,
    ))
    fields[0:2] = halo_wall(halo_keep, *fields[0:2])
    out = list(vr_stress_substep(
        *fields,
        vp=vp, vs=vs,
        Rp_x=Rp_x, Rp_z=Rp_z, Rs_x=Rs_x, Rs_z=Rs_z,
        vp_x=vp_x, vp_z=vp_z, vs_x=vs_x, vs_z=vs_z,
        dt=dt, pd=pd, pml=pml, free_surface=free_surface, invariants=invariants,
    ))
    out[2:5] = halo_wall(halo_keep, *out[2:5])
    return tuple(out)


@register_equation()
class ElasticVRR(FirstOrderEquation):
    """First-order 2-D elastic vector-reflectivity wave equation.

    Soares & Sacchi 2025 momentum-stress formulation. State variables
    are ``(px, pz, sxx, szz, sxz)`` with ``p_i = rho * v_i`` particle
    momentum; physical Cartesian stress is unchanged. Models are
    ``(vp, vs, Rp_x, Rp_z, Rs_x, Rs_z)`` -- NO density.

    Reference: Soares, A. S. Q. and Sacchi, M. D. (2025).
    *Vector-reflectivity Elastic Wave Equation with First-order
    formulation*, SEG Technical Program Expanded Abstracts,
    doi 10.1190/image2025-4316471.1.

    
    """

    # what picks this class: see sweep.equations.find; a subclass states only
    # what differs from its bases
    supports_batched_models = True                # a model per shot, (B, *spatial)
    # Receiver fields that are identically zero on the top free-surface row
    # (z = 0) under free_surface=True: the image method sets the traction
    # szz there. A receiver on that row recording them is refused (see
    # WaveEquation.free_surface_zero_fields).
    free_surface_zero_fields = ("szz",)
    traits = dict(physics="elastic", symmetry="iso", attenuation=None, formulation="momentum-stress",
                  grid="sg", purpose="forward", parameterization="reflectivity", ndim=2)
    # Read in the step with getattr(..., None) and attached only sometimes.
    # The class default keeps the read safe for Dynamo before torch 2.5,
    # whose guard on it is a plain attribute access: on an instance without
    # the attribute it raises, once another instance has compiled the step.

    C_NAME = "elastic_vr2d"

    image_topography_hint = (
        "The elastic image-method staircase was removed; for an elastic "
        "surface with topography use ElasticCurvilinear (2-D) or PropSEM.")

    MODEL_SPECS = (
        ModelSpec("vp", aliases=("p_velocity",),
                  description="Elastic P-wave velocity model.", unit="m/s"),
        ModelSpec("vs", aliases=("s_velocity",),
                  description="Elastic S-wave velocity model.", unit="m/s"),
        ModelSpec("Rp_x",
                  description="P-impedance vector reflectivity, x component."),
        ModelSpec("Rp_z",
                  description="P-impedance vector reflectivity, z component."),
        ModelSpec("Rs_x",
                  description="S-impedance vector reflectivity, x component."),
        ModelSpec("Rs_z",
                  description="S-impedance vector reflectivity, z component."),
    )
    FIELD_SPECS = (
        FieldSpec("px", aliases=("momentum_x",),
                  description="Particle momentum x-component (= rho*vx).",
                  supports_source=True, supports_receiver=True),
        FieldSpec("pz", aliases=("momentum_z",),
                  description="Particle momentum z-component (= rho*vz).",
                  supports_source=True, supports_receiver=True),
        FieldSpec("sxx", aliases=("stress_xx",),
                  description="Normal stress in x.",
                  supports_source=True, supports_receiver=True),
        FieldSpec("szz", aliases=("stress_zz",),
                  description="Normal stress in z.",
                  supports_source=True, supports_receiver=True),
        FieldSpec("sxz", aliases=("stress_xz", "shear_xz"),
                  description="Shear stress component.",
                  supports_source=True),
        FieldSpec("m_pxx", description="CPML memory variable for dpx/dx.",
                  internal=True, boundary_related=True, cpml_axis="x"),
        FieldSpec("m_pxz", description="CPML memory variable for dpx/dz.",
                  internal=True, boundary_related=True, cpml_axis="z"),
        FieldSpec("m_pzx", description="CPML memory variable for dpz/dx.",
                  internal=True, boundary_related=True, cpml_axis="x"),
        FieldSpec("m_pzz", description="CPML memory variable for dpz/dz.",
                  internal=True, boundary_related=True, cpml_axis="z"),
        FieldSpec("m_sxxx", description="CPML memory variable for dsxx/dx.",
                  internal=True, boundary_related=True, cpml_axis="x"),
        FieldSpec("m_sxxz", description="Reserved auxiliary field (layout parity with Elastic).",
                  internal=True, boundary_related=True, cpml_axis="z"),
        FieldSpec("m_szzx", description="Reserved auxiliary field (layout parity with Elastic).",
                  internal=True, boundary_related=True, cpml_axis="x"),
        FieldSpec("m_szzz", description="CPML memory variable for dszz/dz.",
                  internal=True, boundary_related=True, cpml_axis="z"),
        FieldSpec("m_sxzx", description="CPML memory variable for dsxz/dx.",
                  internal=True, boundary_related=True, cpml_axis="x"),
        FieldSpec("m_sxzz", description="CPML memory variable for dsxz/dz.",
                  internal=True, boundary_related=True, cpml_axis="z"),
    )

    default_pml_type = "cpmls"
    takes_invariants = True
    supports_bs_free_surface = True  # interior_substeps keep the free-surface rows
    HALO_WALL_IN_STEP = True

    def __init__(self, spatial_order=4, device='cpu', backend='torch'):
        """Build the elastic vector-reflectivity operator.

        Args:
            spatial_order: FD accuracy order of the staggered first-derivative
                operator. Must be even (2, 4, 6, 8, ...). Defaults to 4.
            device: Device for the operator. Defaults to 'cpu'.
            backend: 'torch' or 'jax'. Defaults to 'torch'.
        """
        super().__init__(spatial_order, device, backend)

    @property
    def default_source_fields(self):
        return ["sxx", "szz"]

    @property
    def default_receiver_fields(self):
        return ["px", "pz"]

    def prepare_models(self, models):
        """The models as they are.  The spatial gradients of ``vp`` and ``vs``
        need ``h``, which only the step gets: the step makes them
        (:meth:`_precompute_velocity_gradients`)."""
        vp, vs, Rp_x, Rp_z, Rs_x, Rs_z = models
        return [vp, vs, Rp_x, Rp_z, Rs_x, Rs_z]

    def _velocity_gradient_order(self):
        """Centered-FD order for the cached velocity gradients. Tracks the
        equation's spatial order for the CUDA template specialisations
        ({2,4,6,8}); for the rare runtime path (spatial_order > 8) the CUDA
        kernel falls back to 4th order, so match it here for eager/c parity.
        """
        return self.so if self.so in (2, 4, 6, 8) else 4

    def _precompute_velocity_gradients(self, vp, vs, h, invariants=None):
        """``(vp_x, vp_z, vs_x, vs_z)`` by the canonical centered FD (order =
        :meth:`_velocity_gradient_order`), made once per rollout when
        ``invariants`` is the rollout's dict (``sweep.equations._invariants``,
        new for each rollout and each checkpoint chunk) and every call
        otherwise; traced, they fuse into the step for nearly nothing.

        They were cached on ``id(vp), id(vs)``: an id is reused once its tensor
        is freed, and the boundary-saving backward makes new model leaves every
        call, so a call could take an earlier call's gradients, whose graph
        ends at that call's leaves, and lose their share of the model gradient
        (vp 19 %, vs 55 % off, 4 steps a call run uncompiled).
        """
        order = self._velocity_gradient_order()
        if self.backend == "jax":
            # Traced: the spacing is an array of the scan's carry (no float()),
            # and nothing is kept across traces; the gradients fuse into the
            # step, as in a compiled torch step.
            hz, hx = self._spacings_2d(h)
            return (_centered_first_derivative(vp, hx, axis=-1, order=order),
                    _centered_first_derivative(vp, hz, axis=-2, order=order),
                    _centered_first_derivative(vs, hx, axis=-1, order=order),
                    _centered_first_derivative(vs, hz, axis=-2, order=order))
        # A tuple test, not np.isscalar: inside the compiled step Dynamo
        # traces numpy calls, and that one returns a bool it cannot trace.
        if isinstance(h, (tuple, list)):
            hz, hx = float(h[0]), float(h[1])
        else:
            hz = hx = float(h)

        def compute():
            return (_centered_first_derivative(vp, hx, axis=-1, order=order),
                    _centered_first_derivative(vp, hz, axis=-2, order=order),
                    _centered_first_derivative(vs, hx, axis=-1, order=order),
                    _centered_first_derivative(vs, hz, axis=-2, order=order))

        if _is_compiling():
            return compute()
        return once(invariants, ("velocity gradients", hz, hx, order), compute)

    def func(self, wavefields, models, dt, h, b, invariants=None, **kwargs):
        vp, vs, Rp_x, Rp_z, Rs_x, Rs_z = models
        vp_x, vp_z, vs_x, vs_z = self._precompute_velocity_gradients(vp, vs, h, invariants)
        free_surface = getattr(self, "free_surface", False)
        out = elastic_vr_step_core(
            *wavefields,
            vp=vp, vs=vs,
            Rp_x=Rp_x, Rp_z=Rp_z, Rs_x=Rs_x, Rs_z=Rs_z,
            vp_x=vp_x, vp_z=vp_z, vs_x=vs_x, vs_z=vs_z,
            dt=dt, h=h, b=b, pd=self.pd, pml=self.b,
            free_surface=free_surface, invariants=invariants,
            halo_keep=getattr(self, "halo_keep", None),
        )
        return out

    def interior_substeps(self):
        """The leapfrog as two reversible sub-steps, REUSING the
        :func:`vr_momentum_substep` / :func:`vr_stress_substep` that
        :func:`elastic_vr_step_core` (and thus ``func``) is built from. Called
        with ``pml`` zeroed (boundary saving reconstructs only the lossless
        interior) but the free-surface BC kept, so the eager boundary-saving
        'substep' driver inverts the step exactly by composing the list in
        reverse order at ``-dt``."""
        kw = dict(pd=self.pd, pml=(0.0,) * 8, free_surface=bool(getattr(self, "free_surface", False)))

        def sub_p(wf, models, dt, h):
            return list(vr_momentum_substep(*wf, dt=dt, **kw))

        def sub_s(wf, models, dt, h):
            vp, vs, Rp_x, Rp_z, Rs_x, Rs_z = models
            vp_x, vp_z, vs_x, vs_z = self._precompute_velocity_gradients(vp, vs, h)
            return list(vr_stress_substep(
                *wf, vp=vp, vs=vs, Rp_x=Rp_x, Rp_z=Rp_z, Rs_x=Rs_x, Rs_z=Rs_z,
                vp_x=vp_x, vp_z=vp_z, vs_x=vs_x, vs_z=vs_z, dt=dt, **kw))

        return [sub_p, sub_s]   # forward order; reverse = reversed(...) at -dt

    @property
    def cuda_layout(self):
        # EVR backward needs 14 workspace tensors per cell
        # (elastic_vr2d/driver_traits.cuh WorkspaceSlot):
        #   4 q* (qxx, qzz, qxz, qzx)         stress-adjoint workspace
        #   4 p* (pxx, pzz, pxz, pzx)         momentum-adjoint workspace
        #   2 point_p* (point_px, point_pz)   gamma multiplicative term
        #                                     adjoint contribution
        #   4 L_dV* (L_dVp_dx, L_dVp_dz,
        #            L_dVs_dx, L_dVs_dz)      chain-rule source tensors for
        #                                     grad_vp / grad_vs through cached
        #                                     velocity gradients (4th-order
        #                                     central FD, transpose = -A)
        # The recursive checkpoint mode adds the captured-momentum carriers
        # behind them (WS_CARRIERS, sg_driver.cuh SgCarrierSlots): p(t) at
        # slots 14, 15 (px, pz).  The EVR imaging has no velocity(t+1) term,
        # so there are no p(t+1) carriers, and the chunked ckpt mode -- whose
        # only carriers would be the cross-chunk p(t+1) -- adds none.
        return CUDALayoutSpec(
            supports_boundary_compress=True,
            record_shape=record_multi(),
            save_all_shape=history_fields(2),   # px, pz
            base_nvar=5,
            pml_nvar=10,
            last_two_nvar=1,
            last_two_storage_nvar=5,
            backward_workspace_shapes=lambda B, nt, shape, mode: [[B, 1, *shape]] * (
                14 + (2 if mode == "recursive" else 0)),
            # ckpt: the per-segment px, pz histories, one row per replayed step
            # plus the segment start (elastic_vr2d/driver_traits.cuh
            # seg_buffers); the recursive mode keeps none: it bisects each
            # segment (sg_driver.cuh) with one replay state set per level.
            recursive_state_depth=True,
            checkpoint_replay_shapes=lambda B, nt, grid, seg, mode: (
                [(seg + 1, B, 1, *grid)] * 2 if mode == "ckpt" else []),
            bs_reconstruction_nvar=5,   # px, pz, sxx, szz, sxz
        )
