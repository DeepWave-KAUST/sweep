"""Transverse isotropy of the solid Earth with a radial symmetry axis, as
SPECFEM3D_GLOBE does it (``TRANSVERSE_ISOTROPY``, e.g. ``1D_transversely_isotropic_prem``).

Per GLL node the Love parameters of the local frame (Anderson & Dziewonski 1982)

    A = κ_h + 4/3 μ_h,  C = κ_v + 4/3 μ_v,  L = μ_v,  N = μ_h,  F = η (A − 2L)

form the tensor ``d`` (Voigt: d11 = d22 = A, d33 = C, d12 = A − 2N, d13 = d23 = F,
d44 = d55 = L, d66 = N) in the frame (θ̂, φ̂, r̂) of the node, and the Bond matrix of
that frame (Auld 1973) turns it into the 21 Cartesian ``c_ij``. The stress of a TI
element is ``σ = c : ε``; ``κ_v``, ``μ_v`` are the moduli of the isotropic path (with
attenuation ``μ_v`` and ``μ_h`` are both the unrelaxed ones, and the memory variables
use ``μ_v``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .constants import EARTH_R

#: How far (earth radii) a coordinate is moved off a coordinate plane before the angles
#: are taken -- SPECFEM's tolerance, kept so that a node on the equator or on the x = 0
#: meridian gets the same θ, φ (and so the same radial frame) in both codes
_SMALL_VAL_ANGLE = 1.0e-10

#: Voigt index pairs of the 21 independent c_ij in the order c11, c12, .., c16, c22, .., c66
CIJ = [(i, j) for i in range(6) for j in range(i, 6)]
CIJ_NAMES = [f"c{i + 1}{j + 1}" for i, j in CIJ]


def _off_plane(v):
    """``v`` with values within :data:`_SMALL_VAL_ANGLE` of zero moved to ±that
    (towards the negative side at exactly zero)."""
    eps = _SMALL_VAL_ANGLE
    return np.where(np.abs(v) < eps, np.where(v > 0.0, eps, -eps), v)


def radial_angles(xyz, *, with_radius=False):
    """``(theta, phi)`` of points ``(..., 3)`` in m: the colatitude from +z and the
    longitude from +x, after moving z (for θ) and x (for φ) off the coordinate planes by
    :func:`_off_plane`; ``with_radius`` adds the radius (earth radii) of the moved point."""
    p = np.asarray(xyz, dtype=np.float64) / EARTH_R
    x, y, z = p[..., 0], p[..., 1], _off_plane(p[..., 2])
    theta = np.arctan2(np.hypot(x, y), z)
    x = _off_plane(x)
    phi = np.arctan2(y, x)
    if with_radius:
        return theta, phi, np.sqrt(x * x + y * y + z * z)
    return theta, phi


def bond_matrix(theta, phi):
    """The ``(..., 6, 6)`` Bond matrix of the frame (θ̂, φ̂, r̂) -> (x, y, z), the
    entries of Auld (1973), table 3.1."""
    theta, phi = np.asarray(theta, np.float64), np.asarray(phi, np.float64)
    ct, st, cp, sp = np.cos(theta), np.sin(theta), np.cos(phi), np.sin(phi)
    R = np.empty(theta.shape + (3, 3))
    R[..., 0, 0], R[..., 1, 0], R[..., 2, 0] = cp * ct, sp * ct, -st
    R[..., 0, 1], R[..., 1, 1], R[..., 2, 1] = -sp, cp, 0.0
    R[..., 0, 2], R[..., 1, 2], R[..., 2, 2] = cp * st, sp * st, ct
    r = lambda i, j: R[..., i - 1, j - 1]
    M = np.empty(theta.shape + (6, 6))
    for c in range(3):                     # columns 1-3: squares and products
        k = c + 1
        M[..., 0, c], M[..., 1, c], M[..., 2, c] = r(1, k) * r(1, k), r(2, k) * r(2, k), r(3, k) * r(3, k)
        M[..., 3, c], M[..., 4, c], M[..., 5, c] = r(2, k) * r(3, k), r(3, k) * r(1, k), r(1, k) * r(2, k)
    for c, (a, b) in zip((3, 4, 5), ((2, 3), (3, 1), (1, 2))):
        M[..., 0, c] = 2.0 * r(1, a) * r(1, b)
        M[..., 1, c] = 2.0 * r(2, a) * r(2, b)
        M[..., 2, c] = 2.0 * r(3, a) * r(3, b)
    M[..., 3, 3] = r(2, 2) * r(3, 3) + r(2, 3) * r(3, 2)
    M[..., 4, 3] = r(1, 2) * r(3, 3) + r(1, 3) * r(3, 2)
    M[..., 5, 3] = r(1, 2) * r(2, 3) + r(1, 3) * r(2, 2)
    M[..., 3, 4] = r(2, 1) * r(3, 3) + r(2, 3) * r(3, 1)
    M[..., 4, 4] = r(1, 3) * r(3, 1) + r(1, 1) * r(3, 3)
    M[..., 5, 4] = r(1, 3) * r(2, 1) + r(1, 1) * r(2, 3)
    M[..., 3, 5] = r(2, 2) * r(3, 1) + r(2, 1) * r(3, 2)
    M[..., 4, 5] = r(1, 1) * r(3, 2) + r(1, 2) * r(3, 1)
    M[..., 5, 5] = r(1, 1) * r(2, 2) + r(1, 2) * r(2, 1)
    return M


def love_cij(kappav, kappah, muv, muh, eta, M):
    """The 21 Cartesian ``c_ij`` ``(21, ...)`` (order :data:`CIJ`) of the radially
    transversely isotropic tensor with these moduli, ``M`` the nodes' Bond matrices
    ``(..., 6, 6)`` (a tensor, constant). Differentiable in the moduli."""
    A = kappah + (4.0 / 3.0) * muh
    C = kappav + (4.0 / 3.0) * muv
    L, N = muv, muh
    d = _love66(A, C, L, N, eta * (A - 2.0 * L))                                # (..., 6, 6)
    c = M @ (d @ M.transpose(-1, -2))
    return torch.stack([c[..., i, j] for i, j in CIJ])


@dataclass
class GlobeTI:
    """Transverse isotropy of some solid elements (``elements``, indices into the solid
    sub-mesh). ``kappah``, ``muh``, ``eta`` ``(E_t, n, n, n)`` on those elements; the
    vertical moduli are the solver's ``kappa`` and ``mu``. ``bond`` ``(E_t, n, n, n, 6,
    6)`` the nodes' Bond matrices."""
    elements: torch.Tensor
    kappah: torch.Tensor
    muh: torch.Tensor
    eta: torch.Tensor
    bond: torch.Tensor

    @classmethod
    def build(cls, solid_mesh, elements, kappah, muh, eta) -> "GlobeTI":
        """``elements``: ``(E_s,)`` bool or indices of the TI solid elements;
        ``kappah``, ``muh``, ``eta``: ``(E_t, n, n, n)``, or ``(E_s, n, n, n)`` over all
        solid elements (then cut to ``elements``)."""
        dev = solid_mesh.ibool.device
        el = torch.as_tensor(np.asarray(elements) if not torch.is_tensor(elements) else elements,
                             device=dev)
        if el.dtype == torch.bool:
            el = torch.nonzero(el).reshape(-1)
        el = el.to(torch.long)
        cut = lambda t: t[el] if t.shape[0] == solid_mesh.n_elements and el.numel() != t.shape[0] else t
        kappah, muh, eta = (cut(torch.as_tensor(t, device=dev)) for t in (kappah, muh, eta))
        th, ph = radial_angles(solid_mesh.xyz_global.detach().cpu().numpy())
        ib = solid_mesh.ibool[el].cpu().numpy()
        M = torch.as_tensor(bond_matrix(th[ib], ph[ib]), dtype=kappah.dtype, device=dev)
        return cls(elements=el, kappah=kappah, muh=muh, eta=eta, bond=M)
