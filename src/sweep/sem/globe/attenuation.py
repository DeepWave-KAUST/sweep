"""Shear attenuation of the solid Earth by ``L`` standard linear solids (SLS), in
SPECFEM3D_GLOBE's discrete form (its 1-D models: ``Q_mu`` only, no bulk attenuation).

1. An absorption band of relaxation times ``tau_s`` evenly spaced in log frequency
   (:func:`relaxation_times`; :func:`specfem_period_band` is SPECFEM's band for a mesh).
2. Per ``Q_mu`` the strain relaxation times ``tau_e`` that keep ``1/Q`` flat over the
   band (:func:`fit_tau_e`, a least-squares fit; SPECFEM fits by a simplex search).
3. The solver's factors (:func:`attenuation_factors`): the relaxed modulus
   ``mu_R = scale_factor * mu`` from the modulus at the reference frequency (1 Hz),
   the unrelaxed ``mu_U = mu_R * one_minus_sum_beta`` that multiplies the strain, and
   the memory-variable rates ``factor_common``; and the time-stepping coefficients
   (:func:`memory_coefficients`, SPECFEM's truncated Runge-Kutta polynomials).

With memory variables ``R_l`` (five deviatoric components each) the stress of step
``n`` is ``σ = κ tr ε I + 2 mu_U e − Σ_l R_l^{n-1}``, ``e`` the deviatoric strain, and
after the step's forces ``R_l^n = α_l R_l^{n-1} + c_l (β_l e^{n-1} + γ_l e^n)`` with
``c_l = factor_common_l / one_minus_sum_beta * mu_U``. Without them (SPECFEM's
``PARTIAL_PHYS_DISPERSION_ONLY``) the stress is the elastic one with ``mu_U``.

The band, the relaxation times and the reference frequency follow SPECFEM's choices for
a mesh so that the moduli of a comparison run are the same; the factors are evaluated
from the formulas named below, which agrees with SPECFEM's own arithmetic to about 1e-11
of the moduli (its evaluation of the scale factor cancels).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from .constants import EARTH_R, GRAV, RHOAV

# the non-dimensional time unit of the whole-Earth models: t_nd = t * _T_INV
_T_INV = math.sqrt(math.pi * GRAV * RHOAV)


def specfem_period_band(nex: int, n_order: int = 4):
    """``(min_period, max_period)`` in s of SPECFEM's absorption band for a six-chunk
    mesh of ``nex`` elements along a chunk edge (its empirical shortest resolved period,
    and 1.75 decades above it)."""
    arc_km = 0.5 * math.pi * EARTH_R / 1000.0       # a chunk edge, 90 degrees of arc
    points_per_wavelength = 5.0
    t_min = arc_km / nex / n_order * (points_per_wavelength - 1.0) / 2.25
    return t_min, t_min * 10.0 ** 1.75


def relaxation_times(min_period: float, max_period: float, n_sls: int = 3) -> np.ndarray:
    """The stress relaxation times ``tau_s`` (s) of ``n_sls`` solids whose corner
    frequencies ``1/(2π τσ)`` are evenly spaced in log frequency from one end of the band
    to the other."""
    f = np.logspace(math.log10(1.0 / max_period), math.log10(1.0 / min_period), n_sls)
    return 1.0 / (2.0 * math.pi * f)


def source_frequency(min_period: float, max_period: float) -> float:
    """The band's logarithmic centre (Hz): the frequency the moduli of a run refer to
    (SPECFEM's ``ATT_F_C_SOURCE``)."""
    return math.sqrt(1.0 / (min_period * max_period))


def sls_inverse_q(omega, tau_s, tau_e):
    """``1/Q(ω)`` of ``L`` standard linear solids in parallel: the relaxed-normalised modulus
    ``M(ω) = 1 − Σ_l [1 − (1 + iωτε_l)/(1 + iωτσ_l)]`` and ``1/Q = Im M / Re M``
    (``omega`` rad/s, ``(F,)``; the relaxation times in s, ``(L,)``)."""
    w = np.asarray(omega, dtype=np.float64)[:, None]
    ts = np.asarray(tau_s, dtype=np.float64)[None, :]
    te = np.asarray(tau_e, dtype=np.float64)[None, :]
    m = 1.0 - (1.0 - (1.0 + 1j * w * te) / (1.0 + 1j * w * ts)).sum(-1)
    return m.imag / m.real


def fit_tau_e(q: float, min_period: float, max_period: float, n_sls: int = 3) -> np.ndarray:
    """The strain relaxation times ``tau_e`` (s) that keep ``1/Q`` flat at ``1/q`` over the
    band, for the stress relaxation times of :func:`relaxation_times`: least squares of
    ``q/Q(ω) − 1`` (:func:`sls_inverse_q`) at 100 frequencies evenly spaced in log over the
    band, from the solution of the problem linearised in ``τε/τσ − 1``. ``q`` <= 0 or
    > 9000 becomes 9000, as in SPECFEM (which fits the sum of ``|q/Q − 1|`` by a simplex
    search instead: the two ``Q(ω)`` agree within 0.4 % of ``Q``, both flat to 2 %)."""
    from scipy.optimize import least_squares
    q = 9000.0 if (q <= 0.0 or q > 9000.0) else float(q)
    ts = relaxation_times(min_period, max_period, n_sls)
    omega = 2.0 * math.pi * np.logspace(math.log10(1.0 / max_period), math.log10(1.0 / min_period), 100)
    wt = omega[:, None] * ts[None, :]
    y0, *_ = np.linalg.lstsq(q * wt / (1.0 + wt ** 2), np.ones_like(omega), rcond=None)
    res = least_squares(lambda y: q * sls_inverse_q(omega, ts, ts * (1.0 + y)) - 1.0, y0,
                        xtol=1e-15, ftol=1e-15, gtol=1e-15)
    return ts * (1.0 + res.x)


def _fit_strain_newton(q, band, n_sls: int):
    """``(y, dy/dq)``, each ``(L, nq)`` float64, ``y = τε/τσ − 1`` of the fit of
    :func:`fit_tau_e` for many ``q`` ``(nq,)`` at once, and its derivative.

    With ``w = ωτσ``, ``a = w²/(1+w²)``, ``b = w/(1+w²)`` the solids' ``1/Q`` is
    ``f = Σ y_l b_l / (1 + Σ y_l a_l)``. The fit makes ``h_l = Σ_ω ∂_l f (q f − 1)`` zero:
    Newton on ``h`` finds ``y``, and the same matrix gives the implicit derivative
    ``dy/dq = −(∂h/∂y)⁻¹ Σ_ω ∂_l f · f``. ``q`` that SPECFEM's rule replaces by 9000
    (<= 0 or above) has none. More than 1000 values are read off the degree-40 Chebyshev
    interpolant of ``q y``, a smooth function of ``1/q``."""
    q = np.asarray(q, dtype=np.float64)
    replaced = (q <= 0.0) | (q > 9000.0)
    qc = np.where(replaced, 9000.0, q)
    if q.size > 1000:
        from numpy.polynomial import chebyshev as C
        u = 1.0 / qc
        mid, half = 0.5 * (u.max() + u.min()), 0.5 * (u.max() - u.min())
        x = C.chebpts1(41)
        un = mid + half * x
        c = C.chebfit(x, (_fit_strain_newton(1.0 / un, band, n_sls)[0] / un).T, 40)
        s = (u - mid) / half
        P, dP = C.chebval(s, c), C.chebval(s, C.chebder(c)) / half
        return P * u, np.where(replaced, 0.0, -u * u * (P + u * dP))
    lo, hi = math.log10(1.0 / band[1]), math.log10(1.0 / band[0])
    w = 2.0 * math.pi * np.logspace(lo, hi, 100)[:, None] * relaxation_times(*band, n_sls)[None, :]
    a, b = w ** 2 / (1.0 + w ** 2), w / (1.0 + w ** 2)                      # (F, L)
    y0 = np.linalg.lstsq(b, np.ones(len(w)), rcond=None)[0]                 # q y of the linear fit
    y = y0[None, :] / qc[:, None]
    for it in range(30):
        B = 1.0 + y @ a.T                                               # (nq, F)
        f = (y @ b.T) / B
        fl = (b[None] - f[..., None] * a[None]) / B[..., None]          # (nq, F, L)
        res = qc[:, None] * f - 1.0
        h = np.einsum("nfl,nf->nl", fl, res)
        ra = np.einsum("nfl,fm,nf->nlm", fl, a, res / B)
        H = qc[:, None, None] * np.einsum("nfl,nfm->nlm", fl, fl) - ra - ra.transpose(0, 2, 1)
        step = np.linalg.solve(H, h[..., None])[..., 0]
        # 1e-12: rounding, no further gain
        if (np.abs(step) <= 1e-12 * np.abs(y).max(1, keepdims=True)).all():
            break
        y = y - step
    else:
        raise RuntimeError("the fit of the relaxation times did not converge")
    dy = -np.linalg.solve(H, np.einsum("nfl,nf->nl", fl, f)[..., None])[..., 0]
    return y.T, np.where(replaced, 0.0, dy.T)


def _differentiable_q_attenuation(q, band, *, n_sls, memory, f0, dtype, device):
    """:func:`q_attenuation` of a tensor ``q`` that requires grad. Every factor of the solver
    is a function of the node's own ``Q``: each distinct value's factors and their
    derivatives are computed once, and the node takes ``F + F' (q − q₀)``, ``q₀`` its value."""
    vals, inv = np.unique(q.detach().cpu().double().numpy(), return_inverse=True)
    inv = torch.as_tensor(inv.reshape(tuple(q.shape)))
    tau_s = relaxation_times(*band, n_sls)
    y0, dy = (torch.as_tensor(v) for v in _fit_strain_newton(vals, band, n_sls))
    ts = torch.as_tensor(tau_s)[:, None]
    f_c = source_frequency(*band)
    w = 2.0 * math.pi * f_c
    with torch.enable_grad():                    # attenuation_factors' formulas
        v0 = torch.as_tensor(vals)
        v = v0.clone().requires_grad_(True)
        y = y0 + dy * (v - v0)
        osb = 1.0 + y.sum(0)
        z = 1.0 - (1.0 - torch.complex(torch.ones_like(y), (w * ts).expand_as(y))
                   / torch.complex(torch.ones_like(y), w * ts * (1.0 + y))).sum(0)
        sf = (1.0 + 2.0 * math.log(f_c / f0) / (math.pi * v)) * torch.sqrt(z).real ** 2
        rows = [osb, sf] + [2.0 * y[l] / ts[l] for l in range(n_sls)]
        d = [torch.autograd.grad(r.sum(), v, retain_graph=True)[0] for r in rows]
    if bool(((sf < 0.5) | (sf > 1.5)).any()):
        raise ValueError("attenuation scale factor outside [0.5, 1.5]")
    qh = q.to(dtype) if q.device.type == "mps" else q.to(torch.float64)
    dq = qh - qh.detach()
    at = lambda t: t.detach()[inv].to(dq.dtype).to(q.device)
    osb, sf, *fc = ((at(r) + at(g) * dq).to(dtype).to(device) for r, g in zip(rows, d))
    return GlobeAttenuation(tau_s=tau_s, factor_common=torch.stack(fc), one_minus_sum_beta=osb,
                            scale_factor=sf, memory=memory)


def attenuation_factors(tau_s, tau_e, q, f_c: float, f0: float = 1.0) -> dict:
    """The solver's per-point factors from ``tau_s`` ``(L,)`` s, ``tau_e`` ``(L, ...)`` s,
    ``q`` ``(...)`` and the band centre ``f_c`` (Hz), for moduli given at ``f0`` (Hz):

    * ``one_minus_sum_beta`` = 1 − Σ_l (1 − τε_l/τσ_l) = mu_U / mu_R;
    * ``factor_common`` ``(L, ...)`` = 2 (τε_l/τσ_l − 1)/τσ_l (1/s), the memory variables' rates;
    * ``scale_factor`` = mu_R / mu(f0): the dispersion from ``f0`` to the band centre,
      ``1 + 2 ln(f_c/f0) / (π Q)`` (Liu, Anderson & Kanamori 1976; Aki & Richards eq. 5.81),
      times the relaxed modulus over the solids' modulus at ``ω_c = 2π f_c``,
      ``(Re √z)²`` with ``z = 1 − Σ_l [1 − (1 + iω_c τσ_l)/(1 + iω_c τε_l)]``.

    A scale factor outside [0.5, 1.5] is refused (a fit that far off is a wrong band)."""
    ts = np.asarray(tau_s, dtype=np.float64)
    te = np.asarray(tau_e, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    ts_l = ts.reshape((ts.size,) + (1,) * (te.ndim - 1))
    ratio = te / ts_l                                             # τε/τσ, (L, ...)
    one_minus_sum_beta = 1.0 - (1.0 - ratio).sum(0)
    factor_common = 2.0 * (ratio - 1.0) / ts_l
    w = 2.0 * math.pi * f_c
    dispersion = 1.0 + 2.0 * math.log(f_c / f0) / (math.pi * q)
    z = 1.0 - (1.0 - (1.0 + 1j * w * ts_l) / (1.0 + 1j * w * te)).sum(0)
    scale_factor = dispersion * np.real(np.sqrt(z)) ** 2
    if np.any(scale_factor < 0.5) or np.any(scale_factor > 1.5):
        raise ValueError("attenuation scale factor outside [0.5, 1.5]")
    return {"one_minus_sum_beta": one_minus_sum_beta, "factor_common": factor_common,
            "scale_factor": scale_factor}


def memory_coefficients(tau_s, dt: float):
    """``(α, β, γ)`` ``(L,)`` of the memory-variable update ``R ← α R + c (β e_old +
    γ e_new)``: classical RK4 of ``dR/dt = −R/τσ + c e`` with the midpoint strain the
    mean of the two levels, as SPECFEM's polynomials (``β``, ``γ`` in s)."""
    dt_n = dt * _T_INV
    ti = -1.0 / (np.asarray(tau_s, dtype=np.float64) * _T_INV)
    d2, ti2 = dt_n * dt_n, ti * ti
    d3, ti3 = d2 * dt_n, ti2 * ti
    d4, ti4 = d2 * d2, ti2 * ti2
    al = 1.0 + dt_n * ti + d2 * ti2 / 2.0 + d3 * ti3 / 6.0 + d4 * ti4 / 24.0
    be = dt_n / 2.0 + d2 * ti / 3.0 + d3 * ti2 / 8.0 + d4 * ti3 / 24.0
    ga = dt_n / 2.0 + d2 * ti / 6.0 + d3 * ti2 / 24.0
    return al, be / _T_INV, ga / _T_INV


@dataclass
class GlobeAttenuation:
    """Attenuation of the solid elements (arrays in the solid sub-mesh's element order,
    see :meth:`GlobeSEM3D.build <sweep.sem.globe.GlobeSEM3D.build>`). The moduli given to
    the solver are at the reference frequency (1 Hz); the stress uses
    ``mu_U = mu * scale_factor * one_minus_sum_beta``. ``memory=False`` is SPECFEM's
    ``PARTIAL_PHYS_DISPERSION_ONLY``: that modulus, no memory variables."""
    tau_s: np.ndarray                  # (L,) s
    factor_common: torch.Tensor        # (L, E_s, n, n, n) 1/s
    one_minus_sum_beta: torch.Tensor   # (E_s, n, n, n)
    scale_factor: torch.Tensor         # (E_s, n, n, n)
    memory: bool = True
    _coef: dict = field(default_factory=dict, repr=False)

    @property
    def n_sls(self) -> int:
        return int(np.asarray(self.tau_s).size)

    def coefficients(self, dt: float, device, dtype):
        """``(α, β, γ)`` as ``(L,)`` tensors for step ``dt`` (cached)."""
        key = (float(dt), str(device), dtype)
        if key not in self._coef:
            self._coef[key] = tuple(torch.as_tensor(c, dtype=dtype, device=device)
                                    for c in memory_coefficients(self.tau_s, dt))
        return self._coef[key]

    @classmethod
    def from_arrays(cls, tau_s, tau_e, q, f_c, *, memory=True, f0=1.0,
                    dtype=torch.float64, device="cpu") -> "GlobeAttenuation":
        """From ``tau_s`` ``(L,)``, per-node ``tau_e`` ``(L, E_s, n, n, n)`` and ``q``
        ``(E_s, n, n, n)``, and the band centre ``f_c`` (Hz)."""
        f = attenuation_factors(tau_s, tau_e, q, f_c, f0)
        t = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=device)
        return cls(tau_s=np.asarray(tau_s, dtype=np.float64), factor_common=t(f["factor_common"]),
                   one_minus_sum_beta=t(f["one_minus_sum_beta"]),
                   scale_factor=t(f["scale_factor"]), memory=memory)


def q_attenuation(q, band, *, n_sls: int = 3, memory: bool = True, f0: float = 1.0,
                  dtype=None, device=None, fit: str | None = None) -> GlobeAttenuation:
    """:class:`GlobeAttenuation` from per-node ``q`` ``(E_s, n, n, n)`` over the band
    ``(min_period, max_period)`` (s): the relaxation times fitted per distinct ``Q``
    (the tensors on ``q``'s device and dtype when it is a tensor).

    Differentiable in a tensor ``q`` that requires grad, eager and ``impl='c'``. The fit is
    then the same least-squares problem solved by Newton's method for all values at once
    (:func:`_fit_strain_newton`; the factors agree with the plain route's to about 1e-10), so a
    ``Q`` that differs at every node, a network's, is no slower than a layered one.

    ``fit``: ``"newton"`` takes that route for any ``q``, ``"simplex"`` SPECFEM's search value
    by value; by default a ``q`` that requires grad takes the first and another the second, so
    pass ``"newton"`` to run a network's ``Q`` under ``torch.no_grad()`` (else minutes)."""
    if fit not in (None, "newton", "simplex"):
        raise ValueError(f"fit must be 'newton' or 'simplex', not {fit!r}")
    if fit == "simplex" and torch.is_tensor(q) and q.requires_grad and torch.is_grad_enabled():
        raise ValueError("fit='simplex' has no gradient: use fit='newton', or detach q")
    if fit == "newton":
        q = torch.as_tensor(q)
    if torch.is_tensor(q):
        dtype = q.dtype if dtype is None else dtype
        device = q.device if device is None else device
        if fit == "newton" or (fit is None and q.requires_grad):
            return _differentiable_q_attenuation(q, band, n_sls=n_sls, memory=memory, f0=f0,
                                                 dtype=dtype, device=device)
        q = q.detach().cpu().double().numpy()
    dtype = torch.float64 if dtype is None else dtype
    device = "cpu" if device is None else device
    q = np.asarray(q, dtype=np.float64)
    tau_s = relaxation_times(*band, n_sls)
    vals, inv = np.unique(q, return_inverse=True)
    fits = np.stack([fit_tau_e(v, *band, n_sls) for v in vals], -1)     # (L, nq)
    tau_e = fits[:, inv.reshape(q.shape)]
    return GlobeAttenuation.from_arrays(tau_s, tau_e, q, source_frequency(*band),
                                        memory=memory, f0=f0, dtype=dtype, device=device)
