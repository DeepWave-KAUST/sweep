"""Suggest SEM mesh resolution + a stable time step from physical parameters.

Picking ``nex``, ``nez`` and ``dt`` by hand is error-prone — they follow
directly from the domain, the velocities and the source frequency:

* resolution: ~``ppw`` GLL points per shortest wavelength
  (``λ_min = v_min / f_max``) → element size ``h_e ≈ N·λ_min/ppw``;
* time step: CFL on the smallest GLL spacing,
  ``dt ≲ courant · Δx_min^GLL / v_max``.

:func:`suggest_discretization` does both and returns the numbers to feed
:func:`build_topography_quad9` / :func:`build_quad4_mesh` and the propagator.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .basis.gll import gll_nodes_weights


@dataclass
class SEMDiscretization:
    """Suggested SEM discretization parameters + the diagnostics behind them."""

    n_order: int
    nex: int
    nez: int
    dt: float
    nt: int | None
    # diagnostics
    lambda_min: float                 # shortest wavelength (m)
    h_elem_x: float                   # actual element size (m)
    h_elem_z: float
    points_per_wavelength: float      # achieved (on the coarser element)
    courant: float

    def __repr__(self) -> str:
        nt = f", nt={self.nt}" if self.nt is not None else ""
        return (f"SEMDiscretization(n_order={self.n_order}, nex={self.nex}, "
                f"nez={self.nez}, dt={self.dt:.2e}{nt}  |  λ_min={self.lambda_min:.1f} m, "
                f"h_e≈{self.h_elem_x:.0f}×{self.h_elem_z:.0f} m, "
                f"{self.points_per_wavelength:.1f} pts/λ)")


def _floor_2sig(x: float) -> float:
    """Floor ``x`` to 2 significant figures (keeps dt a clean, safe value)."""
    if x <= 0.0:
        return x
    d = 1 - math.floor(math.log10(x))
    f = 10.0 ** d
    return math.floor(x * f) / f


def suggest_discretization(
    x_max: float,
    z_max: float,
    *,
    v_min: float,
    v_max: float,
    f0: float,
    n_order: int = 4,
    ppw: float = 5.0,
    f_max_factor: float = 2.5,
    courant: float = 0.3,
    record_length: float | None = None,
) -> SEMDiscretization:
    """Suggest ``(nex, nez, dt[, nt])`` for a 2-D SEM run.

    Parameters
    ----------
    x_max, z_max
        Domain extent (m).
    v_min
        Slowest wave speed (m/s) — sets the spatial resolution. Use ``vs`` for
        elastic, ``vp`` for constant-density acoustic.
    v_max
        Fastest wave speed (m/s) — sets the CFL time step. Use ``vp``.
    f0
        Ricker central frequency (Hz).
    n_order
        GLL polynomial degree ``N`` (``ngll = N + 1``). Default 4.
    ppw
        Target GLL points per shortest wavelength. Default 5 (standard for
        ``N = 4``); raise to 6–8 for extra margin / prettier wavefields.
    f_max_factor
        ``f_max / f0`` for the source bandwidth. Default 2.5 (Ricker).
    courant
        CFL safety factor, below the ``~0.4–0.5`` N=4 stability limit.
        Default 0.3 (leaves margin for mild mesh deformation / topography).
    record_length
        If given (s), also return ``nt = ceil(record_length / dt)``.

    Returns
    -------
    SEMDiscretization
        ``.nex .nez .dt`` (and ``.nt``) ready to use, plus diagnostics.

    Examples
    --------
    >>> d = suggest_discretization(1280, 900, v_min=1200, v_max=2400, f0=12,
    ...                            record_length=0.6)
    >>> mesh = build_topography_quad9(nex=d.nex, nez=d.nez, x_max=1280,
    ...                               z_bottom=900, z_top_fn=z_top, n_order=d.n_order)
    >>> # propagate with dt=d.dt, nt=d.nt
    """
    if min(x_max, z_max, v_min, v_max, f0) <= 0:
        raise ValueError("x_max, z_max, v_min, v_max, f0 must all be positive")

    f_max = f_max_factor * f0
    lam_min = v_min / f_max
    # points per wavelength = N · λ / h_e  →  h_e = N·λ/ppw for the target ppw
    h_target = n_order * lam_min / ppw
    nex = max(1, math.ceil(x_max / h_target))
    nez = max(1, math.ceil(z_max / h_target))
    h_x, h_z = x_max / nex, z_max / nez
    ppw_actual = n_order * lam_min / max(h_x, h_z)      # coarser element bounds ppw

    # CFL: smallest GLL spacing on the finer element.
    xi, _ = gll_nodes_weights(n_order)
    min_ref_gap = float((xi[1:] - xi[:-1]).min())       # min gap on [-1, 1]
    dx_min = min_ref_gap * min(h_x, h_z) / 2.0          # → physical (half-element)
    dt = _floor_2sig(courant * dx_min / v_max)

    nt = math.ceil(record_length / dt) if record_length else None
    return SEMDiscretization(
        n_order=n_order, nex=nex, nez=nez, dt=dt, nt=nt,
        lambda_min=lam_min, h_elem_x=h_x, h_elem_z=h_z,
        points_per_wavelength=ppw_actual, courant=courant,
    )


# ---------------------------------------------------------------------- #
# Element rows graded with depth: PropSEM's interfaces + interface_elements
# ---------------------------------------------------------------------- #
@dataclass
class SEMGrading:
    """Flat layers whose element rows grow with the velocity, for :class:`PropSEM`.

    ``interfaces`` and ``interface_elements`` go to PropSEM as they are (``**kwargs``
    passes both, and ``interface_coarsening`` when the layers are widened too);
    ``heights`` is each layer's element height, ``widths`` its element width in the
    model's elements (all 1 unless ``coarsen``) and ``rows`` its model rows
    ``(top, bottom)``. ``n_rows`` counts the graded mesh's element rows in the model,
    ``n_rows_uniform`` those of the model at its own element height ``n_order * dh``."""

    interfaces: list | None
    interface_elements: list | None
    heights: list
    rows: list
    n_rows: int
    n_rows_uniform: int
    widths: list | None = None

    @property
    def kwargs(self) -> dict:
        """``interfaces=``, ``interface_elements=`` and, with wider layers,
        ``interface_coarsening=`` for PropSEM (empty: no grading)."""
        if self.interfaces is None:
            return {}
        out = dict(interfaces=self.interfaces, interface_elements=self.interface_elements)
        if self.widths is not None and any(w != 1 for w in self.widths):
            out["interface_coarsening"] = list(self.widths)
        return out

    def __repr__(self) -> str:
        widths = self.widths or [1] * len(self.heights)
        lay = ", ".join(f"rows {a}-{b}: {h:.0f} m" + (f" x {w}" if w != 1 else "")
                        for (a, b), h, w in zip(self.rows, self.heights, widths))
        return (f"SEMGrading({self.n_rows} element rows instead of {self.n_rows_uniform}; "
                f"{lay})")


def suggest_grading(velocity, dh: float, *, f_max: float | None = None, ppw: float = 5.0,
                    n_order: int = 4, growth: float = 2.0, topography=None,
                    coarsen: bool = False) -> SEMGrading:
    """Grade a PropSEM mesh's element rows with depth, to the slowest wave speed of each row.

    ``velocity`` is the slowest wave speed on the model grid, ``(nz, nx)`` or
    ``(nz, ny, nx)``: ``vs`` in a solid, ``vp`` in a fluid or an acoustic model; ``v_min``
    below is its minimum across a row. The rows are merged from the model's own
    (``n_order * dh`` tall) into flat layers, each at most ``growth`` times taller than
    the one above, and every row is at most as tall as

    * by default, the resolution the model's own rows give at its slowest speed allows:
      ``n_order * dh * v_min / min(velocity)`` -- the rows with the slowest speed keep the
      model's height and the others grow with the speed;
    * with ``f_max``, ``ppw`` GLL points per shortest wavelength allow:
      ``n_order * v_min / (f_max * ppw)`` -- then a row may grow wherever ``dh`` is finer
      than that needs, and where ``dh`` gives fewer points the function warns and keeps
      the model's rows (a row is never thinner than the model's: laterally the elements
      keep the model's size).

    Only the element count changes: the time step is set by the smallest GLL spacing,
    which stays the lateral one. With a ``topography`` (rows, as PropSEM takes it) the
    first layer reaches below its deepest point.

    ``coarsen=True`` (``growth=2``) widens each layer's elements as it heightens them
    (along x, and along y in 3-D), ``2**k`` of the model's for rows ``2**k`` times
    taller, through doubling layers (PropSEM's ``interface_coarsening``): fewer
    elements again. A doubling takes one element row of the wider layer in 2-D and two
    in 3-D; a layer too thin for its doublings is widened one step less. PropSEM checks
    that the mesh's width with its absorbing layers takes the doublings.
    """
    import warnings
    import numpy as np

    v = np.asarray(velocity.detach().cpu() if hasattr(velocity, "detach") else velocity,
                   dtype=np.float64)
    if v.ndim not in (2, 3):
        raise ValueError(f"velocity must be (nz, nx) or (nz, ny, nx); got {v.shape}")
    if not np.isfinite(v).all() or (v <= 0).any():
        raise ValueError("velocity must be positive everywhere: give the slowest wave speed, "
                         "vs in a solid and vp in a fluid")
    if dh <= 0 or ppw <= 0 or (f_max is not None and f_max <= 0) or growth <= 1.0:
        raise ValueError("dh, f_max and ppw must be positive and growth above 1")
    if coarsen and growth != 2.0:
        raise ValueError(f"coarsen=True doubles the element width layer by layer; it needs "
                         f"growth=2, got {growth}")
    nz = v.shape[0]
    if (nz - 1) % n_order:
        raise ValueError(f"(nz - 1) = {nz - 1} must be a multiple of n_order = {n_order}, as "
                         "PropSEM tiles the grid")
    n_blocks = (nz - 1) // n_order
    v_row = v.reshape(nz, -1).min(axis=1)
    v_blk = np.array([v_row[b * n_order:(b + 1) * n_order + 1].min() for b in range(n_blocks)])
    if f_max is None:                            # the model's own resolution, everywhere
        factor = v_blk / v_blk.min()
    else:                                        # allowed height / the model's element height
        factor = v_blk / (f_max * ppw * dh)
    if f_max is not None and (factor < 1.0 - 1e-9).any():
        b = int(np.argmin(factor))
        warnings.warn(f"dh = {dh} gives {ppw * factor[b]:.1f} GLL points per wavelength at "
                      f"rows {b * n_order}-{(b + 1) * n_order} (fewer than ppw = {ppw}); the "
                      "graded mesh keeps the model's rows there -- refine dh", stacklevel=2)
    level = np.floor(np.log(np.maximum(factor, 1.0)) / np.log(growth) + 1e-9).astype(int)
    level = np.maximum(level, 0)
    first = 0
    if topography is not None:                   # no interface inside the topography
        deepest = float(np.max(np.asarray(topography, dtype=np.float64)))
        first = min(n_blocks, int(np.ceil(deepest / n_order)) + 1)
        level[:first] = 0
    per = 1 if v.ndim == 2 else 2                # element rows a doubling takes

    def doublings(groups, k):
        """The element rows group ``k``'s doublings take (wider than a neighbour)."""
        lev = groups[k][2]
        above = groups[k - 1][2] if k else lev
        below = groups[k + 1][2] if k + 1 < len(groups) else lev
        return per * (int(lev > above) + int(lev > below))

    while True:
        for _ in range(2):                       # neighbours at most one level apart
            for b in range(1, n_blocks):
                level[b] = min(level[b], level[b - 1] + 1)
            for b in range(n_blocks - 2, -1, -1):
                level[b] = min(level[b], level[b + 1] + 1)
        groups = []                              # [first block, last block + 1, level]
        for b in range(n_blocks):                # (the topography's blocks are all level 0)
            if groups and groups[-1][2] == int(level[b]):
                groups[-1][1] = b + 1
            else:
                groups.append([b, b + 1, int(level[b])])
        thin = [k for k in range(len(groups)) if coarsen
                and groups[k][1] - groups[k][0] < doublings(groups, k)]
        if not thin:
            break
        for k in thin:                           # too thin for its doublings: a step less
            level[groups[k][0]:groups[k][1]] -= 1
    if len(groups) == 1:
        if groups[0][2] == 0:
            h0 = n_order * dh
            return SEMGrading(None, None, [h0], [(0, nz - 1)], n_blocks, n_blocks)
        a, b, lev = groups[0]                    # one layer needs an interface: split off a row
        # (one row of the model's height; widened alike, as the widths may differ by 2 only)
        groups = [[a, a + 1, lev if coarsen else 0], [a + 1, b, lev]]
    elements, heights, rows = [], [], []
    for k, (a, b, lev) in enumerate(groups):
        q = b - a
        p = max(1, int(np.ceil(q / growth ** lev - 1e-9)))
        if coarsen:                              # the rows its doublings take
            p = max(p, doublings(groups, k))
        elements.append(p)
        heights.append(q * n_order * dh / p)
        rows.append((a * n_order, b * n_order))
    lateral = v.shape[1:]
    interfaces = [np.full(lateral, float(r0)) for r0, _ in rows[1:]]
    widths = [2 ** lev for _, _, lev in groups] if coarsen else None
    return SEMGrading(interfaces, elements, heights, rows, int(sum(elements)), n_blocks,
                      widths)


# ---------------------------------------------------------------------- #
# A run's discretization, checked before it starts
# ---------------------------------------------------------------------- #
# The leapfrog's Courant limit, v dt / (smallest GLL spacing), n_order = 4, measured on a
# homogeneous model with no absorbing layer over 4000 steps (2000 in 3-D): 2-D acoustic
# stable at 0.60 and not at 0.65, 2-D elastic (vp / vs = 1.8) stable at 0.65, 3-D acoustic
# stable at 0.45 and not at 0.50. Deformed elements bring it down a little.
COURANT_LIMIT = {2: 0.6, 3: 0.45}


@dataclass
class SEMCheck:
    """What :meth:`PropSEM.check_discretization` found: the fewest GLL points per
    shortest wavelength in any element, and the largest Courant number, each with its
    element's centre in grid indices ``(ix, [iy,] iz)``; ``dt_limit`` is the Courant
    limit's time step, ``warnings`` the problems found (empty: none)."""

    points_per_wavelength: float
    ppw_at: tuple
    courant: float
    courant_at: tuple
    courant_limit: float
    dt: float
    dt_limit: float
    f_max: float
    warnings: list

    def __repr__(self) -> str:
        at = lambda c: "(" + ", ".join(f"{v:.0f}" for v in c) + ")"
        return (f"SEMCheck({self.points_per_wavelength:.1f} points per wavelength at "
                f"{self.f_max:g} Hz, fewest at {at(self.ppw_at)}; Courant {self.courant:.2f} "
                f"(limit {self.courant_limit}) at {at(self.courant_at)}, dt {self.dt:.3g} s, "
                f"stable up to {self.dt_limit:.3g} s; {len(self.warnings)} warning(s))")


def check_discretization(coords_e, v_slow_e, v_fast_e, *, n_order, dt, f_max, ppw,
                         origin, dh):
    """Per element: the fewest GLL points per shortest wavelength (``n_order``
    shortest wavelengths over the element's longest edge) and the Courant number on its
    smallest GLL spacing. ``coords_e`` are the element-node coordinates ``(z, [y,] x)``,
    each ``(E, ngll, ...)``; ``v_slow_e`` / ``v_fast_e`` the slowest and the fastest wave
    speed at the element nodes; ``origin`` the model's first node in grid indices
    ``(z, [y,] x)`` and ``dh`` the grid spacing, for the locations. Returns a
    :class:`SEMCheck`."""
    import torch
    from sweep._float64 import float64_device

    ndim = len(coords_e)
    E = coords_e[0].shape[0]
    work = float64_device(coords_e[0].device)           # the CPU on MPS (no float64 there)
    pts = torch.stack([c.reshape(E, *c.shape[1:]).to(work).double() for c in coords_e], -1)
    gap_min = None
    edge = None
    for ax in range(1, ndim + 1):                       # the element's local axes
        n = pts.shape[ax]
        d = (pts.narrow(ax, 1, n - 1) - pts.narrow(ax, 0, n - 1)).norm(dim=-1)
        g = d.reshape(E, -1).min(1).values
        gap_min = g if gap_min is None else torch.minimum(gap_min, g)
        e = (pts.narrow(ax, n - 1, 1) - pts.narrow(ax, 0, 1)).norm(dim=-1).reshape(E, -1)
        e = e.max(1).values
        edge = e if edge is None else torch.maximum(edge, e)
    v_slow = v_slow_e.reshape(E, -1).to(work).double().min(1).values
    v_fast = v_fast_e.reshape(E, -1).to(work).double().max(1).values
    ppw_e = n_order * (v_slow / f_max) / edge
    cour_e = v_fast * dt / gap_min
    limit = COURANT_LIMIT[ndim]
    dt_limit = float(limit * (gap_min / v_fast).min())

    def centre(e):
        c = pts[e].reshape(-1, ndim).mean(0) / dh       # (z, [y,] x) in grid indices
        c = [float(c[a]) - origin[a] for a in range(ndim)]
        return tuple(reversed(c))                       # (ix, [iy,] iz)

    e_ppw, e_cour = int(ppw_e.argmin()), int(cour_e.argmax())
    out = SEMCheck(points_per_wavelength=float(ppw_e[e_ppw]), ppw_at=centre(e_ppw),
                   courant=float(cour_e[e_cour]), courant_at=centre(e_cour),
                   courant_limit=limit, dt=float(dt), dt_limit=dt_limit, f_max=float(f_max),
                   warnings=[])
    if out.points_per_wavelength < ppw:
        n_bad = int((ppw_e < ppw).sum())
        out.warnings.append(
            f"{n_bad} element(s) have fewer than {ppw:g} GLL points per shortest wavelength at "
            f"{f_max:g} Hz (fewest {out.points_per_wavelength:.1f}, the element at grid "
            f"{tuple(round(v) for v in out.ppw_at)}): refine dh or lower the frequency")
    if out.courant > 0.9 * limit:
        out.warnings.append(
            f"dt = {dt:.3g} s gives Courant {out.courant:.2f} (the element at grid "
            f"{tuple(round(v) for v in out.courant_at)}), near or above the leapfrog's limit "
            f"{limit} (n_order 4): dt <= {0.9 * dt_limit:.3g} s keeps a 10% margin")
    return out
