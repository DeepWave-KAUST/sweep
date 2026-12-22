"""Sources and receivers between grid points.

A point at fractional grid indices is spread over the grid points around it
with one weight per point: a source becomes several point sources whose
wavelets are the original one times the weights, and a receiver records the
weighted sum of the grid points around it.  The propagators themselves only
ever see whole grid indices, so every backend that takes several point sources
per shot runs the result unchanged.

Two weightings are offered (``PropTorch(..., location_interp=...)``):

* ``"linear"`` -- bilinear / trilinear: 2 points per axis.
* ``"hicks"`` -- the Kaiser-windowed sinc of Hicks (2002, Geophysics 67(1),
  156-165): ``2 * halfwidth`` points per axis, accurate to a higher fraction
  of the Nyquist wavenumber.  The Kaiser shape parameter per half-width is the
  table Deepwave uses (``deepwave.location_interpolation``).

Along an axis on which a point sits on a grid index (within ``EPS``) it takes
that one index with weight 1, so a point on the grid stays a single point.

Every weight is applied by a torch operation on the wavelet and on the record,
so their gradients follow through autograd.
"""
from __future__ import annotations

import numpy as np
import torch

LOCATION_INTERP_METHODS = ("linear", "hicks")
DEFAULT_HICKS_HALFWIDTH = 4
# Kaiser shape parameter for half-widths 1..10 (Deepwave's table).
_HICKS_BETA = (0.0, 1.84, 3.04, 4.14, 5.26, 6.40, 7.51, 8.56, 9.56, 10.64)
# Distance from a grid index below which a coordinate counts as on it.
EPS = 1e-6


def validate_location_interp(location_interp, hicks_halfwidth):
    """The resolved ``(location_interp, hicks_halfwidth)`` of a propagator."""
    if location_interp is None:
        if hicks_halfwidth is not None:
            raise ValueError("hicks_halfwidth is only read with location_interp='hicks'.")
        return None, None
    if location_interp not in LOCATION_INTERP_METHODS:
        raise ValueError(
            f"location_interp must be None, 'linear' or 'hicks'; got {location_interp!r}.")
    if location_interp != "hicks":
        if hicks_halfwidth is not None:
            raise ValueError("hicks_halfwidth is only read with location_interp='hicks'.")
        return location_interp, None
    if hicks_halfwidth is None:
        hicks_halfwidth = DEFAULT_HICKS_HALFWIDTH
    if isinstance(hicks_halfwidth, bool) or not isinstance(hicks_halfwidth, (int, np.integer)):
        raise TypeError(f"hicks_halfwidth must be an int; got {hicks_halfwidth!r}.")
    if not 1 <= int(hicks_halfwidth) <= len(_HICKS_BETA):
        raise ValueError(f"hicks_halfwidth must be in [1, {len(_HICKS_BETA)}]; got {hicks_halfwidth}.")
    return location_interp, int(hicks_halfwidth)


def taps_1d(x, method, halfwidth=None):
    """Grid indices and weights that place the coordinate ``x`` on one axis."""
    x = float(x)
    nearest = round(x)
    if abs(x - nearest) < EPS:
        return np.array([nearest], np.int64), np.ones(1)
    base = int(np.floor(x))
    if method == "linear":
        f = x - base
        return np.array([base, base + 1], np.int64), np.array([1.0 - f, f])
    r = halfwidth
    idx = np.arange(base - r + 1, base + r + 1, dtype=np.int64)
    d = idx - x                                          # in (-r, r)
    beta = _HICKS_BETA[r - 1]
    w = np.sinc(d) * np.i0(beta * np.sqrt(1.0 - (d / r) ** 2)) / np.i0(beta)
    return idx, w


def point_taps(coord, method, halfwidth=None):
    """``(cells (K, ndim) int64, weights (K,))`` of one point: the tensor
    product of the per-axis taps, ``coord`` in the propagator's ``(x, [y,] z)``
    order."""
    per_axis = [taps_1d(c, method, halfwidth) for c in coord]
    grids = np.meshgrid(*[i for i, _ in per_axis], indexing="ij")
    cells = np.stack([g.reshape(-1) for g in grids], axis=-1)
    w = per_axis[0][1]
    for _, wa in per_axis[1:]:
        w = np.multiply.outer(w, wa)
    return cells, w.reshape(-1)


def _as_numpy(coords):
    if torch.is_tensor(coords):
        return coords.detach().cpu().numpy()
    return np.asarray(coords)


def off_grid_mask(coords):
    """Which coordinates of ``coords`` (array or tensor) are not whole grid
    indices; all False for an integer dtype."""
    if torch.is_tensor(coords) and not coords.is_floating_point():
        return np.zeros(tuple(coords.shape), bool)                 # no device copy
    c = _as_numpy(coords)
    if not np.issubdtype(c.dtype, np.floating):
        return np.zeros(c.shape, bool)
    return np.abs(c - np.rint(c)) >= EPS


def round_to_grid(coords):
    """``coords`` with values within ``EPS`` of a grid index set to it, in the
    same type (array or tensor), dtype and device; untouched if integer."""
    if torch.is_tensor(coords):
        return torch.round(coords) if coords.is_floating_point() else coords
    c = np.asarray(coords)
    return np.rint(c) if np.issubdtype(c.dtype, np.floating) else coords


def describe_off_grid(sources, receivers):
    """The first off-grid point of ``sources`` / ``receivers``, for messages,
    or None when every coordinate is a whole grid index."""
    for role, coords in (("source", sources), ("receiver", receivers)):
        bad = off_grid_mask(coords)
        if bad.any():
            c = _as_numpy(coords)
            where = np.argwhere(bad.any(axis=-1))[0]
            point = c[tuple(where)]
            return f"{role} {tuple(int(i) for i in where)} at {tuple(float(v) for v in point)}"
    return None


class LocationPlan:
    """The whole-index points one call's off-grid sources and receivers spread
    over, and the maps between the two.

    Args:
        sources: ``(nshots, ndim)`` (modes A1/A2) or ``(1, nsrc, ndim)``
            (mode B), physical ``(x, [y,] z)`` grid indices, fractional allowed.
        receivers: ``(B, nrec, ndim)``.
        method, halfwidth: the weighting (``validate_location_interp``).
        lo, hi: per coordinate, the lowest and highest index a tap may take
            (the physical box plus its absorbing pad; a free-surface face has
            none).
        free_surface: per coordinate, ``(low face, high face)`` free surface
            flags, which only change the message of a tap beyond the box.
        topography: optional surface rows, ``(nx,)`` or ``(ny, nx)``: a tap
            above its column's surface is refused.
    """

    def __init__(self, sources, receivers, method, halfwidth, lo, hi,
                 free_surface=None, topography=None):
        src = np.asarray(_as_numpy(sources), dtype=np.float64)
        rec = np.asarray(_as_numpy(receivers), dtype=np.float64)
        self.encoded = src.ndim == 3
        if src.ndim == 2:
            src = src[:, None, :]
        self.batch, self.nsrc, self.ndim = src.shape
        self.nrec = rec.shape[1]
        self.method, self.halfwidth = method, halfwidth
        self._lo, self._hi = np.asarray(lo, np.int64), np.asarray(hi, np.int64)
        self._free_surface = free_surface
        self._topography = None if topography is None else np.asarray(_as_numpy(topography))

        self.src_cells, self._src_index, self._src_weight = self._spread(src, "source")
        self.rec_cells, self._rec_index, self._rec_weight = self._spread(rec, "receiver")
        self.nsrc_grid = self.src_cells.shape[1]
        self.nrec_grid = self.rec_cells.shape[1]

    # -- building ---------------------------------------------------------------
    def _check(self, cells, role, shot, i, coord):
        lo_bad = cells < self._lo
        hi_bad = cells > self._hi
        if lo_bad.any() or hi_bad.any():
            k, a = np.argwhere(lo_bad | hi_bad)[0]
            side = 0 if lo_bad[k, a] else 1
            axis = "xyz"[a] if self.ndim == 3 else "xz"[a]
            fs = self._free_surface is not None and self._free_surface[a][side]
            what = ("beyond the free surface" if fs
                    else "outside the grid (the model and its absorbing pad)")
            hint = (" Place the point further from the free surface, or take a narrower "
                    "weighting (location_interp='linear', or a smaller hicks_halfwidth)."
                    if fs else "")
            raise ValueError(
                f"{role} {i} of shot {shot} at {tuple(float(v) for v in coord)} spreads "
                f"over grid point {tuple(int(v) for v in cells[k])}, {what} along {axis}."
                + hint)
        if self._topography is not None:
            topo = self._topography
            if self.ndim == 2:
                surf = topo[cells[:, 0]]
            else:
                surf = topo[cells[:, 1], cells[:, 0]]
            air = cells[:, -1] < surf
            if air.any():
                k = int(np.argmax(air))
                raise ValueError(
                    f"{role} {i} of shot {shot} at {tuple(float(v) for v in coord)} spreads "
                    f"over grid point {tuple(int(v) for v in cells[k])}, above the surface "
                    f"(row {int(surf[k])} there). Place the point deeper, or take a "
                    "narrower weighting (location_interp='linear', or a smaller "
                    "hicks_halfwidth).")

    def _spread(self, points, role):
        """Per shot, the distinct grid points ``points`` spread over (padded to
        the widest shot with copies of its first one), and for every original
        point its taps: flat index ``shot * n_grid + j`` and weight, ``(B, n,
        Kmax)``, padded taps weighing 0."""
        B, n, _ = points.shape
        shot_cells, shot_taps = [], []
        for b in range(B):
            seen, cells, taps = {}, [], []
            for i in range(n):
                c, w = point_taps(points[b, i], self.method, self.halfwidth)
                self._check(c, role, b, i, points[b, i])
                idx = []
                for cell in map(tuple, c):
                    j = seen.get(cell)
                    if j is None:
                        j = seen[cell] = len(cells)
                        cells.append(cell)
                    idx.append(j)
                taps.append((np.asarray(idx, np.int64), w))
            shot_cells.append(cells)
            shot_taps.append(taps)
        n_grid = max(len(c) for c in shot_cells)
        kmax = max(len(t[0]) for taps in shot_taps for t in taps)
        grid = np.empty((B, n_grid, self.ndim), np.int64)
        index = np.zeros((B, n, kmax), np.int64)
        weight = np.zeros((B, n, kmax))
        for b in range(B):
            cells = np.asarray(shot_cells[b], np.int64)
            grid[b, :len(cells)] = cells
            grid[b, len(cells):] = cells[0]
            for i, (idx, w) in enumerate(shot_taps[b]):
                index[b, i, :len(idx)] = b * n_grid + idx
                index[b, i, len(idx):] = b * n_grid
                weight[b, i, :len(w)] = w
        return grid, index, weight

    # -- the call -------------------------------------------------------------
    def grid_sources(self, like):
        """The whole-index source points in the input form the propagators
        take: ``(1, nsrc_grid, ndim)`` for one shot (or an encoded super-shot),
        else ``(B, nsrc_grid, ndim)``; numpy or tensor as ``like``."""
        return self._like(self.src_cells, like)

    def grid_receivers(self, like):
        return self._like(self.rec_cells, like)

    @staticmethod
    def _like(cells, like):
        if torch.is_tensor(like):
            return torch.as_tensor(cells, device=like.device)
        return cells

    def grid_wavelet(self, wavelet):
        """The wavelets of the whole-index sources: ``(nsrc_grid, nt)`` for one
        shot (the encoded form), else ``(B, nsrc_grid, nt)``.

        ``wavelet`` is any form the propagators take: ``(nt,)`` shared,
        ``(nshots, nt)`` per shot, or ``(nsrc, nt)`` per encoded source.
        """
        w = wavelet if torch.is_tensor(wavelet) else torch.as_tensor(
            np.asarray(wavelet, dtype=np.float32))
        nt = w.shape[-1]
        B, n = self.batch, self.nsrc
        # (nt,) is shared by every point; (nshots, nt) with one point a shot
        # and (nsrc, nt) with one encoded shot are already one row per point.
        rows = w.expand(B * n, nt) if w.ndim == 1 else w
        index = torch.as_tensor(self._src_index.reshape(B * n, -1), device=w.device)
        weight = torch.as_tensor(self._src_weight.reshape(B * n, -1), dtype=w.dtype,
                                 device=w.device)
        out = w.new_zeros(B * self.nsrc_grid, nt)
        for k in range(index.shape[1]):
            out = out.index_add(0, index[:, k], rows * weight[:, k:k + 1])
        if B == 1:
            return out
        return out.view(B, self.nsrc_grid, nt)

    def record(self, record):
        """The original receivers' record from that of the whole-index
        receivers: ``(B, nt, nrec_grid, ...)`` -> ``(B, nt, nrec, ...)``."""
        if record.shape[2] != self.nrec_grid:
            raise RuntimeError(
                f"record has {record.shape[2]} receivers along axis 2, expected the "
                f"{self.nrec_grid} grid points the receivers spread over")
        B = self.batch
        local = self._rec_index - np.arange(B)[:, None, None] * self.nrec_grid
        index = torch.as_tensor(local, device=record.device)
        weight = torch.as_tensor(self._rec_weight, dtype=record.dtype, device=record.device)
        lead = (B, 1, self.nrec) + (1,) * (record.ndim - 3)
        full = (B, record.shape[1], self.nrec) + tuple(record.shape[3:])
        out = None
        for k in range(index.shape[2]):
            idx = index[:, :, k].reshape(lead).expand(full)
            part = record.gather(2, idx) * weight[:, :, k].reshape(lead)
            out = part if out is None else out + part
        return out
