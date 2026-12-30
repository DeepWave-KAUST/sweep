"""CPML memory-variable updates, on the full grid or on the absorbing strips only.

Every CPML equation runs one of two updates, written out once here.

:func:`cpml_update`, staggered grid (``cpmls``), one memory field per derivative::

    m = a * m + b * d
    d = d + m

:func:`cpml_axis_update`, second order (``cpmlr``), two memory fields per axis::

    tmp   = ((1 + b) * lap_axis + dbd * du) + grad_op(a * psi, h, axis, kernels=kernels)
    w_sum += (1 + b) * tmp + a * zeta
    psi_n =  b * du  + a * psi
    zeta  =  b * tmp + a * zeta

**The expression trees are reproduced exactly, not tidied.** The acceptance
criterion for gathering the equations' copies here was bit-exact output, and
floating-point addition is not associative -- ``(1 + b) * lap + dbd * du`` and
``dbd * du + (1 + b) * lap`` are different numbers. The caller still owns the
accumulation (``w_sum += contrib``) so that the order in which axes are summed
stays where it was.

**Strips.** Away from the absorbing layers the profiles are zero, the memory
fields stay zero and both updates hand the derivative back unchanged, so a
memory field only needs to cover the absorbing strips. With CPML strips
(``EagerOptions(cpml_strips=...)``, the default on a 3-D grid) the eager
propagator keeps every field whose spec names a ``cpml_axis`` as a
:class:`Strips` -- its two strips along that axis, laid out by
:class:`StripLayout` -- and both updates then run on the strips only. The step
code is the same in either layout. Its ``src`` argument says how the derivative
was taken, so that the compiled step can retake the derivative on the strips
from a window of the field: the full-grid derivative is never stored and stays
fused into the step's main kernel. The staggered update adds the new memory
field to it padded (zero past its strips), so that kernel reads the strips back
rather than retaking the derivative on them; the second-order one puts its strip
contribution in place with one ``where``.
"""
from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F

from sweep.operators.torch import _compiled_taps, _resolve_spacing_for_axis


# ---- the two updates ---------------------------------------------------------

def cpml_update(d, m, a, b, src=None):
    """Staggered-grid CPML on the derivative ``d``: returns ``(d + m', m')`` with
    ``m' = a * m + b * d``.

    ``src = (field, kernel, h)``, meaning ``d = apply_kernels(field, kernel) / h``,
    is used only when ``m`` is :class:`Strips`.
    """
    if not isinstance(m, Strips):
        m = a * m + b * d
        return d + m, m
    if not (isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor)) and a == 0 and b == 0:
        # Scalar zero profiles (a lossless interior sub-step): nothing absorbs.
        return d, _with_strips(m, torch.zeros_like(m.lo), torch.zeros_like(m.hi))

    axis, (w_lo, w_hi) = m.axis, m.widths
    n = d.shape[axis]

    def side(start, width, m_s):
        if not width:
            return m_s
        d_s = _strip_derivative(d, src, axis, start, width)
        return a.narrow(axis, start, width) * m_s + b.narrow(axis, start, width) * d_s

    m = _with_strips(m, side(0, w_lo, m.lo), side(n - w_hi, w_hi, m.hi))
    # d + m' with m' zero past its strips: the strips go in padded, so the step's
    # main kernel reads them back from m' instead of retaking d on them, and the
    # backward hands d its gradient unmasked.
    if w_lo:
        d = d + _pad_axis(m.lo, axis, 0, n - w_lo)
    if w_hi:
        d = d + _pad_axis(m.hi, axis, n - w_hi, 0)
    return d, m


def cpml_axis_update(lap_axis, du, psi, zeta, a, b, dbd, h, axis, grad_op,
                     kernels=None, src=None):
    """One axis's second-order CPML contribution and its two memory-variable updates.

    Returns ``(contrib, psi_next, zeta_next)``. The caller adds ``contrib`` to
    its own accumulator; ``psi_next`` goes to a SEPARATE buffer from ``psi``
    (the forward reads neighbours' psi before writing, so an in-place update
    would be a read-after-write race). ``kernels=None`` is what
    ``operators.torch.gradient`` already defaults to.

    ``src = (u, laplace_kernels, spacings)`` -- ``lap_axis`` and ``du`` are
    derivatives of ``u``; kernels and spacings per axis, in axis order -- is used
    only when ``psi`` and ``zeta`` are :class:`Strips`.
    """
    if not isinstance(psi, Strips):
        g = grad_op(a * psi, h, axis, kernels=kernels)
        return _axis_terms(lap_axis, du, g, a, b, dbd, psi, zeta)
    kernel = None if kernels is None else kernels[axis]
    r = 1 if kernel is None else _halo(kernel)[axis]          # the gradient's reach
    lap_taps = None                                            # compiling: retake lap and du from u
    if src is not None and isinstance(src[1], tuple):
        u, laplace_kernels, spacings = src
        lap_taps = _compiled_taps(laplace_kernels[axis])
        lap_taps = lap_taps if lap_taps is not None and _along(lap_taps, axis) else None

    def side(start, width, keep, lo, psi_s, zeta_s):
        a_s, b_s, db_s = (p.narrow(axis, start, width) for p in (a, b, dbd))
        if lap_taps is None:
            lap_s, du_s = lap_axis.narrow(axis, start, width), du.narrow(axis, start, width)
        else:
            # Both from one window of u, so the backward reaches u once; the
            # full-grid derivatives are then read by the interior only.
            m = max(r, _reach(lap_taps, axis))
            win = _window(u, axis, start, width, m)
            lap_s = _taps(win, lap_taps, axis, m, width) / (spacings[axis] * spacings[axis])
            du_s = _strip_gradient(win, m, width, h, axis, grad_op, kernels, keep, lo)
        g = _strip_gradient(_window(a_s * psi_s, axis, 0, width, r), r, width, h, axis, grad_op, kernels, keep, lo)
        return _axis_terms(lap_s, du_s, g, a_s, b_s, db_s, psi_s, zeta_s)

    return _on_strips(lap_axis, (psi, zeta), side)


def cpml_stretch(du, psi, a, b):
    """The CPML-stretched first derivative ``(1 + b) du + a psi`` of a
    second-order field (``AcousticTTI``'s ``dpdx``), ``psi`` its memory variable
    before the step's update, held whole or as :class:`Strips` (``a psi`` is
    zero between the strips)."""
    if not isinstance(psi, Strips):
        return (1 + b) * du + a * psi
    axis, (w_lo, w_hi) = psi.axis, psi.widths
    n = du.shape[axis]
    out = (1 + b) * du
    if w_lo:
        out = out + _pad_axis(a.narrow(axis, 0, w_lo) * psi.lo, axis, 0, n - w_lo)
    if w_hi:
        out = out + _pad_axis(a.narrow(axis, n - w_hi, w_hi) * psi.hi, axis, n - w_hi, 0)
    return out


def add_memory(d, m):
    """``d + m`` for a derivative ``d`` and its updated memory field ``m``, held
    whole or as :class:`Strips` (zero between the strips)."""
    if not isinstance(m, Strips):
        return d + m
    axis, (w_lo, w_hi) = m.axis, m.widths
    n = d.shape[axis]
    if w_lo:
        d = d + _pad_axis(m.lo, axis, 0, n - w_lo)
    if w_hi:
        d = d + _pad_axis(m.hi, axis, n - w_hi, 0)
    return d


def _axis_terms(lap_axis, du, g, a, b, dbd, psi, zeta):
    tmp = ((1 + b) * lap_axis + dbd * du) + g
    contrib = (1 + b) * tmp + a * zeta
    psi_next = b * du + a * psi
    zeta_next = b * tmp + a * zeta
    return contrib, psi_next, zeta_next


# ---- strip-held memory fields ------------------------------------------------

class Strips(NamedTuple):
    """A memory field kept as its two strips along ``axis``: ``lo`` holds the
    first ``widths[0]`` cells of the axis, ``hi`` the last ``widths[1]`` (either
    may be empty). ``keep[s]`` holds strip ``s``'s grid-edge masks for the
    gradient (second order only): the cells it keeps, keyed by its kernel's
    half-widths, or ``"edge"`` for ``torch.gradient`` (all but its one-sided
    cell). ``inner`` marks the cells of the axis between the two strips. The
    masks are built once, outside the step: a mask built inside the compiled
    step is saved for its backward, a kernel each."""
    lo: torch.Tensor
    hi: torch.Tensor
    axis: int
    widths: tuple
    keep: tuple
    inner: torch.Tensor


def _with_strips(m, lo, hi):
    """``m`` with the strips ``lo`` and ``hi``, rebuilt field by field.  Not
    ``m._replace``: Dynamo cannot rebuild a NamedTuple made by ``_replace`` in
    a frame resumed after a graph break.  Not ``Strips(lo, hi, *m[2:])``:
    Dynamo 2.6 to 2.8 fail on the slice of a NamedTuple
    (InternalTorchDynamoError, "unexpected keyword argument
    'dynamic_attributes'"), so every compiled step on the strips raised."""
    return Strips(lo, hi, m.axis, m.widths, m.keep, m.inner)


_AXES = {2: {"z": -2, "x": -1}, 3: {"z": -3, "y": -2, "x": -1}}


class StripLayout:
    """The eager state of an equation with strip-held memory fields: one tensor
    per wavefield, two (low strip, high strip) for a field whose spec names a
    ``cpml_axis``. The eager propagator builds it, sizes it with
    :meth:`size_strips` once the CPML profiles exist, and hands the step its
    fields through :meth:`group` / :meth:`flatten`."""

    def __init__(self, equation):
        names = _AXES[equation.ndim]
        specs = {s.name: s for s in equation.field_specs}
        self.ndim = equation.ndim
        self.axes = [names.get(getattr(specs.get(f), "cpml_axis", ""), None) for f in equation.wavefields]
        self.strips = {}                    # axis -> (widths, keep, inner)
        self._masks = {}                    # built once per grid shape

    def __len__(self):
        return sum(1 if ax is None else 2 for ax in self.axes)

    def slots(self, field):
        """Positions of wavefield ``field`` in the eager state."""
        j = sum(1 if ax is None else 2 for ax in self.axes[:field])
        return [j] if self.axes[field] is None else [j, j + 1]

    def size_strips(self, equation, shape, device):
        """Size each axis's strips: the cells from either end where any of the
        axis's CPML profiles (``equation.b``) is non-zero. Second-order profiles
        (``a, b, db`` per axis) also take the cells that ``grad(a psi)`` reaches
        past a non-zero ``a``, and get the gradient's grid-edge masks; staggered
        ones (``a, b, ah, bh``) need neither."""
        self.shape = tuple(shape)
        profiles = equation.b
        per_axis = len(profiles) // self.ndim
        second_order = per_axis == 3
        grad_kernels = getattr(equation, "grad_kernels", None) or {}
        for i, axis in enumerate(range(-self.ndim, 0)):
            live = list((torch.stack([p.detach().reshape(-1) for p in profiles[per_axis * i:per_axis * (i + 1)]]) != 0).cpu())
            if second_order:
                live[0] = _dilate(live[0], equation.so // 2)
            widths = _extent(torch.stack(live).any(0))
            n, keep = shape[axis], []
            for start, width in ((0, widths[0]), (n - widths[1], widths[1])):
                masks = {}
                if second_order and width:
                    edge = [0] * self.ndim
                    edge[axis] = 1
                    masks["edge"] = self._mask(_strip_mask, shape, axis, start, width, tuple(edge), device)
                    if axis in grad_kernels:
                        halo = _halo(grad_kernels[axis])
                        masks[halo] = self._mask(_strip_mask, shape, axis, start, width, halo, device)
                keep.append(masks)
            self.strips[axis] = (widths, tuple(keep), self._mask(_inner_mask, shape, axis, widths, device))

    def _mask(self, build, *args):
        key = (build, *args)
        if key not in self._masks:
            self._masks[key] = build(*args)
        return self._masks[key]

    def shapes(self, shape):
        """Each eager tensor's shape, for wavefields of ``shape``."""
        out = []
        for ax in self.axes:
            if ax is None:
                out.append(tuple(shape))
                continue
            for w in self.strips[ax][0]:
                s = list(shape)
                s[ax] = w
                out.append(tuple(s))
        return out

    def group(self, flat):
        """The eager state as the step takes it: strip-held fields as :class:`Strips`."""
        out, j = [], 0
        for ax in self.axes:
            if ax is None:
                out.append(flat[j])
                j += 1
            else:
                out.append(Strips(flat[j], flat[j + 1], ax, *self.strips[ax]))
                j += 2
        return out

    @staticmethod
    def flatten(fields):
        out = []
        for f in fields:
            out.extend((f.lo, f.hi) if isinstance(f, Strips) else (f,))
        return out

    def full_fields(self, flat):
        """The eager state as full-grid fields, one per wavefield: a strip-held
        field is its two strips with zeros between them. Between the strips the
        profiles are zero, so a memory field is zero there in the full-grid
        layout too."""
        out = []
        for f in self.group(flat):
            if isinstance(f, Strips):
                gap = list(f.lo.shape)
                gap[f.axis] = self.shape[f.axis] - f.widths[0] - f.widths[1]
                f = torch.cat((f.lo, f.lo.new_zeros(gap), f.hi), dim=f.axis)
            out.append(f)
        return out

    def split_full(self, field, full, name=None):
        """The eager state of wavefield ``field`` from its full-grid tensor
        ``full``: ``[full]`` for a field held on the full grid, ``[lo, hi]``
        (views of ``full``) for a strip-held one -- the inverse of
        :meth:`full_fields`. A strip-held field has no cells between its
        strips, so a non-zero value there raises instead of being dropped."""
        ax = self.axes[field]
        if ax is None:
            return [full]
        (w0, w1), _, _ = self.strips[ax]
        n = full.shape[ax]
        gap = full.narrow(ax, w0, n - w0 - w1)
        if bool(gap.detach().ne(0).any()):
            label = f"{name!r}" if name is not None else f"field {field}"
            raise ValueError(
                f"initial_state[{label}] is non-zero between the CPML strips (cells {w0}.."
                f"{n - w1 - 1} of axis {ax} on the runtime grid). The memory field only exists on "
                "the absorbing strips, where its profiles are non-zero, so those values would be "
                "dropped. Zero them, or build the propagator with "
                "eager_options=EagerOptions(cpml_strips=False) to keep the field on the full grid.")
        return [full.narrow(ax, 0, w0), full.narrow(ax, n - w1, w1)]


def _dilate(mask, r):
    out = mask.clone()
    for s in range(1, r + 1):
        out[s:] |= mask[:-s]
        out[:-s] |= mask[s:]
    return out


def _extent(live):
    """``(lo, hi)``: the cells on either side of the axis's longest run of dead
    cells (the earliest, on a tie), which lies between the two strips.  With no
    dead cell the whole axis is one strip, ``(n, 0)``.

    Not a split at mid-axis: with one end of the axis carrying no band (a free
    surface, or a pad of width 0) the other end's band can reach past the
    middle, and a split there cut it in two -- ``grad(a psi)`` then lost the
    neighbours across the cut."""
    dead = (~live.bool()).tolist()
    n, best, i = len(dead), (0, 0), 0
    while i < n:
        if not dead[i]:
            i += 1
            continue
        j = i
        while j < n and dead[j]:
            j += 1
        best = max(best, (j - i, -i))
        i = j
    length, start = best[0], -best[1]
    return (n, 0) if length == 0 else (start, n - start - length)


def _halo(kernel):
    """The cells a kernel gradient zeroes at each grid edge, per spatial dim."""
    return tuple(k // 2 for k in kernel.shape[2:])


def _inner_mask(shape, axis, widths, device):
    """The cells of ``axis`` between its two strips, shaped to broadcast against
    the fields (trailing dims ``shape``)."""
    n = shape[axis]
    idx = torch.arange(n, device=device)
    view = [1] * len(shape)
    view[axis] = n
    return ((idx >= widths[0]) & (idx < n - widths[1])).view(view)


def _strip_mask(shape, axis, start, width, halo, device):
    """The cells of the strip ``[start, start + width)`` along ``axis`` that lie at
    least ``halo[d]`` cells from the grid edges along every spatial dim ``d``."""
    nd = len(shape)
    keep = None
    for d, p in enumerate(halo):
        if p <= 0:
            continue
        along = d == nd + axis
        n = width if along else shape[d]
        idx = torch.arange(n, device=device) + (start if along else 0)
        m = ((idx >= p) & (idx < shape[d] - p)).view([n if e == d else 1 for e in range(nd)])
        keep = m if keep is None else keep & m
    return keep


# ---- one update on the strips ------------------------------------------------

def _on_strips(d, mems, side):
    """Run ``side(start, width, keep, lo, *strips) -> (part, *new strips)`` on both
    strips of the memory fields ``mems`` (all along one axis). Returns ``d`` with
    the parts in its strips, then the updated memory fields."""
    first = mems[0]
    axis, widths = first.axis, first.widths
    n = d.shape[axis]
    parts, new = [], [[m.lo, m.hi] for m in mems]
    for k, (start, width) in enumerate(((0, widths[0]), (n - widths[1], widths[1]))):
        if width:
            part, *updated = side(start, width, first.keep[k], k == 0, *(m[k] for m in mems))
            parts.append(part)
            for new_m, u in zip(new, updated):
                new_m[k] = u
    out = _assemble(d, parts, axis, widths, first.inner) if parts else d
    return (out, *(_with_strips(m, lo, hi) for m, (lo, hi) in zip(mems, new)))


def _assemble(d, parts, axis, widths, inner):
    """``d`` with its strips replaced by ``parts`` (low strip first): each part
    zero-padded to the axis, one ``where`` on the constant mask ``inner`` -- no
    cut or concatenation."""
    n = d.shape[axis]
    lo, hi = widths
    strips = None
    if lo:
        strips = _pad_axis(parts[0], axis, 0, n - lo)
    if hi:
        pad_hi = _pad_axis(parts[-1], axis, n - hi, 0)
        strips = pad_hi if strips is None else strips + pad_hi
    return torch.where(inner, d, strips)


def _strip_derivative(d, src, axis, start, width):
    """``d`` on the cells ``[start, start + width)`` along ``axis``. Compiling, it
    is retaken from a window of the field (``src = (field, kernel, scale)``,
    ``d = apply_kernels(field, kernel) / scale``), so that the full-grid ``d`` is
    read by the interior only; otherwise it is cut from ``d``."""
    if src is not None:
        field, kernel, scale = src
        taps = _compiled_taps(kernel)
        if taps is not None and _along(taps, axis):
            m = _reach(taps, axis)
            out = _taps(_window(field, axis, start, width, m), taps, axis, m, width)
            return out if scale is None else out / scale
    return d.narrow(axis, start, width)


def _strip_gradient(win, m, width, h, axis, grad_op, kernels, keep, lo):
    """``grad_op(f, h, axis, kernels=kernels)`` on a strip at the grid edge (the
    low one if ``lo``), from ``win``: the strip's ``width`` cells of ``f`` with
    ``m`` cells of margin either side, zero past the grid. The grid-edge rules --
    the halo the kernel gradient zeroes, ``torch.gradient``'s one-sided cell --
    come from the strip's masks ``keep``."""
    h_axis = _resolve_spacing_for_axis(h, axis, win.ndim)
    kernel = None if kernels is None else kernels[axis]
    if kernel is None:
        # torch.gradient written out (its cat would cost kernels when compiled):
        # ((f[i+1] - f[i-1]) / h) / 2, one-sided at the grid edge.
        ahead, here, behind = (win.narrow(axis, m + k, width) for k in (1, 0, -1))
        central = ((ahead - behind) / h_axis) / 2
        one_sided = ((ahead - here) if lo else (here - behind)) / h_axis
        return torch.where(keep["edge"], central, one_sided)
    taps = _compiled_taps(kernel)
    if taps is not None and _along(taps, axis):
        out = _taps(win, taps, axis, m, width) / h_axis
    else:
        out = grad_op(win, h, axis, kernels=kernels).narrow(axis, m, width)
    return torch.where(keep[_halo(kernel)], out, torch.zeros((), dtype=out.dtype, device=out.device))


def _window(f, axis, start, width, m):
    """Cells ``[start - m, start + width + m)`` of ``f`` along ``axis``, zero past
    the ends of ``f``."""
    n = f.shape[axis]
    first, last = max(start - m, 0), min(start + width + m, n)
    if last - first < n:                            # (a no-op narrow would cost a kernel in the backward)
        f = f.narrow(axis, first, last - first)
    return _pad_axis(f, axis, first - (start - m), start + width + m - last)


def _taps(win, taps, axis, m, width):
    """The stencil ``taps`` on the ``width`` cells of ``win`` past its margin
    ``m``, summed in ``_apply_taps``'s order."""
    d = len(taps[0][0]) + axis
    out = None
    for off, c in taps:
        term = win.narrow(axis, m + off[d], width) * c
        out = term if out is None else out + term
    return out


def _reach(taps, axis):
    d = len(taps[0][0]) + axis
    return max(abs(o[d]) for o, _ in taps)


def _along(taps, axis):
    d = len(taps[0][0]) + axis
    return all(o[e] == 0 for o, _ in taps for e in range(len(o)) if e != d)


def _pad_axis(x, axis, before, after):
    """Zero-pad ``x`` along ``axis`` (a negative index)."""
    spec = [0, 0] * (-axis)
    spec[-2], spec[-1] = before, after
    return F.pad(x, spec)
