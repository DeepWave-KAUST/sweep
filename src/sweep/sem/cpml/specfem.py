"""C-PML profiles from SPECFEM2D's element flags.

SPECFEM2D marks the elements of its absorbing layer one by one (``CPML_element_file``
of an external mesh, or ``NELEM_PML_THICKNESS`` elements on each absorbing side of
an internal one): damped along x only (1), along z only (2), or both (3, a corner).
It then computes the layer's damping at every GLL node of a marked element
(``pml_init.F90``):

* the layer's thickness on each side is the extent, beyond the middle of the mesh,
  of the nodes of the elements damped along that axis;
* ``d0 = -(NPOWER + 1) vp_max ln(R) / (2 thickness)`` with ``NPOWER = 2`` and
  ``R = 0.001``, ``vp_max`` the largest P speed over the layer's fluid elements
  for a fluid element and over its solid ones for a solid element, divided by
  ``damping_change_factor_acoustic`` or ``damping_change_factor_elastic``;
* at the distance ``s`` of a node into the layer, normalised by the thickness,
  ``d = d0 s**2`` and ``alpha = pi f0_max (1 - s)`` (``K = 1``); zero for a node
  inside the layer's inner edge;
* corner (XZ) nodes have their parameters pulled apart by
  ``min_distance_between_CPML_parameter``;
* the layer's outer edge -- the absorbing faces of its elements -- is a rigid wall
  (``u = 0``; ``chi = 0`` in a fluid).

:func:`build_elastic_cpml_specfem` gives the displacement form's
:class:`~sweep.sem.cpml.elastic.ElasticCPMLProfile` from these, which is SPECFEM2D's own
scheme, so the layer itself matches SPECFEM2D. :func:`build_cpml_specfem` gives the
potential form's :class:`~sweep.sem.cpml.acoustic.CPMLProfile`: the same damping and
frequency shift at every node, used by sweep's double-convolution scheme rather than
SPECFEM2D's own, so that layer absorbs as well but not by the same arithmetic.

Coordinates are those of the mesh (x to the right, z down); SPECFEM2D's top
(largest z) is the mesh's smallest z.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from sweep._float64 import float64_device

from ..mesh.conforming import face_nodes
from ._axis import gradient_on_lines
from .acoustic import CPMLProfile
from .elastic import ElasticCPMLProfile, elastic_profile_from_damping

CPML_X_ONLY, CPML_Z_ONLY, CPML_XZ = 1, 2, 3
_NPOWER = 2          # SPECFEM2D constants.h


@dataclass(frozen=True)
class PMLElements:
    """SPECFEM2D's absorbing layer: which elements are in it, and how.

    region
        ``(E,)`` int: 0 outside the layer, 1 damped along x only, 2 along z only,
        3 both (SPECFEM2D's ``CPML_X_ONLY``, ``CPML_Z_ONLY``, ``CPML_XZ``).
    outer_faces
        ``(F, 2)`` int64 (element, face index into
        :data:`~sweep.sem.mesh.conforming.FACES`): the absorbing faces of the
        mesh. Those of the layer's elements are its rigid outer wall.
    damping_factor_acoustic, damping_factor_elastic
        SPECFEM2D's ``damping_change_factor_acoustic`` and ``..._elastic``: the
        damping is divided by them.
    reflection
        The reflection coefficient the damping is designed for (SPECFEM2D's
        ``Rcoef``, 0.001).
    vp_max_solid
        The speed the damping of the layer's solid elements is designed for:
        SPECFEM2D's largest ``vp`` over them. ``None`` takes it from the models,
        their ``vp`` (an SH model has none: its ``vs``).
    """

    region: torch.Tensor
    outer_faces: torch.Tensor
    damping_factor_acoustic: float = 1.0
    damping_factor_elastic: float = 1.0
    reflection: float = 1e-3
    vp_max_solid: float | None = None

    def __post_init__(self):
        r = torch.as_tensor(self.region).reshape(-1).to(torch.long)
        if r.numel() and (int(r.min()) < 0 or int(r.max()) > 3):
            raise ValueError("PMLElements.region takes 0 (outside), 1 (x), 2 (z) or 3 (xz)")
        f = torch.as_tensor(self.outer_faces, dtype=torch.long).reshape(-1, 2)
        object.__setattr__(self, "region", r)
        object.__setattr__(self, "outer_faces", f)
        for nm in ("damping_factor_acoustic", "damping_factor_elastic"):
            if not float(getattr(self, nm)) > 0:
                raise ValueError(f"PMLElements.{nm} must be positive")
        if not 0.0 < float(self.reflection) < 1.0:
            raise ValueError("PMLElements.reflection must be in (0, 1)")
        if self.vp_max_solid is not None and not float(self.vp_max_solid) > 0:
            raise ValueError("PMLElements.vp_max_solid must be positive")

    @property
    def any(self) -> bool:
        return bool((self.region > 0).any())


@dataclass(frozen=True)
class _Layer:
    """The layer's geometry, from the flags: per-side thickness and inner edge."""
    thickness: dict          # side -> float (0 where the layer has no elements)
    inner: dict              # side -> inner-edge coordinate (x for left/right, z for top/bottom)
    x_origin: float
    z_origin: float
    distance_min: float      # smallest distance between neighbouring GLL nodes in the layer


def _layer(mesh, pml: PMLElements) -> _Layer:
    work = float64_device(mesh.ibool.device)      # the CPU on MPS (no float64 there)
    region = pml.region.to(work)
    if region.numel() != mesh.n_elements:
        raise ValueError(f"PMLElements.region has {region.numel()} entries, the mesh "
                         f"{mesh.n_elements} elements")
    x, z = mesh.x_e.to(work).double(), mesh.z_e.to(work).double()
    xg, zg = mesh.x_global.to(work).double(), mesh.z_global.to(work).double()
    x_lo, x_hi, z_lo, z_hi = (float(xg.min()), float(xg.max()), float(zg.min()),
                              float(zg.max()))
    xo = x_lo + (x_hi - x_lo) / 2.0
    zo = z_lo + (z_hi - z_lo) / 2.0
    rx = ((region == CPML_X_ONLY) | (region == CPML_XZ)).reshape(-1, 1, 1)
    rz = ((region == CPML_Z_ONLY) | (region == CPML_XZ)).reshape(-1, 1, 1)

    def extent(v, sel):
        vals = v[sel.expand_as(v)]
        return float(vals.max() - vals.min()) if vals.numel() else 0.0

    th = {"left": extent(x, rx & (x < xo)), "right": extent(x, rx & (x > xo)),
          "top": extent(z, rz & (z < zo)), "bottom": extent(z, rz & (z > zo))}
    inner = {"left": x_lo + th["left"], "right": x_hi - th["right"],
             "top": z_lo + th["top"], "bottom": z_hi - th["bottom"]}
    # SPECFEM2D's distance_min: neighbouring nodes along i (x) and j (z) of every layer
    # element, i and j up to NGLL-1; its j runs up from the bottom row, the mesh's η
    # down from the top, so its rows j < NGLL are the mesh's η > 0
    in_layer = (region > 0)
    dmin = float("inf")
    if bool(in_layer.any()):
        xl, zl = x[in_layer], z[in_layer]
        a_x, a_z = xl[:, 1:, :-1], zl[:, 1:, :-1]
        d_i = (a_x - xl[:, 1:, 1:]) ** 2 + (a_z - zl[:, 1:, 1:]) ** 2
        d_j = (a_x - xl[:, :-1, :-1]) ** 2 + (a_z - zl[:, :-1, :-1]) ** 2
        dmin = float(torch.sqrt(torch.minimum(d_i.min(), d_j.min())))
    return _Layer(th, inner, xo, zo, dmin)


def _damping(mesh, pml, lay: _Layer, *, vp_max: float, damping_factor: float,
             alpha_max: float):
    """``(d_x, alpha_x, d_z, alpha_z)`` at every element GLL node ``(E, ngll, ngll)``,
    float64 (on :func:`~sweep._float64.float64_device`), as ``pml_init.F90`` computes them
    for an element of one kind (fluid or solid: ``vp_max`` and ``damping_factor`` of that
    kind)."""
    work = float64_device(mesh.ibool.device)
    region = pml.region.to(work)
    x, z = mesh.x_e.to(work).double(), mesh.z_e.to(work).double()
    rx = ((region == CPML_X_ONLY) | (region == CPML_XZ)).reshape(-1, 1, 1)
    rz = ((region == CPML_Z_ONLY) | (region == CPML_XZ)).reshape(-1, 1, 1)
    zero = torch.zeros_like(x)
    d_x, a_x, d_z, a_z = zero, zero, zero.clone(), zero.clone()
    log_r = float(np.log(pml.reflection))
    for side, coord, sel, axis in (
            ("bottom", z, rz & (z > lay.z_origin), "z"),
            ("top", z, rz & (z < lay.z_origin), "z"),
            ("right", x, rx & (x > lay.x_origin), "x"),
            ("left", x, rx & (x < lay.x_origin), "x")):
        thick = lay.thickness[side]
        if thick <= 0.0:
            continue
        d0 = -(_NPOWER + 1) * vp_max * log_r / (2.0 * thick)
        ab = (lay.inner[side] - coord) if side in ("left", "top") else (coord - lay.inner[side])
        on = sel & (ab >= 0.0)
        s = ab / thick
        d = d0 / damping_factor * (s * s)
        al = alpha_max * (1.0 - s)
        if axis == "x":
            d_x, a_x = torch.where(on, d, d_x), torch.where(on, al, a_x)
        else:
            d_z, a_z = torch.where(on, d, d_z), torch.where(on, al, a_z)
    return d_x, a_x, d_z, a_z


def _sides(lay: _Layer):
    sides = tuple(s for s in ("left", "right", "top", "bottom") if lay.thickness[s] > 0.0)
    return sides, max([lay.thickness[s] for s in sides] or [0.0])


def outer_wall_nodes(mesh, pml: PMLElements, elements=None) -> torch.Tensor:
    """Global nodes of the layer's outer wall: the nodes of ``pml.outer_faces`` whose
    element is in the layer (and in ``elements``, an ``(E,)`` bool, when given), as
    SPECFEM2D's ``determine_boundary_abs_points_PML``."""
    dev = mesh.ibool.device
    f = pml.outer_faces.to(dev)
    if not f.numel():
        return torch.zeros(0, dtype=torch.long, device=dev)
    keep = pml.region.to(dev)[f[:, 0]] > 0
    if elements is not None:
        keep &= torch.as_tensor(elements, device=dev)[f[:, 0]]
    f = f[keep]
    if not f.numel():
        return torch.zeros(0, dtype=torch.long, device=dev)
    return torch.unique(face_nodes(mesh, f).reshape(-1))


def layer_vp_max(pml: PMLElements, vp_e: torch.Tensor, fluid: torch.Tensor | None = None):
    """``(vp_max over the layer's fluid elements, vp_max over its solid ones)``, 0 for a
    kind the layer has none of; ``fluid`` ``(E,)`` bool (default: every element solid)."""
    reg = pml.region.to(vp_e.device) > 0
    vp = vp_e.detach().reshape(vp_e.shape[0], -1).max(dim=1).values
    fl = (torch.zeros_like(reg) if fluid is None
          else torch.as_tensor(fluid, device=vp_e.device).reshape(-1))
    vmax = lambda sel: float(vp[sel].max()) if bool(sel.any()) else 0.0
    return vmax(reg & fl), vmax(reg & ~fl)


def build_elastic_cpml_specfem(mesh, pml: PMLElements, *, dt: float, f_dominant: float,
                               vp_max: float, solid=None) -> ElasticCPMLProfile:
    """The displacement form's C-PML of SPECFEM2D's layer ``pml``: its damping for a
    solid element (``vp_max`` over the layer's solid elements, ``f_dominant`` its
    largest source frequency ``f0_max``), its corner separation, and its outer wall
    (the outer faces of the layer's solid elements, ``solid`` ``(E,)`` bool, default
    all)."""
    lay = _layer(mesh, pml)
    alpha_max = float(np.pi * f_dominant)
    d_x, a_x, d_z, a_z = _damping(mesh, pml, lay, vp_max=vp_max,
                                  damping_factor=pml.damping_factor_elastic,
                                  alpha_max=alpha_max)
    sides, thick = _sides(lay)
    region = pml.region.to(d_x.device).reshape(-1, 1, 1).expand_as(d_x)
    t_x = max(lay.thickness["left"], lay.thickness["right"])
    t_z = max(lay.thickness["top"], lay.thickness["bottom"])
    pole_gap = (alpha_max / 8.0 * lay.distance_min / max(t_x, t_z)) if thick > 0 else 0.0
    prof = elastic_profile_from_damping(
        d_x, a_x, d_z, a_z, corner=region == CPML_XZ, in_pml=region > 0,
        dt=dt, pole_gap=pole_gap, sides=sides, pml_thickness=thick,
        outer_edge_idx=outer_wall_nodes(mesh, pml, solid))
    return _cast_elastic(prof, mesh.x_e.dtype, mesh.x_e.device)


def _cast_elastic(p: ElasticCPMLProfile, dtype, device) -> ElasticCPMLProfile:
    """``p`` in the mesh's dtype, on its device: cast first, the device may have no float64."""
    from dataclasses import fields, replace

    def cast(t):
        return (t.to(dtype) if t.is_floating_point() else t).to(device)

    out = {}
    for f in fields(p):
        v = getattr(p, f.name)
        if torch.is_tensor(v):
            out[f.name] = cast(v)
        elif isinstance(v, tuple) and v and all(torch.is_tensor(t) for t in v):
            out[f.name] = tuple(cast(t) for t in v)
    return replace(p, **out)


def build_cpml_specfem(mesh, pml: PMLElements, *, dt: float, f_dominant: float,
                       vp_max: float, solid: bool = False) -> CPMLProfile:
    """The potential form's C-PML (:class:`~sweep.sem.cpml.acoustic.CPMLProfile`) with
    the damping and frequency shift SPECFEM2D gives its layer ``pml`` in a fluid
    (``vp_max`` over the layer's fluid elements, ``f_dominant`` = ``f0_max``), at every
    global node; the outer wall is the caller's (a pressure-release set of faces).
    ``solid=True`` gives a solid element's damping instead (``damping_factor_elastic``,
    ``vp_max`` over the solid elements), for SH waves, whose scalar equation is the
    potential form's."""
    lay = _layer(mesh, pml)
    d_x, a_x, d_z, a_z = _damping(mesh, pml, lay, vp_max=vp_max,
                                  damping_factor=(pml.damping_factor_elastic if solid
                                                  else pml.damping_factor_acoustic),
                                  alpha_max=float(np.pi * f_dominant))
    ib = mesh.ibool.reshape(-1).to(d_x.device)
    n = mesh.n_global

    def to_global(v):
        out = torch.zeros(n, dtype=v.dtype, device=v.device)
        return out.scatter_reduce(0, ib, v.reshape(-1), reduce="amax", include_self=True)

    sx, ax_, sz, az_ = (to_global(v) for v in (d_x, a_x, d_z, a_z))

    def coeffs(sig, alp):
        a = torch.exp(-dt * (sig + alp))
        den = sig + alp
        b = (sig / torch.where(den > 0, den, torch.ones_like(den))) * (a - 1.0)
        return a, torch.where(sig > 0, b, torch.zeros_like(b))

    a_x, b_x = coeffs(sx, ax_)
    a_z, b_z = coeffs(sz, az_)
    ibn = mesh.ibool.detach().cpu().numpy()
    lines = (1, 2)                    # both families of element GLL lines: any orientation
    dbx = gradient_on_lines(b_x.cpu().numpy(), mesh.x_global.cpu().double().numpy(), ibn, lines)
    dbz = gradient_on_lines(b_z.cpu().numpy(), mesh.z_global.cpu().double().numpy(), ibn, lines)
    sides, thick = _sides(lay)
    dt_, dev = mesh.x_e.dtype, mesh.x_e.device
    c = lambda t: torch.as_tensor(t).to(dt_).to(dev)     # cast first: MPS has no float64
    return CPMLProfile(sides=sides, pml_thickness=thick,
                       a_x=c(a_x), b_x=c(b_x), dbx_dx=c(dbx),
                       a_z=c(a_z), b_z=c(b_z), dbz_dz=c(dbz),
                       sigma_x=c(sx), alpha_x=c(ax_), sigma_z=c(sz), alpha_z=c(az_))
