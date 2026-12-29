"""The whole Earth as one coupled SEM problem: solid crust, mantle and inner core
(displacement ``u``), fluid outer core (potential ``χ``), on an unstructured hex
mesh -- SPECFEM3D_GLOBE's forward problem with its shear attenuation, transverse
isotropy, Cowling gravity and rotation.

Solid (``compute_forces_crust_mantle``)::

    ∫ ρ w·ü = −∫ ∇w : σ(u) + ∮_CMB,ICB w·(p n) + ∫ w·f,     σ = λ tr ε I + 2μ ε,  λ = κ − 2/3 μ

With attenuation (:mod:`~sweep.sem.globe.attenuation`) ``μ`` is the unrelaxed modulus
and the stress subtracts the memory variables of the step before. Transversely
isotropic elements (:mod:`~sweep.sem.globe.anisotropy`) take ``σ = c : ε`` with the 21
``c_ij`` of a radial symmetry axis instead of the isotropic law. With gravity
(:mod:`~sweep.sem.globe.gravity`, Cowling) the stress gains SPECFEM's non-symmetric
``ρ g`` terms and the body force ``ρ H u``; the fluid drops ``χ ∇ln ρ`` for
``∫ w ∇χ · (−g/vp²) r̂``, and the CMB/ICB pressure gains ``−ρ g u_r``. With rotation
(``Ω`` about +z) the solid's acceleration gains the Coriolis term ``−2Ω × v`` from the
half-step velocity, and the fluid's ``∇χ`` gains SPECFEM's horizontal
``R(−2Ωt) (A, B)``, whose memory arrays advance by ``2Ω Δt R(2Ωt) (∂_y χ, −∂_x χ)``
after each step (its Euler scheme; the result depends only on time differences, so
``t`` counts from the start of the run). With an ocean load
(:mod:`~sweep.sem.globe.ocean`) the surface nodes then take the normal part of their
acceleration with the water's mass added (``compute_coupling_ocean``).

Fluid, SPECFEM's non-gravitating outer core (``compute_forces_outer_core``)::

    u = ∇χ + χ ∇ln ρ = ρ⁻¹∇(ρχ),   p = −ρ χ̈,
    ∫ (ρ/κ) w χ̈ = −∫ ∇w · (∇χ + χ ∇ln ρ) + ∮_CMB,ICB w (u_s·n)

with ``n`` the normal outward from the fluid on both interfaces, so both surface
terms carry a plus (``compute_coupling``). This is the potential SPECFEM's gravity
and rotation terms are added to; it differs from sweep's ``AcousticSEM3D``
potential (``ρχ``) only by where the density's variation enters, a
discretisation-level difference.

Time stepping is the leapfrog in kick-drift form, ``v += Δt ü``, ``u += Δt v`` (``v``
at the half step), algebraically SPECFEM's explicit Newmark (β = 0, γ = 1/2) for the
displacement and the two-level ``u⁺ = 2u − u⁻ + Δt² ü``, which in fp32 loses the long
periods over many steps. SPECFEM's order: the fluid first, from the solid's
displacement at this step; then the solid, from the fluid's new ``χ̈``.

Each medium has its own compact node numbering (the solid sub-mesh is ``mesh``,
where sources and receivers live; the outer core is ``fluid_mesh``); the CMB and
ICB points pair a fluid node with a solid node.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, NamedTuple, Optional

import numpy as np
import torch

from ..._compile import is_compiling
from ..._float64 import accumulate_dtype, float64_device
from .._assembly import contract
from ..fields import FieldSpec
from ..mesh.hexn import FACES, HexMesh, face_quadrature, match_faces, submesh
from .anisotropy import CIJ, GlobeAniso, GlobeTI, aniso_attenuation, love_cij
from .attenuation import GlobeAttenuation
from .gravity import GlobeGravity
from .shape import mesh_shape
from .ocean import GlobeOcean


class NodeLoad(NamedTuple):
    """A load on a few solid nodes, ``val`` ``(k,)`` at ``idx`` ``(k,)``: a step's source
    term in place of an ``(n,)`` array (``simulate`` gives its CMT and point-force loads
    this way, one element's nodes, which the step adds to the force instead of reading a
    whole array per component). ``load * s`` scales it."""
    idx: torch.Tensor
    val: torch.Tensor

    def __mul__(self, s):
        return NodeLoad(self.idx, self.val * s)

    __rmul__ = __mul__


class _Deriv(NamedTuple):
    """The GLL derivative matrix ``D[i, j] = l'_j(ξ_i)`` as a tensor (``t``, for the einsum)
    and as Python floats (``c``, the constants of the compiled multiply-adds)."""
    t: torch.Tensor
    c: tuple


def _deriv(D) -> _Deriv:
    return _Deriv(D, tuple(map(tuple, D.tolist())))


def _unrolled(spec, Dc, F):
    """``contract(spec, D, F)`` as ``n`` multiply-adds whose coefficients are ``D``'s entries
    (the floats ``Dc``) selected on the GLL index of the output point. Compiled, the kernel
    holds them as constants: :func:`contract`'s multiply-adds load a row of ``D`` per point
    and term, fifteen loads per point and field that the fused kernels kept in registers
    until used. Fewer registers, more threads in flight: with the gathers' bounds checks
    gone too (:func:`_gather`), the elastic stiffness kernel went from 207 registers and
    0.98 ms to 128 and 0.47 ms a step in fp32 (PREM, SPECFEM's NEX = 32 mesh, A100), and the
    fp64 one fits under the 255-register limit with all three directions as multiply-adds
    (with a row of ``D`` loaded it spilled, 19 ms)."""
    ins, out = spec.split("->")
    da, b = ins.split(",")
    c = next(ch for ch in da if ch in b)            # the contracted index
    p, n = b.index(c), F.shape[b.index(c)]
    shape = [1] * F.dim()
    shape[p] = n
    pos = torch.arange(n, device=F.device).reshape(shape)
    acc = None
    for k in range(n):
        # the coefficient of F[.., k, ..] at output index i: D[i, k] when D's second index
        # is the contracted one, else D[k, i] (contract()'s order of products and sums)
        vals = [Dc[i][k] if da[1] == c else Dc[k][i] for i in range(n)]
        row = torch.full(shape, vals[-1], dtype=F.dtype, device=F.device)
        for i in range(n - 2, -1, -1):
            row = torch.where(pos == i, vals[i], row)
        t = F.narrow(p, k, 1) * row
        acc = t if acc is None else acc + t
    return acc


def _contract(spec, Dv, F):
    """``contract(spec, D, F)``: the multiply-adds of :func:`_unrolled` while compiling for
    a GPU, else the einsum."""
    if F.is_cuda and is_compiling():
        return _unrolled(spec, Dv.c, F)
    return contract(spec, Dv.t, F)


class _GLLContract(torch.autograd.Function):
    """:func:`_contract` ``(spec, D, F)`` whose derivative in ``F`` is the contraction with
    ``D``'s transpose along the same axis. A GLL contraction along one axis is a linear map
    and its transpose is the contraction with ``Dᵀ``: written so, the backward of the
    compiled step contracts the cotangents with the same multiply-adds as the forward,
    which Inductor fuses with the gathers, the scatters and the pointwise work around them,
    where autograd's own derivative of the multiply-adds sums each broadcast product back
    over the axis, a reduction Inductor writes out in kernels of their own (fp32 elastic
    gradient 7.1 -> 4.7 ms a step, with ``∂_ξ`` no longer a GEMM, :func:`_ref_grad`). A
    derivative rule of the contraction, the same for every equation, not an adjoint of the
    physics."""

    @staticmethod
    def forward(D, F, spec, Dc):
        return _contract(spec, _Deriv(D, Dc), F)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(inputs[0])
        ctx.spec, ctx.Dc = inputs[2], inputs[3]

    @staticmethod
    def backward(ctx, G):
        (D,) = ctx.saved_tensors
        ins, out = ctx.spec.split("->")
        da, b = ins.split(",")          # "xX,ezyX->ezyx" -> "Xx,ezyX->ezyx"
        return None, _GLLContract.apply(D, G, f"{da[1]}{da[0]},{b}->{out}", ctx.Dc), None, None


class _Reciprocal(torch.autograd.Function):
    """``1 / m``, its backward ``-(G r) r`` rather than autograd's ``-G r²``: a node of a
    coarse whole-Earth mesh weighs up to 1e21 kg, so ``r²`` leaves fp32's normal range
    (1.2e-38). The CPU and CUDA keep a few digits of it as a subnormal number; MPS flushes
    it to zero, and the gradient with respect to the density loses those nodes."""

    @staticmethod
    def forward(ctx, m):
        r = 1.0 / m
        ctx.save_for_backward(r)
        return r

    @staticmethod
    def backward(ctx, G):
        (r,) = ctx.saved_tensors
        return -(G * r) * r


def _mirror(f):
    """Whether ``f``'s contractions take :class:`_GLLContract`'s derivative: compiled for a
    GPU, in fp32. In fp64, at two registers a value, the kernels of that backward need more
    than the 255 registers a thread has and spill (elastic gradient 11 -> 33 ms a step), so
    fp64 keeps autograd's derivative, with ``∂_ξ`` as a GEMM (:func:`_ref_grad`)."""
    return f.dtype != torch.float64 and f.is_cuda and is_compiling()


def _c(spec, Dv, f):
    """``contract(spec, D, f)`` (``Dv`` a :class:`_Deriv` or the tensor ``D``), with the
    transposed contraction as its derivative when :func:`_mirror`."""
    if not isinstance(Dv, _Deriv):
        Dv = _Deriv(Dv, tuple(map(tuple, Dv.tolist())))
    if _mirror(f):
        return _GLLContract.apply(Dv.t, f, spec, Dv.c)
    return _contract(spec, Dv, f)


def _dxi(D, f):   return _c("xX,ezyX->ezyx", D, f)
def _deta(D, f):  return _c("yY,ezYx->ezyx", D, f)
def _dgam(D, f):  return _c("zZ,eZyx->ezyx", D, f)
def _DTxi(D, F):  return _c("Xx,ezyX->ezyx", D, F)
def _DTeta(D, F): return _c("Yy,ezYx->ezyx", D, F)
def _DTgam(D, F): return _c("Zz,eZyx->ezyx", D, F)


def _gather(x, idx):
    """``x[idx]``; compiled, as ``aten._unsafe_index``: Inductor then drops the bounds check
    it puts on every indirect load (an assert and a branch each, fifteen per point and
    field in the stiffness kernel; ``idx`` is the mesh's ``ibool``, checked when built)."""
    if is_compiling():
        return torch.ops.aten._unsafe_index(x, [idx])
    return x[idx]


def _assemble(like, idx, r):
    """``zeros_like(like).index_add(0, idx, r)``; compiled, without the bounds checks
    (``aten._unsafe_index_put``)."""
    if is_compiling():
        return torch.ops.aten._unsafe_index_put(torch.zeros_like(like), [idx], r, True)
    return torch.zeros_like(like).index_add(0, idx, r)


def _ref_grad(D, f):
    """``(∂_ξ f, ∂_η f, ∂_γ f)`` of an element-local field ``f`` ``(E, z, y, x)``.

    Compiled for a GPU each is ``n`` multiply-adds (:func:`_unrolled`), which Inductor fuses
    with the gather of the field and the metric into one kernel. Where a gradient flows
    back through ``f`` without :func:`_mirror` (fp64), ``∂_ξ`` (the contiguous axis) is the
    einsum, one GEMM over all GLL points: autograd's derivative of the multiply-adds fuses
    the three transposes with the scatter into one kernel that spills its registers, and
    the GEMM's input makes Inductor write the gathered field once (fp64 elastic gradient
    11.2 ms a step; a forward without a graph fits as it is, 2.2 ms against 3.6 with the
    GEMM). (Compiled, the choice is made per traced graph: dynamo guards on what decides
    it.)"""
    gemm = f.requires_grad and not _mirror(f)
    Dt = D.t if isinstance(D, _Deriv) else D
    a = contract("xX,ezyX->ezyx", Dt, f, unroll=False) if gemm else _dxi(D, f)
    return a, _deta(D, f), _dgam(D, f)


def _metric(mesh: HexMesh):
    """The nine ``∂ξ_m/∂x_d`` ``(E, n, n, n)``, each contiguous (strided views of ``inv_J``
    cost the elastic step 3-8%)."""
    J = mesh.inv_J
    return tuple(J[..., m, d].contiguous() for m in range(3) for d in range(3))


@dataclass
class GlobeInterface:
    """The CMB/ICB quadrature points: per point the fluid node, the solid node, the
    weight ``w_a w_b |J| |∇ξ_m|`` on the fluid element's face and the unit normal
    outward from the fluid. A point on a face edge appears once per face."""
    fluid_node: torch.Tensor          # (P,)
    solid_node: torch.Tensor          # (P,)
    weight: torch.Tensor              # (P,)
    normal: torch.Tensor              # (P, 3)
    parent_node: torch.Tensor         # (P,) node of the full mesh
    fluid_elem: torch.Tensor          # (P,) fluid element (in the fluid sub-mesh)
    fluid_slot: torch.Tensor          # (P,) its flat (γ, η, ξ) GLL slot
    solid_elem: Optional[torch.Tensor] = None   # (P,) solid element across (solid sub-mesh)

    @property
    def n_points(self) -> int:
        return int(self.fluid_node.numel())


def find_interface(mesh: HexMesh, fluid, solid_local, fluid_local, fluid_elem_local,
                   solid_elem_local=None):
    """The fluid-solid faces of ``mesh`` (``fluid`` an ``(E,)`` bool), as a
    :class:`GlobeInterface` on the media's compact numberings."""
    pairs, _ = match_faces(mesh)
    fl = np.asarray(fluid)
    a_f, b_f = fl[pairs[:, 0]], fl[pairs[:, 2]]
    cross = a_f != b_f
    p = pairs[cross]
    # (fluid elem, fluid face, solid elem, solid face)
    fe = np.where(a_f[cross], p[:, 0], p[:, 2])
    ff = np.where(a_f[cross], p[:, 1], p[:, 3])
    se = np.where(a_f[cross], p[:, 2], p[:, 0])
    sf = np.where(a_f[cross], p[:, 3], p[:, 1])
    n = mesh.ngll
    nodes, weights, normals, felem, fslot, selem = [], [], [], [], [], []
    slot_grid = torch.arange(n ** 3).reshape(n, n, n)
    for f, (m, s) in enumerate(FACES):
        sel = np.flatnonzero(ff == f)
        if sel.size == 0:
            continue
        e = torch.as_tensor(fe[sel], device=mesh.ibool.device)
        node, w, nrm = face_quadrature(mesh, e, m, s)
        # the solid side must hold the same nodes (in its own orientation)
        for sface in np.unique(sf[sel]):
            ss = sel[sf[sel] == sface]
            sm, sn = FACES[sface]
            snode, _, _ = face_quadrature(mesh, torch.as_tensor(se[ss], device=mesh.ibool.device),
                                          sm, sn)
            fnode = node[np.searchsorted(sel, ss)]
            if not torch.equal(torch.sort(fnode, 1)[0], torch.sort(snode, 1)[0]):
                raise ValueError("a fluid-solid face does not share its nodes with the solid "
                                 "face it matches: non-conforming interface")
        sl = [slice(None)] * 3
        sl[2 - m] = 0 if s < 0 else n - 1
        slots = slot_grid[tuple(sl)].reshape(1, -1).expand(len(sel), -1)
        nodes.append(node)
        weights.append(w)
        normals.append(nrm)
        felem.append(fluid_elem_local[e][:, None].expand(-1, n * n))
        fslot.append(slots.to(node.device))
        if solid_elem_local is not None:
            se_t = torch.as_tensor(se[sel], device=mesh.ibool.device)
            selem.append(solid_elem_local[se_t][:, None].expand(-1, n * n))
    if not nodes:
        empty = torch.zeros(0, dtype=torch.long, device=mesh.ibool.device)
        z = torch.zeros(0, dtype=mesh.x_e.dtype, device=mesh.x_e.device)
        return GlobeInterface(empty, empty, z, z.reshape(0, 3), empty, empty, empty, empty)
    node = torch.cat(nodes).reshape(-1)
    return GlobeInterface(fluid_node=fluid_local[node], solid_node=solid_local[node],
                          weight=torch.cat(weights).reshape(-1),
                          normal=torch.cat(normals).reshape(-1, 3), parent_node=node,
                          fluid_elem=torch.cat(felem).reshape(-1),
                          fluid_slot=torch.cat(fslot).reshape(-1),
                          solid_elem=torch.cat(selem).reshape(-1) if selem else None)


@dataclass
class GlobeSEM3D:
    """Cached operators of the coupled solid-fluid Earth (see the module note)."""

    field_specs: ClassVar[list] = [
        FieldSpec("u_x", supports_source=True, supports_receiver=True, seis_key="seis_x"),
        FieldSpec("u_y", supports_source=True, supports_receiver=True, seis_key="seis_y"),
        FieldSpec("u_z", supports_source=True, supports_receiver=True, seis_key="seis_z"),
        FieldSpec("chi", internal=True),
        FieldSpec("v_x", internal=True),          # the half-step velocities (kick-drift)
        FieldSpec("v_y", internal=True),
        FieldSpec("v_z", internal=True),
        FieldSpec("chi_v", internal=True),
    ]

    mesh: HexMesh                     # the solid part: sources and receivers live here
    fluid_mesh: Optional[HexMesh]     # the outer core
    solid_node: torch.Tensor          # (n_solid,) node of the full mesh
    fluid_node: torch.Tensor          # (n_fluid,)
    ifc: GlobeInterface

    rho: torch.Tensor                 # (E_s, n, n, n)
    kappa: torch.Tensor
    mu: torch.Tensor
    rho_f: torch.Tensor               # (E_f, n, n, n)
    kappa_f: torch.Tensor
    grad_ln_rho: Optional[torch.Tensor]   # (n_fluid, 3)
    ifc_rho: torch.Tensor             # (P,) density in p = -rho chi_dd at each CMB/ICB point

    mass: torch.Tensor                # (n_solid,)  sum rho w|J|
    mass_f: torch.Tensor              # (n_fluid,)  sum (rho/kappa) w|J|
    attenuation: Optional[GlobeAttenuation] = None   # on the solid elements
    ti: Optional[GlobeTI] = None                     # transversely isotropic solid elements
    gravity: Optional[GlobeGravity] = None           # Cowling gravity on the nodes
    rotation: Optional[float] = None                 # Ω (rad/s) about +z (a float or a 0-d tensor), or None
    ocean: Optional["GlobeOcean"] = None             # ocean load, on solid nodes
    aniso: Optional[GlobeAniso] = None               # fully anisotropic solid elements

    def __post_init__(self):
        self._split_phases = False       # a part of sweep.sem.globe.dd sets it (see solid_force)
        self._D = _deriv(self.mesh.deriv)
        self._I = _metric(self.mesh)
        self._wJ = self.mesh.w_jac
        # the step's node numbering in int32: half the bytes of each gather's and scatter's
        # index, and fewer registers in the kernels that hold fifteen of them at once
        self._ib = self.mesh.ibool.to(torch.int32)
        # sum_e w|J| at each solid node: the gravity's rho H s is a product of node values,
        # so its assembly is this times rho H s (solid_force)
        ib = self.mesh.ibool
        self._wJ_node = (None if self.gravity is None else
                         torch.zeros(self.mesh.n_global, dtype=self._wJ.dtype, device=ib.device)
                         .index_add(0, ib.reshape(-1), self._wJ.reshape(-1)))
        att = self.attenuation
        self._mem = att is not None and att.memory
        # the modulus that multiplies the strain: with attenuation the unrelaxed one,
        # mu(1 Hz) -> relaxed -> unrelaxed (SPECFEM's prepare_attenuation, then
        # prepare_elastic_elements), with or without memory variables
        self._mu_s = (self.mu if att is None else
                      self.mu * att.scale_factor * att.one_minus_sum_beta)
        if self._mem:            # c_l = factor_common_l / (1 - sum beta) * mu_U
            self._c_ratio = att.factor_common / att.one_minus_sum_beta
            self._c = self._c_ratio * self._mu_s
        an = self.aniso
        c_an = None
        if an is not None:       # SPECFEM: the c_ij shifted twice; muvstore their radial c44
            if att is None:
                c_an = an.cij
            else:
                el = an.elements
                c_an, mu_an = aniso_attenuation(an.cij, att.scale_factor[el],
                                                att.one_minus_sum_beta[el], an.ic, an.bond,
                                                an.bond_inv)
                self._mu_s = self._mu_s.index_copy(0, el, mu_an)
                if self._mem:
                    self._c = self._c_ratio * self._mu_s
        self._l2m = self.kappa + (4.0 / 3.0) * self._mu_s
        self._lam = self._l2m - 2.0 * self._mu_s
        ti = self.ti
        els, cs = [], []
        if ti is not None:       # SPECFEM: muv and muh both unrelaxed, then the c_ij
            el = ti.elements
            muh = (ti.muh if att is None else
                   ti.muh * att.scale_factor[el] * att.one_minus_sum_beta[el])
            els.append(el)
            cs.append(love_cij(self.kappa[el], ti.kappah, self._mu_s[el], muh, ti.eta, ti.bond))
        if an is not None:
            els.append(an.elements)
            cs.append(c_an)
        # the elements whose stress is c : eps (TI and fully anisotropic), and their c_ij
        self._aniso_el = torch.cat(els) if els else None
        self._cij = torch.cat(cs, 1) if cs else None
        # the step reads them as 21 tensors of their own: rows selected from the stacked one
        # would each take a select_backward, a zero array of all 21 rows, in a gradient
        self._cij_rows = None if self._cij is None else self._cij.unbind(0)
        self._inv_M = _Reciprocal.apply(self.mass)
        if self.fluid_mesh is not None:
            self._Df = _deriv(self.fluid_mesh.deriv)
            self._If = _metric(self.fluid_mesh)
            self._wJf = self.fluid_mesh.w_jac
            self._ibf = self.fluid_mesh.ibool.to(torch.int32)
            self._inv_Mf = _Reciprocal.apply(self.mass_f)
            self._gl_e = (None if (self.grad_ln_rho is None or self.gravity is not None) else
                          tuple(self.grad_ln_rho[:, c][self.fluid_mesh.ibool] for c in range(3)))
            self._fg_e = (None if self.gravity is None else
                          self.gravity.fluid_g.unbind(0) if self.gravity.fluid_g.dim() == 5 else
                          tuple(self.gravity.fluid_g[c][self.fluid_mesh.ibool] for c in range(3)))
        ifc = self.ifc
        self._ifc_wn = ifc.weight[:, None] * ifc.normal          # (P, 3)
        self._two_omega = (None if self.rotation is None else
                           2.0 * self.rotation if torch.is_tensor(self.rotation) else
                           2.0 * float(self.rotation))
        if self.ocean is not None:  # SPECFEM's rmass_ocean_load: 1 / (M + water)
            self._inv_Mo = _Reciprocal.apply(self.mass[self.ocean.nodes] + self.ocean.water)

    # ------------------------------------------------------------------ #
    @classmethod
    def build(cls, mesh: HexMesh, fluid, rho, kappa, mu, *,
              grad_ln_rho="mesh", interface_rho="fluid", attenuation=None,
              transverse=None, gravity=False, rotation=False,
              ocean=None, anisotropy=None, interface_radii=None) -> "GlobeSEM3D":
        """``fluid``: ``(E,)`` bool, the outer-core elements. ``rho``, ``kappa``, ``mu``:
        ``(E, n, n, n)`` on every GLL node of ``mesh`` (``mu`` is ignored in the fluid).

        ``grad_ln_rho`` -- the outer core's ``∇ln ρ``: ``"mesh"`` differentiates
        ``ln ρ`` on the fluid elements (|J|-weighted mean at shared nodes), an
        ``(n_global, 3)`` tensor gives it on the nodes of ``mesh``, ``None`` drops
        the term. ``interface_rho`` -- the density in ``p = −ρ χ̈`` on the CMB/ICB:
        ``"fluid"`` (the fluid's own at the point), or ``(rho_cmb, rho_icb)``
        constants as SPECFEM uses them (the interface whose fluid normal points
        away from the centre is the CMB). ``attenuation`` -- a :class:`GlobeAttenuation`
        whose per-node arrays cover the SOLID elements, in the solid sub-mesh's order
        (the elements of ``mesh`` with ``fluid`` false), or ``None``. ``transverse`` --
        transverse isotropy with a radial axis: a dict ``elements`` ``(E,)`` bool (the TI
        elements, solid), ``kappah``, ``muh``, ``eta`` ``(E, n, n, n)``; ``kappa`` and
        ``mu`` are then the vertical moduli ``κ_v``, ``μ_v``. ``gravity`` -- SPECFEM's
        Cowling gravity from PREM's density (:class:`GlobeGravity`); the fluid then has
        no ``χ ∇ln ρ`` term (``grad_ln_rho`` is not used). There every number of the gravity
        terms is PREM's, their density included, so ``rho``'s gradient leaves gravity out;
        ``gravity=RadialGravity(r, g)`` takes ``g(r)`` as a parameter of its own and the
        model's density in the terms, and ``gravity="density"`` integrates ``g`` from the
        model's own spherically averaged density, so ``rho``'s gradient has both (eager;
        :mod:`~sweep.sem.globe.gravity`). ``rotation`` -- ``True`` for
        SPECFEM's ``ROTATION`` (``Ω = 2π / 24 h`` about +z), a float for another ``Ω``
        in rad/s (or a 0-d tensor, for its gradient), ``False`` for none. ``ocean`` -- a :class:`GlobeOcean` on nodes of
        ``mesh`` (:func:`~sweep.sem.globe.ocean.ocean_load`), or ``None``.
        ``anisotropy`` -- full anisotropy: a dict ``elements`` ``(E,)`` bool (solid, not
        TI) and ``cij`` ``(21, E, n, n, n)`` the Cartesian c11 .. c66 at the model's
        reference frequency; inner-core elements must be hexagonal about z (SPECFEM's
        ``ANISOTROPIC_INNER_CORE``), the others are any (``ANISOTROPIC_3D_MANTLE``);
        ``kappa`` and ``mu`` are not used there. ``interface_radii`` -- ``(r_cmb, r_icb)``
        (m), where the mesh's core boundaries are, for gravity's tables (``None``: PREM's;
        a SPECFEM mesh of another reference model: :func:`~sweep.sem.globe.specfem.specfem_interface_radii`). The sources
        and stations sit on the mesh's :class:`~sweep.sem.globe.shape.EarthShape`, and
        with gravity its ellipticity is removed before the radial tables are read.
        """
        dev = mesh.ibool.device
        fluid = (fluid.to(dev, torch.bool) if torch.is_tensor(fluid)
                 else torch.as_tensor(np.asarray(fluid), dtype=torch.bool, device=dev))
        smesh, solid_node = submesh(mesh, ~fluid)
        has_fluid = bool(fluid.any())
        fmesh, fluid_node = (submesh(mesh, fluid) if has_fluid else
                             (None, torch.zeros(0, dtype=torch.long, device=dev)))
        solid_local = torch.full((mesh.n_global,), -1, dtype=torch.long, device=dev)
        solid_local[solid_node] = torch.arange(solid_node.numel(), device=dev)
        fluid_local = torch.full((mesh.n_global,), -1, dtype=torch.long, device=dev)
        fluid_local[fluid_node] = torch.arange(fluid_node.numel(), device=dev)
        felem_local = torch.full((mesh.n_elements,), -1, dtype=torch.long, device=dev)
        felem_local[fluid] = torch.arange(int(fluid.sum()), device=dev)
        selem_local = torch.full((mesh.n_elements,), -1, dtype=torch.long, device=dev)
        selem_local[~fluid] = torch.arange(int((~fluid).sum()), device=dev)
        ifc = find_interface(mesh, fluid.cpu().numpy(), solid_local, fluid_local, felem_local,
                             selem_local)

        rho_s, kappa_s, mu_s = rho[~fluid], kappa[~fluid], mu[~fluid]
        mass = torch.zeros(smesh.n_global, dtype=rho.dtype, device=dev).index_add(
            0, smesh.ibool.reshape(-1), (rho_s * smesh.w_jac).reshape(-1))
        if has_fluid:
            rho_f, kappa_f = rho[fluid], kappa[fluid]
            mass_f = torch.zeros(fmesh.n_global, dtype=rho.dtype, device=dev).index_add(
                0, fmesh.ibool.reshape(-1), (rho_f / kappa_f * fmesh.w_jac).reshape(-1))
            if isinstance(grad_ln_rho, str) and grad_ln_rho == "mesh":
                gl = _grad_ln_rho_from_mesh(fmesh, rho_f)
            elif grad_ln_rho is None:
                gl = None
            else:
                gl = torch.as_tensor(grad_ln_rho, dtype=rho.dtype, device=dev)[fluid_node]
            if isinstance(interface_rho, str) and interface_rho == "fluid":
                ir = rho_f.reshape(rho_f.shape[0], -1)[ifc.fluid_elem, ifc.fluid_slot]
            else:
                r_cmb, r_icb = interface_rho
                xyz = mesh.xyz_global[ifc.parent_node]
                outward = (ifc.normal * xyz).sum(-1) > 0
                ir = torch.where(outward, torch.full_like(ifc.weight, float(r_cmb)),
                                 torch.full_like(ifc.weight, float(r_icb)))
        else:
            empty = rho.new_zeros((0,) + rho.shape[1:])
            rho_f = kappa_f = empty
            mass_f = rho.new_zeros(0)
            gl = None
            ir = rho.new_zeros(0)
        ti = None
        if transverse is not None:
            tel = torch.as_tensor(np.asarray(transverse["elements"]) if not torch.is_tensor(
                transverse["elements"]) else transverse["elements"], device=dev).to(torch.bool)
            if bool((tel & fluid).any()):
                raise ValueError("transverse isotropy on a fluid element")
            on_solid = tel[~fluid]                            # in the solid sub-mesh's order
            pick = lambda t: torch.as_tensor(t, device=dev)[tel]
            ti = GlobeTI.build(smesh, on_solid, pick(transverse["kappah"]), pick(transverse["muh"]),
                               pick(transverse["eta"]))
        an = None
        if anisotropy is not None:
            from .constants import RCMB, RICB
            ael = torch.as_tensor(np.asarray(anisotropy["elements"]) if not torch.is_tensor(
                anisotropy["elements"]) else anisotropy["elements"], device=dev).to(torch.bool)
            if bool((ael & fluid).any()):
                raise ValueError("anisotropy on a fluid element")
            if transverse is not None and bool((ael & tel).any()):
                raise ValueError("an element is both transversely isotropic and anisotropic")
            on_solid = ael[~fluid]
            cij = torch.as_tensor(anisotropy["cij"], device=dev)
            if cij.shape[1] == mesh.n_elements:
                cij = cij[:, ael]
            rmid = torch.sqrt(smesh.x_e ** 2 + smesh.y_e ** 2 + smesh.z_e ** 2).flatten(1).mean(1)
            ic = (rmid < 0.5 * (RICB + RCMB))[on_solid].cpu().numpy()
            an = GlobeAniso.build(smesh, on_solid, cij, ic)
        grav = None
        moving = mesh.x_e.requires_grad and torch.is_grad_enabled()
        if isinstance(gravity, str) and gravity != "density":
            raise ValueError(f"gravity must be a bool, 'density' or a RadialGravity, not {gravity!r}")
        from .gravity import RadialGravity
        if isinstance(gravity, (str, RadialGravity)):
            if isinstance(gravity, str):
                if moving:
                    raise NotImplementedError("gravity='density' with a gradient of the mesh's nodes: "
                                              "give g as a RadialGravity")
                gravity = RadialGravity.from_density(mesh, rho)
            grav = GlobeGravity.radial(gravity, smesh, fmesh, ifc, rho_s, rho_f, kappa_f)
        elif gravity:
            if moving:
                raise NotImplementedError("gravity=True reads tables at the nearest radius, which have no "
                                          "derivative in the nodes' positions: use gravity=RadialGravity(r, g)")
            from .constants import RCMB, RICB
            sx = smesh.xyz_global.detach().cpu().double().numpy()
            fx = (fmesh.xyz_global.detach().cpu().double().numpy() if has_fluid
                  else np.zeros((0, 3)))
            xyz_p = mesh.xyz_global[ifc.parent_node]
            is_cmb = ((ifc.normal * xyz_p).sum(-1) > 0).cpu().numpy()
            shp = mesh_shape(mesh)
            grav = GlobeGravity.specfem(sx, np.linalg.norm(sx, axis=1) < 0.5 * (RICB + RCMB), fx,
                                        is_cmb, dtype=rho.dtype, device=dev,
                                        ellipticity=shp.ellipticity, one_crust=shp.one_crust,
                                        interface_radii=interface_radii)
        if rotation is True:
            from .constants import OMEGA_EARTH
            omega = OMEGA_EARTH
        elif torch.is_tensor(rotation) and rotation.requires_grad:
            omega = rotation.to(accumulate_dtype(dev)).to(dev).reshape(())
        else:
            omega = float(rotation) if rotation else None
        oc = None
        if ocean is not None:
            from .ocean import GlobeOcean
            nd = solid_local[torch.as_tensor(ocean.nodes, device=dev)]
            if bool((nd < 0).any()):
                raise ValueError("ocean load on a node that is not in the solid")
            oc = GlobeOcean(nodes=nd, normal=torch.as_tensor(ocean.normal, dtype=rho.dtype,
                                                            device=dev),
                            water=torch.as_tensor(ocean.water, dtype=rho.dtype, device=dev))
        return cls(mesh=smesh, fluid_mesh=fmesh, solid_node=solid_node, fluid_node=fluid_node,
                   ifc=ifc, rho=rho_s, kappa=kappa_s, mu=mu_s, rho_f=rho_f, kappa_f=kappa_f,
                   grad_ln_rho=gl, ifc_rho=ir, mass=mass, mass_f=mass_f,
                   attenuation=attenuation, ti=ti, gravity=grav, rotation=omega, ocean=oc,
                   aniso=an)

    # ------------------------------------------------------------------ #
    def init_state(self, dt, device, dtype):
        """``(u_x, u_y, u_z, χ, v_x, v_y, v_z, χ̇)`` (``v`` at the half step), and with
        memory variables also the ``5 L`` fields ``R_lj`` ``(E_s, n, n, n)`` (SLS ``l``,
        component ``j``; ``l`` outer) and the five of the previous deviatoric strain
        (components xx, yy, xy, xz, yz; zz = −xx − yy), and with rotation the fluid's
        memory arrays ``A``, ``B`` ``(E_f, n, n, n)`` and the step count (a float64
        scalar; float32 on MPS, exact to 2^24 steps). Each memory variable is a field of its own, not a slice of one
        ``(L, 5, ...)`` array: compiled, their update then joins the stress's kernel, which
        reads them anyway, instead of reading them all again in a kernel of its own (with
        memory variables, fp32 3.6 -> 2.4 ms a step on SPECFEM's NEX = 32 mesh)."""
        zs = lambda: torch.zeros(self.mesh.n_global, device=device, dtype=dtype)
        zf = lambda: torch.zeros(self.fluid_node.numel(), device=device, dtype=dtype)
        state = (zs(), zs(), zs(), zf(), zs(), zs(), zs(), zf())
        if self._mem:
            e = tuple(self.mesh.ibool.shape)
            state += tuple(torch.zeros(e, device=device, dtype=dtype)
                           for _ in range(5 * self.attenuation.n_sls + 5))
        if self._two_omega is not None:
            ef = ((0,) + tuple(self.mesh.ibool.shape[1:]) if self.fluid_mesh is None
                  else tuple(self.fluid_mesh.ibool.shape))
            state += (torch.zeros(ef, device=device, dtype=dtype),
                      torch.zeros(ef, device=device, dtype=dtype),
                      torch.zeros((), device=device, dtype=accumulate_dtype(device)))
        return state

    def _div_gemm(self, fx):
        """Whether the divergence takes ``∂_ξ``'s transpose of the flux ``fx`` as the GEMM
        (else as multiply-adds). A part of a decomposed Earth (:mod:`~sweep.sem.globe.dd`)
        compiles its step's phases one by one: in fp64 Inductor then fuses the divergence's
        transposes and the scatter into one kernel that spills its registers (A100, a part
        of SPECFEM's NEX = 32 mesh, full physics: 27 ms a step on two parts against 7.5
        whole); the GEMM keeps it under the limit (8.9 ms). The whole step, compiled in one
        piece, keeps the multiply-adds, which are 8% faster there."""
        return self._split_phases and fx.dtype == torch.float64

    def solid_force(self, ux, uy, uz, R=None, want_strain=False):
        """``K u`` assembled on the solid nodes, ``(Kx, Ky, Kz)``; with memory variables
        ``R`` (``R[l][j]``, SLS ``l``, component ``j``) they are subtracted from the
        stress, and ``want_strain`` also returns the deviatoric strain's five components
        ``(E_s, n, n, n)``."""
        D, ib = self._D, self._ib
        (Ixx, Ixy, Ixz, Iex, Iey, Iez, Igx, Igy, Igz) = self._I

        def grad(f):
            a, b, c = _ref_grad(D, f)
            return (Ixx * a + Iex * b + Igx * c, Ixy * a + Iey * b + Igy * c,
                    Ixz * a + Iez * b + Igz * c)

        sx, sy, sz = _gather(ux, ib), _gather(uy, ib), _gather(uz, ib)
        gxx, gxy, gxz = grad(sx)
        gyx, gyy, gyz = grad(sy)
        gzx, gzy, gzz = grad(sz)
        # from kappa and mu in the step, as __post_init__ does (the same rounding): one array
        # fewer to read, and in a gradient one fewer whose share each step adds up
        mu = self._mu_s
        l2m = self.kappa + (4.0 / 3.0) * mu
        lam = l2m - 2.0 * mu
        sxx = l2m * gxx + lam * (gyy + gzz)
        syy = l2m * gyy + lam * (gxx + gzz)
        szz = l2m * gzz + lam * (gxx + gyy)
        sxy = mu * (gxy + gyx)
        sxz = mu * (gzx + gxz)
        syz = mu * (gzy + gyz)
        if self._aniso_el is not None:   # compute_element_tiso / _aniso: one order for both
            el = self._aniso_el
            c = dict(zip(CIJ, self._cij_rows))
            k = lambda i, j: c[(i - 1, j - 1)]
            dxx, dyy, dzz = gxx[el], gyy[el], gzz[el]
            exy, exz, eyz = gxy[el] + gyx[el], gzx[el] + gxz[el], gzy[el] + gyz[el]
            rows = {}
            for name, (a, b, cc, d, e, f) in {
                    "xx": ((1, 1), (1, 6), (1, 2), (1, 5), (1, 4), (1, 3)),
                    "yy": ((1, 2), (2, 6), (2, 2), (2, 5), (2, 4), (2, 3)),
                    "zz": ((1, 3), (3, 6), (2, 3), (3, 5), (3, 4), (3, 3)),
                    "xy": ((1, 6), (6, 6), (2, 6), (5, 6), (4, 6), (3, 6)),
                    "xz": ((1, 5), (5, 6), (2, 5), (5, 5), (4, 5), (3, 5)),
                    "yz": ((1, 4), (4, 6), (2, 4), (4, 5), (4, 4), (3, 4))}.items():
                rows[name] = (k(*a) * dxx + k(*b) * exy + k(*cc) * dyy + k(*d) * exz
                              + k(*e) * eyz + k(*f) * dzz)
            sxx = sxx.index_copy(0, el, rows["xx"])
            syy = syy.index_copy(0, el, rows["yy"])
            szz = szz.index_copy(0, el, rows["zz"])
            sxy = sxy.index_copy(0, el, rows["xy"])
            sxz = sxz.index_copy(0, el, rows["xz"])
            syz = syz.index_copy(0, el, rows["yz"])
        if R is not None:            # SPECFEM's stress_attenuation_contrib, one SLS at a time
            for Rl in R:
                sxx = sxx - Rl[0]
                syy = syy - Rl[1]
                szz = szz + Rl[0] + Rl[1]
                sxy = sxy - Rl[2]
                sxz = sxz - Rl[3]
                syz = syz - Rl[4]
        syx, szx, szy = sxy, sxz, syz
        wJ = self._wJ
        body = None
        if self.gravity is not None:     # SPECFEM's compute_element_gravity
            gv, Hv = self.gravity.solid_g, self.gravity.solid_H
            gx, gy, gz = (gv.unbind(0) if gv.dim() == 5 else      # GlobeGravity.radial's
                          (_gather(gv[0], ib), _gather(gv[1], ib), _gather(gv[2], ib)))
            sxx = sxx + sy * gy + sz * gz
            syy = syy + sx * gx + sz * gz
            szz = szz + sx * gx + sy * gy
            sxy = sxy - sx * gy
            syx = syx - sy * gx
            sxz = sxz - sx * gz
            szx = szx - sz * gx
            syz = syz - sy * gz
            szy = szy - sz * gy
            # rho H s, on the nodes: assembled, sum_e w|J| rho H s = (sum_e w|J|) rho H s.
            # Element by element (as SPECFEM) its six gathers joined the divergence's kernel,
            # which in fp64 then spilled its registers (20 of 29 ms a step).
            Hxx, Hyy, Hzz, Hxy, Hxz, Hyz = (Hv[k] for k in range(6))
            W = self._wJ_node
            body = (W * (ux * Hxx + uy * Hxy + uz * Hxz), W * (ux * Hxy + uy * Hyy + uz * Hyz),
                    W * (ux * Hxz + uy * Hyz + uz * Hzz))

        def div(qx, qy, qz):
            fx = wJ * (Ixx * qx + Ixy * qy + Ixz * qz)
            return ((contract("Xx,ezyX->ezyx", D.t, fx, unroll=False) if self._div_gemm(fx)
                     else _DTxi(D, fx))
                    + _DTeta(D, wJ * (Iex * qx + Iey * qy + Iez * qz))
                    + _DTgam(D, wJ * (Igx * qx + Igy * qy + Igz * qz)))

        idx = ib.reshape(-1)
        out = []
        # the equation of u_c takes the column c of sigma (sigma_dc, d = x, y, z)
        for c, r in enumerate((div(sxx, syx, szx), div(sxy, syy, szy), div(sxz, syz, szz))):
            K = _assemble(ux, idx, r.reshape(-1))
            if body is not None:          # sum_terms += rho_s_H: the force gets minus it
                K = K - body[c]
            out.append(K)
        if not want_strain:
            return tuple(out)
        third = (1.0 / 3.0) * (gxx + gyy + gzz)             # compute_element_deviatoric_strain
        e = (gxx - third, gyy - third, 0.5 * (gxy + gyx), 0.5 * (gzx + gxz), 0.5 * (gzy + gyz))
        return out[0], out[1], out[2], e

    def fluid_force(self, chi, urot=None):
        """``∫ ∇w · (∇χ + χ ∇ln ρ)`` assembled on the fluid nodes. ``urot``: the
        rotation's horizontal ``(u_x, u_y)`` ``(E_f, n, n, n)`` added to ``∇χ`` (SPECFEM's
        ``dpotentialdx_with_rot``); then also returns the plain ``(∂_x χ, ∂_y χ)``."""
        fm = self.fluid_mesh
        D, ib = self._Df, self._ibf
        (Ixx, Ixy, Ixz, Iex, Iey, Iez, Igx, Igy, Igz) = self._If
        c = _gather(chi, ib)
        a, b, g = _dxi(D, c), _deta(D, c), _dgam(D, c)
        gx = Ixx * a + Iex * b + Igx * g
        gy = Ixy * a + Iey * b + Igy * g
        gz = Ixz * a + Iez * b + Igz * g
        plain = (gx, gy)
        if urot is not None:
            gx = gx + urot[0]
            gy = gy + urot[1]
        if self._gl_e is not None:
            gx = gx + c * self._gl_e[0]
            gy = gy + c * self._gl_e[1]
            gz = gz + c * self._gl_e[2]
        wJ = self._wJf
        r = (_DTxi(D, wJ * (Ixx * gx + Ixy * gy + Ixz * gz))
             + _DTeta(D, wJ * (Iex * gx + Iey * gy + Iez * gz))
             + _DTgam(D, wJ * (Igx * gx + Igy * gy + Igz * gz)))
        if self._fg_e is not None:       # gravity: sum_terms += wJ grad(chi) . (-g/vp^2) r
            fx, fy, fz = self._fg_e
            r = r - wJ * (gx * fx + gy * fy + gz * fz)
        K = _assemble(chi, ib.reshape(-1), r.reshape(-1))
        return K if urot is None else (K, plain)

    def fluid_residual(self, ux, uy, uz, chi, urot=None):
        """The fluid's right-hand side ``s_f − K_f`` on its nodes (the CMB/ICB's ``u·n``
        less the force), and the rotation's plain ``(∂_x χ, ∂_y χ)`` (else ``None``).
        On a partition (:mod:`~sweep.sem.globe.dd`) a node shared with another holds
        this partition's share until the shares are summed."""
        ifc = self.ifc
        g0 = None
        un = (self._ifc_wn[:, 0] * ux[ifc.solid_node] + self._ifc_wn[:, 1] * uy[ifc.solid_node]
              + self._ifc_wn[:, 2] * uz[ifc.solid_node])
        s_f = torch.zeros_like(chi).index_add(0, ifc.fluid_node, un)
        if urot is None:
            Kf = self.fluid_force(chi)
        else:
            Kf, g0 = self.fluid_force(chi, urot)
        return s_f - Kf, g0

    def whole_earth(self, fields, what="displacement"):
        """The whole Earth's displacement (``what="displacement"``) or velocity
        (``"velocity"``, the kick-drift's half-step one) at the nodes of the mesh the
        equation was built on, ``(3, n)``, from a state ``fields``: the solid's on its
        nodes; the outer core's ``∇χ + χ∇ln ρ`` (SPECFEM's ``u = ρ⁻¹∇(ρχ)``, ``∇χ`` with
        gravity) from ``χ`` or ``χ̇``, the ``w|J|``-weighted mean of its elements' values at
        each node. A node on the CMB or the ICB takes the solid's value (the tangential
        motion slips there). With rotation the outer core's Coriolis terms are left out."""
        if what not in ("displacement", "velocity"):
            raise ValueError(f"what must be 'displacement' or 'velocity', not {what!r}")
        u = fields[0:3] if what == "displacement" else fields[4:7]
        n = int(self.solid_node.max()) + 1
        if self.fluid_mesh is not None:
            n = max(n, int(self.fluid_node.max()) + 1)
        out = u[0].new_zeros((3, n))
        if self.fluid_mesh is not None:
            c = _gather(fields[3] if what == "displacement" else fields[7], self._ibf)
            a, b, g = _dxi(self._Df, c), _deta(self._Df, c), _dgam(self._Df, c)
            I, wJ = self._If, self._wJf
            ib = self.fluid_mesh.ibool.reshape(-1)
            w = torch.zeros_like(self.mass_f).index_add(0, ib, wJ.reshape(-1))
            for d in range(3):
                gd = I[d] * a + I[3 + d] * b + I[6 + d] * g
                if self._gl_e is not None:
                    gd = gd + c * self._gl_e[d]
                out[d, self.fluid_node] = (torch.zeros_like(self.mass_f)
                                           .index_add(0, ib, (wJ * gd).reshape(-1)) / w)
        for d in range(3):
            out[d, self.solid_node] = u[d]
        return out

    def solid_residual(self, ux, uy, uz, chi_dd, src, R=None):
        """The solid's right-hand side ``b − K`` on its nodes, ``(r_x, r_y, r_z)``, with
        the CMB/ICB pressure from the fluid's ``χ̈`` (assembled), and the deviatoric
        strain when memory variables ``R`` are given (else ``None``). ``src``: the three
        source terms, each an ``(n,)`` array or a :class:`NodeLoad`. On a partition a
        node shared with another holds this partition's share until summed."""
        ifc = self.ifc
        if self.fluid_mesh is not None:
            if self.gravity is None:
                p = -self.ifc_rho * chi_dd[ifc.fluid_node]
            else:                        # SPECFEM: rho (-chi_dd - g u_r)
                n = ifc.normal
                udn = (ux[ifc.solid_node] * n[:, 0] + uy[ifc.solid_node] * n[:, 1]
                       + uz[ifc.solid_node] * n[:, 2])
                p = self.ifc_rho * (-chi_dd[ifc.fluid_node] + self.gravity.ifc_minus_g * udn)
        if R is None:
            Kx, Ky, Kz = self.solid_force(ux, uy, uz)
            e = None
        else:
            Kx, Ky, Kz, e = self.solid_force(ux, uy, uz, R=R, want_strain=True)
        rs = []
        for c, (K, b) in enumerate(zip((Kx, Ky, Kz), src)):
            # the CMB/ICB pressure and a node load go into the force's own buffer, so the
            # right-hand side b - K is not written out before the update reads it
            if self.fluid_mesh is not None:
                K = K.index_add(0, ifc.solid_node, -(self._ifc_wn[:, c] * p))
            if isinstance(b, NodeLoad):
                rs.append(-(K.index_add(0, b.idx, -b.val)))
            else:
                rs.append(b - K)
        return tuple(rs), e

    def accelerations(self, ux, uy, uz, chi, src, R=None, urot=None):
        """``(ü_x, ü_y, ü_z, χ̈, e, ∇χ)`` at one time level (fluid first, as SPECFEM),
        without the Coriolis term; ``e`` the deviatoric strain when memory variables ``R``
        are given, ``∇χ`` the fluid's plain ``(∂_x χ, ∂_y χ)`` with the rotation's
        ``urot``, else ``None``. ``src``: the solid's three source terms, each an ``(n,)``
        array or a :class:`NodeLoad`."""
        g0 = None
        if self.fluid_mesh is not None:
            rf, g0 = self.fluid_residual(ux, uy, uz, chi, urot)
            chi_dd = self._inv_Mf * rf
        else:
            chi_dd = chi
        rs, e = self.solid_residual(ux, uy, uz, chi_dd, src, R)
        return (self._inv_M * rs[0], self._inv_M * rs[1], self._inv_M * rs[2], chi_dd, e, g0)

    # ---- the step, in the three phases a partition sums its shared nodes between ---- #
    def _memory(self, fields):
        """``(R, e^{n-1}, k)``: the memory variables ``R[l][j]``, the previous strain and
        the index of the first field after them (``(None, None, 8)`` without)."""
        if not self._mem:
            return None, None, 8
        L = self.attenuation.n_sls
        return ([fields[8 + 5 * l: 13 + 5 * l] for l in range(L)], fields[8 + 5 * L: 13 + 5 * L],
                13 + 5 * L)

    def _rotation(self, fields, dt):
        """``(urot, cos, sin)`` of the outer core's rotation terms at this step, or Nones."""
        if self._two_omega is None:
            return None, None, None
        k = self._memory(fields)[2]
        A, B, count = fields[k], fields[k + 1], fields[k + 2]
        th = (self._two_omega * dt) * count.detach()
        co, si = torch.cos(th).to(A.dtype), torch.sin(th).to(A.dtype)
        return (A * co + B * si, -A * si + B * co), co, si

    def phase_fluid(self, fields, dt):
        """The step's first phase: the fluid's right-hand side (:meth:`fluid_residual`) at
        ``fields``, and with rotation the outer core's memory arrays stepped by this
        step's ``∇χ`` -> ``(r_f, (A, B, count))`` (``r_f`` ``None`` without a fluid, the
        arrays ``()`` without rotation)."""
        urot, co, si = self._rotation(fields, dt)
        rf = g0 = None
        if self.fluid_mesh is not None:
            ux, uy, uz, chi = fields[:4]
            rf, g0 = self.fluid_residual(ux, uy, uz, chi, urot)
        if urot is None:
            return rf, ()
        k = self._memory(fields)[2]
        A, B, count = fields[k], fields[k + 1], fields[k + 2]
        if g0 is not None:               # the Euler step of A, B from this step's grad chi
            f = self._two_omega * dt
            A = A + f * (co * g0[1] + si * g0[0])
            B = B + f * (si * g0[1] - co * g0[0])
        return rf, (A, B, count.detach() + 1.0)

    def phase_solid(self, fields, rf, src, dt):
        """The second phase, from the fluid's summed ``r_f``: the solid's right-hand side
        (:meth:`solid_residual`), and what of the next state does not wait for its sum --
        the fluid's kick-drift and, with memory variables, their update from this step's
        strain -> ``(r_s, (χ, χ̇, R.., e))``. (Updated here, the memory variables join the
        stress's kernel when the phase is compiled on its own, as in a whole step; left
        to the third phase they made the second write the strain out, and Inductor fused
        the rest into one kernel that spilled its registers: on a part of SPECFEM's
        NEX = 32 mesh, fp64, 10 ms of a 14 ms step.)"""
        ux, uy, uz, chi = fields[:4]
        chiv = fields[7]
        R, eprev, _ = self._memory(fields)
        chi_dd = self._inv_Mf * rf if self.fluid_mesh is not None else chi
        rs, e = self.solid_residual(ux, uy, uz, chi_dd, src, R)
        chiv = chiv + dt * chi_dd
        rest = (chi + dt * chiv, chiv)
        if self._mem:
            # R^n = alpha R^{n-1} + c (beta e^{n-1} + gamma e^n): the stress above used
            # R^{n-1} (compute_element_att_memory, after the element's forces)
            L = len(R)
            al, be, ga = self.attenuation.coefficients(dt, ux.device, ux.dtype)
            # c_l = (factor_common_l / (1 - sum beta)) mu_U in the step, as __post_init__'s
            # self._c: in a gradient the steps' shares then add up in mu_U's alone
            cl = [self._c_ratio[l] * self._mu_s for l in range(L)]
            rest = rest + tuple(al[l] * R[l][j] + cl[l] * (be[l] * eprev[j] + ga[l] * e[j])
                                for l in range(L) for j in range(5)) + tuple(e)
        return rs, rest

    def phase_update(self, fields, rs, rest, rot, dt):
        """The third phase, from the solid's summed ``r_s``: the accelerations with the
        Coriolis and ocean terms, the solid's kick-drift -> the next ``fields``."""
        ux, uy, uz = fields[:3]
        vx, vy, vz = fields[4:7]
        ax, ay, az = self._inv_M * rs[0], self._inv_M * rs[1], self._inv_M * rs[2]
        if self._two_omega is not None:  # multiply_accel_elastic: + 2 Omega v (half step)
            ax = ax + self._two_omega * vy
            ay = ay - self._two_omega * vx
        if self.ocean is not None:       # ocean load: the normal force sees the water's mass too
            nd, n = self.ocean.nodes, self.ocean.normal
            im = self._inv_M[nd]
            fnc = (ax[nd] * n[:, 0] + ay[nd] * n[:, 1] + az[nd] * n[:, 2]) / im
            add = (self._inv_Mo - im) * fnc
            ax = ax.index_add(0, nd, add * n[:, 0])
            ay = ay.index_add(0, nd, add * n[:, 1])
            az = az.index_add(0, nd, add * n[:, 2])
        vx, vy, vz = vx + dt * ax, vy + dt * ay, vz + dt * az
        return ((ux + dt * vx, uy + dt * vy, uz + dt * vz, rest[0], vx, vy, vz, rest[1])
                + tuple(rest[2:]) + tuple(rot))

    def step(self, fields, src, dt):
        """One leapfrog step in kick-drift form, ``v += dt a(u)``, ``u += dt v`` (the
        two-level ``u⁺ = 2u − u⁻ + dt² a`` in exact arithmetic; in fp32 this form keeps
        the long periods over many steps): :meth:`phase_fluid`, :meth:`phase_solid`,
        :meth:`phase_update`."""
        rf, rot = self.phase_fluid(fields, dt)
        rs, rest = self.phase_solid(fields, rf, src, dt)
        return self.phase_update(fields, rs, rest, rot, dt)


def _grad_ln_rho_from_mesh(fmesh: HexMesh, rho_f):
    """``∇ln ρ`` on the fluid nodes ``(n_fluid, 3)``: the element-wise GLL derivative
    of ``ln ρ``, the |J|-weighted mean of the element copies at a shared node.

    Computed in float64 whatever the mesh dtype: ``ln ρ`` barely changes across an
    element (PREM's outer core: 1e-3 relative), so in float32 its derivative keeps
    one or two digits, and that noise in the operator's non-symmetric part grows
    over a long run. On MPS, which has no float64, that work runs on the CPU
    (:func:`~sweep._float64.float64_device`)."""
    work = float64_device(rho_f.device)
    D, ib = fmesh.deriv.to(work).double(), fmesh.ibool.to(work)
    (Ixx, Ixy, Ixz, Iex, Iey, Iez, Igx, Igy, Igz) = (t.to(work).double() for t in _metric(fmesh))
    L = torch.log(rho_f.to(work).double())
    a, b, g = _dxi(D, L), _deta(D, L), _dgam(D, L)
    comps = (Ixx * a + Iex * b + Igx * g, Ixy * a + Iey * b + Igy * g,
             Ixz * a + Iez * b + Igz * g)
    w = fmesh.w_jac.to(work).double()
    idx = ib.reshape(-1)
    den = torch.zeros(fmesh.n_global, dtype=w.dtype, device=w.device).index_add(
        0, idx, w.reshape(-1))
    return torch.stack([torch.zeros_like(den).index_add(0, idx, (w * c).reshape(-1)) / den
                        for c in comps], -1).to(rho_f.dtype).to(rho_f.device)


def specfem_grad_ln_rho(xyz, *, ellipticity: bool = False, one_crust: bool = False):
    """``∇ln ρ`` (1/m) at outer-core nodes ``xyz (P, 3)`` (m) exactly as SPECFEM3D_GLOBE
    builds it without gravity (``prepare_gravity.f90``): ``d ln ρ / dr`` of PREM read
    from its 70000-entry radial table at the nearest entry -- whose radius, for a
    node on the CMB or the ICB, can fall just outside the outer core and take the
    mantle's or the inner core's value -- times ``r̂``; with ``ellipticity`` the table
    is read at the node's spherical radius (``one_crust``: SPECFEM's ``ONE_CRUST`` in the
    ellipticity profile)."""
    from .anisotropy import radial_angles
    from .constants import EARTH_R, NRAD_GRAVITY, TOPO_MAXIMUM
    from .prem import prem_iso
    from .shape import revert_ellipticity
    xyz = np.asarray(xyz, dtype=np.float64)
    r = np.sqrt((xyz ** 2).sum(-1)) / EARTH_R
    r_look = r
    if ellipticity:
        th, _, rg = radial_angles(xyz, with_radius=True)
        r_look = revert_ellipticity(rg, th, one_crust)
    range_max = (EARTH_R + TOPO_MAXIMUM) / EARTH_R
    idx = np.clip(np.floor(r_look / range_max * NRAD_GRAVITY + 0.5).astype(np.int64), 1,
                  NRAD_GRAVITY)                       # Fortran nint
    r_tab = idx.astype(np.float64) / NRAD_GRAVITY * range_max
    p = prem_iso(r_tab * EARTH_R)
    dlnr = p["drho_dr"] / p["rho"]                      # 1/m
    rhat = xyz / np.where(r > 0, r * EARTH_R, 1.0)[:, None]
    return dlnr[:, None] * rhat
