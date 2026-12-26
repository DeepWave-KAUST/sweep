"""The whole-Earth step over element tiles (a prototype: the GPU, fp32, the checkpointed rollout).

The compiled step (:mod:`~sweep.sem.globe.solver`) runs each kernel over the whole mesh, and
what one kernel hands the next -- the nine fluxes of the stress, the strain -- goes out to the
card's memory and comes back. Here the solid elements are cut into tiles of ``n_tile`` elements
and each tile runs the same kernels on its own arrays, so those intermediates stay in the
card's L2 cache; the tiles' residuals are added into one force in place. The stages are
compiled once and called per tile (tiles of one size share the kernels), so the step is a
Python loop of some tens of calls: it is meant for the chunks that
:mod:`sweep.sem.ckpt_rollout` replays as CUDA graphs (``checkpoint_chunk``), where the loop
costs nothing; stepped one by one it is slower than the whole-mesh step.

What else differs from the whole-mesh step, all to read fewer bytes a step:

- TI elements get tiles of their own, whose stress is the law about the symmetry axis in
  closed form (five moduli and the axis read per point, not the 21 rotated ``c_ij``); fully
  anisotropic elements likewise, with ``c : eps`` from their ``c_ij``;
- the attenuation's factors are one number per element where they are constant in it;
- the update is one kernel: the interface's and the point sources' loads go into the force
  in place first, the ocean load is a nodal array;
- in a gradient the displacement's cotangent is one array added into in place (:class:`_Tap`).

    eq = tiled(GlobeSEM3D.build(...), n_tile=2000)
    simulate(eq, cmts, stations, dt=dt, nt=nt, impl="eager", checkpoint_chunk=20,
             eager_options=EagerOptions(use_compile=False))     # the stages compile themselves

With one part per rank (``devices='dist'``) each rank steps its part's own tiles, the
parts' sums between the stages (:meth:`TiledGlobeSEM3D.step`).

The state's layout is the tiles' own (the memory variables per tile), so a state is not
interchangeable with the whole-mesh equation's. The tile size is the card's: on an RTX 6000
Ada the tiles that fit its L2 (about 4000 elements elastic, 2000 with attenuation) bring
the step to the C core's time; on an A100 a kernel's start costs more than the cache
saves, tiles of 2000 are slower than the whole-mesh step and 8000 or more give 5-20 %
(mostly with attenuation and TI). No second derivatives.
"""
from __future__ import annotations

import copy

import torch
from torch.autograd.function import once_differentiable

from .solver import GlobeSEM3D, NodeLoad, _gather


def _tile_rhs(sub, Kx, Ky, Kz, ux, uy, uz, dt, *mem):
    """A tile's element residuals added into ``K`` in place (the scatter then shares the
    divergence's kernel) and, with memory variables ``mem`` (``5 L`` of them and the previous
    strain's five), their update."""
    if not mem:
        _scatter3(Kx, Ky, Kz, *sub.solid_force(ux, uy, uz, assemble=False), sub._ib)
        return ()
    L = sub.attenuation.n_sls
    R = [mem[5 * l: 5 * l + 5] for l in range(L)]
    eprev = mem[5 * L:]
    rx, ry, rz, e = sub.solid_force(ux, uy, uz, R=R, want_strain=True, assemble=False)
    al, be, ga = sub.attenuation.coefficients(dt, ux.device, ux.dtype)
    cl = [sub._c_ratio_l[l] * sub._mu_s for l in range(L)]
    new = tuple(al[l] * R[l][j] + cl[l] * (be[l] * eprev[j] + ga[l] * e[j])
                for l in range(L) for j in range(5))
    _scatter3(Kx, Ky, Kz, rx, ry, rz, sub._ib)
    return new + tuple(e)


def _scatter3(Kx, Ky, Kz, rx, ry, rz, ib):
    """``K_c[ib] += r_c`` in place."""
    i = (ib.reshape(-1),)
    Kx.index_put_(i, rx.reshape(-1), accumulate=True)
    Ky.index_put_(i, ry.reshape(-1), accumulate=True)
    Kz.index_put_(i, rz.reshape(-1), accumulate=True)


def _gather3(ux, uy, uz, ib):
    return _gather(ux, ib), _gather(uy, ib), _gather(uz, ib)


def _tile_rhs_grad(sub, ux, uy, uz, ex, ey, ez, dt, *mem):
    """:func:`_tile_rhs` in its differentiable form, returning the element residuals. The
    displacement comes detached, its gather in the stress's kernel as without gradients;
    ``e`` (zeros, :class:`_Tap`) stands for the gathered displacement in the derivative, so
    every array a gradient comes back for is the tile's own."""
    ib = sub._ib
    s = (_gather(ux, ib) + ex, _gather(uy, ib) + ey, _gather(uz, ib) + ez)
    if not mem:
        return sub.solid_force(None, None, None, assemble=False, gathered=s)
    L = sub.attenuation.n_sls
    R = [mem[5 * l: 5 * l + 5] for l in range(L)]
    eprev = mem[5 * L:]
    rx, ry, rz, e = sub.solid_force(None, None, None, R=R, want_strain=True, assemble=False,
                                    gathered=s)
    al, be, ga = sub.attenuation.coefficients(dt, ux.device, ux.dtype)
    cl = [sub._c_ratio_l[l] * sub._mu_s for l in range(L)]
    new = tuple(al[l] * R[l][j] + cl[l] * (be[l] * eprev[j] + ga[l] * e[j])
                for l in range(L) for j in range(5))
    return (rx, ry, rz) + new + tuple(e)


# The gathers of the displacement and the scatter of the residuals, with their derivatives.
# Written as autograd's own index ops, each gather's backward would build a whole nodal array
# and the engine add them up; here the displacement's gradient is one array handed along a
# chain of tokens (zeros shaped as the displacement, they carry no values) and added into in
# place: it starts as the update's own gradient w.r.t. the displacement (_Join), takes each
# tile's and the interface's share (_Tap, _GatherAt), and leaves at _Start. A derivative rule
# of the two operators, the same for every equation; the physics is differentiated by autograd.
_KER = {}


def _ker(name):
    if name not in _KER:
        _KER["gather"] = torch.compile(_gather3)
        _KER["scatter"] = torch.compile(_scatter3)
    return _KER[name]


def _zeros_like_expanded(x, shape):
    return x.new_zeros(()).expand(shape)


class _Start(torch.autograd.Function):
    """The chain's first tokens; its backward hands the accumulated gradient to ``u``."""

    @staticmethod
    def forward(ctx, ux, uy, uz):
        return tuple(_zeros_like_expanded(ux, ux.shape) for _ in range(3))

    @staticmethod
    @once_differentiable
    def backward(ctx, ax, ay, az):
        return ax, ay, az


class _Tap(torch.autograd.Function):
    """Three zeros shaped as ``ib`` standing for ``u_c[ib]`` in a derivative (the values
    are gathered where they are used), and the next tokens. Backward: the stand-ins'
    cotangents added at ``ib`` into the array on the chain, in place."""
    values = False

    @classmethod
    def _forward(cls, ctx, ux, uy, uz, ib):
        ctx.ib, ctx.n = ib, ux.shape[0]
        ctx.set_materialize_grads(False)
        out = (_ker("gather")(ux, uy, uz, ib) if cls.values else
               tuple(_zeros_like_expanded(ux, ib.shape) for _ in range(3)))
        return out + tuple(_zeros_like_expanded(ux, ux.shape) for _ in range(3))

    @staticmethod
    def forward(ctx, ux, uy, uz, tx, ty, tz, ib):
        return _Tap._forward(ctx, ux, uy, uz, ib)

    @staticmethod
    @once_differentiable
    def backward(ctx, gx, gy, gz, ax, ay, az):
        if gx is not None:
            if ax is None:                # nothing on the chain yet
                ax, ay, az = (gx.new_zeros(ctx.n) for _ in range(3))
            _ker("scatter")(ax, ay, az, gx, gy, gz, ctx.ib)
        return None, None, None, ax, ay, az, None


class _GatherAt(_Tap):
    """``u_c[ib]`` itself (the interface's nodes), with :class:`_Tap`'s backward."""
    values = True

    @staticmethod
    def forward(ctx, ux, uy, uz, tx, ty, tz, ib):
        return _GatherAt._forward(ctx, ux, uy, uz, ib)


class _Join(torch.autograd.Function):
    """``u`` for the update at the chain's end: what comes back for it starts the chain."""

    @staticmethod
    def forward(ctx, ux, uy, uz, tx, ty, tz):
        ctx.set_materialize_grads(False)
        return ux.view_as(ux), uy.view_as(uy), uz.view_as(uz)

    @staticmethod
    @once_differentiable
    def backward(ctx, gx, gy, gz):
        return None, None, None, gx, gy, gz


class _ScatterTile(torch.autograd.Function):
    """``K_c[ib] += r_c`` in place. Backward: the cotangent of ``K`` passes through, the
    residuals' is its gather."""

    @staticmethod
    def forward(ctx, Kx, Ky, Kz, rx, ry, rz, ib):
        ctx.ib = ib
        _ker("scatter")(Kx, Ky, Kz, rx, ry, rz, ib)
        ctx.mark_dirty(Kx, Ky, Kz)
        return Kx, Ky, Kz

    @staticmethod
    @once_differentiable
    def backward(ctx, gx, gy, gz):
        return (gx, gy, gz) + _ker("gather")(gx, gy, gz, ctx.ib) + (None,)


def _fluid(eq, f8, rot, dt, u_ifc=None):
    return eq.phase_fluid(f8 + rot, dt, u_ifc)


def _tail_sparse(eq, f8, rf, dt, u_ifc=None):
    """The fluid's kick-drift and the CMB/ICB pressure's load on the solid's interface
    nodes, ``(−w n_c p)`` per component: ``(χ, χ̇, load_x, load_y, load_z)``."""
    ux, uy, uz, chi, vx, vy, vz, chiv = f8
    ifc = eq.ifc
    chi_dd = eq._inv_Mf * rf
    if eq.gravity is None:
        p = -eq.ifc_rho * chi_dd[ifc.fluid_node]
    else:
        n = ifc.normal
        sx, sy, sz = (u_ifc if u_ifc is not None else
                      (ux[ifc.solid_node], uy[ifc.solid_node], uz[ifc.solid_node]))
        udn = sx * n[:, 0] + sy * n[:, 1] + sz * n[:, 2]
        p = eq.ifc_rho * (-chi_dd[ifc.fluid_node] + eq.gravity.ifc_minus_g * udn)
    chiv = chiv + dt * chi_dd
    w = eq._ifc_wn
    return chi + dt * chiv, chiv, -(w[:, 0] * p), -(w[:, 1] * p), -(w[:, 2] * p)


def _tail_dense(eq, f8, K, src, dt):
    """From the stiffness force ``K`` (the interface's and the point sources' loads already
    in it), the solid's kick-drift ``(u, v)`` in one pass over the nodes: the gravity's body
    term, the array sources ``src`` (``None``: none), the Coriolis term and the ocean load
    (:meth:`GlobeSEM3D.phase_update`, the ocean's as a nodal array, zero off the sea floor,
    so that no indexed update splits the kernel)."""
    ux, uy, uz, chi, vx, vy, vz, chiv = f8
    u = (ux, uy, uz)
    if eq.gravity is not None:
        K = tuple(Kc - b for Kc, b in zip(K, eq._gravity_body(ux, uy, uz)))
    rs = tuple(-Kc if b is None else b - Kc for Kc, b in zip(K, src))
    ax, ay, az = eq._inv_M * rs[0], eq._inv_M * rs[1], eq._inv_M * rs[2]
    if eq._two_omega is not None:
        ax = ax + eq._two_omega * vy
        ay = ay - eq._two_omega * vx
    if eq.ocean is not None:
        nx, ny, nz = eq._oc_n
        add = eq._oc_dm * ((ax * nx + ay * ny + az * nz) / eq._inv_M)
        ax, ay, az = ax + add * nx, ay + add * ny, az + add * nz
    vx, vy, vz = vx + dt * ax, vy + dt * ay, vz + dt * az
    return ux + dt * vx, uy + dt * vy, uz + dt * vz, vx, vy, vz


class TiledGlobeSEM3D(GlobeSEM3D):
    """:class:`GlobeSEM3D` stepping its solid elements tile by tile (:func:`tiled`)."""

    def init_state(self, dt, device, dtype):
        zs = lambda: torch.zeros(self.mesh.n_global, device=device, dtype=dtype)
        zf = lambda: torch.zeros(self.fluid_node.numel(), device=device, dtype=dtype)
        state = (zs(), zs(), zs(), zf(), zs(), zs(), zs(), zf())
        for sub in self._tiles:
            state += tuple(torch.zeros(tuple(sub._ib.shape), device=device, dtype=dtype)
                           for _ in range(self._n_mem))
        if self._two_omega is not None:
            ef = tuple(self.fluid_mesh.ibool.shape)
            state += (torch.zeros(ef, device=device, dtype=dtype),
                      torch.zeros(ef, device=device, dtype=dtype),
                      torch.zeros((), device=device, dtype=torch.float64))
        return state

    def step(self, fields, src, dt, sum_fluid=None, sum_solid=None):
        """One step. On a part of a decomposed Earth (:mod:`sweep.sem.globe.dd`)
        ``sum_fluid`` and ``sum_solid`` add the other parts' shares at the nodes they hold
        too: to the fluid's right-hand side before the fluid's kick, and to the solid's
        stiffness force (the interface's and the sources' loads in it) before the update."""
        f8 = tuple(fields[:8])
        nm, T = self._n_mem, len(self._tiles)
        rot_in = tuple(fields[8 + T * nm:])
        c = self._compiled
        ux, uy, uz = f8[:3]
        K = (torch.zeros_like(ux), torch.zeros_like(ux), torch.zeros_like(ux))
        mem_out = []
        if torch.is_grad_enabled():      # the differentiable form (see _Tap)
            tok = _Start.apply(ux, uy, uz)
            out = _GatherAt.apply(ux, uy, uz, *tok, self.ifc.solid_node)
            u_ifc, tok = out[:3], out[3:]
            ud = (ux.detach(), uy.detach(), uz.detach())
            fd = ud + f8[3:]
            rf, rot = c["fluid_grad"](self._flu, fd, rot_in, dt, u_ifc)
            if sum_fluid is not None:
                rf = sum_fluid(rf)
            for t, sub in enumerate(self._tiles):
                out = _Tap.apply(ux, uy, uz, *tok, sub._ib)
                e, tok = out[:3], out[3:]
                out = c["tile_grad"](sub, *ud, *e, dt, *fields[8 + t * nm: 8 + (t + 1) * nm])
                K = _ScatterTile.apply(*K, out[0], out[1], out[2], sub._ib)
                mem_out += out[3:]
            chi, chiv, *load = c["sparse_grad"](self._flu, fd, rf, dt, u_ifc)
            f8 = _Join.apply(ux, uy, uz, *tok) + f8[3:]
        else:
            rf, rot = c["fluid"](self._flu, f8, rot_in, dt)
            if sum_fluid is not None:
                rf = sum_fluid(rf)
            for t, sub in enumerate(self._tiles):
                mem_out += c["tile"](sub, *K, ux, uy, uz, dt,
                                     *fields[8 + t * nm: 8 + (t + 1) * nm])
            chi, chiv, *load = c["sparse"](self._flu, f8, rf, dt)
        dense = []
        for Kc, lc, b in zip(K, load, src):
            Kc.index_add_(0, self.ifc.solid_node, lc)
            if isinstance(b, NodeLoad):
                Kc.index_add_(0, b.idx, -b.val)
                b = None
            dense.append(b)
        if sum_solid is not None:
            K = sum_solid(K)
        ux, uy, uz, vx, vy, vz = c["dense"](self._flu, f8, tuple(K), tuple(dense), dt)
        return (ux, uy, uz, chi, vx, vy, vz, chiv) + tuple(mem_out) + tuple(rot)


def tiled(eq: GlobeSEM3D, n_tile: int = 4000, compile: bool = True,
          sum_solid=None) -> TiledGlobeSEM3D:
    """``eq`` stepping its solid elements in tiles of ``n_tile``. Decomposed with one part
    per rank (``devices='dist'``), every part steps its own tiles of ``n_tile``.
    ``sum_solid`` (:mod:`sweep.sem.globe.dd`, for a part): sums a nodal array's shares over
    the parts."""
    if eq.fluid_mesh is None:
        raise NotImplementedError("the tiled step needs the outer core")
    t = copy.copy(eq)
    t.__class__ = TiledGlobeSEM3D
    t._tile_opts = (int(n_tile), bool(compile))
    E = eq._ib.shape[0]
    dev = eq._ib.device
    # (elements, their positions among the c_ij rows or None, the TI arrays or None)
    groups = []
    if eq._aniso_el is None:
        groups.append((torch.arange(E, device=dev), None, None))
    else:
        mask = torch.ones(E, dtype=torch.bool, device=dev)
        mask[eq._aniso_el] = False
        groups.append((mask.nonzero().reshape(-1), None, None))
        n_ti = 0
        if eq.ti is not None:             # TI: the moduli and the axis, not the 21 c_ij
            ti, att = eq.ti, eq.attenuation
            el = ti.elements
            n_ti = int(el.numel())
            muh = (ti.muh if att is None else
                   ti.muh * att.scale_factor[el] * att.one_minus_sum_beta[el])
            # the axis from the Bond matrix's third column, (n_i n_i | n_j n_k): its sign is free
            b = ti.bond.double()
            P = torch.stack([b[..., 0, 2], b[..., 5, 2], b[..., 4, 2],
                             b[..., 5, 2], b[..., 1, 2], b[..., 3, 2],
                             b[..., 4, 2], b[..., 3, 2], b[..., 2, 2]], -1).reshape(b.shape[:-2] + (3, 3))
            k = P.diagonal(dim1=-2, dim2=-1).argmax(-1, keepdim=True)
            n = torch.gather(P, -1, k.unsqueeze(-2).expand(P.shape[:-1] + (1,))).squeeze(-1)
            n = (n / n.norm(dim=-1, keepdim=True)).to(eq._wJ.dtype)
            groups.append((el, None, (ti.kappah, muh, ti.eta, n[..., 0], n[..., 1], n[..., 2])))
        if eq._aniso_el.numel() > n_ti:   # fully anisotropic: their c_ij rows
            groups.append((eq._aniso_el[n_ti:],
                           torch.arange(n_ti, eq._aniso_el.numel(), device=dev), None))
    tiles = []
    for el, pos, ti_arr in groups:
        for lo in range(0, int(el.numel()), n_tile):
            e = el[lo: lo + n_tile]
            sub = copy.copy(eq)
            sub._ib = eq._ib[e].contiguous()
            sub._I = tuple(x[e].contiguous() for x in eq._I)
            sub._wJ = eq._wJ[e].contiguous()
            sub.kappa = eq.kappa[e].contiguous()
            sub._mu_s = eq._mu_s[e].contiguous()
            sub._aniso_el = None
            sub._all_aniso = pos is not None
            sub._cij_rows = (None if pos is None else
                             tuple(r[pos[lo: lo + n_tile]].contiguous() for r in eq._cij_rows))
            sub._ti_axis = (None if ti_arr is None else
                            tuple(x[lo: lo + n_tile].contiguous() for x in ti_arr))
            if eq._mem:
                # constant in an element (a 1-D Q model): one number per element
                one = bool((eq._c_ratio == eq._c_ratio[:, :, :1, :1, :1]).all())
                sub._c_ratio_l = tuple(
                    (eq._c_ratio[l][e][:, :1, :1, :1] if one else eq._c_ratio[l][e]).contiguous()
                    for l in range(eq.attenuation.n_sls))
            tiles.append(sub)
    t._tiles = tiles
    t._n_mem = (5 * eq.attenuation.n_sls + 5) if eq._mem else 0
    flu = copy.copy(eq)
    flu._mem = False                      # its _memory() puts the rotation's arrays at 8
    t._flu = flu
    if eq.gravity is not None and sum_solid is not None:
        # the update adds the gravity's body term after the parts' sum: its nodal weight
        # (the sum of w|J| over the elements at a node) must be the whole Earth's
        flu._wJ_node = sum_solid(eq._wJ_node)
    if eq.ocean is not None:              # the ocean load's two factors on every solid node
        nd, n = eq.ocean.nodes, eq.ocean.normal
        z = torch.zeros_like(eq._inv_M)
        flu._oc_dm = z.index_add(0, nd, eq._inv_Mo - eq._inv_M[nd])
        flu._oc_n = tuple(z.index_add(0, nd, n[:, c]) for c in range(3))
    C = torch.compile if compile else (lambda f: f)
    t._compiled = {"fluid": C(_fluid), "tile": C(_tile_rhs), "tile_grad": C(_tile_rhs_grad),
                   "sparse": C(_tail_sparse), "dense": C(_tail_dense),
                   "fluid_grad": C(_fluid), "sparse_grad": C(_tail_sparse)}
    return t
