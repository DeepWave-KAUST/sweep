"""The whole-Earth step over element tiles (prototype, forward only).

The compiled step (:mod:`~sweep.sem.globe.solver`) runs each kernel over the whole mesh, and
what one kernel hands the next -- the nine fluxes of the stress, the strain -- goes out to the
card's memory and comes back. Here the solid elements are cut into tiles of ``n_tile`` elements
and each tile runs the same kernels on its own arrays, so those intermediates stay in the
card's L2 cache; the tiles' residuals are scattered into one force. The stages are compiled
once and called per tile (tiles of one size share the kernels), so the step is a Python loop:
it is meant for the chunks that :mod:`sweep.sem.ckpt_rollout` replays as CUDA graphs.

TI elements get tiles of their own, whose stress is the law about the symmetry axis in closed
form (five moduli and the axis read per point, not the 21 rotated ``c_ij``); fully anisotropic
elements likewise, with ``c : eps`` from their ``c_ij``.
"""
from __future__ import annotations

import copy

import torch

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


def _tile_rhs_grad(sub, sx, sy, sz, dt, *mem):
    """:func:`_tile_rhs` from the tile's gathered displacement, returning the element
    residuals (the differentiable form: every input and output is the tile's own)."""
    if not mem:
        return sub.solid_force(None, None, None, assemble=False, gathered=(sx, sy, sz))
    L = sub.attenuation.n_sls
    R = [mem[5 * l: 5 * l + 5] for l in range(L)]
    eprev = mem[5 * L:]
    rx, ry, rz, e = sub.solid_force(None, None, None, R=R, want_strain=True, assemble=False,
                                    gathered=(sx, sy, sz))
    al, be, ga = sub.attenuation.coefficients(dt, sx.device, sx.dtype)
    cl = [sub._c_ratio_l[l] * sub._mu_s for l in range(L)]
    new = tuple(al[l] * R[l][j] + cl[l] * (be[l] * eprev[j] + ga[l] * e[j])
                for l in range(L) for j in range(5))
    return (rx, ry, rz) + new + tuple(e)


# The gather of a tile and the scatter of its residuals, with their derivatives. Written as
# autograd's own index ops, each tile's backward would build a whole nodal array (the
# gather's) or copy one (the scatter's); these rules add into one array in place instead: a
# derivative rule of the two operators, the same for every equation.
_KER = {}


def _ker(name):
    if name not in _KER:
        _KER["gather"] = torch.compile(_gather3)
        _KER["scatter"] = torch.compile(_scatter3)
    return _KER[name]


class _Start(torch.autograd.Function):
    """Three zero tokens shaped as the displacement: the chain the tiles' gathers hand the
    displacement's gradient along (:class:`_GatherTile`)."""

    @staticmethod
    def forward(ctx, ux, uy, uz):
        z = lambda: ux.new_zeros(()).expand(ux.shape)
        return z(), z(), z()

    @staticmethod
    def backward(ctx, ax, ay, az):
        return ax, ay, az


class _GatherTile(torch.autograd.Function):
    """``u_c[ib]`` of a tile. Its backward adds the tile's cotangents into the array that
    arrives along the token chain, in place, and hands it on."""

    @staticmethod
    def forward(ctx, ux, uy, uz, tx, ty, tz, ib):
        ctx.ib = ib
        ctx.set_materialize_grads(False)
        z = lambda: ux.new_zeros(()).expand(ux.shape)
        return _ker("gather")(ux, uy, uz, ib) + (z(), z(), z())

    @staticmethod
    def backward(ctx, gx, gy, gz, ax, ay, az):
        if gx is None:
            return None, None, None, ax, ay, az, None
        if ax is None:                    # no later tile had a cotangent
            raise RuntimeError("a tile's gather got no accumulated cotangent")
        _ker("scatter")(ax, ay, az, gx, gy, gz, ctx.ib)
        return None, None, None, ax, ay, az, None


class _GatherLast(_GatherTile):
    """The last tile's gather: its backward starts the accumulated array."""

    @staticmethod
    def forward(ctx, ux, uy, uz, tx, ty, tz, ib):
        ctx.ib, ctx.n = ib, ux.shape[0]
        ctx.set_materialize_grads(False)
        z = lambda: ux.new_zeros(()).expand(ux.shape)
        return _ker("gather")(ux, uy, uz, ib) + (z(), z(), z())

    @staticmethod
    def backward(ctx, gx, gy, gz, ax, ay, az):
        if gx is None:
            return None, None, None, None, None, None, None
        ax, ay, az = (gx.new_zeros(ctx.n) for _ in range(3))
        _ker("scatter")(ax, ay, az, gx, gy, gz, ctx.ib)
        return None, None, None, ax, ay, az, None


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
    def backward(ctx, gx, gy, gz):
        return (gx, gy, gz) + _ker("gather")(gx, gy, gz, ctx.ib) + (None,)


def _fluid(eq, f8, rot, dt):
    return eq.phase_fluid(f8 + rot, dt)


def _tail_sparse(eq, f8, rf, dt):
    """The fluid's kick-drift and the CMB/ICB pressure's load on the solid's interface
    nodes, ``(−w n_c p)`` per component: ``(χ, χ̇, load_x, load_y, load_z)``."""
    ux, uy, uz, chi, vx, vy, vz, chiv = f8
    ifc = eq.ifc
    chi_dd = eq._inv_Mf * rf
    if eq.gravity is None:
        p = -eq.ifc_rho * chi_dd[ifc.fluid_node]
    else:
        n = ifc.normal
        udn = (ux[ifc.solid_node] * n[:, 0] + uy[ifc.solid_node] * n[:, 1]
               + uz[ifc.solid_node] * n[:, 2])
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

    def step(self, fields, src, dt):
        f8 = tuple(fields[:8])
        nm, T = self._n_mem, len(self._tiles)
        rot_in = tuple(fields[8 + T * nm:])
        c = self._compiled
        rf, rot = c["fluid"](self._flu, f8, rot_in, dt)
        ux, uy, uz = f8[:3]
        K = (torch.zeros_like(ux), torch.zeros_like(ux), torch.zeros_like(ux))
        mem_out = []
        if torch.is_grad_enabled():      # the differentiable form (see _GatherTile)
            tok = _Start.apply(ux, uy, uz)
            for t, sub in enumerate(self._tiles):
                G = _GatherLast if t == T - 1 else _GatherTile
                out = G.apply(ux, uy, uz, *tok, sub._ib)
                s, tok = out[:3], out[3:]
                out = c["tile_grad"](sub, *s, dt, *fields[8 + t * nm: 8 + (t + 1) * nm])
                K = _ScatterTile.apply(*K, out[0], out[1], out[2], sub._ib)
                mem_out += out[3:]
        else:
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
        ux, uy, uz, vx, vy, vz = c["dense"](self._flu, f8, tuple(K), tuple(dense), dt)
        return (ux, uy, uz, chi, vx, vy, vz, chiv) + tuple(mem_out) + tuple(rot)


def tiled(eq: GlobeSEM3D, n_tile: int = 4000, compile: bool = True) -> TiledGlobeSEM3D:
    """``eq`` stepping its solid elements in tiles of ``n_tile``."""
    if eq.fluid_mesh is None:
        raise NotImplementedError("the tiled step needs the outer core")
    t = copy.copy(eq)
    t.__class__ = TiledGlobeSEM3D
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
    if eq.ocean is not None:              # the ocean load's two factors on every solid node
        nd, n = eq.ocean.nodes, eq.ocean.normal
        z = torch.zeros_like(eq._inv_M)
        flu._oc_dm = z.index_add(0, nd, eq._inv_Mo - eq._inv_M[nd])
        flu._oc_n = tuple(z.index_add(0, nd, n[:, c]) for c in range(3))
    C = torch.compile if compile else (lambda f: f)
    t._compiled = {"fluid": C(_fluid), "tile": C(_tile_rhs), "tile_grad": C(_tile_rhs_grad),
                   "sparse": C(_tail_sparse), "dense": C(_tail_dense)}
    return t
