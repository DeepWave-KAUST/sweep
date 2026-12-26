"""The whole Earth over several GPUs: domain decomposition by lateral columns (G13).

The elements are cut into ``P`` parts by the direction of their centres (recursive
bisection weighted by an element's cost), so a part is a set of columns from the
surface to the centre: an element and the one under it across the CMB or the ICB
fall in the same part (and are moved there where the bisection splits them), and every
CMB/ICB quadrature point belongs to one part with both of its nodes. Each part is a
:class:`~sweep.sem.globe.GlobeSEM3D` of its own, sliced from the whole equation (its
elements' arrays, its nodes' masses -- the whole Earth's, assembled -- gravity and ocean
values, its interface points), on its own device.

A step is the solver's three phases (:meth:`~sweep.sem.globe.GlobeSEM3D.phase_fluid`,
``phase_solid``, ``phase_update``) on every part, with the shares of a node that
several parts hold summed after the first two -- the fluid's right-hand side, then the
solid's -- as SPECFEM assembles across its slices; the update, the ocean and the
Coriolis terms are then the same on every copy of a node. A source adds its load in
the part that holds its element; a station records in the part that holds its own.

With ``impl='c'`` every part's elements are reordered outer first (those touching a
node another part holds): once the outer elements' shares of a sum are complete on the
shared nodes they are sent, the inner elements' work runs while they travel, and what
came back is added after -- SPECFEM's overlap of the assembly with the inner elements
(:class:`~sweep.sem.globe.cdriver.GlobeCParts`).

Two ways to run it:

* one process holds every part (:func:`run_dd`): the sums are copies between the
  devices and the run is one autograd graph, so the gradient with respect to the
  whole equation's tensors comes back as on one device. The devices then work one
  after the other's launches, so this buys memory, not speed;
* one process per part under ``torchrun`` (:func:`run_dd_ranks`): every rank builds
  the whole equation, keeps its own part and sums the shared nodes with its
  neighbours by point-to-point messages (self-adjoint, so the backward sends the
  cotangents the same way): NCCL called directly (:mod:`sweep.sem.globe.nccl`; a
  ``torch.distributed`` call costs as much CPU as a small part's step) for ``impl='c'``
  and in the eager chunks replayed as CUDA graphs, ``torch.distributed``'s otherwise. The
  run is one autograd Function whose backward always runs the whole reverse sweep -- every
  rank has to send what its neighbours wait for, whatever its own loss reads -- and sums
  the gradient over the ranks, so every rank gets the whole record and the whole gradient.

Eager on CUDA ranks, a forward without a gradient and a checkpointed gradient step a
rank's part in chunks of steps, each captured once as a CUDA graph with its messages
inside and replayed (:class:`_PartRollout`, :mod:`sweep.sem.ckpt_rollout`'s rollout for a
part): a part's step is a fraction of a millisecond of GPU work, which the CPU launching
it from Python, three phases and two sums a step, could not keep up with. A rank that
cannot capture its chunks makes every rank run them from Python with
``torch.distributed``'s messages, after one warning.
"""
from __future__ import annotations

import dataclasses
import warnings
from dataclasses import dataclass

import numpy as np
import torch

from ..ckpt_rollout import _end_failed_capture, _warmup_stream, swap_grad_tensors
from ..illumination import IlluminationSink
from ..mesh.hexn import submesh
from ..host_ckpt import _HostCheckpoints
from .illumination import assemble_parts
from .solver import GlobeInterface, GlobeSEM3D, NodeLoad


def _directions(mesh):
    """Unit vectors of the element centres ``(E, 3)`` (float64, numpy)."""
    c = torch.stack([mesh.x_e.flatten(1).mean(1), mesh.y_e.flatten(1).mean(1),
                     mesh.z_e.flatten(1).mean(1)], -1).detach().double().cpu().numpy()
    n = np.linalg.norm(c, axis=1, keepdims=True)
    return c / np.where(n > 0, n, 1.0)


def _bisect(d, w, nparts):
    """Recursive coordinate bisection of the points ``d`` with weights ``w`` into
    ``nparts`` parts of (nearly) equal weight: the part of each point."""
    part = np.zeros(len(w), dtype=np.int64)

    def go(idx, k, base):
        if k == 1 or idx.size == 0:
            part[idx] = base
            return
        k1 = k // 2
        sub = d[idx]
        ax = int(np.argmax(sub.max(0) - sub.min(0)))
        order = idx[np.argsort(sub[:, ax], kind="stable")]
        cw = np.cumsum(w[order])
        cut = int(np.searchsorted(cw, cw[-1] * k1 / k)) + 1
        go(order[:cut], k1, base)
        go(order[cut:], k - k1, base + k1)

    go(np.arange(len(w)), nparts, 0)
    return part


def column_parts(eq: GlobeSEM3D, nparts: int, *, fluid_cost: float = 0.6):
    """``(part of each solid element, part of each fluid element)`` (numpy) cutting
    ``eq`` into ``nparts`` lateral columns; ``fluid_cost`` an outer-core element's cost
    relative to a solid one (their step times per element on an A100, PREM)."""
    ds = _directions(eq.mesh)
    df = _directions(eq.fluid_mesh) if eq.fluid_mesh is not None else np.zeros((0, 3))
    w = np.concatenate([np.ones(len(ds)), np.full(len(df), float(fluid_cost))])
    part = _bisect(np.concatenate([ds, df]), w, int(nparts))
    ps, pf = part[:len(ds)].copy(), part[len(ds):].copy()
    ifc = eq.ifc
    if ifc.n_points and pf.size:
        if ifc.solid_elem is None:
            raise ValueError("the equation's interface has no solid elements (built by an "
                             "older sweep): rebuild it")
        # the fluid element of every CMB/ICB point follows the solid element across
        pf[ifc.fluid_elem.cpu().numpy()] = ps[ifc.solid_elem.cpu().numpy()]
    return ps, pf


def part_nodes(eq: GlobeSEM3D, ps, pf, nparts: int):
    """``(solid, fluid)``: per part, the whole equation's solid and fluid nodes it
    holds (sorted numpy arrays, the order of a part's own numbering). Sorted on the
    mesh's device (on a GPU a hundredth of numpy's time at NEX = 32)."""
    def nodes(ibool, parts):
        ib = ibool.reshape(len(parts), -1)
        pt = torch.as_tensor(parts, device=ib.device)
        return [torch.unique(ib[pt == p]).cpu().numpy() for p in range(nparts)]
    sn = nodes(eq.mesh.ibool, ps)
    if eq.fluid_mesh is not None and len(pf):
        fn = nodes(eq.fluid_mesh.ibool, pf)
    else:
        fn = [np.zeros(0, dtype=np.int64) for _ in range(nparts)]
    return sn, fn


def _to(obj, device):
    """``obj`` with its tensors on ``device``: a tensor, a dataclass (rebuilt from its
    init fields), a dict, list or tuple of those, or anything else as it is."""
    if torch.is_tensor(obj):
        return obj.to(device)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return type(obj)(**{f.name: _to(getattr(obj, f.name), device)
                            for f in dataclasses.fields(obj) if f.init})
    if isinstance(obj, dict):
        return {k: _to(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)) and not hasattr(obj, "_fields"):
        return type(obj)(_to(v, device) for v in obj)
    return obj


def _shared(mine, other, device):
    """Positions in ``mine`` of the nodes ``other`` holds too (both sorted, unique; numpy),
    a tensor on ``device`` in ascending node order -- the order in which the other side
    finds them in its own array. On the device (a GPU sorts a million nodes in
    microseconds, numpy in a tenth of a second)."""
    if not len(mine) or not len(other):
        return torch.zeros(0, dtype=torch.long, device=device)
    m = torch.as_tensor(mine, device=device)
    o = torch.as_tensor(other, device=device)
    return torch.nonzero(torch.isin(m, o, assume_unique=True)).reshape(-1)


def _local_index(of, among):
    """Positions in ``among`` (sorted, unique) of the values ``of``; -1 where absent."""
    pos = np.searchsorted(among, of)
    pos = np.clip(pos, 0, max(len(among) - 1, 0))
    ok = (len(among) > 0) & (among[pos] == of) if len(among) else np.zeros(len(of), bool)
    return np.where(ok, pos, -1)


@dataclass
class GlobePart:
    """One part of a decomposed whole Earth: its equation on ``device``, and which of
    the whole equation's solid/fluid elements and nodes it holds (numpy, sorted)."""
    eq: GlobeSEM3D
    device: torch.device
    selem: np.ndarray
    felem: np.ndarray
    snode: np.ndarray
    fnode: np.ndarray


class _PartPlan:
    """What part ``p`` takes of an equation shaped as ``eq``: its sub-meshes (on its
    device), its interface points and the indices of its slices, found once, so that
    :meth:`part` makes the part of any such equation with index operations alone (the
    backward rebuilds the parts from new leaves every chunk)."""

    def __init__(self, eq: GlobeSEM3D, p: int, device, ps, pf):
        self.p, self.device = p, torch.device(device)
        se, fe = np.flatnonzero(ps == p), np.flatnonzero(pf == p)
        if se.size == 0:
            raise ValueError(f"part {p} has no solid element: fewer parts, please")
        home = eq.mesh.ibool.device
        t = lambda a: torch.as_tensor(a, dtype=torch.long, device=home)
        sm, sn = submesh(eq.mesh, t(se))
        snode = sn.cpu().numpy()
        if fe.size and eq.fluid_mesh is not None:
            fm, fn = submesh(eq.fluid_mesh, t(fe))
            fnode = fn.cpu().numpy()
        else:
            fm, fnode = None, np.zeros(0, dtype=np.int64)
        # the CMB/ICB points of this part's fluid elements, both their nodes local
        ifc = eq.ifc
        i_fe = ifc.fluid_elem.cpu().numpy()
        i_se = ifc.solid_elem.cpu().numpy() if ifc.solid_elem is not None else None
        pts = np.flatnonzero(np.isin(i_fe, fe)) if fe.size else np.zeros(0, dtype=np.int64)
        if i_se is not None and not np.isin(i_se[pts], se).all():
            raise ValueError("a CMB/ICB point's solid element is in another part")
        lf = _local_index(ifc.fluid_node[pts].cpu().numpy(), fnode)
        ls = _local_index(ifc.solid_node[pts].cpu().numpy(), snode)
        if (lf < 0).any() or (ls < 0).any():
            raise ValueError("a CMB/ICB point's node is not in its part")
        self.selem, self.felem, self.snode, self.fnode = se, fe, snode, fnode
        self.S, self.F, self.SN, self.FN, self.P = t(se), t(fe), t(snode), t(fnode), t(pts)
        dev = self.device
        self.mesh, self.fluid_mesh = _to(sm, dev), _to(fm, dev)
        self.ifc_index = dict(
            fluid_node=t(lf).to(dev), solid_node=t(ls).to(dev),
            fluid_elem=t(_local_index(i_fe[pts], fe)).to(dev),
            solid_elem=None if i_se is None else t(_local_index(i_se[pts], se)).to(dev))

        def subset(of, among):          # (kept entries, their local indices)
            loc = _local_index(of.cpu().numpy(), among)
            return t(np.flatnonzero(loc >= 0)), t(loc[loc >= 0])
        self.ti = None if eq.ti is None else subset(eq.ti.elements, se)
        self.an = None if eq.aniso is None else subset(eq.aniso.elements, se)
        self.oc = None if eq.ocean is None else subset(eq.ocean.nodes, snode)

    def part(self, eq: GlobeSEM3D) -> GlobePart:
        """This part of ``eq`` (shaped as the plan's): every slice keeps its autograd
        history, so gradients reach ``eq``'s tensors."""
        S, F, SN, FN, P, dev = self.S, self.F, self.SN, self.FN, self.P, self.device
        ifc = eq.ifc
        ifc_p = GlobeInterface(weight=ifc.weight[P].to(dev), normal=ifc.normal[P].to(dev),
                               parent_node=ifc.parent_node[P].to(dev),
                               fluid_slot=ifc.fluid_slot[P].to(dev), **self.ifc_index)
        att = eq.attenuation
        if att is not None:
            att = dataclasses.replace(att, factor_common=att.factor_common[:, S],
                                      one_minus_sum_beta=att.one_minus_sum_beta[S],
                                      scale_factor=att.scale_factor[S], _coef={})
        ti = eq.ti
        if ti is not None:
            keep, loc = self.ti
            ti = None if keep.numel() == 0 else dataclasses.replace(
                ti, elements=loc, kappah=ti.kappah[keep], muh=ti.muh[keep], eta=ti.eta[keep],
                bond=ti.bond[keep])
        an = eq.aniso
        if an is not None:
            keep, loc = self.an
            an = None if keep.numel() == 0 else dataclasses.replace(
                an, elements=loc, cij=an.cij[:, keep], ic=an.ic[keep.to(an.ic.device)],
                bond=an.bond[keep], bond_inv=an.bond_inv[keep])
        grav = eq.gravity
        if grav is not None:
            grav = dataclasses.replace(grav, solid_g=grav.solid_g[:, SN], solid_H=grav.solid_H[:, SN],
                                       fluid_g=grav.fluid_g[:, FN], ifc_minus_g=grav.ifc_minus_g[P])
        oc = eq.ocean
        if oc is not None:
            keep, loc = self.oc
            oc = dataclasses.replace(oc, nodes=loc, normal=oc.normal[keep], water=oc.water[keep])
        has_f = self.felem.size > 0
        fields = dict(
            solid_node=eq.solid_node[SN], fluid_node=eq.fluid_node[FN],
            rho=eq.rho[S], kappa=eq.kappa[S], mu=eq.mu[S],
            rho_f=eq.rho_f[F] if has_f else eq.rho_f[:0],
            kappa_f=eq.kappa_f[F] if has_f else eq.kappa_f[:0],
            grad_ln_rho=None if eq.grad_ln_rho is None else eq.grad_ln_rho[FN],
            ifc_rho=eq.ifc_rho[P], mass=eq.mass[SN], mass_f=eq.mass_f[FN],
            attenuation=att, ti=ti, gravity=grav, rotation=eq.rotation, ocean=oc, aniso=an)
        fields = {k: _to(v, dev) for k, v in fields.items()}
        eq_p = GlobeSEM3D(mesh=self.mesh, fluid_mesh=self.fluid_mesh, ifc=ifc_p, **fields)
        eq_p._split_phases = True        # its phases compile one by one (solid_force)
        return GlobePart(eq=eq_p, device=dev, selem=self.selem, felem=self.felem,
                         snode=self.snode, fnode=self.fnode)


def partition(eq: GlobeSEM3D, devices, parts=None) -> list:
    """``eq`` cut into ``len(devices)`` :class:`GlobePart`\\ s, one per device; ``parts``
    ``(solid, fluid)`` element parts, else :func:`column_parts`. Every sliced tensor
    keeps its autograd history, so gradients reach ``eq``'s tensors."""
    ps, pf = parts if parts is not None else column_parts(eq, len(devices))
    return [_PartPlan(eq, p, d, ps, pf).part(eq) for p, d in enumerate(devices)]


# --------------------------------------------------------------------------- #
# Summing the shares of the nodes several parts hold
# --------------------------------------------------------------------------- #
class _LocalSum:
    """The shares summed across parts that this one process holds: ``links[a]`` lists
    ``(b, idx_a, idx_b)``, the local indices on part ``a``'s and ``b``'s devices of the
    nodes they share, in the same order; out of place, differentiable."""

    def __init__(self, plans):
        self.links = {w: self._links(plans, w) for w in ("solid", "fluid")}

    @staticmethod
    def _links(plans, which):
        nodes = [p.snode if which == "solid" else p.fnode for p in plans]
        links = [[] for _ in plans]
        for a, pa in enumerate(plans):
            for b, pb in enumerate(plans):
                if a == b:
                    continue
                ia = _shared(nodes[a], nodes[b], pa.device)
                if ia.numel():
                    links[a].append((b, ia, _shared(nodes[b], nodes[a], pb.device)))
        return links

    def __call__(self, which, vals):
        """``vals``: per part a tuple of ``(n_local,)`` components (``None`` where the
        part has none) -> the same with every shared node summed."""
        links = self.links[which]
        out = []
        for a, v in enumerate(vals):
            if v[0] is None:
                out.append(v)
                continue
            acc = list(v)
            for b, ia, ib in links[a]:
                got = torch.stack([x[ib] for x in vals[b]]).to(acc[0].device, non_blocking=True)
                acc = [x.index_add(0, ia, got[c]) for c, x in enumerate(acc)]
            out.append(tuple(acc))
        return out

    def shared(self, k, which):
        """Part ``k``'s local nodes of that kind another part holds too (unique), on its
        device; ``None`` if none."""
        got = [ia for _, ia, _ in self.links[which][k]]
        return torch.unique(torch.cat(got)) if got else None

    def start(self, which, fields):
        """Starts summing the shares of the shared nodes of ``fields`` (per part a
        ``(C, n_local)`` tensor) in place: every part's shares are read now, before any is
        added to; :meth:`finish` adds them (the work in between must not touch a shared
        node)."""
        links = self.links[which]
        return [[(ia, fields[b][:, ib].to(f.device, non_blocking=True)) for b, ia, ib in links[a]]
                for a, f in enumerate(fields)]

    def finish(self, which, fields, pending):
        for f, got in zip(fields, pending):
            for ia, t in got:
                f.index_add_(1, ia, t)


class _RankLink:
    """This rank's nodes (of one kind) shared with each other rank: ``peers`` lists
    ``(rank, count)`` and ``idx`` holds the local indices, peer after peer, each peer's
    in the order of the whole equation's numbering -- the order the peer sends."""

    def __init__(self, nodes, rank, device):
        peers, idx = [], []
        for q, other in enumerate(nodes):
            if q == rank:
                continue
            ia = _shared(nodes[rank], other, device)
            if ia.numel():
                peers.append((q, int(ia.numel())))
                idx.append(ia)
        self.peers = peers
        self.idx = (torch.cat(idx) if idx else torch.zeros(0, dtype=torch.long, device=device))

    def sum(self, xs):
        """``xs`` (components ``(n_local,)``) with each shared node's value plus the
        other ranks' shares: one message each way per neighbour, all components in it."""
        import torch.distributed as dist
        send = torch.stack([x.index_select(0, self.idx) for x in xs], 1)    # (M, C)
        recv = torch.empty_like(send)
        sizes = [m for _, m in self.peers]
        ops = []
        for (q, _), s, r in zip(self.peers, send.split(sizes), recv.split(sizes)):
            ops += [dist.P2POp(dist.isend, s, q), dist.P2POp(dist.irecv, r, q)]
        for req in dist.batch_isend_irecv(ops):
            req.wait()
        return tuple(x.index_add(0, self.idx, recv[:, c]) for c, x in enumerate(xs))


class _NcclLink:
    """:meth:`_RankLink.sum` through NCCL called directly (:mod:`~sweep.sem.globe.nccl`), on
    the current stream so that a CUDA graph holds it: the shares gathered into a static
    ``(M, C)`` send buffer (peer after peer), the messages, and what came back added out of
    place. The buffers serve every sum of the link: each is queued after the one before
    on the stream, which waits for its messages."""

    def __init__(self, link, C, dtype):
        from . import nccl
        self.idx = link.idx
        self.send = torch.empty(self.idx.numel(), C, dtype=dtype, device=self.idx.device)
        self.recv = torch.empty_like(self.send)
        offs = np.concatenate([[0], np.cumsum([C * m for _, m in link.peers])])
        self.ex = nccl.Exchange(self.send.view(-1), self.recv.view(-1),
                                [(q, int(offs[k]), C * m) for k, (q, m) in enumerate(link.peers)])

    def sum(self, xs):
        torch.stack([x.index_select(0, self.idx) for x in xs], 1, out=self.send)
        self.ex.run()
        return tuple(x.index_add(0, self.idx, self.recv[:, c]) for c, x in enumerate(xs))

    def sum_(self, xs):
        """:meth:`sum` in place, where no gradient flows: no copy of each component."""
        torch.stack([x.index_select(0, self.idx) for x in xs], 1, out=self.send)
        self.ex.run()
        for c, x in enumerate(xs):
            x.index_add_(0, self.idx, self.recv[:, c])
        return tuple(xs)


class _P2PSum(torch.autograd.Function):
    """:meth:`_RankLink.sum` (or :meth:`_NcclLink.sum`) with its adjoint: the sum over the
    copies of a node is symmetric, so the backward sums the cotangents the same way."""

    @staticmethod
    def forward(ctx, link, *xs):
        ctx.link = link
        return link.sum(xs)

    @staticmethod
    def backward(ctx, *gs):
        return (None, *ctx.link.sum(gs))


#: Whether the parts' sums go through NCCL directly (:mod:`sweep.sem.globe.nccl`) when the
#: library can be opened, rather than through ``torch.distributed``: ``impl='c'``'s, and
#: eager's in the chunks replayed as CUDA graphs.
_DIRECT_NCCL = True

#: Whether eager CUDA ranks replay their chunks of steps as CUDA graphs (:class:`_PartRollout`;
#: False: every step launched from Python, the sums through ``torch.distributed``).
USE_CUDA_GRAPHS = True

#: The chunk of steps a forward without a gradient captures as one graph.
_FORWARD_CHUNK = 20

#: Set when a rank could not capture its chunks: the process then runs them as without
#: graphs (warned once).
_GRAPHS_FAILED = False


class _Shares:
    """The send and receive buffers of one kind's shares in the field ``f`` (``(C, n)``:
    ``C`` components per node), peer after peer a ``(C, m_q)`` block, the flat indices into
    ``f`` that fill them, and how they travel: an :class:`~sweep.sem.globe.nccl.Exchange`
    (``direct``; it also gathers the shares and adds what came back, on its own stream --
    the shared nodes, which the work in between does not touch) or the split sizes of an
    all-to-all (zero for the ranks it shares none with)."""

    def __init__(self, link, f, world):
        from . import nccl
        C, n = f.shape
        sizes = [m for _, m in link.peers]
        blocks = [torch.cat([c * n + i for c in range(C)]) for i in link.idx.split(sizes)]
        self.fidx = torch.cat(blocks) if blocks else link.idx[:0]
        self.send = torch.empty(self.fidx.numel(), dtype=f.dtype, device=f.device)
        self.recv = torch.empty_like(self.send)
        by = dict(link.peers)
        self.splits = [C * by.get(q, 0) for q in range(world)]
        self.direct = None
        if (_DIRECT_NCCL and f.is_cuda and f.dtype == torch.float32
                and nccl.library() is not None):
            offs = np.concatenate([[0], np.cumsum([C * m for m in sizes])])
            self.direct = nccl.Exchange(
                self.send, self.recv, [(q, offs[k], C * m) for k, (q, m) in enumerate(link.peers)],
                pack=lambda: self.gather(f), unpack=lambda: self.add(f))

    def gather(self, f):
        torch.index_select(f.view(-1), 0, self.fidx, out=self.send)

    def add(self, f):
        f.view(-1).index_add_(0, self.fidx, self.recv)


class _RankSum:
    """The shares summed with the other ranks' (one part per rank): out of place and
    differentiable (eager, :meth:`__call__`), or in place in two calls around the work
    that overlaps them (``impl='c'``, :meth:`start` / :meth:`finish`)."""

    def __init__(self, links):
        self.links = links             # {"solid": _RankLink, "fluid": _RankLink}
        self.shares = {}
        self.direct = False            # eager's sums through NCCL directly (_NcclLink)
        self.nccl = {}

    def __call__(self, which, vals):
        (v,) = vals
        link = self.links[which]
        if v[0] is None or not link.peers:
            return [v]
        if self.direct:
            key = (which, len(v), v[0].dtype)
            if key not in self.nccl:
                self.nccl[key] = _NcclLink(link, len(v), v[0].dtype)
            if not (torch.is_grad_enabled() and any(x.requires_grad for x in v)):
                return [self.nccl[key].sum_(v)]      # the phases' fresh outputs, nothing to keep
            return [_P2PSum.apply(self.nccl[key], *v)]
        return [_P2PSum.apply(link, *v)]

    def shared(self, k, which):
        """This rank's local nodes of that kind another rank holds too (unique)."""
        idx = self.links[which].idx
        return torch.unique(idx) if idx.numel() else None

    def start(self, which, fields):
        """Sends the shares of the shared nodes of ``fields`` (``[(C, n_local)]``) and
        receives the other ranks' -- point-to-point messages on a stream of their own,
        after what the current stream has queued (which runs on) -- added by
        :meth:`finish`. Every rank calls it in the same order, with or without neighbours
        (the all-to-all fallback is a collective)."""
        import torch.distributed as dist
        (f,) = fields
        world = dist.get_world_size()
        if world == 1:
            return None
        key = (which, f.data_ptr(), f.shape[0], f.shape[1], f.dtype)
        x = self.shares.get(key)
        if x is None:                   # per field: the forward's, the recompute's, the adjoint's
            x = self.shares[key] = _Shares(self.links[which], f, world)
        if x.direct is not None:
            x.direct.start()
            return x
        x.gather(f)
        return dist.all_to_all_single(x.recv, x.send, x.splits, x.splits, async_op=True)

    def finish(self, which, fields, sent):
        """The current stream waits for :meth:`start`'s messages, added to the field."""
        if sent is None:
            return
        (f,) = fields
        x = self.shares[(which, f.data_ptr(), f.shape[0], f.shape[1], f.dtype)]
        if sent is x:
            x.direct.wait()
        else:
            sent.wait()
            x.add(f)


# --------------------------------------------------------------------------- #
# Sources, stations
# --------------------------------------------------------------------------- #
def _source_loads(plans, ps, arrays, dtype):
    """Per part, the CMT/force element loads ``[(e, F (3, n, n, n))]`` of the whole
    mesh as three :class:`NodeLoad`\\ s on its own nodes and the source each entry
    belongs to (empty where it holds no source)."""
    out = []
    for plan in plans:
        idx, val, which = [], [[], [], []], []
        for k, (e, F) in enumerate(arrays):
            if ps[e] != plan.p:
                continue
            le = int(np.searchsorted(plan.selem, e))
            nodes = plan.mesh.ibool[le].reshape(-1)
            idx.append(nodes)
            for c in range(3):
                val[c].append(F[c].reshape(-1).to(plan.device, dtype))
            which.append(torch.full((nodes.numel(),), k, dtype=torch.long, device=plan.device))
        if idx:
            I, Wk = torch.cat(idx), torch.cat(which)
            out.append(([NodeLoad(I, torch.cat(v)) for v in val], Wk))
        else:
            z = torch.zeros(0, dtype=torch.long, device=plan.device)
            out.append(([NodeLoad(z, torch.zeros(0, dtype=dtype, device=plan.device))] * 3, z))
    return out


def _station_gathers(plans, ps, stamps, dtype):
    """Per part, ``(stations, rec_G, rec_W)``: the stations whose element it holds and
    their nodes (local) and Lagrange weights."""
    from ..propagator import receiver_gather
    out = []
    for plan in plans:
        mine = [r for r, s in enumerate(stamps) if ps[s.elem_id] == plan.p]
        if not mine:
            out.append(([], None, None))
            continue
        local = [dataclasses.replace(stamps[r], elem_id=int(np.searchsorted(plan.selem, stamps[r].elem_id)))
                 for r in mine]
        G, W = receiver_gather(plan.mesh, local)
        out.append((mine, G.to(plan.device), W.to(plan.device, dtype)))
    return out


# --------------------------------------------------------------------------- #
# The run
# --------------------------------------------------------------------------- #
def _tensors(obj, out=None, seen=None):
    """The tensors that require grad in ``obj``'s (nested) dataclass fields, once each."""
    out = [] if out is None else out
    seen = set() if seen is None else seen
    if torch.is_tensor(obj):
        if obj.requires_grad and id(obj) not in seen:
            seen.add(id(obj))
            out.append(obj)
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            if f.init:
                _tensors(getattr(obj, f.name), out, seen)
    elif isinstance(obj, (list, tuple)) and not hasattr(obj, "_fields"):
        for v in obj:
            _tensors(v, out, seen)
    return out


def _swap(obj, sub):
    """``obj`` rebuilt with the tensors of ``sub`` (``id(old) -> new``) in their place;
    a dataclass none of whose tensors changes is kept as it is."""
    if torch.is_tensor(obj):
        return sub.get(id(obj), obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        kw = {f.name: _swap(getattr(obj, f.name), sub) for f in dataclasses.fields(obj) if f.init}
        if all(kw[k] is getattr(obj, k) for k in kw):
            return obj
        return type(obj)(**kw)
    if isinstance(obj, (list, tuple)) and not hasattr(obj, "_fields"):
        return type(obj)(_swap(v, sub) for v in obj)
    return obj


class _Runner:
    """One decomposed run's fixed parts: the whole equation, the element parts, the
    parts this process steps (``ids``) and their devices, how shared nodes are summed,
    the sources, stations and steps; :meth:`run` steps the parts."""

    def __init__(self, eq, devices, ps, pf, arrays, stamps, dt, nt, compile_options,
                 ids=None, ranks=False):
        self.eq, self.ps, self.pf = eq, ps, pf
        self.n_parts, self.nrec = len(devices), len(stamps)
        self.dt, self.nt, self.compile_options = dt, nt, compile_options
        ids = list(range(self.n_parts)) if ids is None else list(ids)
        self.plans = [_PartPlan(eq, p, devices[p], ps, pf) for p in ids]
        self.dtype = eq.mass.dtype
        self.ranks = ranks
        if ranks:
            (plan,) = self.plans
            sn, fn = part_nodes(eq, ps, pf, self.n_parts)
            if not (np.array_equal(sn[plan.p], plan.snode) and np.array_equal(fn[plan.p], plan.fnode)):
                raise RuntimeError("a part's nodes differ from its sub-mesh's numbering")
            self.exchange = _RankSum({"solid": _RankLink(sn, plan.p, plan.device),
                                      "fluid": _RankLink(fn, plan.p, plan.device)})
        else:
            self.exchange = _LocalSum(self.plans)
        self.loads = _source_loads(self.plans, ps, arrays, self.dtype)
        self.gathers = _station_gathers(self.plans, ps, stamps, self.dtype)
        self.stamps = stamps
        # the source illumination (sweep.sem.globe.illumination): on, the forward's steps
        # accumulate it per part (eager: one IlluminationSink a part, made at the first
        # steps; C: the structs' accumulators) into illum_parts, each on its part's nodes
        self.illum_on = False
        self.sinks = None
        self.illum_parts = None
        # a tiled equation (sweep.sem.globe.tiles) with one part per rank: every part steps
        # its own tiles, the sums between the tiled step's stages
        self.tile = getattr(eq, "_tile_opts", None) if ranks else None
        self._wJ_sum = None

    @property
    def devices(self):
        return [plan.device for plan in self.plans]

    def finish_illum(self, eq, illumination):
        """The parts' accumulators (:attr:`illum_parts`, this process's parts) on the
        whole solid sub-mesh's nodes -- with ranks every rank's put together (a maximum:
        a shared node's copies agree, the other ranks hold zeros) -- into
        ``illumination`` (a :class:`~sweep.sem.globe.illumination.GlobeIllumination`)."""
        dev = self.devices[0]
        whole = assemble_parts(eq.mesh.n_global, self.illum_parts,
                               [plan.snode for plan in self.plans], dev)
        if self.ranks:
            import torch.distributed as dist
            dist.all_reduce(whole, op=dist.ReduceOp.MAX)
        self.illum_parts = self.sinks = None
        return illumination.add_solid(eq, whole)

    def parts(self, eq):
        """The parts this process steps of ``eq`` (an equation shaped as the whole one);
        of a tiled one, tiled."""
        parts = [plan.part(eq) for plan in self.plans]
        if self.tile is not None:
            from .tiles import tiled
            for part in parts:
                part.eq = tiled(part.eq, *self.tile, sum_solid=self._whole_weight)
        return parts

    def _whole_weight(self, w):
        """The part's nodal weight ``w`` summed over the ranks (once a run: the mesh's)."""
        if self._wJ_sum is None:
            with torch.no_grad():
                self._wJ_sum = self.exchange("solid", [(w.detach().clone(),)])[0][0]
        return self._wJ_sum

    def sums(self):
        """``(sum_fluid, sum_solid)`` of the tiled step (:meth:`TiledGlobeSEM3D.step`)."""
        ex = self.exchange
        return (lambda rf: ex("fluid", [(rf,)])[0][0], lambda K: ex("solid", [tuple(K)])[0])

    def init_states(self, parts):
        return [part.eq.init_state(self.dt, part.device, self.dtype) for part in parts]

    def phases(self, k, eq):
        """The three phase functions of ``eq``, part ``k``'s equation, compiled when asked (a
        later chunk's rebuilt parts reuse the code compiled for the first: same shapes,
        same guards)."""
        fns = (eq.phase_fluid, eq.phase_solid, eq.phase_update)
        opts = self.compile_options
        if opts is None or not opts.use_compile:
            return fns
        from ..._compile import compile_or_fallback
        p = self.plans[k].p
        return tuple(compile_or_fallback(f, self.plans[k].device, f"part {p} of {self.n_parts} "
                                         "of the GlobeSEM3D step", opts,
                                         size=f"{eq.mesh.n_global} solid nodes")
                     for f in fns)

    def graphs(self):
        """Whether this rank's chunks run as CUDA graphs (:class:`_PartRollout`): one part per
        rank on a CUDA device, NCCL to call directly, graphs not turned off and no capture
        failed before in the process."""
        if not (self.ranks and USE_CUDA_GRAPHS and _DIRECT_NCCL and not _GRAPHS_FAILED
                and self.plans[0].device.type == "cuda"):
            return False
        from . import nccl
        return nccl.library() is not None

    def rollout(self, eq, leaves, wavelet, chunk, need_grad):
        """This rank's :class:`_PartRollout` of its part's equation ``eq`` (``leaves`` the
        tensors in it the gradient stops at), its chunks warmed up and captured."""
        import torch.distributed as dist
        from . import nccl
        if dist.get_world_size() > 1:
            nccl.communicator(self.plans[0].device)       # collective, made once per process
        self.exchange.direct = True
        R = _PartRollout(self, eq, leaves, wavelet, chunk, need_grad)
        R.capture()
        return R

    def run(self, parts, states, wav, n0, n1, settled, illum=False):
        """Steps ``n0 .. n1`` of ``parts`` from ``states``: ``(states, records
        (n1 - n0, n_rec_part, 3) per part with stations)``. ``illum``: a forward's steps
        with the illumination on (never a backward's recompute) -- each part's sink adds
        the step's ``|a^n|^2``."""
        dt, L = self.dt, len(parts)
        per_source = wav[0].dim() == 2
        tile = self.tile is not None
        comp = [] if tile else [self.phases(k, part.eq) for k, part in enumerate(parts)]
        plain = [(part.eq.phase_fluid, part.eq.phase_solid, part.eq.phase_update) for part in parts]
        rec = [[] for _ in parts]
        sinks = None
        if illum and self.illum_on:
            if self.sinks is None:
                self.sinks = [IlluminationSink(part.eq, dt, states[k][0], receiver=False)
                              for k, part in enumerate(parts)]
                self.illum_parts = [sk.src for sk in self.sinks]
            sinks = self.sinks
        for n in range(n0, n1):
            use = [] if tile else [comp[k] if settled[k].compiled(n, states[k]) else plain[k]
                                   for k in range(L)]
            src = []
            for k in range(L):
                lds, which = self.loads[k]
                if per_source:
                    s = wav[k][which, n]
                    src.append([NodeLoad(l.idx, l.val * s) for l in lds])
                else:
                    src.append([l * wav[k][n] for l in lds])
            old = states
            if tile:                    # one part (ranks): the sums inside its step
                states = [parts[0].eq.step(states[0], src[0], dt, *self.sums())]
            else:
                fl = [use[k][0](states[k], dt) for k in range(L)]
                rf = self.exchange("fluid", [(f[0],) for f in fl])
                sl = [use[k][1](states[k], rf[k][0], src[k], dt) for k in range(L)]
                rs = self.exchange("solid", [tuple(x[0]) for x in sl])
                states = [use[k][2](states[k], rs[k], sl[k][1], fl[k][1], dt) for k in range(L)]
            if sinks is not None:
                for k in range(L):
                    sinks[k].after_step(old[k], states[k])
            for k, (mine, G, W) in enumerate(self.gathers):
                if mine:
                    u = states[k]
                    # index_select: its derivative is an atomic index_add, advanced
                    # indexing's sorts the indices (ckpt_rollout._Rollout._sample)
                    rec[k].append(torch.stack(
                        [(u[c].index_select(0, G.reshape(-1)).view(G.shape) * W).sum(1)
                         for c in range(3)], -1))
        return states, [torch.stack(r) if r else None for r in rec]

    def assemble(self, recs, T, dtype=None):
        """The parts' records ``(T, n_rec_part, 3)`` as ``(T, nrec, 3)`` in the
        stations' order on the first device -- zeros for the stations of the parts
        this process does not step."""
        dev = self.plans[0].device
        have = [k for k, g in enumerate(self.gathers) if g[0]]
        out = torch.zeros(T, self.nrec, 3, dtype=dtype or self.dtype, device=dev)
        if not have:
            return out
        stations = torch.as_tensor([r for k in have for r in self.gathers[k][0]], device=dev)
        cols = torch.cat([recs[k].to(dev) for k in have], 1)
        return out.index_copy(1, stations, cols)

    def assemble_c(self, seis):
        """:meth:`assemble` of the C parts' ``(sx, sy, sz)``, each ``(n_rec_part, nt)``."""
        return self.assemble([torch.stack(sp, -1).transpose(0, 1) for sp in seis], self.nt,
                             torch.float32)

    def c_sim(self, parts, patterns, ckpt):
        """``impl='c'`` on ``parts`` (:class:`~sweep.sem.globe.cdriver.GlobeCParts`): the
        whole Earth's source patterns on each part's nodes, its own stations."""
        from .cdriver import GlobeCParts
        stamps = [[dataclasses.replace(self.stamps[r],
                                       elem_id=int(np.searchsorted(plan.selem, self.stamps[r].elem_id)))
                   for r in g[0]] for plan, g in zip(self.plans, self.gathers)]
        pats = [tuple(p[plan.SN.to(p.device)].to(plan.device) for p in patterns) for plan in self.plans]
        return GlobeCParts([part.eq for part in parts], stamps, pats, self.nt, self.dt,
                           self.devices, self.exchange, ckpt,
                           _max_over_ranks(self.devices[0]) if self.ranks else None,
                           grad_every=getattr(self, "grad_every", 1),
                           checkpoint_storage=getattr(self, "checkpoint_storage", "device"))


def _settled():
    from ..._compile import SettledSteps
    return SettledSteps()


def _max_over_ranks(device):
    """``x -> `` the largest ``x`` of all the ranks."""
    import torch.distributed as dist

    def f(x):
        t = torch.tensor([float(x)], dtype=torch.float64, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return float(t)
    return f


def _sum_over_ranks(grads, like, device):
    """``grads`` (``None`` read as zeros of ``like``'s) summed over the ranks, one
    message per dtype; returned on the devices of ``like``."""
    import torch.distributed as dist
    g = [torch.zeros_like(t) if x is None else x for x, t in zip(grads, like)]
    out = list(g)
    for dt in sorted({x.dtype for x in g}, key=str):
        ks = [k for k, x in enumerate(g) if x.dtype == dt]
        flat = torch.cat([g[k].reshape(-1).to(device) for k in ks])
        dist.all_reduce(flat)
        o = 0
        for k in ks:
            n = g[k].numel()
            out[k] = flat[o:o + n].view_as(g[k]).to(like[k].device)
            o += n
    return out


def _all_ranks(flag, device):
    """Whether ``flag`` holds on every rank."""
    import torch.distributed as dist
    t = torch.tensor([1.0 if flag else 0.0], device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return bool(t.item() > 0.5)


class _PartRollout:
    """One rank's part stepped in chunks of ``K`` steps, each replayed as a CUDA graph
    (:class:`sweep.sem.ckpt_rollout._Rollout` for a part of the Earth). The forward chunk
    reads the sources off the wavelet at a step counter on the device, runs ``K`` steps
    whose shares travel through NCCL inside the graph (:class:`_NcclLink`), samples the
    stations and, with a gradient, keeps the chunk's first state; the backward chunk
    restores that state, reruns the steps under autograd, differentiates them with
    ``torch.autograd.grad`` and adds the gradients up. Every rank captures the same
    messages in the same order: the backward reaches a step's two sums one after the
    other, the solid's first, whatever the part holds.

    The part's equation ``eq`` holds a leaf (``leaves``) for each of its tensors that
    carries the model's gradient (:func:`~sweep.sem.ckpt_rollout.swap_grad_tensors`), so a
    chunk's backward stops there and the part is sliced from the whole equation once a
    call, not once a chunk. ``nt`` is padded to a multiple of ``K`` with steps of zero
    wavelet after the last recorded one; they change nothing."""

    def __init__(self, runner, eq, leaves, wavelet, chunk, need_grad):
        dev, dtype = runner.plans[0].device, runner.dtype
        self.device, self.dtype, self.dt = dev, dtype, runner.dt
        self.exchange, self.eq, self.leaves, self.need_grad = runner.exchange, eq, leaves, need_grad
        self.tile = runner.tile is not None
        self.fns = None if self.tile else runner.phases(0, eq)
        self.sums = runner.sums()
        # the gradient's checkpoints in pinned host memory (sweep.sem.host_ckpt)
        self.host = (_HostCheckpoints() if need_grad and dev.type == "cuda"
                     and getattr(runner, "checkpoint_storage", "device") == "host" else None)
        self.host_ckpts = []
        self.nt = nt = runner.nt
        self.K = K = max(1, min(int(chunk), nt))
        self.nc = -(-nt // K)
        self.ntp = self.nc * K
        (self.loads, self.which), (mine, self.G, self.W) = runner.loads[0], runner.gathers[0]
        self.nrec = len(mine)
        self.per_source = wavelet.dim() == 2
        self.init = [s.detach() for s in eq.init_state(self.dt, dev, dtype)]
        self.state = [s.clone() for s in self.init]
        self.wav = torch.zeros(wavelet.shape[:-1] + (self.ntp,), dtype=wavelet.dtype, device=dev)
        self.seis = (torch.zeros(self.ntp, self.nrec, 3, dtype=dtype, device=dev) if self.nrec
                     else None)
        self.t = torch.zeros((), dtype=torch.long, device=dev)
        self.c = torch.zeros((), dtype=torch.long, device=dev)
        self.arK = torch.arange(K, device=dev)
        # the source illumination on the part's nodes: the forward chunk adds each step's
        # |a^n|^2 = |(v^{n+1/2} - v^{n-1/2}) / dt|^2, the padding steps past nt masked out
        self.illum = (torch.zeros(eq.mesh.n_global, dtype=torch.float64, device=dev)
                      if runner.illum_on else None)
        if need_grad:
            self.ckpt = ([] if self.host is not None else
                         [s.new_zeros((self.nc,) + s.shape) for s in self.init])
            # as _Run's: the rotation's step count (a scalar) carries no gradient
            self.st_in = [s.clone().requires_grad_(s.is_floating_point() and s.dim() > 0)
                          for s in self.init]
            self.wk = self.wav.new_zeros(self.wav.shape[:-1] + (K,)).requires_grad_(
                wavelet.requires_grad)
            self.cot = [torch.zeros_like(s) for s in self.init]
            self.gseis = None if self.seis is None else torch.zeros_like(self.seis)
            self.g_leaves = [torch.zeros_like(lf) for lf in leaves]
            self.g_wav = torch.zeros_like(self.wav)
            self.used = [False] * len(leaves)
        self.g_f = self.g_b = None

    # ---- the steps of a chunk ------------------------------------------------ #
    def _source(self, wk, j):
        if self.per_source:
            s = wk[:, j].index_select(0, self.which)
            return [NodeLoad(ld.idx, ld.val * s) for ld in self.loads]
        return [ld * wk[j] for ld in self.loads]

    def _sample(self, st):
        G, g = self.G, self.G.reshape(-1)
        return torch.stack([(st[c].index_select(0, g).view(G.shape) * self.W).sum(1)
                            for c in range(3)], -1)

    def _k_steps(self, st, wk, illum_w=None):
        dt, ex, recs = self.dt, self.exchange, []
        for j in range(self.K):
            old = st
            if self.tile:
                st = self.eq.step(st, self._source(wk, j), dt, *self.sums)
            else:
                fluid, solid, update = self.fns
                rf, rot = fluid(st, dt)
                (rf,) = ex("fluid", [(rf,)])[0]
                rs, rest = solid(st, rf, self._source(wk, j), dt)
                (rs,) = ex("solid", [tuple(rs)])
                st = update(st, rs, rest, rot, dt)
            if illum_w is not None:         # (forward chunk) the step's weight: 1, or 0 past nt
                a2 = sum(((st[c] - old[c]) / dt).double() ** 2 for c in (4, 5, 6))
                self.illum.add_(illum_w[j] * a2)
            if self.nrec:
                recs.append(self._sample(st))
        return st, (torch.stack(recs) if recs else None)

    def _fwd_chunk(self):
        with torch.no_grad():
            if self.need_grad and self.host is None:
                for ck, s in zip(self.ckpt, self.state):
                    ck.index_copy_(0, self.c.view(1), s.unsqueeze(0))
            idx = self.t + self.arK
            w = (idx < self.nt).to(torch.float64) if self.illum is not None else None
            st, recs = self._k_steps(tuple(self.state), self.wav.index_select(-1, idx), w)
            if recs is not None:
                self.seis.index_copy_(0, idx, recs)
            mine = {s.data_ptr() for s in self.state}
            new = [n.clone() if n.data_ptr() in mine else n for n in st]   # passed through
            for s, n in zip(self.state, new):
                s.copy_(n)
            self.t.add_(self.K)
            self.c.add_(1)

    def _bwd_chunk(self):
        with torch.no_grad():
            for si, ck in zip(self.st_in, self.ckpt):       # host: run_backward fills st_in
                si.copy_(ck.index_select(0, self.c.view(1)).squeeze(0))
            idx = self.c * self.K + self.arK
            self.wk.copy_(self.wav.index_select(-1, idx))
            g_rec = None if self.gseis is None else self.gseis.index_select(0, idx)
        with torch.enable_grad():
            st, recs = self._k_steps(tuple(self.st_in), self.wk)
        outs, gos = [], []
        if recs is not None and recs.requires_grad:
            outs.append(recs)
            gos.append(g_rec)
        for o, g in zip(st, self.cot):
            if o.requires_grad:
                outs.append(o)
                gos.append(g)
        ins = ([s for s in self.st_in if s.requires_grad] + list(self.leaves)
               + ([self.wk] if self.wk.requires_grad else []))
        grads = list(torch.autograd.grad(outs, ins, grad_outputs=gos, allow_unused=True))
        with torch.no_grad():
            mine = {c.data_ptr() for c in self.cot}
            k = 0
            g_st = []
            for s in self.st_in:
                g = None
                if s.requires_grad:
                    g, k = grads[k], k + 1
                g_st.append(None if g is None else (g.clone() if g.data_ptr() in mine else g))
            for cb, g in zip(self.cot, g_st):
                if g is None:
                    cb.zero_()
                else:
                    cb.copy_(g)
            for i, (acc, g) in enumerate(zip(self.g_leaves, grads[k:k + len(self.leaves)])):
                if g is not None:
                    acc.add_(g)
                    self.used[i] = True
            if self.wk.requires_grad and grads[-1] is not None:
                self.g_wav.index_copy_(self.g_wav.dim() - 1, idx, grads[-1])
            self.c.sub_(1)

    # ---- capture ---------------------------------------------------------- #
    def reset(self):
        with torch.no_grad():
            for s, i in zip(self.state, self.init):
                s.copy_(i)
            self.t.zero_()
            self.c.zero_()
            if self.illum is not None:
                self.illum.zero_()

    def capture(self):
        """Warms the chunks up (compiling the phases, opening the messages) and captures
        them, on every rank or on none: when one could not, every rank runs them from
        Python with the sums through ``torch.distributed``, then and for the rest of the
        process (one warning)."""
        global _GRAPHS_FAILED
        side = _warmup_stream(self.device)
        with torch.cuda.device(self.device):
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                self.reset()
                self._fwd_chunk()
                if self.need_grad:
                    self.c.zero_()
                    self._bwd_chunk()
                    for g in self.g_leaves:
                        g.zero_()
            torch.cuda.current_stream().wait_stream(side)
            self.reset()
            before = torch.cuda.current_stream()
            g_f = g_b = err = None
            try:
                g_f = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_f, stream=side):
                    self._fwd_chunk()
                if self.need_grad:
                    g_b = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_b, stream=side):
                        self._bwd_chunk()
            except Exception as exc:          # a host sync in a phase, or another capture error
                # left on the capture stream, every later op of the process would run
                # unordered with the caller's (sweep.sem.ckpt_rollout._Rollout)
                torch.cuda.set_stream(before)
                torch.cuda.synchronize(self.device)
                _end_failed_capture()
                err = exc
            if _all_ranks(err is None, self.device):
                self.g_f, self.g_b = g_f, g_b
                return
            for g in (g_f, g_b):
                if g is not None:
                    g.reset()
            self.exchange.direct = False
            self.reset()
            if not _GRAPHS_FAILED:
                why = ("another rank's could not" if err is None else
                       f"{type(err).__name__}: {str(err).strip().splitlines()[0][:200]}")
                warnings.warn(
                    f"a decomposed GlobeSEM3D's chunks of steps could not be captured as CUDA "
                    f"graphs ({why}); every rank runs its steps from Python, with the sums "
                    f"through torch.distributed, which is slower but gives the same result.",
                    RuntimeWarning, stacklevel=4)
            _GRAPHS_FAILED = True

    # ---- the two passes ---------------------------------------------------- #
    def _replay(self, graph, chunk):
        if graph is None:
            for _ in range(self.nc):
                chunk()
            return
        with torch.cuda.device(self.device):
            for _ in range(self.nc):
                graph.replay()

    def run_forward(self, wavelet):
        """The part's records ``(nt, n_rec_part, 3)`` (``None`` without stations)."""
        with torch.no_grad():
            self.wav[..., :self.nt].copy_(wavelet)
            self.reset()
        if self.host is None:
            self._replay(self.g_f, self._fwd_chunk)
        else:
            # each chunk's entry state leaves through a staging buffer on a side stream
            # while the chunk steps (ckpt_rollout._Rollout.run_forward)
            with torch.cuda.device(self.device):
                for _ in range(self.nc):
                    with torch.no_grad():
                        self.host_ckpts.append(self.host.put(0, self.state))
                    self.g_f.replay() if self.g_f is not None else self._fwd_chunk()
                self.host.end_forward()
        return None if self.seis is None else self.seis[:self.nt].clone()

    def run_backward(self, gseis):
        """The reverse sweep from the records' cotangents ``gseis`` ``(nt, n_rec_part, 3)``
        into :attr:`g_leaves` and :attr:`g_wav`."""
        with torch.no_grad():
            if self.gseis is not None:
                self.gseis.zero_()
                self.gseis[:self.nt].copy_(gseis)
            for b in (*self.cot, *self.g_leaves, self.g_wav):
                b.zero_()
            self.c.fill_(self.nc - 1)
        if self.host is None:
            self._replay(self.g_b, self._bwd_chunk)
            return
        with torch.cuda.device(self.device):
            seq = [[ck] for ck in reversed(self.host_ckpts)]
            self.host_ckpts = []
            for (ck,) in self.host.replay(seq):     # the next one loads while this chunk runs
                with torch.no_grad():
                    for si, v in zip(self.st_in, ck):
                        si.copy_(v)
                self.g_b.replay() if self.g_b is not None else self._bwd_chunk()

    def release(self):
        """Free the graphs' private pools and the checkpoints."""
        for g in (self.g_f, self.g_b):
            if g is not None:
                g.reset()
        self.g_f = self.g_b = None
        self.ckpt = self.state = self.init = None
        self.host = self.host_ckpts = None


class _Run(torch.autograd.Function):
    """The decomposed run as one autograd Function: ``chunk`` steps kept per state
    (forward without a graph, backward chunk by chunk from the last, each chunk
    rebuilt from its state -- and the parts from leaves standing for the whole
    equation's tensors -- and differentiated with ``torch.autograd.grad``), or with
    ``chunk=None`` the whole graph, built in the forward on such leaves. The backward
    always differentiates every step, the states included (with zero cotangents past
    the last), and with ranks sums the gradients over them: so every rank's reverse
    sweep sends the messages its neighbours wait for, whatever its own loss reads.

    Checkpointed on a CUDA rank, the chunks are a :class:`_PartRollout`'s graphs: the part
    is sliced once from leaves standing for the whole equation's tensors, its own tensors
    that carry the gradient swapped for leaves, and the backward takes their gradients
    back to the whole equation's with one ``torch.autograd.grad`` through the slicing."""

    @staticmethod
    def forward(ctx, runner, chunk, wavelet, *params):
        ctx.runner, ctx.chunk, ctx.params = runner, chunk, params
        ctx.wavelet = wavelet
        ctx.R = None
        if chunk is not None and runner.graphs():
            leaves, _, eq = _Run._leaves(runner, params, wavelet)
            with torch.enable_grad():
                (part,) = runner.parts(eq)
            p_leaves, p_orig = [], []
            eq_p = swap_grad_tensors(part.eq, p_leaves, p_orig)
            R = runner.rollout(eq_p, p_leaves, wavelet, chunk, True)    # (its requires_grad)
            ctx.R, ctx.leaves, ctx.p_orig = R, leaves, p_orig
            seis = runner.assemble([R.run_forward(wavelet.detach())], runner.nt)
            if R.illum is not None:
                runner.illum_parts = [R.illum.clone()]
            return seis
        settled = ctx.settled = [_settled() for _ in runner.plans]
        if chunk is None:
            leaves, wav_leaf, eq = _Run._leaves(runner, params, wavelet)
            with torch.enable_grad():
                parts = runner.parts(eq)
                st0 = [tuple(t.requires_grad_(t.is_floating_point() and t.dim() > 0) for t in st)
                       for st in runner.init_states(parts)]
                wav = [wav_leaf.to(d) for d in runner.devices]
                st, recs = runner.run(parts, st0, wav, 0, runner.nt, settled, illum=True)
                seis = runner.assemble(recs, runner.nt)
            ctx.graph = (seis, st0, st, leaves, wav_leaf)
            return seis.detach()
        with torch.no_grad():
            parts = runner.parts(runner.eq)
            states = runner.init_states(parts)
            wav = [wavelet.to(d) for d in runner.devices]
            ckpts, pieces = [], []
            for n0 in range(0, runner.nt, chunk):
                n1 = min(runner.nt, n0 + chunk)
                ckpts.append((n0, n1, [tuple(st) for st in states]))
                states, recs = runner.run(parts, states, wav, n0, n1, settled, illum=True)
                pieces.append(runner.assemble(recs, n1 - n0))
        ctx.ckpts = ckpts
        return torch.cat(pieces, 0)

    @staticmethod
    def _leaves(runner, params, wavelet):
        leaves = [t.detach().requires_grad_(True) for t in params]
        wav_leaf = wavelet.detach().requires_grad_(wavelet.requires_grad)
        eq = _swap(runner.eq, {id(t): l for t, l in zip(params, leaves)})
        return leaves, wav_leaf, eq

    @staticmethod
    def _grad(seis, gseis, st_in, st_out, cot, leaves, wav_leaf):
        """One piece's ``(state cotangents, leaf gradients, wavelet gradient)``."""
        outs, gos = [], []
        if seis.requires_grad:
            outs.append(seis)
            gos.append(gseis)
        flat_out = [t for st in st_out for t in st]
        for k, o in enumerate(flat_out):
            if o.requires_grad:
                g = None if cot is None else cot[k]
                outs.append(o)
                gos.append(torch.zeros_like(o) if g is None else g)
        ins = [t for st in st_in for t in st]
        want = [t for t in ins if t.requires_grad] + leaves + ([wav_leaf] if wav_leaf.requires_grad else [])
        grads = list(torch.autograd.grad(outs, want, gos, allow_unused=True)) if outs else [None] * len(want)
        k, cot_in = 0, []
        for t in ins:
            if t.requires_grad:
                cot_in.append(grads[k])
                k += 1
            else:
                cot_in.append(None)
        g_leaves = grads[k:k + len(leaves)]
        g_wav = grads[k + len(leaves)] if wav_leaf.requires_grad else None
        return cot_in, g_leaves, g_wav

    @staticmethod
    def backward(ctx, gseis):
        runner, params = ctx.runner, ctx.params
        if ctx.R is not None:
            R, mine = ctx.R, runner.gathers[0][0]
            R.run_backward(gseis[:, mine].to(R.device, R.dtype) if mine else None)
            pairs = [(o, g) for o, g, u in zip(ctx.p_orig, R.g_leaves, R.used) if u]
            g_params = (list(torch.autograd.grad([o for o, _ in pairs], ctx.leaves,
                                                 [g for _, g in pairs], allow_unused=True))
                        if pairs else [None] * len(params))
            g_wav = R.g_wav[..., :R.nt].clone() if ctx.wavelet.requires_grad else None
            R.release()
            ctx.R = ctx.p_orig = ctx.leaves = None
        elif ctx.chunk is None:
            seis, st0, st, leaves, wav_leaf = ctx.graph
            del ctx.graph
            _, g_params, g_wav = _Run._grad(seis, gseis, st0, st, None, leaves, wav_leaf)
            g_params = list(g_params)
        else:
            leaves, wav_leaf, eq = _Run._leaves(runner, params, ctx.wavelet)
            g_params, g_wav, cot = [None] * len(params), None, None
            for n0, n1, st0 in reversed(ctx.ckpts):
                with torch.enable_grad():
                    parts = runner.parts(eq)
                    wav = [wav_leaf.to(d) for d in runner.devices]
                    st_in = [tuple(t.detach().requires_grad_(t.is_floating_point() and t.dim() > 0)
                                   for t in st) for st in st0]
                    st_out, recs = runner.run(parts, st_in, wav, n0, n1, ctx.settled)
                    seis = runner.assemble(recs, n1 - n0)
                cot, gl, gw = _Run._grad(seis, gseis[n0:n1], st_in, st_out, cot, leaves, wav_leaf)
                for i, g in enumerate(gl):
                    if g is not None:
                        g_params[i] = g if g_params[i] is None else g_params[i] + g
                if gw is not None:
                    g_wav = gw if g_wav is None else g_wav + gw
        if runner.ranks:
            like = list(params) + ([ctx.wavelet] if ctx.wavelet.requires_grad else [])
            summed = _sum_over_ranks(g_params + ([g_wav] if ctx.wavelet.requires_grad else []),
                                     like, runner.devices[0])
            g_params = summed[:len(params)]
            g_wav = summed[len(params)] if ctx.wavelet.requires_grad else None
        return (None, None, g_wav, *g_params)


class _RunC(torch.autograd.Function):
    """The decomposed ``impl='c'`` run: the parts and their C leaves are made from
    leaves standing for the whole equation's tensors (a graph kept for the backward),
    :class:`~sweep.sem.globe.cdriver.GlobeCParts` steps them, and the backward takes
    its leaves' gradients back to the whole equation's with ``torch.autograd.grad``
    (summed over the ranks with ranks)."""

    @staticmethod
    def forward(ctx, runner, patterns, ckpt, wavelet, *params):
        from .cdriver import globe_c_leaves
        leaves, _, eq = _Run._leaves(runner, params, wavelet)
        with torch.enable_grad():
            parts = runner.parts(eq)
            cl = [globe_c_leaves(part.eq, part.device) for part in parts]
        sim = runner.c_sim(parts, patterns, ckpt)
        seis = sim.forward([[t.detach() for t in c] for c in cl], wavelet.detach(), keep=True,
                           illum=runner.illum_on)
        if runner.illum_on:
            runner.illum_parts = sim.illum
        ctx.state = (runner, cl, leaves, sim)
        ctx.wavelet = wavelet
        return runner.assemble_c(seis)

    @staticmethod
    def backward(ctx, gseis):
        runner, cl, leaves, sim = ctx.state
        del ctx.state
        gp = []
        for k, (mine, _, _) in enumerate(runner.gathers):
            if mine:
                rows = gseis[:, mine].to(runner.devices[k], torch.float32)
                gp.append(tuple(rows[..., c].transpose(0, 1).contiguous() for c in range(3)))
            else:
                gp.append((None, None, None))
        g_cl, g_wav = sim.backward(gp)
        outs, gos = [], []
        for c, g in zip(cl, g_cl):
            for t, gt in zip(c, g):
                if gt is not None and t.requires_grad:
                    outs.append(t)
                    gos.append(gt.reshape(t.shape).to(t.dtype))
        grads = (list(torch.autograd.grad(outs, leaves, gos, allow_unused=True)) if outs
                 else [None] * len(leaves))
        wav = ctx.wavelet
        g_w = g_wav.to(wav.device, wav.dtype) if wav.requires_grad else None
        if runner.ranks:
            like = leaves + ([wav] if wav.requires_grad else [])
            summed = _sum_over_ranks(grads + ([g_w] if wav.requires_grad else []), like,
                                     runner.devices[0])
            grads, g_w = summed[:len(leaves)], (summed[-1] if wav.requires_grad else None)
        return (None, None, None, g_w, *grads)


def _run_c(runner, eq, wavelet, patterns, ckpt):
    """The decomposed ``impl='c'`` run: ``(nt, nrec, 3)`` fp32 on the first device."""
    params = _tensors(eq)
    if torch.is_grad_enabled() and (params or wavelet.requires_grad):
        return _RunC.apply(runner, patterns, ckpt, wavelet, *params)
    from .cdriver import globe_c_leaves
    parts = runner.parts(eq)
    sim = runner.c_sim(parts, patterns, ckpt)
    seis = runner.assemble_c(sim.forward([globe_c_leaves(p.eq, p.device) for p in parts],
                                         wavelet, keep=False, illum=runner.illum_on))
    if runner.illum_on:
        runner.illum_parts = sim.illum
    return seis


def _run_eager(runner, eq, wavelet, checkpoint_chunk):
    """The decomposed eager run from one process: ``(nt, nrec, 3)`` on the first device."""
    params = _tensors(eq)
    nt = runner.nt
    if checkpoint_chunk and torch.is_grad_enabled() and (params or wavelet.requires_grad):
        return _Run.apply(runner, int(checkpoint_chunk), wavelet, *params)
    parts = runner.parts(eq)
    wav = [wavelet.to(d) for d in runner.devices]
    _, recs = runner.run(parts, runner.init_states(parts), wav, 0, nt,
                         [_settled() for _ in parts], illum=True)
    return runner.assemble(recs, nt)


def _grad_every(runner, impl, gradient_every):
    """``gradient_every`` checked and put on the ``runner`` for :meth:`_Runner.c_sim`."""
    from .cdriver import check_gradient_every
    gradient_every = check_gradient_every(gradient_every)
    if gradient_every != 1 and impl != "c":
        raise ValueError("gradient_every needs impl='c' (impl='eager' differentiates every step)")
    runner.grad_every = gradient_every


def run_dd(eq, devices, ps, pf, arrays, stamps, wavelet, dt, nt, *, compile_options=None,
           checkpoint_chunk=None, impl="eager", patterns=None, gradient_every=1,
           illumination=None, checkpoint_storage="device"):
    """The decomposed run of ``eq`` over ``devices`` from this one process (element
    parts ``ps``, ``pf``): ``(nt, nrec, 3)`` displacement records (x, y, z) on the first
    device, differentiable in ``eq``'s tensors and the ``wavelet`` (``(nt,)``, or one row
    per source). Eager: with ``checkpoint_chunk`` and gradients, one state per chunk is
    kept (see :class:`_Run`), else every step's graph. ``impl='c'`` (``patterns``: the
    whole Earth's three source patterns; one source time function): the CUDA phases,
    checkpointed every ``checkpoint_chunk`` steps (by default the one-device rule's), the
    gradients' time integrals sampled every ``gradient_every`` steps
    (:func:`~sweep.sem.globe.simulate.simulate`). ``illumination``: a
    :class:`~sweep.sem.globe.illumination.GlobeIllumination` that takes the run's source
    illumination, each part's accumulated on its own nodes and put together on the whole,
    or ``None``. ``checkpoint_storage`` (``impl='c'``; eager with one part per rank,
    :func:`run_dd_ranks`): ``"device"`` or ``"host"``, where the chunks' checkpoints are
    kept (:func:`~sweep.sem.globe.cdriver.run_globe_c`)."""
    runner = _Runner(eq, devices, ps, pf, arrays, stamps, dt, nt, compile_options)
    _grad_every(runner, impl, gradient_every)
    runner.illum_on = illumination is not None
    if checkpoint_storage != "device" and impl != "c":
        raise ValueError("checkpoint_storage='host' needs impl='c'")
    runner.checkpoint_storage = checkpoint_storage
    if impl == "c":
        seis = _run_c(runner, eq, wavelet, patterns, checkpoint_chunk)
    else:
        seis = _run_eager(runner, eq, wavelet, checkpoint_chunk)
    if illumination is not None:
        runner.finish_illum(eq, illumination)
    return seis


def rank_device():
    """The device of this rank's part: its current CUDA device under NCCL, else the CPU."""
    import torch.distributed as dist
    if dist.get_backend() == "nccl":
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def run_dd_ranks(eq, ps, pf, arrays, stamps, wavelet, dt, nt, *, compile_options=None,
                 checkpoint_chunk=None, impl="eager", patterns=None, gradient_every=1,
                 illumination=None, checkpoint_storage="device"):
    """The decomposed run with one part per ``torch.distributed`` rank (every rank
    calls it with the same equation, element parts, sources and stations): the whole
    ``(nt, nrec, 3)`` record on every rank, differentiable through the stations of this
    rank's part (the others' are its sum over the ranks, constant), so that a loss of
    the record, backpropagated on every rank, gives every rank the whole gradient --
    see :class:`_Run`. ``gradient_every`` as :func:`run_dd`'s; ``illumination`` as
    :func:`run_dd`'s: every rank gets the whole Earth's; ``checkpoint_storage`` as
    :func:`run_dd`'s."""
    import torch.distributed as dist
    rank, world = dist.get_rank(), dist.get_world_size()
    if len(np.unique(ps)) != world:
        raise ValueError(f"{len(np.unique(ps))} parts for {world} ranks")
    dev = rank_device()
    # every rank must cut the same Earth: compare the parts (and meet once before the
    # point-to-point messages, which NCCL wants all ranks to start together)
    key = torch.tensor([float(np.dot(ps, np.arange(len(ps)) % 7919)), float(len(ps)),
                        float(np.dot(pf, np.arange(len(pf)) % 7919)), float(nt)],
                       dtype=torch.float64, device=dev)
    lo, hi = key.clone(), key.clone()
    dist.all_reduce(lo, op=dist.ReduceOp.MIN)
    dist.all_reduce(hi, op=dist.ReduceOp.MAX)
    if not torch.equal(lo, hi):
        raise ValueError("the ranks cut different Earths (or run different steps): every "
                         "rank must build the same equation")
    runner = _Runner(eq, [dev] * world, ps, pf, arrays, stamps, dt, nt, compile_options,
                     ids=[rank], ranks=True)
    _grad_every(runner, impl, gradient_every)
    runner.illum_on = illumination is not None
    if (checkpoint_storage != "device" and impl != "c"
            and not (checkpoint_chunk and runner.graphs())):
        raise ValueError("checkpoint_storage='host' with impl='eager' needs CUDA ranks and a "
                         "checkpoint_chunk")
    runner.checkpoint_storage = checkpoint_storage
    params = _tensors(eq)
    if impl == "c":
        own = _run_c(runner, eq, wavelet, patterns, checkpoint_chunk)
    elif torch.is_grad_enabled() and (params or wavelet.requires_grad):
        own = _Run.apply(runner, int(checkpoint_chunk) if checkpoint_chunk else None, wavelet,
                         *params)
    elif runner.graphs():
        with torch.no_grad():
            (part,) = runner.parts(eq)
            R = runner.rollout(part.eq, [], wavelet, checkpoint_chunk or _FORWARD_CHUNK, False)
            own = runner.assemble([R.run_forward(wavelet)], nt)
            if R.illum is not None:
                runner.illum_parts = [R.illum.clone()]
            R.release()
    else:
        parts = runner.parts(eq)
        _, recs = runner.run(parts, runner.init_states(parts), [wavelet.to(dev)], 0, nt,
                             [_settled()], illum=True)
        own = runner.assemble(recs, nt)
    if illumination is not None:
        runner.finish_illum(eq, illumination)
    total = own.detach().clone()
    dist.all_reduce(total)
    return own + (total - own.detach())
