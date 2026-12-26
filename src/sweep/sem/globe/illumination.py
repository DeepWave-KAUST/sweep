"""The source illumination of a whole-Earth simulation -- ``simulate(...,
illumination=...)`` -- for preconditioning a gradient:

    S(x) = sum_t |u_tt(x, t)|^2,

the three components' squares summed, ``u`` the solid's displacement: Shin et al.
(2001)'s pseudo-Hessian diagonal, SPECFEM3D_GLOBE's ``Hessian1`` (``APPROXIMATE_HESS_KL``)
and what :mod:`sweep.sem.illumination` accumulates for the 2-D equations. The solver
steps in kick-drift form, ``v^{n+1/2} = v^{n-1/2} + dt a^n``, so ``a^n`` is the
acceleration the kick takes (``impl='c'``, ``globe_illum.cu``, the kick kernel with the
accumulation folded in) or the half-step velocity's difference over the step (eager,
:class:`~sweep.sem.illumination.IlluminationSink`); the two are the same number in exact
arithmetic, and both sum the squares in float64 (an fp32 sum of SI accelerations
underflows far from the source; on MPS, which has no float64, it is that fp32 sum). The accumulation reads the state and writes nothing of
it: the records and the gradients are the ones of a run without it, to the bit.

``S`` comes out on the nodes of the mesh the equation was built on -- the numbering of
:meth:`GlobeSEM3D.whole_earth <sweep.sem.globe.solver.GlobeSEM3D.whole_earth>`, the
build's ``mesh.n_global`` -- as a ``(n,)`` float64 tensor (float32 on MPS) on the
equation's device: the
solid's nodes carry their sums, the outer core's are zero (a CMB/ICB node is a solid
node). It is not weighted by the quadrature (the 2-D path's ``w|J|`` belongs to a
model-shaped gradient, which the whole Earth's leaves are not); ``S[mesh.ibool]`` puts it
on every element's GLL points.

    rec = simulate(eq, cmts, stations, dt=dt, nt=nt, impl="c", illumination=True)
    S = rec.illumination                       # (mesh.n_global,) float64, this call's

    holder = GlobeIllumination()               # summed over several calls (a batch of events)
    for c in cmts:
        simulate(eq, [c], stations, dt=dt, nt=nt, impl="c", illumination=holder)
    S = holder.source

Decomposed over devices or ranks (``devices=``), each part accumulates on its own nodes
and the parts are put together on the whole (a shared node's copies agree: every part
kicks it with the same summed force).
"""

from __future__ import annotations

import torch

from ..._float64 import accumulate_dtype
from ..illumination import IlluminationSink


def whole_earth_nodes(eq) -> int:
    """The node count of the mesh ``eq`` was built on (:meth:`GlobeSEM3D.whole_earth`'s)."""
    n = int(eq.solid_node.max()) + 1
    if eq.fluid_mesh is not None and eq.fluid_node.numel():
        n = max(n, int(eq.fluid_node.max()) + 1)
    return n


class GlobeIllumination:
    """The source illumination of one or more :func:`~sweep.sem.globe.simulate` calls
    (see the module doc): ``source`` their sum, ``last`` the latest call's, both ``(n,)``
    float64 (float32 on MPS) on the equation's device over the build mesh's nodes;
    ``calls`` how many."""

    def __init__(self):
        self.source = None
        self.last = None
        self.calls = 0

    def add_solid(self, eq, acc: torch.Tensor) -> torch.Tensor:
        """Add one call's accumulator ``acc`` on the solid sub-mesh's nodes
        (``eq.mesh.n_global``, any device) -- the equation's ``solid_node`` places them on
        the build mesh; returns the call's ``(n,)`` S."""
        dev = eq.mass.device
        out = torch.zeros(whole_earth_nodes(eq), dtype=accumulate_dtype(dev), device=dev)
        out[eq.solid_node.to(dev)] = acc.detach().to(dev, out.dtype).reshape(-1)
        self.last = out
        self.source = out.clone() if self.source is None else self.source + out
        self.calls += 1
        return out


class EagerSinks:
    """What :meth:`SEMPropagator.forward <sweep.sem.propagator.SEMPropagator.forward>`'s
    ``illumination=`` takes on the whole Earth: one source-only
    :class:`~sweep.sem.illumination.IlluminationSink` per call, summed by :meth:`source`."""

    def __init__(self):
        self.sinks = []

    def sink(self, eq, dt, like):
        s = IlluminationSink(eq, dt, like, receiver=False)
        self.sinks.append(s)
        return s

    def source(self):
        return sum(s.src for s in self.sinks)


def assemble_parts(n_global: int, accs, snodes, device) -> torch.Tensor:
    """The parts' accumulators ``accs`` (each on its part's local nodes) on the whole
    solid sub-mesh's ``n_global`` nodes: part ``k``'s nodes are ``snodes[k]`` (the local
    -> whole numbering, numpy or tensor). A node several parts hold takes the last part's
    value (the copies agree to rounding: the same summed force kicks each)."""
    out = torch.zeros(n_global, dtype=accumulate_dtype(device), device=device)
    for acc, sn in zip(accs, snodes):
        idx = torch.as_tensor(sn, dtype=torch.long, device=device)
        out[idx] = acc.detach().to(device, out.dtype).reshape(-1)
    return out
