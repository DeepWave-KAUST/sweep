"""Running a global simulation: CMT sources in, North/East/up displacement
seismograms out, on the time axis SPECFEM uses."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np
import torch

from ..propagator import SEMPropagator
from .illumination import EagerSinks, GlobeIllumination
from .solver import GlobeSEM3D, NodeLoad
from .sources import (CMTParameters, ForceParameters, ForceSolution, StationParameters,
                      cmt_parameters_source_array, cmt_parameters_wavelet, cmt_source_array,
                      force_parameters_source_array, force_source_array, source_time_function,
                      source_timing, station_parameters_receivers, station_receivers)

_PARAMETERS = (CMTParameters, ForceParameters)


@dataclass
class _GlobePropagator(SEMPropagator):
    """:class:`SEMPropagator` with precomputed element loads ``[(elem, F (3, n,n,n))]``
    instead of point stamps."""
    source_arrays: list = field(default_factory=list)
    snapshot_field: str = "displacement"
    # (G (P, 1), comp (P,)): one source per load entry -- a node and a component -- each with
    # its own row of the wavelet, so that a gradient reaches every entry of the load
    node_sources: tuple = None

    def _snapshot(self, state, recv, layouts):
        """The whole Earth's displacement or velocity (:meth:`GlobeSEM3D.whole_earth`)."""
        return self.eq.whole_earth(state, self.snapshot_field)

    def _build_source_patterns(self, n_global, device, dtype):
        ib = self.eq.mesh.ibool
        pats = [torch.zeros(n_global, dtype=dtype, device=device) for _ in range(3)]
        for e, F in self.source_arrays:
            for c in range(3):
                pats[c].index_add_(0, ib[e].reshape(-1), F[c].reshape(-1).to(device, dtype))
        return pats

    def _source_term(self, per_source, device, dtype):
        """One wavelet: the loads on their elements' nodes, as
        :class:`~sweep.sem.globe.solver.NodeLoad` terms the step adds to its force (three
        ``(n,)`` arrays multiplied by the wavelet each step took 0.12 of the 2 ms of an fp32
        step on SPECFEM's NEX = 32 mesh)."""
        if per_source:
            return super()._source_term(per_source, device, dtype)
        ib = self.eq.mesh.ibool
        idx = torch.cat([ib[e].reshape(-1) for e, _ in self.source_arrays]).to(device)
        return [NodeLoad(idx, torch.cat([F[c].reshape(-1) for _, F in self.source_arrays])
                         .to(device, dtype)) for c in range(3)], None

    def _build_per_source_patterns(self, device, dtype):
        if self.node_sources is not None:
            G, comp = self.node_sources
            return G.to(device), [(comp == c).to(device, dtype)[:, None] for c in range(3)]
        ib = self.eq.mesh.ibool
        G = torch.stack([ib[e].reshape(-1) for e, _ in self.source_arrays]).to(device)
        W = [torch.stack([F[c].reshape(-1) for _, F in self.source_arrays]).to(device, dtype)
             for c in range(3)]
        return G, W


# The EagerOptions simulate(impl='eager') runs with when given none; None is
# EagerOptions()'s defaults, so the step is compiled, as on PropSEM and PropTorch.
# test/conftest.py sets an uncompiled one: compiling every test's step would cost
# the CPU CI hours.
_DEFAULT_EAGER_OPTIONS = None

# EagerOptions fields of PropTorch's stepper that the whole-Earth step has no use for
_FOREIGN_EAGER_OPTIONS = {
    "store_last_wavefield": "simulate returns the whole Earth's snapshots through snapshot_times=",
    "cpml_strips": "the whole Earth has no C-PML",
    "steps_per_call": "simulate compiles one step a call",
    "compile_cpp_wrapper": "simulate compiles its step without it",
    "compile_combo_kernels": "simulate compiles its step without it",
}


def _resolve_eager_options(eager_options, checkpoint_chunk, device):
    """``eager_options`` (an ``EagerOptions`` or its dict, ``None`` its defaults) as the
    ``EagerOptions`` to run with; options the step would ignore are refused."""
    from ...propagator.options import EAGER_DEFAULTS, EagerOptions, options_to_dict
    if eager_options is None:
        return dataclasses.replace(_DEFAULT_EAGER_OPTIONS or EagerOptions())
    opts = EagerOptions(**options_to_dict(eager_options))
    for name, why in _FOREIGN_EAGER_OPTIONS.items():
        if getattr(opts, name) != getattr(EAGER_DEFAULTS, name):
            raise NotImplementedError(f"EagerOptions({name}=...) is PropTorch's: {why}.")
    if (opts.use_compile and checkpoint_chunk and torch.device(device).type == "cuda"
            and opts.compile_mode in ("reduce-overhead", "max-autotune")):
        raise ValueError(
            f"EagerOptions(compile_mode={opts.compile_mode!r}) replays the compiled step as "
            "CUDA graphs that reuse their output buffers, which checkpoint_chunk needs kept: "
            "use compile_mode='default' or 'max-autotune-no-cudagraphs'.")
    return opts


@dataclass
class GlobeRecord:
    """Seismograms of one simulation: ``data[r, k]`` = (North, East, up) displacement
    (m) of station ``r`` at ``time[k]`` (s, relative to the CMT origin)."""
    time: np.ndarray
    data: np.ndarray
    stations: list
    t0: float
    seis: torch.Tensor = None         # data as a tensor, differentiable
    info: dict = field(default_factory=dict)
    # simulate(illumination=...): this call's source illumination S = sum_t |u_tt|^2 on the
    # build mesh's nodes, (n,) float64, float32 on MPS (sweep.sem.globe.illumination); None when off
    illumination: torch.Tensor = None


def _refuse_on_parts(eq, stations, grad_on):
    """Refuse what the decomposed run (``devices=``) does not have: a RadialGravity, and the
    gradients it would drop."""
    if eq.gravity is not None and eq.gravity.solid_g.dim() == 5:
        raise NotImplementedError("a RadialGravity or gravity='density' runs on one device")
    if not grad_on:
        return
    from .cdriver import eager_only_tensors
    names = eager_only_tensors(eq)
    if isinstance(stations, StationParameters) and stations.offset.requires_grad:
        names.append("the stations' positions")
    if names:
        raise NotImplementedError(f"gradients with respect to {', '.join(names)} run on one device")


def _world_size():
    """The number of ``torch.distributed`` ranks (``devices='dist'``)."""
    import torch.distributed as dist
    if not (dist.is_available() and dist.is_initialized()):
        raise RuntimeError("devices='dist' needs torch.distributed initialised (a script "
                           "started by torchrun)")
    return dist.get_world_size()


class GlobeProp:
    """The whole-Earth solver on one equation, built once and called per run::

        prop = GlobeProp(eq, dt=dt, impl="c")
        rec = prop(cmts, stations, nt=nt)             # a GlobeRecord

    The arguments are :func:`simulate`'s, split between what belongs to the solver (here:
    ``dt``, ``impl``, ``source_jacobian``, ``extrapolate``, ``eager_options``,
    ``checkpoint_chunk``, ``checkpoint_storage``, ``devices``, ``gradient_every``) and what belongs to a run (the call: the sources, the
    stations, ``nt``, ``sources_located``, ``receivers_located``, ``snapshot_times``,
    ``snapshot_field``, ``illumination``). ``impl=None`` takes the CUDA kernels for an fp32 equation on a CUDA
    device and a run without snapshots, eager otherwise.

    The stations' elements and interpolation weights and the sources' loads depend on the
    mesh alone and are kept from one call to the next while the stations (the sources) are
    the same. ``prop(..., eq=other)`` runs another equation on the same mesh -- the next
    model of an inversion -- with them."""

    def __init__(self, eq: GlobeSEM3D, *, dt: float, impl: str | None = None,
                 source_jacobian: str = "exact", extrapolate: float = 1.1, eager_options=None,
                 checkpoint_chunk=None, devices=None, gradient_every=1,
                 checkpoint_storage: str = "device"):
        from .cdriver import check_gradient_every
        if impl not in (None, "eager", "c"):
            raise ValueError(f"impl must be 'eager', 'c' or None, not {impl!r}")
        if isinstance(devices, str) and devices != "dist":
            raise ValueError(f"devices must be a list of devices or 'dist', not {devices!r}")
        self.eq, self.dt, self.impl = eq, float(dt), impl
        self.source_jacobian, self.extrapolate = source_jacobian, extrapolate
        self.eager_options, self.checkpoint_chunk, self.devices = eager_options, checkpoint_chunk, devices
        self.gradient_every = check_gradient_every(gradient_every)
        many = isinstance(devices, str) or (devices is not None and len(devices) > 1)
        if self.gradient_every != 1 and impl == "eager" and many:
            raise ValueError("gradient_every > 1 with impl='eager' runs on one device (the full "
                             "tape); the decomposed run has it with impl='c'")
        if checkpoint_storage not in ("device", "host"):
            raise ValueError(f"checkpoint_storage must be 'device' or 'host', not {checkpoint_storage!r}")
        if checkpoint_storage != "device" and impl == "eager":
            raise ValueError("checkpoint_storage='host' needs impl='c'")
        self.checkpoint_storage = checkpoint_storage
        self._sources = self._receivers = None         # (key, located, value) of the last call

    def _same_mesh(self, mesh):
        mine = self.eq.mesh
        return (mesh.ibool.shape == mine.ibool.shape
                and torch.equal(mesh.ibool.to(mine.ibool.device), mine.ibool)
                and torch.equal(mesh.x_e.to(mine.x_e), mine.x_e))

    def _source_arrays(self, cmts, located, mesh):
        if any(isinstance(c, _PARAMETERS) for c in cmts):
            # these loads carry autograd back to the sources' tensors: made anew each call
            arrays, info = [], []
            for k, c in enumerate(cmts):
                at = None if located is None else located[k]
                if isinstance(c, ForceParameters):
                    e, F, inf = force_parameters_source_array(mesh, c, located=at)
                else:
                    e, F, inf = cmt_parameters_source_array(mesh, c, jacobian=self.source_jacobian,
                                                            located=at)
                arrays.append((e, F))
                info.append(inf)
            return arrays, info
        key = tuple(repr(c) for c in cmts)
        if self._sources is None or self._sources[0] != key or self._sources[1] is not located:
            arrays, info = [], []
            for k, c in enumerate(cmts):
                at = None if located is None else located[k]
                if isinstance(c, ForceSolution):
                    e, F, inf = force_source_array(self.eq.mesh, c, located=at)
                else:
                    e, F, inf = cmt_source_array(self.eq.mesh, c, jacobian=self.source_jacobian,
                                                 located=at)
                arrays.append((e, F))
                info.append(inf)
            self._sources = (key, located, (arrays, info))
        return self._sources[2]

    def _station_receivers(self, stations, located, mesh):
        if isinstance(stations, StationParameters):
            return station_parameters_receivers(mesh, stations, extrapolate=self.extrapolate,
                                                located=located)
        key = tuple((s.latitude, s.longitude, s.elevation, s.burial) for s in stations)
        if self._receivers is None or self._receivers[0] != key or self._receivers[1] is not located:
            self._receivers = (key, located, station_receivers(
                self.eq.mesh, stations, extrapolate=self.extrapolate, located=located))
        return self._receivers[2]

    def __call__(self, cmts, stations, *, nt: int, sources_located=None, receivers_located=None,
                 snapshot_times=None, snapshot_field=None, illumination=None,
                 time_functions=None, eq: GlobeSEM3D | None = None):
        """Run ``nt`` steps from rest and return the :class:`GlobeRecord` (with
        ``snapshot_times`` also the snapshots), as :func:`simulate`."""
        if snapshot_field is not None and snapshot_times is None:
            raise ValueError("snapshot_field needs snapshot_times")
        illum = None
        if illumination is True:
            illum = GlobeIllumination()
        elif illumination:
            if not isinstance(illumination, GlobeIllumination):
                raise TypeError("illumination must be True or a GlobeIllumination, not "
                                f"{type(illumination).__name__}")
            illum = illumination
        if snapshot_field not in (None, "displacement", "velocity"):
            raise ValueError(f"snapshot_field must be 'displacement' or 'velocity', not {snapshot_field!r}")
        if eq is None:
            eq = self.eq
        elif eq is not self.eq and not self._same_mesh(eq.mesh):
            raise ValueError("eq= must be an equation on the mesh this GlobeProp was built on "
                             "(the same elements, node numbers and node positions)")
        dt, devices, gradient_every = self.dt, self.devices, self.gradient_every
        checkpoint_storage = self.checkpoint_storage
        eager_options, checkpoint_chunk = self.eager_options, self.checkpoint_chunk
        ref = eq.mass
        impl = self.impl
        if impl is None:
            impl = ("c" if ref.device.type == "cuda" and ref.dtype == torch.float32
                    and snapshot_times is None and eager_options is None else "eager")
        if gradient_every != 1 and impl == "eager" and (isinstance(devices, str)
                                                        or (devices is not None and len(devices) > 1)):
            raise ValueError("gradient_every > 1 with impl='eager' runs on one device (the full "
                             "tape); the decomposed run has it with impl='c'")
        if checkpoint_storage != "device" and impl != "c":
            raise ValueError("checkpoint_storage='host' needs impl='c'")
        ranks = isinstance(devices, str)
        many = ranks or (devices is not None and len(devices) > 1)
        grad_on = torch.is_grad_enabled()
        # nodes that carry a gradient move the points' local coordinates too
        moving = grad_on and eq.mesh.x_e.requires_grad
        params = moving or any(isinstance(c, _PARAMETERS) for c in cmts)
        if moving and not isinstance(stations, StationParameters):
            stations = StationParameters(stations, requires_grad=False)
        load_grad = False
        if params:
            solutions = [c.cmt if isinstance(c, CMTParameters) else
                         c.solution if isinstance(c, ForceParameters) else c for c in cmts]
            if len({isinstance(c, ForceSolution) for c in solutions}) > 1:
                raise ValueError("CMTParameters run with CMT sources, not with point forces")
            cmts = [c if isinstance(c, _PARAMETERS) else
                    (ForceParameters if isinstance(c, ForceSolution) else CMTParameters)(
                        c, requires_grad=False) for c in cmts]
            load_grad = grad_on and (moving or any(c.needs_load_gradient() for c in cmts))
            if grad_on and any(c.needs_gradient() for c in cmts):
                if many:
                    raise NotImplementedError("gradients with respect to a source's parameters (CMTParameters, "
                                              "ForceParameters) run on one device")
                if impl != "eager" and len(cmts) > 1 and any(
                        c.time_shift.requires_grad or c.half_duration.requires_grad
                        for c in cmts if isinstance(c, CMTParameters)):
                    raise NotImplementedError(
                        "impl='c' runs one time function for all the sources: its gradient is their "
                        "sum, not each source's; differentiate the time function of one source at a "
                        "time, or use impl='eager'")
            t0, hdur, tshift = source_timing(solutions, dt)
        else:
            t0, hdur, tshift = source_timing(cmts, dt)
        if many:
            _refuse_on_parts(eq, stations, grad_on)
        arrays, src_info = self._source_arrays(cmts, sources_located, eq.mesh if moving else self.eq.mesh)
        stamps, nez, rec_info = self._station_receivers(stations, receivers_located,
                                                        eq.mesh if moving else self.eq.mesh)
        if isinstance(stations, StationParameters):
            stations = stations.stations
        if time_functions is not None:
            time_functions = torch.as_tensor(time_functions)
            if tuple(time_functions.shape) not in ((nt,), (len(cmts), nt)):
                raise ValueError(f"time_functions must be ({nt},) or ({len(cmts)}, {nt}), "
                                 f"not {tuple(time_functions.shape)}")
            if impl != "eager" and time_functions.dim() == 2 and len(cmts) > 1:
                raise NotImplementedError("impl='c' runs one time function for all the sources: give "
                                          "time_functions (nt,), or use impl='eager'")
            if grad_on and many and time_functions.requires_grad:
                raise NotImplementedError("a gradient of time_functions runs on one device")
            time_functions = (time_functions.to(ref.dtype).to(ref.device)
                              .expand(len(cmts), nt))
        t = np.arange(nt) * dt - t0
        node_sources = None
        if params:
            ts_ref = min(c.time_shift for c in solutions)
            # cast, then move: backward leaves the device in its own dtype (MPS has no float64)
            rows = ([(cmt_parameters_wavelet(c, t, ts_ref, dt) if isinstance(c, CMTParameters) else
                      torch.as_tensor(source_time_function(c.solution, t - ts, h)))
                     .to(ref.dtype).to(ref.device) for c, ts, h in zip(cmts, tshift, hdur)]
                    if time_functions is None else list(time_functions))
            stf = np.stack([r.detach().cpu().numpy() for r in rows])
            if load_grad and impl == "eager":
                # one source per load entry (node, component), its wavelet row the entry times the
                # time function: the per-source wavelet gradient is then the adjoint field at the
                # source's nodes, and autograd carries it on to the moment and the position
                ib, G, comp, W = eq.mesh.ibool, [], [], []
                for (e, F), w in zip(arrays, rows):
                    idx = ib[e].reshape(-1).to(ref.device)
                    m = idx.numel()
                    G.append(idx.repeat(3))
                    comp.append(torch.arange(3, device=ref.device).repeat_interleave(m))
                    W.append(F.reshape(3 * m, 1).to(ref.device, ref.dtype) * w[None, :])
                node_sources = (torch.cat(G)[:, None], torch.cat(comp))
                wavelet = torch.cat(W)
            else:
                wavelet = rows[0] if len(rows) == 1 else torch.stack(rows)
            grad_arrays = arrays
            arrays = [(e, F.detach()) for e, F in arrays]
        elif time_functions is not None:
            stf = time_functions.detach().cpu().numpy()
            wavelet = time_functions[0] if len(cmts) == 1 else time_functions
        else:
            stf = np.stack([source_time_function(c, t - ts, h) for c, ts, h in zip(cmts, tshift, hdur)])
            wavelet = torch.as_tensor(stf[0] if len(cmts) == 1 else stf, dtype=ref.dtype,
                                      device=ref.device)
        n_src = len(cmts) if node_sources is None else int(node_sources[1].numel())
        prop = _GlobePropagator(eq=eq, dt=dt, nt=nt, sources=list(range(n_src)),
                                receivers=stamps, source_kinds=["array"] * n_src,
                                source_payloads=[None] * n_src,
                                receiver_type=["u_x", "u_y", "u_z"], source_arrays=arrays,
                                snapshot_field=snapshot_field or "displacement",
                                node_sources=node_sources)
        snaps = None
        if impl == "c":
            from .cdriver import refuse_eager_only, run_globe_c
            refuse_eager_only(eq, stamps)
            if snapshot_times is not None:
                raise ValueError("snapshot_times needs impl='eager'")
            if eager_options is not None:
                raise ValueError("eager_options can only be used with impl='eager'")
            if len(cmts) > 1 and not np.allclose(stf, stf[0]):
                raise NotImplementedError("impl='c' takes one source time function; these sources "
                                          "have different ones")
            if load_grad:
                # the patterns from the loads that carry autograd (the kernels return their
                # gradient, which the scatter takes back to each load's entries)
                ib = eq.mesh.ibool
                pats = [sum(torch.zeros(eq.mesh.n_global, dtype=ref.dtype, device=ref.device)
                            .index_add(0, ib[e].reshape(-1).to(ref.device),
                                       F[c].reshape(-1).to(ref.device, ref.dtype))
                            for e, F in grad_arrays) for c in range(3)]
            else:
                pats = prop._build_source_patterns(eq.mesh.n_global, ref.device, ref.dtype)
            w1 = wavelet if wavelet.dim() == 1 else wavelet[0]
            if many:
                from .dd import column_parts, run_dd, run_dd_ranks
                kw = dict(checkpoint_chunk=checkpoint_chunk, impl="c", patterns=pats,
                          gradient_every=gradient_every, illumination=illum,
                          checkpoint_storage=checkpoint_storage)
                if ranks:
                    ps, pf = column_parts(eq, _world_size())
                    seis = run_dd_ranks(eq, ps, pf, arrays, stamps, w1, dt, nt, **kw)
                else:
                    ps, pf = column_parts(eq, len(devices))
                    seis = run_dd(eq, devices, ps, pf, arrays, stamps, w1, dt, nt, **kw)
                seis = seis.to(ref.device)
            else:
                sx, sy, sz = run_globe_c(eq, stamps, pats, w1, dt, ckpt=checkpoint_chunk,
                                         grad_every=gradient_every, illumination=illum,
                                         checkpoint_storage=checkpoint_storage)
                seis = torch.stack([sx, sy, sz], -1).transpose(0, 1)          # (nt, nrec, 3)
        elif impl == "eager" and many:
            from .dd import column_parts, rank_device, run_dd, run_dd_ranks
            if snapshot_times is not None:
                raise ValueError("snapshot_times needs one device")
            if ranks:
                world = _world_size()
                opts = _resolve_eager_options(eager_options, checkpoint_chunk, rank_device())
                ps, pf = column_parts(eq, world)
                seis = run_dd_ranks(eq, ps, pf, arrays, stamps, wavelet, dt, nt,
                                    compile_options=opts if opts.use_compile else None,
                                    checkpoint_chunk=checkpoint_chunk, illumination=illum)
            else:
                opts = _resolve_eager_options(eager_options, checkpoint_chunk, devices[0])
                ps, pf = column_parts(eq, len(devices))
                seis = run_dd(eq, devices, ps, pf, arrays, stamps, wavelet, dt, nt,
                              compile_options=opts if opts.use_compile else None,
                              checkpoint_chunk=checkpoint_chunk, illumination=illum)
            seis = seis.to(ref.device)
        elif impl == "eager":
            opts = _resolve_eager_options(eager_options, checkpoint_chunk, wavelet.device)
            if illum is not None and checkpoint_chunk:
                raise ValueError("illumination with impl='eager' on one device accumulates in the "
                                 "step's hook, which checkpoint_chunk does not run: use "
                                 "checkpoint_chunk=None, impl='c' or devices=")
            sinks = EagerSinks() if illum is not None else None
            out = prop.forward(wavelet, compile_options=opts if opts.use_compile else None,
                               checkpoint_chunk=checkpoint_chunk, snapshot_times=snapshot_times,
                               illumination=sinks, gradient_every=gradient_every)
            seis, snaps = (out if snapshot_times is not None else (out, None))
            if illum is not None:
                illum.add_solid(eq, sinks.source())
        else:
            raise ValueError(f"impl must be 'eager' or 'c', not {impl!r}")
        nez_t = (nez.to(seis.dtype).to(seis.device) if torch.is_tensor(nez) else
                 torch.as_tensor(nez, dtype=seis.dtype, device=seis.device))
        seis_nez = torch.einsum("rij,trj->rti", nez_t, seis)              # (nrec, nt, 3)
        data = seis_nez.detach().cpu().double().numpy()
        record = GlobeRecord(time=(np.arange(nt) + 1) * dt - t0, data=data, stations=list(stations),
                             t0=t0, seis=seis_nez,
                             info={"sources": src_info, "receivers": rec_info, "hdur": hdur},
                             illumination=None if illum is None else illum.last)
        return (record, snaps) if snapshot_times is not None else record


def simulate(eq: GlobeSEM3D, cmts, stations, *, dt: float, nt: int, impl: str = "eager",
             source_jacobian: str = "exact", extrapolate: float = 1.1, receivers_located=None,
             sources_located=None,
             eager_options=None, checkpoint_chunk=None, snapshot_times=None, snapshot_field=None,
             devices=None, gradient_every=1, illumination=None, checkpoint_storage="device",
             time_functions=None):
    """Run ``nt`` steps of ``dt`` from rest with the sources ``cmts`` (CMT solutions, or
    point forces, :class:`~sweep.sem.globe.sources.ForceSolution`) and record at
    ``stations``. The run starts at ``-t0`` (SPECFEM's ``t0``, see
    :func:`~sweep.sem.globe.sources.source_timing`); step ``n`` applies the time
    functions at ``n dt - t0`` and records the displacement at ``(n + 1) dt - t0``, so
    ``record.data[:, k]`` is SPECFEM's sample ``k + 1``.

    ``impl``: ``"eager"`` (PyTorch, any dtype and device) or ``"c"`` (the CUDA kernels,
    fp32, checkpointed every ``checkpoint_chunk`` steps; one source time function).
    Both are differentiable: ``record.seis`` is the ``(nrec, nt, 3)`` North/East/up
    tensor, with the graph back to the equation's tensors.

    ``eager_options`` (``impl='eager'`` only): an ``EagerOptions`` (or its dict), as
    ``PropSEM(eager_options=...)``; ``None`` takes its defaults, so the step runs
    compiled by :func:`torch.compile` (the first call on a mesh pays the compilation,
    cached on disk for later runs); ``EagerOptions(use_compile=False)`` runs it as it is.

    ``sources_located``: per source ``(elem, (ξ, η, γ))`` on ``eq.mesh`` (the solid mesh) to use
    instead of locating it -- a source on a layer boundary belongs to either side (SPECFEM's
    choice: :func:`~sweep.sem.globe.specfem.specfem_locate`); ``receivers_located`` the same for
    the stations, as ``(elems, locs)``.

    ``cmts`` may hold :class:`~sweep.sem.globe.sources.CMTParameters` (with CMT solutions, not
    with point forces): ``record.seis`` is then differentiable in their moment, time shift,
    half duration and offset as well, on one device. A gradient of the moment or the offset
    runs the eager step with one source per entry of each source's load (``3 n³``, a wavelet
    row each), whose per-source wavelet gradient is the adjoint field at the source's nodes;
    ``impl='c'`` returns the gradient of the load patterns instead (one more pass over the
    nodes a step); it runs one time function, so with several sources it refuses a gradient
    of their time shifts or half durations.

    :class:`~sweep.sem.globe.sources.ForceParameters` is the same for a point force, and
    ``stations`` may be a :class:`~sweep.sem.globe.sources.StationParameters`, whose positions
    (eager, one device) and sensor azimuths (every path) are then differentiable.
    ``time_functions``: ``(nt,)`` or ``(nsrc, nt)``, each source's time function at the steps
    ``n dt - t0`` in place of its own, differentiable (``impl='c'``: one for all).

    What else has a gradient is a tensor of the equation: the model, ``Q``
    (:func:`~sweep.sem.globe.attenuation.q_attenuation`), the ocean's water, and on the eager
    path alone gravity (:class:`~sweep.sem.globe.gravity.RadialGravity`), ``rotation`` and the
    mesh's nodes (:meth:`~sweep.sem.mesh.hexn.HexMesh.with_nodes`), which ``impl='c'`` refuses.

    ``devices``: the Earth cut into lateral column parts
    (:mod:`~sweep.sem.globe.dd`), with the records and the gradients as on one device.
    A list of devices steps one part on each from this process (one thread launches
    every part's work: it buys memory, and speed only where the steps keep the devices
    busy); ``"dist"``, in a script started by ``torchrun`` with ``torch.distributed``
    initialised, steps one part per rank -- on its current CUDA device under NCCL, on the
    CPU under gloo -- and every rank gets the whole record and, after a backward of a loss
    of it on every rank, the whole gradient (eager on CUDA, a forward without a gradient
    and a ``checkpoint_chunk`` gradient replay each rank's chunks of steps as CUDA graphs).
    ``None`` (or one device) runs where ``eq`` is.

    ``gradient_every``: the gradients' time integrals -- every parameter's but the source
    time function's -- are sampled every ``gradient_every`` steps of the adjoint run (the
    steps ``k % gradient_every == 0`` of the whole run, each weighted by
    ``gradient_every``), SPECFEM3D_GLOBE's ``NTSTEP_BETWEEN_COMPUTE_KERNELS``: the adjoint
    fields still step every step, only the gradient's accumulation runs less often. The
    integrand (a strain times an adjoint strain) has the band of the data squared, so a few
    samples per shortest period lose nothing; ``1`` (the default) samples every step and is
    the plain run. ``impl='c'``: the imaging kernels run on the sampled steps only (one
    device or decomposed). ``impl='eager'`` (one device, the full tape): the step reads the
    model through tensors that carry its value and ``gradient_every`` times its gradient on
    the sampled steps, and no gradient on the others, so autograd integrates the same sum
    (:meth:`~sweep.sem.propagator.SEMPropagator.forward`).

    ``snapshot_times`` (``impl='eager'``, one device): the steps ``n`` after which to
    snapshot the whole Earth, at time ``(n + 1) dt - t0``; ``snapshot_field``
    ``"displacement"`` (the default) or ``"velocity"``, at the nodes of the mesh ``eq`` was
    built on (:meth:`GlobeSEM3D.whole_earth`: the outer core's from its potential).

    ``illumination``: ``True``, or a :class:`~sweep.sem.globe.illumination.GlobeIllumination`
    to sum several calls into, accumulates the source illumination ``S = sum_t |u_tt|^2``
    (Shin et al.'s pseudo-Hessian diagonal, SPECFEM's ``Hessian1``) as the forward steps,
    on every path -- eager, ``impl='c'``, decomposed -- without touching the records or the
    gradients; ``record.illumination`` is this call's ``S`` on the build mesh's nodes,
    ``(n,)`` float64, float32 on MPS (zero in the outer core). Eager on one device it needs the step's hook,
    so no ``checkpoint_chunk``. See :mod:`sweep.sem.globe.illumination`.

    ``checkpoint_storage`` (``impl='c'``): ``"device"`` (the default) keeps the
    checkpoints of the gradient's chunks on the GPU, ``"host"`` in pinned host memory --
    the same checkpoints bit for bit, the GPU then holding only one chunk's tape (about half
    the backward's memory at the default ``checkpoint_chunk``; a shorter chunk moves more
    of it to the host). Each checkpoint is copied out once in the forward and back once
    in the backward, ordered with the steps on their stream.

    One call of a :class:`GlobeProp`, which keeps the stations' and the sources' set-up for
    further runs. Returns a :class:`GlobeRecord`, and with ``snapshot_times`` also the snapshots
    ``(nsnap, 3, n)``.
    """
    prop = GlobeProp(eq, dt=dt, impl=impl, source_jacobian=source_jacobian, extrapolate=extrapolate,
                     eager_options=eager_options, checkpoint_chunk=checkpoint_chunk, devices=devices,
                     gradient_every=gradient_every, checkpoint_storage=checkpoint_storage)
    return prop(cmts, stations, nt=nt, sources_located=sources_located,
                receivers_located=receivers_located, snapshot_times=snapshot_times,
                snapshot_field=snapshot_field, illumination=illumination,
                time_functions=time_functions)
