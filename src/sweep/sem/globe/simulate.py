"""Running a global simulation: CMT sources in, North/East/up displacement
seismograms out, on the time axis SPECFEM uses."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from ..propagator import SEMPropagator
from .solver import GlobeSEM3D
from .sources import (ForceSolution, cmt_source_array, force_source_array, source_time_function,
                      source_timing, station_receivers)


@dataclass
class _GlobePropagator(SEMPropagator):
    """:class:`SEMPropagator` with precomputed element loads ``[(elem, F (3, n,n,n))]``
    instead of point stamps."""
    source_arrays: list = field(default_factory=list)

    def _build_source_patterns(self, n_global, device, dtype):
        ib = self.eq.mesh.ibool
        pats = [torch.zeros(n_global, dtype=dtype, device=device) for _ in range(3)]
        for e, F in self.source_arrays:
            for c in range(3):
                pats[c].index_add_(0, ib[e].reshape(-1), F[c].reshape(-1).to(device, dtype))
        return pats

    def _build_per_source_patterns(self, device, dtype):
        ib = self.eq.mesh.ibool
        G = torch.stack([ib[e].reshape(-1) for e, _ in self.source_arrays]).to(device)
        W = [torch.stack([F[c].reshape(-1) for _, F in self.source_arrays]).to(device, dtype)
             for c in range(3)]
        return G, W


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


def simulate(eq: GlobeSEM3D, cmts, stations, *, dt: float, nt: int, impl: str = "eager",
             source_jacobian: str = "exact", extrapolate: float = 1.1, receivers_located=None,
             compile_options=None, checkpoint_chunk=None, snapshot_times=None):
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

    Returns a :class:`GlobeRecord` (and the solid snapshots ``(nsnap, 3, n_solid)`` with
    ``snapshot_times``, eager only).
    """
    t0, hdur, tshift = source_timing(cmts, dt)
    arrays, src_info = [], []
    for c in cmts:
        if isinstance(c, ForceSolution):
            e, F, inf = force_source_array(eq.mesh, c)
        else:
            e, F, inf = cmt_source_array(eq.mesh, c, jacobian=source_jacobian)
        arrays.append((e, F))
        src_info.append(inf)
    t = np.arange(nt) * dt - t0
    stf = np.stack([source_time_function(c, t - ts, h) for c, ts, h in zip(cmts, tshift, hdur)])
    ref = eq.mass
    wavelet = torch.as_tensor(stf[0] if len(cmts) == 1 else stf, dtype=ref.dtype,
                              device=ref.device)
    stamps, nez, rec_info = station_receivers(eq.mesh, stations, extrapolate=extrapolate,
                                              located=receivers_located)
    prop = _GlobePropagator(eq=eq, dt=dt, nt=nt, sources=list(range(len(cmts))),
                            receivers=stamps, source_kinds=["array"] * len(cmts),
                            source_payloads=[None] * len(cmts),
                            receiver_type=["u_x", "u_y", "u_z"], source_arrays=arrays)
    snaps = None
    if impl == "c":
        from .cdriver import run_globe_c
        if snapshot_times is not None:
            raise ValueError("snapshot_times needs impl='eager'")
        if len(cmts) > 1 and not np.allclose(stf, stf[0]):
            raise NotImplementedError("impl='c' takes one source time function; these sources "
                                      "have different ones")
        pats = prop._build_source_patterns(eq.mesh.n_global, ref.device, ref.dtype)
        w1 = wavelet if wavelet.dim() == 1 else wavelet[0]
        sx, sy, sz = run_globe_c(eq, stamps, pats, w1, dt, ckpt=checkpoint_chunk)
        seis = torch.stack([sx, sy, sz], -1).transpose(0, 1)          # (nt, nrec, 3)
    elif impl == "eager":
        out = prop.forward(wavelet, compile_options=compile_options,
                           checkpoint_chunk=checkpoint_chunk, snapshot_times=snapshot_times)
        seis, snaps = (out if snapshot_times is not None else (out, None))
    else:
        raise ValueError(f"impl must be 'eager' or 'c', not {impl!r}")
    nez_t = torch.as_tensor(nez, dtype=seis.dtype, device=seis.device)
    seis_nez = torch.einsum("rij,trj->rti", nez_t, seis)              # (nrec, nt, 3)
    data = seis_nez.detach().cpu().double().numpy()
    record = GlobeRecord(time=(np.arange(nt) + 1) * dt - t0, data=data, stations=list(stations),
                         t0=t0, seis=seis_nez,
                         info={"sources": src_info, "receivers": rec_info, "hdur": hdur})
    return (record, snaps) if snapshot_times is not None else record
