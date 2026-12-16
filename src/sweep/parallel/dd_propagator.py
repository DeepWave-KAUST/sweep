"""One-call domain-decomposed propagator (model-parallel, multi-GPU).

Wraps the per-step stepped driver + NCCL halo exchange (proven bitwise in
``test/dd_nccl_*.py``) behind a single object that behaves like the
single-domain ``PropTorch`` — same call signature, and the forward is
AUTOGRAD-TRANSPARENT, so a plain ``loss.backward()`` gives you the model
gradient (no manual adjoint). Callers never hand-slice the model, fill halos,
remap source/receiver coordinates, or drive the time loop:

    mesh = MeshTopology(py=1, px=world, shot_groups=1, world_size=world, rank=rank)
    prop = PropTorch(eq, shape=(nz, nx), dh=10., dt=dt, nt=nt, abcn=20,
                     source_type=["h1"], receiver_type=["h1"], dev=dev)
    ddp  = ModelParallel(prop, mesh)                   # decompose across the mesh
    vp   = vp_tile.requires_grad_()                    # this rank's model tile
    syn  = ddp(wavelet, sources_global, receivers_global, models=[vp])
    loss = 0.5 * (syn - obs_tile).pow(2).sum()
    loss.backward()                                    # -> vp.grad (this tile)
    full = ddp.gather_record(syn)                      # rank-0 assembled record

(For an arbitrary adjoint source instead of an L2 misfit, use
``syn.backward(gradient=adjoint_source_tile)``.)

What it does internally (x-cut decomposition, v1):
  * ``MeshTopology.local_extent`` -> this rank's tile shape / x-offset;
  * a ONE-TIME NCCL model-halo exchange fills each tile's cut-side pad with the
    true neighbour material, so the user supplies only its own tile (no global
    model needed) and never edge-replicates by hand;
  * ``partition_global_coords`` keeps only this tile's sources/receivers
    (shifted to tile-local; a zero-amplitude dummy keeps nsrc/nrec >= 1);
  * the equation family selects the exchange protocol — acoustic advances one
    full step then exchanges ``u_now`` (M wide); elastic uses the half-step
    protocol (phase-1 velocity, exchange v; phase-2 stress + tail, exchange s);
  * the backward replays boundary-saving reconstruction with the per-step
    lambda/recon halo exchanges and ``cut_face_mask`` set, then returns each
    tile's INTERIOR model gradient (cut-side pad gradients belong to the
    neighbour and are dropped — proven correct in test_dd_*_backward_two_tile).

v1 scope: x-cut (``py == 1``), acoustic2d/3d + elastic2d/3d, fixed acquisition
geometry per instance (capture once; later ``forward`` calls rebind models +
wavelet).  Free surface supported.  Boundary-saving storage/dtype are inherited
from the wrapped prop's memory config (``PropTorch(memory=BoundarySaving(
storage=..., storage_dtype=...))``) — e.g. int8 to shrink the boundary ring for
finer grids; defaults to gpu/fp32.
"""

from __future__ import annotations

import os
import warnings
import weakref
from typing import List

import numpy as np
import torch

from sweep.equations.slot_table import slot_table_of
from sweep.parallel.dd_spec import ACOUSTIC_DD, ELASTIC_DD, BORN_DD, VRZ_DD, VRZ_DD_TILED
from sweep.propagator._c import (_BufferLease, _canonical_to_cuda_record,
                                 _cuda_record_to_canonical)
from sweep.parallel._topology import MeshTopology
from sweep.parallel.mesh import shared_mesh
from sweep.parallel.routing import (
    gather_tile_records,
    partition_global_coords,
)
from sweep.propagator.options import BoundarySaving
from sweep.propagator._second_order import has_tangent, refuse_create_graph, refuse_forward_ad
from sweep.parallel.pml import dd_cut_face_mask
from sweep.propagator.torch import PropTorch, _device_type
from sweep.propagator._stepped import (
    SteppedBackwardRunner,
    SteppedBindingRunner,
)


def check_dd_admission(equation, layout, spec):
    """Refuse equations whose DECLARED capabilities cannot run ``spec``.

    Replaces the retired ``_DD_EQUATIONS`` class-name whitelist.  Two
    capabilities gate admission, both declared on ``cuda_layout``:

    * ``stepped`` -- the compiled forward/backward_bs honour it_begin/it_end.
      An equation without it would not raise; it would run the full record on
      every stepped call and return zeros.  Silently wrong beats unsupported,
      so this must be loud.
    * ``dd_backward_phases`` -- required only when ``spec`` drives numbered
      backward phases (the elastic physics split, the VRZ coupling exchange).
      An unphased compiled backward ignores ``step_phase`` -- again silent.
    """
    name = type(equation).__name__
    if not getattr(layout, "stepped", False):
        raise NotImplementedError(
            f"domain decomposition does not support {name}: its compiled "
            f"drivers do not declare the stepped it_begin/it_end range "
            f"(cuda_layout.stepped). Equations opt in by declaring "
            f"stepped=True once their forward and backward_bs honour "
            f"stepped segments -- joining the shared template drivers in "
            f"csrc/cuda/common provides exactly that.")
    bwd = spec.backward
    needs_phases = any(
        ph.step_phase is not None
        for ph in tuple(getattr(bwd, "prologue", ()) or ()) + tuple(bwd.phases))
    if needs_phases and not getattr(layout, "dd_backward_phases", False):
        raise NotImplementedError(
            f"domain decomposition does not support {name} yet: its schedule "
            f"({spec.name}) drives numbered backward phases which the "
            f"compiled backward does not declare "
            f"(cuda_layout.dd_backward_phases). For the 2-D AcousticVRZ this "
            f"is the coupling-exchange backward that only the 3-D sibling "
            f"implements.")


class _DDForward(torch.autograd.Function):
    """Differentiable bridge so a domain-decomposed forward composes with plain
    autograd — ``loss.backward()`` on a misfit of the returned record populates
    each model tensor's ``.grad``, identical to single-domain ``PropTorch``.

    forward runs the DD stepped forward (no autograd inside — gradients flow
    through the C++/NCCL stepped calls, not the tape); backward runs the DD
    adjoint (:meth:`ModelParallel._run_adjoint`) with the incoming record-gradient as
    the adjoint source. The ``.grad`` matches the SHAPE of the model you passed:

      * a per-tile model (``local_shape``) gets its tile's interior gradient —
        the canonical model-parallel case (each rank owns + optimises its tile);
      * a replicated global model (``global_shape``) gets a global-shaped grad
        with THIS rank's tile filled (``all_reduce`` across ranks to assemble
        the full gradient; only valid when the global model fits on each GPU).
    """

    @staticmethod
    def forward(ctx, ddp, wavelet, sources, receivers, *models):
        ctx.ddp = ddp
        ctx.shapes = [tuple(m.shape) for m in models]
        # autograd.Function.forward runs with grad DISABLED; the first call's
        # one-time _capture builds a transient prop graph and backward()s it to
        # grab the bp params, so re-enable grad around the call. The detached
        # models keep the DD forward itself off the tape (gradients flow through
        # _DDForward.backward, not autograd); the stepped loop has its own
        # no_grad. Without this, a first forward on the autograd path crashes
        # ("element 0 does not require grad").
        with torch.enable_grad():
            rec = ddp.forward(wavelet, sources, receivers,
                              models=[m.detach() for m in models])
        # The cotangent arrives in the canonical layout `rec` is in; backward has
        # to put it back into the raw one _run_adjoint documents. Which inverse
        # that is depends on the RAW ndim (3 = single-channel, 4 = multi-field),
        # read off the live buffer here rather than in backward because
        # _set_geometry may reallocate it in between.
        ctx.cuda_record_ndim = ddp.record.ndim
        # backward() reads the ring, last_two and geometry ddp keeps for its
        # LAST forward, so no forward may run before it does (see
        # ModelParallel._refuse_while_backward_pending). Taken after the inner
        # forward above, which must not see it.
        ctx.lease = _BufferLease()
        ddp._pending_lease = weakref.ref(ctx.lease)
        return rec.detach().clone()

    @staticmethod
    def jvp(ctx, *tangents):
        refuse_forward_ad("Domain decomposition (ModelParallel)",
                          "its compiled kernels propagate no tangent field")

    @staticmethod
    def backward(ctx, grad_record):
        refuse_create_graph("Domain decomposition (ModelParallel)",
                            "its backward is the compiled DD adjoint")
        ddp = ctx.ddp
        # _run_adjoint's contract is the raw CUDA layout and stays that way; the
        # conversion belongs at this boundary, mirroring _c.Wrapper.backward.
        grad_record = _canonical_to_cuda_record(grad_record, ctx.cuda_record_ndim)
        tile_grads = ddp._run_adjoint(grad_record.contiguous())
        out = []
        for shp, g in zip(ctx.shapes, tile_grads):
            if shp == ddp.global_shape:        # replicated global model
                full = g.new_zeros(shp)
                gt = g.reshape(ddp.local_shape)
                if ddp.ndim == 2:
                    full[:, ddp.x0:ddp.x0 + ddp.nxp] = gt
                else:
                    full[:, ddp.y0:ddp.y0 + ddp.nyp,
                         ddp.x0:ddp.x0 + ddp.nxp] = gt
                out.append(full)
            else:                              # per-tile model
                out.append(g.reshape(shp))
        # Released here, not with the graph: a caller who keeps the record
        # (or the loss) keeps this node -- and anything left on ctx -- alive.
        del ctx.lease
        # grads align to (ddp, wavelet, sources, receivers, *models)
        return (None, None, None, None) + tuple(out)


class ModelParallel:
    """Run a single-domain :class:`PropTorch` decomposed across GPUs (model
    parallel / domain decomposition) — a strategy wrapper in the spirit of
    ``torch.nn.parallel.DistributedDataParallel``::

        prop = PropTorch(eq, shape=(nz, nx), dh=dh, dt=dt, nt=nt, abcn=abcn, ...)
        ddp  = ModelParallel(prop, mesh)        # mesh = MeshTopology(py, px, ...)
        syn  = ddp(wavelet, sources, receivers, models=[vp])   # same call as prop
        loss = 0.5 * (syn - obs).pow(2).sum(); loss.backward()  # autograd-transparent

    ``prop`` specifies the GLOBAL problem (equation, grid spacing, nt, abcn,
    spatial order, source/receiver types, free surface, PML, B) — the propagator
    you would build to run on one GPU if the model fit.  ``ModelParallel`` reads
    that spec and builds per-tile solvers with cut-aware padding internally: a
    model-parallel grid cannot reuse one global prop's symmetric pad, so ``prop``
    is a config carrier, not the compute object (constructing it is cheap — the
    big buffers are allocated lazily at forward, which only the per-tile solvers
    do).  ``mesh`` is the :class:`MeshTopology` (x-cut ``py=1``; 3-D may add a
    y-cut ``py>1`` — see :func:`sweep.parallel.balanced_grid`).

    ``halo`` is the transport of the per-step halo strips: ``"nccl"``
    (default) or ``"ipc"`` (CUDA peer-to-peer through torch symmetric memory,
    single node; see :mod:`sweep.parallel.fast_halo`).  Same values either way.

    ``overlap`` (default True) lets the acoustic / VRZ forward run each step's
    halo exchange on a comm stream while the interior computes, where the cut
    geometry allows it.  ``overlap=False`` takes the serial step-then-exchange
    loop instead: bit-identical, the reference the overlapped loop is
    validated against, and a production escape hatch.  It used to be
    ``SWEEP_DD_DISABLE_OVERLAP=1`` in the environment; a set one is refused."""

    def __new__(cls, prop=None, mesh=None, *args, **kwargs):
        # An eager propagator is decomposed by sweep.parallel.eager_dd: tiles
        # of the eager rollout with a differentiable halo exchange, no stepped
        # kernels.  Same call, another class (its __init__ takes the eager
        # keywords: exchange_steps=, halo=; overlap= is the stepped drivers').
        from sweep.parallel.eager_dd import _is_eager
        if prop is not None and _is_eager(prop):
            from sweep.parallel.eager_dd import EagerModelParallel
            return EagerModelParallel(prop, mesh, *args, **kwargs)
        return super().__new__(cls)

    def __init__(self, prop, mesh: MeshTopology, *, halo: str = "nccl",
                 overlap: bool = True, balance: bool = False) -> None:
        if balance is not False:
            raise NotImplementedError(
                "balance= is the eager tiles' switch (impl='eager'): the stepped drivers split "
                "the axes uniformly (MeshTopology.local_extent). Leave it unset.")
        # How the halo strips travel between tiles each step. ``"nccl"``:
        # torch.distributed batch_isend_irecv on the tile group (any backend,
        # any number of nodes). ``"ipc"``: CUDA peer-to-peer through torch
        # symmetric memory -- the sender writes straight into the neighbour's
        # receive buffer and signals it on the stream, no torch.distributed
        # call per step; bit-identical, single-node CUDA tile groups only, and
        # it refuses (rather than falls back) where it cannot run. Checked here
        # so a typo fails at construction, and again across the tile group when
        # the first exchanger set is built (every rank must pass the same value).
        from sweep.parallel.fast_halo import check_transport_name
        self.halo = check_transport_name(halo)
        # A switch between two schedules belongs in the config, where it is
        # recorded with the run and a misspelling is refused; a set variable
        # must not go unnoticed either.
        if "SWEEP_DD_DISABLE_OVERLAP" in os.environ:
            raise ValueError(
                "SWEEP_DD_DISABLE_OVERLAP is no longer read: the serial step-then-exchange "
                "forward is ModelParallel(prop, mesh, overlap=False). Unset it.")
        if not isinstance(overlap, bool):
            raise TypeError(f"overlap must be True or False, got {overlap!r}")
        self.overlap = overlap
        # Read the global-problem spec off the single-domain propagator.
        # dh/dt are stored as buffer tensors (dh per-axis); recover plain Python
        # for the per-tile prop (scalar dh when the spacing is uniform).
        equation = prop.equation
        global_shape = prop._shape_phys
        if torch.is_tensor(prop.dh):
            _dh = prop.dh.flatten().tolist()
            dh = _dh[0] if len(set(_dh)) == 1 else _dh
        else:
            dh = prop.dh
        dt = float(prop.dt) if torch.is_tensor(prop.dt) else prop.dt
        nt, abcn, B = prop.nt, prop.abcn, prop.B
        spatial_order = prop.equation.so
        source_type, receiver_type = prop.source_type, prop.receiver_type
        free_surface, pml_type = prop.free_surface, prop.pml_type
        # ``prop.free_surface`` is only a bool.  It used to BE the whole boundary
        # spec ("is the top face free?"), but with dev's per-edge free surface it
        # is merely ``any(fs_faces)``, so passing it down would silently turn a
        # bottom/left/right free surface into a TOP one on every tile -- wrong
        # PML layout, wrong C-side fs bitmask, wrong image mirror, and a wrong
        # ``ztop`` in this file's own slicing.  Per-edge free surfaces are not
        # supported under domain decomposition (a cut face must never carry a
        # free surface), so refuse rather than degrade the physics silently.
        _fs_faces = getattr(prop, "fs_faces", None)
        if _fs_faces is not None:
            from sweep.equations._edges import edge_names, is_top_only_or_none
            if not is_top_only_or_none(tuple(_fs_faces)):
                _free = [n for n, on in zip(edge_names(prop.ndim), _fs_faces) if on]
                raise NotImplementedError(
                    "domain decomposition does not support a per-edge free "
                    f"surface; got free faces {_free}. Only a top free surface "
                    "(or none) can be decomposed -- any other face would have to "
                    "be reconciled against the tile cut faces."
                )
        # ``topography=`` is not part of the tile spec below, so a model with a
        # surface used to be decomposed as a flat-top problem, silently.
        # Carrying it across would not help: DD's only gradient path is
        # boundary saving, and boundary saving under a per-column surface gives
        # a wrong gradient -- the single-card path refuses that pair at run time
        # (_guard_boundary_saving_topography), but tiles built without a surface
        # never reach that guard.
        if getattr(prop, "topography", None) is not None:
            raise NotImplementedError(
                "domain decomposition does not support topography=: the tiles "
                "would be built with a flat top, and boundary saving (DD's only "
                "gradient path) gives a wrong gradient under a per-column "
                "surface. Run the model on one card with memory=Full() or "
                "memory=Ckpt(...) instead.")
        dev = prop.dev
        model_parallel = mesh
        # Boundary-saving storage/dtype are inherited from the wrapped prop's
        # memory config (set the normal way via
        # ``PropTorch(memory=BoundarySaving(...))``), so
        # compressing (fp16/bf16/int8) or offloading the DD boundary ring to fit
        # finer grids is a first-class API choice. Defaults (gpu/fp32) reproduce
        # the original v1 behaviour.
        # DD reconstructs the forward wavefield from saved boundaries; there is
        # no decomposed full-storage or checkpoint backward, and
        # eq_driver.cuh's "domain-decomposed backward (cut_face_mask) is
        # boundary-saving only" says so from the other side. Until now the
        # request was SILENTLY REPLACED: nothing below reads 'enabled' or
        # 'use_ckpt', and _tile_memory_strategy returns BoundarySaving
        # unconditionally, so a caller who asked for Full() got reconstruction
        # and a gradient 1.6e-07 away from the one they thought they were
        # computing -- and the C-side check never fired, because Python had
        # already swapped the strategy out from under it. Refuse the same way
        # check_dd_admission refuses an equation: silently wrong is worse than
        # unsupported.
        _strategy = getattr(prop, "memory_strategy", "boundary")
        if _strategy != "boundary":
            raise NotImplementedError(
                f"domain decomposition needs boundary saving, but the wrapped "
                f"propagator's gradient-memory strategy is {_strategy!r}. DD "
                f"reconstructs each tile's forward wavefield from saved "
                f"boundaries; it has no full-storage or checkpoint backward. "
                f"Build the propagator with "
                f"memory=BoundarySaving(...) (storage='gpu' is the default, "
                f"'cpu' stages the ring to the host) and wrap that.")
        _bcfg = getattr(prop, "boundary_saving_config", None) or {}
        self._bcfg = dict(_bcfg)
        self._bstorage = _bcfg.get("storage", "gpu")
        self._bdtype = _bcfg.get("storage_dtype", "fp32")
        # Boundary tail truncation (BoundaryOptions.tail_steps) is inherited
        # like storage/dtype.  Every tile reads the SAME value off the wrapped
        # prop's config, which is what keeps the truncated reverse loop's stop
        # step globally consistent across ranks (see _run_adjoint).
        self._btail = int(_bcfg.get("tail_steps") or 0)
        # Staging batch/overlap knobs, inherited the same way.  These used to be
        # pinned at transfer_interval=1 with no ring, which turns storage='cpu'
        # into one un-overlapped PCIe round trip PER TIME STEP: measured ~15x
        # slower than boundary-in-VRAM on the 2-16 Hz band (29,475 steps), against
        # +22% for the same staging on a single tile with interval=32/ring=4.
        # The defaults below reproduce the old behaviour when the wrapped prop
        # says nothing.
        self._bti = int(_bcfg.get("transfer_interval") or 1)
        self._bring = int(_bcfg.get("ring_buffers") or 1)
        self._bpinned = bool(_bcfg.get("pinned_memory") or False)

        self.topo = model_parallel
        self.global_shape = tuple(int(s) for s in global_shape)
        self.ndim = len(self.global_shape)
        if self.ndim not in (2, 3):
            raise ValueError("global_shape must be 2-D or 3-D")
        self.equation = equation
        # Whether this equation's backward needs the coupling-field exchange
        # (a gradient that is a spatial DIVERGENCE rather than a pointwise
        # product; variable-density VRZ is the case in the tree). Read off the
        # equation's declaration -- it used to be `"vrz" in class name`, which
        # a subclass named anything else would have slipped straight past.
        _layout = getattr(equation, "cuda_layout", None)
        # grads_out layout and illumination are output-binding facts about the
        # compiled backward, declared by the equation rather than inferred from
        # its family: grads_out is models+1 with slot 0 = grad_wavelet for the
        # acoustic family, models for elastic (see the TORCH_CHECKs cited on
        # CUDALayoutSpec).
        self._ngrad_prefix = 1 if getattr(_layout, "grads_out_has_wavelet", False) else 0
        self._illum_nvar = int(getattr(_layout, "illum_nvar", 0) or 0)
        self._dd_coupling_nvar = int(getattr(_layout, "dd_coupling_nvar", 0) or 0)
        self._dd_coeff_nvar = int(getattr(_layout, "dd_adjoint_coeff_nvar", 0) or 0)
        self.dev = dev
        self.nt = int(nt)
        self.abcn = int(abcn)
        self.so = int(spatial_order)
        self.M = self.so // 2
        self.pad = self.abcn + self.M
        self.free_surface = bool(free_surface)
        self.world = self.topo.world_size
        self.rank = self.topo.rank

        self.local_shape, self.offsets = self.topo.local_extent(self.global_shape)
        self.x0 = self.offsets[-1]                       # global x-origin of tile
        self.nxp = self.local_shape[-1]
        if self.ndim == 3:
            self.y0 = self.offsets[1]
            self.nyp = self.local_shape[1]
        # interior offsets (self.lo / self.hi / self.lo_y / self.hi_y) are
        # derived from self.prop.padding after the propagator is built, so they
        # follow the propagator's (possibly cut-aware, asymmetric) pad.

        # cut-face mask + active halo axes: a cut exists wherever a neighbour is
        # present.  x-cut (px>1) and, for 3-D, y-cut (py>1) -> 2x2 when both.
        # Same function PropBase uses for its own cut mask, so the two cannot
        # drift; equivalence with the old inline neighbour_rank spelling was
        # checked exhaustively over py<=3 x px<=4 x every rank x both ndims.
        self.cut_mask = dd_cut_face_mask(self.topo, self.ndim)
        self.axes = tuple(
            ax for ax, n in (("x", self.topo.px),
                             ("y", self.topo.py if self.ndim == 3 else 1))
            if n > 1)

        # Inherit the wrapped prop's formulation verbatim. There is deliberately
        # no fallback: PropBase.__init__ already resolved a None pml_type to
        # ``equation.default_pml_type`` before we read it, so ``pml_type`` here
        # is always a concrete string. The old ``or ("cpmls" if elastic else
        # "cpmlr")`` was therefore unreachable, and the rule it encoded was
        # wrong anyway — it guessed the formulation from a substring of the
        # class name (the retired family guess), which puts AcousticVTI1st in the
        # "acoustic" family and would have handed it 'cpmlr' when its staggered
        # step unpacks the 8 profiles of 'cpmls'. The equation's own
        # ``default_pml_type`` is the only thing that knows.
        pml = pml_type
        self.prop = PropTorch(
            equation, backend="torch", impl="c", shape=self.local_shape, dev=dev,
            dh=dh, dt=dt, source_type=list(source_type),
            receiver_type=list(receiver_type), abcn=abcn,
            free_surface=self.free_surface, pml_type=pml, nt=nt, B=B,
            memory=self._tile_memory_strategy(),
            model_parallel=self.topo,
        )

        # Per-side interior offsets in the runtime (shape_cuda) frame. The prop
        # allocates a cut-aware pad — cut faces carry only the M halo, edge
        # faces carry abcn+M — so read its per-side low pad instead of assuming
        # the symmetric ``abcn+M``.  self.prop.padding is in F.pad order:
        # (x_lo, x_hi, [y_lo, y_hi,] z_lo, z_hi); add M for the stencil halo.
        ppad = self.prop.padding
        self.lo = ppad[0] + self.M
        self.hi = self.lo + self.nxp
        # z likewise: the tile's own top pad (0 under a free surface, else the
        # PML ramp plus any sigma=0 boundary buffer) plus the stencil halo.
        self.ztop = ppad[-2] + self.M
        if self.ndim == 3:
            self.lo_y = ppad[2] + self.M
            self.hi_y = self.lo_y + self.nyp

        # process groups (one set per grid and process, shared by every
        # ModelParallel: see mesh.shared_mesh) + halo exchangers (one per
        # direction-set, reused)
        self.mesh = (shared_mesh((self.topo.py, self.topo.px))
                     if self.world > 1 else None)
        self._fwd_halo = None
        self._bwd_halo = None
        self._model_halo = None
        self._halo_sl_cache = {}         # (field.ndim, axis) -> crop slice tuple
        self._multi_group_cache = {}     # field data_ptrs -> cross-axis batched group

        # comm/compute overlap (acoustic + VRZ forward): a dedicated comm stream
        # runs step's halo exchange while step's interior computes. Eligible
        # only for x-face cuts (the phase-split forward emits x cut strips) AND
        # when no source sits in a cut strip (checked per-call in forward).
        # Not gated on the device: a CPU tile takes the same phased loop, minus
        # the stream (see _run_dd_loop_overlapped).
        # overlap=False takes the serial step-then-exchange path instead — the
        # bit-exact reference for validating the overlap, and a production
        # safety escape hatch.
        self._comm_stream = None
        self._comm_evt = None
        self._overlap_ok = (self.overlap and self.world > 1 and self.cut_mask != 0
                            and (self.cut_mask & ~0x3) == 0)

        self._captured = False
        # Two-stage capture. ``bp`` -- and every adjoint-side buffer derived from
        # it -- stays None until a gradient is actually asked for, so a caller's
        # no_grad first call allocates NO adjoint wavefields and NO boundary
        # ring (no_grad means no_grad). ``_need_adjoint`` is the sticky signal,
        # set by forward() at the only point that still sees the caller's
        # un-detached models; _prepare_call promotes the capture on it.
        self.bp = None
        self._need_adjoint = False
        # Which models want a gradient (sticky union over gradient calls) and
        # what the adjoint capture was built for.  Only consulted for an
        # equation whose compiled layout depends on it (cuda_layout_for_grads:
        # AcousticBorn binds the scattered field only for vp's RWI gradient).
        self._grad_mask = None
        self._capture_grad_mask = None
        # Weak reference to the lease of the differentiable forward whose
        # backward has not run yet, or None (see _refuse_while_backward_pending).
        self._pending_lease = None
        self._model_dtype = None  # pinned by the first capture; see _capture
        self._geom_key = None     # (src,rec,wavelet) bytes of the live geometry
        # Wavefield-list geometry, derived from the equation's declared slot
        # table. Every DD-capable equation has one; a missing table is a
        # configuration error rather than something to paper over, because the
        # fallback would have to guess counts that are load-bearing.
        table = slot_table_of(equation)
        if table is None:
            raise NotImplementedError(
                f"{type(equation).__name__} is accepted for domain "
                f"decomposition but declares no cuda_layout.slots table, so "
                f"its wavefield geometry cannot be derived.")
        self._table = table
        self._role_idx = {}
        # Declarative time-loop schedule -- the only thing that decides how
        # this equation's DD loops run. Selected from what the equation
        # DECLARES: a fixed-slot layout (no rotating time-level block) is the
        # staggered first-order protocol; a divergence-form gradient needs the
        # coupling exchange; otherwise it is the plain second-order schedule.
        # More than one rotating block is a multi-field equation (AcousticBorn /
        # AcousticBorn3D: background + scattered), whose schedule ships every block.
        # The host (CPU) core builds no tiled VRZ gradient (grad_tiled.cu: its
        # host branch reports "not tiled" at every order), so a CPU tile takes
        # the runtime-order schedule: phase 2 builds c/e and ships them.
        tiled_orders = (tuple(getattr(_layout, "dd_tiled_gradient_orders", ()) or ())
                        if _device_type(self.dev) == "cuda" else ())
        self._spec = (ELASTIC_DD if not table.u_blocks
                      else BORN_DD if len(table.u_blocks) > 1
                      else ACOUSTIC_DD if not self._dd_coupling_nvar
                      else VRZ_DD_TILED if self.so in tiled_orders
                      else VRZ_DD)
        # Admission is DECLARED, not name-listed (see check_dd_admission).
        check_dd_admission(equation, _layout, self._spec)
        # LSRTM's stepped drivers refuse disk staging across a cut but would run
        # it on a single tile; refuse it here, up front, on every mesh.
        if self._spec is BORN_DD and self._bstorage == "disk":
            raise NotImplementedError(
                f"domain decomposition of {type(equation).__name__} does not support "
                f"BoundarySaving(storage='disk'). Use storage='gpu' or 'cpu'.")
        self._nwf = table.n_forward
        # FORWARD and ADJOINT list lengths are different quantities for the
        # acoustic family (9/12 vs 11/15: the fused adjoint double-buffers zeta
        # as well as psi). The old hand table only ever knew one number, so the
        # adjoint fallback in _bind_adjoint_buffers sized itself with the
        # forward count -- latent only because bp.adjoint_wavefields is never
        # actually empty. Two quantities, two names.
        self._nadj = table.n_adjoint
        self._nrecon = table.nrecon
        # Explicit index tuples rather than two counts plus the unstated
        # assumption that velocity slots are a contiguous prefix -- true for
        # elastic, false for DAS-Zhao, whose physical block is split around the
        # PML block.

    # ------------------------------------------------------------------ utils
    def _halo(self, attr):
        """One FastHaloSet PER CUT AXIS (dict keyed by axis, in self.axes
        order). Each axis exchanges its own view (see :meth:`_halo_view`), so
        the sets stay per-axis; a shared multi-axis set would key exchangers
        by a single view's data_ptr and cross-wire the axis strips."""
        if self.world == 1:
            return None
        from sweep.parallel.fast_halo import FastHaloSet
        cur = getattr(self, attr)
        if cur is None:
            cur = {ax: FastHaloSet(self.mesh, self.M, (ax,), self.halo)
                   for ax in self.axes}
            setattr(self, attr, cur)
        return cur

    def _halo_view(self, field, ax):
        """Crop the field to owned±M along the EXCHANGE axis only; every other
        axis keeps its FULL runtime extent. The perpendicular global-PML pad
        cells are live (the in_pml branch updates them every step and their
        stencil reads the cut halo), so the exchange strips must cover them.
        Cropping the non-exchange axis to owned±M (the old single-view code)
        left the (cut face x perpendicular PML band) halo cells permanently
        zero — a hard reflecting wall at each cut/model-edge corner. Only
        2-axis meshes (2x2+) ever cropped a perpendicular axis, which is why
        every single-axis split was bit-exact while PYxPX>1 diverged."""
        sl = self._halo_sl_cache.get((field.ndim, ax))
        if sl is None:
            s = [slice(None)] * field.ndim
            if ax == "x":
                s[-1] = slice(self.lo - self.M, self.hi + self.M)
            else:
                s[-2] = slice(self.lo_y - self.M, self.hi_y + self.M)
            sl = tuple(s)
            self._halo_sl_cache[(field.ndim, ax)] = sl
        return field[sl]

    def _finish_boundary_phase(self):
        """Let the phase's outstanding boundary copies land.

        Belt and braces: ``BoundarySession::bind`` already synchronizes when the
        phase flips (forward -> backward), so forgetting this cannot corrupt the
        reconstruction -- it only leaves the last copies in flight a bit longer.
        """
        if getattr(self, "_bsession", None) is not None:
            self._bsession.finish()

    def _exchange(self, halo, tensor):
        if halo is not None:
            for ax, hs in halo.items():
                hs.exchange(self._halo_view(tensor, ax))

    def _exchange_group(self, halo, tensors):
        """Halo-exchange a group of fields in ONE batched P2P for the WHOLE
        shipment — every field, every cut axis.

        Collapsing the fields of one axis into one isend/irecv+wait was the
        original win (the multi-field elastic protocol). On a multi-axis mesh
        one round per axis remained, and these strips are latency-bound: on a
        large 3-D grid a six-field shipment of a few MiB ran at 6.5 GiB/s on an
        NVLink that does 300+. So the axes are concatenated too,
        via :class:`FastHaloMultiGroup` — same buffers, same pack/unpack order,
        same peers, one wait. Single-axis meshes keep the previous path exactly.
        """
        if halo is None:
            return
        if len(halo) == 1:
            for ax, hs in halo.items():
                hs.exchange_group([self._halo_view(t, ax) for t in tensors])
            return
        key = tuple(t.data_ptr() for t in tensors)
        grp = self._multi_group_cache.get(key)
        if grp is None:
            from sweep.parallel.fast_halo import FastHaloMultiGroup
            ex = []
            for ax, hs in halo.items():
                ex.extend(hs.group_exchangers([self._halo_view(t, ax) for t in tensors]))
            grp = FastHaloMultiGroup(ex)
            self._multi_group_cache[key] = grp
        grp()

    def _src_away_from_cuts(self, sg) -> bool:
        """True when no source sits within M of an x-cut line (k*nxp). The
        forward injects the source in phase 2 — after phase 1's cut strips have
        been exchanged — so a source IN a strip would cross the cut one step
        late. Comm/compute overlap is only correct (bit-exact vs serial) when
        every source is clear of the strips; otherwise we fall back to serial.
        ``sg`` is the global source-coord tensor (B, nsrc, ndim), x at index 0."""
        cuts = [k * self.nxp for k in range(1, self.topo.px)]
        if not cuts:
            return True
        xs = sg.reshape(-1, self.ndim)[:, 0].tolist()
        return all(abs(int(x) - c) > self.M for x in xs for c in cuts)

    def _slice_tile(self, model):
        """Accept a global (Nz,[Ny,]Nx) or already-tiled (Nz,[Ny,]nyp,nxp) array."""
        arr = model.detach().cpu().numpy() if torch.is_tensor(model) else np.asarray(model)
        if tuple(arr.shape) == self.global_shape:
            if self.ndim == 2:
                return arr[:, self.x0: self.x0 + self.nxp].copy()
            return arr[:, self.y0: self.y0 + self.nyp,
                       self.x0: self.x0 + self.nxp].copy()
        if tuple(arr.shape) == self.local_shape:
            return arr.copy()
        raise ValueError(
            f"model shape {arr.shape} matches neither global {self.global_shape} "
            f"nor tile {self.local_shape}"
        )

    def _repad_runtime_model(self, rt: torch.Tensor, tile: np.ndarray) -> None:
        """Write a physical tile into the runtime-padded model ``rt`` in place,
        edge-replicating the pad (FS-aware z), then leaving the cut-side x pad
        for the model-halo exchange to overwrite.  Matches the propagator's
        edge padding (np.pad(edge), proven bitwise for the NCCL checks)."""
        lo_x, hi_x = self.lo, self.hi
        ztop = self.ztop
        t = torch.as_tensor(tile, device=rt.device, dtype=rt.dtype)
        nz = tile.shape[0]
        if self.ndim == 2:
            t = t.reshape(1, 1, nz, self.nxp)
            rt.zero_()
            rt[..., ztop:ztop + nz, lo_x:hi_x] = t
            # x edges over interior-z band, then z edges over full width
            rt[..., ztop:ztop + nz, :lo_x] = rt[..., ztop:ztop + nz, lo_x:lo_x + 1]
            rt[..., ztop:ztop + nz, hi_x:] = rt[..., ztop:ztop + nz, hi_x - 1:hi_x]
            rt[..., :ztop, :] = rt[..., ztop:ztop + 1, :]
            rt[..., ztop + nz:, :] = rt[..., ztop + nz - 1: ztop + nz, :]
        else:
            ny = tile.shape[1]
            lo_y, hi_y = self.lo_y, self.hi_y
            t = t.reshape(1, 1, nz, ny, self.nxp)
            rt.zero_()
            rt[..., ztop:ztop + nz, lo_y:hi_y, lo_x:hi_x] = t
            zi, yi = slice(ztop, ztop + nz), slice(lo_y, hi_y)
            # x edges (z,y interior) -> y edges (z interior, full x) -> z edges (full)
            rt[..., zi, yi, :lo_x] = rt[..., zi, yi, lo_x:lo_x + 1]
            rt[..., zi, yi, hi_x:] = rt[..., zi, yi, hi_x - 1:hi_x]
            rt[..., zi, :lo_y, :] = rt[..., zi, lo_y:lo_y + 1, :]
            rt[..., zi, hi_y:, :] = rt[..., zi, hi_y - 1:hi_y, :]
            rt[..., :ztop, :, :] = rt[..., ztop:ztop + 1, :, :]
            rt[..., ztop + nz:, :, :] = rt[..., ztop + nz - 1: ztop + nz, :, :]

    def _set_models(self, model_tiles: List[np.ndarray]):
        """Rebind both forward and backward params' runtime models from physical
        tiles: edge re-pad, then one NCCL model-halo exchange to fill cut pads.

        Unconditionally off the tape, like the stepped loops: these are runtime
        buffer writes and the DD gradient flows through ``_DDForward.backward``,
        never through them. The no_grad also pins the grad MODE these buffers
        are touched in, which matters because ``fast_halo`` caches an exchanger
        (and the strip VIEWS it holds) per ``data_ptr``, built once on first
        use. Let the views be built under one mode and copy_'d into under the
        other and autograd refuses the mix: "a view was created in no_grad mode
        and its base ... has been modified inplace with grad mode enabled".
        """
        mhalo = self._halo("_model_halo")
        # Before the adjoint capture there is no bp to mirror into. Build an
        # explicit None-per-model list rather than zip()ing an empty one: zip
        # would silently truncate to ZERO iterations, skipping the re-pad and
        # the NCCL model halo entirely -- wrong physics, no error.
        bmodels = (list(self.bp.models) if self.bp is not None
                   else [None] * len(model_tiles))
        with torch.no_grad():
            for rt_f, rt_b, tile in zip(self.fp.models, bmodels, model_tiles):
                self._repad_runtime_model(rt_f, tile)
                self._exchange(mhalo, rt_f)
                if rt_b is not None:
                    rt_b.copy_(rt_f)

    # --------------------------------------------------------------- capture
    def _capture(self, wavelet, loc_src, loc_rec, tiles, need_adjoint):
        # ``need_adjoint`` False = FORWARD-ONLY capture: the probe runs under
        # no_grad with non-grad models, so _c.py computes requires_backward
        # False, forces use_boundary_saving off and allocates NEITHER the
        # adjoint wavefields NOR the boundary ring. Only fp is captured; bp
        # stays None until _prepare_call promotes (see there).
        #
        # torch.no_grad() around the first call is fine either way (forward-only
        # never needs grad; the adjoint capture lifts it), but inference_mode is
        # a one-way door: enable_grad does NOT lift it, and -- for BOTH capture
        # kinds -- the params captured here would hold inference tensors that
        # reject the in-place writes _set_models does on every later call. Say
        # so now rather than let either failure surface far from the cause.
        if torch.is_inference_mode_enabled():
            raise RuntimeError(
                "ModelParallel's first call runs a one-time capture whose C "
                "params must stay writable across later calls, which "
                "torch.inference_mode() forbids (and the adjoint capture also "
                "differentiates a probe forward). Make the first call outside "
                "inference_mode (torch.no_grad() is fine), or warm the "
                "propagator up with one call before entering inference_mode.")
        impl = self.prop._backend_impl
        cap = {}
        f_orig, b_orig = impl.forward_func, impl.backward_bs_func

        # The capture's public forward/backward must carry the cut-face mask,
        # exactly like the real stepped runs (see forward()/gradient()). The
        # cut-aware pad makes an interior tile thin on its cut faces (M halo, no
        # abcn PML); without the mask the kernel treats a cut face as a full
        # abcn+M PML, so phys_y1 - phys_y0 (the boundary-save extent) goes
        # NEGATIVE and the compact boundary kernel launches with a <= 0 grid ->
        # CUDA "invalid configuration argument". This only bites when a tile is
        # thin enough to flip the sign — py>=3 (both y-faces cut) is the first
        # such case; x stays safe only because its per-tile interior is wider.
        def fwrap(p):
            p.cut_face_mask = self.cut_mask
            f_orig(p); cap["fp"] = p

        def bwrap(p):
            p.cut_face_mask = self.cut_mask
            b_orig(p); cap["bp"] = p

        # Allocate the probe's models BEFORE the try: this is the one full-tile
        # allocation in _capture, i.e. where a real run OOMs, and nothing is
        # installed yet when it does.
        # Reuse the dtype the FIRST capture settled on. The steady-state path is
        # dtype-tolerant (_repad_runtime_model casts each tile to the runtime
        # buffer's dtype), so a caller may hand a float64 model to any call
        # after the first; a promotion re-capture that inherited that dtype
        # would build a float64 probe and the forward would refuse it
        # (impl='c' takes float32 models). Pinning the dtype
        # makes a promoted instance land in exactly the state it would have
        # reached had it been gradient-capable from its first call. None on the
        # first capture, so that one still infers from the tile as before, and
        # pinned only once a capture has run: a refused float64 first call that
        # pinned float64 would rebuild that probe for every float32 call after.
        # The probe asks for exactly the gradients the caller asked for when the
        # compiled layout depends on them (cuda_layout_for_grads), so it binds
        # that layout; every other equation keeps the all-models probe.
        per_model = (self._layout_follows_grads() and self._grad_mask is not None)
        models = [torch.tensor(t, device=self.dev, dtype=self._model_dtype,
                               requires_grad=need_adjoint and (not per_model or self._grad_mask[i]))
                  for i, t in enumerate(tiles)]
        # The ADJOINT probe is differentiated to grab the backward params, so it
        # needs grad MODE even when the caller has switched it off — but it only
        # ever runs once a gradient has actually been asked for, so the textbook
        # first call ("generate observed data", which nobody wraps in grad) takes
        # the forward-only branch instead and keeps the caller's no_grad intact.
        # (_DDForward.forward re-enables grad for the same reason: an
        # autograd.Function's forward also runs with grad disabled.) The probe's
        # graph is local to this call; only the C param objects are kept.
        #
        # The kernel swap lives INSIDE the try so any raise — including a
        # half-done swap — still restores. Left installed, fwrap/bwrap would
        # route every later stepped call through these closures, and since
        # _captured stays False a retry would read them back as its "originals"
        # and nest one more layer per failure.
        #
        # Cost worth knowing: the ADJOINT probe allocates the adjoint wavefields
        # and boundary ring, so the first GRADIENT call is heavier than a bare
        # forward. One-time and inherent to capturing the backward params, not a
        # leak. On the forward-only branch bwrap never fires (no backward runs),
        # which is exactly why cap holds no "bp" there. b_func still comes from
        # b_orig, which needs no probe at all.
        try:
            impl.forward_func, impl.backward_bs_func = fwrap, bwrap
            if need_adjoint:
                with torch.enable_grad():
                    syn = self.prop(wavelet, loc_src, loc_rec, models=models)
                    rec = syn[0] if isinstance(syn, (tuple, list)) else syn
                    rec.sum().backward()
            else:
                with torch.no_grad():
                    self.prop(wavelet, loc_src, loc_rec, models=models)
        finally:
            impl.forward_func, impl.backward_bs_func = f_orig, b_orig

        self._model_dtype = models[0].dtype
        self.fp, self.bp = cap["fp"], cap.get("bp")
        # The slot table of the layout the probe bound: per call for an equation
        # with cuda_layout_for_grads (AcousticBorn reconstructs 3 grids without
        # vp's RWI gradient, 6 with it).  Before _bind_adjoint_buffers, which
        # checks the reconstruction list against it.
        if self._layout_follows_grads():
            table = getattr(impl._cuda_layout(), "slots", None)
            if table is not None and table is not self._table:
                self._table, self._nrecon, self._role_idx = table, table.nrecon, {}
        self._capture_grad_mask = self._grad_mask if need_adjoint else None
        # Persistent boundary-staging session.  Under DD every time step is a
        # separate call into the extension, so a per-call copy stream can never
        # keep a transfer in flight across steps -- transfer_interval /
        # ring_buffers then overlap nothing and storage='cpu' degenerates into
        # one un-overlapped PCIe round trip per step.  Handing the SAME session
        # to every step lets the copy issued in step ``it`` still be in flight
        # while step ``it+1`` computes.  Only built for staged storage -- which
        # a compressed gpu ring is too: its chunks are compressed on the copy
        # stream and a per-call runtime would flush the open chunk every step.
        # The plain VRAM path is untouched (session stays None -> old behaviour).
        self._bsession = None
        if self._bstorage != "gpu" or self._bcfg.get("compress"):
            try:
                from sweep import _C as _sweep_C
                self._bsession = _sweep_C.BoundarySession()
            except AttributeError:
                # Extension predates the session API: fall back silently to the
                # per-call path, which is correct, just not overlapped.
                self._bsession = None
        for _p in (self.fp, self.bp):
            if _p is not None and self._bsession is not None:
                _p.boundary_session = self._bsession
        self.f_func, self.b_func = f_orig, b_orig

        L = list(self.fp.wavefields)
        if not L:
            L = [torch.zeros_like(self.fp.models[0]) for _ in range(self._nwf)]
        self.L_fwd = L
        # The compiled forward's per-call scratch (cuda_layout
        # .forward_workspace_nvar grids) rides on the captured fp and is bound
        # again on every stepped call, so the zeroed-at-entry contract the
        # monolithic path gets from a fresh torch.zeros per call has to be
        # re-established by _prepare_call.  Shape-declared scratch
        # (forward_workspace_shapes) is torch.empty on the monolithic path
        # too -- the driver writes every cell before it reads -- so it is not
        # re-zeroed here either.  Empty for every stepped equation today; what
        # is kept is the contract.
        _layout = getattr(self.equation, "cuda_layout", None)
        self.fwd_ws = ([] if getattr(_layout, "forward_workspace_shapes", None)
                       is not None else list(self.fp.forward_workspace))
        if self.bp is not None:
            self._bind_adjoint_buffers()
        else:
            # Forward-only capture: every adjoint-side buffer is exactly what a
            # no_grad caller must NOT pay for. Empty lists (not absent
            # attributes) so _run_adjoint's zero-loop and _set_geometry stay
            # well-typed; _run_adjoint refuses outright until promotion.
            self.L_adj, self.recon = [], []
            self.coupling, self.adj_coeffs = [], []
            self.gbufs, self.illum = [], []
            self.adj_ws = []
        # The record is the buffer _c.py bound as fp.record_out and the probe
        # forward wrote into: the drivers allocate nothing, so the record IS
        # record_out (the entry returns nothing; the caller reads the tensor
        # it bound).  Keep that one instead of a second zeros_like -- every
        # stepped call already writes there, and _set_geometry re-allocates it
        # only on an nrec change.  A probe that bound no record is loud here,
        # where a stepped forward would otherwise have nowhere to write.
        self.record = self.fp.record_out
        if self.record is None:
            raise RuntimeError(
                "ModelParallel: the probe forward bound no "
                "ForwardInput.record_out; the stepped forward writes its "
                "record there, so this capture cannot be driven.")
        # Cache the canonical wavelet shape + the per-tile source/receiver counts
        # so per-shot _set_geometry can validate and reshape. Read it off
        # ``fp.source``, which a forward-only capture also has: the binding is
        # ``def_readwrite`` (csrc/bindings/module.cpp), not write-only, and it is
        # the SAME tensor object bp exposes as ``forward_source`` (_c.py assigns
        # both from one ``wavelet`` local, and .contiguous() on an already
        # contiguous tensor returns self), so the shape is identical either way.
        fsrc = getattr(self.fp, "source", None)
        self._fs_shape = tuple(fsrc.shape) if fsrc is not None else None
        self._cap_ls_shape = tuple(np.asarray(loc_src).shape)
        self._cap_lr_shape = tuple(np.asarray(loc_rec).shape)
        # Fail loud NOW (on every path, not just multi-shot) if the C bindings
        # ever rename a geometry field that _set_geometry writes.
        for obj, who, fields in (
            (self.fp, "ForwardInput", ("sources_loc", "receivers_loc", "source")),
            (self.bp, "BackwardInput",
             ("forward_sources_loc", "adjoint_sources_loc", "forward_source")),
        ):
            if obj is None:       # forward-only capture: no bp to validate yet
                continue
            missing = [f for f in fields if not hasattr(obj, f)]
            if missing:
                raise AttributeError(
                    f"ModelParallel._set_geometry expects {who} fields {missing}, "
                    f"absent on this build — the C param bindings changed; update "
                    f"_set_geometry's field names.")
        self._captured = True

    def _layout_follows_grads(self):
        """The equation's compiled layout depends on which models want a
        gradient (``cuda_layout_for_grads``, e.g. AcousticBorn's vp)."""
        return callable(getattr(self.equation, "cuda_layout_for_grads", None))

    def _bind_adjoint_buffers(self):
        """Allocate + bind every adjoint-side buffer on the captured ``bp``.

        Called from :meth:`_capture` ONLY when the backward params exist, i.e.
        once a gradient has actually been asked for.  A forward-only capture
        must leave all of this unallocated -- together with the C-side adjoint
        wavefields and boundary ring that ``requires_backward=False`` already
        suppresses, that is the whole memory win of the lazy split."""
        self.L_adj = list(self.bp.adjoint_wavefields)
        if not self.L_adj:
            self.L_adj = [torch.zeros_like(self.bp.models[0])
                          for _ in range(self._nadj)]
        # The reconstruction list is the one _c.Wrapper.backward bound as
        # bp.forward_wavefields (_forward_state_buffers, reconstruction_nvar
        # grids) and the probe backward stepped through; the stepped backward
        # binds exactly that list per segment, so reuse it instead of holding a
        # second full-grid set for the instance's lifetime.  _run_adjoint
        # re-zeroes it per call -- the one-call lifetime the monolithic path
        # gets from allocating afresh.
        recon = list(self.bp.forward_wavefields)
        if recon:
            if len(recon) != self._nrecon:
                raise RuntimeError(
                    f"captured BackwardInput.forward_wavefields holds "
                    f"{len(recon)} reconstruction grids but the slot table of "
                    f"{type(self.equation).__name__} lists {self._nrecon}; the "
                    f"two bind orders drifted apart.")
            self.recon = recon
        else:
            # Nothing was bound (a backward_bs that did not come through
            # _c.Wrapper.backward's bs branch).  Allocating is the only way to
            # keep going and a second full-grid set is what it costs -- say so.
            warnings.warn(
                "ModelParallel: the captured backward bound no reconstruction "
                f"list; allocating {self._nrecon} grids of its own.",
                RuntimeWarning, stacklevel=2)
            self.recon = [torch.zeros_like(self.bp.models[0])
                          for _ in range(self._nrecon)]
        # VRZ variable-density gradient is a spatial divergence of the coupling
        # field c/e = lambda*vp*grad(p), so under DD the gradient at a cut seam
        # needs values from the neighbour (its pressure beyond the halo at
        # spatial orders 2-8, its c/e at higher orders).  Materialise the six
        # coupling buffers and bind them to bp.adjoint_workspace (the phased VRZ
        # backward fills and reads them there) so _run_adjoint can halo-exchange
        # them before phase 3 (with phase 1's shipment at orders 2-8, after phase
        # 2 above).  Plain acoustic's pointwise u_tt*lambda
        # gradient needs no such exchange, so it keeps self.coupling empty.
        if self._dd_coupling_nvar:
            self.coupling = [torch.zeros_like(self.bp.models[0])
                             for _ in range(self._dd_coupling_nvar)]
            # C0/Cx/Cy/Cz: the adjoint's interior launch reads these coeffs
            # over [ix-M,ix+M] -> into the cut halo.  They are model-only (constant
            # within a backward), so build once + halo-exchange once (before the reverse
            # loop) rather than per step.  Without their exchanged halo, cut-adjacent
            # physical cells (now on the cut-aware fast-path) read a 0 coeff halo -> the
            # adjoint (hence gradient) drifts at the source.
            self.adj_coeffs = [torch.zeros_like(self.bp.models[0])
                               for _ in range(self._dd_coeff_nvar)]
            self.bp.adjoint_workspace = self.coupling + self.adj_coeffs  # [0-5]=c/e, [6-9]=C0,Cx,Cy,Cz
            # VRZ's workspace IS the two lists above; they are zeroed by name.
            self.adj_ws = []
        else:
            self.coupling = []
            self.adj_coeffs = []
            # The captured adjoint scratch (cuda_layout.backward_workspace_nvar
            # grids of the propagator's workspace pool -- elastic's q*/p*
            # prepare->apply scratch; empty for the acoustic family).  The
            # monolithic path zeroes that pool on every call; the DD path
            # binds it again on every backward, so _run_adjoint re-zeroes it.
            self.adj_ws = list(self.bp.adjoint_workspace)
        # grads_out = [grad_wavelet?, *model_grads]; the prefix is declared.
        self.gbufs = (
            [torch.zeros_like(self.bp.forward_source)] * self._ngrad_prefix
            + [torch.zeros_like(m) for m in self.bp.models])
        self.bp.grads_out = self.gbufs
        # source/receiver illumination, where the compiled backward writes it
        self.illum = [torch.zeros_like(self.bp.models[0])
                      for _ in range(self._illum_nvar)]
        self.bp.illum_out = self.illum

    def boundary_compress_report(self):
        """This rank's :func:`sweep.propagator._c.compress_report` of the
        tile's compressed boundary store (``BoundarySaving(compress='bitcomp')``),
        None without one or before the first call.  The store lives on the
        captured tile params, not on the wrapped propagator, so read it here:
        ``peak_ratio`` / ``budget_needed`` are the fullest segment of the last
        call (what ``compress_budget`` must cover), ``ratio`` the chunks in
        the arena now (after a backward: the first segment)."""
        fp = getattr(self, "fp", None)
        if fp is None or not fp.boundary_compress:
            return None
        from sweep.propagator._c import compress_report
        impl = self.prop._backend_impl
        return compress_report(list(fp.boundary_compress), list(fp.boundary_gpu), impl.ndim, impl.dev)

    @property
    def last_boundary_compress_ratio(self):
        """uncompressed / packed bytes of the fullest segment the last call
        kept packed on this rank (see :meth:`boundary_compress_report`), or None."""
        rep = self.boundary_compress_report()
        return None if rep is None else rep["peak_ratio"]

    def __call__(self, *args, **kwargs):
        """Alias for :meth:`forward` so a ``ModelParallel`` can be invoked like
        the single-domain ``PropTorch`` (``ddp(...)`` == ``ddp.forward(...)``).
        ModelParallel is a composition wrapper, not an ``nn.Module``, so it does
        not get ``__call__`` for free."""
        from sweep.initial_state import refuse_state_keys
        refuse_state_keys(kwargs, "ModelParallel (domain decomposition)",
                          "the state would have to be split over the tiles",
                          instead="Run on one domain with PropTorch(..., impl='eager').")
        return self.forward(*args, **kwargs)

    # ------------------------------------------------------------- geometry
    def _runtime_coords(self, loc):
        """Physical per-tile coords (1, n, ndim) -> runtime int32 on device,
        applying the SAME per-axis low-side shift as ``_c.py`` (PML low pad +
        stencil halo M, cut-aware via ``self.prop.padding``)."""
        pad, M = self.prop.padding, self.M
        out = np.array(loc, dtype=np.int32).copy()
        out[..., 0] += pad[0] + M
        if self.ndim == 3:
            out[..., 1] += pad[2] + M
        out[..., -1] += pad[-2] + M
        return torch.as_tensor(out, dtype=torch.int32, device=self.dev)

    def _set_geometry(self, ls, lr, wav):
        """Re-apply this call's source/receiver/wavelet onto the captured params
        WITHOUT a full re-capture. The C++ params store geometry as plain coord
        arrays plus the wavelet, so multi-shot only needs those fields swapped
        plus the two COUNT-sized buffers (record ~ nrec, grad-wavelet ~ nsrc)
        refreshed; every model-sized buffer (wavefields, recon, model grads,
        illum) AND the boundary ring are reused untouched. ``ls``/``lr`` already
        encode per-tile ownership (dummy + zero wavelet off-tile). Forward and
        backward params use different field NAMES for the same quantities (see
        probe): fp.source/sources_loc/receivers_loc vs
        bp.forward_source/forward_sources_loc/adjoint_sources_loc.

        Per-tile source/receiver COUNTS change every iter in the encoded OBN
        path (re-seeded shared shots partition differently across tiles), so we
        reallocate ONLY the two small count-sized buffers here rather than
        forcing a full re-capture. The forced-recapture path reallocated every
        model-sized buffer + the boundary ring each iter and leaked ~one
        adjoint-wavefield set per iter (the old buffers stayed pinned through
        the transient capture graph); reusing them in place is both leak-free
        and ~1 fwd+bwd cheaper per iter."""
        # Receiver count changed -> reallocate the (N, nrec, nt) record buffer
        # (nrec is axis -2 for single- AND multi-channel records) and rebind it
        # as the stepped forward's output. Cheap: nrec*nt floats.
        if lr.shape != self._cap_lr_shape:
            new_rec_shape = list(self.record.shape)
            new_rec_shape[-2] = int(lr.shape[1])
            self.record = torch.zeros(
                new_rec_shape, dtype=self.record.dtype,
                device=self.record.device)
            self.fp.record_out = self.record
            self._cap_lr_shape = tuple(lr.shape)
        # Source count changed -> forward_source is (B, nsrc, nt), so the
        # grad-wavelet buffer grads_out[0] (== zeros_like(forward_source)) must
        # be resized to match, else the C adjoint's per-source write to
        # grad_wavelet overruns. Model grads (grads_out[1:]) stay model-sized.
        # Elastic has no grad-wavelet slot / no forward_source (_fs_shape None).
        if ls.shape != self._cap_ls_shape:
            if self._fs_shape is not None:
                self._fs_shape = (self._fs_shape[0], int(ls.shape[1]),
                                  self._fs_shape[2])
                # gbufs only exists once the adjoint has been captured; a
                # forward-only instance still needs the _fs_shape update above
                # (it reshapes this shot's wavelet into fp.source).
                if self._ngrad_prefix and self.bp is not None:
                    self.gbufs[0] = torch.zeros(
                        self._fs_shape, dtype=self.gbufs[0].dtype,
                        device=self.gbufs[0].device)
                    self.bp.grads_out = self.gbufs
            self._cap_ls_shape = tuple(ls.shape)
        src_rt = self._runtime_coords(ls)        # (1, npts, ndim)
        rec_rt = self._runtime_coords(lr)        # (1, nrec, ndim)
        fs = None
        if self._fs_shape is not None:
            fs = torch.as_tensor(wav, dtype=torch.float32, device=self.dev).reshape(self._fs_shape)
        # forward params
        self.fp.sources_loc = src_rt
        self.fp.receivers_loc = rec_rt
        if fs is not None:
            self.fp.source = fs
        # backward params (reconstruct forward from source; adjoint injected at
        # the receivers -> adjoint_sources_loc carries the receiver coords).
        # Skipped before the adjoint capture: promotion re-captures with the
        # LIVE geometry, so bp is born correct rather than patched up here.
        if self.bp is not None:
            self.bp.forward_sources_loc = src_rt
            self.bp.adjoint_sources_loc = rec_rt
            if fs is not None:
                self.bp.forward_source = fs

    # --------------------------------------------------------------- forward
    def forward(self, wavelet, sources_global, receivers_global, models):
        """Run the DD forward; return this rank's tile record.

        The record is in the SAME layout a single-domain ``PropTorch`` returns,
        ``(B, nt, nrec, nfield)`` -- only this rank's receivers
        (:attr:`own_receiver_indices`).

        ``models`` is a list of global or already-tiled physical arrays, OR
        ``None`` to REUSE the model already edge-padded and halo-exchanged by a
        previous forward.  An FWI epoch fires many shots through the SAME model
        (only the source moves), so re-padding the runtime model and running the
        NCCL model-halo collective on every shot is pure waste; pass ``models``
        on the first shot of the epoch and ``models=None`` for the rest to skip
        it.  (This is explicit on purpose — the propagator never guesses whether
        an in-place optimiser step changed the model, which would risk silently
        running on a stale model.)

        AUTOGRAD: if any model tensor ``requires_grad`` AND grad mode is on, the
        returned record is differentiable — ``loss.backward()`` on a misfit
        populates each model's ``.grad`` (== :meth:`gradient` of the residual),
        exactly like the single-domain ``PropTorch`` autograd path. Otherwise it
        stays on the forward-only stepped path; the explicit :meth:`gradient`
        adjoint API remains for manual control.  The wavelet gets no gradient:
        a ``wavelet`` that ``requires_grad`` (with grad mode on) raises
        ``NotImplementedError``.

        MEMORY: the forward-only path allocates neither the adjoint wavefields
        nor the nt-scaled boundary ring — the capture that binds them is
        deferred until a gradient is first asked for. So wrapping a modelling /
        observed-data / line-search forward in ``torch.no_grad()`` is not
        cosmetic: it is how you avoid paying for gradient machinery you never
        use. An instance promoted to gradient-capable keeps that machinery for
        its lifetime (``use_boundary_saving`` is frozen at capture), so build a
        separate ``ModelParallel`` for pure-forward work if you want it to stay
        light.

        ONE PENDING BACKWARD: the backward of a differentiable forward reads the
        boundary ring and geometry the instance keeps for its last forward, so a
        forward -- under ``torch.no_grad()`` too -- before that backward has run
        raises ``RuntimeError``. Call ``backward()`` after each forward
        (gradients accumulate), or drop the earlier output."""
        self._refuse_while_backward_pending()
        # The domain-decomposed backward returns the model gradients only, for
        # every equation (_DDForward.backward hands autograd None for the
        # wavelet), so a wavelet that asks for its gradient is refused here,
        # before the capture or anything else runs, instead of coming back with
        # grad None.  Under no_grad nothing is asked, as for the models below.
        if torch.is_grad_enabled() and torch.is_tensor(wavelet) and wavelet.requires_grad:
            raise NotImplementedError(
                "ModelParallel does not return the wavelet gradient: the domain-decomposed "
                "backward returns the model gradients only. Detach the wavelet, or take that "
                "gradient from a single-domain PropTorch run.")
        # A dual tensor (forward-mode AD) that does not require grad takes the
        # plain stepped forward below, whose kernels carry no tangent: the record
        # came back with the tangent dropped. Refused here, on every path.
        if has_tangent(wavelet, *(models or ())):
            refuse_forward_ad("Domain decomposition (ModelParallel)",
                              "its compiled kernels propagate no tangent field")
        # ``torch.is_grad_enabled()`` is part of the predicate because
        # ``requires_grad`` is a TENSOR property, blind to grad mode: without it
        # a caller who writes ``with torch.no_grad(): ddp(..., models=[vp])``
        # around the inversion leaf — a line-search trial, a QC forward on the
        # current iterate, observed data through a model that happens to carry
        # requires_grad — would still take the autograd path and pay for the
        # whole nt-scaled boundary ring and the adjoint wavefields it explicitly
        # opted out of. no_grad means no_grad, exactly as it does for every
        # other torch op.
        if (models is not None and torch.is_grad_enabled()
                and any(torch.is_tensor(m) and m.requires_grad for m in models)):
            if not all(torch.is_tensor(m) for m in models):
                raise TypeError(
                    "ModelParallel autograd forward needs every model as a tensor "
                    "when any requires grad (got a mix of tensor/non-tensor).")
            # The ONLY frame that still sees the caller's UN-detached models:
            # _DDForward.forward re-enters forward() with models detached and
            # autograd.Function.forward runs with grad off, so one frame down
            # this fact is unrecoverable. Must stay INSIDE this branch -- set at
            # function top, the reentrant call would recompute False from the
            # detached models and erase it. Sticky on purpose: once an instance
            # has been asked for a gradient, a later no_grad forward must not
            # downgrade it back to a forward-only capture.
            self._need_adjoint = True
            mask = tuple(bool(m.requires_grad) for m in models)
            self._grad_mask = (mask if self._grad_mask is None
                               else tuple(a or b for a, b in zip(self._grad_mask, mask)))
            return _DDForward.apply(
                self, wavelet, sources_global, receivers_global, *models)
        sg = self._prepare_call(wavelet, sources_global, receivers_global, models)
        fhalo = self._halo("_fwd_halo")
        with torch.no_grad():
            self._forward_loop(fhalo, sg)

        # A tile owning no real receivers carries only a dummy receiver; its
        # record is meaningless.  Zero it so a residual/adjoint derived from it
        # injects nothing on this tile — otherwise the dummy's recorded value
        # becomes a spurious adjoint source that corrupts the gradient near the
        # cut (matters for y-cut/2x2, where receivers at a fixed y leave whole
        # tile rows without receivers; x-cut with x-spread receivers never hit
        # it).
        if not self._own_rec_idx:
            self.record.zero_()
        # hand the DD-consistent ring to the backward params (a forward-only
        # capture has neither: fp.boundary_gpu is [] and fp.last_two is the
        # empty placeholder, because use_boundary_saving was never on)
        if self.bp is not None:
            self.bp.boundary_gpu = list(self.fp.boundary_gpu)
            # the rest of the store travels with the ring: the staged faces
            # and scales (storage='cpu'/'disk'), the fp32 staging of a scaled
            # dtype, and the compression workspace (whose live-chunk flags
            # and arena the backward reads)
            self.bp.boundary_cpu = list(self.fp.boundary_cpu)
            self.bp.boundary_staging = list(self.fp.boundary_staging)
            self.bp.boundary_compress = list(self.fp.boundary_compress)
            self.bp.u_last_two = self.fp.last_two
        # Return the SINGLE-CARD layout, (B, nt, nrec, nfield). The raw buffer
        # stays raw -- eq_driver.cuh TORCH_CHECKs record_out contiguous with
        # trailing dim nt -- so the permute happens here, at the Python boundary,
        # with the very helpers the single-card path uses (_c.Wrapper). Before
        # this, DD handed back (B, nrec, nt) / (nfield, B, nrec, nt) while
        # PropTorch returned (B, nt, nrec, nfield), so observed data from
        # anywhere other than the same ModelParallel -- a single-card modelling
        # run, a SEG-Y file -- did not line up, and the "two marked lines"
        # drop-in in docs/user-guide/parallel.md was not true.
        rec = _cuda_record_to_canonical(self.record)
        # .contiguous() inside that helper is a NO-OP when the permuted view is
        # already contiguous -- nrec == 1, i.e. a tile owning one real receiver,
        # or only the dummy partition_global_coords inserts -- and then ``rec``
        # is a VIEW of the live buffer that _prepare_call zeroes on the next
        # shot. That is exactly the aliasing the clone below has always been
        # here to prevent; it is now paid only when the permute did not already
        # pay it.
        if rec.data_ptr() == self.record.data_ptr():
            rec = rec.clone()
        return rec

    def _refuse_while_backward_pending(self):
        """Raise if a differentiable forward's backward has not run yet.

        The DD backward reconstructs the forward from the boundary ring,
        ``last_two`` and geometry this instance keeps for its LAST forward --
        one set, rewritten by every forward, ``no_grad`` ones included (the
        capture froze boundary saving on). A forward in between handed the
        pending backward this call's ring and source: ``u0 = ddp(...); u1 =
        ddp(...); (L0 + L1).backward()`` gave a wrong gradient with no error,
        and so did one ``no_grad`` forward before ``L0.backward()``. Unlike the
        single-domain impl='c' propagator, which gives such a call storage of
        its own, the DD capture binds one set of buffers into its compiled
        params and runners, so this refuses instead."""
        ref = self._pending_lease
        if ref is not None and ref() is not None:
            raise RuntimeError(
                "ModelParallel: the backward of an earlier differentiable forward on "
                "this instance has not run yet. Its gradient is reconstructed from the "
                "boundary ring and geometry the instance keeps for its LAST forward, so "
                "another forward now -- with or without torch.no_grad() -- would make "
                "that backward use this call's data instead. Run backward() on each "
                "forward's loss before the next forward (gradients accumulate in "
                ".grad), free the earlier output if you no longer need its gradient, "
                "or use a separate ModelParallel instance.")

    def _prepare_call(self, wavelet, sources_global, receivers_global, models):
        """Per-call forward setup shared by every step loop: slice the model (or
        reuse it for ``models=None``), partition the source/receiver coords to
        this tile, (re)capture or re-apply the geometry, rebind the model, set
        the cut-face mask, and zero the forward buffers. Returns the GLOBAL
        source tensor ``sg`` (the acoustic overlap path needs it to rule out a
        source sitting in a cut strip)."""
        if models is None:
            if not self._captured:
                raise RuntimeError(
                    "ModelParallel.forward(models=None) reuses the previously set "
                    "model, but no forward has run yet — pass models on the first "
                    "call.")
            tiles = None
        else:
            tiles = [self._slice_tile(m) for m in models]
        sg = torch.as_tensor(np.asarray(sources_global), dtype=torch.int64)
        rg = torch.as_tensor(np.asarray(receivers_global), dtype=torch.int64)
        # A 3-D coords array means source encoding, whose leading axis is 1.
        # Anything longer is what a caller writes when they mean "several
        # shots", and the single-domain propagator refuses it -- but the
        # partitioning below unions the owned sources of EVERY leading entry
        # into one array (``loc_s[mask_s]``, a boolean index that flattens) and
        # reads receivers and their ownership from index 0 alone.  So DD used to
        # accept the geometry and answer it as one fused supershot recorded at
        # the first entry's receivers, with no error and a plausible-looking
        # record.
        for name, arr in (("sources_global", sg), ("receivers_global", rg)):
            if arr.dim() == 3 and arr.shape[0] != 1:
                raise NotImplementedError(
                    f"{name} has {arr.shape[0]} leading entries; domain "
                    "decomposition solves ONE shot (or one encoded supershot) "
                    "per call, so it cannot answer this. Run the shots as "
                    "separate calls, put them on separate shot groups with "
                    "MeshTopology(shot_groups=...), or encode them into a "
                    "single supershot (leading axis 1)."
                )
        loc_s, mask_s = partition_global_coords(sg, self.topo, self.global_shape)
        loc_r, mask_r = partition_global_coords(rg, self.topo, self.global_shape)
        self._owns_src = bool(mask_s.any())
        self._own_rec_idx = torch.nonzero(mask_r[0], as_tuple=False).flatten().tolist()

        dummy = [1, 1] if self.ndim == 2 else [1, 1, 1]
        if self._owns_src:
            ls = loc_s[mask_s].reshape(1, -1, self.ndim).to(torch.int32).numpy()
            # Wavelet handling for the ENCODED SUPERSHOT case. A shared (nt,)
            # wavelet broadcasts to every owned source (unchanged). A PER-SOURCE
            # encoded wavelet (nsrc, nt) — B virtual sources each with its own
            # signed wavelet — must be subset to THIS tile's owned sources so it
            # aligns with `ls` (already subset by mask_s). Subset BEFORE the host
            # copy to avoid materialising the full (B, nt) array on CPU.
            if torch.is_tensor(wavelet):
                wsel = (wavelet[mask_s[0].to(wavelet.device)]
                        if wavelet.ndim == 2 else wavelet)
                wav = wsel.detach().cpu().numpy().astype(np.float32)
            else:
                wav = np.asarray(wavelet, dtype=np.float32)
                if wav.ndim == 2:
                    wav = wav[mask_s[0].cpu().numpy()]
            if wav.ndim == 2 and wav.shape[0] != ls.shape[1]:
                raise ValueError(
                    "ModelParallel encoded supershot: per-tile wavelet rows "
                    f"{wav.shape[0]} != owned sources {ls.shape[1]}")
        else:
            ls = np.array([[dummy]], dtype=np.int32)
            wav = np.zeros(self.nt, dtype=np.float32)
        if self._own_rec_idx:
            lr = loc_r[0, mask_r[0]].reshape(1, -1, self.ndim).to(torch.int32).numpy()
        else:
            lr = np.array([[dummy]], dtype=np.int32)

        geom_key = (ls.tobytes(), lr.tobytes(), wav.tobytes())
        if not self._captured:
            self._capture(wav, ls, lr, tiles, self._need_adjoint)
            self._geom_key = geom_key
        elif self._need_adjoint and self.bp is None:
            # LAZY ADJOINT PROMOTION: the first capture was forward-only and a
            # gradient is now wanted. It has to happen HERE -- before THIS
            # call's forward -- not at backward time: the boundary ring is
            # written BY the forward (see the save_forward_* calls in the CUDA
            # forwards) and fp.use_boundary_saving was frozen False when the
            # forward-only fp was captured, so a bp grafted on afterwards would
            # reconstruct from a ring nobody ever wrote (and stepped+BS
            # TORCH_CHECKs a non-empty boundary_gpu). Re-capture with THIS
            # call's geometry so _geom_key stays honest and _set_geometry is
            # not needed. Fires at most once per instance (bp is set after).
            if tiles is None:
                raise RuntimeError(
                    "ModelParallel's first grad-requiring call must pass "
                    "models=[...]: the forward-only first capture allocated no "
                    "adjoint buffers, so models=None has nothing to reuse.")
            # fast_halo keys exchangers by data_ptr and each one holds strip
            # VIEWS of the tensor it was built on -- a strong ref to that base.
            # The re-capture replaces fp.models and L_fwd, so a kept cache would
            # pin the superseded buffers for the process lifetime. Rebuilding is
            # rank-local (it only constructs P2POp objects, no collective) and
            # numerically inert (a pure strip copy-send/copy-recv).
            # _bwd_halo is still None -- no adjoint has run on this instance.
            self._fwd_halo = self._model_halo = None
            # Release the forward-only capture's forward state BEFORE the probe
            # allocates its own, so promotion never holds two full forward sets
            # at once. _captured goes False first so an OOM here leaves a clean
            # "capture again next call" state rather than a half-built one.
            self.fp, self.L_fwd, self.fwd_ws, self.record = None, [], [], None
            self._captured = False
            self._capture(wav, ls, lr, tiles, True)
            self._geom_key = geom_key
        elif (self._need_adjoint and self._layout_follows_grads()
              and self._grad_mask != self._capture_grad_mask):
            # A model the adjoint capture took as gradient-free now wants one, and
            # the compiled layout depends on it (AcousticBorn: vp's RWI gradient
            # binds the scattered field).  Re-capture, as the promotion above.
            if tiles is None:
                raise RuntimeError(
                    "ModelParallel: a model now requires grad that the capture "
                    "did not, so it must re-capture -- pass models=[...] on this "
                    "call (models=None reuses the old capture).")
            self._fwd_halo = self._model_halo = self._bwd_halo = None
            self._multi_group_cache = {}
            self.fp, self.bp = None, None
            self.L_fwd, self.fwd_ws, self.record = [], [], None
            self.L_adj, self.recon = [], []
            self.coupling, self.adj_coeffs = [], []
            self.gbufs, self.illum = [], []
            self.adj_ws = []
            self._captured = False
            self._capture(wav, ls, lr, tiles, True)
            self._geom_key = geom_key
        elif geom_key != self._geom_key:
            # source/receiver/wavelet changed since capture (multi-shot) — swap
            # them on the captured params; fixed geometry hits the cache (no-op).
            self._set_geometry(ls, lr, wav)
            self._geom_key = geom_key
        # Re-pad the runtime model + run the NCCL model-halo only when the caller
        # supplied a (possibly updated) model; models=None reuses the buffers.
        if tiles is not None:
            self._set_models(tiles)
        # ALL forward kernels are now cut-aware (in_pml uses phys_x0/x1 or
        # && !cut_*): the forward needs the mask too, else cut-side interior
        # cells fall into the zero-coeff PML branch and drift in the last ulp
        # against the single-domain reference (the asymmetric-pad invariant).
        self.fp.cut_face_mask = self.cut_mask
        # Zeroed per forward like the monolithic path's per-call buffers
        # (_c.py: transient forward wavefields, forward workspace and record
        # are fresh zeros on every call); here the captured bindings persist,
        # so the zeroing is explicit.  In place: the forward runner built by
        # _forward_loop copies fp by value at construction, so the tensors
        # bound at capture must stay the ones bound.
        for t in self.L_fwd:
            t.zero_()
        for t in self.fwd_ws:
            t.zero_()
        self.record.zero_()
        return sg

    # ------------------------------------------------- DDSpec interpreter
    _BUFS = {"fwd": "L_fwd", "adj": "L_adj", "recon": "recon",
             "coupling": "coupling", "coeffs": "adj_coeffs"}

    def _role_index(self, buf, roles):
        """Slot indices of ``buf`` whose slot-table role is in ``roles``.

        For ``recon`` the lookup is by NAME against the table's reconstruction
        tuple, so the trailing ``fv*_prev`` carries fall out of every group on
        their own: they are not bind slots, so they have no role to match.
        """
        t = self._table
        if buf == "recon":
            role_of = {sl.name: sl.role for sl in t.slots}
            return tuple(i for i, n in enumerate(t.recon)
                         if role_of.get(n) in roles)
        pool = t.slots if buf == "adj" else t._fwd()
        return tuple(i for i, sl in enumerate(pool) if sl.role in roles)

    def _tensors(self, ref, runner):
        if ref.at is not None:
            # one tensor per rotating block: exactly one for the single-field
            # families, both fields for a multi-field equation (LSRTM)
            return runner.at_all(ref.buf, ref.at)
        L = getattr(self, self._BUFS[ref.buf])
        if ref.slots is not None:
            return tuple(L[i] for i in ref.slots) if L else ()
        if ref.roles is None:
            return tuple(L)
        key = (ref.buf, ref.roles)
        idx = self._role_idx.get(key)
        if idx is None:
            idx = self._role_idx[key] = self._role_index(*key)
        return tuple(L[i] for i in idx)

    def _ship(self, halo, runner, grp):
        ts = [t for ref in grp.refs for t in self._tensors(ref, runner)]
        if not ts:
            return                       # a workspace this equation does not have
        if grp.batched:
            self._exchange_group(halo, ts)
        else:
            for t in ts:
                self._exchange(halo, t)

    def _loop_floor(self, L):
        """Lowest ``it`` the reverse loop executes.

        Boundary-tail truncation raises it: with ``tail_steps = K`` the strips
        cover forward steps ``[nt-K, nt)`` and the restore at reverse step
        ``it`` consumes the strip of step ``it - 1``, so the loop stops at
        ``bs_it0 + 1``. Derived from ``nt`` and the captured tail, both of which
        are identical on every rank -- which is what keeps the ranks' lockstep
        exchanges from leaving one of them waiting.
        """
        if not L.tail_truncatable:
            return L.floor
        tail = int(getattr(self.bp, "boundary_tail_steps", 0) or 0)
        bs_it0 = max(0, self.nt - tail) if tail > 0 else 0
        return max(L.floor, bs_it0 + 1 if bs_it0 > 0 else 0)

    def _run_dd_loop(self, L, runner, halo, preds=None):
        """Interpret one :class:`DDLoop` -- the generic DD time loop."""
        preds = preds or {}
        fwd = L.direction == "fwd"
        seg = (lambda it: (it + 1,)) if fwd else (lambda it: (it + 1, it))

        # Env-gated phase profiler.  A schedule with more than one phase per step
        # re-enters the compiled binding once PER PHASE, and a schedule the C
        # runner rejects (VRZ's coupling exchange) re-marshals the whole params
        # object every time -- 3 x nt full pybind entries.  This says how much of
        # the loop is that, versus the shipments, versus the kernels.
        import os as _os
        _prof = _os.environ.get("SWEEP_DD_PHASE_PROF") == "1"
        if _prof:
            import time as _t
            import torch as _torch
            _acc = {}

            def _tick(key, t0):
                if _device_type(self.dev) == "cuda":   # a host launch is done when it returns
                    _torch.cuda.synchronize()
                _acc[key] = _acc.get(key, [0.0, 0])
                _acc[key][0] += _t.perf_counter() - t0
                _acc[key][1] += 1

        for ph in L.prologue:
            runner.run(*seg(self.nt - 1), phase=ph.step_phase, advance=ph.advances)
            for grp in ph.after:
                self._ship(halo, runner, grp)

        floor = self._loop_floor(L)
        its = range(self.nt) if fwd else range(self.nt - 1, floor - 1, -1)
        last = L.phases[-1]
        for it in its:
            on_floor = (not fwd) and it == floor
            for ph in L.phases:
                if _prof:
                    import time as _t
                    _t0 = _t.perf_counter()
                runner.run(*seg(it), phase=ph.step_phase, advance=ph.advances)
                if _prof:
                    _tick(f"phase{ph.step_phase}", _t0)
                if on_floor and ph is last and L.drop_trailing_exchange_on_floor:
                    continue
                for grp in ph.after:
                    if grp.when is not None and not preds.get(grp.when, True):
                        continue
                    if _prof:
                        import time as _t
                        _t0 = _t.perf_counter()
                    self._ship(halo, runner, grp)
                    if _prof:
                        _tick(f"ship@{ph.step_phase}", _t0)
        if _prof and self.rank == 0:
            tot = sum(v[0] for v in _acc.values())
            print(f"[ddprof] {L.direction} loop, {len(its)} steps, total {tot:.1f}s", flush=True)
            for k in sorted(_acc):
                v = _acc[k]
                print(f"[ddprof]   {k:12s} {v[0]:8.1f}s  {100*v[0]/max(tot,1e-9):5.1f}%  "
                      f"{v[1]:7d} calls  {v[0]/max(v[1],1)*1e3:7.3f} ms/call", flush=True)

    def _run_dd_loop_overlapped(self, L, runner, halo):
        """Interpret a two-phase forward with the exchange on a comm stream.

        The only place in this file that knows about CUDA streams. Phase 1
        computes just the cut strips, the shipment starts on the comm stream,
        phase 2 computes the strict complement over it, and the join happens
        before the next step's phase 1. Bit-identical to the serial loop -- the
        strips carry the same values either way -- so ``overlap=False``
        selecting the serial variant is a usable reference, not a fallback.
        On a CPU device the same phases run without the stream.
        """
        p1, p2 = L.phases
        grp = p1.after[0]
        hs = halo["x"]          # eligibility implies x-only cuts, so one axis
        if _device_type(self.dev) != "cuda":
            # A CPU tile (host core over gloo) runs the same schedule with no
            # stream, and a process without CUDA cannot create one.  A host
            # launch has finished when it returns, so phase 1's strips are final
            # before exchange_start copies them; the P2P it posts progresses on
            # gloo's threads while phase 2 computes.
            for it in range(self.nt):
                runner.run(it + 1, phase=p1.step_phase, advance=p1.advances)
                (t,) = self._tensors(grp.refs[0], runner)
                view = self._halo_view(t, "x")
                hs.exchange_start(view)
                runner.run(it + 1, phase=p2.step_phase, advance=p2.advances)
                hs.exchange_finish(view)
            return
        if self._comm_stream is None:
            self._comm_stream = torch.cuda.Stream()
            self._comm_evt = torch.cuda.Event()
        comm, evt = self._comm_stream, self._comm_evt
        compute = torch.cuda.current_stream()
        for it in range(self.nt):
            runner.run(it + 1, phase=p1.step_phase, advance=p1.advances)
            evt.record()
            (t,) = self._tensors(grp.refs[0], runner)
            view = self._halo_view(t, "x")
            with torch.cuda.stream(comm):
                comm.wait_event(evt)
                hs.exchange_start(view)         # copy-send + P2P, no wait
            runner.run(it + 1, phase=p2.step_phase, advance=p2.advances)
            with torch.cuda.stream(comm):
                hs.exchange_finish(view)        # wait P2P + copy-recv
            compute.wait_stream(comm)

    def _forward_loop(self, fhalo, sg):
        """Run the equation's declared forward schedule.

        One loop for every family. Where a spec offers an overlapped variant,
        the driver takes it only if it can discharge that variant's proof
        obligation -- for acoustic, that no source sits within M of a cut line,
        because the source injection atomically adds into the very buffer the
        comm stream would be packing. Both variants are bit-identical.
        """
        ffac, _ = self.prop.equation._compiled_runner_factories()
        runner = SteppedBindingRunner(
            self.f_func, self.fp, self.L_fwd,
            psi_pairs=self._table.pairs(adjoint=False),
            u_blocks=self._table.u_blocks,
            c_factory=ffac)
        ov = self._spec.forward_overlapped
        if ov is not None and self._overlap_ok and self._src_away_from_cuts(sg):
            self._run_dd_loop_overlapped(ov, runner, fhalo)
        else:
            self._run_dd_loop(self._spec.forward, runner, fhalo)

    # -------------------------------------------------------------- gradient
    def _run_adjoint(self, adjoint_source_tile):
        """Internal VJP: run the DD backward for an adjoint source (raw CUDA
        layout, this tile's receivers) and return ``[grad_model_tile, ...]``
        (interior). Drives :class:`_DDForward.backward`; users get gradients via
        autograd (``loss.backward()`` / ``record.backward(gradient=adjoint)``),
        not by calling this directly."""
        if not self._captured:
            raise RuntimeError("forward() must run before the adjoint")
        if self.bp is None:
            raise RuntimeError(
                "ModelParallel has only a forward-only capture: the last "
                "forward ran with no grad-requiring model, so no boundary ring "
                "was saved and there is nothing to reconstruct the forward "
                "wavefield from. Re-run that forward with a requires_grad "
                "model (the autograd path promotes the capture automatically) "
                "before asking for the adjoint.")
        self.bp.adjoint_source = torch.as_tensor(
            adjoint_source_tile, device=self.dev, dtype=torch.float32)
        # Zeroed per backward like the monolithic path (_c.Wrapper.backward:
        # adjoint wavefields zero_()'d, grads_out / illum_out /
        # forward_wavefields fresh zeros, the workspace pool zeroed per call).
        # Every one of these stays the tensor bound on bp at capture -- the
        # persistent runner built below copies bp by value at construction,
        # so they are zeroed in place, never rebound.
        for t in (self.L_adj + self.recon + self.gbufs + self.illum
                  + self.coupling + self.adj_coeffs + self.adj_ws):
            t.zero_()
        self.bp.cut_face_mask = self.cut_mask
        bhalo = self._halo("_bwd_halo")

        with torch.no_grad():
            # One loop for every family. The schedule says which phases run,
            # what each ships, and which phase advances the buffer-role
            # counters -- so what used to be three hand-written loops behind a
            # vrz / acoustic / elastic branch is one interpreter reading three
            # declarations.
            #
            # The runner arguments unify too: adj_u_blocks and recon_u_blocks
            # are both the table's u_blocks, which is (0,) for the rotating
            # acoustic/VRZ lists and () for elastic's fixed slots -- exactly
            # what the three branches passed by hand.
            # The VRZ coupling schedules drive two or three phases per step.  The
            # SHARED template runner rejects step_phase != 0, so VRZ used to be
            # forced onto the per-call path -- and that path re-entered the
            # compiled binding 3 x nt times per iteration, rebuilding the whole
            # setup (negated adjoint source, 1/z, the CPML upload, the boundary
            # saver and its copy stream) on every entry: setup measured about
            # ten times the reverse step, most of the backward on a large 3-D
            # grid.  acoustic_vrz3d now ships its own
            # phase-aware persistent runner, so take whatever factory the
            # equation exposes; an equation without one still gets None here and
            # falls back to the per-call path unchanged.
            _, bfac = self.prop.equation._compiled_runner_factories()
            br = SteppedBackwardRunner(
                self.b_func, self.bp, self.L_adj, self.recon,
                adj_pairs=self._table.pairs(adjoint=True),
                adj_u_blocks=self._table.u_blocks,
                # by name against the recon list -- equals u_blocks for every
                # single-field family, (0, 3) for LSRTM's 3+3 reconstruction
                recon_u_blocks=self._table.recon_u_blocks,
                c_factory=bfac)
            # Runtime predicates a schedule may gate a shipment on. Only the
            # elastic backward declares one; an unused key costs nothing.
            _vel = ("vx", "vy", "vz")
            preds = {"inj_cross": (
                any(t in _vel for t in self.prop.source_type)
                or any(t not in _vel for t in self.prop.receiver_type))}
            self._run_dd_loop(self._spec.backward, br, bhalo, preds)

        # crop the runtime model grad to the physical tile interior (z is
        # FS-aware: top pad = M under free surface; cut-side x-pad grad belongs
        # to the neighbour and is dropped — proven in test_dd_*_backward).
        ztop = self.ztop
        nz = self.global_shape[0]
        if self.ndim == 2:
            interior = (..., slice(ztop, ztop + nz), slice(self.lo, self.hi))
        else:
            interior = (..., slice(ztop, ztop + nz),
                        slice(self.lo_y, self.hi_y), slice(self.lo, self.hi))
        # model grads follow the declared grad_wavelet prefix
        model_grads = self.gbufs[self._ngrad_prefix:]
        out = [g[interior].clone() for g in model_grads]
        # Shot-parallel: with shot_groups>1 each group ran a DIFFERENT shot on
        # the SAME tile, so the FWI gradient (a sum over shots) needs the per-
        # tile gradients summed across the shot process group (the shot_groups
        # ranks sharing this (yi,xi) tile). One all_reduce per model leaves every
        # rank holding the shot-summed tile gradient. Pure model-parallel
        # (shot_groups==1) skips it.
        if (self.topo.shot_groups > 1 and self.mesh is not None
                and self.mesh.shot_pg is not None):
            import torch.distributed as dist
            for g in out:
                dist.all_reduce(g, op=dist.ReduceOp.SUM, group=self.mesh.shot_pg)
        return out

    def _tile_memory_strategy(self):
        """The wrapped propagator's boundary strategy, re-stated for one tile.

        Only the knobs that apply to the chosen storage are passed on.  The
        staging trio (transfer_interval / ring_buffers / pinned_memory) is
        meaningless for ``storage='gpu'`` and ``BoundaryOptions.__post_init__``
        rejects it there, so re-emitting whatever was inherited turned a config
        the legacy dict route accepted into a construction error -- including
        a gpu baseline that sets the staging knobs for every storage.
        """
        kwargs = dict(
            # inherited from the wrapped prop (PropTorch memory= API);
            # gpu/fp32 by default, or fp16/bf16/int8 / cpu for finer grids.
            storage=self._bstorage,
            storage_dtype=self._bdtype,
            # tail truncation shrinks each tile's boundary ring to the last
            # tail_steps steps (None = full length); the C++ side indexes it in
            # shifted saved-step coordinates either way.
            tail_steps=self._btail or None,
        )
        if self._bstorage != "gpu":
            # batching + ring depth decide whether the staged copies can
            # overlap compute at all; 1/1 serialises them per step.
            kwargs["transfer_interval"] = self._bti
            kwargs["ring_buffers"] = self._bring
        if self._bstorage == "cpu":
            kwargs["pinned_memory"] = self._bpinned
        if self._bstorage == "disk":
            kwargs["disk_async_read"] = bool(self._bcfg.get("disk_async_read", False))
        # Ring compression (BoundarySaving.compress), inherited per tile like the
        # dtype; its budget only where a storage reads it.
        if self._bcfg.get("compress"):
            kwargs["compress"] = self._bcfg["compress"]
            if self._bstorage != "disk":
                kwargs["compress_budget"] = float(self._bcfg.get("compress_budget", 0.75))
        return BoundarySaving(**kwargs)

    @property
    def own_receiver_indices(self):
        """Global receiver indices (caller's receiver order) whose traces this
        rank's tile record carries — set by the last forward's geometry, empty
        before any call.  Ownership is a partition of the global receiver list
        across the tile grid, so per-rank misfits over these traces sum to the
        global misfit (see the dd_fwi examples' partition assert)."""
        return tuple(getattr(self, "_own_rec_idx", ()) or ())

    # ---------------------------------------------------------------- gather
    def gather_record(self, tile_record):
        """Assemble this shot group's record on the group root (None elsewhere).

        The gather is per shot group, not world-wide: with ``shot_groups > 1``
        every group runs a DIFFERENT shot through the same tile grid, so ranks
        sharing a tile coordinate carry the same global receiver indices with
        different shots' traces.  The root is global rank
        ``shot_group * py * px``, which is rank 0 for the single-group case the
        guides describe.  See :func:`sweep.parallel.gather_tile_records`.

        Layout-agnostic on purpose: nrec is axis -2 both in the raw CUDA record
        and in the canonical ``(B, nt, nrec, nfield)`` one, so this needs no
        change when :meth:`forward` hands back the latter.
        """
        if self.world == 1:
            return tile_record
        return gather_tile_records(tile_record, self._own_rec_idx, self.mesh)
