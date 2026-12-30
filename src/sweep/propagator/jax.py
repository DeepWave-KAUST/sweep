from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from sweep.core.arguments import warn_deprecated_spelling
from sweep.propagator.base import PropBase
from sweep.propagator.options import (
    BoundarySaving,
    Ckpt,
    Full,
    as_memory_strategy,
    resolve_memory_strategy,
)
from sweep.sources.jax import SourceJax
from sweep.receivers.jax import ReceiverJax
from sweep.utils.jax import edge_pad


class _RolloutSetup(NamedTuple):
    """Per-call state shared by every rollout flavor (plain scan, chunked
    checkpointing, boundary saving) — built once in ``_prepare_rollout``."""
    wavelet: jnp.ndarray          # (nsrc?, nt), float32
    nt: int
    batch_size: int
    src: SourceJax
    rec: ReceiverJax
    receivers: jnp.ndarray        # offset receiver coords (B, nrec, ndim)
    wavefields: tuple             # zero-initialized fields, one per name
    snapshots: object             # buffer when return_wavefield, else None
    snapshot_targets: object      # jnp targets when return_wavefield, else None
    snapshot_indices: list
    source_idx_at: list           # static wavefield indices of source fields
    receiver_idx_at: list         # static wavefield indices of receiver fields


def _normalize_jax_backend(backend):
    """``PropJax`` is the ``backend='jax'`` propagator; the keyword exists so
    the two propagators share one call signature (``PropTorch(...,
    backend='torch')`` / ``PropJax(..., backend='jax')``).  ``None`` means
    'jax'.  Anything else is a misrouted request, not a typo to ignore."""
    if backend is None:
        return "jax"
    name = str(backend).lower()
    if name != "jax":
        raise ValueError(
            f"Unsupported PropJax backend {backend!r}. Expected backend='jax'. "
            "Use PropTorch for backend='torch'."
        )
    return name


class PropJax(PropBase):
    """JAX wave propagator: a functional ``lax.scan`` time loop with plain
    autodiff gradients and optional memory strategies.

    ``backend`` is accepted for symmetry with :class:`PropTorch`; only
    ``'jax'`` (or ``None``) is valid.

    Memory strategies (mutually exclusive -- resolved ONCE at construction by
    ``options.resolve_memory_strategy``, the same resolver PropTorch uses, so
    a contradictory request such as ``memory=BoundarySaving()`` together with
    ``use_ckpt=True`` is refused there rather than carried to call time):

    * ``memory=Full()`` / ``use_ckpt=False`` — differentiate through the scan
      tape (XLA stores the activations it needs; largest memory, fastest
      backward);
    * ``memory=Ckpt(chunks=...)`` / ``use_ckpt=True`` (the jax default when
      nothing is requested) — chunked ``jax.checkpoint`` rematerialisation;
    * ``memory=BoundarySaving(...)`` — boundary saving:
      O(nt × ring) residuals with a reverse-time reconstructing custom VJP
      (see ``_jax_boundary_saving``; ~3x-forward backward cost, the right
      trade at large grids).

    Performance notes:

    * Wrap the loss/gradient in ONE ``jax.jit`` per propagator instance and
      reuse it (build prop -> jit once -> iterate); for jit'd forward-only
      modelling use :meth:`__call_forward__`.
    * ``scan_unroll>1`` unrolls the time loop: launch-bound small grids gain
      (~1.2-1.3x at 512^2 with ``scan_unroll=4``, gradients bit-identical);
      bandwidth-bound large grids lose a few percent — keep the default 1.
    """

    def __init__(self, *args, backend=None, memory=None, scan_unroll=1,
                 **kwargs):
        # ``backend=`` has to be consumed HERE: PropBase refuses every keyword
        # it does not know (that is what catches typos), so the documented
        # ``PropJax(..., backend='jax')`` would otherwise be a TypeError.
        backend = _normalize_jax_backend(backend)
        # Deprecation warnings fire at the boundary the caller crosses (same
        # as PropTorch); below this point the legacy dict is the internal wire
        # format PropBase reads, so warning there would warn about the new API.
        if "boundary_saving_config" in kwargs:
            warn_deprecated_spelling(
                "boundary_saving_config={...}",
                "memory=BoundarySaving(...) / Full() / Ckpt(...)")
        if kwargs.get("use_ckpt") is not None:
            warn_deprecated_spelling(
                "use_ckpt=",
                "memory=Ckpt(...) for use_ckpt=True, memory=Full() (or "
                "memory=BoundarySaving(...)) for use_ckpt=False")
        if memory is not None:
            # Full()/BoundarySaving()/Ckpt() are the current spelling; a legacy
            # MemoryOptions or dict is normalised (and warned about) once, on
            # what the CALLER passed.
            memory = as_memory_strategy(memory)
        # ONE resolution of the gradient-memory mode, BEFORE construction, by
        # the resolver PropTorch uses.  ``memory=BoundarySaving()`` together
        # with ``use_ckpt=True`` is a contradiction and is refused here.  It
        # used to build -- PropBase recorded 'ckpt' from the flag and
        # _apply_memory_options then overwrote it with 'boundary' -- and only
        # the forward noticed.  With no request at all the jax default stays
        # 'ckpt', as it always was.
        strategy = resolve_memory_strategy(
            "jax", memory, kwargs.get("use_ckpt"),
            kwargs.get("boundary_saving_config"))
        kwargs["use_ckpt"] = (strategy == "ckpt")

        super().__init__(*args, **kwargs)
        if self.location_interp is not None:
            raise NotImplementedError(
                "location_interp is implemented for PropTorch (impl='c' and 'eager'), "
                "not for PropJax.")
        self.backend = backend
        self._bs_options = None
        # lax.scan unroll factor for the time loop (forward and the
        # boundary-saving reverse scan).  Launch-bound small grids gain
        # substantially (512^2: ~1.6x at unroll=2-4); bandwidth-bound large
        # grids lose a few percent — hence default 1.
        self._scan_unroll = int(scan_unroll)
        self._set_memory_strategy(strategy)
        if memory is None and strategy == "ckpt":
            self._refuse_host_checkpoints(self.ckpt_storage)     # the legacy ckpt_storage=
        if memory is not None:
            self._apply_memory_options(memory)
        elif strategy == "boundary":
            # Legacy dict route (boundary_saving_config={'enabled': True}).
            # PropBase records the strategy, but the jax rollout only switches
            # driver through ``_bs_options`` -- wire it, or the run reports
            # 'boundary' and differentiates through the scan tape.
            cfg = self.boundary_saving_config
            self._enable_boundary_saving_from(
                storage=cfg.get("storage", "gpu"),
                storage_dtype=cfg.get("storage_dtype", "fp32"),
                tail_steps=cfg.get("tail_steps"))
        self._assert_built_strategy(strategy)

    def _apply_memory_options(self, memory):
        """Apply a memory strategy -- ``Full()`` / ``BoundarySaving(...)`` /
        ``Ckpt(...)``, the impl-agnostic API shared with PropTorch (a legacy
        ``MemoryOptions`` or dict is normalised first).  The three are mutually
        exclusive: each sets the single ``memory_strategy`` and the
        boundary-saving driver together, so the object never holds two answers
        to one question.
        """
        memory = as_memory_strategy(memory)
        if isinstance(memory, Full):
            self._bs_options = None
            self._set_memory_strategy("full")
        elif isinstance(memory, BoundarySaving):
            self._enable_boundary_saving_from(
                storage=memory.storage, storage_dtype=memory.storage_dtype,
                tail_steps=memory.tail_steps)
        elif isinstance(memory, Ckpt):
            if memory.mode != "chunk":
                raise ValueError("JAX checkpointing supports mode='chunk' only.")
            self._refuse_host_checkpoints(memory.storage)
            self._bs_options = None
            self._set_memory_strategy("ckpt")
            if memory.chunks:
                self.ckpt_chunks = memory.chunks
        else:
            raise TypeError(
                "memory= expects Full(), BoundarySaving(...) or Ckpt(...).")

    @staticmethod
    def _refuse_host_checkpoints(storage):
        """``jax.checkpoint`` keeps the chunk inputs where they were computed."""
        if storage != "gpu":
            raise NotImplementedError(
                f"PropJax checkpointing does not implement Ckpt(storage={storage!r}): "
                "jax.checkpoint keeps the checkpoints on the device, so the option would be "
                "accepted and ignored. Use memory=Ckpt(chunks=...) or memory=BoundarySaving() "
                "with PropJax, or PropTorch, which implements storage='cpu'.")

    def _enable_boundary_saving_from(self, *, storage="gpu",
                                     storage_dtype="fp32", tail_steps=None):
        """What the jax boundary-saving path implements, refused up front: the
        ring stays on device (no cpu/disk staging) and the backward is
        full-length (no ``tail_steps`` truncation).  Accepting and ignoring
        either would report one strategy and compute another."""
        if storage != "gpu":
            raise ValueError(
                "JAX boundary saving keeps the ring storage on device "
                "(BoundarySaving(storage='gpu')); cpu/disk staging is "
                "available on the torch paths."
            )
        if tail_steps:
            raise NotImplementedError(
                "JAX boundary saving does not implement tail_steps (truncated "
                "backward); it would be accepted and ignored, returning a "
                "full-length gradient. Use PropTorch impl='c' for "
                f"tail_steps={tail_steps!r}."
            )
        self.enable_boundary_saving(True, storage_dtype=storage_dtype)
        self._set_memory_strategy("boundary")

    def _assert_built_strategy(self, strategy):
        """The built state must agree with the resolved strategy (the jax twin
        of PropTorch's ``_assert_backend_matches_strategy``).  The strategy is
        one attribute and the boundary driver another, and a drift between
        them is silent: the run would measure one and report the other."""
        bs_on = self._bs_options is not None
        if self.memory_strategy != strategy or bs_on != (strategy == "boundary"):
            raise RuntimeError(
                f"PropJax resolved gradient-memory strategy {strategy!r} but "
                f"built {self.memory_strategy!r} with boundary saving "
                f"{'on' if bs_on else 'off'}."
            )

    def enable_boundary_saving(self, flag=True, mode=None, storage_dtype="fp32"):
        """Route the rollout through boundary-saving reconstruction (see
        ``_jax_boundary_saving``) instead of differentiating through the scan
        tape.  Mirrors ``PropTorch.enable_eager_boundary_saving``.  ``mode``
        forces a reverse driver ('swap2nd' | 'substep'); None auto-dispatches
        on the equation's time scheme.  ``storage_dtype`` ('fp32' | 'fp16' |
        'bf16') compresses the saved ring only — compute stays FP32."""
        if flag and storage_dtype not in ("fp32", "fp16", "bf16"):
            raise NotImplementedError(
                "JAX boundary saving supports storage_dtype 'fp32'/'fp16'/'bf16' "
                f"(got {storage_dtype!r}); int8 is only on the torch paths."
            )
        self._bs_options = (
            {"mode": mode, "storage_dtype": storage_dtype} if flag else None
        )

    def _forward_bs(self, wavefields, models, wavelet, src, rec,
                    source_indices, receiver_indices, nt, batch_size):
        """Boundary-saving rollout: O(nt × ring) residual memory via a custom
        VJP whose backward reconstructs the forward wavefield in reverse time
        (``_jax_boundary_saving``)."""
        from sweep.propagator import _jax_boundary_saving as jbs

        cfg = jbs.build_config(
            equation=self.equation,
            wavefield_specs=self._wavefield_spec_index,
            wavefield_names=self.wavefield_names,
            dt=self._dt,
            h=jnp.asarray(self._grid_spacing, dtype=jnp.float32),
            shape=tuple(wavefields[0].shape),
            ndim=self.ndim,
            abcn=self.abcn,
            pml_pad=tuple(self.pml_pad),
            halo=self._runtime_fd_halo(),
            nt=nt,
            S0=wavefields,
            src=src,
            rec=rec,
            source_indices=source_indices,
            receiver_indices=receiver_indices,
            batch_size=batch_size,
            models=models,
            free_surface=getattr(self, "free_surface", False),
            forced_mode=self._bs_options.get("mode"),
            storage_dtype=self._bs_options.get("storage_dtype", "fp32"),
            scan_unroll=self._scan_unroll,
        )
        propagate = jbs.make_propagate(cfg)
        rec_seq = propagate(tuple(models), wavelet)    # [nt, B, nrec, ntype]
        return jnp.transpose(rec_seq, (1, 0, 2, 3))

    def pad_model(self, d, padding=None):
        """Edge-replicate-pad a model to the runtime (PML + halo) shape.

        Named ``pad_model`` rather than ``pad``: ``PropBase.__init__`` binds
        the per-edge PML widths to ``self.pad`` (a tuple), which would shadow
        a method of that name and make every ``__call__`` raise
        ``TypeError: 'tuple' object is not callable``.

        Uses ``edge_pad`` (a custom-VJP pad whose backward slices the
        cotangent back out) — the differentiable-path default used by
        ``__call__``.

        Args:
            padding: per-axis pad widths; ``None`` uses the runtime padding.
        """
        if padding is None:
            padding = self._runtime_padding()
        else:
            padding = tuple(padding)
        padding = self._spatial_pad_pairs(padding)
        padding = (((0,0),)*(d.ndim-self.ndim)+padding)
        # edge_pad's custom VJP slices the cotangent back out (plain jnp.pad
        # would also differentiate, but through a scatter); see utils/jax.py.
        return edge_pad(d, padding)

    def jaxpad(self, d, padding=None):
        """Edge-replicate-pad with plain ``jnp.pad`` (no custom VJP).

        Used by ``__call_forward__`` so a forward-only computation can be
        ``jax.jit``-ed without going through ``edge_pad``'s custom-VJP
        machinery.

        Args:
            padding: per-axis pad widths; ``None`` uses the runtime padding.
        """
        if padding is None:
            padding = self._runtime_padding()
        else:
            padding = tuple(padding)
        padding = self._spatial_pad_pairs(padding)
        padding = (((0,0),)*(d.ndim-self.ndim)+padding)
        return jnp.pad(d, padding, mode='edge')
    
    def set_parameters(self, model):
        assert len(self.model_names) == len(model), f'Model parameters must be the same length as the model names, got {len(model)} and {len(self.model_names)}'
        for name, data in zip(self.model_names, model):
            setattr(self, name, jnp.array(data))

    def _resolve_snapshot_times(self, nt, return_wavefield, snapshot_times, snapshot_interval):
        if not return_wavefield:
            return []
        if snapshot_times is not None and snapshot_interval is not None:
            raise ValueError("Use either snapshot_times or snapshot_interval, not both.")
        if snapshot_times is not None:
            times = sorted({int(t) for t in snapshot_times})
        elif snapshot_interval is not None:
            interval = int(snapshot_interval)
            if interval < 1:
                raise ValueError("snapshot_interval must be >= 1.")
            times = list(range(0, nt, interval))
        else:
            times = list(range(nt))

        for t in times:
            if t < 0 or t >= nt:
                raise ValueError(f"Snapshot time {t} is outside valid range [0, {nt - 1}].")
        return times
    
    def _prepare_rollout(self, wavelet, sources, receivers, return_wavefield,
                         adj, **kwargs):
        """Normalize the user-facing inputs and allocate the per-call state
        every rollout flavor needs: PML/ABC setup, wavelet/coordinate
        conversion, source/receiver operators, zero wavefields, and the
        snapshot buffer.  Returns a :class:`_RolloutSetup`."""
        snapshot_times = kwargs.pop("snapshot_times", None)
        snapshot_interval = kwargs.pop("snapshot_interval", None)
        kwargs.setdefault('fd_pad', self._runtime_fd_pad())
        kwargs.setdefault('shape', self._runtime_shape())
        self.init_abc(**kwargs)
        if getattr(self.equation, 'setup_pml', None):
            self.equation.setup_pml(self.pml_type)
        mode, batch_size, nsrc_per_shot, _, source_encoding = self._normalize_io(
            wavelet, sources, receivers
        )

        wavelet = jnp.atleast_2d(jnp.array(wavelet, dtype=jnp.float32))
        nt = wavelet.shape[-1]
        snapshot_indices = self._resolve_snapshot_times(
            nt, return_wavefield, snapshot_times, snapshot_interval
        )
        self.snapshot_times_last = tuple(snapshot_indices)

        shape_wavefield = (batch_size, 1) + self._runtime_shape()

        coord_offset = jnp.asarray(self._runtime_coord_offset(), dtype=jnp.int32)
        sources = jnp.array(self._curvilinear_coords(sources, "source"), dtype=jnp.int32) + coord_offset
        receivers = jnp.array(self._curvilinear_coords(receivers, "receiver"), dtype=jnp.int32) + coord_offset

        # Same checkerboard-suppression stencil as the torch eager path (see
        # ``equation.source_receiver_stencil``); None keeps point behaviour.
        sr_stencil = getattr(self.equation, "source_receiver_stencil", None)
        src = SourceJax(sources, shape_wavefield, source_encoding, adj,
                        spread_kernel=sr_stencil)
        rec = ReceiverJax(receivers, gather_kernel=sr_stencil)

        for name in self.wavefield_names:
            setattr(self, name, jnp.zeros(shape_wavefield, dtype=jnp.float32))
        wavefields = tuple(getattr(self, name) for name in self.wavefield_names)

        if return_wavefield:
            snapshots = jnp.zeros(
                (len(snapshot_indices), len(self.wavefield_names), batch_size, 1) + self.shape,
                dtype=jnp.float32,
                device=jax.devices('cpu')[0],
            )
            snapshot_targets = jnp.asarray(snapshot_indices + [nt], dtype=jnp.int32)
        else:
            snapshots = None
            snapshot_targets = None

        source_idx_at = [self.wavefield_names.index(t) for t in self.source_type]
        receiver_idx_at = [self.wavefield_names.index(t) for t in self.receiver_type]

        return _RolloutSetup(
            wavelet=wavelet, nt=nt, batch_size=batch_size, src=src, rec=rec,
            receivers=receivers, wavefields=wavefields, snapshots=snapshots,
            snapshot_targets=snapshot_targets, snapshot_indices=snapshot_indices,
            source_idx_at=source_idx_at, receiver_idx_at=receiver_idx_at,
        )

    def forward_base(self,
                     wavelet,
                     sources,
                     receivers,
                     models=None,
                     return_wavefield=False,
                     adj=False,
                     wave_equation=None,
                     aux_args=tuple(),
                     **kwargs,):
        """Forward pass of the wave equation.

        See :meth:`PropBase._normalize_io` for accepted ``wavelet`` /
        ``sources`` / ``receivers`` shapes (modes A1, A2, B).
        """
        setup = self._prepare_rollout(
            wavelet, sources, receivers, return_wavefield, adj, **kwargs
        )
        wavelet, nt, batch_size = setup.wavelet, setup.nt, setup.batch_size
        src, rec, receivers = setup.src, setup.rec, setup.receivers
        wavefields, snapshots = setup.wavefields, setup.snapshots
        snapshot_targets = setup.snapshot_targets
        source_idx_at = setup.source_idx_at
        receiver_idx_at = setup.receiver_idx_at

        self.models_padded = models
        step_args = (self._dt, jnp.asarray(self._grid_spacing, dtype=jnp.float32), None)

        if self._bs_options is not None:
            if adj:
                raise NotImplementedError(
                    "Boundary saving with adj=True is not supported on the JAX path."
                )
            if return_wavefield:
                raise ValueError(
                    "return_wavefield=True is not supported with boundary saving."
                )
            if self.use_ckpt:
                raise ValueError(
                    "Boundary saving and chunk checkpointing are mutually exclusive."
                )
            if wave_equation is not None or aux_args:
                raise NotImplementedError(
                    "Boundary saving supports the equation's default func only."
                )
            return self._forward_bs(
                wavefields, models, wavelet, src, rec,
                source_idx_at, receiver_idx_at, nt, batch_size,
            )

        chunk_size = int(max(1, self.ckpt_chunks))
        num_chunks = (nt + chunk_size - 1) // chunk_size
        wave_equation = self.equation.func if wave_equation is None else wave_equation

        zero_rec = jnp.zeros(
            (batch_size, receivers.shape[1], len(self.receiver_type)),
            dtype=jnp.float32
        )
        num_snapshots = len(setup.snapshot_indices)

        def step_fn_single(carry, it):
                
            wavefields, step_args, snapshots, snapshot_pos = carry
            dt, h, b = step_args

            time = it if not adj else nt - it - 1
            # Forward propagation
            wavefields = list(wave_equation(wavefields, models, dt, h, b, *aux_args))
            # Add source — static per-field indexing.  A traced-index scatter
            # into the stacked (nwf, ...) array (the previous jnp.take /
            # .at[sidxs].set form) copies EVERY field each step (~43% of the
            # step time at 2048^2); per-field .at adds touch only the source
            # field and are bit-identical.
            for sidx in source_idx_at:
                wavefields[sidx] = src(wavefields[sidx], wavelet[..., time])
            # Save snapshots
            if snapshots is not None:
                wavefields_arr = jnp.stack(wavefields, axis=0)
                should_save = jnp.logical_and(
                    snapshot_pos < num_snapshots,
                    snapshot_targets[snapshot_pos] == it,
                )

                def save_snapshot(state):
                    snap_buf, snap_idx = state
                    cropped = self._crop_runtime_halo(wavefields_arr)
                    snap_buf = snap_buf.at[snap_idx].set(cropped)
                    return snap_buf, snap_idx + 1

                snapshots, snapshot_pos = jax.lax.cond(
                    should_save,
                    save_snapshot,
                    lambda state: state,
                    (snapshots, snapshot_pos),
                )

            # Record receivers — stack only the receiver fields, not all nwf.
            wf_sel = jnp.stack([wavefields[i] for i in receiver_idx_at], axis=0)
            def one_channel(wf):
                y = rec(wf)
                return y.reshape(batch_size, -1, y.shape[-1])
            all_rec = jax.vmap(one_channel)(wf_sel)
            rec_t = jnp.transpose(all_rec, (1, 2, 0, 3))[..., 0]

            return (tuple(wavefields), step_args, snapshots, snapshot_pos), rec_t


        def step_fn_single_with_skip(carry, it):

            def do_step(c):
                return step_fn_single(c, it)

            def skip_fn(c):
                return c, zero_rec
            
            carry, rec_t = jax.lax.cond(it < nt, do_step, skip_fn, carry)

            return carry, rec_t

        def run_chunk(carry, chunk_start):
            chunk_record = jnp.zeros(
                (chunk_size, batch_size, receivers.shape[1], len(self.receiver_type)),
                dtype=jnp.float32,
            )

            def body_fn(local_i, state):
                current_carry, current_record = state
                t = chunk_start + local_i
                next_carry, rec_t = step_fn_single_with_skip(current_carry, t)
                current_record = current_record.at[local_i].set(rec_t)
                return next_carry, current_record

            return jax.lax.fori_loop(
                0,
                chunk_size,
                body_fn,
                (carry, chunk_record),
            )

        checkpointed_run_chunk = jax.checkpoint(run_chunk)

        def chunked_step_fn(carry, chunk_idx):
            chunk_start = chunk_idx * chunk_size
            return checkpointed_run_chunk(carry, chunk_start)
        
        initial = (wavefields, step_args, snapshots, jnp.array(0, dtype=jnp.int32))
        step_fn = step_fn_single if not self.use_ckpt else chunked_step_fn
        num_steps = num_chunks if self.use_ckpt else nt
        unroll = self._scan_unroll if not self.use_ckpt else 1
        final, rec_seq = jax.lax.scan(
            step_fn, initial, jnp.arange(num_steps), unroll=unroll
        )

        n = num_steps * chunk_size if self.use_ckpt else nt
        rec_seq = rec_seq.reshape(n, batch_size, receivers.shape[1], len(self.receiver_type))
        record = jnp.transpose(rec_seq, (1, 0, 2, 3))[:, :nt, :, :]

        return record if not return_wavefield else (record, final[2])
    
    def forward(
        self,
        wavelet,
        sources,
        receivers,
        models=None,
        return_wavefield=False,
        adj=False,
        wave_equation=None,
        aux_args=tuple(),
        **kwargs,
    ):
        return self.__call__(
            wavelet,
            sources,
            receivers,
            models=models,
            return_wavefield=return_wavefield,
            adj=adj,
            wave_equation=wave_equation,
            aux_args=aux_args,
            **kwargs,
        )

    def _curvilinear_coords(self, coords, role):
        """Physical source / receiver indices on a boundary-fitted grid's
        rows (``PropBase._place_on_curvilinear``, as the eager path places
        them); untouched on a Cartesian grid."""
        if self.curvilinear_grid is None:
            return coords
        return np.asarray(self._place_on_curvilinear(np.asarray(coords), role).cpu())

    def _curvilinear_models_jax(self, models):
        """``PropBase._curvilinear_models`` on jax arrays: the physical-grid
        models sampled on the boundary-fitted grid's rows, with the same
        tables and the same linear weights (differentiable).  The identity on
        a Cartesian or flat grid."""
        grid = self.curvilinear_grid
        if grid is None or self.topography is None:
            return models
        i0, i1, w, cols = (np.asarray(t) for t in self._curvilinear_model_tables(grid))
        out = []
        for m in models:
            m = jnp.asarray(m)
            a, b = m[..., i0, cols], m[..., i1, cols]
            out.append(a + jnp.asarray(w, dtype=m.dtype) * (b - a))
        return out

    def __call__(
        self,
        wavelet,
        sources,
        receivers,
        models=None,
        return_wavefield=False,
        adj=False,
        wave_equation=None,
        aux_args=tuple(),
        **kwargs,
    ):
        from sweep.initial_state import refuse_state_keys
        refuse_state_keys(kwargs, "PropJax")
        models = models if models is not None else self.parameters()
        models = self._curvilinear_models_jax(models)
        models = [self.pad_model(para, self._runtime_padding()) for para in models]
        return self.forward_base(
            wavelet,
            sources,
            receivers,
            models=models,
            return_wavefield=return_wavefield,
            adj=adj,
            wave_equation=wave_equation,
            aux_args=aux_args,
            **kwargs,
        )
    
    def __call_forward__(self,*args, **kwargs):
        """ This function is useful when you want to compile forward modeling.
        """
        models = kwargs.pop("models", None)
        models = models if models is not None else self.parameters()
        models = self._curvilinear_models_jax(models)
        models = [self.jaxpad(para, self._runtime_padding()) for para in models]
        return self.forward_base(*args, models=models, **kwargs)
