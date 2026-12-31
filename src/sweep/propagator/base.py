import inspect
import warnings

import numpy as np
from sweep.parallel.pml import dd_cut_face_mask, dd_cut_pad
from sweep.core.arguments import (
    merge_legacy_boundary_kwargs,
    refuse_free_surface_if_anisotropic,
    resolve_boundary_spec,
    normalise_spacing,
    resolve_device,
)
from sweep.core import geometry, validation
from sweep.core import topography as topography_
from sweep.equations.fields import build_field_index, format_field_specs
from sweep.equations._edges import (
    normalize_free_surface,
    normalize_pad,
    is_top_only_or_none,
    refuse_free_plate,
    torch_pad_order,
    fs_faces_to_c_bitmask,
)
from sweep.propagator.options import BOUNDARY_DEFAULTS, CKPT_DEFAULTS, PROP_DEFAULTS, check_boundary_compress
from sweep.propagator import offgrid

class PropBase:

    # Which equation flag gates an image-method topography staircase on this
    # impl; the compiled backend overrides it with the _c spelling.
    _IMAGE_TOPO_FLAG = "supports_image_topography"

    def __init__(self,
                 equation,
                 shape,
                 source_type=None,
                 receiver_type=None,
                 abcn=PROP_DEFAULTS.abcn,
                 free_surface=PROP_DEFAULTS.free_surface,
                 topography=None,
                 topo_method='auto',
                 dh=PROP_DEFAULTS.dh,
                 dt=PROP_DEFAULTS.dt,
                 dev=PROP_DEFAULTS.dev,
                 device=None,
                 use_ckpt=PROP_DEFAULTS.use_ckpt,
                 ckpt_chunks=CKPT_DEFAULTS.chunks,
                 ckpt_mode=CKPT_DEFAULTS.mode,
                 ckpt_num=CKPT_DEFAULTS.count,
                 ckpt_storage=CKPT_DEFAULTS.storage,
                 ckpt_pinned_memory=CKPT_DEFAULTS.pinned_memory,
                 pml_type=None,
                 nt=PROP_DEFAULTS.nt,
                 B=PROP_DEFAULTS.batch_size,
                 allow_growth=PROP_DEFAULTS.allow_growth,
                 boundary_saving_config=None,
                 boundary_buffer=None,
                 location_interp=None,
                 hicks_halfwidth=None,
                 **kwargs):
        """Base class for the Propagator

        Args:
            equation (class): The wave equation class from sweep.equations
            shape (tupel or list): The shape of the model
            source_type (list, optional): List of strings for the source type. Defaults to [].
            receiver_type (list, optional): List of strings for the receiver type. Defaults to [].
            abcn (int, optional): The number of layers of absorbing boundary conditions. Defaults to 50.
            free_surface (bool, optional): If the model has a free surface. Defaults to False.
            topography (array_like, optional): Irregular free-surface
                topography — a 1-D integer array of length ``nx_phys``
                giving the per-column surface row index in the physical
                grid (``0`` = top of physical domain).  When given, a
                free surface is **implicit** — you do NOT need to set
                ``free_surface=True``.  The surface is the staircase
                image method; the propagator's PML layout is auto-set
                to match.  For a boundary-fitted elastic surface use
                :class:`ElasticCurvilinear`.  Defaults to ``None``.
            topo_method (str, optional): The surface scheme used when
                ``topography`` is given: ``'auto'`` (default) and
                ``'image'`` both select the staircase image method --
                Acoustic uses Mittet 2002 vacuum cells, Elastic the
                Robertsson 1996 odd-parity stress mirror -- and set
                ``free_surface=True`` internally (top PML suppressed).
                ``'apm'`` was removed and raises.

                Ignored when ``topography is None``.  Legacy:
                ``free_surface=True + topography`` (without
                ``topo_method``) still selects image method, with a
                ``DeprecationWarning``.
            location_interp (str, optional): How a source or receiver at
                fractional grid indices is put on the grid. ``None``
                (default): coordinates must be whole grid indices, and a
                fractional one raises. ``'linear'``: bilinear / trilinear
                weights on the 2 points per axis around it. ``'hicks'``: the
                Kaiser-windowed sinc of Hicks (2002) on ``2 * hicks_halfwidth``
                points per axis. A point on the grid stays one point either
                way. Applied by ``PropTorch.forward``
                (see :mod:`sweep.propagator.offgrid`).
            hicks_halfwidth (int, optional): Half-width of the ``'hicks'``
                weights, 1 to 10; default 4 (8 points per axis). Only read
                with ``location_interp='hicks'``.
            dh (float or sequence, optional): Grid spacing in model-axis order.
                For 2D use ``(dz, dx)`` and for 3D use ``(dz, dy, dx)``.
                Defaults to 10..
            dt (float, optional): Time step (seconds). Defaults to 0.002.
            dev (str, optional): Deprecated alias for ``device``. Defaults to None.
            device (str | torch.device, optional): The device to run the simulation on.
                When None, the equation's device is used. Preferred over ``dev``.
            use_ckpt (bool | None, optional): Deprecated request for /
                exclusion of the checkpointing mode (``PropTorch`` and
                ``PropJax`` warn on it).  The gradient-memory mode is a
                three-way choice (full / boundary / ckpt) resolved by
                ``options.resolve_memory_strategy``; pass
                ``memory=Full()`` / ``BoundarySaving(...)`` / ``Ckpt(...)``.
                None (default) picks
                the backend default: 'boundary' for impl='c', 'ckpt' for
                eager/jax.
            ckpt_chunks (int, optional): The number of time steps to chunk for checkpointing. Defaults to 100.
            ckpt_mode (str, optional): Checkpointing mode. "chunk" stores periodic checkpoints and
                replays each chunk, while "recursive" stores a fixed number of checkpoints and
                recursively recomputes intermediate states. Defaults to "chunk".
            ckpt_num (int, optional): Number of persistent checkpoints to save when
                ckpt_mode="recursive". Defaults to 0.
            ckpt_storage (str, optional): Store CUDA checkpoints on "gpu" or "cpu".
                CPU storage uses host memory to reduce device-memory pressure.
            ckpt_pinned_memory (bool, optional): Use pinned host memory when
                ckpt_storage="cpu". Defaults to True for CPU checkpoint storage.
            pml_type (str, optional): The type of PML to use. **You almost
                never need to set this** — leave it ``None`` and the propagator
                falls back to ``equation.default_pml_type``, which is the only
                CPML formulation each equation ships. The kwarg exists for
                advanced experiments (e.g. ``Acoustic1st`` accepts ``'spml'``
                in addition to its default ``'cpmls'``). A value outside
                ``equation.supported_pml`` raises ``ValueError``. Possible
                string values across the codebase: ``'cpmlr'``, ``'cpmls'``,
                ``'spml'``. Defaults to None.
            nt (int, optional): The number of time steps. Defaults to -1, which means it will be determined by the length of the source time function.
            B (int, optional): The batch size for the simulation. Defaults to 1.
            allow_growth (bool, optional): Whether to allow GPU memory growth. Defaults to True.
            boundary_saving_config (dict, optional): Legacy dict spelling of
                ``memory=BoundarySaving(...)``, which is what to pass to
                ``PropTorch`` (it warns on this dict). The keys mirror the
                ``BoundarySaving`` fields -- ``enabled``, ``storage`` ('gpu',
                'cpu' or 'disk'), ``transfer_interval``, ``pinned_memory``,
                ``ring_buffers``, ``disk_dir``, ``disk_async_read``,
                ``storage_dtype``, ``tail_steps`` -- with the same per-storage
                defaults (storage='cpu': transfer_interval=64,
                pinned_memory=True). Defaults to None: the backend's default
                strategy, which on impl='c' is boundary saving with a GPU ring
                (full storage for equations without compiled boundary saving).
            boundary_buffer (int, optional): Number of sigma=0 cells between the
                physical box and the PML ramp on every absorbing face. None
                (default) gives the equation the buffer its boundary-saving
                reconstruction needs (none for pointwise imaging), under every
                memory strategy, so all of them solve the same grid. An explicit
                value is honoured, but boundary saving refuses one below the
                need, and a non-zero buffer cannot be combined with
                ``topography=`` yet.  For the second-order equations on
                impl='eager', and on PropJax, boundary saving leaves an
                error on the outermost ``M`` to ``M + 1``
                cells next to an absorbing face (``M = spatial_order // 2``;
                large only for ``AcousticVRR``), which the default keeps;
                ``boundary_buffer=M + 1`` moves it onto buffer cells, whose
                gradient is cropped, at the cost of moving the PML ramp out
                by ``M + 1`` cells.  See "Boundary saving next to the PML" in
                docs/user-guide/memory.md.
        """
        
        self.equation = equation
        if pml_type is None:
            # Each WaveEquation subclass declares its own default_pml_type;
            # see e.g. ElasticTTISG → 'cpmls', most acoustics → 'cpmlr'.
            pml_type = equation.default_pml_type
        supported = getattr(equation, "supported_pml", None)
        if supported is not None and pml_type not in supported:
            # A kernel reads the profiles positionally, so a formulation the
            # equation was not written for reaches it with the wrong count or
            # layout -- the compiled elastic core aborts the process on it.
            raise ValueError(
                f"{type(equation).__name__} does not support pml_type={pml_type!r}; "
                f"supported: {list(supported)}. Leave pml_type unset to use its "
                f"default, {equation.default_pml_type!r}.")
        if getattr(self.equation, 'setup_pml', None):
            self.equation.setup_pml(pml_type)
        self.wavefield_names = equation.wavefields
        self.model_names = equation.models
        self.wavefield_specs = list(getattr(equation, "field_specs", []))
        self._wavefield_spec_index = build_field_index(self.wavefield_specs)
        self.shape = shape
        self.ndim = len(shape)
        # Physical (pre-pad) shape: self.shape is overwritten with the padded
        # runtime shape below, so retain it for a strategy wrapper (e.g.
        # sweep.parallel.ModelParallel) that reads a built propagator's
        # global-problem spec. (dh/dt are already registered as buffers later.)
        self._shape_phys = tuple(int(s) for s in shape)
        self.dev = resolve_device(device, dev, equation)
        # ---- Per-edge boundary spec (free surface + PML thickness) ----------
        # ``free_surface`` and ``abcn`` accept the historical scalar/bool forms
        # as well as per-edge specs; both normalise to canonical axis-major
        # tuples ``(z_lo, z_hi, [y_lo, y_hi,] x_lo, x_hi)``.  ``free_surface=True``
        # with a scalar ``abcn`` reproduces the old top-only layout bit-for-bit.
        self._abcn_arg = abcn
        self.fs_faces, self.pad, self.abcn = resolve_boundary_spec(
            free_surface, abcn, self.ndim, equation, topography,
            normalize_free_surface=normalize_free_surface,
            normalize_pad=normalize_pad,
            is_top_only_or_none=is_top_only_or_none,
            refuse_free_plate=refuse_free_plate,
        )
        # Resolve topo_method + free_surface BEFORE PML padding is
        # computed.  Two separate flags come out:
        #   ``self.free_surface``           — physical: model has a free
        #     surface (any topo + ``True`` flag).  This is the user-facing
        #     attribute.
        #   ``self._image_method_active``   — implementation: CUDA / Python
        #     kernels should use the image-method PML layout (top PML
        #     suppressed) AND the odd-parity z-derivative mirror at the
        #     surface row.  ``True`` only when method == 'image'.
        self._topo_method, self.free_surface, self._image_method_active = (
            self._resolve_topo_method(
                topography=topography,
                topo_method=topo_method,
                free_surface=any(self.fs_faces),
            )
        )
        # ``topography=`` implies a free surface even with free_surface=False --
        # the image method, an isotropic construction.
        refuse_free_surface_if_anisotropic(
            equation, self.free_surface, "implied by topography=")
        # A topography STAIRCASE (not a flat free surface) needs the equation
        # to actually apply ``_topo_rows_runtime`` / the kernel-side rows;
        # accepting it otherwise silently models a flat surface.  The flag name
        # is per-impl (``_IMAGE_TOPO_FLAG``).
        if topography is not None and self._topo_method == 'image' \
                and not getattr(equation, self._IMAGE_TOPO_FLAG, False):
            hint = getattr(equation, "image_topography_hint", None)
            raise NotImplementedError(
                f"topography= with the image method is not implemented by "
                f"{type(equation).__name__} on this impl "
                f"({self._IMAGE_TOPO_FLAG} is False)."
                + (f" {hint}" if hint else "")
            )
        # ``_resolve_topo_method`` can turn the TOP free surface on implicitly
        # (topography= implies an image-method free surface even with
        # free_surface=False).  Fold that back into the canonical fs_faces/pad so
        # the per-edge padding layout suppresses the top PML accordingly.  Gate
        # on ``topography is not None``:
        # topography is the ONLY reason to add a top free surface the user didn't
        # ask for — a plain per-edge request like ``free_surface=['left']`` must
        # NOT get a spurious top free surface (which would drop the top PML).
        if topography is not None and self._image_method_active and not self.fs_faces[0]:
            self.fs_faces = (True,) + tuple(self.fs_faces[1:])
            self.pad = normalize_pad(self._abcn_arg, self.fs_faces, self.ndim)
        self._dh, self._grid_spacing = normalise_spacing(dh, self.ndim, shape)
        self._dt = float(dt)
        # None = unspecified; the torch entry points always pass a resolved
        # bool (see options.resolve_memory_strategy).  Direct PropBase / JAX
        # construction keeps the historical checkpointing default.  Held raw
        # here because the strategy needs the boundary config too, which is not
        # built yet -- it is derived once, below.
        _ckpt_requested = True if use_ckpt is None else bool(use_ckpt)
        self.ckpt_chunks = ckpt_chunks
        self.ckpt_mode = ckpt_mode
        self.ckpt_num = ckpt_num
        self.ckpt_storage, self.ckpt_pinned_memory = self._normalize_checkpoint_config(
            ckpt_storage,
            ckpt_pinned_memory,
        )
        self.pml_type = pml_type

        self.nt = nt
        self.B = B
        self.allow_growth = allow_growth
        # NOT warned here: by this point ``boundary_saving_config`` is the
        # INTERNAL wire format -- PropTorch translates memory=BoundarySaving()
        # into exactly this dict, so warning here would warn about the new API.
        # The warning belongs at the entry point the caller crosses.
        boundary_saving_config = merge_legacy_boundary_kwargs(
            kwargs, boundary_saving_config)

        self.boundary_saving_config = self._normalize_boundary_saving_config(boundary_saving_config)
        # ONE piece of state for the gradient-memory mode. ``use_ckpt`` used to
        # be an independent flag that happened to agree with the boundary
        # config; the two could drift, and a drift is silent -- the run measures
        # one strategy and reports the other.
        self._memory_strategy = (
            "ckpt" if _ckpt_requested
            else ("boundary" if self.boundary_saving_config.get("enabled") else "full"))
        self.transfer_interval = self.boundary_saving_config["transfer_interval"]
        self.boundary_on_cpu = (self.boundary_saving_config["storage"] == "cpu")
        self.use_pinned_memory = self.boundary_saving_config["pinned_memory"]

        # Optional sweep.parallel.ModelParallelMesh; when set, init_abc routes
        # through rank-local PML widths and source/receiver / model tile work
        # is performed in subclasses. None = single-rank behaviour (unchanged).
        self.model_parallel = kwargs.pop('model_parallel', None)
        self.location_interp, self.hicks_halfwidth = offgrid.validate_location_interp(
            location_interp, hicks_halfwidth)
        if self.location_interp is not None:
            if getattr(equation, "is_curvilinear", False):
                raise NotImplementedError(
                    "location_interp is not supported on a curvilinear grid: its source and "
                    "receiver rows are already fractional and go on the nearest grid row.")
            if self.model_parallel is not None:
                raise NotImplementedError(
                    "location_interp is not supported with model_parallel: a receiver's "
                    "grid points can fall on different tiles.")
        if kwargs:
            # Every named option and every legacy spelling has been consumed by
            # now, so anything left is a typo -- swallowing it silently turns
            # e.g. free_surfce=True into a flat-surface run that looks fine.
            raise TypeError(
                f"{type(self).__name__} got unexpected keyword arguments: "
                f"{sorted(kwargs)}")

        # Keep the equation object aware of geometry-dependent boundary
        # behavior.  ``equation.free_surface`` is the image-method-layout
        # flag (used by the Python eager step to decide whether to apply
        # the top-row image mirror).
        self.equation.free_surface = self._image_method_active
        # Per-edge free-surface faces (canonical axis-major bool tuple).  Migrated
        # equations (Acoustic / Elastic 2-D) read this; legacy equations ignore it
        # and keep using the top-only ``free_surface`` bool above.
        self.equation.fs_faces = self.fs_faces
        # C-side bitmask (SolverContext axis order 0=z,1=y,2=x) for impl='c'.
        self._fs_faces_c = fs_faces_to_c_bitmask(self.fs_faces, self.ndim)
        self.equation.abcn = self.abcn
        if getattr(self.equation, "pd", None) is not None and hasattr(self.equation.pd, "set_spacing"):
            self.equation.pd.set_spacing(self._grid_spacing)

        self.source_type = self._resolve_field_types(source_type, role="source")
        self.receiver_type = self._resolve_field_types(receiver_type, role="receiver")

        # PML / free-surface layout, PER EDGE.  Each face's pad is its PML width
        # (``self.pad``, axis-major, with free-surface faces forced to 0 — their
        # halo holds the image mirror); the stencil halo is added later in
        # ``_runtime_padding``.  ``self.padding`` is in torch pad order (last
        # spatial axis first), as every consumer has always assumed.  For the
        # top-only default this reproduces ``padding_z=(0, abcn)`` bit-for-bit.
        #
        # A model-parallel mesh contributes a SECOND, independent reason for a
        # 0 pad: a cut (neighbour-facing) face gets no PML, only the stencil
        # halo, because :class:`HaloExchange` supplies those cells.  That is the
        # cut-aware compact padding — interior tiles no longer waste an ``abcn``
        # pad on every split face.  ``build_rank_pml_widths`` returns the SAME
        # axis-major ``[z_lo, z_hi, (y_lo, y_hi,) x_lo, x_hi]`` layout as
        # ``self.pad``, so the two combine face-by-face with ``min``: a face is
        # thin if EITHER the per-edge layout says so (free surface, or an
        # explicitly thinner pad) or the mesh says it is cut.  Without a mesh
        # ``self.pad`` is left exactly as ``normalize_pad`` produced it.
        self.pad = dd_cut_pad(self.model_parallel, self.pad, self.abcn, self.ndim)

        # ---- sigma=0 buffer between the physical box and the PML ------------
        # ``self.pml_pad`` is the damping-ramp width per face (what the CPML
        # profiles, the boundary Layout and the C side see); ``self.pad`` is
        # the tensor pad = ramp + buffer, and drives the runtime shape, the
        # coordinate shift and the gradient crop.  The buffer cells are plain
        # interior cells whose gradient is cropped away, so a boundary-saving
        # shell placed at THEIR outer edge is never read by the gradient of a
        # physical cell: the storage-noise rim lands in the buffer.  Faces
        # without a ramp (free surface, DD cut) get no buffer.
        self.pml_pad = tuple(self.pad)
        self.boundary_buffer = self._resolve_boundary_buffer(boundary_buffer, topography)
        self.pad = tuple(p + self.boundary_buffer if p > 0 else 0 for p in self.pml_pad)

        self.padding_z = (self.pad[0], self.pad[1])
        self.padding = torch_pad_order(self.pad, self.ndim)
        self.shape_nopad = tuple([w+2*self.equation.so for w in self.shape])
        self.shape = tuple(
            self.shape[ax] + self.pad[2*ax] + self.pad[2*ax + 1]
            for ax in range(self.ndim)
        )
        self.shape_cuda = tuple([s+self.equation.so for s in self.shape])

        # DD cut-face bitmask (x_lo=1, x_hi=2, y_lo=16, y_hi=32; z is never
        # split in v1). Passed to the boundary Layout so its phys_* bounds
        # match this (possibly asymmetric) pad. 0 = single domain.
        self._dd_cut_mask = dd_cut_face_mask(self.model_parallel, self.ndim)

        # Topography is processed AFTER self.shape is PML-padded so the
        # runtime-coord conversion can compute the final padded surface row.
        self._process_topography(topography)

        self._set_call_signature()

    def _resolve_topo_method(self, *, topography, topo_method, free_surface):
        """Resolve topo method, physical free-surface state, and image-method
        layout flag.

        New semantics (post-refactor):

        * ``free_surface=True`` (no topo)  → flat free surface (image method).
        * ``free_surface=False`` (no topo) → no free surface, full PML.
        * ``topography=`` given             → free surface is ON regardless
          of the ``free_surface`` flag; the method is the image method.
        * ``topo_method='apm'``                                       → error
          (removed).

        Returns
        -------
        (method, free_surface_physical, image_method_active) :
            (str | None, bool, bool)

        ``method``                — ``'image'`` or ``None``.
        ``free_surface_physical`` — user-facing flag: does the model have a
                                    free surface at all?
        ``image_method_active``   — implementation flag: should kernels use
                                    image-method PML layout (top PML
                                    suppressed) and the odd-parity
                                    z-derivative mirror?  Only true when
                                    ``method == 'image'``.
        """
        return topography_.resolve_topo_method(
            topography=topography, topo_method=topo_method,
            free_surface=free_surface,
            # is_curvilinear is an INSTANCE attribute with no class-level
            # default, so the getattr default is what every non-curvilinear
            # equation relies on.
            is_curvilinear=bool(getattr(self.equation, 'is_curvilinear', False)),
            equation_name=type(self.equation).__name__,
        )

    def _process_topography(self, topography):
        """Validate and store irregular free-surface topography.

        ``topography=`` takes a 1-D ``(nx_phys,)`` integer array of
        per-column surface row indices, which the image-method / vacuum
        staircase (Mittet 2002 / Robertsson 1996) installs as
        ``_topo_rows_runtime``.

        Curvilinear equations (``equation.is_curvilinear``) consume the
        per-column elevation independently of the dispatch above.
        """
        # Reset all topo-related attributes.
        self.topography = None
        self._topo_rows_runtime = None
        self.equation.topography = None
        self.equation._topo_rows_runtime = None

        if topography is None:
            # Curvilinear equations need an identity-metric grid even
            # for flat topo, otherwise ``step`` raises.
            if getattr(self.equation, "is_curvilinear", False):
                self._attach_curvilinear_metrics(
                    topography=None, halo=self.equation.so // 2
                )
            return

        if self.ndim not in (2, 3):
            raise NotImplementedError(
                "topography support is currently limited to 2-D and 3-D "
                f"propagators (got ndim={self.ndim})."
            )

        import torch

        topo_input = torch.as_tensor(topography)

        # Resolve physical extents from the runtime shape + image-method-
        # layout flag (image suppresses the top PML).  ``self.shape`` is laid
        # out as (nz, nx) for 2-D and
        # (nz, ny, nx) for 3-D — z is always axis 0.
        if self._image_method_active:
            nz_phys = self.shape[0] - self.abcn
        else:
            nz_phys = self.shape[0] - 2 * self.abcn
        if self.ndim == 2:
            nx_phys = self.shape[1] - 2 * self.abcn
            ny_phys = None
            phys_extent = (nz_phys, nx_phys)
        else:
            ny_phys = self.shape[1] - 2 * self.abcn
            nx_phys = self.shape[2] - 2 * self.abcn
            phys_extent = (nz_phys, ny_phys, nx_phys)

        # Curvilinear path: the boundary-fitted grid does not need the
        # surface to land on grid rows, and forcing it to would turn a
        # smooth hill into a staircase that radiates grid-scale energy.
        # Keep the caller's (possibly fractional) row positions and skip
        # the integer canonicalisation the image method needs.
        if getattr(self.equation, "is_curvilinear", False):
            topo_curv = topo_input.reshape(-1).to(torch.float64)
            if topo_curv.numel() != nx_phys:
                raise ValueError(
                    f"2-D curvilinear topography must have one entry per "
                    f"physical column: got {topo_curv.numel()}, expected "
                    f"{nx_phys}")
            self.topography = topo_curv
            self.equation.topography = topo_curv
            self._attach_curvilinear_metrics(
                topography=topo_curv.cpu().numpy(),
                halo=self.equation.so // 2,
            )
            return

        # Validated surface rows: 2-D (nx_phys,), 3-D (ny_phys, nx_phys).
        topo_row_phys = self._canonicalise_topography(topo_input, *phys_extent)

        if self._topo_method == 'image':
            self._populate_image_method_topography(topo_row_phys)
        else:
            # _resolve_topo_method should never let us get here with
            # topography != None and method == None, but guard anyway.
            raise RuntimeError(
                f"Internal error: topography given but _topo_method is "
                f"{self._topo_method!r}"
            )

    def _canonicalise_topography(self, topo_input, *phys_extent):
        return topography_.canonicalise_topography(topo_input, *phys_extent)

    def _populate_image_method_topography(self, topo_row_phys):
        """Set the runtime surface rows for the image-method / vacuum path.

        The build is in :func:`sweep.core.topography.build_image_method_topo_rows`;
        the four assignments stay here because they are this propagator taking
        ownership of the equation's runtime binding -- see that module's note on
        the mutation boundary.
        """
        topo_runtime = topography_.build_image_method_topo_rows(
            topo_row_phys,
            abcn=self.abcn,
            halo=self.equation.so // 2,
            # truthiness `or`, not `is not None` -- preserved verbatim
            device=getattr(self.equation, "device", None) or self.dev,
        )
        self.topography = topo_row_phys
        self._topo_rows_runtime = topo_runtime
        self.equation.topography = topo_row_phys
        self.equation._topo_rows_runtime = topo_runtime

    # -- curvilinear geometry helpers --------------------------------------

    @property
    def curvilinear_grid(self):
        """The :class:`~sweep.utils.curvilinear.CurvilinearGrid` in use, or
        ``None`` for a Cartesian propagator."""
        return getattr(self, "_curvilinear_grid", None)

    def to_computational(self, x_phys, z_phys):
        """Physical ``(ix, iz)`` grid indices -> computational ``(xi, eta)``.

        Where a physical position lands on the boundary-fitted grid, whose
        rows count from the surface down and are ``D(x)/(nz - 1)`` metres
        each, not ``dh``. Sources and receivers do NOT need it: they are
        physical indices and the propagator maps them itself (to the nearest
        computational row; see :meth:`_place_on_curvilinear`). Returns
        fractional indices.
        """
        grid = self.curvilinear_grid
        if grid is None:
            return float(x_phys), float(z_phys)
        return grid.physical_to_computational(x_phys, z_phys)

    def _place_on_curvilinear(self, coords, role):
        """``coords`` -- physical grid indices -- as a curvilinear equation
        consumes them; untouched on a Cartesian grid.

        Sources and receivers are physical grid indices for every equation:
        ``[ix, iz]``, ``iz`` in rows of ``dh`` below the top of the model and
        fractional if need be (a surface rarely sits on a row). The
        boundary-fitted grid counts its rows from the surface down, one of
        them ``D(x)/(nz - 1)`` metres, so the index is mapped here, to the
        nearest computational row: the grid's point source. A point up to one
        row above the surface the grid uses -- it smooths an integer
        staircase, so a receiver put on an integer surface row can sit a
        fraction of a row above it -- goes on the surface row; higher up is
        the air, and that is refused, as is anything outside the model.
        """
        grid = self.curvilinear_grid
        if grid is None:
            return coords
        import torch

        t = coords if torch.is_tensor(coords) else torch.as_tensor(np.asarray(coords))
        c = t.detach().cpu().double().numpy()
        x, z = c[..., 0], c[..., -1]
        ix = np.rint(x)
        bad = np.abs(x - ix) > 1e-6
        if bad.any():
            raise ValueError(
                f"{role} columns must be whole grid indices on a curvilinear "
                f"grid (its columns do not move); got x = {x[bad][0]}")
        bad = (ix < 0) | (ix > grid.nx_phys - 1) | (z > grid.nz_phys - 1 + 1e-6)
        if bad.any():
            raise ValueError(
                f"{int(bad.sum())} {role}(s) outside the {grid.nz_phys} x "
                f"{grid.nx_phys} model, e.g. [{x[bad][0]:g}, {z[bad][0]:g}]")
        surf = np.asarray(grid.h_surface.detach().cpu(), dtype=np.float64) / float(grid.dh)
        s = surf[ix.astype(np.int64)]
        bad = z < s - 1.0
        if bad.any():
            raise ValueError(
                f"{int(bad.sum())} {role}(s) above the surface, e.g. "
                f"[{x[bad][0]:g}, {z[bad][0]:g}] where the surface is row "
                f"{s[bad][0]:.2f}. Sources and receivers are physical grid "
                f"indices (rows of dh from the top of the model): put them at "
                f"or below the surface row of their column.")
        _, eta = grid.physical_to_computational(ix, z)
        out = c.copy()
        out[..., 0] = ix
        out[..., -1] = np.rint(np.asarray(eta, dtype=np.float64))
        return torch.as_tensor(out.astype(np.int64), device=t.device)

    def _curvilinear_snapshots(self, snapshots):
        """Snapshots of a curvilinear run on the Cartesian grid, in place.

        The boundary-fitted grid stores row ``k`` of column ``x`` at depth
        ``k * D(x)/(nz - 1)`` below the surface, so its raw snapshots have the
        surface on row 0 everywhere and a stretched column under it. Each
        Cartesian row is mapped to its (fractional) computational row and
        interpolated linearly between the two around it; the cells above the
        surface are the air and hold 0, as the image method's vacuum does.
        The layout is the one a Cartesian propagator returns -- the model
        plus its PML pads, whose columns take the edge column's surface, as
        the padded metrics do. A flat curvilinear grid is the identity and is
        returned as it is.
        """
        grid = self.curvilinear_grid
        if grid is None or self.topography is None:
            return snapshots
        import torch

        i0, i1, w, keep = self._curvilinear_snapshot_tables(grid)
        cols = torch.arange(i0.shape[1]).expand_as(i0)
        for k in range(snapshots.shape[0]):
            s = snapshots[k]
            a, b = s[..., i0, cols], s[..., i1, cols]
            snapshots[k] = torch.where(keep, a + w * (b - a), torch.zeros_like(a))
        return snapshots

    def _curvilinear_snapshot_tables(self, grid):
        """``(i0, i1, w, keep)`` over the snapshot grid ``self.shape``: the two
        computational rows around each Cartesian cell, the weight of the
        lower one, and which cells are below the surface and inside the
        computed rows. Cached per grid."""
        import torch

        cached = getattr(self, "_curv_snap_tables", None)
        if cached is not None and cached[0] is grid:
            return cached[1]
        nz_rt, nx_rt = self.shape
        top = 0 if self._image_method_active else self.abcn
        left = self.abcn
        surf = np.asarray(grid.h_surface.detach().cpu(), dtype=np.float64) / float(grid.dh)
        s = surf[np.clip(np.arange(nx_rt) - left, 0, grid.nx_phys - 1)][None, :]
        p = (np.arange(nz_rt, dtype=np.float64) - top)[:, None]   # Cartesian row in the model
        depth = (grid.nz_phys - 1) - s
        eta = (p - s) * (grid.nz_phys - 1) / depth + top          # computational row, runtime
        keep = (p >= s) & (eta <= nz_rt - 1)
        eta = np.clip(eta, 0.0, nz_rt - 1)
        i0 = np.floor(eta).astype(np.int64)
        tables = (torch.as_tensor(i0),
                  torch.as_tensor(np.minimum(i0 + 1, nz_rt - 1)),
                  torch.as_tensor(eta - i0, dtype=torch.float32),
                  torch.as_tensor(keep))
        self._curv_snap_tables = (grid, tables)
        return tables

    def _curvilinear_models(self, models):
        """Physical-grid models on the boundary-fitted grid's rows.

        Models are given on the Cartesian grid, as for every other equation:
        row ``z`` is ``z * dh`` below the top of the model. Computational row
        ``k`` of column ``x`` sits ``k * D(x)/(nz - 1)`` below the surface,
        so each column is sampled there, linearly between the two physical
        rows around it -- differentiably: the gradient comes back on the
        physical grid, through the transpose of this interpolation, and the
        rows above the surface, which no computational row samples, get none.
        Between the surface and the first row at or below the surface the
        caller gave, the model is that row's: the rows above it are the air,
        whatever they hold, and the grid's surface is smoothed from an integer
        one, so it can sit a little higher. A flat grid is the identity and
        the models are returned as they are.
        """
        grid = self.curvilinear_grid
        if grid is None or self.topography is None:
            return models
        import torch

        i0, i1, w, cols = self._curvilinear_model_tables(grid)
        out = []
        for m in models:
            d = m.device
            a, b = m[..., i0.to(d), cols.to(d)], m[..., i1.to(d), cols.to(d)]
            out.append(a + w.to(device=d, dtype=m.dtype) * (b - a))
        return out

    def _curvilinear_model_grad(self, grad):
        """The transpose of :meth:`_curvilinear_models`: a gradient on the
        grid's rows as the gradient of the physical-grid model."""
        if self.curvilinear_grid is None or self.topography is None:
            return grad
        import torch

        with torch.enable_grad():
            x = torch.zeros_like(grad, requires_grad=True)
            (y,) = self._curvilinear_models([x])
            (g,) = torch.autograd.grad(y, x, grad)
        return g

    def _curvilinear_model_tables(self, grid):
        """``(i0, i1, w, cols)`` over the model grid: the two physical rows
        around each computational row and the weight of the lower one.
        Cached per grid."""
        import torch

        cached = getattr(self, "_curv_model_tables", None)
        if cached is not None and cached[0] is grid:
            return cached[1]
        nz, nx = grid.nz_phys, grid.nx_phys
        s = np.asarray(grid.h_surface.detach().cpu(), dtype=np.float64)[None, :] / float(grid.dh)
        k = np.arange(nz, dtype=np.float64)[:, None]
        z = s + k * ((nz - 1) - s) / (nz - 1)                     # physical row of row k
        wet = np.ceil(np.asarray(self.topography.cpu(), dtype=np.float64) - 1e-4)
        z = np.clip(np.maximum(z, wet[None, :]), 0.0, nz - 1)
        i0 = np.floor(z).astype(np.int64)
        tables = (torch.as_tensor(i0),
                  torch.as_tensor(np.minimum(i0 + 1, nz - 1)),
                  torch.as_tensor(z - i0, dtype=torch.float32),
                  torch.arange(nx).expand(nz, nx))
        self._curv_model_tables = (grid, tables)
        return tables

    def _attach_curvilinear_metrics(self, topography, halo):
        """Build a :class:`CurvilinearGrid` from ``topography`` (physical
        nx-long array, ``None`` for flat) and attach padded metric
        tensors to ``self.equation``."""
        from sweep.utils.curvilinear import CurvilinearGrid

        if self.ndim != 2:
            raise NotImplementedError(
                "Curvilinear path only supports 2-D propagators (got "
                f"ndim={self.ndim})."
            )

        nz_phys = self.shape[0] - (self.abcn if self._image_method_active else 2 * self.abcn)
        nx_phys = self.shape[1] - 2 * self.abcn
        device = getattr(self.equation, "device", None) or self.dev

        grid = CurvilinearGrid(
            topography=topography,
            nz_phys=nz_phys,
            nx_phys=nx_phys,
            dh=float(self._grid_spacing[-1]),
            device="cpu",   # build on CPU; move to device after padding
        )

        # Pad metrics to runtime shape using edge replication. The
        # runtime shape is ``self.shape + 2 * halo`` per axis, with
        # padding pattern ``(pad_x_left, pad_x_right, pad_z_top, pad_z_bottom)``.
        if self._image_method_active:
            pad_z_top, pad_z_bot = halo, self.abcn + halo
        else:
            pad_z_top = pad_z_bot = self.abcn + halo
        pad_x_left = pad_x_right = self.abcn + halo
        pad_runtime = (pad_x_left, pad_x_right, pad_z_top, pad_z_bot)
        padded = grid.padded_metrics(pad_runtime)

        if getattr(self.equation, "backend", "torch") == "jax":
            # the grid builds torch tensors; a jax step cannot multiply them
            import jax.numpy as jnp
            padded = {k: jnp.asarray(v.detach().cpu().numpy()) for k, v in padded.items()}
        elif device is not None:
            try:
                padded = {k: v.to(device) for k, v in padded.items()}
            except (RuntimeError, TypeError):
                pass

        self.equation.set_curvilinear_metrics(
            alpha=padded["alpha"],
            metric_pηη=padded["metric_pηη"],
            metric_pη=padded["metric_pη"],
            d_eta=grid.d_eta,
        )
        # Also expose α_xi, α_eta, β for elastic; safely ignored by
        # acoustic which doesn't need them.
        self.equation._curv_beta = padded["beta"]
        self.equation._curv_alpha_xi = padded["alpha_xi"]
        self.equation._curv_alpha_eta = padded["alpha_eta"]
        # ``h_prime`` is the 1-D surface slope along ξ, padded to the
        # runtime x-extent. Elastic uses it for the rotated free-surface
        # traction BC on a curved surface (acoustic ignores it).
        self.equation._curv_h_prime = padded["h_prime"]
        self._curvilinear_grid = grid

    def _default_field_types(self, role):
        attr = "default_source_fields" if role == "source" else "default_receiver_fields"
        defaults = getattr(self.equation, attr, None)
        if defaults:
            return list(defaults)
        return [self.wavefield_names[0]]

    def _resolve_field_types(self, kinds, role):
        resolved = PropBase._default_field_types(self, role) if not kinds else list(kinds)
        attr = "supports_source" if role == "source" else "supports_receiver"
        output = []
        for name in resolved:
            spec = self._wavefield_spec_index.get(name)
            role_name = f"{role}_type"
            available = [s for s in self.wavefield_specs if getattr(s, attr, False)]
            if spec is None:
                raise ValueError(
                    f"Unknown {role_name} entry '{name}'. Available {role_name} values:\n"
                    f"{format_field_specs(available)}"
                )
            if not getattr(spec, attr, False):
                raise ValueError(
                    f"Field '{name}' resolves to '{spec.name}', but `{spec.name}` is not valid for {role_name}. "
                    f"Available {role_name} values:\n{format_field_specs(available)}"
                )
            output.append(spec.name)
        return output

    @property
    def use_ckpt(self):
        """Whether the gradient-memory strategy is checkpointing.

        Read-only on purpose. It was a writable flag, and six places flipped it
        after construction while the boundary config stayed as it was, so the
        object could hold two answers to one question. Change the strategy with
        :attr:`memory_strategy`, which says which one it is becoming.
        """
        return self._memory_strategy == "ckpt"

    @use_ckpt.setter
    def use_ckpt(self, value):
        # Python's own message for a getter-only property ("property has no
        # setter") does not say what to write instead, and this one is reached
        # from code that predates the read-only change.
        raise AttributeError(
            "use_ckpt is read-only: it reports the gradient-memory strategy "
            "rather than setting it. Write `memory_strategy = "
            f"{'ckpt' if value else 'full'!r}` (or 'boundary') instead, which "
            "moves the boundary configuration with it."
        )

    @property
    def memory_strategy(self):
        """'full' | 'boundary' | 'ckpt' -- the single source for the mode."""
        return self._memory_strategy

    @memory_strategy.setter
    def memory_strategy(self, value):
        self._set_memory_strategy(value)

    def _set_memory_strategy(self, strategy, *, reason=None):
        """Move to another gradient-memory strategy, deliberately.

        ``reason`` is for the caller's benefit at the call site, not stored: a
        call such as ``_set_memory_strategy('boundary', reason='no ckpt
        backward')`` reads as what it is, where ``use_ckpt = False`` left the
        reader to work out what it fell back TO.
        """
        if strategy not in ("full", "boundary", "ckpt"):
            raise ValueError(
                f"memory strategy must be 'full', 'boundary' or 'ckpt', got {strategy!r}")
        self._memory_strategy = strategy

    def _set_call_signature(self):
        forward = getattr(type(self), "forward", None)
        if forward is None:
            return
        try:
            signature = inspect.signature(forward)
        except (TypeError, ValueError):
            return
        parameters = list(signature.parameters.values())
        if parameters and parameters[0].name == "self":
            signature = signature.replace(parameters=parameters[1:])
        self.__signature__ = signature

    # Shape validation lives in sweep.core.validation as a pure function of the
    # three shapes; this stays as the binding that supplies self.ndim.
    def _shape_tuple(self, value):
        return validation.shape_tuple(value)

    def _normalize_io(self, wavelet, sources, receivers):
        out = validation.normalize_io(wavelet, sources, receivers, self.ndim,
                                      multipoint_shots=getattr(self, "_multipoint_shots", False))
        if self.curvilinear_grid is None:
            where = offgrid.describe_off_grid(sources, receivers)
            if where is not None:
                if self.location_interp is None:
                    raise ValueError(
                        f"{where} is not on a grid point. Source and receiver coordinates "
                        "are whole grid indices unless the propagator is built with "
                        "location_interp='linear' or 'hicks'.")
                raise ValueError(
                    f"{where} is not on a grid point, and this entry point does not apply "
                    f"location_interp={self.location_interp!r}: only PropTorch.forward does "
                    "(not imaging, domain decomposition or the backends called directly).")
            if not getattr(self, "_multipoint_shots", False):
                # the whole-index points location_interp spreads a point over
                # may reach into the pad; the plan checked them and the point
                self._refuse_points_outside_model(sources, receivers)
                # a tap on the surface row is fine (its neighbours are not
                # zero); _location_plan checks the points themselves
                self._refuse_zero_field_receivers(receivers)
        return out

    def _refuse_zero_field_receivers(self, receivers):
        """Raise for a receiver on the top free-surface row (z index 0) that
        records a field the free surface holds at zero there
        (``equation.free_surface_zero_fields``, e.g. the traction ``szz`` of the
        elastic families): its record would be zeros at every step, silently.

        Flat top free surface only: with ``topography=`` the surface row varies
        per column and is not checked here, and a curvilinear grid places its
        points itself. Receivers off the grid are not refused (a fractional
        ``z`` in ``(0, 1)`` also reads row 1).
        """
        zero = tuple(getattr(self.equation, "free_surface_zero_fields", ()) or ())
        if not zero or not self.fs_faces or not self.fs_faces[0]:
            return
        if self.topography is not None or self.curvilinear_grid is not None:
            return
        hit = [f for f in self.receiver_type if f in zero]
        if not hit:
            return
        c = np.asarray(offgrid._as_numpy(receivers), dtype=np.float64)
        if c.ndim < 2 or c.shape[-1] != self.ndim:
            return
        on_row = np.abs(c[..., -1]) <= offgrid.EPS
        if not on_row.any():
            return
        where = tuple(int(i) for i in np.argwhere(on_row)[0])
        shot, i = (0, where[0]) if len(where) == 1 else where[-2:]
        names = "xyz" if self.ndim == 3 else "xz"
        point = ", ".join(f"{v:g}" for v in c[where].tolist())
        ok = [s.name for s in self.wavefield_specs
              if getattr(s, "supports_receiver", False) and s.name not in zero]
        n = int(on_row.sum())
        raise ValueError(
            f"receiver {i} of shot {shot} at ({', '.join(names)}) = ({point}) lies on the "
            f"free-surface row z = 0 and records {', '.join(repr(f) for f in hit)}, which "
            f"{type(self.equation).__name__} holds at zero on that row (free_surface=True "
            f"sets it there), so its record would be all zeros"
            + (f"; {n} receivers are on that row" if n > 1 else "") + ". "
            f"Move the receivers to z >= 1, or record another field"
            + (f" ({', '.join(ok)})" if ok else "") + ".")

    def _refuse_points_outside_model(self, sources, receivers):
        """Raise for a source or receiver outside the model, ``0 <= c <= n - 1``
        on every axis (fractional points too, within ``offgrid.EPS``).

        Checked before any backend shifts the coordinates, so every impl
        refuses the same points. They used to run: a point in the absorbing pad
        is damped (ten cells in, a 2-D acoustic record had lost a quarter of its
        amplitude) and near the pad's outer edge and in the stencil halo
        impl='c' and impl='eager' disagree (by 30% to 100%); beyond the runtime
        grid impl='eager' refused a source while impl='c' skipped the cell and
        returned zeros, without a word. A curvilinear grid places its points
        itself (``_place_on_curvilinear`` refuses those outside the model), and
        a domain-decomposed run hands each tile its own points.
        """
        if self.model_parallel is not None:
            return
        names = "xyz" if self.ndim == 3 else "xz"
        hi = [self._shape_phys[self.ndim - 1 - a] - 1 for a in range(self.ndim)]
        for role, coords in (("source", sources), ("receiver", receivers)):
            c = np.asarray(offgrid._as_numpy(coords))
            bad = (c < -offgrid.EPS) | (c > np.asarray(hi) + offgrid.EPS)
            if not bad.any():
                continue
            where = tuple(int(i) for i in np.argwhere(bad.any(axis=-1))[0])
            shot, i = (where[0], 0) if len(where) == 1 else where
            a = int(np.argmax(bad[where]))
            point = ", ".join(f"{v:g}" for v in c[where].tolist())
            raise ValueError(
                f"{role} {i} of shot {shot} at ({', '.join(names)}) = ({point}) lies "
                f"outside the model along {names[a]}, which spans {names[a]} = 0..{hi[a]}. "
                "Coordinates are physical grid indices; a point in the absorbing pad "
                "is refused, as its record would be damped and differ between impls.")

    def _location_plan(self, sources, receivers):
        """``(plan, sources, receivers)`` for a call: ``plan`` a
        :class:`~sweep.propagator.offgrid.LocationPlan` when ``location_interp``
        is set and some point is off the grid, else None, with the coordinates
        within :data:`~sweep.propagator.offgrid.EPS` of a grid index rounded to
        it (a float ``9.9999999`` used to be truncated to ``9``)."""
        if self.curvilinear_grid is not None:
            return None, sources, receivers
        off = offgrid.off_grid_mask(sources).any() or offgrid.off_grid_mask(receivers).any()
        if not off or self.location_interp is None:
            # off grid without location_interp raises in _normalize_io
            return (None,
                    sources if off else offgrid.round_to_grid(sources),
                    receivers if off else offgrid.round_to_grid(receivers))
        validation.normalize_io(np.zeros(1), sources, receivers, self.ndim)  # shapes only
        self._refuse_points_outside_model(sources, receivers)   # the points, not their taps
        self._refuse_zero_field_receivers(receivers)
        lo, hi, fs = [], [], []
        for c in range(self.ndim):                 # (x, [y,] z) -> axis-major
            ax = self.ndim - 1 - c
            lo.append(-self.pad[2 * ax])
            hi.append(self._shape_phys[ax] - 1 + self.pad[2 * ax + 1])
            fs.append((bool(self.fs_faces[2 * ax]), bool(self.fs_faces[2 * ax + 1])))
        plan = offgrid.LocationPlan(
            sources, receivers, self.location_interp, self.hicks_halfwidth, lo, hi,
            free_surface=fs, topography=self.topography)
        return plan, sources, receivers

    def _normalize_boundary_saving_config(self, config):
        default = {
            "enabled": BOUNDARY_DEFAULTS.enabled,
            "storage": BOUNDARY_DEFAULTS.storage,
            "transfer_interval": BOUNDARY_DEFAULTS.transfer_interval,
            "pinned_memory": BOUNDARY_DEFAULTS.pinned_memory,
            "disk_dir": BOUNDARY_DEFAULTS.disk_dir,
            "ring_buffers": BOUNDARY_DEFAULTS.ring_buffers,
            "disk_async_read": BOUNDARY_DEFAULTS.disk_async_read,
            "tail_steps": None,
            "compress": BOUNDARY_DEFAULTS.compress,
            "compress_budget": BOUNDARY_DEFAULTS.compress_budget,
        }

        if config is None:
            config = {}
        if "boundary_disk_async_read" in config:
            config = dict(config)
            config["disk_async_read"] = config.pop("boundary_disk_async_read")

        merged = default.copy()
        merged.update(config)

        if merged["storage"] not in {"gpu", "cpu", "disk"}:
            raise ValueError("boundary_saving_config['storage'] must be 'gpu', 'cpu', or 'disk'")

        if merged.get("tail_steps") is not None:
            tail = merged["tail_steps"]
            if not isinstance(tail, int) or isinstance(tail, bool) or tail < 1:
                raise ValueError("boundary_saving_config['tail_steps'] must be a positive int or None")

        if merged["storage"] == "gpu":
            if merged.get("compress"):
                # The compressed device store is a ring: chunking knobs as on
                # the staged storages, with the compressor's own defaults.
                if merged["transfer_interval"] is None:
                    merged["transfer_interval"] = BOUNDARY_DEFAULTS.compress_gpu_transfer_interval
                if merged["ring_buffers"] is None:
                    merged["ring_buffers"] = BOUNDARY_DEFAULTS.compress_gpu_ring_buffers
            else:
                merged["transfer_interval"] = BOUNDARY_DEFAULTS.gpu_transfer_interval
                merged["ring_buffers"] = BOUNDARY_DEFAULTS.gpu_ring_buffers
            merged["pinned_memory"] = BOUNDARY_DEFAULTS.gpu_pinned_memory
            merged["disk_dir"] = None
            merged["disk_async_read"] = BOUNDARY_DEFAULTS.disk_async_read

        if merged["storage"] == "cpu":
            merged["disk_dir"] = None
            merged["disk_async_read"] = BOUNDARY_DEFAULTS.disk_async_read
            if merged["transfer_interval"] is None:
                merged["transfer_interval"] = BOUNDARY_DEFAULTS.cpu_transfer_interval
            if merged["ring_buffers"] is None:
                merged["ring_buffers"] = BOUNDARY_DEFAULTS.cpu_ring_buffers
            if merged["pinned_memory"] is None:
                merged["pinned_memory"] = BOUNDARY_DEFAULTS.cpu_pinned_memory

        if merged["storage"] == "disk":
            merged["pinned_memory"] = False
            if merged["transfer_interval"] is None:
                if merged["disk_async_read"]:
                    merged["transfer_interval"] = (
                        BOUNDARY_DEFAULTS.disk_async_transfer_interval_2d
                        if self.ndim == 2
                        else BOUNDARY_DEFAULTS.disk_async_transfer_interval_3d
                    )
                else:
                    merged["transfer_interval"] = BOUNDARY_DEFAULTS.disk_transfer_interval
            if merged["ring_buffers"] is None:
                if merged["disk_async_read"]:
                    merged["ring_buffers"] = BOUNDARY_DEFAULTS.disk_async_ring_buffers
                else:
                    merged["ring_buffers"] = (
                        BOUNDARY_DEFAULTS.disk_ring_buffers_2d
                        if self.ndim == 2
                        else BOUNDARY_DEFAULTS.disk_ring_buffers_3d
                    )
            if merged["disk_async_read"] and merged["ring_buffers"] < BOUNDARY_DEFAULTS.disk_async_ring_buffers:
                merged["ring_buffers"] = BOUNDARY_DEFAULTS.disk_async_ring_buffers

        if merged["transfer_interval"] < 1:
            raise ValueError("boundary_saving_config['transfer_interval'] must be >= 1")
        if merged["ring_buffers"] < 1:
            raise ValueError("boundary_saving_config['ring_buffers'] must be >= 1")
        # The legacy dict route drops the knobs its storage ignores
        # (_applicable_boundary_knobs); compress_budget on 'disk' is one, so the
        # shared check sees the default there and only the typed route refuses it.
        if merged["storage"] == "disk":
            merged["compress_budget"] = BOUNDARY_DEFAULTS.compress_budget
        check_boundary_compress(merged["compress"], merged["compress_budget"], merged["storage"],
                                merged["disk_async_read"], what="boundary_saving_config")
        merged["compress_budget"] = float(merged["compress_budget"])

        return merged

    def _normalize_checkpoint_config(self, storage, pinned_memory):
        if storage not in {"gpu", "cpu"}:
            raise ValueError("ckpt_storage must be 'gpu' or 'cpu'")
        if storage == "gpu":
            if pinned_memory:
                raise ValueError("ckpt_pinned_memory is only valid when ckpt_storage='cpu'")
            return "gpu", False
        if pinned_memory is None:
            pinned_memory = CKPT_DEFAULTS.cpu_pinned_memory
        return "cpu", bool(pinned_memory)

    def resolve_boundary_saving_config(self, override=None, use_boundary_saving=None):
        config = self.boundary_saving_config.copy()
        if override is not None:
            config = self._normalize_boundary_saving_config({**config, **override})
        if use_boundary_saving is not None:
            config["enabled"] = bool(use_boundary_saving)
        return config

    _INIT_ABC_KEYS = frozenset({"fd_pad", "shape", "max_vel", "pml_freq", "pml_r_val"})

    # Call-time defaults of the absorbing-boundary profiles.  They are fixed
    # numbers, not derived from the model: the damping amplitude scales with
    # ``max_vel``, so a model faster than the default is absorbed less than the
    # profile was designed for.
    _PML_DEFAULT_MAX_VEL = 4500.0   # m/s
    _PML_DEFAULT_FREQ = 25.0        # Hz
    # ``pml_r_val`` (target reflection coefficient of the C-PML profiles)
    # defaults to ``sweep.equations.pml.PML_R_VAL_DEFAULT`` (1e-3); see
    # ``suggested_r_val`` for wide layers with max_vel = the model maximum.
    # Warn when the fastest velocity model exceeds the default ``max_vel`` by
    # this factor (5625 m/s) and the caller did not pass ``max_vel``.
    _PML_MAX_VEL_WARN_RATIO = 1.25

    def _warn_pml_reference_velocity(self, models, kwargs):
        """Warn, once per propagator, when the default PML ``max_vel`` is too low.

        ``init_abc`` never sees the models (and its cache lives on the
        equation), so every impl's ``forward`` calls this with the models it
        resolved.  Only the first call without an explicit ``max_vel`` reads
        the models; a model that is slower than the default is not reported
        (a larger ``max_vel`` only damps more).
        """
        if "max_vel" in kwargs or getattr(self, "_pml_reference_checked", False):
            return
        self._pml_reference_checked = True
        if models is None:
            return
        fastest = None
        for spec, model in zip(self.equation.model_specs, models):
            if spec.unit != "m/s" or model is None:
                continue
            value = float(model.detach().max())
            fastest = value if fastest is None else max(fastest, value)
        limit = self._PML_MAX_VEL_WARN_RATIO * self._PML_DEFAULT_MAX_VEL
        if fastest is not None and fastest > limit:
            warnings.warn(
                f"The fastest velocity in the model is {fastest:.0f} m/s, more than "
                f"{self._PML_MAX_VEL_WARN_RATIO:g}x the default PML reference velocity "
                f"max_vel={self._PML_DEFAULT_MAX_VEL:g} m/s (warning threshold {limit:g} m/s). "
                "The PML damping scales with max_vel, so the boundary absorbs less than "
                f"designed; pass max_vel=<model maximum> to forward(), e.g. max_vel={fastest:.0f}.",
                UserWarning, stacklevel=3)

    def _resolve_boundary_buffer(self, requested, topography):
        """Cells of sigma=0 buffer on every PML face; see ``BOUNDARY_BUFFER_REACH``.

        ``None`` = the equation's need (REACH*M+1, 0 for a pointwise-imaging
        equation), applied under EVERY gradient-memory strategy and impl so that
        full, checkpoint and boundary-saving runs -- and eager vs compiled --
        solve the same discretised problem (the buffer moves the PML outward,
        which shifts the gradient by ~1e-2 relative on a small grid; only
        boundary saving needs the buffer, but a mode-dependent grid would make
        the modes disagree).  An explicit value is honoured, but a
        boundary-saving run below the equation's need is refused: the
        alternative is a shell narrower than the imaging stencil, i.e. the
        outermost physical cells imaging cells that were never restored.
        """
        M = self.equation.so // 2
        reach = int(getattr(self.equation, "BOUNDARY_BUFFER_REACH", 0) or 0)
        needed = reach * M + 1 if reach > 0 else 0
        if requested is None:
            k = needed
        else:
            if isinstance(requested, bool) or int(requested) != requested or int(requested) < 0:
                raise ValueError(f"boundary_buffer must be a non-negative int, got {requested!r}")
            k = int(requested)
        if k > 0 and topography is not None:
            raise NotImplementedError(
                "boundary_buffer (sigma=0 buffer for boundary saving) is not "
                "supported together with topography= yet.")
        if self._memory_strategy == "boundary" and k < needed:
            raise ValueError(
                f"{type(self.equation).__name__} boundary saving needs a buffer of at "
                f"least {needed} cells (its imaging stencil reaches {reach}M beyond the "
                f"boundary shell); got boundary_buffer={k}. Leave boundary_buffer=None "
                "for the default, or use memory=Full()/Ckpt().")
        return k

    def init_abc(self, **kwargs):
        # forward()'s residual kwargs land here on both impls, so this is the
        # one place a call-time typo (pml_freqs=...) can be caught instead of
        # silently keeping the default.
        unknown = set(kwargs) - self._INIT_ABC_KEYS
        if unknown:
            raise TypeError(
                f"forward() got unexpected keyword arguments: {sorted(unknown)}; "
                f"recognised extras are {sorted(self._INIT_ABC_KEYS)}")
        if kwargs.get('pml_r_val') is not None and self.pml_type == 'spml':
            raise ValueError(
                "pml_r_val sets the target reflection of the C-PML profiles; the "
                "'spml' layer has its own fixed coefficient and would ignore it.")
        _padding = [self.equation.so // 2, self.equation.so // 2] * self.ndim
        fd_pad = tuple(kwargs.get('fd_pad', _padding))
        shape = tuple(kwargs.get('shape', self.shape))

        # ``self.pad`` is the single source of truth for per-face PML widths,
        # layout ``[z_low, z_high, (y_low, y_high,) x_low, x_high]``.  It already
        # carries BOTH reasons a face can be thin: a per-edge free surface, and
        # (with a model-parallel mesh) a cut face — interior-facing sides connect
        # to neighbour tiles via HaloExchange and must NOT be absorbed.  Deriving
        # the widths here a second time would drop the per-edge free-surface
        # faces and disagree with the actual padding layout.
        #
        # ``rank_coord`` stays in the cache key: two ranks can share a pad tuple
        # while sitting at different mesh coords.
        rank_coord = (self.model_parallel.coord
                      if self.model_parallel is not None else None)

        abc_key = (
            self.pml_type,
            tuple(self.pml_pad),  # per-edge damping-ramp widths, axis-major (FS/cut faces = 0)
            self.equation.so,
            fd_pad,
            self._dt,
            tuple(self._grid_spacing),
            kwargs.get('max_vel', self._PML_DEFAULT_MAX_VEL),
            kwargs.get('pml_freq', self._PML_DEFAULT_FREQ),
            kwargs.get('pml_r_val'),
            shape,
            rank_coord,
        )

        # The cached profiles live on the EQUATION (``equation.b``), so the
        # freshness key has to live there too.  Keeping the key on the
        # propagator made the pair incoherent: two propagators over one
        # equation each start with their own ``None`` key, both build, and
        # whichever ran last owns ``equation.b`` -- while the other's key still
        # matches, so its rebuild is skipped and it hands the kernel profiles
        # built for a DIFFERENT padded shape, with no length check on the way
        # in.  Sharing an equation is a supported pattern (ModelParallel builds
        # a second propagator over the wrapped one's equation), and a free
        # surface changes the pad, so this fires in ordinary use: notebook 02
        # builds ``solver``, then ``solver_fs``, then runs ``solver`` again.
        pml_r_val = ({'r_val': kwargs['pml_r_val']}
                     if kwargs.get('pml_r_val') is not None else {})
        if abc_key != getattr(self.equation, "_abc_cache_key", None):
            self.equation.init_abc(
                    type=self.pml_type,
                    pml_width=list(abc_key[1]),
                    accuracy=self.equation.so,
                    fd_pad=list(fd_pad),
                    dt=self._dt,
                    grid_spacing=list(self._grid_spacing),
                    max_vel=kwargs.get('max_vel', self._PML_DEFAULT_MAX_VEL),
                    dtype=np.float32,
                    pml_freq=kwargs.get('pml_freq', self._PML_DEFAULT_FREQ),
                    shape=shape,
                    **pml_r_val,
            )
            self.equation._abc_cache_key = abc_key
        
    def crop(self, data):
        """Crop the data to the original shape

        Args:
            data (np.ndarray): The data to be cropped

        Returns:
            np.ndarray: The cropped data
        """
        # Remove each face's PML pad, recovering the physical model.  Free-surface
        # faces have pad 0 (their halo is handled elsewhere), so nothing is cropped
        # there — reproducing the old image ``data[..., 0:-abcn, abcn:-abcn]``.
        return geometry.crop_to_physical(data, self.pad, self.ndim)

    def get_parameters(self, key):
        assert key in self.model_names, f'Key must be in {self.model_names}, got {key}'
        yield getattr(self, key)

    def parameters(self, ):
        return [getattr(self, name) for name in self.model_names]

    # Grid geometry lives in sweep.core.geometry as plain functions of the
    # numbers; these stay as the thin bindings that supply them from self.
    def _runtime_fd_halo(self):
        return geometry.fd_halo(self.equation.so)

    def _runtime_shape(self):
        return geometry.runtime_shape(self.shape, self._runtime_fd_halo())

    def _runtime_padding(self):
        return geometry.runtime_padding(self.padding, self._runtime_fd_halo())

    def _runtime_fd_pad(self):
        return geometry.runtime_fd_pad(self._runtime_fd_halo(), self.ndim)

    def _runtime_coord_offset(self):
        return geometry.runtime_coord_offset(
            self.pad, self._runtime_fd_halo(), self.ndim)

    def _runtime_crop_slices(self):
        return geometry.runtime_crop_slices(self._runtime_fd_halo(), self.ndim)

    def _crop_runtime_halo(self, data):
        return geometry.crop_runtime_halo(
            data, self._runtime_fd_halo(), self.ndim)

    def _spatial_pad_pairs(self, flat_padding):
        return geometry.spatial_pad_pairs(flat_padding)
