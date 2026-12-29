
import numpy as np
from .utils import to_backend
from sweep.operators.general import StaggeredDerivative
from sweep.scalars import generate_convolution_kernel
from sweep.operators.factory import LaplaceGradientOps
from sweep.equations.pml import set_cpml_profiles_s, set_cpml_profiles_r, set_spml_profiles
from ._edges import face_axis_side, field_z_like_axis
from .utils import zero_top_halo_fields, zero_edge_halo_fields
from .fields import (
    available_role_specs,
    ensure_field_specs,
    ensure_model_specs,
    format_field_specs,
    format_model_specs,
)


class hybridmethod:
    def __init__(self, func):
        self.func = func

    def __get__(self, obj, cls):
        def wrapper(*args, **kwargs):
            target = obj if obj is not None else cls
            return self.func(target, *args, **kwargs)

        return wrapper



def init_wavenumbers(shape, h):
    """Angular wavenumbers of a 2-D grid; ``h`` is one spacing or ``(dz, dx)``."""
    hz, hx = (h, h) if np.ndim(h) == 0 else (h[0], h[1])
    kz = np.fft.fftfreq(shape[0], d=hz) * 2 * np.pi
    kx = np.fft.fftfreq(shape[1], d=hx) * 2 * np.pi
    kzz, kxx = np.meshgrid(kz, kx, indexing='ij')
    k = np.sqrt(kxx**2 + kzz**2)
    return k, kx, kz

class WaveEquation:
    # Read in the step with getattr(..., None) and attached only sometimes.
    # The class default keeps the read safe for Dynamo before torch 2.5,
    # whose guard on it is a plain attribute access: on an instance without
    # the attribute it raises, once another instance has compiled the step.
    _topo_rows_runtime = None

    # Default PML formulation when the propagator is not given one explicitly.
    # Subclasses with stricter requirements (e.g. ElasticTTISG → 'cpmls') override this.
    default_pml_type = "cpmlr"

    @property
    def supported_pml(self):
        """PML formulations this equation runs with: its default alone, unless
        a subclass offers more (``Acoustic1st`` also takes ``'spml'``). The
        propagator refuses any other ``pml_type`` before a kernel sees it."""
        return [self.default_pml_type]

    # Symbol prefix of this equation's compiled bindings in ``sweep._C``:
    # ``{C_NAME}_forward`` plus the four backward variants.  Declaring it is
    # what gives the class a ``_C()`` -- ``__init_subclass__`` installs
    # :meth:`_compiled_funcs` under that name -- so it is also what
    # ``supports_torch_binding()`` keys off.  ``None`` = eager only.
    C_NAME = None

    # A couple of kernels ship no ``{C_NAME}_backward_recursive_ckpt``
    # (ElasticTTISG); their 5th binding slot is ``None``.
    C_HAS_RECURSIVE_CKPT = True

    # Boundary saving: how far, in units of M, the IMAGING stencil reaches
    # beyond the M cells the reverse step needs.  0 = pointwise imaging
    # (acoustic); 1 = a divergence of a gradient (VRZ).  The propagator turns
    # it into a sigma=0 buffer of REACH*M+1 cells between the physical box and
    # the PML, so the boundary shell -- and the storage noise it carries -- is
    # never read by the gradient of a physical cell.
    BOUNDARY_BUFFER_REACH = 0

    # Whether this equation supports a free surface AT ALL.  The isotropic
    # image method (odd mirror of the normal stresses about the surface) does
    # NOT satisfy the stress-free condition of an anisotropic medium — there
    # the traction couples through the stiffness tensor and needs a
    # Mittet/Robertsson-style anisotropic treatment.  Anisotropic equations
    # (VTI/TTI, acoustic and elastic) therefore override this to False and the
    # propagator raises on any free_surface request instead of silently
    # running the wrong surface physics.
    supports_free_surface = True
    # Why an equation with supports_free_surface = False refuses one, when the
    # reason is not anisotropy (the default refusal text); None = anisotropy.
    free_surface_unsupported_reason: str | None = None
    # Receiver fields that are identically zero on the top free-surface row
    # (physical z index 0) when the top face is a flat free surface, so a
    # receiver there would record zeros at every step. The propagator refuses
    # such a receiver (``PropBase._refuse_zero_field_receivers``). Measured per
    # equation, eager and impl='c': the elastic families zero the traction szz
    # on that row; the acoustic pressure is NOT zero there (the 2nd-order
    # pressure release zeroes the halo above it), so acoustic equations leave
    # this empty. Only receivers: a source injected into one of these fields
    # on that row still radiates.
    free_surface_zero_fields: tuple = ()

    # Whether the CUDA backend of this equation can run the boundary-saving
    # gradient-memory strategy.  Equations whose step cannot be reverse-time
    # reconstructed from boundary strips (e.g. the dissipative, global-FFT
    # visco-acoustic damping) override this to False; the impl='c' default
    # strategy then falls back to 'full' and an explicit boundary request
    # raises instead of running a wrong reconstruction.
    supports_boundary_saving_c = True

    # Same, for the pure-Python reverse drivers (impl='eager' and PropJax, which
    # share ``propagator._bs_dispatch``).  An equation whose reconstruction
    # amplifies its round-off into the gradient overrides this to False, and a
    # boundary request raises instead of returning a gradient several percent off.
    supports_boundary_saving_eager = True

    # Whether the compiled (``impl='c'``) kernels accept a per-shot *batched*
    # velocity model — one model per shot in the batch, shape ``(B, *spatial)``
    # — in addition to a single shared ``(*spatial)`` model broadcast across
    # the batch.  Requires every model-reading kernel (forward, adjoint and
    # gradient) to stride the model buffer per batch index ``b``, and
    # ``prepare_models`` to keep the batch axis.  Defaults to False; an
    # equation turns it on once test_batched_models_all_equations.py passes
    # for it (ViscoElastic and the Born equations do not).
    supports_batched_models = False

    # Whether ``func`` takes ``invariants``: the dict an uncompiled eager rollout
    # passes every step so the step's time-invariant coefficients are made once
    # per rollout (``sweep.equations._invariants.once``).  Defaults to False:
    # the propagator then calls ``func`` without it.
    takes_invariants = False

    # Whether ``prepare_models`` is called as ``prepare_models(models, h)``, ``h``
    # the grid spacing ``func`` gets: for coefficients that hold a derivative of
    # a model.  Read by the eager propagator only.
    prepare_takes_spacing = False

    def second_derivative_refusal(self):
        """``None``, or ``(why, keeps_first_order_graph)`` when autograd cannot
        differentiate this equation's eager derivative again: ``why`` says why,
        and ``keeps_first_order_graph`` whether its ``create_graph=True``
        gradient is still a valid first-order graph.  The eager propagator then
        refuses ``create_graph=True`` outright (False), or only a second
        derivative with respect to the models or the wavelet (True: the graph
        still serves Jacobian-vector products), instead of returning one that
        is wrong, NaN or off the tape."""
        return None

    def forward_mode_refusal(self):
        """``None``, or why a forward-mode tangent through this equation's eager
        step is not J h (the eager propagator then refuses a dual tensor)."""
        return None

    def curvature_refusal(self):
        """``None``, or why no route gives this equation's Gauss-Newton or
        Hessian-vector products reliably (``sweep.autodiff`` then refuses
        them)."""
        return None

    def difference_refusal(self):
        """``None``, or why central differences of this equation's record or
        gradient do not converge to their derivative (``sweep.autodiff`` then
        refuses its ``'difference'`` route)."""
        return None

    # Whether this equation's eager ``func`` honours a *per-edge* free surface
    # (``self.fs_faces``: a free surface on any subset of the 2*ndim faces, each
    # with its own PML thickness) rather than only the historical top-only
    # ``free_surface`` bool.  The propagator raises ``NotImplementedError`` for a
    # per-edge request unless the equation opts in here.  Defaults to False;
    # Acoustic and Elastic (2-D) override to True.
    supports_per_edge_free_surface = False

    # Same, but for the compiled ``impl='c'`` (CUDA) backend, which is migrated
    # separately from the eager path.  Defaults to False; set True by an equation
    # only once its CUDA forward + adjoint honour ``fs_faces`` per edge.
    supports_per_edge_free_surface_c = False

    # Whether the medium has a solid, whose plates carry backward-propagating
    # (Lamb) modes that a PML amplifies.  When True the propagator refuses a PML
    # that runs between two unabsorbed faces of another axis, one of them free
    # (``_edges.refuse_free_plate``).  Defaults to False (fluids have no backward
    # modes); Elastic, ElasticBorn and ViscoElastic override to True.
    free_plate_unstable = False

    # Whether the eager ``func`` applies the image-method topography staircase
    # (it reads ``_topo_rows_runtime``).  Without this flag, ``topography=``
    # with ``topo_method='image'`` on an equation whose step ignores the rows
    # would silently model a FLAT surface -- the propagator refuses instead.
    # A flat free surface (no ``topography=``) never consults this flag.
    supports_image_topography = False

    # Same, for the compiled ``impl='c'`` kernels (they read the rows through
    # ``SolverContext``).  Declared separately because support may differ by
    # impl.
    supports_image_topography_c = False

    # Appended to the propagator's refusal of ``topography=`` when the
    # staircase is unsupported: where to go instead.
    image_topography_hint = None

    # Class-level spec tables. Subclasses that declare these tables drive
    # the ``wavefields`` / ``models`` / ``field_specs`` / ``model_specs``
    # properties below automatically; manual property overrides remain
    # supported for backwards compatibility (the override wins).
    FIELD_SPECS: tuple = ()
    MODEL_SPECS: tuple = ()

    @staticmethod
    def _render_specs_admonition(model_specs, field_specs,
                                 default_source, default_receiver,
                                 default_pml):
        """Render ``!!! info`` admonition blocks from spec tables.

        Returns a markdown string that mirrors the hand-written
        ``Models`` / ``Wavefields`` / ``Defaults`` admonitions used in
        the equation docstrings. The output is unindented so it can be
        appended to any ``cls.__doc__`` and rendered after
        ``inspect.getdoc`` dedents the source.
        """
        parts = []
        if model_specs:
            parts.append('!!! info "Models (constructor input order)"\n')
            for s in model_specs:
                unit = f" ({s.unit})" if s.unit else ""
                parts.append(f"    - ``{s.name}``{unit}: {s.description}")
            parts.append("")
        if field_specs:
            parts.append('!!! info "Wavefields"\n')
            for s in field_specs:
                alias = ""
                if s.aliases:
                    alias = " (aliases: " + ", ".join(f"``{a}``" for a in s.aliases) + ")"
                in_src = s.name in (default_source or [])
                in_rcv = s.name in (default_receiver or [])
                desc = s.description.rstrip(".")
                if s.internal:
                    suffix = " (internal)."
                elif in_src and in_rcv:
                    suffix = "; default source and receiver."
                elif in_src:
                    suffix = "; default source."
                elif in_rcv:
                    suffix = "; default receiver."
                else:
                    suffix = "."
                parts.append(f"    - ``{s.name}``{alias}: {desc}{suffix}")
            parts.append("")
        defaults = []
        if default_source:
            defaults.append(f"    - ``source_type``: ``{list(default_source)!r}``")
        if default_receiver:
            defaults.append(f"    - ``receiver_type``: ``{list(default_receiver)!r}``")
        if default_pml:
            defaults.append(f"    - ``pml_type``: ``{default_pml!r}``")
        if defaults:
            parts.append('!!! info "Defaults"\n')
            parts.extend(defaults)
            parts.append("")
        return "\n".join(parts)

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # Declaring ``C_NAME`` is what gives a class its compiled bindings.
        # Install ``_C`` for exactly those classes and no others: the propagator
        # asks ``supports_torch_binding()``, which is ``callable(cls._C)``, so
        # putting ``_C`` on the base unconditionally would silently promote
        # every eager-only equation into the compiled set. A class that writes
        # its own ``_C`` keeps it (the curvilinear pair, whose ``_C`` raises a
        # "use impl='eager'" NotImplementedError); without a ``C_NAME`` that
        # stub is not a binding, see ``supports_torch_binding``.
        if cls.__dict__.get("C_NAME") and "_C" not in cls.__dict__:
            cls._C = WaveEquation._compiled_funcs
        # Skip facades / placeholders that declare neither table — they have
        # no specs to render, and instantiating them (e.g. AcousticAniso's
        # __new__ dispatch) would cause surprises.
        if not (cls.FIELD_SPECS or cls.MODEL_SPECS):
            return
        # Dedent the source docstring with cleandoc so the appended
        # admonition section (which is unindented) lines up with the
        # original prose at the same indentation level.
        import inspect as _inspect
        existing_doc = _inspect.cleandoc(cls.__doc__ or "")
        # If a subclass author already hand-wrote the ``!!! info "Models"``
        # admonition into the docstring, leave their text in place — the
        # automatic injection is opt-in by deleting the hand-written block.
        if '!!! info "Models' in existing_doc:
            return
        # Resolve defaults via instantiation when possible; otherwise derive
        # from the SPECS tables.
        try:
            inst = cls()
        except Exception:
            inst = None
        if inst is not None:
            try:
                default_source = list(inst.default_source_fields)
                default_receiver = list(inst.default_receiver_fields)
                default_pml = inst.default_pml_type
            except Exception:
                inst = None
        if inst is None:
            default_source = [s.name for s in cls.FIELD_SPECS if s.supports_source][:1]
            default_receiver = [s.name for s in cls.FIELD_SPECS if s.supports_receiver][:1]
            default_pml = getattr(cls, "default_pml_type", None)
        section = WaveEquation._render_specs_admonition(
            cls.MODEL_SPECS, cls.FIELD_SPECS,
            default_source, default_receiver, default_pml,
        )
        if section:
            cls.__doc__ = existing_doc.rstrip() + "\n\n" + section

    def _compiled_funcs(self):
        """This equation's compiled binding 5-tuple, resolved from :attr:`C_NAME`.

        Every CUDA equation exposes the same ``sweep._C`` symbol set --
        ``{C_NAME}_forward`` plus ``_backward`` / ``_backward_bs`` /
        ``_backward_ckpt`` / ``_backward_recursive_ckpt`` -- so the naming
        convention lives here once instead of as a hand-copied import block per
        equation.  Attribute access on ``sweep._C`` is what loads the backend on
        first use (the ctypes layer over the prebuilt CUDA core; a local nvcc
        core build only when no shipped core fits, the pybind compile only under
        ``SWEEP_JIT_FULL=1``), exactly as those blocks did.

        Installed as ``_C`` on every subclass that declares ``C_NAME``; see
        :meth:`__init_subclass__`.
        """
        import sweep._C as _C

        name = self.C_NAME
        if not name:
            raise NotImplementedError(
                f"{type(self).__name__} declares no C_NAME, so it has no "
                f"compiled CUDA bindings; use impl='eager'."
            )
        return (
            getattr(_C, f"{name}_forward"),
            getattr(_C, f"{name}_backward"),
            getattr(_C, f"{name}_backward_bs"),
            getattr(_C, f"{name}_backward_ckpt"),
            getattr(_C, f"{name}_backward_recursive_ckpt")
            if self.C_HAS_RECURSIVE_CKPT
            else None,
        )

    def _compiled_runner_factories(self):
        """(forward_runner, backward_bs_runner) persistent-runner factories.

        Same ``C_NAME`` convention as :meth:`_compiled_funcs`; returns
        ``(None, None)`` when the equation has no compiled bindings or the core
        has no persistent runner for this equation (see
        ``sweep.backend.c.RUNNER_EQUATIONS``), so callers can fall back to the
        per-call stepped path.
        """
        import sweep._C as _C

        name = self.C_NAME
        if not name:
            return (None, None)
        return (getattr(_C, f"{name}_forward_runner", None),
                getattr(_C, f"{name}_backward_bs_runner", None))

    @classmethod
    def supports_torch_binding(cls):
        """Return True when the equation class has compiled kernels: a
        ``C_NAME`` (which installs ``_C``) and a callable ``_C`` hook.

        A ``_C`` written by hand only to refuse ``impl='c'`` (the curvilinear
        pair) is not a binding: counting it made ``impl=None`` pick ``'c'`` on a
        CUDA device and then raise, instead of running eager.
        """
        return callable(getattr(cls, "_C", None)) and bool(getattr(cls, "C_NAME", None))

    @hybridmethod
    def defaults(target):
        """Resolved defaults this equation will use with no overrides.

        Useful for discovering — without reading source — what ``pml_type``,
        source/receiver fields, ``spatial_order``, etc. you get from
        ``EquationCls()``. Works as a classmethod or on an instance::

            >>> from sweep.equations import Acoustic
            >>> Acoustic.defaults()
            {'class_name': 'Acoustic',
             'spatial_order': 4,
             'backend': 'torch',
             'device': 'cpu',
             'default_pml_type': 'cpmlr',
             'supported_pml': ['cpmlr'],
             'default_source_fields': ['h1'],
             'default_receiver_fields': ['h1'],
             'wavefields': ['h1', 'h2', 'psix', 'psiz', 'zetax', 'zetaz'],
             'models': ['vp']}

        Class-level introspection instantiates with default args; if that fails
        (e.g. equation requires an optional backend), only class-level
        attributes are returned along with a ``note`` explaining why.
        """
        if isinstance(target, type):
            try:
                instance = target()
            except (ImportError, TypeError):
                try:
                    instance = target(backend='torch')
                except Exception as exc:
                    return {
                        "class_name": target.__name__,
                        "default_pml_type": getattr(target, "default_pml_type", None),
                        "note": f"cannot instantiate without arguments: {exc}",
                    }
        else:
            instance = target

        return {
            "class_name": type(instance).__name__,
            "spatial_order": instance.so,
            "backend": instance.backend,
            "device": instance.device,
            "default_pml_type": instance.default_pml_type,
            "supported_pml": list(instance.supported_pml),
            "default_source_fields": list(instance.default_source_fields),
            "default_receiver_fields": list(instance.default_receiver_fields),
            "wavefields": list(instance.wavefields),
            "models": list(instance.models),
        }

    def __init__(self, spatial_order=4, device='cpu', backend='jax', **kwargs):
        """
        Initialize the wave equation with an initial condition.

        :param initial_condition: The initial condition for the equation.
        """
        self.so = spatial_order
        self.backend = backend
        self.use_habc = False
        self.device = device
        self.pml_type = kwargs.get('pml_type', 'cpmls')

    # Freshness key for ``self.b``, written by ``PropBase.init_abc``. It lives
    # here, with the value it describes: an equation may be shared by several
    # propagators (ModelParallel does exactly that), and a key held per
    # propagator cannot tell whether the profiles currently on the equation are
    # the ones THIS propagator's padded shape needs.
    _abc_cache_key = None

    def init_abc(self, type='cpml', **kwargs):
        pml_func = {'cpmls': set_cpml_profiles_s, 'cpmlr': set_cpml_profiles_r,'spml': set_spml_profiles}[type]
        self.b = pml_func(**kwargs)
        # JAX: keep the profiles as numpy.  init_abc runs inside the user's
        # jit trace, where jnp conversion yields tracers; caching those on the
        # instance leaks them into the next trace (UnexpectedTracerError on
        # the second jit of the same propagator).  Numpy arrays are trace-safe
        # closure constants in every trace.
        if self.backend != 'jax':
            self.b = to_backend(self.b, self.backend, self.device)

    def _halo_keep_for(self, shape, width=None):
        """On the torch backend, a bool tensor of the runtime grid ``shape`` that
        is False on the outermost ``width`` cells of every face, ``so // 2`` by
        default (None on JAX or without a shape).

        The compiled kernels never step those cells (the stencil does not fit),
        so every field stays zero there.  The eager step updates them like any
        other cell, with zero padding past the grid, and a wave that reaches the
        grid edge comes back differently.  The mask is grid-shaped and lives on
        the equation, so eager domain decomposition cuts it with the profiles:
        a cut face, whose halo is the neighbour's cells, keeps them."""
        if self.backend != 'torch' or shape is None:
            return None
        import torch
        shape = tuple(int(s) for s in shape)
        halo = self.so // 2 if width is None else int(width)
        device = self.b[0].device if len(self.b) and hasattr(self.b[0], 'device') else self.device
        keep = torch.ones(shape, dtype=torch.bool, device=device)
        for axis, n in enumerate(shape):
            band = [slice(None)] * len(shape)
            band[axis] = slice(0, min(halo, n))
            keep[tuple(band)] = False
            band[axis] = slice(max(n - halo, 0), None)
            keep[tuple(band)] = False
        return keep

    # Each of the four properties below resolves in the same order:
    #   1. an instance-level write (``self.wavefields = ...`` etc.) wins,
    #      so legacy equations like ``Acoustic1st`` that set names from
    #      ``__init__`` based on the chosen PML type keep working;
    #   2. the class-level ``FIELD_SPECS`` / ``MODEL_SPECS`` table is used
    #      when no instance write happened — this is the recommended path
    #      for new equations;
    #   3. otherwise a ``NotImplementedError`` (names) or a derivation from
    #      ``self.wavefields`` / ``self.models`` (specs) provides the
    #      pre-spec-tables fallback.
    #
    # FieldSpec order is semantically significant. The propagators map
    # source/receiver names to positional wavefield indices, and equation
    # step functions are expected to return tensors in the same order.
    # Reordering field specs therefore changes forward/backward behavior,
    # source injection, receiver sampling, checkpointing, and CUDA bindings.

    @property
    def field_specs(self):
        override = self.__dict__.get('_sweep_field_specs_override')
        if override is not None:
            return override
        if self.FIELD_SPECS:
            return list(self.FIELD_SPECS)
        return ensure_field_specs(self.wavefields, [])

    @field_specs.setter
    def field_specs(self, value):
        self.__dict__['_sweep_field_specs_override'] = list(value)

    @property
    def model_specs(self):
        override = self.__dict__.get('_sweep_model_specs_override')
        if override is not None:
            return override
        if self.MODEL_SPECS:
            return list(self.MODEL_SPECS)
        return ensure_model_specs(self.models, [])

    @model_specs.setter
    def model_specs(self, value):
        self.__dict__['_sweep_model_specs_override'] = list(value)

    @property
    def wavefields(self):
        override = self.__dict__.get('_sweep_wavefields_override')
        if override is not None:
            return override
        if self.FIELD_SPECS:
            return [spec.name for spec in self.FIELD_SPECS]
        raise NotImplementedError(
            f"{type(self).__name__} must declare ``FIELD_SPECS`` or set "
            "``self.wavefields``."
        )

    @wavefields.setter
    def wavefields(self, value):
        self.__dict__['_sweep_wavefields_override'] = list(value)

    @property
    def models(self):
        override = self.__dict__.get('_sweep_models_override')
        if override is not None:
            return override
        if self.MODEL_SPECS:
            return [spec.name for spec in self.MODEL_SPECS]
        raise NotImplementedError(
            f"{type(self).__name__} must declare ``MODEL_SPECS`` or set "
            "``self.models``."
        )

    @models.setter
    def models(self, value):
        self.__dict__['_sweep_models_override'] = list(value)

    @classmethod
    def _field_specs_for_query(cls):
        field_specs = getattr(cls, "FIELD_SPECS", None)
        if field_specs is not None:
            return list(field_specs)

        try:
            equation = cls()
        except Exception as exc:
            raise TypeError(
                f"{cls.__name__} does not define class-level FIELD_SPECS, so querying fields "
                "from the class requires instantiation. Instantiate the equation first or "
                "define FIELD_SPECS on the class."
            ) from exc

        return list(equation.field_specs)

    @classmethod
    def _model_specs_for_query(cls):
        model_specs = getattr(cls, "MODEL_SPECS", None)
        if model_specs is not None:
            return ensure_model_specs(cls._model_names_for_query(), list(model_specs))

        try:
            equation = cls()
        except Exception as exc:
            raise TypeError(
                f"{cls.__name__} does not define class-level MODEL_SPECS, so querying models "
                "from the class requires instantiation. Instantiate the equation first or "
                "define MODEL_SPECS on the class."
            ) from exc

        return list(equation.model_specs)

    @classmethod
    def _model_names_for_query(cls):
        model_specs = getattr(cls, "MODEL_SPECS", None)
        if model_specs is not None:
            return [spec.name for spec in model_specs]
        try:
            equation = cls()
        except Exception as exc:
            raise TypeError(
                f"{cls.__name__} does not define class-level MODEL_SPECS, so querying model names "
                "from the class requires instantiation. Instantiate the equation first or "
                "define MODEL_SPECS on the class."
            ) from exc
        return list(equation.models)

    @classmethod
    def _field_specs_from_target(cls, target):
        if isinstance(target, WaveEquation):
            return list(target.field_specs)
        if isinstance(target, type) and issubclass(target, WaveEquation):
            return target._field_specs_for_query()
        raise TypeError("target must be a WaveEquation instance or subclass")

    @classmethod
    def _model_specs_from_target(cls, target):
        if isinstance(target, WaveEquation):
            return list(target.model_specs)
        if isinstance(target, type) and issubclass(target, WaveEquation):
            return target._model_specs_for_query()
        raise TypeError("target must be a WaveEquation instance or subclass")

    @property
    def default_source_fields(self):
        source_specs = available_role_specs(self.field_specs, "source")
        if source_specs:
            return [source_specs[0].name]
        return [self.wavefields[0]]

    @property
    def default_receiver_fields(self):
        receiver_specs = available_role_specs(self.field_specs, "receiver")
        if receiver_specs:
            return [receiver_specs[0].name]
        return [self.wavefields[0]]

    @hybridmethod
    def available_source_fields(target):
        specs = WaveEquation._field_specs_from_target(target)
        return [
            spec for spec in available_role_specs(specs, "source")
            if not spec.internal and not spec.boundary_related
        ]

    @hybridmethod
    def available_receiver_fields(target):
        specs = WaveEquation._field_specs_from_target(target)
        return [
            spec for spec in available_role_specs(specs, "receiver")
            if not spec.internal and not spec.boundary_related
        ]

    @hybridmethod
    def available_fields(target, role=None, include_internal=False, include_boundary=False):
        specs = WaveEquation._field_specs_from_target(target)
        if role is None:
            selected = list(specs)
        elif role in {"source", "receiver"}:
            selected = available_role_specs(specs, role)
        else:
            raise ValueError("role must be one of None, 'source', or 'receiver'.")

        if not include_internal:
            selected = [spec for spec in selected if not spec.internal]
        if not include_boundary:
            selected = [spec for spec in selected if not spec.boundary_related]
        return selected

    @hybridmethod
    def describe_field(target, name):
        specs = WaveEquation._field_specs_from_target(target)
        for spec in specs:
            if spec.name == name or name in spec.aliases:
                alias_text = f" Aliases: {', '.join(spec.aliases)}." if spec.aliases else ""
                return f"{spec.name}: {spec.description}{alias_text}".strip()
        available = format_field_specs(specs)
        raise KeyError(f"Unknown field '{name}'. Available fields:\n{available}")

    @hybridmethod
    def available_models(target):
        return WaveEquation._model_specs_from_target(target)

    @hybridmethod
    def describe_model(target, name):
        specs = WaveEquation._model_specs_from_target(target)
        for spec in specs:
            if spec.name == name or name in spec.aliases:
                alias_text = f" Aliases: {', '.join(spec.aliases)}." if spec.aliases else ""
                unit_text = f" Units: {spec.unit}." if spec.unit else ""
                req_text = "" if spec.required else " Optional."
                return f"{spec.name}: {spec.description}{alias_text}{unit_text}{req_text}".strip()
        available = format_model_specs(specs)
        raise KeyError(f"Unknown model '{name}'. Available models:\n{available}")

    @property
    def cuda_layout(self):
        return None

class FirstOrderEquation(WaveEquation, ):
    """
    Base class for first-order equations.
    This class can be extended to implement specific first-order equations.
    """

    def __init__(self, spatial_order=4, device='cpu', backend='torch', ndim=2, **kwargs):
        """
        Initialize the first-order equation with an initial condition.

        :param initial_condition: The initial condition for the equation.
        """
        WaveEquation.__init__(self, spatial_order, device, backend, **kwargs)
        self.so = spatial_order
        self.backend = backend
        self.ndim = ndim
        self.use_habc = False
        self.pd = StaggeredDerivative(spatial_order, device, backend, ndim=ndim)
        self.pd.to_backend(to_backend)

    def init(self, shape, device='cpu', h=1.0):
        self.k, self.kx, self.kz = [to_backend(d, self.backend, device) for d in init_wavenumbers(shape, h)]

    #: Whether the step keeps every field zero on the grid-edge halo, as the
    #: compiled kernels do: a class that sets it passes ``self.halo_keep`` to
    #: its step, which zeroes the velocities after the velocity half step and
    #: the stresses after the stress half step (``_halo_wall.halo_wall``).
    HALO_WALL_IN_STEP = False

    #: How deep that wall is, in half-stencils of ``so // 2`` cells: 2 for a
    #: step whose compiled update differentiates a derivative that is itself
    #: only computed inside the first halo (``DASZhao``, ``DASZhao3D``), so the
    #: update reaches no closer to the grid edge than ``2 * (so // 2)`` cells.
    HALO_WALL_STENCILS = 1

    def init_abc(self, type='cpml', **kwargs):
        """Set up the absorbing profiles, then ``halo_keep``
        (:meth:`WaveEquation._halo_keep_for`) for a class with
        ``HALO_WALL_IN_STEP``, else None.

        The compiled velocity and stress kernels both skip the outermost
        ``so // 2`` cells, so the stress half reads zero velocities there and
        the next velocity half reads zero stresses.  A wall once per step is not
        enough: the stress half would read the velocities the eager velocity
        half has just written into the halo."""
        super().init_abc(type=type, **kwargs)
        self.halo_keep = (self._halo_keep_for(kwargs.get('shape'), self.HALO_WALL_STENCILS * (self.so // 2))
                          if self.HALO_WALL_IN_STEP else None)

    def _axis_spacing(self, h, axis):
        axis = axis if axis >= 0 else self.ndim + axis
        if axis < 0 or axis >= self.ndim:
            raise ValueError(f"Axis {axis} is out of bounds for ndim={self.ndim}.")

        # isinstance (not np.isscalar) keeps this traceable under torch.compile:
        # np.isscalar returns a Python bool that triggers a Dynamo graph break
        # (a hard error under fullgraph=True). numpy scalars (np.float32, 0-d
        # arrays) fall through to the ndim==0 branch below, so behaviour is
        # unchanged; np.float64 is a Python float subclass and matches here.
        if isinstance(h, (int, float)):
            return h

        if hasattr(h, "ndim") and getattr(h, "ndim", 0) == 0:
            return h

        return h[axis]

    def _spacings_2d(self, h):
        return self._axis_spacing(h, 0), self._axis_spacing(h, 1)

    def _spacings_3d(self, h):
        return (
            self._axis_spacing(h, 0),
            self._axis_spacing(h, 1),
            self._axis_spacing(h, 2),
        )

class SecondOrderEquation(LaplaceGradientOps, WaveEquation):
    """
    Base class for second-order equations.
    This class can be extended to implement specific second-order equations.
    """

    def _apply_free_surface(self, fields):
        """Enforce ``p = 0`` (pressure release) at every active free-surface face
        by zeroing that face's ``so//2`` halo band.  ``self.fs_faces`` (set by the
        propagator) selects the faces; for the top-only default the single
        iteration is bit-identical to ``zero_top_halo_fields(..., axis=-2)``."""
        halo = self.so // 2
        fs_faces = getattr(self, "fs_faces", None)
        if not fs_faces:
            return zero_top_halo_fields(fields, halo, axis=-2)
        for face, active in enumerate(fs_faces):
            if not active:
                continue
            shape_axis, side = face_axis_side(face, self.ndim)
            field_axis = field_z_like_axis(shape_axis, self.ndim)
            fields = zero_edge_halo_fields(
                fields, halo, axis=field_axis, side=("low" if side == 0 else "high")
            )
        return fields

    #: The fields that hold the next wavefield after a step; the eager
    #: propagator keeps them zero on the grid-edge halo (``halo_keep``).
    HALO_WALL_FIELDS = ("h1", "sh1")

    def init_abc(self, type='cpml', **kwargs):
        """Set up the absorbing profiles, then ``halo_keep``
        (:meth:`WaveEquation._halo_keep_for`): the eager propagator zeroes the
        ``HALO_WALL_FIELDS`` outside it after each step, a ``u = 0`` wall one
        halo out, as in the compiled kernels."""
        super().init_abc(type=type, **kwargs)
        self.halo_keep = self._halo_keep_for(kwargs.get('shape'))

    def __init__(self, spatial_order=4, device='cpu', backend='torch', **kwargs):
        """
        Initialize the second-order equation with an initial condition.

        :param initial_condition: The initial condition for the equation.
        """
        LaplaceGradientOps.__init__(self, backend=backend)
        WaveEquation.__init__(self, spatial_order, device, backend, **kwargs)
        dim = kwargs.get('dim', 2)
        self.ndim = dim
        self.so = spatial_order
        self.backend = backend
        self.device = device
        self.use_habc = False
        self.habc_masks = None
        self.abcn = 50 # only useful for HABC
        self.laplace_kernels = None

        kernel_func = {2: generate_convolution_kernel, 3: generate_convolution_kernel}[dim]
        self.kernel = to_backend(kernel_func(spatial_order), backend=backend, device=device)

        self.kf = kernel_func
        # Subclasses that take first derivatives call
        # ``self.init_grad_kernels()`` after ``__init__``, on every device;
        # ``None`` means ``self.gradient(u, h, axis, kernels=None)`` falls
        # back to ``torch.gradient``, second order whatever spatial_order.
        self.grad_kernels = None

    def _prepare_separable_laplace_kernels(self):
        if self.backend != 'torch':
            return self.kernel
        from sweep.operators.torch import register_stencil
        if self.kernel.ndim == 1:
            if self.ndim == 3:
                return (
                    register_stencil(self.kernel.view(1, 1, -1, 1, 1).contiguous()),
                    register_stencil(self.kernel.view(1, 1, 1, -1, 1).contiguous()),
                    register_stencil(self.kernel.view(1, 1, 1, 1, -1).contiguous()),
                )
            return (
                register_stencil(self.kernel.view(1, 1, -1, 1).contiguous()),
                register_stencil(self.kernel.view(1, 1, 1, -1).contiguous()),
            )
        return self.kernel

    def init_separable_laplace(self):
        """Build the separable 1-D second-derivative kernel stack.

        Dispatches on ``self.ndim`` (2 or 3) — no explicit mode argument
        needed. The kernel stack is stored on ``self.laplace_kernels``
        and consumed by ``self.separable_d2_2d`` / ``separable_d2_3d``
        (per-axis components) and ``self.laplacian_2d`` /
        ``laplacian_3d`` (isotropic ``∇²u`` shortcut).

        Replaces the old ``init_laplace(ltype='1dsep'|'3dsep')`` entry,
        which required callers to repeat what ``self.ndim`` already
        encoded.
        """
        self.kernel = to_backend(
            self.kf(self.so, mode='x')[0, 0][self.so // 2, :],
            backend=self.backend, device=self.device,
        )
        self.laplace_kernels = self._prepare_separable_laplace_kernels()

    def laplacian(self, u, h):
        """Isotropic Laplacian ``∇²u`` using cached ``self.laplace_kernels``.

        Auto-dispatches on ``self.ndim`` (2 or 3); unpacks the scalar /
        per-axis ``h`` for you. Use this from your ``func()`` instead of
        the lower-level :meth:`laplacian_2d` / :meth:`laplacian_3d` when
        the equation is isotropic.

        Args:
            u: Input wavefield, shape ``(B, 1, nz, nx)`` for 2-D or
                ``(B, 1, nz, ny, nx)`` for 3-D.
            h: Grid spacing — either a scalar or a length-``ndim`` array
                / tuple. Forwarded through :meth:`_spacings_2d` /
                :meth:`_spacings_3d` for unpacking.

        Returns:
            A tensor of the same shape as ``u`` containing ``∇²u``.

        Requires that :meth:`init_separable_laplace` was called in the
        equation's ``__init__``.
        """
        if self.ndim == 2:
            hz, hx = self._spacings_2d(h)
            return self.laplacian_2d(u, self.laplace_kernels, hz, hx)
        hz, hy, hx = self._spacings_3d(h)
        return self.laplacian_3d(u, self.laplace_kernels, hz, hy, hx)

    def separable_d2(self, u, h):
        """Per-axis 2nd derivative components using cached kernels.

        Auto-dispatches on ``self.ndim`` (2 or 3); unpacks ``h``. Use
        this when the equation is anisotropic and needs the components
        separately (e.g. VTI / TTI ``d²u/∂z²`` and ``d²u/∂x²``
        weighted by different stiffness factors).

        Args:
            u: Input wavefield.
            h: Grid spacing (scalar or length-``ndim``).

        Returns:
            ``(d2u_dz2, d2u_dx2)`` in 2-D or
            ``(d2u_dz2, d2u_dy2, d2u_dx2)`` in 3-D — a tuple of tensors
            of the same shape as ``u``.
        """
        if self.ndim == 2:
            hz, hx = self._spacings_2d(h)
            return self.separable_d2_2d(u, self.laplace_kernels, hz, hx)
        hz, hy, hx = self._spacings_3d(h)
        return self.separable_d2_3d(u, self.laplace_kernels, hz, hy, hx)

    def init_grad_kernels(self):
        """Build 2-D 1st-derivative fixed-stencil kernels for the fast path.

        Stored as ``self.gkernel_x / self.gkernel_z`` and bundled into
        ``self.grad_kernels = {-2: gkernel_z, -1: gkernel_x}``, ready to
        pass through ``self.gradient(u, h, axis, kernels=self.grad_kernels)``
        in the equation's step function. The fast path uses a single
        ``conv2d`` per axis and is ~5-10x faster than the default
        ``torch.gradient`` fallback on CUDA.

        The fallback is a different operator, not just a slower one:
        ``torch.gradient`` is second order (one-sided at the edges) whatever
        ``spatial_order``, these kernels have the equation's FD order.  An
        equation that takes first derivatives must call this on every
        device, or its CPU and CUDA runs solve different schemes.

        Call after :meth:`init_separable_laplace`. Only meaningful for 2-D
        equations; 3-D equations call :meth:`init_grad_kernels_3d`.
        """
        self.gkernel_x = to_backend(
            self.kf(self.so, derivative_order=1, mode='x',
                    no_center=True, grid='normal', sign=-1),
            backend=self.backend, device=self.device,
        )
        self.gkernel_z = to_backend(
            self.kf(self.so, derivative_order=1, mode='z',
                    no_center=True, grid='normal', sign=-1),
            backend=self.backend, device=self.device,
        )
        self.grad_kernels = {-2: self.gkernel_z, -1: self.gkernel_x}
        if self.backend == 'torch':
            from sweep.operators.torch import register_stencil
            for k in self.grad_kernels.values():
                register_stencil(k)

    def init_grad_kernels_3d(self):
        """Build 3-D 1st-derivative fixed-stencil kernels of the equation's FD order.

        The 3-D twin of :meth:`init_grad_kernels`: ``self.grad_kernels =
        {-3: z, -2: y, -1: x}``, each a ``(1, 1, n, n, n)`` stencil with the
        ``spatial_order`` first-derivative coefficients along its axis -- the
        operator ``impl='c'`` takes the CPML derivatives with.  Without them
        ``self.gradient`` falls back to ``torch.gradient`` (second order), and
        eager runs another CPML scheme than ``impl='c'``.
        """
        from .acoustic_vrz import _gradient_kernel3d
        c = self.so // 2
        thin = {-3: (slice(None), slice(c, c + 1), slice(c, c + 1)),
                -2: (slice(c, c + 1), slice(None), slice(c, c + 1)),
                -1: (slice(c, c + 1), slice(c, c + 1), slice(None))}
        # One axis of the (n, n, n) stencil cube, (1, 1, n, 1, 1) and its
        # rotations: the same taps, so the same values, but an uncompiled
        # conv3d over n instead of n**3 cells (all but n of them zero).
        self.grad_kernels = {
            ax: to_backend(np.ascontiguousarray(_gradient_kernel3d(self.so, ax)[(0, 0) + thin[ax]][None, None]),
                           backend=self.backend, device=self.device)
            for ax in (-3, -2, -1)
        }
        if self.backend == 'torch':
            from sweep.operators.torch import register_stencil
            for k in self.grad_kernels.values():
                register_stencil(k)

    def init(self, shape, device='cpu', h=1.0):
        self.k, self.kx, self.kz = [to_backend(d, self.backend, device) for d in init_wavenumbers(shape, h)]

    def _axis_spacing(self, h, axis):
        axis = axis if axis >= 0 else self.ndim + axis
        if axis < 0 or axis >= self.ndim:
            raise ValueError(f"Axis {axis} is out of bounds for ndim={self.ndim}.")

        # isinstance (not np.isscalar) keeps this traceable under torch.compile:
        # np.isscalar returns a Python bool that triggers a Dynamo graph break
        # (a hard error under fullgraph=True). numpy scalars (np.float32, 0-d
        # arrays) fall through to the ndim==0 branch below, so behaviour is
        # unchanged; np.float64 is a Python float subclass and matches here.
        if isinstance(h, (int, float)):
            return h

        if hasattr(h, "ndim") and getattr(h, "ndim", 0) == 0:
            return h

        return h[axis]

    def _spacings_2d(self, h):
        return self._axis_spacing(h, 0), self._axis_spacing(h, 1)

    def _spacings_3d(self, h):
        return (
            self._axis_spacing(h, 0),
            self._axis_spacing(h, 1),
            self._axis_spacing(h, 2),
        )


    
