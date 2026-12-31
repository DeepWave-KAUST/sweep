from .base import FirstOrderEquation
from .cuda_layout import CUDALayoutSpec, history_fields, record_multi
from .fields import FieldSpec, ModelSpec, ensure_field_specs
from ._registry import register_equation
from ._cpml import cpml_update
from ._invariants import at_half_step, once

def step_cpml(p, vx, vz, phix, phiz, psix, psiz, vp, rho, dt, h, b, pd, pml=None, invariants=None, half=None):

    az, bz, azh, bzh, ax, bx, axh, bxh = pml
    # az, bz, dbzdz, ax, bx, dbxdx = b

    # Update vx and vz
    p_x = pd.x_backward(p)
    p_z = pd.z_backward(p)
 
    p_z, psi_z = cpml_update(p_z, psiz, azh, bzh, (p, pd.kzb, pd._spacing["z"]))
    vz = vz - once(invariants, "dt/rho", lambda: dt / rho) * p_z

    p_x, psi_x = cpml_update(p_x, psix, axh, bxh, (p, pd.kxb, pd._spacing["x"]))
    vx = vx - once(invariants, "dt/rho", lambda: dt / rho) * p_x
    # Update p
    vx, vz = at_half_step(half, vx, vz)
    vx_x = pd.x_forward(vx)
    vz_z = pd.z_forward(vz)
    div_v = 0.

    vz_z, phiz = cpml_update(vz_z, phiz, az, bz, (vz, pd.kzf, pd._spacing["z"]))
    div_v = div_v + vz_z

    vx_x, phix = cpml_update(vx_x, phix, ax, bx, (vx, pd.kxf, pd._spacing["x"]))
    div_v = div_v + vx_x

    p = p - once(invariants, "vp2*rho*dt", lambda: vp**2 * rho * dt) * (vz_z + vx_x)

    return p, vx, vz, phix, phiz, psi_x, psi_z

def step_spml(px, pz, vx, vz, vp, rho, dt, h, b, pd, pml=None, invariants=None):

    bx, bz = pml
    p = px + pz

    p_x = pd.x_backward(p)
    p_z = pd.z_backward(p)

    vx = ((1.-0.5*dt*bx)*vx+once(invariants, "dt/rho", lambda: dt/rho)*p_x)/(1.+0.5*dt*bx)
    vz = ((1.-0.5*dt*bz)*vz+once(invariants, "dt/rho", lambda: dt/rho)*p_z)/(1.+0.5*dt*bz)

    vx_x = pd.x_forward(vx)
    vz_z = pd.z_forward(vz)

    px = ((1.-0.5*dt*bx)*px+once(invariants, "vp2*rho*dt", lambda: vp**2 * rho * dt) * vx_x)/(1.+0.5*dt*bx)
    pz = ((1.-0.5*dt*bz)*pz+once(invariants, "vp2*rho*dt", lambda: vp**2 * rho * dt) * vz_z)/(1.+0.5*dt*bz)

    return px, pz, vx, vz


def step_cpml_3d(p, vx, vy, vz, phix, phiy, phiz, psix, psiy, psiz, vp, rho, dt, h, b, pd,
                 pml=None, invariants=None, half=None):
    """One leapfrog step of the 3-D variable-density acoustic system (cpmls).

    The 2-D step_cpml with a y axis: the velocities sit half a cell before the
    pressure node on each axis (``v -= dt/rho * (Db(p) + psi)``), the pressure
    takes the forward difference of each velocity (``p -= vp^2 rho dt *
    sum(Df(v) + phi)``), psi with the half-step profiles and phi with the
    integer-node ones.
    """
    az, bz, azh, bzh, ay, by, ayh, byh, ax, bx, axh, bxh = pml
    D = once(invariants, "dt/rho", lambda: dt / rho)

    p_z = pd.z_backward(p)
    p_z, psi_z = cpml_update(p_z, psiz, azh, bzh, (p, pd.kzb, pd._spacing["z"]))
    vz = vz - D * p_z

    p_y = pd.y_backward(p)
    p_y, psi_y = cpml_update(p_y, psiy, ayh, byh, (p, pd.kyb, pd._spacing["y"]))
    vy = vy - D * p_y

    p_x = pd.x_backward(p)
    p_x, psi_x = cpml_update(p_x, psix, axh, bxh, (p, pd.kxb, pd._spacing["x"]))
    vx = vx - D * p_x

    vx, vy, vz = at_half_step(half, vx, vy, vz)
    vz_z = pd.z_forward(vz)
    vz_z, phiz = cpml_update(vz_z, phiz, az, bz, (vz, pd.kzf, pd._spacing["z"]))
    vy_y = pd.y_forward(vy)
    vy_y, phiy = cpml_update(vy_y, phiy, ay, by, (vy, pd.kyf, pd._spacing["y"]))
    vx_x = pd.x_forward(vx)
    vx_x, phix = cpml_update(vx_x, phix, ax, bx, (vx, pd.kxf, pd._spacing["x"]))

    p = p - once(invariants, "vp2*rho*dt", lambda: vp**2 * rho * dt) * ((vz_z + vy_y) + vx_x)

    return p, vx, vy, vz, phix, phiy, phiz, psi_x, psi_y, psi_z


@register_equation()
class Acoustic1st(FirstOrderEquation):
    """First-order 2-D acoustic wave equation in pressure-velocity form.

    Variable-density scalar acoustics on a staggered grid: a pressure field
    ``p`` and particle velocities ``(vx, vz)`` evolve together. The default
    boundary type is ``'cpmls'`` (staggered-grid recursive CPML), which
    couples four memory variables (``phix``, ``phiz``, ``psix``, ``psiz``);
    ``'spml'`` is also supported and switches to a split-pressure
    formulation with two pressure components ``(px, pz)`` instead of
    ``p``.

    Reference: 10.1190/GEO2011-0345.1.

    !!! info "Models (constructor input order)"

        - ``vp`` (m/s): Acoustic P-wave velocity model.
        - ``rho`` (kg/m^3): Density model.

    !!! info "Wavefields (``cpmls`` mode — the default)"

        - ``p`` (aliases: ``pressure``): Acoustic pressure field; default source and receiver.
        - ``vx`` (aliases: ``velocity_x``): Particle velocity in the x direction.
        - ``vz`` (aliases: ``velocity_z``): Particle velocity in the z direction.
        - ``phix``: CPML memory variable for the x-derivative term (internal).
        - ``phiz``: CPML memory variable for the z-derivative term (internal).
        - ``psix``: CPML auxiliary field in the x direction (internal).
        - ``psiz``: CPML auxiliary field in the z direction (internal).

    !!! info "Wavefields (``spml`` mode)"

        - ``px``: Split-field pressure component in the x direction (internal).
        - ``pz``: Split-field pressure component in the z direction (internal).
        - ``vx`` (aliases: ``velocity_x``): Particle velocity in the x direction.
        - ``vz`` (aliases: ``velocity_z``): Particle velocity in the z direction.

    !!! info "Defaults"

        - ``source_type``: ``['p']``
        - ``receiver_type``: ``['p']``
        - ``pml_type``: ``'cpmls'``

    ``impl='c'`` (CUDA and the host core) covers the default ``'cpmls'``
    boundary: forward, full / boundary-saving / chunked-checkpoint
    gradients of ``vp`` and ``rho``. ``'spml'`` runs on ``impl='eager'``
    only, and so do recursive checkpointing and the source-wavelet
    gradient.
    """

    # what picks this class: see sweep.equations.find; a subclass states only
    # what differs from its bases
    supports_batched_models = True                # a model per shot, (B, *spatial)
    traits = dict(physics="acoustic", symmetry="iso", attenuation=None, formulation="velocity-pressure",
                  grid="sg", purpose="forward", parameterization=None, ndim=2)
    MODEL_SPECS = (
        ModelSpec("vp", aliases=("velocity",), description="Acoustic P-wave velocity model.", unit="m/s"),
        ModelSpec("rho", aliases=("density",), description="Density model.", unit="kg/m^3"),
    )

    default_pml_type = "cpmls"  # acoustic1st does not support 'cpmlr'; supported: ['cpmls', 'spml'].
    takes_invariants = True

    # Compiled kernels: csrc/cuda/equations/acoustic1st2d (cpmls only; the
    # driver refuses the two 'spml' profiles).
    C_NAME = "acoustic1st2d"

    # backward_recursive_ckpt is bound but refuses: refuse
    # Ckpt(mode='recursive') at construction instead of at the first backward.
    C_HAS_RECURSIVE_CKPT = False
    # The compiled kernels implement the CPML form only; 'spml' resolves to
    # eager (see propagator.torch._c_serves_pml).
    C_PML_TYPES = ("cpmls",)

    # The step has no free-surface code: with free_surface=True the top would
    # silently stay the edge of the padded array (a misplaced reflector that
    # moves with spatial_order), so a request is refused instead.
    supports_free_surface = False
    free_surface_unsupported_reason = (
        "its time step has no free-surface implementation (the top would stay the "
        "edge of the padded array, not a pressure-release surface)")

    HALF_STEP_FIELDS = (1, 2)  # what func(half=...) takes: see _invariants.at_half_step

    def __init__(self, spatial_order=4, device='cpu', backend='torch', **kwargs):
        """Build the first-order acoustic equation operator.

        Args:
            spatial_order: FD accuracy order of the staggered first-derivative operator — e.g.
                ``spatial_order=4`` is fourth-order accurate.
                Internally the half-stencil width is
                ``M = spatial_order // 2`` (used for loop bounds and PML padding). Must
                be an even integer (``2, 4, 6, 8, 10, …``). Higher orders
                reduce grid dispersion at the cost of more compute per
                step and a wider PML halo. The compiled ``impl='c'``
                kernels are specialised for ``spatial_order`` 2, 4, 6 and 8
                (higher orders take a slower generic path); the PyTorch /
                JAX eager path accepts any even order. Defaults to 4.
            device: Device for the operator's static gradient kernels.
                Use ``'cuda'`` / a ``torch.device`` for GPU runs.
                Defaults to ``'cpu'``.
            backend: Array / programming backend, ``'torch'`` (default) or
                ``'jax'`` (for ``PropJax``; needs jax installed).
            **kwargs: forwarded to :class:`FirstOrderEquation` for
                forward-compatibility (currently unused).
        """
        super().__init__(spatial_order, device, backend)
        # Pre-set the cpmls wavefield list so introspection (default_source_fields,
        # field_specs, etc.) works before the propagator calls setup_pml.
        self.wavefields = self.wavefields_cpml()

    def setup_pml(self, pml_type):
        self.wavefields = {
            'cpmls': self.wavefields_cpml(),
            'spml': self.wavefields_spml()
            }[pml_type]
        self.step = {
            'cpmls': step_cpml,
            'spml': step_spml
            }[pml_type]
    
    def wavefields_cpml(self):
        return ['p', 'vx', 'vz', 'phix', 'phiz', 'psix', 'psiz']

    def wavefields_spml(self):
        return ['px', 'pz', 'vx', 'vz']

    @property
    def field_specs(self):
        specs = []
        if "p" in self.wavefields:
            specs.append(
                FieldSpec("p", aliases=("pressure",), description="Acoustic pressure field.", supports_source=True, supports_receiver=True)
            )
        specs.extend([
            FieldSpec("vx", aliases=("velocity_x",), description="Particle velocity in the x direction.", supports_receiver=True),
            FieldSpec("vz", aliases=("velocity_z",), description="Particle velocity in the z direction.", supports_receiver=True),
            FieldSpec("px", description="Split-field pressure component in the x direction.", internal=True, boundary_related=True),
            FieldSpec("pz", description="Split-field pressure component in the z direction.", internal=True, boundary_related=True),
            FieldSpec("phix", description="CPML memory variable for the x-derivative term.", internal=True, boundary_related=True, cpml_axis="x"),
            FieldSpec("phiz", description="CPML memory variable for the z-derivative term.", internal=True, boundary_related=True, cpml_axis="z"),
            FieldSpec("psix", description="CPML auxiliary field in the x direction.", internal=True, boundary_related=True, cpml_axis="x"),
            FieldSpec("psiz", description="CPML auxiliary field in the z direction.", internal=True, boundary_related=True, cpml_axis="z"),
        ])
        return ensure_field_specs(self.wavefields, specs)

    @property
    def default_source_fields(self):
        # 'p' exists only in cpmls mode; in spml mode the pressure is split into px/pz.
        return ["p"] if "p" in self.wavefields else ["px"]

    @property
    def default_receiver_fields(self):
        # Pressure if available; otherwise particle velocity in x (spml mode).
        return ["p"] if "p" in self.wavefields else ["vx"]

    @property
    def supported_pml(self):
        return ['cpmls', 'spml']

    @property
    def cuda_layout(self):
        """CUDA buffer layout (csrc/cuda/equations/acoustic1st2d).

        base_nvar = 3 (p, vx, vz); pml_nvar = 4 (phix, phiz, psix, psiz);
        the boundary-saving reconstruction, the last state and the history
        hold the 3 physical fields; the backward workspace is two
        pre-multiply scratch grids, a read-only zero "previous state" and
        the checkpoint mode's chunk-boundary pressure seed, plus in that mode
        the velocity seeds and in the boundary-saving mode the two gradient
        accumulators and the velocity pre-multiply grids (WorkspaceSlot in
        backward.cu); derived models dt/rho and vp^2*rho*dt.
        """
        return CUDALayoutSpec(
            record_shape=record_multi(),
            # u_chunk: the replayed chunk's p, vx, vz (acoustic1st2d/backward.cu)
            checkpoint_replay_shapes=lambda B, nt, grid, seg, mode: [(seg, 3, B, *grid)],
            save_all_shape=history_fields(3),   # p, vx, vz
            base_nvar=3,
            pml_nvar=4,
            last_two_nvar=1,
            last_two_storage_nvar=3,
            backward_workspace_shapes=lambda B, nt, grid, mode: {"ckpt": 6, "bs": 8}.get(mode, 4) * [[B, 1, *grid]],
            bs_reconstruction_nvar=3,   # p, vx, vz (no CPML memory in the reconstruction)
            derived_model_nvar=2,       # dt/rho, vp^2*rho*dt (acoustic1st2d/models.h)
        )

    def func(self, wavefields, models, dt, h, b, **kwargs):
        return self.step(*wavefields, *models, dt, h, b, pd=self.pd, pml=self.b, **kwargs)

    def interior_substeps(self):
        """The lossless-interior leapfrog as an ordered list of reversible
        sub-steps (single source of truth — used for BOTH forward and reverse).

        Each sub-step updates ONE field group using the OTHER (a pure shear), so
        evaluating it at ``-dt`` exactly inverts it; composing the list in
        reverse order at ``-dt`` therefore inverts the whole step exactly — no
        separate, sign-flipped reverse body to maintain.  The forward step is
        ``compose(substeps, +dt)`` in order (+ CPML, handled by ``func``)."""
        pd = self.pd

        def sub_v(wf, models, dt, h):          # velocities from pressure
            p, vx, vz = wf[0], wf[1], wf[2]
            rho = models[1]
            vz = vz - dt / rho * pd.z_backward(p)
            vx = vx - dt / rho * pd.x_backward(p)
            return [p, vx, vz, *wf[3:]]

        def sub_p(wf, models, dt, h):          # pressure from velocities
            p, vx, vz = wf[0], wf[1], wf[2]
            vp, rho = models[0], models[1]
            p = p - vp ** 2 * rho * dt * (pd.z_forward(vz) + pd.x_forward(vx))
            return [p, vx, vz, *wf[3:]]

        return [sub_v, sub_p]   # forward order; reverse = reversed(...) at -dt


@register_equation()
class Acoustic1st3D(FirstOrderEquation):
    """First-order 3-D acoustic wave equation in pressure-velocity form.

    The 3-D counterpart of :class:`Acoustic1st`: variable-density scalar
    acoustics on a staggered grid, a pressure ``p`` and particle velocities
    ``(vx, vy, vz)``, with the staggered recursive CPML ``'cpmls'`` (six
    memory variables).  ``'spml'`` is not offered in 3-D.

    Reference: 10.1190/GEO2011-0345.1.

    !!! info "Models (constructor input order)"

        - ``vp`` (m/s): Acoustic P-wave velocity model.
        - ``rho`` (kg/m^3): Density model.

    !!! info "Wavefields"

        - ``p`` (aliases: ``pressure``): Acoustic pressure field; default source and receiver.
        - ``vx``, ``vy``, ``vz``: Particle velocities.
        - ``phix``, ``phiy``, ``phiz``: CPML memory variables of the velocity divergence (internal).
        - ``psix``, ``psiy``, ``psiz``: CPML memory variables of the pressure gradient (internal).

    !!! info "Defaults"

        - ``source_type``: ``['p']``
        - ``receiver_type``: ``['p']``
        - ``pml_type``: ``'cpmls'``

    ``impl='c'`` (CUDA and the host core) covers forward and the full /
    boundary-saving / chunked-checkpoint gradients of ``vp`` and ``rho``;
    recursive checkpointing and the source-wavelet gradient run on
    ``impl='eager'`` only.
    """

    supports_batched_models = True                # a model per shot, (B, *spatial)
    traits = dict(physics="acoustic", symmetry="iso", attenuation=None, formulation="velocity-pressure",
                  grid="sg", purpose="forward", parameterization=None, ndim=3)
    MODEL_SPECS = Acoustic1st.MODEL_SPECS
    FIELD_SPECS = (
        FieldSpec("p", aliases=("pressure",), description="Acoustic pressure field.", supports_source=True, supports_receiver=True),
        FieldSpec("vx", aliases=("velocity_x",), description="Particle velocity in the x direction.", supports_receiver=True),
        FieldSpec("vy", aliases=("velocity_y",), description="Particle velocity in the y direction.", supports_receiver=True),
        FieldSpec("vz", aliases=("velocity_z",), description="Particle velocity in the z direction.", supports_receiver=True),
        FieldSpec("phix", description="CPML memory variable for the x-derivative of vx.", internal=True, boundary_related=True, cpml_axis="x"),
        FieldSpec("phiy", description="CPML memory variable for the y-derivative of vy.", internal=True, boundary_related=True, cpml_axis="y"),
        FieldSpec("phiz", description="CPML memory variable for the z-derivative of vz.", internal=True, boundary_related=True, cpml_axis="z"),
        FieldSpec("psix", description="CPML memory variable for the x-derivative of p.", internal=True, boundary_related=True, cpml_axis="x"),
        FieldSpec("psiy", description="CPML memory variable for the y-derivative of p.", internal=True, boundary_related=True, cpml_axis="y"),
        FieldSpec("psiz", description="CPML memory variable for the z-derivative of p.", internal=True, boundary_related=True, cpml_axis="z"),
    )

    default_pml_type = "cpmls"
    takes_invariants = True

    # Compiled kernels: csrc/cuda/equations/acoustic1st3d.
    C_NAME = "acoustic1st3d"
    C_HAS_RECURSIVE_CKPT = False
    C_PML_TYPES = ("cpmls",)

    supports_free_surface = False
    free_surface_unsupported_reason = Acoustic1st.free_surface_unsupported_reason

    HALF_STEP_FIELDS = (1, 2, 3)  # what func(half=...) takes: see _invariants.at_half_step

    def __init__(self, spatial_order=4, device='cpu', backend='torch', **kwargs):
        """Build the 3-D first-order acoustic equation operator.

        Args:
            spatial_order: FD accuracy order of the staggered first-derivative
                operator (even; ``M = spatial_order // 2`` is the half-stencil
                width).  The compiled ``impl='c'`` kernels are specialised for
                2, 4, 6 and 8; higher orders take a slower generic path.
                Defaults to 4.
            device: Device for the operator's static gradient kernels.
                Defaults to ``'cpu'``.
            backend: ``'torch'`` (default) or ``'jax'``.
            **kwargs: forwarded to :class:`FirstOrderEquation`.
        """
        super().__init__(spatial_order, device, backend, ndim=3, **kwargs)

    def setup_pml(self, pml_type):
        if pml_type != "cpmls":
            raise ValueError(f"Acoustic1st3D supports pml_type='cpmls' only, got {pml_type!r}.")

    @property
    def default_source_fields(self):
        return ["p"]

    @property
    def default_receiver_fields(self):
        return ["p"]

    @property
    def supported_pml(self):
        return ['cpmls']

    @property
    def cuda_layout(self):
        """CUDA buffer layout (csrc/cuda/equations/acoustic1st3d).

        base_nvar = 4 (p, vx, vy, vz); pml_nvar = 6 (phix, phiy, phiz, psix,
        psiy, psiz); the boundary-saving reconstruction, the last state and
        the history hold the 4 physical fields; the backward workspace is
        three pre-multiply scratch grids, a read-only zero "previous state"
        and the checkpoint mode's chunk-boundary pressure seed, plus in that
        mode the three velocity seeds and in the boundary-saving mode the two
        gradient accumulators and the three velocity pre-multiply grids
        (WorkspaceSlot in backward.cu); derived models dt/rho and vp^2*rho*dt.
        """
        return CUDALayoutSpec(
            record_shape=record_multi(),
            checkpoint_replay_shapes=lambda B, nt, grid, seg, mode: [(seg, 4, B, *grid)],
            save_all_shape=history_fields(4),   # p, vx, vy, vz
            base_nvar=4,
            pml_nvar=6,
            last_two_nvar=1,
            last_two_storage_nvar=4,
            backward_workspace_shapes=lambda B, nt, grid, mode: {"ckpt": 8, "bs": 10}.get(mode, 5) * [[B, 1, *grid]],
            bs_reconstruction_nvar=4,   # p, vx, vy, vz
            derived_model_nvar=2,       # dt/rho, vp^2*rho*dt (acoustic1st3d/models.h)
        )

    def func(self, wavefields, models, dt, h, b, **kwargs):
        return step_cpml_3d(*wavefields, *models, dt, h, b, pd=self.pd, pml=self.b, **kwargs)

    def interior_substeps(self):
        """The lossless-interior leapfrog as reversible sub-steps (see
        :meth:`Acoustic1st.interior_substeps`)."""
        pd = self.pd

        def sub_v(wf, models, dt, h):
            p, vx, vy, vz = wf[0], wf[1], wf[2], wf[3]
            rho = models[1]
            vz = vz - dt / rho * pd.z_backward(p)
            vy = vy - dt / rho * pd.y_backward(p)
            vx = vx - dt / rho * pd.x_backward(p)
            return [p, vx, vy, vz, *wf[4:]]

        def sub_p(wf, models, dt, h):
            p, vx, vy, vz = wf[0], wf[1], wf[2], wf[3]
            vp, rho = models[0], models[1]
            p = p - vp ** 2 * rho * dt * ((pd.z_forward(vz) + pd.y_forward(vy)) + pd.x_forward(vx))
            return [p, vx, vy, vz, *wf[4:]]

        return [sub_v, sub_p]
