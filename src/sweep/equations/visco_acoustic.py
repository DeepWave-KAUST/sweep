import numpy as np
from .base import SecondOrderEquation
from .cuda_layout import CUDALayoutSpec, record_single

from .fields import FieldSpec, ModelSpec
from ._free_surface import zero_above_topo
from .utils import to_backend
from .acoustic import step_cpml
from ._invariants import once
from ._registry import register_equation


def step_visco_cpml(
        u_now, u_pre, psix, psiz, zetax, zetaz,
        vp_step, A, dt, h, b,
        lap_x, lap_z,
        pml,
        grad_op,
        grad_kernels=None,
        k=None,
        op=None,
        amplitude_damping=True,
        B1=None,
        B2=None,
        D_frac=None,
        D_k2=None,
        invariants=None,
        ):
    """Nearly constant-Q visco-acoustic step on top of the CPML acoustic step.

    Attenuation enters as two decoupled terms (Zhu & Harris, 2014) that switch
    independently: both off reduces to :func:`~sweep.equations.acoustic.step_cpml`,
    both on gives the full visco-acoustic update.  Both material inputs are the
    PREPARED forms from :meth:`ViscoAcoustic.prepare_models` (shared with the
    CUDA backend): ``vp_step = vp*cos(pi*gamma/2)`` is the paper's velocity and
    rides through the CPML step unchanged; the dispersion remainder ``B1`` /
    ``B2`` is applied spectrally after that step, upgrading its FD Laplacian to
    the fractional one, and ``A = c^2 * tau_hat`` is the amplitude-damping
    coefficient.

    ``k`` is the FFT wavenumber grid and must match ``u_now``'s trailing shape
    (PML pad plus stencil halo); ``op`` supplies the backend FFT namespace.
    """
    u_next, u_prev, psixn, psizn, zetaxn, zetazn = step_cpml(
        u_now, u_pre, psix, psiz, zetax, zetaz,
        vp_step, dt, h, b,
        lap_x, lap_z,
        pml,
        grad_op,
        grad_kernels,
        invariants=invariants,
    )

    # NCQ dispersion correction (Zhu & Harris eq. 10, eta term): the CPML step
    # above already carries -c^2 k^2 through its FD Laplacian, so the spectral
    # remainder  c^2 (k^2 - eta_hat k^(2*gbar+2))  upgrades it to the paper's
    # -c^2 eta_hat k^(2*gbar+2).  The remainder vanishes identically at
    # gamma -> 0 (B1 = B2, D_k2 = D_frac), keeping the acoustic limit exact.
    if B1 is not None:
        U = op.fft.fft2(u_now, u_next.shape[-2:], (-2, -1))
        disp = (B1 * op.fft.ifft2(D_k2 * U, u_next.shape[-2:], (-2, -1)).real
                - B2 * op.fft.ifft2(D_frac * U, u_next.shape[-2:], (-2, -1)).real)
        u_next = u_next + dt**2 * disp

    # Amplitude loss: dissipative, driven by du/dt through the spectral
    # filter ``k`` (= k^(2*gbar+1)); ``A = c^2 * tau_hat``.
    if amplitude_damping:
        dudt = (u_now - u_pre) / dt
        fft_dudt = op.fft.fft2(dudt, u_next.shape[-2:], (-2, -1))
        temp = op.fft.ifft2(k * fft_dudt, u_next.shape[-2:], (-2, -1)).real
        u_next = u_next - once(invariants, "dt2*A", lambda: dt**2 * A) * temp

    return u_next, u_prev, psixn, psizn, zetaxn, zetazn


def _grad_enabled():
    import torch
    return torch.is_grad_enabled()


def _zero_outer_halo(u, halo, backend):
    """Zero the ``halo``-wide band on all four edges of the trailing (z, x)
    axes.  Dispatch is on the equation's declared ``backend``, not on
    duck-typing: under ``torch.compile`` Dynamo answers ``hasattr(tensor,
    "clone")`` with False, which would route the traced step into the numpy
    branch.  torch: one clone + in-place slice writes (the historical code
    path, unchanged); jax (array or tracer): functional ``.at[].set`` --
    in-place under jit; anything else: numpy copy + writes."""
    if halo <= 0:
        return u
    if backend == 'jax':
        u = u.at[..., :halo, :].set(0)
        u = u.at[..., -halo:, :].set(0)
        u = u.at[..., :, :halo].set(0)
        u = u.at[..., :, -halo:].set(0)
        return u
    out = u.clone() if backend == 'torch' else np.array(u, copy=True)
    out[..., :halo, :] = 0; out[..., -halo:, :] = 0
    out[..., :, :halo] = 0; out[..., :, -halo:] = 0
    return out


def _ring_tail_slices(steps, grid, M):
    """Extra (B, *grid) time slices after ``steps`` raw ones that hold the
    forward's update on the ring of M physical cells next to the CPML bands,
    2 M (nx + nz) floats per step and shot (visco_acoustic2d/kernels.cuh
    visco_ring_tail_slices: the same ceil)."""
    nz, nx = (int(v) for v in grid[-2:])
    return -(-int(steps) * 2 * M * (nx + nz) // (nz * nx))


def _fft_work_area_slot(B, grid, device=None):
    """The cuFFT work area of the spectral step's 2-D C2C plan for this batch
    and grid, as one flat float32 slot: the compiled backend builds the very
    plan ATen would (same layout, same batch), sets its own work area from the
    pool and allocates nothing per transform.  Asked of the core of
    ``device`` (the host core needs none and answers 0); the pybind shim
    reaches the CUDA core only and takes no device."""
    from sweep.propagator._c import _get_C
    fn = _get_C().visco_acoustic2d_fft_workspace_bytes
    args = (int(B), int(grid[0]), int(grid[1]))
    try:
        nbytes = int(fn(*args, device=device)) if device is not None else int(fn(*args))
    except TypeError:
        nbytes = int(fn(*args))
    return [max(1, (nbytes + 3) // 4)]


@register_equation()
class ViscoAcoustic(SecondOrderEquation):
    """Second-order 2-D nearly constant-Q visco-acoustic wave equation.

    An attenuating counterpart to :class:`~sweep.equations.acoustic.Acoustic`:
    the pressure-like field ``h1`` is driven by ``vp**2 · Laplace(u)`` and
    absorbed by the same CPML formulation (``cpmlr`` by default), with
    attenuation added on top as two *decoupled* terms:

    * **phase shift** -- velocity dispersion, Zhu & Harris (2014) eq. 10's
      fractional Laplacian ``-c^2 eta_hat (-lap)^(gamma+1)``. Non-dissipative:
      the phase velocity follows Kjartansson's power law
      ``c_p = c0 (w/w0)^gamma`` (higher frequencies genuinely travel faster),
      so it moves the wavefront without removing energy.  Implemented as the
      CPML FD Laplacian at the paper's velocity ``c = vp*cos(pi*gamma/2)``
      plus a spectral remainder that vanishes identically as ``gamma -> 0``.
    * **amplitude damping** -- attenuation, the paper's
      ``tau d/dt (-lap)^(gamma+1/2)`` term. The dissipative term: a
      ``k^(2*gbar+1)`` wavenumber filter on du/dt removes energy, absorbing
      high frequencies more strongly (the medium acts as a distance-dependent
      low-pass). It weakens the wavefront without moving it.

    The two switch independently via ``phase_shift`` / ``amplitude_damping``
    (both default on). Both off reduces bit-exactly to ``Acoustic``; both on
    gives the full visco-acoustic response.  Heterogeneous media follow the
    paper's freezing-unfreezing treatment: every coefficient map varies in
    space, only the fractional EXPONENT is frozen at the average ``gbar``.
    ``gbar`` is still a function of Q, and the Q gradient carries its share on
    every backend.

    Because the decoupling is what makes the switches meaningful, note that the
    two effects are not physically independent -- causality ties dispersion and
    attenuation together through the Kramers-Kronig relations. The decoupled
    form is an approximation that buys the ability to treat them separately;
    the fully coupled constant-Q equation is more faithful but harder to solve.

    Parameter order: ``vp``, ``Q``, ``omega``. Wavefields: ``(h1, h2)`` plus
    the CPML auxiliaries.  ``omega`` is the reference angular frequency that
    anchors the power law -- a real model parameter with a genuine gradient
    (it enters through ``(vp/omega)^(2*gamma)``).

    Backends: eager (CPU/GPU, torch + jax) and compiled CUDA (``impl='c'``).
    The CUDA path reuses the acoustic2d CPML kernels with the prepared
    ``vp_step`` and applies the amplitude damping per step via ATen/cuFFT;
    gradient memory strategies are ``full`` and ``ckpt`` (chunk or recursive).
    Boundary saving is not supported — the damping term is dissipative and
    global, so the reverse-time reconstruction that boundary saving relies on
    does not exist; the impl='c' default silently falls back to ``full`` and
    an explicit boundary request raises.  Per-edge free surfaces work on both
    backends; topography and domain decomposition are eager-only.

    References:
        Zhu, T. and Harris, J. M., 2014, Modeling acoustic wave propagation in
        heterogeneous attenuating media using decoupled fractional Laplacians:
        Geophysics, 79(3), T105-T116, doi:10.1190/geo2013-0245.1 --
        implements the paper's eq. 10 with coefficients eq. 11 (dispersion
        validated against the Kjartansson power law to 0.4% over the band;
        attenuation to 2%).
    """

    # what picks this class: see sweep.equations.find; a subclass states only
    # what differs from its bases
    traits = dict(physics="acoustic", symmetry="iso", attenuation="constant-q", formulation="pressure",
                  grid="node", purpose="forward", parameterization=None, ndim=2)
    # Read in the step with getattr(..., None) and attached only sometimes.
    # The class default keeps the read safe for Dynamo before torch 2.5,
    # whose guard on it is a plain attribute access: on an instance without
    # the attribute it raises, once another instance has compiled the step.
    _D_cache = None
    _c_kmul_cache = None

    supports_image_topography = True   # eager func applies the staircase

    C_NAME = "visco_acoustic2d"

    MODEL_SPECS = (
        ModelSpec("vp", aliases=("velocity",), description="Visco-acoustic wave velocity model.", unit="m/s"),
        ModelSpec("Q", description="Quality factor controlling attenuation."),
        ModelSpec("omega", description="Angular reference frequency for visco-acoustic attenuation.", unit="rad/s"),
    )
    FIELD_SPECS = (
        FieldSpec("h1", aliases=("pressure", "p"), description="Primary visco-acoustic pressure-like wavefield.", supports_source=True, supports_receiver=True),
        FieldSpec("h2", aliases=("pressure_prev",), description="Previous-step pressure-like wavefield.", internal=True),
        FieldSpec("psix", description="CPML memory variable for the x-derivative term.", internal=True, boundary_related=True),
        FieldSpec("psiz", description="CPML memory variable for the z-derivative term.", internal=True, boundary_related=True),
        FieldSpec("zetax", description="CPML auxiliary wavefield for the x-direction update.", internal=True, boundary_related=True),
        FieldSpec("zetaz", description="CPML auxiliary wavefield for the z-direction update.", internal=True, boundary_related=True),
    )

    default_pml_type = "cpmlr"
    takes_invariants = True

    # Eager ``func`` honours a per-edge free surface (any subset of the 4 faces,
    # each pressure-release) via ``self.fs_faces``; the zeroing is the shared
    # ``SecondOrderEquation._apply_free_surface`` (bit-identical to the old
    # top-only ``zero_top_halo_fields`` when only the top face is active).
    supports_per_edge_free_surface = True

    # The CUDA backend reuses the acoustic2d CPML kernels with the
    # dispersion-folded ``vp_step`` (see ``prepare_models``) plus a per-step
    # ATen-FFT amplitude-damping correction, so per-edge free surfaces come
    # along for free (region logic + post-damping halo zeroing).
    supports_per_edge_free_surface_c = True

    # Same kernels as Acoustic: per-shot batched models stride per batch index.
    supports_batched_models = True

    # The amplitude damping is dissipative (reverse-time reconstruction
    # amplifies) and global (the |k| filter reads the whole padded grid, which
    # boundary strips cannot restore), so boundary saving is refused; the
    # impl='c' default gradient-memory strategy falls back to 'full'.
    supports_boundary_saving_c = False
    supports_boundary_saving_eager = False   # same reason; the gradient came out ~5% off

    # impl='c' consumes the PREPARED models (vp_step, B1, B2, A[, G]), not
    # (vp, Q, omega); autograd chains the returned gradients back through
    # ``prepare_models_c`` to the user's three models.
    prepare_models_for_c = True

    def __init__(self, spatial_order=4, device='cpu', backend='torch', dim=2,
                 phase_shift=True, amplitude_damping=True):
        """Visco-acoustic wave equation solver.

        Args:
            spatial_order (int, optional): The order of the taylor expansion(Must be even). Defaults to 4.
            phase_shift (bool, optional): Apply the (non-dissipative) dispersion
                term that shifts the wavefront. Defaults to True.
            amplitude_damping (bool, optional): Apply the dissipative attenuation
                term that decays the wavefront. Defaults to True.
                Both off = acoustic; both on = full visco-acoustic.
        """
        super().__init__(spatial_order, device, backend, dim=dim)
        super().init_separable_laplace()

        # On every device and backend, as Acoustic, whose CPML step this runs.
        super().init_grad_kernels()

        self.backend = backend
        self.phase_shift = phase_shift
        self.amplitude_damping = amplitude_damping

        # Only the FFT in the amplitude term needs a backend namespace; the rest
        # of the step is plain arithmetic and works on either backend.
        if backend == 'torch':
            import torch
            self.op = torch
        elif backend == 'jax':
            import jax.numpy as jnp
            self.op = jnp
        else:
            raise ValueError(f"Unknown backend: {backend}")

    def prepare_models(self, models, spectral_grids=True):
        """Map the user models (vp, Q, omega) onto the step coefficients
        ``(vp_step, B1, B2, A)`` for Zhu & Harris (2014) eq. 10 with
        coefficients eq. 11 (gamma = arctan(1/Q)/pi):

        * ``vp_step = vp*cos(pi*gamma/2)`` -- the paper's wave-equation
          velocity ``c``; the CPML FD Laplacian carries ``-c^2 k^2``.
        * ``B1 = c^2`` and ``B2 = c^2 * eta_hat`` with
          ``eta_hat = cos(pi*gamma) * (vp/omega)^(2*gamma)`` -- the spectral
          remainder ``B1*k^2 - B2*k^(2*gbar+2)`` upgrades the FD term to the
          paper's dispersion operator ``-c^2 eta_hat k^(2*gamma+2)``.
        * ``A = c^2 * tau_hat`` with
          ``tau_hat = (vp/omega)^(2*gamma) * sin(pi*gamma) / vp`` -- the loss
          coefficient for the ``k^(2*gbar+1)`` filter.

        The spatially varying ``gamma`` enters every coefficient locally; only
        the fractional EXPONENT is frozen at the average ``gbar`` (stashed on
        ``self`` for :meth:`_spectral_grids`), which is the paper's
        freezing-unfreezing treatment of heterogeneous media.  All ops are
        differentiable, so autograd routes the returned gradients back to
        vp / Q / omega.

        On torch the fractional grids for the new ``gbar`` are built here as
        well (``spectral_grids``), so the steps only read them from the cache.
        impl='c' passes ``spectral_grids=False``: its kernels take the grids
        from :meth:`c_eq_aux`."""
        vp, Q, omega = models
        op = self.op
        gamma = op.arctan(1.0 / Q) / np.pi
        self._gbar = self._average_exponent(gamma)
        if self.phase_shift:
            csq_fac = op.cos(np.pi * gamma / 2)
            vp_step = vp * csq_fac
            ratio = (vp / omega) ** (2.0 * gamma)
            B1 = vp_step ** 2
            B2 = B1 * (op.cos(np.pi * gamma) * ratio)
        else:
            vp_step = vp
            B1 = op.zeros_like(vp)
            B2 = op.zeros_like(vp)
        if self.amplitude_damping:
            ratio_l = (vp / omega) ** (2.0 * gamma)
            tau_hat = ratio_l * op.sin(np.pi * gamma) / vp
            A = vp_step ** 2 * tau_hat
        else:
            A = op.zeros_like(vp)
        if spectral_grids and self.backend != 'jax' and getattr(self, 'k', None) is not None:
            # Built here, once per call and outside the time loop.  Built in
            # the first step, a checkpointed chunk built them in its forward
            # but found them cached in its recompute, which then saved fewer
            # tensors, and the backward raised (Q requiring grad: gbar is on
            # the graph).
            self._spectral_grids(self.k)
        return (vp_step, B1, B2, A)

    def _average_exponent(self, gamma):
        """The frozen exponent ``gbar``: the mean of ``gamma`` over the model.

        A shared model ``(nz, nx)`` gets one scalar.  Per-shot batched models
        (``(B, 1, nz, nx)``: the eager layout, and every impl='c' model) get
        one mean per batch element, shaped ``(B, 1, 1, 1)``, so a shot's
        filter exponent depends on its own Q only -- each mean is the same
        reduction a single-shot run takes over that model.  When all the
        per-element means agree (a shared model the C path repeated across
        the batch), the historical whole-batch scalar is kept bit-for-bit."""
        op = self.op
        if gamma.ndim <= 2 or gamma.shape[0] == 1:
            return op.mean(gamma)
        g = op.stack([op.mean(gamma[b]) for b in range(gamma.shape[0])])
        if self.backend == 'torch' and bool((g == g[0]).all()):
            return op.mean(gamma)
        return g.reshape((gamma.shape[0],) + (1,) * (gamma.ndim - 1))

    def _spectral_grids(self, k):
        """(D_k2, D_frac, D_loss) fractional-power grids on the runtime |k|
        grid, using the average exponent ``self._gbar`` from the latest
        :meth:`prepare_models` call (one per batch element for per-shot
        models, giving ``(B, 1, nz, nx)`` fractional grids).  Cached per (gbar tensor, k shape): on
        torch :meth:`prepare_models` builds them, once per forward outside the
        loop, and the steps only read the cache, so a checkpointed chunk saves
        the same tensors in its forward and in its recompute; inside a jax
        trace, one build per step (where it stays trace-local).  ``k = 0``
        rows go through a safe branch so the pow's exponent-gradient stays
        finite (0**e backward emits nan*0 otherwise).

        The exponent stays on the autograd graph: frozen in SPACE (the paper's
        average), not in Q.  ``gbar`` is the mean of ``gamma(Q)``, so a change
        of Q moves every fractional power, and leaving that out cost the Q
        gradient 40% against finite differences (a uniform Q change, 6x).
        impl='c' takes the same term through its G model (prepare_models_c)."""
        gbar = self._gbar
        cache = getattr(self, '_D_cache', None)
        if cache is not None and cache[0] is gbar and cache[1].shape == k.shape:
            return cache[2]
        op = self.op
        # ``k`` is numpy on jax (see init_abc): the mask / k^2 table stay
        # numpy constants folded into the trace; the fractional powers take
        # the traced exponent and come out as jnp.
        mask = k > 0
        k_safe = op.where(mask, k, op.ones_like(k))
        zeros = op.zeros_like(k)
        D_k2 = k * k
        e = gbar
        D_frac = op.where(mask, k_safe ** (2.0 * e + 2.0), zeros)
        D_loss = op.where(mask, k_safe ** (2.0 * e + 1.0), zeros)
        grids = (D_k2, D_frac, D_loss)
        if self.backend != 'jax':
            # On jax these are trace-local (built once per scan-body trace);
            # caching them on the instance would leak tracers across traces.
            self._D_cache = (gbar, k, grids)
        return grids

    def prepare_models_c(self, models):
        """:meth:`prepare_models` for impl='c', plus ``G`` when the frozen
        exponent needs a gradient.

        The compiled kernels take the fractional grids as data (:meth:`c_eq_aux`),
        so the exponent's share of the Q gradient cannot reach ``gbar`` through
        them.  ``G`` -- ``gbar`` broadcast over the model -- is the fifth
        prepared model that carries it: the forward ignores it, the backward
        writes dJ/dG into its gradient slot (the grad_A / grad_B2 correlation
        through the exponent-differentiated grids), and autograd sums that map
        back through the broadcast to ``gbar`` and on to Q.  Only added when
        autograd will want it (grad mode on, Q requiring grad, a spectral term
        switched on), so a call that does not differentiate Q runs the
        four-model kernels unchanged."""
        prepared = self.prepare_models(models, spectral_grids=False)
        Q = models[1]
        self._c_exp_grad = bool(
            (self.amplitude_damping or self.phase_shift)
            and getattr(Q, "requires_grad", False) and _grad_enabled())
        if not self._c_exp_grad:
            return prepared
        vp_step = prepared[0]
        G = self._gbar.expand(vp_step.shape).contiguous()
        return (*prepared, G)

    def c_eq_aux(self, prop):
        """ForwardInput.eq_aux for the CUDA kernels: the spectral filter grids
        on the runtime grid.  The composition encodes the active terms (see
        ``visco_acoustic2d_spectral_grids``): ``(D_loss,)`` damping only,
        ``(D_k2, D_frac)`` dispersion only, all three for both, ``()`` for
        none.  |k| is raised to the frozen average exponent ``gbar`` from the
        latest :meth:`prepare_models` call (the paper's freezing-unfreezing).
        When the exponent needs a gradient (:meth:`prepare_models_c` added
        ``G``), the exponent derivatives ``2 ln|k| D`` of the fractional grids
        follow, D_loss' then D_frac'.  Built with the same
        :func:`~sweep.equations.base.init_wavenumbers` rule as the eager path
        and cached per (shape, h, device, gbar, switches)."""
        if not (self.amplitude_damping or self.phase_shift):
            return ()
        import torch
        from .base import init_wavenumbers
        shape = tuple(int(v) for v in prop.shape_cuda)[-2:]
        h = tuple(float(v) for v in np.asarray(prop._grid_spacing).reshape(-1)[-2:])
        # One exponent for a shared model; per-shot models with differing Q
        # carry one per batch element, and the fractional grids become
        # (B, nz, nx) stacks (the CUDA filter strides them per batch index).
        gbars = [float(g) for g in self._gbar.detach().cpu().reshape(-1)]
        exp_grad = bool(getattr(self, "_c_exp_grad", False))
        key = (shape, h, str(prop.dev), tuple(round(g, 9) for g in gbars),
               self.phase_shift, self.amplitude_damping, exp_grad)
        cached = getattr(self, "_c_kmul_cache", None)
        if cached is None or cached[0] != key:
            k_np, _, _ = init_wavenumbers(shape, h)
            pos = k_np > 0
            log_k = np.log(np.where(pos, k_np, 1.0))
            def t(a):
                return torch.as_tensor(
                    a.astype(np.float32), device=prop.dev).contiguous()
            def frac(p, derivative=False):
                g = [np.where(pos, np.power(k_np, 2.0*gbar + p, where=pos), 0.0)
                     for gbar in gbars]
                if derivative:
                    g = [2.0 * log_k * x for x in g]
                return t(g[0] if len(g) == 1 else np.stack(g))
            grids = []
            if self.amplitude_damping:
                grids.append(frac(1.0))
            if self.phase_shift:
                grids.append(t(k_np * k_np))
                grids.append(frac(2.0))
            if exp_grad:
                if self.amplitude_damping:
                    grids.append(frac(1.0, derivative=True))
                if self.phase_shift:
                    grids.append(frac(2.0, derivative=True))
            self._c_kmul_cache = (key, tuple(grids))
        return self._c_kmul_cache[1]

    @property
    def cuda_layout(self):
        # Identical to Acoustic: same wavefield state (the damping correction
        # is memoryless in (u_now, u_prev) and runs through ATen).
        # The spectral terms the constructor switched on decide the scratch:
        # ``a`` = amplitude damping (D_loss), ``d`` = phase dispersion (D_k2, D_frac).
        a, d = int(bool(self.amplitude_damping)), int(bool(self.phase_shift))
        spectral = bool(a or d)
        complex_slot = lambda B, grid: [B, 1, *grid, 2]      # complex64 grid as float32 pairs
        grid_slot = lambda B, grid: [B, 1, *grid]

        def forward_workspace_shapes(B, grid):
            # UTHIS, the step's update vp^2 * w_sum (its ring goes to the
            # history, see save_all_shape); C0, C1 for the Lop pipeline, C2 keeps
            # the dispersion spectrum alive across its two products; plus the
            # cuFFT work area.
            if not spectral:
                return [grid_slot(B, grid)]
            return [grid_slot(B, grid)] + [complex_slot(B, grid)] * (3 if d else 2) + [_fft_work_area_slot(B, grid, self.device)]

        def backward_workspace_shapes(B, nt, grid, mode):
            # [0] the reverse step's vp^2*Lap(u) carrier (every mode), then the
            # spectral scratch (visco_acoustic2d/kernels.cuh ViscoSlots):
            # C0, C1 (+ C2 when the checkpoint replay runs the forward's
            # dispersion pipeline), R1 (dispersion), UPREV (damping, chunk mode:
            # u_prev of the chunk start), and the cuFFT work area.
            shapes = [grid_slot(B, grid)]
            if not spectral:
                return shapes
            shapes += [complex_slot(B, grid)] * (2 + (1 if d and mode in ("ckpt", "recursive") else 0))
            if d:
                shapes.append(grid_slot(B, grid))
            if a and mode == "ckpt":
                shapes.append(grid_slot(B, grid))
            shapes.append(_fft_work_area_slot(B, grid, self.device))
            return shapes

        def derived_model_nvar(mode):
            # Gp = A*dt (backward), dt2A = A*dt^2 (forward / replay), Gd1 = B1*dt^2,
            # Gd2 = B2*dt^2 (dispersion): only the tables the mode reads.
            if mode == "forward":
                return a + 2 * d
            if mode in ("full", "bs"):
                return a + 2 * d
            return 2 * a + 2 * d

        M = self.so // 2

        def history_shape(B, nt, grid):
            # the raw pressure of every step, then the ring slices: the vp
            # carrier is recomputed from the raw field, except on the M cells
            # next to a CPML band, where the backward takes the update the
            # forward applied (it reads the band's psi)
            return (nt + _ring_tail_slices(nt, grid, M), B, *grid)

        return CUDALayoutSpec(
            record_shape=record_single(),
            # chunk_raw: the replayed chunk's raw pressure + its ring slices
            # (chunk mode; the recursive leaf replays from its start state)
            checkpoint_replay_shapes=lambda B, nt, grid, seg, mode: (
                [(seg + _ring_tail_slices(seg, grid, M), B, *grid)] if mode == "ckpt" else []),
            # replay state = u_prev, u_now, u_next + the 4 checkpointed CPML aux
            # (slab-shaped) + the psi double buffer the replay steps into (its
            # stencil reads the neighbours' psi), one set per bisection level in
            # recursive mode
            checkpoint_state_nvar=9,
            recursive_state_depth=True,
            backward_workspace_shapes=backward_workspace_shapes,
            forward_workspace_shapes=forward_workspace_shapes,
            derived_model_nvar=derived_model_nvar,
            illum_nvar=2,
            save_all_shape=history_shape,
            # BackwardOutput.grads = {grad_wavelet, <model grads>}; the
            # propagator sizes grads_out from this.
            grads_out_has_wavelet=True,
            base_nvar=3,
            pml_nvar=6,
            adjoint_extra_nvar=2,
            last_two_nvar=2,
            last_two_storage_nvar=1,
            checkpoint_nvar=6,
            pml_slot_axes=("x", "z", "x", "z", "x", "z"),
            checkpoint_slot_axes=(None, None, "x", "z", "x", "z"),
            boundary_save_nvar=1,
        )

    def init_abc(self, type='cpml', **kwargs):
        """Set up the PML profiles, then the FFT wavenumber grid.

        ``shape`` here is the runtime grid the step actually sees (PML pad plus
        stencil halo) and ``grid_spacing`` is a plain Python value, so the
        wavenumber grid is built entirely outside any jit trace.
        """
        from .base import init_wavenumbers

        super().init_abc(type=type, **kwargs)

        shape = tuple(int(s) for s in kwargs['shape'])[-2:]
        # (dz, dx): one spacing for both axes put dz on the x wavenumbers.
        h = tuple(float(v) for v in np.asarray(kwargs['grid_spacing']).reshape(-1)[-2:])
        k_np, _, _ = init_wavenumbers(shape, h)
        # Same rule as the PML profiles above: keep numpy on jax, where this
        # runs inside the user's trace and a jnp array would leak as a tracer.
        if self.backend == 'jax':
            self.k = k_np.astype(np.float32)
        else:
            self.k = to_backend(k_np, self.backend, self.device)

    def func(self, wavefields, models, dt, h, b, invariants=None, **kwargs):
        u_now = wavefields[0]
        # The torch-eager and CUDA propagators hand the PREPARED coefficients
        # (their prepare_models hooks run once, outside the time loop);
        # PropJax — and any caller without a prepare hook — hands the raw
        # (vp, Q, omega), prepared here inside the trace (pure pointwise ops).
        if len(models) == 3:
            models = self.prepare_models(models)
        vp_step, B1, B2, A = models
        D_k2, D_frac, k_loss = self._spectral_grids(self.k)
        if not self.phase_shift:
            B1 = None
        hz, hx = self._spacings_2d(h)
        lap_u_now_z, lap_u_now_x = self.separable_d2_2d(u_now, self.laplace_kernels, hz, hx)
        out = step_visco_cpml(
            *wavefields, vp_step, A, dt, h, b,
            lap_u_now_x, lap_u_now_z,
            self.b, self.gradient, self.grad_kernels,
            k=k_loss, op=self.op,
            amplitude_damping=self.amplitude_damping,
            B1=B1, B2=B2, D_frac=D_frac, D_k2=D_k2,
            invariants=invariants,
        )
        if B1 is not None or self.amplitude_damping:
            # Match the C backend's invariant: the spectral FFT terms write
            # into the outer stencil halo; zero it back (the halo is inert
            # padding the FD taps read, and on free-surface faces this IS the
            # pressure-release condition).
            halo = self.so // 2
            out = (_zero_outer_halo(out[0], halo, self.backend),) + tuple(out[1:])
        if getattr(self, "free_surface", False):
            topo_rows = getattr(self, "_topo_rows_runtime", None)
            if topo_rows is not None:
                # Irregular surface: zero ALL air cells per column.
                # In the flat-degenerate case (topo_rows == halo*ones) this
                # matches ``zero_top_halo_fields`` bit-for-bit.
                out = tuple(zero_above_topo(field, topo_rows, axis=-2) for field in out)
            else:
                out = self._apply_free_surface(out)
        return out
