from .base import FirstOrderEquation
from .cuda_layout import CUDALayoutSpec, history_fields, record_multi

from . import slot_table
from .fields import FieldSpec, ModelSpec
from ._elastic_step_core import (
    elastic_step_core,
    elastic_velocity_substep,
    elastic_stress_substep,
)
from ._free_surface import (
    zero_top_row,
    zero_surface_row,
    sides_from_fs_faces_2d,
)
from ._registry import register_equation


@register_equation()
class Elastic(FirstOrderEquation):
    """First-order 2-D elastic wave equation on a staggered grid (Virieux 1986).

    Velocity-stress formulation. The five physical fields
    ``(vx, vz, sxx, szz, sxz)`` are evolved together with ten CPML memory
    variables (one per first-derivative direction). Sources are typically an
    explosion (`['sxx', 'szz']` — the default in the propagator) or a
    directional body force; receivers usually read particle velocities
    (`['vx']` or `['vz']`) or stresses.

    Reference: J. Virieux, 1986, *P-SV wave propagation in heterogeneous
    media: velocity-stress finite-difference method*, Geophysics 51(4),
    [10.1190/1.1442147](https://doi.org/10.1190/1.1442147).

    
    """

    # what picks this class: see sweep.equations.find; a subclass states only
    # what differs from its bases
    # Receiver fields that are identically zero on the top free-surface row
    # (z = 0) under free_surface=True: the image method sets the traction
    # szz there. A receiver on that row recording them is refused (see
    # WaveEquation.free_surface_zero_fields).
    free_surface_zero_fields = ("szz",)
    traits = dict(physics="elastic", symmetry="iso", attenuation=None, formulation="velocity-stress",
                  grid="sg", purpose="forward", parameterization=None, ndim=2)
    C_NAME = "elastic2d"

    MODEL_SPECS = (
        ModelSpec("vp", aliases=("p_velocity",), description="Elastic P-wave velocity model.", unit="m/s"),
        ModelSpec("vs", aliases=("s_velocity",), description="Elastic S-wave velocity model.", unit="m/s"),
        ModelSpec("rho", aliases=("density",), description="Density model.", unit="kg/m^3"),
    )
    FIELD_SPECS = (
        FieldSpec("vx", aliases=("velocity_x",), description="Particle velocity in the x direction.", supports_source=True, supports_receiver=True),
        FieldSpec("vz", aliases=("velocity_z",), description="Particle velocity in the z direction.", supports_source=True, supports_receiver=True),
        FieldSpec("sxx", aliases=("stress_xx",), description="Normal stress in the x direction.", supports_source=True, supports_receiver=True),
        FieldSpec("szz", aliases=("stress_zz",), description="Normal stress in the z direction.", supports_source=True, supports_receiver=True),
        FieldSpec("sxz", aliases=("stress_xz", "shear_xz"), description="Shear stress component.", supports_source=True),
        FieldSpec("m_vxx", description="CPML memory variable for dvx/dx.", internal=True, boundary_related=True, cpml_axis="x"),
        FieldSpec("m_vxz", description="CPML memory variable for dvx/dz.", internal=True, boundary_related=True, cpml_axis="z"),
        FieldSpec("m_vzx", description="CPML memory variable for dvz/dx.", internal=True, boundary_related=True, cpml_axis="x"),
        FieldSpec("m_vzz", description="CPML memory variable for dvz/dz.", internal=True, boundary_related=True, cpml_axis="z"),
        FieldSpec("m_txxx", description="CPML memory variable for dsxx/dx.", internal=True, boundary_related=True, cpml_axis="x"),
        FieldSpec("m_txxz", description="Reserved elastic auxiliary field.", internal=True, boundary_related=True, cpml_axis="z"),
        FieldSpec("m_tzzx", description="Reserved elastic auxiliary field.", internal=True, boundary_related=True, cpml_axis="x"),
        FieldSpec("m_tzzz", description="CPML memory variable for dszz/dz.", internal=True, boundary_related=True, cpml_axis="z"),
        FieldSpec("m_txzx", description="CPML memory variable for dsxz/dx.", internal=True, boundary_related=True, cpml_axis="x"),
        FieldSpec("m_txzz", description="CPML memory variable for dsxz/dz.", internal=True, boundary_related=True, cpml_axis="z"),
    )

    default_pml_type = "cpmls"  # staggered-grid CPML: step() unpacks 8 profiles
    # Eager ``func`` honours a per-edge free surface (``self.fs_faces``): the
    # staggered image method on any subset of the 4 faces, with the z<->x
    # Robertsson analogue and traction zeroing per face.  See ``_fs_zero_traction``.
    supports_per_edge_free_surface = True
    takes_invariants = True
    # The 2-D Elastic CUDA kernels honour a per-edge free surface on ALL four
    # faces (top/bottom/left/right, incl. z∩x corners) via the generalized image
    # mirror + hand-written adjoint (z and x) in ``elastic_free_surface.cuh``.
    supports_per_edge_free_surface_c = True
    # A PML between two free faces bounds a plate whose backward Lamb modes it
    # amplifies: the propagator refuses that layout.
    free_plate_unstable = True
    # interior_substeps carry the free-surface BC, so eager boundary saving may
    # run with free_surface=True (the propagator's guard skips this equation).
    supports_bs_free_surface = True

    # The 2-D elastic CUDA kernels (forward / adjoint / gradient) stride EVERY
    # model buffer per batch index ``b`` (``rho + b*nz*nx``, ``lambda + b*nz*nx``,
    # ``mu + b*nz*nx``) and the C wire derives ``lambda``/``mu`` from vp/vs/rho
    # with element-wise ops that preserve a leading batch axis. A per-shot
    # batched model ``(B, nz, nx)`` for each of vp/vs/rho is therefore supported
    # directly by ``impl='c'``: shot ``b`` propagates in its own (vp,vs,rho)[b]
    # and each parameter's gradient is kept per-shot. Same for the eager path.
    supports_batched_models = True
    # The elastic staircase was removed: unstable on slopes steeper than ~0.5
    # and, stabilised, wrong in a way that grew with refinement.
    image_topography_hint = (
        "The elastic image-method staircase was removed; for an elastic "
        "surface with topography use ElasticCurvilinear (2-D) or PropSEM.")

    def __init__(self, spatial_order=4, device='cpu', backend='torch'):
        """Build the elastic equation operator.

        Args:
            spatial_order: FD accuracy order of the staggered first-derivative operator — e.g.
                ``spatial_order=4`` is fourth-order accurate.
                Internally the half-stencil width is
                ``M = spatial_order // 2`` (used for loop bounds and PML padding). Must
                be an even integer (``2, 4, 6, 8, 10, …``). Higher orders
                reduce grid dispersion — most visibly on the slower S-wave,
                which is the first thing to alias at marginal ppw — at the
                cost of more compute per step and a wider PML halo.
                **Performance note (`impl='c'` on CUDA):** the compiled
                kernels are template-specialised only for
                ``spatial_order ∈ {2, 4, 6, 8}``. Above 8 the dispatcher
                falls through to the generic ``order = -1`` runtime path
                (see ``src/sweep/csrc/cuda/equations/elastic2d/kernels.cu``)
                which is noticeably slower; the PyTorch eager path is
                unaffected. Defaults to 4.
            device: Device for the operator's static gradient kernels.
                Use ``'cuda'`` / a ``torch.device`` for GPU runs so the
                propagator can follow without a host↔device copy.
                Defaults to ``'cpu'``.
            backend: Array / programming backend, ``'torch'`` or ``'jax'``.
                When you later want ``impl='c'``, leave this on ``'torch'``
                — the compiled CUDA kernels go through the Torch binding.
                Defaults to ``'torch'``.
        """
        super().__init__(spatial_order, device, backend)

    @property
    def default_source_fields(self):
        return ["sxx", "szz"]

    @property
    def default_receiver_fields(self):
        return ["vx", "vz"]

    @staticmethod
    def _lame(models):
        """Normalise the model list to the canonical 6-tuple
        ``(vp, vs, rho, λ, μ, λ+2μ)`` — the single source of truth for the
        vp/vs→Lamé mapping, shared by ``func``, ``prepare_models`` and
        ``interior_substeps``.

        Accepts three levels of preparation:
          * 3  ``(vp, vs, rho)``                     — raw physical models;
          * 5  ``(vp, vs, rho, λ, μ)``               — λ+2μ derived;
          * 6  ``(vp, vs, rho, λ, μ, λ+2μ)``         — already prepared (the
            runtime path; returned as-is, so calling this per step is a cheap
            no-op and does NOT recompute the moduli).
        """
        n = len(models)
        if n == 6:
            return tuple(models)
        if n == 5:
            vp, vs, rho, lam, mu = models
            return vp, vs, rho, lam, mu, lam + 2 * mu
        if n == 3:
            vp, vs, rho = models
            lam = rho * (vp ** 2 - 2 * vs ** 2)
            mu = rho * vs ** 2
            return vp, vs, rho, lam, mu, lam + 2 * mu
        raise ValueError(f"Elastic models must be a 3-, 5- or 6-tuple, got {n}")

    def prepare_models(self, models):
        return list(self._lame(models))

    HALO_WALL_IN_STEP = True

    def func(self, wavefields, models, dt, h, b, invariants=None, half=None, **kwargs):
        vp, vs, rho, lame_lambda, lame_mu, lame_lambda_2mu = self._lame(models)

        # The wave equation (Virieux 1986 first-order velocity-stress) is
        # solved by ``elastic_step_core``.  We alias ρ_x = ρ_z = ρ and
        # μ_xz = μ (no node-centred averaging, no per-cell modifications).
        free_surface = getattr(self, "free_surface", False)
        out = elastic_step_core(
            *wavefields,
            lame_lambda=lame_lambda,
            lame_mu=lame_mu,
            mu_xz=lame_mu,
            rho_x=rho,
            rho_z=rho,
            dt=dt, h=h, b=b, pd=self.pd, pml=self.b,
            free_surface=free_surface,
            fs_faces=getattr(self, "fs_faces", None),
            lame_lambda_2mu=lame_lambda_2mu,
            invariants=invariants,
            halo_keep=getattr(self, "halo_keep", None),
            half=half,
        )
        (vx, vz, sxx, szz, sxz,
         m_vxx, m_vxz, m_vzx, m_vzz,
         m_txxx, m_txxz, m_tzzx, m_tzzz,
         m_txzx, m_txzz) = out

        # Image-method post-step traction zeroing (per active free-surface face).
        if free_surface:
            szz, sxz, sxx = self._fs_zero_traction(szz, sxz, sxx)

        return (
            vx, vz, sxx, szz, sxz,
            m_vxx, m_vxz, m_vzx, m_vzz,
            m_txxx, m_txxz, m_tzzx, m_tzzz,
            m_txzx, m_txzz,
        )

    def _fs_zero_traction(self, szz, sxz, sxx):
        """Zero the traction that lies exactly ON each active free-surface node:
        the normal stress -- ``szz`` at z-faces (top/bottom), ``sxx`` at x-faces
        (left/right).

        The shear ``sxz`` is deliberately NOT zeroed at a **low-side** face.  On
        the staggered grid ``sxz`` lives half a cell off the normal-stress plane,
        so at a low-side surface its surface-row node sits +h/2 *inside* the
        medium: forcing it to zero is a spurious over-constraint (the traction-
        free ``sxz = 0`` lives on the surface itself and is already enforced by
        the image antisymmetry -- cf. Kristek, Moczo & Archuleta 2002, Table 1,
        which prescribes only the normal stress).  That extra zeroing slowed the
        top/left Rayleigh wave by ~6% (grid dispersion).  At a **high-side** face
        the surface-row ``sxz`` node lies outside the medium and its zeroing is
        retained (removing it pollutes the reconstruction)."""
        top_halo = self.pd.coes.shape[0]
        fs_faces = getattr(self, "fs_faces", None)
        if fs_faces is None:                            # legacy top-only = z-low surface
            szz = zero_top_row(szz, top_halo, axis=-2)
            return szz, sxz, sxx
        z_sides, x_sides = sides_from_fs_faces_2d(fs_faces)
        for side in z_sides:
            szz = zero_surface_row(szz, top_halo, axis=-2, side=side)
            if side != "low":
                sxz = zero_surface_row(sxz, top_halo, axis=-2, side=side)
        for side in x_sides:
            sxx = zero_surface_row(sxx, top_halo, axis=-1, side=side)
            if side != "low":
                sxz = zero_surface_row(sxz, top_halo, axis=-1, side=side)
        return szz, sxz, sxx

    HALF_STEP_FIELDS = (0, 1)  # what func(half=...) takes: see _invariants.at_half_step

    def interior_substeps(self):
        """The Virieux leapfrog as reversible sub-steps, REUSING the shared
        ``elastic_velocity_substep`` / ``elastic_stress_substep`` that
        :func:`elastic_step_core` (and thus ``func``) is built from — no
        rewritten copy of the physics.  Called with ``pml`` zeroed (boundary
        saving reconstructs only the lossless interior) but the free-surface BC
        KEPT, so the eager boundary-saving 'substep' driver inverts the step
        exactly by composing the list in reverse order at ``-dt``."""
        pd = self.pd
        fs = bool(getattr(self, "free_surface", False))
        top_halo = pd.coes.shape[0]
        pml_zero = (0.0,) * 8

        fs_faces = getattr(self, "fs_faces", None)

        def _kw(models, dt, h):
            _, _, rho, lam, mu, lam2mu = self._lame(models)
            return dict(
                lame_lambda=lam, lame_mu=mu, mu_xz=mu, rho_x=rho, rho_z=rho,
                dt=dt, h=h, b=None, pd=pd, pml=pml_zero,
                free_surface=fs, fs_faces=fs_faces,
                lame_lambda_2mu=lam2mu,
            )

        def sub_v(wf, models, dt, h):
            return list(elastic_velocity_substep(*wf, **_kw(models, dt, h)))

        def sub_s(wf, models, dt, h):
            out = list(elastic_stress_substep(*wf, **_kw(models, dt, h)))
            if fs:  # post-step free-surface traction zeroing (mirrors ``func``)
                # out order (vx, vz, sxx, szz, sxz, ...): [2]=sxx [3]=szz [4]=sxz
                out[3], out[4], out[2] = self._fs_zero_traction(out[3], out[4], out[2])
            return out

        return [sub_v, sub_s]   # forward order; reverse = reversed(...) at -dt

    @property
    def cuda_layout(self):
        return CUDALayoutSpec(
            supports_boundary_compress=True,
            record_shape=record_multi(),
            save_all_shape=history_fields(2),   # vx, vz
            base_nvar=5,
            pml_nvar=10,
            last_two_nvar=1,
            last_two_storage_nvar=5,
            # The compiled backward's scratch (common/elastic.h
            # ElasticAdjointWorkspaceTensor), one padded grid per shot each:
            # [0-7]   = qxx, qzz, qxz, qzx, pxx, pzz, pxz, pzx, the stress- /
            #           velocity-adjoint prepare->apply scratch (every mode);
            # [8-9]   = next_segment_v (ckpt) / current_v (recursive): the v(it)
            #           carriers the imaging reads, vx / vz;
            # [10-11] = prev_segment_next_v (ckpt) / next_v (recursive): the
            #           v(it+1) carriers, vx / vz
            # -- [8-11] in the checkpoint modes only (sg_driver.cuh
            # SgCarrierSlots after elastic2d WS_CARRIERS = 8); the full mode
            # keeps one read-only zero grid at [8] instead (v(nt) for the last
            # reverse step's imaging).
            backward_workspace_nvar=8,
            backward_workspace_shapes=lambda B, nt, shape, mode: [[B, 1, *shape]] * (
                12 if mode in ("ckpt", "recursive") else 9 if mode == "full" else 8),
            # The chunked backward's replayed velocity histories (elastic2d
            # driver_traits seg_buffers): vx, vz of one chunk, (interval + 1, B, 1,
            # grid) each -- row 0 = v(start), row k = v(start + k).  The recursive
            # mode keeps no history: it bisects each segment (sg_driver.cuh) with
            # one replay state set per level (recursive_state_depth below).
            recursive_state_depth=True,
            checkpoint_replay_shapes=lambda B, nt, grid, seg, mode: (
                [(seg + 1, B, 1, *grid)] * 2 if mode == "ckpt" else []),
            derived_model_nvar=2,   # mu, lambda (common/derived_models.h LameSlot)
            # CPML memory variables (C++ bind order m_vxx,m_vxz,m_vzx,m_vzz,
            # m_sxxx,m_sxxz,m_szzx,m_szzz,m_sxzx,m_sxzz) live in per-axis
            # slabs; the differencing axis is the name's last letter.  All
            # elastic aux access is own-cell, so the adjoint uses slabs too.
            pml_slot_axes=("x", "z", "x", "z", "x", "z", "x", "z", "x", "z"),
            checkpoint_slot_axes=(None,) * 5
                + ("x", "z", "x", "z", "x", "z", "x", "z", "x", "z"),
            adjoint_pml_slab=True,
            slots=slot_table.ELASTIC2D,
            stepped=True,
            dd_backward_phases=True,
            grads_out_has_wavelet=False,
            illum_nvar=0,
        )
