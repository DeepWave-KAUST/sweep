from ._cpml import cpml_axis_update
from ._invariants import once
from .base import SecondOrderEquation
from .cuda_layout import CUDALayoutSpec, history_plain, record_single

from . import slot_table
from .fields import FieldSpec, ModelSpec
from ._free_surface import zero_above_topo
from ._registry import register_equation


def step_cpml(
        u_now, u_pre, psix, psiz, zetax, zetaz, 
        vp, dt, h, b, 
        lap_x, lap_z, 
        pml,
        grad_op,
        grad_kernels=None,
        src=None,
        invariants=None,
        ):

    az, bz, dbzdz, ax, bx, dbxdx = pml

    w_sum = 0.
    
    # FD-order stencils (``grad_kernels``); ``None`` falls back to torch.gradient, second order.
    dudz = grad_op(u_now, h, -2, kernels=grad_kernels)
    dudx = grad_op(u_now, h, -1, kernels=grad_kernels)
    
    # Z direction. The z memory variable is named ``psiyn`` for historical
    # reasons -- it is returned in the z slot, so the name is wrong but the
    # wiring is right. Renaming it is a separate change from this one.
    contrib_z, psiyn, zetaz = cpml_axis_update(
        lap_z, dudz, psiz, zetaz, az, bz, dbzdz, h, -2, grad_op, grad_kernels, src)
    w_sum += contrib_z

    # X direction
    contrib_x, psixn, zetax = cpml_axis_update(
        lap_x, dudx, psix, zetax, ax, bx, dbxdx, h, -1, grad_op, grad_kernels, src)
    w_sum += contrib_x

    u_next = 2 * u_now - u_pre + once(invariants, "vp2dt2", lambda: vp**2 * dt**2) * w_sum

    return u_next, u_now, psixn, psiyn, zetax, zetaz

@register_equation()
class Acoustic(SecondOrderEquation):
    """Second-order 2-D acoustic wave equation with CPML auxiliary fields.

    The default scalar-wave solver: a pressure-like field ``h1`` is driven by
    ``vp**2 · Laplace(u)`` and absorbed at every side by a split-step CPML
    formulation (``cpmlr`` by default). This is the most common forward and
    inversion equation in the codebase.

    
    """

    # what picks this class: see sweep.equations.find; a subclass states only
    # what differs from its bases
    traits = dict(physics="acoustic", symmetry="iso", attenuation=None, formulation="pressure",
                  grid="node", purpose="forward", parameterization=None, ndim=2)

    C_NAME = "acoustic2d"

    MODEL_SPECS = (
        ModelSpec("vp", aliases=("velocity",), description="Acoustic P-wave velocity model.", unit="m/s"),
    )
    FIELD_SPECS = (
        FieldSpec("h1", aliases=("pressure", "p"), description="Primary acoustic pressure-like wavefield.", supports_source=True, supports_receiver=True),
        FieldSpec("h2", aliases=("pressure_prev",), description="Previous-step pressure-like wavefield.", internal=True),
        FieldSpec("psix", description="CPML memory variable for the x-derivative term.", internal=True, boundary_related=True, cpml_axis="x"),
        FieldSpec("psiz", description="CPML memory variable for the z-derivative term.", internal=True, boundary_related=True, cpml_axis="z"),
        FieldSpec("zetax", description="CPML auxiliary wavefield for the x-direction update.", internal=True, boundary_related=True, cpml_axis="x"),
        FieldSpec("zetaz", description="CPML auxiliary wavefield for the z-direction update.", internal=True, boundary_related=True, cpml_axis="z"),
    )

    default_pml_type = "cpmlr"
    takes_invariants = True

    # Eager ``func`` honours a per-edge free surface (any subset of the 4 faces,
    # each pressure-release) via ``self.fs_faces``; see ``_apply_free_surface``.
    supports_per_edge_free_surface = True
    # The 2-D Acoustic CUDA kernels honour ``fs_faces`` per edge via the
    # SolverContext per-face pad (region tests + set_boundary_zeros).  The CPU-C
    # kernels are not migrated yet — the propagator guards per-edge impl='c' to
    # CUDA (see _CompiledPropagator.__init__).
    supports_per_edge_free_surface_c = True

    # The 2-D Acoustic CUDA kernels (forward / adjoint / gradient) all stride
    # the ``vp`` buffer per batch index ``b`` (``vp + b*nz*nx``) and write the
    # model gradient into a per-shot ``zeros_like(vp)`` buffer, so a per-shot
    # batched model ``(B, nz, nx)`` is supported directly by ``impl='c'``:
    # shot ``b`` propagates in ``vp[b]`` and its gradient is kept per-shot.
    supports_batched_models = True
    supports_image_topography = True
    supports_image_topography_c = True
    # The image-method surface clears the vacuum above it every step, so a
    # receiver there records an identically-zero trace (the elastic image
    # method keeps image values in the air instead).  The compiled backward
    # drops such a receiver's cotangent: propagator/_c.py _drop_air_receivers.
    air_cells_are_vacuum = True

    def __init__(self, spatial_order=4, device='cpu', backend='torch', dim=2):
        """Build the acoustic equation operator.

        Args:
            spatial_order: FD accuracy order of the spatial Laplacian — e.g.
                ``spatial_order=4`` is fourth-order accurate.
                Internally the half-stencil width is
                ``M = spatial_order // 2`` (used for loop bounds and PML padding). Must be an even integer
                (typical values ``2, 4, 6, 8, 10, …``). Higher orders cut
                grid dispersion at the cost of more compute per step and a
                wider PML halo.
                **Performance note (`impl='c'` on CUDA):** the compiled
                kernels ship template specialisations only for
                ``spatial_order ∈ {2, 4, 6, 8}``. Above 8 the dispatcher
                drops to a generic runtime path (``order = -1`` in
                ``src/sweep/csrc/cuda/equations/acoustic2d/forward.cu``)
                which uses more registers and runs noticeably slower.
                The PyTorch eager path is unaffected. Defaults to 4.
            device: Device for the operator's static kernels (Laplace /
                gradient coefficients). Use ``'cuda'`` / a ``torch.device``
                when running on GPU so the propagator can follow without
                a host↔device copy. Defaults to ``'cpu'``.
            backend: Array / programming backend, ``'torch'`` or ``'jax'``.
                When you later want ``impl='c'``, leave this on ``'torch'``
                — the compiled CUDA kernels are dispatched through the
                Torch binding. Defaults to ``'torch'``.
            dim: Stored dimensionality. Always ``2`` for this class; use
                :class:`Acoustic3D` for 3-D. Defaults to 2.
        """
        super().__init__(spatial_order, device, backend, dim=dim)
        super().init_separable_laplace()
        # On every device and backend: without these kernels ``gradient``
        # falls back to torch.gradient / jnp.gradient, second order whatever
        # spatial_order, and the CPML ran another scheme than on CUDA.
        super().init_grad_kernels()

    @property
    def default_source_fields(self):
        return ["h1"]

    @property
    def default_receiver_fields(self):
        return ["h1"]

    def func(self, wavefields, models, dt, h, b, invariants=None, **kwargs):
        u_now = wavefields[0]
        (vp,) = models
        hz, hx = self._spacings_2d(h)
        lap_u_now_z, lap_u_now_x = self.separable_d2_2d(u_now, self.laplace_kernels, hz, hx)
        out = step_cpml(*wavefields, vp, dt, h, b, lap_u_now_x, lap_u_now_z, self.b, self.gradient, self.grad_kernels,
                         src=(u_now, self.laplace_kernels, (hz, hx)), invariants=invariants)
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


    @property
    def cuda_layout(self):
        return CUDALayoutSpec(
            supports_boundary_compress=True,
            record_shape=record_single(),
            save_all_shape=history_plain(),
            # Checkpoint backward (csrc/cuda/common/eq_driver.cuh
            # generic_backward_ckpt / _recursive_ckpt).  Its replay state is
            # the forward slot list without the psi shadows (7, derived); the
            # recursive bisection keeps one scratch state set per level on
            # top of set 0.
            recursive_state_depth=True,
            # the replay's forward kernel reads neighbours' psi (d(a psi)): replay
            # with the psi double-buffer, as the forward (acoustic2d driver).
            checkpoint_replay_psi_dbuf=True,
            # ckpt mode: the recomputed chunk, allt_shape rows (chunk, B, nz, nx)
            # (ACOUSTIC_CKPT_CHUNK_FORWARD); recursive mode images from the leaf's
            # scratch instead and keeps no history.
            checkpoint_replay_shapes=lambda B, nt, grid, seg, mode: [(seg, B, *grid)] if mode == "ckpt" else [],
            # recursive mode: the leaf's model-shaped u_this scratch
            # (ACOUSTIC_RECURSIVE_U_THIS); the other modes take no workspace.
            backward_workspace_shapes=lambda B, nt, grid, mode: [[B, 1, *grid]] if mode == "recursive" else [],
            base_nvar=3,
            # psix, psiz, zetax, zetaz (4) + psixn, psizn (2) for the race-free
            # forward psi double-buffer: the forward reads psi at neighbours then
            # writes the next psi to a SEPARATE buffer (no in-place RAW race).
            # bind() detects the larger count (3 u + 6 pml = 9) and swap_pml()
            # rotates psix<->psixn each step.
            pml_nvar=6,
            # Fused single-kernel adjoint also double-buffers zeta: the ADJOINT
            # wavefield gets +2 (zetaxn, zetazn) -> 11 tensors; forward stays 9.
            adjoint_extra_nvar=2,
            last_two_nvar=2,
            last_two_storage_nvar=1,
            checkpoint_nvar=6,
            # forward slots psix,psiz,zetax,zetaz,psixn,psizn live in per-axis
            # slabs; checkpoints carry u_prev,u_now + the same aux slabs.
            pml_slot_axes=("x", "z", "x", "z", "x", "z"),
            checkpoint_slot_axes=(None, None, "x", "z", "x", "z"),
            boundary_save_nvar=1,
            slots=slot_table.ACOUSTIC2D,
            grads_out_has_wavelet=True,
            supports_boundary_tail_steps=True,
            stepped=True,
            illum_nvar=2,
        )
