from ._cpml import cpml_axis_update
from ._invariants import once
from .base import SecondOrderEquation
from .cuda_layout import CUDALayoutSpec, history_plain, record_single

from . import slot_table
from .fields import FieldSpec, ModelSpec
from .utils import zero_top_halo_fields
from ._free_surface import zero_above_topo
from ._registry import register_equation


def step_cpml(
        u_now, u_pre, psix, psiy, psiz, zetax, zetay, zetaz, 
        vp, dt, h, b, 
        lap_x, lap_y, lap_z, 
        pml,
        grad_op,
        grad_kernels=None,
        src=None,
        invariants=None,
        ):

    az, bz, dbzdz, ay, by, dbydy, ax, bx, dbxdx = pml

    w_sum = 0.

    # FD-order stencils (``grad_kernels``), as impl='c' takes these derivatives;
    # ``None`` falls back to torch.gradient, second order.
    dudz = grad_op(u_now, h, -3, kernels=grad_kernels)
    dudy = grad_op(u_now, h, -2, kernels=grad_kernels)
    dudx = grad_op(u_now, h, -1, kernels=grad_kernels)

    # Axes are accumulated z, y, x -- the order is preserved because
    # floating-point addition is not associative.
    contrib_z, psizn, zetaz = cpml_axis_update(
        lap_z, dudz, psiz, zetaz, az, bz, dbzdz, h, -3, grad_op, grad_kernels, src=src)
    w_sum += contrib_z

    contrib_y, psiyn, zetay = cpml_axis_update(
        lap_y, dudy, psiy, zetay, ay, by, dbydy, h, -2, grad_op, grad_kernels, src=src)
    w_sum += contrib_y

    contrib_x, psixn, zetax = cpml_axis_update(
        lap_x, dudx, psix, zetax, ax, bx, dbxdx, h, -1, grad_op, grad_kernels, src=src)
    w_sum += contrib_x

    u_next = 2 * u_now - u_pre + once(invariants, "vp2dt2", lambda: vp**2 * dt**2) * w_sum

    return u_next, u_now, psixn, psiyn, psizn, zetax, zetay, zetaz

@register_equation()
class Acoustic3D(SecondOrderEquation):
    """Second-order 3-D acoustic wave equation with CPML auxiliary fields.

    Three-dimensional generalisation of :class:`Acoustic`: a pressure-like
    field ``h1`` is driven by ``vp**2 · Laplace(u)`` (assembled from
    separable 1-D Laplacians in z / y / x) and absorbed on every face by a
    split-step CPML formulation (``cpmlr`` by default).

    
    """

    # what picks this class: see sweep.equations.find; a subclass states only
    # what differs from its bases
    supports_batched_models = True                # a model per shot, (B, *spatial)
    traits = dict(physics="acoustic", symmetry="iso", attenuation=None, formulation="pressure",
                  grid="node", purpose="forward", parameterization=None, ndim=3)

    C_NAME = "acoustic3d"
    supports_image_topography = True
    supports_image_topography_c = True
    # The image-method surface clears the vacuum above it every step, so a
    # receiver there records an identically-zero trace (the elastic image
    # method keeps image values in the air instead).  The compiled backward
    # drops such a receiver's cotangent: propagator/_c.py _drop_air_receivers.
    air_cells_are_vacuum = True

    MODEL_SPECS = (
        ModelSpec("vp", aliases=("velocity",), description="3D acoustic P-wave velocity model.", unit="m/s"),
    )
    FIELD_SPECS = (
        FieldSpec("h1", aliases=("pressure", "p"), description="Primary 3D acoustic pressure-like wavefield.", supports_source=True, supports_receiver=True),
        FieldSpec("h2", aliases=("pressure_prev",), description="Previous-step pressure-like wavefield.", internal=True),
        FieldSpec("psix", description="CPML memory variable for the x-derivative term.", internal=True, boundary_related=True, cpml_axis="x"),
        FieldSpec("psiy", description="CPML memory variable for the y-derivative term.", internal=True, boundary_related=True, cpml_axis="y"),
        FieldSpec("psiz", description="CPML memory variable for the z-derivative term.", internal=True, boundary_related=True, cpml_axis="z"),
        FieldSpec("zetax", description="CPML auxiliary wavefield for the x-direction update.", internal=True, boundary_related=True, cpml_axis="x"),
        FieldSpec("zetay", description="CPML auxiliary wavefield for the y-direction update.", internal=True, boundary_related=True, cpml_axis="y"),
        FieldSpec("zetaz", description="CPML auxiliary wavefield for the z-direction update.", internal=True, boundary_related=True, cpml_axis="z"),
    )

    default_pml_type = "cpmlr"
    takes_invariants = True

    def __init__(self, spatial_order=4, device='cpu', backend = 'torch', dim=3):
        """Build the 3-D acoustic equation operator.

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
                ``src/sweep/csrc/cuda/equations/acoustic3d/forward.cu``)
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
            dim: Stored dimensionality. Always ``3`` for this class; use
                :class:`Acoustic` for 2-D. Defaults to 3.
        """
        super().__init__(spatial_order, device, backend, dim=dim)
        super().init_separable_laplace()
        # FD-order first derivatives (CPML du and d(a psi)), as impl='c' takes them
        super().init_grad_kernels_3d()

    @property
    def default_source_fields(self):
        return ["h1"]

    @property
    def default_receiver_fields(self):
        return ["h1"]

    def func(self, wavefields, models, dt, h, b, invariants=None, **kwargs):
        u_now = wavefields[0]
        (vp,) = models
        hz, hy, hx = self._spacings_3d(h)
        lap_z, lap_y, lap_x = self.separable_d2_3d(u_now, self.laplace_kernels, hz, hy, hx)
        out = step_cpml(*wavefields, vp, dt, h, b, lap_x, lap_y, lap_z, self.b, self.gradient,
                        self.grad_kernels,
                        src=(u_now, self.laplace_kernels, (hz, hy, hx)), invariants=invariants)
        if getattr(self, "free_surface", False):
            topo_rows = getattr(self, "_topo_rows_runtime", None)
            if topo_rows is not None:
                # Irregular surface: zero ALL air cells per (iy, ix) column.
                # ``topo_rows`` is 2-D shape (ny, nx) on the runtime grid.
                out = tuple(zero_above_topo(field, topo_rows, axis=-3) for field in out)
            else:
                out = zero_top_halo_fields(out, self.so // 2, axis=-3)
        return out

    @property
    def cuda_layout(self):
        return CUDALayoutSpec(
            supports_boundary_compress=True,
            record_shape=record_single(),
            save_all_shape=history_plain(),
            # Checkpoint backward (csrc/cuda/common/eq_driver.cuh
            # generic_backward_ckpt / _recursive_ckpt).  Its replay state is
            # the forward slot list without the psi shadows (9, derived); the
            # recursive bisection keeps one scratch state set per level on
            # top of set 0.
            recursive_state_depth=True,
            checkpoint_replay_psi_dbuf=True,   # the replay reads neighbours' psi
            # ckpt mode: the recomputed chunk, allt_shape rows
            # (chunk, B, nz, ny, nx) (ACOUSTIC_CKPT_CHUNK_FORWARD); recursive mode
            # images from the leaf's scratch instead and keeps no history.
            checkpoint_replay_shapes=lambda B, nt, grid, seg, mode: [(seg, B, *grid)] if mode == "ckpt" else [],
            # recursive mode: the leaf's model-shaped u_this scratch
            # (ACOUSTIC_RECURSIVE_U_THIS); the other modes take no workspace.
            backward_workspace_shapes=lambda B, nt, grid, mode: [[B, 1, *grid]] if mode == "recursive" else [],
            base_nvar=3,
            # psix,psiy,psiz,zetax,zetay,zetaz (6) + psixn,psiyn,psizn (3) for the
            # race-free forward psi double-buffer (read psi, write psi*n, swap_pml).
            pml_nvar=9,
            # Fused single-kernel adjoint also double-buffers zeta: the ADJOINT
            # wavefield gets +3 (zetaxn, zetayn, zetazn) -> 15 tensors; fwd stays 12.
            adjoint_extra_nvar=3,
            last_two_nvar=2,
            last_two_storage_nvar=1,
            checkpoint_nvar=8,
            # forward slots psix,psiz,zetax,zetaz,psiy,zetay,psixn,psizn,psiyn
            # (C++ bind order) live in per-axis slabs; checkpoints carry
            # u_prev,u_now,psix,psiy,psiz,zetax,zetay,zetaz.
            pml_slot_axes=("x", "z", "x", "z", "y", "y", "x", "z", "y"),
            checkpoint_slot_axes=(None, None, "x", "y", "z", "x", "y", "z"),
            boundary_save_nvar=1,
            slots=slot_table.ACOUSTIC3D,
            grads_out_has_wavelet=True,
            supports_boundary_tail_steps=True,
            stepped=True,
            illum_nvar=2,
        )
