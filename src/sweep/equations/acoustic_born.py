import functools

from ._cpml import cpml_axis_update
from ._invariants import once
from .base import SecondOrderEquation
from .cuda_layout import CUDALayoutSpec, history_fields, history_plain, record_single
from .slot_table import ACOUSTIC_BORN2D, ACOUSTIC_BORN2D_MP

from .fields import FieldSpec, ModelSpec
from .utils import zero_top_halo_fields
from ._registry import register_equation

def step(u_now, u_pre, psix, psiz, zetax, zetaz, 
         su_now, su_pre, spsix, spsiz, szetax, szetaz, 
         vp, ref, dt, h, b, 
         lap_ux, lap_uz, lap_sux, lap_suz,
         pml,
         grad_op,
         src=None,
         ssrc=None,
         grad_kernels=None,
         invariants=None,
         ):
    
    az, bz, dbzdz, ax, bx, dbxdx = pml

    # The CPML's first derivatives, with Acoustic's stencils (spatial_order
    # kernels on CUDA, torch.gradient otherwise), so that the scattered field
    # is the exact linearisation of Acoustic on every device.
    dudz = grad_op(u_now, h, -2, kernels=grad_kernels)
    dudx = grad_op(u_now, h, -1, kernels=grad_kernels)
    dsudz = grad_op(su_now, h, -2, kernels=grad_kernels)
    dsudx = grad_op(su_now, h, -1, kernels=grad_kernels)

    # Background wavefield
    w_sum = 0.
    # ``psiyn`` is the Z memory variable -- historical name, correct slot.
    contrib_z, psiyn, zetaz = cpml_axis_update(
        lap_uz, dudz, psiz, zetaz, az, bz, dbzdz, h, -2, grad_op, grad_kernels, src)
    w_sum += contrib_z

    contrib_x, psixn, zetax = cpml_axis_update(
        lap_ux, dudx, psix, zetax, ax, bx, dbxdx, h, -1, grad_op, grad_kernels, src)
    w_sum += contrib_x

    u_next = 2 * u_now - u_pre + once(invariants, "vp2dt2", lambda: vp**2 * dt**2) * w_sum

    # Scatter wavefield
    w_sum_s = 0.
    contrib_sz, spsiyn, szetaz = cpml_axis_update(
        lap_suz, dsudz, spsiz, szetaz, az, bz, dbzdz, h, -2, grad_op, grad_kernels, ssrc)
    w_sum_s += contrib_sz

    contrib_sx, spsixn, szetax = cpml_axis_update(
        lap_sux, dsudx, spsix, szetax, ax, bx, dbxdx, h, -1, grad_op, grad_kernels, ssrc)
    w_sum_s += contrib_sx
    su_next = (2 * su_now - su_pre + once(invariants, "vp2dt2", lambda: vp**2 * dt**2) * w_sum_s
               + once(invariants, "ref*vp2dt2", lambda: ref * vp**2 * dt**2) * w_sum)

    # # background wavefield
    # vp2_nabla_p0 = vp**2*lap_u_now*dt**2
    # u_next = 2 * u_now - u_pre + vp2_nabla_p0
    # u_next = a * u_next + (1 - a) * u_now
    
    # # scatter wavefield
    # vp2_nabla_sh0 = vp**2*lap_su_now*dt**2
    # su_next = 2 * su_now - su_pre + vp2_nabla_sh0 + ref*vp2_nabla_p0
    # su_next = a * su_next + (1 - a) * su_now

    return u_next, u_now, psixn, psiyn, zetax, zetaz, \
            su_next, su_now, spsixn, spsiyn, szetax, szetaz


# The checkpoint replay state (u_prev, u_now, u_next, psix, psiz, zetax, zetaz of
# the background field, AcousticWavefieldTensor bind order): one acoustic state
# set. The LSRTM forward slot list is two acoustic layouts back to back, so the
# generic "forward slots minus shadows" rule does not apply and the count is
# declared explicitly (``checkpoint_state_nvar``); the recursive backward bisects
# each segment and keeps one scratch set per level (``recursive_state_depth``).
# the background field's 7 + its psi double-buffer: the replay runs the forward
# kernel, which reads the neighbours' psi (acoustic_born2d/backward.cu)
_CKPT_REPLAY_STATE_NVAR = 9


def _adjoint_workspace_shapes(B, nt, shape, mode, rwi=True):
    """The compiled backward's scratch (acoustic_born2d/backward.cu WorkspaceSlot),
    one padded grid per shot each: the vp^2*lambda grid of every adjoint step,
    plus the replayed step's background u_tt in the recursive-checkpoint mode, or
    -- in the full and boundary-saving modes when vp needs its RWI tomographic
    gradient (``rwi``) -- the background adjoint's own v2 scratch,
    vp^2 * (lambda_bg + mp*lambda_sc).
    """
    if rwi and mode in ("full", "bs"):
        return 2 * [[B, 1, *shape]]
    n = 2 if mode == "recursive" else 1
    return n * [[B, 1, *shape]]


def refuse_c_grads(equation, wavelet_grad, model_grad_mask, checkpoint):
    """The gradients impl='c' AcousticBorn / AcousticBorn3D do not return,
    refused before anything runs (a silently zero or wrong gradient is what
    this guards):

    * the wavelet's: the source enters the background field, so its gradient
      is the background adjoint at the source; the compiled backward runs that
      adjoint for the RWI vp gradient only, and never images the source there;
    * vp's in the checkpoint modes: they replay the background field alone and
      return the mp gradient only (the RWI terms need the scattered field and
      the background adjoint too, which only the full and boundary-saving
      backwards carry).
    """
    name = type(equation).__name__
    if wavelet_grad:
        raise NotImplementedError(
            f"impl='c' {name} does not return the wavelet gradient (it needs the background "
            "adjoint at the source). Detach the wavelet, or use impl='eager', whose autograd "
            "returns every gradient.")
    vp_grad = bool(model_grad_mask[list(equation.models).index("vp")])
    if checkpoint and vp_grad:
        raise NotImplementedError(
            f"impl='c' {name} computes the RWI vp gradient with memory=Full() or "
            "BoundarySaving() only; the checkpoint modes replay the background field alone "
            "and return the mp gradient. Use one of those, detach vp, or use impl='eager'.")

@register_equation()
class AcousticBorn(SecondOrderEquation):
    """Second-order 2-D acoustic Born / LSRTM wave equation.

    Two coupled scalar wave equations: a *background* pressure-like field
    ``h1`` propagating through the smooth velocity ``vp``, and a
    *scattered* pressure-like field ``sh1`` driven by the reflectivity
    perturbation ``mp`` acting on the background Laplacian (linearised
    Born scattering). Both fields share an independent set of CPML
    memory variables. Defaults: source on the background field ``h1``,
    receivers on the scattered field ``sh1`` — the standard layout for
    least-squares reverse-time migration.

    With ``impl='c'`` the gradient of ``vp`` is the reflection (RWI)
    tomographic one of Wu & Alkhalifah (2015), terms II+III+IV, in the
    full and boundary-saving modes.  It is computed only when ``vp``
    requires grad -- it doubles the backward and up to doubles its
    memory -- so an LSRTM with a fixed ``vp`` runs the reflectivity-only
    path at the old cost.
    """

    # what picks this class: see sweep.equations.find; a subclass states only
    # what differs from its bases
    traits = dict(physics="acoustic", symmetry="iso", attenuation=None, formulation="pressure",
                  grid="node", purpose="born", parameterization=None, ndim=2)

    C_NAME = "acoustic_born2d"

    MODEL_SPECS = (
        ModelSpec("vp", aliases=("velocity",), description="Background acoustic velocity model.", unit="m/s"),
        ModelSpec("mp", aliases=("reflectivity", "ref"), description="Acoustic reflectivity perturbation used for LSRTM."),
    )
    FIELD_SPECS = (
        FieldSpec("h1", aliases=("pressure", "p", "background"), description="Background acoustic pressure-like wavefield.", supports_source=True),
        FieldSpec("h2", aliases=("pressure_prev", "background_prev"), description="Previous-step background wavefield.", internal=True),
        FieldSpec("psix", description="Background CPML memory variable for the x-derivative term.", internal=True, boundary_related=True, cpml_axis="x"),
        FieldSpec("psiz", description="Background CPML memory variable for the z-derivative term.", internal=True, boundary_related=True, cpml_axis="z"),
        FieldSpec("zetax", description="Background CPML auxiliary wavefield for the x-direction update.", internal=True, boundary_related=True, cpml_axis="x"),
        FieldSpec("zetaz", description="Background CPML auxiliary wavefield for the z-direction update.", internal=True, boundary_related=True, cpml_axis="z"),
        FieldSpec("sh1", aliases=("scattered", "scattered_pressure", "data"), description="Scattered acoustic wavefield used for LSRTM data prediction.", supports_receiver=True),
        FieldSpec("sh2", aliases=("scattered_prev",), description="Previous-step scattered wavefield.", internal=True),
        FieldSpec("spsix", description="Scattered-wave CPML memory variable for the x-derivative term.", internal=True, boundary_related=True, cpml_axis="x"),
        FieldSpec("spsiz", description="Scattered-wave CPML memory variable for the z-derivative term.", internal=True, boundary_related=True, cpml_axis="z"),
        FieldSpec("szetax", description="Scattered-wave CPML auxiliary wavefield for the x-direction update.", internal=True, boundary_related=True, cpml_axis="x"),
        FieldSpec("szetaz", description="Scattered-wave CPML auxiliary wavefield for the z-direction update.", internal=True, boundary_related=True, cpml_axis="z"),
    )

    default_pml_type = "cpmlr"
    takes_invariants = True

    def __init__(self, spatial_order=4, device='cpu', backend='torch'):
        """Build the 2-D acoustic LSRTM equation operator.

        Args:
            spatial_order: FD accuracy order of the spatial Laplacians applied to both the background and scattered fields — e.g.
                ``spatial_order=4`` is fourth-order accurate.
                Internally the half-stencil width is
                ``M = spatial_order // 2`` (used for loop bounds and PML padding). Must be an even integer
                (``2, 4, 6, 8, 10, …``).
                **Performance note (`impl='c'` on CUDA):** the compiled
                kernels ship template specialisations only for
                ``spatial_order ∈ {2, 4, 6, 8}``. Above 8 the dispatcher
                drops to a generic runtime path (``order = -1`` in
                ``src/sweep/csrc/cuda/equations/acoustic_born2d/forward.cu``)
                which uses more registers and runs noticeably slower.
                The PyTorch eager path is unaffected. Defaults to 4.
            device: Device for the operator's static kernels. Use
                ``'cuda'`` / a ``torch.device`` for GPU runs so the
                propagator can follow without a host↔device copy.
                Defaults to ``'cpu'``.
            backend: Array / programming backend, ``'torch'`` or
                ``'jax'``. When you later want ``impl='c'``, leave this
                on ``'torch'``. Defaults to ``'torch'``.
        """
        super().__init__(spatial_order, device, backend)
        super().init_separable_laplace()
        # as Acoustic, on every device and backend: its CPML takes these
        # stencils, and the Born pair must take the same ones to be its
        # linearisation (with torch.gradient here the scattered record was
        # ~1e-2 off J h in a thin PML)
        super().init_grad_kernels()
    
    @property
    def default_source_fields(self):
        return ["h1"]

    @property
    def default_receiver_fields(self):
        return ["sh1"]

    def func(self, wavefields, models, dt, h, b, invariants=None, **kwargs):
        hz, hx = self._spacings_2d(h)
        lap_uz, lap_ux = self.separable_d2_2d(wavefields[0], self.laplace_kernels, hz, hx)
        lap_suz, lap_sux = self.separable_d2_2d(wavefields[6], self.laplace_kernels, hz, hx)
        stencils = (self.laplace_kernels, (hz, hx))
        out = step(*wavefields, *models, dt, h, b, lap_ux, lap_uz, lap_sux, lap_suz, self.b, self.gradient,
                   src=(wavefields[0], *stencils), ssrc=(wavefields[6], *stencils),
                   grad_kernels=self.grad_kernels, invariants=invariants)
        if getattr(self, "free_surface", False):
            out = zero_top_halo_fields(out, self.so // 2, axis=-2)
        return out

    def _layout(self, rwi):
        """The CUDA layout of one call; ``rwi`` = vp asks for its gradient.

        The RWI tomographic vp gradient (terms II+III+IV) needs the background
        adjoint and the scattered field -- both u_tt in the full-mode history,
        both fields boundary-saved and reconstructed in bs mode -- about twice
        the backward time and up to twice the memory.  A call whose vp needs no
        gradient (the classic LSRTM, mp only) gets the reflectivity-only layout
        and the drivers run the mp-only path; they tell the two apart from what
        is bound (history fields, reconstruction grids, last_two fields).
        """
        return CUDALayoutSpec(
            record_shape=record_single(),
            # chunk_forward: the replayed chunk's background u_tt
            # chunk_forward, the replayed chunk's background u_tt: chunk mode only (the
            # recursive leaf images from its u_this workspace slot)
            checkpoint_replay_shapes=lambda B, nt, grid, seg, mode: [(seg, B, *grid)] if mode == "ckpt" else [],
            backward_workspace_shapes=functools.partial(_adjoint_workspace_shapes, rwi=rwi),
            # u_prev, u_now, u_next of the background field, then (rwi) of the scattered
            # field: the RWI vp gradient (terms II/III/IV) correlates against it
            bs_reconstruction_nvar=6 if rwi else 3,
            checkpoint_state_nvar=_CKPT_REPLAY_STATE_NVAR,   # one acoustic state set per replay / recursion level
            recursive_state_depth=True,
            # rwi: stacked [bg_utt, sc_utt] per step (sc_utt feeds term II of the vp gradient)
            save_all_shape=history_fields(2) if rwi else history_plain(),
            # BackwardOutput.grads = {grad_wavelet, <model grads>}; the
            # propagator sizes grads_out from this.
            grads_out_has_wavelet=True,
            # ... but the slot is never written: the wavelet gradient is refused
            # (refuse_c_grads), so wavelet.grad stays None
            grads_out_wavelet_written=False,
            rwi_split_iii=rwi,   # term III -> grad_split_iii_out (full / bs)
            # Domain decomposition: the forward and backward_bs drivers honour the
            # stepped it_begin/it_end (bw_it_begin/bw_it_end) range and the cut-face
            # mask, and the slot table lets ModelParallel rotate and halo-exchange
            # BOTH coupled fields (two rotating blocks -> parallel.dd_spec.BORN_DD).
            stepped=True,
            slots=ACOUSTIC_BORN2D if rwi else ACOUSTIC_BORN2D_MP,
            base_nvar=6,
            # 2 wavefields (bg+sc); each: psix,psiz,zetax,zetaz (4) + psixn,psizn (2)
            # for the race-free forward psi double-buffer -> 2*(4+2)=12.
            pml_nvar=12,
            # the zeta shadow pair of each adjoint field (slot table, adjoint_only)
            adjoint_extra_nvar=4,
            last_two_nvar=2,
            # rwi: 2 fields (bg + scattered) are boundary-saved so the bs backward can
            # reconstruct the scattered field for the vp (tomographic) gradient.
            last_two_storage_nvar=2 if rwi else 1,
            checkpoint_nvar=6,
            boundary_save_nvar=2 if rwi else 1,
        )

    @property
    def cuda_layout(self):
        # Every model needing a gradient: the RWI layout, the widest one.
        return self._layout(True)

    def cuda_layout_for_grads(self, grad_mask):
        """The layout of a call whose models need these gradients
        (``grad_mask[i]``: model i requires grad; None: all of them)."""
        return self._layout(grad_mask is None or bool(grad_mask[0]))

    def c_refuse_grads(self, wavelet_grad, model_grad_mask, boundary_saving=False, boundary_dtype=None,
                       checkpoint=False):
        """impl='c': the wavelet gradient, and vp's in the checkpoint modes, are
        refused (refuse_c_grads)."""
        refuse_c_grads(self, wavelet_grad, model_grad_mask, checkpoint)
    
