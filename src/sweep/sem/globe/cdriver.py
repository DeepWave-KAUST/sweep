"""``impl='c'`` for :class:`~sweep.sem.globe.solver.GlobeSEM3D`: the CUDA time loop
(``csrc/cuda/equations/sem3d/globe.cu``) behind an autograd Function, checkpointed
in chunks (fp32).

The forward keeps the state at the start of every ``K``-step chunk; the backward
reruns each chunk from its checkpoint with the tape on (``u^n``, ``χ^n`` of its
steps) and runs the adjoint through it, the adjoint state carried from chunk to
chunk -- :mod:`sweep.sem.drivers.vs_chunks`' scheme.

The time stepping is the leapfrog in kick-drift form, ``v^{k+½} = v^{k−½} + Δt a^k``,
``u^{k+1} = u^k + Δt v^{k+½}`` (and the same for ``χ``): in exact arithmetic the
two-level ``u^{k+1} = 2u^k − u^{k−1} + Δt² a^k``, but in fp32 the two-level form
feeds each step's rounding of ``u`` into the velocity and loses the long periods
over many steps (a 30-minute global run at a quarter of SPECFEM's step was off by
0.6 % below 250 s). The adjoint is the discrete one of these steps. With ``λ`` / ``φ``
the adjoints of ``u`` / ``χ`` and ``P_s`` / ``P_f`` ``Δt`` times those of ``v`` /
``χ̇``, step ``k`` in reverse kicks ``P_s += Δt² λ^{k+1}``, ``P_f += Δt² φ^{k+1}`` and
takes ``ā_s = P_s``, ``ā_f = P_f``:

    r̄_s = M⁻¹ ā_s;  q̄_p = wn_p·r̄_s[s(p)];  ā_f[f(p)] −= ρ_p q̄_p
    r̄_f = M_f⁻¹ ā_f
    λ^k = λ^{k+1} − K_s r̄_s + Cᵀ r̄_f (+ Gᵀ ∂L/∂seis[k−1])
    φ^k = φ^{k+1} − K_fᵀ r̄_f

and the gradients ``∂/∂M⁻¹ = ā_s·r_s``, ``∂/∂M_f⁻¹ = ā_f·r_f``, ``∂/∂w[k] = pat·r̄_s``,
``∂/∂ρ_p = −a_f[f(p)] q̄_p``, the moduli by the imaging of ``u^k`` with ``−r̄_s``, and
``∂/∂∇ln ρ = −Σ w|J| χ^k ∇r̄_f``. Anisotropic (TI) elements add ``Dᵀ(Δc : ε)`` to the
isotropic stiffness of their ``(κ_v, μ_v)``, ``Δc = c − c_iso``, a leaf whose gradient
``Σ w|J| e(u^k) ⊗ e(−r̄_s)`` (Voigt, symmetrised) autograd takes to the moduli.
Gravity (Cowling) adds the non-symmetric solid operator ``G`` (``Gᵀ`` in the adjoint
step), the fluid term ``∫ w ∇χ·f`` (``K_fᵀ`` then has it as ``χ f`` in the flux:
the ``∇ln ρ`` kernel with the roles swapped) and the coupling term ``−ρ g u_r``
(symmetric; its ``∂/∂ρ_p`` joins ``−a_f``).

With attenuation the solid force of step ``k`` is ``K_U u^k − Dᵀ Σ_l R_l^{k−1}`` and
``R_l^k = α_l R_l^{k−1} + c_l (β_l e^{k−1} + γ_l e^k)``, ``e^k = E u^k`` the deviatoric
strain (element-local, ``Dᵀ R`` the assembled ``∫ ∇w : R``). ``ρ_l^k``, the adjoint of
``R_l^k``, takes ``R^k``'s two uses (``R^{k+1}`` and the force of step ``k+1``):

    ρ_l^{k−1} = α_l ρ_l^k + D r̄_s,     q_l^k = γ_l ρ_l^k + β_l ρ_l^{k+1}
    λ^k  +=  Eᵀ Σ_l c_l q_l^k,          ∂/∂c_l = Σ_k e^k · q_l^k

(``D r̄_s`` the R-components of ``w|J| ∇r̄_s``). ``ρ`` and ``B_l = β_l ρ_l^{k+1}``
carry between the steps and the chunks. The memory variables (and ``e^{k−1}``) are
part of the checkpoints but not of the tape: the tape keeps each step's force
instead, for ``∂/∂M⁻¹``.

Rotation adds ``2Ω J v^{k−½}`` to the solid's acceleration (``J v = (v_y, −v_x, 0)``,
the velocity before the kick) and to the fluid's force ``−Q N_k a^k``, with the
memory arrays ``a = (A, B)`` advancing as ``a^{k+1} = a^k + f M_k G χ^k`` (``f = 2Ω Δt``,
``N_k``, ``M_k`` the rotations of the phase ``2Ω k Δt``, ``G χ`` the element-local
``(∂_x χ, ∂_y χ)``, ``Q u = Dᵀ[w|J| ∇ξ (u_x, u_y, 0)]`` plus the gravity term). The
adjoint ``b`` of ``a`` carries between steps and chunks:

    φ^k += f Gᵀ M_kᵀ b^{k+1},   b^k = b^{k+1} − N_kᵀ Qᵀ r̄_f
    P_s ← P_s + f Jᵀ P_s   (after the step's uses of ā_s = P_s)

``A``, ``B`` are part of the checkpoints but not of the tape: the tape keeps each
step's fluid force instead (for ``a_f`` and ``∂/∂M_f⁻¹``).

The ocean load then corrects the acceleration at the surface nodes, ``a = a₀ + (r_o −
r) f n``, ``f = (a₀·n)/r``, ``r = M⁻¹``, ``r_o = 1/(M + water)``. With ``s = ā·n`` its
adjoint is

    ā₀ = ā + (r_o − r)/r · s n,   ∂/∂r_o += s f,   ∂/∂r −= s f r_o / r

and ``ā₀`` takes ``ā``'s place in ``r̄_s``, ``∂/∂M⁻¹`` and the Coriolis adjoint, while
``P_s`` carries ``ā``. The tape keeps ``f`` per step.

The gradients are time integrals of products of the forward and the adjoint fields
(except ``∂/∂w[k]``, a value per step), so ``grad_every = S`` samples them on the steps
``k % S == 0`` of the whole run, each weighted by ``S`` (SPECFEM3D_GLOBE's
``NTSTEP_BETWEEN_COMPUTE_KERNELS``): the imaging kernels, ``∂/∂M⁻¹``'s force from the
tape and the other gradient kernels run on those steps only, the adjoint fields step
every step. ``S = 1`` is the plain adjoint to the bit.
"""

from __future__ import annotations

import math

import torch

from ..cdrive import (Alloc, METRIC_NAMES, apply_recorded, check_filled, dims, fill,
                      need_backward, put)
from .anisotropy import CIJ

_FMETRIC = ("fxx", "fxy", "fxz", "fex", "fey", "fez", "fgx", "fgy", "fgz")
_CONSTS = (("ibool", "D", "wJ") + METRIC_NAMES + ("pat_x", "pat_y", "pat_z", "rec_G", "rec_W",
           "f_ibool", "f_wJ") + _FMETRIC + ("ifc_s", "ifc_f", "ifc_wnx", "ifc_wny", "ifc_wnz"))
_SOLID_STATE = ("ux", "uy", "uz", "vx", "vy", "vz")       # v: the half-step velocity
_FLUID_STATE = ("chi", "chi_v")
_ATT_CONSTS = ("att_alpha", "att_beta", "att_gamma", "ti_elements", "grav_g", "grav_H",
               "grav_mgw", "ocean_nodes", "ocean_nx", "ocean_ny", "ocean_nz")


def check_gradient_every(s):
    """``s`` as the backward's ``grad_every``: a whole number of steps, 1 or more."""
    try:
        k = int(s)
    except (TypeError, ValueError):
        raise ValueError(f"gradient_every must be a whole number of steps, not {s!r}") from None
    if k != s or k < 1:
        raise ValueError(f"gradient_every must be a whole number of steps, 1 or more, not {s!r}")
    return k


def eager_only_tensors(eq):
    """The names of ``eq``'s inputs that require grad and that the kernels hold as constants."""
    need = lambda t: torch.is_tensor(t) and t.requires_grad
    gr, oc = eq.gravity, eq.ocean
    return [name for name, on in (
        ("rotation", need(eq.rotation)),
        ("gravity", gr is not None and any(need(getattr(gr, k)) for k in
                                           ("solid_g", "solid_H", "fluid_g", "ifc_minus_g"))),
        ("the ocean load's normals", oc is not None and need(oc.normal)),
        ("the mesh's nodes", need(eq.mesh.x_e))) if on]


def refuse_eager_only(eq, stamps):
    """Refuse what ``impl='c'`` does not run (a :class:`~sweep.sem.globe.gravity.RadialGravity`)
    and the gradients its kernels do not return, which would otherwise be missing without a word."""
    if eq.gravity is not None and eq.gravity.solid_g.dim() == 5:
        raise NotImplementedError("impl='c' runs SPECFEM's gravity (gravity=True); a RadialGravity "
                                  "or gravity='density' needs impl='eager'")
    if not torch.is_grad_enabled():
        return
    names = eager_only_tensors(eq)
    if any(s.w_xi.requires_grad for s in stamps):
        names.append("the stations' positions")
    if names:
        raise NotImplementedError(f"impl='c' has no gradient with respect to {', '.join(names)}: "
                                  "use impl='eager', or detach them")


def globe_consts(eq, stamps, patterns, nt, dt, device=None):
    """The constant tables of the C structs, cast to the CUDA types, from the
    equation, the receiver stamps and the three source patterns, on ``device``
    (the current CUDA device by default)."""
    from ..propagator import receiver_gather
    dev = torch.device("cuda") if device is None else torch.device(device)
    f32 = lambda t: t.detach().to(dev, torch.float32).contiguous()
    m = eq.mesh.ngll ** 3
    E, Ef = eq.mesh.n_elements, (eq.fluid_mesh.n_elements if eq.fluid_mesh is not None else 0)
    flat = lambda t, n: f32(t.reshape(n, m)) if n else torch.empty(0, device=dev)
    c = {"ibool": eq.mesh.ibool.reshape(E, m).to(dev, torch.int32).contiguous(),
         "D": f32(eq.mesh.deriv), "wJ": flat(eq.mesh.w_jac, E)}
    J = eq.mesh.inv_J
    for k, nm in enumerate(METRIC_NAMES):
        c[nm] = flat(J[..., k // 3, k % 3], E)
    if Ef:
        fm = eq.fluid_mesh
        c["f_ibool"] = fm.ibool.reshape(Ef, m).to(dev, torch.int32).contiguous()
        c["f_wJ"] = flat(fm.w_jac, Ef)
        for k, nm in enumerate(_FMETRIC):
            c[nm] = flat(fm.inv_J[..., k // 3, k % 3], Ef)
    else:
        for nm in ("f_ibool", "f_wJ") + _FMETRIC:
            c[nm] = torch.empty(0, device=dev, dtype=torch.int32 if nm == "f_ibool" else torch.float32)
    G, W = receiver_gather(eq.mesh, stamps) if stamps else (None, None)
    c["rec_G"] = G.to(dev, torch.int64).contiguous() if G is not None else torch.empty(0, dtype=torch.int64, device=dev)
    c["rec_W"] = f32(W) if W is not None else torch.empty(0, device=dev)
    c["pat_x"], c["pat_y"], c["pat_z"] = (f32(p) for p in patterns)
    ifc = eq.ifc
    c["ifc_s"] = ifc.solid_node.to(dev, torch.int64).contiguous()
    c["ifc_f"] = ifc.fluid_node.to(dev, torch.int64).contiguous()
    wn = eq._ifc_wn
    c["ifc_wnx"], c["ifc_wny"], c["ifc_wnz"] = (f32(wn[:, j]) for j in range(3))
    if eq._mem:
        coef = eq.attenuation.coefficients(dt, dev, torch.float64)
        for nm, v in zip(_ATT_CONSTS, coef):
            c[nm] = f32(v)
        c["n_sls"] = eq.attenuation.n_sls
    else:
        for nm in _ATT_CONSTS[:3]:
            c[nm] = torch.empty(0, device=dev)
        c["n_sls"] = 0
    if eq._aniso_el is not None:     # TI and fully anisotropic elements alike: dc = c - c_iso
        c["ti_elements"] = eq._aniso_el.to(dev, torch.int32).contiguous()
        c["n_ti"] = int(eq._aniso_el.numel())
    else:
        c["ti_elements"] = torch.empty(0, dtype=torch.int32, device=dev)
        c["n_ti"] = 0
    if eq.gravity is not None:   # constants: SPECFEM's tables on the nodes (no gradient)
        gr = eq.gravity
        c["grav_g"] = f32(gr.solid_g.reshape(-1))
        c["grav_H"] = f32(gr.solid_H.reshape(-1))
        c["grav_mgw"] = f32(gr.ifc_minus_g / ifc.weight)
        c["gravity"] = 1
    else:
        for nm in ("grav_g", "grav_H", "grav_mgw"):
            c[nm] = torch.empty(0, device=dev)
        c["gravity"] = 0
    if eq.ocean is not None:     # constants: the surface nodes and normals (no gradient)
        c["ocean_nodes"] = eq.ocean.nodes.to(dev, torch.int64).contiguous()
        for j, nm in enumerate(("ocean_nx", "ocean_ny", "ocean_nz")):
            c[nm] = f32(eq.ocean.normal[:, j])
        c["n_ocean"] = int(eq.ocean.nodes.numel())
    else:
        c["ocean_nodes"] = torch.empty(0, dtype=torch.int64, device=dev)
        for nm in ("ocean_nx", "ocean_ny", "ocean_nz"):
            c[nm] = torch.empty(0, device=dev)
        c["n_ocean"] = 0
    c["rot"] = eq.rotation is not None
    c["rot_two_omega"] = 2.0 * float(eq.rotation) if c["rot"] else 0.0
    c.update(dt=float(dt), nt=int(nt), ngll=eq.mesh.ngll, n_elements=E,
             n_global=eq.mesh.n_global, n_rec=len(stamps) if stamps else 0,
             f_n_elements=Ef, f_n_global=int(eq.fluid_node.numel()), n_ifc=ifc.n_points)
    c["ti_order"] = _ti_order(c)
    return c


def _ti_order(c):
    """The anisotropic list as the C structs take it (``ti_elements``): the list, then the
    other solid elements, ``n_elements`` long, both in element order. With the other
    elements given the stiffness kernels fold ``dc : eps`` into their own pass, an
    instantiation for the list and one for the rest (the isotropic elements keep the lean
    kernel), instead of a delta kernel that gathers, differentiates and scatters again."""
    el = c["ti_elements"]
    if not c["n_ti"]:
        return el
    rest = torch.ones(c["n_elements"], dtype=torch.bool, device=el.device)
    rest[el.long()] = False
    return torch.cat([el, torch.nonzero(rest).reshape(-1).to(torch.int32)]).contiguous()


def _pow2_exponent(amax):
    """``k`` with ``2^k amax`` in [0.5, 1) (0 for an all-zero field)."""
    if not (amax > 0.0) or not math.isfinite(amax):
        return 0
    return -math.frexp(amax)[1]


def _ints(c):
    return {"f_n_elements": c["f_n_elements"], "f_n_global": c["f_n_global"],
            "n_ifc": c["n_ifc"], "batch": 1, "n_sls": c["n_sls"], "n_ti": c["n_ti"],
            "gravity": c["gravity"], "n_ocean": c["n_ocean"]}


def _em(c):
    """Element-local length ``E ngll³``."""
    return c["n_elements"] * c["ngll"] ** 3


def _fem(c):
    """Fluid element-local length ``E_f ngll³``."""
    return c["f_n_elements"] * c["ngll"] ** 3


def _state_names(c):
    """The forward state a checkpoint keeps."""
    return (_SOLID_STATE + _FLUID_STATE + (("att_R", "att_e") if c["n_sls"] else ())
            + (("rot_A", "rot_B") if c["rot"] else ()))


def _forward_struct(c, A, Af, leaves, tape_rows, part=False, illum=False):
    """The forward struct: the constants of ``c``, its leaves, a zero state, the tape
    (``tape_rows`` rows; 0: none, a forward without a backward), and with ``illum`` the
    source illumination accumulator (``(n_global,)`` float64, zeroed; else empty = off --
    the backward's recompute never accumulates)."""
    import sweep._C as _C
    s = _C.Sem3dGlobeForwardInput()
    fill(s, c, _CONSTS + _ATT_CONSTS)
    s.ti_elements = c["ti_order"]
    (s.lam, s.mu, s.lam2mu, s.inv_M, s.f_inv_M, s.glx, s.gly, s.glz, s.ifc_rho,
     s.att_c, s.ti_dc, s.ocean_rmo, s.wavelet) = leaves
    put(s, _SOLID_STATE + ("Kx", "Ky", "Kz"), A.zeros)
    put(s, _FLUID_STATE + ("Kf", "af"), Af.zeros)
    for nm in ("seis_x", "seis_y", "seis_z"):
        setattr(s, nm, A.zeros(max(c["n_rec"], 0) * c["nt"]))
    L = c["n_sls"]
    s.att_R = A.zeros(L * 5 * _em(c)) if L else A.empty
    s.att_e = A.zeros(5 * _em(c)) if L else A.empty
    if tape_rows:
        s.save_ux, s.save_uy, s.save_uz = (A.zeros(tape_rows * c["n_global"]) for _ in range(3))
        s.save_chi = Af.zeros(tape_rows * c["f_n_global"])
    else:
        put(s, ("save_ux", "save_uy", "save_uz", "save_chi"), A.empty)
    if tape_rows:                       # each step's force too: the backward reads it back
        s.save_Kx, s.save_Ky, s.save_Kz = (A.zeros(tape_rows * c["n_global"]) for _ in range(3))
    else:
        put(s, ("save_Kx", "save_Ky", "save_Kz"), A.empty)
    rot = c["rot"]
    s.rot_A = A.zeros(_fem(c)) if rot else A.empty
    s.rot_B = A.zeros(_fem(c)) if rot else A.empty
    # the fluid force on the tape: with rotation (it holds the memory arrays' term) and on
    # a part of a decomposed Earth (the backward cannot complete a shared node's force)
    s.save_Kf = Af.zeros(tape_rows * c["f_n_global"]) if (tape_rows and (rot or part)) else A.empty
    P = c["n_ocean"]
    s.save_ocean_fnc = A.zeros(tape_rows * P) if (tape_rows and P) else A.empty
    s.illum = (torch.zeros(c["n_global"], dtype=torch.float64, device=A.dev) if illum
               else A.empty)
    dims(s, c, 3, **_ints(c))
    s.rot_two_omega = c["rot_two_omega"]
    return s


def _backward_struct(c, A, Af, leaves, wav_s, f, gseis, sb, grad_pat=False):
    """The backward input over the forward struct ``f`` (run again with its tape on):
    the leaves (without the wavelet), the scaled wavelet, the adjoint state and
    the gradient buffers zeroed, the records' cotangents ``gseis`` scaled by ``sb``;
    ``grad_pat``: accumulate the source patterns' gradient as well."""
    import sweep._C as _C
    nt, dev = c["nt"], A.dev
    b = _C.Sem3dGlobeBackwardInput()
    fill(b, c, _CONSTS + _ATT_CONSTS)
    b.ti_elements = c["ti_order"]
    (b.lam, b.mu, b.lam2mu, b.inv_M, b.f_inv_M, b.glx, b.gly, b.glz, b.ifc_rho,
     b.att_c, b.ti_dc, b.ocean_rmo) = leaves
    b.wavelet = wav_s
    L = c["n_sls"]
    b.save_Kx, b.save_Ky, b.save_Kz = f.save_Kx, f.save_Ky, f.save_Kz
    b.att_rho = A.zeros(L * 5 * _em(c)) if L else A.empty
    b.att_B = A.zeros(L * 5 * _em(c)) if L else A.empty
    b.grad_att_c = torch.zeros_like(leaves[9]) if L else A.empty
    b.grad_ti_dc = torch.zeros_like(leaves[10]) if c["n_ti"] else A.empty
    b.save_Kf = f.save_Kf
    b.rot_bA = A.zeros(_fem(c)) if c["rot"] else A.empty
    b.rot_bB = A.zeros(_fem(c)) if c["rot"] else A.empty
    b.save_ocean_fnc = f.save_ocean_fnc
    b.grad_ocean_rmo = torch.zeros_like(leaves[11]) if c["n_ocean"] else A.empty
    zero = lambda g: (torch.zeros(c["n_rec"] * nt, device=dev) if g is None
                      else (g.detach().reshape(-1).float() * sb).contiguous())
    b.grad_sx, b.grad_sy, b.grad_sz = (zero(g) for g in gseis)
    b.save_ux, b.save_uy, b.save_uz, b.save_chi = f.save_ux, f.save_uy, f.save_uz, f.save_chi
    put(b, ("lx1", "ly1", "lz1", "lx2", "ly2", "lz2", "rsx", "rsy", "rsz",
            "Kx", "Ky", "Kz", "yx", "yy", "yz", "grad_inv_M"), A.zeros)
    put(b, ("p1", "p2", "Kf", "af", "rf", "afb", "grad_f_inv_M"), Af.zeros)
    has_gl = leaves[5].numel() > 0
    put(b, ("grad_glx", "grad_gly", "grad_glz"), Af.zeros if has_gl else A.empty)
    b.grad_lam, b.grad_mu, b.grad_lam2mu = (torch.zeros_like(t) for t in leaves[:3])
    b.grad_ifc_rho = torch.zeros_like(leaves[8])
    b.grad_wavelet = torch.zeros(nt, device=dev)
    put(b, ("grad_pat_x", "grad_pat_y", "grad_pat_z"), A.zeros if grad_pat else A.empty)
    dims(b, c, 3, **_ints(c))
    b.rot_two_omega = c["rot_two_omega"]
    b.grad_every = c.get("grad_every", 1)
    return b


def _leaf_grads(b, c, leaves, un):
    """The twelve leaves' gradients from the backward struct ``b``, scaled by ``un``
    (``None`` for the leaves the model does not have)."""
    L, has_gl = c["n_sls"], leaves[5].numel() > 0
    return tuple(None if g is None else g * un for g in (
        b.grad_lam, b.grad_mu, b.grad_lam2mu, b.grad_inv_M, b.grad_f_inv_M,
        b.grad_glx if has_gl else None, b.grad_gly if has_gl else None,
        b.grad_glz if has_gl else None, b.grad_ifc_rho,
        b.grad_att_c if L else None,
        b.grad_ti_dc if c["n_ti"] else None,
        b.grad_ocean_rmo if c["n_ocean"] else None))


_CHECKPOINT_STORAGES = ("device", "host")


def _check_storage(storage):
    if storage not in _CHECKPOINT_STORAGES:
        raise ValueError(f"checkpoint_storage must be one of {_CHECKPOINT_STORAGES}, "
                         f"not {storage!r}")
    return storage


class _Pinned(tuple):
    """A checkpoint's tensors in pinned host memory, with the device they came from."""
    device = None


class _HostCheckpoints:
    """Checkpoints in pinned host memory, the copies off the stepping stream.

    :meth:`put` copies a part's state into a device staging buffer on the current
    stream (the one the C entries step on: the bindings run them on PyTorch's current
    stream) and sends the staging buffer to the host on a side stream, so the next chunk
    steps while the transfer runs; the next :meth:`put` of the part waits for it before
    reusing the buffer. :meth:`replay` hands the backward its checkpoints from the last
    one, each loaded on the side stream into one of two device buffers while the chunk
    before it replays. The checkpoints are the same bits as device copies; the device
    holds one state per part (two in the backward) instead of one per chunk."""

    def __init__(self):
        self._side, self._stage, self._sent = {}, {}, {}

    def _stream(self, dev):
        if dev not in self._side:
            self._side[dev] = torch.cuda.Stream(device=dev)
        return self._side[dev]

    def put(self, key, ts):
        dev = ts[0].device
        cur, side = torch.cuda.current_stream(dev), self._stream(dev)
        stage = self._stage.get(key)
        if stage is None:
            stage = self._stage[key] = [torch.empty_like(t) for t in ts]
        if key in self._sent:                   # the last transfer out of this buffer
            cur.wait_event(self._sent[key])
        for b, t in zip(stage, ts):
            b.copy_(t)
        ready = torch.cuda.Event()
        ready.record(cur)
        out = _Pinned(torch.empty(t.shape, dtype=t.dtype, pin_memory=True) for t in ts)
        out.device = dev
        with torch.cuda.stream(side):
            side.wait_event(ready)
            for h, b in zip(out, stage):
                h.copy_(b, non_blocking=True)
        sent = torch.cuda.Event()
        sent.record(side)
        self._sent[key] = sent
        return out

    def end_forward(self):
        """The transfers ordered before anything the current streams do next (the
        staging buffers are freed on them)."""
        for e, b in zip(self._sent.values(), self._stage.values()):
            torch.cuda.current_stream(b[0].device).wait_event(e)
        self._stage.clear()
        self._sent.clear()

    def replay(self, seq):
        """Per element of ``seq`` (a list, one :class:`_Pinned` per part), the device
        copies, ready on the current streams; valid until the next element is asked."""
        bufs, free, ready = {}, {}, {}

        def load(i):
            for j, hp in enumerate(seq[i]):
                key, dev = (j, i % 2), hp.device
                side = self._stream(dev)
                if key not in bufs:
                    bufs[key] = [torch.empty(h.shape, dtype=h.dtype, device=dev) for h in hp]
                with torch.cuda.stream(side):
                    if key in free:                # its last use done
                        side.wait_event(free.pop(key))
                    for b, h in zip(bufs[key], hp):
                        b.copy_(h, non_blocking=True)
                    e = torch.cuda.Event()
                    e.record(side)
                ready[(j, i)] = e

        if seq:
            load(0)
        for i in range(len(seq)):
            if i + 1 < len(seq):
                load(i + 1)
            out = []
            for j, hp in enumerate(seq[i]):
                torch.cuda.current_stream(hp.device).wait_event(ready.pop((j, i)))
                out.append(tuple(bufs[(j, i % 2)]))
            yield out
            for j, hp in enumerate(seq[i]):
                e = torch.cuda.Event()
                e.record(torch.cuda.current_stream(hp.device))
                free[(j, i % 2)] = e
        for dev, side in self._side.items():
            torch.cuda.current_stream(dev).wait_stream(side)


def _absmax(ts):
    """``max |t|`` over the non-empty tensors ``ts``, as 0-d device tensors (read once,
    at the end of the forward: no synchronisation per chunk)."""
    out = []
    for t in ts:
        if t.numel():
            lo, hi = torch.aminmax(t)
            out.append(torch.maximum(-lo, hi))
    return out


def _restore(dst, v, scale):
    """``dst = scale * v`` from a checkpoint tensor ``v`` on the device."""
    dst.copy_(v).mul_(scale)


def default_chunk(c):
    """The chunk length that minimises checkpoints + one chunk's tape:
    ``sqrt(nt * state / tape-per-step)`` (the state is two time levels, with the
    memory variables more; the tape keeps the displacement and the force)."""
    ng, nf = c["n_global"], c["f_n_global"]
    state = (6 * ng + 2 * nf + (c["n_sls"] + 1) * 5 * _em(c) * (c["n_sls"] > 0)
             + 2 * _fem(c) * c["rot"])
    tape = 6 * ng + nf + (nf if c["rot"] else 0) + c["n_ocean"]
    return max(1, math.ceil(math.sqrt(c["nt"] * state / max(tape, 1))))


class _GlobeC(torch.autograd.Function):
    @staticmethod
    def forward(ctx, lam, mu, lam2mu, inv_M, f_inv_M, glx, gly, glz, ifc_rho, att_c, ti_dc,
                ocean_rmo, wavelet, pat_x, pat_y, pat_z, c):
        # the patterns are c's pat_* (the kernels read those); these arguments carry
        # autograd to them
        import sweep._C as _C
        leaves = (lam, mu, lam2mu, inv_M, f_inv_M, glx, gly, glz, ifc_rho, att_c, ti_dc,
                  ocean_rmo, wavelet)
        need_bwd = need_backward(c)
        nt = c["nt"]
        A = Alloc(wavelet.device, c["n_global"], nt)
        Af = Alloc(wavelet.device, c["f_n_global"], nt)
        illum = bool(c.get("illum"))
        s = _forward_struct(c, A, Af, leaves, 0, illum=illum)
        K = c.get("ckpt") or default_chunk(c)
        names = _state_names(c)
        host = _HostCheckpoints() if c.get("ckpt_storage", "device") == "host" else None
        nw = len(_SOLID_STATE + _FLUID_STATE)
        ckpts, amaxes = [], []
        for t in range(0, nt, K):
            if need_bwd:
                st = tuple(getattr(s, nm) for nm in names)
                amaxes += _absmax(st[:nw])
                ckpts.append(host.put(0, st) if host else tuple(x.clone() for x in st))
            s.t0, s.t1 = t, min(t + K, nt)
            _C.sem3d_globe_forward(check_filled(s))
        if host:
            host.end_forward()
        if illum:                       # the call's accumulator, for run_globe_c to hand on
            c["illum_acc"] = s.illum
        nr = c["n_rec"]
        seis = tuple(getattr(s, nm).reshape(nr, nt) for nm in ("seis_x", "seis_y", "seis_z"))
        if need_bwd:
            ctx.save_for_backward(*leaves)
            # the scale of the recompute: the wavefields (R, a stress, is ~mu/lambda
            # larger and follows them)
            amax = max([float(t.abs().max()) for t in seis if t.numel()]
                       + ([float(torch.stack(amaxes).max())] if amaxes else []) + [0.0])
            ctx.c, ctx.K, ctx.ckpts, ctx.amax, ctx.host = c, K, ckpts, amax, host
        return seis

    @staticmethod
    def backward(ctx, gsx, gsy, gsz):
        import sweep._C as _C
        leaves = ctx.saved_tensors
        c, K, ckpts = ctx.c, ctx.K, ctx.ckpts
        nt, dev = c["nt"], leaves[-1].device
        A = Alloc(dev, c["n_global"], nt)
        Af = Alloc(dev, c["f_n_global"], nt)
        # fp32 range: in SI the fields of a unit source are ~1e-17 and the adjoint as
        # small, so the products the gradients are made of (strain x adjoint strain)
        # underflow, and the kernels flush denormals. The steps are linear in the
        # source and in the adjoint source, so the recompute runs with the wavelet and
        # the checkpoints scaled by 2^a and the adjoint by 2^b -- exact in floating
        # point -- bringing both to O(1); the gradients are scaled back at the end.
        a = _pow2_exponent(ctx.amax)
        g_amax = max([float(g.abs().max()) for g in (gsx, gsy, gsz) if g is not None] + [0.0])
        bexp = _pow2_exponent(g_amax)
        sa, sb = 2.0 ** a, 2.0 ** bexp
        wav_s = leaves[-1] * sa
        f = _forward_struct(c, A, Af, leaves[:-1] + (wav_s,), K)
        f.n_rec = 0                     # the chunks run again only to fill the tape: no records
        gpat = any(ctx.needs_input_grad[13:16])
        b = _backward_struct(c, A, Af, leaves[:-1], wav_s, f, (gsx, gsy, gsz), sb, gpat)
        names = _state_names(c)
        starts = list(range(0, nt, K))
        seq = [[ck] for ck in reversed(ckpts)]
        # the replay first in zip: its last step (after the last element) must run
        for (ck,), t in zip(ctx.host.replay(seq) if ctx.host else seq, reversed(starts)):
            for nm, v in zip(names, ck):
                _restore(getattr(f, nm), v, sa)
            f.t0, f.t1 = t, min(t + K, nt)
            _C.sem3d_globe_forward(check_filled(f))
            b.t0, b.t1 = f.t0, f.t1
            _C.sem3d_globe_backward(check_filled(b))
        un = 2.0 ** (-(a + bexp))
        grads = _leaf_grads(b, c, leaves[:-1], un) + (b.grad_wavelet / sb,)
        out = []
        for t, g in zip(leaves, grads):
            out.append(g.reshape(t.shape).to(t.dtype) if (g is not None and t.requires_grad)
                       else None)
        gp = [(g * un if need else None) for g, need in
              zip((b.grad_pat_x, b.grad_pat_y, b.grad_pat_z), ctx.needs_input_grad[13:16])]
        return tuple(out) + tuple(gp) + (None,)


def run_globe_c(eq, stamps, patterns, wavelet, dt, *, ckpt=None, grad_every=1,
                illumination=None, checkpoint_storage="device"):
    """Seismograms ``(sx, sy, sz)``, each ``(nrec, nt)`` fp32, of ``eq`` driven by
    ``patterns · wavelet`` with step ``dt`` -- on the GPU, differentiable (through
    autograd from ``eq``'s own tensors) in the moduli, the masses, ``∇ln ρ``, the
    CMB/ICB densities, the wavelet and the three ``(n_global,)`` patterns (with
    attenuation through ``mu_U`` and the memory-variable rates as well; with gravity and
    rotation as SPECFEM). The patterns' gradient costs one more pass over the nodes a
    step, and only when a pattern requires it. ``ckpt``: the chunk length (default
    :func:`default_chunk`, which balances the checkpoints against one chunk's tape);
    ``grad_every``: the gradients' time integrals sampled every so many steps (the module
    note; 1: every step). ``illumination``: a
    :class:`~sweep.sem.globe.illumination.GlobeIllumination` that takes the run's source
    illumination (the forward's kick accumulates ``|a^n|^2``, ``globe_illum.cu``; the
    backward's recompute does not), or ``None``.
    ``checkpoint_storage``: ``"device"`` keeps the chunks' checkpoints on the GPU,
    ``"host"`` in pinned host memory (see :class:`_HostCheckpoints`; the same checkpoints,
    bit for bit)."""
    nt = int(wavelet.shape[0])
    f32 = lambda t: t.to(torch.device("cuda"), torch.float32).contiguous().reshape(-1)
    pats = [f32(p) for p in patterns]       # c's pat_* are these, detached: one copy
    c = globe_consts(eq, stamps, pats, nt, dt)
    c["ckpt"] = ckpt
    c["grad_every"] = check_gradient_every(grad_every)
    c["ckpt_storage"] = _check_storage(checkpoint_storage)
    c["illum"] = illumination is not None
    out = apply_recorded(_GlobeC, *globe_c_leaves(eq), f32(wavelet), *pats, c)
    if illumination is not None:
        illumination.add_solid(eq, c.pop("illum_acc"))
    return out


def globe_c_leaves(eq, device=None):
    """The twelve tensors of ``eq`` the C structs differentiate (fp32 on ``device``,
    the current CUDA device by default; autograd's graph back to ``eq``'s tensors):
    ``(lam, mu, lam2mu, inv_M, f_inv_M, glx, gly, glz, ifc_rho, att_c, ti_dc,
    ocean_rmo)``, empty where the model has none."""
    dev = torch.device("cuda") if device is None else torch.device(device)
    # contiguous: the kernels index the raw buffers, and a column of grad ln rho
    # is a strided view that .to() hands back as it is when it is float32 already
    f32 = lambda t: t.to(dev, torch.float32).contiguous().reshape(-1)
    E, m = eq.mesh.n_elements, eq.mesh.ngll ** 3
    # fully anisotropic (not TI) elements: the isotropic kernels get zero moduli there and
    # their dc is the whole c_ij -- kappa and mu do not enter them, so no gradient may reach
    # those entries (a difference of two fp32 terms would leave a residual)
    lam64, mu64, l2m64 = eq._lam, eq._mu_s, eq._l2m
    if eq.aniso is not None:
        el = eq.aniso.elements
        lam64, mu64, l2m64 = (t.index_fill(0, el, 0.0) for t in (lam64, mu64, l2m64))
    lam, mu, l2m = (t.to(dev, torch.float32).contiguous().reshape(E, m)
                    for t in (lam64, mu64, l2m64))
    if eq.fluid_mesh is not None:
        f_inv_M = f32(eq._inv_Mf)
        if eq.gravity is not None:   # the gravity term rides the gl kernel: gl = -(-g/vp^2) r^
            glx, gly, glz = (f32(-eq.gravity.fluid_g[j]) for j in range(3))
        else:
            gl = (eq.grad_ln_rho if eq.grad_ln_rho is not None else None)
            glx, gly, glz = ((f32(gl[:, j]) for j in range(3)) if gl is not None
                             else (torch.empty(0, device=dev),) * 3)
        ifc_rho = f32(eq.ifc_rho)
    else:
        f_inv_M = torch.empty(0, device=dev)
        glx = gly = glz = torch.empty(0, device=dev)
        ifc_rho = torch.empty(0, device=dev)
    # attenuation: c_l = f_l / (1 - sum beta) mu_U, a leaf so that mu gets its gradient
    att_c = (eq._c.to(dev, torch.float32).contiguous().reshape(-1) if eq._mem
             else torch.empty(0, device=dev))
    # anisotropic elements: the isotropic kernels take their (kappa_v, mu_v) part, the
    # TI kernel the rest, dc = c - c_iso (a leaf: its gradient reaches every modulus)
    if eq._aniso_el is not None:
        el = eq._aniso_el
        l2m_t, lam_t, mu_t = l2m64[el], lam64[el], mu64[el]
        zero = torch.zeros_like(l2m_t)
        iso = {(0, 0): l2m_t, (1, 1): l2m_t, (2, 2): l2m_t, (0, 1): lam_t, (0, 2): lam_t,
               (1, 2): lam_t, (3, 3): mu_t, (4, 4): mu_t, (5, 5): mu_t}
        dc = eq._cij - torch.stack([iso.get(ij, zero) for ij in CIJ])
        ti_dc = dc.to(dev, torch.float32).contiguous().reshape(-1)
    else:
        ti_dc = torch.empty(0, device=dev)
    # the ocean load: 1 / (M + water) at the surface nodes, a leaf (M carries rho)
    ocean_rmo = f32(eq._inv_Mo) if eq.ocean is not None else torch.empty(0, device=dev)
    return (lam, mu, l2m, f32(eq._inv_M), f_inv_M, glx, gly, glz, ifc_rho, att_c, ti_dc,
            ocean_rmo)


#: The share of a part's inner solid elements whose work goes with the fluid's exchange
#: (the rest goes with the solid's): the inner fluid elements alone are too few to hide it.
_INNER_SPLIT = 0.5


def _outer_first(c, shared_s, shared_f):
    """Reorders the element tables of a part's consts ``c`` in place: first its outer
    elements -- those with a node in ``shared_s`` (solid) / ``shared_f`` (fluid; local
    node indices another part holds too, or ``None``) -- then the inner ones, each in
    their order; the anisotropic list follows, sorted. Sets ``dd_e_outer``,
    ``dd_f_outer``, ``dd_ti_outer`` and the split of the inner solid elements,
    ``dd_e_split`` and ``dd_ti_split`` (:data:`_INNER_SPLIT`); returns ``(solid order,
    fluid order, anisotropic list order)``, each new -> old (``None`` where there is
    nothing to order)."""
    def split(ibool, shared, n_nodes):
        mark = torch.zeros(n_nodes, dtype=torch.bool, device=ibool.device)
        if shared is not None:
            mark[shared.to(ibool.device)] = True
        outer = mark[ibool.long()].any(1)
        return torch.cat([torch.nonzero(outer).reshape(-1), torch.nonzero(~outer).reshape(-1)]), \
            int(outer.sum())
    ps, eo = split(c["ibool"], shared_s, c["n_global"])
    for nm in ("ibool", "wJ") + METRIC_NAMES:
        c[nm] = c[nm][ps].contiguous()
    pf, fo = None, 0
    if c["f_n_elements"]:
        pf, fo = split(c["f_ibool"], shared_f, c["f_n_global"])
        for nm in ("f_ibool", "f_wJ") + _FMETRIC:
            c[nm] = c[nm][pf].contiguous()
    em = eo + int(round(_INNER_SPLIT * (c["n_elements"] - eo)))
    lo, to, tm = None, 0, 0
    if c["n_ti"]:
        new = torch.argsort(ps)[c["ti_elements"].long()]
        lo = torch.argsort(new)
        c["ti_elements"] = new[lo].to(torch.int32).contiguous()
        c["ti_order"] = _ti_order(c)
        to = int((c["ti_elements"] < eo).sum())
        tm = int((c["ti_elements"] < em).sum())
    c.update(dd_e_outer=eo, dd_f_outer=fo, dd_ti_outer=to, dd_e_split=em, dd_ti_split=tm)
    return ps, pf, lo


def _reorder_leaves(lv, c, order, back=False):
    """A part's twelve C leaves (or, ``back``, their gradients, ``None`` kept) in the
    order of its reordered tables (:func:`_outer_first`), or back."""
    ps, _, lo = order
    E, m = c["n_elements"], c["ngll"] ** 3
    if back:
        ps = torch.argsort(ps)
        lo = None if lo is None else torch.argsort(lo)
    out = list(lv)
    for k in (0, 1, 2):                                     # lam, mu, lam2mu (E, m)
        if out[k] is not None:
            out[k] = out[k].reshape(E, m)[ps]
    if out[9] is not None and out[9].numel():               # att_c (L, E, m)
        out[9] = out[9].reshape(-1, E, m)[:, ps].reshape(-1)
    if out[10] is not None and out[10].numel():             # ti_dc (21, n_ti, m)
        out[10] = out[10].reshape(21, -1, m)[:, lo].reshape(-1)
    return tuple(out)


class GlobeCParts:
    """``impl='c'`` on the parts of a decomposed Earth (:mod:`~sweep.sem.globe.dd`):
    one struct per part on its device, each step the C entries one phase at a time
    (``dd_phase``) with the shares of the shared nodes of ``Kf`` and of ``K`` summed by
    ``exchange``; the adjoint the same way, ``rs`` and ``rf`` summed. Every part's
    element tables are reordered outer elements first (those touching a node another
    part holds, :func:`_outer_first`), so that a phase stops when the outer elements have
    made a sum's shares complete on the shared nodes: ``exchange.start`` sends them, the
    next phase -- the inner elements, which touch no shared node -- runs while they
    travel, and ``exchange.finish`` adds what came back (SPECFEM's overlap of the
    assembly with the inner elements). A part's pattern is the whole Earth's on its
    nodes (each copy of a node adds the whole source after the sum), its stations its
    own. The chunks are the same on every part, and so are the fp32 scales of the
    backward (``reduce_max`` takes a maximum over the ranks). ``grad_every``: the
    gradients' time integrals sampled every so many steps (the module note)."""

    def __init__(self, eqs, stamps, patterns, nt, dt, devices, exchange, ckpt=None,
                 reduce_max=None, grad_every=1, checkpoint_storage="device"):
        self.c = [globe_consts(eq, st, pat, nt, dt, device=d)
                  for eq, st, pat, d in zip(eqs, stamps, patterns, devices)]
        for c in self.c:
            c["grad_every"] = check_gradient_every(grad_every)
        self.devices = [torch.device(d) for d in devices]
        self.nt, self.exchange, self.reduce_max = int(nt), exchange, reduce_max
        self.order = [_outer_first(c, exchange.shared(k, "solid"), exchange.shared(k, "fluid"))
                      for k, c in enumerate(self.c)]
        K = int(ckpt) if ckpt else max(default_chunk(c) for c in self.c)
        self.K = int(self._max(float(K)))
        self.names = [_state_names(c) for c in self.c]
        self.storage = _check_storage(checkpoint_storage)

    def _max(self, x):
        return self.reduce_max(x) if self.reduce_max is not None else x

    @staticmethod
    def _dd(s, c, names3):
        """The part's element ranges on struct ``s``, and one ``(3, n_global)`` block for
        its three fields ``names3`` (so that a share is one buffer); the block."""
        for nm in ("dd_e_outer", "dd_f_outer", "dd_ti_outer", "dd_e_split", "dd_ti_split"):
            setattr(s, nm, c[nm])
        blk = torch.zeros(3, c["n_global"], dtype=torch.float32, device=getattr(s, names3[0]).device)
        for nm, row in zip(names3, blk):
            setattr(s, nm, row)
        return blk

    def _run(self, S, KS, KF, t0, t1):
        """Steps ``t0 .. t1`` of the parts' forward structs ``S`` (``KS``, ``KF``: their
        ``K`` as ``(3, n)`` and ``Kf`` as ``(1, n_f)``; a step's update and the next step's
        first phase in one call: nothing is summed between them)."""
        import sweep._C as _C
        fwd, ex = _C.sem3d_globe_forward, self.exchange
        for s in S:
            s.t0, s.t1, s.dd_step, s.dd_phase = t0, t1, t0, 1
            fwd(s)
        for n in range(t0, t1):
            h = ex.start("fluid", KF)               # Kf of the outer fluid elements
            for s in S:                             # inner fluid; outer solid, part of the inner
                s.dd_step, s.dd_phase = n, 2
                fwd(s)
            ex.finish("fluid", KF, h)
            for s in S:                             # fluid update, coupling
                s.dd_phase = 3
                fwd(s)
            h = ex.start("solid", KS)
            for s in S:                             # the rest of the inner solid
                s.dd_phase = 4
                fwd(s)
            ex.finish("solid", KS, h)
            for s in S:                             # update (and the next step's phase 1)
                s.dd_phase = 6 if n + 1 < t1 else 5
                fwd(s)

    def forward(self, leaves, wavelet, keep, illum=False):
        """Per part ``(sx, sy, sz)``, each ``(n_rec_part, nt)``; ``leaves`` per part its
        twelve C leaves (detached), ``wavelet`` ``(nt,)``; ``keep``: the checkpoints for
        :meth:`backward`; ``illum``: accumulate each part's source illumination on its
        own nodes, left in :attr:`illum` (a list, one ``(n_global_part,)`` float64 per
        part; ``None`` when off)."""
        nt, K = self.nt, self.K
        leaves = [_reorder_leaves(lv, c, o) for lv, c, o in zip(leaves, self.c, self.order)]
        S, KS = [], []
        for c, d, lv in zip(self.c, self.devices, leaves):
            A, Af = Alloc(d, c["n_global"], nt), Alloc(d, c["f_n_global"], nt)
            wav = wavelet.to(d, torch.float32).contiguous()
            s = _forward_struct(c, A, Af, tuple(lv) + (wav,), 0, part=True, illum=illum)
            KS.append(self._dd(s, c, ("Kx", "Ky", "Kz")))
            S.append(check_filled(s))
        KF = [s.Kf.view(1, -1) for s in S]
        nw = len(_SOLID_STATE + _FLUID_STATE)
        host = _HostCheckpoints() if self.storage == "host" else None
        ckpts, amaxes = [], []
        for t0 in range(0, nt, K):
            if keep:
                ck = []
                for j, (s, nms) in enumerate(zip(S, self.names)):
                    st = tuple(getattr(s, nm) for nm in nms)
                    amaxes += [m.to(self.devices[0]) for m in _absmax(st[:nw])]
                    ck.append(host.put(j, st) if host else tuple(x.clone() for x in st))
                ckpts.append(ck)
            self._run(S, KS, KF, t0, min(t0 + K, nt))
        if host:
            host.end_forward()
        self.illum = [s.illum for s in S] if illum else None
        seis = [tuple(getattr(s, nm).reshape(c["n_rec"], nt) for nm in ("seis_x", "seis_y", "seis_z"))
                for s, c in zip(S, self.c)]
        if keep:
            amax = max([float(t.abs().max()) for sp in seis for t in sp if t.numel()]
                       + ([float(torch.stack(amaxes).max())] if amaxes else []) + [0.0])
            self.saved = (leaves, wavelet, ckpts, self._max(amax))
            self.host = host
        return seis

    def backward(self, gseis):
        """``(per part the twelve leaves' gradients, the wavelet's summed over the
        parts)``; ``gseis`` per part ``(gx, gy, gz)`` ``(n_rec_part, nt)`` (or ``None``)."""
        import sweep._C as _C
        leaves, wavelet, ckpts, amax = self.saved
        del self.saved
        nt, K = self.nt, self.K
        a = _pow2_exponent(amax)
        g_amax = max([float(g.abs().max()) for gp in gseis for g in gp
                      if g is not None and g.numel()] + [0.0])
        bexp = _pow2_exponent(self._max(g_amax))
        sa, sb = 2.0 ** a, 2.0 ** bexp
        F, B, FK, RS = [], [], [], []
        for c, d, lv, gp in zip(self.c, self.devices, leaves, gseis):
            A, Af = Alloc(d, c["n_global"], nt), Alloc(d, c["f_n_global"], nt)
            wav_s = wavelet.to(d, torch.float32).contiguous() * sa
            f = _forward_struct(c, A, Af, tuple(lv) + (wav_s,), K, part=True)
            f.n_rec = 0                 # the chunks run again only to fill the tape
            FK.append(self._dd(f, c, ("Kx", "Ky", "Kz")))
            F.append(check_filled(f))
            b = _backward_struct(c, A, Af, tuple(lv), wav_s, f, gp, sb)
            RS.append(self._dd(b, c, ("rsx", "rsy", "rsz")))
            B.append(check_filled(b))
        FKF = [f.Kf.view(1, -1) for f in F]
        RF = [b.rf.view(1, -1) for b in B]
        bwd, ex = _C.sem3d_globe_backward, self.exchange
        starts = list(range(0, nt, K))
        seq = list(reversed(ckpts))
        host, self.host = getattr(self, "host", None), None
        for ck, t in zip(host.replay(seq) if host else seq, reversed(starts)):   # replay first
            t1 = min(t + K, nt)
            for f, nms, cp in zip(F, self.names, ck):
                for nm, v in zip(nms, cp):
                    _restore(getattr(f, nm), v, sa)
            self._run(F, FK, FKF, t, t1)
            # a step's adjoint drift and the step before's first phase in one call
            for b in B:
                b.t0, b.t1, b.dd_step, b.dd_phase = t, t1, t1 - 1, 1
                bwd(b)
            for k in range(t1 - 1, t - 1, -1):
                h = ex.start("solid", RS)           # rs on this copy of a node
                for b in B:                         # part of the inner solid
                    b.dd_step, b.dd_phase = k, 2
                    bwd(b)
                ex.finish("solid", RS, h)
                for b in B:                         # coupling, outer solid, rf
                    b.dd_phase = 3
                    bwd(b)
                h = ex.start("fluid", RF)
                for b in B:                         # inner fluid, the rest of the inner solid
                    b.dd_phase = 4
                    bwd(b)
                ex.finish("fluid", RF, h)
                for b in B:                         # outer fluid, drift (and the step before's 1)
                    b.dd_phase = 6 if k - 1 >= t else 5
                    bwd(b)
        un = 2.0 ** (-(a + bexp))
        grads = [_reorder_leaves(_leaf_grads(b, c, lv, un), c, o, back=True)
                 for b, c, lv, o in zip(B, self.c, leaves, self.order)]
        dev0 = self.devices[0]
        g_wav = sum(b.grad_wavelet.to(dev0) for b in B) / sb
        return grads, g_wav
