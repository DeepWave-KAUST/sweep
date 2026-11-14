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
    return c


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


def _forward_struct(c, A, Af, leaves, tape_rows, part=False):
    import sweep._C as _C
    s = _C.Sem3dGlobeForwardInput()
    fill(s, c, _CONSTS + _ATT_CONSTS)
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
    dims(s, c, 3, **_ints(c))
    s.rot_two_omega = c["rot_two_omega"]
    return s


def _backward_struct(c, A, Af, leaves, wav_s, f, gseis, sb):
    """The backward input over the forward struct ``f`` (run again with its tape on):
    the leaves (without the wavelet), the scaled wavelet, the adjoint state and
    the gradient buffers zeroed, the records' cotangents ``gseis`` scaled by ``sb``."""
    import sweep._C as _C
    nt, dev = c["nt"], A.dev
    b = _C.Sem3dGlobeBackwardInput()
    fill(b, c, _CONSTS + _ATT_CONSTS)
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
    dims(b, c, 3, **_ints(c))
    b.rot_two_omega = c["rot_two_omega"]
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
                ocean_rmo, wavelet, c):
        import sweep._C as _C
        leaves = (lam, mu, lam2mu, inv_M, f_inv_M, glx, gly, glz, ifc_rho, att_c, ti_dc,
                  ocean_rmo, wavelet)
        need_bwd = need_backward(c)
        nt = c["nt"]
        A = Alloc(wavelet.device, c["n_global"], nt)
        Af = Alloc(wavelet.device, c["f_n_global"], nt)
        s = _forward_struct(c, A, Af, leaves, 0)
        K = c.get("ckpt") or default_chunk(c)
        names = _state_names(c)
        ckpts = []
        for t in range(0, nt, K):
            if need_bwd:
                ckpts.append(tuple(getattr(s, nm).clone() for nm in names))
            s.t0, s.t1 = t, min(t + K, nt)
            _C.sem3d_globe_forward(check_filled(s))
        nr = c["n_rec"]
        seis = tuple(getattr(s, nm).reshape(nr, nt) for nm in ("seis_x", "seis_y", "seis_z"))
        if need_bwd:
            ctx.save_for_backward(*leaves)
            # the scale of the recompute: the wavefields (R, a stress, is ~mu/lambda
            # larger and follows them)
            nw = len(_SOLID_STATE + _FLUID_STATE)
            amax = max([float(t.abs().max()) for t in seis if t.numel()]
                       + [float(t.abs().max()) for ck in ckpts for t in ck[:nw] if t.numel()]
                       + [0.0])
            ctx.c, ctx.K, ctx.ckpts, ctx.amax = c, K, ckpts, amax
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
        b = _backward_struct(c, A, Af, leaves[:-1], wav_s, f, (gsx, gsy, gsz), sb)
        names = _state_names(c)
        starts = list(range(0, nt, K))
        for t, ck in zip(reversed(starts), reversed(ckpts)):
            for nm, v in zip(names, ck):
                getattr(f, nm).copy_(v).mul_(sa)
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
        return tuple(out) + (None,)


def run_globe_c(eq, stamps, patterns, wavelet, dt, *, ckpt=None):
    """Seismograms ``(sx, sy, sz)``, each ``(nrec, nt)`` fp32, of ``eq`` driven by
    ``patterns · wavelet`` with step ``dt`` -- on the GPU, differentiable (through
    autograd from ``eq``'s own tensors) in the moduli, the masses, ``∇ln ρ``, the
    CMB/ICB densities and the wavelet (with attenuation through ``mu_U`` and the
    memory-variable rates as well; with gravity and rotation as SPECFEM). ``ckpt``: the chunk length (default
    :func:`default_chunk`, which balances the checkpoints against one chunk's tape)."""
    nt = int(wavelet.shape[0])
    c = globe_consts(eq, stamps, patterns, nt, dt)
    c["ckpt"] = ckpt
    f32 = lambda t: t.to(torch.device("cuda"), torch.float32).contiguous().reshape(-1)
    return apply_recorded(_GlobeC, *globe_c_leaves(eq), f32(wavelet), c)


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


class GlobeCParts:
    """``impl='c'`` on the parts of a decomposed Earth (:mod:`~sweep.sem.globe.dd`):
    one struct per part on its device, each step the C entries one phase at a time
    (``dd_phase``: the fluid's force, then the fluid update and the solid's force, then
    the solid update) with the shares of the shared nodes of ``Kf`` and of ``K`` summed
    in between by ``exchange`` (in place); the adjoint the same way, ``rs`` and ``rf``
    summed. A part's pattern is the whole Earth's on its nodes (each copy of a node adds
    the whole source after the sum), its stations its own. Without the sums this is the
    one-device time loop to the bit (the fused entries run the same phases). The chunks
    are the same on every part, and so are the fp32 scales of the backward
    (``reduce_max`` takes a maximum over the ranks)."""

    def __init__(self, eqs, stamps, patterns, nt, dt, devices, exchange, ckpt=None,
                 reduce_max=None):
        self.c = [globe_consts(eq, st, pat, nt, dt, device=d)
                  for eq, st, pat, d in zip(eqs, stamps, patterns, devices)]
        self.devices = [torch.device(d) for d in devices]
        self.nt, self.exchange, self.reduce_max = int(nt), exchange, reduce_max
        K = int(ckpt) if ckpt else max(default_chunk(c) for c in self.c)
        self.K = int(self._max(float(K)))
        self.names = [_state_names(c) for c in self.c]

    def _max(self, x):
        return self.reduce_max(x) if self.reduce_max is not None else x

    def _run(self, S, t0, t1):
        """Steps ``t0 .. t1`` of the parts' forward structs ``S`` (a step's update and the
        next step's fluid force in one call: nothing is summed between them)."""
        import sweep._C as _C
        fwd = _C.sem3d_globe_forward
        kf = [(s.Kf,) for s in S]
        ks = [(s.Kx, s.Ky, s.Kz) for s in S]
        for s in S:
            s.t0, s.t1, s.dd_step, s.dd_phase = t0, t1, t0, 1
            fwd(s)
        for n in range(t0, t1):
            self.exchange.sum_("fluid", kf)
            for s in S:
                s.dd_step, s.dd_phase = n, 2
                fwd(s)
            self.exchange.sum_("solid", ks)
            for s in S:
                s.dd_phase = 4 if n + 1 < t1 else 3
                fwd(s)

    def forward(self, leaves, wavelet, keep):
        """Per part ``(sx, sy, sz)``, each ``(n_rec_part, nt)``; ``leaves`` per part its
        twelve C leaves (detached), ``wavelet`` ``(nt,)``; ``keep``: the checkpoints for
        :meth:`backward`."""
        nt, K = self.nt, self.K
        S = []
        for c, d, lv in zip(self.c, self.devices, leaves):
            A, Af = Alloc(d, c["n_global"], nt), Alloc(d, c["f_n_global"], nt)
            wav = wavelet.to(d, torch.float32).contiguous()
            S.append(check_filled(_forward_struct(c, A, Af, tuple(lv) + (wav,), 0, part=True)))
        ckpts = []
        for t0 in range(0, nt, K):
            if keep:
                ckpts.append([tuple(getattr(s, nm).clone() for nm in nms)
                              for s, nms in zip(S, self.names)])
            self._run(S, t0, min(t0 + K, nt))
        seis = [tuple(getattr(s, nm).reshape(c["n_rec"], nt) for nm in ("seis_x", "seis_y", "seis_z"))
                for s, c in zip(S, self.c)]
        if keep:
            nw = len(_SOLID_STATE + _FLUID_STATE)
            amax = max([float(t.abs().max()) for sp in seis for t in sp if t.numel()]
                       + [float(t.abs().max()) for ck in ckpts for cp in ck for t in cp[:nw]
                          if t.numel()] + [0.0])
            self.saved = (leaves, wavelet, ckpts, self._max(amax))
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
        F, B = [], []
        for c, d, lv, gp in zip(self.c, self.devices, leaves, gseis):
            A, Af = Alloc(d, c["n_global"], nt), Alloc(d, c["f_n_global"], nt)
            wav_s = wavelet.to(d, torch.float32).contiguous() * sa
            f = _forward_struct(c, A, Af, tuple(lv) + (wav_s,), K, part=True)
            f.n_rec = 0                 # the chunks run again only to fill the tape
            F.append(check_filled(f))
            B.append(check_filled(_backward_struct(c, A, Af, tuple(lv), wav_s, f, gp, sb)))
        bwd = _C.sem3d_globe_backward
        rs = [(b.rsx, b.rsy, b.rsz) for b in B]
        rf = [(b.rf,) for b in B]
        starts = list(range(0, nt, K))
        for t, ck in zip(reversed(starts), reversed(ckpts)):
            t1 = min(t + K, nt)
            for f, nms, cp in zip(F, self.names, ck):
                for nm, v in zip(nms, cp):
                    getattr(f, nm).copy_(v).mul_(sa)
            self._run(F, t, t1)
            # a step's adjoint drift and the step before's first phase in one call
            for b in B:
                b.t0, b.t1, b.dd_step, b.dd_phase = t, t1, t1 - 1, 1
                bwd(b)
            for k in range(t1 - 1, t - 1, -1):
                self.exchange.sum_("solid", rs)
                for b in B:
                    b.dd_step, b.dd_phase = k, 2
                    bwd(b)
                self.exchange.sum_("fluid", rf)
                for b in B:
                    b.dd_phase = 4 if k - 1 >= t else 3
                    bwd(b)
        un = 2.0 ** (-(a + bexp))
        grads = [_leaf_grads(b, c, lv, un) for b, c, lv in zip(B, self.c, leaves)]
        dev0 = self.devices[0]
        g_wav = sum(b.grad_wavelet.to(dev0) for b in B) / sb
        return grads, g_wav
