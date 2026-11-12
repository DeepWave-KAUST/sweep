"""``impl='c'`` for :class:`~sweep.sem.globe.solver.GlobeSEM3D`: the CUDA time loop
(``csrc/cuda/equations/sem3d/globe.cu``) behind an autograd Function, checkpointed
in chunks (fp32).

The forward keeps the state at the start of every ``K``-step chunk; the backward
reruns each chunk from its checkpoint with the tape on (``u^n``, ``χ^n`` of its
steps) and runs the adjoint through it, the adjoint state carried from chunk to
chunk -- :mod:`sweep.sem.drivers.vs_chunks`' scheme.

The adjoint is the discrete one of the forward's steps. With ``λ`` / ``φ`` the
adjoints of ``u`` / ``χ``, step ``k`` in reverse takes ``ā_s = Δt² λ^{k+1}``,
``ā_f = Δt² φ^{k+1}``:

    r̄_s = M⁻¹ ā_s;  q̄_p = wn_p·r̄_s[s(p)];  ā_f[f(p)] −= ρ_p q̄_p
    r̄_f = M_f⁻¹ ā_f
    λ^k = 2λ^{k+1} − λ^{k+2} − K_s r̄_s + Cᵀ r̄_f (+ Gᵀ ∂L/∂seis[k−1])
    φ^k = 2φ^{k+1} − φ^{k+2} − K_fᵀ r̄_f

and the gradients ``∂/∂M⁻¹ = ā_s·r_s``, ``∂/∂M_f⁻¹ = ā_f·r_f``, ``∂/∂w[k] = pat·r̄_s``,
``∂/∂ρ_p = −a_f[f(p)] q̄_p``, the moduli by the imaging of ``u^k`` with ``−r̄_s``, and
``∂/∂∇ln ρ = −Σ w|J| χ^k ∇r̄_f``.
"""

from __future__ import annotations

import math

import torch

from ..cdrive import (Alloc, METRIC_NAMES, apply_recorded, check_filled, dims, fill,
                      need_backward, put)

_FMETRIC = ("fxx", "fxy", "fxz", "fex", "fey", "fez", "fgx", "fgy", "fgz")
_CONSTS = (("ibool", "D", "wJ") + METRIC_NAMES + ("pat_x", "pat_y", "pat_z", "rec_G", "rec_W",
           "f_ibool", "f_wJ") + _FMETRIC + ("ifc_s", "ifc_f", "ifc_wnx", "ifc_wny", "ifc_wnz"))
_SOLID_STATE = ("ux", "uy", "uz", "ux_prev", "uy_prev", "uz_prev")
_FLUID_STATE = ("chi", "chi_prev")


def globe_consts(eq, stamps, patterns, nt, dt):
    """The constant tables of the C structs, cast to the CUDA types, from the
    equation, the receiver stamps and the three source patterns."""
    from ..propagator import receiver_gather
    dev = torch.device("cuda")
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
            "n_ifc": c["n_ifc"], "batch": 1}


def _forward_struct(c, A, Af, leaves, tape_rows):
    import sweep._C as _C
    s = _C.Sem3dGlobeForwardInput()
    fill(s, c, _CONSTS)
    (s.lam, s.mu, s.lam2mu, s.inv_M, s.f_inv_M, s.glx, s.gly, s.glz, s.ifc_rho,
     s.wavelet) = leaves
    put(s, _SOLID_STATE + ("Kx", "Ky", "Kz"), A.zeros)
    put(s, _FLUID_STATE + ("Kf", "af"), Af.zeros)
    for nm in ("seis_x", "seis_y", "seis_z"):
        setattr(s, nm, A.zeros(max(c["n_rec"], 0) * c["nt"]))
    if tape_rows:
        s.save_ux, s.save_uy, s.save_uz = (A.zeros(tape_rows * c["n_global"]) for _ in range(3))
        s.save_chi = Af.zeros(tape_rows * c["f_n_global"])
    else:
        put(s, ("save_ux", "save_uy", "save_uz", "save_chi"), A.empty)
    dims(s, c, 3, **_ints(c))
    return s


class _GlobeC(torch.autograd.Function):
    @staticmethod
    def forward(ctx, lam, mu, lam2mu, inv_M, f_inv_M, glx, gly, glz, ifc_rho, wavelet, c):
        import sweep._C as _C
        leaves = (lam, mu, lam2mu, inv_M, f_inv_M, glx, gly, glz, ifc_rho, wavelet)
        need_bwd = need_backward(c)
        nt = c["nt"]
        A = Alloc(wavelet.device, c["n_global"], nt)
        Af = Alloc(wavelet.device, c["f_n_global"], nt)
        s = _forward_struct(c, A, Af, leaves, 0)
        K = c.get("ckpt") or max(1, math.ceil(math.sqrt(2 * nt)))
        ckpts = []
        for t in range(0, nt, K):
            if need_bwd:
                ckpts.append(tuple(getattr(s, nm).clone() for nm in _SOLID_STATE + _FLUID_STATE))
            s.t0, s.t1 = t, min(t + K, nt)
            _C.sem3d_globe_forward(check_filled(s))
        nr = c["n_rec"]
        seis = tuple(getattr(s, nm).reshape(nr, nt) for nm in ("seis_x", "seis_y", "seis_z"))
        if need_bwd:
            ctx.save_for_backward(*leaves)
            amax = max([float(t.abs().max()) for t in seis if t.numel()]
                       + [float(t.abs().max()) for ck in ckpts for t in ck if t.numel()] + [0.0])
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
        b = _C.Sem3dGlobeBackwardInput()
        fill(b, c, _CONSTS)
        (b.lam, b.mu, b.lam2mu, b.inv_M, b.f_inv_M, b.glx, b.gly, b.glz, b.ifc_rho) = leaves[:-1]
        b.wavelet = wav_s
        zero = lambda g: (torch.zeros(c["n_rec"] * nt, device=dev) if g is None
                          else (g.detach().reshape(-1).float() * sb).contiguous())
        b.grad_sx, b.grad_sy, b.grad_sz = zero(gsx), zero(gsy), zero(gsz)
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
        names = _SOLID_STATE + _FLUID_STATE
        starts = list(range(0, nt, K))
        for t, ck in zip(reversed(starts), reversed(ckpts)):
            for nm, v in zip(names, ck):
                getattr(f, nm).copy_(v).mul_(sa)
            f.t0, f.t1 = t, min(t + K, nt)
            _C.sem3d_globe_forward(check_filled(f))
            b.t0, b.t1 = f.t0, f.t1
            _C.sem3d_globe_backward(check_filled(b))
        un = 2.0 ** (-(a + bexp))
        grads = tuple(None if g is None else g * un for g in (
            b.grad_lam, b.grad_mu, b.grad_lam2mu, b.grad_inv_M, b.grad_f_inv_M,
            b.grad_glx if has_gl else None, b.grad_gly if has_gl else None,
            b.grad_glz if has_gl else None, b.grad_ifc_rho)) + (b.grad_wavelet / sb,)
        out = []
        for t, g in zip(leaves, grads):
            out.append(g.reshape(t.shape).to(t.dtype) if (g is not None and t.requires_grad)
                       else None)
        return tuple(out) + (None,)


def run_globe_c(eq, stamps, patterns, wavelet, dt, *, ckpt=None):
    """Seismograms ``(sx, sy, sz)``, each ``(nrec, nt)`` fp32, of ``eq`` driven by
    ``patterns · wavelet`` with step ``dt`` -- on the GPU, differentiable (through
    autograd from ``eq``'s own tensors) in the moduli, the masses, ``∇ln ρ``, the
    CMB/ICB densities and the wavelet. ``ckpt``: the chunk length (default
    ``ceil(sqrt(2 nt))``, which balances the checkpoints against one chunk's tape)."""
    nt = int(wavelet.shape[0])
    c = globe_consts(eq, stamps, patterns, nt, dt)
    c["ckpt"] = ckpt
    dev = torch.device("cuda")
    # contiguous: the kernels index the raw buffers, and a column of grad ln rho
    # is a strided view that .to() hands back as it is when it is float32 already
    f32 = lambda t: t.to(dev, torch.float32).contiguous().reshape(-1)
    E, m = eq.mesh.n_elements, eq.mesh.ngll ** 3
    lam, mu, l2m = (t.to(dev, torch.float32).contiguous().reshape(E, m)
                    for t in (eq._lam, eq.mu, eq._l2m))
    if eq.fluid_mesh is not None:
        f_inv_M = f32(eq._inv_Mf)
        gl = (eq.grad_ln_rho if eq.grad_ln_rho is not None else None)
        glx, gly, glz = ((f32(gl[:, j]) for j in range(3)) if gl is not None
                         else (torch.empty(0, device=dev),) * 3)
        ifc_rho = f32(eq.ifc_rho)
    else:
        f_inv_M = torch.empty(0, device=dev)
        glx = gly = glz = torch.empty(0, device=dev)
        ifc_rho = torch.empty(0, device=dev)
    return apply_recorded(_GlobeC, lam, mu, l2m, f32(eq._inv_M), f_inv_M, glx, gly, glz,
                          ifc_rho, f32(wavelet), c)
