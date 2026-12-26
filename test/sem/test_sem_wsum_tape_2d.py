"""The 2-D acoustic C-PML save-all backward on a w_sum tape.

The save-all backward used to keep five tapes (chi, psi_d, zeta_d; 20 B per
node per step) and, at every reverse step, re-run the forward's assembly on
the taped state -- six memsets and the element kernel -- only to recompute
w_sum^k. Its two consumers were ``combine_f`` (grad_kappa and the chi
adjoint) and ``grad_inv_Mg``, which every driver discards. So w_sum^k and
chi^k are the only forward quantities the backward needs: chi^k because
``grads_T`` images inv_rho from it (that tape stays), w_sum^k because the
forward already has it in a register. The forward now stores it (one more
4 B/node/step tape, four fewer) and the reverse step drops the assembly --
and, under DD, the exchange of the six assembled fields.

What is held here:
1. Row indexing: forward step n writes row n = w_sum^n, and the chi tape's
   own leapfrog identity ties the two together (a wrong row is O(1) wrong).
   The four state tapes are not allocated at all.
2. Given the same w_sum^k, the WTAPE code path computes the identical
   adjoint arithmetic: one reverse step on the live (old-path) struct and on
   a twin carrying that w_sum in its tape row -- every node-kernel output
   bit for bit. grad_inv_Mg is the one deliberate difference.
3. The old recompute and the tape give the same bits once the order of the
   assembly's additions is fixed (atomicAdd leaves it free, and fp32 addition
   is not associative); so does a second run of either, and of boundary
   saving. In the order the GPU happens to take, two runs differ by that
   order alone. Its floor on this fixture (nt=120, px 1 and 2 and the fused
   entries, 324 runs of the two paths, 180 of them in 30 fresh processes; the
   largest relative difference of two runs):
       record 6.2e-6    d_vp 1.1e-5    d_wav 8.3e-6    1-cos(d_vp) 1.8e-11
   The runs fall into a few clusters, so a handful of samples sees far less
   than this (three gave 4.8e-7 for the record, and a bar of 5e-6 that up to
   half of the pairs exceed). The bars are one decade above the floor. One
   wrong row of the w_sum tape moves d_vp by 4e-3 .. 3e-2 and its 1-cos by
   3e-6 .. 8e-5, far outside them.
   These numbers are the full tape's. Boundary saving's d_vp differs from it
   by 7e-3 here, and by up to 6e-3 between its own runs: nt=120 cuts the
   record before the first arrival, the field at the receivers is 4e-6 of the
   field at the source, and the march back in time carries the rounding of
   the large one into the small one. It is rounding and not the method: 4e-5
   at nt=300, 9e-6 (the full tape's own floor) at nt=600, and 8e-10 at nt=120
   in an fp64 transcription of the kernels.
4. DD: the backward does one exchange per reverse step instead of two.
5. Boundary saving is untouched: it still takes rings and no w_sum tape.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

import sweep.sem as S
import sweep.sem.prop_c as PC
import sweep.sem.dd as DD
from sweep.sem.cdrive import apply_recorded
from sweep.propagator import BoundarySaving, Full
from sweep.sem.drivers.acoustic2d import _AC2D_STATE_TAPES
from sweep.sem.equations import AcousticPotentialSEM2D

try:
    import sweep._C as _C
    # CUDA first: on a CPU-only box the probe would load (or build) the host core.
    _HAS_C = torch.cuda.is_available() and hasattr(_C, "sem2d_acoustic_cpml_dd_bwd_mid")
except Exception:                                   # pragma: no cover
    _HAS_C = False

needs_c = pytest.mark.skipif(not (torch.cuda.is_available() and _HAS_C),
                             reason="needs CUDA + the compiled sweep._C SEM binding")

NO, DH, DT, F0 = 4, 25.0, 5e-4, 8.0
NZ, NX = 25, 49                      # 6 x 12 elements
STATE_TAPES = _AC2D_STATE_TAPES[1:]  # the four psi/zeta tapes


def _prop(nt=60, abcn=3 * NO, memory=None):
    # Full() by name: a PropSEM's own default is boundary saving, which has no
    # w_sum tape, and only pytest's conftest turns memory=None into the full tape
    memory = Full() if memory is None else memory
    return S.PropSEM(AcousticPotentialSEM2D, shape=(NZ, NX), dh=DH, dt=DT,
                     nt=nt, n_order=NO, free_surface=("top",),
                     abcn=abcn, f_dominant=F0, dev="cuda", impl="c",
                     memory=memory)


def _vp(grad=False):
    torch.manual_seed(0)
    v = (2000.0 + 300.0 * torch.rand(NZ, NX)).cuda()
    return v.requires_grad_(True) if grad else v


def _wav(nt):
    t = np.arange(nt) * DT
    a = (np.pi * F0 * (t - 1.2 / F0)) ** 2
    return torch.tensor(((1 - 2 * a) * np.exp(-a)).astype(np.float32), device="cuda")


def _geometry(prop, vp):
    eq, _ = prop._resolve_model_batch([vp.detach()])
    nxg = eq.mesh.nex * NO + 1
    src = 2 * NO * nxg + 5 * NO + 1
    rec = (torch.arange(3, nxg - 3, 4) + nxg).cuda()
    return src, rec


def _rel(a, b):
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-30))


def _gap(a, b):
    x, y = a.double().reshape(-1), b.double().reshape(-1)
    return abs(1.0 - float(x @ y / (x.norm() * y.norm())))


def _run(prop, vp, wav, src, rec, wtape, px=1):
    old = PC._WSUM_TAPE_2D
    PC._WSUM_TAPE_2D = wtape
    try:
        return DD.SEMModelParallel(prop, DD.StripTopology(px))(
            wav, src, rec, [vp])
    finally:
        PC._WSUM_TAPE_2D = old


# --------------------------------------------------------------------------- #
# 1. what the forward stores: row n = w_sum^n, and only two tapes
# --------------------------------------------------------------------------- #
@needs_c
def test_the_tape_rows_satisfy_the_forwards_leapfrog_and_replace_four_tapes():
    """chi^{n+1} = 2 chi^n - chi^{n-1} + dt2 (kappa w_sum^n + invM pat wav[n])
    is the forward step itself, so with save_chi[n] = chi^{n+1} and
    save_w_sum[n] = w_sum^n it must hold ROW BY ROW. A row-index slip is
    O(1) wrong, far outside the fp32 rounding this is compared to."""
    nt = 60
    p = _prop(nt)
    vp = _vp(grad=True)
    src, rec = _geometry(p, vp)
    got = {}
    real = DD._SEMAcousticCpmlDDC.forward

    def spy(ctx, *a):
        out = real(ctx, *a)
        got["carry"] = ctx.carry[0]
        got["c"] = ctx.parts[0].c
        return out

    DD._SEMAcousticCpmlDDC.forward = staticmethod(spy)
    try:
        _run(p, vp, _wav(nt), src, rec, True).pow(2).sum().backward()
    finally:
        DD._SEMAcousticCpmlDDC.forward = staticmethod(real)

    cr, c = got["carry"], got["c"]
    for nm in STATE_TAPES:
        assert cr[nm].numel() == 0, f"{nm} allocated under the w_sum tape"
    chi, ws = cr["save_wavefield"], cr["save_w_sum"]
    assert tuple(ws.shape) == (nt, c["n_global"])
    eq, _ = p._resolve_model_batch([vp.detach()])
    kappa = eq.kappa_node.to("cuda", torch.float32)
    inv_M = eq._inv_M.to("cuda", torch.float32)
    pat = c["src_pattern"]
    wav = _wav(nt)
    dt2 = float(DT) ** 2
    keep = torch.ones(c["n_global"], dtype=torch.bool, device="cuda")
    keep[c["dirichlet_idx"]] = False          # chi is re-zeroed there
    n = torch.arange(2, nt, device="cuda")
    want = (2.0 * chi[n - 1] - chi[n - 2]
            + dt2 * (kappa * ws[n] + inv_M * pat * wav[n][:, None]))
    err = (want[:, keep] - chi[n][:, keep]).abs().max()
    scale = chi[n][:, keep].abs().max()
    assert float(err / scale) < 1e-5, f"leapfrog residual {float(err / scale):.2e}"
    assert float(ws.abs().max()) > 0, "the tape never rang"


# --------------------------------------------------------------------------- #
# 2. twin check: the same w_sum^k, two code paths, the same bits
# --------------------------------------------------------------------------- #
MID_OUT = ("gbx", "gbz", "gbkx", "gbkz", "gbax", "gbaz")
CARRIES_N = ("lpsi_x_n", "lpsi_z_n", "lzeta_x_n", "lzeta_z_n")
END_OUT = ("gchi_k", "grad_kappa", "grad_inv_M") + CARRIES_N


def _fields(b):
    return [n for n in dir(b) if not n.startswith("_") and not callable(getattr(b, n))]


def _clone(b):
    nb = _C.SemAcousticCpmlBackwardInput()
    for n in _fields(b):
        v = getattr(b, n)
        setattr(nb, n, v.clone() if torch.is_tensor(v) else v)
    return nb


def _bits(a, b):
    """(value differences, signed-zero-only differences)."""
    da = a.view(torch.int32) != b.view(torch.int32)
    eq = a == b
    return int((da & ~eq).sum()), int((da & eq).sum())


def _twin(nt=24, k_at=None):
    """The old path (recompute, five tapes) drives; at reverse step K a twin
    of the pre-mid struct gets the old path's freshly recomputed w_sum^K as
    its tape row and runs the WTAPE path. Same w_sum, same inputs -> same
    bits."""
    p = _prop(nt)
    vp = _vp(grad=True)
    src, rec = _geometry(p, vp)
    K = nt // 2 if k_at is None else k_at
    got = {}
    real_mid, real_end = (_C.sem2d_acoustic_cpml_dd_bwd_mid,
                          _C.sem2d_acoustic_cpml_dd_bwd_end)

    def spy_mid(b, k):
        if k != K:
            return real_mid(b, k)
        assert b.save_w_sum.numel() == 0, "the driver must be on the old path here"
        t = _clone(b)                                  # pre-mid state
        real_mid(b, k)                                 # old: recompute + adjoint
        torch.cuda.synchronize()
        tape = torch.zeros(int(b.nt), int(b.n_global), dtype=torch.float32,
                           device="cuda")
        tape[k] = b.w_sum                              # the twin's tape row
        t.save_w_sum = tape
        real_mid(t, k)                                 # WTAPE: adjoint algebra only
        torch.cuda.synchronize()
        got["mid"] = {nm: _bits(getattr(b, nm), getattr(t, nm)) for nm in MID_OUT}
        got["gInvMg"] = (b.grad_inv_Mg.clone(), t.grad_inv_Mg.clone())
        for nm in ("lchi_G", "lapx", "lapz"):          # grads_T atomics: same bits in
            getattr(t, nm).copy_(getattr(b, nm))
        got["twin"] = t
        return None

    def spy_end(b, k):
        if k != K:
            return real_end(b, k)
        t = got["twin"]
        real_end(b, k)
        real_end(t, k)
        torch.cuda.synchronize()
        got["end"] = {nm: _bits(getattr(b, nm), getattr(t, nm)) for nm in END_OUT}
        return None

    _C.sem2d_acoustic_cpml_dd_bwd_mid = spy_mid
    _C.sem2d_acoustic_cpml_dd_bwd_end = spy_end
    try:
        _run(p, vp, _wav(nt), src, rec, False).pow(2).sum().backward()
    finally:
        _C.sem2d_acoustic_cpml_dd_bwd_mid = real_mid
        _C.sem2d_acoustic_cpml_dd_bwd_end = real_end
    assert "mid" in got and "end" in got
    return got


@needs_c
@pytest.mark.parametrize("k_at", [None, 3], ids=["mid-time", "late-reverse"])
def test_wtape_path_is_bitwise_given_the_same_w_sum(k_at):
    got = _twin(k_at=k_at)
    bad = {nm: v for nm, v in {**got["mid"], **got["end"]}.items() if v[0]}
    assert not bad, f"value differences: {bad}"
    signed = {nm: v[1] for nm, v in {**got["mid"], **got["end"]}.items() if v[1]}
    assert not signed, f"signed-zero differences (unexpected in 2-D): {signed}"
    # the one deliberate difference: grad_inv_Mg needs the assembly, so the
    # tape path never accumulates it (every driver discards the value)
    old_g, new_g = got["gInvMg"]
    assert float((old_g - new_g).abs().max()) > 0, \
        "grad_inv_Mg unchanged: the WTAPE instantiation still accumulated it"


# --------------------------------------------------------------------------- #
# 3. the two paths' gradients agree to the assembly's floor
# --------------------------------------------------------------------------- #
def _rows_cols(ibool, n_elements, ngll):
    """The row and the column of every element, from its first node."""
    ib = ibool.reshape(int(n_elements), -1).long()
    nxg = int(ib[0, int(ngll)] - ib[0, 0])                 # nodes per row
    return ib[:, 0] // nxg // NO, ib[:, 0] % nxg // NO


def _grad(wtape, px=1, nt=120, fused=False, memory=None, checker=False):
    p = _prop(nt, memory=memory)
    vp = _vp(grad=True)
    src, rec = _geometry(p, vp)
    wav = _wav(nt).requires_grad_(True)
    if fused:
        old = PC._WSUM_TAPE_2D
        PC._WSUM_TAPE_2D = wtape
        try:
            eq, _ = p._resolve_model_batch([vp])
            pattern = torch.zeros(eq.mesh.n_global, dtype=torch.float32,
                                  device=eq.mesh.ibool.device)
            pattern[int(src)] = 1.0
            parts, mats = DD.SEMModelParallel(p, DD.StripTopology(1))._parts(
                eq, pattern, rec)
            c = dict(parts[0].c)
            c["bs"], c["bs_kind"] = False, 0
            if checker:                    # every other element, as on a chessboard
                ez, ex = _rows_cols(c["ibool"], c["n_elements"], c["ngll"])
                c["mask_e"] = c["mask_e"] * ((ez + ex) % 2 == 0)
            out = apply_recorded(PC._SEMAcousticCpmlC, mats[0], mats[1], mats[2], wav, c)
        finally:
            PC._WSUM_TAPE_2D = old
    else:
        out = _run(p, vp, wav, src, rec, wtape, px=px)
    out.pow(2).sum().backward()
    return out.detach(), vp.grad.clone(), wav.grad.clone()


def _agree(s0, s1, g0, g1, w0, w1):
    """The bars are the pooled floor of this fixture, one decade up (see the
    module docstring): in a free order the assembly has no bitwise criterion,
    and the tape moves the result no more than re-running the same code does."""
    assert _rel(s1, s0) < 6e-5, f"record rel {_rel(s1, s0):.2e}"
    assert _gap(g0, g1) < 2e-10, f"d_vp 1-cos {_gap(g0, g1):.2e}"
    assert _rel(g1, g0) < 1e-4, f"d_vp rel {_rel(g1, g0):.2e}"
    assert _rel(w1, w0) < 8e-5, f"d_wav rel {_rel(w1, w0):.2e}"


@needs_c
@pytest.mark.parametrize("px", [1, 2])
def test_dd_gradient_matches_the_recompute_path(px):
    s0, g0, w0 = _grad(False, px=px)
    s1, g1, w1 = _grad(True, px=px)
    _agree(s0, s1, g0, g1, w0, w1)


@needs_c
def test_fused_gradient_matches_the_recompute_path():
    s0, g0, w0 = _grad(False, fused=True)
    s1, g1, w1 = _grad(True, fused=True)
    _agree(s0, s1, g0, g1, w0, w1)


# --------------------------------------------------------------------------- #
# 3b. the order of the assembly's additions is the ONLY thing that varies
# --------------------------------------------------------------------------- #
G6, L3 = ("gx", "gz", "kx", "kz", "gax", "gaz"), ("lchi_G", "lapx", "lapz")


def _by_colour(b, call, fields, restore=()):
    """Run the element kernel of ``call`` four times, on one colour of elements at
    a time (the others masked to zero), and add the four assemblies in a fixed
    order: elements of a colour share no node, so nothing is left to the order in
    which atomicAdd lands. ``restore``: what ``call`` adds to besides."""
    ib = b.ibool.reshape(int(b.n_elements), -1).long()
    ez, ex = _rows_cols(b.ibool, b.n_elements, b.ngll)
    colour = 2 * (ez % 2) + ex % 2
    mask, kept = b.mask_e, [getattr(b, nm).clone() for nm in restore]
    total = None
    for c in range(4):
        one = ib[colour == c].reshape(-1)
        assert one.unique().numel() == one.numel(), "two elements of a colour share a node"
        for nm, v in zip(restore, kept):
            getattr(b, nm).copy_(v)
        b.mask_e = mask * (colour == c)
        call()
        part = [getattr(b, nm).clone() for nm in fields]
        total = part if total is None else [x + y for x, y in zip(total, part)]
    for nm, v in zip(fields, total):
        getattr(b, nm).copy_(v)
    b.mask_e = mask


@pytest.fixture
def deterministic_torch():
    """torch's own scatters in a fixed order; torch.empty comes filled with NaN."""
    old = (torch.are_deterministic_algorithms_enabled(),
           torch.is_deterministic_algorithms_warn_only_enabled())
    torch.use_deterministic_algorithms(True, warn_only=True)
    yield
    torch.use_deterministic_algorithms(old[0], warn_only=old[1])


@pytest.fixture
def ordered_assembly(monkeypatch, deterministic_torch):
    """Every assembly of the stepped entries in a fixed order."""
    grads, pre, mid = (_C.sem2d_acoustic_cpml_dd_grads, _C.sem2d_acoustic_cpml_dd_bwd_pre,
                       _C.sem2d_acoustic_cpml_dd_bwd_mid)

    def bwd_pre(b, k):
        if k < 1 or (not b.bs and b.save_w_sum.numel()):
            return pre(b, k)                               # no assembly here
        _by_colour(b, lambda: pre(b, k), G6, restore=("gA",))

    monkeypatch.setattr(_C, "sem2d_acoustic_cpml_dd_grads",
                        lambda s: _by_colour(s, lambda: grads(s), G6))
    monkeypatch.setattr(_C, "sem2d_acoustic_cpml_dd_bwd_pre", bwd_pre)
    monkeypatch.setattr(_C, "sem2d_acoustic_cpml_dd_bwd_mid", lambda b, k: (
        _by_colour(b, lambda: mid(b, k), L3) if k >= 1 else mid(b, k)))


def _same_bits(*runs):
    """Every run gives the same bits, with NaN left in the memory it reuses."""
    out = []
    for run in runs:
        stale = [torch.full((m,), float("nan"), device="cuda")
                 for m in (3_000, 20_000, 400_000, 3_000_000)]
        del stale                                          # back to torch's cache
        out.append(run())
    for i, r in enumerate(out[1:], 1):
        for nm, a, b in zip(("record", "d_vp", "d_wav"), out[0], r):
            assert torch.isfinite(b).all(), f"{nm} of run {i} is not finite"
            assert torch.equal(a, b), f"{nm} of run {i}: rel {_rel(b, a):.2e}"
    return out[0]


@needs_c
def test_the_two_paths_agree_bit_for_bit_in_a_fixed_assembly_order(ordered_assembly):
    """With the order of the additions fixed, the recompute and the tape give the
    same bits, and so does a second run of either: nothing but that order moves
    the result. A race between kernels, a read of memory nobody wrote, or a tape
    row wrong by one bit would show here."""
    old, new = (lambda: _grad(False)), (lambda: _grad(True))
    _same_bits(old, new, old, new)


@needs_c
def test_boundary_saving_is_bitwise_reproducible_in_a_fixed_assembly_order(ordered_assembly):
    _same_bits(*[lambda: _grad(True, memory=BoundarySaving())] * 3)


@needs_c
def test_the_fused_two_paths_agree_bit_for_bit_on_a_chessboard(deterministic_torch):
    """The same for the fused entries, whose assembly cannot be split from
    outside: with every other element masked, as on a chessboard, a node gets at
    most two non-zero additions, and a + b == b + a. The wave still crosses the
    model, from corner to corner."""
    old, new = (lambda: _grad(False, fused=True, checker=True)), \
               (lambda: _grad(True, fused=True, checker=True))
    _, g, _ = _same_bits(old, new, old, new)
    share = float((g != 0).float().mean())                 # one element alone: 0.02
    assert share > 0.3, f"the wave reached only {share:.2f} of the model"


# --------------------------------------------------------------------------- #
# 4. DD: one exchange per reverse step instead of two
# --------------------------------------------------------------------------- #
@needs_c
@pytest.mark.parametrize("wtape", [False, True], ids=["recompute", "tape"])
def test_dd_backward_exchange_count(wtape):
    nt = 30
    p = _prop(nt)
    vp = _vp(grad=True)
    src, rec = _geometry(p, vp)
    seen = {"n": 0}
    real = DD._DDExchange.block

    def spy(self, parents):
        seen["n"] += 1
        return real(self, parents)

    DD._DDExchange.block = spy
    try:
        out = _run(p, vp, _wav(nt), src, rec, wtape, px=2)
        seen["fwd"] = seen["n"]
        out.pow(2).sum().backward()
    finally:
        DD._DDExchange.block = real
    bwd = seen["n"] - seen["fwd"]
    assert seen["fwd"] == nt, f"forward exchanges {seen['fwd']} != {nt}"
    want = (nt - 1) if wtape else 2 * (nt - 1)
    assert bwd == want, f"backward exchanges {bwd} != {want}"


# --------------------------------------------------------------------------- #
# 5. boundary saving is untouched
# --------------------------------------------------------------------------- #
@needs_c
def test_boundary_saving_takes_no_w_sum_tape():
    """The reverse march rebuilds w_sum^k on the fly to step chi back, so bs
    keeps the recompute; the tape must not be allocated there."""
    nt = 40
    p = _prop(nt, memory=BoundarySaving())
    vp = _vp(grad=True)
    src, rec = _geometry(p, vp)
    got = {}
    real = DD._SEMAcousticCpmlDDC.forward

    def spy(ctx, *a):
        out = real(ctx, *a)
        got["carry"] = ctx.carry[0]
        got["wtape"] = ctx.wtape
        return out

    DD._SEMAcousticCpmlDDC.forward = staticmethod(spy)
    try:
        _run(p, vp, _wav(nt), src, rec, True, px=2).pow(2).sum().backward()
    finally:
        DD._SEMAcousticCpmlDDC.forward = staticmethod(real)
    assert got["wtape"] is False
    cr = got["carry"]
    assert cr["save_w_sum"].numel() == 0, "boundary saving allocated a w_sum tape"
    assert cr["band_chi"].numel() > 0, "the ring is gone"


# --------------------------------------------------------------------------- #
# 6. decisive: under the tape the reverse step never READS the assembly
# --------------------------------------------------------------------------- #
@needs_c
def test_tape_backward_never_reads_the_assembled_fields():
    """NaN-poison the six assembled fields before every reverse step: NaN
    propagates unconditionally, so a finite gradient is proof that the tape
    path read none of them. They are also never written, which is why
    grad_inv_Mg -- the assembly's only other consumer -- stays zero. The
    w_sum scratch is NOT poisoned: at k == 0 the combine legitimately reads
    the zeros bwd_pre memsets there (row 0 is never taped, w_sum^0 == 0)."""
    nt = 30
    p = _prop(nt)
    vp = _vp(grad=True)
    src, rec = _geometry(p, vp)
    seen = {}
    real_pre = _C.sem2d_acoustic_cpml_dd_bwd_pre

    def spy(b, k):
        out = real_pre(b, k)
        for nm in ("gx", "gz", "kx", "kz", "gax", "gaz"):
            getattr(b, nm).fill_(float("nan"))
        seen["gInvMg"] = b.grad_inv_Mg
        return out

    _C.sem2d_acoustic_cpml_dd_bwd_pre = spy
    try:
        _run(p, vp, _wav(nt), src, rec, True).pow(2).sum().backward()
    finally:
        _C.sem2d_acoustic_cpml_dd_bwd_pre = real_pre
    assert torch.isfinite(vp.grad).all(), "the tape backward read a poisoned field"
    assert float(vp.grad.abs().max()) > 0, "the gradient is trivially zero"
    assert float(seen["gInvMg"].abs().max()) == 0.0, \
        "grad_inv_Mg was accumulated: the assembly is still being used"
