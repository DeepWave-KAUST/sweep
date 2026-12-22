"""Quantised boundary-saving ring on the CUDA path
(``BoundarySaving(storage_dtype=...)``).

The ring is ``O(nt * nband)`` and is the dominant boundary-saving allocation, so
storing it as bf16 or int8 is the main memory lever after rim mode. int8 uses
per-(step, field) symmetric quantisation with an fp32 amax table, mirroring the
eager implementation in ``sweep.sem.boundary_saving``.

On the paths that pin the C-PML update to the ring -- the 2-D acoustic potential
and the 3-D acoustic equation, single domain and DD, and the fluid of the coupled
path -- a bf16 / int8 ring keeps its nodes on the model in fp32 beside it and
writes them over the restored ring (``boundary_saving.ring_exact_positions``):
the model's edge line in rim mode, its outermost element layer in full mode.
There the reverse march writes the ring over the model and the kappa gradient
reads the pinned update, whose target is the ring's second time difference; the
ring's other nodes do not reach the vp gradient. With the copy, a quantised ring
gives the vp gradient of an fp32 ring to rounding.

Which assertion does what:

* ``test_quantised_ring_sits_on_the_fp32_ring_floor`` and the float64 test:
  the copy is there, on impl='c' and on eager.
* ``test_without_the_exact_copy_c_and_eager_quantise_alike``: the copy switched
  off (``boundary_saving._EXACT_EDGE``), the ring moves the gradient again, and
  it has to move impl='c''s as far as eager's. With the copy on, the vp gradient
  no longer reads the quantised values, so this is the one check here that a
  wrong int8 scale factor, a truncating bf16 store or an ignored ``band_kind``
  fails.
* ``test_quantised_ring_actually_shrinks_the_allocation``: ignoring the request
  cannot make the memory go down; the copy's own bytes are in the account.

Configuration is the discriminating one from test_sem_bs_rim (4-sided C-PML,
off-centre source, 1500/4500 contrast); dt comes from the smallest GLL spacing.
Gradients are compared by their relative L2 error over the whole model.
"""
from __future__ import annotations

import functools
import gc

import numpy as np
import pytest
import torch

import sweep.sem.boundary_saving as bsm
from sweep.propagator import BoundarySaving, EagerOptions
from sweep.sem import PropSEM
from sweep.sem.equations.acoustic_potential2d import AcousticPotentialSEM2D
from sweep.sem.prop_c import sem_c_available

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and sem_c_available()),
    reason="needs CUDA + compiled sweep._C SEM binding")

NZ, NX, DH, F0, ABCN, N_ORDER = 49, 65, 20.0, 8.0, 6, 4
NT, VP_LO, VP_HI, SRC_X_FRAC = 900, 1500.0, 4500.0, 0.15
DT = 0.30 * (0.172 * N_ORDER * DH) / VP_HI
STORES = {"bf16": torch.bfloat16, "int8": torch.int8}


def _bs(store):
    """Boundary saving with its ring stored as ``store`` (None: fp32)."""
    return BoundarySaving(storage_dtype={None: "fp32", torch.bfloat16: "bf16",
                                         torch.int8: "int8"}.get(store, store))


def _vp():
    z, x = np.arange(NZ)[:, None], np.arange(NX)[None, :]
    return (VP_LO + (VP_HI - VP_LO) * z / (NZ - 1)
            + 0.08 * (VP_HI - VP_LO) * np.sin(x / 9.0)).astype(np.float32)


def _wav(dtype=torch.float32):
    t = np.arange(NT, dtype=np.float64) * DT
    a = (np.pi * F0 * (t - 1.5 / F0)) ** 2
    return torch.tensor((1 - 2 * a) * np.exp(-a), dtype=dtype, device="cuda")


def _eager_kw(impl):
    """Eager runs uncompiled: the float64 reference, and the same code in float32."""
    return {"eager_options": EagerOptions(use_compile=False)} if impl == "eager" else {}


def _run(impl, memory, mode, store, backward=True, dtype=torch.float32):
    # receiver_type=["p"]: the pressure, the FWI record. Under PropSEM's
    # pressure-source convention chi is the pressure's double time integral,
    # a near-DC tail whose gradient is not what these gates measure.
    p = PropSEM(AcousticPotentialSEM2D, shape=(NZ, NX), dh=DH, dt=DT, nt=NT,
                n_order=N_ORDER, free_surface=False,
                abcn=ABCN * N_ORDER, f_dominant=F0, dev="cuda",
                dtype=dtype, impl=impl,
                memory=None if memory is None else _bs(store),
                bs_band_mode=mode, receiver_type=["p"], **_eager_kw(impl))
    src = np.array([[int(SRC_X_FRAC * NX), 4]], dtype=np.int64)
    rix = np.arange(3, NX - 3, 2)
    rec = np.stack([rix, np.full_like(rix, 4)], -1)[None]
    vp = torch.tensor(_vp(), device="cuda").to(dtype).requires_grad_(True)
    s = p(_wav(dtype), src, rec, models=[vp])
    assert torch.isfinite(s).all(), "forward diverged (check the GLL CFL)"
    if not backward:
        del p, s
        return None
    (s.double() ** 2).sum().backward()
    g = vp.grad.detach().cpu().numpy().astype(np.float64)
    del p, vp, s
    gc.collect()
    torch.cuda.empty_cache()
    return g


@functools.lru_cache(maxsize=None)
def _grad(impl, store=None, mode="full", *, dtype=torch.float32, edge=True):
    """The vp gradient of one run, cached (the tests share their references).

    ``store``: None for the save-all tape, else the ring's storage dtype.
    ``edge=False`` runs without the exact copy of the ring's model nodes."""
    old, bsm._EXACT_EDGE = bsm._EXACT_EDGE, edge
    try:
        g = _run(impl, None if store is None else "boundary", mode,
                 STORES.get(store, store), dtype=dtype)
    finally:
        bsm._EXACT_EDGE = old
    g.setflags(write=False)
    return g


def _rel(a, b):
    """Relative L2 error of ``a`` against the reference ``b`` over the whole model.

    Nothing is cropped: the source and the receivers are 4 rows below the top edge,
    where the gradient is, and the model's edge is where the band meets it."""
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


# The vp gradient's relative L2 error over the whole model, measured on this
# configuration (A100; RTX 6000 Ada in brackets):
#
#   impl='c' (float32) against its own save-all tape: an fp32 ring 3.0e-06 (full)
#   and 3.9e-06 (rim) [3.0e-06, 5.1e-06], bf16 and int8 rings 2.5e-06 to 4.4e-06
#   [4.3e-06 to 5.4e-06] -- the fp32 ring's floor (two save-all runs differ by
#   2.4e-06 [4.5e-06], two fp32-ring runs by up to 7.0e-06 [4.9e-06]). RING_TOL is
#   about 5.5x the largest.
#   eager float64 against its own save-all tape: every ring <= 1.3e-14 [1.7e-14].
#   The copy off: the ring moves eager float64's gradient by 1.6e-04 (bf16, rim) to
#   1.5e-03 (int8, full), 5x RING_TOL and more, and impl='c''s by as much,
#   |e_c / e_eager - 1| <= 1.0% [2.6%] (without the copy a ring bug moved that
#   ratio far more: an int8 scale 0.1% off to 0.88, bf16 truncated instead of
#   rounded to 12, an ignored band_kind to 0.99).
RING_TOL = 3e-5
E64_TOL = 1e-12
XIMPL_TOL = 0.16
QUANT_LEAST = {"bf16": 5e-5, "int8": 3e-4}


@pytest.mark.parametrize("name", list(STORES))
@pytest.mark.parametrize("mode", ["full", "rim"])
def test_quantised_ring_sits_on_the_fp32_ring_floor(name, mode):
    r = _rel(_grad("c", name, mode), _grad("c"))
    assert r <= RING_TOL, f"{mode}/{name}: rel {r:.2e} against the save-all tape"


@pytest.mark.parametrize("name", list(STORES))
@pytest.mark.parametrize("mode", ["full", "rim"])
def test_eager_float64_quantised_ring_is_exact(name, mode):
    r = _rel(_grad("eager", name, mode, dtype=torch.float64),
             _grad("eager", dtype=torch.float64))
    assert r <= E64_TOL, f"{mode}/{name}: rel {r:.2e} against the save-all tape"


@pytest.mark.parametrize("name", list(STORES))
@pytest.mark.parametrize("mode", ["full", "rim"])
def test_without_the_exact_copy_c_and_eager_quantise_alike(name, mode):
    """The quantisation itself, the exact copy switched off.

    Without the copy the ring moves the gradient again; that it does (eager float64
    at least QUANT_LEAST) shows the ring really is quantised, and that it moves
    impl='c''s as far as eager's shows the two quantise alike. The quantised
    gradients are not compared with each other: given the same quantised ring the
    two backwards move the gradient equally far but not onto the same grid points
    (measured 2026-12-12, before the exact copy: away from the model's edge 18-21%
    of c's move lands elsewhere than eager float64's)."""
    ee = _rel(_grad("eager", name, mode, dtype=torch.float64, edge=False),
              _grad("eager", dtype=torch.float64))
    ec = _rel(_grad("c", name, mode, edge=False), _grad("c"))
    assert ee >= QUANT_LEAST[name], (
        f"{mode}/{name}: without the exact copy the ring moves eager's gradient by "
        f"{ee:.2e} only -- is it quantised at all?")
    dev = abs(ec / ee - 1)
    assert dev <= XIMPL_TOL, (
        f"{mode}/{name}: the ring moves c's gradient by {ec:.3e}, eager float64's by "
        f"{ee:.3e} ({dev:.2%} apart)")


def _ring_account(eq, nt):
    """``(ring bytes in fp32, bytes of the exact copy)``: chi (u in 3-D) on the band,
    one slot per node and step (the C-PML memories are not ringed), and the band's
    nodes on the model kept in fp32 beside a bf16 / int8 ring."""
    from sweep.sem.boundary_saving import cpml_node_masks, model_nodes
    band = cpml_node_masks(eq)[1]
    n_edge = int(model_nodes(eq).to(band.device)[band].sum())
    return nt * int(band.numel()) * 4, nt * n_edge * 4


@pytest.mark.parametrize("name,itemsize", [("bf16", 2), ("int8", 1)])
def test_quantised_ring_actually_shrinks_the_allocation(name, itemsize):
    """The assertion that a silently-ignored band_kind cannot pass.

    Judged on the SAVING, not on the peak ratio: the peak also carries ~22 MB of
    fixed state that has nothing to do with the ring, which drags a 4x ring
    reduction down to a 2.9x peak reduction and would make a ratio bound either
    meaningless or wrong. The exact copy of the ring's model nodes is paid out of
    the saving. Measured: 0.93 (bf16) and 0.96 (int8) of the ring's own account
    less the copy (fp32 ring 31.7 MB, copy 3.7 MB), a fixed ~0.8 MB short of it;
    hence 20% slack.
    """
    p = PropSEM(AcousticPotentialSEM2D, shape=(NZ, NX), dh=DH, dt=DT, nt=NT,
                n_order=N_ORDER, free_surface=False,
                abcn=ABCN * N_ORDER, f_dominant=F0, dev="cuda",
                dtype=torch.float32, impl="c")
    eq = p._build_eq(torch.tensor(_vp(), device="cuda"))
    ring_fp32, edge = _ring_account(eq, NT)
    del p, eq
    want = 0.8 * (ring_fp32 * (1 - itemsize / 4) - edge)   # 20% slack

    peaks = {}
    for tag, store in (("fp32", None), (name, STORES[name])):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        _run("c", "boundary", "full", store, backward=False)
        peaks[tag] = torch.cuda.max_memory_allocated()
        gc.collect()
        torch.cuda.empty_cache()
    saved = peaks["fp32"] - peaks[name]
    assert saved >= want, (
        f"{name} saved {saved/1e6:.2f} MB of the {ring_fp32/1e6:.2f} MB ring, "
        f"{edge/1e6:.2f} MB of it kept exact (peaks {peaks['fp32']/1e6:.1f} -> "
        f"{peaks[name]/1e6:.1f} MB); expected >= {want/1e6:.2f} MB")


def test_every_boundary_saving_path_honours_the_store_dtype():
    """The inverse of the test that used to live here.

    For three releases this slot held "the one path that still refuses" --
    3-D acoustic, then 2-D elastic, then coupled fluid-solid -- because the
    failure mode being guarded was a path SILENTLY storing fp32 while
    reporting success. Every SEM boundary-saving path takes the flag now, so
    the guard flips: ask each of them for int8 and assert the ring really is
    int8. A path that regrows the silent-fp32 behaviour fails here. The paths
    that pin the C-PML update to the ring also carry the exact fp32 copy of its
    model nodes, one row per step, holding the values the int8 ring rounds;
    the elastic path does not pin, and carries none.
    """
    import sweep.sem as S
    from sweep.sem.dd import (SEMModelParallel, StripTopology,
                              _SEMAcousticCpmlDDC, _SEMAcoustic3DCpmlDDC,
                              _SEMElasticCpmlDDC, _SEMFluidSolidDDC)
    from sweep.sem.equations import (AcousticElasticSEM2D,
                                     AcousticPotentialSEM2D, AcousticSEM3D,
                                     ElasticSEM2DDeformed)
    no, dh, dt, nt, f0 = 4, 25.0, 1.0e-3, 24, 6.0

    def grids(eq, shape, **kw):
        prop = S.PropSEM(eq, shape=shape, dh=dh, dt=dt, nt=nt, n_order=no,
                         abcn=2 * no, f_dominant=f0, dev="cuda", impl="c",
                         memory=BoundarySaving(storage_dtype="int8"), **kw)
        return prop

    def carried(fn, prop, models, src, rec):
        """Run one DD step group through ``fn``; its ring tensors, carry dicts
        and the strips' consts."""
        seen = {}
        real = fn.forward

        def spy(ctx, wav, parts, exchange, bs, *mats):
            out = real(ctx, wav, parts, exchange, bs, *mats)
            seen["rings"] = ([list(cr.values()) for cr in ctx.carry]
                             if hasattr(ctx, "carry") else
                             ctx.rings if hasattr(ctx, "rings") else ctx.saves)
            seen["carry"] = list(getattr(ctx, "carry", []))
            seen["consts"] = [pt.c for pt in parts]
            return out

        fn.forward = staticmethod(spy)
        try:
            # a nonzero source, so the copy has values to check
            SEMModelParallel(prop, StripTopology(2))(
                torch.ones(nt, device="cuda"), src, rec, models)
        finally:
            fn.forward = staticmethod(real)
        return seen["rings"], seen["carry"], seen["consts"]

    def flat(x, out):
        if torch.is_tensor(x):
            out.append(x)
        elif isinstance(x, (tuple, list)):
            for y in x:
                flat(y, out)
        return out

    cases = []
    # 2-D acoustic potential
    p = grids(AcousticPotentialSEM2D, (25, 49), free_surface=("top",))
    vp = (2000.0 + 300.0 * torch.rand(25, 49)).cuda().requires_grad_(True)
    eq, _ = p._resolve_model_batch([vp])
    nxg = eq.mesh.nex * no + 1
    cases.append((_SEMAcousticCpmlDDC, p, [vp], 2 * no * nxg + 5 * no,
                  (torch.arange(4, nxg - 4, 4) + nxg).cuda(), True))
    # 2-D elastic
    p = grids(ElasticSEM2DDeformed, (25, 49), free_surface=False)
    z = torch.linspace(0, 1, 25)[:, None].expand(25, 49)
    ms = [(2400.0 + 600.0 * z).contiguous().float().cuda().requires_grad_(True),
          (1300.0 + 350.0 * z).contiguous().float().cuda().requires_grad_(True),
          (2100.0 + 200.0 * z).contiguous().float().cuda().requires_grad_(True)]
    eq, _ = p._resolve_model_batch([t.detach() for t in ms])
    nxg = eq.mesh.nex * no + 1
    cases.append((_SEMElasticCpmlDDC, p, ms, 3 * no * nxg + 5 * no,
                  (torch.arange(4, nxg - 4, 4) + 2 * nxg).cuda(), False))
    # coupled fluid-solid
    p = grids(AcousticElasticSEM2D, (25, 49), free_surface=("top",),
              receiver_type=["p", "vx", "vz"])
    m = p.mesh
    fl = (m.z_e.flatten(1).mean(1) < 8 * dh).reshape(-1, 1, 1).expand(
        m.n_elements, m.ngll, m.ngll)
    ms = [torch.where(fl, 1500.0, 2300.0).float().cuda().requires_grad_(True),
          torch.where(fl, 0.0, 1250.0).float().cuda().requires_grad_(True),
          torch.where(fl, 1000.0, 2100.0).float().cuda().requires_grad_(True)]
    eq, _ = p._resolve_model_batch([t.detach() for t in ms])
    nxg = eq.mesh.nex * no + 1
    cases.append((_SEMFluidSolidDDC, p, ms, 2 * no * nxg + 5 * no,
                  (torch.arange(4, nxg - 4, 4) + 9 * nxg).cuda(), True))
    # 3-D acoustic
    p = grids(AcousticSEM3D, (17, 13, 25), free_surface=("top",))
    vp3 = (2500.0 + 200.0 * torch.rand(17, 13, 25)).cuda().requires_grad_(True)
    eq, _ = p._resolve_model_batch([vp3])
    nxg, nyg = eq.mesh.nex * no + 1, eq.mesh.ney * no + 1
    gid = lambda ix, iy, iz: (iz * nyg + iy) * nxg + ix
    cases.append((_SEMAcoustic3DCpmlDDC, p, [vp3],
                  gid(nxg // 2, nyg // 2, 2 * no),
                  torch.tensor([gid(x, nyg // 2, no)
                                for x in range(3, nxg - 3, 3)]).cuda(), True))

    for fn, prop, models, src, rec, pins in cases:
        rings, carry, consts = carried(fn, prop, models, src, rec)
        name = prop.equation.__name__
        quantised = [t for t in flat(rings, []) if t.dtype == torch.int8]
        assert quantised, (
            f"{name}: asked for int8 and got no int8 ring -- the flag is being dropped")
        assert len(consts) == len(carry), (len(consts), len(carry))
        held = [cr for cr in carry
                if cr.get("band_edge_idx") is not None and cr["band_edge_idx"].numel()]
        if not pins:
            assert not held, f"{name}: an exact copy on a path that does not pin"
            continue
        assert held, f"{name}: an int8 ring without the exact copy of its model nodes"
        for cr, c in zip(carry, consts):
            if cr.get("band_edge_idx") is None or not cr["band_edge_idx"].numel():
                continue
            # the ring is stored in band_edge_idx's order, band_idx with its
            # nodes on the model first, and the copy holds its first n entries
            # (kernels.cuh SemBandEdge)
            order, copy, band = cr["band_edge_idx"], cr["band_edge"], c["band_idx"]
            assert order.dtype == torch.int64 and torch.equal(
                torch.sort(order).values, torch.sort(band).values), (
                f"{name}: band_edge_idx is not an order of the ring's nodes")
            assert copy.dtype == torch.float32, f"{name}: the copy is {copy.dtype}"
            n = copy.shape[-1]
            assert tuple(copy.shape) == (nt, n) and 0 < n < band.numel(), (
                f"{name}: copy {tuple(copy.shape)} for a ring of {band.numel()}, nt {nt}")
            # the copy holds those entries' values: the int8 ring rounds the
            # same values to within half a step of its per-step scale
            ring = cr["band_u" if "band_u" in cr else "band_chi"].reshape(nt, -1)
            sc = cr["band_scale"].reshape(-1, nt)[0].double()
            deq = ring.double()[:, :n] * ((sc + 1e-30) / 127.0)[:, None]
            assert deq.abs().max() > 0, f"{name}: no wave reached the copied entries"
            err = (copy.double() - deq).abs()
            assert (err <= 0.51 * sc[:, None] / 127.0 + 1e-30).all(), (
                f"{name}: the copy disagrees with the ring by up to "
                f"{(err / (sc[:, None] / 127.0 + 1e-30)).max():.2f} steps")


# --------------------------------------------------------------------------- #
# 3-D. The ring is u on the band, a shell on five faces that stays a large
# fraction of the volume at any test size, so it dominates the run here too.
# --------------------------------------------------------------------------- #
NE3, DH3, F0_3, VP3, NT3, ABCN3 = 12, 40.0, 6.0, 2500.0, 300, 3
N3 = NE3 * 4 + 1


def _vp3():
    """A contrast, not a smooth gradient: reflections have to reach the band."""
    zc, yc, xc = np.meshgrid(np.arange(N3), np.arange(N3), np.arange(N3),
                             indexing="ij")
    return (VP3 * (1 + 0.5 * zc / (N3 - 1))
            + 0.10 * VP3 * np.sin(xc / 7.0)
            + 0.05 * VP3 * np.cos(yc / 9.0)).astype(np.float32)


# dt from the model's ACTUAL maximum and the smallest GLL spacing. Taking it
# from the nominal VP3 instead left the run marginally over the CFL once the
# contrast was added, which inflated the int8 error 15x and failed the bar --
# the error was in the test setup, not in the quantisation.
DT3 = 0.30 * (0.172 * 4 * DH3) / float(_vp3().max())


def _run3(impl, store, backward=True, memory="boundary", dtype=torch.float32):
    from sweep.sem.equations.acoustic3d import AcousticSEM3D
    p = PropSEM(AcousticSEM3D, shape=(N3, N3, N3), dh=DH3, dt=DT3, nt=NT3,
                n_order=4, free_surface=True,
                abcn=ABCN3 * 4, f_dominant=F0_3, dev="cuda",
                dtype=dtype, impl=impl,
                memory=None if memory is None else _bs(store), **_eager_kw(impl))
    t = np.arange(NT3) * DT3
    a = (np.pi * F0_3 * (t - 1.5 / F0_3)) ** 2
    wav = torch.tensor((1 - 2 * a) * np.exp(-a), dtype=dtype, device="cuda")
    src = np.array([[int(0.2 * N3), int(0.3 * N3), 3]], dtype=np.int64)
    rix = np.arange(4, N3 - 4, 3)
    rec = np.stack([rix, np.full_like(rix, N3 // 2),
                    np.full_like(rix, 3)], -1)[None]
    m = torch.tensor(_vp3(), device="cuda").to(dtype).requires_grad_(True)
    s = p(wav, src, rec, models=[m])
    assert torch.isfinite(s).all()
    if not backward:
        del p, s
        return None
    (s.double() ** 2).sum().backward()
    out = m.grad.detach().cpu().numpy().astype(np.float64)
    del p, m, s
    gc.collect()
    torch.cuda.empty_cache()
    return out


@functools.lru_cache(maxsize=None)
def _grad3(impl, store=None, *, dtype=torch.float32, edge=True):
    """``_grad`` in 3-D: the vp gradient of one run, cached."""
    old, bsm._EXACT_EDGE = bsm._EXACT_EDGE, edge
    try:
        g = (_run3(impl, None, memory=None, dtype=dtype) if store is None else
             _run3(impl, {"fp32": None}.get(store, STORES.get(store)), dtype=dtype))
    finally:
        bsm._EXACT_EDGE = old
    g.setflags(write=False)
    return g


# 3-D, the same quantities on 49^3, nt = 300, a 5-sided band, an off-centre source,
# vp 2500-4125 (A100; RTX 6000 Ada in brackets):
#
#   impl='c' against its own save-all tape: fp32 ring 6.0e-07 [1.0e-06], bf16 / int8
#   5.1e-07 / 4.9e-07 [9.1e-07 / 8.3e-07] (two save-all runs: 5.2e-07 [7.5e-07]).
#   RING3_TOL is about 5x the largest.
#   The copy off: eager float64 moves by 3.7e-05 (bf16) and 2.5e-04 (int8), 7x
#   RING3_TOL and more, impl='c' as far to within 0.5% [0.7%].
RING3_TOL = 5e-6
XIMPL3_TOL = 0.16
QUANT3_LEAST = {"bf16": 1e-5, "int8": 5e-5}


@pytest.mark.parametrize("name", ["fp32", "bf16", "int8"])
def test_3d_quantised_ring_matches_the_full_tape(name):
    """Against the save-all tape: with the exact copy, one bar for all three."""
    r = _rel(_grad3("c", name), _grad3("c"))
    assert r <= RING3_TOL, f"3-D {name}: rel {r:.2e} against the save-all tape"


def test_3d_full_tape_reference_is_reproducible():
    """Pins the floor the tests above are judged against: the assembly uses
    atomicAdd, so two identical save-all runs already differ."""
    r = _rel(_run3("c", None, memory=None), _grad3("c"))
    assert r <= RING3_TOL / 3, f"two save-all runs: rel {r:.2e}"


@pytest.mark.parametrize("name", list(STORES))
def test_3d_without_the_exact_copy_c_and_eager_quantise_alike(name):
    """The 3-D form of ``test_without_the_exact_copy_c_and_eager_quantise_alike``."""
    ee = _rel(_grad3("eager", name, dtype=torch.float64, edge=False),
              _grad3("eager", dtype=torch.float64))
    ec = _rel(_grad3("c", name, edge=False), _grad3("c"))
    assert ee >= QUANT3_LEAST[name], (
        f"3-D {name}: without the exact copy the ring moves eager's gradient by "
        f"{ee:.2e} only -- is it quantised at all?")
    dev = abs(ec / ee - 1)
    assert dev <= XIMPL3_TOL, (
        f"3-D {name}: the ring moves c's gradient by {ec:.3e}, eager's by "
        f"{ee:.3e} ({dev:.2%} apart)")


@pytest.mark.parametrize("name,itemsize", [("bf16", 2), ("int8", 1)])
def test_3d_quantised_ring_actually_shrinks_the_allocation(name, itemsize):
    """Again the assertion a silently-ignored band_kind cannot pass.

    The budget is the ring's own account, not a number written down once:
    u on the band, |band| slots per step (the C-PML memories are not
    ringed), less the exact fp32 copy of the band's model nodes."""
    from sweep.sem.equations.acoustic3d import AcousticSEM3D
    p = PropSEM(AcousticSEM3D, shape=(N3, N3, N3), dh=DH3, dt=DT3, nt=NT3,
                n_order=4, free_surface=True,
                abcn=ABCN3 * 4, f_dominant=F0_3, dev="cuda",
                dtype=torch.float32, impl="c")
    eq = p._build_eq(torch.tensor(_vp3(), device="cuda"))
    ring_fp32, edge = _ring_account(eq, NT3)
    del p, eq
    least_mb = 0.9 * (ring_fp32 * (1 - itemsize / 4) - edge) / 1e6   # 10% slack
    peaks = {}
    for tag, store in (("fp32", None), (name, STORES[name])):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        _run3("c", store, backward=False)
        peaks[tag] = torch.cuda.max_memory_allocated() / 1e6
        gc.collect()
        torch.cuda.empty_cache()
    saved = peaks["fp32"] - peaks[name]
    assert saved >= least_mb, (
        f"3-D {name} saved {saved:.0f} MB of the {ring_fp32 / 1e6:.0f} MB ring, "
        f"{edge / 1e6:.0f} MB of it kept exact (peaks {peaks['fp32']:.0f} -> "
        f"{peaks[name]:.0f} MB); expected >= {least_mb:.0f} MB")


@pytest.mark.parametrize("impl", ["c", "eager"])
def test_fp16_ring_is_refused(impl):
    # fp16 is a storage_dtype BoundarySaving takes on PropTorch; PropSEM refuses it
    # on both backends instead of storing it as fp32 or as a plain fp16 cast,
    # which flushed the SEM's small field values to zero
    with pytest.raises(NotImplementedError, match="fp16"):
        _run(impl, "boundary", "full", "fp16")


def test_every_FUSED_path_stamps_the_store_dtype_onto_its_consts():
    """The companion to the DD test above, on the single-domain paths.

    The DD drivers were guarded; the seven FUSED forward paths were not, and
    one of them -- fluid-solid -- set ``c["bs"]`` and dropped both precision
    flags, so ``_SEMFluidSolidC.forward``'s ``int(c.get("bs_kind", 0))``
    silently fell back to fp32 rings. The feature's own kernels had supported
    quantised rings there since they were written; only the Python flag was
    missing, and the suite could not see it because nothing asserted on the
    single-domain side. Measured once it was connected, on this file's own
    fluid-solid configuration: boundary-saved peak 75.8 -> 46.1 MB (bf16) ->
    33.0 MB (int8), with the gradients moving 1e-12 to 3e-11 in ``1 - cos``.

    Asserting on the consts rather than on the ring dtype is deliberate: it
    covers every fused path with one mechanism, including those whose rings
    live entirely inside the C driver.
    """
    import numpy as np
    import sweep.sem as S
    import sweep.sem.prop_c as PC
    from sweep.sem.equations import (AcousticElasticSEM2D,
                                     AcousticPotentialSEM2D, AcousticSEM3D)

    no, dh, dt, nt, f0 = 4, 25.0, 1.0e-3, 16, 6.0
    seen = {}

    def spy_on(fn_name):
        import sweep.sem.dd as DDm
        fn = getattr(PC, fn_name, None) or getattr(DDm, fn_name)
        real = fn.forward

        def spy(ctx, *a):
            c = next((x for x in reversed(a) if isinstance(x, dict)), None)
            if c is None:                    # the strip driver: parts carry the consts
                parts = next((x for x in a if isinstance(x, list) and x and hasattr(x[0], "c")), None)
                c = parts[0].c if parts else None
            if c is not None and "bs" in c:
                seen[fn_name] = (c.get("bs"), c.get("bs_kind"),
                                 c.get("bs_kind_e"))
            return real(ctx, *a)

        fn.forward = staticmethod(spy)
        return fn, real

    cases = [
        ("_SEMAcousticCpmlC", AcousticPotentialSEM2D, (33, 49), {}),
        ("_SEMAcoustic3DCpmlDDC", AcousticSEM3D, (17, 17, 17), {}),
        ("_SEMFluidSolidC", AcousticElasticSEM2D, (33, 49),
         dict(receiver_type=["vx", "vz"])),
    ]
    for fn_name, eq, shape, kw in cases:
        fn, real = spy_on(fn_name)
        try:
            p = S.PropSEM(eq, shape=shape, dh=dh, dt=dt, nt=nt, n_order=no,
                          free_surface=("top",), abcn=2 * no,
                          f_dominant=f0, dev="cuda", impl="c",
                          memory=BoundarySaving(storage_dtype="int8"), **kw)
            nd = len(shape)
            mid = [s // 2 for s in shape[::-1]]          # FD column order
            src = np.array([mid], dtype=np.int64)
            rec = np.array([[mid]], dtype=np.int64)
            ms = [torch.full(shape, v, device="cuda")
                  for v in ([1500.0, 0.0, 1000.0] if eq is AcousticElasticSEM2D
                            else ([1500.0, 1000.0]
                                  if eq is AcousticPotentialSEM2D
                                  else [1500.0]))]
            ms = [m.requires_grad_(True) for m in ms[:len(p.model_names)]]
            p(torch.zeros(nt, device="cuda"), src, rec, models=ms)
        finally:
            fn.forward = staticmethod(real)
        assert fn_name in seen, f"{fn_name} was never reached by this case"
        bs, kind, kind_e = seen[fn_name]
        assert bs is True, f"{fn_name}: memory=BoundarySaving() did not reach it"
        assert kind == 2, (
            f"{fn_name}: asked for int8 node rings, consts carry bs_kind="
            f"{kind} (0 = fp32, i.e. the flag was dropped)")
        assert kind_e == 2, (
            f"{fn_name}: asked for int8, consts carry bs_kind_e={kind_e}; "
            "element rings would silently stay fp32")
