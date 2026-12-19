"""Sources and receivers between grid points (``location_interp``).

* Without ``location_interp`` a fractional coordinate raises instead of being
  truncated, and a float within ``EPS`` of a grid index is rounded to it.
* With it, an off-grid source is exactly the weighted sum of whole-index
  sources and an off-grid receiver the weighted sum of whole-index receivers
  (both backends, one shot and several, encoded), and the gradients follow.
* A Hicks point keeps its trace when source and receiver move by the same
  fractional offset in a homogeneous model, better than linear weights do.
* Taps beyond a free surface or above the topography are refused.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sweep.propagator import offgrid
from conftest import ricker

DT, DH, NT = 1e-3, 10.0, 160
SHAPE = (40, 48)


def _cuda_c():
    if not torch.cuda.is_available():
        return False
    try:
        from sweep import is_torch_binding_available
        return bool(is_torch_binding_available())
    except Exception:
        return False


IMPLS = ["eager"] + (["c"] if _cuda_c() else [])


def _wavelet(nt=NT, f=25.0):
    return ricker(nt, DT, fm=f, delay=0.05)


def _prop(impl, cls_name="Acoustic", shape=SHAPE, memory="full", **kw):
    import sweep.equations as eqs
    from sweep.propagator.torch import PropTorch
    from sweep.propagator.options import BoundarySaving, Ckpt, EagerOptions, Full

    dev = "cuda" if (impl == "c" or torch.cuda.is_available()) else "cpu"
    eq = getattr(eqs, cls_name)(spatial_order=4, device=dev, backend="torch")
    mem = {"full": Full(), "bs": BoundarySaving(), "ckpt": Ckpt(chunks=40)}[memory]
    common = dict(shape=shape, abcn=kw.pop("abcn", 12), dh=DH, dt=DT, dev=dev, memory=mem, **kw)
    if impl == "eager":
        return PropTorch(eq, impl="eager", eager_options=EagerOptions(use_compile=False), **common)
    return PropTorch(eq, impl="c", **common)


def _vp(shape=SHAPE, dev="cpu", grad=False):
    vp = np.full(shape, 2000.0, np.float32)
    vp[shape[0] // 2:] = 2400.0
    return torch.tensor(vp, device=dev, requires_grad=grad)


def _dev(p):
    return p._backend_impl.dev


# ---------------------------------------------------------------------- weights
def test_linear_weights():
    idx, w = offgrid.taps_1d(10.25, "linear")
    assert idx.tolist() == [10, 11] and np.allclose(w, [0.75, 0.25])
    cells, w2 = offgrid.point_taps([3.5, 7.25], "linear")
    assert cells.shape == (4, 2) and np.isclose(w2.sum(), 1.0)
    assert np.allclose(w2, np.multiply.outer([0.5, 0.5], [0.75, 0.25]).ravel())


def test_hicks_weights_are_kaiser_windowed_sinc():
    """The weights of Hicks (2002) eq. (3)-(4), with Deepwave's beta table."""
    r, x = 4, 10.3
    idx, w = offgrid.taps_1d(x, "hicks", r)
    assert idx.tolist() == list(range(7, 15))
    d = idx - x
    beta = 4.14
    ref = np.sinc(d) * np.i0(beta * np.sqrt(1 - (d / r) ** 2)) / np.i0(beta)
    np.testing.assert_allclose(w, ref, rtol=1e-12)
    assert abs(w.sum() - 1.0) < 0.02


def test_points_on_the_grid_stay_single_points():
    for method, r in (("linear", None), ("hicks", 4)):
        cells, w = offgrid.point_taps([5.0, 6.0 + 1e-9], method, r)
        assert cells.tolist() == [[5, 6]] and w.tolist() == [1.0]
        cells, w = offgrid.point_taps([5.0, 6.5], method, r)          # one axis off
        assert set(cells[:, 0].tolist()) == {5} and len(cells) == (2 if r is None else 8)


def test_configuration_is_validated():
    v = offgrid.validate_location_interp
    assert v(None, None) == (None, None)
    assert v("hicks", None) == ("hicks", 4)
    assert v("linear", None) == ("linear", None)
    with pytest.raises(ValueError, match="location_interp must be"):
        v("sinc", None)
    with pytest.raises(ValueError, match="only read with location_interp='hicks'"):
        v("linear", 3)
    with pytest.raises(ValueError, match="only read with location_interp='hicks'"):
        v(None, 3)
    with pytest.raises(ValueError, match=r"in \[1, 10\]"):
        v("hicks", 11)


def _spread_point_by_point(plan, points, role):
    """The plan's ``_spread`` as it was written before it worked on whole
    arrays: one point at a time through :func:`offgrid.point_taps`."""
    B, n, _ = points.shape
    shot_cells, shot_taps = [], []
    for b in range(B):
        seen, cells, taps = {}, [], []
        for i in range(n):
            c, w = offgrid.point_taps(points[b, i], plan.method, plan.halfwidth)
            plan._check(c, role, b, i, points[b, i])
            idx = []
            for cell in map(tuple, c):
                j = seen.get(cell)
                if j is None:
                    j = seen[cell] = len(cells)
                    cells.append(cell)
                idx.append(j)
            taps.append((np.asarray(idx, np.int64), w))
        shot_cells.append(cells)
        shot_taps.append(taps)
    n_grid = max(len(c) for c in shot_cells)
    kmax = max(len(t[0]) for taps in shot_taps for t in taps)
    grid = np.empty((B, n_grid, plan.ndim), np.int64)
    index = np.zeros((B, n, kmax), np.int64)
    weight = np.zeros((B, n, kmax))
    for b in range(B):
        cells = np.asarray(shot_cells[b], np.int64)
        grid[b, :len(cells)] = cells
        grid[b, len(cells):] = cells[0]
        for i, (idx, w) in enumerate(shot_taps[b]):
            index[b, i, :len(idx)] = b * n_grid + idx
            index[b, i, len(idx):] = b * n_grid
            weight[b, i, :len(w)] = w
    return grid, index, weight


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("method,r", [("linear", None), ("hicks", 1), ("hicks", 4), ("hicks", 10)])
def test_the_plan_matches_the_point_by_point_spread_bit_for_bit(ndim, method, r):
    """Points on and off the grid along each axis, near-integer floats, and
    points sharing taps: the same grid points in the same order, and the same
    weights to the bit, as spreading one point at a time."""
    rng = np.random.default_rng(ndim * 100 + (r or 0))
    B, nsrc, nrec = 3, 4, 9
    pts = rng.uniform(15, 25, size=(B, nsrc + nrec, ndim))
    pts[:, ::3, 0] = np.round(pts[:, ::3, 0])                 # x on the grid
    pts[:, 1::4, -1] = np.round(pts[:, 1::4, -1]) + 1e-9      # z within EPS of it
    pts[:, 2::5] = np.round(pts[:, 2::5])                     # wholly on the grid
    pts[:, 5] = pts[:, 4] + 0.5                               # shares taps with point 4
    pts[1] = pts[0]                                           # two identical shots
    src, rec = pts[:, :nsrc], pts[:, nsrc:]
    lo, hi = [0] * ndim, [40] * ndim
    plan = offgrid.LocationPlan(src, rec, method, r, lo, hi)
    for role, given, mine in (("source", src, (plan.src_cells, plan._src_index, plan._src_weight)),
                              ("receiver", rec, (plan.rec_cells, plan._rec_index, plan._rec_weight))):
        ref = _spread_point_by_point(plan, given, role)
        for a, b in zip(mine, ref):
            assert a.dtype == b.dtype and a.shape == b.shape
            np.testing.assert_array_equal(a, b)


def test_the_plan_names_the_first_bad_point_as_before():
    """The refusal names the same point and tap as the point-by-point check."""
    rec = np.array([[[10.5, 10.5], [1.5, 10.5]], [[0.5, 10.5], [10.5, 10.5]]])
    src = np.array([[10.5, 10.5], [10.5, 10.5]])
    with pytest.raises(ValueError) as new:
        offgrid.LocationPlan(src, rec, "hicks", 4, [0, 0], [40, 40])
    plan = offgrid.LocationPlan(src, src[:, None], "hicks", 4, [0, 0], [40, 40])
    with pytest.raises(ValueError) as old:
        _spread_point_by_point(plan, rec, "receiver")
    assert str(new.value) == str(old.value)
    assert "receiver 1 of shot 0" in str(new.value)


# ---------------------------------------------------------------- phase 0
def test_fractional_coordinate_without_interp_raises():
    p = _prop("eager")
    src = np.array([[20.4, 6.0]])
    rec = np.array([[[30, 6], [31, 6]]])
    with pytest.raises(ValueError, match="is not on a grid point.*location_interp"):
        p(_wavelet(), src, rec, models=[_vp(dev=_dev(p))])


def test_near_integer_floats_are_rounded_not_truncated():
    p = _prop("eager")
    m = [_vp(dev=_dev(p))]
    rec = np.array([[[30, 6], [31, 6]]])
    ref = p(_wavelet(), np.array([[20, 6]]), rec, models=m)
    got = p(_wavelet(), np.array([[19.9999999, 6.0000001]]), rec.astype(np.float64), models=m)
    assert torch.equal(ref, got)


# ---------------------------------------------------- exact superposition
def _manual_src(p, wav, cells, weights, rec, m):
    """One shot whose sources are ``cells`` with wavelets ``weights * wav``
    (the encoded super-shot form)."""
    w = torch.as_tensor(np.outer(weights, wav).astype(np.float32))
    return p(w, np.asarray(cells)[None], rec, models=m)


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("method", ["linear", "hicks"])
def test_off_grid_source_is_weighted_sum_of_grid_sources(impl, method):
    p = _prop(impl, location_interp=method)
    q = _prop(impl)
    m = [_vp(dev=_dev(p))]
    wav = _wavelet()
    point = (20.3, 15.6)
    rec = np.array([[[30, 6], [12, 9], [25, 30]]])
    got = p(wav, np.array([point]), rec, models=m)
    cells, w = offgrid.point_taps(point, method, p.hicks_halfwidth)
    ref = _manual_src(q, wav, cells, w, rec, m)
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-5 * ref.abs().max().item())


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("method", ["linear", "hicks"])
def test_off_grid_receiver_is_weighted_sum_of_grid_receivers(impl, method):
    p = _prop(impl, location_interp=method)
    q = _prop(impl)
    m = [_vp(dev=_dev(p))]
    wav = _wavelet()
    src = np.array([[20, 10]])
    point = (31.7, 22.2)
    got = p(wav, src, np.array([[point]]), models=m)
    cells, w = offgrid.point_taps(point, method, p.hicks_halfwidth)
    rec = q(wav, src, cells[None], models=m)                         # (1, nt, K, 1)
    ref = (rec * torch.as_tensor(w, dtype=rec.dtype, device=rec.device)[None, None, :, None]
           ).sum(2, keepdim=True)
    assert got.shape == ref.shape
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-5 * ref.abs().max().item())


@pytest.mark.parametrize("impl", IMPLS)
def test_several_shots_match_their_single_shot_runs(impl):
    """Shots whose points spread over different numbers of grid points
    (padded to the widest) give each its own single-shot record, for a shared
    and for a per-shot wavelet."""
    p = _prop(impl, location_interp="hicks", hicks_halfwidth=2)
    m = [_vp(dev=_dev(p))]
    wav = _wavelet()
    src = np.array([[20.5, 10.0], [18.0, 12.25], [22.0, 9.0]])
    rec = np.array([[[30.5, 6.0], [10.0, 6.0]],
                    [[29.0, 6.0], [11.0, 6.3]],
                    [[28.0, 6.0], [12.0, 6.0]]])
    scale = np.array([1.0, -0.5, 2.0], np.float32)
    per_shot = np.stack([s * wav for s in scale])
    for w_all in (wav, per_shot):
        got = p(w_all, src, rec, models=m)
        for b in range(3):
            w_b = w_all if w_all.ndim == 1 else w_all[b:b + 1]
            one = p(w_b, src[b:b + 1], rec[b:b + 1], models=m)
            torch.testing.assert_close(got[b:b + 1], one, rtol=1e-4,
                                       atol=1e-5 * one.abs().max().item())


@pytest.mark.parametrize("impl", IMPLS)
def test_encoded_off_grid_sources(impl):
    p = _prop(impl, location_interp="linear")
    q = _prop(impl)
    m = [_vp(dev=_dev(p))]
    wav = _wavelet()
    pts = [(15.5, 8.0), (25.0, 10.75)]
    rec = np.array([[[30, 6], [12, 6]]])
    got = p(np.stack([wav, -wav]), np.array([pts]), rec, models=m)
    cells, ws = [], []
    for pt, s in zip(pts, (1.0, -1.0)):
        c, w = offgrid.point_taps(pt, "linear")
        cells.append(c)
        ws.append(s * w)
    ref = _manual_src(q, wav, np.concatenate(cells), np.concatenate(ws), rec, m)
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-5 * ref.abs().max().item())


GRAD_CASES = [("eager", "full"), ("eager", "ckpt")] + (
    [("c", "full"), ("c", "bs")] if "c" in IMPLS else [])


@pytest.mark.parametrize("impl,memory", GRAD_CASES)
def test_gradients_follow_the_weights(impl, memory):
    """d(loss)/d(wavelet) and d(loss)/d(vp) of a two-shot off-grid run equal
    the sums over its shots of the equivalent whole-index single-shot runs
    (several grid sources per shot: the boundary-saving reconstruction
    un-injects each of them)."""
    p = _prop(impl, memory=memory, location_interp="linear")
    q = _prop(impl, memory=memory)
    dev = _dev(p)
    src = [(20.25, 12.5), (17.0, 10.5)]
    rec = [[(31.0, 6.75), (9.5, 7.0)], [(30.0, 6.0), (12.25, 6.5)]]

    def taps(pt):
        return offgrid.point_taps(pt, "linear")

    def weighted_record(r, ws):
        """(1, nt, sum K, 1) record of the receivers' taps -> (1, nt, nrec, 1)."""
        out, k = [], 0
        for w in ws:
            wt = torch.as_tensor(w, dtype=r.dtype, device=dev)[None, None, :, None]
            out.append((r[:, :, k:k + len(w)] * wt).sum(2, keepdim=True))
            k += len(w)
        return torch.cat(out, 2)

    vp = _vp(dev=dev, grad=True)
    wav = torch.tensor(_wavelet(), device=dev, requires_grad=True)
    p(wav, np.array(src), np.array(rec), models=[vp]).pow(2).sum().backward()
    got = (wav.grad.clone(), vp.grad.clone())

    vp = _vp(dev=dev, grad=True)
    wav = torch.tensor(_wavelet(), device=dev, requires_grad=True)
    for b in range(2):
        sc, sw = taps(src[b])
        rt = [taps(pt) for pt in rec[b]]
        ws = torch.as_tensor(sw, dtype=torch.float32, device=dev)[:, None] * wav
        r = q(ws, sc[None], np.concatenate([c for c, _ in rt])[None], models=[vp])
        weighted_record(r, [w for _, w in rt]).pow(2).sum().backward()
    for a, b in zip(got, (wav.grad, vp.grad)):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5 * b.abs().max().item())


def _elastic_models(shape, dev):
    vp = _vp(shape, dev)
    return [vp, vp / 1.8, torch.full(shape, 1800.0, device=dev)]


@pytest.mark.parametrize("impl", IMPLS)
def test_elastic_multicomponent_off_grid(impl):
    """A staggered-grid equation, a velocity source and two receiver
    components: the record is summed per component."""
    kw = dict(cls_name="Elastic", source_type=["vz"], receiver_type=["vx", "vz"])
    p = _prop(impl, location_interp="hicks", hicks_halfwidth=3, **kw)
    q = _prop(impl, **kw)
    m = _elastic_models(SHAPE, _dev(p))
    wav = _wavelet()
    point, rpoint = (20.6, 15.2), (30.3, 8.5)
    got = p(wav, np.array([point]), np.array([[rpoint]]), models=m)
    sc, sw = offgrid.point_taps(point, "hicks", 3)
    rc, rw = offgrid.point_taps(rpoint, "hicks", 3)
    r = _manual_src(q, wav, sc, sw, rc[None], m)                      # (1, nt, K, 2)
    ref = (r * torch.as_tensor(rw, dtype=r.dtype, device=r.device)[None, None, :, None]
           ).sum(2, keepdim=True)
    assert got.shape == ref.shape == (1, NT, 1, 2)
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-5 * ref.abs().max().item())


@pytest.mark.parametrize("impl", IMPLS)
def test_3d_coordinates_are_x_y_z(impl):
    shape = (20, 18, 22)
    p = _prop(impl, cls_name="Acoustic3D", shape=shape, location_interp="linear")
    q = _prop(impl, cls_name="Acoustic3D", shape=shape)
    dev = _dev(p)
    vp = torch.full(shape, 2000.0, device=dev)
    wav = _wavelet(nt=100)
    point, rpoint = (10.5, 8.0, 9.25), (15.0, 9.75, 4.5)
    got = p(wav, np.array([point]), np.array([[rpoint]]), models=[vp])
    sc, sw = offgrid.point_taps(point, "linear")
    rc, rw = offgrid.point_taps(rpoint, "linear")
    r = _manual_src(q, wav, sc, sw, rc[None], [vp])
    ref = (r * torch.as_tensor(rw, dtype=r.dtype, device=dev)[None, None, :, None]
           ).sum(2, keepdim=True)
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-5 * ref.abs().max().item())
    # the taps really are spread along x, y and z
    assert sorted(set(map(tuple, sc[:, :2].tolist()))) == [(10, 8), (11, 8)]
    assert sorted(set(rc[:, 1].tolist())) == [9, 10] and sorted(set(rc[:, 2].tolist())) == [4, 5]


@pytest.mark.parametrize("impl", IMPLS)
def test_whole_index_points_are_unchanged_bit_for_bit(impl):
    p = _prop(impl, location_interp="hicks")
    q = _prop(impl)
    m = [_vp(dev=_dev(p))]
    src, rec = np.array([[20, 10], [18, 9]]), np.array([[[30, 6], [12, 6]]] * 2)
    assert torch.equal(p(_wavelet(), src, rec, models=m), q(_wavelet(), src, rec, models=m))


@pytest.mark.skipif("c" not in IMPLS, reason="CUDA + compiled core required")
@pytest.mark.parametrize("memory", ["full", "bs"])
def test_off_grid_velocity_source_rho_gradient_c_vs_eager(memory):
    """impl='c' corrects the rho gradient at each velocity source; a Hicks
    source is 36 adjacent ones. The c gradients must still match eager's
    autograd ones."""
    kw = dict(cls_name="Elastic", source_type=["vz"], receiver_type=["vz"],
              free_surface=True, location_interp="hicks", hicks_halfwidth=3)
    grads = {}
    for impl in ("eager", "c"):
        p = _prop(impl, memory=memory if impl == "c" else "full", **kw)
        dev = _dev(p)
        vp = _vp(dev=dev)
        vp[SHAPE[0] // 3:SHAPE[0] // 3 + 3] += 150.0
        m = [vp.clone().requires_grad_(True), (vp / 1.8).requires_grad_(True),
             torch.linspace(1000, 1300, SHAPE[0], device=dev)[:, None].expand(SHAPE)
             .contiguous().requires_grad_(True)]
        rec = np.stack([np.arange(4, 44, 3) + 0.5, np.full(14, 2.25)], -1)[None]
        p(_wavelet(), np.array([[24.3, 5.6]]), rec, models=m).pow(2).sum().backward()
        grads[impl] = [t.grad.double() for t in m]
    for name, a, b in zip(("vp", "vs", "rho"), grads["c"], grads["eager"]):
        cos = float((a * b).sum() / (a.norm() * b.norm()))
        rel = float((a - b).norm() / b.norm())
        assert rel < 1e-4, f"{memory} {name}: cos={cos:.6f} rel={rel:.2e}"   # measured ~2e-6


# ------------------------------------------------------------------- accuracy
def test_hicks_trace_is_translation_invariant():
    """Source and receiver at the same offset, at different fractional
    positions, in a homogeneous model: Hicks keeps the trace, and does better
    than linear weights."""
    shape = (48, 64)
    errs = {}
    for method in ("linear", "hicks"):
        p = _prop("eager", shape=shape, location_interp=method)
        vp = torch.full(shape, 2000.0, device=_dev(p))
        wav = _wavelet(nt=220, f=20.0)
        ref = p(wav, np.array([[20.0, 24.0]]), np.array([[[40.0, 24.0]]]), models=[vp])
        got = p(wav, np.array([[20.4, 23.7]]), np.array([[[40.4, 23.7]]]), models=[vp])
        errs[method] = float((got - ref).norm() / ref.norm())
    assert errs["hicks"] < 0.02, errs
    assert errs["hicks"] < 0.5 * errs["linear"], errs


# ----------------------------------------------------------------- refusals
def test_taps_beyond_free_surface_are_refused():
    p = _prop("eager", location_interp="hicks", free_surface=True)
    m = [_vp(dev=_dev(p))]
    with pytest.raises(ValueError, match="beyond the free surface.*narrower weighting"):
        p(_wavelet(), np.array([[20.0, 1.5]]), np.array([[[30, 6]]]), models=m)
    q = _prop("eager", location_interp="linear", free_surface=True)
    q(_wavelet(), np.array([[20.0, 0.5]]), np.array([[[30.0, 0.25]]]), models=m)


def test_taps_outside_the_pad_are_refused():
    """A point inside the model whose taps reach past a pad thinner than the
    weighting."""
    p = _prop("eager", location_interp="hicks", abcn=2)
    with pytest.raises(ValueError, match="outside the grid"):
        p(_wavelet(), np.array([[20.0, 6.0]]), np.array([[[0.5, 6.0]]]),
          models=[_vp(dev=_dev(p))])


@pytest.mark.parametrize("impl", IMPLS)
def test_points_outside_the_model_are_refused(impl):
    """Both impls refuse a point outside the model -- in the absorbing pad, in
    the stencil halo or beyond -- before running, on every input path. They
    used to run it: damped in the pad, impl-dependent near its outer edge, and
    beyond the runtime grid impl='c' returned a zero record without a word."""
    nz, nx = SHAPE
    p = _prop(impl)
    m = [_vp(dev=_dev(p))]
    rec, rec2 = np.array([[[30, 6]]]), np.array([[[30, 6]]] * 2)
    cases = [   # (sources, receivers, models, match)
        (np.array([[nx, 6]]), rec, m, r"source 0 of shot 0 at \(x, z\) = \(48, 6\).*along x"),
        (np.array([[20, 6], [-1, 6]]), rec2, m, "source 0 of shot 1.*along x"),
        (np.array([[20, 6], [nx + 40, 6]]), rec2, m, "source 0 of shot 1.*along x"),  # off the runtime grid
        (np.array([[[20, 6], [20, nz]]]), rec, m, "source 1 of shot 0.*along z"),     # encoded
        (np.array([[20, 6]]), np.array([[[30, 6], [30, -1]]]), m, "receiver 1 of shot 0.*along z"),
        (np.array([[20, 6], [nx, 6]]), rec2, [torch.stack(m * 2)], "source 0 of shot 1"),  # per-shot models
    ]
    for src, r, models, match in cases:
        with pytest.raises(ValueError, match=match):
            p(_wavelet(), src, r, models=models)
    li = _prop(impl, location_interp="hicks")
    for src in (np.array([[nx, 6]]), np.array([[nx - 0.5, 6.0]])):   # whole index, fractional
        with pytest.raises(ValueError, match="source 0 of shot 0.*outside the model along x"):
            li(_wavelet(), src, rec, models=m)
    shape3 = (20, 18, 22)                             # (nz, ny, nx)
    q = _prop(impl, cls_name="Acoustic3D", shape=shape3)
    with pytest.raises(ValueError, match=r"receiver 0 of shot 0 at \(x, y, z\).*along y"):
        q(_wavelet(nt=40), np.array([[10, 8, 9]]), np.array([[[15, shape3[1], 4]]]),
          models=[torch.full(shape3, 2000.0, device=_dev(q))])
    # the model's last cell runs, and so does a point whose taps reach into the pad
    p(_wavelet(nt=40), np.array([[nx - 1, nz - 1]]), rec, models=m)
    li(_wavelet(nt=40), np.array([[nx - 1.5, 6.0]]), rec, models=m)


def test_points_outside_the_model_are_refused_by_jax():
    """PropJax goes through the same entry check as the torch impls."""
    pytest.importorskip("jax")
    import sweep.equations as eqs
    from sweep.propagator.jax import PropJax
    from sweep.propagator.options import Full

    nz, nx = SHAPE
    p = PropJax(eqs.Acoustic(spatial_order=4, device="cpu", backend="jax"), SHAPE, abcn=12,
                dh=DH, dt=DT, nt=40, device="cpu", memory=Full())
    m = [np.full(SHAPE, 2000.0, np.float32)]
    wav = np.asarray(_wavelet(nt=40), np.float32)
    rec = np.array([[[30, 6]]])
    for src, r, match in (
            (np.array([[[nx + 5000, 6]]]), rec, "source 0 of shot 0.*outside the model along x"),
            (np.array([[[20, -3]]]), rec, "source 0 of shot 0.*outside the model along z"),
            (np.array([[[20, 6]]]), np.array([[[nx + 5000, 6]]]),
             "receiver 0 of shot 0.*outside the model along x")):
        with pytest.raises(ValueError, match=match):
            p(wav, src, r, models=m)
    p(wav, np.array([[[nx - 1, nz - 1]]]), rec, models=m)


def test_taps_above_topography_are_refused():
    topo = np.full(SHAPE[1], 4, np.int64)
    p = _prop("eager", location_interp="linear", topography=topo)
    with pytest.raises(ValueError, match="above the surface"):
        p(_wavelet(), np.array([[20.0, 3.5]]), np.array([[[30, 6]]]),
          models=[_vp(dev=_dev(p))])


def test_unsupported_combinations_are_refused():
    p = _prop("eager", location_interp="linear")
    with pytest.raises(ValueError, match="only PropTorch.forward does"):
        p._backend_impl(_wavelet(), np.array([[20.5, 6.0]]), np.array([[[30, 6]]]),
                        models=[_vp(dev=_dev(p))])
