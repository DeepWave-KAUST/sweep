"""The source rows of many point sources are built at once, and kept.

``SEMPropagator._build_source_patterns`` (one summed pattern per source field)
and ``_build_per_source_patterns`` (a row per source, for a wavelet per source)
used to call ``_stamp_loads`` source by source, a dozen small tensor ops each:
~60-90 us a source, a second per call at 10 000 sources. ``_point_rows`` does
the same arithmetic over all sources in a few ops, on the host; ``_src_cache``
keeps their sum on the nodes they load while the sources stand. In 3-D a shared
wavelet at 10 000 sources took 1.4 s a call in that loop. Neither is paid for in
memory: nothing is kept on the GPU, and what the host keeps follows the sources,
not the mesh.

Pinned here: the rows and the summed patterns are the per-source loop's
bitwise (forces, moment tensors, explosions, scalars, sources sharing an
element, a payload short of the fields, the media of a fluid-solid
equation), the cases the loop keeps (edge stamps, its refusals), what the
cache rebuilds and what it does not, and what it holds.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import sweep.sem.propagator as P
from sweep.sem import (SEMPropagator, build_hex8_mesh, build_moment_stamp,
                       build_point_stamp, build_quad4_mesh, build_topography_hex27,
                       build_topography_quad9)

NO = 4


def _mesh(kind, dtype, device="cpu"):
    if kind == "quad4":
        return build_quad4_mesh(nex=8, nez=6, x_max=320.0, z_max=180.0, n_order=NO,
                                dtype=dtype, device=device)
    hill = lambda x: 20.0 * torch.exp(-((x - 160.0) / 60.0) ** 2)
    return build_topography_quad9(nex=8, nez=6, x_max=320.0, z_bottom=200.0,
                                  z_top_fn=hill, n_order=NO, dtype=dtype, device=device)


def _mesh3(kind, dtype, device="cpu"):
    if kind == "hex8":
        return build_hex8_mesh(nex=6, ney=5, nez=4, x_max=240.0, y_max=200.0,
                               z_max=160.0, n_order=NO, dtype=dtype, device=device)
    hill = lambda x, y: 15.0 * torch.exp(-((x - 120.0) / 60.0) ** 2
                                         - ((y - 100.0) / 50.0) ** 2)
    return build_topography_hex27(nex=6, ney=5, nez=4, x_max=240.0, y_max=200.0,
                                  z_bottom=180.0, z_top_fn=hill, n_order=NO, dtype=dtype,
                                  device=device)


def _sources3(mesh, n_src, seed=0):
    """3-D: mixed kinds over random interior points (a repeat, sources sharing
    elements, forces short of the fields, moment tensors of two blocks on six
    fields)."""
    g = torch.Generator().manual_seed(seed)
    lo, hi = torch.tensor([5.0, 5.0, 40.0]), torch.tensor([230.0, 190.0, 150.0])
    pts = lo + (hi - lo) * torch.rand(24, 3, generator=g, dtype=torch.float64)
    pts = [tuple(float(v) for v in p) for p in pts]
    pts += pts[:2]
    r = lambda k: tuple(float(v) for v in torch.randn(k, generator=g))
    stamps, kinds, pays = [], [], []
    for i, xyz in enumerate(pts):
        kind = ("force", "moment_tensor", "explosion", "scalar")[i % 4]
        stamps.append((build_moment_stamp if kind in P._DERIVATIVE_KINDS
                       else build_point_stamp)(mesh, *xyz))
        kinds.append(kind)
        pays.append({"force": r(n_src - (i // 4) % 2),
                     "moment_tensor": r(6 * (n_src // 3) if (i // 4) % 2 else 6),
                     "explosion": r(1), "scalar": r(1)}[kind])
    return stamps, kinds, pays


def _points(n, seed):
    g = torch.Generator().manual_seed(seed)
    x = 5.0 + 310.0 * torch.rand(n, generator=g, dtype=torch.float64)
    z = 40.0 + 130.0 * torch.rand(n, generator=g, dtype=torch.float64)
    pts = [(float(a), float(b)) for a, b in zip(x, z)]
    return pts + pts[:3] + [(pts[0][0] + 1.0, pts[0][1] + 0.5)]   # repeats, a neighbour


def _sources(mesh, n_src, seed=0):
    """Mixed kinds over random interior points: (stamps, kinds, payloads)."""
    g = torch.Generator().manual_seed(seed + 1)
    r = lambda k: tuple(float(v) for v in torch.randn(k, generator=g))
    stamps, kinds, pays = [], [], []
    for i, xz in enumerate(_points(24, seed)):
        kind = ("force", "moment_tensor", "explosion", "scalar")[i % 4]
        stamps.append((build_moment_stamp if kind in P._DERIVATIVE_KINDS
                       else build_point_stamp)(mesh, *xz))
        kinds.append(kind)
        pays.append({"force": r(n_src - (i // 4) % 2),   # every other one short of the fields
                     "moment_tensor": r(3), "explosion": r(1), "scalar": r(1)}[kind])
    return stamps, kinds, pays


def _prop(mesh, n_src, stamps, kinds, pays, alive=None, cache=None):
    specs = [SimpleNamespace(name=f"f{k}", supports_source=True) for k in range(n_src)]
    eq = SimpleNamespace(mesh=mesh, field_specs=specs, source_field_elements=alive)
    return SEMPropagator(eq=eq, dt=1e-3, nt=10, sources=stamps, receivers=[],
                         source_kinds=kinds, source_payloads=pays, _src_cache=cache)


def _loop_summed(prop, monkeypatch):
    """The per-source scatter of _build_source_patterns, as it was."""
    with monkeypatch.context() as m:
        m.setattr(P, "_point_rows", lambda *a: None)
        m.setattr(prop, "_src_cache", None)
        mesh = prop.eq.mesh
        return prop._build_source_patterns(mesh.n_global, mesh.ibool.device, mesh.xi.dtype)


def _same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b)) and len(a) == len(b)


@pytest.mark.parametrize("kind", ["quad4", "quad9"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("n_src", [2, 4])
def test_the_rows_are_the_loop_rows_bitwise(kind, dtype, n_src, monkeypatch):
    mesh = _mesh(kind, dtype)
    prop = _prop(mesh, n_src, *_sources(mesh, n_src))
    rows = P._point_rows(mesh, prop.sources, prop.source_kinds, prop.source_payloads,
                         None, n_src)
    assert rows is not None
    G, Ws = prop._loop_rows()
    assert torch.equal(rows[0], G) and _same(rows[1], Ws)
    assert all(bool(W.abs().max() > 0) for W in Ws[:2])
    summed = prop._build_source_patterns(mesh.n_global, "cpu", dtype)
    assert _same(summed, _loop_summed(prop, monkeypatch))


@pytest.mark.parametrize("kind", ["hex8", "hex27"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("n_src", [3, 6])
def test_the_3d_rows_are_the_loop_rows_bitwise(kind, dtype, n_src, monkeypatch):
    mesh = _mesh3(kind, dtype)
    stamps, kinds, pays = _sources3(mesh, n_src)
    assert all(type(s) is P.PointStamp3D for s in stamps)
    prop = _prop(mesh, n_src, stamps, kinds, pays)
    rows = P._point_rows(mesh, stamps, kinds, pays, None, n_src)
    assert rows is not None
    G, Ws = prop._loop_rows()
    assert torch.equal(rows[0], G) and _same(rows[1], Ws)
    assert all(bool(W.abs().max() > 0) for W in Ws)
    summed = prop._build_source_patterns(mesh.n_global, "cpu", dtype)
    assert _same(summed, _loop_summed(prop, monkeypatch))


@pytest.mark.parametrize("dims", [2, 3])
@pytest.mark.parametrize("kind", ["moment_tensor", "explosion"])
def test_moment_sources_alone_are_the_loops(dims, kind, monkeypatch):
    """Only moment tensors (or only explosions): no other kind sets how many
    loads a source has (a 2-D moment tensor counted one load once, its rows
    then zero)."""
    mesh = _mesh("quad9", torch.float64) if dims == 2 else _mesh3("hex27", torch.float64)
    n_src = dims
    g = torch.Generator().manual_seed(7)
    pts = ([(40.0 + 30.0 * i, 60.0 + 9.0 * i) for i in range(8)] if dims == 2 else
           [(30.0 + 22.0 * i, 25.0 + 19.0 * i, 60.0 + 9.0 * i) for i in range(8)])
    stamps = [build_moment_stamp(mesh, *p) for p in pts]
    stamps = [s for s in stamps if type(s) is not P.EdgeStamp]
    k = 1 if kind == "explosion" else 3 * (dims - 1)
    pays = [tuple(float(v) for v in torch.randn(k, generator=g)) for _ in stamps]
    prop = _prop(mesh, n_src, stamps, [kind] * len(stamps), pays)
    rows = P._point_rows(mesh, stamps, prop.source_kinds, pays, None, n_src)
    G, Ws = prop._loop_rows()
    assert rows is not None and torch.equal(rows[0], G) and _same(rows[1], Ws)
    assert all(bool(W.abs().max() > 0) for W in Ws)
    assert _same(prop._build_source_patterns(mesh.n_global, "cpu", torch.float64),
                 _loop_summed(prop, monkeypatch))


def test_a_3d_stamp_without_derivatives_takes_the_loop():
    """A moment tensor needs the basis derivatives; a stamp built without them
    (PropSEM's own Hex8 receiver stamps) leaves the rows to the loop, which
    refuses it as before."""
    mesh = _mesh3("hex8", torch.float64)
    s = build_point_stamp(mesh, 100.0, 90.0, 70.0)
    bare = P.PointStamp3D(elem_id=s.elem_id, w_gamma=s.w_gamma, w_eta=s.w_eta,
                          w_xi=s.w_xi)
    assert P._point_rows(mesh, [bare], ["explosion"], [(1.0,)], None, 3) is None
    assert P._point_rows(mesh, [bare], ["force"], [(1.0, 0.0, 2.0)], None, 3) is not None
    # 2-D and 3-D stamps in one list: the loop
    mesh2 = _mesh("quad4", torch.float64)
    assert P._point_rows(mesh, [s, build_point_stamp(mesh2, 100.0, 90.0)],
                         ["scalar"] * 2, [(1.0,)] * 2, None, 3) is None


_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", _DEVICES)
def test_the_media_of_a_fluid_solid_equation_are_the_loops(device, monkeypatch):
    # field 0 lives in the "fluid" elements, fields 1 and 2 in the rest (on the
    # mesh's device: a cuda mesh keeps its stamps and media there)
    mesh = _mesh("quad9", torch.float32, device)
    fluid = torch.zeros(mesh.n_elements, dtype=torch.bool, device=device)
    fluid[::3] = True
    alive = [fluid, ~fluid, ~fluid]
    g = torch.Generator().manual_seed(3)
    pts = _points(20, 4)
    stamps = [build_point_stamp(mesh, *xz) for xz in pts]
    pays = [tuple(float(v) for v in torch.randn(3, generator=g)) for _ in pts]
    prop = _prop(mesh, 3, stamps, ["force"] * len(pts), pays, alive)
    rows = P._point_rows(mesh, stamps, prop.source_kinds, pays, alive, 3)
    G, Ws = prop._loop_rows()
    assert rows is not None and torch.equal(rows[0], G.cpu())
    assert _same(rows[1], [W.cpu() for W in Ws])
    assert _same(prop._build_source_patterns(mesh.n_global, mesh.ibool.device, torch.float32),
                 _loop_summed(prop, monkeypatch))


def test_the_loop_keeps_what_only_it_handles(monkeypatch):
    mesh = _mesh("quad4", torch.float64)
    stamps, kinds, pays = _sources(mesh, 2)
    # an explosion on an element corner is an EdgeStamp: every source goes the loop way
    edge = build_moment_stamp(mesh, 120.0, 60.0)
    assert type(edge) is P.EdgeStamp
    prop = _prop(mesh, 2, stamps + [edge], kinds + ["explosion"], pays + [(1.0,)])
    assert prop._point_rows() is None and prop._summed_rows(torch.float64) is None
    assert _same(prop._build_source_patterns(mesh.n_global, "cpu", torch.float64),
                 _loop_summed(prop, monkeypatch))
    # more components than fields, and a source whose fields all live elsewhere:
    # the loop's refusals, word for word
    prop = _prop(mesh, 2, stamps[:1], ["force"], [(1.0, 2.0, 3.0)])
    with pytest.raises(ValueError, match="has 3 components"):
        prop._build_source_patterns(mesh.n_global, "cpu", torch.float64)
    dead = [torch.zeros(mesh.n_elements, dtype=torch.bool)] * 2
    prop = _prop(mesh, 2, stamps[:1], ["force"], [(1.0, 0.0)], dead)
    with pytest.raises(ValueError, match="none of which lives there"):
        prop._build_source_patterns(mesh.n_global, "cpu", torch.float64)


def test_the_cache_builds_once_while_the_sources_stand(monkeypatch):
    mesh = _mesh("quad4", torch.float32)
    stamps, kinds, pays = _sources(mesh, 2)
    calls = []
    point_rows = P._point_rows
    monkeypatch.setattr(P, "_point_rows", lambda *a: calls.append(1) or point_rows(*a))
    cache = {}
    first = _prop(mesh, 2, stamps, kinds, pays, cache=cache)
    want = first._build_source_patterns(mesh.n_global, "cpu", torch.float32)
    assert len(calls) == 1
    # a new propagator over the same stamps (an owner's next call): nothing rebuilt
    again = _prop(mesh, 2, stamps, kinds, pays, cache=cache)
    got = again._build_source_patterns(mesh.n_global, "cpu", torch.float32)
    assert len(calls) == 1 and _same(got, want)
    # what a call hands out is its own: scaling it in place leaves the next call's alone
    got[0].mul_(3.0)
    third = _prop(mesh, 2, stamps, kinds, pays, cache=cache)
    assert _same(third._build_source_patterns(mesh.n_global, "cpu", torch.float32), want)
    assert len(calls) == 1
    # a payload changes: rebuilt, and as a propagator without the cache builds it
    pays2 = [tuple(2.0 * v for v in p) for p in pays]
    moved = _prop(mesh, 2, stamps, kinds, pays2, cache=cache)
    fresh = _prop(mesh, 2, stamps, kinds, pays2)
    assert _same(moved._build_source_patterns(mesh.n_global, "cpu", torch.float32),
                 fresh._build_source_patterns(mesh.n_global, "cpu", torch.float32))
    assert len(calls) == 3                     # the cached one once, the fresh one once
    # other stamps (a new geometry): rebuilt
    other = _prop(mesh, 2, stamps[1:] + stamps[:1], kinds, pays2, cache=cache)
    other._build_source_patterns(mesh.n_global, "cpu", torch.float32)
    assert len(calls) == 4


def _held(o):
    """Every tensor in a nest of dicts, lists and tuples."""
    if torch.is_tensor(o):
        return [o]
    o = list(o.values()) if isinstance(o, dict) else o
    return [t for v in o for t in _held(v)] if isinstance(o, (list, tuple)) else []


@pytest.mark.parametrize("device", _DEVICES)
def test_what_is_kept_follows_the_sources_and_stays_off_the_gpu(device, monkeypatch):
    """The full-length host vector it once kept cost a one-source call on a 321^3
    mesh 37 ms and 400 MB; the rows it kept on the GPU, 25 MB at 10 000 sources."""
    mesh = _mesh3("hex27", torch.float32, device)
    stamps, kinds, pays = _sources3(mesh, 3)
    for sel in (range(1), range(P._FEW_SOURCES), range(P._FEW_SOURCES + 1),
                range(len(stamps))):
        cache = {}
        prop = _prop(mesh, 3, *([v[k] for k in sel] for v in (stamps, kinds, pays)),
                     cache=cache)
        got = prop._build_source_patterns(mesh.n_global, device, torch.float32)
        assert all(t.device.type == device for t in got)
        assert _same(got, _loop_summed(prop, monkeypatch))
        kept = _held(cache)
        assert bool(kept) == (len(sel) > P._FEW_SOURCES)      # a few: the loop, uncached
        assert all(t.device.type == "cpu" for t in kept)
        assert all(t.numel() <= len(sel) * (NO + 1) ** 3 < mesh.n_global for t in kept)


@pytest.mark.parametrize("dims", [2, 3])
def test_the_acquisition_reads_every_coordinate_as_coords_does(dims):
    """PropSEM turns grid indices into metres for all points at once
    (``_coords_rows``): the same floats as ``_coords`` row by row, for integer,
    float32 and float64 indices."""
    from sweep.sem import AcousticSEM3D, PropSEM
    from sweep.sem.equations.acoustic_potential2d import AcousticPotentialSEM2D
    eq, shape = ((AcousticPotentialSEM2D, (21, 33)) if dims == 2
                 else (AcousticSEM3D, (9, 9, 9)))
    p = PropSEM(eq, shape=shape, dh=12.5, dt=1e-3, nt=10, n_order=NO, abcn=NO,
                f_dominant=8.0, dev="cpu", impl="eager")
    assert any(p._pad0)                       # the shift to the padded grid is on
    g = torch.Generator().manual_seed(5)
    base = torch.rand(50, dims, generator=g, dtype=torch.float64) * 8.0
    for rows in (base.long(), base.float(), base, base.numpy()):
        want = [p._coords(r) for r in torch.as_tensor(rows)]
        got = p._coords_rows(rows)
        assert got == want and all(type(v) is float for xz in got for v in xz)
