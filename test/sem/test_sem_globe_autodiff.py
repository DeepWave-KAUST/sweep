"""The whole-Earth solver's gradients with respect to everything that is not a modulus: Q, a
source's and the stations' parameters, the rotation, gravity, the ocean's water, the positions
of the mesh's nodes and a radial shift of the model, each against central differences of the
same misfit (eager, float64), and the refusals of the paths that do not have them."""

import functools

import numpy as np
import pytest
import torch

from sweep.propagator.options import EagerOptions
from sweep.sem.globe import (CMTParameters, CMTSolution, ForceParameters, ForceSolution, GlobeOcean,
                             GlobeSEM3D, RadialGravity, Station, StationParameters, cubed_sphere_mesh,
                             ocean_load, prem_ti_on_mesh, q_attenuation, radial_derivative, simulate,
                             time_step)
from sweep.sem.globe.shape import EarthShape, Topography

F64 = torch.float64
EAGER = EagerOptions(use_compile=False)
NT, BAND = 80, (60.0, 60.0 * 10 ** 1.75)
CMT = CMTSolution("toy", 0.0, 40.0, 10.0, 20.0, 150.0, 1e20, -1e20, 2e19, 5e19, -3e19, 1e19)
FORCE = ForceSolution("f", 0.0, 40.0, 10.0, 20.0, 150.0, 0, 1e15, 0.3, -0.5, 0.8)
STATIONS = [Station("XX", "A", 12.0, 24.0, 0.0, 0.0), Station("XX", "B", 4.0, 17.0, 0.0, 20e3)]


@functools.lru_cache(maxsize=1)
def _earth():
    """A coarse elliptical Earth with a smooth topography, its PREM and its time step."""
    lat, lon = np.meshgrid(np.linspace(np.pi / 2, -np.pi / 2, 90),
                           np.linspace(0, 2 * np.pi, 180, endpoint=False), indexing="ij")
    topo = Topography(grid=(1500 * np.cos(2 * lon) * np.cos(lat) - 1500).astype(np.int16),
                      resolution=120.0)
    mesh, region = cubed_sphere_mesh(
        2, n_order=2, shape=EarthShape(ellipticity=True, topography=topo), honor_moho=False,
        layers=[1221500.0, 3480000.0, 5701000.0, 5971000.0, 6151000.0, 6371000.0])
    p = prem_ti_on_mesh(mesh, one_crust=True)
    dt = time_step(mesh, torch.sqrt((p["kappa"] + 4 / 3 * p["mu"]) / p["rho"]))
    return mesh, torch.as_tensor(region == 2), p, topo, dt


def _build(**kw):
    mesh, fluid, p, topo, _ = _earth()
    v = {**{k: p[k] for k in ("rho", "kappa", "mu", "kappah", "muh", "eta")},
         "q": p["qmu"][~fluid], "gravity": True, "rotation": True, "mesh": mesh, "water": None, **kw}
    ocean = ocean_load(v["mesh"], topo)
    if v["water"] is not None:
        ocean = GlobeOcean(ocean.nodes, ocean.normal, v["water"])
    return GlobeSEM3D.build(
        v["mesh"], fluid, v["rho"], v["kappa"], v["mu"], attenuation=q_attenuation(v["q"], BAND),
        transverse=dict(elements=p["tiso"], kappah=v["kappah"], muh=v["muh"], eta=v["eta"]),
        gravity=v["gravity"], rotation=v["rotation"], ocean=ocean)


def _run(eq, source=CMT, stations=STATIONS, **kw):
    return simulate(eq, [source], stations, dt=_earth()[-1], nt=NT, eager_options=EAGER, **kw).seis


@functools.lru_cache(maxsize=1)
def _data():
    with torch.no_grad():
        p = _earth()[2]
        d = _run(_build(mu=1.05 * p["mu"], rho=0.97 * p["rho"]))
        return d, 1.0 / float(((d - _run(_build())) ** 2).sum())


def _check(run, x, steps, tol=1e-6):
    """Every ``x[k]``'s gradient of one misfit of ``run(x)`` (one backward for all) against
    central differences along ``steps[k]``: a tensor (one direction) or a float (each entry)."""
    d, W = _data()
    leaves = {k: v.detach().clone().requires_grad_() for k, v in x.items()}
    ((run(leaves) - d) ** 2).sum().mul(0.5 * W).backward()
    bad = {}
    for k, step in steps.items():
        dirs = ([step] if torch.is_tensor(step) else
                [step * e.reshape(x[k].shape) for e in torch.eye(x[k].numel(), dtype=F64)])
        for i, v in enumerate(dirs):
            with torch.no_grad():
                a, b = (run({**x, k: x[k] + s * v}) for s in (1, -1))
                fd = float(0.25 * W * ((a - b) * (a + b - 2 * d)).sum())   # (chi(a) - chi(b)) / 2
            ad = float((leaves[k].grad * v).sum())
            if not abs(ad - fd) <= tol * abs(fd):
                bad[f"{k}[{i}]"] = (ad, fd, abs(ad - fd) / abs(fd))
    assert not bad, bad


def _hat(mesh, lo, mid, hi):
    """A unit outward displacement of the boundary at ``mid``, zero at its neighbours, uneven
    over the sphere: ``(n_global, 3)``."""
    x = mesh.xyz_global
    rh = x / torch.sqrt((x ** 2).sum(-1, keepdim=True)).clamp_min(1.0)
    r = torch.zeros(mesh.n_global, dtype=F64)
    r[mesh.ibool.reshape(-1)] = torch.as_tensor(mesh.labels["r_ref"]).double().reshape(-1)
    down = (hi - r) / (hi - mid) if hi else torch.ones_like(r)
    return (torch.minimum((r - lo) / (mid - lo), down).clamp(0, 1) * (1 + 0.5 * rh[:, 0]))[:, None] * rh


def test_source_station_q_gravity_and_rotation_from_one_backward():
    mesh, fluid, p, topo, _ = _earth()
    g0 = RadialGravity.prem(one_crust=True)
    c = CMTParameters(CMT, requires_grad=False)

    def run(x):
        src, sta = CMTParameters(CMT, requires_grad=False), StationParameters(STATIONS, requires_grad=False)
        src.moment, src.offset, src.time_shift = x["moment"], x["offset"], x["time_shift"]
        sta.offset, sta.azimuth = x["station"], x["azimuth"]
        q = x["q"] if x["q"].requires_grad else x["q"].clone().requires_grad_()   # one fit for both
        return _run(_build(q=q, rotation=x["rotation"], water=x["water"],
                           gravity=RadialGravity(g0.r, x["g"])), src, sta)

    rand = torch.Generator().manual_seed(0)
    rnd = lambda t: t * (torch.rand(t.shape, generator=rand, dtype=F64) - 0.3)
    z = lambda *n: torch.zeros(n, dtype=F64)
    x = dict(moment=c.moment, offset=z(3), time_shift=c.time_shift, station=z(2, 3), azimuth=z(2),
             q=p["qmu"][~fluid], rotation=torch.tensor(7.292115e-5, dtype=F64),
             water=ocean_load(mesh, topo).water, g=g0.g)
    _check(run, x, dict(moment=0.1 * c.moment, offset=3.0, time_shift=1e-3, station=3.0, azimuth=1e-2,
                        q=1e-4 * rnd(x["q"]), rotation=1e-3 * x["rotation"],
                        water=1e-3 * rnd(x["water"]), g=1e-5 * rnd(x["g"])))


def test_boundaries_and_a_radial_shift_of_the_model():
    """A boundary's depth is a displacement of the mesh's nodes; the model's shift, its fields'
    radial derivative inside the elements."""
    mesh, _, p, _, _ = _earth()
    names = ("surface", "670", "cmb")
    hats = torch.stack([_hat(mesh, 6151e3, 6371e3, None), _hat(mesh, 3480e3, 5701e3, 5971e3),
                        _hat(mesh, 1221.5e3, 3480e3, 5701e3)])
    G = RadialGravity.prem(one_crust=True)

    def run(x):
        shift = lambda k: p[k] - x["dr"] * radial_derivative(mesh, p[k])
        xyz = mesh.xyz_global + torch.einsum("b,bnd->nd", x["boundary"], hats)
        return _run(_build(mesh=mesh.with_nodes(xyz), gravity=G,
                           **{k: shift(k) for k in ("rho", "kappa", "mu", "kappah", "muh")}))

    x = dict(boundary=torch.zeros(len(names), dtype=F64), dr=torch.zeros((), dtype=F64))
    _check(run, x, dict(boundary=3.0, dr=3.0))


def test_radial_derivative_of_a_polynomial():
    mesh = _earth()[0]
    x, y, z = mesh.x_e / 6371e3, mesh.y_e / 6371e3, mesh.z_e / 6371e3
    f = 2.0 * x - 3.0 * y + 0.5 * z                      # degree 1: f / r along the radius
    r = torch.sqrt(x ** 2 + y ** 2 + z ** 2)
    ok = r > 1e-3
    got = radial_derivative(mesh, torch.stack([f, 2 * f])) * 6371e3
    for a, k in zip(got, (1, 2)):
        assert torch.allclose(a[ok], (k * f / r)[ok], atol=1e-10)


def test_point_force_and_time_function():
    stf = torch.exp(-((torch.arange(NT, dtype=F64) * _earth()[-1] - 90.0) / 25.0) ** 2) * 1e4

    def run(x):
        f = ForceParameters(FORCE, requires_grad=False)
        f.force, f.offset = x["force"], x["offset"]
        return _run(EQ, f, time_functions=x["stf"])

    with torch.no_grad():
        EQ = _build()
    x = dict(force=ForceParameters(FORCE).force.detach(), offset=torch.zeros(3, dtype=F64), stf=stf)
    _check(run, x, dict(force=1e14, offset=3.0, stf=0.1 * stf))
    with torch.no_grad():                                # the values are the plain force's
        a, b = _run(EQ, FORCE), _run(EQ, ForceParameters(FORCE))
    assert float((a - b).abs().max()) <= 1e-12 * float(a.abs().max())


def test_density_gravity():
    """``gravity="density"``: g of PREM's density is PREM's g, and rho's gradient has g's."""
    mesh, _, p, _, _ = _earth()
    rand = torch.Generator().manual_seed(1)
    v = p["rho"] * (torch.rand(p["rho"].shape, generator=rand, dtype=F64) - 0.3)
    _check(lambda x: _run(_build(rho=x["rho"], gravity="density")), dict(rho=p["rho"]),
           dict(rho=1e-4 * v))
    sphere, _ = cubed_sphere_mesh(4, n_order=4, honor_moho=False,
                                  layers=[1221500.0, 3480000.0, 5701000.0, 5971000.0, 6151000.0, 6371000.0])
    rho = prem_ti_on_mesh(sphere, one_crust=True)["rho"]
    r = torch.sqrt(sphere.x_e ** 2 + sphere.y_e ** 2 + sphere.z_e ** 2)
    g = RadialGravity.from_density(sphere, rho).at(r, np.asarray(sphere.labels["layer_bounds"]))[0]
    prem = RadialGravity.prem(one_crust=True).at(r)[0]
    assert float((g - prem).abs().max()) < 0.03          # of 10 m/s2


def test_the_two_fits_of_q_agree():
    q = torch.tensor([84.6, 143.0, 312.0, 600.0], dtype=F64).reshape(1, 1, 2, 2)
    many = torch.linspace(80.0, 620.0, 2000, dtype=F64)               # interpolated
    a, b = q_attenuation(q, BAND), q_attenuation(q, BAND, fit="newton")
    c = q_attenuation(torch.cat([q.reshape(-1), many]).reshape(1, 1, 1, -1), BAND, fit="newton")
    for k in ("factor_common", "one_minus_sum_beta", "scale_factor"):
        x, y = getattr(a, k), getattr(b, k)
        assert torch.allclose(x, y, rtol=1e-8, atol=0) and not y.requires_grad
        assert torch.allclose(x.flatten(-3), getattr(c, k).flatten(-3)[..., :4], rtol=1e-8, atol=0)


def test_a_checkpointed_run_keeps_the_stations_gradient():
    with torch.no_grad():
        eq = _build()
    grads = []
    for chunk in (None, 25):
        sta = StationParameters(STATIONS)
        (_run(eq, stations=sta, checkpoint_chunk=chunk) ** 2).sum().backward()
        grads.append(sta.offset.grad)
    assert float((grads[0] - grads[1]).abs().max()) <= 1e-12 * float(grads[0].abs().max())


@pytest.mark.parametrize("name", ["rotation", "RadialGravity", "density", "nodes", "station"])
def test_paths_without_a_gradient_refuse_it(name):
    """``impl='c'`` and ``devices=`` say so instead of returning a record without its graph."""
    mesh = _earth()[0]
    sta, kw = STATIONS, {}
    if name == "rotation":
        kw = dict(rotation=torch.tensor(7e-5, dtype=F64, requires_grad=True))
    elif name == "RadialGravity":
        kw = dict(gravity=RadialGravity.prem(requires_grad=True))
    elif name == "density":
        kw = dict(gravity="density", rho=_earth()[2]["rho"].clone().requires_grad_())
    elif name == "nodes":
        kw = dict(gravity=False, mesh=mesh.with_nodes(mesh.xyz_global.clone().requires_grad_()))
    else:
        sta = StationParameters(STATIONS)
    eq = _build(**kw)
    for path in (dict(impl="c"), dict(devices=["cpu", "cpu"])):
        with pytest.raises(NotImplementedError):
            _run(eq, stations=sta, **path)
    if name in ("RadialGravity", "density"):             # the arrays themselves, gradient or not
        for path in (dict(impl="c"), dict(devices=["cpu", "cpu"])):
            with torch.no_grad(), pytest.raises(NotImplementedError, match="RadialGravity"):
                _run(eq, **path)
    if name == "nodes":
        with pytest.raises(NotImplementedError, match="RadialGravity"):
            _build(mesh=mesh.with_nodes(mesh.xyz_global.clone().requires_grad_()))
