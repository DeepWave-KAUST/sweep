import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sweep.equations import ElasticTTI, ElasticTTISG, supports_torch_binding
from sweep.equations.elastic_tti import STIFFNESS_KEYS
from sweep.operators.rsg import RSGDerivative, _build_Lx_kernels, _build_Lz_kernels
from sweep.propagator.options import EagerOptions
from sweep.propagator.torch import PropTorch
from sweep.propagator.options import Full


def _torch_rsg(spatial_order=4, spacing=(10.0, 15.0)):
    op = RSGDerivative(spatial_order=spatial_order, backend="torch")
    op.to_backend(lambda arr, backend, device: torch.from_numpy(arr).float())
    op.set_spacing(spacing)
    return op


def test_rsg_constant_field():
    op = _torch_rsg()
    u = torch.ones(1, 1, 64, 64)
    interior = (slice(None), slice(None), slice(8, -8), slice(8, -8))

    for fn in (op.lx_fwd, op.lz_fwd, op.lx_bwd, op.lz_bwd):
        assert torch.allclose(fn(u)[interior], torch.zeros_like(u[interior]), atol=1e-5)


def test_rsg_linear_fields():
    dz, dx = 10.0, 15.0
    op = _torch_rsg(spacing=(dz, dx))
    z = torch.arange(64, dtype=torch.float32).view(1, 1, 64, 1).expand(1, 1, 64, 64) * dz
    x = torch.arange(64, dtype=torch.float32).view(1, 1, 1, 64).expand(1, 1, 64, 64) * dx
    interior = (slice(None), slice(None), slice(8, -8), slice(8, -8))

    assert torch.allclose(op.lx_fwd(x)[interior], torch.ones_like(x[interior]), atol=1e-4)
    assert torch.allclose(op.lz_fwd(z)[interior], torch.ones_like(z[interior]), atol=1e-4)
    assert torch.allclose(op.lx_fwd(z)[interior], torch.zeros_like(z[interior]), atol=1e-4)
    assert torch.allclose(op.lz_fwd(x)[interior], torch.zeros_like(x[interior]), atol=1e-4)

    assert torch.allclose(op.lx_bwd(x)[interior], torch.ones_like(x[interior]), atol=1e-4)
    assert torch.allclose(op.lz_bwd(z)[interior], torch.ones_like(z[interior]), atol=1e-4)
    assert torch.allclose(op.lx_bwd(z)[interior], torch.zeros_like(z[interior]), atol=1e-4)
    assert torch.allclose(op.lz_bwd(x)[interior], torch.zeros_like(x[interior]), atol=1e-4)


def test_rsg_coefficients_match_thesis_linear_system():
    from sweep.scalars import staggered_grid_coes

    for half_order in (1, 2, 3, 4):
        matrix = np.array(
            [[(2 * m + 1) ** (2 * k + 1) for m in range(half_order)] for k in range(half_order)],
            dtype=np.float64,
        )
        rhs = np.zeros(half_order)
        rhs[0] = 1.0
        expected = np.linalg.solve(matrix, rhs)
        assert np.allclose(staggered_grid_coes(half_order), expected, atol=1e-5)


def test_rsg_forward_backward_shift_relation():
    for half_order in (1, 2, 3, 4):
        for build in (_build_Lx_kernels, _build_Lz_kernels):
            fwd, bwd = build(half_order)
            shifted = np.zeros_like(fwd)
            shifted[:-1, :-1] = fwd[1:, 1:]
            assert np.allclose(shifted, bwd)


def test_elastic_tti_exports_and_binding_flag():
    equation = ElasticTTI(spatial_order=4, device="cpu", backend="torch")
    equation_sg = ElasticTTISG(spatial_order=4, device="cpu", backend="torch")

    assert equation.models == ["vp0", "vs0", "rho", "epsilon", "delta", "gamma", "theta", "phi"]
    assert len(equation.wavefields) == 20
    assert equation.default_source_fields == ["sxx", "szz"]
    assert equation.default_receiver_fields == ["vx", "vz"]
    assert equation_sg.models == equation.models
    assert equation_sg.wavefields == equation.wavefields
    assert equation_sg.default_source_fields == ["sxx", "szz"]
    assert equation_sg.default_receiver_fields == ["vx", "vz"]
    assert supports_torch_binding("ElasticTTI") is False
    assert supports_torch_binding("ElasticTTISG") is True


def test_elastic_tti_bond_rotation_preserves_vti_at_zero_tilt():
    shape = (3, 4)
    C11 = torch.full(shape, 10.0)
    C13 = torch.full(shape, 3.0)
    C33 = torch.full(shape, 8.0)
    C44 = torch.full(shape, 2.0)
    C66 = torch.full(shape, 4.0)
    theta = torch.zeros(shape)
    phi = torch.full(shape, 0.7)

    stiffness = ElasticTTI._bond_rotate(C11, C13, C33, C44, C66, theta, phi)
    expected = {
        "C11": C11,
        "C13": C13,
        "C33": C33,
        "C44": C44,
        "C55": C44,
        "C66": C66,
    }

    for key in STIFFNESS_KEYS:
        reference = expected.get(key, torch.zeros_like(C11))
        assert torch.allclose(stiffness[key], reference, atol=1e-5)


def _tensor_rotation_reference(C11, C13, C33, C44, C66, R):
    """C'_ijkl = R_ip R_jq R_kr R_ls C_pqrs of the VTI tensor, float64 numpy, per cell."""
    pairs = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
    n = C11.size
    V = np.zeros((n, 6, 6))
    V[:, 0, 0] = V[:, 1, 1] = C11
    V[:, 0, 1] = V[:, 1, 0] = C11 - 2.0 * C66
    V[:, 0, 2] = V[:, 2, 0] = V[:, 1, 2] = V[:, 2, 1] = C13
    V[:, 2, 2] = C33
    V[:, 3, 3] = V[:, 4, 4] = C44
    V[:, 5, 5] = C66
    T = np.zeros((n, 3, 3, 3, 3))
    for I, (a, b) in enumerate(pairs):
        for J, (c, d) in enumerate(pairs):
            for p, q in ((a, b), (b, a)):
                for r, s in ((c, d), (d, c)):
                    T[:, p, q, r, s] = V[:, I, J]
    T = np.einsum("nip,njq,nkr,nls,npqrs->nijkl", R, R, R, R, T, optimize=True)
    out = {}
    for key in STIFFNESS_KEYS:
        (i, j), (k, l) = pairs[int(key[1]) - 1], pairs[int(key[2]) - 1]
        out[key] = T[:, i, j, k, l]
    return out


def test_elastic_tti_bond_rotation_matches_tensor_rotation():
    rng = np.random.default_rng(0)
    n = 64
    C33 = rng.uniform(5.0, 20.0, n)
    C44 = rng.uniform(1.0, 4.0, n)
    C11 = C33 * rng.uniform(1.0, 1.4, n)
    C66 = C44 * rng.uniform(1.0, 1.3, n)
    C13 = rng.uniform(1.0, 6.0, n)
    theta = rng.uniform(-1.5, 1.5, n)
    phi = rng.uniform(-3.1, 3.1, n)
    t = lambda a: torch.tensor(a, dtype=torch.float64)
    got = ElasticTTI._bond_rotate(*(t(a) for a in (C11, C13, C33, C44, C66, theta, phi)))
    R = ElasticTTI._bond_rotation_matrix_torch(t(theta), t(phi)).numpy()
    ref = _tensor_rotation_reference(C11, C13, C33, C44, C66, R)
    for key in STIFFNESS_KEYS:
        np.testing.assert_allclose(got[key].numpy(), ref[key], rtol=0, atol=1e-12 * C11.max())


def test_elastic_tti_bond_rotation_gradcheck():
    g = torch.Generator().manual_seed(0)
    lo_hi = ((10, 14), (2, 4), (8, 12), (2, 3), (3, 4), (0.2, 1.4), (-3.0, 3.0))
    args = [(lo + (hi - lo) * torch.rand(5, generator=g, dtype=torch.float64)).requires_grad_(True)
            for lo, hi in lo_hi]
    assert torch.autograd.gradcheck(
        lambda *a: torch.stack([v for _, v in sorted(ElasticTTI._bond_rotate(*a).items())]), args)


def test_elastic_tti_bond_rotation_saves_at_most_6x6_per_cell():
    """prepare_models rotates the whole padded grid on every propagator call, so
    the rotation's autograd graph has to stay at the 6x6 Voigt size.  The rank-4
    einsum it replaced saved the 3^4 tensor of every cell, and 3^8 intermediates
    when torch contracted it without opt_einsum (about 20 s and 124 GB on a
    2048^2 grid)."""
    n = 50
    g = torch.Generator().manual_seed(0)
    args = [(1.0 + torch.rand(n, generator=g, dtype=torch.float64)).requires_grad_(True) for _ in range(7)]
    saved = []

    def pack(t):
        saved.append(t.numel())
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        ElasticTTI._bond_rotate(*args)
    assert max(saved) <= 36 * n


def _elastic_tti_problem(equation_cls=ElasticTTI, *, free_surface=False):
    nt = 10
    dt = 5e-4
    dh = 10.0
    shape = (20, 24)
    dev = torch.device("cpu")
    is_sg = equation_cls is ElasticTTISG
    equation = equation_cls(spatial_order=4, device=dev, backend="torch")
    solver = PropTorch(
        equation,
        shape=shape,
        dev=dev,
        dh=dh,
        dt=dt,
        nt=nt,
        abcn=4,
        free_surface=free_surface,
        source_type=["sxx", "szz"],
        receiver_type=["vx", "vy", "vz"],
        pml_type="cpmls" if is_sg else "cpmlr",
        backend="torch",
        impl="eager",
        eager_options=EagerOptions(use_compile=False),
        memory=Full(),
    )

    t = np.arange(nt, dtype=np.float32) * dt - 0.003
    wavelet = 1e5 * (1.0 - 2.0 * (np.pi * 25.0 * t) ** 2) * np.exp(-(np.pi * 25.0 * t) ** 2)
    source_z = 5 if free_surface else shape[0] // 2
    sources = np.array([[shape[1] // 2, source_z]], dtype=np.int64)
    rec_x = np.arange(4, shape[1] - 4, 4, dtype=np.int64)
    rec_z = np.full_like(rec_x, source_z)
    receivers = np.stack([rec_x, rec_z], axis=1)[None]

    models = [
        torch.full(shape, 2400.0, requires_grad=True),
        torch.full(shape, 1200.0, requires_grad=True),
        torch.full(shape, 2000.0, requires_grad=True),
        torch.full(shape, 0.12),
        torch.full(shape, 0.04),
        torch.full(shape, 0.08),
        torch.full(shape, 0.25),
        torch.full(shape, 0.15),
    ]
    return solver, wavelet.astype(np.float32), sources, receivers, models


@pytest.mark.parametrize("equation_cls", [ElasticTTI, ElasticTTISG])
def test_elastic_tti_free_surface_raises(equation_cls):
    """The isotropic image method is wrong for an anisotropic medium; the
    propagator refuses free_surface on TTI (see test_aniso_free_surface_guard)."""
    with pytest.raises(NotImplementedError, match="anisotropic"):
        _elastic_tti_problem(equation_cls, free_surface=True)


@pytest.mark.parametrize("equation_cls", [ElasticTTI, ElasticTTISG])
@pytest.mark.parametrize("free_surface", [False])
def test_elastic_tti_short_forward_and_gradient_are_finite(equation_cls, free_surface):
    solver, wavelet, sources, receivers, models = _elastic_tti_problem(equation_cls, free_surface=free_surface)

    record = solver(wavelet, sources, receivers, models=models)
    assert record.shape == (1, wavelet.shape[0], receivers.shape[1], 3)
    assert torch.isfinite(record).all()

    loss = record.square().sum()
    loss.backward()
    assert models[0].grad is not None
    assert torch.isfinite(models[0].grad).all()
    assert models[0].grad.abs().max() > 0


# ---------------------------------------------------------------------------
# Body-force source: rho gradient (CUDA) must match the eager reference
# ---------------------------------------------------------------------------

# Not `try: import sweep._C; hasattr(...) except Exception` -- that spelling
# turns a COMPILE FAILURE into a skip, because sweep._C is a lazy shim whose
# attribute access triggers the JIT.
from conftest import requires_binding


@requires_binding("elastic_tti_sg2d_backward")
@pytest.mark.parametrize("source_type,tag", [(["vz"], "body force"),
                                             (["sxx", "szz"], "explosion")])
def test_tti_sg_rho_gradient_matches_eager_for_body_force(source_type, tag):
    """The rho imaging correlates the adjoint velocity with v(it)-v(it+1).  At a
    body-force source cell that difference still carries the injected amplitude,
    which is rho-independent, so the CUDA adjoint must subtract it back out
    (``add_body_force_rho_grad_correction``).  Without the compensation the rho
    gradient came out ANTI-correlated with the reference (cos ~ -0.28) for a vz
    source, while vp0/vs0 stayed perfect — hence the per-parameter check."""
    from sweep.propagator.options import EagerOptions

    dev = "cuda"
    nz, nx, dh, dt, nt, abcn = 60, 90, 20.0, 1.4e-3, 400, 20
    t = np.arange(nt, dtype=np.float32) * dt - 0.5
    wavelet = (1e4 * (1 - 2 * (np.pi * 3.0 * t) ** 2)
               * np.exp(-((np.pi * 3.0 * t) ** 2))).astype(np.float32)
    src = np.array([[nx // 2, 4]], dtype=np.int64)[None]
    rx = np.arange(5, nx - 5, 2, dtype=np.int64)
    rec = np.stack([rx, np.full_like(rx, 4)], axis=1)[None]
    base = [2600.0, 1500.0, 2100.0, 0.12, 0.06, 0.05, 0.3, 0.0]

    def _grads(impl, adjoint_weight=None):
        eq = ElasticTTISG(spatial_order=4, device=dev, backend="torch")
        kw = dict(shape=(nz, nx), dh=dh, dt=dt, nt=nt, abcn=abcn, device=dev,
                  impl=impl, source_type=source_type,
                  receiver_type=["vx", "vz"], pml_type="cpmls")
        solver = (PropTorch(eq, use_ckpt=False,
                            eager_options=EagerOptions(use_compile=False), **kw)
                  if impl == "eager" else
                  PropTorch(eq, use_ckpt=False,
                            boundary_saving_config={"enabled": False}, **kw))
        models = [torch.full((nz, nx), v, device=dev, requires_grad=True) for v in base]
        out = solver(wavelet, src, rec, models=models)
        if adjoint_weight is None:
            torch.manual_seed(1)
            adjoint_weight = torch.randn_like(out)
        (out * adjoint_weight).sum().backward()
        torch.cuda.synchronize()
        return [m.grad.detach() for m in models], adjoint_weight

    eager, aw = _grads("eager")
    cuda, _ = _grads("c", aw)
    for i, name in enumerate(["vp0", "vs0", "rho"]):
        a, b = eager[i].flatten(), cuda[i].flatten()
        cos = float(a @ b / max(float(a.norm() * b.norm()), 1e-30))
        assert cos > 0.99, f"{tag}: grad {name} cos={cos:.4f} (CUDA vs eager)"


def test_tti_sg_sxz_receiver_records_the_shear_stress_of_the_step():
    """A receiver on sxz reads the sxz wavefield at its own cell, in the step
    that vx, vz and szz are read."""
    from sweep.propagator.options import EagerOptions, Full

    nz, nx, nt, step = 24, 28, 60, 50
    eq = ElasticTTISG(spatial_order=4)
    prop = PropTorch(eq, shape=(nz, nx), dh=10.0, dt=1.0e-3, nt=nt, abcn=6, dev="cpu", impl="eager",
                     memory=Full(), source_type=["vz"], receiver_type=["vx", "sxz", "szz"],
                     eager_options=EagerOptions(use_compile=False))
    x, z = np.meshgrid(np.arange(nx), np.arange(nz))
    t = np.arange(nt) * 1.0e-3 - 0.03
    wavelet = ((1 - 2 * (np.pi * 25.0 * t) ** 2) * np.exp(-((np.pi * 25.0 * t) ** 2))).astype(np.float32)
    models = [torch.full((nz, nx), v) for v in (2600.0, 1500.0, 2100.0, 0.2, 0.1, 0.05, 0.5, 0.0)]
    with torch.no_grad():
        record, snap = prop(wavelet, np.array([[nx // 2, nz // 2]]), np.stack([x.ravel(), z.ravel()], -1)[None],
                            models=models, return_wavefield=True, snapshot_times=[step])
    z0, _, x0, _ = prop.pad
    for i, name in enumerate(("vx", "sxz", "szz")):
        field = snap[0, eq.wavefields.index(name), 0, 0][z0:z0 + nz, x0:x0 + nx]
        assert field.abs().max() > 0
        torch.testing.assert_close(record[0, step, :, i].reshape(nz, nx), field, rtol=0, atol=0)


@requires_binding("elastic_tti_sg2d_backward")
@pytest.mark.parametrize("mode", ["full", "bs", "ckpt"])
@pytest.mark.parametrize("receivers", [["sxz"], ["vx", "vz", "sxz", "szz"]])
def test_tti_sg_sxz_receiver_record_and_gradient_match_eager(receivers, mode, monkeypatch):
    """impl='c' against the eager step in float64: record and every model gradient.
    The residual of a stress receiver enters the compiled adjoint negated; sxz
    must be treated as the normal stresses are.

    Eager casts its inputs to float32, so the reference runs with that float32
    replaced, as in test_free_surface_row_gradient_scale.py."""
    import sweep.operators.torch as ops
    import sweep.propagator._torch_eager as te
    from sweep.propagator.options import BoundarySaving, Ckpt, EagerOptions, Full
    from test_free_surface_row_gradient_scale import _to64, _Torch64

    nz, nx, dt, nt = 48, 56, 1.0e-3, 300
    t = np.arange(nt) * dt - 0.12
    wavelet = 1e4 * (1 - 2 * (np.pi * 8.0 * t) ** 2) * np.exp(-((np.pi * 8.0 * t) ** 2))
    src = np.array([[nx // 2, 6]])
    rx = np.arange(6, nx - 6, 2)
    rec = np.stack([rx, np.full_like(rx, 30)], axis=1)[None]
    depth = np.linspace(0.0, 1.0, nz)[:, None] * np.ones(nx)
    values = [2400 + 400 * depth, 1300 + 250 * depth, 2000 + 200 * depth, 0.15 + 0.05 * depth,
              0.05 + 0.03 * depth, 0.04 + 0.02 * depth, 0.4 + 0.2 * depth, 0.2 + 0.1 * depth]
    scale = torch.tensor([1.0 if f.startswith("v") else 1e-6 for f in receivers], device="cuda")

    def run(impl, dtype):
        kw = dict(shape=(nz, nx), dh=10.0, dt=dt, nt=nt, abcn=16, dev="cuda", impl=impl,
                  source_type=["vz"], receiver_type=receivers, pml_type="cpmls")
        eq = ElasticTTISG(spatial_order=4, device="cuda", backend="torch")
        if impl == "eager":
            prop = PropTorch(eq, memory=Full(), eager_options=EagerOptions(use_compile=False), **kw)
            if dtype == torch.float64:
                _to64(prop._backend_impl.equation, set())
        else:
            memory = {"full": Full(), "bs": BoundarySaving(), "ckpt": Ckpt(mode="chunk", chunks=20)}[mode]
            prop = PropTorch(eq, memory=memory, **kw)
        models = [torch.tensor(v, dtype=dtype, device="cuda", requires_grad=True) for v in values]
        out = prop(torch.tensor(wavelet, dtype=dtype, device="cuda"), src, rec, models=models)
        assert out.dtype == dtype
        (out * scale.to(out.dtype)).pow(2).sum().backward()
        return out.detach().double(), [m.grad.double() for m in models]

    single, _ = run("eager", torch.float32)
    with monkeypatch.context() as patch:
        conv = ops._conv_stencil
        patch.setattr(te, "torch", _Torch64())
        patch.setattr(ops, "_conv_stencil", lambda u, k, *a, **kw: conv(u, k.to(u.dtype), *a, **kw))
        ref, ref_grads = run("eager", torch.float64)
    assert not torch.equal(ref, single)                     # the reference did not step in float32
    got, got_grads = run("c", torch.float32)
    errors = {"record " + f: float((got[..., i] - ref[..., i]).norm() / ref[..., i].norm())
              for i, f in enumerate(receivers)}
    names = [m.name for m in ElasticTTISG.MODEL_SPECS]
    errors.update({n: float((a - b).norm() / b.norm()) for n, a, b in zip(names, got_grads, ref_grads)})
    print(receivers, mode, {k: f"{v:.1e}" for k, v in errors.items()})
    assert max(errors.values()) < 1e-4, errors


# ---------------------------------------------------------------------------
# RSG checkerboard suppression (source/receiver binomial stencil)
# ---------------------------------------------------------------------------

def test_rsg_checkerboard_stencil_contract():
    """ElasticTTI (RSG) exposes a 3x3 binomial source/receiver stencil by
    default; the axis-aligned SG variant must NOT inherit it."""
    eq = ElasticTTI(spatial_order=4)
    k = eq.source_receiver_stencil
    assert k is not None and tuple(k.shape) == (3, 3)
    assert abs(float(k.sum()) - 1.0) < 1e-6
    # exact zero response to the (-1)^(i+j) checkerboard mode
    sign = np.array([[1.0, -1.0, 1.0], [-1.0, 1.0, -1.0], [1.0, -1.0, 1.0]])
    assert abs(float((np.asarray(k) * sign).sum())) < 1e-7
    assert ElasticTTI(spatial_order=4, checkerboard_smoothing=False).source_receiver_stencil is None
    assert ElasticTTISG(spatial_order=4).source_receiver_stencil is None


def test_rsg_traces_match_sg_with_smoothing():
    """With the default smoothing the RSG receiver traces must agree with the
    axis-aligned SG reference; the legacy raw sampling (smoothing off) is
    dominated by the checkerboard mode away from the strong-radiation
    direction and must NOT be this close."""
    shape = (120, 120)
    dh, dt, nt, abcn = 5.0, 5e-4, 240, 16
    f0, delay = 20.0, 0.05
    t = np.arange(nt, dtype=np.float32) * dt - delay
    wavelet = (1e3 * (1 - 2 * (np.pi * f0 * t) ** 2)
               * np.exp(-((np.pi * f0 * t) ** 2))).astype(np.float32)
    nz, nx = shape
    src = np.array([[nx // 2, nz // 2]], dtype=np.int64)
    # receivers below (vz-strong) and horizontal (vz-weak, checkerboard-prone)
    rec = np.array([[[nx // 2, nz // 2 + 25], [nx // 2 + 25, nz // 2]]], dtype=np.int64)

    def _models():
        vals = [2500.0, 1300.0, 2000.0, 0.20, 0.08, 0.0, 0.5236, 0.0]
        return [torch.full(shape, v) for v in vals]

    def _run(eq):
        solver = PropTorch(
            eq, shape, dh=dh, dt=dt, nt=nt, abcn=abcn, device="cpu",
            impl="eager", eager_options=EagerOptions(use_compile=False),
            memory=Full(), pml_type=eq.default_pml_type,
            source_type=["vz"], receiver_type=["vz"], backend="torch",
        )
        with torch.no_grad():
            out = solver(wavelet, src, rec, models=_models())
        return out.detach().squeeze(0).squeeze(-1).T  # (nrec, nt)

    ref = _run(ElasticTTISG(spatial_order=4, device="cpu", backend="torch"))
    on = _run(ElasticTTI(spatial_order=4, device="cpu", backend="torch"))
    off = _run(ElasticTTI(spatial_order=4, device="cpu", backend="torch",
                          checkerboard_smoothing=False))

    for k in range(ref.shape[0]):
        a, b = ref[k], on[k]
        cos_on = float((a * b).sum() / max(float(a.norm() * b.norm()), 1e-30))
        assert cos_on > 0.98, f"receiver {k}: smoothed RSG vs SG cos={cos_on:.4f}"
    # horizontal receiver: raw sampling must be visibly contaminated
    a, b = ref[1], off[1]
    rel_off = float((a - b).norm() / a.norm())
    assert rel_off > 0.3, f"legacy raw sampling unexpectedly clean: rel={rel_off:.3f}"


def test_rsg_stencil_is_backend_neutral():
    """The stencil must be a plain array (not a torch tensor): the jax
    front-end consumes the same property in environments without torch."""
    k = ElasticTTI(spatial_order=4).source_receiver_stencil
    assert isinstance(k, np.ndarray), f"stencil must stay backend-neutral, got {type(k)}"
