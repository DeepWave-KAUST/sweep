"""``CUDAOptions(step_launch=...)`` on the compiled Acoustic 2-D and 3-D steps.

'split' (the default) runs the interior box and the CPML band as separate
launches (one ring in 2-D, six slabs in 3-D); 'fused' runs one launch over the
tile.  Both evaluate the same expressions per
cell, so at spatial_order <= 8 records and gradients are bit-identical; at
spatial_order 16 (the runtime-order kernels) the fused adjoint sums its taps in
another order and agrees to float32 rounding.  The geometry puts a receiver on
every source cell and a free surface on two faces, so the ring, the halo cells
next to it and the per-edge pads all enter the comparison.  In 3-D the fused
launch runs the shell kernel over every cell and the interior box's cells on the
interior kernel's own body, so it is bit-identical at every order.
"""
import numpy as np
import pytest
import torch

from sweep.equations import Acoustic, Acoustic3D, AcousticVRZ
from sweep.propagator.options import BoundarySaving, CUDAOptions, Ckpt, Full
from sweep.propagator.torch import PropTorch
from sweep.signal import ricker

NZ, NX, NT, DH, DT, ABCN = 48, 56, 300, 10.0, 1e-3, 10

DEVICES = [pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs CUDA")), "cpu"]
MEMORY = {"full": Full, "bs": BoundarySaving, "ckpt": Ckpt}


def _run(dev, step_launch, so=8, fs=False, memory="full", topography=None):
    """Record, vp gradient and wavelet gradient of a 2-shot call."""
    prop = PropTorch(Acoustic(spatial_order=so, device=dev, backend="torch"), backend="torch",
                     impl="c", memory=MEMORY[memory](), shape=(NZ, NX), abcn=ABCN, dh=DH, dt=DT,
                     nt=NT, source_type=["h1"], receiver_type=["h1"], dev=dev, free_surface=fs,
                     topography=topography, cuda_options=CUDAOptions(step_launch=step_launch))
    if prop.impl != "c":
        pytest.skip(f"impl='c' is not available on {dev}")
    rng = np.random.default_rng(0)
    vp = torch.tensor(2000 + 500 * rng.random((NZ, NX)), dtype=torch.float32, device=dev,
                      requires_grad=True)
    t = np.arange(NT, dtype=np.float32) * DT - 0.08
    wav = torch.tensor(ricker(t, f=15.0).astype(np.float32), device=dev, requires_grad=True)
    src = np.array([[12, 3], [40, 3]], dtype=np.int64)
    rx = np.arange(2, NX - 2, 3, dtype=np.int64)
    rec = np.stack([np.stack([rx, np.full_like(rx, 3)], 1)] * 2)
    rec[:, 0] = src                       # a receiver on each source cell
    out = prop(wav, src, rec, models=[vp])
    out.pow(2).sum().backward()
    return out.detach().cpu(), vp.grad.cpu(), wav.grad.cpu()


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("memory", ["full", "bs", "ckpt"])
@pytest.mark.parametrize("fs", [False, ["top", "left"]], ids=["nofs", "top+left"])
@pytest.mark.parametrize("so", [4, 8])
def test_fused_is_bit_identical_to_split(dev, so, fs, memory):
    a = _run(dev, "split", so, fs, memory)
    b = _run(dev, "fused", so, fs, memory)
    for x, y, name in zip(a, b, ("record", "vp grad", "wavelet grad")):
        assert torch.count_nonzero(x) > 0, name
        assert torch.equal(x, y), f"{name}: max |diff| {float((x - y).abs().max()):.3e}"


@pytest.mark.parametrize("dev", DEVICES)
def test_fused_with_topography(dev):
    topo = (2 + 3 * np.sin(np.linspace(0, 3, NX))).astype(np.int64)
    a = _run(dev, "split", topography=topo)
    b = _run(dev, "fused", topography=topo)
    for x, y in zip(a, b):
        assert torch.equal(x, y)


@pytest.mark.parametrize("dev", DEVICES)
def test_fused_spatial_order_16_agrees_to_rounding(dev):
    a = _run(dev, "split", so=16)
    b = _run(dev, "fused", so=16)
    assert torch.equal(a[0], b[0])        # the forward is the same arithmetic
    for x, y in zip(a[1:], b[1:]):
        rel = float((x - y).norm() / x.norm())
        assert rel < 1e-5, rel


def test_step_launch_default_and_memory_rebuild():
    kw = dict(shape=(NZ, NX), abcn=ABCN, dh=DH, dt=DT, nt=NT, source_type=["h1"],
              receiver_type=["h1"], dev="cpu", impl="c", backend="torch")
    eq = Acoustic(spatial_order=4, device="cpu", backend="torch")
    p = PropTorch(eq, **kw)
    if p.impl != "c":
        pytest.skip("impl='c' is not available on cpu")
    assert p.step_launch == "split"
    # memory= rebuilds the cuda options from the memory request; step_launch survives
    assert PropTorch(eq, memory=Full(), cuda_options=CUDAOptions(step_launch="fused"),
                     **kw).step_launch == "fused"
    assert PropTorch(eq, cuda_options=CUDAOptions(memory=Full(), step_launch="fused"),
                     **kw).step_launch == "fused"
    assert PropTorch(eq, step_launch="fused", **kw).step_launch == "fused"


def test_step_launch_refused():
    kw = dict(shape=(NZ, NX), abcn=ABCN, dh=DH, dt=DT, nt=NT, source_type=["h1"],
              receiver_type=["h1"], dev="cpu", backend="torch")
    eq = Acoustic(spatial_order=4, device="cpu", backend="torch")
    probe = PropTorch(eq, impl="c", **kw)
    if probe.impl != "c":
        pytest.skip("impl='c' is not available on cpu")
    with pytest.raises(ValueError, match="'split' or 'fused'"):
        PropTorch(eq, impl="c", cuda_options=CUDAOptions(step_launch="single"), **kw)
    vrz = AcousticVRZ(spatial_order=4, device="cpu", backend="torch")
    with pytest.raises(NotImplementedError, match="Acoustic and Acoustic3D"):
        PropTorch(vrz, impl="c", cuda_options=CUDAOptions(step_launch="fused"), **kw)
    with pytest.raises(ValueError):
        PropTorch(eq, impl="eager", step_launch="fused", **kw)


# ---------------------------------------------------------------- 3-D
NZ3, NY3, NX3, NT3, ABCN3 = 22, 18, 24, 150, 8


def _run3(dev, step_launch, so=8, fs=False, memory="full", topography=None):
    """Record, vp gradient and wavelet gradient of a 2-shot Acoustic3D call."""
    prop = PropTorch(Acoustic3D(spatial_order=so, device=dev, backend="torch"), backend="torch",
                     impl="c", memory=MEMORY[memory](), shape=(NZ3, NY3, NX3), abcn=ABCN3, dh=DH,
                     dt=DT, nt=NT3, source_type=["h1"], receiver_type=["h1"], dev=dev,
                     free_surface=fs, topography=topography,
                     cuda_options=CUDAOptions(step_launch=step_launch))
    if prop.impl != "c":
        pytest.skip(f"impl='c' is not available on {dev}")
    rng = np.random.default_rng(0)
    vp = torch.tensor(2000 + 500 * rng.random((NZ3, NY3, NX3)), dtype=torch.float32, device=dev,
                      requires_grad=True)
    t = np.arange(NT3, dtype=np.float32) * DT - 0.05
    wav = torch.tensor(ricker(t, f=25.0).astype(np.float32), device=dev, requires_grad=True)
    src = np.array([[6, NY3 // 2, 3], [NX3 - 7, NY3 // 2 - 3, 3]], dtype=np.int64)
    gx, gy = np.meshgrid(np.arange(2, NX3 - 2, 4), np.arange(2, NY3 - 2, 4), indexing="ij")
    rec1 = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, 3)], 1).astype(np.int64)
    rec = np.stack([rec1] * 2)
    rec[:, 0] = src                       # a receiver on each source cell
    out = prop(wav, src, rec, models=[vp])
    out.pow(2).sum().backward()
    return out.detach().cpu(), vp.grad.cpu(), wav.grad.cpu()


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("memory", ["full", "bs", "ckpt"])
@pytest.mark.parametrize("fs", [False, True], ids=["nofs", "top"])   # 3-D: top face only
@pytest.mark.parametrize("so", [4, 8, 16])
def test_fused_3d_is_bit_identical_to_split(dev, so, fs, memory):
    a = _run3(dev, "split", so, fs, memory)
    b = _run3(dev, "fused", so, fs, memory)
    for x, y, name in zip(a, b, ("record", "vp grad", "wavelet grad")):
        assert torch.count_nonzero(x) > 0, name
        assert torch.equal(x, y), f"{name}: max |diff| {float((x - y).abs().max()):.3e}"


@pytest.mark.parametrize("dev", DEVICES)
def test_fused_3d_with_topography(dev):
    topo = np.full((NY3, NX3), 3, dtype=np.int64)
    topo[NY3 // 3: 2 * NY3 // 3, NX3 // 3: 2 * NX3 // 3] = 1
    a = _run3(dev, "split", topography=topo)
    b = _run3(dev, "fused", topography=topo)
    for x, y in zip(a, b):
        assert torch.equal(x, y)
