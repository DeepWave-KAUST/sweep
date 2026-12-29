"""Eager chunk checkpointing honours ``Ckpt(storage='cpu')``.

The checkpoint keeps every chunk's input wavefield until backward.  The eager
backend used to drop ``storage`` and ``pinned_memory`` on the way in and kept
those inputs on the device regardless, so ``storage='cpu'`` was accepted and
silently ignored: device memory still grew with ``nt``.
"""
import gc

import numpy as np
import pytest
import torch

from sweep.equations import Elastic
from sweep.propagator.options import Ckpt, EagerOptions, Full
from sweep.propagator.torch import PropTorch

N, ABCN = 96, 16
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _prop(dev, storage, chunks=10, pinned=None):
    memory = Full() if storage is None else Ckpt(chunks=chunks, storage=storage, pinned_memory=pinned)
    # Uncompiled: the chunking is outside the step, and compiling costs seconds per propagator.
    return PropTorch(Elastic(spatial_order=4, device=dev), backend="torch", impl="eager", shape=(N, N),
                     dh=10.0, dt=1e-3, abcn=ABCN, dev=dev, source_type=["sxx", "szz"],
                     receiver_type=["vx", "vz"], memory=memory,
                     eager_options=EagerOptions(use_compile=False))


def _run(prop, dev, nt):
    t = np.arange(nt) * 1e-3 - 0.05
    a = (np.pi * 15.0 * t) ** 2
    w = torch.tensor(((1 - 2 * a) * np.exp(-a)).astype(np.float32))
    src = np.array([[N // 2, 8]])
    rx = np.arange(8, N - 8, 4)
    rec = np.stack([rx, np.full(rx.size, 8)], 1)[None]
    models = [torch.full((N, N), v, device=dev, requires_grad=True) for v in (3000.0, 1700.0, 2300.0)]
    return prop(w, src, rec, models=models), models


def _grad(prop, dev, nt):
    d, models = _run(prop, dev, nt)
    return torch.autograd.grad(d.square().sum(), models)


def _host_fields():
    """The tensors in host memory that are as large as a wavefield."""
    gc.collect()
    return [o for o in gc.get_objects() if type(o) is torch.Tensor and o.device.type == "cpu" and o.numel() >= N * N]


def test_storage_and_pinning_reach_the_backend():
    impl = _prop("cpu", "cpu", pinned=False)._backend_impl
    assert (impl.ckpt_storage, impl.ckpt_pinned_memory) == ("cpu", False)
    impl = _prop("cpu", "cpu")._backend_impl
    assert (impl.ckpt_storage, impl.ckpt_pinned_memory) == ("cpu", True)
    assert _prop("cpu", "gpu")._backend_impl.ckpt_storage == "gpu"


def test_the_legacy_keyword_reaches_the_backend():
    p = PropTorch(Elastic(spatial_order=4, device="cpu"), backend="torch", impl="eager", shape=(N, N), dh=10.0,
                  dt=1e-3, abcn=ABCN, dev="cpu", ckpt_storage="cpu", use_compile=False)
    assert p._backend_impl.ckpt_storage == "cpu"


@cuda
@pytest.mark.parametrize("storage,pinned", [("cpu", True), ("cpu", False), ("gpu", None)])
def test_where_the_checkpoints_are_between_forward_and_backward(storage, pinned):
    before = {id(t) for t in _host_fields()}
    d, models = _run(_prop("cuda", storage, pinned=pinned), "cuda", 120)
    held = [t for t in _host_fields() if id(t) not in before]
    if storage == "gpu":
        assert not held
    else:                                      # 12 chunks, five wavefields each at least
        assert len(held) >= 12 * 5
        assert all(t.is_pinned() == pinned for t in held)
    torch.autograd.grad(d.square().sum(), models)


@cuda
@pytest.mark.parametrize("pinned", [True, False])
def test_host_checkpoints_give_the_gradient_of_full_storage(pinned):
    full = _grad(_prop("cuda", None), "cuda", 120)
    device = _grad(_prop("cuda", "gpu"), "cuda", 120)
    host = _grad(_prop("cuda", "cpu", pinned=pinned), "cuda", 120)
    for f, g, h in zip(full, device, host):
        assert float(f.abs().max()) > 0
        assert torch.equal(g, h)
        assert float((f - h).abs().max()) <= 1e-6 * float(f.abs().max())


@cuda
def test_host_checkpoints_keep_device_memory_flat_in_nt():
    peak = {}
    for storage in ("gpu", "cpu"):
        for nt in (100, 400):
            prop = _prop("cuda", storage)
            torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            _grad(prop, "cuda", nt)
            torch.cuda.synchronize()
            peak[storage, nt] = torch.cuda.max_memory_allocated()
    # 30 more chunk inputs: on the device with storage='gpu', in host memory with 'cpu'
    grow_gpu = peak["gpu", 400] - peak["gpu", 100]
    grow_cpu = peak["cpu", 400] - peak["cpu", 100]
    assert grow_gpu > 0, peak
    assert grow_cpu < 0.2 * grow_gpu, peak
