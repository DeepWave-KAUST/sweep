"""Where float64 work runs for tensors that live on a given device.

Apple's MPS backend has no float64, so a ``.double()`` on an ``mps`` tensor
raises.  Code that wants float64 for accuracy (a stability bound, a matrix
exponential, a rational fit) asks :func:`float64_device` where to do it: the
tensor's own device where float64 exists (CPU, CUDA -- unchanged, no copies),
the CPU on MPS.  Move there, cast, compute, and return in the caller's device
and dtype::

    work = float64_device(x.device)
    y = f(x.detach().to(work).double()).to(device=x.device, dtype=x.dtype)

Move first, then cast: ``x.to("cpu", torch.float64)`` casts on the source
device before moving, which is exactly what fails on MPS.

``test/device_dtype_guard.NoDeviceFloat64`` sets :data:`_FORCE_HOST` while it
runs, so a CUDA test takes the same host path a Mac would.
"""
from __future__ import annotations

import torch

_FORCE_HOST = False      # True: every non-CPU device answers "the CPU" (the test guard)


def float64_device(device) -> torch.device:
    """The device to run float64 work on for tensors on ``device``."""
    d = torch.device(device)
    if d.type == "cpu":
        return d
    if d.type == "mps" or _FORCE_HOST:
        return torch.device("cpu")
    return d


def accumulate_dtype(device) -> torch.dtype:
    """The dtype for a running sum kept ON ``device`` (one add per time step,
    where a round trip to the host each step would cost more than the sum):
    float64 where the device has it, float32 where it does not (MPS)."""
    d = torch.device(device)
    return torch.float64 if float64_device(d) == d else torch.float32
