"""Catch float64 on a GPU before a Mac user does.

Apple's MPS backend has no float64: making a float64 tensor on ``mps``, moving
one there, or casting an ``mps`` tensor to float64 raises.  CUDA and the CPU
accept all three, so a stray ``.double()`` or ``dtype=torch.float64`` passes
every Linux test and only breaks on a Mac.  :class:`NoDeviceFloat64` turns that
into a failure on any device: inside it, an aten op that

* returns a float64 / complex128 tensor that is not on the CPU, or
* casts a non-CPU tensor to float64 / complex128 (``x.to("cpu", torch.float64)``
  casts on the source device first, which is the MPS failure even though the
  result lands on the CPU)

raises :class:`DeviceFloat64Error` naming the op and the first sweep frame
that issued it.  float64 on the CPU stays allowed (host-side setup such as
stencil coefficients does it on purpose).

While it runs, ``sweep._float64.float64_device`` answers "the CPU" for every
device, so code that keeps float64 on CUDA for speed takes the host path a Mac
takes, and that path is what gets checked.

It is a dispatch mode, so the backward pass is checked too.  It needs a
non-CPU device to see anything: CUDA, MPS, or ``meta`` (what the self-tests
use, so they run on a CPU-only runner).
"""
from __future__ import annotations

import os
import traceback

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

WIDE = (torch.float64, torch.complex128)
_SWEEP_DIR = os.sep + "sweep" + os.sep
_HERE = os.path.abspath(__file__)


class DeviceFloat64Error(RuntimeError):
    """A float64 tensor would exist on (or be cast on) a non-CPU device."""


def _where():
    """The innermost frame in sweep's source, else the innermost caller frame
    outside torch and this module."""
    # Filtered by file, not by depth: how many frames sit between the caller
    # and __torch_dispatch__ depends on the torch version (none in 2.9).
    frames = [f for f in traceback.extract_stack()
              if os.path.abspath(f.filename) != _HERE and os.sep + "torch" + os.sep not in f.filename]
    for f in reversed(frames):
        if _SWEEP_DIR in f.filename and os.sep + "test" + os.sep not in f.filename:
            return f"{f.filename}:{f.lineno} ({f.name}): {f.line}"
    if frames:
        f = frames[-1]
        return f"{f.filename}:{f.lineno} ({f.name}): {f.line}"
    return "<no Python frame: the backward pass>"


class NoDeviceFloat64(TorchDispatchMode):
    """``with NoDeviceFloat64(): ...`` -- see the module docstring."""

    def __enter__(self):
        import sweep._float64 as f64
        self._prev_force_host, f64._FORCE_HOST = f64._FORCE_HOST, True
        return super().__enter__()

    def __exit__(self, *exc):
        import sweep._float64 as f64
        f64._FORCE_HOST = self._prev_force_host
        return super().__exit__(*exc)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.ops.aten._to_copy.default:
            src, dtype = args[0], kwargs.get("dtype")
            if dtype in WIDE and src.device.type != "cpu" and src.dtype not in WIDE:
                raise DeviceFloat64Error(
                    f"{func} casts a {src.dtype} tensor on {src.device} to {dtype} on that device "
                    f"(MPS has no float64: move it to the CPU first, then cast)\n  at {_where()}")
        out = func(*args, **kwargs)
        for t in tree_leaves(out):
            if isinstance(t, torch.Tensor) and t.dtype in WIDE and t.device.type != "cpu":
                raise DeviceFloat64Error(
                    f"{func} made a {t.dtype} tensor on {t.device} (MPS has no float64)\n  at {_where()}")
        return out
