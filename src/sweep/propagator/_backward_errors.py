"""Releasing the backward work an exception leaves queued, before the interpreter exits.

When an exception leaves PyTorch's backward on the CPU, the engine stops on the
thread that called it, and the tasks it had already queued there stay in that
thread's ready queue, holding the part of the graph they reach.  The next
backward on the same thread discards them first.  When none follows on the main
thread, the queue is destroyed with the thread's other locals at exit, after
the interpreter has finalized.  A tensor among them that shares memory with a
NumPy array (``torch.as_tensor`` of an array on the CPU, as the receiver and
source indices are) then takes the GIL to release the array, and the process
aborts: ``Fatal Python error: gilstate_tss_set``, exit code 134.

A hook that calls user code during backward marks the failure with
:func:`release_queued_backward_at_exit`, which runs one trivial backward on the
main thread before the interpreter finalizes.
"""
import atexit

import torch

_registered = False


def _release_queued_backward():
    """Run a trivial CPU backward on this thread, which discards first the
    tasks a failed backward left queued here, while Python is still alive."""
    try:
        with torch.inference_mode(False), torch.enable_grad():
            leaf = torch.zeros((), device="cpu", requires_grad=True)
            (leaf * 1.0).backward()
    except Exception:
        pass


def release_queued_backward_at_exit():
    """Call when an exception is about to leave a backward: the tasks it leaves
    queued are then released before the interpreter finalizes."""
    global _registered
    if not _registered:
        _registered = True
        atexit.register(_release_queued_backward)
