"""The slots that pick one element copy of each global node, in int64 and in int32.

``first_copies``, ``first_copy_slot`` and ``last_copy_slot`` reduce the flat
element-node slots with ``scatter_reduce``, which takes no int64 on MPS:
``slot_dtype`` makes the reduction int32 there. The int32 path is forced on the CPU
too, so a runner without an Apple GPU checks it, and every result is compared with a
plain Python loop.
"""
import pytest
import torch

import sweep.sem._assembly as A
import sweep.sem.mesh.nodes as N

DEVICES = ["cpu"]
if torch.cuda.is_available():
    DEVICES.append("cuda")
if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
    DEVICES.append("mps")


def _ibool(n_global=60, shape=(23, 3, 3)):
    """Random node numbers; the last three nodes belong to no element."""
    g = torch.Generator().manual_seed(0)
    return torch.randint(0, n_global - 3, shape, generator=g), n_global


def _loop(ibool, n_global, select=None):
    """``(first, last)`` slot of each node; ``numel`` and ``-1`` where it has none."""
    flat = ibool.reshape(-1).tolist()
    first, last = [len(flat)] * n_global, [-1] * n_global
    for slot, node in enumerate(flat):
        if select is None or select[slot]:
            first[node] = min(first[node], slot)
            last[node] = slot
    return torch.tensor(first), torch.tensor(last)


def test_only_mps_reduces_in_int32():
    assert A.slot_dtype(torch.device("mps")) == torch.int32
    for device in ("cpu", "cuda", "cuda:1"):
        assert A.slot_dtype(torch.device(device)) == torch.int64


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [None, torch.int32], ids=["device_dtype", "int32"])
def test_slots_match_a_loop(monkeypatch, device, dtype):
    if dtype is not None:
        for module in (A, N):
            monkeypatch.setattr(module, "slot_dtype", lambda _: dtype)
    ibool, n = _ibool()
    select = torch.rand(ibool.numel(), generator=torch.Generator().manual_seed(1)) < 0.5
    first, last = _loop(ibool, n)
    _, last_selected = _loop(ibool, n, select.tolist())
    assert (last == -1).any() and (last_selected == -1).sum() > (last == -1).sum()

    ib = ibool.to(device)
    for got, want in ((N.first_copy_slot(ib, n), first),
                      (N.last_copy_slot(ib, n), last),
                      (N.last_copy_slot(ib, n, select.to(device)), last_selected)):
        assert got.dtype == torch.int64                    # an index, whatever reduced it
        assert torch.equal(got.cpu(), want)

    mask = torch.zeros(ibool.numel(), dtype=torch.bool)
    mask[first[first < ibool.numel()]] = True
    assert torch.equal(A.first_copies(ib, n).cpu(), mask.reshape(ibool.shape))
