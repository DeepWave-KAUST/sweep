"""Checkpoints of a checkpointed gradient in pinned host memory, moved off and back onto
the device on a side stream while the steps go on (the c drivers of the globe and the eager
rollout of :mod:`sweep.sem.ckpt_rollout` share it)."""
from __future__ import annotations

import torch


class _Pinned(tuple):
    """A checkpoint's tensors in pinned host memory, with the device they came from."""
    device = None


class _HostCheckpoints:
    """Checkpoints in pinned host memory, the copies off the stepping stream.

    :meth:`put` copies a part's state into a device staging buffer on the current
    stream (the one the C entries step on: the bindings run them on PyTorch's current
    stream) and sends the staging buffer to the host on a side stream, so the next chunk
    steps while the transfer runs; the next :meth:`put` of the part waits for it before
    reusing the buffer. :meth:`replay` hands the backward its checkpoints from the last
    one, each loaded on the side stream into one of two device buffers while the chunk
    before it replays. The checkpoints are the same bits as device copies; the device
    holds one state per part (two in the backward) instead of one per chunk."""

    def __init__(self):
        self._side, self._stage, self._sent = {}, {}, {}

    def _stream(self, dev):
        if dev not in self._side:
            self._side[dev] = torch.cuda.Stream(device=dev)
        return self._side[dev]

    def put(self, key, ts):
        dev = ts[0].device
        cur, side = torch.cuda.current_stream(dev), self._stream(dev)
        stage = self._stage.get(key)
        if stage is None:
            stage = self._stage[key] = [torch.empty_like(t) for t in ts]
        if key in self._sent:                   # the last transfer out of this buffer
            cur.wait_event(self._sent[key])
        for b, t in zip(stage, ts):
            b.copy_(t)
        ready = torch.cuda.Event()
        ready.record(cur)
        out = _Pinned(torch.empty(t.shape, dtype=t.dtype, pin_memory=True) for t in ts)
        out.device = dev
        with torch.cuda.stream(side):
            side.wait_event(ready)
            for h, b in zip(out, stage):
                h.copy_(b, non_blocking=True)
        sent = torch.cuda.Event()
        sent.record(side)
        self._sent[key] = sent
        return out

    def end_forward(self):
        """The transfers ordered before anything the current streams do next (the
        staging buffers are freed on them)."""
        for e, b in zip(self._sent.values(), self._stage.values()):
            torch.cuda.current_stream(b[0].device).wait_event(e)
        self._stage.clear()
        self._sent.clear()

    def replay(self, seq):
        """Per element of ``seq`` (a list, one :class:`_Pinned` per part), the device
        copies, ready on the current streams; valid until the next element is asked."""
        bufs, free, ready = {}, {}, {}

        def load(i):
            for j, hp in enumerate(seq[i]):
                key, dev = (j, i % 2), hp.device
                side = self._stream(dev)
                if key not in bufs:
                    bufs[key] = [torch.empty(h.shape, dtype=h.dtype, device=dev) for h in hp]
                with torch.cuda.stream(side):
                    if key in free:                # its last use done
                        side.wait_event(free.pop(key))
                    for b, h in zip(bufs[key], hp):
                        b.copy_(h, non_blocking=True)
                    e = torch.cuda.Event()
                    e.record(side)
                ready[(j, i)] = e

        if seq:
            load(0)
        for i in range(len(seq)):
            if i + 1 < len(seq):
                load(i + 1)
            out = []
            for j, hp in enumerate(seq[i]):
                torch.cuda.current_stream(hp.device).wait_event(ready.pop((j, i)))
                out.append(tuple(bufs[(j, i % 2)]))
            yield out
            for j, hp in enumerate(seq[i]):
                e = torch.cuda.Event()
                e.record(torch.cuda.current_stream(hp.device))
                free[(j, i % 2)] = e
        for dev, side in self._side.items():
            torch.cuda.current_stream(dev).wait_stream(side)
