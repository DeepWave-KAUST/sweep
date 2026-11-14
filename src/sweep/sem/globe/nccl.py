"""NCCL point-to-point called directly (ctypes) for the shares a decomposed whole Earth
sums every step under ``torchrun`` (:mod:`sweep.sem.globe.dd`).

A ``torch.distributed`` collective costs 60-100 µs of CPU per call -- on an A100 the whole
of a small part's step, so with two of them a step the CPU, not the GPU, set the pace --
while NCCL's own calls cost a few. The library is the one torch has loaded
(``libnccl.so.2``); one communicator per process and device over the default group's
ranks, made on first use (its unique id broadcast through ``torch.distributed``) and kept.
For ``impl='c'`` its operations run on a stream of their own, of the highest priority -- at
the same priority the GPU hands out all of a big kernel's blocks before a later kernel's, so
the messages sent while the inner elements' work runs would wait for its end -- after an
event of the caller's stream; the caller's stream waits for them with another
(:meth:`Exchange.start`, :meth:`Exchange.wait`). The eager parts, which overlap nothing, run
them on the caller's stream (:meth:`Exchange.run`): a CUDA graph captured there holds them
like any kernel, so a chunk of steps replays without the CPU.
"""
from __future__ import annotations

import ctypes

import torch

_TYPES = {torch.float32: 7, torch.float64: 8}      # ncclFloat32, ncclFloat64


class _UniqueId(ctypes.Structure):
    _fields_ = [("internal", ctypes.c_byte * 128)]


_LIB = []
_COMMS = {}


def library():
    """The NCCL library torch loaded, its entry points typed; ``None`` if it cannot be
    opened (a torch with NCCL linked in statically)."""
    if not _LIB:
        try:
            lib = ctypes.CDLL("libnccl.so.2")
        except OSError:
            _LIB.append(None)
            return None
        lib.ncclGetErrorString.argtypes = [ctypes.c_int]
        lib.ncclGetErrorString.restype = ctypes.c_char_p
        lib.ncclGetUniqueId.argtypes = [ctypes.POINTER(_UniqueId)]
        lib.ncclCommInitRank.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, _UniqueId,
                                         ctypes.c_int]
        for f in (lib.ncclSend, lib.ncclRecv):
            f.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                          ctypes.c_void_p, ctypes.c_void_p]
        lib.ncclGroupStart.argtypes = []
        lib.ncclGroupEnd.argtypes = []
        _LIB.append(lib)
    return _LIB[0]


def _check(rc):
    if rc != 0:
        raise RuntimeError(f"NCCL error {rc}: {library().ncclGetErrorString(rc).decode()}")


def communicator(device):
    """This process's NCCL communicator on CUDA ``device`` over the default process group's
    ranks (collective: every rank calls it, the first time together)."""
    import torch.distributed as dist
    rank, world = dist.get_rank(), dist.get_world_size()
    key = (rank, world, device.index)
    comm = _COMMS.get(key)
    if comm is None:
        lib = library()
        uid = _UniqueId()
        if rank == 0:
            _check(lib.ncclGetUniqueId(ctypes.byref(uid)))
        t = torch.frombuffer(bytearray(bytes(uid)), dtype=torch.uint8).to(device)
        dist.broadcast(t, 0)
        uid = _UniqueId.from_buffer_copy(t.cpu().numpy().tobytes())
        comm = ctypes.c_void_p()
        with torch.cuda.device(device):
            _check(lib.ncclCommInitRank(ctypes.byref(comm), world, uid, rank))
        _COMMS[key] = comm
    return comm


class Exchange:
    """Sends and receives flat fp32 or fp64 buffers to and from peers: ``peers`` lists
    ``(rank, offset, count)``, the same block of ``send`` going to the rank and of ``recv``
    coming from it. :meth:`start` queues, on the exchange's stream and after what the
    current stream has queued, ``pack`` (filling ``send``), the messages and ``unpack``
    (using ``recv``); :meth:`wait` makes the current stream wait for them. The current
    stream's work in between must not touch what ``pack`` and ``unpack`` do. :meth:`run`
    queues the three on the current stream instead. One exchange of a communicator in
    flight at a time, in the same order on every rank."""

    _streams = {}

    def __init__(self, send, recv, peers, pack=None, unpack=None):
        dev = send.device
        if send.dtype not in _TYPES or recv.dtype != send.dtype:
            raise TypeError("the NCCL exchange sends float32 or float64, the same both ways")
        self.send, self.recv, self.pack, self.unpack = send, recv, pack, unpack
        self.type = _TYPES[send.dtype]
        self.comm = communicator(dev)
        st = Exchange._streams.get(dev.index)
        if st is None:
            lo, hi = torch.cuda.Stream.priority_range()
            st = Exchange._streams[dev.index] = torch.cuda.Stream(dev, priority=min(lo, hi))
        self.stream, self.sptr = st, ctypes.c_void_p(st.cuda_stream)
        sb, rb, size = send.data_ptr(), recv.data_ptr(), send.element_size()
        self.ops = [(int(q), sb + size * int(o), rb + size * int(o), int(n))
                    for q, o, n in peers if n]
        self.ready, self.done = torch.cuda.Event(), torch.cuda.Event()
        self.lib = library()

    def _messages(self, stream):
        lib, comm, t = self.lib, self.comm, self.type
        _check(lib.ncclGroupStart())
        for q, sp, rp, n in self.ops:
            _check(lib.ncclSend(sp, n, t, q, comm, stream))
            _check(lib.ncclRecv(rp, n, t, q, comm, stream))
        _check(lib.ncclGroupEnd())

    def start(self):
        self.ready.record(torch.cuda.current_stream(self.send.device))
        self.stream.wait_event(self.ready)
        with torch.cuda.stream(self.stream):
            if self.pack is not None:
                self.pack()
            self._messages(self.sptr)
            if self.unpack is not None:
                self.unpack()
        self.done.record(self.stream)

    def wait(self):
        torch.cuda.current_stream(self.send.device).wait_event(self.done)

    def run(self):
        """``pack``, the messages and ``unpack`` on the current stream, ordered by it alone
        (no events), so that a CUDA graph captured on that stream holds them."""
        if self.pack is not None:
            self.pack()
        self._messages(ctypes.c_void_p(torch.cuda.current_stream(self.send.device).cuda_stream))
        if self.unpack is not None:
            self.unpack()
