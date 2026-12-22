"""Process-group-aware mesh wrapping :class:`MeshTopology`.

The arithmetic part of the rank grid (coords, neighbours, tile extent) lives
in :class:`sweep.parallel.MeshTopology` and is reachable via ``self.topology``.
This wrapper adds the two ``torch.distributed`` sub-groups used by halo
exchange and the gradient reductions.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.distributed as dist

from sweep.parallel._topology import MeshTopology


class ModelParallelMesh:
    """Topology + ``ProcessGroups`` for ``(P_shot, Py, Px)`` decomposition.

    Two sub-groups are created at construction time (one ``new_group`` call
    per ranks-list — every rank participates in every ``new_group`` call,
    even ones it isn't a member of, as required by PyTorch's collective
    contract):

    ``model_pg``
        The ``py * px`` tile ranks of THIS rank's shot group. Used by the
        halo exchange and the model-parallel gradient gather.

    ``shot_pg``
        The ``shot_groups`` ranks holding the same ``(yi, xi)`` tile across
        different shot groups. Used by the existing shot-parallel
        ``all_reduce`` on ``vp.grad``.

    Parameters
    ----------
    grid : (Py, Px)
        Tile-grid extents. ``Py == 1`` for 2-D.
    shot_groups : int, optional
        Number of shot-parallel groups. Defaults to ``world_size // (Py*Px)``.
    world_size, rank : int, optional
        Override the values pulled from ``torch.distributed``. Useful only
        for testing or non-default process-group setups.
    """

    def __init__(
        self,
        grid: Tuple[int, int],
        shot_groups: Optional[int] = None,
        *,
        world_size: Optional[int] = None,
        rank: Optional[int] = None,
    ) -> None:
        py, px = grid
        if world_size is None or rank is None:
            if not dist.is_available() or not dist.is_initialized():
                raise RuntimeError(
                    "ModelParallelMesh requires torch.distributed to be "
                    "initialised (or pass world_size & rank explicitly)."
                )
            world_size = dist.get_world_size()
            rank = dist.get_rank()
        if shot_groups is None:
            tile = py * px
            if world_size % tile != 0:
                raise ValueError(
                    f"world_size={world_size} not divisible by py*px={tile}; "
                    f"specify shot_groups explicitly."
                )
            shot_groups = world_size // tile

        self.topology = MeshTopology(
            py=py, px=px, shot_groups=shot_groups,
            world_size=world_size, rank=rank,
        )
        self._model_pg: Optional[dist.ProcessGroup] = None
        self._shot_pg: Optional[dist.ProcessGroup] = None

        if dist.is_available() and dist.is_initialized():
            self._build_subgroups()

    # ------------------------------------------------------------------
    # Sub-group construction
    # ------------------------------------------------------------------
    def _build_subgroups(self) -> None:
        topo = self.topology
        tile = topo.tile_world_size
        timeout = self._default_pg_timeout()

        for sg in range(topo.shot_groups):
            ranks = list(range(sg * tile, (sg + 1) * tile))
            pg = dist.new_group(ranks=ranks, timeout=timeout)
            if sg == topo.shot_group:
                self._model_pg = pg

        for yi in range(topo.py):
            for xi in range(topo.px):
                ranks = [
                    sg * tile + yi * topo.px + xi
                    for sg in range(topo.shot_groups)
                ]
                pg = dist.new_group(ranks=ranks, timeout=timeout)
                if yi == topo.yi and xi == topo.xi:
                    self._shot_pg = pg

    @staticmethod
    def _default_pg_timeout():
        """The watchdog timeout the DEFAULT process group was built with.

        ``new_group`` does NOT inherit it: an omitted ``timeout`` falls back to
        torch's own per-backend default (10 minutes for NCCL), whatever the
        caller passed to ``init_process_group``.  Every collective this mesh
        drives runs on a sub-group, so the caller's timeout was silently not in
        force, and a run whose per-stage setup takes longer than ten minutes on
        one rank dies with ``Watchdog caught collective operation timeout ...
        Timeout(ms)=600000`` while the other ranks sit in the matching
        collective (a multi-band VRZ cascade on field data, 2026-09-08, entering
        the finest stage).  Read it back off the default group so the two agree by
        construction; ``None`` means "torch's default", i.e. today's behaviour.

        Every backend of the group is built with that timeout, so ask the CPU
        one, and the CUDA one only when there is none (``nccl``, or no backend
        named on a GPU host).  Asking CUDA whenever torch saw a GPU initialised
        CUDA in every rank of a gloo (CPU) run, and lost the timeout outright for
        a ``cpu:gloo`` group, which has no CUDA backend.
        """
        try:
            pg = dist.distributed_c10d._get_default_group()
            try:
                backend = pg._get_backend(torch.device("cpu"))
            except RuntimeError:      # no CPU backend in the group
                backend = pg._get_backend(torch.device("cuda"))
            return backend.options._timeout
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Public accessors
    # ------------------------------------------------------------------
    @property
    def model_pg(self) -> Optional[dist.ProcessGroup]:
        return self._model_pg

    @property
    def shot_pg(self) -> Optional[dist.ProcessGroup]:
        return self._shot_pg

    # Convenience pass-throughs (so callers don't need ``mesh.topology.xxx``).
    @property
    def rank(self) -> int:
        return self.topology.rank

    @property
    def world_size(self) -> int:
        return self.topology.world_size

    @property
    def coord(self) -> Tuple[int, int, int]:
        return self.topology.coord

    def neighbour_rank(self, axis: str, direction: int) -> Optional[int]:
        return self.topology.neighbour_rank(axis, direction)

    def is_edge(self, axis: str, side: str) -> bool:
        return self.topology.is_edge(axis, side)

    def local_extent(self, global_shape):
        return self.topology.local_extent(global_shape)


#: Meshes handed out by :func:`shared_mesh`, keyed by (grid, world size, rank).
_SHARED_MESHES: dict = {}


def shared_mesh(grid: Tuple[int, int]) -> ModelParallelMesh:
    """This process's :class:`ModelParallelMesh` for ``grid``, built on first use.

    Each ``ModelParallelMesh`` creates its sub-groups with ``new_group``, and every
    group is a communicator of its own (NCCL: device buffers outside the torch
    allocator) that ``torch.distributed`` keeps until ``destroy_process_group`` --
    dropping the mesh does not free it.  ``ModelParallel`` used to build a mesh per
    instance, so a caller that builds one per iteration was left with one more
    communicator per build.  The groups of one grid are the same every time, so
    they are built once and reused.

    Collective on first use for a grid, like the constructor: every rank builds the
    same ``ModelParallel`` sequence, so every rank misses the cache together.  A mesh
    whose groups are no longer registered (the default group was destroyed and
    initialised again) is rebuilt.
    """
    if not (dist.is_available() and dist.is_initialized()):
        return ModelParallelMesh(grid=tuple(grid))       # raises the constructor's error
    key = (tuple(int(g) for g in grid), dist.get_world_size(), dist.get_rank())
    mesh = _SHARED_MESHES.get(key)
    if mesh is not None:
        try:
            for pg in (mesh.model_pg, mesh.shot_pg):
                if pg is not None:
                    dist.get_process_group_ranks(pg)
        except (KeyError, ValueError, RuntimeError):
            mesh = None
    if mesh is None:
        mesh = ModelParallelMesh(grid=tuple(grid))
        _SHARED_MESHES[key] = mesh
    return mesh
