"""ModelParallel shares one ModelParallelMesh per grid instead of building one per instance.

Every ModelParallelMesh calls ``new_group`` for its sub-groups, and torch.distributed keeps
each group -- under NCCL a communicator with device buffers outside the torch allocator --
until ``destroy_process_group``; dropping the mesh frees nothing.  ModelParallel built a
mesh per instance, so a script that builds one per iteration was left with one more
communicator per build until the card ran out of memory.

Two gloo ranks: ``shared_mesh`` returns the same mesh and registers no new group on a
second call, ModelParallel instances share it (where the host core runs impl='c' on the
CPU), and after the default group is destroyed and initialised again the mesh is rebuilt
on the new groups.
"""
from __future__ import annotations

import datetime
import os
import time
import traceback
import warnings

import pytest
import torch

dist = pytest.importorskip("torch.distributed")
if not dist.is_available() or not dist.is_gloo_available():
    pytest.skip("gloo is required", allow_module_level=True)

import torch.multiprocessing as mp

WORLD = 2
DEADLINE_S = 300


def _ngroups():
    return len(dist.distributed_c10d._world.pg_map)


def _prop():
    from sweep.equations import Acoustic
    from sweep.propagator.torch import PropTorch

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PropTorch(Acoustic(spatial_order=4, device="cpu", backend="torch"), backend="torch",
                         impl="c", shape=(24, 32), dev="cpu", dh=10.0, dt=1e-3,
                         source_type=["h1"], receiver_type=["h1"], abcn=8, nt=20, B=1)


def _init(init_file, rank):
    dist.init_process_group("gloo", init_method=f"file://{init_file}", world_size=WORLD,
                            rank=rank, timeout=datetime.timedelta(seconds=60))


def _worker(rank, out_dir):
    from sweep.parallel import MeshTopology, ModelParallel
    from sweep.parallel.mesh import shared_mesh

    res = {}
    try:
        _init(os.path.join(out_dir, "store1"), rank)
        n0 = _ngroups()
        m1 = shared_mesh((1, WORLD))
        n1 = _ngroups()
        m2 = shared_mesh((1, WORLD))
        res.update(same=m1 is m2, n0=n0, n1=n1, n2=_ngroups())
        prop = _prop()
        if prop.impl == "c":                          # the host core serves impl='c' on the CPU
            topo = MeshTopology(py=1, px=WORLD, shot_groups=1, world_size=WORLD, rank=rank)
            dds = [ModelParallel(_prop(), topo) for _ in range(3)]
            res.update(mp_shared=all(d.mesh is m1 for d in dds), n3=_ngroups())
        dist.barrier()
        dist.destroy_process_group()
        _init(os.path.join(out_dir, "store2"), rank)
        m4 = shared_mesh((1, WORLD))
        res.update(rebuilt=m4 is not m1, ranks=dist.get_process_group_ranks(m4.model_pg))
        dist.barrier()
        dist.destroy_process_group()
    except Exception:
        res["error"] = traceback.format_exc()
    torch.save(res, os.path.join(out_dir, f"rank{rank}.pt"))


def test_model_parallel_reuses_one_mesh_per_grid(tmp_path):
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_worker, args=(r, str(tmp_path))) for r in range(WORLD)]
    with pytest.MonkeyPatch.context() as mpatch:
        mpatch.setenv("CUDA_VISIBLE_DEVICES", "")
        for p in procs:
            p.start()
    deadline = time.monotonic() + DEADLINE_S
    for p in procs:
        p.join(timeout=max(0.0, deadline - time.monotonic()))
    hung = [p for p in procs if p.is_alive()]
    for p in hung:
        p.terminate()
    assert not hung, f"{len(hung)} rank(s) did not finish in {DEADLINE_S} s"
    for r in range(WORLD):
        x = torch.load(tmp_path / f"rank{r}.pt")
        assert "error" not in x, f"rank {r}:\n{x.get('error')}"
        assert x["same"], "shared_mesh built a second mesh for the same grid"
        assert x["n1"] > x["n0"] and x["n2"] == x["n1"], (
            f"process groups registered: {x['n0']} before, {x['n1']} after the first call, "
            f"{x['n2']} after the second (a second call must register none)")
        if "mp_shared" in x:
            assert x["mp_shared"], "ModelParallel instances on one grid do not share the mesh"
            assert x["n3"] == x["n1"], (
                f"three ModelParallel builds registered {x['n3'] - x['n1']} more process groups")
        assert x["rebuilt"], "a mesh from a destroyed default group was handed out again"
        assert x["ranks"] == list(range(WORLD))
