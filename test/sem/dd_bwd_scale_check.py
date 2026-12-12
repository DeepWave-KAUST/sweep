"""Multi-GPU SEM DD at a unit wavelet: every rank runs its backward at one power of two.

    torchrun --standalone --nproc_per_node=P test/sem/dd_bwd_scale_check.py \
        [--no-reduce] [--out FILE.npz]

ElasticSEM2DDeformed under an explosion (four unit forces pointing out) whose moment
is a unit Ricker integrated in time, as PropSEM integrates the wavelet of a moment
source: the moduli gradients are ~1e-32 per pascal, where the kernels' flush to zero
(``-ftz``) ate them unless the backward ran at a power of two
(``sweep.sem.backward_scale``).
SEMModelParallel.run picks it from the records' gradient; the ranks' adjoints meet
in every halo sum, so each rank's peak goes through an all-reduce (max) and all of
them use one scale. Rank 0 reports

* each rank's own peak and the scale it ran at (they must be one);
* the assembled gradient at a unit wavelet against the one at 2**20 times it,
  divided by 2**40 (equal but for the atomic assembly where nothing is flushed);
* against the fused single-domain reference (px = 1, rank 0 alone), with that
  reference's own run-to-run spread as the floor.

PASS when the ranks ran at one scale and the gradient at a unit wavelet is within
1.5e-5 of both the one at 2**20 times it and the fused reference (about 4x the
largest seen on two A100s: 3.9e-6, the reference's own floor); FAIL, and exit
status 1, otherwise. ``--no-reduce`` gives every rank its own scale -- the
all-reduce replaced by the identity -- to show what the agreement is for: off by
0.21 to 0.29 from the fused reference, it fails, but exits 0. On a tree without the
scaling the script still runs and reports the errors (the first two items are then
absent), and fails.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np
import torch
import torch.distributed as dist

import sweep.sem as S
import sweep.sem.dd as D
from sweep.sem.dd import SEMModelParallel, StripTopology
from sweep.sem.equations import ElasticSEM2DDeformed

NZ, NX, DH, NO = 37, 73, 12.5, 4          # with the absorbing layer: 15 x 24 elements
NT, DT, F0, TSH = 400, 7e-4, 13.0, 0.10
A = 2.0 ** 20
BOUND = 1.5e-5        # on every row of the verdict; see the module doc


def ricker(amp):
    """The moment: ``amp`` times a unit Ricker, integrated (running sum times DT)."""
    t = np.arange(NT) * DT
    a = (np.pi * F0 * (t - TSH)) ** 2
    w = torch.tensor((amp * (1 - 2 * a) * np.exp(-a)).astype(np.float32), device="cuda")
    return torch.cumsum(w, 0) * DT


def node(mesh, x, z):
    d = (mesh.x_e - x) ** 2 + (mesh.z_e - z) ** 2
    return int(mesh.ibool.reshape(-1)[int(d.reshape(-1).argmin())])


def geometry(prop, px):
    """Four unit forces pointing out (an explosion) beside the middle cut, and
    receivers across every strip, the cut columns among them."""
    mesh = prop.mesh
    ng = mesh.n_global
    xm, zm = float(mesh.x_e.max()), float(mesh.z_e.max())
    pats = (torch.zeros(ng, device="cuda"), torch.zeros(ng, device="cuda"))
    x0, z0 = 0.5 * xm + 75.0, 0.35 * zm
    for dx, dz, s in ((25.0, 0, 1.0), (-25.0, 0, -1.0), (0, 25.0, 1.0), (0, -25.0, -1.0)):
        pats[0 if dz == 0 else 1][node(mesh, x0 + dx, z0 + dz)] += s
    w = xm / mesh.nex
    cuts = [(mesh.nex // px) * r * w for r in range(1, px)]
    xs = sorted(set(list(np.linspace(0.25, 0.75, 13) * xm) + cuts))
    rec = torch.tensor([node(mesh, float(x), z0 + 60.0) for x in xs], device="cuda")
    return pats, rec


def models():
    z = torch.linspace(0, 1, NZ, device="cuda")[:, None].expand(NZ, NX)
    x = torch.linspace(0, 1, NX, device="cuda")[None, :].expand(NZ, NX)
    vp = 2400.0 * (1 + 0.25 * z) + 200.0 * torch.exp(-((x - 0.5) / 0.08) ** 2
                                                     - ((z - 0.45) / 0.12) ** 2)
    return [m.contiguous().requires_grad_(True)
            for m in (vp, vp / 1.9, 2000.0 * (1 + 0.15 * z))]


def grads(dd, pats, rec, amp, assemble):
    ms = models()
    d = dd(ricker(amp), pats, rec, ms)
    # un-normalised: each rank's record holds its own columns, and a plain sum is
    # additive across ranks
    d.square().sum().backward()
    g = torch.stack([m.grad for m in ms])
    if assemble:
        dist.all_reduce(g)                  # disjoint ownership: the sum assembles
    return g


def rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-reduce", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    prop = S.PropSEM(ElasticSEM2DDeformed, shape=(NZ, NX), dh=DH, dt=DT, nt=NT,
                     n_order=NO, abcn=3 * NO, free_surface=False, f_dominant=F0,
                     dev="cuda", impl="c")
    pats, rec = geometry(prop, world)

    scaled = hasattr(D, "_all_reduce_max")
    peaks, boxes = [], []
    if scaled:
        reduce0, call0 = D._all_reduce_max, D.call_scale

        def reduce(m):
            peaks.append(float(m))
            return m if args.no_reduce else reduce0(m)

        def call_scale(*a, **k):
            boxes.append(call0(*a, **k))
            return boxes[-1]

        D._all_reduce_max, D.call_scale = reduce, call_scale

    dd = SEMModelParallel(prop, StripTopology(world, rank=rank))
    g1 = grads(dd, pats, rec, 1.0, True)
    info = None
    if scaled:
        mine = torch.tensor([peaks[-1], float(boxes[-1].scale)], dtype=torch.float64,
                            device="cuda")
        every = [torch.zeros_like(mine) for _ in range(world)]
        dist.all_gather(every, mine)
        info = torch.stack(every).cpu().numpy()
    ga = grads(dd, pats, rec, A, True)

    ok = True
    if rank == 0:
        single = SEMModelParallel(prop, StripTopology(1))
        f1 = grads(single, pats, rec, 1.0, False)
        f1b = grads(single, pats, rec, 1.0, False)
        fa = grads(single, pats, rec, A, False)
        names = ("vp", "vs", "rho")
        print(f"[dd-bwd-scale] world={world} scaled={scaled} "
              f"reduce={'off' if args.no_reduce else 'on'}  "
              f"sweep from {os.path.dirname(S.__file__)}  "
              f"{torch.cuda.get_device_name()}", flush=True)
        if info is not None:
            for r, (pk, s) in enumerate(info):
                print(f"  rank {r}: peak {pk:.3e} (2^{np.frexp(pk)[1]}), scale 2^"
                      f"{int(np.log2(s))}", flush=True)
            print(f"  one scale on every rank: {bool((info[:, 1] == info[0, 1]).all())}",
                  flush=True)
        rows = {"unit vs 2^20 (multi-GPU)": [rel(g1[i], ga[i] / A**2) for i in range(3)],
                "multi-GPU vs fused, unit": [rel(g1[i], f1[i]) for i in range(3)],
                "multi-GPU vs fused, 2^20": [rel(ga[i], fa[i]) for i in range(3)],
                "fused floor (two runs), unit": [rel(f1b[i], f1[i]) for i in range(3)],
                "fused unit vs 2^20": [rel(f1[i], fa[i] / A**2) for i in range(3)]}
        for k, v in rows.items():
            print(f"  {k:32s} " + "  ".join(f"{n} {e:.2e}" for n, e in zip(names, v)),
                  flush=True)
        one = info is not None and bool((info[:, 1] == info[0, 1]).all())
        worst = max(max(rows["unit vs 2^20 (multi-GPU)"]),
                    max(rows["multi-GPU vs fused, unit"]))
        ok = one and worst <= BOUND
        print(f"  {'PASS' if ok else 'FAIL'}: one scale on every rank {one}, worst "
              f"{worst:.2e} (bound {BOUND:.1e})"
              + ("  -- expected to fail with --no-reduce" if args.no_reduce else ""),
              flush=True)
        if args.out:
            np.savez(args.out, g_multi_1=g1.cpu().numpy(), g_multi_a=ga.cpu().numpy(),
                     g_fused_1=f1.cpu().numpy(), g_fused_1b=f1b.cpu().numpy(),
                     g_fused_a=fa.cpu().numpy(), amp=A, world=world,
                     reduce=not args.no_reduce, scaled=scaled,
                     ranks=np.zeros((0, 2)) if info is None else info,
                     **{k.replace(" ", "_"): np.array(v) for k, v in rows.items()})
            print(f"  saved {args.out}", flush=True)
    dist.barrier()
    dist.destroy_process_group()
    if not ok and not args.no_reduce:
        sys.exit(1)


if __name__ == "__main__":
    main()
