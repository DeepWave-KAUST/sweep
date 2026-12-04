# Parallel (domain decomposition)

Model-parallel / domain-decomposition entry points. Usage guide:
[Domain decomposition](../user-guide/parallel.md); hands-on notebooks
[25](../notebooks/hpc/25_domain_decomposition.ipynb) and
[26](../notebooks/hpc/26_dd_overthrust_3d.ipynb).

## Rank grid

::: sweep.parallel.MeshTopology

## The DD propagator wrapper

<!-- full module path: the top-level re-export is lazy (module __getattr__),
     which griffe's static collection cannot see -->
::: sweep.parallel.dd_propagator.ModelParallel

## The eager propagator's tiles

`ModelParallel(prop, mesh)` builds this class when `prop` is `impl="eager"`.

::: sweep.parallel.eager_dd.EagerModelParallel

::: sweep.parallel.eager_dd.step_reach

::: sweep.parallel.eager_dd.exchange_plan

::: sweep.parallel.eager_dd.admit

::: sweep.parallel.eager_dd.decomposed_forward

## Mesh padding helpers

::: sweep.parallel.pad_to_mesh

::: sweep.parallel.unpad_from_mesh

## Building blocks

`ModelParallel` composes these; they are public so a caller can drive a mesh
by hand (a custom halo pattern, a static partition computed ahead of time)
without reimplementing the arithmetic.

::: sweep.parallel.mesh.ModelParallelMesh

::: sweep.parallel.mesh.shared_mesh

::: sweep.parallel._topology.balanced_grid

::: sweep.parallel.routing.partition_global_coords

::: sweep.parallel.routing.gather_tile_records

::: sweep.parallel.routing.assemble_tile_records

::: sweep.parallel.pml.build_rank_pml_widths

::: sweep.parallel.halo.HaloExchange

::: sweep.parallel.halo.exchange_halos
