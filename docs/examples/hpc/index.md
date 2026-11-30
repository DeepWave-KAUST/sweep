# HPC

Memory strategies, compressed boundary storage (low-precision and nvCOMP), the
eager and compiled backends side by side, one shot per GPU, and one model split
across GPUs.

<div class="grid cards" markdown>

-   ![Memory strategies](../../figures/gallery/07_memory_strategies.png){ loading=lazy }

    **Memory · strategies**

    ---

    Same forward + backward step run under every memory strategy (eager
    full / chunk-ckpt / boundary-saving on gpu × dtype vs. c full /
    boundary-saving on `{gpu, cpu, disk}` × dtype / chunk-ckpt /
    recursive-ckpt) with side-by-side peak-memory and wallclock charts.

    [:material-notebook-outline: Open notebook](../../notebooks/hpc/07_memory_strategies.ipynb)

-   ![FWI boundary compression](../../figures/gallery/19_fwi_boundary_dtype.png){ loading=lazy }

    **FWI · boundary compression**

    ---

    `storage_dtype` (fp16/bf16/int8) shrinks the saved boundary wavefield while
    compute stays FP32. Marmousi FWI across the full `{gpu, cpu, disk} × dtype`
    matrix on the compiled path, plus gpu × dtype on eager — identical
    convergence, plus a runtime GPU-memory breakdown.

    [:material-notebook-outline: Open notebook](../../notebooks/hpc/19_fwi_boundary_dtype.ipynb)

-   ![Boundary ring compression](../../figures/gallery/35_boundary_ring_compression.png){ loading=lazy }

    **Boundary ring · nvCOMP compression**

    ---

    `BoundarySaving(compress="bitcomp")` packs every chunk of the saved
    boundary losslessly on the copy stream. The same gradient bit for bit,
    the packed bytes per `storage_dtype`, what `compress_budget` buys on
    device storage, and when the per-step cost hides.

    [:material-notebook-outline: Open notebook](../../notebooks/hpc/35_boundary_ring_compression.ipynb)

-   ![eager vs c](../../figures/gallery/33_eager_vs_c.png){ loading=lazy }

    **HPC · eager vs c**

    ---

    Forward modelling, a full-storage gradient and a boundary-saving gradient
    on both backends — 2-D and 3-D, acoustic and elastic, from one shot on a
    small grid to large multi-shot runs — with steady-state time, compile time
    and peak GPU memory side by side. Eager with CPML strips wins forward
    modelling on the large grids; `c` wins every gradient.

    [:material-notebook-outline: Open notebook](../../notebooks/hpc/33_eager_vs_c.ipynb)

-   ![Multi-GPU DDP](../../figures/gallery/01_fwi_acoustic_marmousi.png){ loading=lazy }

    **Multi-GPU · DDP vs 1 GPU**

    ---

    `torchrun --nproc_per_node=N` driver that shards shots across GPUs and
    syncs gradients via `torch.distributed`, timed against a single-GPU
    baseline on a two-layer toy model (the saved run: 3.53× on 4 GPUs).

    [:material-notebook-outline: Open notebook](../../notebooks/hpc/12_multi_gpu.ipynb)

-   ![Domain decomposition](../../figures/gallery/25_domain_decomposition.png){ loading=lazy }

    **HPC · Domain decomposition**

    ---

    One model, several GPUs: `ModelParallel` slices it into tiles and exchanges
    a halo every step, so a single shot is solved cooperatively rather than
    replicated. Gradients are bit-identical to the single-domain run — the
    notebook checks that, tile by tile.

    [:material-notebook-outline: Open notebook](../../notebooks/hpc/25_domain_decomposition.ipynb)

-   ![DD on Overthrust 3-D](../../figures/gallery/26_dd_overthrust_3d.png){ loading=lazy }

    **HPC · DD on Overthrust 3-D**

    ---

    The same split on a real 3-D benchmark, 2 × 2 tiles across four GPUs. The
    gradient is sliced three ways straight across the cut planes, where a halo
    bug would show as a stripe — and compared against the single-GPU answer.

    [:material-notebook-outline: Open notebook](../../notebooks/hpc/26_dd_overthrust_3d.ipynb)

</div>
