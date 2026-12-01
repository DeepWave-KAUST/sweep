# From scratch

How a wave simulator and full-waveform inversion work inside, written step by
step in plain PyTorch, without SWEEP. The series starts from finite-difference
weights and ends with an inversion of the Marmousi model; each notebook adds one
piece and reuses the code of the previous ones. No prior knowledge of FWI is
assumed. The last notebook solves the same problem with SWEEP and compares.

<div class="grid cards" markdown>

-   ![Finite differences](../../figures/gallery/78_scratch_finite_differences.png){ loading=lazy }

    **Finite differences in PyTorch · derivatives from neighbouring grid values**

    ---

    Weights for the second derivative from a Taylor expansion, their accuracy
    against points per wavelength, and a 2-D Laplacian built from tensor slices.

    [:material-notebook-outline: Open notebook](../../notebooks/from-scratch/78_scratch_finite_differences.ipynb)

-   ![Time stepping](../../figures/gallery/79_scratch_time_stepping.png){ loading=lazy }

    **Time stepping · solving the 2-D acoustic wave equation step by step**

    ---

    The leapfrog update, a Ricker source, receivers and a shot gather; the CFL
    limit on the time step and numerical dispersion on a coarse grid.

    [:material-notebook-outline: Open notebook](../../notebooks/from-scratch/79_scratch_time_stepping.ipynb)

-   ![Boundaries](../../figures/gallery/80_scratch_boundaries.png){ loading=lazy }

    **Absorbing boundaries and the free surface**

    ---

    Why the edges of the grid reflect, a damping layer that absorbs the outgoing
    waves, and a free surface with its ghosts and multiples.

    [:material-notebook-outline: Open notebook](../../notebooks/from-scratch/80_scratch_boundaries.ipynb)

-   ![Forward modeller](../../figures/gallery/81_scratch_forward_modeller.png){ loading=lazy }

    **A forward modeller in one function · shots and gathers**

    ---

    `forward(vp, wavelet, src, rec)` simulates many shots at once; shot gathers
    on Marmousi.

    [:material-notebook-outline: Open notebook](../../notebooks/from-scratch/81_scratch_forward_modeller.ipynb)

-   ![Gradients](../../figures/gallery/82_scratch_gradient_autograd.png){ loading=lazy }

    **Gradients through the time loop · how should the model change?**

    ---

    The misfit, its gradient with autograd, a finite-difference check, one step
    downhill, and the memory autograd needs.

    [:material-notebook-outline: Open notebook](../../notebooks/from-scratch/82_scratch_gradient_autograd.ipynb)

-   ![Adjoint](../../figures/gallery/83_scratch_adjoint.png){ loading=lazy }

    **Writing the adjoint by hand · and checking it against autograd**

    ---

    The adjoint-state equation of the time loop, derived and coded; it matches
    autograd to rounding error. Forward and adjoint wavefields side by side.

    [:material-notebook-outline: Open notebook](../../notebooks/from-scratch/83_scratch_adjoint.ipynb)

-   ![FWI](../../figures/gallery/84_scratch_fwi.png){ loading=lazy }

    **FWI from scratch · inverting Marmousi with the hand-built simulator**

    ---

    A smooth initial model, low frequencies first, Adam, and the water kept
    fixed.

    [:material-notebook-outline: Open notebook](../../notebooks/from-scratch/84_scratch_fwi.ipynb)

-   ![SWEEP](../../figures/gallery/85_scratch_memory_speed_sweep.png){ loading=lazy }

    **Memory, speed, and the same problem in SWEEP**

    ---

    Gradient checkpointing of the time loop, then the same gathers and gradient
    from SWEEP's `Acoustic`, with run time and memory.

    [:material-notebook-outline: Open notebook](../../notebooks/from-scratch/85_scratch_memory_speed_sweep.ipynb)

</div>
