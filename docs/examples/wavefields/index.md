# Wavefield topics

Forward-modelling topics that are not tied to one equation: how the solver
settings change the wavefield, an irregular free surface, free surfaces on any
of the four faces, sources and receivers between grid points, starting from a
given wavefield, elastic TTI in 3-D, and looking an equation class up by what it
solves. Each equation has its own notebook under
[FD equations](../fd-equations/index.md).

<div class="grid cards" markdown>

-   ![Solver hyperparameters](../../figures/gallery/09_solver_hyperparams.png){ loading=lazy }

    **Solver · hyperparameters**

    ---

    Side-by-side wavefield snapshots showing how the propagator's
    `spatial_order`, `abcn` (PML width) and `pml_type` choices visibly
    change boundary reflections and grid dispersion on a single shot.

    [:material-notebook-outline: Open notebook](../../notebooks/wavefields/09_solver_hyperparams.ipynb)

-   ![Wavefield Topography](../../figures/gallery/15_wavefield_topography.png){ loading=lazy }

    **Wavefield · irregular topography**

    ---

    Irregular free surface in 2-D on one Gaussian hill: acoustic with the
    image method and a boundary-fitted curvilinear grid, elastic on the
    curvilinear grid -- wavefields and shot gathers side by side.

    [:material-notebook-outline: Open notebook](../../notebooks/wavefields/15_wavefield_topography.ipynb)

-   ![Per-edge free surface](../../figures/gallery/24_wavefield_per_edge_free_surface.png){ loading=lazy }

    **Wavefield · Per-edge free surface**

    ---

    ``free_surface`` takes a list of faces, not just a bool: free surface on
    any subset of the four edges — top-only, two-face corners, or a fully
    closed reverberant box (deepwave-style) — with gradients on every
    backward memory mode.

    [:material-notebook-outline: Open notebook](../../notebooks/wavefields/24_wavefield_per_edge_free_surface.ipynb)

-   ![Sources and receivers between grid points](../../figures/gallery/86_wavefield_off_grid_locations.png){ loading=lazy }

    **Sources and receivers between grid points**

    ---

    `location_interp='linear'` or `'hicks'` takes fractional grid indices:
    a source slid by quarter cells, the two weightings on a survey moved off
    the grid, and a 12.5 m streamer given in metres under a free surface.

    [:material-notebook-outline: Open notebook](../../notebooks/wavefields/86_wavefield_off_grid_locations.ipynb)

-   ![Starting from a given wavefield](../../figures/gallery/114_wavefield_initial_state.png){ loading=lazy }

    **Starting from a given wavefield**

    ---

    `initial_state=` propagates an initial pressure without a source, the
    gradient inverts for it from the records, and `return_final_state=True`
    runs one simulation in two segments.

    [:material-notebook-outline: Open notebook](../../notebooks/wavefields/114_wavefield_initial_state.ipynb)

-   ![Wavefield Elastic TTI 3-D](../../figures/gallery/27_wavefield_elastic_tti_3d.png){ loading=lazy }

    **Wavefield · Elastic TTI · 3-D**

    ---

    `ElasticTTISG3D` on a 2.88 km cube: `vz` through the source plane for a VTI
    reference and two rotated axes. In 3-D the azimuth stops being decorative —
    at φ = 45° the qP front leaves the x–z plane, which no 2-D run can show.

    [:material-notebook-outline: Open notebook](../../notebooks/wavefields/27_wavefield_elastic_tti_3d.ipynb)

-   ![Choosing an equation](../../figures/gallery/104_choosing_an_equation.png){ loading=lazy }

    **Choosing an equation · find and select**

    ---

    `find` lists the equation classes that solve what you describe and
    `select` returns the one class, or the candidates when there are several:
    2-D elastic TTI looked up in the finite-difference and the
    spectral-element families and run on the same medium.

    [:material-notebook-outline: Open notebook](../../notebooks/wavefields/104_choosing_an_equation.ipynb)

</div>
