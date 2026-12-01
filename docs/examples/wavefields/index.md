# Wavefields

Forward modelling: elastic sources, DAS, topography and per-edge free surfaces,
visco-acoustic and visco-elastic attenuation, poroelastic (Biot) waves, how
solver settings change the wavefield, and sources and receivers between grid
points.

<div class="grid cards" markdown>

-   ![DAS Zhao vs Mu](../../figures/gallery/04_das_zhao_vs_mu.png){ loading=lazy }

    **DAS · Zhao vs Mu**

    ---

    Forward-model the same three-layer elastic medium with the two DAS
    formulations and compare the resulting strain-rate gathers side by side.

    [:material-notebook-outline: Open notebook](../../notebooks/wavefields/04_das_zhao_vs_mu.ipynb)

-   ![Wavefield Elastic](../../figures/gallery/06_wavefield_elastic.png){ loading=lazy }

    **Wavefield · Elastic**

    ---

    Wavefield snapshots from three different stress-source loadings on a
    uniform elastic medium — explosion, vertical dipole, and pure shear —
    to visualize P/S excitation and radiation patterns.

    [:material-notebook-outline: Open notebook](../../notebooks/wavefields/06_wavefield_elastic.ipynb)

-   ![Wavefield pseudoelastic pure P-mode](../../figures/gallery/62_wavefield_pseudoelastic_p.png){ loading=lazy }

    **Wavefield · Pseudoelastic pure P-mode**

    ---

    `PseudoelasticP`: the elastic equations with the velocity projected onto
    its curl-free part every step (Sun & Alkhalifah 2021) — no S wave, no
    conversions, the PP reflections of `Elastic`. Snapshots next to `Elastic`
    on a three-layer model, and next to the acoustic equation on a
    shear-only interface, where only the pure P-mode reflects.

    [:material-notebook-outline: Open notebook](../../notebooks/wavefields/62_wavefield_pseudoelastic_p.ipynb)

-   ![Elastic vector reflectivity](../../figures/gallery/16_elastic_vector_reflectivity.png){ loading=lazy }

    **Elastic vector reflectivity**

    ---

    Forward-modeling validation of elastic vector-reflectivity
    (Soares & Sacchi 2025) — the formulation reproduced and checked against
    the reference.

    [:material-notebook-outline: Open notebook](../../notebooks/wavefields/16_elastic_vector_reflectivity.ipynb)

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

-   ![Wavefield visco-acoustic](../../figures/gallery/29_wavefield_visco_acoustic.png){ loading=lazy }

    **Wavefield · Visco-acoustic · constant-Q**

    ---

    `ViscoAcoustic`: the acoustic solver plus Zhu & Harris (2014) decoupled
    attenuation — a dispersion switch that moves the front and a damping
    switch that decays it, each demonstrated alone, with the measured decay
    checked against constant-Q theory.

    [:material-notebook-outline: Open notebook](../../notebooks/wavefields/29_wavefield_visco_acoustic.ipynb)

-   ![Wavefield visco-elastic](../../figures/gallery/30_wavefield_visco_elastic.png){ loading=lazy }

    **Wavefield · Visco-elastic · GSLS**

    ---

    `ViscoElastic`: the elastic solver plus the generalized standard linear
    solid SPECFEM2D uses — `Qp` and `Qs` switched independently, one quadrant
    per combination, the P/S decay checked against constant-Q theory, and why
    dispersion and attenuation cannot be switched apart.

    [:material-notebook-outline: Open notebook](../../notebooks/wavefields/30_wavefield_visco_elastic.ipynb)

-   ![Wavefield poroelastic](../../figures/gallery/40_wavefield_poroelastic.png){ loading=lazy }

    **Wavefield · Poroelastic · Biot**

    ---

    `Biot`: fast P, slow P and S in a fluid-saturated rock — the slow wave
    going from propagating to diffusive as the viscous drag grows, checked
    against the analytic solution, and Dai et al.'s two-layer model under an
    open-pore free surface.

    [:material-notebook-outline: Open notebook](../../notebooks/wavefields/40_wavefield_poroelastic.ipynb)

-   ![Solver hyperparameters](../../figures/gallery/09_solver_hyperparams.png){ loading=lazy }

    **Solver · hyperparameters**

    ---

    Side-by-side wavefield snapshots showing how the propagator's
    `spatial_order`, `abcn` (PML width) and `pml_type` choices visibly
    change boundary reflections and grid dispersion on a single shot.

    [:material-notebook-outline: Open notebook](../../notebooks/wavefields/09_solver_hyperparams.ipynb)

-   ![Sources and receivers between grid points](../../figures/gallery/78_wavefield_off_grid_locations.png){ loading=lazy }

    **Sources and receivers between grid points**

    ---

    `location_interp='linear'` or `'hicks'` takes fractional grid indices:
    a source slid by quarter cells, the two weightings on a survey moved off
    the grid, and a 12.5 m streamer given in metres under a free surface.

    [:material-notebook-outline: Open notebook](../../notebooks/wavefields/78_wavefield_off_grid_locations.ipynb)

</div>
