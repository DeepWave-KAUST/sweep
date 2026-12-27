# SEM

The spectral-element solver, `sweep.sem.PropSEM`: `PropTorch`'s call on a
Quad9 mesh that follows the free surface. Start with *Hello · SEM* for one
forward and one gradient, then eight short notebooks, each on
one part of the API, from the mesh to 3-D and to anisotropic and porous rocks.
The examples after them compare topography against the finite-difference
solvers, run FWI on Marmousi (one model and every shot's window in one batched
call), and then turn to marine receivers, illumination, attenuation, plane
waves and a mesh graded with depth. A model larger than one GPU holds runs across several with
`sweep.sem.dd`; the script page
[SEM · multi-GPU domain decomposition](../sem_dd.md) runs one 3-D shot that way.
The [SEM user guide](../../user-guide/sem.md) has the rest of the API.

## Basics

<div class="grid cards" markdown>

-   ![Hello SEM](../../figures/gallery/43_sem_forward_backward.png){ loading=lazy }

    **Hello · SEM · forward and backward**

    ---

    `PropSEM` on a two-layer model: one shot gather, then one `.backward()`
    for the vp gradient on the grid.

    [:material-notebook-outline: Open notebook](../../notebooks/sem/43_sem_forward_backward.ipynb)

-   ![SEM mesh and time step](../../figures/gallery/50_sem_mesh_and_time_step.png){ loading=lazy }

    **Mesh and time step · tiling, topography, interfaces**

    ---

    The tiling rules for `shape` and `abcn`, `suggest_discretization` for `dh`
    and `dt`, `solver.mesh` with its elements and GLL nodes, a mesh that follows
    a topography and internal interfaces (`interfaces=`, `layered_model`), and
    what a too-large `dt` does.

    [:material-notebook-outline: Open notebook](../../notebooks/sem/50_sem_mesh_and_time_step.ipynb)

-   ![SEM equations](../../figures/gallery/51_sem_equations_and_models.png){ loading=lazy }

    **Equations · choosing one, and its models**

    ---

    The equation table, what each equation takes as `models=` and which run on
    `impl='c'`, four 2-D equations on one model, and the SH equation.

    [:material-notebook-outline: Open notebook](../../notebooks/sem/51_sem_equations_and_models.ipynb)

-   ![SEM sources and receivers](../../figures/gallery/52_sem_sources_and_receivers.png){ loading=lazy }

    **Sources and receivers · positions, types, shots**

    ---

    Grid-index positions, also between grid points, force, explosion and shear
    sources with their radiation, derived receiver components, and several shots
    with their own wavelets in one call.

    [:material-notebook-outline: Open notebook](../../notebooks/sem/52_sem_sources_and_receivers.ipynb)

-   ![SEM boundaries](../../figures/gallery/53_sem_boundaries_and_snapshots.png){ loading=lazy }

    **Boundaries · C-PML, free surfaces, snapshots**

    ---

    `abcn` from none to the default, `free_surface` by edge, an elastic surface
    over a hill, and wavefield snapshots.

    [:material-notebook-outline: Open notebook](../../notebooks/sem/53_sem_boundaries_and_snapshots.ipynb)

-   ![SEM gradients](../../figures/gallery/54_sem_gradients_and_memory.png){ loading=lazy }

    **Gradients · backends and memory**

    ---

    vp, vs and rho gradients from one multi-shot call, then `Full()`,
    `BoundarySaving()` and `Ckpt()` on both backends: time and peak memory,
    smaller rings (rim mode, bf16 and int8), and the same gradients on a
    velocity-stress class.

    [:material-notebook-outline: Open notebook](../../notebooks/sem/54_sem_gradients_and_memory.ipynb)

-   ![SEM fluid-solid](../../figures/gallery/55_sem_fluid_solid.png){ loading=lazy }

    **Fluid-solid · water over an elastic sea floor**

    ---

    `AcousticElasticSEM2D` over a seamount: a mesh that follows the sea floor
    (`interfaces=`, `layered_model`), and pressure and particle velocity at
    hydrophones and ocean-bottom nodes in one call.

    [:material-notebook-outline: Open notebook](../../notebooks/sem/55_sem_fluid_solid.ipynb)

-   ![SEM 3-D](../../figures/gallery/56_sem_3d.png){ loading=lazy }

    **3-D · acoustic, elastic, topography, Biot**

    ---

    Acoustic and elastic 3-D runs on `impl='c'`, moment-tensor sources, a 3-D
    topography, one 3-D gradient and a poroelastic rock: the same call with one
    more axis.

    [:material-notebook-outline: Open notebook](../../notebooks/sem/56_sem_3d.ipynb)

-   ![SEM VTI and Biot](../../figures/gallery/57_sem_vti_and_biot.png){ loading=lazy }

    **Anisotropic and poroelastic · VTI, TTI, Biot**

    ---

    VTI and tilted TI with the Thomsen parameters, and Biot's porous rock with
    its slow P wave, anisotropic permeability, `equation_options` and an
    attenuating frame.

    [:material-notebook-outline: Open notebook](../../notebooks/sem/57_sem_vti_and_biot.ipynb)

</div>

## Examples

<div class="grid cards" markdown>

-   ![FD vs SEM topography](../../figures/gallery/41_fd_vs_sem_topography.png){ loading=lazy }

    **Wavefield · FD vs SEM on topography**

    ---

    The same Gaussian hill two ways: FD on the grid (the image method
    acoustic, the boundary-fitted curvilinear grid elastic) and SEM on a
    Quad9 mesh deformed to the surface, snapshots and gathers side by side.

    [:material-notebook-outline: Open notebook](../../notebooks/sem/41_fd_vs_sem_topography.ipynb)

-   ![FWI Acoustic Marmousi SEM](../../figures/gallery/42_fwi_acoustic_marmousi_sem.png){ loading=lazy }

    **FWI · Acoustic · Marmousi · SEM**

    ---

    The Marmousi workflow on the spectral-element solver: the grid is
    interpolated onto the GLL nodes and the gradient comes back on the grid.
    `impl='eager'` or `'c'`.

    [:material-notebook-outline: Open notebook](../../notebooks/sem/42_fwi_acoustic_marmousi_sem.ipynb)

-   ![FWI batched local windows SEM](../../figures/gallery/44_sem_batched_local_window_fwi.png){ loading=lazy }

    **FWI · Batched per-shot local windows · SEM**

    ---

    The SEM twin of the streamer example: every shot's window in one batched
    `PropSEM` call (`impl='c'`, `memory=BoundarySaving()`), frequency continuation
    from a smooth start.

    [:material-notebook-outline: Open notebook](../../notebooks/sem/44_sem_batched_local_window_fwi.ipynb)

-   ![SEM receivers](../../figures/gallery/47_sem_receivers.png){ loading=lazy }

    **Receivers · pressure, particle velocity, rotation, DAS**

    ---

    One marine run records every sensor where it sits: a dual-sensor streamer
    in the water, nodes on the sea floor (velocity, pressure, rotation) and a
    DAS fibre's strain rate.

    [:material-notebook-outline: Open notebook](../../notebooks/sem/47_sem_receivers.ipynb)

-   ![SEM illumination](../../figures/gallery/48_sem_illumination.png){ loading=lazy }

    **Illumination · RTM under a hill**

    ---

    An RTM image under a hill, compensated by the source illumination
    (`compute_illumination`, the pseudo-Hessian), with the receiver
    illumination beside it.

    [:material-notebook-outline: Open notebook](../../notebooks/sem/48_sem_illumination.ipynb)

-   ![SEM attenuation](../../figures/gallery/49_sem_attenuation.png){ loading=lazy }

    **Attenuation · records with and without Q, the constant-Q fit**

    ---

    An elastic and an acoustic record with and without attenuation
    (`ViscoElasticVSSEM2DDeformed`, `ViscoAcousticPotentialSEM2D`), and the Q
    that the default and the nonlinear (`fit="nonlinear"`) constant-Q fits realise.

    [:material-notebook-outline: Open notebook](../../notebooks/sem/49_sem_attenuation.ipynb)

-   ![SEM plane waves](../../figures/gallery/58_sem_plane_wave.png){ loading=lazy }

    **Plane waves · P, SV, SH, Rayleigh through an injection band**

    ---

    SPECFEM2D's `initialfield` on the C-PML: a plane SV wave from below, past
    the critical angle, a Rayleigh wave, a P wave and an SH wave, entering
    through a band around a box, then a hill, a canyon and a soft basin inside it.

    [:material-notebook-outline: Open notebook](../../notebooks/sem/58_sem_plane_wave.ipynb)

-   ![SEM visco-elastic in 3-D](../../figures/gallery/59_sem_visco_elastic3d.png){ loading=lazy }

    **Attenuation · visco-elastic in 3-D**

    ---

    `ViscoElasticVSSEM3D`: a point force in a whole space with and without
    attenuation; `ViscoElasticVSSEM3DDeformed`: the same under a hill, with a
    free surface.

    [:material-notebook-outline: Open notebook](../../notebooks/sem/59_sem_visco_elastic3d.ipynb)

-   ![SEM anisotropy in 3-D](../../figures/gallery/60_sem_tti3d.png){ loading=lazy }

    **Anisotropy · VTI and TTI in 3-D**

    ---

    `ElasticVTISEM3D` and `ElasticTTISEM3D`: the wavefronts of a point force in a VTI
    and a tilted medium, a shear wave splitting across a horizontal symmetry axis,
    and the tilted medium under a hill with a free surface.

    [:material-notebook-outline: Open notebook](../../notebooks/sem/60_sem_tti3d.ipynb)

-   ![SEM curved sea floor in 3-D](../../figures/gallery/61_sem_seafloor3d.png){ loading=lazy }

    **Interfaces · a curved sea floor in 3-D**

    ---

    `PropSEM(interfaces=...)` on the Hex27 mesh: element layers that follow a
    seamount, water and rock in `BiotVSSEM3DDeformed`, an air gun recorded by
    hydrophones and sea-floor geophones.

    [:material-notebook-outline: Open notebook](../../notebooks/sem/61_sem_seafloor3d.ipynb)

-   ![SEM graded mesh](../../figures/gallery/62_sem_graded_mesh.png){ loading=lazy }

    **Graded mesh · taller element rows where the rock is faster**

    ---

    `suggest_grading` grows the element rows with the wave speed: the same records and a
    gradient on the model grid with fewer elements, and `check_discretization` before the run.

    [:material-notebook-outline: Open notebook](../../notebooks/sem/62_sem_graded_mesh.ipynb)

-   ![SEM doubling layers](../../figures/gallery/63_sem_doubling_layers.png){ loading=lazy }

    **Doubling layers · wider elements where the rock is faster**

    ---

    `suggest_grading(coarsen=True)` widens the elements with the wave speed, joined by rows of
    doubling bricks: the same records with fewer elements, a gradient on the model grid, and
    the time step kept.

    [:material-notebook-outline: Open notebook](../../notebooks/sem/63_sem_doubling_layers.ipynb)

-   ![SEM SPECFEM2D input](../../figures/gallery/64_sem_specfem2d_input.png){ loading=lazy }

    **SPECFEM2D input · reading a case and running it as it is**

    ---

    `read_specfem2d` reads a SPECFEM2D directory and runs it on `PropSEM.from_mesh`: the
    records laid over SPECFEM2D's own, a gradient on the same mesh, a case with Stacey
    edges run as a C-PML grown outside it, SH waves and attenuation.

    [:material-notebook-outline: Open notebook](../../notebooks/sem/64_sem_specfem2d_input.ipynb)

-   ![SEM whole Earth](../../figures/gallery/105_sem_global_prem.png){ loading=lazy }

    **Whole Earth · PREM seismograms on a cubed sphere**

    ---

    `sweep.sem.globe`: a cubed-sphere mesh with PREM, the solid mantle and
    inner core coupled to the fluid outer core, and the deep 1994 Bolivia
    earthquake recorded along a profile to 175°.

    [:material-notebook-outline: Open notebook](../../notebooks/sem/105_sem_global_prem.ipynb)

-   ![SEM whole Earth with attenuation](../../figures/gallery/106_sem_global_attenuation.png){ loading=lazy }

    **Whole Earth · seismograms with attenuation**

    ---

    PREM's shear Q as three standard linear solids (SPECFEM3D_GLOBE's
    attenuation): the same earthquake with and without it at 30°, 60° and 90°.

    [:material-notebook-outline: Open notebook](../../notebooks/sem/106_sem_global_attenuation.ipynb)

-   ![SEM whole Earth with transverse isotropy](../../figures/gallery/107_sem_global_transverse_isotropy.png){ loading=lazy }

    **Whole Earth · seismograms with transverse isotropy**

    ---

    PREM's radially anisotropic upper mantle (SPECFEM3D_GLOBE's transverse
    isotropy): Love waves with and without it at 40°, 70° and 100°.

    [:material-notebook-outline: Open notebook](../../notebooks/sem/107_sem_global_transverse_isotropy.ipynb)

-   ![SEM whole Earth with gravity](../../figures/gallery/108_sem_global_gravity.png){ loading=lazy }

    **Whole Earth · seismograms with gravity**

    ---

    PREM's background gravity in the Cowling approximation (SPECFEM3D_GLOBE's
    `GRAVITY`): the same earthquake with and without it at 30°, 60° and 90°.

    [:material-notebook-outline: Open notebook](../../notebooks/sem/108_sem_global_gravity.ipynb)

-   ![SEM whole Earth with rotation](../../figures/gallery/109_sem_global_rotation.png){ loading=lazy }

    **Whole Earth · seismograms with rotation**

    ---

    The Coriolis force of the Earth's rotation (SPECFEM3D_GLOBE's `ROTATION`):
    three hours at 30°, 60° and 90° with and without it.

    [:material-notebook-outline: Open notebook](../../notebooks/sem/109_sem_global_rotation.ipynb)

-   ![SEM whole Earth on an ellipsoid with oceans](../../figures/gallery/110_sem_global_shape_ocean.png){ loading=lazy }

    **Whole Earth · an elliptical Earth with oceans**

    ---

    SPECFEM3D_GLOBE's ellipticity and ocean load: what each changes in the records
    at 30°, 60° and 90°.

    [:material-notebook-outline: Open notebook](../../notebooks/sem/110_sem_global_shape_ocean.ipynb)

-   ![SEM whole-Earth sensitivity kernel](../../figures/gallery/111_sem_global_kernels.png){ loading=lazy }

    **Whole Earth · sensitivity kernels by autograd**

    ---

    One `backward()` through a whole-Earth simulation on CUDA: the shear-modulus
    kernel of a record's energy, as SPECFEM3D_GLOBE's adjoint runs compute it.

    [:material-notebook-outline: Open notebook](../../notebooks/sem/111_sem_global_kernels.ipynb)

-   ![SEM whole-Earth mesh with doublings](../../figures/gallery/112_sem_global_mesh_doubling.png){ loading=lazy }

    **Whole Earth · a mesh with SPECFEM's doublings**

    ---

    The cubed-sphere mesh with its lateral resolution halved three times on the way
    down: eight times fewer elements at `nex = 32`, the same long-period records.

    [:material-notebook-outline: Open notebook](../../notebooks/sem/112_sem_global_mesh_doubling.ipynb)

-   ![SEM whole-Earth source gradient](../../figures/gallery/114_sem_global_source_gradient.png){ loading=lazy }

    **Whole Earth · a CMT recovered by its gradient**

    ---

    `CMTParameters` makes the moment tensor, origin time and position autograd
    leaves: a perturbed CMT returns to the catalogue's in 30 iterations on CUDA.

    [:material-notebook-outline: Open notebook](../../notebooks/sem/114_sem_global_source_gradient.ipynb)

</div>
