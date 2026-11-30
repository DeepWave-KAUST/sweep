# FD equations

One notebook per finite-difference equation, all built the same way: a
parameter cell where you pick the source and receiver types, the list of what
the equation accepts, wavefield snapshots, shot gathers, and one figure on what
sets the equation apart, each on a model chosen to show it. The linearised
(Born) and 3-D versions of the equation, where they exist, close each notebook.

<div class="grid cards" markdown>

-   ![Acoustic](../../figures/gallery/63_fd_acoustic.png){ loading=lazy }

    **Acoustic · wavefields, receiver lines and shot gathers**

    ---

    A marine model with a salt dome: snapshots, a surface line and a borehole
    recorded in one run, the free surface, `AcousticBorn`, `Acoustic3D` and
    Marmousi.

    [:material-notebook-outline: Open notebook](../../notebooks/fd-equations/63_fd_acoustic.ipynb)

-   ![Elastic](../../figures/gallery/64_fd_elastic.png){ loading=lazy }

    **Elastic · wavefields, source and receiver types, shot gathers**

    ---

    A land model with a weathering layer and a free surface: explosion,
    vertical and horizontal force side by side on `vx` and `vz`, `ElasticBorn`
    with `dvp` and `dvs`, and `Elastic3D`.

    [:material-notebook-outline: Open notebook](../../notebooks/fd-equations/64_fd_elastic.ipynb)

-   ![DAS](../../figures/gallery/65_fd_das.png){ loading=lazy }

    **DAS · surface and borehole fibres, helical fibres, shot gathers**

    ---

    `DASZhao` fibres along the surface and down a well next to geophones,
    straight against helical fibres, `DASMu` under a free surface, and fibres
    along x and y in `DASZhao3D`.

    [:material-notebook-outline: Open notebook](../../notebooks/fd-equations/65_fd_das.ipynb)

-   ![Acoustic1st](../../figures/gallery/66_fd_acoustic1st.png){ loading=lazy }

    **Acoustic1st · pressure and particle velocity, up/down separation**

    ---

    Ocean-bottom nodes record `p`, `vx` and `vz` in one run; pressure and vertical
    velocity together split the record into up- and downgoing waves.

    [:material-notebook-outline: Open notebook](../../notebooks/fd-equations/66_fd_acoustic1st.ipynb)

-   ![AcousticVRZ](../../figures/gallery/67_fd_acoustic_vrz.png){ loading=lazy }

    **AcousticVRZ · reflections from density alone**

    ---

    A model whose velocity is constant and whose density is not: `Acoustic` sees
    nothing, `AcousticVRZ` and `AcousticVRR` reflect; `AcousticVRZ3D`.

    [:material-notebook-outline: Open notebook](../../notebooks/fd-equations/67_fd_acoustic_vrz.ipynb)

-   ![AcousticCurvilinear](../../figures/gallery/68_fd_acoustic_curvilinear.png){ loading=lazy }

    **AcousticCurvilinear · a free surface that follows the topography**

    ---

    One shot through a hill and a valley on a boundary-fitted grid, against a flat
    free surface.

    [:material-notebook-outline: Open notebook](../../notebooks/fd-equations/68_fd_acoustic_curvilinear.ipynb)

-   ![ViscoAcoustic](../../figures/gallery/69_fd_visco_acoustic.png){ loading=lazy }

    **ViscoAcoustic · a gas cloud and constant-Q attenuation**

    ---

    A Q = 10 gas cloud dims and broadens the reflection beneath it, against the
    lossless `Acoustic`.

    [:material-notebook-outline: Open notebook](../../notebooks/fd-equations/69_fd_visco_acoustic.ipynb)

-   ![Pure-qP VTI and TTI](../../figures/gallery/70_fd_acoustic_qp.png){ loading=lazy }

    **Pure-qP VTI and TTI · anisotropic wavefronts and a tilted layer**

    ---

    `AcousticVTI`, `AcousticTariq` and `AcousticTTI` wavefronts, a shot over a tilted
    shale, and `AcousticTTIBorn`.

    [:material-notebook-outline: Open notebook](../../notebooks/fd-equations/70_fd_acoustic_qp.ipynb)

-   ![AcousticVTI1st](../../figures/gallery/71_fd_acoustic_vti1st.png){ loading=lazy }

    **AcousticVTI1st · first-order VTI with velocities and two stresses**

    ---

    Duveneck's system over an anisotropic shale: `sH`, `sV`, `vx`, `vz`, and the 3-D
    form `AcousticVTI1st3D`.

    [:material-notebook-outline: Open notebook](../../notebooks/fd-equations/71_fd_acoustic_vti1st.ipynb)

-   ![PseudoelasticP](../../figures/gallery/72_fd_pseudoelastic_p.png){ loading=lazy }

    **PseudoelasticP · P waves only, under the sea**

    ---

    A marine shot on ocean-bottom nodes next to `Elastic`: no S, no conversions, no
    Scholte wave.

    [:material-notebook-outline: Open notebook](../../notebooks/fd-equations/72_fd_pseudoelastic_p.ipynb)

-   ![ElasticVRR](../../figures/gallery/73_fd_elastic_vrr.png){ loading=lazy }

    **ElasticVRR · elastic waves from velocities and impedance reflectivities**

    ---

    A density-only layer, the reflectivities `compute_vector_reflectivity` builds,
    and records that match `Elastic`.

    [:material-notebook-outline: Open notebook](../../notebooks/fd-equations/73_fd_elastic_vrr.ipynb)

-   ![ElasticCurvilinear](../../figures/gallery/74_fd_elastic_curvilinear.png){ loading=lazy }

    **ElasticCurvilinear · ground roll over a hill and a valley**

    ---

    Rayleigh waves on a boundary-fitted free surface, against a flat one.

    [:material-notebook-outline: Open notebook](../../notebooks/fd-equations/74_fd_elastic_curvilinear.ipynb)

-   ![ViscoElastic](../../figures/gallery/75_fd_visco_elastic.png){ loading=lazy }

    **ViscoElastic · attenuation in a weathering layer**

    ---

    Low Qp and Qs in the top 60 m take out the ground roll and leave the
    reflections, against `Elastic`.

    [:material-notebook-outline: Open notebook](../../notebooks/fd-equations/75_fd_visco_elastic.ipynb)

-   ![Elastic TTI](../../figures/gallery/76_fd_elastic_tti.png){ loading=lazy }

    **Elastic TTI · qP and qS wavefronts in three discretisations**

    ---

    `ElasticTTI`, `ElasticTTISG` and `ElasticTTI2nd` in one strongly anisotropic
    medium, and a shot over a tilted layer.

    [:material-notebook-outline: Open notebook](../../notebooks/fd-equations/76_fd_elastic_tti.ipynb)

-   ![Biot](../../figures/gallery/77_fd_biot.png){ loading=lazy }

    **Biot · fast P, slow P and S at a brine–gas contact**

    ---

    Poroelastic waves from rock and fluid properties; the slow wave on the pore
    pressure, made at the source and at the contact.

    [:material-notebook-outline: Open notebook](../../notebooks/fd-equations/77_fd_biot.ipynb)

</div>
