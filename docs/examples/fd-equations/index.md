# FD equations

One notebook per finite-difference equation, all built the same way: a
parameter cell where you pick the source and receiver types, the list of what
the equation accepts, wavefield snapshots, shot gathers, and one figure on what
sets the equation apart, each on a model chosen to show it. The linearised
(Born) and 3-D versions of the equation close each notebook.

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

</div>
