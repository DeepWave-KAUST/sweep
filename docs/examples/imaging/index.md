# Imaging

RTM, custom imaging conditions, the reflection-FWI velocity gradient, Born
modelling and LSRTM, and angle-domain common-image gathers.

<div class="grid cards" markdown>

-   ![RTM Acoustic Marmousi](../../figures/gallery/08_rtm_acoustic_marmousi.png){ loading=lazy }

    **RTM · Acoustic · Marmousi**

    ---

    Reverse-time migration on full 12.5 m Marmousi with a 15 Hz Ricker —
    the RTM image as the gradient of an inner-product loss through the
    boundary-saving backward, with background subtraction, near-offset
    mask and illumination compensation. A clean reflectivity image in
    <3 s on 30 shots.

    [:material-notebook-outline: Open notebook](../../notebooks/imaging/08_rtm_acoustic_marmousi.ipynb)

-   ![Custom gradients](../../figures/gallery/14_custom_gradient.png){ loading=lazy }

    **Custom gradients · imaging condition**

    ---

    Register your own imaging condition — override the default correlation with
    a user-defined gradient kernel via the autograd hook and compare it to the
    built-in one.

    [:material-notebook-outline: Open notebook](../../notebooks/imaging/14_custom_gradient.ipynb)

-   ![RWI velocity gradient](../../figures/gallery/32_rwi_acoustic_vs_lsrtm_gradient.png){ loading=lazy }

    **Reflection FWI · where the velocity gradient comes from**

    ---

    The RWI velocity gradient splits into a transmission half and a reflection
    half from two equations: `Acoustic` gives term I, `AcousticBorn` gives
    II+III+IV. Shows the paper's eq. 15 identity, how to weight the image-point
    term III with the paper's beta, and the same anatomy in 3-D, where the
    wavepath becomes a pair of tubes and the image point a Fresnel-zone patch.

    [:material-notebook-outline: Open notebook](../../notebooks/imaging/32_rwi_acoustic_vs_lsrtm_gradient.ipynb)

-   ![LSRTM elastic](../../figures/gallery/45_lsrtm_elastic.png){ loading=lazy }

    **LSRTM · elastic (Born, variable density)**

    ---

    `ElasticBorn`, the Born equation of `Elastic` (Li et al. 2019): Born data
    checked against a finite difference of `Elastic` data, elastic RTM and
    least-squares RTM of δvp, δvs and δρ on `impl='c'`, and the background
    (elastic RWI) gradient on `impl='eager'`.

    [:material-notebook-outline: Open notebook](../../notebooks/imaging/45_lsrtm_elastic.ipynb)

-   ![LSRTM pure-qP VTI / TTI](../../figures/gallery/34_lsrtm_qp_vti_tti.png){ loading=lazy }

    **LSRTM · pure-qP VTI / TTI**

    ---

    `AcousticVTIBorn` / `AcousticTTIBorn`, the Born pair of the pure-qP
    equations, on a tilted anisotropic bed: TTI Born data imaged by RTM and by
    least-squares RTM with the isotropic, VTI and TTI operators. Only TTI puts
    the tilted bed where it is; VTI does worse than ignoring the anisotropy.

    [:material-notebook-outline: Open notebook](../../notebooks/imaging/34_lsrtm_qp_vti_tti.ipynb)

-   ![ADCIG](../../figures/gallery/16_adcig.png){ loading=lazy }

    **ADCIG · Poynting (custom backward)**

    ---

    Angle-domain common-image gathers via a *custom imaging condition* plugged
    into the eager backward with `register_gradient` — Poynting-vector recipe.
    For the space-lag ADCIG (2D + 3D, CUDA `compute_adcig`) see the next card.

    [:material-notebook-outline: Open notebook](../../notebooks/imaging/16_adcig.ipynb)

-   ![Space-lag ADCIG](../../figures/gallery/22_adcig_space_lag.png){ loading=lazy }

    **ADCIG · space-lag (2D & 3D)**

    ---

    Subsurface-offset extended imaging condition (Sava & Fomel) via the built-in
    CUDA `compute_adcig` toggle, then slant-stack to angle. Boundary-saving path,
    acoustic 2D & 3D.

    [:material-notebook-outline: Open notebook](../../notebooks/imaging/22_adcig_space_lag.ipynb)

</div>
