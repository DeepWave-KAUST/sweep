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

-   ![RTM Poynting](../../figures/gallery/116_rtm_poynting.png){ loading=lazy }

    **RTM · Poynting-vector imaging condition**

    ---

    The low-frequency RTM artefact and the direction-weighted imaging condition
    of Yoon & Marfurt (2006), written as a `register_gradient` callback: the
    paper's gradient-model shot, then a stack over a hard contrast, where the
    weight removes the artefact and also the weak reflectors it overlaps.

    [:material-notebook-outline: Open notebook](../../notebooks/imaging/116_rtm_poynting.ipynb)

-   ![RTM up/down](../../figures/gallery/117_rtm_updown.png){ loading=lazy }

    **RTM · up/down decomposition imaging condition**

    ---

    Liu et al. (2011): split the source and receiver fields into down- and
    up-going parts and correlate only the opposite pairs, as a
    `register_gradient` callback with a Hilbert transform along depth. Shows
    the four terms one by one, the wide-angle energy the split keeps, the
    de-primary condition of Fei et al. (2015), and the same callback on
    `AcousticVTI` and `AcousticTTI`.

    [:material-notebook-outline: Open notebook](../../notebooks/imaging/117_rtm_updown.ipynb)

-   ![Elastic RTM PP and PS](../../figures/gallery/118_rtm_elastic_pp_ps.png){ loading=lazy }

    **Elastic RTM · PP and PS images (divergence and curl)**

    ---

    Yan and Sava (2008): separate the reconstructed elastic fields into P and S
    with divergence and curl inside a `register_gradient` callback and
    correlate the modes. Compares component and mode images, corrects the PS
    polarity before the stack, and shows the crosstalk the separation keeps.

    [:material-notebook-outline: Open notebook](../../notebooks/imaging/118_rtm_elastic_pp_ps.ipynb)

-   ![TI wave-mode separation](../../figures/gallery/119_ti_wave_mode_separation.png){ loading=lazy }

    **Wave-mode separation · qP and qS in TI media**

    ---

    Divergence and curl leave the modes mixed in a TI medium. Three classic
    fixes on `ElasticTTI2nd` snapshots: the Fourier polarisation projection of
    Dellinger and Etgen (1990), the local space-domain operators of Yan and
    Sava (2009), and the vector decomposition of Zhang and McMechan (2010).

    [:material-notebook-outline: Open notebook](../../notebooks/imaging/119_ti_wave_mode_separation.ipynb)

-   ![Low-rank wave-mode separation](../../figures/gallery/120_lowrank_wave_mode_separation.png){ loading=lazy }

    **Wave-mode separation · low-rank operators for heterogeneous TI**

    ---

    Cheng and Fomel (2014): the position-dependent polarisation projection as a
    Fourier integral operator, made cheap by a low-rank decomposition. Their
    VTI-over-TTI example, the vector decomposition, and rank against accuracy
    on a smoothly varying tilted model.

    [:material-notebook-outline: Open notebook](../../notebooks/imaging/120_lowrank_wave_mode_separation.ipynb)

-   ![Up- and down-going qP and qSV](../../figures/gallery/121_ti_updown_mode_separation.png){ loading=lazy }

    **Wave-mode separation · up/down qP and qSV in TI media**

    ---

    Velocity and stress at one depth, split into down- and up-going qP and qSV
    with the eigenvectors of a layered medium. Direction by energy flux, and
    where the sign of the vertical wavenumber gets it wrong in TTI. `ElasticTTISG` examples in
    VTI, TTI and a two-layer model.

    [:material-notebook-outline: Open notebook](../../notebooks/imaging/121_ti_updown_mode_separation.ipynb)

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
