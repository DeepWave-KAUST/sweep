# Symbolic PDEs

Equations written with `sweep.symbolic`: declare the models and fields, write one
equation per field, and `build()` an equation class that runs through
`PropTorch(impl="eager")` like a shipped one. Each notebook writes one PDE, runs one
batch of shots on a 2-D grid and animates the wavefield. The
[Symbolic PDEs user guide](../../user-guide/symbolic.md) covers what the DSL accepts.

## Second-order equations

<div class="grid cards" markdown>

-   ![Acoustic · free surface](../../figures/gallery/87_symbolic_acoustic.png){ loading=lazy }

    **Acoustic · free surface**

    ---

    `p_tt = vp² ∇²p` with a pressure-release surface, over a layer and a fast lens.

    [:material-notebook-outline: Open notebook](../../notebooks/symbolic/87_symbolic_acoustic.ipynb)

-   ![Pseudo-acoustic VTI](../../figures/gallery/88_symbolic_vti.png){ loading=lazy }

    **Pseudo-acoustic VTI**

    ---

    Two coupled fields `p`, `q`; an isotropic and a VTI shot in one batch.

    [:material-notebook-outline: Open notebook](../../notebooks/symbolic/88_symbolic_vti.ipynb)

-   ![Klein-Gordon](../../figures/gallery/89_symbolic_klein_gordon.png){ loading=lazy }

    **Klein-Gordon**

    ---

    A mass term, `-m² u`, makes the waves dispersive; two masses in one batch.

    [:material-notebook-outline: Open notebook](../../notebooks/symbolic/89_symbolic_klein_gordon.ipynb)

-   ![Flexural waves · fourth derivatives](../../figures/gallery/90_symbolic_flexural.png){ loading=lazy }

    **Flexural waves · fourth derivatives**

    ---

    `u_tt = -κ (u_xxxx + u_zzzz)` with `u.dx4`, `u.dz4`; a stiff disk.

    [:material-notebook-outline: Open notebook](../../notebooks/symbolic/90_symbolic_flexural.ipynb)

-   ![Variable density · tilted anisotropy](../../figures/gallery/101_symbolic_variable_density_tti.png){ loading=lazy }

    **Variable density · tilted anisotropy**

    ---

    `p.dx`, `rho.dx` and the mixed `p.dz.dx`: a density step reflects, a tilted axis tilts the front.

    [:material-notebook-outline: Open notebook](../../notebooks/symbolic/101_symbolic_variable_density_tti.ipynb)

</div>

## First-order systems (staggered grid)

<div class="grid cards" markdown>

-   ![Acoustic · pressure-velocity](../../figures/gallery/91_symbolic_acoustic_first_order.png){ loading=lazy }

    **Acoustic · pressure-velocity**

    ---

    The staggered first-order system; a density contrast alone reflects.

    [:material-notebook-outline: Open notebook](../../notebooks/symbolic/91_symbolic_acoustic_first_order.ipynb)

-   ![Elliptic anisotropy](../../figures/gallery/92_symbolic_elliptic_anisotropic.png){ loading=lazy }

    **Elliptic anisotropy**

    ---

    A different velocity along each axis gives an elliptical front.

    [:material-notebook-outline: Open notebook](../../notebooks/symbolic/92_symbolic_elliptic_anisotropic.ipynb)

-   ![Elastic · velocity-stress](../../figures/gallery/93_symbolic_elastic.png){ loading=lazy }

    **Elastic · velocity-stress**

    ---

    Virieux's system with Lamé `Coefficient`s; P-S conversion at an interface.

    [:material-notebook-outline: Open notebook](../../notebooks/symbolic/93_symbolic_elastic.ipynb)

-   ![Maxwell TM · ground-penetrating radar](../../figures/gallery/94_symbolic_maxwell_tm.png){ loading=lazy }

    **Maxwell TM · ground-penetrating radar**

    ---

    `Ey`, `Hx`, `Hz` on a Yee grid; a wet layer and a buried pipe.

    [:material-notebook-outline: Open notebook](../../notebooks/symbolic/94_symbolic_maxwell_tm.ipynb)

-   ![Shallow water · tsunami](../../figures/gallery/95_symbolic_shallow_water.png){ loading=lazy }

    **Shallow water · tsunami**

    ---

    The linear long-wave equations; a wave slows and refracts on a shelf.

    [:material-notebook-outline: Open notebook](../../notebooks/symbolic/95_symbolic_shallow_water.ipynb)

-   ![Linear MHD](../../figures/gallery/96_symbolic_mhd.png){ loading=lazy }

    **Linear MHD**

    ---

    Ideal magnetohydrodynamics with a background field; anisotropic fronts and slow-mode cusps.

    [:material-notebook-outline: Open notebook](../../notebooks/symbolic/96_symbolic_mhd.ipynb)

</div>

## Dissipative terms

<div class="grid cards" markdown>

-   ![Heat equation](../../figures/gallery/97_symbolic_heat.png){ loading=lazy }

    **Heat equation**

    ---

    `T_t = κ ∇²T` as a dissipative term; diffusion along a conductive strip.

    [:material-notebook-outline: Open notebook](../../notebooks/symbolic/97_symbolic_heat.ipynb)

-   ![Unsteady Stokes](../../figures/gallery/98_symbolic_stokes.png){ loading=lazy }

    **Unsteady Stokes**

    ---

    Viscous flow with artificial compressibility; two viscosities in one batch.

    [:material-notebook-outline: Open notebook](../../notebooks/symbolic/98_symbolic_stokes.ipynb)

</div>

## Damping and memory variables

<div class="grid cards" markdown>

-   ![Lossy radar · conductivity](../../figures/gallery/99_symbolic_lossy_gpr.png){ loading=lazy }

    **Lossy radar · conductivity**

    ---

    `-σ/ε Ey`, a field in its own equation; dry sand and a moist soil in one batch.

    [:material-notebook-outline: Open notebook](../../notebooks/symbolic/99_symbolic_lossy_gpr.ipynb)

-   ![Damped acoustic · telegraph](../../figures/gallery/100_symbolic_damped_acoustic.png){ loading=lazy }

    **Damped acoustic · telegraph**

    ---

    `p_tt + η p_t = c² ∇²p`, the damping centred in time; two dampings in one batch.

    [:material-notebook-outline: Open notebook](../../notebooks/symbolic/100_symbolic_damped_acoustic.ipynb)

-   ![Viscoacoustic · memory variable](../../figures/gallery/102_symbolic_sls_viscoacoustic.png){ loading=lazy }

    **Viscoacoustic · memory variable**

    ---

    A standard linear solid: a first-order memory field `r` beside `p_tt`; attenuation and dispersion.

    [:material-notebook-outline: Open notebook](../../notebooks/symbolic/102_symbolic_sls_viscoacoustic.ipynb)

</div>

## Devices

<div class="grid cards" markdown>

-   ![CPU, CUDA or MPS](../../figures/gallery/103_symbolic_devices.png){ loading=lazy }

    **CPU, CUDA or MPS**

    ---

    One PDE on every device torch finds; the three places that name the device, agreement to round-off, and timings.

    [:material-notebook-outline: Open notebook](../../notebooks/symbolic/103_symbolic_devices.ipynb)

</div>
