# SEM: physics

Plane waves, anisotropy, attenuation, SH and poroelastic waves on `PropSEM`. The
solver and its options are in the [SEM propagator](sem.md) guide; the comparisons
with SPECFEM are in [Validation](sem-validation.md).

## Plane-wave incidence

`sources` may be a `PlaneWave`: a plane P, SV or SH wave from below, or a Rayleigh wave along
the surface, SPECFEM2D's `initialfield`. P, SV and Rayleigh waves run on
`ElasticSEM2DDeformed` and `ViscoElasticSEM2DDeformed`, SH waves on `ElasticSHSEM2DDeformed`,
on `impl='eager'`:

```python
from sweep.sem import ElasticSEM2DDeformed, PlaneWave, PropSEM

prop = PropSEM(ElasticSEM2DDeformed, shape=(201, 401), dh=10.0, dt=1e-3, free_surface=True,
               impl="eager", receiver_type=["u_x", "u_z"])
wave = PlaneWave("SV", 25.0)                # 25 degrees from the vertical, towards +x
seis = prop(wavelet, wave, receivers, models=[vp, vs, rho])
free = prop.free_field(wavelet, wave, receivers[0], [vp, vs, rho])   # the plane wave alone
```

| `PlaneWave` | the wave | the wavelet is | SPECFEM2D `source_type` |
| --- | --- | --- | --- |
| `("P", a)` | a plane P wave `a` degrees from the vertical, towards +x for `a > 0` | the incident displacement along the propagation direction | 1 |
| `("SV", a)` | a plane SV wave; past the critical angle its reflected P wave is evanescent | the incident displacement along `(cos a, sin a)` (x, z down), its mirror image for `a < 0` | 2 |
| `("SH", a)` | a plane SH wave, reflected whole by the free surface | the incident `u_y` | 2 with `P_SV = .false.` |
| `("Rayleigh", 90)`, `("Rayleigh", -90)` | a Rayleigh wave along the surface, towards +x or -x | the horizontal displacement on the surface | 3 |
| any, under an absorbing top | the whole-space wave, without the surface's reflections | as above | 4, 5 |

The wave enters through a band of elements one element thick around a box: the domain
reduction method (Bielak et al., 2003). Inside the box the run carries the whole field, the
plane wave of the background and what the medium in the box scatters. From the band out it
carries only the scattered field, which the C-PML absorbs. With `u0` the plane wave, `b` the
box's boundary nodes and `e` the band's other nodes, the band's elements are loaded with
`P_b = -K_be u0_e` and `P_e = K_eb u0_b`, `K` their stiffness; the mass is diagonal, so no
mass term enters. SPECFEM2D starts its run with the plane wave in the mesh and feeds it
through its Stacey edges instead (Bielak's conditions, which its code ties to Stacey).

Inside the box the medium is free: a topography, layers, a basin, attenuation. Outside it --
the band, any margin and the absorbing layer -- it must be the uniform elastic background
under a flat free surface, the plane wave's half-space; anything else is refused, as is a band
that reaches into the absorbing layer.

- **The plane wave.** With a free top it carries the half-space's reflected and converted
  waves; under an absorbing top, the incident wave alone. It is computed in the frequency
  domain from the wavelet's samples, so a delay is the band-limited one. One traction-free
  solve gives the reflections at any angle: past the critical angle the reflected P wave is
  evanescent, and a Rayleigh wave is two evanescent waves, each decaying with depth at a rate
  set by the frequency. Below the critical angle it is SPECFEM2D's formulas to 2e-14
  (`test/sem/test_sem_plane_wave.py`); past it, and as a Rayleigh wave, it solves the wave
  equation with a free surface, and its Rayleigh speed is SPECFEM2D's to 1e-15.
- **`origin`** (model grid units, x first) is where the wavelet is the incident displacement.
  The default is the band's node the wave reaches first, so a wavelet that starts at rest
  starts the run at rest. A run must start at rest: a wave already on the band at the first
  step (more than 1e-3 of its peak) is refused. A Rayleigh wave's vertical motion, like an
  evanescent wave's, is the wavelet's Hilbert transform, whose tails run ahead of the pulse;
  a Ricker needs about 4.5 periods of delay there instead of 1.5.
- **`box`** is `((x0, z0), (x1, z1))` in model grid units, on element edges. The default is one
  element in from the model's edges, from the top down when the top is free. With a
  topography the element rows follow the surface, and `z0`, `z1` count them (`n_order` grid
  rows each).
- **The records.** Inside the box they carry the whole field, in the band a mix, outside it the
  scattered field alone. `free_field(wavelet, wave, points, models)` gives the plane wave at any
  points on the records' times: in a flat half-space the records inside the box are that, to
  the run's own error.
- **Gradients.** The loads are a fixed source computed from the background, with no gradient
  to the model through them; the model inside the box takes its gradient as with any source.
  The loads are linear in the wavelet and carry its gradient.
- **Cost.** The loads are a time series per band node and component, `2 n_band nt` values
  (half that in SH): 160 MB in fp64 for 5000 band nodes over 2000 steps. Every eager memory mode runs them (`Full()`,
  `Ckpt()`, `BoundarySaving()`). `impl='c'` takes one wavelet per shot and refuses them.

The run's error inside the box is the leapfrog's error in time. In a flat half-space (an SV
wave at 20 degrees, 10 Hz, 20 m elements: 8 points per wavelength at 25 Hz) it is 1.4e-3 of the
peak with a 0.4 ms step and 4.1e-4 with 0.2 ms, the leak outside the band falling from 1.6e-4
to 3.9e-5; halving the elements then moves it to 3.5e-4. Against SPECFEM2D:

`test/sem/specfem_compare/run_compare_planewave.py` runs the cases of
`make_specfem_planewave_cases.py`: the rock vp 2, vs 1, rho 1 (no dimensions, as SPECFEM2D's
own plane-wave examples), elements of 0.1, a Ricker of f0 = 1, dt = 2^-9, SPECFEM2D 8.1.0 in
double precision with its Stacey edges and Bielak's conditions on the sides and bottom. Ours
starts earlier, at rest, and the records are aligned on the plane wave's time. Relative L2 over
all receivers and components:

| Case (domain) | ours vs the plane wave | SPECFEM2D vs the plane wave | ours vs SPECFEM2D |
| --- | --- | --- | --- |
| P at 30° (8 x 4) | 2.0e-4 | 2.9e-3 | 3.0e-3 |
| SV at 20° (8 x 4) | 3.7e-4 | 2.3e-3 | 2.3e-3 |
| SV at 40°, past the critical angle (8 x 4) | 4.2e-4 | 2.0e-3 | 2.0e-3 |
| Rayleigh (8 x 4) | 4.0e-4 | 2.5e-3 | 2.7e-3 |
| SH at 30° (8 x 4) | 3.9e-4 | 1.0e-1 | 1.0e-1 |
| P at 20° in a whole space (8 x 4, Stacey on all four sides) | 1.6e-4 | 4.7e-3 | 4.8e-3 |
| P at 30° (24 x 12) | 2.4e-4 | 2.5e-4 | 1.3e-4 |
| SV at 20° (24 x 12) | 4.6e-4 | 2.4e-4 | 2.4e-4 |
| SH at 30° (24 x 12) | 4.8e-4 | 2.7e-4 | 2.3e-4 |
| SV at 20° under a soft basin (24 x 12) | — | — | 2.5e-4 |

- SPECFEM2D starts with the exact plane wave in its mesh; ours is the one the mesh carried in
  from the band. Each run is off the plane wave by its own discretization error.
- In the small domain SPECFEM2D's Stacey edges, 1 to 3 from the receivers, add 2e-3 to 5e-3
  of their own. In the large one they are far from the receivers, and the two runs agree to
  1.3e-4 to 2.5e-4, under the basin (vs 0.5, 2 wide and 0.4 deep) as well.
- SPECFEM2D's amplitude conventions, which the script also fits: below the critical angle
  the incident displacement at its reference point is the Ricker `R(t - t0)` (fitted 0.999996
  to 1.0002). Past it and for the Rayleigh wave it is
  `-0.5 R(t - 1.2 / f0)`, from its frequency-domain field (`paco_beyond_critical`; fitted
  -0.50007 and -0.50028). In SH it is `cos(a) R`, the x component of its SV polarization
  (0.866027 at 30°).
- In SH, SPECFEM2D's Stacey edges take no Bielak terms: the SH branch of
  `compute_stacey_elastic.f90` damps `rho vs v_y` alone, so the incident wave is not fed in
  there and the records near the edges miss the plane wave by up to 20% of the peak.
- SPECFEM2D computes its frequency-domain field point by point, at 32768 frequencies in the
  large domain, which made those cases too slow to run (under 500 of 460000 points in ten
  minutes). The past-critical and Rayleigh cases are compared in the small domain only.

Notebook 58 runs an SV wave in the flat half-space, past the critical angle, a Rayleigh wave,
a hill and a canyon, and a soft basin.

## Anisotropic media

`ElasticVTISEM2DDeformed` is the velocity-stress elastic SEM in a VTI medium, one with a
vertical symmetry axis: its models are `vp`, `vs` (the vertical velocities), `rho` and
Thomsen's `epsilon` and `delta` (`sweep.sem.thomsen_to_vti_cij`). `ElasticTTISEM2DDeformed`
tilts the axis by a sixth model, `theta` (radians), with the closed-form Bond rotation of the
FD `ElasticTTI2nd`, in its axes (z down) and with its sign of `theta`
(`sweep.sem.thomsen_to_tti_cij`). The tilt adds the couplings `c15` and `c35` of the normal
stresses to the shear strain; `theta = 0` is the VTI class, and all six models are
differentiable.

```python
from sweep.sem import ElasticTTISEM2DDeformed, PropSEM

solver = PropSEM(ElasticTTISEM2DDeformed, shape=(nz, nx), dh=2.5, dt=2e-4,
                 free_surface=True, source_type=["vz"], receiver_type=["vx", "vz"])
seis = solver(wavelet, sources, receivers, models=[vp, vs, rho, epsilon, delta, theta])
```

The fastest wave is not `vp`: along the plane of isotropy the P velocity is
`vp sqrt(1 + 2 epsilon)`, and the time step has to allow for it.

Both classes agree with SPECFEM2D's anisotropic elastic medium to 1e-13 (see
[Against SPECFEM2D](sem-validation.md#against-specfem2d)). That medium is SPECFEM2D's material type 2,
`c11 c13 c15 c33 c35 c55`; in its z-up axes `c15` and `c35` change sign. The cases are a VTI
shale (`epsilon = 0.25`, `delta = 0.10`) with a vertical and a 30° axis, each with a point
force and with an explosion. They need the box with free sides, because SPECFEM2D's C-PML
and Stacey conditions use isotropic moduli in anisotropic elements. Against SPECFEM2D in its
default single precision the records agree to 3-5e-5, the round-off of a 6000-step fp32 run.

### Anisotropy in 3-D

`ElasticVTISEM3D` and `ElasticTTISEM3D` (Hex8), with `ElasticVTISEM3DDeformed` and
`ElasticTTISEM3DDeformed` on the Hex27 mesh of a topography, are the 3-D velocity-stress SEM
in a transversely isotropic medium. The VTI models are `vp`, `vs` (the vertical velocities),
`rho` and Thomsen's `epsilon`, `delta` and `gamma`; the TTI classes add the tilt `theta` of
the symmetry axis from the vertical and its azimuth `phi` from x toward y (radians). The
parameters and the Bond rotation are those of the FD `ElasticTTISG3D`
(`sweep.sem.constitutive.thomsen_to_cij3d`), so at `phi = 0` the tilt is that of
`ElasticTTISEM2DDeformed`. As in 2-D only the stress update changes: the stiffnesses (21 for
the TTI classes, 9 for VTI) act on the six strain rates, and the time loop, the C-PML, the
free surface, the sources and receivers and the gradients are those of `ElasticVSSEM3D`.

```python
from sweep.sem import ElasticTTISEM3DDeformed, PropSEM

solver = PropSEM(ElasticTTISEM3DDeformed, shape=(nz, ny, nx), dh=10.0, dt=5e-4,
                 topography=topo, free_surface=True, source_type=["vz"],
                 receiver_type=["vx", "vy", "vz"])
seis = solver(wavelet, sources, receivers,
              models=[vp, vs, rho, epsilon, delta, gamma, theta, phi])
```

Where `|theta|` is below 1e-7 the stiffnesses are exactly the VTI ones, and a TTI medium
without tilt runs the VTI step bit for bit. The gradient in `theta` there is still the
rotation's, so an inversion that starts from a vertical axis can update the tilt; the FD
class switches to the VTI entries there, which removes that gradient. The time step has to
allow for the fastest wave, `vp sqrt(1 + 2 epsilon)` along the plane of isotropy for a
positive `epsilon`.

`test/sem/test_sem_tti3d.py` checks the isotropic limit on both meshes and the TTI class
without tilt against the VTI class, bit for bit. It also checks an axis tilted by 90 degrees
toward x and toward y against the VTI problem turned by the same rotation, which the cubic
mesh maps onto itself; the records agree to round-off, which checks all 21 stiffnesses in the
step. Further checks: the stiffnesses against `ElasticTTISG3D`'s, the gradient in the tilt at
zero tilt against central differences, boundary saving against the full tape in a box
without absorbing layers, a flat Hex27 mesh against Hex8, and a tilted medium in the C-PML
over 2 s. The C-PML stretches the coordinates as for an isotropic medium; in a strongly
anisotropic medium such a layer can become unstable, as any perfectly matched layer can, so
long runs in such media need checking. Against SPECFEM3D's anisotropic medium, given the same
21 stiffnesses, the records agree to 5e-14 for a vertical and for a tilted axis (see
[Against SPECFEM3D](sem-validation.md#against-specfem3d)). Notebook 60 shows the wavefronts and shear-wave
splitting.

All four classes run on `impl='c'`: the CUDA kernels of `ElasticVSSEM3D` (and of
`ElasticVSSEM3DDeformed` on Hex27) with the nine or 21 stiffnesses in the stress update, and
the stiffness gradients go on to the Thomsen parameters, the tilt and the azimuth through the
same `thomsen_to_cij3d` as on eager. The records and the gradients in every model agree with
eager to 2e-7 to 2e-6 in relative L2, with the C-PML, on Hex8 and on a curved Hex27
(`test/sem/test_sem_c_tti3d.py`). On an A100 (16³ elements, order 4, 400 steps, forward and
backward) the VTI classes took 1.1× and the TTI classes 1.4× the time of the isotropic
kernels on the same mesh.

## Visco-elastic attenuation

`ViscoElasticVSSEM2DDeformed` adds attenuation to `ElasticVSSEM2DDeformed` with the
rheology of the FD `sweep.equations.ViscoElastic`, which is also SPECFEM2D's: `n_sls`
standard linear solids whose relaxation times are fixed over the band `f_band`, with
strengths fitted for a constant `Qp` and `Qs` over that band. The default band, a factor 12
around `f_ref`, is that of SPECFEM2D's original fit; its current fit spans `f_ref / 10` to
`10 f_ref`. The models are `vp`, `vs`, `rho`, `Qp` and `Qs`, where `vp` and `vs` are the
phase velocities at `f_ref`:

```python
from sweep.sem import PropSEM, ViscoElasticVSSEM2DDeformed

solver = PropSEM(ViscoElasticVSSEM2DDeformed, shape=(nz, nx), dh=5.0, dt=5e-4,
                 free_surface=True, f_dominant=12.0, source_type=["sxx", "szz"],
                 receiver_type=["vx", "vz"], equation_options={"f_ref": 12.0, "n_sls": 3})
seis = solver(wavelet, sources, receivers, models=[vp, vs, rho, qp, qs])
```

The memory variables are element-local, as the stresses are, and they are updated as in the
FD class at every GLL node. The explicit stress update runs at the unrelaxed velocities,
which exceed `vp` and `vs` for a finite Q (by about 8% at Q = 10 over the default band), so
the time step should be taken from those (`unrelaxed_velocities()` of the built equation).
All five models are differentiable. Q must exceed the lower bound of the fit (about 1.8 for
three mechanisms over the default band), and element arrays of `Q = inf` give the elastic
step bit for bit. The C-PML terms run on every element, without the band split. Boundary
saving is refused because the attenuation is dissipative; use `Full()` or
`Ckpt(chunks=...)`.

Two conventions of SPECFEM2D's `ATTENUATION_VISCOELASTIC` differ from the defaults, and
both are options:

- **Velocities at `f_ref`.** By default `vp` and `vs` are the phase velocities at `f_ref`.
  With `equation_options={"velocities": "real_modulus"}`, `rho vp^2` and `rho vs^2` are
  instead the real parts of the moduli at `f_ref`, which is how SPECFEM2D's
  `READ_VELOCITIES_AT_f0` reads them. Its phase velocity at `f_ref` is then higher than
  `vp`, by about `3 / (8 Q^2)`, or 4e-4 at Q = 30.
- **The constant-Q fit.** By default the least squares samples the band at 200 frequencies.
  With `n_fit = 2 n_sls - 1` it samples SPECFEM2D's frequencies instead: `2 n_sls - 1` of
  them, log-spaced, ends included.

`test/sem/test_sem_visco_elastic.py` checks the elastic limit, the checkpointed and vmapped
rollouts, the gradients in `vp`, `Qp` and `Qs` against central differences, and the two
options against SPECFEM2D's formulas. Against SPECFEM2D itself (Q = 30, three mechanisms over
its band `f_ref / 10 .. 10 f_ref`; see [Against SPECFEM2D](sem-validation.md#against-specfem2d)), the records
differ by 0.9% in relative L2 with the defaults. The difference is almost entirely a time
shift from the velocity reading: the visco/elastic spectral ratios of the two codes agree to
0.1% in amplitude, and differ in phase linearly with frequency. With both options the
records agree to 2e-4 at a time step of 0.2 ms. What is left is the time scheme of the memory
variables: SPECFEM2D convolves its strain memories recursively at the displacement's step,
while ours advance by the trapezoidal rule at the half step. Both are second order in `dt`,
and halving the step divides the difference by four (4.2e-5 at 0.1 ms).
`test/sem/specfem_compare/run_compare_visco.py`, an earlier comparison on a half-space with
Stacey sides, gives 1.2% for the visco-elastic records and 1.7% for the elastic ones; there the
absorbing conditions of the two codes differ as well.

### Visco-elastic in 3-D

`ViscoElasticVSSEM3D` (Hex8) and `ViscoElasticVSSEM3DDeformed` (Hex27, under a topography)
add the same rheology to `ElasticVSSEM3D` and `ElasticVSSEM3DDeformed`: six memory variables
per mechanism (`xx`, `yy`, `zz`, `xy`, `xz`, `yz`), the same models, options and refusals.
With the C-PML of the velocity-stress classes they are the 3-D classes that combine
attenuation, a topography and absorbing boundaries:

```python
from sweep.sem import PropSEM, ViscoElasticVSSEM3DDeformed

solver = PropSEM(ViscoElasticVSSEM3DDeformed, shape=(nz, ny, nx), dh=10.0, dt=5e-4,
                 topography=topo, free_surface=True, f_dominant=10.0,
                 source_type=["vz"], receiver_type=["vx", "vy", "vz"],
                 equation_options={"f_ref": 10.0})
seis = solver(wavelet, sources, receivers, models=[vp, vs, rho, qp, qs])
```

A vertical point force in a whole space (a C-PML on all six sides, Q = 25 and 15, 5 m GLL
spacing, a 12 Hz Ricker) matches the visco-elastic Green's function -- the elastic one, near
field included, with the GSLS complex moduli of the built equation in the frequency domain --
to 0.7e-3 to 1.2e-3 in relative L2 at 60 to 113 m from the source, where the attenuation
changes the records by 12% to 47%. On the same grid the elastic class is 1.2e-3 to 1.7e-3
from its own Green's function. `test/sem/test_sem_visco_elastic3d.py` runs a coarser version
of that check, the elastic limit on both meshes, the checkpointed and vmapped rollouts and the
gradients in `vp`, `Qp` and `Qs`. Against SPECFEM3D the records agree to 3.6e-3
on its own mechanisms, which is the time discretization of the memory variables (see
[Against SPECFEM3D](sem-validation.md#against-specfem3d)).

Both classes run on `impl='c'`: the CUDA kernels of the elastic classes with the unrelaxed
moduli, the memories advancing in the stress kernel and their adjoint in its transpose (the
adjoint needs no history of the memories, only the saved strain rates). The records and the
gradients in all five models agree with eager to 2e-7 to 4e-6 in relative L2, with the C-PML,
on Hex8 and on a curved Hex27, and `Q = inf` gives the elastic kernels' records
(`test/sem/test_sem_c_visco3d.py`). With three mechanisms a forward and backward call took
1.55–1.6× the elastic time on an A100 (16³ elements, 400 steps). Boundary saving stays
refused on both backends.

### SPECFEM2D's displacement scheme

`ViscoElasticSEM2DDeformed` is the displacement class `ElasticSEM2DDeformed` with SPECFEM2D's
`ATTENUATION_VISCOELASTIC` as its Newmark path runs it, and it agrees with SPECFEM2D to
round-off. Its mechanisms relax the bulk modulus `kappa = lambda + mu` and the shear modulus,
as SPECFEM2D's do, so the models are `vp`, `vs`, `rho`, `Qk` (SPECFEM2D's `Qkappa`) and `Qmu`:

```python
from sweep.sem import PropSEM, ViscoElasticSEM2DDeformed

solver = PropSEM(ViscoElasticSEM2DDeformed, shape=(nz, nx), dh=5.0, dt=5e-4,
                 free_surface=True, f_dominant=15.0, receiver_type=["vx", "vz"],
                 equation_options={"f_ref": 15.0, "n_sls": 3})
seis = solver(wavelet, sources, receivers, models=[vp, vs, rho, qk, qmu])
```

Each mechanism keeps three memories at every element GLL node. At every step each one takes
`e = A^2 e + B (s + A s_old)`, with `A = exp(-dt / (2 tau_sigma))`, from a strain `s` and its
value at the last step: the dilatation `theta` for `e1`, `dux/dx - theta / 2` for `e11` and
the shear strain for `e13`. The stress gains `(lambda + mu)_U sum(e1) + 2 mu_U sum(e11)` (xx),
`(lambda + mu)_U sum(e1) - 2 mu_U sum(e11)` (zz) and `mu_U sum(e13)` (xz).

The defaults are SPECFEM2D's:

- the band `f_ref / 10 .. 10 f_ref`;
- the fit at `2 n_sls - 1` frequencies;
- `vp` and `vs` read as the unrelaxed velocities (`velocities="unrelaxed"`), which is how
  SPECFEM2D reads them without `READ_VELOCITIES_AT_f0`.

`"real_modulus"` is that flag: `rho vs^2` and `rho (vp^2 - vs^2)` are then the real parts of
the shear and the bulk modulus at `f_ref`. The phase reading of the velocity-stress class is not
offered. Read as unrelaxed, `vp` and `vs` are the speeds at infinite frequency, so a finite Q
makes the waves of the band slower than those of the elastic class.

The absorbing layer attenuates too, as SPECFEM2D's visco-elastic C-PML does. There the
stress is the C-PML's non-symmetric stress with the complex moduli,
`sigma_xx = (kappa + mu)(w) (s_z / s_x) dux/dx + (kappa - mu)(w) duz/dz` and so on, and the
memories take the stretched strains: those of `sigma_xx` the strains with `dux/dx` stretched,
those of `sigma_zz` with `duz/dz` stretched, and the two shear stresses one set each. Each
memory therefore has a second copy on the band elements. SPECFEM2D expands the product of the
stretching and the relaxation in partial fractions, one recursion per pole; here the
relaxation runs on the stretched strain. That is the same operator to second order in `dt`,
and it has no two poles to meet: SPECFEM2D's coefficients grow without bound where a
relaxation frequency equals a C-PML `alpha` or `beta`, and both vary across the layer. The
memories load the layer's outer edge as well, so the step pins that edge again after adding
them; unpinned, the outer-edge recursion integrates without damping and the run grows from
round-off after a second or two.

Without attenuation in the layer the medium's modulus would jump at its edge, by the
dispersion over the band (a few percent at Q = 30), and the layer would reflect the jump. On a
200 m x 400 m box with a free top, a 100 m layer, `Qkappa = 30` and `Qmu = 20`, the
reflection is 5.1e-2 of the record with the layer elastic and 4.7e-4 with it attenuating; the
elastic medium's C-PML gives 1.0e-3. Run for 8 s, the energy falls steadily to 4e-19 of its
peak.

Against SPECFEM2D's visco-elastic C-PML, on the absorbing-layer case of the elastic comparison
with `Qkappa = 30` and `Qmu = 20` (a 2000 m x 1000 m interior, a 10-element layer, 6000 steps
in double precision; `test/sem/specfem_compare/run_compare_absorb_visco.py`), the records agree
to 2.5e-7 of the reference's norm, and the two layers reflect alike: 9.3e-5 of the record over
every receiver, 2.4e-3 at most on a line 50 m above the layer. With the layer elastic the
reflection was 5.3e-3 over every receiver and up to 0.11 on a line inside the left layer. Our
run of the larger box agrees with SPECFEM2D's to 9e-14.

All five models are differentiable, and element arrays of `Q = inf` give
`ElasticSEM2DDeformed` bit for bit. Boundary saving is refused because the attenuation is
dissipative, and the class runs on eager only.
`test/sem/test_sem_visco_elastic_displacement.py` checks the elastic limit, the decay with
distance, that `Qmu` takes the shear wave down while `Qk` leaves it alone, the attenuating
layer (its reflection, the pinned outer edge, the band split), the gradients and the two
readings.

### The nonlinear fit

`equation_options={"fit": "nonlinear"}` is SPECFEM2D's `USE_SOLVOPT`: the relaxation
frequencies are fitted with the strengths, for each Q. Both fits minimise the residual
`Q Im M(w) - Re M(w)` at frequencies log-spaced over the band; the linear one keeps the
relaxation times log-spaced over the band and solves for the strengths, the nonlinear one
moves the relaxation times too and keeps both positive
(`sweep.equations.gsls_nonlinear.GSLSNonlinearFit`). The largest error of `Q(f)` over
SPECFEM2D's band:

| Mechanisms, Q | linear, `2 n_sls - 1` frequencies | linear, 200 | nonlinear, `4 n_sls` |
| --- | --- | --- | --- |
| 3, Q = 30 | 5.1% | 4.9% | 3.3% |
| 3, Q = 10 | 5.8% | 5.1% | 3.5% |
| 3, Q = 3 | 8.5% | 6.7% | 5.0% |
| 4, Q = 30 | 3.4% | 5.2% | 0.7% |
| 4, Q = 10 | 4.0% | 6.1% | 0.8% |
| 4, Q = 3 | 7.0% | 10.1% | 1.0% |

The dense linear fit minimises the mean square, not the largest error. Below a Q of 1.5 (three
mechanisms) or 1.8 (four) the linear fit needs a negative strength and is refused; the
nonlinear fit keeps every strength positive down to `Q = 1`. Each node then has its own
relaxation times, the bulk ones from `Qkappa` and the shear ones from `Qmu`. SPECFEM2D runs
SolvOpt from the linear fit at every GLL point and stops at about four significant digits;
here Levenberg-Marquardt runs to full precision at the Chebyshev nodes of `1 / Q` in
`[0, 1]`, once per number of mechanisms, band ratio and number of frequencies (a fraction of a
second), and a model's Q maps to its mechanisms through the Chebyshev series. Q stays a
differentiable model, and `Q = inf` gives zero strengths. With one mechanism the optimum jumps
between two branches as Q falls, so `fit="nonlinear"` needs `n_sls >= 2`. Against
SPECFEM2D's own SolvOpt (`test/sem/specfem_compare/specfem_solvopt_driver.f90` links its
`attenuation_model`), the mechanisms agree to 2.5e-4 for two to four mechanisms and Q from 2
to 10^4, our residual a little lower; `test/sem/test_sem_gsls_nonlinear.py` checks that, the
flatter `Q(f)`, the table against direct fits and the derivative in Q. Against SPECFEM2D run
with `USE_SOLVOPT` (`Qkappa = 30`, `Qmu = 10`, a force in the free box of
[Against SPECFEM2D](sem-validation.md#against-specfem2d)) the records differ by 1.8e-5, which is that
difference of the mechanisms; with SPECFEM2D's own mechanisms fed in they agree to 6e-14.
`ViscoAcousticPotentialSEM2D` takes the same option; the velocity-stress classes keep one set
of relaxation times for P and S and take no `fit`.

## SH waves

`ElasticSHSEM2DDeformed` solves for the out-of-plane displacement `u_y` of an elastic medium
that does not vary along y, SPECFEM2D's `P_SV = .false.`:
`rho u_y'' = d/dx (mu du_y/dx) + d/dz (mu du_y/dz) + f_y`. This is the scalar wave equation of
the potential form, with its mass weight `1 / kappa` read as `rho` and its stiffness weight
`1 / rho` as `mu`, so the class is `AcousticPotentialSEM2D` built with `vp = vs` and the density
`1 / (rho vs^2)`. It shares that class's operators, its C-PML and its boundary saving, which is
exact. Its surface is traction-free: a side without an absorbing layer is free, and there are
no Dirichlet nodes. The models are `vs` and `rho`. The source is a force along y, and the
receivers record `u_y` or its velocity `vy`:

```python
from sweep.sem import ElasticSHSEM2DDeformed, PropSEM

solver = PropSEM(ElasticSHSEM2DDeformed, shape=(nz, nx), dh=5.0, dt=5e-4, free_surface=True,
                 receiver_type=["vy"])
seis = solver(wavelet, sources, receivers, models=[vs, rho])
```

It runs on eager, flat or under a `topography`, and takes `interfaces`.

## Visco-acoustic attenuation

`ViscoAcousticPotentialSEM2D` is `AcousticPotentialSEM2D` with SPECFEM2D's
`ATTENUATION_VISCOACOUSTIC`: its weak form and its Newmark update of the memory variables.
`n_sls` standard linear solids relax the bulk modulus, with relaxation times fixed over
`f_band` and strengths fitted for a constant `Qkappa`. The memories are node fields, as
SPECFEM2D's are. At every step, with `d = M_geo^-1 (-K chi)` (the stiffness over the
geometric mass), each memory takes `e = A^2 e + B (d + A d_prev)`, with
`A = exp(-dt / (2 tau_sigma))`, and the potential's load gains `M_geo sum(e)`. The models are
`vp` and `Qk`, and the density is `density=`, as for the potential form:

```python
from sweep.sem import PropSEM, ViscoAcousticPotentialSEM2D

solver = PropSEM(ViscoAcousticPotentialSEM2D, shape=(nz, nx), dh=5.0, dt=5e-4,
                 free_surface=True, density=1020.0, receiver_type=["p"],
                 equation_options={"f_ref": 15.0, "n_sls": 3})
seis = solver(wavelet, sources, receivers, models=[vp, qk])
```

`equation_options` take the visco-elastic class's `f_ref`, `f_band`, `n_sls`, `n_fit`,
`velocities` and `fit` (`"nonlinear"`, SPECFEM2D's `USE_SOLVOPT`, gives every node its own
relaxation times, read from the same element copy as its strengths; see
[The nonlinear fit](#the-nonlinear-fit)). The default reading of `vp` is the phase velocity
at `f_ref`. `"unrelaxed"`
reads it as the infinite-frequency velocity, which is how SPECFEM2D reads its input without
`READ_VELOCITIES_AT_f0`; with that flag SPECFEM2D does not rebuild its acoustic mass matrix.
All models are differentiable, and element arrays of `Qk = inf` give the potential step bit for
bit. Boundary saving is refused because the attenuation is dissipative, and the class runs on
eager only.

Against SPECFEM2D, with its mechanisms, its fit (`n_fit = 2 n_sls - 1`) and its reading of the
velocity, the records differ by 2.8% (Q = 30, 0.2 ms steps, see
[Against SPECFEM2D](sem-validation.md#against-specfem2d)). The difference is in SPECFEM2D 8.1.0:
`update_memory_var_acous_weak_form` sets `dot_e1_old = dot_e1` inside its loop over the
mechanisms, so every mechanism after the first convolves the current `d` in place of the last
step's. That makes those mechanisms first order in `dt` instead of second. With that one line
reproduced (`SpecfemMemoryLine` in the comparison script) the records agree to 8e-13.

## Poroelastic waves (Biot)

`BiotVSSEM2DDeformed` solves the equations of the FD `sweep.equations.Biot` —
solid velocity, Darcy flux, total stress and pore pressure, the low-frequency
Biot theory — on the spectral-element mesh, with the same eight coefficients
`[H, mu, C, M, rho, rho_f, m, b]` (build them with
`sweep.equations.biot.biot_from_rock`) and the same source and receiver names:

```python
from sweep.equations.biot import biot_from_rock
from sweep.sem import BiotVSSEM2DDeformed, PropSEM

models = biot_from_rock(k_s=36e9, rho_s=2650.0, k_f=2.25e9, rho_f=1000.0, eta=1e-3,
                        k_d=k_d, mu=mu, phi=phi, kappa=1e-13, tortuosity=2.0)
solver = PropSEM(BiotVSSEM2DDeformed, shape=(nz, nx), dh=2.0, dt=1e-4,
                 free_surface=True, f_dominant=30.0,
                 source_type=["sxx", "szz"], receiver_type=["vx", "vz", "p"])
seis = solver(wavelet, sources, receivers, models=models)   # (nshots, nt, nrec, 3)
```

| `source_type` | source | the wavelet is |
| --- | --- | --- |
| `["sxx", "szz"]` (default), `["sxz"]` | total stress, as on the elastics | the moment rate |
| `["fx"]`, `["fz"]` | a point force on the solid and the fluid alike (SPECFEM2D's poroelastic force) | the force |
| `["p"]` | pore pressure; the total stress does not move | its rate |
| `["vx"]`, `["vz"]` (`v_x`, `v_z`) | solid velocity; the flux does not move | the velocity source |
| `["qx"]`, `["qz"]` (`q_x`, `q_z`) | Darcy flux; the solid does not move | the flux source |

As on `PropTorch`, a stress source is a moment tensor that `PropSEM` drives
with the wavelet's integral, while the others take the wavelet itself; the two
kinds do not mix in one call (run two and add the records). The force loads
the total momentum and the relative flow by the same amount, which moves the
solid and the fluid in proportion; the velocity and flux sources are injected
into their fields after the update, so they do not mix with a force either.
Receivers take `vx`, `vz`, `p`, `qx`, `qz`, `sxx`, `szz` and `sxz` (default
`["vx", "vz"]`); the flux and the stresses are read from the receiver's
element.

The solid is discretised as the velocity-stress elastic equation is:
velocity on the continuous nodes, total stress in the elements, momentum in
weak form with a lumped mass. The pore fluid is the pressure form of the
acoustic SEM: `p` lives on the continuous nodes with its equation in weak
form, and the Darcy flux in the elements, driven by the gradient of `p`. On
its own (`rho_f = C = 0`) the fluid is exactly the acoustic pressure SEM.
The other placement -- the flux continuous and `p` in the elements, as in
SPECFEM2D's poroelastic solver -- leaves the relative flow, which has no
shear stiffness, on a continuous field. A point source then excites
grid-scale modes along the grid lines through it. On those lines the pore
pressure came out 4 to 14 times the analytic one and grew like `1 / dh`
under refinement, while the solid velocity was off by a few percent.

Where an element node is shared, the solid momentum (one value) and the
flux copies of the elements there are coupled through the fluid's inertia.
Per node they leave `A dq/dt + W_b q = r` over the copies. This is
integrated exactly over the step (one small matrix exponential per node,
computed once per run), so any permeability is stable. The time step is
that of the inviscid fast P wave
(`sweep.equations.biot.biot_fast_p_velocity`), which is also the speed the
C-PML is designed for. A `free_surface` side is open-pore: traction-free
with `p = 0` on its nodes. A `topography` gives a curved one. Without an
absorbing layer the boundary is traction-free and closed to flow. When the
surface's drainage layer `sqrt(2 D / omega)` is thinner than the mesh (the
Darcy regime), its first nodes are fully drained. This is about 1% on
surface records on 8 m elements, which is the FD `Biot`'s figure on 2 m
cells. The undrained limit (`b` → ∞) agrees with `ElasticVSSEM2DDeformed`
(`vp = sqrt(H / rho)`, `vs = sqrt(mu / rho)`) to the discretisation: the
volumetric `alpha^2 M` part of the modulus there passes through the
continuous `p`.

### Anisotropic permeability and viscous attenuation

`BiotAnisoPermSEM2DDeformed` takes the drag as a symmetric tensor
`eta kappa^-1`: the models end in `b_xx, b_xz, b_zz` instead of `b`, which
`sweep.equations.biot_params.biot_drag_tensor(eta, k_xx, k_xz, k_zz)` gives
from a permeability tensor (x right, z down -- flip the sign of `k_xz` from a
z-up convention such as SPECFEM2D's). The flux copies at a node then advance
with both components coupled, still exactly.

`equation_options={"viscous_q": (Q0, f0)}` turns on SPECFEM2D's viscous
attenuation (`ATTENUATION_PORO_FLUID_PART`): the drag becomes a standard
linear solid, `b (1 + i w tau_e) / (1 + i w tau_s)` with
`tau_e, tau_s = (sqrt(Q0^2 + 1) ± 1) / (2 pi f0 Q0)` -- the plain drag at low
frequency, `tau_e / tau_s` times it at high frequency, `1 / Q0` at `f0`. It
costs a memory variable per flux component. `equation_options` passes any of
an equation's own `build` keywords; a name the equation does not take is
refused.

### Frame attenuation

`ViscoBiotVSSEM2DDeformed` attenuates the frame with the GSLS of
[`ViscoElasticVSSEM2DDeformed`](#visco-elastic-attenuation): the models end in `Qp` and
`Qs`, which act on the drained P modulus `H - C^2 / M` and on the shear modulus `mu`;
`f_ref`, `f_band` and `n_sls` come through `equation_options`, as for the visco-elastic
class, and `H` and `mu` are taken as the moduli at `f_ref`. The fluid's share of `H`
does not relax, and `viscous_q` attenuates the drag as before. The memories enter the frame
part of the total stress only. In a dry solid (`M = 0`) the class gives the records of
`ViscoElasticVSSEM2DDeformed` to round-off, and element arrays of `Q = inf` give those of
`BiotVSSEM2DDeformed` bit for bit (`test/sem/test_sem_visco_biot.py`, with the gradients
in `Qp` and `Qs` against central differences).

`test/sem/specfem_compare/run_compare_visco_biot.py` compares the frame attenuation with
SPECFEM2D's on its `poroelastic_acoustic` example with `ATTENUATION_VISCOELASTIC`
(SPECFEM2D attenuates a porous frame only next to a fluid region). SPECFEM2D attenuates the
shear modulus only, so there `Qp` makes the drained P modulus relax as `mu` does.
SPECFEM2D 8.1.0 updates its poroelastic memory variables four times per step and drops the
previous step's term from their recursive convolution, so its frame Q is about 115 where
50 is requested; its fluid routine also has `mu` for `lambda` in the attenuated stress.
With those three fixed and SPECFEM2D's own mechanisms, the attenuation changes the records
by 7.1% in both codes, and its effect agrees to 0.5% in relative L2. Our fit over the same
band gives an effect 8% larger, because SPECFEM2D's poroelastic routine scales its
memories by the relaxed shear modulus where its elastic routine uses the unrelaxed one,
which raises its Q by about 10%.

### Fluid and dry elastic regions

An element without a solid frame (`rho = 0`) is a fluid, one without a pore
fluid (`M = 0`) a dry elastic solid, so a sea floor, a reservoir under a
cap rock or a porous layer on a basement is one model.
`sweep.equations.biot_params.biot_fluid(k_f, rho_f)` and
`biot_elastic(vp, vs, rho)` give their coefficients; the ones a medium does
not have are zero, which is checked, and get no gradient, so an inversion
keeps the media as they are. Each element must be wholly one medium,
so give these models on the GLL nodes (`(E, ngll, ngll)` arrays, e.g. from
the centre depth of each element in `solver.mesh.z_e` -- the mesh includes
the absorbing layer) with the interfaces on element edges. In a fluid, `q` is the fluid velocity (the `qx` / `qz`
receivers) and `p` the pressure; `v` and the stresses are zero there, as `p`
and `q` are in a dry solid.

The interfaces are those of SPECFEM2D. Between a solid (porous or dry) and a
fluid, the fluid's pressure acts on the solid and the solid's normal
velocity enters the fluid's continuity equation, by two boundary integrals
that are exact transposes of each other; with the continuous `p` this is
the open-pore condition at a porous one (pressure, traction and the fluid's
volume flux `(v + q)·n` continuous). Between a porous and a dry solid
nothing is added: the velocity and the traction are continuous through the
shared nodes and the weak form, and the pores are sealed, `q·n = 0`, which
is the natural condition of the pressure equation. (SPECFEM2D sets the whole
relative displacement to zero on those nodes.) A source loads only the fields
of the element it is in, so one that would load nothing there -- a stress or
solid-velocity source in a fluid, a pore pressure or flux in a dry solid --
is refused, and a force in a fluid moves the fluid alone; on an interface
each field takes its load from the side that has it. An
interface may cross the side or bottom absorbing bands but not a corner
region.

`sweep.equations.biot_params` also maps the coefficients to the parameter
families of Morency, Luo & Tromp (2009) that SPECFEM2D writes its kernels
in -- `"primary"`, `"density"` (density-normalised) and `"wavespeed"` -- and
turns a coefficient gradient into a family's kernels by the exact chain rule
(`biot_family_kernels`).

### On CUDA

`BiotVSSEM2DDeformed`, `BiotAnisoPermSEM2DDeformed` and `ViscoBiotVSSEM2DDeformed` (its GSLS
frame memories in the stress kernel, as for the visco-elastic classes) run on `impl='c'` (two
core entries,
`sem2d_biot_forward` / `_backward`): the same step as eager in one kernel per sub-step --
the injected pressure and its pin, the strong pressure gradient, the stress divergence, the
flux copies of every node advanced together with the drag's exact step (the eager class's
`drag_operators`, whose matrix exponentials autograd differentiates), the frame stress and the
weak flux divergence, the fluid-solid interface, the viscous memory and the C-PML on every
derivative -- and the transposes of each. Records of all eight receiver fields and the
gradients in every coefficient agree with eager to the two backends' run-to-run rounding,
for every kind of source, with the C-PML or an open-pore surface, through water, porous and
dry regions, with the viscous memory and with a drag tensor
(`test/sem/test_sem_c_biot2d.py`). The adjoint checkpoints in chunks, PropSEM's default there,
as for the velocity-stress classes. On an A100, a layered porous rock on 201 × 401 for 2000
steps (order 4, forward and backward) took 1.58 s and 6.1 GB, against 7.00 s and 5.7 GB with
eager's defaults. `BiotVSSEM3DDeformed` runs the same step with y (`sem3d_biot_forward` /
`_backward`); its flux copies go in groups of their number (1 inside an element, 2 on a face,
4 on an edge, 8 at a corner), one launch per group, with the eager class's blocks of the drag
step. It agrees with eager the same way (`test/sem/test_sem_c_biot3d.py`, the fluid-solid faces
included); on 41³ for 600 steps it took 1.04 s and 2.4 GB against 4.20 s and 4.5 GB.

Boundary saving is refused on both backends because the viscous drag is
dissipative everywhere, so the field cannot be stepped back; use `Full()` or
`Ckpt(chunks=...)`. The checks against analytic solutions, SPECFEM2D and the FD
`Biot` are in [Validation](sem-validation.md#biot-poroelastic).

### In 3-D

`BiotVSSEM3DDeformed` is the 3-D class, on the Hex27 mesh of
`ElasticVSSEM3DDeformed` (flat, or under a topography). It has the same eight
coefficients, the same placement (`v` and `p` continuous, `q` and the
stresses element-local) and the same exact drag at every node, with the
open-pore surface, the C-PML and `viscous_q`:

```python
from sweep.sem import BiotVSSEM3DDeformed, PropSEM

solver = PropSEM(BiotVSSEM3DDeformed, shape=(nz, ny, nx), dh=4.0, dt=2e-4,
                 free_surface=True, f_dominant=30.0, source_type=["p"],
                 receiver_type=["vx", "vy", "vz", "p"])
seis = solver(wavelet, sources, receivers, models=[H, mu, C, M, rho, rho_f, m, b])
```

The flux copies at a node, one per element that shares it (1, 2, 4 or 8), are
grouped by their number, and the drag's exponentials are stored per group:
about 2.7 kB per element in float32 at `n_order=4`. A compiled step costs about
2.5 times one of `ElasticVSSEM3DDeformed` on the same mesh and 1.4 times its
memory (7.4 against 2.9 ms on 27k elements, float32, RTX 6000 Ada).

The sources are the 2-D class's with `y`: the moment tensor `sxx` ... `syz` on
the total stress (`["sxx", "syy", "szz"]`, the explosion, is the default), the
forces `fx`, `fy` and `fz` on both equations, the velocities and fluxes `vx`
... `qz`, and the pore-pressure injection `p`. Fluid and dry elastic elements
work as in 2-D, the fluid-solid faces through `FluidSolidInterface3D` (the
same two integrals on the faces of the Hex27 elements, exact transposes). An
interface may cross a C-PML band that does not stretch its normal direction
-- a sea floor crosses the x-y corner columns of the layer -- or one that
stretches only that direction, but not a region that stretches both, the 3-D
form of SPECFEM2D's corner rule. What the 2-D classes have and this one does
not: an anisotropic drag, and an attenuating frame
(`ViscoBiotVSSEM2DDeformed` is 2-D).

With fluid and dry elastic regions it agrees with SPECFEM3D's acoustic-elastic coupling to
round-off (see [Against SPECFEM3D](sem-validation.md#against-specfem3d)).

`test/sem/test_biot_sem3d.py` checks that a dry solid is
`ElasticVSSEM3DDeformed` to round-off and the undrained limit to 3e-3 on 40 m
elements (the continuous pore pressure averages div v at the nodes, as in 2-D). It also
checks the drag's operators node by node in a medium that changes from
element to element, the flux divergence as the transpose of the pressure
gradient on a curved mesh, the three axes against each other, the gradient in
`mu`, `M`, `m` and `b` against central differences (with `viscous_q` and the
open-pore surface), shots and checkpointing. On CUDA it compares a point
pore-pressure injection in Dai's medium with the analytic solution (the fast
and the slow P wave): the solid velocity and the pressure agree to 0.3-0.8%,
inviscid and with a propagating but attenuated slow wave.
