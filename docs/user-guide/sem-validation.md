# SEM: validation

The checks behind the [SEM propagator](sem.md) guide: the records against SPECFEM2D
and SPECFEM3D, the plane waves, the 3-D anisotropic and the attenuating classes, the Biot
classes against analytic solutions, SPECFEM2D and the FD `Biot`, the sea floor in the
absorbing layer, the reconstruction error of boundary saving, the multi-GPU decomposition,
and the parity of the two backends. The scripts named here are in `test/sem/`.

## Against SPECFEM2D

`test/sem/specfem_compare/run_compare_box.py` runs the 2-D classes against SPECFEM2D 8.1.0
built in double precision. The cases come from `make_specfem_box_cases.py`:

- a homogeneous medium in a 3000 m box of 10 m elements with all four sides free;
- a 15 Hz Ricker inside an element;
- receivers on a 500 m ring around the source and 10 m below the top edge;
- 6000 steps of 0.2 ms, the edge echoes included.

The box has no absorbing layer, so the two codes solve the same problem. Our step runs in
fp64, and no shift or scale is fitted. The records agree as follows (relative L2 over all
receivers):

| Class and case | Agreement |
| --- | --- |
| `ElasticVSSEM2DDeformed`, `ElasticSEM2DDeformed`, `ElasticSEM2D`<br>rock, a force and an explosion | 1e-13 |
| `ElasticVSSEM2DDeformed`, `ElasticSEM2DDeformed`<br>an explosion under a 100 m Gaussian hill | 3e-12 |
| `ElasticVTISEM2DDeformed`, `ElasticTTISEM2DDeformed`<br>a VTI shale with a vertical and a 30° axis, a force and an explosion | 1e-13 |
| `AcousticPotentialSEM2D`, `AcousticSEM2D`<br>water, a pressure source, the pressure | 1e-12 |
| `AcousticElasticSEM2D`<br>600 m of water over the rock: hydrophones and geophones | 2e-12 |
| `AcousticElasticSEM2D`, with `interfaces`<br>the same over a curved sea floor (a 150 m seamount) | 4e-12 |
| `ElasticVSSEM2DDeformed`, `ElasticSEM2DDeformed`, with `interfaces`<br>the rock over a stiffer one across a sinusoidal interface | 2e-12 |
| `ElasticSHSEM2DDeformed`<br>SH, a force along y, flat and under the hill | 1e-13, 2e-12 |
| `ViscoElasticVSSEM2DDeformed`<br>the rock with Q = 30, SPECFEM2D's conventions | 2e-4 |
| `ViscoElasticSEM2DDeformed`<br>the rock with Qkappa = Qmu = 30 read at 15 Hz, an explosion; with Qkappa = 60, Qmu = 20 read as unrelaxed, a force | 7e-14 |
| `ViscoElasticSEM2DDeformed`, `fit="nonlinear"`<br>Qkappa = 30, Qmu = 10 with SPECFEM2D's `USE_SOLVOPT`, a force | 2e-5; 6e-14 on SPECFEM2D's own mechanisms |
| `ViscoAcousticPotentialSEM2D`<br>the water with Qkappa = 30, SPECFEM2D's conventions | 3e-2; 8e-13 with SPECFEM2D's memory-update line |
| `ElasticSEM2DDeformed`, `ElasticSHSEM2DDeformed`, a `PlaneWave`<br>plane P, SV and SH waves and an SV wave under a soft basin, SPECFEM2D's `initialfield` far from its Stacey edges | 1.3e-4 to 2.5e-4, each run's own error (see [Plane waves](#plane-waves)) |

Matching the two codes takes these conventions on our side:

- **The velocity record.** SPECFEM2D's Newmark velocity at a step is the mean of the two
  half-step velocities around it. On the velocity-stress classes a linear interpolation of
  ours reproduces it. On the displacement classes it is the central difference that
  `PropSEM` takes.
- **The explosion's wavelet.** `PropSEM`'s stress source loads the running sum of the
  wavelet, so the wavelet is the backward difference of SPECFEM2D's moment samples.
- **The acoustic source.** SPECFEM2D's pressure source adds `h stf / kappa` to the
  potential's load, so our `chi` source takes `stf / kappa`.
- **`AcousticSEM2D`.** Its field is SPECFEM2D's potential for the wavelet `stf`, and the
  pressure is the trace's second difference. Driving the field with the second difference of
  the source instead would start it with a step, because SPECFEM2D's Ricker is not zero at
  its first sample.
- **The anisotropic medium.** It is SPECFEM2D's material type 2, `c11 c13 c15 c33 c35 c55`;
  in its z-up axes `c15` and `c35` change sign. The VTI shale has `epsilon = 0.25` and
  `delta = 0.10`. The anisotropic cases need the box with free
  sides, because SPECFEM2D's C-PML and Stacey conditions use isotropic moduli in anisotropic
  elements. Against SPECFEM2D in its default single precision the records agree to 3-5e-5,
  the round-off of a 6000-step fp32 run.

The remaining differences are round-off, except for two classes:

- **Under the hill**, the receivers next to the curved surface reach 5e-11. That comes from
  locating them in curved elements: our Newton tolerance is about 4e-11 m there, where
  SPECFEM2D locates them to 1e-12 m.
- **The pressure** is a second difference of the potential, which amplifies round-off.
- **On the curved interfaces**, two receivers differ by 2e-7 and 4e-6. SPECFEM2D locates
  them in the element of their closest GLL point, 1% and 0.3% outside it
  (`|gamma| = 1.010`, `1.003` in its log), and extrapolates that element's basis; ours
  interpolates in the element that holds the point. The table leaves those two out.
- **The velocity-stress visco-elastic records** keep the time scheme of the memory variables
  (see [Attenuation](#attenuation)). The displacement class runs
  SPECFEM2D's scheme and agrees to round-off.
- **The visco-acoustic records** keep a line of SPECFEM2D's that we do not reproduce (see
  [Visco-acoustic](#visco-acoustic)).

The Biot classes discretize the poroelastic equations differently from SPECFEM2D (see
[Biot poroelastic](#biot-poroelastic)). The 3-D classes are compared with SPECFEM3D in the next section.

## Against SPECFEM3D

`test/sem/specfem_compare/run_compare_box3d.py` runs the 3-D classes against SPECFEM3D
(Cartesian) 4.1.1 built in double precision. The cases come from
`make_specfem3d_box_cases.py`:

- a homogeneous rock (vp 2000, vs 1000 m/s, rho 2000 kg/m³) in a 320 m cube of 10 m Hex8
  elements from SPECFEM3D's internal mesher, with all six sides free; the same rock under
  80 m of water; the rock transversely isotropic; or the rock over a stiffer one across a
  curved interface;
- a vertical point force inside an element, a 25 Hz Ricker that SPECFEM3D reads as an
  external source time function;
- ten stations inside elements, on element faces and edges, and on the free surface;
- 1600 steps of 0.25 ms, the echoes from the six sides included.

As against SPECFEM2D, our step runs in fp64 and no shift or scale is fitted. The records agree
as follows (relative L2 over all traces, each component scaled by its peak):

| Class and case | Agreement |
| --- | --- |
| `ElasticVSSEM3D`, `ElasticVSSEM3DDeformed` (flat), `ElasticSEM3D`<br>the elastic rock | 5e-14, 5e-14, 8e-14 |
| `ViscoElasticVSSEM3D`<br>Qkappa = Qmu = 30, SPECFEM3D's band (2.5 to 250 Hz, three mechanisms), the velocities read at 25 Hz (`velocities="real_modulus"`) | 3.8e-3 |
| `ViscoElasticVSSEM3D` on SPECFEM3D's mechanisms<br>the same; Qkappa = 60, Qmu = 20 | 3.6e-3, 4.4e-3; 1.3e-14 with SPECFEM3D's memory update |
| `ElasticVTISEM3D`, `ElasticVTISEM3DDeformed` (flat)<br>the rock transversely isotropic (`epsilon = 0.25`, `delta = 0.1`, `gamma = 0.15`), a vertical axis | 5e-14 |
| `ElasticTTISEM3D`, `ElasticTTISEM3DDeformed` (flat)<br>the same medium, its axis tilted by 30° toward the azimuth 40° | 5e-14 |
| `ElasticVSSEM3DDeformed`, with `interfaces`<br>the rock over a stiffer one (vp 3000, vs 1700 m/s) across an interface 160 m deep with 20 m of relief | 3e-14 on SPECFEM3D's straight-sided elements; 9e-3 on ours, whose faces follow the interface |
| `BiotVSSEM3DDeformed`, fluid and dry elastic regions<br>80 m of water over the rock, the force in the rock: the pressure and the fluid velocity in the water, the velocity in the rock | 2e-12; 1.7e-3 for the fluid velocity across a face where SPECFEM3D took the other element |

On SPECFEM3D's mechanisms our class takes its relaxation times, its strengths (its simplex
fit of the strain relaxation times, read from its `attenuation.bin`) and its unrelaxed moduli.
Its bulk and shear defects of a mechanism, `kappa_U c_kappa` and `mu_U c_mu`, are our P and
shear ones, `kappa_U c_kappa + 4/3 mu_U c_mu` and `mu_U c_mu`, so separate Qkappa and Qmu
are reproduced exactly.

What separates those records from SPECFEM3D's is the time discretization of the memory
variables. SPECFEM3D advances them on the strain one step ahead, extrapolated from the last
two displacements (`2 u^n - u^(n-1)`), which overstates that strain by a factor
`1 + (omega dt)^2`. At 25 Hz and dt = 0.25 ms its discrete complex modulus differs from the
GSLS modulus by `-1.2e-4 + 5.5e-5 i` relative to its magnitude; ours differs by 3e-6, since
the trapezoidal rule only warps the frequency. With SPECFEM3D's update in place of ours (the
script's `SpecfemScheme`) the records of both cases agree to 1.3e-14, and the difference
between the two updates falls by a factor of four each time dt is halved. Near 25 Hz,
SPECFEM3D's error slows the waves by about as much as the leapfrog speeds them up, so against
a reference run at dt/9 its records are the closer of the two: 7.6e-4 against our 1.7e-3 in
a small box, where the elastic leapfrog alone is 2.0e-3 from its reference.

Our own constant-Q fit over the same band gives Q = 28.6 at 25 Hz, where SPECFEM3D's gives
28.5; both stay within 5% of 30 across the band. With that fit and our memory update the
records differ from SPECFEM3D's by 3.8e-3.

The water is SPECFEM3D's acoustic domain: its potential `chi`, the pressure `-chi''` and the
fluid velocity `grad(chi') / rho`, coupled to the displacement of the rock, with a
pressure-free sea surface and rigid sides. The fluid region of `BiotVSSEM3DDeformed` carries the
pressure on the nodes and the fluid velocity per element. Eliminating the velocity leaves the
pressure with the potential's stiffness, and SPECFEM3D's `-chi''` obeys the same leapfrog,
coupled through the same solid velocity at the half step and the same pressure at the step,
so the two are one scheme. The pressure, the velocity in the rock and the fluid velocity at
stations inside elements agree to round-off. On an element face the fluid velocity, a
gradient of the pressure or potential, jumps, and each code records it in the element it
located the station in: ours in the one at larger x, y and depth, SPECFEM3D in the one its
`output_solver.txt` names. At the station on an x face and a z face that is the same element,
and the records agree to round-off; at the station on a corner SPECFEM3D's element lies at
smaller x and y, and the x and y components differ by 1.7e-3.

SPECFEM3D takes an anisotropic medium from its `model_aniso.f90`, a routine its users edit,
by the anisotropy flag of the material. The case generator writes the 21 stiffnesses of each
case (`sweep_aniso_cij.inc`) for that routine to include; in SPECFEM3D's z-up axes the eight
entries with one index in `yz` or `xz` change sign. The generator computes them with its own
numpy Bond rotation, and the comparison first checks that the classes build the same ones.

## Plane waves

For a `PlaneWave` source ([Plane-wave incidence](sem-physics.md#plane-wave-incidence)) the
plane wave itself comes from one traction-free solve in the frequency domain, which gives the
reflections at any angle: past the critical angle the reflected P wave is evanescent, and a
Rayleigh wave is two evanescent waves, each decaying with depth at a rate set by the
frequency. Below the critical angle it is SPECFEM2D's formulas to 2e-14
(`test/sem/test_sem_plane_wave.py`); past it, and as a Rayleigh wave, it solves the wave
equation with a free surface, and its Rayleigh speed is SPECFEM2D's to 1e-15.

The run's error inside the box is the leapfrog's error in time. In a flat half-space (an SV
wave at 20 degrees, 10 Hz, 20 m elements: 8 points per wavelength at 25 Hz) it is 1.4e-3 of the
peak with a 0.4 ms step and 4.1e-4 with 0.2 ms, the leak outside the band falling from 1.6e-4
to 3.9e-5; halving the elements then moves it to 3.5e-4.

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

## Anisotropy in 3-D

`test/sem/test_sem_tti3d.py` checks the 3-D transversely isotropic classes
([Anisotropy in 3-D](sem-physics.md#anisotropy-in-3-d)): the isotropic limit on both meshes
and the TTI class without tilt against the VTI class, bit for bit. It also checks an axis
tilted by 90 degrees toward x and toward y against the VTI problem turned by the same
rotation, which the cubic mesh maps onto itself; the records agree to round-off, which checks
all 21 stiffnesses in the step. Further checks: the stiffnesses against `ElasticTTISG3D`'s,
the gradient in the tilt at zero tilt against central differences, boundary saving against
the full tape in a box without absorbing layers, a flat Hex27 mesh against Hex8, and a tilted
medium in the C-PML over 2 s.

## Attenuation

### Velocity-stress visco-elastic (2-D)

`test/sem/test_sem_visco_elastic.py` checks the elastic limit, the checkpointed and vmapped
rollouts, the gradients in `vp`, `Qp` and `Qs` against central differences, and the two
options of [Visco-elastic attenuation](sem-physics.md#visco-elastic-attenuation) against
SPECFEM2D's formulas. Against SPECFEM2D itself (Q = 30, three mechanisms over
its band `f_ref / 10 .. 10 f_ref`; see [Against SPECFEM2D](#against-specfem2d)), the records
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

### Velocity-stress visco-elastic (3-D)

A vertical point force in a whole space (a C-PML on all six sides, Q = 25 and 15, 5 m GLL
spacing, a 12 Hz Ricker) matches the visco-elastic Green's function -- the elastic one, near
field included, with the GSLS complex moduli of the built equation in the frequency domain --
to 0.7e-3 to 1.2e-3 in relative L2 at 60 to 113 m from the source, where the attenuation
changes the records by 12% to 47%. On the same grid the elastic class is 1.2e-3 to 1.7e-3
from its own Green's function. `test/sem/test_sem_visco_elastic3d.py` runs a coarser version
of that check, the elastic limit on both meshes, the checkpointed and vmapped rollouts and the
gradients in `vp`, `Qp` and `Qs`. Against SPECFEM3D the records agree to 3.6e-3
on its own mechanisms, which is the time discretization of the memory variables (see
[Against SPECFEM3D](#against-specfem3d)).

### SPECFEM2D's displacement scheme

`ViscoElasticSEM2DDeformed` attenuates in the absorbing layer as well. Without attenuation in the layer the medium's modulus would jump at its edge, by the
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

`test/sem/test_sem_visco_elastic_displacement.py` checks the elastic limit, the decay with
distance, that `Qmu` takes the shear wave down while `Qk` leaves it alone, the attenuating
layer (its reflection, the pinned outer edge, the band split), the gradients and the two
readings.

### The nonlinear fit

For `fit="nonlinear"` ([The nonlinear fit](sem-physics.md#the-nonlinear-fit)), the largest
error of `Q(f)` over SPECFEM2D's band:

| Mechanisms, Q | linear, `2 n_sls - 1` frequencies | linear, 200 | nonlinear, `4 n_sls` |
| --- | --- | --- | --- |
| 3, Q = 30 | 5.1% | 4.9% | 3.3% |
| 3, Q = 10 | 5.8% | 5.1% | 3.5% |
| 3, Q = 3 | 8.5% | 6.7% | 5.0% |
| 4, Q = 30 | 3.4% | 5.2% | 0.7% |
| 4, Q = 10 | 4.0% | 6.1% | 0.8% |
| 4, Q = 3 | 7.0% | 10.1% | 1.0% |

The dense linear fit minimises the mean square, not the largest error.

Against SPECFEM2D's own SolvOpt (`test/sem/specfem_compare/specfem_solvopt_driver.f90` links its
`attenuation_model`), the mechanisms agree to 2.5e-4 for two to four mechanisms and Q from 2
to 10^4, our residual a little lower; `test/sem/test_sem_gsls_nonlinear.py` checks that, the
flatter `Q(f)`, the table against direct fits and the derivative in Q. Against SPECFEM2D run
with `USE_SOLVOPT` (`Qkappa = 30`, `Qmu = 10`, a force in the free box of
[Against SPECFEM2D](#against-specfem2d)) the records differ by 1.8e-5, which is that
difference of the mechanisms; with SPECFEM2D's own mechanisms fed in they agree to 6e-14.

### Visco-acoustic

Against SPECFEM2D, with its mechanisms, its fit (`n_fit = 2 n_sls - 1`) and its reading of the
velocity, the records differ by 2.8% (Q = 30, 0.2 ms steps, see
[Against SPECFEM2D](#against-specfem2d)). The difference is in SPECFEM2D 8.1.0:
`update_memory_var_acous_weak_form` sets `dot_e1_old = dot_e1` inside its loop over the
mechanisms, so every mechanism after the first convolves the current `d` in place of the last
step's. That makes those mechanisms first order in `dt` instead of second. With that one line
reproduced (`SpecfemMemoryLine` in the comparison script) the records agree to 8e-13.

## Biot poroelastic

`test/sem/test_biot_sem.py` checks the analytic line source (solid velocity
and pore pressure) from inviscid to the Darcy limit, with the viscous
attenuation against the frequency-dependent drag, the open-pore half-space
against wavenumber integration, the pressure-release image of a pore fluid on
its own, the pore pressure on the source's grid line, the FD records, the
undrained limit, the drag tensor's symmetries, the parameter families and
the gradient (also through the drag tensor, the viscous memory and three
media). A dry solid is `ElasticVSSEM2DDeformed` and water on a dry solid is
`AcousticElasticSEM2D`, both to round-off; across water, porous rock and
shale the Green's functions are reciprocal to round-off.
`test/sem/specfem_compare/` runs SPECFEM2D (inputs from
`make_specfem_poro_cases.py`): `run_compare_poro.py` its
`poroelastic_semi_infinite_homogeneous` example against its reference
seismograms (4e-4); `run_compare_poro_features.py` the point force, the
anisotropic permeability and the viscous drag with and without attenuation
(relative L2 0.02-0.2%; the attenuation moves the records by 0.3-1%, and
ours by the same to 3-15% of that); `run_compare_poro_coupling.py` its
`poroelastic_acoustic` example and porous-elastic and water-porous-elastic
layers (0.01-0.08% in the source band; the example 0.07-0.85% on its own
mesh, where its inviscid slow wave has about one element per wavelength,
and 0.003-0.013% with both on elements half as large). SPECFEM2D computes
no pressure in poroelastic media, so these compare velocities. Across a
porosity jump (porous rock over a more porous sand, `pp_layers`), the two
codes differ by 2-3% in the waves transmitted below the interface, on 5 m and
on 2.5 m elements alike, whereas each layer alone agrees to 0.01-0.07%. The FD
`Biot` on a 1.25 m grid, an independent discretisation of the same open-pore
conditions, agrees with the SEM to 0.3% there. The difference is the same at
normal incidence and at 75° (a line of receivers below the interface), so it
does not come from SPECFEM2D's continuity of the tangential relative
displacement, which normal incidence leaves inactive. It comes with the jump in
porosity and tortuosity alone. A jump in the frame moduli and the permeability,
with the same porosity, tortuosity and densities on both sides, agrees to
0.02-0.08%. A jump in porosity and tortuosity alone gives 0.8-1.5%.
SPECFEM2D eliminates the solid-fluid inertia element by element, with each
element's own `phi / T` and `rho_f / rho_bar` (its masses
`rho_bar - phi rho_f / T` and `m - rho_f^2 / rho_bar`), and then assembles. On
an interface node shared by elements whose ratios differ, that is not the
assembled system.

`test/sem/specfem_compare/run_compare_visco_biot.py` compares the frame attenuation of
`ViscoBiotVSSEM2DDeformed` ([Frame attenuation](sem-physics.md#frame-attenuation)) with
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

In 3-D, `test/sem/test_biot_sem3d.py` checks that a dry solid is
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

## A sea floor through the absorbing layer

On `AcousticElasticSEM2D` a sea floor through the side bands of the C-PML
([SEM propagator](sem.md#a-sea-floor-through-the-absorbing-layer)) takes the stretched
coupling terms of [SEM internals](../dev/sem_internals.md#a-sea-floor-in-the-c-pml). With the
plain terms the floor reflected several times what the layer does on the rock alone. With
200 m of water over rock, a 10 Hz source 20 m above the floor, 20 m elements and a
ten-element layer, against a box with no boundary within reach (relative L2 per receiver,
the largest):

| Receivers | Plain terms | Stretched | The rock alone |
| --- | --- | --- | --- |
| 10 m above the floor | 9.0e-3 | 1.3e-3 | 2.4e-3 |
| 10 m below the floor | 7.8e-3 | 2.2e-3 | 2.3e-3 |
| 300 m below the floor | 3.9e-2 | 3.8e-3 | 3.8e-3 |

SPECFEM2D stretches both loads by `s_x`; on ours the `s_x` on the fluid load brings the
largest error back to 1.3e-2.

## Boundary-saving reconstruction

### Reverse-march stability

Boundary saving reconstructs the forward state
by marching it backwards, so how that march behaves decides whether anchors
are needed. Measured (eager path, worst of the ringed fields, error normalised
by the record's **peak** field):

| equation | rate | error at 200 steps | at 600 steps |
|---|---|---|---|
| acoustic | ×0.9995 /step | 3e-7 | — |
| elastic | ×1.0001 /step | 3e-8 | 1.6e-6 (flat from ~200) |
| fluid-solid, no anchors | ×1.009 /step | 2.4e-5 | 1.8e-5 (plateau) |
| fluid-solid, anchors | — | 9.8e-11 | 4.2e-11 |

So only the coupled path needs the checkpoints, and it needs them for a
*plateau* at ~2e-5, not for a runaway. Two earlier claims in this codebase did
not survive re-measurement and are gone: that the coupled map compounds at
×1.15/step and "eventually overflows", and that elastic BS degrades as the
marched interior grows. The elastic boundary-saved gradient is cos 1.0000000
against the full tape at nt=400 for every band fraction from 100% down to
36.7%, on both `eager` and `c`.

Both retractions trace to the same two measurement traps, which are worth
knowing before trusting any curve of this shape:

- **normalising by the instantaneous ‖truth‖** — the reverse march ends where
  the source has not rung yet, so the denominator vanishes and manufactures a
  clean exponential. Doing this reports ×1.04–1.09 /step for the acoustic,
  elastic *and* coupled equations alike, including the acoustic one, whose
  reconstruction is exact.
- **rebuilding random models between the reference run and the test run**
  without a fixed seed — that compares the gradients of two different media,
  which lands at cos 0.3–0.9 and drifts with configuration, looking exactly
  like accuracy falling off with some parameter.

### Ring precision measurements

`BoundarySaving(storage_dtype=...)` picks how the ring is
stored — `'fp32'`, `'bf16'` (2× smaller) or `'int8'` (4×) — on the strips as
on the single domain:

```python
prop = PropSEM(..., memory=BoundarySaving(storage_dtype="int8"))
```

The decomposition adds nothing here: DD's error matches the fused
single-domain driver's to three digits on the same problem. On the acoustic
paths, which keep the ring's nodes on the model in fp32 (see [The ring holds
the field alone](sem-memory.md#the-ring-holds-the-field-alone)), a bf16 or int8 ring gives the fp32 ring's vp gradient
wherever the source is. On the elastic path and the solid of the coupled path
one property of the setup decides whether int8 is usable — **is the source
cell inside the band?** "Band" here is the saved set, not the absorbing
layer: every node of every element that touches a node with a non-zero C-PML
coefficient, i.e. the rim widened by one element. int8 keeps a single amax
per (field, step) over that whole set, so a source inside it makes the amax
the source's near-field spike and quantises every other node toward zero.
Measured on one strip with the source inside the left C-PML layer, one to two
elements in (relative L2 of the gradient over the model against the save-all
tape):

| path, ring | fp32 | bf16 | int8 |
|---|---|---|---|
| 2-D acoustic potential, rim: vp | 3.7e-06 | 4.0e-06 | 3.6e-06 |
| 2-D acoustic potential, full: vp | 2.7e-06 | 2.8e-06 | 2.7e-06 |
| fluid-solid, rim: vp / vs / rho | 9.6e-06 / 4.4e-06 / 3.5e-06 | 8.1e-04 / 1.0e-03 / 1.4e-03 | 3.7e-03 / 1.7e-03 / 4.7e-03 |
| fluid-solid, full: vp / vs / rho | 1.5e-05 / 3.7e-06 / 4.8e-06 | 7.0e-04 / 1.1e-03 / 1.4e-03 | 8.9e-03 / 9.4e-03 / 1.5e-02 |

On those paths low-precision rings are for production geometries, where the
rim is a rim and sources sit in the interior; when the band reaches the
source, keep fp32 there.

**The coupled fluid-solid ring takes it too.** The fluid's `chi` ring keeps
its model nodes in fp32; the solid's two `u` node rings (one amax table with
`chi`) and six ELEMENT rings (their own) are quantised as they are, and
their error reaches all three gradients. With the source outside the band
(a 33×49 grid with a 200 m water layer; relative L2 over the model's
elements against eager float64, vp / vs / rho): the save-all tape 4.9e-06 /
1.3e-05 / 5.9e-06, an fp32 rim ring 5.9e-06 / 1.3e-05 / 6.6e-06, bf16 rim
1.4e-05 / 4.2e-05 / 4.4e-05, int8 rim 3.8e-05 / 1.1e-04 / 2.6e-04. The march
seeds and re-anchor checkpoints stay fp32 by design; they are what the march
restarts from.

**The elastic ring is coarser.** It is two rings — `u` on band nodes and six
element-local history buffers on band ELEMENTS — and int8 keeps one amax per
(field, step) for the first and per (field, step, *element*) for the second.
Even so int8 lands about 8× above bf16 on the gradient (measured on a
32×16-element model with a 5-element C-PML rim added outside it, band 59% of
the nodes, source outside it: bf16 L2 0.9–2.6e-04 at cos 1.000000, int8
1.0–2.0e-03 at cos 0.999998–0.999999).
**Prefer `bfloat16` on the elastic path**, or better, split the two ring
families — see below.

Where that cost sits is worth knowing, because it is not spread evenly.
Quantising one ring family at a time to int8, the other kept fp32, gives:

| family quantised | vp | vs | rho |
|---|---|---|---|
| the two `u` NODE rings | 2.0e-03 | 1.4e-03 | 1.0e-03 |
| all six ELEMENT rings | 2.3e-04 | 5.5e-05 | 1.1e-04 |
| everything | 2.0e-03 | 1.4e-03 | 1.0e-03 |

These are model gradients. Most of the `u` rings' error never reaches them:
it lands on the gradient of the absorbing layer, which sits outside the
model and is not returned. Over the whole mesh, layer included, all-int8
sits ~120× above element-only int8 (2.9e-02 / 4.7e-02 / 1.7e-02 against
3.9e-04 / 1.6e-04 / 2.9e-04), not ~9×.

So the whole cost is the `u` rings — which are only **18%** of the ring
memory, the six element rings being the other 82%. That is what
`bs_store_dtype_elem` is for: it overrides the store dtype for the ELEMENT
rings only, so the bulk can go to int8 while `u` stays exact.

```python
prop = PropSEM(..., impl="c", memory=BoundarySaving(storage_dtype="bf16"),
               bs_store_dtype_elem="int8")
```

Measured on the same grid (peak of the whole propagation, and the worst of
the three material gradients against the fp32 ring):

| store | peak | gradient |
|---|---|---|
| save-all tape | 681 MB | — |
| fp32 ring | 411 MB | — |
| all bf16 | 224 MB | 2.6e-04 |
| all int8 | 143 MB | 2.0e-03 |
| nodes fp32, elements int8 | 194 MB | 2.3e-04 |
| **nodes bf16, elements int8** | **160 MB** | **3.4e-04** |

The last row is the one to use on this path: 12% more memory than all-int8
for 6× the accuracy, and 29% less than all-bf16 at 1.3× its error. The
flag is refused on paths that ring nodes only, rather than silently doing
nothing. Read the split as `u` being inside the
march recursion (`march_fin` injects it, `march_asm` reads it back to
rebuild the histories and the acceleration) while the element histories only
feed the imaging transpose. That reading is not established. The solid of
the coupled path has the same `u` rings, and its int8 ring costs too (rim:
3.8e-05 / 1.1e-04 / 2.6e-04 against the fp32 rim's 5.9e-06 / 1.3e-05 /
6.6e-06, above), but how that cost splits between its node and element rings
has not been measured; and neither the checkpoints (disabling them changes
nothing) nor march length (the ratio is flat in nt) account for the
difference. The elastic and fluid-solid
paths are fp32-only regardless — `SemElasticCpml*Input` carries no
`band_kind`/`band_scale` — and say so rather than silently storing fp32.

One 3-D caveat worth knowing before reaching for it: a C-PML rim is a shell
on five of six faces, so the band is a much larger fraction of the volume
than in 2-D. On a 25×49×129 grid with a 1-element rim the band is still 65%
of the nodes, and the measured saving (151 MB of a predicted 156 MB, tape
616 MB → ring 466 MB) tracks that fraction. The 3-D memory win is real but
only becomes large on production-sized domains.

## Domain decomposition

Verified on 2–3× H100 (NCCL): forward and gradients match the fused
single-domain driver at its own run-to-run floor (grad rel ~1.5e-6, and the
cut columns are the *cleanest* part of the field, 1.7e-8 at px=3). Under
boundary saving the DD gradient stays as close to fused-BS as DD-save-all
is to fused-save-all — the decomposition adds nothing on top of the
reconstruction's own approximation.

Comm/compute overlap was **measured and rejected**, not skipped: after
batching the interface indexing into whole-parent `block()` exchanges
(1.9–4.3× cumulative, which also flipped 4-GPU scaling from slower- to
faster-than-2), the residual ~113 µs per exchange is local kernels and call
overhead against a bare-P2P floor of 36 µs — an async microbenchmark came
out *slower* than serial. The next lever, if one is needed, is fusing
gather+add+scatter into a single kernel, not FD-style phase splitting.

Distributed checks (multi-GPU box):
`torchrun --nproc_per_node=P test/sem/dd_api_check_sem.py` and
`test/sem/dd_grad_compare.py` (saves single-vs-multi gradients for
plotting).

## Backend parity

"Same solver call, same arguments → same numbers" is the standing contract
between `impl='eager'` and `impl='c'` — forward and gradients, shared and
per-shot models, with and without boundary saving. Neither backend is
bit-reproducible on CUDA (both scatter with atomics), so the parity suites
(`test/sem/test_sem_backend_parity.py`, `test/sem/test_sem_shot_batch.py`)
measure the run-to-run noise floor in-session and hold the backend difference
to it, rather than to a fixed tolerance.
