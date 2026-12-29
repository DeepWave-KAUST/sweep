# SEM: the whole Earth

`sweep.sem.globe` solves the whole Earth as one problem: the solid crust and mantle and the
solid inner core in displacement, the fluid outer core in a potential, coupled across the
core-mantle boundary (CMB) and the inner-core boundary (ICB), on an unstructured hex mesh
(`sweep.sem.mesh.hexn.HexMesh`: any conforming connectivity `ibool (E, n, n, n)` plus node
positions). It is SPECFEM3D_GLOBE's forward problem, with its shear attenuation, its
transverse and full anisotropy, its gravity, its rotation, its ellipticity and topography and
its ocean load, in eager and CUDA; any 3-D model enters as values on the GLL nodes (SPECFEM's
own 3-D models through its databases). The notebooks [A whole Earth](../notebooks/sem/105_sem_global_prem.ipynb),
[with attenuation](../notebooks/sem/106_sem_global_attenuation.ipynb),
[with transverse isotropy](../notebooks/sem/107_sem_global_transverse_isotropy.ipynb),
[with gravity](../notebooks/sem/108_sem_global_gravity.ipynb),
[with rotation](../notebooks/sem/109_sem_global_rotation.ipynb),
[on an elliptical Earth with oceans](../notebooks/sem/110_sem_global_shape_ocean.ipynb) and
[sensitivity kernels by autograd](../notebooks/sem/111_sem_global_kernels.ipynb) run one;
[a CMT recovered by its gradient](../notebooks/sem/114_sem_global_source_gradient.ipynb) differentiates the source;
[a cut-away movie](../notebooks/sem/113_sem_global_cutaway_movie.ipynb) shows the waves inside it.

SPECFEM3D_GLOBE (Komatitsch & Tromp 2002a,b) is the reference this module is checked against:
its discretisation -- the cubed sphere, the coupling across the core boundaries, the
attenuation, gravity, rotation and ocean terms -- is reproduced from the papers and from the
code's behaviour, so that the two agree on the same mesh: to rounding for the elastic,
anisotropic, rotating and ocean-loaded Earth, and with gravity, ellipticity or attenuation to
the accuracy of SPECFEM's own tables ([below](#against-specfem3d_globe)). The module reads a
SPECFEM run's databases when asked to and otherwise builds its own mesh and models. A few
numerical settings are SPECFEM's and are named
as such where they appear (the point-location clamp, the tolerances at the coordinate planes,
the absorption band, the table sizes), kept so that the comparisons below are like for like.

```python
import torch
from sweep.sem.globe import (GlobeProp, GlobeSEM3D, cubed_sphere_mesh, prem_on_mesh,
                             prem_ti_on_mesh, q_attenuation, read_cmtsolution, read_stations,
                             simulate, specfem_period_band, time_step)

mesh, region = cubed_sphere_mesh(24, device="cuda")      # region 2 = the outer core
model = prem_on_mesh(mesh)                               # rho, kappa, mu on every GLL node
eq = GlobeSEM3D.build(mesh, region == 2, model["rho"], model["kappa"], model["mu"])
vp = ((model["kappa"] + 4 / 3 * model["mu"]) / model["rho"]).sqrt()
rec = simulate(eq, read_cmtsolution("CMTSOLUTION"), read_stations("STATIONS"),
               dt=time_step(mesh, vp), nt=20000, impl="c")
rec.data          # (nrec, nt, 3) North, East, up displacement in m, numpy
rec.seis          # the same as a tensor with the graph back to rho, kappa, mu

# simulate is one call of a GlobeProp: built once, it keeps the stations' elements and the
# sources' loads from run to run (eq= for the next model of an inversion on the same mesh)
prop = GlobeProp(eq, dt=time_step(mesh, vp), impl="c")
rec = prop(read_cmtsolution("CMTSOLUTION"), read_stations("STATIONS"), nt=20000)

# the whole Earth's velocity after steps 4000 and 8000 (eager, one device), at the nodes
# mesh.xyz_global: (2, 3, mesh.n_global), the outer core's from its potential
rec, snaps = simulate(eq, read_cmtsolution("CMTSOLUTION"), [], dt=time_step(mesh, vp), nt=8001,
                      snapshot_times=[4000, 8000], snapshot_field="velocity")

# PREM's Q as standard linear solids, over SPECFEM's absorption band for this mesh
fluid = torch.as_tensor(region == 2, device="cuda")
att = q_attenuation(model["qmu"][~fluid], specfem_period_band(24))
eq = GlobeSEM3D.build(mesh, fluid, model["rho"], model["kappa"], model["mu"],
                      attenuation=att)

# PREM's transversely isotropic upper mantle (vertical moduli in kappa, mu)
ti = prem_ti_on_mesh(mesh)
eq = GlobeSEM3D.build(mesh, fluid, ti["rho"], ti["kappa"], ti["mu"], transverse={
    "elements": ti["tiso"], "kappah": ti["kappah"], "muh": ti["muh"], "eta": ti["eta"]})

# gravity in the Cowling approximation (PREM's background field), and the Earth's rotation
eq = GlobeSEM3D.build(mesh, fluid, model["rho"], model["kappa"], model["mu"], gravity=True,
                      rotation=True)

# an elliptical Earth with SPECFEM's ETOPO4 topography, and the oceans' load on it
from sweep.sem.globe import EarthShape, ocean_load, read_topography
topo = read_topography("topo_bathy_etopo4_smoothed_window_7.bin")
mesh, region = cubed_sphere_mesh(24, shape=EarthShape(ellipticity=True, topography=topo),
                                 device="cuda")
model = prem_on_mesh(mesh)                     # PREM at the radii before the stretching
eq = GlobeSEM3D.build(mesh, region == 2, model["rho"], model["kappa"], model["mu"],
                      gravity=True, rotation=True, ocean=ocean_load(mesh, topo))
```

- **Mesh.** `cubed_sphere_mesh(nex)` puts six chunks of an equiangular cubed sphere around a
  central cube, every PREM discontinuity an element boundary, Q2 geometry (control nodes on
  the spheres, as SPECFEM). Without doubling the lateral element size shrinks with depth;
  `doubling=SPECFEM_DOUBLINGS` halves it under the Moho, 1650 km deep and 3860 km deep, as
  SPECFEM does (`nex` a multiple of 16), with a conforming 2:1 layer of 28 hexahedra per
  2 x 2 coarse cells (`doubling_template`; its four side faces carry one symmetric pattern,
  so the chunks meet whatever their orientation): at `nex = 32` 38 560 elements instead of
  327 680. `read_specfem_mesh(DATABASES_MPI)` imports SPECFEM3D_GLOBE's mesh, all slices
  of its three regions merged into one `HexMesh` (the inner core's fictitious elements
  dropped). The Jacobian comes from the GLL node positions (SPECFEM's
  `recalc_jacobian_gll3D`); build it in float64: Earth coordinates are 6e6 m (on an Apple GPU,
  float32: [On a Mac](#on-a-mac)).
- **Solid.** `σ = λ tr ε I + 2μ ε` with `λ = κ − 2/3 μ`, mass `Σ ρ w|J|`.
- **Fluid.** SPECFEM's outer core without gravity: `u = ∇χ + χ ∇ln ρ`, `p = −ρ χ̈`, mass
  `Σ (ρ/κ) w|J|`. `grad_ln_rho="mesh"` (default) differentiates `ln ρ` on the fluid
  elements; a tensor gives it per node; `specfem_grad_ln_rho` is SPECFEM's table.
- **Coupling.** `∮ w (u·n)` into the fluid and `∮ w p n` into the solid, `n` out of the fluid,
  on the fluid element's face metric: exact transposes. `interface_rho="fluid"` (default)
  takes `ρ` in `p = −ρ χ̈` from the fluid at the point, `(rho_cmb, rho_icb)` as constants.
- **Snapshots.** `simulate(snapshot_times=steps)` keeps the whole Earth after those steps
  (eager, one device): `snapshot_field="displacement"` (default) or `"velocity"` (the
  kick-drift's half-step one), `(nsnap, 3, n)` at the nodes of the mesh the equation was
  built on. `GlobeSEM3D.whole_earth` forms them: the solid's at its nodes, the outer core's
  `∇χ + χ ∇ln ρ` (`∇χ` with gravity) from `χ` or `χ̇`, the `w|J|`-weighted mean of its
  elements' values at each node; a node on the CMB or the ICB takes the solid's value. With
  rotation the outer core's Coriolis terms are left out.
- **Source illumination.** `simulate(illumination=True)` accumulates Shin et al. (2001)'s
  pseudo-Hessian diagonal `S(x) = Σ_t |ü(x, t)|²` (the three components' squares summed;
  SPECFEM's `Hessian1`) as the forward steps, on every path -- eager, `impl='c'`, decomposed
  over devices or ranks -- and `record.illumination` holds it: `(n,)` float64 (float32 on MPS) on the nodes of
  the mesh the equation was built on (the solid's sums; the outer core's nodes zero), not
  weighted by the quadrature, so `S[mesh.ibool]` is its value on every element's GLL points
  and `grad / (S + ε)` the preconditioned gradient. The solver steps in kick-drift form, so
  `ü^n` is the acceleration the kick takes: on CUDA the kick kernel of each variant (plain,
  Coriolis, ocean load) runs as its copy in `globe_illum.cu` with `|a^n|²` added in double
  to one `(n_global,)` buffer, nothing else of the step changes, and off not one instruction
  more runs; eager, the half-step velocity's difference over the step, in a hook after it (so
  no `checkpoint_chunk` on one device). The records and the gradients are the ones of a run
  without it, to the bit. A `GlobeIllumination` passed to several calls sums them
  (`.source`; `.last` the latest call's), a batch of events' preconditioner:

  ```python
  from sweep.sem.globe import GlobeIllumination
  S = GlobeIllumination()
  for c in batch:
      rec = simulate(eq, [c], stations, dt=dt, nt=nt, impl="c", illumination=S)
      ...                                  # rec.illumination: this event's
  precond = S.source[eq.mesh.ibool]        # (E, n, n, n) over the elements the leaves live on
  ```
- **Attenuation.** `attenuation=` takes a `GlobeAttenuation` on the solid elements:
  SPECFEM3D_GLOBE's shear attenuation by three standard linear solids per GLL node (no bulk
  attenuation, as its 1-D models). `q_attenuation(qmu, band)` fits each distinct `Q_mu` over
  `band = (T_min, T_max)` by least squares of `q/Q(ω) − 1` (`fit_tau_e`; SPECFEM fits by a
  simplex search, and the two `Q(ω)` agree within 0.4 %, both flat to 2 %);
  `specfem_period_band(nex)` is SPECFEM's band for a mesh. The moduli given to `build` are at
  1 Hz (PREM's reference); the stress uses the unrelaxed `μ_U = μ · scale_factor ·
  one_minus_sum_beta` and subtracts the memory variables of the step before, which advance
  by SPECFEM's truncated Runge-Kutta polynomials. `memory=False` keeps `μ_U` and drops the
  memory variables (SPECFEM's `PARTIAL_PHYS_DISPERSION_ONLY`, v8.1's default).
- **Transverse isotropy.** `transverse=` takes the TI elements (bool over the mesh) and their
  horizontal moduli `kappah`, `muh` and `eta` (the vertical ones are `kappa`, `mu`), as
  SPECFEM3D_GLOBE's `TRANSVERSE_ISOTROPY`: per GLL node the Love parameters `A = κ_h + 4/3 μ_h`,
  `C = κ_v + 4/3 μ_v`, `L = μ_v`, `N = μ_h`, `F = η (A − 2L)` about the node's radial
  direction, turned into the 21 Cartesian `c_ij` by the Bond matrix of the frame (θ̂, φ̂, r̂),
  and `σ = c : ε` in SPECFEM's operation order. With attenuation `μ_v` and `μ_h` both take the
  unrelaxed shift and the memory variables use `μ_v`. `prem_ti_on_mesh` is PREM's TI upper
  mantle (220 km to the Moho); `specfem_transverse` reads a run's own arrays (SPECFEM flags
  every element above 220 km, the crust too).
- **Gravity.** `gravity=True` adds SPECFEM3D_GLOBE's `GRAVITY`, the Cowling approximation: the
  background field `g` of PREM's density acts on the motion, the perturbation of the potential
  is neglected. `g(r)` is the exact integral of PREM's density polynomials (SPECFEM integrates
  a spline through 640 samples of it, up to 1.8e-3 off just above the CMB, 7e-4 at the surface),
  tabulated at 70 000 radii and read at the nearest entry, as SPECFEM (an entry every 91 m:
  within 7e-6 of `g` in the mantle, 4e-5 in the outer core and 5e-4 in the inner core
  more than 100 km from the centre);
  `gravity_tables()` returns the tables. In the solid the stress gains the non-symmetric
  `ρ (u·g) I − ρ u gᵀ` and the force `ρ (∇g) u`, `g` pointing down; in the outer core the
  `χ ∇ln ρ` term gives way to `∫ w ∇χ · g / vp²` (within 3 km of the CMB and ICB the value 3 km
  inside, as SPECFEM); on both interfaces the pressure becomes `p = ρ (−χ̈ − g u_r)`, `u_r` the
  solid's radial displacement. It combines with attenuation and transverse isotropy. With a
  3-D crust SPECFEM sets `ONE_CRUST`, and its PREM density then gives the lower crust (15 to
  24.4 km deep) the upper crust's 2.6 instead of 2.9 g/cm³ in `g(r)`, in the density of the
  tables and in the ellipticity profile: `EarthShape(one_crust=True)` does the same, and
  `specfem_shape` sets it from the Par_file's `MODEL` (`specfem_one_crust`, SPECFEM's rule
  for its model names). Left at PREM's two crusts, the full-physics records of s362ani with
  crust2.0 on SPECFEM's `NEX = 64` mesh differed from SPECFEM's double-precision run by 9e-4
  after 30 minutes (median of 127 stations, eager fp64); with it by 3.5e-7, where SPECFEM's
  own single- and double-precision runs differ by 3e-5.
- **Full anisotropy.** `anisotropy=` takes the anisotropic elements (bool over the mesh) and
  their 21 Cartesian `c_ij` (c11 .. c66) at the model's reference frequency: SPECFEM3D_GLOBE's
  `ANISOTROPIC_3D_MANTLE` (models ending in `_ACM`, e.g. `3D_anisotropic`) and, on inner-core
  elements, its `ANISOTROPIC_INNER_CORE` (`_AIC`: hexagonal about z, `c22 = c11`, `c23 = c13`,
  `c55 = c44`, `c66 = (c11 − c12)/2`). The stress is `σ = c : ε` in SPECFEM's order (the TI
  elements' path). With attenuation SPECFEM shifts the tensor twice to the unrelaxed one (by
  `scale_factor − 1`, then by `one_minus_sum_beta − 1`): in the mantle through the transversely
  isotropic part of the tensor in each node's radial frame (`A, N, L, F, η`), in the inner core
  through `c44`; the memory variables use the radial `c44` after both shifts (its `muvstore`).
  Differentiable in the `c_ij`; `kappa` and `mu` are not used on those elements. Any 3-D model
  is values on the GLL nodes; `read_specfem_mesh` keeps a run's own (`rho`, `kappa`, `mu`, the
  TI arrays or the `c_ij`, and the per-node attenuation of its 3-D Q).
- **Shape.** `cubed_sphere_mesh(nex, shape=EarthShape(...))` puts the mesh on SPECFEM's
  surface: `ellipticity=True` is its `ELLIPTICITY` (`ε(r)` of PREM's density by Radau's
  approximation to Clairaut's equation, integrated exactly where SPECFEM integrates a spline:
  surface flattening 1/301.53 against its 1/301.77, radii within 11 m; a point moves to
  `r (1 − 2/3 ε(r) P2(cos θ))`; on a mesh read from SPECFEM, which its own `ε` moved, the
  stations and sources that sweep places are therefore 11 m lower than SPECFEM's at the
  poles and 6 m higher at the equator),
  `topography=read_topography(path)` its `TOPOGRAPHY` (an ETOPO grid; above 220 km depth a
  node moves out by the fraction `(r − R220)/(R − R220)` of the elevation, as its
  `add_topography`), `internal_topography=InternalTopography.transition_zone(subtopo)` its
  `add_topography_410_650` for the s362ani family of models (`subtopo(colat, lon)` the model's
  `model_s362ani_subtopo`, the 410 and 650 km topography in km, positive down: the 400 km
  element faces move to `400 km + topo410`, the 670 km faces to `670 km + topo650`, the nodes
  between linearly in the radius, to zero at 220 and 771 km; `InternalTopography.from_interfaces`
  takes any interfaces and elevations), and `moho=MohoStretching(depth)` its
  `moho_stretching_honor_crust` for the models with a 3-D crust (`depth(lat, lon)` the smoothed
  Moho in metres, clamped to 5-90 km: a Moho deeper than the mesh's Moho face, `mesh_moho`, takes
  the face, one shallower than 15 km the 15 km radius, linearly to the surface and to 220 km;
  `middle_crust=None` leaves shallow Mohos alone, which on a one-crust mesh avoids squeezing the
  top of the crust elements and the time step with them). The Moho stretching moves the 27
  anchors and interpolates the other nodes, and comes before the models are read: on such a
  mesh `labels['r_ref']` is the radius after it, and `labels['elem_in_crust']`,
  `labels['elem_in_mantle']` are SPECFEM's element flags. SPECFEM meshes these models with fictitious crust faces, not PREM's:
  its crust element layers end at 35 km (`SPECFEM_RMOHO_FICTITIOUS`, the `mesh_moho` its
  stretching moves), with a face at 14.9975 km between its two crust layers
  (`SPECFEM_RMIDDLE_CRUST_FICTITIOUS`, its `middle_crust`), and the next layer at 120 km
  (`SPECFEM_R80_FICTITIOUS`); `cubed_sphere_mesh(..., honor_moho=False)` builds such layers, and
  `labels['layer_bounds']` gives each element's layer for clamping the radius at which a model
  is read. Keep the faces of the reference model's Q and velocity jumps (PREM's 80 km Q step,
  for one) on element faces or under well-resolved layers: a jump read pointwise inside an
  element shifts the waves that cross it. The GLL nodes move (internal topography, surface
  topography, then the ellipticity, SPECFEM's order) and the metric is recomputed; 1-D and 3-D
  models are read at the radii before the stretching (`labels['r_ref']`), as SPECFEM evaluates
  them -- so the model's 400 and 670 km discontinuities move with the faces. The layers
  may leave out PREM's 15 km discontinuity, one crust element layer from the Moho up as SPECFEM
  meshes models with `ONE_CRUST`: its elements keep the PREM layer of their anchors' mean
  radius (`labels['prem_layer']`), and PREM is read on such a mesh with `one_crust=True` (its two
  crusts are refused). A spherical `EarthShape(one_crust=True)` stays on the mesh for the
  gravity tables. Sources and
  stations sit on the shape as SPECFEM places them (the source's depth below the topography,
  the ellipticity read at `r0 − depth` for a source and at `r0` for a station), and with
  gravity the radial tables are read at each node's spherical radius. A station above the
  mesh's own surface (whose topography is the nodes' interpolant, not the grid's; an island
  on a coarse mesh) is extrapolated from the element under it up to `|γ| = 1.1`
  (`simulate(extrapolate=)`, SPECFEM's bound) and refused farther out, where SPECFEM clamps it.
- **Ocean load.** `ocean=ocean_load(mesh, topo)` adds SPECFEM's `OCEANS`: the water is not
  meshed; at each surface node it adds its mass `Σ w_a w_b |J_2D| ρ_w h` (`ρ_w = 1020 kg/m³`,
  `h` the ocean depth from the topography grid, none where shallower than 50 m; PREM's 3 km
  everywhere without topography) to the normal motion only: after the Coriolis term the
  acceleration becomes `a + (1/(M + m_w) − 1/M)(M a·n) n` (`compute_coupling_ocean`). The
  normal is the mean of the node's faces' normals; `specfem_ocean_load` reads a run's own
  load and normals.
- **Rotation.** `rotation=True` adds SPECFEM3D_GLOBE's `ROTATION` about +z at its rate,
  `Ω = 2π / 24 h` (a float sets another rate in rad/s). The solid's acceleration gains the
  Coriolis term `2Ω (v_y, −v_x, 0)` from the half-step velocity, the velocity SPECFEM's
  Newmark predictor uses (its default `EXACT_MASS_MATRIX_FOR_ROTATION = .false.`, the mass
  unchanged). In the outer core `∇χ` gains SPECFEM's horizontal term `R(−2Ωt) (A, B)`, its
  memory arrays stepped by forward Euler, `(A, B) += 2Ω Δt R(2Ωt) (∂_y χ, −∂_x χ)`, after each
  step's forces; the result depends only on time differences, so `t` counts from the start of
  the run. Terms of order `Ω²` (centrifugal) are neglected, as in SPECFEM.
- **Time.** The leapfrog in kick-drift form, `v += Δt ü`, `u += Δt v` (`v` at the half step),
  fluid first: SPECFEM's explicit Newmark for the displacement, and in exact arithmetic the
  two-level `u⁺ = 2u − u⁻ + Δt² ü`. In fp32 the two-level form feeds each step's rounding of
  `u` into the velocity and loses the long periods over many steps; this one does not. A run
  starts at `−t0` (`t0 = 1.5` half durations); step `n` applies the source at `n Δt − t0` and
  records at `(n + 1) Δt − t0`.
- **Point forces.** `simulate` also takes `ForceSolution` sources (`read_forcesolution`:
  SPECFEM's FORCESOLUTION, its `USE_FORCE_POINT_SOURCE`): `factor` newtons along the unit
  direction from East, North and up, spread by the Lagrange weights at the point, with its
  time functions (0 Gaussian, 1 Ricker whose `half duration` field is the frequency, 2 the
  CMT's erf step, 3 a tapered sine, 4 the second Gaussian) and its start time (`1.5` half
  durations, `1.2 / f0` for a Ricker).
- **Sources and stations.** CMTSOLUTION and STATIONS as SPECFEM reads them: geographic
  latitudes to geocentric with `(1 − f)² tan`, `f = 1/299.8`; the moment tensor in dyne·cm
  rotated from `(r, θ, φ)`; the time function `½(1 + erf(t / (hdur/1.628)))`, half durations
  below `5 Δt` raised to it. The load is `+M:∇φ` with the inverse Jacobian at the source
  (`source_jacobian="exact"`; `"interpolated"` interpolates the GLL nodes' inverse
  Jacobians, as SPECFEM). A station just above the curved surface is extrapolated from the
  element below up to `|ξ| = 1.1`, as SPECFEM; records are rotated to North, East, up.

## Several GPUs

`simulate(..., devices=...)` cuts the Earth into lateral column parts, one per GPU, with
either backend; the records and the gradients are those of one GPU:

```python
# one process, the parts on these devices: for memory (the devices take turns)
rec = simulate(eq, cmts, stations, dt=dt, nt=nt, impl="c", devices=["cuda:0", "cuda:1"])

# torchrun --standalone --nproc-per-node=4 script.py: one part per process, for speed
import torch.distributed as dist
dist.init_process_group("nccl")
torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
rec = simulate(eq, cmts, stations, dt=dt, nt=nt, impl="c", devices="dist",
               checkpoint_chunk=60)
loss = ((rec.seis - observed) ** 2).sum()      # every rank: the whole record
loss.backward()                                # every rank: the whole gradient
```

The elements are cut by the direction of their centres (recursive bisection weighted by an
element's cost, an outer-core element 0.6 of a solid one), so a part is a set of columns
from the surface to the centre; the outer-core element under a CMB or ICB point goes with
the solid element above it, so every interface point lies in one part. Each part is the
whole equation's slice (its elements' moduli, its nodes' masses -- the whole Earth's,
assembled -- gravity and ocean values, its interface points). A step is the solver's three
phases with the shares of the nodes that several parts hold summed after the first two:
the fluid's right-hand side, then the solid's, as SPECFEM assembles across its slices. A
source adds its load in the part that holds its element, a station records in the part that
holds its own. `impl='c'` runs the same phases as entries of its time loop (`dd_phase`)
and, as SPECFEM does, overlaps each sum with the work that does not need it: a part's
elements are reordered outer first -- those with a node another part holds -- so a phase
can stop as soon as the outer elements have made a sum's shares complete on the shared
nodes; the shares are sent, the inner elements' work runs while they travel, and what came
back is added before the phase that reads it. The inner solid elements are split between
the step's two sums (the outer core alone has too few inner elements to cover its sum's
messages). The adjoint step overlaps the sums of its adjoint right-hand sides the same
way.

With `"dist"` every rank builds the whole equation and keeps its part; the shares go to
the neighbours as point-to-point messages, all of a sum's components in one message per
neighbour, NCCL's own, called directly (`sweep.sem.globe.nccl`, the library torch loaded):
a `torch.distributed` call costs 60-100 µs of CPU, as much as a small part's whole step.
`impl='c'` sends them on a stream of the highest priority -- at the default priority the
GPU hands out all of an inner kernel's blocks before the messages' kernel gets any, so they
would wait for the work they should overlap -- and eager on its own stream, inside the CUDA
graphs its chunks of steps are replayed as (below). The run is
one autograd Function whose backward runs the
whole reverse sweep whatever a rank's own loss reads (a rank holding no station still
sends the adjoint its neighbours wait for), and sums the gradient over the ranks; every
rank's record holds every station (its own differentiable, the others constant), so the
same loss on every rank gives every rank the whole gradient. Every rank must call
`simulate` and the backward.

In one process the eager parts are one autograd graph and agree with one device to fp64
rounding; under `torchrun` too (1e-15 per station and per part, gloo on the CPU).
`impl='c'` agrees with one device as one device agrees with itself (fp32 atomics: 2e-6
per station and per part on NEX 4, the same as two one-device runs). Short runs check a
decomposition badly with one number: in the first steps the fields of the parts away from
the source are many orders of magnitude smaller than in it, so a missing sum hides in an
error relative to all the records; the tests compare each station on its own peak and each
part's gradient on its own norm. On A100s, over 300 s of record on sweep's NEX 16 mesh with the
full physics, two and four ranks differ from one card by what one card differs from itself
(eager fp64 4e-13 per station, 1e-14 per part's gradient; with the chunks replayed as CUDA
graphs 3e-13 and 5e-13 per station on two and four ranks, the parts' gradients to 2e-14 but
1e-12 in a part whose gradient is 1e-11 of the largest part's, where one card differs from
itself by 2.7e-13 and 1.5e-12; `impl='c'` 2e-4 and 6e-6). Against
SPECFEM3D_GLOBE on its own meshes the parts are what one card is: eager fp64 on four cards,
NEX 64 with every 1-D term (TI, attenuation, ellipticity, topography, oceans, gravity,
rotation), 3.8e-14 in median over 127 traces; `impl='c'` on two cards, NEX 32 elastic, 1.0e-5
over 387.

On four A100 80GB PCIe cards (two NVLink pairs, joined by PCIe through the CPUs), one rank per
card, ms per step for one / two / four cards (each rank pinned to its card's NUMA node; the time
per step is the slope between two run lengths 200-1000 steps apart; eager NEX 32 fp32 is the
mean of two to four runs, NEX 64 and fp64 one run):

| | NEX 32: 1 | 2 | 4 | NEX 64: 1 | 2 | 4 |
| --- | --- | --- | --- | --- | --- | --- |
| `impl='c'` elastic, forward | 0.73 | 0.43 | 0.37 | 2.06 | 1.03 | 0.60 |
| `impl='c'` elastic, gradient | 3.11 | 1.81 | 1.27 | 8.71 | 4.68 | 2.60 |
| `impl='c'` full, forward | 1.96 | 1.08 | 0.59 | 5.81 | 3.02 | 1.55 |
| `impl='c'` full, gradient | 8.21 | 4.42 | 2.61 | 24.8 | 12.9 | 6.8 |
| eager fp32 elastic, forward | 1.19 | 0.72 | 0.48 | 3.30 | 1.76 | 1.04 |
| eager fp32 elastic, gradient | 4.54 | 2.90 | 2.07 | 13.0 | 7.29 | 5.10 |
| eager fp32 full, forward | 3.15 | 1.78 | 1.03 | 9.24 | 4.85 | 2.49 |
| eager fp32 full, gradient | 12.2 | 6.54 | 3.96 | out of memory | 32.2 | 13.5 |
| eager fp64 full, forward | 5.87 | 3.80 | 2.10 | | | |
| eager fp64 full, gradient | 25.8 | 17.2 | 8.35 | | | |

A card's share of a step has to outweigh what a step costs whatever its size -- the phases'
launches from Python and the two sums' messages. With `impl='c'` the messages travel while
the inner elements' work runs, so at NEX 32 the elastic step, 0.73 ms on one card, takes
0.43 on two and 0.37 on four (before the overlap, with the ranks pinned as here, 0.50-0.65
and 0.79, and its gradient 2.4 and 2.9 ms against 1.8 and 1.3 now). What is left on four
cards: the solid's sum between the two NVLink pairs crosses PCIe through the CPUs, about
0.15 ms, more than a part's 0.12 ms of work on its inner solid elements; and the gradient's
reverse sweep (a step's recompute and adjoint, about 1 ms of GPU work on a card) takes about
as long to issue from Python, its eight entries and four sums, so the CPU sets its pace.
(SPECFEM spreads its six or more ranks over the cards and overlaps its messages with the
work on the inner elements the same way; on one card its six ranks under CUDA MPS take
0.97 ms elastic.)
The eager parts replay their steps as CUDA graphs, as the checkpointed one-card rollout does
(`memory=Ckpt`): a forward without a gradient captures each rank's chunk of 20 steps (or
`checkpoint_chunk`) once, a gradient its chunk forward (the sources read off the wavelet at a
step counter on the device, the steps, the stations, the checkpoint) and its chunk backward
(restore, recompute, `torch.autograd.grad`, accumulate), with the sums' NCCL messages inside;
the part is sliced from the whole equation once a call, its tensors that carry the gradient
swapped for leaves, and one `autograd.grad` through the slicing takes their gradients to the
whole equation's. Launched from Python every step instead -- three phases, two sums and the
records, the sums through `torch.distributed` -- a NEX 32 part's step took longer than its
GPU work, and more cards made the elastic step slower (1.19 ms on one card, 1.70 on two and
2.03 on four, its gradient 4.54, 6.11 and 6.69). Replayed, a part's step takes its GPU work:
on two NVLinked cards the elastic step keeps the GPU busy 98 % of its 0.72 ms -- half of one
card's 1.16 ms of kernels, and 0.14 ms for the two sums (gathering the shares, NCCL's
messages, which include waiting for the neighbour, and adding what came back) and the
stations; the sums do not overlap the work as `impl='c'`'s do. Slicing the part once a call
instead of once a chunk saves the full-physics gradient about 40 ms a chunk on sweep's NEX 32
mesh (the slicing and its backward); capturing adds about 0.1 s to a forward call and 1-2 s to
a gradient (a chunk warmed up and captured). Every rank must capture the same messages in the
same order; one that cannot capture its chunks (a host synchronisation in a step) makes all of
them run their steps from Python, after one warning. The full tape (`checkpoint_chunk=None`)
steps from Python.
On one card a part compiles its phases one by one, and Inductor's fusions then differ from a
whole step's: in fp64 the divergence's transposes and the scatter fused into a kernel that
spilled its registers, so a part takes `∂_ξ`'s transpose as the GEMM (two parts on one card
8.9 ms against 7.6 whole, instead of 27); the fp64 elastic gradient on parts still spills
in a kernel of its backward (24 ms on two cards against 12.6 on one). `devices=[...]` from
one process runs the parts' work from one thread: on two NVLinked cards `impl='c'` is as
fast as two ranks, on four across the CPUs slower (2.1 ms elastic); it is for a model that
does not fit one card.

## From a SPECFEM3D_GLOBE run

A run directory of SPECFEM3D_GLOBE (`DATA/`, `DATABASES_MPI/`, `OUTPUT_FILES/`) is read as it
is: the mesh with all its slices merged, the model its mesher stored on the GLL nodes, what
its Par_file switches on, the source, the stations and the seismograms.

```python
from sweep.sem.globe import read_specfem_globe

case = read_specfem_globe("/path/to/the/run")    # the Par_file, the source, the stations
run = case.to_sweep(device="cuda")               # the mesh and the model: a GlobeSEM3D
rec = run.simulate(impl="c")      # the run's source, stations, time step and length
theirs = run.specfem_seismograms()          # SPECFEM's seismograms (nrec, nt, 3) on rec.data's samples
```

`read_specfem_globe` reads the inputs only and refuses (`SpecfemUnsupported`, naming the
parameter) a Par_file sweep would not run as SPECFEM does: every parameter is one it acts
on, one that does not change the records of a forward run, or one that must keep its default
(`USE_LDDRK`, `ABSORBING_CONDITIONS`, `NTSTEP_BETWEEN_OUTPUT_SAMPLE`, a movie run, ...), and
one it does not know is refused too. The list is that of SPECFEM3D_GLOBE v8.1.0's Par_file; a
parameter a later version adds is refused by name until it is sorted into one of the three.
`to_sweep` then reads the databases. `run.eq` is the
`GlobeSEM3D`, `run.sources` and `run.stations` the case's, `run.specfem_mesh` the mesh with
SPECFEM's arrays on it, and `run.propagator(impl=...)` the `GlobeProp` that `run.simulate`
calls (`nt=` for a shorter record, `devices=` for several GPUs); without seismograms in
`OUTPUT_FILES` they need `dt=` and `nt=`.

The two codes choose differently in four places on one mesh (the element a station is
recorded in, the source's Jacobian, the density on the CMB and the ICB, the outer core's
`d ln ρ / dr`: the table at the end of the next section). `conventions="specfem"`, the
default, takes SPECFEM's side in all four, and the records are its seismograms sample by
sample: on the elastic `NEX = 32` run of the next section to 1e-5 in median and 8e-5 at most
with `impl="c"` (fp32), to rounding with `impl="eager"` (fp64). `conventions="sweep"` takes
sweep's, as on a mesh of its own: 1e-4 in median on that run, three of its 387 traces above
1e-3 and one at 1.5e-2. That distance is the conventions', the station SPECFEM extrapolates
first among them, not the solver's.
`model="prem"` evaluates PREM at the nodes instead of reading the stored values, for the
two 1-D PREM models.

Step by step, with sweep's conventions, the same run is

```python
import numpy as np
import torch
from sweep.sem.globe import (GlobeSEM3D, read_cmtsolution, read_par_file, read_seismograms,
                             read_specfem_mesh, read_stations, simulate, specfem_attenuation,
                             specfem_interface_radii, specfem_ocean_load, specfem_shape,
                             specfem_transverse)

run = "/path/to/the/run"
par = read_par_file(f"{run}/DATA/Par_file")
on = lambda key: par.get(key, ".false.").lower().startswith(".t")

sm = read_specfem_mesh(f"{run}/DATABASES_MPI", device="cuda", shape=specfem_shape(run))
rho, kappa, mu = (torch.as_tensor(sm.specfem[k], dtype=torch.float64, device="cuda")
                  for k in ("rho", "kappa", "mu"))          # SPECFEM's values on its GLL nodes, SI
eq = GlobeSEM3D.build(
    sm.mesh, sm.fluid, rho, kappa, mu,
    attenuation=(specfem_attenuation(sm, memory=not on("PARTIAL_PHYS_DISPERSION_ONLY"))
                 if on("ATTENUATION") else None),
    transverse=specfem_transverse(sm) if "tiso" in sm.specfem else None,
    gravity=on("GRAVITY"), rotation=on("ROTATION"),
    ocean=specfem_ocean_load(sm, device="cuda") if on("OCEANS") else None,
    interface_radii=specfem_interface_radii(par["MODEL"]))

specfem = read_seismograms(f"{run}/OUTPUT_FILES")     # {"NET.STA": (time (n,), (n, 3) N, E, up)}
time = next(iter(specfem.values()))[0]
stations = [s for s in read_stations(f"{run}/DATA/STATIONS") if s.key in specfem]
rec = simulate(eq, read_cmtsolution(f"{run}/DATA/CMTSOLUTION"), stations,
               dt=float(np.round(np.median(np.diff(time)), 12)), nt=len(time) - 1, impl="c")
# rec.data[r, k] is SPECFEM's sample k + 1 of station r
theirs = np.stack([specfem[s.key][1][1:] for s in stations])
```

What a Par_file sets, and where it goes:

| SPECFEM3D_GLOBE | sweep |
|---|---|
| the whole run directory | `read_specfem_globe(run_dir).to_sweep()` |
| the mesh (`NEX_XI`, `NPROC_XI`, six chunks) | `read_specfem_mesh(DATABASES_MPI)`, or `cubed_sphere_mesh(nex)` for sweep's own |
| `MODEL` | the values the mesher stored, `sm.specfem["rho" / "kappa" / "mu"]`; on sweep's mesh `prem_on_mesh`, `prem_ti_on_mesh`, or any values on the GLL nodes |
| `ATTENUATION`, `PARTIAL_PHYS_DISPERSION_ONLY` | `attenuation=specfem_attenuation(sm, memory=)`, or `q_attenuation(qmu, band)` |
| a transversely isotropic or anisotropic `MODEL` | `transverse=specfem_transverse(sm)`; `anisotropy=` with the run's `sm.specfem["aniso"]` and `sm.specfem["cij"]` |
| `GRAVITY`, `ROTATION` | `gravity=True`, `rotation=True` |
| `OCEANS` | `ocean=specfem_ocean_load(sm)`, or `ocean_load(mesh, topography)` |
| `ELLIPTICITY`, `TOPOGRAPHY` | `specfem_shape(run)`, or `EarthShape(ellipticity=, topography=)` |
| `CMTSOLUTION`, `FORCESOLUTION`, `STATIONS` | `read_cmtsolution`, `read_forcesolution`, `read_stations` |
| the time step and `RECORD_LENGTH_IN_MINUTES` | `dt=`, `nt=` of `simulate` |
| `GPU_MODE` | `impl="c"` |
| the MPI slices | `devices=[...]` or `devices="dist"` ([several GPUs](#several-gpus)) |
| `MOVIE_VOLUME` | `snapshot_times=` (eager) |
| `SIMULATION_TYPE = 3` with `SAVE_FORWARD` | `backward()` of a loss of `rec.seis` ([gradients](#gradients-against-specfems-adjoint-kernels)) |
| `*.sem.ascii`, `output_solver.txt` | `read_seismograms`, `read_solver_output` |

Refused: `EXACT_MASS_MATRIX_FOR_ROTATION` with rotation, fewer than six chunks or a regional
cut-off (the solver has no absorbing boundary), `USE_LDDRK`, a movie run (it lengthens the
source's half duration), seismograms written every few steps or rotated to R and T, runs in
several parts, ADIOS databases, and `SIMULATION_TYPE` other than 1. The readers take the databases of a single- or a
double-precision build; the comparisons below are with a double-precision one.

`test/sem/specfem_compare/run_compare_globe.py RUN_DIR OUT.npz` runs `read_specfem_globe` on a
directory and writes both sets of records with their differences: `--mode compat` with
SPECFEM's conventions and the stored model, `--mode native` with sweep's and PREM evaluated
by sweep. The numbers of the next section come from it.

## Against SPECFEM3D_GLOBE

SPECFEM3D_GLOBE v8.1.0, built in double precision: six chunks, `NEX_XI = NEX_ETA = 32`
(56 224 elements), `1D_isotropic_prem` (`1D_transversely_isotropic_prem` for the TI runs), no
ellipticity, topography or ocean, gravity and rotation only where the run says so; the 1994
Bolivia CMT (647 km deep) with a 50 s half duration, 129 II/IU stations, 9900
steps of 0.19 s (30 minutes, with the core phases). Our run reads its `DATABASES_MPI` (and
its `attenuation.bin`) and records at the same stations; no shift or scale is fitted.
Relative L2 over each trace, median and maximum over the 387 traces:

| Run | Median | Max |
| --- | --- | --- |
| elastic, eager fp64, SPECFEM's conventions (`run_compare_globe.py --mode compat`) | 2.4e-13 | 1.4e-12 |
| elastic, eager fp64, sweep's own (`--mode native`) | 1.3e-4 | 1.5e-2 |
| elastic, `impl='c'` (fp32), SPECFEM's conventions | 1.0e-5 | 7.0e-5 |
| elastic, eager fp32, SPECFEM's conventions | 8.8e-6 | 1.0e-4 |
| attenuation, dispersion only (`memory=False`), eager fp64 | 5.6e-11 | 1.8e-10 |
| attenuation, memory variables, eager fp64 | 5.1e-11 | 1.8e-10 |
| attenuation, dispersion only, `impl='c'` | 1.0e-5 | 9.8e-5 |
| attenuation, memory variables, `impl='c'` | 1.1e-5 | 9.0e-5 |
| transverse isotropy, eager fp64 | 2.4e-13 | 1.4e-12 |
| transverse isotropy and attenuation, eager fp64 | 5.1e-11 | 1.8e-10 |
| transverse isotropy, `impl='c'` | 9.8e-6 | 8.6e-5 |
| transverse isotropy and attenuation, `impl='c'` | 1.0e-5 | 9.3e-5 |
| transverse isotropy, `impl='c'`, sweep's own (`--mode native`, PREM TI evaluated by sweep) | 1.3e-4 | 1.6e-2 |
| gravity, eager fp64 | 1.6e-4 | 4.2e-4 |
| gravity, `impl='c'` | 1.6e-4 | 4.2e-4 |
| rotation, eager fp64 | 2.4e-13 | 1.2e-12 |
| rotation, `impl='c'` | 1.0e-5 | 7.3e-5 |
| rotation and gravity, eager fp64 | 1.6e-4 | 4.2e-4 |
| rotation and gravity, `impl='c'` | 1.6e-4 | 4.2e-4 |
| ellipticity, eager fp64 | 1.7e-5 | 6.9e-5 |
| ellipticity, `impl='c'` | 2.0e-5 | 7.1e-5 |
| ocean load (PREM's 3 km), eager fp64 | 2.5e-13 | 1.4e-12 |
| ocean load (PREM's 3 km), `impl='c'` | 1.0e-5 | 8.2e-5 |
| full anisotropy (`3D_anisotropic_AIC`: Montagner's mantle, Ishii's inner core), eager fp64 | 2.5e-13 | 1.2e-12 |
| full anisotropy, `impl='c'` | 1.2e-5 | 7.7e-5 |
| full anisotropy and attenuation, eager fp64 | 5.7e-11 | 1.9e-10 |
| full anisotropy and attenuation, `impl='c'` | 1.2e-5 | 6.9e-5 |
| 3-D model `s362ani_3dq` (TI mantle, 3-D crust, QRFSI12 Q), eager fp64 | 2.6e-10 | 9.5e-9 |
| 3-D model `s362ani_3dq`, `impl='c'` | 9.7e-6 | 7.0e-5 |
| point force (FORCESOLUTION, Gaussian, 100 km deep), eager fp64 | 1.8e-13 | 2.1e-12 |
| point force, Ricker, eager fp64 | 3.4e-13 | 1.9e-12 |
| point force, Gaussian / Ricker, `impl='c'` | 5.3e-6 / 2.8e-6 | 7.5e-5 / 1.8e-5 |
| monochromatic CMT source (`USE_MONOCHROMATIC_CMT_SOURCE`, 200 s), eager fp64 | 2.2e-13 | 1.8e-12 |
| monochromatic CMT source, `impl='c'` | 3.0e-6 | 2.9e-5 |

![sweep and SPECFEM3D_GLOBE records on the same mesh](../figures/sem_global_vs_specfem.png)

The vertical record at II.BFO (95°) for six of the runs: SPECFEM, sweep eager and sweep on
CUDA overlap; on the right their difference relative to the trace's peak. For the elastic,
transversely isotropic and rotating Earth it is about 1e-13 for eager fp64 and 1e-5 for CUDA
fp32; with attenuation eager is at 1e-10, with ellipticity both are at 1e-5 and with gravity
at 1e-4 (below). For scale, SPECFEM's own runs differ from each other by
0.13 (with and without the memory variables) to 0.24 (elastic and dispersion only) in median,
by 0.18 with and without gravity (0.67 at most) and by 0.037 with and without rotation (0.79 at
most). The native TI run differs from
SPECFEM's as much as the native isotropic one (the conventions below), so the TI itself adds
nothing. SPECFEM also prints the
largest displacement over the solid every 500 steps; ours matches it to 4e-13 at all 21.
Before the records, the attenuation's inputs were checked one by one: the band, `tau_s`
and `f_c` equal SPECFEM's `attenuation.bin` bit for bit and the memory variables' step
coefficients equal what its formulas give; these runs take its `tau_e`
(`specfem_attenuation`), since ours are a different fit (above).

![the worst traces with gravity, ellipticity and attenuation, and the quantities behind them](../figures/sem_global_vs_specfem_worst.png)

With gravity, ellipticity and attenuation the two are not at rounding. The figure shows the
worst of the 387 traces of each: the records still overlap, and each difference traces back
to one quantity that the two codes evaluate from the same formula in different ways.

- **`g(r)`, with gravity** (1.6e-4 in median, 4.2e-4 at II.OBN). Both codes mean
  `g(r) = 4πG/r² ∫₀ʳ ρ s² ds` of PREM (Dziewonski & Anderson 1981). sweep integrates the
  density polynomials in closed form. SPECFEM (`make_gravity`) integrates cubics through 640
  samples in which the radius of each discontinuity is listed twice, and its density function
  returns the lower layer's value for both copies, so the first sample of the upper layer is
  off by the jump `Δρ`. The integration is linear in the samples and its end cubic gives that
  sample the weight `3h/8` (`h` the spacing), so each jump adds a mass `3/8 h Δρ r²` and, just
  above it, `δg/g = 9/8 (h/r)(Δρ/ρ̄)` with `ρ̄` the mean density inside `r`: 6e-4 at the ICB
  (`h` = 14.2 km, `Δρ` = 0.60 g/cm³) and 1.6e-3 at the CMB (12.5 km, 4.34 g/cm³), 7e-4 left at
  the surface. That term is all of the difference (panel g): with the one sample per
  discontinuity corrected, SPECFEM's integration agrees with the closed form to 3e-11.
- **`ε(r)`, with ellipticity** (1.7e-5, 6.9e-5 at IU.QSPA). Both use Radau's approximation to
  Clairaut's equation (Dahlen & Tromp 1998, §14.1): `ε(a) = 5q / (2(η(a) + 2))` with
  `q = Ω²a/g(a)` and `η = 25/4 (1 − 3/2 ζ)² − 1`. SPECFEM's `ε(a)` is 8.0e-4 below the
  formula's value, 7.0e-4 through `g(a)` and 1e-4 through `η(a)`, both from the samples above
  (4e-11 with them corrected). On SPECFEM's mesh the difference enters through positions:
  sweep places the stations and the source on its own ellipsoid, up to 11 m in radius from
  SPECFEM's. Radau's approximation itself is 7e-5 from Clairaut's equation
  at the surface and 6e-4 at depth (panel h).
- **The modulus' scale factor, with attenuation** (5e-11, 1.8e-10 at most; 9.5e-9 with the
  3-D `Q` of `s362ani_3dq`). With `z = a + ib` the modulus of the absorption band at its centre
  frequency (Liu, Anderson & Kanamori 1976), the factor is `(|z| + a)/2`. SPECFEM
  (`get_attenuation_scale_factor`) evaluates it as `b² / (2a(√(1 + b²/a²) − 1))`; `b/a ≈ 1/Q`,
  so the subtraction cancels and the relative error grows as `Q²`, up to `2e-16 Q²`: 1e-13 at
  `Q = 80`, 1e-11 at 600 and 8e-9 at its clamp of 9000 (panel i, against 50-digit
  arithmetic). sweep takes `Re(√z)²`, the same number without the subtraction, to 1e-16.

Each was confirmed by a run with SPECFEM's value in sweep's place, one at a time, in a copy
of the code (the module has no switch for them): the three runs then agree with SPECFEM to
2e-13 in median (4e-13, 1.4e-12 and 1.7e-12 at most), as the elastic run does. On CUDA (fp32,
1e-5) only the first two show.

With topography SPECFEM needs `NEX ≥ 48`, and at 48 its own mesh distorts (a Jacobian
eigenvalue ratio of 1e-3) and the run blows up, so these two run at `NEX = 64` on 24 slices,
10 minutes (3600 steps):

| Run | Median | Max |
| --- | --- | --- |
| topography (ETOPO4), eager fp64 | 4.3e-14 | 1.6e-3 (IU.QSPA; 3e-13 without it) |
| topography, `impl='c'` | 1.7e-6 | 1.6e-3 (IU.QSPA) |
| all of it: TI PREM, attenuation, ellipticity, topography, the oceans from ETOPO4, gravity and rotation, eager fp64 | 5.4e-5 | 1.9e-4 (IU.SJG) |

IU.QSPA sits at the South Pole, where four of the 24 slices meet: each slice's element reaches
the station by extrapolation (`|ξ|` up to 1.08) to within 1e-9 m, so which of them SPECFEM
records in is decided by rounding -- which slice's distance comes out a few 1e-10 m shorter in
its arithmetic -- and nothing can reproduce that choice; IU.XMAS and IU.CASY, on a boundary
between two slices, are such stations too, and on the `s362ani` mesh of the same NEX the
rounding went the other way for them. The two candidates' polynomials differ at the point by
the inter-element jump, about 1e-4 of the record where one of them extrapolates past a face
by `|η| = 1.08` and 1e-13 where both hold the point; the records at 40 stations placed 10 to
500 km around IU.XMAS confirm it: the five on its meridian, where SPECFEM's slice and
`specfem_locate`'s differ, are off by 1.5e-4, every other one agrees to 1e-13, and with the
stations put in the elements SPECFEM printed all of them agree to 1e-13. `specfem_locate`
takes the candidate that extrapolates least on such a tie (`tie_m`), which is SPECFEM's choice
at three of these four. 62 other stations above the mesh's surface, extrapolated too, agree
to rounding. One more placement quirk: SPECFEM's `reduce` moves a station or source exactly on
the polar axis or on the prime meridian by 1e-7 rad (0.64 m) before locating it; stations on
longitude 0 therefore differ by 1e-7 (4e-5 at one 11 km from the source) unless the comparison
asks for the same move (`reduce_angles(specfem_nudge=True)`); sweep itself leaves the point
where it is asked for.

The ocean load needed one more: at a
node two slices share, SPECFEM's normal is the sum of each slice's (that of the first top
element holding it) over a norm it keeps in single precision; with a double-precision norm
the records differed by 6e-12 in median, with SPECFEM's 2.5e-13. And the outer core's
densities at the CMB and the ICB are its reference 1-D model's: `s362ani` is built on 1D_REF,
whose 9903.48 and 12166.35 kg/m³ differ from PREM's by 4e-6 and 2e-5 (records 1e-6 apart until
`specfem_interface_rho(MODEL)` gave them); its table of `d ln ρ / dr` stays PREM's whatever
the model.

The four places where the two codes may differ, each taken alone from SPECFEM's choice to ours:

| SPECFEM | sweep | Median, max |
| --- | --- | --- |
| `∇ln ρ` read from a 70 000-entry radial table at the nearest entry; at a CMB or ICB node the entry can fall in the mantle or the inner core and take that layer's value (44% off at the CMB) | `ln ρ` differentiated on the mesh | 9.8e-5, 4.3e-4 |
| inner-core elements below 950 km evaluate PREM at 950 km (its mesh layer's floor), up to 3% in μ | PREM at the node's radius | 3.3e-5, 7.8e-4 |
| the CMB/ICB densities as constants, single-precision literals in its source (`9903.4384` is 9903.4384765625) | the fluid's own density at the point | 2.4e-6, 1.4e-5 |
| a station taken in the element of the nearest inner GLL point, extrapolated up to `|ξ| = 1.099` (30 of the 129) | the element that holds it | up to 1.5e-2 at six stations |
| the source's inverse Jacobian interpolated | its exact value | 8e-9, 5e-8 |

The mesh and the PREM values were
checked on the way: the Jacobian against SPECFEM's stored `xix .. gammaz` to 4e-12 (the
copies of a node differ by rounding in the thin crust elements), the masses to 2e-14, PREM
outside the inner core to 1e-15, the source's `(ξ, η, γ)` to 1e-15.

Our own mesh (`cubed_sphere_mesh`) cannot be compared node for node, so the check is
convergence: low-passed records (fourth-order zero-phase Butterworth) against SPECFEM at
`NEX = 64`, median relative L2 over the traces with signal, `impl='c'`:

| Run | Elements | T > 250 s | T > 150 s |
| --- | --- | --- | --- |
| SPECFEM `NEX = 32` (its doublings) | 56 224 | 9.0e-4 | 5.9e-3 |
| sweep `nex = 16` | 47 104 | 6.8e-4 | 2.8e-3 |
| sweep `nex = 24` | 148 608 | 2.4e-4 | 5.2e-4 |
| sweep `nex = 32` | 327 680 | 1.2e-4 | 2.0e-4 |
| sweep `nex = 48` | 1 022 976 | 1.4e-4 | 2.6e-4 |
| sweep `nex = 16`, `SPECFEM_DOUBLINGS` | 9 128 | 2.1e-2 | 9.9e-2 |
| sweep `nex = 32`, `SPECFEM_DOUBLINGS` | 38 560 | 8.9e-4 | 4.3e-3 |
| sweep `nex = 48`, `SPECFEM_DOUBLINGS` | 91 584 | 2.4e-4 | 5.6e-4 |
| sweep `nex = 64`, `SPECFEM_DOUBLINGS` | 166 784 | 1.2e-4 | 1.3e-4 |

Both kinds of mesh converge to SPECFEM's finer solution. Without doubling, `nex = 32` sits
about 30 times closer to it below 150 s than SPECFEM's own `NEX = 32` (that mesh doubles three
times, so its deep elements are up to eight times wider); with SPECFEM's doublings our
`nex = 32` is where SPECFEM's `NEX = 32` is, with fewer elements. The difference then levels
off at 1e-4 to 3e-4: the size of the convention differences above (these runs use sweep's
own, SPECFEM its), not of the mesh.

## Gradients against SPECFEM's adjoint kernels

SPECFEM3D_GLOBE's kernel run (forward with `SAVE_FORWARD`, then `SIMULATION_TYPE = 3`) on its
NEX = 32 mesh, PREM, 20 minutes, for `χ = ½ ∫ s_Z(t)² dt` at IU.HRV (57°; the adjoint source is
`s_Z` itself), against the autograd gradient of the same `χ` of our record, `impl='c'`, turned
into kernel densities `K_m = m ∂χ/∂m / (w|J|)` at every crust-mantle GLL node:

| Kernel | SPECFEM / ours | Relative L2 after that factor | Correlation |
| --- | --- | --- | --- |
| `K_μ` (`mu_kernel`) | 1.0000037e9 | 5.6e-6 | 0.99999999998 |
| `K_κ` (`kappa_kernel`) | 1.0000216e9 | 9.1e-5 | 0.999999996 |
| `K_ρ` (`rhonotprime_kernel`) | 0.9999993e9 | 5.0e-5 | 0.999999999 |

The factor is the `1e9` SPECFEM's `save_kernels` scales its SI kernels by; the rest is the
difference between its adjoint (the continuous one, discretised, with the forward field
reconstructed backwards) and ours (the exact adjoint of the discrete steps) and fp32. The
eager fp64 path does not fit this run in an 80 GB GPU: a step's autograd tape at NEX = 32 is
about 3 GB, so even checkpointed 6800 steps are too many; its gradients agree with `impl='c'`
to 1e-4 on the coarse whole Earth of the tests.

![K_mu, SPECFEM and sweep](../figures/sem_global_kernel_vs_specfem.png)

### Gradients with respect to the source

`CMTParameters` turns a CMT into tensors: the six moment-tensor components (N·m, in the
`(r, θ, φ)` frame of the reference point), the time shift, the half duration, and an offset
of the position (North, East, up, in metres). `simulate` and `GlobeProp` take it in place of
the `CMTSolution`, and one `backward()` gives the source's gradients next to the model's:

```python
from sweep.sem.globe import CMTParameters

src = CMTParameters(cmt)                       # leaves at the catalogue's values
rec = simulate(eq, [src], stations, dt=dt, nt=nt, impl="c")
chi = 0.5 * ((rec.seis - observed) ** 2).sum()
chi.backward()
src.moment.grad, src.time_shift.grad, src.half_duration.grad, src.offset.grad
```

At the catalogue's values the record is the `CMTSolution`'s to rounding. The position enters
through the source's element and its reference coordinates there, so the gradient is the
derivative inside the element that holds the point; across an element face the load changes
basis functions, which no derivative sees. With `impl='eager'` each entry of the source's
load is a source of its own, and the adjoint field at those nodes reaches the moment and the
position; with `impl='c'` the backward returns the gradient of the load patterns, one more
pass over the nodes a step and only when a source asks for it. Both run on one device.
`impl='c'` runs one time function for all the sources, so with several it refuses a gradient
of their time shifts or half durations. On the coarse Earth of the tests the eager gradients
match central differences to 1e-6 and the CUDA ones match eager's to 1e-4.
[The notebook](../notebooks/sem/114_sem_global_source_gradient.ipynb) recovers a perturbed CMT
(moment, origin time and position) from twelve records by gradient descent.

SPECFEM3D_GLOBE computes the same derivatives in a run of its own (`SIMULATION_TYPE = 2`,
written to `OUTPUT_FILES/src_frechet.*`). On its NEX = 32 mesh, isotropic PREM, 20 minutes,
the 1994 Bolivia earthquake with a 30 s half duration, for `χ = ½ Σ ∫ s(t)² dt` (the adjoint
sources are the records themselves) of (A) the vertical record at IU.HRV and (B) the three
components at IU.HRV, IU.ANMO, IU.KONO and IU.CASY, against `impl='c'`:

| Derivative | SPECFEM / ours, A | SPECFEM / ours, B |
| --- | --- | --- |
| moment tensor, six components (global frame) | 0.9989 – 1.0000 | 0.9996 – 1.0010 |
| position, three components (global frame) | 0.996 – 1.004 | 1.001 – 1.007 |
| time shift | 0.987 | 1.0001 |
| half duration | 0.9993 | 1.0007 |

Two conventions to mind when reading `src_frechet`. Its half-duration line is the derivative
with respect to the Gaussian width, `half_duration / 1.628`. And its moment and position
lines agree with ours as tensors and vectors in the global frame, but not line by line as
derivatives with respect to `Mrr … Mtp` and North, East, depth: `save_kernels` takes the
global quantities to the source's frame with the transpose of the rotation that takes the
moment tensor there (`νᵀ G ν` in place of `ν G νᵀ`). The table applies the same rotation to
our gradient. As a check with SPECFEM's forward runs alone, the record of the same CMT with
`Mpp` only gives `∂χ/∂Mpp = ∫ s · s_pp dt / Mpp = −5.2959e-35` (A) and `−1.5382e-33` (B) per
dyne·cm; ours are `−5.2960e-35` and `−1.5382e-33`, the file's third line `+1.2627e-33` and
`+6.7007e-33`. What remains after the rotation is the discretisation: SPECFEM interpolates
the nodes' strains to the source, ours is the derivative of the discrete source term.

### Gradients with respect to everything else

One `backward()` reaches every continuous parameter of the run that is a tensor requiring grad.
What the eager path and `impl='c'` do with each:

| Parameter | How it is given | eager | `impl='c'` |
| --- | --- | --- | --- |
| `rho`, `kappa`, `mu`, TI, the 21 `c_ij` | `GlobeSEM3D.build` | yes | yes |
| shear `Q` | `q_attenuation(q, band)`, `q` a tensor | yes | yes |
| CMT: moment, shift, half duration, position | `CMTParameters` | yes | yes |
| point force: components, position | `ForceParameters` | yes | yes |
| any time function | `simulate(..., time_functions=w)`, `(nt,)` or `(nsrc, nt)` | yes | `(nt,)` |
| station azimuth | `StationParameters(...).azimuth` | yes | yes |
| station position and burial | `StationParameters(...).offset` | yes | refused |
| ocean's water mass | `GlobeOcean(nodes, normal, water)` | yes | yes |
| rotation rate | `rotation=` a 0-d tensor | yes | refused |
| `g(r)` | `gravity=RadialGravity(r, g)` | yes | refused |
| `rho` through `g` as well | `gravity="density"` | yes | refused |
| node positions: a boundary's depth, topography, ellipticity | `mesh.with_nodes(xyz)` | yes | refused |

Bulk `Q` is not in the solver. A `Q` that differs at every node wants
`q_attenuation(q, band, fit="newton")` where it carries no gradient (`torch.no_grad()`).
"Refused" is an error, not a missing gradient. With `devices=`
the model, `Q`, the water and the azimuths have gradients, the others are refused.

```python
from sweep.sem.globe import RadialGravity, StationParameters, radial_derivative

q = model["qmu"][~fluid].clone().requires_grad_()
omega = torch.tensor(7.292115e-5, dtype=torch.float64, requires_grad=True)
g = RadialGravity.prem(requires_grad=True)              # g.g, a tensor of its own
eq = GlobeSEM3D.build(mesh, fluid, rho, kappa, mu, attenuation=q_attenuation(q, band),
                      gravity=g, rotation=omega)
src, sta = CMTParameters(cmt), StationParameters(stations)
rec = simulate(eq, [src], sta, dt=dt, nt=nt)
(0.5 * ((rec.seis - observed) ** 2).sum()).backward()
q.grad, omega.grad, g.g.grad, src.moment.grad, sta.offset.grad, sta.azimuth.grad
```

**Stations.** `offset` is in metres (North, East, up), `azimuth` in degrees clockwise. As for a
source, the position's gradient is the derivative inside the element that holds the station.

**Gravity.** Three choices, which differ in what `rho`'s gradient contains. With `gravity=True`
the gravity terms are SPECFEM's tables, their density included: `rho`'s gradient has the
inertia only. With a `RadialGravity`, `g(r)` is a parameter independent of `rho`, and `rho`'s
gradient adds the explicit `rho g`. With `gravity="density"`, `g` is the integral of the
model's own spherical mean density, and `rho`'s gradient has that too. The perturbation of the
potential is left out in all three (Cowling).

**A radial shift.** Two different things carry the name. For a model that is a function of
position, a network `m(x)`, `m(x - dr * r_hat)` with `dr` a tensor gives the misfit's gradient
with respect to moving the model outward; `∂m/∂r` by itself is a property of the network and
needs no wavefield. For a grid model it is `m - dr * radial_derivative(mesh, m)`: the field moves
inside the elements and its jumps between elements stay where the mesh has them. To move a
jump, move the mesh:

```python
h = torch.zeros((), dtype=torch.float64, requires_grad=True)       # metres, outward
eq = build(mesh.with_nodes(mesh.xyz_global + h * shape))           # shape: (n_global, 3)
```

`shape` is 1 along the radius at the boundary's nodes and falls to 0 at the neighbouring
boundaries. `gravity=True` has no derivative there; use a `RadialGravity`. The symmetry axis of
a TI element is not turned by the displacement: exact for a radial one.

On the coarse Earth of the tests, in float64, each of these agrees with central differences to
1e-6 or better.

## On CUDA

`impl='c'` (`csrc/cuda/equations/sem3d/globe.cu`, `globe_att.cu`, `globe_ti.cu`,
`globe_grav.cu`, `globe_rot.cu`, `globe_ocean.cu`, `globe_record.cu`) runs the time loop on
the GPU in fp32: the solid stiffness of the deformed elastic kernels (with attenuation a
kernel that subtracts the memory variables from the stress and advances them in place, the
three standard linear solids' loads issued together; TI elements add the part of their
`c_ij` beyond the isotropic one, `Δc = c − c_iso`, to the stress within the stiffness
kernel's pass, and its gradient within the imaging kernel's, which autograd takes to all
five moduli -- each kernel has an instantiation for the TI elements and one for the others,
so that only the TI elements pay for the 21 coefficients' registers; gravity adds the `ρ g`
stress and the `ρ (∇g) u` force within the stiffness kernel's pass, and their transpose
within the adjoint's), a fluid kernel with the
`χ ∇ln ρ` term (with gravity the `∇χ · g / vp²` term) and its transpose, and the CMB/ICB
couplings both ways, with gravity's `g u_r`. Rotation adds the Coriolis term to the solid's
kick (one kernel for the three components, since it mixes `v_x` and `v_y`) and a fluid kernel
that adds the memory arrays' term and advances them; their adjoints carry from chunk to chunk,
and the tape keeps each step's fluid force rather than the arrays. The ocean load forms the
acceleration (Coriolis included) and corrects its normal part at the surface nodes before
the kick; its adjoint is the same symmetric correction, with gradients to `M⁻¹` and to
`1/(M + water)`, the tape keeping each step's normal force. Fully anisotropic elements take
the TI elements' path with their isotropic part set to zero, so that `κ` and `μ`, unused
there, get exactly no gradient. The stations are recorded one warp each, the three
components together. The backward is the discrete adjoint of the same steps, checkpointed in
chunks (`checkpoint_chunk=`; the default balances the checkpoints against one chunk's
tape, about `sqrt(nt)` steps elastic; the tape keeps each step's displacement and force, so
the backward does not evaluate the stiffness again for the force); the gradients reach `ρ`,
`κ`, `μ` (solid and fluid,
with attenuation through `μ_U` and the memory variables' rates), `∇ln ρ`, the interface
densities and the source time function. The memory variables are part of the checkpoints,
not of the tape. In SI units the fields of a small source and their adjoints are tiny, and
the strain-times-adjoint-strain products of the gradients underflowed fp32 (the kernels flush
denormals): the driver scales the forward and the adjoint by powers of two (exact for the
linear steps) and scales the gradients back, and the imaging kernels multiply the quadrature
weight `w|J|` (up to 1e16 on the whole Earth) into the strain before the adjoint strain: in
the other order the product alone underflows, and most of a whole Earth's `κ` and `μ`
gradients came out zero. On a small solid-fluid-solid box the records agree with eager fp64 to
3e-5 and the gradients to 1e-4, elastic, with attenuation and with TI; on a coarse whole Earth
(`nex = 4`) with gravity, alone and with attenuation, TI and rotation (at ten times the Earth's
rate), the records agree to 3e-5 and the gradients of every modulus to 1e-4. On SPECFEM's NEX =
32 mesh a step takes 0.72 ms elastic (rotation adds nothing measurable), 0.86 ms with TI,
0.85 ms with gravity and rotation, 1.49 ms with the memory variables and 1.89 ms with all of
them and the ocean; the gradient of a misfit of 30-minute records with respect to `ρ`, `κ` and
`μ` at every node takes 9 s forward and 23 s backward in 18.6 GiB elastic, 16 s and 47 s in
46 GiB with the memory variables (fifteen numbers per GLL node in every checkpoint).

### The gradient's cost: `gradient_every` and `checkpoint_storage`

Two switches of `simulate` and `GlobeProp` trade nothing of the forward run:

- **`gradient_every=S`** samples the gradients' time integrals on the steps `k % S == 0` of the
  adjoint run, each weighted by `S` (SPECFEM3D_GLOBE's `NTSTEP_BETWEEN_COMPUTE_KERNELS`). The
  adjoint fields still step every step; the imaging kernels and the other gradient kernels run
  on the sampled steps only. The integrand has the band of the data squared, so a few samples
  per shortest period lose nothing. `impl='eager'` has the same switch on one device with the
  full tape.
- **`checkpoint_storage="host"`** (`impl='c'`) keeps the checkpoints of the backward's chunks
  in pinned host memory instead of on the GPU: the same checkpoints, copied out once in the
  forward and back once in the backward.

One event on sweep's own NEX = 16 mesh with TI PREM, attenuation, gravity, rotation and
ellipticity, 30 minutes (18918 steps), 40 stations, the gradient of the records' energy with
respect to `ρ`, `κ`, `μ`, `κh`, `μh` and `η` at every node, on an A100:

| | forward | backward | peak GPU memory |
|---|---|---|---|
| `gradient_every=1`, checkpoints on the device | 25.3 s | 73.3 s | 44.2 GiB |
| `gradient_every=8` | 25.2 s | 62.5 s | 44.2 GiB |
| `gradient_every=1`, `checkpoint_storage="host"` | 27.7 s | 73.2 s | 25.4 GiB |
| `gradient_every=8`, `checkpoint_storage="host"` | 27.9 s | 62.5 s | 25.4 GiB |

`gradient_every=8` moves the gradients by 6e-5 (`ρ`), 1e-5 (`κ`) and 1e-6 to 7e-6 (the
others) of their norm, where two runs of the same settings differ by 4e-5, 5e-6 and 1e-6 to
3e-6 (the kernels add with atomics, in an order that changes from run to run). The host
checkpoints leave the gradients within that spread and cost the forward 10 %.

## Speed against SPECFEM

PREM on SPECFEM's NEX = 32 mesh (56 224 elements), 0.19 s steps, 129 stations: time per step of
the time loop, as SPECFEM reports it (for sweep the difference of two runs of different
lengths over the difference of their steps, the median of four processes, two for the
eager rows and for `impl='c'` with TI; the first
`simulate` on a mesh adds about 0.5 s to locate the stations, which the mesh keeps for the
next calls). sweep runs on one A100 80GB
PCIe. SPECFEM3D_GLOBE 8.1 runs on one card of the same model (its six MPI ranks, one per chunk,
sharing it as they are, or at once under CUDA MPS) and
on AMD EPYC 9655 cores, one rank per core. "Full" is TI, memory-variable attenuation, gravity,
rotation and a 3 km ocean; the gradient is the forward and the backward (sweep: a misfit of all
the records with respect to `ρ`, `κ`, `μ` at every node, checkpointed; SPECFEM: its kernel run,
forward with `SAVE_FORWARD`, then `SIMULATION_TYPE = 3`).

| | Elastic | Full | Gradient, elastic | Gradient, full |
| --- | --- | --- | --- | --- |
| sweep `impl='c'`, fp32 | 0.72 ms | 1.89 ms | 3.16 ms | 7.89 ms |
| sweep eager, fp32 (compiled, the default) | 1.19 ms | 3.13 ms | 4.57 ms | 12.2 ms |
| sweep eager, fp64 (compiled, the default) | 2.22 ms | 5.86 ms | 11.0 ms | 25.8 ms |
| SPECFEM, one GPU under MPS, fp32 | 0.97 ms | 2.10 ms | 3.59 ms | |
| SPECFEM, one GPU, ranks taking turns, fp32 | 4.40 ms | 5.64 ms | 14.5 ms | |
| SPECFEM, 96 cores (one node), fp32 | 2.18 ms | | | |
| SPECFEM, 96 cores (one node), fp64 | 3.69 ms | | | |
| SPECFEM, 24 cores, fp32 | 9.64 ms | | | |
| SPECFEM, six cores, fp32 | 40.3 ms | 72.1 ms | 117 ms | |
| SPECFEM, six cores, fp64 | 45.5 ms | 95.2 ms | 181 ms | |

SPECFEM gets its speed on one card from MPS: each rank's kernels cover a sixth of the mesh and
do not fill the card (elastic, their times add up to 1.46 ms a step), and MPS runs the six at
once; without it they take turns. `impl='c'` runs each kernel on the whole mesh, and the card
is idle for 1 to 3% of its time loop. Elastic, `impl='c'` is then 35% faster than SPECFEM
under MPS, and with the full physics 11% faster. Over the elastic step,
gravity adds 0.14 ms here and 0.12 ms to SPECFEM's kernels (both compute it within the
stiffness's pass over the elements), TI 0.12 ms and 0.14 ms (both read the 21 coefficients
of a TI element's nodes within that pass; here the TI elements run in an instantiation of
the kernel of their own, so that the others keep the lean kernel's registers -- in one kernel
with a branch every element paid for them, and in a kernel of its own, which gathered,
differentiated and scattered again, TI added 0.21 ms), memory-variable attenuation 0.78 ms
and 0.88 ms. The gradient is 14% faster: both evaluate
the stiffness three times a step, `impl='c'` the forward, the forward again from the
checkpoints (whose tape keeps the force) and the adjoint, SPECFEM the forward, the forward
field run back in time next to the adjoint, and the adjoint; running back is exact only
without attenuation (with it, SPECFEM's `UNDO_ATTENUATION` recomputes from checkpoints too;
not timed here). Against the CPU, `impl='c'` on one card is three times faster than SPECFEM on
a whole 96-core node in single precision, thirteen times faster than on 24 cores.

On SPECFEM's NEX = 64 mesh of `1D_transversely_isotropic_prem_onecrust` the TI elements are 43%
of the solid ones (200 576 elements; SPECFEM makes every element above 220 km TI, the crust
included: 79 872 of 184 064). With every term -- memory-variable attenuation, gravity,
rotation, ellipticity, ETOPO4 topography and the ocean load, all from SPECFEM's own arrays --
0.17 s steps, 285 stations, on one A100 80GB PCIe: SPECFEM under MPS 6.85 ms a step, `impl='c'`
6.72 ms (7.19 ms with the TI elements in a kernel of their own), eager fp32 11.1 ms; the
records of `impl='c'` agree with SPECFEM's to 1.8e-4 (the median over the stations, both in
fp32). The attenuation kernel takes 2.79 ms of the step over the isotropic elements and 2.72 ms
over the TI ones, whose 21 coefficients add a quarter to an element's time.

`simulate(impl='eager')` compiles the step with `torch.compile` by default, as `PropSEM` does
(`eager_options=`, an `EagerOptions`; 20 to 25 s at the first call on a mesh, 40 to 85 s with
a gradient, cached on disk; `EagerOptions(use_compile=False)` runs it as it is, about 18 ms a
step in fp32 elastic). In fp32 the compiled step takes 1.6 times as long as `impl='c'`, elastic
and with the full physics, and its gradient 1.4 and 1.5 times; fp64 about twice fp32, 1.7
times faster than SPECFEM's fp64 run on a whole 96-core node (elastic). What is left is mostly
what a code generator without shared memory costs: `impl='c'` keeps an element's work on chip,
where the compiled step writes the nine fluxes of the stress to memory between the kernel that
gathers and differentiates the displacement and the one that takes the divergence and scatters
it, 72 bytes per GLL point more than the 76 `impl='c'` moves, and the two kernels run near the
card's bandwidth (0.47 and 0.42 ms of the 1.19 ms elastic step). How the step is written
decides how far from that Inductor's kernels are:

- The gathers and the scatter are `aten._unsafe_index` and `_unsafe_index_put` on an int32
  copy of `ibool`, and the GLL derivative matrix enters the multiply-adds as constants chosen
  on the GLL index. Inductor checked the bounds of every indirect load (fifteen per point and
  field) and loaded a row of `D` per point and term, which held the fused stiffness kernel at
  207 registers a thread and one block per multiprocessor; it now holds 128, and runs in
  0.47 ms instead of 0.98. In fp64 all three reference derivatives now fit as multiply-adds,
  where the one along the contiguous axis had to be a GEMM that wrote the gathered field to
  memory (fp64 elastic step 3.5 -> 2.2 ms).
- In fp32 the derivative of a contraction is the contraction with `Dᵀ`
  (`solver._GLLContract`, a derivative rule of the operator, the same for every equation,
  not an adjoint of the physics), so the backward contracts with the multiply-adds the
  forward uses. Autograd's own derivative of the multiply-adds sums broadcast products back
  over the axis in kernels of their own, and needed the derivative along ξ as a GEMM to keep
  its fused kernel from spilling (fp32 elastic gradient 7.1 -> 4.6 ms). In fp64 the
  transposed contractions' kernels spill (two registers a value: 11 -> 33 ms), so fp64 keeps
  autograd's derivative with the GEMM along ξ, there only where a gradient flows.
- The TI elements' 21 `c_ij` are 21 tensors: a row selected from one stacked tensor took a
  `select_backward` of all 21 rows each, which Inductor wrote as one kernel over 21 times the
  TI nodes (2.4 ms of an fp32 full gradient step). `λ + 2μ`, `λ` and the memory variables'
  `c_l` are formed from `κ` and `μ` in the step, so the checkpointed backward adds fewer
  per-step gradients up. With the points above, the full gradient went from 18.2 to 12.2 ms
  in fp32 and from 61.7 to 25.8 ms in fp64.
- The metric's nine terms are arrays of their own, not strided views of `inv_J` (3 to 8% on
  the elastic step).

The gravity's `ρHs`, a product of node values, is assembled as `Σ_e w|J|` times `ρHs` rather
than element by element, which keeps the divergence's kernel under the register limit; each
memory variable is a state field of its own, so its update joins a kernel that reads them
anyway; `simulate`'s sources are loads on their elements' nodes that the step adds to its
force (`NodeLoad`), not three whole arrays scaled by the wavelet each step. Over the elastic
step the memory variables add 1.3 ms (`impl='c'` 0.78: twenty fields read and written each
step), TI 0.7 ms and gravity with rotation 0.2 ms; with the full physics Inductor writes the
strain out between the stress's kernel and the memory variables' update. `impl='c'` held
3.3 GiB forward and 9.4 GiB for a 2000-step gradient; the compiled eager gradient
checkpointed every 20 steps held 9.7 GiB (fp32 elastic) to 62 GiB (fp64 full physics) for
420 steps, and without checkpoints keeps its tape per step (fp64 0.40 GiB elastic, 1.08 GiB
with the full physics, 0.93 before the changes above), so the gradients of long eager runs need
`checkpoint_chunk`; in fp64 the full physics' 600-s gradient fits one card at no chunk length.
The CPU runs shared their nodes with other jobs.

## On a Mac

The whole Earth runs on an Apple GPU (MPS) and on the CPU with `impl="eager"`; `impl="c"` needs
CUDA. MPS has no float64, so the mesh is built in float32:

```python
mesh, region = cubed_sphere_mesh(24, dtype=torch.float32, device="mps")
```

The forward step is compiled by default there too. Milliseconds a step on an M3 Max (torch 2.11),
`nex = 8` without doublings (7808 elements), fp32:

| | elastic | attenuation | TI | gravity | rotation | ocean load | all of them |
|---|---|---|---|---|---|---|---|
| uncompiled | 8.4 | 11.0 | 19.6 | 9.3 | 8.4 | 8.4 | 23.5 |
| compiled | 3.9 | 5.7 | 4.1 | 4.1 | 3.8 | 3.9 | 5.5 |

At `nex = 24` (148 608 elements) the elastic step takes 64 to 68 ms on the GPU and 280 ms on the CPU
in fp32, 324 ms on the CPU in fp64 (compiled; uncompiled 164 ms on the GPU, 489 ms on the CPU in
fp64): 30 minutes of record are about 22 minutes of computing on the GPU, in 8.5 GB of memory.

- **Accuracy.** At `nex = 4`, 700 steps of a real-size event, fp32 on MPS is 7e-6 from the CPU's
  fp64 in the record and 2e-5 to 5e-5 in the gradients, as far as the CPU's own fp32 is.
- **Gradients.** The tape of every step stays in memory without `checkpoint_chunk`: 54 MB a step
  at `nex = 8` in fp64. Pass `checkpoint_chunk` (about the square root of `nt`). The gradient with
  TI elements, and in some runs the elastic one, is computed uncompiled: Inductor (torch 2.11) fails
  on the backward with an assertion of its own, sweep warns and gives the same result, slower.
