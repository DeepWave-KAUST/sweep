# Changelog

All notable changes to SWEEP are documented in this file.

The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **The whole-Earth solver's other parameters are differentiable** (`sweep.sem.globe`), all from
  one `backward()`: shear `Q` (`q_attenuation` of a tensor), a point force (`ForceParameters`),
  any time function (`simulate(..., time_functions=)`), the stations' positions and azimuths
  (`StationParameters`), the rotation rate (a 0-d tensor), `g(r)` as a parameter of its own
  (`gravity=RadialGravity(r, g)`) or integrated from the model's density
  (`gravity="density"`), and the positions of the mesh's nodes (`HexMesh.with_nodes`), so a
  boundary's depth, a topography or an ellipticity. `radial_derivative` gives the misfit's
  gradient with respect to a radial shift of a grid model. The eager gradients match central
  differences to 1e-6. `impl='c'` has those of `Q`, the force, the time function, the azimuths
  and the ocean's water, and refuses the others. Before, `Q` and the rotation rate dropped their
  gradient without an error, and so did `checkpoint_chunk=` for stations' weights.
- **Differentiable CMT source parameters** (`sweep.sem.globe`): `CMTParameters(cmt)` makes the
  moment tensor, the time shift, the half duration and a north/east/up offset of a CMT
  autograd leaves, and `simulate` / `GlobeProp` take it in place of the `CMTSolution`: one
  `backward()` then gives the source's gradients together with the model's, with
  `impl='eager'` and `impl='c'`, on one device. Eager runs one source per entry of the
  source's load, so the adjoint field at the source's nodes reaches the moment and the
  position; the CUDA backward returns the gradient of the load patterns (one more pass over
  the nodes a step, only when asked for). At the reference values the record is the
  `CMTSolution`'s to rounding; the eager gradients match central differences to 1e-6, and the
  CUDA ones match eager's to 1e-4. `impl='c'` runs one time function, so with several sources
  it refuses a gradient of their time shifts or half durations. Notebook
  `114_sem_global_source_gradient`: a perturbed CMT (moment, origin time, position) recovered
  from twelve records in 30 iterations. Against SPECFEM3D_GLOBE's source derivatives
  (`SIMULATION_TYPE = 2`) on its NEX = 32 mesh the gradients agree to a few parts in a
  thousand (see the guide for the frame of its `src_frechet` lines).
- **`GlobeProp`, the whole-Earth solver built once** (`sweep.sem.globe`):
  `prop = GlobeProp(eq, dt=, impl=)` then `prop(cmts, stations, nt=)` per run, with the
  stations' elements and weights and the sources' loads kept between calls, and `eq=` for
  another model on the same mesh. `impl=None` takes the CUDA kernels for an fp32 equation on
  CUDA, eager otherwise. `simulate` is one call of it and is unchanged.
- **A SPECFEM3D_GLOBE run directory as it is** (`sweep.sem.globe`):
  `case = read_specfem_globe(run_dir)` reads a run's Par_file, source, stations and the time
  axis of its seismograms, and refuses (`SpecfemUnsupported`) a Par_file sweep would not run
  as SPECFEM does: a parameter that must keep its default set to another (`USE_LDDRK`,
  absorbing boundaries, a movie run, ...) or one it does not know. `run = case.to_sweep()`
  reads the mesh and the model and builds the equation with what the Par_file switches on
  (attenuation, transverse isotropy or full anisotropy, gravity, rotation, the ocean load,
  ellipticity, topography); `run.simulate(impl=)` runs it, `run.propagator()` gives its
  `GlobeProp`, and `run.specfem_seismograms()` SPECFEM's seismograms on the same samples.
  `conventions="specfem"` (the default) takes SPECFEM's side where the two codes choose
  differently, `"sweep"` sweep's own; `model="prem"` evaluates PREM instead of reading the
  stored values. `test/sem/specfem_compare/run_compare_globe.py RUN_DIR OUT.npz` is the
  script behind the user guide's comparison tables, built on it. `read_par_file`,
  `read_solver_output`, `read_attenuation_bin` and `SpecfemMesh` are now exported from
  `sweep.sem.globe`, and the user guide's "From a SPECFEM3D_GLOBE run" says where each
  Par_file switch goes.
- **`sweep.sem.globe.simulate(gradient_every=S)`** (`impl='c'`, one device or decomposed):
  the gradients' time integrals -- every parameter's but the source time function's -- are
  sampled every `S` steps of the adjoint run (the steps `k % S == 0` of the whole run, each
  weighted by `S`; SPECFEM3D_GLOBE's `NTSTEP_BETWEEN_COMPUTE_KERNELS`). The adjoint fields
  still step every step; the imaging kernels, the force read from the tape for the mass
  gradient and the other gradient kernels run on the sampled steps only. The integrand has the
  band of the data squared, so a few samples per shortest period lose nothing. `S = 1` (the
  default) is the previous adjoint to the bit. `run_dd(gradient_every=)`,
  `run_dd_ranks(gradient_every=)`, `run_globe_c(grad_every=)` and `GlobeCParts(grad_every=)`
  take it too, and `GlobeProp(gradient_every=)`. `impl='eager'` has the same switch on one device with the full tape
  (`SEMPropagator.forward(gradient_every=)`, any SEM equation): the sampled steps read the
  model through tensors carrying its value and `S` times its gradient, the other steps
  through detached ones, so the forward is unchanged to the bit and autograd sums the same
  sampled integral; checkpointed, boundary-saved and decomposed eager runs refuse `S > 1`.
- **Monochromatic CMT sources and given source elements** (`sweep.sem.globe`):
  `read_cmtsolution(path, monochromatic=True)` reads SPECFEM's `USE_MONOCHROMATIC_CMT_SOURCE`
  (the half duration a period, a sine tapered in over the first 200 s, the run from `t = 0`);
  `simulate(sources_located=)` puts each source in a given element -- a source on a layer
  boundary (PREM's 15 km one) belongs to either side, and the side's moduli set its radiation
  (10 % in surface-wave amplitude for a 15 km source on SPECFEM's NEX32 mesh, where SPECFEM keeps
  the lower element of the nearest GLL node and extrapolates; sweep's own locator takes the
  element that holds the point).
- **The 410/650 km topography of the s362ani family on sweep's own whole-Earth mesh**
  (`sweep.sem.globe`): `EarthShape(internal_topography=InternalTopography.transition_zone(subtopo))`
  moves the 400 and 670 km element faces of `cubed_sphere_mesh` by a model's `topo410` /
  `topo650` as SPECFEM3D_GLOBE's `add_topography_410_650` does (linearly in the radius between
  220 and 771 km, read at the geographic colatitude; `subtopo` is the model's own
  `model_s362ani_subtopo`, km and positive down -- the evaluator stays outside sweep),
  `InternalTopography.from_interfaces` any interfaces. The models are still read at the
  spherical radii (`labels['r_ref']`), so their discontinuities move with the faces; the
  surface topography and the ellipticity come after, in SPECFEM's order. On a mesh with no
  internal topography nothing changes, to the bit. Against SPECFEM's NEX = 64 synthetics of
  `s362ani_prem_crust1.0` (S362ANI's own topography: 410 km 10 km deeper and 650 km 18 km
  shallower than PREM's 400 and 670 on average), whose S waves sem.globe's flat 400/670
  mesh had lagging by 1-2 s, see the user guide's whole-Earth section.
- **The Moho of a 3-D crust model on sweep's own whole-Earth mesh** (`sweep.sem.globe`):
  `EarthShape(moho=MohoStretching(depth))` stretches the crust and upper-mantle elements as
  SPECFEM3D_GLOBE's `moho_stretching_honor_crust` does (`depth(lat, lon)` the model's smoothed
  Moho in metres, clamped to 5-90 km; a Moho deeper than the mesh's Moho face takes the face,
  one shallower than 15 km the 15 km radius, linearly in the radius to the surface and 220 km;
  `middle_crust=None` leaves shallow Mohos alone). As in SPECFEM the 27 anchors move and the
  other GLL nodes follow by the Q2 map, the models are read after this stretch and before the
  others (`labels['r_ref']`), and the elements carry SPECFEM's `elem_in_crust` /
  `elem_in_mantle` flags (`labels`). Unlike SPECFEM it applies without the topography as well.
  A mesh without it is unchanged, to the bit.
- **SPECFEM's crust element faces on sweep's own whole-Earth mesh** (`sweep.sem.globe`):
  `cubed_sphere_mesh(..., honor_moho=False)` takes layers without PREM's Moho and 80 km faces,
  as SPECFEM3D_GLOBE meshes its models with a 3-D crust: `SPECFEM_RMOHO_FICTITIOUS` (35 km),
  `SPECFEM_R80_FICTITIOUS` (120 km) and `specfem_crust_faces(ner)` (the split of the crust
  into layers thickening downwards that its mesher makes; `SPECFEM_RMIDDLE_CRUST_FICTITIOUS`, 14.9975 km, for its two crust layers,
  which is also the `middle_crust` of its Moho stretching). Every mesh now carries each
  element's layer bounds (`labels['layer_bounds']`, before any stretching) for evaluating a
  model inside the mesh layers as SPECFEM does, and `labels['honors_moho']`. Without the flag a
  layer list missing those faces is refused; meshes with them are unchanged, to the bit.
- **`sweep.sem.globe.simulate(checkpoint_storage="host")`** (`impl='c'`, one device or
  decomposed; `GlobeProp(checkpoint_storage=)` too): the checkpoints of the backward's chunks
  are kept in pinned host memory, sent on a side stream in the forward and prefetched in the
  backward. The same checkpoints; on a NEX = 16 Earth with attenuation and a 30-minute record
  the peak GPU memory of a gradient goes from 44.2 to 25.4 GiB, the backward takes the same
  time and the forward 10 % more.
- **Source illumination of the whole Earth** (`sweep.sem.globe`): `simulate(...,
  illumination=True)` (or a `GlobeIllumination` summed over several calls; a `GlobeProp` call
  takes it too) accumulates Shin et
  al. (2001)'s pseudo-Hessian diagonal `S = Σ_t |ü|²` as the forward steps -- eager, `impl='c'`
  and decomposed over devices or ranks alike -- and `record.illumination` holds it on the nodes
  of the mesh the equation was built on, `(n,)` float64 (the outer core's nodes zero). On CUDA
  the kick of each update variant (plain, Coriolis, ocean load) runs as its copy in
  `globe_illum.cu` with `|a^n|²` added in double, so the records and the gradients are the ones
  without it to the bit and nothing extra runs when it is off (`Sem3dGlobeForwardInput.illum`,
  empty = off). The 2-D `IlluminationSink` takes kick-drift forms (`u_x` with a `v_x`): the
  half-step velocity's difference over the step is the acceleration.
- **Whole-Earth snapshots** (`simulate(snapshot_times=..., snapshot_field=...)`): the
  displacement or velocity of the whole Earth after the given steps at the nodes of the mesh,
  the outer core's from its potential (`GlobeSEM3D.whole_earth`: `∇χ + χ∇ln ρ`, the
  `w|J|`-weighted mean at shared nodes); eager, one device. They used to be the solid's
  displacement alone. `SEMPropagator` takes its snapshots through `_snapshot`, which a
  subclass may override (the other equations' snapshots are unchanged). Notebook
  `113_sem_global_cutaway_movie`: the 1994 Bolivia earthquake through PREM as a cut-away
  movie.
- **Whole-Earth SEM, `sweep.sem.globe`**: the solid crust, mantle and inner core
  in displacement and the fluid outer core in SPECFEM3D_GLOBE's potential
  (`u = ∇χ + χ∇ln ρ`, `p = −ρχ̈`), coupled across the CMB and the ICB, on an
  unstructured hex mesh. `cubed_sphere_mesh` (six chunks around a central cube,
  PREM's discontinuities as element boundaries; `doubling=SPECFEM_DOUBLINGS` halves the
  lateral resolution three times on the way down, as SPECFEM),
  `read_specfem_mesh` (SPECFEM3D_GLOBE's `DATABASES_MPI`, all slices and regions
  merged), `prem_on_mesh`, `GlobeSEM3D` and `simulate` (CMTSOLUTION sources to
  North/East/up seismograms at STATIONS, SPECFEM's time axis), eager and CUDA
  (`impl='c'`, fp32, a checkpointed discrete adjoint), differentiable in `ρ`,
  `κ`, `μ` at every GLL node. On SPECFEM3D_GLOBE's own NEX = 32 mesh with its
  conventions the 30-minute records of 129 stations agree with its
  double-precision run to 3e-12; the CUDA step takes 1 ms there. Any 3-D model
  enters as values on the GLL nodes. `simulate(impl='eager')` compiles its step
  with `torch.compile` by default, as `PropSEM` (`eager_options=`;
  `EagerOptions(use_compile=False)` runs it uncompiled). Notebook
  `105_sem_global_prem`, user guide "Whole Earth".
- **Faster whole-Earth steps on CUDA** (`impl='c'`): gravity computed within the
  stiffness kernel's pass (a kernel of its own had cost as much as the stiffness), the
  three standard linear solids' memory variables loaded together (the adjoint of the
  attenuation 2.8 times faster), the stations recorded one warp each, the checkpoint tape
  keeping each step's force (one stiffness evaluation less per backward step), and the
  stations' locations kept on the mesh (0.5 s less on every later `simulate`). On
  SPECFEM's NEX = 32 mesh a step went from 0.78 to 0.73 ms elastic and from 2.42 to
  1.94 ms with the full 1-D physics, a gradient step from 3.64 to 3.17 ms elastic and from
  12.6 to 8.4 ms with the full physics; the elastic gradient keeps the force on its tape
  (30 minutes: 18.6 GiB, was 14.5 GiB). The TI (and fully anisotropic) elements' `Δc : ε`
  and its gradient are now part of the stiffness and imaging kernels' pass, in an
  instantiation of each kernel that runs the TI elements alone (the driver passes the other
  elements after the TI list), instead of kernels of their own that gathered, differentiated
  and scattered again: on SPECFEM's NEX = 64 one-crust mesh with every term (43% of the
  solid elements TI) a step went from 7.19 to 6.72 ms (SPECFEM under MPS on the same card:
  6.85 ms), on the NEX = 32 PREM mesh from 1.95 to 1.89 ms and a full-physics gradient step
  from 8.16 to 7.89 ms.
- **Faster compiled eager whole-Earth step in fp64** (`impl='eager'`). Compiled, the
  step's derivatives of the gathered displacement, the metric and the stress were one fused
  kernel that in fp64 needed more registers than a thread has and spilled (18 of the 20 ms
  of an elastic step on an A100); the derivative along the contiguous axis is now a GEMM in
  fp64, whose input makes Inductor write the gathered field once. The gravity's `ρHs`, a
  product of node values, is assembled as `Σ_e w|J|` times `ρHs` instead of element by
  element, which had pushed the divergence's kernel over the same limit. On SPECFEM's
  NEX = 32 mesh an fp64 step went from 19.9 to 3.8 ms elastic and from 44.9 to 9.2 ms with
  the full 1-D physics, an elastic fp64 gradient step from 46 to 13.6 ms; fp32 keeps its speed.
- **Faster compiled eager whole-Earth step with memory variables** (`impl='eager'`):
  each attenuation memory variable is a state field of its own
  (`GlobeSEM3D.init_state`: `5 L` fields `R_lj` and the five strain components, no
  longer two `(L, 5, ...)`/`(5, ...)` arrays), so their update joins the stress's kernel,
  which reads them anyway, instead of reading them all again; `simulate`'s sources are
  `NodeLoad`s on their elements' nodes that the step adds to its force, instead of three
  whole arrays scaled by the wavelet every step; and the CMB/ICB pressure goes into the
  force's buffer. On SPECFEM's NEX = 32 mesh an fp32 step went from 3.6 to 2.3 ms with
  the memory variables, from 4.6 to 3.5 ms with the full 1-D physics and from 2.0 to
  1.9 ms elastic; fp64 from 7.3 to 4.9, 9.2 to 7.6 and 3.8 to 3.6 ms. Without checkpoints
  the full physics' fp64 gradient keeps 0.93 GiB a step on its tape (was 0.68 GiB).
- **Mesh doubling of the whole-Earth mesh** (`cubed_sphere_mesh(nex, doubling=...)`):
  the element layer under each given radius is a conforming 2:1 transition, 28
  hexahedra per 2 x 2 coarse cells (`doubling_template`) whose four side faces
  carry one symmetric pattern, so the six chunks meet at their edges whatever their
  orientation. With `SPECFEM_DOUBLINGS` (under the Moho, 1650 km and 3860 km deep)
  `nex = 32` has 38 560 elements instead of 327 680; against SPECFEM at `NEX = 64`
  the records converge (median relative L2 below 150 s: 4.3e-3 at `nex = 32`, where
  SPECFEM's own `NEX = 32` is at 5.9e-3; 1.3e-4 at `nex = 64`).
- **Shear attenuation of the whole Earth** (`sweep.sem.globe.attenuation`):
  SPECFEM3D_GLOBE's three standard linear solids per GLL node, eager and CUDA
  (memory variables in the stress and their discrete adjoint, checkpointed).
  `q_attenuation` fits `Q_mu` over the band by least squares (SPECFEM fits by a
  simplex search; the two `Q(ω)` agree within 0.4 %), `specfem_period_band(nex)` gives its band, `memory=False` is its
  `PARTIAL_PHYS_DISPERSION_ONLY`, `specfem_attenuation` reads a run's files. On
  SPECFEM's NEX = 32 mesh with its relaxation times the 30-minute records agree with its
  double-precision run to 2e-10 with and without the memory variables. Notebook
  `106_sem_global_attenuation`.
- **Transverse isotropy of the whole Earth** (`sweep.sem.globe.anisotropy`):
  SPECFEM3D_GLOBE's radial-axis TI (the 21 `c_ij` of the Love parameters rotated
  to each node's radial frame), eager and CUDA, with attenuation too,
  differentiable in `kappa`, `mu`, `kappah`, `muh` and `eta`. `prem_ti_on_mesh`
  (PREM's TI upper mantle), `specfem_transverse` (a run's own arrays). On
  SPECFEM's NEX = 32 mesh the 30-minute records agree with its double-precision
  run to 2e-12, with attenuation to 2e-10. Notebook
  `107_sem_global_transverse_isotropy`.
- **Gravity of the whole Earth** (`sweep.sem.globe.gravity`): SPECFEM3D_GLOBE's
  `GRAVITY` (Cowling: the background field of PREM's density acts on the solid,
  the outer core and the CMB/ICB coupling; the potential's perturbation is
  neglected), `g(r)` the exact integral of PREM's density polynomials, eager and CUDA, with attenuation and
  TI too. `GlobeSEM3D.build(..., gravity=True)`, `gravity_tables()`. On
  SPECFEM's NEX = 32 mesh the 30-minute records agree with its double-precision
  run to 4e-4, the accuracy of SPECFEM's own `g(r)` (the integral of a spline through 640
  samples of the density, up to 1.8e-3 off). Notebook `108_sem_global_gravity`.
- **Rotation of the whole Earth**: SPECFEM3D_GLOBE's `ROTATION`, the Coriolis
  term in the solid (from the half-step velocity) and the outer core's memory
  arrays, eager and CUDA (its discrete adjoint too), with gravity, attenuation
  and TI. `GlobeSEM3D.build(..., rotation=True)` (`Ω = 2π / 24 h`, or a rate in
  rad/s). On SPECFEM's NEX = 32 mesh the 30-minute records agree with its
  double-precision run to 1.2e-12, with gravity to 4e-4. Notebook
  `109_sem_global_rotation`.
- **Ellipticity, topography and the ocean load of the whole Earth**
  (`sweep.sem.globe.shape`, `sweep.sem.globe.ocean`): `EarthShape(ellipticity=,
  topography=)` (`ε(r)` of PREM's density by Radau's approximation to Clairaut's
  equation; SPECFEM's ETOPO grid read by `read_topography`) stretches `cubed_sphere_mesh(..., shape=)` as SPECFEM's mesher
  and places sources and stations on it; `ocean_load(mesh, topo)` is its `OCEANS`
  (eager and CUDA, with its adjoint). `specfem_shape` / `specfem_ocean_load` read a
  run's. On SPECFEM's NEX = 32 mesh the 30-minute records agree with its
  double-precision run to 1.4e-12 with the ocean load and to 7e-5 with ellipticity
  (SPECFEM's own `ε(r)` is 8e-4 off at the surface, and on its mesh sweep's stations and
  sources sit up to 11 m in radius from its own).
- **Full anisotropy of the whole Earth**: `GlobeSEM3D.build(..., anisotropy=)` takes
  21 `c_ij` per GLL node (SPECFEM's `ANISOTROPIC_3D_MANTLE`; on the inner core its
  hexagonal `ANISOTROPIC_INNER_CORE`), with SPECFEM's attenuation shifts of the
  tensor, eager and CUDA, differentiable in the `c_ij`. `read_specfem_mesh` reads a
  run's TI arrays or `c_ij` by what its databases hold, so SPECFEM's 3-D models
  (with 3-D Q) run on its mesh as they are.
- **Point forces of the whole Earth**: `simulate` takes `ForceSolution` sources
  (`read_forcesolution`, SPECFEM's FORCESOLUTION) with its five force time
  functions and start times; on SPECFEM's NEX = 32 mesh they agree with its run to
  2e-12. The whole-Earth gradients (`impl='c'`) agree with SPECFEM3D_GLOBE's
  adjoint kernels (`K_μ`, `K_κ`, `K_ρ`) to 1e-4 and better on its mesh.
- **The whole Earth on several GPUs**: `simulate(..., devices=[...])` cuts the Earth into
  lateral column parts (`sweep.sem.globe.dd`), one per device, from one process (for
  memory), and `devices="dist"` runs one part per `torchrun` process with NCCL point-to-point
  sums of the shared nodes (for speed); eager and CUDA, records and gradients as on one
  device (eager to fp64 rounding, CUDA within its own run-to-run spread), every rank getting
  the whole record and the whole gradient. The CUDA time loop runs its steps and its adjoint
  steps in phases (`dd_phase` of the globe input structs) so that the shares are summed
  between them. On four A100s the full physics at NEX = 32 runs 3 times faster than on one
  (eager fp64; `impl='c'` with the overlap below), an elastic step 2 (forward) to 2.4
  (gradient) times with the overlap. Against SPECFEM on its NEX = 64 mesh with every 1-D
  term, eager fp64 on four cards agrees to 3.8e-14 in median, as on one.
- **The whole Earth on several GPUs overlaps its sums with the work on the inner
  elements** (`impl='c'`, `devices="dist"`), as SPECFEM does: every part's elements are
  reordered outer first (those with a node another part holds), a phase stops once the outer
  elements have made a sum's shares complete, and the shares travel while the inner elements'
  phase runs (the inner solid elements split between the step's two sums), in the step and in
  its adjoint step (`dd_phase` 1-6 of the globe input structs, with the element ranges
  `dd_e_outer`, `dd_f_outer`, `dd_ti_outer`, `dd_e_split`, `dd_ti_split`). The messages are
  NCCL's own point-to-point calls, made directly (`sweep.sem.globe.nccl`, the library torch
  loaded) on a stream of the highest priority, with the gathers and the adds on it too: a
  `torch.distributed` call costs 60-100 µs of CPU, a small part's whole step, and at the
  default priority the messages waited for the inner kernels' blocks. NEX 32 elastic on A100
  PCIe cards, each rank pinned to its card's NUMA node, ms per step on 1 / 2 / 4 cards: forward
  0.73 / 0.43 / 0.37 (was 0.73 / 0.50-0.65 / 0.79), gradient 3.1 / 1.8 / 1.3 (was 3.2 / 2.4 /
  2.9). Records and gradients agree with one card as one card agrees with itself.
- **The eager whole Earth on several GPUs replays its steps as CUDA graphs** (`impl='eager'`,
  `devices="dist"` on CUDA ranks). A forward without a gradient and a checkpointed gradient
  (`checkpoint_chunk`) capture each rank's chunk of steps once and replay it, as the one-card
  checkpointed rollout does: the forward chunk (the sources read off the wavelet at a step
  counter on the device, the steps with the sums' NCCL messages inside, the stations, the
  checkpoint) and the backward chunk (restore, recompute, `torch.autograd.grad`,
  accumulate). The part is sliced from the whole equation once a call, its tensors that
  carry the gradient swapped for leaves, and one `autograd.grad` through the slicing gives
  the whole equation's gradient (the parts were sliced again every chunk). The sums are
  NCCL's own point-to-point calls made directly (`sweep.sem.globe.nccl`, now fp32 and fp64,
  queued on the step's stream). Launched from Python every step with `torch.distributed`'s
  messages, a NEX 32 part's step had become longer than its GPU work, so more cards made the
  elastic step slower. A100 PCIe, SPECFEM's NEX 32 mesh, fp32, each rank pinned to its card's
  NUMA node, ms per step on 1 / 2 / 4 cards before -> after: elastic forward 1.19 / 1.70 /
  2.03 -> 1.19 / 0.72 / 0.48, elastic gradient 4.54 / 6.11 / 6.69 -> 4.54 / 2.90 / 2.07, full
  physics forward 3.15 / 2.16 / 2.22 -> 3.15 / 1.78 / 1.03, full gradient 12.2 / 11.0 / 9.88
  -> 12.2 / 6.54 / 3.96 (NEX 64 and fp64 in the user guide). Slicing the part once a call
  saves the full-physics gradient about 40 ms a chunk on sweep's NEX 32 mesh; capturing adds
  about 0.1 s to a forward call and 1-2 s to a gradient. Records and gradients agree with one
  card to fp64 rounding (sweep's NEX 16 mesh, full physics, 300 s, two and four ranks: 3e-13
  and 5e-13 per station in median, where one card differs from itself by 2.7e-13). A rank
  that cannot capture its chunks (a host synchronisation in a step) makes every rank run
  them from Python as before, after one warning; `sweep.sem.globe.dd.USE_CUDA_GRAPHS = False`
  turns the graphs off. The full tape (`checkpoint_chunk=None`) still steps from Python.
- **The compiled eager fp32 whole-Earth gradient is 3.6 times faster** (elastic, SPECFEM's
  NEX = 32 mesh, A100: 25.4 -> 7.1 ms a step): the backward of the displacement's gradient
  fused into one kernel that spilled its registers, so the derivative along the contiguous
  axis is a GEMM wherever a gradient flows through it (as in fp64), with TF32 off; the
  forward without a graph keeps its multiply-adds. The full-physics gradients are still
  slower than they should be (5 and 8 times their forward in fp32 and fp64).
- **The compiled eager whole-Earth step is 1.1 to 2.4 times faster** (`impl='eager'`;
  SPECFEM's NEX = 32 mesh on an A100, ms a step before -> after): fp32 elastic 1.88 -> 1.19,
  full physics 3.53 -> 3.13, elastic gradient 7.14 -> 4.57, full gradient 18.2 -> 12.2
  (`impl='c'` 0.72, 1.94, 3.16, 8.20); fp64 3.54 -> 2.22, 7.56 -> 5.86, 12.8 -> 11.0,
  61.7 -> 25.8. The gathers and the scatter skip Inductor's bounds check on every indirect
  load (`aten._unsafe_index` on an int32 copy of `ibool`) and the GLL derivative matrix
  enters the kernels as constants, which takes the fused stiffness kernel from 207 to 128
  registers a thread (0.98 -> 0.47 ms) and lets fp64 take all three reference derivatives
  as multiply-adds without a graph; in fp32 the derivative of a GLL contraction is the
  contraction with `Dᵀ` (`_GLLContract`, a derivative rule of the operator), so the backward
  needs no GEMM, while fp64, whose transposed kernels would spill, keeps autograd's
  derivative and the GEMM along ξ where a gradient flows; the TI elements' 21 `c_ij` are
  separate tensors (a row selected from the stacked one cost a `select_backward` of all 21
  rows) and `λ + 2μ`, `λ` and the memory variables' `c_l` are formed from `κ` and `μ` in the
  step, so the checkpointed backward sums fewer per-step gradients; the metric's nine terms
  are contiguous arrays. The checkpointed rollout (`memory=Ckpt`, any SEM equation) samples
  its receivers with `index_select`, whose derivative scatters with atomics where advanced
  indexing's sorted the indices every step. The records and gradients agree with the step
  before to rounding (fp64 1e-15 and 1e-14); the first call compiles 15-25% longer, and the
  full physics' fp64 tape takes 1.08 GiB a step without checkpoints (was 0.93).
- The whole-Earth time loop steps in kick-drift form (`v += Δt ü`, `u += Δt v`),
  eager and CUDA: the same leapfrog in exact arithmetic, but in fp32 the
  two-level form lost the long periods over many steps (a 30-minute run at a
  quarter of SPECFEM's step was off by 0.6 % below 250 s). The CUDA records on
  SPECFEM's mesh moved from 1.7e-4 to 1.0e-5 of SPECFEM's.
- **`sweep.sem.mesh.hexn.HexMesh`**: an unstructured hex mesh of any order
  (connectivity plus node positions, the metric from the GLL nodes, coincident
  nodes merged by a KD-tree, faces matched by their nodes). `SEMPropagator`
  locates and stamps points on it (a moment tensor on a shared face split by
  solid angle) and `FluidSolidInterface3D.detect` finds its fluid-solid faces,
  so the existing displacement-form classes run on it unchanged.
- **Reading SPECFEM3D_GLOBE meshes of 3-D and other reference models** (`sweep.sem.globe`):
  - `reduce_angles(specfem_nudge=True)` reproduces SPECFEM's `reduce`, which moves a point on
    the polar axis or on the prime meridian by 1e-7 rad (0.64 m) before locating it; the
    default leaves the point where it was asked for. On a mesh read from SPECFEM it accounts
    for the differences at stations at longitude 0 and at the north pole (1e-7, and 4e-5 at a
    station 11 km from the source).
  - `specfem_locate` decides a slice-boundary tie by the least extrapolation: among the
    candidates within `tie_m` (1e-6 m) of the closest it takes the one with the smallest
    `max |ξ, η, γ|`. A station two slices reach to rounding (1e-9 m; IU.XMAS, IU.CASY and
    IU.QSPA on the NEX = 64 meshes) falls in either slice by floating point in SPECFEM, and
    the records of the two choices differ by the inter-element jump (1.5e-4 of the record at
    IU.XMAS).
  - Reference models other than PREM: `specfem_interface_rho(MODEL)` gives the outer core's
    CMB/ICB densities of the run's reference model (SEA1D keeps PREM's, 1066A and CCREM have
    their own; a `MODEL` with a crust suffix and `s362ani_prem` follow their base), and
    `GlobeSEM3D.build(interface_radii=)` and `gravity_tables(cmb=, icb=)` take its core
    boundaries (IASP91's CMB at 3482 km, SEA1D's at 3485.7 km), which
    `specfem_interface_radii(MODEL)` gives. With SPECFEM's gravity numerics, a run on its
    1D_iasp91 / 1D_sea99 meshes agrees with it to 1.7e-13 (median relative L2, full 1-D
    physics but topography).
  - `EarthShape(one_crust=...)`, set by `specfem_shape` from the run's `MODEL`
    (`specfem_one_crust`): SPECFEM sets `ONE_CRUST` for every model with a 3-D crust
    (s362ani's family, PREM plus crust2.0, ...), and its PREM density then gives the lower
    crust the upper crust's density in `g(r)`, in its gravity tables and in its ellipticity
    profile. The switch reaches the gravity tables, the ellipticity and
    `specfem_grad_ln_rho`; sweep's own meshes keep two crusts. On SPECFEM's mesh of s362ani
    with crust2.0, with gravity, the records agree with SPECFEM's to 3.5e-7 after 30 minutes
    (median of 127 stations, both in double precision).
  - `read_attenuation_bin` reads a single-precision build's `attenuation.bin`: `tau_e` and
    `Qmu` are in its `CUSTOM_REAL`, `tau_s` and `f_c_source` in double precision in either
    build (`read_specfem_mesh` passes the solver data's precision).
- **sweep's own whole-Earth mesh with one crust element layer, on an elliptical Earth with
  topography and the ocean load** (`sweep.sem.globe`): `cubed_sphere_mesh(..., shape=)` takes
  layers that leave out PREM's 15 km discontinuity -- one crust element layer from the Moho
  up, as SPECFEM meshes models with `ONE_CRUST`. `layer_of_elements(mesh, one_crust=True)`
  lets a crust element span both crust layers; `prem_on_mesh` / `prem_ti_on_mesh` read PREM on
  such a mesh with `one_crust=True`, on a stretched mesh too (from the layers and radii kept
  before the stretching). The stretch puts the anchors of SPECFEM's own NEX = 64 mesh where
  SPECFEM puts them to 0.25 mm, and `ocean_load` gives its water to 6e-8. On one-crust meshes
  of nex 32 to 64 (the doublings 1650 and 3860 km deep) with TI PREM and one crust, against
  SPECFEM3D_GLOBE's NEX = 64 runs with and without ellipticity, topography and the ocean load
  (285 stations, 60 minutes, 150-500 s, the same time step): on ETOPO4 smoothed over 1.5
  degrees the records with the three differ from SPECFEM's as little as without them (2.5e-3
  at nex 48) and the change they make (6 % of the record, 2.4 s rms of time shift) agrees to
  1.7 % (0.05 s); on ETOPO4 itself the two meshes sample its 50-100 km relief differently and
  the change agrees to 4-8 %. The ellipsoid and ETOPO4 lower the stable step by 2.1 % (the
  thinnest crust element 24.4 -> 23.6 km under the deep oceans); a flat shape (zero
  topography, no ellipticity) leaves the mesh, the sources and the stations as they are
  without one, to the bit. `station_receivers` extrapolates a station outside its element up
  to `|xi| <= extrapolate` (1.1, SPECFEM's bound) -- an island station above a coarse mesh's
  own surface.
- A model per shot, `(nshots, *spatial)`, for every finite-difference equation
  except `ViscoElastic` and the Born equations other than `ElasticBorn`, in
  2-D and 3-D, with `impl="c"` and `impl="eager"` (it was 2-D `Acoustic`,
  `Elastic`, `ElasticBorn`, `ViscoAcoustic` and `Biot`). Shot `b` runs in
  `model[b]`: the record equals the single-shot run bit for bit with
  `impl="c"`, and the gradient comes back per shot.
  `hessian_vector_products` batches its directions for these equations too.
- `PropSEM(source_type=[[...], [...], ...])`: a source type per source, for sources of
  different types fired in one run (mode B), each with its row of an `(nsrc, nt)` wavelet; a
  force at an angle is two sources at one point, a moment tensor a stress source per
  component. Eager everywhere but the domain-decomposed driver; `impl="c"` on the 2-D
  displacement kernels (acoustic potential and SH, elastic, fluid-solid; bare or C-PML, any
  `memory`) and on the 3-D acoustic (bare, or C-PML on one GPU), elastic and
  velocity-stress kernels, flat or under a topography, which rebuild each step's source
  pattern from every source's wavelet sample, mostly in the launch that clears the step's
  scratch (no wavelet gradient there). They read the caller's wavelets, 32 steps at a time
  in a buffer of nsrc x 32 values, and keep no copy: changed in place between the forward and
  the backward they are refused. On an A100 a wavelet per source costs what a shared
  one does at a few sources; at 10 000 it costs 2-10 us a step more in each 2-D march,
  forward or reverse (101 x 201 to 401 x 801), and 40-90 us in 3-D (33^3 to 81^3), where a
  point source loads 125 nodes. The shared-wavelet path is unchanged.
- `AcousticPotentialSEM2D`, `ElasticSHSEM2DDeformed`: `equation_options={"cpml_form": ...}`.
  `"element"`, the new default, keeps the C-PML's inner memories at each layer element's GLL
  points, updated from that element's own flux, and takes the layer's divergence in the weak
  form, as SPECFEM2D does; `"nodal"` is the former form. On SPECFEM2D's Tape (2007) SH
  example (12 km elements, a 3-element layer) it reflects 1.8e-3 against an echo-free box
  (nodal 5.5e-3, SPECFEM2D 1.9e-3) and lies within 8.9e-5 of SPECFEM2D's records (nodal
  3.6e-3); on fine elements the two forms absorb alike. Gradient against central differences
  to 5e-9, boundary saving (full and rim), checkpointing and shot batches against the full
  tape to 1e-10. On `impl="c"` too, single GPU: the 2-D acoustic C-PML kernels take an
  element branch, within 5e-6 (records) and 3e-5 / 3e-4 (acoustic / SH gradients) of eager
  float64 under the full tape, boundary saving (full, rim, bf16, int8) and shot batches, the
  nodal form's levels; its save-all keeps the w_sum tape. On an A100 a step takes 0.66-0.71
  of the nodal form's forward and 0.77-0.82 forward+backward from 301x601 nodes with 4 shots
  up (2401x4801: 1.87 -> 1.32 and 6.12 -> 4.89 ms), as fast on small grids, and in less GPU
  memory: the nodal form's mesh-wide buffers are not allocated (401x801, forward peak: 117.6
  -> 107.6 MB, 513 -> 338 MB with 16 shots). The DD strips have no element kernels: SEM DD
  builds the nodal form when `cpml_form` is not given and refuses `"element"`. The
  fluid-solid and visco-acoustic forms stay nodal. Core C ABI 7 -> 8: the 2-D acoustic C-PML
  input structs end with `elem_row`, `elem_ab` and `elem_psi` (forward) / `elem_lpsi`
  (backward), empty on the nodal form.
- `sweep.datasets`: every entry has a `header`, returned by `load` and by `info(name).header`: what
  the data are, how they were processed, what the wavelet holds, and the units. The first `load` of
  records prints the processing card.
- `sweep.datasets` gains `viking`, the Mobil AVO Viking Graben Line 12 field
  data: 1001 raw shot gathers (120 channels, 6 s at 4 ms) and the far-field source
  signature (1 ms), with their geometry and without a velocity model; `fields=` and
  `shots=` limit what is read. The files come from Zenodo, else Hugging Face,
  pinned by sha256.
- `sweep.datasets` gains `romanche` (3568 marine shots with offsets to 12 km, multiples removed),
  `sudbury-ln182` (500 land vibroseis shots) and `kentland` (1298 land vibroseis shots), CC-BY-4.0, with
  positions and without a velocity model. `romanche` and `sudbury-ln182` download only the shots asked for.
- `sweep.datasets` gains three open data sets:
  `utah-forge` (land vibroseis gathers, 166 2-D and 1106 3-D shots, with
  positions, elevations and the RMS velocity), `poland-line-001` (251 2-D land
  vibroseis shots with surveyed positions and statics) and `subridge` (a
  global-scale anisotropic model of 21 elastic constants, and its SPECFEM3D_GLOBE
  seismograms). Only the shots, events and stations asked for are fetched from
  the FORGE and SubRidge archives, by HTTP byte range.
- `impl="c"`, `Acoustic3D`: `CUDAOptions(step_launch="fused")` too. The fused
  3-D forward runs the CPML shell kernel over every cell (a cell outside every
  band takes the interior kernel's arithmetic there) in v0.3.5's 32x4x2 block;
  the fused adjoint runs the interior cells on the interior kernel's own body.
  Bit-identical to `"split"` at every `spatial_order`. Three kernels per
  forward step instead of nine (six instead of eighteen per gradient step);
  per-step GPU time with one shot and a 20-cell CPML, fused/split, is 0.56 to
  0.64 at 32^3, 0.72 to 0.77 at 64^3 and 0.90 to 0.93 at 128^3 forward on a
  V100, A100 PCIe and RTX 6000 Ada, up to 1.04 at 192^3; `"split"` stays the
  default. The fused forward is 0.96 to 1.00 times v0.3.5's on the V100, 0.99
  to 1.04 on the A100 and 0.79 to 1.13 on the Ada (32^3 to 192^3, 1 and 4
  shots).
- `impl="c"`, `Acoustic` (2-D): `CUDAOptions(step_launch="split" | "fused")`.
  `"split"` (the default, unchanged) runs the interior and the CPML ring as two
  kernels per step; `"fused"` runs one kernel over the whole grid, the one
  `ViscoAcoustic` uses. Results are bit-identical up to `spatial_order=8` and
  agree to float32 rounding at 16. `"fused"` is one launch fewer per step (two
  per gradient step) and is the faster one on small grids: per-step GPU time
  with one shot and a 50-cell CPML, fused/split, is 0.75 (128^2) to 1.25
  (2048^2) forward and 0.76 to 1.22 gradient on a V100, 0.81 to 1.16 forward
  and 0.76 to 1.21 gradient on an A100 PCIe, 0.76 to 1.19 forward and 0.73 to
  0.96 gradient on an RTX 6000 Ada. Equations other than `Acoustic` and
  `Acoustic3D` refuse `"fused"`; `DDPropagator` runs `"split"`. The core ABI goes from 5 to 7 (one
  new input field, with the SEM ring fields below), so a core built from an
  older tree is refused.
- Finite differences: `forward(..., pml_r_val=...)` sets the target
  reflection coefficient of the `cpmls` and `cpmlr` damping profiles, until
  now fixed at 1e-3 (still the default; records without the argument are
  unchanged, bit for bit). `sweep.equations.pml.suggested_r_val(kind, width)`
  gives a value that follows the PML width, for use with `max_vel` = the
  model's maximum velocity; on Acoustic and Elastic from 20 cells on it
  reflects 3–1000 times less than the defaults. `spml` refuses the argument.
- `Acoustic1st3D`: the 3-D variable-density first-order acoustic equation
  (`p`, `vx`, `vy`, `vz`; `pml_type='cpmls'`), on eager and on `impl='c'`
  (CUDA core and host core) with the same coverage as `Acoustic1st`: forward,
  the `vp` and `rho` gradients, full / boundary-saving / chunk-checkpoint
  memory. No free surface, no recursive checkpointing on `impl='c'`, no
  source-wavelet gradient on `impl='c'`.
- `Acoustic1st` runs on `impl='c'` (CUDA core and host core): forward, the
  `vp` and `rho` gradients, full / boundary-saving / chunk-checkpoint memory,
  `pml_type='cpmls'`. Records and gradients match a float64 restatement of the
  eager step to <= 5e-7 (rel L2) at orders 4 and 8, sources and receivers at
  the edges of the model included. `pml_type='spml'` stays on eager
  (`impl='auto'` picks eager for it; an explicit `impl='c'` falls back with a
  warning), as do recursive checkpointing (refused at construction) and the
  source-wavelet gradient (refused).
- **SEM meshes graded with depth.** `PropSEM(interfaces=..., interface_elements=...)` takes
  element-row counts that sum to other than the model's `(nz - 1) / n_order`: the rows of a
  layer are then taller (or shorter) than the model's. `sweep.sem.suggest_grading(velocity,
  dh)` picks flat layers whose rows grow with the slowest wave speed, at most `growth` times
  from layer to layer, keeping the resolution the model's rows give at the slowest speed (or,
  with `f_max`, `ppw` GLL points per wavelength). A linear gradient from 1500 to 4500 m/s keeps
  68 of 90 rows; the time step is unchanged, as the smallest GLL spacing stays the lateral one.
  The grid model's mean over each node's share (below) keeps every grid row in the model and
  in the gradient; the absorbing layers keep the model's element height. Records against the
  uniform mesh 3.7e-7 with the model given at the GLL nodes, 3.4e-5 read from the grid
  (float64, a resolved case), the gradient against central differences
  8e-11 (Richardson), CUDA against eager to
  fp32 round-off (2-D and 3-D). Notebook 62 and the user guide's *Graded meshes*. The
  multi-GPU decomposition takes a graded mesh on one strip only (the single-GPU CUDA path of
  the 3-D acoustic classes).
- **SEM doubling layers.** `PropSEM(interface_coarsening=...)` gives each layer between
  `interfaces` its element width in model elements, top-down (1, 2, 4, ...). Where a layer is
  twice as wide as the one above, its first row is a row of doubling bricks, the 2-D section
  of SPECFEM3D's superbrick (upside down where a layer is half as wide), and every node is
  shared by the elements that touch it: no hanging nodes, no constraints.
  `suggest_grading(coarsen=True)` widens a layer as much as it makes its rows taller, so the
  time step stays; a brick's half rows halve it where the rows keep the model's height
  (`check_discretization` says so). On three layers of 81 x 161 nodes of 10 m, 602 elements
  instead of 1568 and 8.5 s instead of 18 s a shot (eager, CPU, float64); the records differ
  from the uniform mesh's by 1.9%, and from a converged reference by 8.2% against the uniform
  mesh's 7.1%. With one medium, 3.4e-4. The gradient matches central differences to 1.1e-12
  (Richardson). The doubled meshes are Quad9 meshes with explicit connectivity
  (`sweep.sem.mesh.conforming`), which every 2-D curved-mesh class runs on `impl='eager'`,
  fluid-solid faces on the bricks' slanted sides included, and every 2-D class with CUDA
  kernels on `impl='c'` (records and gradient eager's to 1e-5 in float32) except the Biot
  ones, whose kernels keep four copies of a node (`impl=None` runs them on eager).
  Plane-wave incidence, `return_wavefield`, the multi-GPU decomposition and 3-D refuse them. Notebook 63 and the
  user guide's *Doubling layers*.
- **SPECFEM2D input.** `sweep.sem.io.read_specfem2d(path)` reads a SPECFEM2D case
  (`Par_file`, `SOURCE`, `STATIONS`; the internal mesher's `interfaces.dat` or an external
  mesh with 4 or 9 control nodes and elements turned any way; materials, a tomographic
  material, or `MODEL = gll`; free surface and C-PML flags), and `case.to_sweep()` sets it up
  on the new `PropSEM.from_mesh`: fluids, solids and both, eager and CUDA; SH waves, eager and
  CUDA, and `ATTENUATION_VISCOELASTIC`, eager, in models without fluid. The case is one sweep
  call, as SPECFEM2D runs it:
  `run.propagator()(run.wavelet, run.sources, run.receivers, models=run.models)`.
  `run.seismograms()` gives SPECFEM2D's records as sweep computes them, with the graph to the
  models, and `run.specfem_seismograms()` reads those SPECFEM2D wrote in `OUTPUT_FILES/`,
  under the same names and on the same samples. Against SPECFEM2D 8.1.0 in double precision,
  with no absorbing layer: 4e-14 to 2e-13 on its mesher with topography, a fluid layer and a
  tomography file, 3e-14 for SH and 6e-14 with attenuation on a distorted external mesh, 5e-6
  there with a moment tensor (a convention on the source's inverse Jacobian). With the C-PML,
  after its first echo: 5e-5 to 3e-4, SH 1.2e-3. `stacey="cpml"` runs a case's Stacey edges as
  a C-PML on the same sides, grown outside the case on SPECFEM2D's mesher. What is not
  reproduced raises `SpecfemUnsupported` naming it. Notebook 64 and the user guide's
  *SPECFEM2D input*.
- The potential form's C-PML step (`AcousticPotentialSEM2D`, and so SH) takes κ at a node as
  the geometric over the lumped mass, the harmonic mean over its fluid elements, in place of
  one element's κ: where the material changes across an element edge, as on an imported mesh,
  it ran another scheme inside the model (2.6e-2 on SH records); elsewhere it changes nothing
  but rounding.
- **`PropSEM.check_discretization(models)`** reports the fewest GLL points per shortest
  wavelength in any element and the largest Courant number, with the elements' places, and
  warns below `ppw` points or above 90% of the leapfrog's Courant limit (measured at
  `n_order=4`: 0.6 in 2-D, 0.45 in 3-D).
- SEM: `sweep.sem.equations.find(...)` lists the equation classes that meet
  conditions on what they do rather than on their names: `physics`,
  `symmetry`, `attenuation`, `formulation`, `ndim`, `mesh` (`"flat"` or
  `"curved"`), `topography` and `cpml`. For example
  `find(physics="elastic", symmetry="tti", ndim=3, topography=True)` is
  `[ElasticTTISEM3DDeformed]`. Each class states its physics in a `traits`
  class attribute (a subclass only what differs from its bases), read with
  `sweep.sem.equations.traits(cls)`; `summary()` and `describe()` carry the
  four as new entries and columns. `find` only lists: a condition left out
  does not filter, and an unknown condition or value raises. No existing class
  or call changes.
- SEM: `sweep.sem.equations.select(physics=..., ndim=... | shape=..., ...)`
  returns the one class that meets `find`'s conditions, to pass to `PropSEM`.
  The medium defaults to the plain one (`symmetry="iso"`, `attenuation=None`);
  `formulation` and `mesh` have no default. Several classes left raise
  `AmbiguousEquation` with the candidates and the columns they differ in (the
  displacement and velocity-stress forms, a flat and a curved mesh: their
  numbers differ, so none is picked); none left raises `NoEquation` with the
  conditions whose removal leaves some.
- Finite differences: `sweep.equations.find(...)`, `select(...)`,
  `describe()`, `summary(cls)` and `traits(cls)`, the counterparts of the SEM
  ones over the 33 registered classes. The conditions are `physics`,
  `symmetry`, `attenuation`, `formulation`, `grid` (`"node"`, `"sg"`, `"rsg"`,
  `"curvilinear"`), `purpose` (`"forward"`, `"born"`, `"das"`),
  `parameterization`, `ndim`, and `c`, `free_surface`, `topography` for what a
  class supports. `select(physics="elastic", symmetry="tti", ndim=3)` is
  `ElasticTTISG3D`; in 2-D the three TTI discretisations raise
  `AmbiguousEquation` until `formulation=` or `grid=` is stated.
- CLI: `sweep find key=value ...` lists the classes of both families that meet
  the conditions (`sweep find physics=elastic symmetry=tti ndim=3`);
  `--family fd|sem` searches one.
- Examples: a notebook on looking an equation up, "Choosing an equation · find
  and select" (104, under Wavefield topics): 2-D elastic TTI found in both
  families, the ambiguity among the three finite-difference classes, and
  `ElasticTTISG` and `ElasticTTISEM2DDeformed` run on one medium.
- CLI: `sweep select key=value ...` names the one class the conditions leave
  in each family, with its import and its models, or prints the candidates
  and what to state where there is not exactly one (exit 0 / 1; 2 for a query
  no family can run).
- A torch built for a newer CUDA than the NVIDIA driver supports (PyPI's
  default torch is the CUDA 13 build, which needs driver R580) sees no GPU
  without an error, and a run that falls back to the host runs on, slowly.
  sweep now says so: the first load of the host core warns once, and the
  reason `sweep.backend.torch.diagnostics()` gives for an unusable CUDA backend
  names both versions and the `pip install torch --index-url ...` command for
  a CUDA 12 build that fits the driver, with the mainland-China mirror, or the
  driver release that runs the torch installed. Below CUDA 12 no pip command
  helps, so the message points a data-centre GPU to the new installation-page
  section "Driver older than R525": CUDA forward compatibility (`cuda-compat`
  on `LD_LIBRARY_PATH`), which runs the CUDA 12 builds on R470 without root.
  Nothing is said when the driver cannot be probed, when torch sees a GPU, or
  when the driver supports torch's CUDA major. No change to which core loads or
  to any result.
- SEM: `ElasticSHSEM2DDeformed` runs on `impl='c'`, on the CUDA kernels of
  `AcousticPotentialSEM2D`: it is that equation with `vp = vs` and the density
  `1 / (rho vs^2)`, so it has that row of the dispatch as its own, and the shot
  batch, per-shot models, `BoundarySaving()` (with a C-PML; fp32, bf16 and int8
  rings), `compute_illumination` and `SEMGraphGradRunner` take it too. On an
  A100 the records (`u_y`, `vy`) and the gradients in `vs` and `rho` are
  eager's in float64 to 2e-5 relative L2 (eager in float32 is as far), with a
  C-PML and in the bare box. One forward and backward on a 201 x 401 model
  (order 4, 1000 steps, one shot) takes 0.079 s with the full tape (2.0 GB) and
  0.14 s with `BoundarySaving()` (1.0 GB), against 0.42 s on eager (compiled,
  its default checkpointing; 0.49 GB).
- Eager backend: `register_gradient(...)` and `imaging()` run under
  `memory=BoundarySaving()`. The boundary-saving backward calls `fn` at each
  step with the rebuilt forward fields and the adjoint fields, and keeps no
  full tape. For `ElasticBorn` on 420 x 720 cells with `fn` reading four
  fields, 5000 steps take 1.8 GB on a V100 (1.8 GB for the plain gradient);
  the full tape takes 16 GB at 400 steps. The registered gradients and the
  images match `Full()` to fp32 rounding on every model cell, and `adjoint`
  means the same in both. The forward fields that `fn` receives further into
  the absorbing layer than the saved ring are not exact, so a `fn` that mixes
  cells across the grid (a P/S split by FFT) should zero or crop them first;
  the memory guide has the measurements. Gradient mode used to raise under
  `BoundarySaving()`, and `imaging()` used to keep the full tape there.
  `Ckpt()` still raises in gradient mode.

### Changed

- Core C ABI 8 -> 10: the whole-Earth entries `sem3d_globe_forward` / `sem3d_globe_backward`
  are appended after the first-order acoustic ones. A core built before it is refused at load;
  rebuild with `python -m sweep.build`.

- **The 2-D elastic C-PML coefficients and the 2-D visco-elastic memories re-expressed from
  the formulas, with a cancellation in the convolution weights fixed.** In `sem.cpml.elastic`
  the recursive-convolution weights (Xie et al. 2014) are computed in a cancellation-free
  form, the stretched-strain and inertia coefficients as the partial fractions of a ratio
  and of a product of the two axes' stretches (`_ratio_residues`, `_inertia_residues`), and
  the corner pole separation as a general `pole_gap` (a new keyword of `build_elastic_cpml`);
  `ViscoElasticSEM2DDeformed` updates its memories as one recursion on the strain triple
  (`r_iso, r_dev, r_sh`, renaming `e1, e11, e13`). The coefficients move by rounding
  (≤ 3e-14 in double) except at the nodes where `alpha dt / 2` is below the precision's
  epsilon (in double the outer-edge nodes whose frequency shift rounds to ~1e-14 instead of
  0; in float32 every node with `alpha < 1e-4 / dt`, which is the whole layer when
  `f_dominant` is set near 0): there the old weights `(1 - exp(-alpha dt / 2)) / alpha`
  cancelled to 0, freezing those memories, and are now the correct limit `dt/2`. The records
  against SPECFEM2D's C-PML are unchanged (6.8e-7 elastic, 2.45e-7 attenuating,
  `test/sem/specfem_compare`).

### Deprecated
- The remaining old spellings of the gradient-memory mode now emit a
  `DeprecationWarning` that names the current one: `use_ckpt=` on `PropTorch`
  and `PropJax` (`memory=Ckpt(...)` for `True`, `memory=Full()` for `False`),
  the `forward()` keywords `transfer_interval=`, `boundary_on_cpu=`,
  `use_pinned_memory=`, `boundary_ring_buffers=` and
  `boundary_disk_async_read=` (the `BoundarySaving(...)` fields on the
  propagator), and `import geophyai` (`import sweep`). They keep working
  unchanged, like the spellings that already warned (`MemoryOptions`,
  `boundary_saving_config={...}`, the loose constructor keywords). Each warning
  fires once per process and is attributed to the calling line, whatever the
  depth of the call chain in between.

### Removed
- `sweep.sem.prop_c.make_sem_propagator`, the `impl` switch from before
  `PropSEM` chose its own backend. Nothing in sweep called it, and its
  `impl='auto'` chose from a two-class list of its own instead of the CUDA
  dispatch table that `PropSEM` reads, so the two could pick different
  backends for the same equation. Use `PropSEM(impl=...)`; a propagator for an
  equation object is `sweep.sem.SEMPropagator.build(eq, ...)` (eager) or
  `sweep.sem.prop_c.SEMCudaPropagator.build(eq, ...)` (CUDA).

### Fixed
- **The whole Earth on Apple GPUs (MPS)** (`sweep.sem.globe`): building the equation cast
  `ln ρ`'s derivative to float64 on the device, which MPS does not have; that runs on the CPU
  there now, and the rotation's step count and the illumination are float32 on MPS. The gradient
  with respect to `rho` was 31% off on a coarse mesh on MPS, without an error: autograd's
  derivative of `1 / mass` squares the inverse of a 1e19-1e21 kg node, a subnormal number in fp32
  that MPS flushes to zero. The inverse masses take a derivative that does not square it
  (`solver._Reciprocal`; the forward is unchanged). The gradient with respect to a CMT source
  (`CMTParameters`) no longer asks MPS for float64 in the backward. Notebooks 105 to 114 pick the
  Apple GPU when there is one; off CUDA, where the tape of their meshes fits no machine, 111
  (kernels) takes a coarser mesh and `checkpoint_chunk`, and 114 (source) a coarser mesh.
- `torch.compile` on MPS (every SEM step): a kernel past Metal's 31 buffers is no longer
  generated. The whole Earth with attenuation or TI, and the gradient of the elastic one, fell
  back to the uncompiled step; compiled they are 2 to 5 times faster on an M3 Max. The gradient
  of `BiotVSSEM3DDeformed`, which compiles there now too, is written so that torch 2.11 compiles it
  right on MPS (Inductor there adds a sum over the eight copies of a corner node eight times: 12%
  off, without an error). CPU and CUDA are unchanged.
- `PropSEM` on MPS: every equation, on flat meshes too, failed with `RuntimeError: not supported
  for torch.int64` (torch 2.11: `scatter_reduce` on the int64 slots that pick one element copy of
  each node); that reduction runs in int32 there.
- `datasets.load("marmousi", preset="vp_smooth")` and `load("overthrust", preset="smooth")` select a model
  of the embedded demos. The loaders took it as `name`, which `load` could not pass on because its own first
  argument has that name. A `vs_*` or `rho_*` preset is returned as `vs` or `rho`, not as `vp`.
  `Entry.loader(name=...)`, which sweepx calls, works as in 0.3.7.
- `impl='eager'`, `free_surface=`: the surface row of the model gradient was
  wrong in float32 where the records are weak. The surface-row modulus
  `4 mu (lam+mu) / (lam+2mu)` was formed in Pa, so its backward divided the
  adjoint by ~1e10 (~1e19 in `ElasticBorn`) and fell below float32's smallest
  number. At a unit wavelet `ElasticBorn`'s `dvp` gradient was exactly zero on
  that row and `dvs` off by half; `DASMu3D` was off by 1-3% and `DASMu` by
  5e-4; `Elastic`, `Elastic3D`, `ElasticCurvilinear` and `Biot` went the same
  way at weaker wavelets. The moduli are now scaled by a power of two first.
  Records, and gradients that did not underflow, keep their bits.
- `DASMu`, `DASMu3D`: the integrated strains (`exx`, `ezz`, `exz`; in 3-D also
  `eyy`, `exy`, `eyz`) were accepted as `source_type`, but nothing in the step
  reads them back, so the source excited no wave and the record was zero away
  from it, without an error. They are now receivers only, and asking for one as
  a source raises a `ValueError` that lists the source fields. Use the stresses
  (`sxx`, `szz`, `sxz`, ...) for a strain or moment-tensor source. Every other
  source field the FD equations declare does excite a wave.
- SEM, `impl='c'`: a fluid-solid (`AcousticElasticSEM2D`) shot batch stored
  its boundary-saving rings in fp32 whatever `BoundarySaving(storage_dtype=...)`
  and `bs_store_dtype_elem` asked for, without an error: the batch handed the
  coupled driver no store dtype. It took fp32's memory (two shots, 49 x 81,
  nt=1000, int8 asked for: a 395.6 MB peak, against 148.7 MB on the per-shot
  loop) and gave the fp32 ring's gradient. It now stores them as the loop
  does (int8: 153.3 MB), with one int8 scale per field, step and shot, and
  its gradient equals the loop's at the same precision to the CUDA-atomics
  floor. The acoustic and SH batches ran with `bs_store_dtype_elem`, which
  their node-only rings cannot use and a single shot refuses; they refuse it
  now too. The CUDA-graph runner takes no store dtype and keeps fp32 rings.
- SEM: `create_graph=True` (a Hessian-vector product by double backward)
  through `impl='c'` or `memory=BoundarySaving()` came back without an error
  and wrong: their backward is off the autograd tape, so the second derivative
  saw only the chain from vp to the moduli (2-D acoustic, 41 x 81, 700 steps:
  1/27 of the difference of two gradients, cosine -0.37). Both now raise,
  pointing to eager `Full()` with `use_compile=False` or a difference of
  gradients. The compiled eager step now refuses in the first backward with
  the same pointer; it used to fail in the second, in torch's words
  ("aot_autograd does not currently support double backward"). `Ckpt()`'s
  refusal, which named `Full()` alone, names `use_compile=False` too. First
  derivatives are unchanged.
- Eager, `register_gradient`: an exception raised during the backward by the
  registered condition reached the caller, but on the CPU the process then
  aborted at exit (`Fatal Python error: gilstate_tss_set`, exit code 134). The
  backward steps PyTorch had already queued stay on the calling thread until
  its next backward, and they kept a receiver index that shares memory with a
  NumPy array until after the interpreter had finalized. Such an exception now
  makes one trivial CPU backward run at exit, which releases them first.
- `impl='c'`, `AcousticBorn`, `AcousticVRZ`, `Acoustic3D`, `AcousticBorn3D`,
  `AcousticVRZ3D`: the records differed from eager's by 2e-5 to 3e-4
  (relative), and a data residual magnified that into gradient differences of
  1e-3 to 1e-2. The C-PML term d(a psi)/dx was taken by the product rule,
  a dpsi/dx + da/dx psi, in these kernels and by differencing the product in
  eager. Both now difference the product with the stencil of `spatial_order`,
  as `Acoustic` already did, and the adjoint is its exact transpose. Eager
  `Acoustic3D` and `AcousticBorn3D` (and the 3-D equations `sweep.symbolic`
  generates) took the first derivatives with second-order `torch.gradient`;
  they now use the stencil of `spatial_order` too. The records of `impl='c'`
  and eager float64 now agree to 3e-7 to 3e-6, the float32 rounding of eager.
  Boundary saving for the two VRZ classes keeps a band 2M-1 cells wide (it
  was M+1). With `spatial_order=8`, a 3-D `Acoustic3D` step takes 0.96 to
  1.04 times as long as before on a V100 and an A100 PCIe for the forward and
  0.82 to 0.96 for the gradient; on an RTX 6000 Ada 0.97 to 1.12 for the
  forward and 0.90 to 1.00 for the gradient (32^3 to 192^3, 1 and 4 shots).
- Eager: three differences from `impl='c'` at the edges of the grid.
  - On an axis with an absorbing layer on one side only (a free surface, or a
    face of width 0), the CPML strips split the axis at its middle, so a
    layer that reached past the middle was cut in two and d(a psi) at the cut
    did not see the other side. With a free surface `Acoustic3D` and
    `AcousticBorn3D` differed from `impl='c'` by 5e-5 to 1.7e-4. The strips
    now split an axis at its longest run of non-absorbing cells.
  - The compiled kernels never update the outermost `spatial_order // 2`
    cells, which stay zero; eager updated them. With a thin absorbing layer,
    or a fast medium, the records differed by up to 2.7e-5 for the
    second-order acoustic classes and 4.7e-3 for the first-order staggered
    ones (4500 m/s). Eager now zeroes those cells: the second-order classes
    once a step, and `Elastic`, `ElasticVRR`, `ElasticBorn`, `ElasticTTISG`,
    `ViscoElastic`, `DASMu`, `AcousticVTI1st`, `Elastic3D`, `DASMu3D`,
    `AcousticVTI1st3D` and `ElasticTTISG3D` after the velocity half-step and
    after the stress half-step. Records now agree with `impl='c'` to the
    float32 rounding of eager. Uncompiled, a step is 0-4% (second-order) and
    3-14% (first-order) slower; compiled, it is unchanged.
  - `DASZhao` and `DASZhao3D` take their second derivatives as a difference
    of first derivatives that the compiled kernels compute only inside the
    outermost `spatial_order // 2` cells, so their compiled update never
    reaches the outermost `spatial_order` cells; eager updated them. With a
    10-cell absorbing layer the records differed by 1.9e-3 (2-D) and 9.3e-4
    (3-D) at `spatial_order=6`, 2.0e-2 and 1.1e-2 at 8. Eager now zeroes the
    strain rates there after each update (`FirstOrderEquation.HALO_WALL_STENCILS`
    = 2), and the records agree with `impl='c'` to the float32 rounding of
    eager. A step takes the same time and memory as before (forward and
    uncompiled gradient 0.98 to 1.00 on an RTX 6000 Ada).
- `impl='c'`, the staggered-grid classes `Elastic`, `ElasticBorn`,
  `ElasticVRR`, `ElasticTTISG`, `ViscoElastic`, `DASMu`, `DASZhao`,
  `AcousticVTI1st` (2-D) and `DASZhao3D`, `AcousticVTI1st3D`: on the high side
  of an axis the CPML branch started one cell late, so the memory variable of
  the half-cell fields was dropped in the cell just before the absorbing band.
  With a 10-cell layer the records of `Elastic` differed from eager's by
  2.3e-4 (1.1e-3 with 6 cells). That cell now takes the CPML branch, and the
  CPU core's interior box is one cell smaller. A 2-D step is up to 0.6% slower,
  a 3-D one about 1%.
- `impl="c"`, `Acoustic` and `Acoustic3D`, `compute_adcig`: the
  subsurface-offset cube paired the adjoint field with the forward field two
  time steps earlier (the level the reconstruction had just written, which in
  3-D also lacked that step's source), a `2 dt` time lag in the imaging
  condition. It now takes the forward field of the adjoint's own time sample,
  the one the record's sample was read off. The cube moves by 0.24 (2-D
  Marmousi, 2 shots) and 0.18 (3-D, 64^3), relative, and equals gathers summed
  on the eager backend to 1e-5. Gradients and illumination are bit-identical,
  with the cube on or off.
- Eager `register_gradient(...)` and `imaging()` with more than one shot in a
  call raised a `RuntimeError` in the backward (the per-shot images did not
  reshape to the model). A model the shots share now gets the sum over the
  shots, the same as one shot per call with the gradient accumulating; a
  per-shot model `(shots, nz, nx)` gets each shot's own. Under `memory=Full()`
  a per-shot model also failed in the forward, run without the per-shot
  layout. With several shots `fn` must return one term per shot, in the
  fields' shape `(shots, 1, *grid)`; a term without the shot axis would be
  added once per shot and raises a `ValueError` instead. One shot per call is
  unchanged.
- SEM, `impl='c'`: the gradients in the elastic and poroelastic moduli lost
  the per-step increments below FLT_MIN (1.18e-38), which the CUDA core,
  built with `--use_fast_math`, flushes to zero. Per pascal these gradients
  are small -- under a unit Ricker and `sum(d**2)`, ~1e-33 for a 2-D Biot
  rock -- so against eager float64 the 2-D Biot classes were off by 4e-3 to
  0.75 in H, mu, C, M (`ViscoBiotVSSEM2DDeformed` by 4e-2 and 0.12 in Qp and
  Qs), and `ElasticVSSEM2DDeformed` by 5e-5 to 1.3e-4 in vp, vs, rho under a
  unit explosion (`source_type=["sxx", "szz"]`) and by up to 1.4e-2 under a
  vertical force of 1e-4. `PropSEM` now runs the backward on
  the incoming gradient times the power of two that brings its largest entry
  into [0.5, 1), and divides the gradients it returns by it. That is exact
  where nothing under- or overflows (eager gives the same bits, but for the
  Biot drag gradients below), and `impl='c'` is now as close to eager float64
  as eager float32 is, from 1e-2 to 1e15 times a unit wavelet (from 1e-6 in
  the elastic solid); below 1e-2 the exact Biot moduli gradients are under
  FLT_MIN themselves. A `create_graph` backward runs unscaled. It costs
  0.6-1.0 ms per call.
- SEM, `impl='c'`: the low-level `SEMCudaPropagator`, `SEMGraphGradRunner`
  and `SEMModelParallel` lost the same increments. At a unit Ricker with
  `PropSEM`'s acquisition, against eager float64, `SEMCudaPropagator` was off
  by 6e-3 to 5e-2 in a 2-D Biot rock's H, mu, C, M and by 4e-4 to 6e-4 in
  `ElasticVSSEM2DDeformed`'s vp, vs, rho under an explosion, and all three
  entries by 0.88 to 0.96 in `ElasticSEM2DDeformed`'s under one. Each CUDA
  call they make now runs its backward the same way, from its records back
  to the arrays the kernels read (`cdrive.apply_recorded`,
  `SEMModelParallel.run`), and they match `PropSEM` at a unit wavelet (3e-6
  to 2e-5). The models those arrays are built from lie outside the scale:
  with velocities, the gradients in the moduli are denormal at 1e-2 times a
  unit wavelet, where vp, vs, rho of the displacement explosion are off by
  about 1e-4 (`PropSEM` by 3e-6); a misfit times `2**40`, with the gradients
  divided by it again, brings them to 3e-6 to 5e-6 down to 1e-4 times the
  wavelet. The ranks of a domain decomposition run at
  one scale, each rank's peak going through an all-reduce (max), one float64
  per backward: with a scale per rank the 2-GPU gradient was off by 0.21 to
  0.29 from the single-domain one. `SEMGraphGradRunner` picks the scale
  inside its captured backward, again at every replay. A call inside
  `PropSEM.forward` is not scaled a second time; the receiver term of the
  illumination takes the call's own scale back out. It costs 0.3-1.1 ms per
  `SEMCudaPropagator` call on an RTX 6000 Ada, about 1 % of a two-strip
  `SEMModelParallel` call, and nothing measurable under `SEMGraphGradRunner`.
- SEM, Biot: the gradients in rho, rho_f, m and b go through the backward of
  the drag operators' `torch.linalg.matrix_exp`, which is the less accurate
  the larger its cotangent (against mpmath: 3e-15 at 1, 7e-10 at 2**20, 6e-4
  at 2**40). With `sum(d**2)` and a wavelet of 1e15 they were off by 2e-2 to
  3e-2 on both impls, and eager float64 was off by up to 2.3e-4 in m under
  the misfits of `test/sem/test_sem_c_biot2d.py`. The scaled backward above
  takes them to float32's error up to 1e12 times a unit wavelet. At 1e15 the
  cotangent still carries the forward wavefield's size, so the exponential
  runs its own backward at a power of two too
  (`sweep.sem.backward_scale.matrix_exp`): m and b are within 3.7e-6 and
  3.3e-6 of float64 there on `impl='c'` (eager float32 3.9e-6 and 3.1e-6),
  where the records' scale alone left them at 3e-5 to 5e-5.
- `impl='c'`: the CUDA core keeps float32 denormals. It is built
  `--use_fast_math --ftz=false`, fast math without the flush to zero, which
  read and wrote every value below FLT_MIN (1.18e-38) as 0. With the flush
  the SEM gradients of a large model lost their weak parts even with the
  scaled backward above: an `ElasticSEM3D` solid 100 times the size of the
  test meshes (dh 2 km) was off by 0.15 in vp against eager float64 under a
  unit wavelet and by 1.3 at 1e-2 times it, and one 10 times larger by 0.14
  at 1e-4; now 2.4e-6, 3.3e-6 and 4.8e-6, as eager float32 (1.9e-6, 1.8e-6,
  4.7e-6). On the FD equations the part of a gradient that underflow
  changes (against the same run with the wavelet and the data times 2**20)
  falls from 6e-7 to 1e-6 to below 1e-12 on elastic2d and from up to 1.6e-5
  to 4.7e-6 on elastic3d with int8 boundaries (none on acoustic2d and
  acoustic3d). With the wavelet at 2**-30 times a unit one, nine FD equations
  (elastic, DAS, staggered elastic TTI, elastic Born, visco-elastic and the
  first-order VTI ones) returned zero for some or all of their gradients on
  `impl='c'`, where eager float32 was off by 3.5e-5 to 0.59; now `impl='c'`
  is off by at most 1.5 times eager's error (`DASZhao`, 0.47 against 0.31 in
  vs) and mostly by less (`Elastic` 8.7e-4 against 5.3e-3, `Elastic3D`
  2.1e-2 against 6.1e-2). A GPU computes on denormals at full speed: the
  step time of 3-D SEM and FD runs moved by at most 0.4% on an RTX 6000 Ada
  (2% on a small, launch-bound SEM run, from one slow round) and 0.9% on an
  A100. Results move by up to 1e-6 in
  the records and 1.8e-5 in the gradients (elastic3d, int8 boundaries), so
  bitwise baselines recorded with an earlier core no longer match. Float32
  atomics (source injection, the SEM assembly) flush in
  hardware whatever the build. The device's int8 and fp16 boundary
  quantizers guarded 1/max|block| with `max > 0` and leaned on the flush to
  read a denormal maximum as 0: without it elastic fp16 boundary saving came
  back NaN. They now store a block whose reciprocal overflows as zeros, as
  the host core does. A core cached by an earlier tree is rebuilt (the flags
  are part of its stamp). The host (CPU) core still flushes: x86 pays a
  microcode assist on every operation with a denormal (2.3-2.5x).
- SEM, `impl='c'`: the 3-D displacement classes (`ElasticSEM3D`,
  `ElasticSEM3DDeformed`) lost the weak part of their gradients in a large
  model, with the misfit scaled up too. Their imaging kernels formed the
  products of the forward and adjoint gradients first and multiplied the
  quadrature weight in last, so their partial sums were the result divided
  by the weight, which grows as h**3 with the element, and in large elements
  they fell below FLT_MIN. The weight now goes into the adjoint's gradients
  first, the order of eager's backward. In a model 2**7 times the test meshes
  with the wavelet at 2**-14 and the misfit times 2**40, vp is within 4.9e-7
  (`ElasticSEM3D`) and 3.4e-7 (`ElasticSEM3DDeformed`) of eager float64,
  eager float32 within 3.6e-7 and 3.3e-7, where `impl='c'` was off by 2.5e-4
  and 2.6e-4 (A100); in a solid 100 times the test meshes at 1e-4 times a
  unit wavelet with the misfit times 2**40, within 1.6e-6 (eager float32
  1.5e-6) where it was off by 3.1e-4. The step time is the same within 2%
  (A100).
- `AcousticVRZ`, `AcousticVRZ3D`, `impl='c'`: the z gradient overflowed where
  eager's stayed finite. The gradient kernels formed lambda vp**2 z grad p
  first and multiplied by dt**2 last, up to 1/dt**2 (1e6 at dt = 1e-3) times
  the largest product of eager's backward; they now multiply dt**2 into
  lambda first. On the model of `test/test_c_gradient_scale.py` the z
  gradient stays finite up to 2**48 times a unit Ricker in 2-D and 2**52 in
  3-D (eager up to 2**46 and 2**50), where it overflowed from 2**40 and 2**44.
  The step time is the same within 1% (A100).
- SEM: a receiver exactly on an element edge, face or corner was located in
  whichever element the search tried first. On a Quad9 / Hex27 mesh that order
  follows the element centres' round-off, so the float32 and the float64 mesh
  of one model took opposite sides (205 of a 2-D model's 633 edge grid points;
  in 3-D the y faces), and `impl='c'`, which runs float32, read other elements
  than an eager float64 run. The fields the elements hold apart jump across the
  edge: there the Biot records (`BiotVSSEM2DDeformed`, `BiotVSSEM3DDeformed`)
  differed by 2.5e-2 in `qz` and 5e-4 to 3e-3 in the stresses. On a Quad4 /
  Hex8 mesh `int(x / dx_e)` put the point on the lower side wherever a grid
  spacing float64 does not hold (0.1, 7.3) rounds the quotient down. Every mesh
  now puts a point on a face in the element with the higher index along each
  axis (to its right, below it, at larger y), at local coordinate -1 there, in
  both dtypes; on a float32 Quad9 / Hex27 mesh the band that counts as on the
  face grows with the largest coordinate over the element size (a 58 km line
  of 29 m elements puts its edge points 1.1e-4 off the edges, past the fixed
  1e-4 there was). The element-local records of such receivers now come from
  those elements; float64 took the one above before, and in 3-D mostly the
  lower one in x and y. Continuous fields change at round-off. Sources are
  stamped on the shared nodes, or by `EdgeStamp` over every element at the
  point, and do not change, except a moment source on a long float32 mesh that
  the fixed band missed, now spread over the elements there too. On
  `AcousticElasticSEM2D` a receiver exactly on the sea floor takes the rock's
  recipe in both dtypes (`p` is `-kappa div u`); put a hydrophone just above
  the floor.
- A source or receiver outside the model ran without a word, and what it gave
  depended on where it sat and on the impl. In the absorbing pad it was damped
  (ten cells in, a 2-D acoustic record had lost a quarter of its amplitude);
  in the last few pad cells and in the stencil halo `impl='c'` and
  `impl='eager'` disagreed by 30% to 100% (a halo receiver recorded zeros on
  `impl='c'`); beyond the runtime grid `impl='eager'` refused the source with
  its padded indices while `impl='c'` skipped the cell and returned a zero
  record. Every impl now raises the same `ValueError` before running for a
  point outside `0 <= c <= n - 1` on any axis, with the point's own
  coordinates: one source per shot, an encoded super-shot, receivers,
  per-shot models, `location_interp` (the point itself; its weights may still
  reach into the pad), 2-D and 3-D. A geometry that extends past the model
  now needs a larger model.
- SEM: `SEMCudaPropagator` picked its kernels by `isinstance`, so a class that
  subclasses a CUDA-routed equation without having a route of its own ran its
  parent's kernels when the propagator was called directly, without an error:
  `ViscoAcousticPotentialSEM2D` on `AcousticPotentialSEM2D`'s,
  `ViscoElasticSEM2DDeformed` on `ElasticSEM2DDeformed`'s. The two lost their
  attenuation (on an A100, 0.30 and 0.55 relative L2 from eager at Q = 20;
  `ElasticSHSEM2DDeformed` now has a row of its own, see Added). The dispatch, the
  shot-batch and CUDA-graph paths and the boundary-saving and checkpoint
  predicates now match the exact class, and those calls raise
  `NotImplementedError` (use `impl='eager'`).
  `SEMGraphGradRunner(...)(wavelet, eq=...)` refuses an equation of another
  class than the one it graphed. `PropSEM` already checked the exact class and
  is unchanged.
- `Acoustic1st` defaulted to `backend='jax'`, alone among the equation classes,
  so `Acoustic1st(device=...)` raised `ModuleNotFoundError: No module named
  'jax'` where jax is not installed. It now defaults to `'torch'` like every
  other class; pass `backend='jax'` for `PropJax`.
- `AcousticVTI1st` / `AcousticVTI1st3D` with `impl='c'` and
  `Ckpt(mode='recursive')`: the compiled recursive-checkpoint backward is not
  implemented, but the request was accepted and failed with a `RuntimeError`
  at the first backward, after the whole forward. It is now refused at
  construction, as for the other classes without one; use
  `Ckpt(mode='chunk')`.
- Domain decomposition: every `ModelParallel` built its own sub-groups with
  `dist.new_group`, and torch.distributed keeps a group -- under NCCL a
  communicator whose buffers live outside the torch allocator -- until
  `destroy_process_group`, so deleting the instance (with `gc.collect()` and
  `torch.cuda.empty_cache()`) freed none of it. A script that builds one
  `ModelParallel` per iteration lost one communicator per build until the card
  ran out of memory: 76 MiB per build for a 2x2 mesh on four A100 PCIe cards
  (NVLink pairs), 868 MiB for a 1x2 mesh on an NVLink pair, more where NCCL
  opens more channels. `ModelParallel` now takes its groups from the new
  `sweep.parallel.mesh.shared_mesh`, which builds them once per grid and
  process; records and gradients are bit-identical.

### Changed
- SEM: the source patterns of more than eight 2-D or 3-D point sources are built in a few
  tensor ops over all of them instead of a dozen per source (bitwise the same loads), and
  all source and receiver indices are turned into metres at once (bitwise the same
  coordinates). While a shot's sources stand, `PropSEM(impl="c")` keeps their summed loads
  on the host, on the nodes they load (up to 25 MB at 10 000 3-D elastic sources; nothing at
  eight or fewer), or, with a wavelet per source, the kernels' table of them on the GPU. On
  an A100 a 300-step call with a shared wavelet at 10 000 sources takes 110-330 us a step
  instead of 0.6-4.8 ms, in the GPU memory it took before; with one source it takes what it
  took.
- **`AcousticPotentialSEM2D`, `ElasticSHSEM2DDeformed`: the C-PML's flux memories are per
  element by default** (`cpml_form="element"`, see Added). Records and gradients move by the
  two forms' difference once waves reach the layer (6e-4 of the records on a 10 m, 8-element
  layer); `equation_options={"cpml_form": "nodal"}` gives the former results. SEM DD keeps
  the nodal form.
- `impl='c'`: the staggered-grid derivative on the GPU reads its stencil from one base
  pointer per cell instead of computing an address for every tap. Up to 1.24x faster a step
  at order 8 on large grids (elastic forward and backward 1.10-1.19x on an A100), unchanged
  at order 10 and above. Records and gradients are identical to the bit, except the
  `DASElastic` / `DASElastic3D` gradients, which differ from run to run in any case. No C
  interface change; rebuild the core to get it.
- **`Acoustic` (2-D) on `impl='c'`: one launch a step for the sources and
  receivers.**  The forward's source injection and receiver sampling, and the
  backward's adjoint-source injection and source-wavelet sampling, each ran as
  two tiny launches a step; they are now one (a block per shot adds the
  sources, then reads the receivers).  Records and gradients are bit-identical
  (Full, boundary saving and checkpointing, orders 4-16, CPML 20 and 50 cells,
  free surface on and off, a receiver on each source cell).  Launches per step
  4 -> 3 forward, 8 -> 6 with the backward.  On small grids, where each step is
  ~10 us and the launches are most of it, a call runs 3-17% faster (forward)
  and 0-29% (gradient) at 128^2-512^2 with a 50-cell CPML, most at one shot on
  the smallest grids (RTX 6000 Ada, 1 and 4 shots); 1024^2 and up are
  unchanged.  Other equations keep the two launches: the
  generic driver takes the one-launch hooks only where an equation has them.
- SEM: `build_axis_aligned_quad9` and `build_topography_quad9`, and through
  them `PropSEM` on the 2-D `Deformed` equations and the 2-D DD strips, pack
  the per-element control nodes with tensor operations instead of a Python
  loop over the elements. A 310 x 515 element mesh builds in 0.010 s instead
  of 44.7 s on an A100 and in 0.052 s instead of 23.2 s on the CPU; the loop
  was most of a 2-D `PropSEM`'s first call. The meshes are unchanged bit for
  bit.
- SEM: `BoundarySaving()` on the acoustic paths (`AcousticPotentialSEM2D` and
  `ElasticSHSEM2DDeformed` on its kernels, `AcousticSEM3D`,
  `AcousticSEM3DDeformed`, the fluid of `AcousticElasticSEM2D`; single domain
  and DD strips, `impl='c'` and `'eager'`) rings the wavefield alone (`chi`,
  `u`) and none of the C-PML memory fields. On the ring the reverse march
  takes the memories as zero and sets the stiffness force from the three field
  levels the ring holds, `w_sum = ((chi^{k+1} - 2 chi^k + chi^{k-1}) / dt^2 -
  M^{-1} f^k) / kappa`; off the ring nothing changes. A ring node holds one
  field instead of five (2-D) or seven (3-D). With `bs_band_mode='rim'` the
  element rings of `ElasticSEM2DDeformed` and of the coupled path's solid hold
  the band's first element layer, as the node ring does, instead of the whole
  band. Peak memory of one forward and backward, full band / rim (RTX 6000
  Ada; 2-D 97 x 193, 1500 steps; 3-D 41 x 41 x 65, 500 steps): the potential
  form 291 / 72 MB -> 119 / 44 MB, `AcousticSEM3D` 2180 / 552 MB -> 726 / 260
  MB, the coupled path 1432 / 933 MB -> 1064 / 289 MB, `ElasticSEM2DDeformed`
  rim 796 MB -> 220 MB; a 161^3 `AcousticSEM3D` DD rank over 1000 steps 6314 /
  1453 -> 2331 / 682 bytes per node. One forward and backward on the 2-D and
  3-D grids takes 0.39 to 1.0 times as long as before (A100 and RTX 6000 Ada;
  fp32, bf16 and int8 rings; single domain and DD). With an fp32 ring the
  gradients stay at the save-all tape's run-to-run floor.
- SEM: a `'bf16'` or `'int8'` ring (`BoundarySaving(storage_dtype=...)`) on
  those paths keeps its nodes on the model (the model's edge line with
  `bs_band_mode='rim'`, its outermost element layer with `'full'`) in fp32
  beside it, 4 bytes per node and step; the ring's own save and load kernels
  write the copy and, in the reverse march, restore those nodes from it. A
  forward and backward takes 0.995 to 1.003 times as long as without the copy
  (RTX 6000 Ada and A100; potential, coupled and `AcousticSEM3D` rim rings,
  bf16 and int8). The vp gradient against eager float64 on a 49 x 65 potential
  grid (RTX 6000 Ada) goes from 5.1e-04 to 4.7e-06 with a rim bf16 ring, from
  1.6e-03 to 4.0e-06 with rim int8 and from 1.1e-02 to 5.3e-06 with full int8,
  the save-all tape being at 4.3e-06; with the source inside the C-PML (a DD
  strip) rim int8 goes from 1.2e-02 to 4.4e-06 against the single-strip tape,
  two such tapes differing by 4.4e-06. `AcousticSEM3D` with a rim int8 ring
  goes from 3.4e-04 to 9.8e-07 (the tape 1.0e-06). The coupled path's solid
  rings carry no copy: there rim int8 goes from 7.8e-05 / 1.1e-04 / 2.7e-04 (vp
  / vs / rho) to 3.8e-05 / 1.1e-04 / 2.6e-04 and full int8 from 7.1e-04 /
  8.9e-04 / 1.0e-03 to 3.4e-05 / 1.0e-04 / 2.6e-04. On eager,
  `AcousticSEM3DDeformed` already ringed `u` alone, so there the copy adds
  memory: an int8 ring takes 456 MB instead of 430 MB (rim) and 656 MB instead
  of 549 MB (full) on the 41 x 41 x 65 grid, for a gradient against `Full()` of
  1.6e-07 instead of 3.5e-05 and 1.8e-07 instead of 1.5e-04.
  `AcousticSEM2D` and `AcousticSEM2DDeformed` (eager only) keep the copy too:
  an int8 ring moves their vp gradient against `Full()` (float64, 49 x 65) by
  1e-15 instead of 1.1e-04 (rim) and 2.2e-04 (full). Their ring holds `u`
  alone, so the copy adds memory: a forward and backward of `AcousticSEM2D` on
  the 97 x 193 grid over 1500 steps peaks at 22.1 MB instead of 18.8 MB (rim
  int8) and 54.4 MB instead of 37.5 MB (full int8), float32, on an A100 and an
  RTX 6000 Ada alike (`AcousticSEM2DDeformed` 0.6 MB above both), in 0.94 to
  1.05 times the time on the A100 and 0.99 to 1.04 on the Ada.
- SEM: the per-step scale of an int8 node ring (its largest |field|, per shot)
  is reduced by one block per 2048 ring nodes, at most 1024 per shot, instead
  of one block per shot; the scales are bitwise those of before. With an int8
  ring a forward and backward took 1.10 to 3.77 times as long as with an fp32
  ring on an A100 and 0.95 to 2.23 times on an RTX 6000 Ada, and now takes
  0.96 to 1.11 and 0.96 to 1.07 times (the grids above; the potential form,
  the coupled path and `AcousticSEM3D`, single domain and an `AcousticSEM3D`
  DD pair, full band and rim). `AcousticSEM3D` with a full band on the A100:
  0.61 s -> 0.17 s, its scale kernel 458 ms -> 5.5 ms of GPU time.
- Core C ABI 5 -> 7 (with `single_step_launch` above): the forward and
  backward input structs of the SEM
  acoustic, fluid-solid and 3-D C-PML entries end with `band_edge_idx` (the
  order a bf16 / int8 node ring is stored in: `band_idx` with its `n` nodes
  on the model first, whose copy the ring's kernels find by position;
  `band_idx` keeps its own order) and `band_edge` (the copy, `(nt, B, n)`
  fp32); their memory-ring fields stay and must be empty. A core built from
  an older tree is refused.
- `location_interp`: the grid points and weights of off-grid sources and
  receivers are computed on whole arrays instead of point by point, with the
  same points in the same order and the same weights to the bit. Building
  them for 32 shots x 320 receivers with `'hicks'` took 2.3 s of host time on
  every call; it now takes 0.02 s.
- SEM: `PropSEM(ElasticSHSEM2DDeformed)` with `impl=None` on a CUDA device
  now runs `impl='c'` (it ran eager), and with a C-PML its default memory there
  is `BoundarySaving()`. Wavefield snapshots, a `PlaneWave` source and second
  derivatives need `impl='eager'`, as on the other classes with CUDA kernels.
- Docs: the SEM user guide is split into five pages. `user-guide/sem.md` keeps
  the solver call, meshes, models, sources, receivers and snapshots;
  `sem-memory.md` has eager speed, shot batching and boundary saving,
  `sem-physics.md` the plane waves, anisotropy, attenuation, SH and Biot,
  `sem-parallel.md` the domain decomposition, and `sem-validation.md` the
  comparisons with SPECFEM2D and SPECFEM3D, the Biot checks, the
  boundary-saving and multi-GPU measurements and backend parity. The
  implementation notes (ring and tape layout, the CUDA driver modules, how the
  domain decomposition matches the single-domain adjoint, the attenuation
  memory updates and the nonlinear fit, the sea-floor coupling in the C-PML,
  the plane-wave loads, the Biot discretisation and its CUDA kernels) move to
  the new developer page `dev/sem_internals.md`. `sem.md` gains a "Choosing an
  equation" section with a table of what each class runs on `impl='c'` (boundary
  saving, shot batch, domain decomposition, illumination). Links into the old
  page's sections point to their new pages.
- **SEM: a grid model is read onto the GLL nodes as the mean of its bilinear (3-D trilinear)
  interpolant over each node's share of the mesh**, not as its value at the node. Along each
  line of nodes the shares tile the line, each as wide as its node's quadrature weight, so
  through the transpose every grid sample collects exactly its share of the gradient on a flat
  mesh, whatever the size of the elements (0.89 to 1.09 times in a doubling brick). Read at the
  nodes, which crowd towards the element faces, the sample mid-element collected 1.42 times its
  share per axis and its neighbours 0.75 times, a checkerboard of the element size in every
  SEM gradient. A step between grid rows no longer moves its reflection with where it falls
  between the nodes (against a converged reference, 6-22% off and up to 3.2 ms late before,
  4-6% within 0.4 ms now). The shares are not centred on their nodes (by up to 0.0134 of the
  element at `n_order=4`), so a smooth model's records move by 1e-4 (acoustic) to 5e-4
  (elastic) against the same model given at the GLL nodes, more on taller elements.
  GLL-native models are untouched. The multi-GPU strips read through the same tables,
  bitwise. User guide: *Reading a grid model*.
- `PropSEM(interface_elements=...)` without `interfaces` is refused; it was ignored. Counts
  that do not sum to the model's rows are no longer refused: they grade the mesh.
- Docs: the pure-qP VTI / TTI derivation page moved from the user guide
  (Core concepts → Equations) to the API reference as
  `api/equations/acoustic_vti.md`, where it now also carries the class
  reference of `AcousticVTI`, `AcousticTTI` and their Born equations.
- `PropSEM`: three refusals now name the classes that would do. An `abcn` for
  a class without a C-PML lists the classes of the same medium that take one
  (for `ElasticSEM3D`: `ElasticVSSEM3D`, `ElasticVSSEM3DDeformed`, and that
  they are another formulation); a `topography` on a flat-mesh class names its
  curved-mesh class; a `shape` of the other dimension lists the counterparts.
  The messages keep their previous text and add to it.
- Examples: the Wavefields and Anisotropic notebook groups repeated the
  per-equation notebooks under FD equations and are folded into them. Ten
  notebooks are removed (04, 05, 06, 10, 16, 28, 29, 30, 40, 62); what only
  they showed is now a section of the FD notebook of the same equation: the
  two attenuation switches and the loss with distance (69 `ViscoAcoustic`),
  `Qp` and `Qs` one at a time and the constant-Q band (75 `ViscoElastic`),
  viscosity and the slow wave (77 `Biot`), a shear-only interface
  (72 `PseudoelasticP`), and the shear artefact with the δ = ε disk around the
  source (71 `AcousticVTI1st`; the disk has to be about two wavelengths wide,
  an 8-cell disk does not remove the artefact). The other Wavefields notebooks
  become "Wavefield topics", joined by elastic TTI in 3-D (27); pure-qP LSRTM
  (34) moves to Imaging. The notebook counts on the Examples page are
  corrected.

## [0.3.7] - 2026-12-02

### Fixed
- Apple GPUs (MPS): sweep runs there on the eager backend. MPS has no
  float64, and 0.3.6 cast device tensors to float64 in several places, so
  every generated equation failed at construction with
  `RuntimeError: Undefined type Double` (the stencil taps were cast before
  they were moved to the CPU), and so did the qP family, `PseudoelasticP`,
  `ViscoElastic`, every SEM run with topography, every Biot SEM run and SEM
  illumination. The float64 setup work now runs on the CPU and returns in the
  caller's device and dtype, keeping the autograd graph; float64 work inside
  the time step stays on the device where the device has float64 (CPU, CUDA:
  unchanged) and moves to the CPU on MPS (`sweep._float64.float64_device`);
  SEM illumination sums in float32 on MPS (`accumulate_dtype`). CPU and MPS
  agree to float32 round-off (record 2e-7, gradient 8e-8). A test guard,
  `NoDeviceFloat64`, raises on any float64 tensor on a non-CPU device, so a
  CUDA run catches what would fail on MPS. Measured on an M3 Max (36 GB),
  42 of the 62 notebooks run to the end on MPS; the ones that need
  `impl='c'` or several NVIDIA GPUs stop at the top with a message
  ([Installation, macOS](https://sweepx.deepwave.group/solver/getting-started/installation/#macos-apple-silicon)).
- `impl='c'` gradients with more than one shot: `Acoustic3D`'s wavelet
  gradient and `ElasticTTI2nd`'s rho gradient (CUDA and host core). The two
  per-source kernels behind them (`accumulate_source_grad_3d`,
  `tti2nd_rho_grad_source_correction`) read the shot from `blockIdx.y` and the
  source from `blockIdx.x`, while their launch grid puts the shot in
  `blockIdx.x` and the source in `blockIdx.y * blockDim.x + threadIdx.x`, as
  every other per-source kernel does; only shot 0 was visited. The Acoustic3D
  wavelet gradient of every later shot stayed zero, and the source-cell term of
  ElasticTTI2nd's rho gradient was added for shot 0 only. Both kernels now use
  the launch grid's layout. Two shots against eager (relative L2): Acoustic3D
  wavelet gradient 0.51-0.54 before, 2-4e-3 after (one shot: 3-4e-3);
  ElasticTTI2nd rho gradient 0.47-0.89 before, ~1e-6 after. Single-shot
  gradients, and every other gradient of a multi-shot run, are bit-identical.
- On torch 2.6 to 2.8 a compiled eager step with its CPML memories on the
  absorbing strips -- `EagerOptions(cpml_strips=True)`, and now the 3-D default
  -- raised `InternalTorchDynamoError` ("unexpected keyword argument
  'dynamic_attributes'") from inside Dynamo, past the compile fallback: their
  Dynamo fails on the slice of a `NamedTuple`, with which each strip-held field
  was rebuilt. The fields are rebuilt field by field now, and the step
  compiles there (3-D gradients through Inductor on a GPU matched the
  uncompiled step to 1.3e-6). The same tensors make the same `Strips`, so
  other torch versions trace the same graphs as before.
- A core build killed midway (SIGKILLed by a timeout, a restarted notebook
  kernel, a cancelled job) no longer hangs every later build in the same
  extension directory. Its lock file stayed behind, and the next process
  waited on it until someone deleted it by hand; with `impl='auto'` building
  the host core on a CPU device's first run, that could be any CPU run. The
  lock (staging, CUDA core, host core) now names its holder, and a waiter on
  the holder's machine removes it once that process has exited; the process
  that takes the lock then checks the holder's work instead of assuming it was
  done. On Linux ninja runs under a launcher that has it SIGTERMed when the
  process that started it dies, so when that process alone is killed (a
  subprocess timeout, `kill -9`) its compilers stop instead of running beside
  the next build. A holder on another machine is still waited on.
- The eager default, `memory=Ckpt` with `torch.compile` on, no longer fails the
  first forward of a CPU process in grad mode with "PyTorch's device state was
  initialized in the forward pass of a Checkpoint" -- on
  `PropTorch(impl='eager')` and on `PropSEM(impl='eager')`'s vmapped
  multi-shot rollout. When a GPU is visible, Dynamo initializes CUDA on the
  first trace of a process, of a step on CPU tensors too, and that trace ran
  inside the first checkpointed chunk, whose forward refuses it. It showed
  where nothing had asked for the GPU before, a tree without a shipped core and
  with `TORCH_CUDA_ARCH_LIST` set; the second call passed. A compiled step now
  brings CUDA up before the checkpoint, as the trace would have (no context, no
  device memory).
- The process-group timeout that `ModelParallel`'s sub-groups inherit is read
  off the default group's CPU backend (the CUDA one only for an NCCL-only
  group). It used to ask the CUDA backend whenever torch saw a GPU: under gloo
  that initialised CUDA in every rank on a GPU host, and with
  `init_process_group("cpu:gloo", timeout=...)` the lookup failed, so the DD
  collectives ran on torch's 30-minute gloo default instead.
- **Lossy boundary storage (`storage_dtype='int8'` / `'fp16'`) no longer mixes
  the shots of a batch.**  The saved boundary band is quantized in blocks of
  256 cells, one FP32 scale each, and the blocks were cut out of a timestep's
  band for the whole batch: where a shot's band on a face is not a multiple of
  256 cells (most grids), one block held the end of one shot and the start of
  the next, so a shot's gradient depended on the other shots in its batch,
  most of all on a much louder one (2-D, int8: 2.5e-3 of the gradient's
  maximum at equal amplitudes, about int8's own error, and 0.38 with the other
  shot 1000x louder).  Each shot is now blocked on its own, on `impl='c'`
  (2-D and 3-D, gpu / cpu / disk storage, DD tiles included) and on the eager
  backend, and a shot's gradient is the same bit for bit alone or in any
  batch.  Single-shot calls and grids whose bands are whole blocks give the
  same bits as before.  `impl='c'` memory is unchanged (its scale buffers were
  already sized per shot); the eager ring pads each shot to whole blocks, at
  most 255 cells per shot and field per step.  JAX (where fp16 is a plain cast)
  and SEM (one scale per field, step and shot) were not affected.
- **A propagator runs a smaller batch after a larger one with lossy boundary
  storage.**  Its boundary buffers keep the larger batch and are narrowed per
  call, but the quantization took its cell count from the full, larger step:
  3-D stopped with an error that blamed `tangent_pad`, and 2-D quantized the
  staging of the shots the call no longer had, left over from the previous
  call (up to 7.5e-3 of the gradient).  Only the call's own shots are
  quantized now, and the saver checks each face's batch, cells per shot and
  scale layout separately and names the one that disagrees.
- The staged-copy bounds check (`SWEEP_BOUNDARY_BOUNDS=1`) took a boundary
  buffer's size from its element count. After a larger batch the buffers are
  narrowed to the call's shots and keep the larger batch's step pitch, so a
  host-staged smaller batch stopped with "boundary staging out of range"
  although its copies stayed inside the buffer. A copy is now bounded by the
  buffer's outermost extent.
- The 2-D `AcousticVRZ` boundary-saving backward (`impl='c'`) reconstructs the
  row next to a domain-decomposition cut face. The reverse step skipped the
  outer row of the physical box on every face, but a cut face has no saved
  strip to restore that row from, so it kept a stale value and the gradient
  came out 0.7-24% off the full-storage one, at every spatial order.
  `ModelParallel` refuses the 2-D VRZ, so only a compiled call given
  `cut_face_mask` directly reached it. The reconstruction box now stops at the
  cut face, as `AcousticVRZ3D`'s does.
- **`ElasticTTI2nd` boundary saving no longer reads outside its
  reconstruction buffers on a thin absorbing layer.**  The replay's stress
  kernel (`tti2nd_stress_kernel_nopml`) covered `[abcn + 1, n - abcn - 1)`,
  and its forward-difference taps reach `M - 1` cells back and `M` forward,
  so for `abcn <= M - 2` (`M = spatial_order // 2`) it read before / after
  the buffers in z and into the neighbouring row in x.  Below `abcn = M - 2`
  those values reached the gradients: guard regions of NaN around the buffers
  made every gradient NaN; on the host core two identical runs gave NaN
  against ~1e25; on CUDA the result depended on what the allocator had put
  next to the buffers -- zeros in an isolated run, but inside the test suite
  the order-8 gradients came out with a relative L2 error of 60-370.  At
  `abcn = M - 2` the value read was unused (one row past the end;
  compute-sanitizer still flags it).  The kernel now also skips the outer
  `M`-cell halo, which the forward stress kernel never writes: no
  out-of-bounds read at any `abcn`, and with `abcn = 0` the reconstruction
  retraces the forward exactly (gradients vs `Full()` ~1e-6 relative; they
  were up to 4.5e-2 off at order 4 and 7.7e-2 at order 8 over 100 steps on
  a 21x23 grid, even where the stray reads found zeros).  Results for
  `abcn >= M - 1` are bit-identical.
- **Eager chunk checkpointing no longer slows calls down for nothing.** A
  solver built with `Ckpt(mode="chunk")` cut every rollout into chunks, also
  a call autograd does not record, and every chunk prepared the models again
  (`Equation.prepare_models`), in its forward and in its recompute. For
  `ElasticTTI` and `ElasticTTISG`, whose preparation rotates the stiffness
  tensor, a call without gradients ran 3x slower than under `Full()`, and the
  preparation took about 60% of a gradient's time. A call without gradients
  now takes the plain rollout, as under boundary saving, and the chunks take
  the models prepared once per call (autograd keeps them, as it does under
  full storage): on a V100 at 1024², nt 2000 their checkpointed gradients are
  2.6-2.8x faster, with the same peak memory. Gradients agree with full
  storage to fp32 rounding.
- **`Acoustic` and `ViscoAcoustic` run the same CPML on a CPU and on JAX as on
  a GPU.**  Only a CUDA device built their FD-order first-derivative kernels;
  elsewhere the CPML terms fell back to `torch.gradient` / `jnp.gradient`,
  second order (one-sided at the grid edges) whatever `spatial_order`.  The
  interior scheme was the same, the absorbing layers were not: a CPU or JAX
  record was 8.6e-5 (`Acoustic`) or 8.2e-5 (`ViscoAcoustic`) off the same run
  on a GPU, against ~1e-6 of fp32 round-off, and at `abcn=30` the `Acoustic`
  CPML reflected 3.7× as much.  The kernels are now built on every device and
  backend; GPU results are unchanged bit for bit, CPU and JAX results move by
  ~1e-4 onto them, and on a CPU the eager boundary-saving ring takes in M
  cells, as on a GPU.  A compiled CPU forward+backward takes 10-15% longer, an
  uncompiled one 1.5-1.9× as long: the kernels are 5×5 squares, applied as a
  full `conv2d` when not compiled.
- **Recursive checkpointing of the staggered family no longer costs O(nt²).**
  `Ckpt(mode="recursive", count=...)` on `Elastic`, 3-D `Elastic`, `ElasticVRR`,
  `ViscoElastic`, `DASMu` and `DASMu3D` (`impl="c"`) replayed from the nearest
  checkpoint at every reverse step, about nt²/(2·count) forward steps in all:
  a 1024², 3000-step `Elastic` gradient took 40× as long as `Ckpt(mode="chunk")`
  on an H100, and the gap grew with nt.  The staggered skeleton now bisects each
  checkpoint segment like the acoustic one (about log₂ of the segment length
  replays per step), which brings it back to roughly twice the chunked mode.
  Gradients are bit-identical to before; the price is one extra replay state
  per bisection level (log₂ of the longest segment), handed over by the
  propagator like the acoustic family's (`cuda_layout.recursive_state_depth`).
- **`AcousticCurvilinear` runs the same scheme on a CPU as on a GPU.** Its
  curvilinear Laplacian takes the first derivatives `p_η` and `p_ξη` in the
  interior, and only a CUDA device built the FD-order first-derivative kernels:
  elsewhere they fell back to `torch.gradient`, second order whatever
  `spatial_order`.  A CPU run therefore solved a lower-order scheme (at
  `spatial_order=4` its Laplacian of a plane wave was 2-20× less accurate) and
  its record was 7e-3 off the same run on a GPU, against ~1e-6 of fp32
  round-off.  The kernels are now built on every device and for `backend='jax'`
  as well; GPU results are unchanged bit for bit.

### Added
- **Sources and receivers between grid points**: `PropTorch(...,
  location_interp='linear' | 'hicks', hicks_halfwidth=4)` takes fractional
  `(x, [y,] z)` grid indices. Each point is spread over the grid points around
  it (bilinear/trilinear, or the Kaiser-windowed sinc of Hicks 2002 on
  `2 * hicks_halfwidth` points per axis); on `impl='c'` and `'eager'`, every
  memory strategy, one shot, several shots and encoded shots. A point on the
  grid stays one point, so whole-index runs are unchanged bit for bit. On a
  homogeneous 2-D model the median misfit of off-grid receivers to the analytic
  solution was 1.0 % (15 Hz) and 2.8 % (25 Hz) with `'hicks'`, the same as with
  every point on the grid (0.8 %, 2.9 %), against 14 % and 23 % rounded to the
  grid. Weights that would fall beyond a free surface, above the topography or
  outside the padded grid raise. Not on `PropJax`, curvilinear grids or domain
  decomposition. Docs: `docs/user-guide/propagators.md#location-interp`;
  notebook 86 (*Wavefields*); the agent skill's conventions and
  `references/propagators.md`.
- **From-scratch notebooks** (new *From scratch* section of the examples,
  78–85): an acoustic finite-difference simulator and FWI written step by step
  in plain PyTorch, for readers new to FWI. Finite-difference weights and the
  2-D Laplacian; time stepping, the CFL limit and numerical dispersion; a
  damping layer and the free surface; a batched forward function; the gradient
  by autograd with a finite-difference check; a hand-written adjoint that
  matches autograd to rounding error; an inversion of Marmousi; gradient
  checkpointing and the same problem solved with `Acoustic`.
- **FD equation notebooks** (new *FD equations* section of the examples): one
  notebook per finite-difference equation, each with a parameter cell for the
  source and receiver types, the list of what the equation accepts, wavefield
  snapshots, shot gathers, and its Born and 3-D versions where they exist. Notebook 63
  (`Acoustic`: a marine model with a salt dome, surface and borehole lines,
  free surface, `AcousticBorn`, `Acoustic3D`, Marmousi), 64 (`Elastic`: a land
  model with a weathering layer, explosion and vertical and horizontal forces
  on `vx` / `vz`, `ElasticBorn`, `Elastic3D`) and 65 (`DASZhao`: surface and
  borehole fibres next to geophones, straight and helical fibres, `DASMu` with
  a free surface, `DASZhao3D`), and 66–77 for the rest: `Acoustic1st`
  (up/down separation on ocean-bottom nodes), `AcousticVRZ` / `AcousticVRR`
  (density-only reflections, `AcousticVRZ3D`), `AcousticCurvilinear`,
  `ViscoAcoustic` (a gas cloud), the pure-qP `AcousticVTI` / `AcousticTariq` /
  `AcousticTTI` (with `AcousticTTIBorn`), `AcousticVTI1st` (with the 3-D form),
  `PseudoelasticP`, `ElasticVRR`, `ElasticCurvilinear`, `ViscoElastic`, the three
  elastic TTI discretisations, and `Biot` (slow waves at a brine–gas contact).
- `impl='c'` runs `AcousticVTI`, `AcousticTTI`, `AcousticVTIBorn`,
  `AcousticTTIBorn`, `ElasticBorn` and `ViscoAcoustic` on a CPU device: the
  host core now builds every `PropTorch` equation (only the SEM kernels stay
  CUDA-only). The visco-acoustic spectral step runs its 2-D FFT on pocketfft
  (header-only, BSD-3, `csrc/host/third_party/pocketfft`) in the host core;
  cuFFT stays on CUDA. The six run their kernels on the plain virtual-grid
  launcher (no SIMD row split yet). Each matches eager on the CPU as closely
  as the CUDA core does (ViscoAcoustic and ElasticBorn within 2.5e-6 of the
  CUDA core), and is bit-identical run to run and at any thread count. The
  CUDA core's machine code is unchanged (SASS and register use of the touched
  translation units identical on sm_70-sm_90). The visco-acoustic cuFFT work
  area is now sized by the core of the model's device.
- Domain decomposition of the eager propagator: `ModelParallel(prop, mesh,
  exchange_steps=...)` with an `impl="eager"` propagator runs one tile per
  rank -- x strips in 2-D, an x/y tile grid in 3-D -- by autograd alone -- each tile is the single-domain eager
  rollout on its owned columns plus a halo, and every `exchange_steps` steps
  a differentiable exchange (one NCCL message per neighbour, called directly)
  replaces the halo with the neighbour's columns, so `loss.backward()` gives
  the model and the wavelet gradients on the full tape or under chunk
  checkpointing. Which state tensors a tile exchanges, and how wide a halo it
  needs, are probed from the step's dependency structure at the first call,
  and a self-check compares the tiles with the global grid; grid-shaped
  tensors on the equation (CPML profiles, topography rows, a new equation's
  own) are cut per tile, so any equation whose step is local in x is admitted
  without DD code of its own, and one that is not is refused with the reason.
  The step's backward must be additive in the cotangent (checked): the qP
  equations' default `s_gradient='adjoint'` is refused, `'frozen'` and
  `'exact'` are admitted; `ViscoAcoustic` and `PseudoelasticP` are refused as
  non-local; every other FD equation is admitted.
  The call and the gradient semantics are the stepped `ModelParallel`'s
  (global models replicated: this rank's tile of the gradient, zero
  elsewhere; or each rank's tile of the models), plus the wavelet gradient,
  complete on every rank. Weak-scaling efficiency on 4 V100s: 3-D acoustic
  128³-176³ per GPU 101-109% against a single domain with a PML on every face
  (a tile pays its outer pads only; 4-21% more per computed cell), 2-D
  acoustic 1000² 83-90% and elastic 800² 81-89% with `exchange_steps` 8-16
  (`docs/user-guide/parallel.md`). Refused: boundary saving, the CPML strips
  layout, custom gradients. `balance=True` (off by default) cuts the tiles so
  each computes the same width, pad included; 3-5% faster on 4 V100s with a
  32-cell pad, no gain or a 3% loss otherwise.
  `sweep.parallel.eager_dd`, `sweep.parallel.nccl_direct`; `test/test_eager_dd.py`.
- `PseudoelasticP` (alias `PureP`): the pseudoelastic pure P-mode wave
  equation of Sun and Alkhalifah (2021, Geophysics 86, T469), 2-D, eager
  only. `Elastic`'s staggered-grid step with the particle velocity projected
  onto its curl-free part after every velocity update (two 2-D FFTs each
  way), so it carries no S wave and no conversions and runs on the P-wave
  grid, while the PP reflections keep the elastic amplitude variation with
  angle through the shear modulus in the stress update. The projector is
  built from the exact symbol of the stencil, so with `vs = 0` it reproduces
  `Elastic` to round-off; with `free_surface=True` the grid is mirrored about
  the surface inside the projection (needs water along the surface row).
  Boundary saving, per-edge free surfaces, topography and `impl='c'` are
  refused. Docs: `docs/api/equations/pseudoelastic_p.md`; notebook 62
  (`Elastic` vs `PseudoelasticP` snapshots on a three-layer model; acoustic vs
  pure P-mode on a shear-only interface).
- `ModelParallel(prop, mesh, halo="ipc")`: the domain-decomposition halo
  strips can travel by CUDA peer-to-peer through torch symmetric memory
  instead of NCCL `batch_isend_irecv`. The sender writes straight into the
  neighbour's receive buffer and signals it on the stream, so no
  `torch.distributed` call is made per step; results are bit-identical. On
  two A100s the per-step cost of 2-D problems dropped by 40-60 % (3-D ones
  are compute-bound and gain a few per cent). Single-node CUDA tile groups
  only; it refuses, rather than falls back, where it cannot run.
- **`sweep.autodiff`: Jacobian-, Gauss-Newton- and Hessian-vector products in
  one call.** `jacobian_vector_product`, `gauss_newton_vector_product` and
  `hessian_vector_product` take a propagator, its inputs, one direction per
  model (`None` holds a model fixed: no gradient is taken of it, so the
  background of an `impl='c'` Born equation stays detached) and any
  twice-differentiable loss of the record. `route="auto"` takes the exact route
  where there is one -- forward mode (reverse over forward for H h) on the
  uncompiled eager step with `Full()` -- and a central difference of two
  gradients (two forwards for J h) with every other impl and memory strategy and
  with `ModelParallel`, whose ranks take one step; `route="double_backward"` or
  `"difference"` forces one. One H h on a 100 x 200 grid with 1000 steps (4
  shots, V100) took 7.3 s and 5.3 GiB by double backward, 27 s and 3.3 GiB by
  reverse over forward (2.8e-6 off the exact product), 0.95 s and 127 MiB as a
  difference with the eager defaults (compiled step, `Ckpt()`; 2.1e-3 off) and
  0.13 s and 7 MiB with `impl='c'` and boundary saving (1.3e-3 off). The qP
  equations refuse the Gauss-Newton and Hessian-vector products and differences
  (new `curvature_refusal()` and `difference_refusal()` hooks): where epsilon
  differs from delta their record and gradient are not smooth functions of the
  model, and the `'exact'` gradient moves by tens of percent between float32
  and float64.
- **`sweep.autodiff.hessian_vector_products`: K Hessian-vector products in one
  call**, the directions stacked on a leading axis. Where the equation takes a
  model per shot (the 2-D `Acoustic`, `Elastic`, ...), they run as copies of the
  survey, each with its own models, so one forward and one double backward (one
  dual forward for `'forward'`, one gradient for `'difference'`, also with
  `impl='c'`) give all K; `batch` bounds the copies per call. All 600 columns
  of the Hessian of a 20 x 30 model (one shot, 400 steps, V100) took 12 s by
  double backward with `batch=150`, against 2.9 s a column one call at a time
  (29 min) and 0.58 s with `is_grads_batched=True` (5.8 min: its legacy vmap
  loops per direction inside the convolutions' derivatives), and 0.55 s as
  `impl='c'` differences. New `sweep.operators.torch.slice_stencils()`: inside
  it the uncompiled step runs its stencils as the shifted slices
  `torch.compile` runs, the same values; a double backward then holds a graph
  three to four times smaller at 1.4 to 1.7 times the time (the 600 columns:
  19 s and 1.6 GiB against 12 s and 6.0 GiB at `batch=150`, 9.8 s and 3.1 GiB
  at `batch=300`), for a batch of directions that memory bounds. Nothing
  switches to it by itself.
- **Forward-mode AD (Jacobian-vector products) through `impl='eager'`.** With
  `memory=Full()` and `EagerOptions(use_compile=False)`, models passed as dual
  tensors (`torch.autograd.forward_ad.make_dual(vp, h)`) give the record's
  tangent J h -- the Born record of `h` -- for every eager equation, with no
  Born equation and no autograd tape: `EdgePadding`, the receiver footprint
  gather and the `ViscoElastic` GSLS strengths gained their `jvp`. On a
  100 x 200 grid with 1000 steps (4 shots, V100) J h took 11 s and 32 MiB
  (`Acoustic`; `Elastic` 14 s and 51 MiB), against 70 s and 7.6 GiB (93 s and
  17.6 GiB) for reverse mode twice, the only eager route before. With the models
  also requiring grad, the gradient of `<d, s.detach()> + <s, r.detach()>`
  (s = J h, r the residual) is the exact Hessian-vector product from first
  derivatives (`test/test_forward_mode_ad.py`). Like a difference of gradients,
  forward mode differentiates the gradient the propagator returns; on the
  outermost ring of model cells, whose gradient is the cropped one
  (`EdgePadding`), it gives a product that is not symmetric and double backward
  the symmetric one, so keep a direction off that ring when comparing the two.
  `AcousticVTI` and `AcousticTTI` carry J h with `s_gradient='exact'`; with
  `'adjoint'` and `'frozen'` (whose tangent would be the linearisation with S_n
  held fixed) they refuse a dual tensor, and their Born pair refuses one in
  every mode (its scattered field takes S_n from its own gradient, so at mp = 0
  a tangent would propagate it elliptically). `ViscoAcoustic`'s Q tangent holds
  the fractional exponent fixed, as its gradient does.
- **Notebook 46, Hessian-vector products**, with `sweep.autodiff`: the exact
  product by double backward (eager, uncompiled) and in forward mode (reverse
  over forward), the difference of two `impl='c'` boundary-saving gradients with
  a scan of `rel_step`, the Gauss-Newton product, and the exact product as a
  first-order gradient of the Born system, which runs with `impl='c'` and
  boundary saving (and with the compiled eager step) at about the cost of two
  gradients: a fraction of a second against seconds and gigabytes for the double
  backward on the same model. It assembles the full Hessian and the Gauss-Newton
  matrix of a small model with `hessian_vector_products`. The user guide
  (*Propagators*, "Second derivatives") and the Agent Skill describe the routes.
- **`sweep.symbolic`: write a wave equation as a PDE, get an eager equation
  class.** `PDE([Eq(p.dt2, vp**2 * laplace(p))], name=..., free_surface="zero")
  .build(ndim=2)` writes the class as Python source (`PDE.source`, `PDE.export`)
  and runs through `PropTorch(impl="eager")` with autograd gradients,
  `torch.compile`, eager boundary saving and `cpml_strips`. Supported: second-order
  fields, any number of them coupled, right-hand sides linear in the fields with
  model-only coefficients on per-axis second derivatives (`p.dz2`, `p.dx2`,
  `laplace(p)`) or on fields; C-PML on every second derivative; a pressure-release
  free surface (flat, per edge in 2-D, topography). First-order staggered-grid
  systems: `Field("vx", time_order=1, stagger="x")`, `Eq(vx.dt, ...)`, each
  right-hand side a model-only coefficient times first derivatives of the other
  fields, taken as forward or backward staggered differences from the fields'
  declared positions; C-PML (`cpmls`) on every derivative; the step's sub-steps
  double as the `interior_substeps` of eager boundary saving; no free surface
  yet. A first-order equation may add dissipative terms, a model-only
  coefficient times second derivatives of its own field (`nu * laplace(vx)`,
  `kappa * T.dz2`: unsteady Stokes flow, heat conduction), stepped explicitly
  with the second-order stencil and no CPML (stable for
  `dt <= h**2 / (2 * ndim * nu)` at spatial order 2, 0.62 times that at order
  8); such a class refuses boundary saving, naming the terms, and runs with
  `Full()` and `Ckpt()`. A 2-D generated class takes per-shot batched models,
  `(B, nz, nx)`, as `Acoustic` and `Elastic` do. `PDE.latex()` prints the
  system, and its coefficients' definitions, as LaTeX (`vp` as `v_p`, `sxz`
  as `\sigma_{xz}`, overridable). `Coefficient("mu", rho * vs**2)` is computed once per run
  (`prepare_models`); the step's products of models and `dt` (`dt/rho`) once
  per uncompiled rollout, as in the shipped equations. Anything else raises
  when the PDE is built. Restating `Acoustic` / `Acoustic3D` reproduces them bit
  for bit, record and gradient, with the same peak memory; restating
  `Acoustic1st` bit for bit uncompiled, the 2-D `Elastic` too but for its `rho`
  gradient (~1e-8: it computes `dt / rho` twice), the 3-D `Elastic` record bit
  for bit and gradients to ~4e-7. Docs page *Symbolic PDEs*;
  `test/test_symbolic_pde.py`, `test/test_symbolic_first_order.py`.
- **`sweep.operators.Derivative`: a finite-difference derivative of any order
  along one axis.** `Derivative(order, accuracy, ndim, stagger=None)`, called
  as `d.dx(u, h)`, takes stencil weights from Fornberg's recursion in exact
  rational arithmetic (`sweep.scalars.fd_weights`, `fd_stencil`): centred for
  any order, or half a cell forward or backward for an odd order (the
  staggered-grid convention). Order 2 centred is bitwise the second derivative
  of `separable_d2_2d/3d` in float32, where it takes the equations' zero-sum
  float32 coefficients (float64 keeps the exact weights), and order 1
  staggered is bitwise `StaggeredDerivative`; mixed derivatives compose
  (`d.dz(d.dx(u))`). It runs
  as a conv uncompiled and as fused slices under `torch.compile`, with no
  absorbing layer. `test/test_fd_derivative.py`.
- **`sweep.symbolic`: derivatives of order 3 and higher.** `u.dx3`, `u.dz4`,
  `u.deriv("x", 4)` or a chain (`u.dx2.dx2`), taken with
  `sweep.operators.Derivative` where the result lands on the field updated. A
  second-order equation takes even orders of any field (a plate's flexural
  waves, `u_tt = -kappa * (u.dx4 + u.dz4)`). A first-order system takes odd
  orders of the other fields as staggered differences, and even orders of the
  field itself as dissipative terms (hyperdiffusion). None gets a CPML
  correction. Odd derivatives in a second-order equation, odd derivatives of a
  first-order field in its own equation (Airy, KdV) and mixed derivatives
  raise. Against their Fourier solutions, flexural waves converge as `dt**2`
  and hyperdiffusion as `dt`. The flexural gradient matches finite differences.
  `Ckpt()` and `BoundarySaving()` work, and the step compiles as one graph.
  `test/test_symbolic_high_order.py`.
- **`sweep.symbolic`: damping and coupling terms in first-order systems.** A
  field without a derivative times a model-only coefficient: the field itself
  (`-r / ts`, a relaxation, stepped with the trapezoidal rule, stable for any
  `dt`) or another field at the same position (`- r` in a stress equation,
  read at the time centre of the step: the mean of its values before and after
  its update when it is updated earlier in the same sub-step). Memory-variable
  attenuation can now be written: the GSLS system of `ViscoElastic` reproduces
  it to float32 round-off, record and gradients. A damping refuses
  `BoundarySaving()`. `test/test_symbolic_local_terms.py`.
- **`sweep.symbolic`: damping in second-order equations.** `p.dt2 + eta *
  p.dt = ...`: the field's own first time derivative times a model-only
  coefficient, taken centred in time (second order in `dt`). Sponge and
  Rayleigh damping, the telegraph equation. At `eta = 0` the class is the
  undamped one bit for bit. A damping refuses `BoundarySaving()`.
  `test/test_symbolic_second_order_damping.py`.
- **`sweep.symbolic`: first, mixed and model derivatives in second-order
  equations.** `p.dx`, `p.dz.dx` and `rho.dx`, taken as `AcousticTTI` takes
  its mixed term (centred, the first derivative stretched by the CPML of
  `p.dx2`). Variable density, `vp**2 * (laplace(p) - grad(rho).grad(p) /
  rho)`, and TTI can be written: elliptic TTI matches `AcousticTTI` at
  `epsilon = delta` to 2.4e-6. A first or mixed derivative needs the field's
  second derivative along that axis. `cpml_stretch` in `equations/_cpml.py`
  reads strip-held memory. `test/test_symbolic_mixed_derivatives.py`.
- **`sweep.symbolic`: memory fields in second-order systems.** A first-order
  field without a stagger, `Field("r", time_order=1)`, next to second-order
  fields: `p.dt2 = vp**2 * (laplace(p) + r)`, `r.dt = -r / tau + k *
  laplace(p)`, a standard linear solid. The memory field sits at the half time
  levels and the second-order fields read the mean around their time (second
  order in `dt`). It takes no derivative of its own; the class refuses
  `BoundarySaving()`. `test/test_symbolic_mixed_order.py`.
- **Agent Skill for AI coding assistants** in `skills/sweep-solver/`
  ([agentskills.io](https://agentskills.io) format): a `SKILL.md` entry point
  plus on-demand references (equations, propagators, boundaries, gradients,
  imaging, SEM, parallelism, CLI and datasets, generated API signatures) and
  two helper scripts, `check_env.py` and `stability_check.py`.  Claude Code,
  Codex, Claude.ai and other assistants that read the format then write
  `sweep` code with the real API.  The wheel carries it (as
  `sweep/_skill/sweep-solver`), and **`sweep skill install`** copies it to
  `~/.claude/skills/` (Claude Code) and `~/.agents/skills/` (Codex) for the
  assistants it finds, or for those named with `--for claude|codex|all`;
  with none found and none named it installs nothing and lists the options.
  `--project DIR` installs into a project, `sweep skill zip` writes the zip
  Claude.ai takes, and an existing folder is replaced only when it is this
  skill.  The docs page *AI assistants (Agent Skills)* covers the install,
  and `test/test_skill_snippets.py` runs every code block of the skill so
  its examples cannot fall behind the API.
- **`ViscoElasticVSSEM3D`, `ViscoElasticVSSEM3DDeformed`: visco-elastic attenuation on the
  3-D SEM.** The GSLS of `ViscoElasticVSSEM2DDeformed` on `ElasticVSSEM3D` (Hex8) and
  `ElasticVSSEM3DDeformed` (Hex27, a topography): six memory variables per mechanism, the
  models `vp, vs, rho, Qp, Qs`, the 2-D class's options, all five models differentiable,
  `Q = inf` the elastic step bit for bit; with the C-PML, the 3-D classes that combine
  attenuation, a topography and absorbing boundaries. A point force in a whole space matches
  the visco-elastic Green's function (the elastic one with the GSLS complex moduli) to
  0.7e-3 to 1.2e-3 in relative L2, where the attenuation changes the records by 12% to 47%
  (`test/sem/test_sem_visco_elastic3d.py`). No boundary saving (dissipative).
- **Curved internal interfaces in 3-D: `PropSEM(interfaces=...)` on the Hex27 classes and
  `sweep.sem.build_layered_hex27`.** Each interface is `(ny, nx)` rows; the element layers
  follow the interfaces, graded linearly in every column of control nodes, and
  `layered_model` gives each layer its material. The mid-nodes lie on the interfaces, so the
  faces between the layers follow their curvature, where SPECFEM3D's internal mesher builds
  straight-sided elements; on that straight-sided mesh `ElasticVSSEM3DDeformed` agrees with
  SPECFEM3D to 3e-14 across a curved interface. A curved sea floor for
  `BiotVSSEM3DDeformed` (water and rock, each element wholly one medium) is the case that needs
  it (`test/sem/test_sem_interfaces3d.py`); notebook 61: a seamount.
- **`impl='c'` for `BiotVSSEM3DDeformed`** (core entries `sem3d_biot_forward` / `_backward`,
  `sem3d/biot3d.cu`): the 2-D Biot kernels' step with y, the flux copies advanced in groups of
  their number (one launch per group, the eager class's drag blocks), the stress divergence of
  `ElasticVSSEM3DDeformed`. Records of the thirteen receiver fields and every coefficient's
  gradient agree with eager to the run-to-run rounding for each kind of source, with the C-PML
  or an open-pore surface, water over the porous rock and the viscous memory
  (`test/sem/test_sem_c_biot3d.py`). 41^3 for 600 steps: 1.04 s and 2.4 GB against 4.20 s and
  4.5 GB on eager's defaults (A100).
- **`impl='c'` for `BiotVSSEM2DDeformed`, `BiotAnisoPermSEM2DDeformed` and
  `ViscoBiotVSSEM2DDeformed`** (the GSLS frame's memories in the stress kernel; core entries
  `sem2d_biot_forward` / `_backward`, `sem2d/biot2d.cu`): the eager step one kernel per
  sub-step -- the pressure injection and pin, the strong grad p, the stress divergence, the
  flux copies of every node advanced with the drag's exact step, the frame stress, the weak
  div q, the fluid-solid interface, the viscous memory, the C-PML on every derivative -- and
  their transposes; the gradients go on to the eight coefficients through the class's build
  and its `drag_operators`. Records of the eight receiver fields and every coefficient's
  gradient agree with eager to the run-to-run rounding for each kind of source, with the
  C-PML or an open-pore surface, through water, porous and dry regions, with the viscous
  memory and a drag tensor (`test/sem/test_sem_c_biot2d.py`); the adjoint checkpoints in
  chunks by default. 201 x 401 for 2000 steps: 1.58 s and 6.1 GB against 7.00 s and 5.7 GB
  on eager's defaults (A100).
- **`memory=Ckpt(chunks=K)` on `impl='c'` for the velocity-stress classes**, 2-D and 3-D,
  and PropSEM's default there (`K = 64`; it was the save-all). The forward keeps the state
  at the start of every `K`-step chunk; the backward reruns each chunk from its checkpoint
  with the histories on and runs the adjoint through it (`sweep.sem.drivers.vs_chunks`; the
  core entries take a step range `t0`, `t1`). Records and gradients equal the save-all's up
  to the kernels' run-to-run rounding, for chunks that divide the record or not, of one
  step or of all but one (`test/sem/test_sem_c_vs_ckpt.py`). On an A100 a forward and
  backward call of `ElasticVSSEM2DDeformed` on 401 x 801 for 2000 steps took 1.16 s and
  1.8 GB, against 0.81 s and 23.3 GB with `Full()` and 2.28 s and 7.3 GB on eager's
  defaults; `ElasticVSSEM3DDeformed` on 65^3 for 1000 steps 1.32 s and 4.4 GB, against
  0.91 s and 36.4 GB, and 9.84 s and 12.5 GB.
- **`impl='c'` for the 2-D velocity-stress family**: `ElasticVSSEM2DDeformed`,
  `ElasticVTISEM2DDeformed`, `ElasticTTISEM2DDeformed` and `ViscoElasticVSSEM2DDeformed`, through
  two new core entries (`sem2d_elastic_vs_forward` / `_backward`, `sem2d/vs2d.cu`). The 3-D
  velocity-stress kernels with two components: the per-node 2 x 2 inverse Jacobian, the C-PML
  on the divergence split by direction and on the velocity gradients, the four or six
  stiffnesses or the GSLS memories in the stress update, and their transposes. Records and the
  gradients in every model match eager to 2.5e-7 to 4.8e-6 in relative L2, with the C-PML and
  bare, on a mesh with a topography and an interior shear (`test/sem/test_sem_c_vs2d.py`).
  The natural free surface only: `free_top=True`, which `PropSEM` never sets, stays on eager.
- **`impl='c'` for `ViscoElasticVSSEM3D` and `ViscoElasticVSSEM3DDeformed`.** The elastic
  velocity-stress kernels with the unrelaxed moduli and the GSLS memories (six per mechanism,
  element-local) advancing in the stress kernel; the transpose carries the memories' adjoint
  and images the relaxed moduli times the strengths, which autograd takes on to `vp`, `vs`,
  `rho`, `Qp` and `Qs` through the class's fit. Records and the gradients in all five models
  match eager to 2e-7 to 4e-6 in relative L2 with the C-PML, on Hex8 and on a curved Hex27,
  and `Q = inf` gives the elastic kernels' records (`test/sem/test_sem_c_visco3d.py`). Three
  mechanisms take 1.55 to 1.6 times the elastic time (A100, 16^3 elements).
- **`impl='c'` for the 3-D VTI and TTI classes** (`ElasticVTISEM3D`, `ElasticTTISEM3D` and
  their Hex27 versions). The velocity-stress kernels take the nine or 21 Voigt stiffnesses in
  the stress update and its transpose (one template per stiffness count, the isotropic code
  unchanged) and return the stiffness gradients, which go on to the Thomsen parameters, the
  tilt and the azimuth through `thomsen_to_cij3d`, as on eager. Records and the gradients in
  all eight models match eager to 2e-7 to 2.4e-6 in relative L2 with the C-PML, on Hex8 and on
  a curved Hex27 (`test/sem/test_sem_c_tti3d.py`); a medium without anisotropy runs the
  isotropic kernels' numbers. VTI takes 1.1 times and TTI 1.4 times the isotropic time
  (A100, 16^3 elements).
- **`impl='c'` for `ElasticVSSEM3DDeformed`: 3-D elastic with topography and the C-PML on
  CUDA.** The `ElasticVSSEM3D` time loop with four element kernels that apply the full
  3 x 3 inverse Jacobian at every GLL node (the stress divergence, split by direction in
  the C-PML band, the velocity gradients and their transposes); the nodal kernels are
  shared. On a mesh with a topography and an interior shear, so that all nine metric terms
  are non-zero, the records and the gradients in `vp`, `vs`, `rho` match eager to 3e-7 to
  1.2e-6 in relative L2, the size of the CUDA path's own run-to-run differences, and a flat
  Hex27 reproduces the Hex8 kernels (`test/sem/test_sem_c_elastic_vs3d_deformed.py`). It
  takes 1.15 to 1.3 times the Hex8 time on the same elements (A100).
- **`ElasticVTISEM3D`, `ElasticTTISEM3D` (and their `...Deformed` versions on Hex27):
  transversely isotropic media on the 3-D SEM.** The velocity-stress step of `ElasticVSSEM3D`
  with the stiffnesses of a VTI medium (`vp, vs, rho, epsilon, delta, gamma`) or of one whose
  symmetry axis is tilted by `theta` toward the azimuth `phi` (radians): the parameters and the
  Bond rotation of the FD `ElasticTTISG3D` (`sweep.sem.thomsen_to_cij3d`), all 21 stiffnesses
  in the step, the C-PML, the free surface, topography and the gradients of the parent. A TTI
  medium without tilt is the VTI step bit for bit, while the gradient in `theta` there stays the
  rotation's, so an inversion can start from a vertical axis. An axis tilted by 90 degrees
  toward x or y reproduces the turned VTI problem to round-off, and against SPECFEM3D's
  anisotropic medium (its `model_aniso.f90` given the same stiffnesses) the records agree to
  5e-14 for a vertical and a tilted axis (`test/sem/test_sem_tti3d.py`,
  `run_compare_box3d.py`). Notebook 60: wavefronts and shear-wave splitting.
- **The 3-D SEM against SPECFEM3D.** `test/sem/specfem_compare/run_compare_box3d.py` runs the
  3-D classes against SPECFEM3D 4.1.1 in double precision on a box with six free sides
  (`make_specfem3d_box_cases.py`: a point force, stations inside elements, on faces and edges
  and on the surface). `ElasticVSSEM3D`, `ElasticVSSEM3DDeformed` and `ElasticSEM3D` agree to
  5e-14 to 8e-14. On SPECFEM3D's own mechanisms (Qkappa = Qmu = 30; Qkappa = 60, Qmu = 20)
  `ViscoElasticVSSEM3D` agrees to 3.6e-3 and 4.4e-3, which is the time discretization of the
  memory variables: with SPECFEM3D's memory update in our step the records agree to 1.3e-14.
  SPECFEM3D's update overstates the strain it is driven by a factor `1 + (omega dt)^2`, and
  its complex modulus is off by 1.3e-4 at 25 Hz and dt = 0.25 ms; ours is off by 3e-6.
  `BiotVSSEM3DDeformed` with water over the dry rock agrees with SPECFEM3D's acoustic-elastic
  coupling to round-off (the pressure, and the velocities in the rock and inside the water's
  elements, 2e-12): its fluid region is SPECFEM3D's potential scheme once the fluid velocity
  is eliminated. At a station on an element face the fluid velocity across the face differs
  by 2e-3 to 5e-3 (SPECFEM3D takes one element, ours averages them).
- **Plane-wave incidence on the SEM, SPECFEM2D's `initialfield`: `sweep.sem.PlaneWave` in
  place of the source coordinates** (`prop(wavelet, PlaneWave("SV", 30.0), receivers, ...)`).
  A plane P or SV wave from below at any angle, a Rayleigh wave along the surface, or a plane
  SH wave, with the half-space's reflected and converted waves under a free top, the incident
  wave alone under an absorbing one. On `ElasticSEM2DDeformed`, `ViscoElasticSEM2DDeformed`
  and `ElasticSHSEM2DDeformed`, `impl='eager'`, every memory mode. The wave enters through a
  band of elements one element thick around a box (the domain reduction method; the loads
  `-K_be u0_e` and `K_eb u0_b` on the band's nodes): inside the box the run carries the whole
  field, from the band out only what the box scatters, which the C-PML absorbs. SPECFEM2D
  feeds the wave through its Stacey edges instead (Bielak's conditions). The plane wave is
  computed in the frequency domain from the wavelet's samples, one traction-free solve below,
  at and past the critical angle (where the reflected P wave is evanescent);
  `PropSEM.free_field` gives it at any points. Inside the box the medium is free (a
  topography, a basin, attenuation); outside it must be the uniform elastic background under a
  flat surface, and anything else is refused, as are `impl='c'` (one wavelet per shot) and a
  wave already on the band at the first step. In a flat half-space the records inside the box
  are the plane wave to the leapfrog's error. Against SPECFEM2D 8.1.0 (double precision,
  `test/sem/specfem_compare/run_compare_planewave.py`): in a domain whose Stacey edges are far
  from the receivers the two agree to 1.3e-4 to 2.5e-4, under a soft basin too; in a small one
  SPECFEM2D's edges put 2e-3 to 5e-3 of their own into its records, where ours meet the plane
  wave to 1.6e-4 to 4.2e-4, past the critical angle and for the Rayleigh wave as well. In SH
  SPECFEM2D's Stacey edges take no Bielak terms, and its records near them miss the plane wave
  by up to 20% (`test/sem/test_sem_plane_wave.py`). Notebook 58.
- **The nonlinear constant-Q fit, SPECFEM2D's `USE_SOLVOPT`: `fit="nonlinear"`** on
  `ViscoElasticSEM2DDeformed` and `ViscoAcousticPotentialSEM2D` (`equation_options`). The
  relaxation frequencies are fitted with the strengths, for each Q, both kept positive, by
  the least squares of the linear fit's residual `Q Im M - Re M` at `4 n_sls` frequencies
  (`n_fit=None`). Over SPECFEM2D's band at Q = 30 the largest error of `Q(f)` drops from 5.1%
  (the linear fit at its `2 n_sls - 1` frequencies) to 3.3% with three mechanisms and from
  3.4% to 0.7% with four; strengths stay positive down to Q = 1, where the linear fit refuses
  Q below 1.5-1.8. Each node then has its own relaxation times, the bulk ones from `Qkappa`
  and the shear ones from `Qmu`. `sweep.equations.gsls_nonlinear.GSLSNonlinearFit` solves the
  fit by Levenberg-Marquardt at the Chebyshev nodes of `1 / Q` once per number of mechanisms,
  band ratio and number of frequencies, and maps a model's Q through the Chebyshev series, so
  Q stays differentiable and `Q = inf` gives zero strengths. Its mechanisms agree with those of
  SPECFEM2D's own SolvOpt to 2.5e-4, which stops at four digits
  (`test/sem/specfem_compare/specfem_solvopt_driver.f90`, `test/sem/test_sem_gsls_nonlinear.py`);
  against SPECFEM2D run with `USE_SOLVOPT` the records differ by 1.8e-5, and agree to 6e-14 on
  its own mechanisms.
  `fit` also takes an object with `q_min` and `params(Q)`. Notebook 49.
- **Illumination on the SEM: `PropSEM.compute_illumination`.** PropTorch's switch and pair,
  read back after a call: `source_illumination`, `sum_t |a|^2` with `a` the wavefields'
  second time derivative (the pseudo-Hessian of Shin et al. 2001, SPECFEM2D's first
  `APPROXIMATE_HESS_KL` kernel), and after its backward `receiver_illumination`,
  `sum_t |M^-1 dL/df|^2` (the adjoint wavefield). Both are shaped like the models, the way
  the gradient is: `w |J|` at each element node, and the interpolation's transpose for a
  grid model. On `impl='eager'` on the full tape, and on `impl='c'` for the 2-D C-PML paths
  (`AcousticPotentialSEM2D`, `ElasticSEM2DDeformed`, `AcousticElasticSEM2D`), there in the
  shot batch and under boundary saving, too. The eager and CUDA values agree to 1e-5; the
  sums are fp64. Turning it on does not move the gradient (`test/sem/test_sem_illumination.py`).
  Notebook 48 compensates an RTM image under a hill with it.
- **`ViscoElasticSEM2DDeformed`: SPECFEM2D's visco-elastic displacement scheme on the SEM.**
  `ElasticSEM2DDeformed` with SPECFEM2D's `ATTENUATION_VISCOELASTIC` as its Newmark path runs
  it: mechanisms on the bulk and the shear modulus (models `vp, vs, rho, Qk, Qmu`), element
  memories `e = A^2 e + B (s + A s_old)` of the dilatation, the deviatoric and the shear strain,
  and SPECFEM2D's defaults: the band `f_ref / 10 .. 10 f_ref`, the fit at `2 n_sls - 1`
  frequencies, and `vp`, `vs` read as unrelaxed (`"real_modulus"` is its
  `READ_VELOCITIES_AT_f0`). The C-PML layer attenuates too, as SPECFEM2D's visco-elastic C-PML
  does: there the memories take the stretched strains, a second copy of each on the band for
  `sigma_zz` and `sigma_xz`, the relaxation run on the stretched strain where SPECFEM2D expands
  the product in partial fractions (whose coefficients blow up where a relaxation frequency
  meets a C-PML `alpha` or `beta`). With the layer elastic the jump of the modulus at its edge
  reflected 5.1e-2 of the record (Qkappa 30, Qmu 20), attenuating 4.7e-4, below the elastic
  medium's C-PML (1.0e-3); against SPECFEM2D's visco-elastic C-PML the records agree to 2.5e-7
  and the two layers reflect alike, 9.3e-5 (`test/sem/specfem_compare/run_compare_absorb_visco.py`).
  `Q = inf` is the elastic step bit for bit, and all five models are differentiable. Against SPECFEM2D 8.1.0 the records
  agree to 7e-14, with `Qkappa = Qmu = 30` read at 15 Hz and with `Qkappa = 60`, `Qmu = 20`
  read as unrelaxed, where the velocity-stress class keeps 2e-4. Eager, 2-D; no boundary saving
  (dissipative).
- **`ElasticSHSEM2DDeformed`: SH waves on the SEM.** The out-of-plane displacement `u_y`
  (SPECFEM2D's `P_SV = .false.`), as the potential form's scalar equation with `vp = vs` and
  the density `1 / (rho vs^2)`: its operators, C-PML and exact boundary saving, a traction-free
  surface, models `vs, rho`, a force along y and the receivers `u_y`, `vy`. Against SPECFEM2D:
  1e-13 flat, 2e-12 under a hill. `PropSEM` reads whether an equation takes `density=` from its
  `takes_density` flag.
- **`ViscoAcousticPotentialSEM2D`: visco-acoustic attenuation on the SEM.** The potential
  form with SPECFEM2D's `ATTENUATION_VISCOACOUSTIC`: its weak form, node memories and Newmark
  update, models `vp, Qk` and `density=`, and the visco-elastic class's `f_ref`, `f_band`,
  `n_sls`, `n_fit` and `velocities` (with `"unrelaxed"`, SPECFEM2D's reading without
  `READ_VELOCITIES_AT_f0`, now on both classes). `Qk = inf` is the potential step bit for bit,
  and all models are differentiable. Against SPECFEM2D 8.1.0 the records differ by 2.8% at Q =
  30; its `update_memory_var_acous_weak_form` sets `dot_e1_old = dot_e1` inside the loop over
  the mechanisms, and with that line reproduced they agree to 8e-13. Eager, 2-D; no boundary
  saving (dissipative).
- **Curved internal interfaces on the 2-D SEM mesh.** `PropSEM(interfaces=[...])` takes
  internal interfaces like `topography`, one row per column and top-down, and its Quad9 mesh
  follows them: each layer gets whole element rows (`interface_elements`, by default shared
  by the layers' mean thicknesses), graded linearly between its two interfaces in every
  column, as SPECFEM2D's internal mesher grades the layers of its `interfaces.dat`.
  `element_layer` gives each element's layer and `layered_model(values)` a GLL-native model of
  one value per layer, which steps at the interfaces instead of being interpolated across
  them. The mesh is `sweep.sem.build_layered_quad9` (one layer is `build_topography_quad9`'s).
  Against SPECFEM2D's mesh of the same interfaces (a curved sea floor under water, a
  sinusoidal interface between two rocks) the records agree to 4e-12.
- **The 2-D SEM against SPECFEM2D to round-off.** `test/sem/specfem_compare/run_compare_box.py`
  runs the 2-D classes against SPECFEM2D built in double precision on the cases of
  `make_specfem_box_cases.py`: homogeneous media in a box with all four sides free, a Ricker,
  6000 steps, no shift or scale fitted. The elastic classes (`ElasticVSSEM2DDeformed`,
  `ElasticSEM2DDeformed`, `ElasticSEM2D`, the VTI and TTI ones) agree to 1e-13, and to 3e-12
  under a Gaussian hill. The acoustic ones (`AcousticPotentialSEM2D`, `AcousticSEM2D`) agree
  to 1e-12 in pressure, and `AcousticElasticSEM2D` (water over rock) to 2e-12. The
  visco-elastic class agrees to 2e-4 with SPECFEM2D's conventions; its memory variables'
  time scheme differs. The conventions the comparison matches are in the SEM guide's
  "Against SPECFEM2D".
- **`ElasticTTISEM2DDeformed`: tilted transverse isotropy on the SEM.** The VTI
  velocity-stress SEM with its symmetry axis tilted by a sixth model, `theta` (radians), by
  the closed-form Bond rotation of the FD `ElasticTTI2nd`, in its axes and with its sign of
  `theta` (`sweep.sem.thomsen_to_tti_cij`); the tilt adds the `c15`, `c35` couplings to the
  stress update. `theta = 0` is `ElasticVTISEM2DDeformed`, and all six models are
  differentiable, under boundary saving too. Both classes agree with SPECFEM2D's anisotropic
  elastic medium (material type 2) to 1e-13 in relative L2 with SPECFEM2D built in double
  precision: a VTI shale with a vertical and a 30° axis, a force and an explosion, all sides
  free (`test/sem/specfem_compare/run_compare_box.py`, cases from
  `make_specfem_box_cases.py`). Eager, 2-D.
- **`BiotVSSEM3DDeformed`: the Biot SEM in 3-D.** The velocity-stress Biot SEM of
  `BiotVSSEM2DDeformed` on the Hex27 mesh of `ElasticVSSEM3DDeformed` (flat or under a
  topography): the same coefficients, placement and exact per-node drag, the open-pore
  surface, the C-PML and `viscous_q`. Porous, dry and fluid elements (the fluid-solid faces
  through `sweep.sem.coupling.FluidSolidInterface3D`, a sea floor across the C-PML's x-y corner
  columns allowed), an isotropic drag, and the 2-D class's sources with `y` (the explosion the
  default). The drag's exponentials are stored per number of element copies at a node (1, 2,
  4, 8), about 2.7 kB per element. A dry solid is `ElasticVSSEM3DDeformed` to round-off; a point
  pore-pressure injection and the split source match the analytic fast and slow P waves to
  1% (`test/sem/test_biot_sem3d.py`). Eager. `sweep.sem._assembly.vector_divergence3` is the
  weak divergence of an element-local vector.
- **Moment-tensor sources in 3-D.** `PropSEM`'s stress source names (`sxx`, `syy`, `szz`,
  `sxy`, `sxz`, `syz`) on the 3-D elastic equations, which refused them: the point stamp
  `-M : grad(phi)` on Hex8 and Hex27 meshes (`PointStamp3D.moment_tensor_stamp`), shared on a
  face, an edge or a corner among the elements there by the solid angle each holds. On both
  backends, as in 2-D (the kernels see the assembled patterns).
- **`ViscoElasticVSSEM2DDeformed`: visco-elastic attenuation on the SEM.** The velocity-stress
  elastic SEM with the generalized standard linear solid of the FD `ViscoElastic`, which is
  SPECFEM2D's: models `vp, vs, rho, Qp, Qs` (velocities at `f_ref`), `f_ref`, `f_band` and
  `n_sls` through `equation_options`, element-local memory variables advanced with the
  trapezoidal rule, all five models differentiable, `Q = inf` the elastic step bit for bit.
  Against SPECFEM2D's `ATTENUATION_VISCOELASTIC` (Q = 30, half-space, its band
  `f0 / 10 .. 10 f0`) the records agree to 1.2% in relative L2 (1.7% for the elastic pair)
  and the visco/elastic spectral ratios to 0.1-1.1% in amplitude
  (`test/sem/specfem_compare/run_compare_visco.py`). SPECFEM2D's reading of the velocities
  at `f_ref` (`velocities="real_modulus"`: `rho v^2` is the real part of the modulus there,
  which puts the phase velocity about `3 / (8 Q^2)` above `v`) and its fit's frequencies
  (`n_fit = 2 n_sls - 1`) are options; with both, the records agree with SPECFEM2D's to 2e-4
  in a box with free sides, SPECFEM2D in double precision (0.9% with the defaults), the rest
  being the memory variables' time scheme (second order: 4.2e-5 at half the step). Eager,
  2-D; no boundary saving (dissipative). The band and the moduli factors of the fit are shared with the FD class
  (`sweep.equations.visco_elastic.gsls_band`, `gsls_moduli_factors`); the default band, a
  factor 12, is that of SPECFEM2D's original fit, not of its current one.
- **`ViscoBiotVSSEM2DDeformed`: Biot with an attenuating frame.** The models of
  `BiotVSSEM2DDeformed` and the frame's `Qp` (drained P modulus) and `Qs` (shear), the GSLS
  of the visco-elastic class on the frame part of the total stress; the pore fluid's share
  of `H` does not relax and `viscous_q` works as before. A dry solid gives the visco-elastic
  class's records to round-off, `Q = inf` Biot's bit for bit. Against SPECFEM2D's
  attenuating poroelastic frame (its `poroelastic_acoustic` example, `Qmu = 50`) the
  attenuation's effect agrees to 0.5% once three SPECFEM2D 8.1.0 bugs are fixed (memory
  variables updated four times per step, the previous step's term of their convolution
  zero, `mu` for `lambda` in the fluid routine's attenuated stress; as released its frame Q
  is about 115 for 50) and the frame takes SPECFEM2D's mechanisms
  (`test/sem/specfem_compare/run_compare_visco_biot.py`).
- **`PropSEM(impl='eager', memory=Ckpt(chunks=K))` checkpoints single shots and
  per-shot models**, which it used to refuse (`nshots=1`) or loop without
  (per-shot models): `sweep.sem.ckpt_rollout` keeps one state per `K` steps and
  rebuilds the tape chunk by chunk in the backward pass, for every equation --
  Biot included, which has no boundary saving. Peak memory is `nt/K` states plus
  one chunk's tape. On CUDA each chunk is captured once as a CUDA graph and
  replayed `nt/K` times, so the time loop does no host work per kernel: with
  the step compiled, the 2-D equations at 201x401 run 3.5-9x faster forward
  and 2.7-6.4x forward+backward than the compiled full tape (A100, H100, RTX
  6000 Ada). A step that cannot be
  captured (a host sync inside it) runs the same chunks without graphs after one
  warning; `sweep.sem.ckpt_rollout.USE_CUDA_GRAPHS = False` turns graphs off, and
  on CPU it is plain checkpointing. First derivatives only (`create_graph=True`
  raises); an `nt` that `K` does not divide is padded with zero-wavelet steps
  whose records are dropped. Records equal the full tape's; gradients agree to
  round-off.
- **SEM receivers that record a spatial derivative**: the strain (`exx`, `ezz`, `exz`; 3-D
  `eyy`, `exy`, `eyz` too), the rotation `curl(u) / 2` (`rot_y`; 3-D `rot_x`, `rot_y`, `rot_z`),
  their rates (`_t`, what DAS records), the pressure `-kappa div u` in an isotropic solid (`p`)
  and a potential fluid's particle displacement, velocity and acceleration (`ux`, `vx`, `ax`,
  ...) -- SPECFEM2D's `seismotype` 1-5 in both media. A receiver takes the gradient of its
  element's basis (`sweep.sem.GradientStamp`), so every backend, shot batch and memory mode
  records it, and the gradient reaches the model through it and its material factor.
  `AcousticElasticSEM2D`'s `vx`, `vz` and `p` take the medium of each receiver's element: the
  particle velocity and the pressure are the water's above the sea floor and the rock's
  below (before, `vx` read the dead solid field in the water and `p` the dead potential in the
  rock). On an element edge, where the gradient jumps, a receiver takes the elements that meet
  there by their shares, as a moment source is spread over them. Against SPECFEM2D inside an
  element: round-off (4e-12..5e-12); on an edge SPECFEM2D takes one element (1e-4..2e-4).
  `test/sem/test_sem_spatial_receivers.py`, notebook `47_sem_receivers`.
- **Host (CPU) core: `impl='c'` on a CPU device.**  The compiled backend's
  sources (`csrc/cuda/`) are compiled a second time by g++ -- through a small
  CUDA stand-in header set (`csrc/host/include/`), a virtual-grid launcher that
  runs each kernel once per `(block, thread)` of the grid the CUDA core
  launches (OpenMP over blocks), and a launch macro (`SWEEP_LAUNCH`,
  `launch/launch.h`) that nvcc expands to `<<<>>>` -- into a second
  `libsweep_core.so` with the same C API, entry table and ctypes layer.  No
  kernel, driver, boundary saver or checkpoint scheduler exists twice.  An
  explicit `impl='c'` on a CPU device takes the host core when one is at hand
  (`python -m sweep.build --cpu`, `g++ >= 9` with OpenMP; `SWEEP_CORE_CPU`;
  `sweep/lib/cpu/` in a wheel) and the equation is built into it, else falls
  back to eager with a warning saying why; `impl='auto'` takes it too
  (see Changed).  The host core is reached through the default ctypes layer; the
  pybind shim (`SWEEP_JIT_FULL=1`, an ahead-of-time extension) reaches the
  CUDA core only and falls back the same way.  Full, boundary-saving and
  checkpoint modes with on-device storage; host staging
  (`storage='cpu'`/`'disk'`, pinned) is refused by name.  Not in the host
  core: `ViscoAcoustic` (cuFFT) and, not ported yet, `ElasticBorn`,
  `AcousticVTI` / `AcousticTTI` and their Born twins, and the SEM kernels
  (`sweep.backend.c.hostcore.HOST_UNPORTED`); the VRZ gradients take the
  global-memory kernels there (the tiled ones need shared memory).
  `ModelParallel` runs on CPU tiles over gloo: two ranks equal one domain bit
  for bit (`test/test_dd_two_rank_cpu.py`).  All 19 host-core equations were
  checked against the CUDA core and eager CPU in every memory mode the host
  takes (interior and free surface): records and gradients within 2.8e-5
  relative of the CUDA core, as close to eager as the CUDA core is; lossy
  boundary storage (fp16 / bf16 / int8) within 1e-3.  Host runs are
  bit-reproducible (DAS scatter atomics excepted).  The host core flushes
  denormals to zero (FTZ/DAZ, per thread, caller's mode restored) as the CUDA
  core does under --use_fast_math: 1.2-5.6x faster on decaying wavefields
  (e.g. acoustic2d order 8 forward + backward, 28 threads: 39.6 -> 7.1
  ns/cell/step), gradients unchanged within 6e-6.  `test/test_host_core.py`,
  a `c-cpu` column in `test/backend_gradient_matrix.py`, docs in
  `docs/dev/host_core.md`.
- **Host core: interior rows as SIMD loops.**  Every host-core equation's
  stencil kernels are split into "decode + guards" and a per-cell body
  (`launch/cell_path.h`); on the host the interior of each grid row runs that
  body as one `#pragma omp simd` loop with its PML, free-surface, topography
  and optional-output tests answered at compile time, and the rest of the row
  through the kernel (`host/launch.h launch_rows`) -- the interior kernels of
  the split acoustic, VRZ and Born steps and the Born pointwise kernels
  included; the CPML rings and shells stay scalar.  Rows go to the OpenMP
  threads in one contiguous run each, whose tails the other threads steal
  (`parallel_for_runs`): handed out two rows at a time, 2-D launches ran 2-7x
  slower at 32-64 threads on a 2-socket EPYC 7702.  Bit-identical to the
  scalar launcher and to `SWEEP_HOST_ROWS=0` (552 configurations, 17
  equations, every memory mode, orders 2-10; the scheduler 282 more).  Against
  `SWEEP_HOST_ROWS=0`, order 4, EPYC 7702, 8 / 64 threads: 2-D 2048^2 forward
  1.3-7.5x / 1.0-5.0x, forward + boundary-saving backward 1.1-6.4x /
  0.8-2.4x; 3-D 160^3 1.1-1.9x / 1.0-1.5x (half of it is CPML band, scalar);
  table in `docs/dev/host_core.md`.  The CUDA machine code is unchanged on
  sm_70-sm_90 except `a2d_adj_interior<-1>` (orders 10 and up), which nvcc
  schedules differently behind the cell function (V100 time unchanged, H200
  +0.5% on the order-10 step), and `elastic_stress_kernel_3d<8>` on sm_90
  only (H200 time unchanged).  Large `cudaMemcpy` / `cudaMemset` in the host
  stand-in are split over the OpenMP threads.  The host core builds in 1-2
  min.

### Changed
- A fractional source or receiver coordinate without `location_interp` raises
  a `ValueError` instead of being truncated toward zero (`12.6` ran at `12`). A
  float within `1e-6` of a grid index is rounded to it (`9.9999999` ran at `9`,
  now at `10`).
- The example notebooks live in one folder per examples section:
  `docs/notebooks/<section>/NN_name.ipynb` (`fd-equations`, `fwi`, `nn-fwi`,
  `wavefields`, `anisotropic`, `sem`, `imaging`, `hpc`, `extending`,
  `symbolic`, `sensitivity`); `00_hello_fwi.ipynb` stays at the top. The rendered pages
  move with them, to `notebooks/<section>/NN_name/`. Links between notebooks
  that pointed at `NN_name.ipynb` (which did not resolve on the rendered site)
  now point at the pages.
- **The eager step (`PropTorch(impl='eager')`) compiles from torch 2.6.** On an
  older torch, a 2.6 pre-release included (NGC's `2.6.0a0` builds, nightlies),
  it runs uncompiled and says so once: the records and gradients of
  `use_compile=False`, several times slower; `steps_per_call` and the
  `compile_*` options are accepted and do nothing, and `sweep.autodiff`'s
  `route='auto'` on `memory=Full()` takes forward mode, as uncompiled. Older
  Dynamo breaks the compiled step's graph at every stencil: 2.2 and 2.3 cannot
  trace an `autograd.Function` with `setup_context`, the form of the stencils'
  transposed derivative (below), and 2.4 and 2.5 hand its `forward` a context
  wherever no gradient is taken (15 breaks a step for an `Acoustic` gradient,
  22 for `Elastic`; `compile_fullgraph=True` raised). The cu121 index stops at
  torch 2.5; cu124 and cu126 bring 2.6 or later for the same driver (>= 525)
  and still carry V100 kernels. `PropSEM(impl='eager')` still compiles from
  torch 2.0.
- **`ModelParallel(prop, mesh, overlap=...)`** chooses between the overlapped
  forward (each step's halo exchange on a comm stream while the interior
  computes; the default, where the cut geometry allows it) and the serial
  step-then-exchange loop (`overlap=False`), bit-identical and the reference
  the overlapped loop is validated against. It was `SWEEP_DD_DISABLE_OVERLAP=1`
  in the environment, where a misspelt name kept the overlap unnoticed; a set
  variable is now an error at construction. `test_dd_two_rank_cpu.py` runs each
  case under both and holds them to the same record and gradient.
- **`impl='auto'` on a CPU device runs the host core** when the equation is
  built into it; it was always eager.  The core is resolved as for an
  explicit `impl='c'`, and as a CUDA source install resolves its core: the
  wheel's `lib/cpu` one or `SWEEP_CORE_CPU=<path>`, else a current cached
  build, else a g++ build on the first such construction (1-3 min, announced
  on stderr, the compiler's output kept in `build.log` beside it).  A
  compiler is offered only once it builds a small OpenMP shared object with
  the core's flags, so Apple clang or a clang++ without libomp leave 'auto'
  on eager quietly, as no nvcc does on CUDA; a build or load that fails warns
  once and the process runs eager.  Processes that start together build
  once, and a waiter takes the core only when its source stamp is this
  tree's.  Eager options (`eager_options=`, or an eager knob at top level or
  in `backend_options`), host staging (`storage='cpu'`/`'disk'`, the legacy
  dict included), an equation the host core does not build and the pybind
  shim keep 'auto' on eager, quietly, as before.
  Against eager with its defaults (compiled), steady state, 2 x Xeon Platinum
  8176: 1.2-18x faster at 8-28 threads (acoustic2d, elastic2d 256^2-2048^2,
  acoustic3d 128^3, forward and with the backward); at 4 threads compiled
  eager is ahead on the 3-D forward (1.5x) and the 1024^2 acoustic forward
  (1.16x), where the host core's CPML band runs scalar; eager also compiles
  for 6-12 s on each new grid.  A CPU run on 'auto' now gets what a CUDA run
  always got: the compiled numerics (as close to eager as the CUDA core, 1e-5
  relative on acoustic2d), boundary saving as the default memory strategy, and
  the compiled backward's coverage -- no source-wavelet gradient from the
  elastic, DAS, VTI 1st-order, VRZ and Born kernels (a wavelet requiring grad
  is refused), no double backward.  `impl='eager'` keeps the old path.
  `torch.set_num_threads` sets the host core's thread count too (one OpenMP
  runtime: the core binds to torch's `libgomp.so.1`).
- **The wheel ships the host core** (`lib/cpu/`, from 0.3.7):
  `utils/build_cores_manylinux.sh` builds it in the cu12 builder image beside
  the CUDA cores and packs the wheel with `SWEEP_REQUIRE_CORE=cu12,cu13,cpu`;
  it refuses a host core that needs a `GOMP_*`/`OMP_*` version newer than
  torch's libgomp defines (5.0; the core needs 4.0 / 1.0).  23 MB, 7 MB
  compressed: the wheel goes from 62 MB to about 69 MB.
- **Smaller cores and wheel: the SEM kernels are compiled once.**  The
  `impl='c'` kernels of `PropSEM` were `static` kernels defined in their
  headers, so each was compiled into every translation unit that included its
  header, on every arch of the fat binary: the 2-D ones seven times (every
  `sem2d` and `sem3d` unit), the 3-D ones three times, the 2-D velocity-stress
  ones three times and the 2-D Biot ones twice -- 16% of the machine code.
  They are now defined once, in `sem2d/kernels.cu`, `sem2d/vs2d_kernels.cu`,
  `sem2d/biot2d_kernels.cu` and `sem3d/kernels.cu`, behind declarations in the
  headers, and the template kernels are launched through tables of their
  specializations, as the finite-difference families have been since 0.3.4:
  the cu12 core drops from 122.1 to 102.4 MB, the cu13 core from 146.2 to
  122.8 MB and the wheel by 10.7 MB, to 61.8 MB.  The machine code and the
  register, stack and shared-memory use of every kernel on every arch are
  unchanged, and `test/test_core_capi.py` now fails when an arch of the core
  lists a kernel twice.
- **`impl="eager"` on a 2-D grid on a GPU compiles its step with Inductor's
  `cpp_wrapper` and `combo_kernels`.** The first generates the host code of each compiled call as
  C++ instead of Python, the second launches the independent small kernels of a
  graph as one; both shorten the host's time per call, which sets the pace of
  a 2-D step of one shot. On an RTX 6000 Ada a gradient step under boundary
  saving on a 2-D grid of 1000² cells was 1.10 (acoustic) and 1.21 (elastic)
  times faster for one shot, 1.20 and 1.04 times for 8 shots, with the first
  compile about 10 s longer; in 3-D they gained nothing (the elastic gradient
  was 1 % slower) and stay off. Records and gradients stay those of the compile
  without them bit for bit, except that `combo_kernels` moves gradients by
  float32 round-off. They are on with Inductor for a 2-D grid on a CUDA device
  from torch 2.9 (`cpp_wrapper` only where torch finds the CUDA toolkit, `CUDA_HOME`, and not
  in the compile modes that replay CUDA graphs, which Inductor turns off for
  it) and off elsewhere; the new
  `EagerOptions(compile_cpp_wrapper=..., compile_combo_kernels=...)` turn
  them on or off, and raise where they cannot take effect. A step whose C++
  wrapper does not build compiles without it, with one warning, instead of
  running uncompiled; PropSEM refuses both options. See
  [Inductor options of the eager step](docs/user-guide/eager-tuning.md#inductor-options).
- **`impl=None` on a GPU runs the velocity-stress and Biot SEM classes on the CUDA
  kernels** (`ElasticVSSEM2DDeformed` and its VTI, TTI and visco-elastic variants, the
  3-D velocity-stress classes, the Biot classes), with `Ckpt(chunks=64)` as their default
  memory; they ran on eager. `return_wavefield=True` needs `impl='eager'` there, as on
  the other classes with kernels.
- **One call of the compiled eager step advances several time steps
  (`EagerOptions(steps_per_call=...)`).** A call costs the host its Dynamo
  guards, autograd wrappers and kernel launches whatever it computes, and on a
  2-D grid that took longer than the step on the GPU: at 1000² the GPU was busy
  9-40% of the time. A call now runs `steps_per_call` steps with the source
  injection and the receiver sampling inside, on the full-tape and checkpointed
  rollouts; `None` (the default) takes 4 for rollouts with gradients on a 2-D
  grid on a GPU and 1 otherwise. Without gradients Inductor fuses the steps of
  a call into one another and, on a large grid, spends more GPU time than the
  call saves the host (a 2000² acoustic forward ran twice as long per step),
  so forwards keep one step a call unless `steps_per_call` is set. Calls start
  on multiples of `steps_per_call`; the steps before
  (until the inputs' `requires_grad` settles) and the last
  `nt % steps_per_call` run uncompiled, so no graph is compiled for a
  remainder, and a checkpoint chunk is rounded up to whole calls (boundary
  saving: see the next entry). `return_wavefield=True` advances one step a
  call; an explicit `steps_per_call > 1` is refused without `use_compile` and
  on PropSEM. Records and gradients move by float32
  round-off (~1e-6 relative). On an A100 and an RTX 6000 Ada a 2-D gradient
  (acoustic, elastic) runs 1.8-3.1x faster at 1000² and 1.1-1.5x at 2000²;
  its first compile takes 2-3x as long (11-19 s) and its peak memory grows
  3-12% under checkpointing. The receivers are sampled inside the compiled
  call at one step a call too (a one-shot 2-D forward at 1000² took 0.15
  instead of 0.21 ms a step), except in a rollout with gradients on CPML
  strips, the 3-D default, which compiles the step alone and samples them
  after it as before: there the sampling inside made Inductor split the
  step's backward into more full-grid kernels (a 160³ acoustic gradient took
  2.95 instead of 2.62 ms a step on an RTX 6000 Ada). Records are the same
  bit for bit either way. See
  [Several time steps per compiled call](docs/user-guide/eager-tuning.md#steps-per-call).
- **Eager boundary saving takes `steps_per_call` steps a call too.** A call of
  `k` steps (`_BoundarySaveSteps`) stores the `k` steps' boundary rings
  together; its backward reconstructs the `k` inputs backwards in time and
  differentiates the `k` steps in one compiled call, each step at its own
  reconstructed input, so the gradient is autograd's and that of one step a
  call up to float32 round-off (records bitwise and gradients within 9e-7
  relative across Acoustic, Acoustic3D, Acoustic1st, Elastic, Elastic3D,
  DASMu, DASMu3D and ElasticVRR when both run the same ops). The forward runs
  the `k` steps as one graph, whatever the grid size. The default
  `steps_per_call=None` gives 4 for 2-D gradient rollouts on
  a GPU, as on the other rollouts. Peak memory grows with `k` (1000^2
  acoustic, 8 shots: 1.5 GB at `k = 1`, 2.5 GB at `k = 4`, 1.3 GB at `k = 4`
  with `cpml_strips=True`). On a 2-D grid the backward's reconstruction and
  re-run are one compiled call (2-10% faster there; on a 160^3 elastic grid
  one call ran 2-3x slower, so 3-D keeps two). On an RTX 6000 Ada at 1000^2,
  boundary saving on both sides and the stencil change below included, a 2-D
  gradient ran 3.6x faster at one shot (acoustic 1.83 to 0.50 ms a step,
  elastic 3.34 to 0.92) and 1.2-1.4x at 4-8 shots; with `cpml_strips=True`
  from 4 shots, 2.4-2.5x (acoustic) and 1.65x (elastic), within 1.71x and
  1.21x of `impl='c'` at 8 shots. A 160^3 gradient with `steps_per_call=2`
  ran 1.45x (acoustic) and 1.56x (elastic) faster than before. The first
  compile of a gradient takes 45-150 s. Each step's reconstructed input joins
  the gradient path as an exact `+ 0` (`s + (z - z.detach())`): as an
  `autograd.Function` returning a copy of it, which does not depend on the
  path, Inductor on torch 2.6 to 2.8 compiled it as needing no gradient and
  the backward raised. Previously an explicit `steps_per_call > 1` was refused
  with boundary saving.
- **The compiled slice stencils differentiate as their transpose.** The
  zero-padded correlation that `torch.compile`d eager steps evaluate
  (`sweep.operators.torch._apply_taps`) is an `autograd.Function` whose
  derivative is the same correlation with the offsets negated, gathered on the
  field's own grid, instead of autograd's `slice_backward` per tap into a
  padded zero buffer that Inductor could not fuse. The gradient moves by
  float32 round-off; second derivatives go through the same form and
  `torch.func.vmap` still applies (there is no forward-mode rule: Dynamo
  cannot trace a custom `jvp`). An 8-shot 1000^2 boundary-saving gradient with
  CPML strips ran 1.12x (acoustic) and 1.20x (elastic) faster (RTX 6000 Ada).
- **3-D eager runs keep the CPML memory fields on the absorbing strips by
  default.** `EagerOptions(cpml_strips=None)`, the new default, picks the strips
  on a 3-D grid and the full grid on a 2-D one or with `topography=`;
  `True`/`False` force a layout, and `True` with `topography=` now raises at
  construction. The strips cut a forward's peak memory by about a third
  (`abcn=50`, A100: `Acoustic3D` 1.08 to 0.76 GiB at 128^3 inner cells,
  `Elastic3D` 3.99 to 2.59), boundary saving's by 18-32% and checkpointing's,
  the eager default, by 3-9%.
  Their speed depends on the share of the grid the layers take, since each
  strip adds kernels: with `abcn=50` the acoustic forward is faster from about
  128^3 inner cells (0.69-0.92x the full-grid time per step on A100 and V100)
  and its gradient from about 160^3 (0.88-0.96x), while smaller grids and the
  elastic gradients run 5-50% slower; pass `cpml_strips=False` there. In 2-D,
  where a step of 1000^2 cells is launch-bound, the strips cost more than they
  save and stay off by default; a 2-D gradient of about 3 million cells a call
  (shots x padded grid cells) or more runs faster with `cpml_strips=True`
  (measured in the user guide, *C-PML memory fields on the absorbing strips*).
- Snapshots (`return_wavefield=True`) and `last_wavefields` hold full-grid
  fields under CPML strips too: the strips are put back in place, and
  uncompiled the fields equal the full-grid layout's bit for bit.
  `return_wavefield=True` with strips used to raise.
- Staggered CPML strips add the new memory field to the derivative zero-padded
  instead of replacing the derivative on the strips with a `where`, so the
  step's main kernel reads the strips back instead of retaking the derivative
  on them. Inductor had fused that retake into one kernel of 171 loads for the
  order-8 `Elastic3D`: its forward with strips took 10.4 ms of GPU time per step
  against 1.2 ms on the full grid (A100, 64^3 inner cells), now 1.65 ms; on a
  V100 the wall time went from 7.9x to 0.97x the full grid's. The order-4
  forward is 8-12% faster too. The second-order strips read their inner-cell
  mask as a constant built with the layout, not one built in every step.
- **Uncompiled eager rollouts keep far fewer fields for the backward.** A conv's
  autograd node saves its input, which only the kernel's gradient reads, and the
  stencil kernels are constants. The uncompiled stencils (`apply_kernels`,
  `apply_kernels_3d`, `separable_d2_2d`/`3d`, the kernel path of `gradient`) now
  run through an autograd Function that keeps the kernel alone; its backward is
  the transposed conv with the same kernel and padding, the call the conv's own
  backward makes, so records and gradients are bitwise those of before, on every
  eager equation, CPU and CUDA, forward mode included; second derivatives as
  well, or within float round-off where the conv's double backward sums in
  another order (a GitHub CPU runner, float64).
  Fields kept per time step: 2-D Acoustic 5 -> 2, Elastic 13 -> 8, AcousticVTI
  7 -> 5, ViscoElastic 20 -> 15, Elastic with a free surface 24 -> 12; 3-D
  Elastic 28 -> 19. A 1000x1000 full-tape gradient (V100) peaks at 2.8 GB
  instead of 6.8 (Acoustic) and 10.9 GB instead of 17.6 (Elastic), and takes as
  long as before or up to 5% less there. Where the step is bound by host overhead
  (2-D 1000x1000 on an RTX 6000 Ada) the acoustic equations run 7-11% faster
  (`gradient` lost four CopySlices nodes) and the staggered-grid elastic ones
  (Elastic, DAS) 12-14% slower: each derivative is now a Python autograd node,
  ~25 us more host time per call than the conv's. A second derivative
  (`create_graph=True`) no longer runs cuDNN's weight-gradient kernels, which
  the conv's own double backward did: a Hessian-vector product on 2-D Acoustic
  (100x200, 4 shots, V100) takes 6.0 ms a step instead of 84. Compiled steps
  (the slice form) and runs without gradients are unchanged; `ElasticTTI`'s
  rotated-staggered-grid derivative keeps the plain conv.
  `sweep.operators.torch.STENCIL_BACKWARD_KEEPS_KERNEL_ONLY = False` restores
  the plain conv everywhere.
- **An uncompiled eager rollout makes the step's time-invariant coefficients
  once.** `dt / rho`, `vp**2 * dt**2`, `dt * mu`, the VRZ/VRR first-derivative
  coefficients, the free-surface Robertsson factors and the like depend on the
  models and `dt` alone; recomputed every step, each was a new field that the
  product reading it kept for the backward. The full-tape and checkpointed
  rollouts now hand the step a dict in which they are made once (per rollout,
  per checkpointed chunk); every eager equation that had such coefficients
  takes it (all but the qP family, which has none). Records are bitwise the
  same; gradients move by rounding (at most 2e-6 of their maximum across 60
  cases, second derivatives included). Fields kept per time step, on top of
  the stencil change above: 2-D Acoustic 2 -> 1, Elastic 8 -> 5 (12 -> 5 with a
  free surface), ElasticVRR 26 -> 6, AcousticVRZ 14 -> 4, DASZhao 10 -> 4,
  ViscoElastic 15 -> 6; 3-D Elastic 19 -> 10. Compiled steps and boundary
  saving compute the coefficients in place, as before. An equation opts in
  with `takes_invariants = True` and `sweep.equations._invariants.once`;
  `sweep.propagator._torch_eager.HOIST_INVARIANTS = False` turns it off.
- The CPU test workflow runs as four parallel jobs (`sem-biot`, `sem`,
  `rest`, `skill`), each with its own executed-test floor, instead of one
  job.
- **Every new compile of the eager step is announced, on PropTorch and PropSEM.**
  The line saying that `torch.compile` is compiling used to print once per
  process, so a later grid size, shot count or first gradient call compiled again
  in silence -- seconds to minutes that looked like a hang. Now each new compile
  prints one line on stderr before it starts, naming the step and the size
  (`for 2 shots on a 201x401 grid`), the dtype when it is not float32, and
  `(with gradients)` when autograd records the call -- grad mode on and a tensor
  that requires grad; a forward in grad mode with no model that requires grad
  compiles no backward and is not called one. Compiles are told apart as Dynamo
  tells them apart: by the inputs' shape and dtype and, when the call records, by
  which tensors require grad (the models, and on PropSEM the coefficients the
  step reads off the equation), so inverting vp alone and then vp and vs is two
  compiles, two lines. The first line of the process still says how long a
  compile takes and how to turn compiling off. The check costs ~2 us of Python
  per compiled step.
- **`PropSEM(impl='eager')` compiles one graph per rollout with gradients on its
  full tape and vmapped shot batch, as PropTorch's eager rollouts do.** Dynamo
  guards on each input's `requires_grad`, and the fields pick it up over the
  first steps of a rollout that differentiates the models: compiled, each of
  those steps built a graph of its own, three per rollout. They now run
  uncompiled until the flags stop changing (`sweep._compile.SettledSteps`, the
  class PropTorch's eager path already used). On an A100 at 201x401 (nt=1000,
  fresh compile cache) the first FWI call takes 16 s instead of 24 s (elastic,
  one shot, or four shots under `Ckpt(chunks=8)`) and 9 s instead of 15 s
  (acoustic); later calls take as long as before (within 0.7%), and records and
  gradients agree with the uncompiled step as before (FP32: records 1.5-2.8e-6,
  gradients 2-5e-7 relative). Single-shot `Ckpt()` and boundary saving are
  unchanged.
- **`PropSEM` compiles its eager step by default and takes PropTorch's
  `eager_options=`.** `PropSEM(..., eager_options=EagerOptions(...))` (or its
  dict) replaces the call argument `compile_step`, which is gone (passing it
  raises a `TypeError` that names the replacement): `use_compile` -- default
  `True`, as on PropTorch -- `compile_mode`, `compile_dynamic`, `compile_backend`
  and `compile_fullgraph` reach `torch.compile`, behind the guards the FD eager
  path had until it needed torch 2.6 (above): no `torch.compile`, torch 2.3's
  Inductor on CPU, Dynamo's recompile cap, the compile notices. As on
  PropTorch, `eager_options` with `impl='c'` raises; `store_last_wavefield` and
  `cpml_strips` have no SEM
  counterpart and raise when set, and so do the CUDA-graph compile modes
  (`reduce-overhead`, `max-autotune`) together with `BoundarySaving()` or `Ckpt()`
  on CUDA, whose rollouts step again from kept states that those graphs overwrite. The low-level `SEMPropagator.forward` takes
  `compile_options=` (an `EagerOptions`; `None` runs the step as it is) instead of
  `compile_step`. Compiled, the step is ~3x faster on GPU and CPU, at a one-time
  compile per grid size (seconds on a GPU, ~40 s on a CPU);
  `EagerOptions(use_compile=False)` gives the uncompiled step, unchanged.
- **`PropSEM` takes PropTorch's default memory strategy.** Without `memory=`,
  `impl='c'` now saves the boundary where its kernels run boundary saving (the
  five C-PML paths; the full tape elsewhere) and eager checkpoints -- in chunks
  of 8 steps rather than `Ckpt()`'s 100, since the CUDA-graph rollout rebuilds
  its graphs per call at a cost that grows with the chunk (2-D elastic, one
  forward+backward call on an A100: 201x401 with nt=1000, 0.51 / 0.81 s for
  chunks of 8 / 100 and 1.24 s on the full tape; 801x1601 with nt=500, 1.27 /
  2.16 s and 1.13 s). Both used to take the full tape. `memory_strategy` reports
  `'full'` / `'boundary'` / `'ckpt'`, as on PropTorch. The default gives way to
  the full tape for `return_wavefield=True` and for the CUDA-graph compile modes;
  `create_graph=True` and a second backward (`retain_graph=True`) need an
  explicit `memory=Full()`, and say so.
- **The compiled SEM eager step is faster on GPU: 1.05-1.75x forward,
  1.07-1.57x forward+backward (H100), most on 3-D and large 2-D** (A100,
  forward | forward+backward: 1.4x | 1.35x for 2-D elastic at 801x1601, 1.4x |
  1.2x for 3-D elastic at 49^3). Every GLL reference-derivative contraction now
  goes through
  `sweep.sem._assembly.contract`: the einsum it was, except while
  `torch.compile` traces for CUDA, where it is written as `n` broadcast
  multiply-adds that Inductor fuses with the gather before it and the pointwise
  work after it (an einsum lowers to a batched GEMM on `n x n` blocks that
  nothing fuses with). Uncompiled runs and CPU compiles keep the einsum, which is
  faster there (unchanged within 3%). At medium 2-D sizes the compiled step is
  still bound by its per-step host work, which caps the gain there. Records and
  gradients agree with the uncompiled step to fp32 round-off for every equation
  family.
- **The eager elastic C-PML steps can run the C-PML on the absorbing band only.**
  `ElasticSEM2DDeformed`, `ElasticVSSEM2DDeformed` (and `ElasticVTISEM2DDeformed`)
  and `ElasticVSSEM3D` (and `ElasticVSSEM3DDeformed`) run the bare operators on
  the interior elements and the C-PML terms on the band elements, as the CUDA
  kernels do, and keep their memory fields on the band rows only: new field
  layouts `band` / `band2`, whose rows are `eq.band_elements` (none without a
  C-PML). The split costs a second element pipeline per step, so it is on where
  it pays: by default on meshes with at least 40000 interior elements (801x1601
  has 80000), compiled or not, and wherever `build(..., band_split=True)` (also
  through `equation_options`) asks for it. On smaller meshes it costs more than
  it saves, compiled too, and on the velocity-stress forms even replayed as CUDA
  graphs. Unsplit, every element is on the band and the step is the full-mesh
  one. Same arithmetic (fp64: records and gradients agree to 1e-15). 2-D elastic
  at 801x1601 (A100), forward | forward+backward: uncompiled 2.6x | 2.0x faster,
  compiled 2.2x | 1.3x on top of the unrolled contractions. A memory field is
  indexed by band row, not by element id.
- **The displacement-form elastic C-PML centres its damping in time, as SPECFEM2D's Newmark
  scheme does** (`ElasticSEM2DDeformed` and the classes on it: `AcousticElasticSEM2D`'s solid,
  `ViscoElasticSEM2DDeformed`). The mass the step divides by takes `dt/2` times the
  acceleration term's velocity coefficient (`La1 = d_x + d_z`), so the damping no longer acts
  on the backward-difference velocity alone. The records now agree with SPECFEM2D's C-PML to
  7e-7 of the record on its half-space (2.5e-4 before), and the layer reflects 1.6e-4 there
  (2.9e-4 before); a two-element layer 2.2e-3 instead of 6.4e-3
  (`test/sem/test_sem_vs_cpml_absorption.py`). The profile keeps the `dt` it was built for.

- **`PropSEM`'s wavelet is the pressure source on the potential forms too**
  (`AcousticPotentialSEM2D`, the water of `AcousticElasticSEM2D`). The
  wavelet used to drive chi, so `p = -d2(chi)/dt2` came out two time
  derivatives off the pressure form's `p` (`AcousticSEM2DDeformed`, FD's
  `Acoustic`) for the same wavelet. The records are now those of chi driven by
  minus the wavelet's double time integral: the same `p` waveform on both
  forms (to 2e-13 in float64; the amplitude still differs by `rho*c^2` at the
  source), and the fluid-solid `vx`/`vz` stay consistent with that `p`.
  **`chi`, `u_x`, `u_z` and `vx`/`vz` records change accordingly**: observed
  data made with the old convention no longer matches. PropSEM takes them from
  the run the wavelet itself drives -- linear and time-invariant, that run
  records `p` sample for sample and the rest are its running integrals -- so
  float32 never differences a double integral; `return_wavefield=True` runs
  the integrated wavelet instead, so the snapshots are chi and u.
  `SEMPropagator` and `SEMModelParallel` keep the wavelet as the chi source.
  **PropSEM's default records are now the pressure** on these forms --
  `['p']` on the potential form, `['p', 'vx', 'vz']` on the fluid-solid class
  -- as on PropTorch: chi is now a near-DC tail (fitting it, bf16/int8
  boundary-saving gradients fell to cos 0.1-0.4 of the full tape's). Ask for
  `chi` / `u_x` / `u_z` by name; the low-level propagators still record chi.
- Core C ABI 3 -> 4: `sweep_entry_available(int)` and
  `sweep_core_device(void)`.  The loader asks a core which device it computes
  on instead of trusting its path, and checks that two loaded cores share one
  entry table.  Residency checks in the shared C++ read
  `sweep::on_compute_device(buf)` instead of `buf.is_cuda()`.
- Every kernel launch in `csrc/cuda/` (807 sites, 66 files) is spelled
  `SWEEP_LAUNCH(kernel, grid, block, args...)`.

### Removed
- The `SWEEP_BOUNDARY_DTYPE` and `SWEEP_FP16_BOUNDARY` environment variables.
  They set the storage dtype of the implicit default boundary ring on
  `impl='c'`, the one setting in the environment that changed the numbers
  (fp16/bf16/int8 storage is lossy), and a misspelt name or value fell back
  to fp32 unnoticed. The dtype is `memory=BoundarySaving(storage_dtype=...)`
  (or `boundary_saving_config['storage_dtype']`), as it has been since the
  option existed; the default ring is fp32. Either variable set in the
  environment is now an error when a propagator is built, on every backend.
- Scripts under `test/` that are not tests: 85 standalone files that no test, CI job,
  gate script, doc or notebook ran -- the `test/efficiency/` benchmarks, one-off
  gradient, DD and memory diagnostics, the SEM smoke scripts and the early SPECFEM2D
  hill and fluid-solid comparison drivers (superseded by `run_compare_box.py` and
  `run_compare_absorb.py`) -- and five benchmark and diagnostic scripts,
  `dd_nccl_bench.py`, `dd_nccl_elastic_bench.py`, `dd_session_bench.py`,
  `dd_cross_gpu_diag.py` and `save_backend_gradient_plots.py`. The multi-GPU checks, the SPECFEM comparisons and
  the gradient suites that docs and the gate scripts run stay.
- Stale examples and repo-root leftovers: `examples/FWI/` and
  `examples/LSRTM/` (unlinked scripts, covered by the notebooks; their
  `_shared` helpers `configure_overthrust`, `fwi3d_overthrust`, `mpi_utils`
  and `models/overthrust/extract_2d_slice.py` go with them),
  `examples/ipynb/`, `convert_3d_overthrust_vites_to_npy.py` (superseded by
  `download_3d_overthrust.py`), `real_traced_model_demo.py` (needed an
  unshipped model), the root `figures/` directory (the Overthrust card script
  moved to `utils/`), `.vscode/`, `utils/generate_eq_init.py` and its backup
  (replaced by the equation registry), and `gate/sync_to_ibex.sh` /
  `gate/run_reorder_checks.sh`.  Notebook outputs `fwi_ddp.py` and
  `15_wavefield_topography.gif` are no longer tracked.
- **The elastic image-method topography staircase** (`topography=` on
  `Elastic`, `Elastic3D`, `ElasticBorn` and `ElasticVRR`).  It grew without
  bound on slopes steeper than about 0.5 (5 m grid, 45° ridge: 2000× the
  physical amplitude by 0.35 s, on every stencil order), and holding its air at
  zero only stopped the growth: against a refined spectral-element reference
  its error rose with refinement (relative L2 0.52, 0.63, 0.80 at 5, 2.5,
  1.25 m).  These equations now refuse `topography=` on every impl and name the
  alternatives, `ElasticCurvilinear` (2-D) and `PropSEM`.  The acoustic
  staircase (`Acoustic`, `Acoustic3D`, `ViscoAcoustic`) is unchanged, and so is
  every flat free surface.  The per-column surface-row paths in the elastic
  CUDA kernels are gone too (records and gradients are bit-identical); the
  `Elastic` and `ElasticVRR` CUDA drivers now refuse topography rows
  themselves.  `examples/wavefields/topography/elastic2d_hill_demo.py` and the
  two elastic topography bitgate configs go with it, and notebook 15 now runs
  the acoustic image method and curvilinear grid, and elastic on the
  curvilinear grid only.

### Fixed
- **`sweep._C` no longer loads a core for a dunder lookup.**  pytest's
  collection reads `__test__` (and `issubclass` reads `__bases__`) of every
  module-level name, so a test module importing `sweep._C` loaded the core at
  collection -- with the host core, on a CPU-only source checkout, built it.
- **The eager gradient of the qP equations in their default
  `s_gradient='adjoint'` compiles.** Its backward re-ran the update under
  `requires_grad_()` and `torch.autograd.grad`, which torch.compile cannot
  trace: the graph broke there and the whole backward of `AcousticVTI`,
  `AcousticTTI`, `AcousticVTIBorn` and `AcousticTTIBorn` ran uncompiled, 12-56x
  the forward. S enters the update only as `v² dt² S (Lpx + Lpz)`, so the
  backward is now autograd's at the forward field's S plus the term
  `v² dt² (S_adj - S) λ` sent back into `Lpx` and `Lpz`, which compiles (the
  gradients 7-12x faster on a V100 at 1024², nt 2000). Forward values are
  unchanged (bitwise without compilation). The gradients equal the old ones
  up to rounding, which the qP gradient amplifies: at 1024², nt 2000 they
  differ by about what a 1e-6 change of the wavelet makes. Under full storage
  the mode now keeps the update's intermediates, as `'frozen'` and `'exact'`
  do, instead of re-running the update in the backward.
- **`impl='eager'` refuses the compile modes that replay CUDA graphs on a CUDA
  device.** With `EagerOptions(compile_mode='reduce-overhead')` or
  `'max-autotune'`, a replay writes over the outputs of the one before, which the
  time loop still holds (the records of the earlier calls, the fields a call
  passes on), and every rollout failed reading them back ("accessing tensor
  output of CUDAGraphs that has been overwritten by a subsequent run"): under
  `Full()` and `Ckpt()` with and without gradients, and under boundary saving
  without them (with them it ran, and the same propagator then failed on a
  forward). They raise `ValueError` at construction now, whatever the memory;
  `'max-autotune-no-cudagraphs'` keeps the autotuning. On a CPU, and with
  `use_compile=False`, nothing changes.
- **`PropJax` solves the eager propagator's equations.**  `operators.jax.gradient`
  flipped the first-derivative kernel before a cross-correlation, negating every
  first derivative taken with an equation's FD kernels: where two multiply the
  signs cancelled, but a lone one ran reversed -- `AcousticVRR`'s `r . grad p`
  (records 3e-2 off eager, the `rx` / `rz` gradients of the wrong sign) and the
  CPML `db/dz du/dz` term of `AcousticVRZ`, `AcousticTariq` and the qP pair
  (1e-3).  `AcousticVRZ3D` had no first-derivative kernels on JAX, so its interior
  VRZ terms were second-order `jnp.gradient` (gradients 13-37 % off at order 4).
  `ElasticVRR` raised (`float()` of the traced spacing); `AcousticCurvilinear`
  raised (torch metric tensors), and the JAX path neither sampled the models on
  the boundary-fitted rows nor placed sources and receivers on them.  The qP
  `S_n` quotient: JAX differentiates `x / y` through `x / y**2`, whose `y**2`
  underflows in fp32, so the epsilon / delta / theta gradients were NaN; it now
  carries torch's rule as a custom JVP.  All of these now match eager to ~1e-6 in
  the records and 1e-5 to 1e-4 in the gradients (fp32), except the qP gradients:
  1e-3 to 1e-1, about the spread between `impl='c'` and eager, since `S_n` is
  ill-conditioned in fp32 where `|grad p|` is small.  `ElasticCurvilinear`,
  whose geometry is torch code, refuses `backend='jax'` (`test/test_jax_eager_parity.py`).
- **One shot no longer compiles the eager step again for every new `nt`.** The
  time-major wavelet of one shot, `(nt, 1)`, counts as contiguous, so
  `.contiguous()` kept each step's sample at a stride of `nt`, which Dynamo
  guards on: a rollout with a new `nt` (a multiscale stage, another record
  length) compiled its calls again, the boundary-saving backward included
  (20-100 s each on a GPU), and past Dynamo's recompile limit the step ran
  uncompiled. Each sample is a contiguous copy now; several shots compiled once
  before as well.
- **`DASZhao` / `DASElastic` (2-D and 3-D) refuse `free_surface=`.**  Their
  step has no free-surface condition on either impl, yet a free surface was
  accepted and only dropped the top PML: on eager the Rayleigh wave came out
  8-17 % slow, on `impl='c'` the receivers near the surface recorded zeros.
  The refusal names `DASMu` / `DASMu3D`, which have one.
- **Eager and JAX boundary saving: a source on the boundary ring, and per-face
  PML widths.** Each step's ring was saved before the source went in, and the
  reverse pass puts the saved ring back after re-injecting the source, so a
  source on a ring cell was dropped from the reconstruction. Under a free
  surface the top face has no PML and its ring lies inside the model, at depth
  `abcn - halo` .. `abcn - 1` cells: a source there gave a vp gradient 17-21%
  off the full tape's (relative L2; 1e-3 a few cells away). The ring is now
  saved after the source, as `impl='c'` saves it. With per-face PML widths (a
  per-edge `abcn`) every face had its ring at `max(abcn) + halo`, inside the
  model on a thinner face, and the strip between the ring and the thin PML
  came back wrong (vp gradients 2-22% off, the error next to that face). A face
  with a damping ramp now has its ring in the innermost cells of its own ramp;
  a face without one (a free surface) keeps it at `abcn + halo`, where the band
  also holds the gradient nearer the full tape's next to the surface. Records
  are unchanged, and so are the gradients, bit for bit, unless a source sits on
  the ring or a face is thinner than another.
- **`Acoustic1st` refuses `free_surface=`.**  Its step has no free-surface
  code, so a free surface only dropped the top PML and left the top at the
  edge of the padded array, a reflector that moved with `spatial_order`.  The
  refusal (`NotImplementedError`) says why and names equations that have one
  (`Acoustic`, `Elastic`).
- **`ElasticVRR` on `impl='eager'`: uncompiled steps compute the velocity gradients
  of their own models.** `vp_x, vp_z, vs_x, vs_z` were cached on `id(vp), id(vs)`, and
  an id is reused once its tensor is freed: boundary saving's backward makes new
  model leaves every call, so a call could take an earlier call's gradients, whose
  graph ends at that call's leaves. At 4 steps a call run uncompiled (what Dynamo
  does when it falls back to eager) the vp and vs gradients were 19% and 55% off
  the full tape. They are now made once per rollout through the time-invariant
  dict, and in every uncompiled step that has none; compiled steps compute them
  in place, as before.
- **Boundary saving on `impl='eager'` and `PropJax` is exact in the interior
  again.**  The reconstruction zeroes the CPML memory, so a physical cell whose
  update reads it has to come back from the saved ring: on the high side of a
  staggered axis the last cell holds half-grid values that sit in the PML, and
  a second-order equation's `d(a psi)` reaches one cell into the box (the
  acoustic family) or M (`AcousticVRZ`, `AcousticVRR`, `AcousticTariq`).  None
  was restored, and the staggered ring came back only after both sub-steps;
  once the wavefield reached the PML the error crept inward, and interior
  gradients ended 1e-5 to 4e-4 off the full tape (fp64).  The ring now takes in
  those cells (the second-order reach is measured on the equation) and each
  sub-step's fields are restored as soon as it is inverted, on the k-steps-a-call
  path too: the interior matches to round-off (fp64 1e-15 on the 15 2-D and
  3-D equations checked).  The wider ring costs memory: a 2-D `Acoustic` ring
  at the default order holds twice the cells, so its boundary storage doubles
  (Marmousi at 25 m, 141 x 681, 2000 steps: 31 to 63 MiB in fp32, a
  gradient's peak 70 to 101 MiB on an RTX 6000 Ada).  The outermost M to M + 1 cells next to an absorbing
  face keep an error (`impl='c'` has none): the backward re-runs the step from
  a state without CPML memory, up to 4e-3 of the gradient's maximum on the
  first cell of `AcousticVRR` and `ElasticVRR`.  The default keeps it; a
  sigma=0 `boundary_buffer` of M + 1 cells removes it.  The propagators guide
  (*Boundary saving next to the PML*) gives its size, its effect on an
  inversion and the buffer's cost.
- **The compiled eager step of the 3-D deformed SEM classes with a C-PML is faster:
  forward 4.3-6.4x on `AcousticSEM3DDeformed`, 1.9-3x on `ElasticVSSEM3DDeformed`,
  `ElasticVTISEM3DDeformed`, `ElasticTTISEM3DDeformed` and
  `ViscoElasticVSSEM3DDeformed`, 1.4-1.9x on `BiotVSSEM3DDeformed`; forward +
  backward 3-4.4x, 1.5-2.2x and 1.1-1.3x (A100, RTX 6000 Ada).** Since the GLL
  contractions were unrolled for the CUDA compile, the 3x3 inverse Jacobian made
  every physical derivative read all three reference directions, and Inductor put
  the gathers of every field into each multiply-add: one kernel with ~100 indirect
  loads per GLL node that spilled its registers (93% of the acoustic step), on the
  RTX 6000 Ada a compiled step slower than the uncompiled one. These classes keep
  the batched einsum (`contract(..., unroll=False)`), which gathers each field once.
  `AcousticSEM3DDeformed` at 97^3 on an A100: 12.6 -> 2.7 ms per step forward and
  27.0 -> 8.6 forward + backward, from 24x the CUDA kernels to 5.5x. Records and
  gradients unchanged to fp32 round-off; the other classes keep the unrolled form.
- **`ElasticVRR`'s free surface is now `Elastic`'s** (eager and `impl='c'`,
  forward and adjoint).  It still mirrored `sxz` and `pz` about the integer
  surface row and zeroed the surface-row `sxz`, the two things `Elastic` had
  dropped (Kristek, Moczo & Archuleta 2002, Table 1): its Rayleigh wave came
  out 2-7 % slow and did not converge monotonically with the grid.  Both now
  use the half-cell mirror and leave `sxz` to its interior update, and with
  zero reflectivity `ElasticVRR` records what constant-density `Elastic` does
  under a free surface.
- **Eager boundary saving saves no boundary on a call without gradients.** A
  call autograd does not record (grad mode off, or no model or wavelet
  requiring grad: a line search, forward modelling) has no backward pass; under
  `memory=BoundarySaving()` it now runs the plain forward steps, as `Full()`
  and `Ckpt()` do and as `impl='c'` does, instead of saving every step's
  boundary ring into storage sized for the whole rollout. Its record is
  `Full()`'s bit for bit, and it runs as fast: on an A100 at 1000^2 cells and
  1000 steps 1.1x (elastic, 8 shots: 0.94 to 0.82 ms a step) to 2.3x (elastic,
  one shot: 0.65 to 0.28) faster than before, and the peak memory of an 8-shot
  elastic call fell from 2.3 to 0.96 GB. `return_wavefield=True` still raises
  under boundary saving.
- **`ElasticTTI` and `ElasticTTISG` rotate the stiffness with the 6x6 Bond
  matrix** (`C' = M C M^T`), as `ElasticTTISG3D` already did, instead of a
  five-operand `torch.einsum` over the rank-4 tensor. Torch contracts that
  einsum left to right unless `opt_einsum` is installed, which sweep does not
  require, so every cell held 3^8 intermediates: on a 2048 x 2048 grid with a
  30-cell PML the rotation took 20 s and 124 GB of host memory (8 CPU
  threads), and a 32 GB GPU ran out of memory from 1024 x 1024 on. With
  `opt_einsum` its backward still took 12 s. The rotation runs in
  `prepare_models`, once per call on `impl='c'` (on the models repeated for
  every shot of the batch) and, on `impl='eager'` with checkpointing, once per
  chunk and again in its recompute, so short runs spent most of their time
  there and the time per cell and step seemed to grow with the grid. The Bond
  matrix takes 0.7 s, or 1.9 s with the backward. Stiffnesses and their
  gradients equal the tensor rotation to float64 round-off, and cells with
  zero tilt are unchanged bit for bit; `test/test_elastic_tti.py` now checks
  tilted cells against an explicit rank-4 rotation, runs `gradcheck` on it and
  holds what its autograd graph saves to 36 values per cell.
- **`impl='c'` runs under `torch.inference_mode()`.** Every call there failed
  in the C adapter before the forward ran ("Inference tensors do not track
  version counter"): the host copies of the source and receiver field indices
  and of the checkpoint steps are cached while the tensor keeps its identity
  and its `_version`, and a tensor made under inference mode has no version
  counter. Those tensors are now copied on every call and never cached; the
  record is the `torch.no_grad()` one bit for bit, with boundary saving, the
  full history and checkpoints (`test/test_c_inference_mode.py`).
  `ModelParallel` still takes its first call outside inference mode, as
  before.
- Eager `PropTorch` under chunk checkpointing (the eager default): two forwards
  before one backward (`(loss1 + loss2).backward()`, or a `torch.no_grad()`
  call between a forward and its backward) raised "modified by an inplace
  operation". The initial wavefield was a workspace cached on the propagator
  and zeroed in place by every call, and the first chunk's checkpoint saves
  it. It is allocated per call now
  (`test/test_eager_two_forwards_one_backward.py`).
- Eager `register_gradient(mode="gradient")` raises `ValueError` on a
  propagator built with `Ckpt()` (the eager default), which ignored the
  registration and returned the autograd gradient, and with `BoundarySaving()`,
  which kept the full tape anyway; and on a recording call with `adj=True` or
  `return_wavefield=True`, which also ignored it. The hooked path runs only on
  a call that records a registered model's gradient: under `torch.no_grad()`,
  or with no registered model requiring grad, it kept per-step snapshots and
  returned a record that required grad. On it the other models and the
  wavelet lost their gradients (`Acoustic1st` with `vp` registered: no `rho`
  gradient), and the source went into the first `source_type` field only
  (`Elastic` with `['sxx', 'szz']`: the record off by its own size).
  `imaging()` runs under `torch.no_grad()`.
- `PropSEM(impl='eager', memory=BoundarySaving())`: a call that no backward
  can run through (under `torch.no_grad()`, or nothing requiring grad) built
  the reconstruction state and saved the band every step. It takes the
  full-tape runner now, which keeps nothing then, and gives `Full()`'s record
  exactly.
- `PropSEM(impl='c')`: the CUDA drivers decided inside their autograd
  Functions whether a backward would run, from `requires_grad`, which does not
  see an outer `torch.no_grad()`. A wavelet that required grad, passed in under
  `no_grad`, kept the save-all tape or the C-PML band ring: 2.9 to 160 MiB more
  on the test cases. The call site decides now
  (`sweep.sem.cdrive.apply_recorded`), for all 17 Functions
  (`test/sem/test_sem_c_nograd_tapes.py`).
- `PropSEM(impl=None, memory=BoundarySaving())` runs on eager where the CUDA
  kernels have no boundary saving (`ElasticVSSEM3D`, `ElasticSEM3D`,
  `ElasticSEM3DDeformed`, the 2-D paths without their C-PML) instead of
  taking the kernels and refusing at the first call; `impl='c'` refuses it
  when the `PropSEM` is built. The docs listed eager boundary saving for every
  equation; the dissipative ones (visco-elastic, visco-acoustic, Biot) refuse it.
- `PropSEM(memory=BoundarySaving())` on the velocity-stress SEM
  (`ElasticVSSEM2DDeformed` with VTI/TTI, `ElasticVSSEM3D`,
  `ElasticVSSEM3DDeformed`) gives the full-tape gradient with a C-PML. The ring
  holds only the velocities, so the reverse march rebuilt the band's stresses
  and memories wrong, and the per-step recompute put a wrong velocity on the
  band nodes, which the model gradient next to the band reads: 4e-4 of the 3-D
  vp gradient (9e-5 with a free top), 1e-3 of the 2-D rho gradient, records
  unaffected. Not from the C-PML recursion change: dev before it was off by as
  much. The recompute now pins the velocity update's output to the stored ring
  (`boundary_saving.pin_to_ring`, straight through, so the adjoint is
  unchanged): fp64 round-off in both band splits and both ring modes, with
  topography and in the multi-shot rollout. No extra storage; `impl='c'` has no
  boundary saving for these classes.
- `PropSEM(memory=BoundarySaving())` on the scalar SEM (`AcousticSEM2D`,
  `AcousticSEM2DDeformed`, `AcousticPotentialSEM2D`, `ElasticSHSEM2DDeformed`,
  `AcousticSEM3D`, `AcousticSEM3DDeformed`) gives the full-tape gradient with a
  C-PML, eager. The model's edge nodes read the C-PML memories of the band
  element next to them, and the per-step recompute had them wrong: zeroed in
  the classes whose ring holds `u` only, one step stale in the three that ring
  them (restored from `ring[i - 1]`; a step's input memories are `ring[i]`).
  The vp gradient on the model's edge line was off by 4e-5 (2-D), 3e-6 (3-D),
  7e-5 (potential form) and the SH rho gradient by 1e-6, up to 1e-3 with the
  source next to the band; records unaffected. The memories now come back at
  the right level, and the classes that do not ring them pin `u`'s update to
  the ring (`boundary_saving.pin_to_ring`) instead: ringing them would cost
  2.6-3.4x the ring and, with a bf16 or int8 ring, land 2-15x further from the
  full tape. fp64 round-off in both ring modes, with a free top, topography,
  source encoding, in the multi-shot rollout and compiled; with a bf16 or int8
  ring 4-16x closer to the full tape than before. `impl='c'` was not affected
  (its ring is read at the right level).
- The custom-gradient forward (`register_gradient`) on the eager propagator
  read its receivers from the wrong field under CPML strips when the receiver
  field comes after strip-held fields, as `sh1` does in `AcousticBorn` and
  `AcousticBorn3D`: the record came out zero. It steps full-grid fields, so it
  now finds them by name instead of by their position in the strip-held state.
- `PropSEM(memory=BoundarySaving(), bs_band_mode='rim')` gives the full-tape
  gradient over the whole model, its edge included. The rim was meant to be
  the band's inner edge, but the C-PML derivative profiles (`dbx_dx` ...,
  from `np.gradient`) are non-zero on the model's edge line too, so it was
  counted as band: rim zeroed it in the reverse march and stored the model's
  outermost element instead. That element's gradient was wrong (2-D acoustic,
  `impl='c'`: `1 - cos` 0.35 uncropped; elastic 1.7e-5; the fluid-solid
  "2e-5 plateau" was the same error). Rim now stores the band's first element
  layer, the one touching the model. Band elements are told apart by `b_*` /
  `node_in_pml` at their interior GLL nodes only, since on the band's inner
  face the profile is zero only up to round-off (`b_z = -3.8e-16` measured),
  and a model node the ring does not restore is no longer zeroed in the
  eager reverse march (`np.gradient` leaves 1e-17 on `dbz_dz` one node into
  the model). Every path that
  takes the option -- 2-D acoustic, elastic and fluid-solid, 3-D acoustic, DD
  strips, `impl='c'` and eager -- is at round-off, uncropped. It stores more
  than the old rim (2-D acoustic peak 50 → 114 MB on a 97×193 grid, against
  553 MB for the full band), and the C-PML memory rings are no longer empty
  in rim mode. No kernel change.
- `AcousticTariq`: `vv` is the vertical velocity, as the step uses it
  (`vv**2`); the docstring and model spec called it the squared velocity.
  `AcousticAniso(method='alkhalifah', symmetry='tti')` now raises
  `NotImplementedError` and the `AcousticTTIAlkhalifah` alias is gone: the
  class has no tilt parameter, so both silently solved the VTI equation.
- **The second-derivative stencil sums to zero in float32.** Its coefficients
  were rounded to float32 one by one, so `c0 + 2 sum(c_k)` was 7.45e-8 at 4th
  order (up to 1.2e-7 at other orders): a term `v^2 (sum / h^2) u` in every
  second-order acoustic equation, whose effect grows like `1 / (k h)^2`, so
  records stopped converging on fine grids -- 2-D, 300 m from a 10 Hz source,
  against the analytic solution: 1.8e-4 at `dh` 2.5 m, then 6.4e-4 at 1.25 m
  and 2.6e-3 at 0.625 m.  The last coefficient now takes the float32
  remainder (it moves by less than 6e-8), the same values in eager's kernels,
  the coefficients `impl='c'` is handed (`scalars.second_derivative_coefficients_fp32`)
  and the constants of its order 4, 6 and 8 kernels: 4.2e-5 at 1.25 m and
  1.8e-5 at 0.625 m (eager 4.1e-5 and 1.3e-5), with every kernel's registers
  unchanged.  At ~20 points per wavelength records move by 1e-5.
- **`impl='c'` takes the second derivative in difference form.** Summed as
  `c_k (u_k + u_-k) - c0 u0`, the partial sums climb to `~c0 u0` before the
  centre comes off, and their float32 rounding set a floor on fine grids: at
  `dh` 0.625 m (Courant 0.2) records stopped at 4.3e-5, 5.7e-5 and 2.7e-4 at
  orders 6, 8 and 10, and adjoint records (read through the wavelet gradient)
  at 7.3e-4 to 8.5e-4 at every order.  As `c_k ((u_k - u0) + (u_-k - u0))`
  records reach 1.7e-5 to 1.8e-5 (eager 1.5e-5 to 2.0e-5), adjoint records
  1.7e-5 to 2.1e-5 at orders 6-10 and 1.4e-4 at order 4.  Two forwards keep
  the summed form, bit for bit as before: order 4, where at small Courant
  numbers the difference form loses what the order-4 stencil adds to the
  order-2 one (3.2e-5 against 1.8e-5 summed), and the qP family (`AcousticVTI`,
  `AcousticTTI` and their Born pair) at every order, whose forward ran up to 6%
  slower in difference form on a V100.  Other forwards move by less than 2%;
  the backward is 3-7% faster for the 3-D acoustic and Born equations and up
  to 3% slower in 2-D (acoustic order 8, VRZ order 6).
- **`create_graph=True` now raises on the paths without a second derivative**
  instead of handing back a gradient off the autograd tape. `impl='c'`, eager
  `BoundarySaving()`, `ModelParallel` and registered gradient-mode imaging
  conditions raise a `RuntimeError` in the first backward that names what
  works; before, the Hessian-vector product failed later with "element 0 of
  tensors does not require grad", or -- with a regulariser on the tape --
  silently returned the regulariser's Hessian alone. The compiled eager step
  (`use_compile=True`, the default) raises in the first backward too, naming
  `EagerOptions(use_compile=False)`; torch's own error only came at the second
  derivative. The compiled steps' record blocks take their gradient contiguous
  (`_CatSteps`): torch 2.15's backward prologue restrides a tangent in place,
  which under `create_graph=True` failed with "a leaf Variable that requires
  grad is being used in an in-place operation" before that error was reached.
  The uncompiled eager step with `Full()` or `Ckpt()` is unchanged,
  and `test/test_double_backward.py` checks its product against a difference of
  gradients.
- **The qP equations (`AcousticVTI`, `AcousticTTI`, `AcousticVTIBorn`,
  `AcousticTTIBorn`) refuse a second derivative in every `s_gradient` mode.**
  It was off the tape (`'adjoint'`: the qP Born pair returned a
  Hessian-vector product 100 % off without a word, `AcousticVTI` failed with
  "element 0 of tensors does not require grad"), NaN (`'exact'`: the second
  derivative of S_n = N / (D + 1e-26) overflows float32 where the wavefield
  is quiet) or not a Hessian (`'frozen'`). `'adjoint'` refuses
  `create_graph=True`; `'exact'` and `'frozen'` keep their `create_graph=True`
  gradient for a derivative with respect to the residual (a Gauss-Newton
  solver's double vjp: J h for `'exact'`, the linearisation with S_n held fixed
  for `'frozen'`) and refuse only a second derivative with respect to the
  models or the wavelet. Equations declare this through
  `second_derivative_refusal()`; first derivatives are unchanged. A difference
  of their gradients is no substitute -- S_n depends on the direction of a
  field's own gradient, so where epsilon differs from delta the record and the
  gradient are not smooth functions of the model -- and the eager and
  `impl='c'` refusals say so. Every eager refusal is raised on the input side
  of the rollout, where a backward ends, so a script that catches it exits
  normally.
- **Forward-mode AD no longer loses its tangent.** A dual tensor
  (`torch.autograd.forward_ad`) through the compiled eager step came back with
  a tangent of zero, and through `ModelParallel` with the tangent dropped, both
  without a word, and so did `PropSEM`'s compiled step (its default). The
  paths that cannot carry a tangent -- the compiled step, `Ckpt()`, eager
  `BoundarySaving()`, `impl='c'`, `ModelParallel`, `PropSEM`, registered
  gradient-mode imaging conditions, the qP `'adjoint'` and `'frozen'` modes and
  the qP Born pair -- now raise a `RuntimeError` that names the uncompiled
  `Full()` path.
- **2-D `AcousticBorn` is the exact linearisation of 2-D `Acoustic`.**
  `Acoustic` takes spatial-order first-derivative kernels in its CPML and
  `AcousticBorn` took `torch.gradient` (second order), so the scattered
  record differed from J h of `Acoustic` by about 1e-2 with a thin PML, and the
  Born routes to Gauss-Newton and Hessian products inherited it. The Born pair
  now builds the same kernels, on every device
  (`test/test_born_linearization.py`). The eager `born2d` bit-exactness
  baselines on CUDA move with it. `impl='c'` `acoustic_born2d` still differs
  from `acoustic2d` in the CPML (product rule against a fused stencil for
  d(a psi)), a separate change in the CUDA kernels.
- `PropSEM(memory=BoundarySaving(storage_dtype='fp16'))` is refused on both
  backends. The eager ring stored a plain fp16 cast, which flushes the SEM's
  small field values to zero: 2-D elastic gradients came out 15% and 2-D
  acoustic 6% off the full tape (bf16 5e-5, int8 2e-4); `impl='c'` refused it
  already, under an internal option's name. PropTorch's fp16 ring is
  block-normalised; the SEM rings take fp32, bf16 and int8.
- `AcousticCurvilinear`: the z-direction CPML terms took their derivatives
  with `dh`, but one computational row is `D(x) d_eta` metres, so whenever the
  surface lies below row 0 the stretched-coordinate correction was off by
  `(row_spacing / dh)**2` and the bottom layer reflected (1.2% of the record
  with the surface at row 40 of 121, 3% at row 60, against 1e-4 without
  topography). They now use `beta d/deta`. The interior is unchanged;
  `ElasticCurvilinear`'s first-order CPML is scale-free and was right.
- `PropSEM(impl='eager')` compiling its step no longer fails when
  `torch.compile` cannot build it, e.g. on CPU with g++ older than 10
  (`InductorError: CppCompileError`, `-std=c++20` rejected). As on the FD eager
  path, the step runs uncompiled -- single-shot loop, boundary saving and the
  vmapped multi-shot step alike -- with one `RuntimeWarning` that quotes the
  compiler's error and names `torch._inductor.config.cpp.cxx` / `$CXX`; later
  calls skip the attempt. Results are the same; errors of the step itself
  still propagate.
- **`AcousticVTI1st` / `AcousticVTI1st3D` impl='c' gradients are right near the absorbing
  boundary.** The compiled adjoint carried no CPML: its memory slots were allocated and
  zeroed but never updated, so the adjoint field crossed the absorbing band undamped,
  reflected off the outer edge of the grid and came back into the physical box. With the
  receivers near the band and a record long enough for that round trip the gradient was
  off in every memory mode: c vs eager 2.1e-2 (vp, 2-D, abcn = 30, receivers 3 cells from
  the band), 4.8e-2 at abcn = 15, and a finite difference of the compiled forward itself
  put rho 64% off. The two pre-multiplication kernels now apply the transpose of the
  forward memory recursion (elastic2d's form; in 3-D one field per axis), off the band
  bit-identical to before: 8.7e-5 and 2.2e-4, the 3-D twin 7.8e-4 -> 4.5e-5.
  (`test/test_acoustic_vti_1st_c_adjoint.py`)
- **The velocity-stress SEMs' C-PML no longer grows at late times.** Its outer edge was left
  traction-free, and from about 2.5 s on a record rose 2 to 300 times every 1.25 s, in 2-D and
  3-D, with or without a free surface (`ElasticVSSEM2DDeformed` and the VTI class built on it,
  `ElasticVSSEM3D`, `ElasticVSSEM3DDeformed`, `BiotVSSEM2DDeformed` with its
  anisotropic-drag class). The outer edge is now pinned at zero velocity, the rigid wall the
  displacement form's C-PML has (`sweep.sem.cpml.elastic_vs.pin_outer_edge`), on both
  backends and in the boundary-saving recompute: over 10 s the records decay to 1e-6 of the
  direct wave or below, and the absorption is unchanged (`test/sem/test_sem_absorption_gates.py`).
  A C-PML side between two free faces -- free top, left and right over an absorbing bottom, or
  free top and bottom with absorbing sides -- still grows, since the solid between the faces is
  a plate whose backward-propagating Lamb modes any PML amplifies, and `PropSEM` refuses it on
  these classes (`ValueError`; `test/sem/test_sem_cpml_outer_edge.py`).
- The velocity-stress SEMs' C-PML (`ElasticVSSEM2DDeformed`,
  `ElasticVTISEM2DDeformed`, `BiotVSSEM2DDeformed`, `ElasticVSSEM3D(Deformed)`,
  eager and `impl='c'`) recursed on the stress -- and Biot's flux -- and then took
  the weak-form derivative of `sigma + psi`: `d(psi*sigma)` instead of
  `psi*d(sigma)`. The extra term in the profile's gradient sent a low-frequency
  echo back from the top of the layer, the same size at any resolution (0.34 % of
  the record peak through a 200 m layer at 12 Hz; FD 0.01 %). The recursion now
  runs on the assembled divergence split by derivative direction (the
  mass-weighted nodal derivative, inter-element jumps included): 0.018 % there,
  and the late tail decays to 1e-6 instead of 1e-4. In 3-D the body-wave echo
  drops 20-70x; a surface wave meeting a side layer under-resolved (40 m
  elements at 30 Hz) still reflects as much as before. `impl='c'` keeps these
  memories per node (`Sem3dVsForwardInput.a_n`, `.P`; backward `.lP`): a core
  built from this tree is needed.
- `ViscoAcoustic` with `dh=(dz, dx)` and `dz != dx`: the spectral attenuation
  and dispersion filters (eager and `impl='c'`) built |k| from dz on both axes,
  so the x wavenumbers were scaled by dz/dx and the Q response depended on the
  grid orientation (a transposed problem's record differed by 28%). They now
  use both spacings; uniform grids are unchanged.
- The last sample of a `PropSEM` derived receiver component no longer spikes.
  `p = -d2(chi)/dt2` and `vx`/`vz` = `du/dt` repeated the last base sample
  past the end of the record, so the final `p` sample was a first difference
  over `dt^2` (717 after 103 on a 97x193 potential-form run) and the final
  velocity sample half a step off. The end is now the second-order one-sided
  difference: a record cut at `nt` ends within 1-2 % of the longer record's
  value there (was up to 9x its peak), on both backends.
- The SEM C-PML placement guard no longer flags a source or receiver on the
  model's edge column (`ix = 0` / `nx - 1`). PropSEM adds the layer outside
  the model, so that column is the band's inner edge, but the band's
  thickness comes out of float32 mesh coordinates (200.00002 for 200 m) and
  the comparison had no tolerance: `"in left band (x<200.0)"`. Points within
  round-off of the edge now count as inside. The warning that does fire says
  that on PropSEM such a point is outside the model grid and names
  `pml_guard='off'` as the forward-call option it is, instead of advising a
  smaller `pml_thickness_elements`, which PropSEM does not take.
- A `PropSEM` source or receiver above the `topography` is refused up front,
  naming the point and the surface row of its column, on every backend. It
  used to reach the curved-mesh locator, which said only `could not locate
  (x=..., z=...) in any Quad9 element of column ex=..`. A point on the
  surface row (fractional rows and columns too) is accepted as before.
- The acoustic C-PML's `db/dz` on a topography or interfaces mesh. The double-convolution
  step takes the derivative of the recursion coefficient across the layer, which both
  builders took with column 0's z axis for the whole mesh; such a mesh grades every column
  differently, so `db/dz` came out off by the ratio of the column heights (1.4 under a 400 m
  hill on a 1000 m model). Every grid line now takes its own coordinates, in 2-D and 3-D
  (`sweep.sem.cpml._axis.gradient_along`); flat meshes are unchanged bit for bit
  (`test/sem/test_sem_acoustic_cpml_profile.py`).
- **`ViscoAcoustic`'s Q gradient carries the frozen exponent's share, on every backend.**
  The spectral terms raise |k| to the model average `gbar = mean(arctan(1/Q)/pi)`, frozen
  in space as in Zhu & Harris (2014), but `gbar` still moves with Q and every backend
  dropped that path: eager and jax detached the exponent, impl='c' took the fractional
  grids as data. Against finite differences the Q gradient was 42% off along a broad Q
  perturbation, and with the reference frequency above the source band it had the wrong
  sign. Eager and jax keep the exponent on the graph; impl='c' carries it on a fifth
  prepared model `G` (`gbar` over the model, added only when Q needs a gradient), whose
  gradient the backward accumulates through the exponent-differentiated grids
  `2 ln|k| D` (one more spectral filter per step and term). Now within 2e-3 of finite
  differences on all three, c vs eager 7e-5. (`test/test_visco_acoustic_exponent_gradient.py`)
- **`ViscoAcoustic(phase_shift=False)` on `impl="c"`: the gradients are right and
  repeatable.**  With the amplitude damping alone, the backward copied the real parts
  of the filtered adjoint field into the buffer it was reading them from, a race
  between CUDA thread blocks.  The wavelet, vp, Q and omega gradients were off by up
  to 1.3% (against a float64 eager reference; the size depends on thread timing) and
  changed from run to run, in every memory mode.  The copy now goes to a free buffer;
  c matches eager to float32 rounding (~1e-6) and repeats bit for bit.  The default
  (`phase_shift=True`) was not affected.  The spectral kernels' launchers now refuse
  an output that overlaps an input.  (`test/test_visco_acoustic_cuda.py`)
- **`AcousticElasticSEM2D`: a sea floor through a side C-PML band absorbs like the rock
  alone.** The coupling took its plain terms inside the bands, where each domain's C-PML
  carries its stretching into the interface: the solid's form is scaled by `s_x s_z`, so its
  load is `(s_z*p n_x, s_x*p n_z)`, and the fluid's double-convolution form leaves
  `(1/s_x)*u_x n_x + (1/s_z)*u_z n_z` -- on a horizontal sea floor, `s_x*p` on the solid and
  the plain term on the fluid. With 200 m of water over rock, 10 Hz, 20 m elements and a
  ten-element layer, the records 10 m above and below the floor and 300 m below it differed
  from a box with no boundary within reach by up to 9e-3, 8e-3 and 4e-2; with the stretched
  loads 1.3e-3, 2.2e-3 and 3.8e-3, the C-PML's own level on the rock alone (2.4e-3, 2.3e-3,
  3.8e-3). SPECFEM2D stretches both loads by `s_x` (`compute_coupling_viscoelastic_ac`,
  `compute_coupling_acoustic_el`), right for its fluid, which it scales as well; on ours the
  `s_x` on the fluid load brings the error back to 1.3e-2. The interface points in a band
  carry four memories each (`sweep.sem.coupling.InterfaceCPML`, the profiles' new per-axis
  `sigma_*`/`d_*` and `alpha_*`), on both backends, the shot batch, boundary saving and
  domain decomposition (`test/sem/test_sem_fs_cpml_interface.py`).
- The SEM C-PML profiles no longer take a node on an absorbing layer's inner
  edge into the layer. Its coordinate equals `lo + L` (`hi - L`) only up to
  round-off, and `coord < lo + L` counted it in whenever it fell an ulp short:
  `d ~ 1e-30 d_max`, `alpha = alpha_max`, and every element touching it joined
  the band -- one physical element column or row, on that side only (287 band
  elements instead of 272 on a 38 x 19 mesh), in the eager band split, the
  `impl='c'` interior fast-path mask and the boundary-saving rings. It hit 576
  of 1248 meshes scanned, float32 and float64, flat, topography and 3-D. The
  displacement and velocity-stress elastic, acoustic 2-D/3-D and DD axis
  profiles now count a node in only past 16 ulps of the axis extent;
  coefficients inside the layer are bit-identical. Where such a node also lay
  in the other axis's layer it took the corner formulas, whose separation
  could move its `d` by a few percent; that is gone too. Records and gradients
  move by round-off (3e-14 in float64) unless that separation acted: then by
  8e-7 at surface receivers, and 3e-5 with the source and receivers next to
  that corner.
- 2-D `Elastic`, `ElasticBorn` and `ViscoElastic` refuse a PML that runs
  between two faces of the other axis that have none, one of them free --
  `free_surface=["top", "bottom"]`, `["top", "left", "right"]` and the four
  other such layouts, or a free face opposite an `abcn` 0 face -- with a
  `ValueError` naming the faces. The solid between them is a plate whose
  backward-propagating Lamb modes a PML amplifies (Loh et al. 2009): on eager
  and `impl='c'` these runs grew 1e2-1e4 times every 1.25 s from about 2 s on,
  the growth converges under grid refinement at the plate's S1
  zero-group-velocity frequency, and no PML width, CFS shift or damping stops
  it. Keep one face of the pair absorbing, or free all four. `Acoustic` and
  `ViscoAcoustic` accept every layout; an equation declares a solid with
  `free_plate_unstable`.
- **`impl='c'` with topography: receivers above the surface moved the
  gradient.**  The acoustic image method clears the vacuum above the surface
  every step, so a receiver there records an identically-zero trace and can
  add nothing to a loss -- eager's gradient is exactly the gradient without
  it.  The compiled backward injected that receiver's cotangent into the
  vacuum, where the adjoint kernels neither update nor clear it, and the solid
  cells next to it read it back: the gradient moved by 5-40% (`Acoustic`,
  `Acoustic3D`).  The backward now zeroes the cotangent of a receiver above
  the surface -- the transpose of the forward's air clear -- for equations
  that declare `air_cells_are_vacuum` (no kernel change).
- **`impl='c'` refuses a wavelet that requires grad where its backward
  returns none**: `Elastic`, `Elastic3D`, `ElasticVRR`, `ElasticTTI2nd`,
  `ElasticTTISG`, `ElasticTTISG3D`, `ViscoElastic`, the four DAS equations
  and `AcousticVTI1st` / `AcousticVTI1st3D` raise `NotImplementedError`
  before anything runs. They left `wavelet.grad` at None without a word, so
  a wavelet inversion through them never moved.  Detach the wavelet, or use
  `impl='eager'`.  `Acoustic`, `Acoustic3D`, `AcousticVTI`, `AcousticTTI` and
  `ViscoAcoustic` return the wavelet gradient as before.
- **`impl='c'`: several gradient forwards on one propagator before their
  backwards give the right gradient.** The boundary strips, `last_two` and the
  checkpoint snapshots a backward reads lived on the propagator, and the next
  gradient forward rewrote them: `(loss(A) + loss(B)).backward()`, or any
  second forward before the first one's backward, reconstructed the earlier
  call from the later one's boundaries.  With `BoundarySaving()` on GPU or CPU,
  in every `storage_dtype`, the gradient came out wrong without a warning
  (relative L2 error 0.13-1.6 on two-shot test problems); disk storage and
  `Ckpt()` raised "modified by an inplace operation".  That storage now belongs
  to the forward whose backward is pending, and a forward that finds it taken
  allocates storage of its own, freed with its graph.  A forward -> backward
  loop allocates nothing extra; `Full()` was always right.
- **`impl='c'` under `torch.no_grad()` prepares no backward**, whatever
  `requires_grad` its inputs carry.  A per-shot wavelet `(nshots, nt)` that
  requires grad reaches the compiled forward as a view, which keeps
  `requires_grad=True` under no_grad, so such a call (a line search or a QC
  forward during a wavelet inversion) saved the boundary ring and allocated the
  adjoint fields, kept the whole `nt` history under `Full()`, and was refused
  by `AcousticVRZ` and the Born equations ("does not return the wavelet
  gradient") and by boundary saving under `topography=`.  Whether a call runs
  a backward is now decided before the autograd Function, from grad mode.
- **`impl='c'`, `BoundarySaving(storage="disk")`: a no_grad forward between a
  gradient forward and its backward no longer breaks that backward.** It
  zeroed the host staging and `last_two` the backward reads, which then raised
  "modified by an inplace operation".  Only a call that saves boundaries
  touches the boundary storage now -- which also ends the "batch growth"
  failure: after a boundary-saving gradient call, a no_grad call with more
  shots narrowed that call's boundary ring past its end and raised
  `start (0) + length (n) exceeds dimension size (m)`.
- **`ModelParallel` refuses a forward while a backward is pending.**  Its
  backward reads the ring and geometry the instance keeps for its last
  forward, so a second forward -- `torch.no_grad()` included -- gave the
  pending backward a wrong gradient with no error.  It now raises
  `RuntimeError`; call `backward()` after each forward.
- `PropTorch(impl='c')` refuses a model that is not float32 with a `TypeError`
  naming it (`models[0] ('vp') is torch.float64`), in every memory mode. A
  float64 or int64 model used to fail deep in the core with a message about the
  "boundary storage tag", a float16 or bfloat16 one aborted the process, and an
  int32 one was read as float bits and gave a wrong record. `impl='eager'`
  still casts models to float32. A `ModelParallel` whose first call is refused
  this way no longer keeps the refused dtype: it used to rebuild its one-time
  capture in float64 on every later call, float32 models included.

## [0.3.6] - 2026-10-29

### Added
- **`ElasticBorn`: Born modelling for the 2-D first-order elastic equation**
  (Li, Guo, Li & Alkhalifah 2019, doi:10.1190/geo2017-0722.1, eq. 5 in
  velocity-stress form).  Models `vp, vs, rho` (background) and `dvp, dvs,
  drho` (absolute perturbation); fields: the Elastic set plus its scattered
  twin `svx, svz, ssxx, sszz, ssxz` with its own CPML memories.  The scattered
  step is the exact Jacobian of the Elastic step (stencil, CPML, per-edge free
  surface and topography, the Robertsson surface coefficient included), so the
  scattered record is the directional derivative of the Elastic record.
  `impl='eager'` returns every gradient by autograd, the background ones being
  the elastic RWI gradient; boundary saving reverses both fields exactly.
  `impl='c'` (`elastic_born2d`) runs both fields in one fused velocity and one
  fused stress kernel and reuses elastic2d's backward for the `dvp, dvs, drho`
  gradients in every memory mode; it refuses the background and wavelet
  gradients.  `CUDALayoutSpec.backward_state_slots` lets a driver's backward
  bind a subset of its forward slots.  Notebook 45 (`45_lsrtm_elastic`) models
  Born data, checks them against `Elastic`, images the three perturbations by
  RTM and LSRTM and takes the elastic RWI background gradient.
- **`sweep.datasets` gains `chevron-fwi-2014`**, the SEG 2014 Chevron FWI
  synthetic: 1600 shot gathers (321 receivers, 8 s at 4 ms, isotropic elastic,
  marine, with free-surface multiples), the starting vp, the source wavelet
  and a well log, with their geometry.  Chevron never released the true
  model, so the entry returns `vp_init` and no `vp`; `fields=` and `shots=`
  limit what is read.  The files come from the project's Hugging Face copy,
  else from the bucket's original archive as the Internet Archive captured
  it, all pinned by sha256.
- **`AcousticVTI` / `AcousticTTI` on `impl='c'` (`qp_vti2d` / `qp_tti2d`).**
  The pure-qP equations of Liang et al. (2023, doi:10.1190/geo2022-0292.1,
  eqs 19-20 and A-7) get CUDA kernels for the forward, the full-storage
  backward and the boundary-saving backward (gpu / cpu / disk, fp32 / fp16 /
  bf16; int8 is refused), orders 2-8 and runtime order; records match eager to
  1e-6-2e-4.
  The backward needs the forward state of step it+1 at reverse step it, in the
  absorbing layer too, so full mode stores five fields per step and boundary
  saving stores them on the whole CPML frame (`cuda_layout.boundary_frame`:
  the band starts `abcn` cells outside the physical box and runs `abcn` past it
  tangentially) and rebuilds the deep interior. No checkpointing.
  `PropTorch` warns once when `dt` breaks the scheme's stability condition
  (the paper's eq. B-9 for VTI; a bound from the safe side for TTI).
- **`s_gradient=` on the qP equations: `'adjoint'` (default), `'frozen'`,
  `'exact'`.** S_n takes its direction from the wavefield, so the step is
  nonlinear in `h1`, and its exact derivative is ill-conditioned: eager fp32
  and fp64 differ by 2-3 % on the canonical gradient test (1e-7 when
  epsilon == delta), and two eager runs do not agree bit for bit. `'exact'` is
  that derivative (`memory=Full()` only on `impl='c'`); `'frozen'` transposes the
  step with S_n held at the forward field (linear adjoint, consistent to
  rounding); `'adjoint'` propagates the adjoint wavefield with its own S_n, the
  adjoint of the wavenumber-domain eq. 14. The forward is the same in all
  three. **This changes the default eager gradient of `AcousticVTI` /
  `AcousticTTI`** (it was `'exact'`).
- **`AcousticVTIBorn` / `AcousticTTIBorn`**: the Born equations of the qP
  pair -- background and scattered qP fields, each with its own S_n, the
  scattered one driven by the reflectivity `mp` times the background update
  (derivation in docs/user-guide/qp_born.md). Eager and `impl='c'`
  (`qp_vti_born2d` / `qp_tti_born2d`, full and boundary saving); the compiled
  backward returns the `mp` gradient and refuses the background models' and
  the wavelet's. Example: `docs/notebooks/34_lsrtm_qp_vti_tti.ipynb` (RTM and
  LSRTM of a tilted anisotropic bed with the isotropic, VTI and TTI operators).
- **`Biot`: 2-D low-frequency Biot poroelastic waves** (eager).  Solid
  velocity, Darcy flux, total stress and pore pressure on the Virieux
  staggered grid; the stiff viscous drag is integrated exactly, so any
  permeability runs at the fast-P time step and the Darcy limit is exact.
  Open-pore top free surface.  `biot_from_rock` builds the eight coefficients
  from rock properties (differentiable).  Boundary saving is refused (the
  drag is dissipative); gradients use checkpointing.
- **Eager boundary saving for `Elastic3D`, `DASMu`, `DASMu3D` and
  `ElasticVRR`**, free surface included: their step now splits into two
  reversible halves.  Against full storage the gradients agree to 3e-5 to
  3e-4.
- **Eager `storage='disk'` for the boundary ring**: pinned staging slots and
  background threads that write and read temp files; I/O errors raise.
  `storage='cpu'` now copies through pinned memory on a side stream and
  prefetches for the reverse pass (`Elastic3D` at 192^3 on a V100: 11.8 s to
  7.8 s, against 7.7 s with the ring on the GPU).  `pinned_memory`,
  `disk_dir`, `transfer_interval` and `ring_buffers` now reach the eager
  backend; they used to be dropped silently.
- **`EagerOptions(cpml_strips=True)`** keeps the CPML memory fields on the
  absorbing strips only, for 17 equations.  Off by default; uncompiled it is
  bit-identical to the full-grid layout.
- **`sweep.sem`: a spectral-element solver for irregular topography.**  Quad9 /
  Hex27 curvilinear meshes fitted to the free surface and GLL points with a
  diagonal mass matrix: the acoustic potential, elastic and coupled
  fluid-solid equations in 2-D, acoustic and elastic in 3-D, all with C-PML
  but the displacement-form elastic `ElasticSEM2D`, `ElasticSEM3D` and
  `ElasticSEM3DDeformed`.  `PropSEM` takes `PropTorch`'s constructor and call:
  `abcn` grid cells of C-PML (whole elements) outside the model, whose
  gradient stops at the model edge as FD's does; the `free_surface` edge
  spec; per-column `topography` rows; `memory=Full()` / `BoundarySaving()` /
  `Ckpt()`; `impl=None` (auto); `nt` from the wavelet; the `source_type` names
  (`["sxx", "szz"]` an explosion, `["vz"]` a vertical force, with FD's
  waveform) and `return_wavefield` snapshots on the grid.  Boundary saving
  (fp32 / bf16 / fp16 / int8 band rings), shot batching, per-shot models,
  local-window FWI and an x-strip domain decomposition (`SEMModelParallel`).
  User guide: `docs/user-guide/sem.md`; examples: the SEM section (notebooks
  41-44).
- **`BiotVSSEM2DDeformed`: Biot poroelastic waves on the SEM.**  The FD `Biot`'s
  velocity-stress-pressure form with the Darcy flux on the Quad9 mesh, its eight
  coefficients and its `source_type` / `receiver_type` names through `PropSEM`.  The
  pore pressure is continuous and the flux element-local, so the pore fluid is the
  acoustic pressure SEM (with the flux continuous, as in SPECFEM2D, a point source
  excites grid-scale modes along its grid lines); the viscous drag integrated
  exactly per node, C-PML, an open-pore free surface (`p = 0`) that a `topography`
  carries too.  Checked against analytic and wavenumber-integration solutions, the
  FD records and SPECFEM2D's `poroelastic_semi_infinite_homogeneous` example.  2-D,
  eager, no boundary saving.  The receiver gather now also reads element-local
  fields (the flux and the stresses).  With SPECFEM2D's other poroelastic
  features: a point force `fx` / `fz` and flux sources `qx` / `qz`; an anisotropic
  permeability (`BiotAnisoPermSEM2DDeformed`, the drag a tensor); the viscous
  attenuation (`equation_options={"viscous_q": (Q0, f0)}`, a standard linear
  solid); fluid (`rho = 0`) and dry elastic (`M = 0`) regions in one model, coupled
  as in SPECFEM2D (open pores to a fluid, sealed to a dry solid), sources loading
  only the fields of their medium.  `sweep.equations.biot_params`: the drag tensor,
  the fluid and dry-solid coefficients, and the parameter families of Morency, Luo &
  Tromp (2009) with their kernels by the exact chain rule.  Checked against
  SPECFEM2D runs of each and its `poroelastic_acoustic` example.
- **`PropSEM(equation_options=...)`**: an equation's own `build` keywords; a name the
  equation does not take is refused.
- **`impl='c'` for `sweep.sem`.**  The SEM CUDA kernels are 43 entries of the
  core (kind 3 of the C API, called through `sweep_sem_call`), their input
  structs generated from `cuda/equations/sem{2,3}d/*_types.h` like the FD ones.
  The core's C ABI is now 3: a core built from an older tree is refused at
  load -- rebuild it.
- **`sweep list equations` and `sweep show` cover the SEM equations**, and
  the API reference has SEM pages (`PropSEM`, the equations, meshes and C-PML,
  `SEMPropagator`, SEM domain decomposition).  `sweep --help` points to
  `sweepx` for task runs.

### Changed
- **The Born equations are named Born, not LSRTM** (no aliases kept):
  `AcousticLSRTM` / `AcousticLSRTM3D` / `AcousticVTILSRTM` / `AcousticTTILSRTM`
  are `AcousticBorn` / `AcousticBorn3D` / `AcousticVTIBorn` / `AcousticTTIBorn`
  (modules `acoustic_born`, `acoustic_born3d`, `qP_born`), and the CUDA side
  follows: `acoustic_born2d` / `acoustic_born3d` / `qp_vti_born2d` /
  `qp_tti_born2d` entries, kernel and slot-table names.  LSRTM is the
  inversion these operators serve; `SWEEP_LSRTM_SPLIT_III` keeps its name.
- **`ElasticCurvilinear` on `impl='eager'` runs 1.8-5.5x faster per step
  compiled, gradients 3-3.5x, and takes `EagerOptions(cpml_strips=True)`.**
  Under `torch.compile` its asymmetric stencils, the free-surface closure block
  and the Kreiss-Oliger filter now run as shifted slices that fuse with the step;
  they were cuDNN convs and an einsum, and the operator's kernel cache, keyed by
  a tuple holding a `torch.dtype`, hid their taps from Dynamo, so the graph
  broke at every derivative.  The filter runs on the surface band only, and the
  CPML memories can sit on the absorbing strips, which on shot batches gives
  another 1.1-1.2x and halves the gradient memory (2048² x 4 shots: the
  gradient used to run out of 48 GB, now 36 GB, 17 GB with strips).  Measured
  at order 16 on an RTX 6000 Ada, 1024²-2048² grids; the gain grows with the
  grid and the shot count.  Uncompiled the record and the gradients are bit for
  bit the old ones; a single shot (1024²) runs 1.3x faster forward and 1.8x
  faster gradient there, from the receiver change below.
- **A receiver footprint (`source_receiver_stencil`: `ElasticCurvilinear`'s
  5x5, `ElasticTTI`'s 3x3) is gathered with one `index_select`** where it took
  one per tap, and its backward scatters the taps into one zeroed field where
  every tap zeroed a full field for autograd to sum: per step and receiver
  field, a third of the forward launches, and one full field written in the
  backward where there were one per tap.  The taps are summed in the old
  order, forward and backward, so records and gradients are bit for bit the
  old ones.
- **`ElasticCurvilinear` follows Bartana, Xu & Rickett: collocated fields,
  asymmetric first-derivative operators and a rotated traction-free surface.**
  The momentum equation is discretised as a divergence, whose operator is the
  negative transpose of the gradient, so the spatial operator is self-adjoint;
  the metric terms are built with that same divergence, so a constant stress
  state accelerates nothing.  The staggered chain-rule version this replaces
  diverged on a Gaussian hill (a 30% slope went to NaN at 1.2 s); over 6 s the
  new one stays finite and decays on every hill tried.  A Kreiss-Oliger filter
  over the surface band (`surface_damping`, default 3e-2) removes the spurious
  surface mode the ghost-free closure supports.  `spatial_order` defaults to 16
  (the paper's L = 8).  On curvilinear equations `topography=` may hold
  fractional rows, and sources and receivers are physical grid indices, as on
  every other equation, fractional rows allowed -- they used to be the
  boundary-fitted grid's own rows, counted from the surface, whose spacing is
  not `dh`.  The propagator maps them onto the nearest computational row and
  refuses one in the air; `PropTorch.to_computational()` shows where a
  position lands.  Snapshots come back on the physical grid too, zero in the
  air (`snapshot_grid='computational'` returns the grid's own rows).  And so
  are models: each column is sampled, linearly and differentiably, at the
  depth of the grid's rows, so the gradient comes back on the physical grid;
  the rows above the surface are not read and get none.  Models used to be
  read as the grid's own rows, which pushed a layer that follows the surface
  down by the depth of the surface.
- **`Acoustic3D` and `AcousticVRZ3D` on `impl='c'` run 1.2-1.8x faster per
  step.**  The forward step, the boundary-saving reconstruction and the
  adjoint step each ran as one launch over the padded grid, every thread
  carrying the CPML path.  The forward and adjoint steps now launch the
  interior and the six PML slabs around it separately, with per-axis CPML
  terms, and the reconstruction launches only its own box.  The
  `AcousticVRZ3D` model gradient is one 2.5-D tiled kernel at orders 2-8
  (z-taps in registers, or through L1/L2 on GPUs with a large L2; the result
  is the same either way).  Boundary-saving step, orders 4-8, 200x240x320 to
  400^3 with a 20-cell PML: `Acoustic3D` 1.4-1.8x on V100, A100 and H200;
  `AcousticVRZ3D` 1.6-1.7x on V100, 1.4-1.8x on A100, 1.2-1.7x on H200;
  order 2 1.2-1.5x.  Full-wavefield mode at orders 4 and 8: 1.2-1.8x.  Under
  `ModelParallel` (4x V100, orders 4-8) 1.1-1.4x for `Acoustic3D` and
  1.4-1.5x for `AcousticVRZ3D`: a tile's cut faces carry no PML.
  `Acoustic3D` records are bit-identical; its gradients and the
  `AcousticVRZ3D` records and gradients move in the last bits (rel <= 1.3e-6).
- **`Acoustic` and `AcousticVRZ` (2-D) on `impl='c'` run 1.05-1.55x faster
  per step.**  Their forward and adjoint steps now launch the interior with
  its own kernel, which carries no CPML path (21-34 registers instead of
  48-80), and the CPML ring around it as one launch.  The `AcousticVRZ` model
  gradient is one 2-D tiled kernel at orders 4-8, and under boundary saving
  it also forms the reverse step's reconstruction (orders 2-8): one pass
  instead of the reconstruction, the source injection and the gradient as
  three launches.  Boundary-saving step with a 20-cell PML, 1024^2 to 4096^2,
  V100 / A100: `Acoustic` 1.07-1.21x / 1.05-1.27x; `AcousticVRZ` 1.27-1.32x /
  1.26-1.38x at order 4, 1.47-1.55x / 1.25-1.30x at order 8.  Full-wavefield
  mode at 2048^2: `Acoustic` 1.13-1.23x, `AcousticVRZ` 1.09-1.29x.  Records
  are bit-identical at orders 2-8 and the `Acoustic` gradients mostly so; the
  `AcousticVRZ` gradients (rel <= 1e-6) and orders above 8 move in the last
  bits, from FMA contraction alone: built with `--fmad=false`, the old and
  new kernels agree bit for bit.
- **`AcousticVRZ3D` under `ModelParallel` matches one card bit for bit at
  every order**; at orders 2 and 4 the two used to differ by ~1 ULP.  At
  orders 2-8 its backward also exchanges halos once per reverse step instead
  of twice (the pressure strips the gradient reads across a cut ride with
  lambda and p), 1.04-1.10x per DD step on 4x V100; a tile cut on both sides
  of an axis needs at least `spatial_order` cells along it.
- **The compiled eager step is faster and compiles once.**  Under
  `torch.compile` (the eager default) every derivative is now a zero-padded
  shifted slice that fuses into the step kernel, instead of a cuDNN
  convolution: on an A100 and a V100, 1.2-4.5x on 2-D forwards, 1.1-7.3x on
  2-D gradients, 2.5-10x at 128^3, and 1.3-3.9x less peak memory for a
  full-tape gradient.  Uncompiled eager keeps the convolution.  Sources are
  scattered from indices built once instead of through a full-grid mask, and
  records are stacked once instead of written step by step (V100: forward
  1.05-1.37x, gradient 1.08-1.22x).  A rollout compiles one graph instead of
  3-6: steps run uncompiled until their inputs' `requires_grad` flags settle,
  so the first gradient call with a cold compile cache takes 35-85 % of the
  time it did.  Uncompiled records and gradients are unchanged bit for bit;
  compiled ones move at fp32 rounding (<= 1.4e-6).
- **The eager step compiles as one graph from torch 2.2 on.**  torch 2.3
  compiles the GPU step with `allow_buffer_reuse=False` and runs the CPU step
  uncompiled, around two Inductor bugs fixed in 2.4 (one turned the
  `ViscoAcoustic` forward to NaN); torch 1.x runs uncompiled and warns once.
- **An eager source off the grid raises `ValueError`**; its flat index used
  to wrap around silently.
- **Eager boundary saving is refused for `ViscoAcoustic`, `AcousticVTI` and
  `AcousticTTI`**: reconstructing their wavefields backwards amplifies the
  round-off into a gradient 2-10 % off.  Use full storage or checkpointing
  (or, for the qP pair, `impl='c'`).

### Removed
- **The APM free surface (`topo_method='apm'`, `ElasticAPM`).**  Elastic
  topography is now `ElasticCurvilinear` (2-D, boundary-fitted) or the
  image-method staircase, which is also what `topo_method='auto'` resolves to
  for `Elastic` and `Elastic3D` (it used to be APM).  `topo_method='apm'`
  raises, and so does any name other than `'auto'` and `'image'` -- it used to
  run the image method.  With APM goes the only `impl='c'` path for 3-D
  elastic topography (forward only; it had no compiled backward); eager runs
  it with the image method.  The core's two APM entries (65, 71) are retired
  and their numbers not reused; the input-struct fields `topo_category` and
  `use_apm` stay, unused.
- **`SWEEP_VRZ_GRAD_SPLIT`.**  It put one card on the two-pass VRZ gradient so
  it matched `ModelParallel`; that now holds without it.  Setting it raises.

### Fixed
- **`PropSEM` no longer spends seconds per call locating its sources and
  receivers on a topography mesh.** A point on a deformed (Quad9 / Hex27)
  mesh was located by a Newton solve in torch scalars, one point at a time
  -- 0.07-0.18 s a point on a 3 km line meshed at 4-8 m -- and `impl='c'` kept the
  stamps keyed on the whole geometry of a call, so every new source position
  located every receiver again: 37 receivers cost 4.7 s per call against
  0.11 s of propagation (2-D elastic, 0.14 M nodes). The points of a call are
  now located in one batched Newton (float64, also on float32 meshes, where
  it used to stop at the float32 round-off) and stamped in one copy to the
  device, and every point's location and stamp are kept on the mesh, least
  recently used out first (`POINT_RECORD_SIZE` points), so a shot at the same
  receivers locates only its source. The same call now costs 0.12 s; 600
  never-seen receivers locate and stamp in 17 ms (were ~80 s). Locations are
  unchanged to 1e-13 on float64 meshes (records to 1e-15); on float32 meshes
  they are now exact, which moves records by ~3e-5, the old locator's own
  error there. `build_point_stamps` and `locate_points` take a list of points.
- **CPU math no longer depends on oneMKL's VML first-call race.** PyTorch's
  x86 wheels run `torch.sqrt` / `exp` / `log` ... on CPU float tensors through
  oneMKL VML, whose CPU detection is not thread-safe: on AVX-512 Intel CPUs the
  first multi-threaded VML op of a process could run a low-precision kernel in
  a worker's OpenMP chunk (`sqrt` up to 3e-4 off, `exp` 1.5e-4) -- one fresh
  process in five at 4 threads on a Xeon Gold 6148 with torch 2.14.1, never on
  AMD EPYC.  A model derived on CPU (`vp = sqrt(H / rho)`) came out wrong in
  that chunk, and `test_biot`'s undrained limit failed in one process out of
  four.  Importing `sweep` (with torch loaded) or `sweep.equations` now settles
  the detection with one serial 1-element call (`sweep/_mkl_vml.py`).
- **The second-order acoustic family's compiled backward is the exact
  transpose of its compiled forward, CPML band included** (`Acoustic`,
  `Acoustic3D`, `AcousticVRZ`, `AcousticVRZ3D`, `AcousticLSRTM`,
  `AcousticLSRTM3D`, `ViscoAcoustic` on `impl='c'`).  `db = np.gradient(b)` is nonzero one cell
  past the band and the 2-D `d(a psi)/dx` stencil reads M cells into it, but
  the forward ran the bare Laplacian there (the 2-D first reflection off the
  CPML was 6x larger than eager's), and the adjoints' interior bounds stopped
  one cell short of the forward's.  The LSRTM adjoint applied the forward CPML
  operator to the adjoint field inside the band, a discretisation of the
  continuous adjoint rather than a transpose (reflectivity dot test 0.11, now
  1e-6); its RWI backward no longer allocates the grid only that operator read
  (one padded grid per shot less in full and boundary-saving modes).  Checkpoint replays now step the CPML memory double-buffered (in
  place they raced the neighbours' reads, so two checkpointed backwards
  differed), and the vp image is the update actually applied,
  `vp^2 * w_sum`.  `ViscoAcoustic` runs the same 2-D forward kernel; its vp
  carrier, recomputed from the raw history, now takes the stored update on the
  M cells next to each CPML band (the history gains a few time slices, about
  1.5 % at production sizes), so with both attenuation terms off it matches
  `Acoustic` bit for bit again, and its checkpoint replay is double-buffered
  too.  Against an eager twin of each compiled forward (outer halo zeroed, the
  kernel's CPML form): records 5e-7 to 2e-5 and gradients 2e-6 to 2e-5 in
  every memory mode, the LSRTM RWI vp gradient at its fp32 floor (7e-5 in
  2-D, 1.8e-4 in 3-D); domain-decomposed runs stay bit-identical to one card.
  Wall time on a V100 changes by -5 % to +2 %.  Records and gradients of these
  equations change accordingly.
- **`AcousticLSRTM` / `AcousticLSRTM3D` and `AcousticVRZ` / `AcousticVRZ3D`
  on `impl='c'` refuse the gradients their backward never computed**: the
  wavelet's (LSRTM 2-D returned zeros, LSRTM 3-D the scattered adjoint sampled
  at the source, VRZ left `wavelet.grad` at None) and, for LSRTM with
  `memory=Ckpt(...)`, the RWI vp gradient (zeros).  Use `impl='eager'` for
  those.
- **`ModelParallel` refuses a wavelet that requires grad**, for every
  equation: the domain-decomposed backward returns the model gradients only
  and left `wavelet.grad` at None (`Acoustic` included, whose single-domain
  backward does return it).  Take that gradient from a single-domain
  `PropTorch` run.
- **`AcousticLSRTM` / `AcousticLSRTM3D` under `ModelParallel` with
  `BoundarySaving(storage='cpu')`: the gradient no longer changes from run to
  run.**  Their stepped backward built a copy stream of its own on every call
  -- DD makes one call per time step -- and the prefetch of the next step's
  boundaries that a call issued last stayed queued on that stream, which
  nothing waited on again; landing late, it overwrote the ring slot a later
  call had just refilled and was restoring from.  In 3-D two identical runs,
  and cpu against gpu staging, differed by up to 12 % of the gradient's peak,
  on one tile and across cuts; the 2-D backward has the same copies, small
  enough at the test sizes to land in time, but not at production sizes.  Both
  now run on the `BoundarySession` `ModelParallel` already holds, as the other
  DD equations do: every copy queues on one stream and every restore waits for
  the copy it reads (a stepped call without a session drains its stream before
  returning).  cpu staging under DD is bit-identical to gpu-direct and to
  itself in fp32 (`test/dd_offload_check.py` with `EQ=lsrtm`,
  `test/lsrtm_staging_check.py`).  `storage='disk'` is refused for the pair at
  construction: the drivers refused it across a cut but ran it on a single
  tile.
- **3-D boundary saving with `storage_dtype='int8'` / `'fp16'`: a race in the
  restore.**  The band-only restore kernel visits a cell on an edge or corner of
  the saved strip (or, on an axis thinner than two bands, a cell both opposite
  bands cover) once per band, and every visit wrote it.  int8 and fp16 storage
  quantize each face with its own per-block scales, so those copies differ, and
  the cell kept whichever thread wrote last: the gradient changed from run to
  run (`Acoustic3D` 2e-7 / 3e-6 relative with fp16 / int8 on
  `test/test_boundary_compact_kernel.py`), and under `ModelParallel` the
  cpu-staged gradient did not match gpu-direct bit for bit; the forward record
  was never affected.  Such a cell is now restored from one band only, the one the
  full-grid restore writes last, so the result equals the full-grid kernel's
  (`SWEEP_BOUNDARY_NO_COMPACT=1`) bit for bit at any block order, and cpu
  staging under DD is bit-identical to gpu-direct in every storage dtype.  It
  affected every compiled 3-D equation with boundary saving on gpu, cpu or
  async-disk storage: int8 since 0.1.0, fp16 since 0.2.0 (when it gained
  per-block scales).  fp32, bf16, synchronous disk and 2-D were not affected.
  New kernel `boundary_kernel3d_compact_owned`; every other kernel's machine
  code is unchanged.
- **Registered gradients under a free surface.**  `register_gradient(mode=
  'gradient')` and `imaging()` crop the accumulated image to the model face by
  face, as `EdgePadding` crops the autograd gradient; they cropped it centred,
  which with a free surface (no pad on top) or uneven per-edge `abcn` put it
  half the difference of the pads off.  On a curvilinear grid they also take
  it back to the model grid, and `imaging()` maps its sources and receivers
  as the forward does.
- **Boundary-saving gradients on a thin physical box.**  Where the physical
  box (PML excluded) is thinner than two restore strips along an axis -- fewer
  than `2 * (spatial_order / 2 + 1)` cells -- the strip imaging of `Acoustic`
  and `Acoustic3D` imaged the cells the two strips share twice, with two
  racing `+=`: the gradient there came out too large and changed from run to
  run (`Acoustic3D`, 3 cells in x: rel 4e-4 against full storage, now 7e-8).
  Each strip cell is now imaged once.  The elastic carrier capture, which
  enumerates the strips the same way (a copy, so the overlap was harmless),
  is clipped the same.
- **`sweep.datasets` downloads work again.**  The SEG open-data S3 bucket that
  served every download entry stopped serving anonymous downloads in 2026.
  The original files of `overthrust`, `seg-eage-salt`, `marmousi` /
  `marmousi2`, `bp-2004` and `bp-2007-tti` now come from the project's Zenodo
  records (one per model), then from the same files on Hugging Face
  (`shaowinw/seismic-benchmark-models`), with the bucket last.  A download is
  kept only if its sha256 matches the original, and a cached file is checked
  again on every load.  `overthrust:3d-acoustic` falls back to the HDF5 copy
  of the model on Zenodo, which gives the same grid; the `datasets` extra now
  installs h5py for it.  Existing caches are reused.  When no source answers,
  the error lists every source tried and the path to put the file at, and
  `sweep datasets download` prints it and exits with status 1 instead of a
  traceback.  `hess-vti` has no public copy left: it loads only from a cache
  or from its original files placed by hand.  `marmousi` (the full-size model,
  read from the Marmousi2 archive, and the embedded demo derived from it) now
  carries Marmousi2's CC-BY-4.0 license and cites Martin et al. (2006).  The
  example download scripts under `examples/models/` use the same sources.
- **Eager boundary saving under `torch.compile` no longer keeps a dropped
  propagator's GPU memory** (its workspace and its last rollout's ring and
  frames: a reference cycle through the autograd graph, which gc cannot
  see).  A second backward of the same rollout now raises; it used to return
  a wrong gradient silently.
- **`ViscoAcoustic` with per-shot models `(B, nz, nx)`.**  The fractional
  exponent was averaged over the whole batch, so each shot's result depended
  on the other shots' Q (1.7e-3 in the data, 8e-4 in the gradient against
  one shot at a time).  Each shot now takes its own, on eager and
  `impl='c'`; a shared model is unchanged bit for bit.
- `backend_concat` and `zero_edge_halo` accept numpy 2 and JAX arrays.

### Documentation
- Notebook 33 (new): eager, eager with CPML strips and `c` on forward,
  full-storage and boundary-saving runs -- time, compile time, peak memory
  and gradient agreement.  On the 3-D acoustic case `c` is 1.9x faster than
  eager for a full-storage gradient and 2.5x for a boundary-saving one.
- Notebook 38: poroelastic traveltime kernels by autograd through `Biot`,
  three parameterizations (Morency et al. 2009).
- Notebook 39: poroelastic radiation patterns, Born analytic against `Biot`,
  four parameterizations (after Yang et al. 2019).
- Notebook 40: `Biot` wavefields -- fast P, slow P and S, four viscous regimes
  against the analytic solution, Dai et al.'s two layers under an open-pore
  free surface.
- API page and equations-table row for `Biot`.

## [0.3.5] - 2026-10-05

### Added
- **`AcousticLSRTM` / `AcousticLSRTM3D` (`impl='c'`) return the velocity
  gradient.**  `vp.grad` used to come back zero; the full and boundary-saving
  backwards now compute the RWI tomographic gradient (Wu & Alkhalifah 2015,
  terms II+III+IV): a background adjoint driven by the coupling transpose,
  plus the scattered field (its `u_tt` stored in full mode, reconstructed in
  boundary-saving mode).  It is paid for only when `vp` requires grad, decided
  per call: a classic LSRTM (reflectivity only) keeps 0.3.4's buffers and
  cost; with the vp gradient a V100 backward takes 1.5-1.8x the time and
  1.4-2.0x the memory.  Against eager, with the reflectivity reaching the CPML
  band: rel 2.4e-4 (2-D), 6.2e-4 (3-D).  The checkpointing modes still return
  `vp.grad = 0`.
- **The image-point term III on its own.**  With `SWEEP_LSRTM_SPLIT_III=1`,
  `vp.grad` holds II+IV and `sweep.propagator.last_grad_split_iii()` returns
  III on the model grid, for the paper's `(II+IV) + beta*III` (eq. 18-20).  The
  core ABI gains `BackwardInput.grad_split_iii_out`: the layout probe refuses a
  0.3.4 core under this package, and the other way round.
- **Domain decomposition for `AcousticLSRTM` / `AcousticLSRTM3D`.**
  `ModelParallel` rotates and halo-exchanges both fields, in the forward and
  in the boundary-saving backward with its reconstructions; record and
  gradients are bit-identical to one card on 4x V100, with and without the vp
  gradient.

### Documentation
- Notebook 31: frequency-selection FWI (Tromp & Bachmann 2019) on a
  towed-streamer Marmousi, multiscale with its own grid and time step per band.
- Notebook 32: where the RWI velocity gradient comes from -- `Acoustic` gives
  term I, `AcousticLSRTM` gives II+III+IV -- in 2-D and 3-D, with the beta-III
  split and the memory modes.
- One citation style for every notebook's Reference cell, fields checked on
  Crossref.

## [0.3.4] - 2026-10-02

### Changed
- **Smaller wheel: every CUDA kernel is compiled once.**  A kernel template
  launched from a header -- a driver hook or a `LAUNCH_*` macro -- was
  instantiated (five stencil orders x every arch of the fat binary) in every
  translation unit that included it, called or not: an equation's forward and
  backward units, and every equation sharing a kernel family (`Elastic` /
  `DASMu` / `ViscoElastic`, `Elastic3D` / `DASMu3D`, `Acoustic` /
  `ViscoAcoustic`).  Kernels defined in headers were compiled into each
  includer the same way.  Each family is now instantiated once, in its
  `kernels.cu`, and launched through a table of its stencil-order
  specializations (`launch/by_order.cuh`): the cu12 core drops from 157.3 to
  70.8 MB, the cu13 core from 189.9 to 85.8 MB and the wheel from 93.1 to
  42.4 MB (PyPI's per-file limit is 100 MB).  The machine code of every kernel
  on every arch is byte-identical to 0.3.3's.

## [0.3.3] - 2026-10-02

### Added
- **ViscoElastic: 2-D visco-elastic equation (generalized standard linear
  solid), eager and CUDA (`impl='c'`) backends.**  The rheology SPECFEM2D
  (and so SeisFlows) uses:
  `n_sls` Zener bodies (default 3) with relaxation times fixed by the band,
  memory variables advanced with the trapezoidal rule, on the `Elastic`
  staggered-grid step (shared, not copied: the velocity-gradient/CPML/free-
  surface block of the stress sub-step is factored into
  `elastic_velocity_gradients`; `Elastic` and `DASMu` stay bit-identical).
  Models are `vp, vs, rho, Qp, Qs`, velocities given at the reference
  frequency `f_ref` (SPECFEM's `READ_VELOCITIES_AT_f0`), and all five carry
  gradients.  Each mechanism's strength is the least-squares constant-Q fit,
  linear in the strengths (a rational function of 1/Q, evaluated elementwise
  with an analytic backward), so Q stays within ~5% of target over the band
  for Q >= 10 (~9% at Q = 3).  `Q = inf` reduces bit-exactly to `Elastic`.
  The flat free surface (per edge) solves the surface normal strain rate so
  the traction stays zero through the memory variables.
  `ViscoElastic.unrelaxed_velocities` gives the velocities the explicit
  update runs at, for the CFL check.  Checked against the exact 2-D
  homogeneous Green's function (P and S spectral ratios to 2e-4 / 2e-3) and
  against SPECFEM2D with a free surface (visco/elastic spectral ratio: median
  deviation 0.3-2% over 4-25 Hz; time-domain misfit no larger than the
  elastic-vs-elastic baseline).  The CUDA backend is a set of staggered-
  skeleton traits derived from elastic2d's (`visco_elastic2d/driver_traits.cuh`,
  a template on the mechanism count): Elastic's velocity kernel, source /
  receiver / rho-correction plumbing and adjoint stencil transposes, plus the
  visco stress update and its hand-derived exact adjoint (memory variables,
  surface solve and its material derivatives) with the gradient imaging fused
  into it in every mode.  `full`, chunk- and recursive-checkpoint backwards,
  all three bitwise equal.  c vs eager: records and all five gradients agree
  at the Elastic c-vs-eager floor (<= 8.8e-5 over 72 source x receiver x
  geometry x free-surface combinations with PML, <= 1.3e-5 in a closed box,
  surface rows included).
  Not supported: boundary saving (default falls back to `full`), topography,
  domain decomposition (all refused explicitly).

## [0.3.2] - 2026-10-01

### Fixed
- `impl='eager'` no longer fails when `torch.compile` cannot build the step,
  e.g. on CPU with g++ older than 10 (`InductorError: CppCompileError`, raised by
  the first forward of a plain CPU run, since `use_compile` defaults to True).
  The step runs uncompiled instead, with one `RuntimeWarning`; results are the
  same. Errors raised by the step itself still propagate.
- A `pml_type` the equation was not written for is refused with a `ValueError`
  at construction. It used to reach the kernels, which read the PML profiles
  positionally: `Elastic` with `pml_type='cpmlr'` and `impl='c'` aborted the
  Python process on a C assert. Each equation's options are in its new
  `supported_pml` property (also in `Equation.defaults()`); every equation has
  one, except `Acoustic1st`, which also takes `'spml'`. Leave `pml_type` unset.
  The README, docs, notebooks and examples no longer pass it.

## [0.3.1] - 2026-10-01

### Added
- `Full`, `BoundarySaving` and `Ckpt` are exported from `sweep.propagator`
  (only the deprecated `MemoryOptions` family was).

### Fixed
- `sweep.backend.torch.binding.diagnostics()["shim"]` read `"ctypes"` on a
  `SWEEP_BUILD_CUDA=1` install, whose compiled `sweep._C` is the pybind shim;
  it now reads `"pybind"` there, as under `SWEEP_JIT_FULL=1`.
- A typed strategy inside `cuda_options=CUDAOptions(memory=...)` did not reach
  the `impl='c'` backend: `Ckpt()` and `Full()` raised a "conflicting
  gradient-memory mode" `ValueError` at construction, and
  `BoundarySaving(storage='cpu', pinned_memory=True)` silently built the
  default GPU ring.  It is now read exactly like `memory=`.
- `AcousticCurvilinear` / `ElasticCurvilinear` counted as compiled bindings
  because their `_C()` stub (which only refuses `impl='c'`) was callable, so
  `impl=None` on a CUDA device picked `'c'` and raised `NotImplementedError`.
  A binding now needs a `C_NAME`: both report no binding (the CLI prints
  `no`), `'auto'` runs them eager, and an explicit `impl='c'` falls back with
  a `UserWarning` like any eager-only equation.
- `ModelParallel` decomposed a propagator built with `topography=` as a
  flat-top problem, silently (the tiles never carried the surface, and
  boundary saving under a surface is wrong anyway).  It now refuses it with
  `NotImplementedError`.

### Documentation
- README and the installation page are shorter; the release-core build rules
  moved to *Developer › Release cores*.
- The API reference, user guide, examples and notebooks were audited against
  the 0.3.0 code: wrong signatures and defaults, removed or renamed APIs,
  deprecated spellings shown as current, and stale JIT-era install claims
  were fixed.

## [0.3.0] - 2026-09-30

### Added
- **The wheel ships a prebuilt CUDA core; first use of `impl='c'` no longer
  needs nvcc.**  The CUDA kernels are built once, ahead of the wheel, as a
  torch-free `libsweep_core.so` (every `.cu`, nvcc) behind a plain C
  interface; the torch side binds to it without compiling (the ctypes layer
  above -- the compiled pybind shim, `module.cpp` + the CPU binding, is the
  `SWEEP_JIT_FULL=1` developer path).  It is one wheel, carrying one core per
  CUDA major as a fat binary (`sweep/lib/cu12/` and `sweep/lib/cu13/`, each a
  `libsweep_core.so` + a `core.json` sidecar with ABI version, CUDA release,
  archs, PTX and sha256; the cu13 entry below has the per-core coverage), so
  `pip install sweepx` followed by the first `impl='c'`
  call, or `sweep.precompile()`, compiles nothing: no nvcc and no toolkit.
  `sweep.backend.c.jit.core_path()` picks the shipped core when its ABI, CUDA major
  and archs fit this process (PTX makes newer cards fit; a GPU outside the
  shipped archs and older than the shipped PTX, e.g. Pascal sm_6x, does not) and
  otherwise falls back to the unchanged local core build, which is also what a
  torch built for another CUDA major, an sdist or a clone gets, since neither
  carries a core; `SWEEP_CORE=<path>` overrides the lookup,
  `sweep.backend.c.jit.shipped_core_info()` reports what was chosen and why, and
  `sweep.backend.torch.binding.diagnostics()` gains a `shipped_core` key with
  the same answer.  `can_compile()` is satisfied by a fitting core with no nvcc
  on the machine, and `python -m sweep.build --no-gpu-required` no longer
  demands `TORCH_CUDA_ARCH_LIST` when a shipped core fits (the arch list only
  names the target of a local core build).  cuFFT is linked dynamically and
  preloaded from torch's `nvidia-cufft` wheel (or `<cuda_home>/lib64`) before
  the core is loaded; the optional extra `sweep-solver[cuda12]` pulls
  `nvidia-cufft-cu12` when a torch wheel did not.
  Release side: `python -m sweep.build --core [--archs ...] [--out DIR]
  [--cuda-home DIR]` produces the core and its sidecar without a GPU (`--out`
  defaults to `sweep/lib/<tag>` inside the installed package, `src/sweep/lib/<tag>`
  in a clone).  The wheel's platform tag is the build host's glibc
  (`manylinux_<glibc>_x86_64`) and the core binds the host's `libstdc++`, so the
  release builds both cores and the wheel inside PyTorch's `manylinux2_28-builder`
  containers (`utils/build_cores_manylinux.sh`): the shipped cores need only
  `GLIBC_2.17` / `GLIBCXX_3.4.22` and the wheel is tagged `manylinux_2_28`.
  Also: the package now really imports on Python 3.9
  (`propagator/options.py` evaluated a `str | None` annotation at runtime),
  and `sweep.build --core` no longer needs torch (its lock and its arch list
  do not import it), which is what lets it run in that container.  Measured
  size (both cores, container build): the cu12 `.so` is 127 MiB, the cu13 `.so`
  155 MiB, and the two-core wheel about 76 MiB, against PyPI's 100 MB per-file
  limit -- keep a single `+PTX` entry per core, the newest arch.  A tree holding a core turns the wheel
  into a platform wheel, otherwise it stays `py3-none-any`.  `src/sweep/lib/` is
  git-ignored and pruned from the sdist, so build the core, then `python -m
  build --wheel` from the same tree: a bare `python -m build` packs the wheel
  from the pruned sdist and ships no core.  `SWEEP_REQUIRE_CORE` (the release
  script sets `cu12,cu13`) makes `setup.py` refuse such a tree instead of quietly
  producing a core-less wheel: `1` asks for at least one core, a comma list names
  the tags that must all be present.
- **A second prebuilt core, for CUDA 13 (`sweep/lib/cu13/`).**  The wheel
  ships cu12 and cu13 side by side and the loader picks the tag torch's CUDA
  major names, so a torch cu130 install compiles nothing either.  Per core:
  cu12 (nvcc 12.9) covers V100 and newer through H100/H200 as SASS
  (sm_70-sm_90) and Blackwell through its sm_90 PTX; cu13 covers T4/RTX 20 and
  newer (sm_75-sm_90) with Blackwell native (sm_100, sm_120 + PTX) -- no V100,
  since nvcc 13 dropped offline compilation for compute capability < 7.5 -- and
  needs driver >= 580, exactly what torch cu130 needs.  The core's rpath now
  reaches cuFFT in both pip layouts (`nvidia/cufft/lib` for the CUDA 12 wheels,
  `nvidia/cu13/lib` for the CUDA 13 ones), and the new extra `sweep-solver[cuda13]`
  pulls `nvidia-cufft` 12.x (the unsuffixed wheel is the CUDA 13 line; `-cu12`
  stays for CUDA 12) when a torch wheel did not.  Release side: `python -m
  sweep.build --core` files the core under the tag of the nvcc it uses
  (`--cuda-home`) and, without `--archs`, builds that major's recommended list
  (cu12 `7.0;7.5;8.0;8.6;8.9;9.0+PTX`, cu13
  `7.5;8.0;8.6;8.9;9.0;10.0;12.0+PTX`; an sm_70 entry under nvcc 13 is refused
  up front), so a release is one command per toolkit.  `SWEEP_REQUIRE_CORE`
  accepts a comma list of tags (`cu12,cu13`) that must all be present, naming
  the missing one, next to `1` for "at least one".  The cu13 core is a second
  `.so` (155 MiB against cu12's 127 MiB); the wheel with both is about 76 MiB.
- **`impl='c'` talks to the prebuilt core through a pure-Python `ctypes`
  layer; after `pip install` nothing compiles.**  `sweep.backend.c` fills the
  core's C structs from each tensor's `data_ptr()`, shape, strides and dtype
  and calls into `libsweep_core.so` directly, so the default path no longer
  builds a torch shim at all: no nvcc, no C++ compiler, no CUDA headers, no
  ninja run (the `ninja` dependency serves a local core build only), and no
  torch C++ ABI in the loop -- the same wheel works with any
  torch version by construction.  `nvcc` is needed only when no shipped core
  fits (a torch built for another CUDA major, a GPU outside the shipped archs
  and older than the shipped PTX) or for an sdist/clone install, and then only
  the CUDA core is compiled (`python -m sweep.build`, or the first `impl='c'`
  use).  That local build needs nvcc >= 12.4 (12.0-12.3 ship a broken
  `<cuda/std>` bf16 header; `SWEEP_JIT_ALLOW_OLD_CUDA=1` tries anyway), >= 12.8
  when the target list reaches Blackwell (sm_100 / sm_120), or a CUDA 13 nvcc,
  and is refused up front with the toolkit and the version named otherwise.  A
  local core built once is reused by later runs without nvcc, on the
  strength of a source stamp (`sources.sha256`: the csrc tree plus the nvcc
  flags) written beside it.  `sweep.precompile()` now just makes sure a core
  exists and loads it: a no-op with a shipped core, the local core build
  otherwise.  The compiled pybind shim survives as the
  developer path behind `SWEEP_JIT_FULL=1` (needs torch's C++ headers, the CUDA
  runtime headers -- torch's pip CUDA wheels bring them -- and a C++ compiler;
  nvcc only when no shipped core fits).  A core that fits a GPU only
  through its PTX is refused when the driver's CUDA release is older than the
  toolkit that emitted it (the driver could not JIT it), with the versions in
  the reason.
  `sweep.backend.torch.binding.diagnostics()` gains a `shim` key, `"ctypes"`
  or `"pybind"`.
  A core sitting under `sweep/lib/<cuN>/` is loaded as it is: in a clone that
  holds one (after `utils/build_cores_manylinux.sh`), edits under `csrc/` do not
  reach `impl='c'` until that core is rebuilt or removed (`SWEEP_CORE`,
  `diagnostics()['shipped_core']` show which core is in use).

- **``boundary_buffer=`` on every propagator**: sigma=0 cells between the
  physical box and the PML ramp.  ``None`` (the default) gives an equation that
  declares ``BOUNDARY_BUFFER_REACH`` its need, ``REACH * M + 1`` cells, under
  every memory strategy and backend; only ``AcousticVRZ`` / ``AcousticVRZ3D``
  declare one.  The buffer is cropped with the pad, so shapes and coordinates
  do not change; boundary saving refuses an explicit value below the need.

- **A persistent backward runner for ``AcousticVRZ3D``**
  (``acoustic_vrz3d_backward_bs_runner``), phase-aware, so the domain-decomposed
  backward no longer re-enters the per-call binding three times per step and
  rebuilds its whole setup each time: on a large 3-D grid (2x2 DD, 4xH100)
  an iteration became about 2.5x faster, gradients and records
  bit-identical.  It owns its boundary saver, so it also serves host-staged
  boundaries.

- **A CPU-only test job** (`.github/workflows/tests-cpu.yml`).  Nothing in this
  repository ran the tests before, and nothing could: `pytest test/` was unable
  to return 0.  With that fixed, every push and pull request to `dev` runs the
  suite on a hosted runner -- 313 tests in about three minutes; the rest skip
  for want of a GPU or a compiled binding.  A skip is not a failure, so the job
  also asserts a floor on the number of tests that actually EXECUTED
  (`.github/scripts/assert_executed_floor.py`): without it, "the tests passed"
  and "the tests did not run" print the same summary.  The bit-exactness gate
  stays where the GPUs are.

- **ViscoAcoustic: Zhu & Harris (2014) nearly constant-Q equation, per-edge
  free surface, and a CUDA backend (`impl='c'`).**  The equation now
  implements the paper's decoupled fractional Laplacians (eq. 10/11,
  doi:10.1190/geo2013-0245.1): Kjartansson power-law dispersion
  `c_p = c0*(w/w0)^gamma` (measured exponent matches theory to 0.4% over the
  band; the amplitude decay matches `exp(-pi f r/(Q vp))` to 2%) and a
  `k^(2*gbar+1)` loss filter, replacing the legacy frequency-independent
  effective-velocity coefficients.  Both terms ride on the CPML step as
  spectral corrections that vanish identically at `gamma -> 0`, so both
  switches off still reduces bit-exactly to `Acoustic`.  Heterogeneous media
  freeze the fractional exponent at the average `gbar` (the paper's
  freezing-unfreezing), including its Q-derivative, on every backend.  The
  reference frequency `omega` is a real model parameter with a genuine
  gradient.  Per-edge free surfaces: every `free_surface=` form the acoustic
  solver accepts.  The CUDA backend reuses the acoustic2d CPML kernels with
  the paper's velocity and applies both spectral terms per step through
  ATen/cuFFT with a hand-derived exact adjoint — forward, full /
  chunk-checkpoint / recursive-checkpoint backwards and RTM (closed-box
  c-vs-eager gradients ~1e-6 for wavelet/vp/Q/omega; ckpt matches full
  storage bitwise on the record).  Boundary saving is refused (the
  dissipative global-FFT term is not reverse-reconstructible from boundary
  strips): the impl='c' default memory strategy falls back to 'full', and an
  explicit boundary request raises.  Note: gradient tests reference the
  UNCOMPILED eager step — inductor's fused pow/ln backward perturbs the
  Q-gradient cotangents enough to be amplified to ~5e-3 by the
  `ln(vp/omega)`-weighted chain; the plain eager step matches the CUDA
  adjoint at ~5e-7.
- `ForwardInput/BackwardInput.eq_aux` — equation-specific auxiliary tensors
  (opaque to the shared autograd wrapper); ViscoAcoustic uses it for its |k|
  FFT grid.
- **Equation registry.**  `@register_equation(name=..., aliases=..., method=...)`
  co-locates an equation's public export names with its class, replacing the
  hand-maintained import wall and `globals()` scan in `sweep.equations`.
  `get_equation(name)`, `list_equations()`, `equation_classes()` and
  `equation_method(cls)` are the lookup side.  Adding an equation is now "write
  the module, decorate the class".  Declaring `C_NAME = "<binding prefix>"` is
  what gives a class its compiled bindings: the base derives `_C` from it as
  `{C_NAME}_forward` plus the four backward variants, so the per-equation `_C`
  boilerplate is gone.  Both are OPTIONAL — subclassing `SecondOrderEquation`
  and writing `_C` by hand still works, which is what notebook 18 does.
- **Persistent stepped runners** (`sweep._C.ForwardRunner` / `BackwardRunner`,
  plus `<equation>_forward_runner` / `<equation>_backward_bs_runner` factories
  for all ten templated equations).  A stepped or domain-decomposed propagation
  used to re-enter the extension every time step and rebuild the entire
  prologue; the runner constructs once per propagation and each step is a
  `run(it_begin, it_end, phase)` call.  Reuse requires gpu-direct boundary
  storage and no checkpointing; anything else keeps the per-call path.
  Measured against dev on DD (median of 5 interleaved rounds, Ada): the runner
  alone is worth 3.99x on 2-D elastic 600x900, 1.56x on 3-D elastic, and
  1.04-1.06x on acoustic, because what it removes is a roughly constant ~0.2-1.4
  ms of host cost per step — so the ratio is set by how much GPU work one step
  does, and equations with more fields to rebind gain most.
- **Typed gradient-memory strategies** — `Full()`, `BoundarySaving(...)`,
  `Ckpt(...)` under `sweep.propagator.options`, passed as `memory=`.  The old
  dict/flag spellings still work and are read exactly as before.
- **Declared capabilities instead of inferred ones.**  `C_NAME`,
  `C_HAS_RECURSIVE_CKPT`, `supports_image_topography[_c]`, the CUDA wavefield
  slot table and the DD admission / tail-truncation eligibility are now class
  attributes an equation declares.  Nothing infers behaviour from the class
  name any more.

### Changed
- **``AcousticVRZ`` / ``AcousticVRZ3D`` gradients**: the vp gradient images
  the second time difference ``U_{it+1} - 2U_it + U_{it-1}`` (the forward
  identity) instead of a second spatial derivative of the stored field, so the
  full, checkpointing and boundary-saving gradients agree to rounding; the full
  history gains one slot (6 in 2-D, 8 in 3-D) and the checkpoint replay buffer
  two rows.  With the default ``boundary_buffer`` the runtime grid of a VRZ
  propagator is ``M + 1`` cells wider per absorbing face, which moves the
  gradient near the PML by ~1e-2 relative on a small grid.  The exact CPML
  adjoint (Fixed) makes the backward ~22% slower and adds three adjoint zeta
  shadows (a small fraction of the wavefield memory).
- **Domain decomposition**: a multi-axis mesh ships every halo field of a step
  in ONE batched P2P across the cut axes instead of one round per axis (the
  strips are latency-bound: a six-field shipment on a large 3-D grid ran at
  6.5 GiB/s over NVLink).
- **Boundary saving no longer re-injects a source that sits in the restore
  strip.**  In the boundary-saving reverse pass the strip cells (the M+1 cells
  inside every non-cut physical edge, i.e. physical rows 0..M under a free
  surface) are restored to the true, source-included field, and the source was
  then added a second time; the strip's finite-difference `u_tt` also kept the
  source term, and the error leaked into the interior through the stencil.
  Any shot within M+1 cells of an edge was affected -- in particular a shallow
  source under a free surface, the common marine setup.  Measured before the
  fix: vp gradient vs `Full()` 4e-4..2e-2 of max|g| (source-row), ~1e-3 in the
  interior, source illumination 1.4e-2; after: <=1.2e-6, and vs eager (FP32)
  identical to `Full()` vs eager.  Fixed for Acoustic, Acoustic3D, AcousticLSRTM
  (2-D/3-D) and ElasticTTI2nd (whose strip is the outermost row/column only);
  VRZ, VTI, DAS, the staggered-grid family and the eager/JAX paths inject in an
  order that never had it.  Sources outside the strips are bit-identical; the
  restore kernels and the new un-injection share one strip predicate
  (`csrc/cuda/common/boundary/strip.cuh`).  `test/test_bs_strip_source.py`
  covers every restore variant (gpu/cpu/disk, fp32/fp16/bf16/int8).
- **`impl` resolution by device.**  `impl='auto'` picks the compiled backend
  on CUDA only; on a CPU it is eager, and an explicit `impl='c'` on a CPU falls
  back to eager with a warning, in every build (see Removed: the compiled CPU
  engine).  Also fixed: a device given as a string with an index
  (`dev='cuda:0'`) was read as "not CUDA", so `impl='auto'` silently resolved
  to eager there.
- **A legacy `boundary_saving_config` dict that sets staging knobs its storage
  ignores reads again.**  `{'storage': 'gpu', 'pinned_memory': True, ...}` was
  accepted (the knob ignored) until the dict route gained the typed capability
  check, which then raised `pinned_memory is only valid when storage='cpu'`.
  The check now validates only the knobs the chosen storage accepts; the typed
  `BoundarySaving(...)` stays strict.
- **Host-staged boundaries under DD no longer pay a per-step Python call.**
  The persistent stepped runners (forward and backward) now accept
  `storage='cpu'`; the core keyed its saves and flushes on the global step
  already, and the backward primes its first chunk once per propagation instead
  of once per step (which re-copied the whole chunk prefix every step).  The
  per-call path caches the host copies of the index tensors per parameter
  object, so it no longer synchronizes the device twice per step.  Measured on
  A100 vs dev: cpu-staged DD forward from 1.4-4x slower to parity, cpu-staged
  DD forward+backward 0.74x (faster), all records and gradients bit-identical.
- **The ctypes layer is the package `sweep/backend/c/`** (`loader.py`,
  `adapt.py`, `entries.py`, `runners.py`, the generated `abi.py`, and `jit.py`,
  which decides where the core comes from), replacing `sweep/_capi.py`,
  `_core_abi.py` and `_jit.py`; `sweep._C` stays the lazy entry point.  It
  lost its output mapping and per-call cache: entries and runners return
  nothing, callers read the tensors they bound.
- **`source_illumination` means the same thing under every memory strategy.**
  It was accumulated by one kernel that both backward paths call, but they
  handed it different fields: `Full()` / `Ckpt()` passed the forward store,
  which for acoustic *is* `u_tt = vp^2*Lap(u)`, while `BoundarySaving()` passed
  the reconstructed raw pressure — so one attribute returned
  `sum_t u_tt^2` or `sum_t u^2` depending on a knob that is supposed to be a
  pure space/time trade, and the two differ by ~3e10 (measured: 5.24e18 vs
  1.59e8 in 2-D, 4.94e18 vs 1.61e7 in 3-D, on a heterogeneous model).  Both are
  legitimate quantities — the Shin (2001) pseudo-Hessian and the RTM
  amplitude-compensation illumination — but nothing said which you were
  getting, and nothing said it changed with `memory=`.  All strategies now
  return the pseudo-Hessian `sum_t u_tt^2` (dimensionally paired with the
  gradient `sum_t u_tt*lambda`, which is what makes `grad/(illum+eps)` sane),
  accumulated over the physical box like the gradient kernels.  The boundary
  path forms `u_tt` from the same three reconstruction time levels
  `calculate_grad_utt_band` uses, in its **own** kernel: no gradient arithmetic
  is touched, and `test/test_illumination_pin.py` pins that enabling
  illumination cannot move the gradient.  `receiver_illumination` stays
  `sum_t lambda^2`; under `BoundarySaving()` it used to differ from `Full()` by
  ~0.5% (measured on dev) and now matches it bit for bit.  The contract is now
  written down in `_CompiledPropagator.__init__`.  Notebook 08 (RTM) shows the
  consequence: its illumination-compensated image is now the image divided by
  the illumination of the same (original-wavelet) field, a dimensionless ratio
  (colour scale ~0.05 instead of ~4e5).
- `SecondOrderEquation._apply_free_surface` — the per-edge pressure-release
  zeroing moved from `Acoustic` to the shared base (bit-identical) so
  ViscoAcoustic reuses it.
- `ViscoAcoustic.prepare_models` maps (vp, Q, omega) -> (vp_step, A) once per
  forward (shared by the eager and CUDA paths; the eager step no longer
  recomputes the dispersion/damping coefficients every time step).
- **Unknown keyword arguments are rejected instead of ignored.**  Both the
  propagator constructor and the call now raise `TypeError` naming the
  offending keywords.  A misspelled option previously did nothing at all and
  the run silently used the default, which is how `full_mode=` survived as a
  dead parameter for as long as it did.
- **Configurations that used to fail silently, late, or not at all now refuse
  at construction**, each with a message saying what is unsupported: recursive
  checkpointing when the compiled binding is absent; image-method topography on
  an equation that does not implement it; a free surface on any anisotropic
  equation (those branches were unreachable and are now an explicit refusal);
  and the legacy dict/flag memory spellings, which now go through the same
  capability check as the typed options.  Illumination/ADCIG crop failures warn
  instead of silently returning zeros.
- **The CUDA drivers are two shared skeletons instead of ten hand-written
  pairs.**  `common/eq_driver.cuh` (acoustic family) and `common/sg_driver.cuh`
  (staggered family) hold the forward and the four backward modes; each
  equation supplies a `driver_traits.cuh` of hooks and a thin forward.cu /
  backward.cu.  All ten templated equations are on it.  Contributor-facing
  only — every mode is bit-identical to the code it replaced, and each skeleton
  carries a HOOK TIMING MAP listing the hooks in call order.  See
  `docs/dev/cuda_drivers.md`.
- **Domain decomposition is declarative.**  A `DDSpec` interpreter drives the
  forward and backward loops from the equation's declared wavefield roles,
  grads layout and coupling exchange; the per-family branches and the
  name-sniffing `_FAMILIES` table are gone.
- `PropBase.__init__` is decomposed into grid geometry, IO validation,
  topography, argument resolution, boundary spec and the two DD blocks, and
  exposes `memory_strategy` and `use_ckpt` as read-only properties.
- **Kernel-level performance, all bit-exact** (measured on RTX 6000 Ada, and
  the direction re-checked on V100): imaging is computed over the physical box
  only rather than the padded box, acoustic boundary-saving imaging is fused
  into the reverse reconstruction, the band imaging kernels put the x offset
  innermost, elastic boundary-saving imaging folds into `stress_adjoint_prepare`,
  the elastic velocity carriers are captured inside the NOPML kernel, and the
  elastic3d forward kernels take `__launch_bounds__(256, 4)` (V100 stress kernel
  -13%, Ada -4%, no register spill).  Together with the runner these are worth
  1.20-1.34x on DD acoustic end-to-end, on top of what the runner itself gives.

### Deprecated
- `boundary_saving_config={...}` and `MemoryOptions(strategy=..., boundary=...,
  ckpt=...)`, in favour of `memory=Full()` / `BoundarySaving(...)` / `Ckpt(...)`.
  Both still work, are still read exactly as before, and now emit a
  `DeprecationWarning`; the removal criterion is written next to the shim.
  (`use_ckpt=` is NOT deprecated — it is still a plain supported keyword.)

### Removed
- **The compiled CPU engine** (`csrc/cpu/**`, about 20k lines), which the
  `SWEEP_JIT_FULL=1` pybind shim and an AOT-built `sweep._C` compiled in, with
  `SWEEP_SKIP_CPU` and its stub.  The wheel never shipped it, and its gradients
  disagreed with eager and with the CUDA core (adjoint-source scaling,
  checkpoint modes that crashed, stress receivers with the wrong sign, VRZ, no
  free-surface backward): the CUDA backward moved to exact discrete adjoints
  and the CPU copy never followed.  **Migration:** run CPU propagators with
  `impl='eager'`, which is what `impl='auto'` already picked there.  An
  explicit `impl='c'` on a CPU falls back to eager with a warning, and a host
  tensor handed to a compiled entry is refused with the same message by the
  ctypes layer and by the pybind shim.  The examples' legacy `--backend cpu`
  now means eager on the CPU, and `--impl c --device cpu` is refused.
  `test/cpu_binding_gradient_consistency.py` became `test/gradient_cases.py`,
  the case library of `test/backend_gradient_matrix.py`, which lost its
  `c-cpu` column.
- **`solver.rtm()` and its three compiled bindings** (`acoustic2d_rtm`,
  `acoustic3d_rtm`, `visco_acoustic2d_rtm`), together with `_C_rtm` on the
  equations and the 2-D host wrapper, the four 3-D `rtm_*_impl` wrappers and
  their dispatcher.  The entry had no caller left: the RTM notebook computes
  the image as the gradient of an inner-product loss, sweep-tasks' production
  RTM migrated to forward+backward with `compute_illumination`, and no
  bit-exact gate ever covered it.  **Migration:** run the ordinary forward and
  backward with `compute_illumination=True` and read the image off the
  illumination path — that is what `rtm()` did internally.  `RTMOutput`,
  `accumulate_rtm_image_*`, `init_rtm_output_*` and the `run_*_imaging`
  machinery are deliberately KEPT: despite the names they are the illumination
  path of the ordinary backward, which production RTM uses.  An old script
  calling `rtm()` now gets a plain `AttributeError` rather than a tombstone,
  so it cannot quietly return the wrong thing.
- **`full_mode=` propagator keyword** (and `PropagatorDefaults.full_mode`).  It
  was stored on the instance and never read by anything — a dead parameter.
  Because unknown keywords are now rejected, passing it raises `TypeError`
  instead of being silently ignored; delete it from the call.  Nothing replaces
  it; the memory strategy is chosen with `memory=Full()` / `BoundarySaving(...)`
  / `Ckpt(...)`.

### Fixed
- **Boundary saving held a whole forward history in the backward** for
  ``AcousticVRZ`` / ``AcousticVRZ3D``, ``AcousticVTI1st`` / ``AcousticVTI1st3D``,
  ``ElasticTTI2nd`` and ``DASZhao``.  Every boundary-saving backward bound a
  per-call replay buffer of ``nt`` padded grids times one to five fields that
  their drivers never read -- boundary saving still paid one to five full
  grids per time step (notebook 17 asked for 68.6 GiB and failed on a 32 GB
  GPU).  Introduced with the Python-side allocation.  Only a driver whose
  boundary-saving backward re-runs the forward into that buffer declares
  ``CUDALayoutSpec.bs_backward_replays_forward`` and gets it (``DASZhao3D``,
  through a call-time ``boundary_saving_config``); every other backward's own
  allocations no longer grow with ``nt`` (nt 150 -> 450: 3-D VTI 185 -> 547 MiB
  before, 3.2 MiB after).
- **``AcousticVRZ`` / ``AcousticVRZ3D`` imaged the wrong time step.**  The
  deferred history capture ran after the buffer rotation, so full and
  checkpointing imaged ``U_{it+1}`` while boundary saving imaged ``U_{it-1}``
  (boundary saving vs full rel 0.12); every mode now images ``U_it``
  (4e-4, the rest of which was the 2-D seed below).  Only VRZ used that hook.
- **VRZ boundary saving imaged unrestored cells.**  Its gradient reaches ``2M``,
  one ``M`` past the ``M + 1`` shell, so the outermost physical cells read what
  the reverse step left there (up to 9x the largest full-storage gradient on a
  small 3-D grid; 99.6% of the Marmousi residual in the outermost cell).  The
  sigma=0 ``boundary_buffer`` moves the shell out of the stencil's reach
  instead of widening it (peak memory about a fifth lower than with a
  ``2M + 1`` shell on a 3-D single shot).
- **2-D VRZ boundary saving started its reverse pass from a damaged state.**
  The reconstruction seed zeroed the pad ring of the two last wavefields, as
  ``Acoustic`` does (harmless there), but the VRZ restore band starts ``M``
  cells inside the pad and the first reverse step reads those cells before any
  restore.  Boundary saving vs full was 3.5e-4 to 2.6e-3 whenever the wavefield
  still reached the pad at the last step; it is now 2e-7 to 3e-6, the level of
  the 3-D runner, which never zeroed.
- **The compiled VRZ adjoint was an approximation in the PML band** (it applied
  the forward CPML operator to the adjoint field).  It is now the exact
  discrete transpose, 2-D and 3-D: compiled vs eager 1.7e-7 (2-D) and 8e-7
  (3-D) with TF32 off, finite differences to 1e-4.
- **DD sub-groups ignored the configured NCCL timeout** and fell back to the
  default one.
- **`pytest test/` could never exit 0.**  `test_import_does_not_pull_optional_deps`
  asserted `mod not in sys.modules`, which is process-global: by the time it
  runs it is a statement about everything the preceding ~600 tests imported,
  not about `sweep.datasets`.  Every recorded full-suite run ended
  `1 failed, 886 passed`, so no script, hook or CI job could gate on the suite.
  The check now runs the import in a fresh interpreter and asserts on *its*
  `sys.modules`, which is both order-independent and what the test always meant
  to say.
- **The JIT staging directory ignored edits to `csrc`.**  `_stage()` mirrors
  the CUDA tree into the torch-extension build dir with unique compiled-source
  basenames; the directory was named after the installed `sweep-solver`
  version and the staleness check was "does `.staged` exist".  Editing a kernel
  without bumping the version therefore left the previous copy in place, ninja
  compiled the OLD source, and the `.so` silently did not contain the edit --
  which is why working on `csrc` came with a "delete the extension directory
  first" ritual.  The sentinel is now a manifest of per-file SHA-256 digests:
  only files whose contents changed are re-staged (so ninja still rebuilds just
  the affected translation units, and through its header depfiles whatever
  includes a changed `.cuh`), files whose source disappeared are removed from
  the stage, and a re-staged copy is stamped with the current time so a source
  that moves BACKWARDS in time (`git checkout` of an older revision) still
  invalidates the object built from it.  The staged tree is byte-identical to
  what the previous implementation produced (150 files, the same 50 compiled
  sources); the manifest costs ~44 ms once per process.
  The staging is also taken under `torch.utils.file_baton.FileBaton`, the
  mechanism torch uses for concurrent extension builds.  `torchrun` starts
  one process per GPU and they all stage before `cpp_extension.load` takes
  its own lock, so nothing serialised them: two ranks copied the tree on
  top of each other, and on a real 150-file tree over a shared filesystem
  one lost with `FileExistsError` on the stage directory -- which is what
  killed a 2-rank domain-decomposition benchmark before it measured
  anything.  The regression test asserts on work rather than timing:
  staging from two processes must copy no more than staging from one.
- **Three test files turned a build failure into a green skip.**  They probed
  the extension as `try: import sweep._C as _C; return hasattr(_C, "sym")
  except Exception: return False`.  `sweep._C` is a lazy shim whose attribute
  access triggers the JIT, so when nvcc failed torch raised, the `except`
  swallowed it, the module-level `skipif` fired, and 38 collected items
  reported green on a build that does not exist.  `test/conftest.py` now owns
  the one decision: `requires_binding(*symbols)` answers from
  `is_torch_binding_available()`, which compiles nothing; a binding that IS
  present but lacks a named symbol raises, because that is a stale or partial
  build rather than a missing capability; and `SWEEP_TEST_REQUIRE_CUDA=1` turns
  the skip itself into a collection error, so a machine that is supposed to
  have a GPU cannot report green over half the suite.

- **The staggered family refused host-staged boundary storage under stepping
  and domain decomposition.**  `sg_check_stepped_backward` rejected
  `storage='cpu'` and `storage='disk'` for every stepped or DD `backward_bs`
  across the seven equations on that skeleton (elastic2d/3d, das_mu2d/3d,
  elastic_tti_sg2d/3d, elastic_vr2d), which capped the largest elastic 3-D DD
  tile at whatever boundary ring fits in VRAM.  Two things actually blocked it,
  neither a design limit: the skeleton built its own copy stream per call
  instead of taking the Python-owned `BoundarySession`, so under DD -- where
  every time step is a separate entry into the extension -- the stream and its
  ring events were destroyed and rebuilt every step and no transfer could stay
  in flight; and it primed the TAIL chunk on every segment
  (`prefetch_initial_backward_chunk` with no `it_hi`), so a stepped reverse
  loop fetched the wrong slabs on all but its first call.  Both are fixed and
  the refusal is narrowed to match the acoustic family: disk is still refused
  under a cut mask, cpu is not.  Gate tiers A/C/B/dd1 unchanged.

- **Every backward allocated the RTM/illumination buffers, requested or not.**
  `init_rtm_output` did three `torch::zeros_like(vp)` on the runtime-padded
  grid unconditionally, while the kernels that read them are gated on
  `compute_illumination || compute_adcig` -- and `compute_illumination` is
  itself derived from whether Python allocated a real buffer.  So a plain FWI
  gradient allocated and memset three full padded fields no kernel touched.
  The allocation now takes the same predicate the launch already takes.
  Measured backward-phase peak: `Acoustic` at 724x324 padded 0.024 -> 0.021 GB
  and `Acoustic3D` at 212^3 padded 1.222 -> 1.108 GB, i.e. exactly the 3 MB /
  114 MB the three fields occupied, with records and gradients bit-exact and
  gate tiers A/C/dd1 unchanged.

- **A demoted `impl='c'` lost the memory strategy the caller asked for.**  When
  the compiled binding is unavailable, or the equation has no `_C`, `impl='c'`
  falls back to eager and the cuda-only knobs are dropped with it.  The
  gradient-memory strategy is not a cuda-only knob, though -- it just travels
  inside `cuda_options` -- so dropping the object took the request with it and
  the eager backend fell back to its own default, checkpointing.  A caller who
  asked for boundary saving got `'ckpt'`, silently.  The request is now carried
  across the demotion (an explicit `memory=` still wins), so it reaches
  `check_memory_supported` and the backend actually runs what was asked for.

- **The staggered backward allocated a dead wavefield buffer per call.**
  `SgBackwardBsRunner` passed `{}` for the saver's `last_two`, so
  `allocate_last_two` took its self-allocating branch and built a
  `{BS_NVAR, 1, B, 1, nz[, ny], nx}` FP32 buffer -- 9 padded 3-D grids for
  `Elastic3D` and `ElasticTTI_SG3D`, 15 for `DASMu3D` -- on the GPU, or in
  PINNED HOST memory on the staged path.  Nothing touches it: `save_last_state`
  writes `last_two` in the FORWARD, and the backward seeds from
  `p.u_last_two` directly.  Binding the tensor Python already owns returns all
  of it.  Measured at a 180^3 padded grid, backward-phase peak: `Elastic3D`
  2.737 -> 2.527 GB and `DASMu3D` 4.278 -> 3.928 GB, i.e. exactly the 210 MB /
  350 MB the buffer occupied, with records and every model gradient bit-exact.
  Same defect and same fix the acoustic skeleton already had.
- **Domain decomposition re-emitted staging knobs the storage rejects.**
  `ModelParallel` rebuilt the wrapped propagator's boundary strategy as a typed
  `BoundarySaving` carrying whatever it inherited, including
  `transfer_interval` / `ring_buffers` / `pinned_memory` for `storage='gpu'`,
  which `BoundaryOptions.__post_init__` refuses -- so a configuration the legacy
  dict route accepted became a construction error, including the gpu baseline
  of `test/dd_session_bench.py` at that file's own default, which is the
  reference its bit-exactness gates compare against.  Only the knobs that apply
  to the chosen storage are passed on now.

- **3-D DAS boundary saving cost more than full storage, and was the default.**
  `das3d::backward_bs` is three lines that re-run the forward and allocate the
  entire `{nt, 3, B, nz, ny, nx}` strain history -- exactly what full storage
  holds -- while the forward writes no boundary strips at all (it returns an
  empty `last_two`).  On top of that the Python side allocated a 13-field
  boundary ring and a 13-grid `last_two` that nothing writes and nothing reads.
  Since boundary saving is the implicit `impl='c'` strategy, every plain 3-D DAS
  gradient paid strictly MORE than `'full'` for a "memory-saving" mode, and
  every gradient test passed because the answer was right and nothing asserted
  on memory.  `DASZhao3D.supports_boundary_saving_c = False` now routes the
  default to `'full'` and makes an explicit boundary request raise, the contract
  `ViscoAcoustic` already had.  This is "not implemented", not "impossible":
  `das2d` writes real strips and `DASMu` / `DASMu3D` get them from the shared
  staggered skeleton.  `test/solver_gradient_mode_suite.py` drops the 14 `bs_*`
  entries that all ran the same code as `full`.
- **A propagator could step with another propagator's CPML profiles.**
  `PropBase.init_abc` caches the profiles on the EQUATION (`equation.b`) but
  held the freshness key on the PROPAGATOR.  Sharing one equation between
  propagators is a supported pattern -- `ModelParallel` builds a second
  propagator over the wrapped one's equation -- and anything that changes the
  pad (a free surface, a different `abcn`, a DD tile) changes the profile
  length.  Two propagators therefore each started with their own `None` key,
  both built, and whichever ran last owned `equation.b` while the other's key
  still matched, so its rebuild was skipped and it handed the kernel profiles
  built for a different padded shape.  Nothing validates the length on the way
  in.  Measured on a shared `Acoustic`: `abcn=10` (padded 60x70) then
  `abcn=30` (padded 100x110), then the first propagator again -- its z profile
  stayed 100 long instead of 60.  `docs/notebooks/02_fwi_elastic_marmousi.ipynb`
  builds `solver`, then `solver_fs`, then runs `solver` again, so it hits this.
  The key now lives on the equation next to the value it describes.

- **`AcousticVTI1st` on `impl='c'` read the grid spacing with the axes
  swapped.** `PropBase` stores spacing in model-axis order `(dz, dx)` and
  `_cuda_spacing()` reverses it, so `p.spacing` reaches the kernels as
  `[dx, dz]` -- as every other driver reads it, including this equation's own
  3-D twin. `acoustic_vti_1st_2d` read it as `(dz, dx)` in all four entry
  points, which is identical whenever `dx == dz` and wrong the moment they
  differ: at `dh=(dz=10, dx=20)` the compiled record's cosine against eager was
  **-0.62** (and **0.10** at `(20, 10)`), with the model gradients scattered.
  With `dh=10` it was 1.000000, which is why nothing caught it -- the gate, the
  gradient matrix and every test pass a scalar `dh`, though `normalise_spacing`
  has always accepted a per-axis sequence. Isotropic results are unchanged (the
  two values are equal, so the swap is a no-op there).
- **`gather_record` crossed shot groups.**  The record gather ran over the
  WORLD process group, but with `shot_groups > 1` every group propagates a
  different shot through the same tile grid, so ranks sharing a tile
  coordinate carry the same global receiver indices holding different shots'
  traces.  Rank 0 wrote all of them into one array and whichever tile was
  assembled last silently won, so the "global record" was spliced from several
  shots and nothing raised.  The gather now runs over `mesh.model_pg` -- the
  `py * px` ranks that decompose ONE shot -- and each group assembles its own
  record on its own root (`shot_group * py * px`), which is rank 0 for the
  `shot_groups == 1` case the guides describe.  The collective and the
  index placement moved to `sweep.parallel.gather_tile_records` /
  `assemble_tile_records` (the inverse of `partition_global_coords`), so the
  regression test `test/test_dd_gather_record_shot_groups.py` exercises the
  real collective on gloo/CPU without a GPU.
- **Domain decomposition silently answered a geometry it cannot solve.**  A
  3-D source/receiver array means source encoding, whose leading axis is 1;
  anything longer is what a caller writes when they mean "several shots", and
  the single-domain propagator rejects it.  `ModelParallel._prepare_call` did
  not: it boolean-indexes the owned sources of EVERY leading entry into one
  flat array, and reads the receivers -- and their ownership, which
  `own_receiver_indices` publishes and the parallel guide promises is a
  partition of the global receiver list -- from index 0 alone.  So several
  shots were fired as one fused supershot, recorded at the first entry's
  receivers, and returned without an error.  Both arrays are now checked, with
  a message naming the three supported ways to run several shots.
- **`downsample=` returned a view that pinned the full-resolution array.**
  `decimate` ended in basic slicing, so the decimated model kept the array it
  came from alive through `.base` for as long as the caller held it -- a few
  megabytes pinning a few hundred on the 3-D benchmarks.  It returns a
  C-contiguous copy now, matching `read_model`; the `factor == 1` path stays
  zero-copy.
- **The Dynamo recompile-cap bump did nothing on torch < 2.6.**  The eager step
  raises Dynamo's cap before compiling, because each wavefield's
  `requires_grad` flips on first use and the many-wavefield equations exhaust
  the default of 8 before specialization settles -- at which point Dynamo falls
  back to eager silently.  The knob was renamed (`cache_size_limit` up to torch
  2.5, `recompile_limit` from 2.6) and the bump keyed on the new name behind a
  `hasattr` guard, so on an older torch it was a no-op and the fallback it
  exists to prevent happened anyway.  `torch` is unpinned here, so that is a
  shipped configuration.  Whichever name the installed Dynamo exposes is raised
  now, including the `accumulated_` secondary cap, and a Dynamo with neither
  warns once instead of passing in silence.
- **The eager wavefield-snapshot buffer was cached forever and then copied.**
  `return_wavefield=True` took its buffer from `_workspace_cache`, which has no
  eviction policy, so a buffer sized
  `nsnapshots x nwavefields x B x prod(padded_shape) x 4` -- and the default is
  a snapshot at EVERY time step -- stayed pinned to the propagator for its
  whole lifetime, long after the caller had finished with the snapshots.
  Because it was workspace, it then had to be cloned on the way out, so the
  path held two copies at once.  Measured on `Acoustic` at 136x176 padded with
  `nt=200`: 115 MB per copy.  The buffer is allocated per call now and returned
  directly.
- **The eager record was built by `nt` in-place slice writes into a live
  autograd tensor.**  That builds a chain of `nt` `CopySlices` nodes, and each
  one allocates a full-record buffer and copies the incoming gradient through
  it, so the record's own backward cost was `2 * nt * |record|` -- 64 GB per
  shot at `nt=4000` with 500 receivers, terabytes for a large node gather.  The default
  rollout collects the per-step gather and stacks once, making it
  `2 * |record|` and removing `nt` full-record allocations.  Records and
  gradients are bit-exact (`torch.equal`); the whole backward, on CPU with 500
  receivers on a 40x60 grid, goes 136 -> 129 ms at `nt=250`, 280 -> 235 ms at
  `nt=500` and 616 -> 497 ms at `nt=1000` -- the share grows with `nt` because
  the removed term is the quadratic one.  The stacked record is already fresh,
  so it is returned without the defensive clone the workspace buffer needed.
  The checkpointing and eager-boundary-saving rollouts still fill a
  preallocated record: their write is per CHUNK, not per step.
- **The source injection mask was built on paths that never read it.**
  `SourceTorch` allocated a whole padded wavefield, filled it with an
  `index_put_` and, with a spread kernel, convolved it -- on every
  construction.  Exactly one place reads it, `SourceBase.forward`, which
  `SourceTorch.forward` reaches only when neither source encoding nor adjoint
  modelling is active; both of those inject through `_add_indexed_sources` and
  never look at it.  So every encoded forward and every adjoint construction
  paid `prod(padded_shape) * 4` bytes plus the scatter and the convolution for
  a buffer nothing read.  It is built on the branch that reads it now.
- **A SEG-Y read peaked at 7.3x its payload.**  `segy_to_array` made the whole
  file's traces contiguous in one go -- the memmap rows are strided, so dropping
  the 240-byte trace headers needs a copy -- and handed the result to
  `_ibm_to_ieee`, which holds five temporaries the size of what it is given
  (sign, exponent, mantissa, the `ldexp` result and the negation).  Both scaled
  with the file rather than with a bound.  Measured on a synthetic IBM-float
  file, resident growth over the read: 60 MB payload 440 MB (7.33x), 120 MB
  payload 879 MB (7.33x).  Reading in blocks of ~16 MiB of samples caps the
  temporaries: the same files now grow 224 MB (3.73x) and 356 MB (2.96x), and
  the ratio keeps falling toward the inherent floor of the output array plus the
  mapped pages, because the temporary budget no longer scales with the file.

- **Disk-staged boundary saving reconstructed a wrong gradient.**  Since the
  persistent staging session / non-blocking copy stream (PR #81), every
  `storage='disk'` gradient was wrong: max|disk-gpu|/scale 0.2-0.5 for acoustic
  2-D/3-D and 0.8-5.0 for nvar>1 3-D (Elastic3D, DASMu3D); cpu staging with
  `ring_buffers >= 2` was off by 1.4-2.4x on the same equations.  Three defects in
  `boundary/runtime.cuh`: (1) `prefetch_next_backward_chunk_if_needed` issued
  the next chunk early on `ring_buffers >= 2`, but the synchronous disk path is
  pinned to slot 0 whatever `ring_buffers` says (and defaults to 3 / 2), so the
  early H2D overwrote the chunk still being restored -- the predicate is now the
  slot assignment; (2) the synchronous-disk enqueue never got the
  `cudaStreamWaitEvent(compute_ready_)` write-after-read fence the host-staging
  branch has; (3) the two nvar>1 restore readers kept the slot-0 override for
  cpu staging with `ring_buffers >= 2`.  Regression test
  `test/test_boundary_disk_staging_slot.py`: disk (default knobs and short
  chunks) and cpu ring 2 must be bit-exact against gpu-direct.

## [0.2.0] - 2026-08-24

### Added
- **Domain decomposition (`sweep.parallel`).**  `ModelParallel` splits one
  model into tiles — one GPU per tile — and exchanges a halo every time step,
  so a single shot is solved cooperatively instead of replicated.
  `MeshTopology(py, px, shot_groups=...)` describes the rank grid and composes
  with shot parallelism; `pad_to_mesh` / `unpad_from_mesh` size a model to the
  tile multiple.  Forward and backward are plain autograd, and the gradient is
  **bit-identical** to the single-domain gradient on fp32 GPU boundaries.
  Supported equations: `Acoustic` (2-D), `Acoustic3D`, `AcousticVRZ3D`,
  `Elastic` (2-D), `Elastic3D`; anything without stepped kernels is refused at
  construction.  See the [Domain decomposition](docs/user-guide/parallel.md)
  guide and notebooks 25 / 26.
- **CPU-staged boundary storage under domain decomposition.**
  `BoundaryOptions(storage="cpu")` now works for the Acoustic 2-D/3-D DD
  backward, so a tile whose boundary ring does not fit in GPU memory has a
  fallback instead of a hard stop.  The gradient is **bit-identical** to
  gpu-direct on fp32 and bf16, and within each dtype's own run-to-run floor on
  fp16/int8; it composes with `tail_steps`.  `storage="disk"` under DD, and
  cpu staging on a single-tile mesh, are still refused — by name, at the first
  backward.  Elastic DD remains gpu-direct only.  See
  [Domain decomposition](docs/user-guide/parallel.md#boundary-storage-under-dd).
- **`BoundaryOptions.tail_steps`** (dict spelling:
  `boundary_saving_config={'tail_steps': K}`): keep only the last `K` steps of
  the boundary ring and stop the reverse loop there.  For steady-state
  objectives (frequency-selection / encoded FWI) whose adjoint source is zero
  outside a probe window, the truncated gradient is the same gradient; the
  reverse pass and the ring both shrink proportionally.  Acoustic 2-D/3-D,
  boundary-saving backward only, and it composes with domain decomposition.
- **CPML aux strip allocation.**  `psi`/`zeta` (acoustic) and the elastic
  memory variables now live in per-axis slabs — the PML band plus stencil
  reach — instead of full grids, for `Acoustic`, `Acoustic3D`, `Elastic` and
  `Elastic3D` on `impl='c'`.  Gradients are bit-for-bit unchanged; only the
  allocation shrinks.  Equation authors opt in via the new `CUDALayoutSpec`
  fields `pml_slot_axes`, `checkpoint_slot_axes` and `adjoint_pml_slab`.
- Per-edge free surface (deepwave-style).  `Propagator(free_surface=...)` now
  accepts a per-edge spec — an edge-name list (`['top', 'left']`), a
  length-`2*ndim` bool mask (`[z0, z1, x0, x1]`), or a dict — in addition to the
  historical `bool` (top-only): a free surface on any subset of the domain
  faces.  `abcn` likewise accepts a per-edge list for an independent PML
  thickness per face.  The **eager** backend supports it for **Acoustic and
  Elastic 2-D** (all four edges, gradient-consistent); the compiled `impl='c'`
  backend supports it for **Acoustic and Elastic 2-D on CUDA** (all four edges,
  including z∩x corners) — bit-exact vs eager forward, adjoint-gradient cosine
  ~1.  `free_surface=True` / a scalar `abcn` stay bit-for-bit unchanged.
  On `impl='c'` all three CUDA backward memory modes — **full**
  (`use_ckpt=False`), **checkpointing** (`use_ckpt=True`), and **boundary
  saving** — are gradient-consistent for every edge and z∩x corner
  (adjoint cosine ~1 vs eager).  Other unimplemented requests raise a clear
  `NotImplementedError` pointing at `impl='eager'`: per-edge on 3-D or on
  non-migrated equations, per-edge on the CPU `impl='c'` backend, and per-edge
  PML *thickness* on `impl='c'`.
- Documentation overhaul (Phase 1, facade): rewritten landing page with
  capability cards and audience-routed navigation; README and README.zh-CN
  gained badges and a tagline block.
- `CHANGELOG.md` and `CONTRIBUTING.md` scaffolding.

### Changed
- **The gradient-memory mode is now one three-way choice** — `'full'`,
  `'boundary'` or `'ckpt'` — resolved identically for the eager and CUDA
  backends by `resolve_memory_strategy`, and selected in one place with
  `memory=MemoryOptions(strategy=...)`.  The legacy `use_ckpt` /
  `boundary_saving_config` knobs still work and resolve into the same choice.
  Three behaviour changes come with it:
  - `boundary_saving_config={'enabled': True}` now actually runs the boundary
    backward on both backends.  It used to lose silently to the `use_ckpt=True`
    default, so scripts that believed they were using boundary saving were
    checkpointing (`impl='c'`) or ignoring the dict entirely (`impl='eager'`).
  - Contradictory requests raise `ValueError` instead of one path winning
    silently — `use_ckpt=True` together with an enabled `boundary_saving_config`,
    or `memory=` contradicting a legacy knob.  Knobs that *agree*
    (`memory=MemoryOptions(strategy='boundary')` with `use_ckpt=False`) are
    accepted.
  - A dict passed without `enabled=True` (e.g. `{'storage': 'cpu'}`) selects
    `'full'`, not checkpointing.
  Unchanged on purpose: no knobs at all still means boundary saving for
  `impl='c'` and checkpointing for the eager backend, and an explicit
  off-switch (`use_ckpt=False`) still means full-wavefield storage.
- `docs/user-guide/equations.md`: summary table expanded from 3 rows to cover
  all 20+ exported equation classes, grouped by physics family. Template
  reminder at the bottom replaced with a "See Also" cross-reference block.
- `mkdocs.yml`: enabled `attr_list` and `md_in_html` Markdown extensions to
  support Material grid-card layouts.

### Fixed
- **CPML aux writes on a domain-decomposition cut tile.**  With the strip
  allocation, the per-axis PML compute band reaches columns on a cut face that
  carry no slab storage; the unclamped index produced a negative offset and the
  ungated store aliased `±0` into another row's slab cell, racing its owner.
  Writes are now gated on `stored()` and read through the clamped accessor
  (`aux_rd_*`).  Only reachable with `impl='c'` acoustic + multi-GPU DD, and
  never on a released build; single-domain runs are bit-for-bit unchanged.
- **The boundary spec can no longer be changed after construction.**
  `prop.free_surface = ...` (and `fs_faces`, `abcn`, `pad`, `pml_type`,
  `topography`) used to land on the `PropTorch` wrapper, where it shadowed the
  backend's value: the read-back reported the new setting while every kernel
  kept the old one — a script could believe it had switched a free surface on
  and quietly model without one.  The write now raises `AttributeError` and
  points at the constructor.
- **DAS Mu 2-D/3-D were non-deterministic on `impl='c'`.**  `das_mu*/kernels.cuh`
  includes the elastic kernels, which address the CPML memory variables through
  the solver's aux slabs, but the DAS drivers never installed them: the row
  stride collapsed to zero and every row aliased the first, so the same input
  gave a different answer each run (plain single-GPU forward, with or without a
  free surface).  `AcousticLSRTM` and `AcousticVRZ3D` borrow the acoustic
  kernels the same way but never launch the slab-addressed ones and were
  unaffected.  `test/test_c_aux_slab_repeatability.py` now pins the class.
- **`AcousticVRZ3D` boundary staging with `storage_dtype='fp16'`/`'int8'`.**
  The 2-D and 3-D VRZ paths now pass `boundary_tangent_pad = M` into the
  effective-boundary saver, fixing an out-of-bounds staging copy on the
  low-precision ring.

## Earlier history

Earlier release notes will be backfilled from the commit history. For now,
see the
[GitHub commit history](https://github.com/DeepWave-KAUST/sweep/commits/dev)
for changes prior to this entry.

[Unreleased]: https://github.com/DeepWave-KAUST/sweep/compare/v0.3.7...dev
[0.3.7]: https://github.com/DeepWave-KAUST/sweep/compare/v0.3.6...v0.3.7
[0.3.6]: https://github.com/DeepWave-KAUST/sweep/compare/v0.3.5...v0.3.6
[0.3.5]: https://github.com/DeepWave-KAUST/sweep/compare/v0.3.4...v0.3.5
[0.3.4]: https://github.com/DeepWave-KAUST/sweep/compare/v0.3.3...v0.3.4
[0.3.3]: https://github.com/DeepWave-KAUST/sweep/compare/v0.3.2...v0.3.3
[0.3.2]: https://github.com/DeepWave-KAUST/sweep/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/DeepWave-KAUST/sweep/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/DeepWave-KAUST/sweep/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/DeepWave-KAUST/sweep/compare/v0.1.0...v0.2.0
