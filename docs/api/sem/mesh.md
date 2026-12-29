# Meshes, basis and C-PML

`PropSEM` builds all of this from `shape`, `n_order`, `topography`, `interfaces` and `abcn`.
The builders are public for driving [`SEMPropagator`](low_level.md) directly:
a mesh of your own, a C-PML profile tuned by hand, or an equation `PropSEM`
does not drive.

## GLL basis

::: sweep.sem.gll_nodes_weights

::: sweep.sem.lagrange_derivative_matrix

## 2-D meshes

`Quad4Mesh` is the flat, axis-aligned mesh with a constant Jacobian; `Quad9Mesh`
is the curved one (biquadratic elements) that follows a topography and, with
`build_layered_quad9`, curved internal interfaces.

::: sweep.sem.Quad4Mesh

::: sweep.sem.build_quad4_mesh

::: sweep.sem.Quad9Mesh

::: sweep.sem.build_axis_aligned_quad9

::: sweep.sem.build_topography_quad9

::: sweep.sem.build_layered_quad9

::: sweep.sem.quad9_from_control_nodes

::: sweep.sem.boundary_element_edges

## 3-D meshes

`Hex8Mesh` and `Hex27Mesh` are the 3-D counterparts of `Quad4Mesh` and
`Quad9Mesh`; `build_layered_hex27` is `build_layered_quad9` in 3-D.

::: sweep.sem.Hex8Mesh

::: sweep.sem.build_hex8_mesh

::: sweep.sem.Hex27Mesh

::: sweep.sem.build_axis_aligned_hex27

::: sweep.sem.build_topography_hex27

::: sweep.sem.build_layered_hex27

::: sweep.sem.hex27_from_control_nodes

## Unstructured hex meshes

`HexMesh` takes any conforming hex mesh as connectivity plus node positions -- a cubed
sphere, SPECFEM's databases, an external mesher -- with the metric from the GLL nodes.
The displacement-form equations and `SEMPropagator` run on it as on a `Hex27Mesh`; the
whole-Earth solver (`sweep.sem.globe`, see [the user guide](../../user-guide/sem-globe.md))
is built on it.

::: sweep.sem.mesh.hexn.HexMesh

::: sweep.sem.mesh.hexn.hex_mesh_from_nodes

::: sweep.sem.mesh.hexn.hex_mesh_from_control_nodes

::: sweep.sem.mesh.hexn.submesh

::: sweep.sem.mesh.hexn.match_faces

::: sweep.sem.mesh.hexn.locate_hex_points

## The whole Earth

::: sweep.sem.globe.cubed_sphere_mesh

::: sweep.sem.globe.doubling_template

::: sweep.sem.globe.read_specfem_mesh

::: sweep.sem.globe.prem_on_mesh

::: sweep.sem.globe.GlobeSEM3D

::: sweep.sem.globe.simulate

::: sweep.sem.globe.GlobeProp

::: sweep.sem.globe.GlobeIllumination

::: sweep.sem.globe.GlobeAttenuation

::: sweep.sem.globe.q_attenuation

::: sweep.sem.globe.specfem_period_band

::: sweep.sem.globe.specfem_attenuation

::: sweep.sem.globe.prem_ti_on_mesh

::: sweep.sem.globe.GlobeTI

::: sweep.sem.globe.specfem_transverse

::: sweep.sem.globe.GlobeGravity

::: sweep.sem.globe.RadialGravity

::: sweep.sem.globe.gravity_tables

::: sweep.sem.globe.EarthShape

::: sweep.sem.globe.Topography

::: sweep.sem.globe.read_topography

::: sweep.sem.globe.GlobeOcean

::: sweep.sem.globe.ocean_load

::: sweep.sem.globe.specfem_shape

::: sweep.sem.globe.specfem_ocean_load

::: sweep.sem.globe.read_specfem_globe

::: sweep.sem.globe.SpecfemGlobeCase

::: sweep.sem.globe.specfem_run.to_sweep

::: sweep.sem.globe.SpecfemGlobeRun

::: sweep.sem.globe.specfem_run.check_par_file

::: sweep.sem.globe.specfem.SpecfemMesh

::: sweep.sem.globe.specfem_locate

::: sweep.sem.globe.specfem_interface_rho

::: sweep.sem.globe.specfem_interface_radii

::: sweep.sem.globe.specfem_one_crust

::: sweep.sem.globe.read_par_file

::: sweep.sem.globe.read_solver_output

::: sweep.sem.globe.read_seismograms

::: sweep.sem.globe.read_attenuation_bin

::: sweep.sem.globe.read_cmtsolution

::: sweep.sem.globe.CMTParameters

::: sweep.sem.globe.ForceParameters

::: sweep.sem.globe.StationParameters

::: sweep.sem.globe.radial_derivative

::: sweep.sem.globe.read_forcesolution

::: sweep.sem.globe.read_stations

::: sweep.sem.boundary_element_faces

## Mass matrix

::: sweep.sem.assemble_mass_vector

## C-PML profiles

One profile per equation family; the equation's `build` takes it as `cpml`
(the coupled fluid-solid form takes an acoustic and an elastic one).

::: sweep.sem.CPMLProfile

::: sweep.sem.build_cpml

::: sweep.sem.CPML3DProfile

::: sweep.sem.build_cpml3d

::: sweep.sem.ElasticCPMLProfile

::: sweep.sem.build_elastic_cpml

::: sweep.sem.SimpleElasticCPMLProfile

::: sweep.sem.build_simple_elastic_cpml

::: sweep.sem.SimpleElasticCPML3DProfile

::: sweep.sem.build_simple_elastic_cpml_3d
