"""Global (whole-Earth) seismic wave propagation with the SEM: a solid crust and
mantle, a fluid outer core and a solid inner core, coupled across the CMB and the
ICB, on an unstructured hex mesh (:class:`~sweep.sem.mesh.hexn.HexMesh`) --
SPECFEM3D_GLOBE's forward problem (shear attenuation, transverse isotropy, Cowling gravity,
rotation, ellipticity, topography and the ocean load).

* :func:`cubed_sphere_mesh` -- six chunks around a central cube, PREM's
  discontinuities as element boundaries, optionally SPECFEM's mesh doublings
  (:data:`SPECFEM_DOUBLINGS`); :func:`read_specfem_mesh` imports SPECFEM3D_GLOBE's own.
* :func:`prem_on_mesh` -- isotropic PREM on every GLL node; :func:`q_attenuation`
  its ``Q_mu`` as standard linear solids (:class:`GlobeAttenuation`).
* :class:`GlobeSEM3D` -- the coupled solver; :func:`simulate` runs it from
  CMTSOLUTION sources to North/East/up seismograms at stations, eager or CUDA
  (``impl='c'``), differentiable either way.
* :class:`CMTParameters` -- a CMT source whose moment tensor, time shift, half duration and
  position are tensors, for the gradient of a record with respect to the source;
  :class:`ForceParameters` and :class:`StationParameters` do the same for a point force and
  for the stations' positions and azimuths, :class:`RadialGravity` for gravity.

See ``docs/user-guide/sem.md`` ("Whole Earth").
"""

from ..mesh.hexn import radial_derivative
from .anisotropy import GlobeTI, love_cij
from .attenuation import (GlobeAttenuation, fit_tau_e, memory_coefficients, q_attenuation,
                          relaxation_times, specfem_period_band)
from .constants import EARTH_R, RCMB, RICB
from .geo import latlon_to_xyz, local_nez, moment_tensor_to_cartesian
from .gravity import GlobeGravity, RadialGravity, gravity_tables
from .illumination import GlobeIllumination
from .ocean import GlobeOcean, ocean_load
from .shape import EarthShape, InternalTopography, MohoStretching, Topography, read_topography
from .mesher import (SPECFEM_DOUBLINGS, cubed_sphere_mesh, doubling_template, radial_layers,
                     time_step)
from .prem import prem_iso, prem_on_mesh, prem_ti, prem_ti_on_mesh
from .simulate import GlobeProp, GlobeRecord, simulate
from .solver import GlobeSEM3D, specfem_grad_ln_rho
from .sources import (CMTParameters, CMTSolution, ForceParameters, ForceSolution, Station,
                      StationParameters, cmt_source_array,
                      force_source_array, heaviside_stf, read_cmtsolution, read_forcesolution,
                      read_stations, source_time_function, source_timing)
from .specfem import (SpecfemMesh, SpecfemUnsupported, read_attenuation_bin, read_par_file, read_seismograms,
                      read_solver_output, read_specfem_mesh, specfem_attenuation,
                      specfem_interface_radii, specfem_interface_rho, specfem_locate,
                      specfem_ocean_load, specfem_one_crust, specfem_shape, specfem_transverse)
from .specfem_run import SpecfemGlobeCase, SpecfemGlobeRun, read_specfem_globe

__all__ = [
    "EARTH_R", "RCMB", "RICB", "latlon_to_xyz", "local_nez", "moment_tensor_to_cartesian",
    "cubed_sphere_mesh", "SPECFEM_DOUBLINGS", "doubling_template", "radial_layers", "time_step", "prem_iso", "prem_on_mesh",
    "GlobeRecord", "simulate", "GlobeIllumination", "GlobeSEM3D", "specfem_grad_ln_rho", "CMTSolution", "CMTParameters", "Station",
    "cmt_source_array", "heaviside_stf", "read_cmtsolution", "read_stations", "source_timing",
    "read_seismograms", "read_specfem_mesh", "specfem_locate", "specfem_attenuation",
    "GlobeAttenuation", "q_attenuation", "fit_tau_e", "relaxation_times", "memory_coefficients",
    "specfem_period_band", "GlobeTI", "love_cij", "prem_ti", "prem_ti_on_mesh",
    "specfem_transverse", "GlobeGravity", "gravity_tables", "GlobeOcean", "ocean_load",
    "EarthShape", "InternalTopography", "MohoStretching", "Topography", "read_topography", "specfem_ocean_load", "specfem_one_crust", "specfem_shape", "specfem_interface_radii",
    "specfem_interface_rho",
    "ForceParameters", "StationParameters", "RadialGravity", "radial_derivative",
    "ForceSolution", "read_forcesolution", "force_source_array", "source_time_function",
    "SpecfemMesh", "read_par_file", "read_solver_output", "read_attenuation_bin",
    "SpecfemGlobeCase", "SpecfemGlobeRun", "read_specfem_globe", "SpecfemUnsupported", "GlobeProp",
]
