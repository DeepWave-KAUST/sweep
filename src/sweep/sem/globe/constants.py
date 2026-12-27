"""Earth constants, as SPECFEM3D_GLOBE v8.1 defines them (``setup/constants.h.in``,
``shared/model_prem.f90``), in SI units."""

EARTH_R = 6371000.0                         # m, reference radius (R_PLANET)
RHOAV = 5514.3                              # kg/m^3, mean density (non-dimensional unit)
GRAV = 6.67384e-11                          # m^3 kg^-1 s^-2 (CODATA 2010, SPECFEM's choice)
FLATTENING = 1.0 / 299.8                    # surface ellipticity
ONE_MINUS_F_SQUARED = (1.0 - FLATTENING) ** 2
TOPO_MAXIMUM = 9000.0                       # m, the top of SPECFEM's gravity tables
NRAD_GRAVITY = 70000                        # entries of SPECFEM's radial tables

# PREM discontinuity radii (m)
R_OCEAN = 6368000.0
R_MIDDLE_CRUST = 6356000.0
R_MOHO = 6346600.0
R80 = 6291000.0
R220 = 6151000.0
R400 = 5971000.0
R600 = 5771000.0
R670 = 5701000.0
R771 = 5600000.0
R_TOP_DDOUBLEPRIME = 3630000.0
RCMB = 3480000.0
RICB = 1221500.0

# densities SPECFEM couples the outer core with at the CMB / ICB (kg/m^3). Its
# model_prem.f90 writes them as default-real literals (``= 9903.4384``, no d0) in a
# double precision parameter, so the value it uses is the float32 nearest to the
# literal: 9903.4384765625 and 12166.5888671875 (8e-9 and 3e-8 off).
RHO_TOP_OC = 9903.4384765625
RHO_BOTTOM_OC = 12166.5888671875

SOURCE_DECAY_MIMIC_TRIANGLE = 1.628         # hdur_Gaussian = hdur / this

# the rotation rate SPECFEM uses: one turn in EARTH_HOURS_PER_DAY = 24 h (a solar day,
# not the sidereal 23.934 h)
OMEGA_EARTH = 2.0 * 3.141592653589793 / (24.0 * 3600.0)       # rad/s
