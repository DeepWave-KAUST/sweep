"""Readers of other solvers' inputs: SPECFEM2D cases (:mod:`.specfem`) and their set-up on
sweep's SEM (:mod:`.specfem_sweep`)."""

from .specfem import SpecfemAttenuation, SpecfemCase, SpecfemUnsupported, read_specfem2d
from .specfem_sweep import SpecfemSweep, read_tomography, to_sweep

__all__ = ["SpecfemAttenuation", "SpecfemCase", "SpecfemSweep", "SpecfemUnsupported",
           "read_specfem2d", "read_tomography", "to_sweep"]
