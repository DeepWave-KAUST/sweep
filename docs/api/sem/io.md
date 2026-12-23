# SPECFEM2D input

`sweep.sem.io` reads a SPECFEM2D case (`DATA/Par_file`, `DATA/SOURCE`, `DATA/STATIONS` and the
files they name) and sets it up on `PropSEM.from_mesh`. Usage, conventions and the
comparisons with SPECFEM2D are in
[SPECFEM2D input](../../user-guide/sem.md#specfem2d-input).

::: sweep.sem.io.read_specfem2d

::: sweep.sem.io.SpecfemCase

::: sweep.sem.io.SpecfemAttenuation

::: sweep.sem.io.to_sweep

::: sweep.sem.io.SpecfemSweep

::: sweep.sem.io.read_tomography

::: sweep.sem.io.SpecfemUnsupported

## A solver on a given mesh

::: sweep.sem.PropSEM.from_mesh
    options:
      show_root_heading: true

::: sweep.sem.mesh.conforming.ConformingQuad9Mesh

::: sweep.sem.cpml.specfem.PMLElements
