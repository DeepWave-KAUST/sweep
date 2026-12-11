# CLI

SWEEP ships a small command-line interface for inspecting the available
equations and their compiled-binding status, plus `sweep datasets` for the
benchmark velocity models. The CLI is intentionally narrow — it answers
introspection questions about the installed engine, not full FWI / LSRTM task
runs.

Implementation: `src/sweep/cli.py`.

## `sweep list equations`

Lists every equation class in two tables: the finite-difference ones exported
by `sweep.equations`, run with `PropTorch`, and the spectral-element ones of
`sweep.sem`, run with `PropSEM`. Each row gives the required model
parameters, whether the class has a compiled CUDA kernel, and whether the
CUDA core can run here right now; an SEM row also gives the mesh family.

```bash
sweep list equations
```

Example output on a machine with a CUDA GPU where the shipped core fits:

```text
Available equations:

Finite difference (sweep.equations, run with PropTorch):

  Equation               Models                                                              Torch Binding  Binding Ready
  ---------------------  ------------------------------------------------------------------  -------------  -------------
  Acoustic               ['vp']                                                              yes            yes
  Acoustic1st            ['vp', 'rho']                                                       no             no
  Acoustic3D             ['vp']                                                              yes            yes
  AcousticBorn           ['vp', 'mp']                                                        yes            yes
  AcousticBorn3D         ['vp', 'mp']                                                        yes            yes
  AcousticCurvilinear    ['vp']                                                              no             no
  AcousticTTI            ['vp', 'epsilon', 'delta', 'theta']                                 yes            yes
  AcousticTTIBorn        ['vp', 'epsilon', 'delta', 'theta', 'mp']                           yes            yes
  AcousticTTILiang       ['vp', 'epsilon', 'delta', 'theta']                                 yes            yes
  AcousticTariq          ['vv', 'v', 'eta']                                                  no             no
  AcousticVRR            ['vp', 'rx', 'rz']                                                  no             no
  AcousticVRZ            ['vp', 'z']                                                         yes            yes
  AcousticVRZ3D          ['vp', 'z']                                                         yes            yes
  AcousticVTI            ['vp', 'epsilon', 'delta']                                          yes            yes
  AcousticVTI1st         ['vp', 'epsilon', 'delta', 'rho']                                   yes            yes
  AcousticVTI1st3D       ['vp', 'epsilon', 'delta', 'rho']                                   yes            yes
  AcousticVTIAlkhalifah  ['vv', 'v', 'eta']                                                  no             no
  AcousticVTIBorn        ['vp', 'epsilon', 'delta', 'mp']                                    yes            yes
  AcousticVTIDefault     ['vp', 'epsilon', 'delta']                                          yes            yes
  AcousticVTIDefault3D   ['vp', 'epsilon', 'delta', 'rho']                                   yes            yes
  AcousticVTIDuveneck    ['vp', 'epsilon', 'delta', 'rho']                                   yes            yes
  AcousticVTIDuveneck3D  ['vp', 'epsilon', 'delta', 'rho']                                   yes            yes
  AcousticVTILiang       ['vp', 'epsilon', 'delta']                                          yes            yes
  Biot                   ['H', 'mu', 'C', 'M', 'rho', 'rho_f', 'm', 'b']                     no             no
  DASElastic             ['vp', 'vs', 'rho']                                                 yes            yes
  DASElastic3D           ['vp', 'vs', 'rho']                                                 yes            yes
  DASMu                  ['vp', 'vs', 'rho']                                                 yes            yes
  DASMu3D                ['vp', 'vs', 'rho']                                                 yes            yes
  DASZhao                ['vp', 'vs', 'rho']                                                 yes            yes
  DASZhao3D              ['vp', 'vs', 'rho']                                                 yes            yes
  Elastic                ['vp', 'vs', 'rho']                                                 yes            yes
  Elastic3D              ['vp', 'vs', 'rho']                                                 yes            yes
  ElasticBorn            ['vp', 'vs', 'rho', 'dvp', 'dvs', 'drho']                           yes            yes
  ElasticCurvilinear     ['vp', 'vs', 'rho']                                                 no             no
  ElasticTTI             ['vp0', 'vs0', 'rho', 'epsilon', 'delta', 'gamma', 'theta', 'phi']  no             no
  ElasticTTI2nd          ['vh', 'vs', 'rho', 'epsilon', 'eta', 'theta']                      yes            yes
  ElasticTTISG           ['vp0', 'vs0', 'rho', 'epsilon', 'delta', 'gamma', 'theta', 'phi']  yes            yes
  ElasticTTISG3D         ['vp0', 'vs0', 'rho', 'epsilon', 'delta', 'gamma', 'theta', 'phi']  yes            yes
  ElasticVRR             ['vp', 'vs', 'Rp_x', 'Rp_z', 'Rs_x', 'Rs_z']                        yes            yes
  ViscoAcoustic          ['vp', 'Q', 'omega']                                                yes            yes
  ViscoElastic           ['vp', 'vs', 'rho', 'Qp', 'Qs']                                     yes            yes

Spectral element (sweep.sem, run with PropSEM):

  Equation                     Mesh                   Models                                                              Torch Binding  Binding Ready
  ---------------------------  ---------------------  ------------------------------------------------------------------  -------------  -------------
  AcousticElasticSEM2D         quad9 2-D, topography  ['vp', 'vs', 'rho']                                                 yes            yes
  AcousticPotentialSEM2D       quad9 2-D, topography  ['vp']                                                              yes            yes
  AcousticSEM2D                quad4 2-D              ['vp']                                                              no             no
  AcousticSEM2DDeformed        quad9 2-D, topography  ['vp']                                                              no             no
  AcousticSEM3D                hex8 3-D               ['vp']                                                              yes            yes
  AcousticSEM3DDeformed        hex27 3-D, topography  ['vp']                                                              yes            yes
  BiotAnisoPermSEM2DDeformed   quad9 2-D, topography  ['H', 'mu', 'C', 'M', 'rho', 'rho_f', 'm', 'b_xx', 'b_xz', 'b_zz']  yes            yes
  BiotVSSEM2DDeformed          quad9 2-D, topography  ['H', 'mu', 'C', 'M', 'rho', 'rho_f', 'm', 'b']                     yes            yes
  BiotVSSEM3DDeformed          hex27 3-D, topography  ['H', 'mu', 'C', 'M', 'rho', 'rho_f', 'm', 'b']                     yes            yes
  ElasticSEM2D                 quad4 2-D              ['vp', 'vs', 'rho']                                                 no             no
  ElasticSEM2DDeformed         quad9 2-D, topography  ['vp', 'vs', 'rho']                                                 yes            yes
  ElasticSEM3D                 hex8 3-D               ['vp', 'vs', 'rho']                                                 yes            yes
  ElasticSEM3DDeformed         hex27 3-D, topography  ['vp', 'vs', 'rho']                                                 yes            yes
  ElasticSHSEM2DDeformed       quad9 2-D, topography  ['vs', 'rho']                                                       yes            yes
  ElasticTTISEM2DDeformed      quad9 2-D, topography  ['vp', 'vs', 'rho', 'epsilon', 'delta', 'theta']                    yes            yes
  ElasticTTISEM3D              hex8 3-D               ['vp', 'vs', 'rho', 'epsilon', 'delta', 'gamma', 'theta', 'phi']    yes            yes
  ElasticTTISEM3DDeformed      hex27 3-D, topography  ['vp', 'vs', 'rho', 'epsilon', 'delta', 'gamma', 'theta', 'phi']    yes            yes
  ElasticVSSEM2DDeformed       quad9 2-D, topography  ['vp', 'vs', 'rho']                                                 yes            yes
  ElasticVSSEM3D               hex8 3-D               ['vp', 'vs', 'rho']                                                 yes            yes
  ElasticVSSEM3DDeformed       hex27 3-D, topography  ['vp', 'vs', 'rho']                                                 yes            yes
  ElasticVTISEM2DDeformed      quad9 2-D, topography  ['vp', 'vs', 'rho', 'epsilon', 'delta']                             yes            yes
  ElasticVTISEM3D              hex8 3-D               ['vp', 'vs', 'rho', 'epsilon', 'delta', 'gamma']                    yes            yes
  ElasticVTISEM3DDeformed      hex27 3-D, topography  ['vp', 'vs', 'rho', 'epsilon', 'delta', 'gamma']                    yes            yes
  ViscoAcousticPotentialSEM2D  quad9 2-D, topography  ['vp', 'Qk']                                                        no             no
  ViscoBiotVSSEM2DDeformed     quad9 2-D, topography  ['H', 'mu', 'C', 'M', 'rho', 'rho_f', 'm', 'b', 'Qp', 'Qs']         yes            yes
  ViscoElasticSEM2DDeformed    quad9 2-D, topography  ['vp', 'vs', 'rho', 'Qk', 'Qmu']                                    no             no
  ViscoElasticVSSEM2DDeformed  quad9 2-D, topography  ['vp', 'vs', 'rho', 'Qp', 'Qs']                                     yes            yes
  ViscoElasticVSSEM3D          hex8 3-D               ['vp', 'vs', 'rho', 'Qp', 'Qs']                                     yes            yes
  ViscoElasticVSSEM3DDeformed  hex27 3-D, topography  ['vp', 'vs', 'rho', 'Qp', 'Qs']                                     yes            yes
```

The unified facades `DAS` (formerly `DASModeler`) and `AcousticAniso` are
also exported from `sweep.equations` but do not appear in this listing —
they wrap / dispatch to the raw equation classes above and are not
`WaveEquation` subclasses themselves.

The two right-most columns distinguish:

- **Torch Binding** — whether the equation's source code declares compiled-extension
  support (`supports_torch_binding()` returns `True`).
- **Binding Ready** — whether `impl="c"` can run right now: PyTorch present, a
  CUDA GPU visible, and a CUDA core at hand — the wheel's prebuilt `lib/cu12/`
  or `lib/cu13/` core for your torch's CUDA major, `SWEEP_CORE`, a cached local
  build, or an nvcc of torch's CUDA major that can build one. Nothing is loaded
  or compiled to answer. A `yes` / `no` mismatch means no GPU is visible, or no
  core fits this process and none can be built (a torch built for a CUDA major
  with no shipped core, a card older than the shipped archs and PTX):
  `sweep.backend.torch.binding.diagnostics()["reason"]` says why, and
  `["shipped_core"]` which core, if any, fits
  (see [Building the CUDA core](../dev/building.md)).

On an SEM row, **Mesh** is the mesh family the class builds on (`quad4` and
`hex8` are flat, `quad9` and `hex27` curved) with `topography` when the class
takes one, and **Models** is the `models=` list `PropSEM` takes: on
`AcousticPotentialSEM2D` the density is the constant `density=`, not a model.
**Torch Binding** says that `PropSEM(impl='c')` has CUDA kernels for the
class, and **Binding Ready** is the same check as on the FD rows.

## `sweep show <Equation>`

Prints the wavefields, required model order, and compiled-binding status for a
single equation class:

```bash
sweep show Acoustic
```

```text
=== Acoustic ===
  Wavefields: ['h1', 'h2', 'psix', 'psiz', 'zetax', 'zetaz']
  Needed models: ['vp']
  Torch binding support: yes
  Torch binding available: yes
```

```bash
sweep show ElasticTTISG
```

```text
=== ElasticTTISG ===
  Wavefields: ['vx', 'vy', 'vz', 'sxx', 'szz', 'syz', 'sxz', 'sxy', 'm_vxx', 'm_vxz', 'm_vyx', 'm_vyz', 'm_vzx', 'm_vzz', 'm_txxx', 'm_txzz', 'm_txyx', 'm_tyzz', 'm_txzx', 'm_tzzz']
  Needed models: ['vp0', 'vs0', 'rho', 'epsilon', 'delta', 'gamma', 'theta', 'phi']
  Torch binding support: yes
  Torch binding available: yes
```

An SEM class prints its mesh and C-PML, its fields, the fields a source drives,
the receiver types (the receiver fields and the components derived from them,
such as `p` and `vx`) and the `models=` that `PropSEM` takes:

```bash
sweep show AcousticPotentialSEM2D
```

```text
=== AcousticPotentialSEM2D ===
  Spectral element: sweep.sem, run with PropSEM
  Mesh: quad9, 2-D, topography: yes
  C-PML: yes
  Wavefields: ['chi', 'chi_prev', 'psi_x', 'psi_z', 'zeta_x', 'zeta_z']
  Source fields: ['chi']
  Receiver types: ['chi', 'p']
  Needed models: ['vp']
  Torch binding support: yes
  Torch binding available: yes
```

On the elastic SEM classes `source_type` also takes `PropTorch`'s names: `vx`,
`vz` (and `vy`) for a force and, in 2-D, `sxx`, `szz`, `sxz` for a moment
tensor (see [SEM · Source types](sem.md#source-types)). The Biot classes
name the `source_type` values `PropSEM` takes for them (a force, a moment, a
pore-pressure or flux injection), so `show` prints those instead of their
source fields:

```text
  Source types: ['vx', 'vz', 'qx', 'qz', 'v_x', 'v_z', 'q_x', 'q_z', 'fx', 'fz', 'p', 'sxx', 'szz', 'sxz']
```

A class without an absorbing layer says so, as `ElasticSEM2D` does:

```text
  C-PML: no -- a reflecting box, abcn=0 only
```

### Unknown names, and the exit code

`show` resolves the name through the **equation registries**, the
finite-difference one and then the SEM one, not the `sweep.equations`
namespace, so only real equations answer. An unknown name
exits **1** and offers the closest registered spellings:

```bash
sweep show Acoustic3d ; echo "exit=$?"
```

```text
No such wave equation: Acoustic3d
  Did you mean: Acoustic3D, Acoustic, AcousticVRZ3D?
  `sweep list equations` names all 43 finite-difference and 16 spectral-element equations.
exit=1
```

`DAS` and `AcousticAniso` are facades: they pick a raw equation class from
their constructor arguments, so they have no wavefields of their own. `show`
says so, and also exits 1 -- there is nothing to introspect.

A successful `show` exits 0, so `sweep show <Eq> >/dev/null` is a usable
"is this equation available here" probe in a script.

The `Wavefields` list is the **full** internal state — it includes CPML memory
variables and other auxiliary fields. The user-facing source / receiver field
choices are a subset; use the equation's `available_fields(role="source")` or
`available_fields(role="receiver")` Python helper for that. For an SEM class
`show` prints those two subsets itself.

## `sweep find`

Lists the equation classes that meet conditions on what they solve, in both
families. The conditions are `key=value` on the columns printed:

```bash
sweep find physics=elastic symmetry=tti ndim=3
```

```text
Finite difference (sweep.equations, run with PropTorch):

  equation        physics  sym atten  formulation      grid  purpose param  D   c  fs topo  models
  ElasticTTISG3D  elastic  tti -      velocity-stress  sg    forward -      3 yes  no   no  vp0, vs0, rho, ...

Spectral element (sweep.sem.equations, run with PropSEM):

  equation                 physics  sym atten  formulation      mesh   D  topo  cpml  flds  records
  ElasticTTISEM3D          elastic  tti -      velocity-stress  hex8   3    no   yes    27  v_x, v_y, v_z
  ElasticTTISEM3DDeformed  elastic  tti -      velocity-stress  hex27  3   yes   yes    27  v_x, v_y, v_z
```

`none`, `true`, `false` and integers are read as such (`attenuation=none`,
`c=true`, `cpml=true`). A condition left out does not filter. `--family fd` or
`--family sem` searches one family. A family that has no such condition
(`grid` is finite-difference, `mesh` spectral-element) or value is reported as
"not searched" with the reason; a query that no family can run exits 2. With
no condition it prints every class, the tables of `sweep.equations.describe()`
and `sweep.sem.equations.describe()`.

## `sweep select`

Takes the same `key=value` conditions and answers with the one class they
leave in each family, the import that gets it and the models it takes.
`physics=` and `ndim=` are required; the rest of the medium defaults to the
plain one (isotropic, no attenuation), and nothing is assumed about the
formulation, the grid or the mesh:

```bash
sweep select physics=elastic symmetry=tti ndim=3 topography=true
```

```text
Finite difference:

  select(physics='elastic', ndim=3, symmetry='tti', ..., topography=True) matches no class.
    without topography=True: ElasticTTISG3D (topography=False)

Spectral element:

  ElasticTTISEM3DDeformed
    from sweep.sem import ElasticTTISEM3DDeformed
    models: ['vp', 'vs', 'rho', 'epsilon', 'delta', 'gamma', 'theta', 'phi']
    run with PropSEM; details: sweep show ElasticTTISEM3DDeformed
```

Where several classes remain it prints them with the columns they differ in
and what to state, as `select` does in Python; it does not pick. It exits 0
when a family gives a class, 1 when none does, and 2 for a query no family can
run (no `physics=` or `ndim=`, an unknown condition). `--family fd` or
`--family sem` asks one family.

## Python-side equivalents

The CLI is a thin wrapper around the introspection helpers in
`sweep.equations`. They are accessible directly from Python too:

```python
from sweep.equations import (
    equation_classes,
    supports_torch_binding,
    torch_binding_supported_equations,
    Acoustic,
)

print(sorted(equation_classes().keys()))
print(torch_binding_supported_equations())
print(supports_torch_binding("ElasticTTISG"))      # True

eq = Acoustic(spatial_order=8, backend="torch")
print([f.name for f in eq.available_fields()])
print([f.name for f in eq.available_fields(role="source")])
print(eq.describe_field("h1"))
print([m.name for m in eq.available_models()])
print(eq.describe_model("vp"))
```

The SEM registry has its own helpers in `sweep.sem.equations`, and
`propsem_models` gives the `models=` list `PropSEM` takes:

```python
import sweep.sem.equations as sem
from sweep.sem.prop_base import propsem_models

print(sorted(sem.equation_classes()))
cls = sem.equation_classes()["AcousticPotentialSEM2D"]
print(sem.summary(cls))       # mesh, ndim, topography, cpml, fields, sources, receivers, derived
print(propsem_models(cls))    # ['vp']
print(sem.describe())         # one line per class
```

## `sweep datasets`

Lists, describes, pre-downloads and locates the benchmark velocity models
(`list`, `info`, `download`, `where`); see [Datasets · CLI](datasets.md#cli).

```bash
sweep datasets list
```
