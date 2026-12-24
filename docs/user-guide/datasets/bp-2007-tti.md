# BP 2007 TTI

**Name in `sweep.datasets`:** `bp-2007-tti` · [all data sets](../datasets.md)

The tilted transversely isotropic (TTI) velocity benchmark of BP, 79 km wide and 11 km deep, with two salt bodies, an
anticline and a steeply dipping, faulted part on the right.

[![P velocity, tilt, epsilon and delta of the BP 2007 TTI model](../../figures/datasets/bp-2007-tti-fields.png)](../../figures/datasets/bp-2007-tti-fields.png)

## Data header

What to know before modelling these data, as `print(d["header"])` shows it.

| | |
|---|---|
| content | Synthetic TTI model, 79 km x 11 km at 6.25 m: vp, epsilon, delta, theta. The shot gathers of the benchmark are not included. |
| units | vp in m/s, theta in degrees, epsilon and delta without unit. |
| notes | Water on top. Water and salt are isotropic. There is no vs and no rho. |

## What is in it

| field | grid | range |
|---|---|---|
| `vp` | 1801×12596 @ 6.25 m | 1492–4554 m/s |
| `epsilon` | same | 0–0.228 |
| `delta` | same | 0–0.108 |
| `theta` | same | −58.9° to 59.2°, tilt of the symmetry axis |

The water and the salt are isotropic: `epsilon` and `delta` are zero there. There is no S velocity and no density, and the shot gathers of the
benchmark are not included.

## Load it

```python
from sweep import datasets

d = datasets.load("bp-2007-tti", downsample=2)                 # all four fields, 12.5 m grid
d = datasets.load("bp-2007-tti", fields=("vp", "theta"))       # two fields only
```

`downsample` keeps every n-th cell and scales `dh`; see [Downsampling](../datasets.md#downsampling). `theta` is in degrees.

## All keys

| key | type | content |
|---|---|---|
| `vp` | float32 `(1801, 12596)` | P velocity along the symmetry axis, m/s |
| `epsilon` | float32 same | Thomsen ε |
| `delta` | float32 same | Thomsen δ |
| `theta` | float32 same | tilt of the symmetry axis, degrees |
| `dh` | tuple | `(dz, dx)` in metres |
| `dt` | float | nominal modelling time step, s |
| `nt` | int | nominal number of time steps |

`dt` and `nt` are nominal values that do not depend on `downsample`: check the time step against the stability limit of your grid and scheme.

Every entry also returns `name`, `variant`, `citation` and `license` (strings), and the
[`header`](../datasets.md#read-the-header-first).

## License and citation

- **License**: Terms of BP: free to use with attribution, "as is"; pass the files on only with their original documentation. Files and terms: [doi:10.5281/zenodo.23475636](https://doi.org/10.5281/zenodo.23475636).
- **Cite**: Created by Hemang Shah and provided courtesy of BP Exploration Operation Company Limited ("BP").
