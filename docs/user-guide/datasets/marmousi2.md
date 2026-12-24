# Marmousi2

**Name in `sweep.datasets`:** `marmousi2` · [all data sets](../datasets.md)

The elastic Marmousi model of the University of Houston: P velocity, S velocity and density of the same 199 layers,
17 km wide and 3.5 km deep, under 450 m of water. It adds gas and oil sands to the original structure, some
of them with a small impedance contrast, so that it can be used for AVO and elastic inversion.

[![P velocity, S velocity and density of Marmousi2](../../figures/datasets/marmousi2-fields.png)](../../figures/datasets/marmousi2-fields.png)

## Data header

What to know before modelling these data, as `print(d["header"])` shows it.

| | |
|---|---|
| content | Synthetic elastic model, 17 km x 3.5 km at 1.25 m: vp, vs, rho. |
| units | vp and vs in m/s, rho in g/cm3 (the marmousi demo has kg/m3). |
| notes | 450 m of water on top, where vs = 0. |

## What is in it

| field | grid | range |
|---|---|---|
| `vp` | 2801×13601 @ 1.25 m | 1028–4700 m/s |
| `vs` | same | 0–2802 m/s (0 in the water) |
| `rho` | same | 1.01–2.63 g/cm³ |

## Load it

```python
from sweep import datasets

d = datasets.load("marmousi2", downsample=8)          # vp, vs, rho on a 10 m grid
d = datasets.load("marmousi2", fields=("vp", "vs"))   # two fields only
```

`downsample` keeps every n-th cell and scales `dh`; see [Downsampling](../datasets.md#downsampling). `rho` is in g/cm³: multiply it by 1000 where a solver wants kg/m³.

## All keys

| key | type | content |
|---|---|---|
| `vp` | float32 `(2801, 13601)` | P velocity, m/s |
| `vs` | float32 same | S velocity, m/s |
| `rho` | float32 same | density, g/cm³ |
| `dh` | tuple | `(dz, dx)` in metres |
| `dt` | float | nominal modelling time step, s |
| `nt` | int | nominal number of time steps |

`dt` and `nt` are nominal values that do not depend on `downsample`: check the time step against the stability limit of your grid and scheme.

Every entry also returns `name`, `variant`, `citation` and `license` (strings), and the
[`header`](../datasets.md#read-the-header-first).

## License and citation

- **License**: AGL, University of Houston, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Files: [doi:10.5281/zenodo.23469300](https://doi.org/10.5281/zenodo.23469300).
- **Cite**: Martin, Wiley and Marfurt (2006), [doi:10.1190/1.2172306](https://doi.org/10.1190/1.2172306).
