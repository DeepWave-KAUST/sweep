# SEG/EAGE Overthrust

**Name in `sweep.datasets`:** `overthrust` · [all data sets](../datasets.md)

A 3-D model of thrusted and faulted sediments over a flat-lying section and a fast basement, 20 km × 20 km and 4.7 km deep.
There is no water layer.

The SEG/EAGE Salt and Overthrust models were built in a joint project of the SEG and the EAGE
and released in the SEG/EAGE 3-D Modeling Series. They are a common test for 3-D modelling,
imaging and inversion.

[![Vertical section and depth slice of the Overthrust model](../../figures/datasets/overthrust.png)](../../figures/datasets/overthrust.png)

## Data header

What to know before modelling these data, as `print(d["header"])` shows it.

**`2d-demo`**

| | |
|---|---|
| content | Synthetic model, a 2-D slice of 20 km x 4.7 km at 25 m: vp, true or smooth. |
| units | vp in m/s. |

**`3d-acoustic`**

| | |
|---|---|
| content | Synthetic model, 20 km x 20 km x 4.7 km at 25 m: vp only. |
| units | vp in m/s. |

## What is in it

| variant | field | grid | range |
|---|---|---|---|
| `2d-demo` (default, in the package) | `vp`, `true` or `smooth` | 187×801 @ 25 m | 2356–6000 m/s |
| `3d-acoustic` (download) | `vp`, axes (z, y, x) | 187×801×801 @ 25 m | 2179–6000 m/s |

The demo is one vertical section; its `smooth` preset serves as a starting model.

## Load it

```python
from sweep import datasets

true = datasets.load("overthrust")["vp"]                              # the demo, no download
init = datasets.load("overthrust", preset="smooth")["vp"]             # a preset of the demo
cube = datasets.load("overthrust", "3d-acoustic", downsample=2)       # 50 m grid
```

`downsample` keeps every n-th cell and scales `dh`; see [Downsampling](../datasets.md#downsampling).

## All keys

`2d-demo`:

| key | type | content |
|---|---|---|
| `vp` | float32 `(187, 801)` | P velocity, m/s |
| `dh` | tuple | `(dz, dx)` in metres |
| `units` | str | `"m/s"` |
| `presets` | list | names that `preset=` accepts, `true` by default |

`3d-acoustic`:

| key | type | content |
|---|---|---|
| `vp` | float32 `(187, 801, 801)` | P velocity, m/s |
| `dh` | tuple | `(dz, dy, dx)` in metres |
| `dt` | float | nominal modelling time step, s |
| `nt` | int | nominal number of time steps |

`dt` and `nt` are nominal values that do not depend on `downsample`: check the time step against the stability limit of your grid and scheme.

Every entry also returns `name`, `variant`, `citation` and `license` (strings), and the
[`header`](../datasets.md#read-the-header-first).

## License and citation

- **License**: SEG/EAGE, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Files: [doi:10.5281/zenodo.23469292](https://doi.org/10.5281/zenodo.23469292).
- **Cite**: Aminzadeh, Brac and Kunz (1997), SEG/EAGE 3-D Modeling Series No. 1.
