# SEG/EAGE Salt

**Name in `sweep.datasets`:** `seg-eage-salt` · [all data sets](../datasets.md)

A 3-D model of a salt body in faulted sediments under water, 13.5 km × 13.5 km and 4.2 km deep. The strong contrast between
the salt and the sediments makes imaging and inversion below the salt hard.

The SEG/EAGE Salt and Overthrust models were built in a joint project of the SEG and the EAGE
and released in the SEG/EAGE 3-D Modeling Series. They are a common test for 3-D modelling,
imaging and inversion.

[![Vertical section and depth slice of the Salt model](../../figures/datasets/seg-eage-salt.png)](../../figures/datasets/seg-eage-salt.png)

## Data header

What to know before modelling these data, as `print(d["header"])` shows it.

| | |
|---|---|
| content | Synthetic model, 13.5 km x 13.5 km x 4.2 km at 20 m: vp only. |
| units | vp in m/s. |
| notes | Water on top; the salt is the 4482 m/s body. |

## What is in it

| field | grid | range |
|---|---|---|
| `vp`, axes (z, y, x) | 210×676×676 @ 20 m | 1500–4482 m/s |

The salt is the 4482 m/s body. Thin fast layers follow the sediment interfaces.

## Load it

```python
from sweep import datasets

d = datasets.load("seg-eage-salt")                          # 0.5 GB download
d = datasets.load("seg-eage-salt", downsample=[2, 2, 2])    # 40 m grid
```

`downsample` keeps every n-th cell and scales `dh`; see [Downsampling](../datasets.md#downsampling).

## All keys

| key | type | content |
|---|---|---|
| `vp` | float32 `(210, 676, 676)` | P velocity, m/s |
| `dh` | tuple | `(dz, dy, dx)` in metres |
| `dt` | float | nominal modelling time step, s |
| `nt` | int | nominal number of time steps |

`dt` and `nt` are nominal values that do not depend on `downsample`: check the time step against the stability limit of your grid and scheme.

Every entry also returns `name`, `variant`, `citation` and `license` (strings), and the
[`header`](../datasets.md#read-the-header-first).

## License and citation

- **License**: SEG/EAGE, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Files: [doi:10.5281/zenodo.23469308](https://doi.org/10.5281/zenodo.23469308).
- **Cite**: Aminzadeh, Brac and Kunz (1997), SEG/EAGE 3-D Modeling Series No. 1.
