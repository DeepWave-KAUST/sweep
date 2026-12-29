# Marmousi

**Name in `sweep.datasets`:** `marmousi` · [all data sets](../datasets.md)

The acoustic Marmousi model in its extended form: the P velocity of the elastic Marmousi model (Marmousi2),
17 km wide and 3.5 km deep, with a 450 m water layer. The model has 199 layers, built on the horizons of
the original Marmousi model.

[![P velocity of Marmousi](../../figures/datasets/marmousi.png)](../../figures/datasets/marmousi.png)

## Data header

What to know before modelling these data, as `print(d["header"])` shows it.

**`2d-demo`**

| | |
|---|---|
| content | Synthetic model, 17 km x 3.5 km, resampled to 12.5 m: vp, vs or rho; true, smooth or linear. |
| units | vp and vs in m/s, rho in kg/m3. |
| notes | 450 m of water on top (vs = 0). The slowest cells, 1028 m/s, are gas sands, not water. |

**`2d-acoustic`**

| | |
|---|---|
| content | Synthetic model, 17 km x 3.5 km at 1.25 m: vp only. |
| units | vp in m/s. |
| notes | 450 m of water on top. The slowest cells, 1028 m/s, are gas sands, not water. `geometry` is a suggested layout, not a survey. |

## What is in it

| variant | field | grid | range |
|---|---|---|---|
| `2d-demo` (default, in the package) | `vp`, or a preset of `vp`, `vs`, `rho` | 281×1361 @ 12.5 m | vp 1028–4700 m/s |
| `2d-acoustic` (download) | `vp` | 2801×13601 @ 1.25 m | 1028–4700 m/s |

The demo has nine presets: `vp`, `vs` and `rho`, each `_true`, `_smooth` and `_linear`. The last two serve
as starting models. `2d-acoustic` also returns `geometry`, a simple layout of 8 sources with a
receiver at every surface cell. The lowest velocities are thin gas-filled lenses, not water (1500 m/s).

## Load it

```python
from sweep import datasets

true = datasets.load("marmousi")["vp"]                            # the demo, no download
init = datasets.load("marmousi", preset="vp_smooth")["vp"]        # a preset of the demo
full = datasets.load("marmousi", "2d-acoustic", downsample=4)     # 5 m grid
```

`downsample` keeps every n-th cell and scales `dh`; see [Downsampling](../datasets.md#downsampling). For `vs` and `rho` on the fine grid, load [`marmousi2`](marmousi2.md).

## Shots and receivers

The `geometry` of `2d-acoustic` is ready for a propagator: grid indices in the order `(x, z)`, not metres.

```python
g = full["geometry"]
g["sources"][3]          # (ix, iz) of shot 3
g["receivers"][3]        # (nx, 2): (ix, iz) of the receivers of shot 3
```

## All keys

`2d-demo`:

| key | type | content |
|---|---|---|
| `vp` | float32 `(281, 1361)` | P velocity; a `vs_*` or `rho_*` preset returns `vs` or `rho` instead |
| `dh` | tuple | `(dz, dx)` in metres |
| `units` | str | `"mixed"`: m/s for `vp` and `vs`, kg/m³ for `rho` |
| `presets` | list | names that `preset=` accepts, `vp_true` by default |

`2d-acoustic`:

| key | type | content |
|---|---|---|
| `vp` | float32 `(2801, 13601)` | P velocity, m/s |
| `dh` | tuple | `(dz, dx)` in metres |
| `dt` | float | nominal modelling time step, s |
| `nt` | int | nominal number of time steps |
| `geometry["sources"]` | `(8, 2)` | grid indices `(ix, iz)` of the sources |
| `geometry["receivers"]` | `(8, nx, 2)` | grid indices `(ix, iz)` of the receivers of each source |
| `geometry["dt"], ["nt"], ["dh"]` |  | as `dt`, `nt` and `dh` |

`dt` and `nt` are nominal values that do not depend on `downsample`: check the time step against the stability limit of your grid and scheme.

Every entry also returns `name`, `variant`, `citation` and `license` (strings), and the
[`header`](../datasets.md#read-the-header-first).

## License and citation

- **License**: AGL, University of Houston, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Files: [doi:10.5281/zenodo.23469300](https://doi.org/10.5281/zenodo.23469300).
- **Cite**: Martin, Wiley and Marfurt (2006), [doi:10.1190/1.2172306](https://doi.org/10.1190/1.2172306); after Versteeg (1994), [doi:10.1190/1.1437051](https://doi.org/10.1190/1.1437051).
