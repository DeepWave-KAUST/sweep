# Hess VTI

**Name in `sweep.datasets`:** `hess-vti` · [all data sets](../datasets.md)

A 2-D model with vertical transverse isotropy (VTI) released by Hess Corporation.

!!! warning "No download"
    No public host serves the files any more. The entry loads only from an existing cache, or
    from the original files placed at the path that the error message of `load` names. That
    is also why this page has no figure.

## Data header

What to know before modelling these data, as `print(d["header"])` shows it.

| | |
|---|---|
| content | Synthetic VTI model, 1500 x 3617 cells: vp, epsilon, delta. |
| units | vp in m/s, converted from ft/s; epsilon and delta without unit. |
| notes | The cell size, 25 ft (7.62 m), is the widely used value. |

## What is in it

| field | grid | range |
|---|---|---|
| `vp` | 1500×3617 @ about 7.62 m | 1524–4511 m/s |
| `epsilon`, `delta` | same | Thomsen parameters |

The files give the velocity in ft/s; the loader converts it to m/s. The grid spacing is the widely used 25 ft.

## Load it

```python
from sweep import datasets

d = datasets.load("hess-vti")      # needs the original files in the cache
```

## All keys

| key | type | content |
|---|---|---|
| `vp` | float32 `(1500, 3617)` | P velocity along the vertical axis, m/s |
| `epsilon` | float32 same | Thomsen ε |
| `delta` | float32 same | Thomsen δ |
| `dh` | tuple | `(dz, dx)` in metres |
| `units` | str | `"m/s"` |
| `dt` | float | nominal modelling time step, s |
| `nt` | int | nominal number of time steps |

`dt` and `nt` are nominal values that do not depend on `downsample`: check the time step against the stability limit of your grid and scheme.

Every entry also returns `name`, `variant`, `citation` and `license` (strings), and the
[`header`](../datasets.md#read-the-header-first).

## License and citation

- **License**: Free download with attribution, "as is" (Hess). The files are not re-hosted.
- **Cite**: Hess Corporation, SEG/Hess VTI benchmark, distributed through the SEG.
