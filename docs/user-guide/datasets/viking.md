# Viking Graben Line 12

**Name in `sweep.datasets`:** `viking` · [all data sets](../datasets.md)

`viking` is Mobil AVO Viking Graben Line 12, a 2-D marine streamer line from the
North Sea released for a 1994 SEG workshop. These are field records, so there
is no true model.

[![Starting model and a shot gather](../../figures/datasets/viking.png)](../../figures/datasets/viking.png)

## What is in it

| key | content |
|---|---|
| `data` | `(nshots, 1500, 120)` float32 raw gathers, 4 ms, 6 s |
| `vp_init` | FWI starting vp, `(320, 2285)`, `dh = (12.5, 12.5)`, x from 0 m |
| `wavelet`, `wavelet_dt` | far-field source signature of the release, 500 samples at 4 ms |
| `geometry` | `source_x` `(nshots,)`, `receiver_x` `(nshots, 120)` in metres, `source_depth` = 6 m, `receiver_depth` = 10 m, `dt`, `nt` |

Shots run from x = 3237 to 28512 m, 25 m apart except for four steps of
75–100 m. The streamer trails on the −x side at offsets 3237 to 262 m, so
channel 0 is the farthest. `vp_init` is not part of the original release: it is
a first-arrival tomogram above 1.2 km blended into a well-velocity trend below
1.7 km, under 1485.6 m/s water. The far-field signature starts about 0.1 s into
its trace, while the direct arrival in the gathers starts at offset / water
velocity: remove that delay before modelling with it.

[![Far-field signature and its spectrum](../../figures/datasets/viking-wavelet.png)](../../figures/datasets/viking-wavelet.png)

## Load it

```python
from sweep import datasets

d = datasets.load("viking")                                  # 750 MB download, 0.7 GB of gathers
d = datasets.load("viking", shots=slice(0, 1001, 100))       # 11 shots
d = datasets.load("viking", fields=("vp_init", "wavelet"))   # 6 MB, no gathers
```

`fields` and `shots` work as for `chevron-fwi-2014`, the trace headers are
checked the same way, and there is no `downsample`. The well logs of the
release (LIS format) are not loaded; they are in the
[Zenodo record](https://doi.org/10.5281/zenodo.23481108). For an inversion of
this line from the SEG-Y file to a velocity model, see the
[Viking walkthrough](https://sweepx.deepwave.group/tasks/datasets/viking/) of
`sweepx`.

## Shots and receivers

`shots=` selects the gathers and the positions together, so index `i` of `data` and index `i` of `geometry` are the same shot:

```python
import numpy as np

d = datasets.load("viking", shots=[0, 500])
g = d["geometry"]

i = 1                                            # shot 500 of the survey
gather = d["data"][i]                            # (1500, 120); trace j belongs to receiver j
sx = g["source_x"][i]                            # m
rx = g["receiver_x"][i]                          # (120,), m
offset = rx - sx                                 # -3237 to -262 m
```

A propagator takes grid indices in the order `(x, z)`. The source (6 m) and the receivers (10 m) are less than
one row deep on the 12.5 m grid of `vp_init`, and a source on row 0 of a free surface radiates nothing. Use
finer rows: at 2 m, both depths are on the grid.

```python
dz, dx = d["dh"]                                                 # 12.5, 12.5 m
dz_new = 2.0
z = np.arange(0, (d["vp_init"].shape[0] - 1) * dz, dz_new)       # depths of the new rows, m
vp = d["vp_init"][np.rint(z / dz).astype(int)]                   # nearest row: keeps the sea floor sharp
dh = (dz_new, dx)

ix_s = np.rint(g["source_x"] / dx).astype(int)                   # off by 0.5 m at most
ix_r = np.rint(g["receiver_x"] / dx).astype(int)
iz_s, iz_r = round(g["source_depth"] / dz_new), round(g["receiver_depth"] / dz_new)    # 3, 5
sources = np.stack([ix_s, np.full_like(ix_s, iz_s)], axis=-1)    # (2, 2)
receivers = np.stack([ix_r, np.full_like(ix_r, iz_r)], axis=-1)  # (2, 120, 2)
```

The finer rows need a smaller time step.

## All keys

| key | type | content |
|---|---|---|
| `data` | float32 `(nshots, 1500, 120)` | raw gathers |
| `vp_init` | float32 `(320, 2285)` | starting P velocity, m/s |
| `dh` | tuple | `(dz, dx)` in metres |
| `dt` | float | sampling interval of the data, s |
| `nt` | int | samples per trace |
| `wavelet` | float32 `(500,)` | far-field source signature |
| `wavelet_dt` | float | sampling interval of `wavelet`, s |
| `geometry["source_x"]` | `(nshots,)` | shot position, m |
| `geometry["receiver_x"]` | `(nshots, 120)` | receiver positions, m |
| `geometry["source_depth"], ["receiver_depth"]` | float | depth, m |
| `geometry["dt"], ["nt"]` | float, int | as `dt` and `nt` |

Every entry also returns `name`, `variant`, `citation` and `license` (strings).

## License and citation

- **License**: Data: public domain. Starting model: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Files: [doi:10.5281/zenodo.23481108](https://doi.org/10.5281/zenodo.23481108).
- **Cite**: Keys and Foster (1998), SEG Open File Publications No. 4, [doi:10.1190/1.9781560802082.ch1](https://doi.org/10.1190/1.9781560802082.ch1).
