# Viking Graben Line 12

**Name in `sweep.datasets`:** `viking` · [all data sets](../datasets.md)

`viking` is Mobil AVO Viking Graben Line 12, a 2-D marine streamer line from the
North Sea released for a 1994 SEG workshop. These are field records: there
is no velocity model.

[![Two shot gathers](../../figures/datasets/viking.png)](../../figures/datasets/viking.png)

## Data header

What to know before modelling these data, as `print(d["header"])` shows it.

| | |
|---|---|
| content | Marine field records, North Sea: 1001 shots and the source signature. No velocity model. |
| acquisition | Streamer, 120 channels, offsets 262-3237 m; source 6 m and receivers 10 m deep. |
| processing | None known: the SEG-Y header lists no processing. The records hold surface multiples and ghosts. |
| source | `wavelet` is the far-field signature at 1 ms, not at the 4 ms of the data; it starts 0.03 s into its trace. It holds the source ghost: its two peaks are 8 ms apart, the two-way time from 6 m to the surface. |
| units | Positions in m. Amplitude unit not stated. |
| notes | The SEG-Y headers leave the source depth at zero; 6 m is the acquisition value. |

## What is in it

| key | content |
|---|---|
| `data` | `(nshots, 1500, 120)` float32 raw gathers, 4 ms, 6 s |
| `wavelet`, `wavelet_dt` | far-field source signature of the release, 500 samples at 1 ms (the gathers have 4 ms) |
| `geometry` | `source_x` `(nshots,)`, `receiver_x` `(nshots, 120)` in metres, `source_depth` = 6 m, `receiver_depth` = 10 m, `dt`, `nt` |

Shots run from x = 3237 to 28512 m, 25 m apart except for four steps of
75–100 m. The streamer trails on the −x side at offsets 3237 to 262 m, so
channel 0 is the farthest. The far-field signature starts 0.03 s into
its trace, while the direct arrival in the gathers starts at offset / water
velocity: remove that delay before modelling with it. The signature holds the source
ghost: its two peaks are 8 ms apart, the two-way time from 6 m to the surface.

[![Far-field signature and its spectrum](../../figures/datasets/viking-wavelet.png)](../../figures/datasets/viking-wavelet.png)

## Load it

```python
from sweep import datasets

d = datasets.load("viking")                                  # 750 MB download, 0.7 GB of gathers
d = datasets.load("viking", shots=slice(0, 1001, 100))       # 11 shots
d = datasets.load("viking", fields=("wavelet",))              # no gathers
```

`fields` and `shots` work as for `chevron-fwi-2014`, the trace headers are
checked the same way, and there is no `downsample`. The well logs of the
release (LIS format) are not loaded; they are in the
[Zenodo record](https://doi.org/10.5281/zenodo.23481108). For a
starting model and an inversion of this line from the SEG-Y file to a velocity model, see the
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

A propagator takes grid indices in the order `(x, z)`. The source (6 m) and the receivers (10 m) are shallow, and a
source on row 0 of a free surface radiates nothing: with 2 m rows, both depths are on the grid. The model itself is
yours to supply, on this grid with x from 0 m.

```python
dz, dx = 2.0, 12.5                                               # grid of your model, m
ix_s = np.rint(g["source_x"] / dx).astype(int)                   # off by 0.5 m at most
ix_r = np.rint(g["receiver_x"] / dx).astype(int)
iz_s, iz_r = round(g["source_depth"] / dz), round(g["receiver_depth"] / dz)            # 3, 5
sources = np.stack([ix_s, np.full_like(ix_s, iz_s)], axis=-1)    # (2, 2)
receivers = np.stack([ix_r, np.full_like(ix_r, iz_r)], axis=-1)  # (2, 120, 2)
```

## All keys

| key | type | content |
|---|---|---|
| `data` | float32 `(nshots, 1500, 120)` | raw gathers |
| `dt` | float | sampling interval of the data, s |
| `nt` | int | samples per trace |
| `wavelet` | float32 `(500,)` | far-field source signature |
| `wavelet_dt` | float | sampling interval of `wavelet`, s |
| `geometry["source_x"]` | `(nshots,)` | shot position, m |
| `geometry["receiver_x"]` | `(nshots, 120)` | receiver positions, m |
| `geometry["source_depth"], ["receiver_depth"]` | float | depth, m |
| `geometry["dt"], ["nt"]` | float, int | as `dt` and `nt` |

Every entry also returns `name`, `variant`, `citation` and `license` (strings), and the
[`header`](../datasets.md#read-the-header-first).

## License and citation

- **License**: Public domain. Files: [doi:10.5281/zenodo.23481108](https://doi.org/10.5281/zenodo.23481108).
- **Cite**: Keys and Foster (1998), SEG Open File Publications No. 4, [doi:10.1190/1.9781560802082.ch1](https://doi.org/10.1190/1.9781560802082.ch1).
