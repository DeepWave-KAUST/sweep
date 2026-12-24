# Chevron 2014 FWI

**Name in `sweep.datasets`:** `chevron-fwi-2014` · [all data sets](../datasets.md)

`chevron-fwi-2014` is the synthetic Chevron distributed for the SEG 2014 FWI
workshop: pressure shot gathers computed in a 2-D isotropic elastic marine
model, with free-surface multiples. Chevron never released that model, so the
entry returns what was distributed instead of `vp`.

[![Starting model and a shot gather](../../figures/datasets/chevron-fwi-2014.png)](../../figures/datasets/chevron-fwi-2014.png)

## Data header

What to know before modelling these data, as `print(d["header"])` shows it.

| | |
|---|---|
| content | Synthetic marine records of a 2-D isotropic elastic model that was never released: 1600 shots, with a starting vp and one well log. No true model. |
| acquisition | Streamer, 321 hydrophones, offsets 0-8000 m; source and receivers 15 m deep. |
| processing | None: records as computed, with surface multiples and ghosts. |
| source | `wavelet` is a far-field wavelet without ghost. |
| units | Positions in m, vp in m/s. Amplitude unit not stated. |
| notes | Water velocity 1510 m/s. The receivers of the last shots lie beyond the starting model. |

## What is in it

| key | content |
|---|---|
| `data` | `(nshots, 2001, 321)` float32 gathers, 4 ms, 8 s |
| `vp_init` | smooth starting vp, `(1200, 3820)`, `dh = (5.0, 12.5)`, x from 0 m |
| `wavelet`, `wavelet_dt` | far-field source wavelet without ghost, sampled at 1/1500 s |
| `well_log` | `{"x": 39375.0, "depth": ..., "vp": ...}`, 1000–2450 m every 5 m |
| `geometry` | `source_x` `(nshots,)`, `receiver_x` `(nshots, 321)` in metres, `source_depth` = `receiver_depth` = 15 m, `dt`, `nt` |

Shot `i` is at x = 1000 + 25 i m with its receivers at offsets 0–8000 m on the
+x side, so the receivers of the last shots reach x = 48975 m, beyond the
starting model (47737.5 m): extend the model before modelling those shots.
The water velocity is 1510 m/s.

[![Source wavelet, and well log against the starting model](../../figures/datasets/chevron-fwi-2014-fields.png)](../../figures/datasets/chevron-fwi-2014-fields.png)

## Load it

```python
from sweep import datasets

d = datasets.load("chevron-fwi-2014")                       # 3.8 GB download, 4.1 GB of gathers
d = datasets.load("chevron-fwi-2014", shots=slice(0, 1600, 100))   # 16 shots
d = datasets.load("chevron-fwi-2014", fields=("vp_init", "wavelet"))  # 19 MB, no gathers
```

`fields` picks any of `vp_init`, `data`, `wavelet`, `well_log` (default all);
the 3.8 GB file is fetched only when `data` is asked for. `shots` (0-based
indices: int, sequence or slice) selects the gathers and the geometry. Each
gather's trace headers are checked against this geometry when it is read.
The entry takes no `downsample`.

## Shots and receivers

`shots=` selects the gathers and the positions together, so index `i` of `data` and index `i` of `geometry` are the same shot:

```python
import numpy as np

d = datasets.load("chevron-fwi-2014", shots=slice(0, 1600, 100))
g = d["geometry"]

i = 3                              # the fourth of the 16 shots
gather = d["data"][i]              # (2001, 321); trace j belongs to receiver j
sx = g["source_x"][i]              # 8500.0 m
rx = g["receiver_x"][i]            # (321,): 8500, 8525, ..., 16500 m
sz, rz = g["source_depth"], g["receiver_depth"]    # 15.0 m, the same for every shot
```

`i` counts the shots that were loaded. The number in the full survey is
`np.arange(1600)[slice(0, 1600, 100)][i]`, here 300.

A propagator takes grid indices in the order `(x, z)`:

```python
dz, dx = d["dh"]                                                  # 5.0, 12.5 m
ix_s = np.rint(g["source_x"] / dx).astype(int)
ix_r = np.rint(g["receiver_x"] / dx).astype(int)
sources = np.stack([ix_s, np.full_like(ix_s, round(sz / dz))], axis=-1)      # (16, 2)
receivers = np.stack([ix_r, np.full_like(ix_r, round(rz / dz))], axis=-1)    # (16, 321, 2)
```

Every position is on a grid point of `vp_init`, so nothing is lost by rounding.

## All keys

| key | type | content |
|---|---|---|
| `data` | float32 `(nshots, 2001, 321)` | pressure gathers |
| `vp_init` | float32 `(1200, 3820)` | starting P velocity, m/s |
| `dh` | tuple | `(dz, dx)` in metres |
| `dt` | float | sampling interval of the data, s |
| `nt` | int | samples per trace |
| `wavelet` | float32 `(1025,)` | source wavelet |
| `wavelet_dt` | float | sampling interval of `wavelet`, s |
| `well_log["x"]` | float | position of the well, m |
| `well_log["depth"], ["vp"]` | `(291,)` | depth, m, and P velocity, m/s |
| `geometry["source_x"]` | `(nshots,)` | shot position, m |
| `geometry["receiver_x"]` | `(nshots, 321)` | receiver positions, m |
| `geometry["source_depth"], ["receiver_depth"]` | float | depth, m |
| `geometry["dt"], ["nt"]` | float, int | as `dt` and `nt` |

Every entry also returns `name`, `variant`, `citation` and `license` (strings), and the
[`header`](../datasets.md#read-the-header-first).

## License and citation

- **License**: [Chevron Data License Agreement](https://huggingface.co/datasets/shaowinw/seismic-benchmark-models/blob/main/chevron_fwi_2014/DataLicenseAgreement): "as is"; pass the files on only with all of their documentation.
- **Cite**: Chevron (2014), SEG 2014 FWI workshop, 2-D isotropic elastic marine synthetic. Acknowledge Chevron in publications.
