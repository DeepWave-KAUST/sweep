# Romanche transform fault

**Name in `sweep.datasets`:** `romanche` · [all data sets](../datasets.md)

A 2-D marine streamer line across the Romanche transform fault in the equatorial Atlantic, 223 km long, recorded in 2015
with offsets to 12 km. The gathers are processed: the surface multiples
and the streamer ghost were removed. These are field data: there is no velocity model.

[![Two shot gathers](../../figures/datasets/romanche.png)](../../figures/datasets/romanche.png)

## Data header

What to know before modelling these data, as `print(d["header"])` shows it.

| | |
|---|---|
| content | Marine field records, Romanche transform fault, equatorial Atlantic: 3568 shots of a 223 km line. No velocity model. |
| acquisition | Streamer, 964 channels at 12.5 m, offsets 0.24-12.1 km; source 15 m and streamer 30 m deep, water 1.7-6.8 km deep. |
| processing | Noise attenuation, streamer deghosting, debubble, zero phase, receiver motion correction, group forming to 12.5 m, resampling to 8 ms, removal of the surface multiples (2-D GSMP and Radon). |
| source | Zero phase after processing, so an arrival peaks at its travel time and starts before it. No wavelet is returned: estimate it from the data. Whether it still holds the source ghost is not stated. |
| units | Positions and depths in m (UTM 28S, WGS84). Amplitude unit not stated. |
| notes | Removing multiples also changes amplitudes. The numbers of shot points have a few gaps. |

## What is in it

| | |
|---|---|
| `data` | `(3568, 3201, 964)` @ 8 ms, 25.6 s |
| layout | streamer, 12.5 m channels, shots about 62.5 m apart |
| offsets | 0.24–12.1 km |
| water depth | 1.7–6.8 km |
| download | 13 MB per shot, 45 GB in all |

Only the shots asked for are downloaded, from
[Zenodo](https://doi.org/10.5281/zenodo.20110219), and each is checked against its CRC-32. If you have the complete file, put it
in the cache folder as `romanche/P3501_01_DEMULTIPLE_SEGY_SD_018_1004`, and the shots are read from it.

## Load it

```python
from sweep import datasets

d = datasets.load("romanche", shots=[0, 1800])             # 25 MB
d = datasets.load("romanche", shots=slice(0, 3568, 100))   # 36 shots, 0.5 GB
```

## Shots and receivers

`shots=` selects the gathers and the positions together, so index `i` of `data` and index `i` of `geometry` are the same shot:

```python
import numpy as np

d = datasets.load("romanche", shots=[0, 1800])
g = d["geometry"]

i = 1
gather = d["data"][i]                                  # (nt, nrec); trace j belongs to receiver j
sx, sy = g["source_x"][i], g["source_y"][i]            # shot, m
rx, ry = g["receiver_x"][i], g["receiver_y"][i]        # receivers, m
offset = np.hypot(rx - sx, ry - sy)                    # (nrec,), m
zs, zr = g["source_depth"], g["receiver_depth"]        # 15, 30 m
```

The positions are map coordinates. For a 2-D solver, project them on a straight line, as shown for
[`poland-line-001`](poland-line-001.md#shots-and-receivers).

## All keys

| key | type | content |
|---|---|---|
| `data` | float32 `(nshots, 3201, 964)` | gathers |
| `dt` | float | sampling interval of the data, s |
| `nt` | int | samples per trace |
| `geometry["source_x"], ["source_y"]` | `(nshots,)` | shot position, m |
| `geometry["receiver_x"], ["receiver_y"]` | `(nshots, 964)` | receiver positions, m |
| `geometry["source_depth"], ["receiver_depth"]` | float | 15 and 30 m |
| `geometry["water_depth"]` | `(nshots,)` | water depth at the shot, m |
| `geometry["shot_point"]` | int `(nshots,)` | shot point number |
| `geometry["dt"], ["nt"]` | float, int | as `dt` and `nt` |

Every entry also returns `name`, `variant`, `citation` and `license` (strings), and the
[`header`](../datasets.md#read-the-header-first).

## License and citation

- **License**: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Cite**: Guo and Singh (2026), [doi:10.5281/zenodo.20110219](https://doi.org/10.5281/zenodo.20110219).
