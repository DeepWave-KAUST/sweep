# Utah FORGE

**Name in `sweep.datasets`:** `utah-forge` · [all data sets](../datasets.md)

Land vibroseis surveys, a 2-D and a 3-D one, over the Utah FORGE geothermal site, correlated with the sweep. These are field data: there is
no true model and no starting model, so build one before inverting, from the first arrivals or from
the RMS velocity. Ground roll is strong.

[![A 2-D shot gather, and a section of the RMS velocity](../../figures/datasets/utah-forge.png)](../../figures/datasets/utah-forge.png)

[![Survey layout, and one receiver line of a 3-D shot](../../figures/datasets/utah-forge-layout.png)](../../figures/datasets/utah-forge-layout.png)

## Data header

What to know before modelling these data, as `print(d["header"])` shows it.

**`2d-land-data`**

| | |
|---|---|
| content | Land field records, Utah: 166 shots on two lines, and the RMS velocity of the 3-D survey. No true model and no starting model. |
| acquisition | Vibroseis, 161 channels at 25 m, offsets to 3.95 km, elevation 1513-2045 m. |
| processing | Correlated with the sweep, otherwise field records: ground roll is not removed. Dead channels are zero and False in `live`. |
| source | Vibroseis, correlated with the sweep: the wavelet is close to the zero-phase autocorrelation of the sweep, so an arrival peaks at its travel time and starts before it. No wavelet is returned. |
| units | Positions and elevations in m, vrms in m/s. Amplitude unit not stated. |
| notes | 60 Hz mains noise. The lines are not straight and the ground is not flat. |

**`3d-land-data`**

| | |
|---|---|
| content | Land field records, Utah: 1106 shots of a 3-D survey, and its RMS velocity. No true model and no starting model. |
| acquisition | Vibroseis, one fixed spread of 1741 channels, offsets to about 6 km, elevation 1580-1801 m. |
| processing | Correlated with the sweep, otherwise field records: ground roll is not removed. Dead channels are zero and False in `live`. |
| source | Vibroseis, correlated with the sweep: the wavelet is close to the zero-phase autocorrelation of the sweep, so an arrival peaks at its travel time and starts before it. No wavelet is returned. |
| units | Positions and elevations in m, vrms in m/s. Amplitude unit not stated. |
| notes | The ground is not flat. |

## What is in it

| | `2d-land-data` (default) | `3d-land-data` |
|---|---|---|
| `data` | `(166, 4001, 161)` @ 1 ms | `(1106, 4001, 1741)` @ 1 ms |
| layout | two fixed spreads, 25 m channels | one fixed spread |
| largest offset | 3.95 km | about 6 km |
| elevation | 1513–2045 m | 1580–1801 m |
| download | 0.4 GB | 26 MB per shot |

`geometry` holds the surveyed positions in metres (`source_x`, `source_y`,
`source_elevation`: `(nshots,)`; `receiver_*`: `(nshots, nrec)`), `dt` and `nt`.
The lines are not straight, so project them on a line for a 2-D solver.

Gathers are sorted by `line` and `station` (`record` is the field
record number). In the 2-D set, lines 30100 and 30200 are the two
spreads. Channels that were dead in a shot are zero, `False` in `live`, and have NaN positions.
`vrms` is the RMS velocity of the 3-D survey: `vrms` `(17, 22, 201)` over `inline`,
`crossline` and two-way `time`, with `x` and `y`; `fields=("data",)` skips it, and
`fields=("vrms",)` loads only it. Only the shots asked for are fetched from the
archives. The 3-D set loads from Python only: `sweep-datasets download` cannot
pass `shots=`. The 3-D archives use a compression (Deflate64) that Python cannot
read: the `unzip` program must be installed. The 2-D data carry 60 Hz mains noise.

## Load it

```python
import numpy as np
from sweep import datasets

d = datasets.load("utah-forge")                                    # the 2-D lines
d = datasets.load("utah-forge", "3d-land-data", shots=[0, 500])    # 3-D: shots= is required
g = d["geometry"]
offset = np.hypot(g["receiver_x"] - g["source_x"][:, None], g["receiver_y"] - g["source_y"][:, None])
```

## Shots and receivers

`shots=` selects the gathers and the positions together, so index `i` of `data` and index `i` of `geometry` are the same shot:

```python
d = datasets.load("utah-forge", shots=[0, 1])
g = d["geometry"]

i = 1
gather = d["data"][i]                                  # (nt, nrec); trace j belongs to receiver j
sx, sy = g["source_x"][i], g["source_y"][i]            # shot, m
rx, ry = g["receiver_x"][i], g["receiver_y"][i]        # receivers, m
offset = np.hypot(rx - sx, ry - sy)                    # (nrec,), m
```

The positions are map coordinates. For a 2-D solver, project them on a straight line through
the receivers, then divide by the grid spacing:

```python
x, y = g["receiver_x"], g["receiver_y"]
ok = np.isfinite(x)                                    # dead channels have no position
centre = np.array([x[ok].mean(), y[ok].mean()])
xy = np.stack([x[ok], y[ok]], axis=1) - centre
along = np.linalg.svd(xy, full_matrices=False)[2][0]   # unit vector of the line
along *= np.sign(along[0])                             # x increases to the east

def project(px, py):
    return (px - centre[0]) * along[0] + (py - centre[1]) * along[1]

x_src = project(g["source_x"], g["source_y"])          # (nshots,), m along the line
x_rec = project(x, y)                                  # (nshots, nrec); NaN for a dead channel
x0 = min(x_src.min(), np.nanmin(x_rec))                # left edge of the model
ix_src = np.rint((x_src - x0) / 12.5).astype(int)      # grid index for dx = 12.5 m
```

The 2-D set has two receiver spreads (`geometry["line"]` 30100 and 30200): project the shots of one
spread at a time, as here. The 3-D set needs no projection for a 3-D solver: subtract an origin from the map
coordinates and divide by the grid spacing. Leave out the dead channels (`geometry["live"]`) in both.

## All keys

| key | type | content |
|---|---|---|
| `data` | float32 `(nshots, 4001, nrec)` | gathers; `nrec` is 161 (2-D) or 1741 (3-D) |
| `dt` | float | sampling interval of the data, s |
| `nt` | int | samples per trace |
| `geometry["source_x"], ["source_y"], ["source_elevation"]` | `(nshots,)` | surveyed shot position, m |
| `geometry["receiver_x"], ["receiver_y"], ["receiver_elevation"]` | `(nshots, nrec)` | surveyed receiver positions, m |
| `geometry["live"]` | bool `(nshots, nrec)` | `False` for a channel that was dead in the shot |
| `geometry["line"], ["station"], ["record"]` | int `(nshots,)` | source line, source station, field record number |
| `geometry["dt"], ["nt"]` | float, int | as `dt` and `nt` |
| `vrms["vrms"]` | float32 `(17, 22, 201)` | RMS velocity of the 3-D survey, m/s |
| `vrms["inline"], ["crossline"], ["time"]` | `(17,)`, `(22,)`, `(201,)` | axes; two-way time in s |
| `vrms["x"], ["y"]` | `(17, 22)` | positions, m |

Every entry also returns `name`, `variant`, `citation` and `license` (strings), and the
[`header`](../datasets.md#read-the-header-first).

## License and citation

- **License**: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The files come from the publisher.
- **Cite**: Miller (2018), Utah FORGE: 2D and 3D Seismic Data, Geothermal Data Repository, [doi:10.15121/1452746](https://doi.org/10.15121/1452746).
