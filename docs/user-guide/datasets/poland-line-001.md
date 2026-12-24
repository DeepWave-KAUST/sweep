# Poland Line 001

**Name in `sweep.datasets`:** `poland-line-001` · [all data sets](../datasets.md)

A 2-D land vibroseis line from Poland, about 19 km long, correlated with the sweep. These are field data: there is no true model and no
starting model, so build one before inverting, for example from the first arrivals. Ground roll is strong.

[![A shot gather, and the surveyed shot and receiver positions](../../figures/datasets/poland-line-001.png)](../../figures/datasets/poland-line-001.png)

## Data header

What to know before modelling these data, as `print(d["header"])` shows it.

| | |
|---|---|
| content | Land field records, Poland: 251 shots of a 19 km line. No true model and no starting model. |
| acquisition | Vibroseis, 282 channels at 25 m, split spread, offsets to 3.5 km, elevation 41-73 m. Each channel sums 24 geophones (10 Hz) over 25 m, which weakens slow waves. |
| processing | Correlated with the sweep, otherwise field records: ground roll is not removed. The statics are returned, not applied. |
| source | Vibroseis, correlated with the sweep: the wavelet is close to the zero-phase autocorrelation of the sweep, so an arrival peaks at its travel time and starts before it. No wavelet is returned. Sweep: 8-95 Hz up, 15 s, +3 dB per octave. |
| units | Positions and elevations in m, statics in s. Amplitude unit not stated. |
| notes | Shots lie up to 214 m beside the line: use the positions, not the station numbers. |

## What is in it

| | |
|---|---|
| `data` | `(251, 1501, 282)` @ 2 ms |
| layout | rolling split spread, 25 m channels, 50 m shots |
| largest offset | 3.5 km |
| elevation | 41–73 m |
| download | 0.4 GB |

`geometry` holds the surveyed positions in metres (`source_x`, `source_y`,
`source_elevation`: `(nshots,)`; `receiver_*`: `(nshots, nrec)`), `dt` and `nt`.
The line is not straight, so project the positions on a line for a 2-D solver.

The entry also returns `source_static` and `receiver_static` (seconds, from the
SPS files, not applied), the station numbers, and the `sweep_hz` range. Many
shots are offset sideways from the line, by up to 214 m, so use the
positions rather than the station numbers. The archive comes from
Zenodo ([10.5281/zenodo.25550039](https://doi.org/10.5281/zenodo.25550039)), else from
Hugging Face (folder `poland_line_001/`), else from the owner's server.

## Load it

```python
import numpy as np
from sweep import datasets

d = datasets.load("poland-line-001", shots=slice(0, 251, 10))
g = d["geometry"]
offset = np.hypot(g["receiver_x"] - g["source_x"][:, None], g["receiver_y"] - g["source_y"][:, None])
```

## Shots and receivers

`shots=` selects the gathers and the positions together, so index `i` of `data` and index `i` of `geometry` are the same shot:

```python
d = datasets.load("poland-line-001", shots=slice(0, 251, 10))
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

The projection drops the distance of a shot from the line, up to 214 m here, so the near offsets of some
shots come out too short. Compare `offset` with the projected distance and leave out the traces where they differ too much.

## All keys

| key | type | content |
|---|---|---|
| `data` | float32 `(nshots, 1501, 282)` | gathers |
| `dt` | float | sampling interval of the data, s |
| `nt` | int | samples per trace |
| `sweep_hz` | tuple | `(8.0, 95.0)`, frequency range of the vibroseis sweep |
| `geometry["source_x"], ["source_y"], ["source_elevation"]` | `(nshots,)` | surveyed shot position, m |
| `geometry["receiver_x"], ["receiver_y"], ["receiver_elevation"]` | `(nshots, 282)` | surveyed receiver positions, m |
| `geometry["source_static"]` | `(nshots,)` | static correction, s, not applied |
| `geometry["receiver_static"]` | `(nshots, 282)` | static correction, s, not applied |
| `geometry["source_station"], ["receiver_station"]` | int `(nshots,)`, `(nshots, 282)` | station numbers |
| `geometry["record"]` | int `(nshots,)` | field record number |
| `geometry["dt"], ["nt"]` | float, int | as `dt` and `nt` |

Every entry also returns `name`, `variant`, `citation` and `license` (strings), and the
[`header`](../datasets.md#read-the-header-first).

## License and citation

- **License**: Public domain, as stated in the `Line_001.TXT` of the release.
- **Cite**: Geofizyka Toruń S.A., Poland, 2D Vibroseis Line 001, [doi:10.5281/zenodo.25550039](https://doi.org/10.5281/zenodo.25550039).
