# Kentland

**Name in `sweep.datasets`:** `kentland` · [all data sets](../datasets.md)

A 2-D land vibroseis line over the Kentland impact structure in Indiana, recorded in 2021 with closely spaced shots and
channels, and correlated with the sweep. These are field data: there is no velocity model.

[![Two shot gathers](../../figures/datasets/kentland.png)](../../figures/datasets/kentland.png)

## Data header

What to know before modelling these data, as `print(d["header"])` shows it.

| | |
|---|---|
| content | Land field records, Kentland impact structure, Indiana: 1298 shots of a 4.5 km line. No velocity model. |
| acquisition | Vibroseis, 240 channels (216 for 56 shots) at about 4 m, single 14 Hz geophones, shots about 8.5 m apart, offsets to 1.2 km, elevation 213-237 m. |
| processing | Correlated with a synthetic sweep, and the sweeps of each station stacked; otherwise field records: ground roll is not removed. |
| source | Vibroseis, correlated with the sweep: the wavelet is close to the zero-phase autocorrelation of the sweep, so an arrival peaks at its travel time and starts before it. No wavelet is returned. Sweep: 12-150 Hz up, linear, 15 s; 12-120 Hz for the first layout. |
| units | Positions and elevations in m (UTM 16N, NAD83). Amplitude unit not stated. |
| notes | The release mentions coherent noise of the vibrator near 70 Hz. A channel without a trace or a surveyed position is zero in `data` and False in `live`. |

## What is in it

| | |
|---|---|
| `data` | `(1298, 1500, 240)` @ 2 ms, 3 s |
| layout | north-south line, 4 m channels, shots about 8.5 m apart over 4.5 km |
| largest offset | 1.2 km |
| elevation | 213–237 m |
| download | 1.9 GB |

The file comes from [Zenodo](https://doi.org/10.5281/zenodo.14212172). 56 shots have 216 channels instead of 240, and 2496 traces
have no surveyed receiver position: there `data` is zero, `live` is `False` and the position is NaN.

## Load it

```python
from sweep import datasets

d = datasets.load("kentland", shots=slice(0, 1298, 50))      # 26 shots; the first call downloads the file
```

## Shots and receivers

`shots=` selects the gathers and the positions together, so index `i` of `data` and index `i` of `geometry` are the same shot:

```python
import numpy as np

d = datasets.load("kentland", shots=[50, 600])
g = d["geometry"]

i = 1
gather = d["data"][i]                                  # (nt, nrec); trace j belongs to receiver j
sx, sy = g["source_x"][i], g["source_y"][i]            # shot, m
rx, ry = g["receiver_x"][i], g["receiver_y"][i]        # receivers, m
offset = np.hypot(rx - sx, ry - sy)                    # (nrec,), m
ok = g["live"][i]                                      # channels with a trace and a position
```

The positions are map coordinates. For a 2-D solver, project them on a straight line, as shown for
[`poland-line-001`](poland-line-001.md#shots-and-receivers).

## All keys

| key | type | content |
|---|---|---|
| `data` | float32 `(nshots, 1500, 240)` | gathers |
| `dt` | float | sampling interval of the data, s |
| `nt` | int | samples per trace |
| `geometry["source_x"], ["source_y"], ["source_elevation"]` | `(nshots,)` | shot position, m |
| `geometry["receiver_x"], ["receiver_y"], ["receiver_elevation"]` | `(nshots, 240)` | receiver positions, m |
| `geometry["live"]` | bool `(nshots, 240)` | `False` for a channel without a trace or a position |
| `geometry["record"], ["source_station"]` | int `(nshots,)` | record and station numbers |
| `geometry["dt"], ["nt"]` | float, int | as `dt` and `nt` |

Every entry also returns `name`, `variant`, `citation` and `license` (strings), and the
[`header`](../datasets.md#read-the-header-first).

## License and citation

- **License**: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Cite**: Robitaille and Schmitt (2024), [doi:10.5281/zenodo.14212172](https://doi.org/10.5281/zenodo.14212172).
