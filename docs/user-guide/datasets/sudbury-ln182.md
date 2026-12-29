# Sudbury LN182

**Name in `sweep.datasets`:** `sudbury-ln182` · [all data sets](../datasets.md)

A 2-D land vibroseis line over the northeast lobe of the Sudbury Structure in Ontario, recorded for the Metal Earth
project and correlated with the sweep. The 500 shots published cover 3 km at the north end of the line; the receivers
stand along 17 km of it. These are field data: there is no velocity model.

[![A shot gather, and its near offsets](../../figures/datasets/sudbury-ln182.png)](../../figures/datasets/sudbury-ln182.png)

## Data header

What to know before modelling these data, as `print(d["header"])` shows it.

| | |
|---|---|
| content | Land field records, Sudbury Structure, Ontario (Metal Earth): 500 shots. No velocity model. |
| acquisition | Vibroseis, 1364 single 5 Hz geophones about 12.5 m apart, all live for every shot, offsets to 15.7 km, elevation 293-326 m. |
| processing | Correlated with the sweep, otherwise field records: ground roll is not removed. The headers hold no statics. |
| source | Vibroseis, correlated with the sweep: the wavelet is close to the zero-phase autocorrelation of the sweep, so an arrival peaks at its travel time and starts before it. No wavelet is returned. Sweep: 5-120 Hz up, linear, 28 s. |
| units | Positions and elevations in m (UTM 17N, NAD83). Amplitude unit not stated. |
| notes | The published shots cover 3 km at the north end of the line, not all of the 1500 of the survey. In a single gather the arrivals are clear to about 2 km; farther out, noise covers most receivers. The line is crooked. A receiver that a shot lacks is zero in `data` and False in `live`. |

## What is in it

| | |
|---|---|
| `data` | `(500, 6000, 1364)` @ 2 ms, 12 s |
| layout | one fixed spread, about 12.5 m between receivers; most shots 6 m apart |
| largest offset | 15.7 km |
| elevation | 293–326 m |
| download | 30 MB per shot, 15 GB in all |

Only the shots asked for are downloaded, from [Zenodo](https://doi.org/10.5281/zenodo.5654772). A few receivers are absent from
some shots: there `data` is zero, `live` is `False` and the position is NaN. In a single gather the
arrivals are clear to about 2 km from the shot; farther out, noise covers most receivers.

## Load it

```python
from sweep import datasets

d = datasets.load("sudbury-ln182", shots=[0, 250])            # 60 MB
d = datasets.load("sudbury-ln182", shots=slice(0, 500, 20))   # 25 shots, 0.8 GB
```

## Shots and receivers

`shots=` selects the gathers and the positions together, so index `i` of `data` and index `i` of `geometry` are the same shot:

```python
import numpy as np

d = datasets.load("sudbury-ln182", shots=[0, 250])
g = d["geometry"]

i = 1
gather = d["data"][i]                                  # (nt, nrec); trace j belongs to receiver j
sx, sy = g["source_x"][i], g["source_y"][i]            # shot, m
rx, ry = g["receiver_x"][i], g["receiver_y"][i]        # receivers, m
offset = np.hypot(rx - sx, ry - sy)                    # (nrec,), m
ok = g["live"][i]                                      # receivers present in this shot
```

The positions are map coordinates. For a 2-D solver, project them on a straight line, as shown for
[`poland-line-001`](poland-line-001.md#shots-and-receivers).

## All keys

| key | type | content |
|---|---|---|
| `data` | float32 `(nshots, 6000, 1364)` | gathers |
| `dt` | float | sampling interval of the data, s |
| `nt` | int | samples per trace |
| `sweep_hz` | tuple | `(5.0, 120.0)`, frequency range of the vibroseis sweep |
| `geometry["source_x"], ["source_y"], ["source_elevation"]` | `(nshots,)` | shot position, m |
| `geometry["receiver_x"], ["receiver_y"], ["receiver_elevation"]` | `(nshots, 1364)` | receiver positions, m |
| `geometry["live"]` | bool `(nshots, 1364)` | `False` where the shot lacks the receiver |
| `geometry["station"]` | int `(1364,)` | receiver station numbers |
| `geometry["record"], ["shot_point"]` | int `(nshots,)` | field record and shot point numbers |
| `geometry["dt"], ["nt"]` | float, int | as `dt` and `nt` |

Every entry also returns `name`, `variant`, `citation` and `license` (strings), and the
[`header`](../datasets.md#read-the-header-first).

## License and citation

- **License**: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Cite**: Villamizar, Pratt and Naghizadeh (2021), [doi:10.5281/zenodo.5654772](https://doi.org/10.5281/zenodo.5654772).
