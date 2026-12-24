# SubRidge

**Name in `sweep.datasets`:** `subridge` · [all data sets](../datasets.md)

`subridge` is a synthetic for global-scale anisotropic imaging: a mid-ocean ridge
between two subduction zones, 80° × 40° and 660 km deep, with SPECFEM3D_GLOBE seismograms.

[![C11 in a section and a depth slice](../../figures/datasets/subridge.png)](../../figures/datasets/subridge.png)

[![C33, C44, density and a record section](../../figures/datasets/subridge-fields.png)](../../figures/datasets/subridge-fields.png)

The seismograms in the figure are low-passed at 20 s.

## Data header

What to know before modelling these data, as `print(d["header"])` shows it.

**`3d-global-model`**

| | |
|---|---|
| content | Synthetic: a mid-ocean ridge between two subduction zones, 80 x 40 degrees, 0-660 km deep. 21 elastic constants and density; no vp. |
| units | Elastic constants in Pa, rho in kg/m3, depth in m, latitude and longitude in degrees. |
| notes | `resolution="low"` is not a decimation of the full model, and has other longitudes. |

**`3d-global-data`**

| | |
|---|---|
| content | Synthetic: a mid-ocean ridge between two subduction zones, 80 x 40 degrees, 0-660 km deep. Records of 40 events at 1302 stations, one hour, components Z, R, T. |
| processing | None: records as computed with SPECFEM3D_GLOBE. |
| source | Moment tensors, in `geometry`. |
| units | Depth in m, latitude and longitude in degrees, moment tensor in N m. Record unit not stated here: see the publisher's page. |
| notes | Low-pass above about 10 s period: shorter periods are numerical noise. |

## What is in it

| key | content |
|---|---|
| `c`, `c_names` | `(21, ndepth, nlat, nlon)` elastic constants C11, C12, … C66 in Pa |
| `rho` | `(ndepth, nlat, nlon)` density in kg/m³ |
| `depth`, `lat`, `lon` | axes, increasing; metres and degrees |

The grids are `full` (71×401×801, 0.1°) and `low` (67×51×101, 0.8°). **`low` is not a decimation of
`full`**: the two differ at mid-mantle depths, and `low` is on
longitudes −40…40° where `full`, the events and the stations use 40…120°. `low` has 306 shallow nodes of
zero density, `full` has none.
There is no `vp`: the model is anisotropic, on a spherical grid.

`"3d-global-data"` returns `data` `(nevents, 213100, nstations, ncomponents)` at
0.0169057 s from `t0` = −0.1268 s, about an hour. `events` is required, so it
loads from Python only (`sweep-datasets download` cannot pass it); one
event with all 1302 stations is 3 GB. `geometry` has the source and station
positions and `moment_tensor` (N·m; rr, tt, pp, rt, rp, tp). Low-pass the
seismograms above about 10 s period before use: shorter periods are numerical noise.
The first call reads the 43 MB index of the archive.

## Load it

```python
from sweep import datasets

m = datasets.load("subridge")                       # 1 GB download, 2 GB in memory
m = datasets.load("subridge", resolution="low")     # 14 MB
d = datasets.load("subridge", "3d-global-data", events=33, stations=["10142"], components="Z")
```

## Shots and receivers

In `3d-global-data`, index `i` of `data` is an event and index `j` a station:

```python
import numpy as np

g = d["geometry"]
trace = d["data"][0, :, 0, 0]                            # event 0, station 0, component 0
event = g["source_lat"][0], g["source_lon"][0], g["source_depth"][0]    # degrees, degrees, m
station = g["receiver_lat"][0], g["receiver_lon"][0]     # degrees
time = d["t0"] + d["dt"] * np.arange(d["nt"])            # s
```

## All keys

`3d-global-model`:

| key | type | content |
|---|---|---|
| `c` | float32 `(21, ndepth, nlat, nlon)` | elastic constants, Pa |
| `c_names` | list | names of the 21 constants, in order |
| `rho` | float32 `(ndepth, nlat, nlon)` | density, kg/m³ |
| `depth` | `(ndepth,)` | m |
| `lat` | `(nlat,)` | degrees |
| `lon` | `(nlon,)` | degrees |

`3d-global-data`:

| key | type | content |
|---|---|---|
| `data` | float32 `(nevents, 213100, nstations, ncomponents)` | seismograms |
| `dt` | float | sampling interval of the data, s |
| `nt` | int | samples per trace |
| `t0` | float | time of the first sample, s |
| `components` | tuple | components, in order |
| `geometry["event"]` | int `(nevents,)` | event numbers |
| `geometry["source_lat"], ["source_lon"], ["source_depth"]` | `(nevents,)` | degrees, degrees, m |
| `geometry["half_duration"]` | `(nevents,)` | s |
| `geometry["moment_tensor"]` | `(nevents, 6)` | rr, tt, pp, rt, rp, tp, in N·m |
| `geometry["station"]` | str `(nstations,)` | station names |
| `geometry["receiver_lat"], ["receiver_lon"]` | `(nstations,)` | degrees |
| `geometry["dt"], ["nt"]` | float, int | as `dt` and `nt` |

Every entry also returns `name`, `variant`, `citation` and `license` (strings), and the
[`header`](../datasets.md#read-the-header-first).

## License and citation

- **License**: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The files come from the publisher.
- **Cite**: SubRidge, [doi:10.5281/zenodo.16634304](https://doi.org/10.5281/zenodo.16634304); Rappisi et al. (2024), GJI 237(1), 217–234.
