# Datasets

`sweep.datasets` gives one-line access to benchmark velocity models for FWI /
LSRTM / RTM examples and smoke tests. Two flavours share a single registry:

- **Embedded demos** — tiny base85-encoded blobs (Marmousi, Overthrust-2D) that
  ship *inside the wheel*, so notebooks and quick-starts run with no downloads
  and no extra dependencies.
- **Downloadable benchmarks** — full-size public models fetched on first use
  and cached locally, each carrying its own license and citation. Every file is
  checked against the sha256 of the original before it is used.

Implementation: `src/sweep/datasets/`.

!!! warning "The SEG open-data bucket is closed"
    All download entries used to come from the SEG open-data S3 bucket
    (`open.source.geoscience`), which stopped serving anonymous downloads in
    2026. The original files of five models are re-hosted on Zenodo and are
    downloaded from there:
    Overthrust ([10.5281/zenodo.23469292](https://doi.org/10.5281/zenodo.23469292)),
    SEG/EAGE Salt ([10.5281/zenodo.23469308](https://doi.org/10.5281/zenodo.23469308)),
    Marmousi2 ([10.5281/zenodo.23469300](https://doi.org/10.5281/zenodo.23469300), used by
    `marmousi` and `marmousi2`), BP 2004
    ([10.5281/zenodo.23469290](https://doi.org/10.5281/zenodo.23469290)) and BP 2007 TTI
    ([10.5281/zenodo.23475636](https://doi.org/10.5281/zenodo.23475636)). The same files are also in
    the Hugging Face dataset
    [shaowinw/seismic-benchmark-models](https://huggingface.co/datasets/shaowinw/seismic-benchmark-models),
    which is tried when Zenodo does not answer. Each file can also be fetched by hand, e.g.
    `wget https://zenodo.org/records/23469292/files/Overthrust_3D_CD1.tar.gz`.
    `hess-vti` has no public copy: it loads only from an existing cache, or
    from the original files placed at the cache path that the error message
    names. `chevron-fwi-2014` is on Hugging Face only (folder
    `chevron_fwi_2014/`); without it, its files are extracted from the bucket's
    original archive as the Internet Archive captured it (3.8 GB). `viking` is on
    Zenodo ([10.5281/zenodo.23481108](https://doi.org/10.5281/zenodo.23481108)) and Hugging Face,
    its starting model on Hugging Face only.

## Quick start

```python
from sweep import datasets

datasets.catalog()                       # print the table below
prob = datasets.load("marmousi")         # embedded demo (offline)
vp = prob["vp"]                          # numpy float32 array
dh = prob["dh"]                          # grid spacing per axis

full = datasets.load("overthrust", "3d-acoustic")   # downloads on first call
```

`load(name, variant=None, **kwargs)` returns a `dict`. Its keys:

- **Always** — `vp` (ndarray), `dh` (per-axis spacing tuple), and the metadata
  `name`, `variant`, `citation`, `license`.
- **Download models** — also `dt`, `nt` (suggested time step / step count).
- **Multi-parameter models** — extra field arrays: `marmousi2` adds `vs`, `rho`;
  `bp-2007-tti` adds `epsilon`, `delta`, `theta`; `hess-vti` adds `epsilon`, `delta`.
- **Model-specific** — `units` (`hess-vti`, demos), `presets` (embedded demos),
  `geometry` (a sources/receivers dict on `marmousi:2d-acoustic`).

The minimum you can rely on for any model is `vp` and `dh`. The data sets
`chevron-fwi-2014` and `viking` return `vp_init` and no `vp`; `utah-forge`,
`poland-line-001` and `subridge` return neither (see below).

!!! note "`variant` is optional"
    With a single variant it is inferred (`load("bp-2004")`). A multi-variant
    name resolves to its canonical default — `load("marmousi")` and
    `load("overthrust")` return the embedded `2d-demo`. If a name has several
    variants and no default, omitting `variant` raises and lists the choices
    rather than guessing.

## Catalog

| name | kind | grid | license |
|---|---|---|---|
| `marmousi` | embedded | 281×1361 @ 12.5 m | CC-BY src (demo) |
| `overthrust` | embedded | 187×801 @ 25 m | CC-BY src (demo) |
| `marmousi` | download | 2801×13601 @ 1.25 m | **CC-BY-4.0** |
| `overthrust` | download | 187×801×801 @ 25 m | **CC-BY-4.0** |
| `seg-eage-salt` | download | 210×676×676 @ 20 m | **CC-BY-4.0** |
| `marmousi2` | download | 2801×13601 @ 1.25 m | **CC-BY-4.0** |
| `bp-2004` | download | 1911×5395 | free + attribution |
| `bp-2007-tti` | download | 1801×12596 @ 6.25 m | courtesy of BP |
| `hess-vti` | download | 1500×3617 @ ~7.62 m | Hess "AS IS" |
| `chevron-fwi-2014` | download (data) | 1600 shots; `vp_init` 1200×3820, dz 5 / dx 12.5 m | Chevron DLA |
| `viking` | download (field data) | 1001 shots; `vp_init` 320×2285 @ 12.5 m | public domain; `vp_init` **CC-BY-4.0** |
| `utah-forge` | download (field data) | land: 166 shots 2-D, 1106 shots 3-D; RMS velocity | **CC-BY-4.0** |
| `poland-line-001` | download (field data) | land: 251 shots 2-D | public domain |
| `subridge` | download (model, data) | 71×401×801, 21 elastic constants; 40 events | **CC-BY-4.0** |

Multi-parameter models return every field: `marmousi2` → `vp`/`vs`/`rho`,
`bp-2007-tti` → `vp`/`epsilon`/`delta`/`theta`, `hess-vti` → `vp`/`epsilon`/`delta`.
Every download entry was byte-verified against a real fetch (grid shape, value
range, and slice image confirmed).

## The Chevron 2014 FWI data set

`chevron-fwi-2014` is the synthetic Chevron distributed for the SEG 2014 FWI
workshop: pressure shot gathers computed in a 2-D isotropic elastic marine
model, with free-surface multiples. Chevron never released that model, so the
entry returns what was distributed instead of `vp`:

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

```python
d = datasets.load("chevron-fwi-2014")                       # 3.8 GB download, 4.1 GB of gathers
d = datasets.load("chevron-fwi-2014", shots=slice(0, 1600, 100))   # 16 shots
d = datasets.load("chevron-fwi-2014", fields=("vp_init", "wavelet"))  # 19 MB, no gathers
```

`fields` picks any of `vp_init`, `data`, `wavelet`, `well_log` (default all);
the 3.8 GB file is fetched only when `data` is asked for. `shots` (0-based
indices: int, sequence or slice) selects the gathers and the geometry. Each
gather's trace headers are checked against this geometry when it is read.
The entry takes no `downsample`.

## The Viking Graben field data

`viking` is Mobil AVO Viking Graben Line 12, a 2-D marine streamer line from the
North Sea released for a 1994 SEG workshop. These are field records, so there
is no true model; the entry returns:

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

```python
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

## Land field data: Utah FORGE and Poland Line 001

Two vibroseis surveys, correlated with the sweep. Neither has a true model or a
starting model: build one before inverting (from the first arrivals, or from the
FORGE RMS velocity). Ground roll is strong in both.

| | `utah-forge` (`2d-land-data`) | `utah-forge`, `"3d-land-data"` | `poland-line-001` |
|---|---|---|---|
| `data` | `(166, 4001, 161)` @ 1 ms | `(1106, 4001, 1741)` @ 1 ms | `(251, 1501, 282)` @ 2 ms |
| layout | two fixed spreads, 25 m channels | one fixed spread | rolling split spread, 25 m channels, 50 m shots |
| largest offset | 3.95 km | about 6 km | 3.5 km |
| elevation | 1513–2045 m | 1580–1801 m | 41–73 m |
| download | 0.4 GB | 26 MB per shot | 0.4 GB |

```python
d = datasets.load("utah-forge")                                    # the 2-D lines
d = datasets.load("utah-forge", "3d-land-data", shots=[0, 500])    # 3-D: shots= is required
d = datasets.load("poland-line-001", shots=slice(0, 251, 10))
g = d["geometry"]
offset = np.hypot(g["receiver_x"] - g["source_x"][:, None], g["receiver_y"] - g["source_y"][:, None])
```

`geometry` holds the surveyed positions in metres (`source_x`, `source_y`,
`source_elevation`: `(nshots,)`; `receiver_*`: `(nshots, nrec)`), `dt` and `nt`.
The lines are not straight, so project them on a line for a 2-D solver.

- **FORGE** gathers are sorted by `line` and `station` (`record` is the field
  record number). In the 2-D set, lines 30100 and 30200 are the two
  spreads. Channels that were dead in a shot are zero, `False` in `live`, and have NaN positions.
  `vrms` is the RMS velocity of the 3-D survey: `vrms` `(17, 22, 201)` over `inline`,
  `crossline` and two-way `time`, with `x` and `y`; `fields=("data",)` skips it, and
  `fields=("vrms",)` loads only it. Only the shots asked for are fetched from the
  archives. The 3-D set loads from Python only: `sweep-datasets download` cannot
  pass `shots=`. The 3-D archives use a compression (Deflate64) that Python cannot
  read: the `unzip` program must be installed. The 2-D data carry 60 Hz mains noise.
- **Poland** also returns `source_static` and `receiver_static` (seconds, from the
  SPS files, not applied), the station numbers, and the `sweep_hz` range. Many
  shots are offset sideways from the line, by up to 214 m, so use the
  positions rather than the station numbers. The archive comes from
  Zenodo ([10.5281/zenodo.25550039](https://doi.org/10.5281/zenodo.25550039)), else from
  Hugging Face (folder `poland_line_001/`), else from the owner's server.

## SubRidge

`subridge` is a synthetic for global-scale anisotropic imaging: a mid-ocean ridge
between two subduction zones, 80° × 40° and 660 km deep, with SPECFEM3D_GLOBE seismograms.

```python
m = datasets.load("subridge")                       # 1 GB download, 2 GB in memory
m = datasets.load("subridge", resolution="low")     # 14 MB
d = datasets.load("subridge", "3d-global-data", events=33, stations=["10142"], components="Z")
```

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

## Downsampling

Every model download loader takes `downsample` — a single int (all axes) or a
per-axis list/tuple. Multi-field models decimate all fields by the same factor.

`load(...)` returns a `dict`; read the array from `["vp"]` (and `["vs"]` /
`["rho"]` / ... for multi-parameter models) and the grid spacing from `["dh"]`:

```python
prob = datasets.load("bp-2004")     # native
vp = prob["vp"]                     # ndarray, shape (1911, 5395)
dh = prob["dh"]                     # (6.25, 12.5) = (dz, dx) in metres
```

!!! note "`dh` is scaled with `downsample`"
    Decimating by a factor makes each remaining cell span that many original
    cells, so `dh` is **multiplied by the same per-axis factor**. The physical
    extent (`dh × n_cells`) is preserved — the model just gets coarser, not
    smaller.

```python
datasets.load("bp-2004")["dh"]                       # (6.25, 12.5)
datasets.load("bp-2004", downsample=2)["dh"]         # (12.5, 25.0)   ← ×2 both axes
datasets.load("bp-2004", downsample=(2, 4))["dh"]    # (12.5, 50.0)   ← dz×2, dx×4
datasets.load("bp-2004", downsample=(2, 4))["vp"].shape        # (956, 1349)
datasets.load("seg-eage-salt", downsample=[3, 1, 1])["dh"]     # (60.0, 20.0, 20.0)  ← depth only (axes nz, ny, nx)
```

## Cache and dependencies

Downloads are cached under `$SWEEP_DATASETS_CACHE` →
`$XDG_CACHE_HOME/sweep-datasets` → `~/.cache/sweep-datasets`. A cached model is
reused on the next `load` (no re-download), after its file is checked against
the sha256 again; a file that no longer matches is downloaded again. Caches
written by earlier versions of sweep are reused the same way.

If no source serves a file, `load` raises `OSError` with every URL it tried and
the cache path the file belongs at: put the original file there (it must match
the sha256 in the message) and call `load` again.

Parsing (SEG-Y and raw grids) is **numpy-only** — no extra parser dependency.
Downloading needs an HTTP client, and the HDF5 copy that `overthrust:3d-acoustic`
falls back to, when no source serves the SEG/EAGE CD, is read with h5py:

```bash
pip install sweep-solver[datasets]     # adds requests + tqdm for downloads, h5py for the Overthrust 3-D fallback
```

Embedded demos need nothing beyond numpy.

## CLI

```bash
sweep datasets list                       # the catalog table (or: sweep-datasets list)
sweep datasets list marmousi              # one family
sweep datasets info bp-2004               # one entry's full metadata
sweep datasets download overthrust 3d-acoustic         # pre-fetch, report shape
sweep datasets download bp-2004 --downsample 2 4       # per-axis downsample
sweep datasets where                      # print the cache directory
```

`download` prints the error and exits with status 1, without a traceback, when
no source serves a file or an optional dependency is missing.

## Back-compatible helpers

The original embedded-model API is preserved, so existing notebooks keep
working unchanged:

```python
from sweep.datasets import load_marmousi, MARMOUSI_DH

vp = load_marmousi("vp_true")        # bare ndarray; presets: {vp,vs,rho}_{true,smooth,linear}
vs = load_marmousi("vs_smooth")
print(MARMOUSI_DH)                   # 12.5
```

## Licensing

Each entry prints its citation and license on first load, and carries a
`redistributable` flag: `True` for the CC-BY-4.0 models, whose files anyone may
re-host with attribution. The BP 2004 and BP 2007 terms ("AS IS", free download
with attribution) allow passing the files on only together with their original
documentation and terms, which the project's Zenodo records and the Hugging Face
copy include; loading these models prints a note saying so. `hess-vti` is not
re-hosted. The Chevron Data License Agreement of `chevron-fwi-2014` has the
same conditions and asks that publications using the data acknowledge Chevron;
its Hugging Face folder carries the agreement and the original README. The
`viking` data are in the public domain (cite Keys and Foster, 1998); its
starting model is CC-BY-4.0. `utah-forge` and `subridge` are CC-BY-4.0, and
`poland-line-001` is in the public domain; FORGE and SubRidge load from their
publishers, Poland from the project's Zenodo record.

!!! warning "Intentionally not bundled"
    - **Sigsbee2A/2B** — gated behind a signed Data Release Agreement; original
      host is dead.
    - **SEAM Phase I** — license ambiguous across sources (CC-BY vs
      CC-BY-NC-SA) and no verifiable direct URL.
    - **OpenFWI** — datasets are CC BY-NC-SA 4.0 (non-commercial), incompatible
      with a permissive package; use the upstream `openfwi-lanl` tooling.
    - **Sleipner 4D** — its license allows sharing but not selling the data, and
      the host serves it only after the license is accepted; stacked volumes, no
      shot gathers.
    - **Volve** — Equinor's own license (not to be resold), served only after
      registration.

## Registering your own model

```python
from sweep.datasets import Entry, register

def _load_foo():
    return {"vp": my_array, "dh": (10.0, 10.0), "dt": 0.001, "nt": 2000}

register(Entry(
    name="foo", variant="2d-acoustic", loader=_load_foo,
    description="...", citation="...", license="...",
    kind="download", redistributable=False, tags=["2d", "acoustic"],
))
```

See also [CLI](cli.md) and the [Quick Start](../getting-started/quickstart.md).
