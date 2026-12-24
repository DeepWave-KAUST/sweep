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
    Zenodo ([10.5281/zenodo.23481108](https://doi.org/10.5281/zenodo.23481108)) and Hugging Face.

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
  `name`, `variant`, `citation`, `license`, `header`.
- **Download models** — also `dt`, `nt` (suggested time step / step count).
- **Multi-parameter models** — extra field arrays: `marmousi2` adds `vs`, `rho`;
  `bp-2007-tti` adds `epsilon`, `delta`, `theta`; `hess-vti` adds `epsilon`, `delta`.
- **Model-specific** — `units` (`hess-vti`, demos), `presets` (embedded demos: the names
  that `load(..., preset="vp_smooth")` accepts),
  `geometry` (a sources/receivers dict on `marmousi:2d-acoustic`).

The minimum you can rely on for any model is `vp` and `dh`. The data set
`chevron-fwi-2014` returns `vp_init` and no `vp`; `viking`, `romanche`, `utah-forge`,
`poland-line-001`, `sudbury-ln182`, `kentland` and `subridge` return neither (see their pages).

!!! note "`variant` is optional"
    With a single variant it is inferred (`load("bp-2004")`). A multi-variant
    name resolves to its canonical default — `load("marmousi")` and
    `load("overthrust")` return the embedded `2d-demo`. If a name has several
    variants and no default, omitting `variant` raises and lists the choices
    rather than guessing.

### Read the header first

Like the text header of a SEG-Y file, `header` says what the data are, how they were processed and what the
wavelet holds:

```python
d = datasets.load("viking", shots=[0])
print(d["header"])                          # every card
d["header"]["processing"]                   # one card
print(datasets.info("viking").header)       # the same, without a download
```

`processing` tells, for example, whether the records still hold their surface multiples and ghosts, which decides
how to model them. The first `load` of field or synthetic records prints that card. On the command line:
`sweep datasets info viking`. The page of each data set shows the same text under **Data header**.

### See what a data set contains

`load` returns a plain `dict`, so list its keys, types and shapes with:

```python
d = datasets.load("marmousi2")
for key, value in d.items():
    print(key, type(value).__name__, getattr(value, "shape", value))
```

`geometry`, `well_log` and `vrms` are dicts themselves: list them the same way. To see the keys without
downloading, open the page of the data set in the [catalog](#catalog) and go to **All keys**.

### Positions of the shots and receivers

The data sets keep the positions in the nested dict `geometry`. `shots=` selects the gathers and the positions together, so
the same index gives a gather and its positions:

```python
d = datasets.load("viking", shots=[0, 500])
g = d["geometry"]
gather = d["data"][1]              # (nt, nrec) of shot 500; trace j belongs to receiver j
sx = g["source_x"][1]              # position of the shot, m
rx = g["receiver_x"][1]            # positions of its receivers, m
```

The page of each data set shows how to turn these positions into the grid indices of a propagator.

## Catalog

Each name links to a page that says what the data set contains, how to load it and how to cite it.

| name | kind | grid | license |
|---|---|---|---|
| [`marmousi`](datasets/marmousi.md) | embedded | 281×1361 @ 12.5 m | CC-BY src (demo) |
| [`overthrust`](datasets/overthrust.md) | embedded | 187×801 @ 25 m | CC-BY src (demo) |
| [`marmousi`](datasets/marmousi.md) | download | 2801×13601 @ 1.25 m | **CC-BY-4.0** |
| [`overthrust`](datasets/overthrust.md) | download | 187×801×801 @ 25 m | **CC-BY-4.0** |
| [`seg-eage-salt`](datasets/seg-eage-salt.md) | download | 210×676×676 @ 20 m | **CC-BY-4.0** |
| [`marmousi2`](datasets/marmousi2.md) | download | 2801×13601 @ 1.25 m | **CC-BY-4.0** |
| [`bp-2004`](datasets/bp-2004.md) | download | 1911×5395 | free + attribution |
| [`bp-2007-tti`](datasets/bp-2007-tti.md) | download | 1801×12596 @ 6.25 m | courtesy of BP |
| [`hess-vti`](datasets/hess-vti.md) | download | 1500×3617 @ ~7.62 m | Hess "AS IS" |
| [`chevron-fwi-2014`](datasets/chevron-fwi-2014.md) | download (data) | 1600 shots; `vp_init` 1200×3820, dz 5 / dx 12.5 m | Chevron DLA |
| [`viking`](datasets/viking.md) | download (field data) | marine: 1001 shots 2-D | public domain |
| [`romanche`](datasets/romanche.md) | download (field data) | marine, offsets to 12 km: 3568 shots 2-D, multiples removed | **CC-BY-4.0** |
| [`utah-forge`](datasets/utah-forge.md) | download (field data) | land: 166 shots 2-D, 1106 shots 3-D; RMS velocity | **CC-BY-4.0** |
| [`poland-line-001`](datasets/poland-line-001.md) | download (field data) | land: 251 shots 2-D | public domain |
| [`sudbury-ln182`](datasets/sudbury-ln182.md) | download (field data) | land: 500 shots 2-D | **CC-BY-4.0** |
| [`kentland`](datasets/kentland.md) | download (field data) | land: 1298 shots 2-D | **CC-BY-4.0** |
| [`subridge`](datasets/subridge.md) | download (model, data) | 71×401×801, 21 elastic constants; 40 events | **CC-BY-4.0** |

Multi-parameter models return every field: `marmousi2` → `vp`/`vs`/`rho`,
`bp-2007-tti` → `vp`/`epsilon`/`delta`/`theta`, `hess-vti` → `vp`/`epsilon`/`delta`.
Every download entry was byte-verified against a real fetch (grid shape, value
range, and slice image confirmed).

### Gallery

Drawn from the loaded arrays, thinned for display; click a card to open the page of the data set. Each trace of a gather is
scaled by its RMS amplitude. `hess-vti` has no figure, because it has no public copy to
draw from.

<div class="grid cards" markdown>

-   [![marmousi](../figures/datasets/marmousi.png){ loading=lazy }](datasets/marmousi.md)

    **[`marmousi`](datasets/marmousi.md)**

    P velocity of the elastic Marmousi model, 17 km × 3.5 km. The embedded demo is the same model at 12.5 m.

    <small>AGL, University of Houston (Martin et al., 2006), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).</small>

-   [![marmousi2](../figures/datasets/marmousi2.png){ loading=lazy }](datasets/marmousi2.md)

    **[`marmousi2`](datasets/marmousi2.md)**

    S velocity and density of the same model; `vp` is the figure of `marmousi`.

    <small>AGL, University of Houston (Martin et al., 2006), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).</small>

-   [![overthrust](../figures/datasets/overthrust.png){ loading=lazy }](datasets/overthrust.md)

    **[`overthrust`](datasets/overthrust.md)**

    3-D onshore thrust belt, 20 km × 20 km × 4.7 km. The embedded demo is a 2-D section.

    <small>SEG/EAGE (Aminzadeh et al., 1997), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).</small>

-   [![seg-eage-salt](../figures/datasets/seg-eage-salt.png){ loading=lazy }](datasets/seg-eage-salt.md)

    **[`seg-eage-salt`](datasets/seg-eage-salt.md)**

    3-D salt body in sediments, 13.5 km × 13.5 km × 4.2 km.

    <small>SEG/EAGE (Aminzadeh et al., 1997), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).</small>

-   [![bp-2004](../figures/datasets/bp-2004.png){ loading=lazy }](datasets/bp-2004.md)

    **[`bp-2004`](datasets/bp-2004.md)**

    P velocity with complex salt bodies, 67 km × 12 km.

    <small>Provided courtesy of BP and Frederic Billette (Billette and Brandsberg-Dahl, 2005).</small>

-   [![bp-2007-tti](../figures/datasets/bp-2007-tti.png){ loading=lazy }](datasets/bp-2007-tti.md)

    **[`bp-2007-tti`](datasets/bp-2007-tti.md)**

    P velocity and tilt of a TTI model, 79 km × 11 km; `epsilon` and `delta` are not shown.

    <small>Created by Hemang Shah and provided courtesy of BP Exploration Operation Company Limited.</small>

-   [![chevron-fwi-2014](../figures/datasets/chevron-fwi-2014.png){ loading=lazy }](datasets/chevron-fwi-2014.md)

    **[`chevron-fwi-2014`](datasets/chevron-fwi-2014.md)**

    Starting model and one synthetic marine gather. The true model was never released.

    <small>Data courtesy of Chevron.</small>

-   [![viking](../figures/datasets/viking.png){ loading=lazy }](datasets/viking.md)

    **[`viking`](datasets/viking.md)**

    Marine field gathers from the North Sea.

    <small>Data: Mobil (Keys and Foster, 1998), public domain.</small>

-   [![romanche](../figures/datasets/romanche.png){ loading=lazy }](datasets/romanche.md)

    **[`romanche`](datasets/romanche.md)**

    Two marine gathers from the equatorial Atlantic, offsets to 12 km.

    <small>Guo and Singh (2026), [doi:10.5281/zenodo.20110219](https://doi.org/10.5281/zenodo.20110219), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).</small>

-   [![utah-forge](../figures/datasets/utah-forge.png){ loading=lazy }](datasets/utah-forge.md)

    **[`utah-forge`](datasets/utah-forge.md)**

    One 2-D land gather, and a section of the RMS velocity of the 3-D survey.

    <small>Miller (2018), [doi:10.15121/1452746](https://doi.org/10.15121/1452746), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).</small>

-   [![poland-line-001](../figures/datasets/poland-line-001.png){ loading=lazy }](datasets/poland-line-001.md)

    **[`poland-line-001`](datasets/poland-line-001.md)**

    One land gather, and the surveyed shot and receiver positions.

    <small>Geofizyka Toruń, public domain.</small>

-   [![sudbury-ln182](../figures/datasets/sudbury-ln182.png){ loading=lazy }](datasets/sudbury-ln182.md)

    **[`sudbury-ln182`](datasets/sudbury-ln182.md)**

    One land gather from Ontario, and its near offsets.

    <small>Villamizar et al. (2021), [doi:10.5281/zenodo.5654772](https://doi.org/10.5281/zenodo.5654772), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).</small>

-   [![kentland](../figures/datasets/kentland.png){ loading=lazy }](datasets/kentland.md)

    **[`kentland`](datasets/kentland.md)**

    Two land gathers from an impact structure in Indiana.

    <small>Robitaille and Schmitt (2024), [doi:10.5281/zenodo.14212172](https://doi.org/10.5281/zenodo.14212172), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).</small>

-   [![subridge](../figures/datasets/subridge.png){ loading=lazy }](datasets/subridge.md)

    **[`subridge`](datasets/subridge.md)**

    Elastic constant C11 of the `full` grid, in a section and at 198 km depth.

    <small>Rappisi et al. (2024), [doi:10.5281/zenodo.16634304](https://doi.org/10.5281/zenodo.16634304), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).</small>

</div>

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
`viking` data are in the public domain (cite Keys and Foster, 1998). `romanche`, `utah-forge`,
`sudbury-ln182`, `kentland` and `subridge` are CC-BY-4.0, and
`poland-line-001` is in the public domain. Poland loads from the project's Zenodo
record, the others from their publishers.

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
