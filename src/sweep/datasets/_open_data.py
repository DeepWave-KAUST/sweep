"""Land field data (Utah FORGE, Poland Line 001) and the SubRidge global synthetic.

None has a true model on a solver grid, so the entries return data, geometry and
whatever velocity information the publisher provides, and no ``vp``. All files
come from their publishers, except that Poland Line 001 comes from the project's
Zenodo record, else its Hugging Face copy, else its owner's server. FORGE and
SubRidge are archives of 2-119 GB, of which only the members asked for are
fetched (:mod:`sweep.datasets._remote_zip`).

* ``utah-forge``: CC-BY-4.0, doi:10.15121/1452746. Correlated vibroseis gathers,
  one little-endian SEG-Y file (IEEE float, 4001 samples @ 1 ms) per shot; the
  auxiliary traces come first, dead channels have trace code 2 and no position.
* ``poland-line-001``: public domain (its Line_001.TXT), Geofizyka Torun,
  doi:10.5281/zenodo.25550039. One SEG-Y file (IBM float, 1501 samples @ 2 ms),
  two auxiliary traces ahead of the 282 channels of each shot; positions only in the SPS/RPS/XPS files.
* ``subridge``: CC-BY-4.0, doi:10.5281/zenodo.16634304. Text grids of 21 elastic
  constants, and SPECFEM3D_GLOBE seismograms as SAC files.
"""

from __future__ import annotations

import os
import re
import struct
import tarfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from sweep.datasets import _cache, _formats
from sweep.datasets._benchmarks import _HF, _ZENODO, _select_shots
from sweep.datasets._remote_zip import RemoteZip
from sweep.datasets.registry import Entry, register


def _check_fields(fields, allowed) -> None:
    unknown = sorted(set(fields) - set(allowed))
    if unknown:
        raise ValueError(f"unknown fields {unknown}; choose from {list(allowed)}")


def _words(headers: np.ndarray, offset: int, dtype: str) -> np.ndarray:
    """One header word of every trace, as float64."""
    n = np.dtype(dtype).itemsize
    return np.ascontiguousarray(headers[..., offset:offset + n]).view(dtype)[..., 0].astype(np.float64)


# ============================================================ Utah FORGE
_FORGE = "utah_forge"
_FORGE_URL = "https://gdr.openei.org/files/1015/"
_FORGE_ZIPS = {  # name: (size, start of the central directory, its sha256)
    "2D_seismic_data.zip": (2061992412, 2061950407, "7945424451d1fb0c8a7acd8226aa127a394f0353cca8286f5a9a5d0bad677c80"),
    "1-300c.zip": (7670361113, 7670331347, "9b155755f5dc06924514e3e3cbc32a403d54e36ae02aa4f450f1318951903ad2"),
    "301-600c.zip": (7696166504, 7696136526, "94a1fa2e5536745bbbe7a37cd893e720bfd4a481dec0481bdce0cfbbfbb974e0"),
    "601-900c.zip": (7756969110, 7756938916, "f5001122a139acf09f91082c472594acc7aa39609ca7607740ddc64be31fd37e"),
    "901-1122c.zip": (5740518003, 5740496003, "4d16f272249a8d44fdc1381ebb7491f1956f81c569edddbe9cb1891099f5019c"),
    "Velocity.zip": (652901, 652703, "ce0ab7c820f1e33f5b1bc9a83d13c4102535f363b2d8d1b569912298756d1090"),
}
_FORGE_NT, _FORGE_DT = 4001, 0.001
_FORGE_SETS = {  # variant: (archives, member pattern, traces per file, channels)
    "2d-land-data": (("2D_seismic_data.zip",),
                     r"2D/Correlated_Shot_Gathers/(?P<record>\d+)_\d+_(?P<line>\d+)_(?P<station>\d+)_[^/]*\.sgy", 167, 161),
    "3d-land-data": (("1-300c.zip", "301-600c.zip", "601-900c.zip", "901-1122c.zip"),
                     r"\d+_(?P<record>\d+)_(?P<line>\d+)_(?P<station>\d+)_[^/]*\.sgy", 1747, 1741),
}
_FORGE_FIELDS = ("data", "vrms")


def _forge_zip(name: str) -> RemoteZip:
    size, start, sha = _FORGE_ZIPS[name]
    return RemoteZip(_FORGE_URL + name, _cache.cache_path(_FORGE, name), size=size, directory_start=start,
                     directory_sha256=sha)


def _forge_shots(variant: str) -> list[tuple[int, int, int, RemoteZip, str]]:
    """``(line, station, record, archive, member)`` of every correlated gather, by line and station."""
    names, pattern, _, _ = _FORGE_SETS[variant]
    out = []
    for z in map(_forge_zip, names):
        for m in z.members:
            hit = re.fullmatch(pattern, m)
            if hit:
                out.append((int(hit["line"]), int(hit["station"]), int(hit["record"]), z, m))
    return sorted(out, key=lambda s: s[:3])


def _read_forge(path: Path, ntrace: int, nrec: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    raw = np.fromfile(path, dtype=np.uint8)
    dt, ns, fmt = (struct.unpack("<h", raw[o:o + 2].tobytes())[0] for o in (3216, 3220, 3224))
    if (dt, ns, fmt) != (1000, _FORGE_NT, 5) or raw.size != 3600 + ntrace * (240 + 4 * _FORGE_NT):
        raise ValueError(f"{path.name}: format {fmt}, {ns} samples at {dt} us, {raw.size} bytes; expected {ntrace} "
                         f"little-endian IEEE float traces of {_FORGE_NT} samples at 1000 us")
    raw = raw[3600:].reshape(ntrace, -1)
    code = _words(raw, 28, "<i2")
    raw, code = raw[(code == 1) | (code == 2)], code[(code == 1) | (code == 2)]
    if len(raw) != nrec or not (_words(raw, 68, "<i2") == -10).all() or not (_words(raw, 70, "<i2") == -10).all():
        raise ValueError(f"{path.name}: {len(raw)} channels (expected {nrec}), or coordinates not in decimetres")
    live = code == 1
    at = {k: _words(raw, o, "<i4") / 10.0 for k, o in
          (("source_x", 72), ("source_y", 76), ("source_elevation", 44),
           ("receiver_x", 80), ("receiver_y", 84), ("receiver_elevation", 40))}
    geom = {k: v[np.argmax(live)] for k, v in at.items() if k.startswith("source")}
    geom.update({k: np.where(live, v, np.nan) for k, v in at.items() if k.startswith("receiver")}, live=live)
    data = np.ascontiguousarray(raw[:, 240:]).view("<f4").astype(np.float32)
    return data, geom


def _forge_vrms() -> dict[str, np.ndarray]:
    name = "Velocity/Forge3D_velo5D_float_01312018.txt"
    path, = _forge_zip("Velocity.zip").fetch([name], _cache.cache_path(_FORGE, "Velocity"))
    t = np.loadtxt(path, skiprows=1)
    il, xl, time = (np.unique(t[:, c]) for c in (0, 1, 5))
    if len(np.unique(t[:, [0, 1, 5]], axis=0)) != len(il) * len(xl) * len(time) or len(t) != len(il) * len(xl) * len(time):
        raise ValueError(f"{path.name}: not a complete inline x crossline x time grid")
    t = t[np.lexsort((t[:, 5], t[:, 1], t[:, 0]))].reshape(len(il), len(xl), len(time), -1)
    return {"vrms": t[..., 6].astype(np.float32), "time": time / 1000.0, "x": t[:, :, 0, 3], "y": t[:, :, 0, 4],
            "inline": il.astype(int), "crossline": xl.astype(int)}


def _load_forge(variant: str, fields: Sequence[str], shots) -> dict[str, Any]:
    _check_fields(fields, _FORGE_FIELDS)
    out: dict[str, Any] = {"dt": _FORGE_DT, "nt": _FORGE_NT}
    if "data" in fields:
        _, _, ntrace, nrec = _FORGE_SETS[variant]
        table = _forge_shots(variant)
        picked = [table[i] for i in _select_shots(len(table), shots)]
        folder, paths = _cache.cache_path(_FORGE, variant), {}
        for z in dict.fromkeys(s[3] for s in picked):
            names = list(dict.fromkeys(s[4] for s in picked if s[3] is z))
            paths.update(zip(names, z.fetch(names, folder)))
        data = np.empty((len(picked), _FORGE_NT, nrec), dtype=np.float32)
        geoms = []
        for k, s in enumerate(picked):
            d, g = _read_forge(paths[s[4]], ntrace, nrec)
            data[k] = d.T
            geoms.append(g)
        out["data"] = data
        out["geometry"] = {
            **({k: np.array([g[k] for g in geoms]) for k in geoms[0]} if geoms else {}),
            **{k: np.array([s[c] for s in picked], dtype=int) for c, k in enumerate(("line", "station", "record"))},
            "dt": _FORGE_DT, "nt": _FORGE_NT}
    if "vrms" in fields:
        out["vrms"] = _forge_vrms()
    return out


def _load_forge_2d(*, fields: Sequence[str] = _FORGE_FIELDS, shots=None) -> dict[str, Any]:
    """``shots``: 0-based indices (int, sequence or slice) into the 166 gathers; default all."""
    return _load_forge("2d-land-data", fields, shots)


def _load_forge_3d(*, fields: Sequence[str] = _FORGE_FIELDS, shots=None) -> dict[str, Any]:
    """``shots``: 0-based indices (int, sequence or slice) into the 1106 gathers; required for ``data``."""
    if shots is None and "data" in fields:
        raise ValueError("pass shots=... in Python, e.g. datasets.load('utah-forge', '3d-land-data', shots=[0, 500]) "
                         "(0-based, 26 MB each); all 1106 gathers, shots=slice(None), are a 29 GB download "
                         "and 31 GB in memory")
    return _load_forge("3d-land-data", fields, shots)


# ======================================================= Poland Line 001
_POLAND = "poland_line_001"
_POLAND_TGZ = ("2D_Land_vibro_data_2ms.tgz", "bc7036f0fe690337c2c1ad23fbf71a801105a234b07db1b6ce0361123651e8f9")
_POLAND_URLS = (_ZENODO + "25550039/files/2D_Land_vibro_data_2ms.tgz",
                _HF + "poland_line_001/2D_Land_vibro_data_2ms.tgz",
                "https://ftps.geofizyka.pl/main.html?download&weblink=973286ef2a219064126f69fd6b8f77c6"
                "&realfilename=2D_Land_vibro_data_2ms.tgz",)
_POLAND_SHA256 = {
    "Line_001.sgy": "c7618b674f07a42a07f8600cbfb5a26caba0aae04078654760aa52d67ee4af87",
    "Line_001.SPS": "6444721f4d2ab25eb005f829e131a57cc5e3fb65f5a2e5adb8eb884811d85da1",
    "Line_001.RPS": "d2d5e93e57b6c105f5b5cc092a439c91d666fe063d773519ad5af5b49508f984",
    "Line_001.XPS": "1d23f9eedae5291a7d8863cd31a42ab5545b40e671e0ca58866acee41460c4cd",
    "Line_001.TXT": "30e611bcef0fdd8b2f1d747b195b74dbb1a3a30cd5c41163b8f24a8233475a94",
}
_POLAND_NSHOT, _POLAND_NREC, _POLAND_NAUX, _POLAND_NT, _POLAND_DT = 251, 282, 2, 1501, 0.002


def _poland_files() -> dict[str, Path]:
    paths = {n: _cache.cache_path(_POLAND, n) for n in _POLAND_SHA256}
    if all(p.exists() and _cache.checksum_error(p, sha256=_POLAND_SHA256[n]) is None for n, p in paths.items()):
        return paths
    name, sha = _POLAND_TGZ
    tgz = _cache.download(_POLAND_URLS, _cache.cache_path(_POLAND, name), sha256=sha)
    done = set()
    with tarfile.open(tgz, "r:gz") as tf:
        for m in tf:
            base = m.name.rsplit("/", 1)[-1]
            if not m.isfile() or base not in paths:
                continue
            tmp = paths[base].with_name(f"{base}.{os.getpid()}.part")
            with tf.extractfile(m) as fin, open(tmp, "wb") as fout:
                for chunk in iter(lambda: fin.read(1 << 22), b""):
                    fout.write(chunk)
            bad = _cache.checksum_error(tmp, sha256=_POLAND_SHA256[base])
            if bad is not None:
                tmp.unlink()
                raise OSError(f"{base} in {name} does not match: {bad}")
            os.replace(tmp, paths[base])
            done.add(base)
    if done != set(paths):
        raise OSError(f"{name} lacks {sorted(set(paths) - done)}")
    tgz.unlink(missing_ok=True)  # every member is cached and verified
    return paths


def _sps_points(path: Path, kind: str) -> dict[int, tuple[float, ...]]:
    """``station -> (static s, easting m, northing m, elevation m)`` of an SPS source or receiver file."""
    return {int(r[17:25]): (float(r[28:32]) / 1000.0, float(r[46:55]), float(r[55:65]), float(r[65:71]))
            for r in path.read_text().splitlines() if r.startswith(kind)}


def _load_poland(*, shots=None) -> dict[str, Any]:
    """``shots``: 0-based shot indices (int, sequence or slice) of the gathers and geometry; default all 251."""
    files = _poland_files()
    src, rec = _sps_points(files["Line_001.SPS"], "S"), _sps_points(files["Line_001.RPS"], "R")
    # relation file: "X1 <record>1V<line> <source station>1 <channels><line> <first station> <last station>1"
    rel = [r.split() for r in files["Line_001.XPS"].read_text().splitlines() if r.startswith("X")]
    rel = [(int(v[1].split("V")[0]) // 10, int(v[2]) // 10, int(v[5]), int(v[6]) // 10) for v in rel]
    idx = _select_shots(_POLAND_NSHOT, shots)
    ntrace, tb = _POLAND_NAUX + _POLAND_NREC, 240 + 4 * _POLAND_NT
    segy = files["Line_001.sgy"]
    with open(segy, "rb") as f:
        head = f.read(3600)
    dt, ns, fmt = (struct.unpack_from(">h", head, o)[0] for o in (3216, 3220, 3224))
    if (dt, ns, fmt) != (round(_POLAND_DT * 1e6), _POLAND_NT, 1) or len(rel) != _POLAND_NSHOT \
            or segy.stat().st_size != 3600 + _POLAND_NSHOT * ntrace * tb:
        raise ValueError(f"{segy.name}: format {fmt}, {ns} samples at {dt} us, {segy.stat().st_size} bytes, "
                         f"{len(rel)} relation records; expected {_POLAND_NSHOT} shots of IBM float traces")
    raw = np.memmap(segy, dtype=np.uint8, mode="r", offset=3600, shape=(_POLAND_NSHOT, ntrace, tb))
    data = np.empty((len(idx), _POLAND_NT, _POLAND_NREC), dtype=np.float32)
    s, r, stations = [], [], []
    for k, i in enumerate(idx):
        record, station, first, last = rel[i]
        blk = np.array(raw[i])
        if not (_words(blk, 8, ">i4") == record).all() or last - first + 1 != _POLAND_NREC or not np.array_equal(
                _words(blk, 12, ">i4")[_POLAND_NAUX:], np.arange(1, _POLAND_NREC + 1)):
            raise ValueError(f"{segy.name}: trace headers of shot {i} do not match the relation file")
        data[k] = _formats._segy_decode(np.ascontiguousarray(blk[_POLAND_NAUX:, 240:]), 1, _POLAND_NT).T
        s.append(src[station])
        r.append([rec[j] for j in range(first, last + 1)])
        stations.append((record, station, first))
    del raw
    s = np.array(s, dtype=np.float64).reshape(-1, 4)
    r = np.array(r, dtype=np.float64).reshape(-1, _POLAND_NREC, 4)
    stations = np.array(stations, dtype=int).reshape(-1, 3)
    geom: dict[str, Any] = {"record": stations[:, 0], "source_station": stations[:, 1],
                            "receiver_station": stations[:, 2:] + np.arange(_POLAND_NREC),
                            "dt": _POLAND_DT, "nt": _POLAND_NT}
    for c, key in enumerate(("static", "x", "y", "elevation")):
        geom[f"source_{key}"], geom[f"receiver_{key}"] = s[:, c], r[..., c]
    return {"data": data, "geometry": geom, "dt": _POLAND_DT, "nt": _POLAND_NT, "sweep_hz": (8.0, 95.0)}


# =============================================================== SubRidge
_SUBRIDGE = "subridge"
_SUBRIDGE_URL = "https://zenodo.org/records/16634304/files/SubRidge.zip"
_SUBRIDGE_ZIP = (118867275584, 118824000240, "d9d453fcb7a52dc36061b465275e49e03b68dc9bf2d44c66390298e279bba6b2")
_SUBRIDGE_GRIDS = {  # resolution: (member, longitudes, (nz, nlat, nlon)); the low grid's own longitudes are -40..40
    "full": ("SubRidge/drex_model.xyz", (40.0, 120.0), (71, 401, 801)),
    "low": ("SubRidge/matlab_scripts/drex_model_lowres.xyz", (-40.0, 40.0), (67, 51, 101)),
}
_SUBRIDGE_NT, _SUBRIDGE_DT, _SUBRIDGE_T0 = 213100, 0.0169057, -0.1268


def _subridge_zip() -> RemoteZip:
    size, start, sha = _SUBRIDGE_ZIP
    return RemoteZip(_SUBRIDGE_URL, _cache.cache_path(_SUBRIDGE, "SubRidge.zip"), size=size, directory_start=start,
                     directory_sha256=sha)


def _read_drex(path: Path, lon: tuple[float, float], shape: tuple[int, int, int]) -> np.ndarray:
    """``(nz, nlat, nlon, 22)`` float32 rows (rho, then C11, C12, ... C66 in GPa) in file order."""
    nz, nlat, nlon = shape
    with open(path, "rb") as f:
        head = [f.readline().split() for _ in range(9)]
        axes = [np.array(head[k], dtype=np.float64) for k in (3, 5, 7)]
        want = (np.radians(np.linspace(*lon, nlon)), np.radians(np.linspace(70, 110, nlat)), np.linspace(660e3, 0, nz))
        if [int(v) for v in head[1]] != [nlon, nlat, nz] or any(
                a.shape != w.shape or abs(a - w).max() > 6e-4 * (1 if k < 2 else 10) for k, (a, w) in enumerate(zip(axes, want))):
            raise ValueError(f"{path.name}: the axes are not the documented grid")
        out = np.empty((nz, nlat * nlon, 22), dtype=np.float32)
        for k in range(nz):  # one depth at a time: the full grid is 6 GB of text
            rows = b"".join(f.readline() for _ in range(nlat * nlon))
            out[k] = np.array(rows.split(), dtype=np.float32).reshape(-1, 22)
    return out.reshape(nz, nlat, nlon, 22)


def _load_subridge_model(*, resolution: str = "full") -> dict[str, Any]:
    """``resolution``: ``"full"`` (0.1 deg, 1 GB download) or ``"low"`` (0.8 deg, 14 MB; not a decimation of it)."""
    if resolution not in _SUBRIDGE_GRIDS:
        raise ValueError(f"unknown resolution {resolution!r}; choose from {list(_SUBRIDGE_GRIDS)}")
    member, lon, shape = _SUBRIDGE_GRIDS[resolution]
    path, = _subridge_zip().fetch([member], _cache.cache_path(_SUBRIDGE, "model"))
    parsed = path.with_suffix(".npy")
    if parsed.exists() and parsed.stat().st_mtime >= path.stat().st_mtime:
        rows = np.load(parsed, mmap_mode="r")
    else:
        rows = _read_drex(path, lon, shape)
        tmp = parsed.with_name(f"{parsed.stem}.{os.getpid()}.part.npy")
        np.save(tmp, rows)
        os.replace(tmp, parsed)
    rows = rows[::-1, ::-1]  # the file runs from 660 km up and from 20 N to 20 S
    c = np.empty((21, *shape), dtype=np.float32)
    for k in range(21):
        np.multiply(rows[..., k + 1], 1e9, out=c[k], casting="unsafe")
    return {"c": c, "rho": np.array(rows[..., 0]), "depth": np.linspace(0, 660e3, shape[0]),
            "lat": np.linspace(-20, 20, shape[1]), "lon": np.linspace(*lon, shape[2]),
            "c_names": [f"C{i}{j}" for i in range(1, 7) for j in range(i, 7)]}


def _load_subridge_data(*, events=None, stations=None, components: str = "ZRT") -> dict[str, Any]:
    """``events``: CMTSOLUTION numbers (required); ``stations``: names (default all 1302); ``components`` of Z, R, T."""
    if not components or set(components) - set("ZRT"):
        raise ValueError(f"components={components!r}: choose from Z, R and T")
    z = _subridge_zip()
    known = sorted(int(m.rsplit("_", 1)[1]) for m in z.members if m.startswith("SubRidge/source_files/CMTSOLUTION_"))
    if events is None:
        raise ValueError("pass events=... in Python, e.g. datasets.load('subridge', '3d-global-data', events=33, "
                         "stations=['10142']); one event with all 1302 stations is a 3 GB download. "
                         f"Events: {known}")
    events = [int(e) for e in np.atleast_1d(np.asarray(events))]
    folder = _cache.cache_path(_SUBRIDGE, "tables")
    unknown = sorted(set(events) - set(known))
    if unknown:
        raise ValueError(f"unknown events {unknown}; choose from {known}")
    path, *cmts = z.fetch(["SubRidge/STATIONS"] + [f"SubRidge/source_files/CMTSOLUTION_{e}" for e in events], folder)
    table = {v[0]: (float(v[2]), float(v[3])) for v in map(str.split, path.read_text().splitlines()) if v}
    names = list(table) if stations is None else [str(s) for s in np.atleast_1d(np.asarray(stations))]
    unknown = sorted(set(names) - set(table))
    if unknown:
        raise ValueError(f"unknown stations {unknown[:5]}; names run from {min(table, key=int)} to {max(table, key=int)}")
    data = np.empty((len(events), _SUBRIDGE_NT, len(names), len(components)), dtype=np.float32)
    for k, e in enumerate(events):
        base = f"SubRidge/SEIS/CMTSOLUTION_{e}/"
        files = z.fetch([f"{base}GLOBE.{n}.BX{c}.sem.sac" for n in names for c in components],
                        _cache.cache_path(_SUBRIDGE, f"CMTSOLUTION_{e}"))
        for q, p in enumerate(files):
            data[k, :, q // len(components), q % len(components)] = _read_sac(p)
    cmt = [dict(re.findall(r"^\s*([\w ]+?):\s*(\S+)", p.read_text(), re.M)) for p in cmts]
    get = lambda key: np.array([float(c[key]) for c in cmt])  # noqa: E731
    sta = np.array([table[n] for n in names]).reshape(-1, 2)
    return {"data": data, "dt": _SUBRIDGE_DT, "nt": _SUBRIDGE_NT, "t0": _SUBRIDGE_T0, "components": tuple(components),
            "geometry": {"event": np.array(events), "source_lat": get("latitude"), "source_lon": get("longitude"),
                         "source_depth": get("depth") * 1000.0, "half_duration": get("half duration"),
                         "moment_tensor": np.stack([get(m) for m in ("Mrr", "Mtt", "Mpp", "Mrt", "Mrp", "Mtp")], 1) * 1e-7,
                         "station": np.array(names), "receiver_lat": sta[:, 0], "receiver_lon": sta[:, 1],
                         "dt": _SUBRIDGE_DT, "nt": _SUBRIDGE_NT}}


def _read_sac(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    (dt,), (t0,), (n,), (version,) = (struct.unpack_from(f, raw, o) for f, o in
                                      (("<f", 0), ("<f", 20), ("<i", 316), ("<i", 304)))
    if version != 6 or n != _SUBRIDGE_NT or abs(dt - _SUBRIDGE_DT) > 1e-6 or abs(t0 - _SUBRIDGE_T0) > 1e-3 \
            or len(raw) != 632 + 4 * n:
        raise ValueError(f"{path.name}: SAC version {version}, {n} samples at {dt} s from {t0} s")
    return np.frombuffer(raw, dtype="<f4", offset=632)


# ============================================================ registration
def _register_all() -> None:
    forge = dict(citation="Miller (2018), Utah FORGE: 2D and 3D Seismic Data, Geothermal Data Repository, "
                          "DOI 10.15121/1452746", license="CC-BY-4.0", redistributable=True)
    register(Entry(
        name="utah-forge", variant="2d-land-data", loader=_load_forge_2d, default=True,
        description="Utah FORGE 2-D vibroseis field data: 166 correlated shots x 161 channels x 4 s on two receiver "
                    "spreads, with positions and elevations, and the RMS velocity of the 3-D survey. No true model.",
        tags=["2d", "land", "field", "data"], **forge))
    register(Entry(
        name="utah-forge", variant="3d-land-data", loader=_load_forge_3d,
        description="Utah FORGE 3-D vibroseis field data: 1106 correlated shots x 1741 channels x 4 s, with positions "
                    "and elevations, and the RMS velocity (17x22 lines). No true model. Pass shots=...",
        tags=["3d", "land", "field", "data"], **forge))
    register(Entry(
        name="poland-line-001", variant="2d-land-data", loader=_load_poland,
        description="Poland 2-D Vibroseis Line 001 field data: 251 correlated shots x 282 channels x 3 s, 8-95 Hz "
                    "sweep, surveyed positions, elevations and statics. No true model.",
        citation="Geofizyka Torun S.A., Poland, 2D Vibroseis Line 001, doi:10.5281/zenodo.25550039",
        license="Public domain (stated in the release's Line_001.TXT).",
        redistributable=True, tags=["2d", "land", "field", "data"]))
    subridge = dict(citation="SubRidge, DOI 10.5281/zenodo.16634304; Rappisi et al. (2024), GJI 237(1), 217-234",
                    license="CC-BY-4.0", redistributable=True)
    register(Entry(
        name="subridge", variant="3d-global-model", loader=_load_subridge_model, default=True,
        description="SubRidge subduction-to-ridge synthetic model: density and 21 elastic constants on a "
                    "longitude-latitude-depth grid (801x401x71), 0-660 km.",
        tags=["3d", "global", "anisotropic"], **subridge))
    register(Entry(
        name="subridge", variant="3d-global-data", loader=_load_subridge_data,
        description="SubRidge SPECFEM3D_GLOBE seismograms: 40 events x 1302 stations x Z/R/T, 1 h, periods above "
                    "about 10 s. Pass events=...",
        tags=["3d", "global", "data"], **subridge))


_register_all()
