"""Field data under open licenses, and the SubRidge global synthetic.

None has a true model on a solver grid, so the entries return data, geometry and
whatever velocity information the publisher provides, and no ``vp``. All files
come from their publishers, except that Poland Line 001 comes from the project's
Zenodo record, else its Hugging Face copy, else its owner's server. FORGE,
Sudbury and SubRidge are archives of 2-119 GB and Romanche a file of 45 GB, of which only
the members or shots asked for are fetched (:mod:`sweep.datasets._remote_zip`).

* ``utah-forge``: CC-BY-4.0, doi:10.15121/1452746. Correlated vibroseis gathers,
  one little-endian SEG-Y file (IEEE float, 4001 samples @ 1 ms) per shot; the
  auxiliary traces come first, dead channels have trace code 2 and no position.
* ``poland-line-001``: public domain (its Line_001.TXT), Geofizyka Torun,
  doi:10.5281/zenodo.25550039. One SEG-Y file (IBM float, 1501 samples @ 2 ms),
  two auxiliary traces ahead of the 282 channels of each shot; positions only in the SPS/RPS/XPS files.
* ``kentland``: CC-BY-4.0, doi:10.5281/zenodo.14212172. One SEG-Y file (IEEE float, 1500 samples @ 2 ms) of
  1298 correlated gathers of 240 or 216 channels; a channel without a surveyed position has zeros there.
* ``sudbury-ln182``: CC-BY-4.0, doi:10.5281/zenodo.5654772. Three zip archives with one SEG-Y file (IBM float,
  6000 samples @ 2 ms) per correlated gather; two of the three spreads lack one receiver.
* ``romanche``: CC-BY-4.0, doi:10.5281/zenodo.20110219. One SEG-Y file (IBM float, 3201 samples @ 8 ms) of 3568
  gathers of 964 channels, demultipled.
* ``subridge``: CC-BY-4.0, doi:10.5281/zenodo.16634304. Text grids of 21 elastic
  constants, and SPECFEM3D_GLOBE seismograms as SAC files.
"""

from __future__ import annotations

import base64
import os
import re
import struct
import tarfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from sweep.datasets import _cache, _formats
from sweep.datasets._benchmarks import _HF, _ZENODO, _select_shots
from sweep.datasets._remote_zip import RemoteZip, fetch_blocks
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


# ========================================================= Sudbury LN182
_SUDBURY = "sudbury_ln182"
_SUDBURY_URL = "https://zenodo.org/records/5654772/files/"
_SUDBURY_ZIPS = {  # name: (size, start of the central directory, its sha256)
    "LN182-1.zip": (5265247024, 5265228817, "e43df6332e94407fc8fc0fe7f38d4cee7f91c687906fd734ae018d8751b43687"),
    "LN182-2.zip": (4496491212, 4496475891, "f60e0258c59d9820710c2de9a878b001f2e4ce12ede2a1a9e1ad63aefdea8af8"),
    "LN182-3.zip": (5122491398, 5122473746, "f4b99fb54f619d0594cc0a4d91349731a198f807963521dd177a6193a2215344"),
}
_SUDBURY_NT, _SUDBURY_DT = 6000, 0.002
_SUDBURY_STATIONS, _SUDBURY_NREC = (1001, 2372), 1364  # first and last station of the full spread
_SUDBURY_NO_RECEIVER = (1006, 1330, 1489, 1490, 1522, 1578, 1625, 1639)


def _read_sudbury(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """``(ntrace, nt)`` amplitudes and the header words of one correlated gather."""
    raw = np.fromfile(path, dtype=np.uint8)
    dt, ns, fmt = (struct.unpack(">h", raw[o:o + 2].tobytes())[0] for o in (3216, 3220, 3224))
    if (dt, ns, fmt) != (2000, _SUDBURY_NT, 1) or (raw.size - 3600) % (240 + 4 * _SUDBURY_NT):
        raise ValueError(f"{path.name}: format {fmt}, {ns} samples at {dt} us, {raw.size} bytes; expected IBM float "
                         f"traces of {_SUDBURY_NT} samples at 2000 us")
    raw = raw[3600:].reshape(-1, 240 + 4 * _SUDBURY_NT)
    if not (_words(raw, 68, ">i2") == -10).all() or not (_words(raw, 70, ">i2") == -10).all():
        raise ValueError(f"{path.name}: coordinates not in decimetres")
    at = {k: _words(raw, o, ">i4") / 10.0 for k, o in
          (("receiver_x", 80), ("receiver_y", 84), ("receiver_elevation", 40),
           ("source_x", 72), ("source_y", 76), ("source_elevation", 44))}
    at.update(record=_words(raw, 8, ">i4"), shot_point=_words(raw, 16, ">i4"), station=_words(raw, 200, ">i2"))
    return _formats._segy_decode(np.ascontiguousarray(raw[:, 240:]), 1, _SUDBURY_NT), at


def _load_sudbury(*, shots=None) -> dict[str, Any]:
    """``shots``: 0-based indices (int, sequence or slice) into the 500 gathers, in the order recorded; required."""
    if shots is None:
        raise ValueError("pass shots=... in Python, e.g. datasets.load('sudbury-ln182', shots=[0, 250]) (0-based, "
                         "30 MB each); all 500 gathers, shots=slice(None), are a 15 GB download")
    table = []
    for name, (size, start, sha) in _SUDBURY_ZIPS.items():
        z = RemoteZip(_SUDBURY_URL + name, _cache.cache_path(_SUDBURY, name), size=size, directory_start=start,
                      directory_sha256=sha)
        table += [(int(Path(m).stem), z, m) for m in z.members if m.endswith(".sgy")]
    table.sort(key=lambda s: s[0])
    picked = [table[i] for i in _select_shots(len(table), shots)]
    paths = {}
    for z in dict.fromkeys(s[1] for s in picked):
        names = list(dict.fromkeys(s[2] for s in picked if s[1] is z))
        paths.update(zip(names, z.fetch(names, _cache.cache_path(_SUDBURY, "gathers"))))
    gathers = [_read_sudbury(paths[m]) for _, _, m in picked]
    # Two of the three spreads lack one receiver: put every gather on the stations of the full spread.
    full = np.setdiff1d(np.arange(_SUDBURY_STATIONS[0], _SUDBURY_STATIONS[1] + 1), _SUDBURY_NO_RECEIVER)
    n = len(picked)
    data = np.zeros((n, _SUDBURY_NT, _SUDBURY_NREC), dtype=np.float32)
    geom: dict[str, Any] = {k: np.full((n, _SUDBURY_NREC), np.nan) for k in
                            ("receiver_x", "receiver_y", "receiver_elevation")}
    live = np.zeros((n, _SUDBURY_NREC), dtype=bool)
    for k, ((record, _, m), (d, at)) in enumerate(zip(picked, gathers)):
        col = np.searchsorted(full, at["station"])
        if not (at["record"] == record).all() or not np.array_equal(full[np.minimum(col, len(full) - 1)], at["station"]):
            raise ValueError(f"{m}: unexpected record or station numbers")
        data[k][:, col] = d.T
        live[k, col] = True
        for key in ("receiver_x", "receiver_y", "receiver_elevation"):
            geom[key][k, col] = at[key]
    for key in ("source_x", "source_y", "source_elevation"):
        geom[key] = np.array([at[key][0] for _, at in gathers])
    geom.update(live=live, station=full.copy(), record=np.array([s[0] for s in picked], dtype=int),
                shot_point=np.array([at["shot_point"][0] for _, at in gathers], dtype=int),
                dt=_SUDBURY_DT, nt=_SUDBURY_NT)
    return {"data": data, "geometry": geom, "dt": _SUDBURY_DT, "nt": _SUDBURY_NT, "sweep_hz": (5.0, 120.0)}


# ============================================================== Kentland
_KENTLAND = "kentland"
_KENTLAND_FILE = ("Correlated_Stacked_Shot_Gathers_Kentland.sgy", "8c84d264889d682b58ed189199aa9f2519cbc0c5e7822f84137879680f1901ab")
_KENTLAND_URL = "https://zenodo.org/records/14212172/files/" + _KENTLAND_FILE[0]
_KENTLAND_NTRACE, _KENTLAND_NREC, _KENTLAND_NT, _KENTLAND_DT = 310176, 240, 1500, 0.002


def _load_kentland(*, shots=None) -> dict[str, Any]:
    """``shots``: 0-based indices (int, sequence or slice) into the 1298 gathers; default all."""
    name, sha = _KENTLAND_FILE
    path = _cache.download(_KENTLAND_URL, _cache.cache_path(_KENTLAND, name), sha256=sha)
    tb = 240 + 4 * _KENTLAND_NT
    with open(path, "rb") as f:
        head = f.read(3600)
    dt, ns, fmt = (struct.unpack_from(">h", head, o)[0] for o in (3216, 3220, 3224))
    if (dt, ns, fmt) != (2000, _KENTLAND_NT, 5) or path.stat().st_size != 3600 + _KENTLAND_NTRACE * tb:
        raise ValueError(f"{name}: format {fmt}, {ns} samples at {dt} us, {path.stat().st_size} bytes; expected "
                         f"{_KENTLAND_NTRACE} IEEE float traces of {_KENTLAND_NT} samples at 2000 us")
    raw = np.memmap(path, dtype=np.uint8, mode="r", offset=3600, shape=(_KENTLAND_NTRACE, tb))
    record = _words(raw, 8, ">i4")
    first = np.r_[0, np.flatnonzero(np.diff(record)) + 1, _KENTLAND_NTRACE]  # a gather has 240 channels or fewer
    idx = _select_shots(len(first) - 1, shots)
    n = len(idx)
    data = np.zeros((n, _KENTLAND_NT, _KENTLAND_NREC), dtype=np.float32)
    live = np.zeros((n, _KENTLAND_NREC), dtype=bool)
    rec = {k: np.full((n, _KENTLAND_NREC), np.nan) for k in ("receiver_x", "receiver_y", "receiver_elevation")}
    src = {k: np.empty(n) for k in ("source_x", "source_y", "source_elevation")}
    station = np.empty(n, dtype=int)
    for k, i in enumerate(idx):
        blk = np.array(raw[first[i]:first[i + 1]])
        m = len(blk)
        if not np.array_equal(_words(blk, 12, ">i4"), np.arange(1, m + 1)) or not (_words(blk, 70, ">i2") == -100).all():
            raise ValueError(f"{name}: unexpected channel numbers or coordinate scalar in gather {i}")
        ok = _words(blk, 80, ">i4") != 0  # a receiver without a surveyed position has zeros
        data[k, :, :m] = np.where(ok, np.ascontiguousarray(blk[:, 240:]).view(">f4").astype(np.float32).T, 0.0)
        live[k, :m] = ok
        for key, o in (("receiver_x", 80), ("receiver_y", 84), ("receiver_elevation", 40)):
            rec[key][k, :m] = np.where(ok, _words(blk, o, ">i4") / 100.0, np.nan)
        for key, o in (("source_x", 72), ("source_y", 76), ("source_elevation", 44)):
            src[key][k] = _words(blk[:1], o, ">i4")[0] / 100.0
        station[k] = int(_words(blk[:1], 16, ">i4")[0])
    del raw
    return {"data": data, "dt": _KENTLAND_DT, "nt": _KENTLAND_NT,
            "geometry": {**src, **rec, "live": live, "record": record[first[:-1][idx]].astype(int),
                         "source_station": station, "dt": _KENTLAND_DT, "nt": _KENTLAND_NT}}


# ============================================================== Romanche
_ROMANCHE = "romanche"
_ROMANCHE_FILE = "P3501_01_DEMULTIPLE_SEGY_SD_018_1004"
_ROMANCHE_URL = "https://zenodo.org/records/20110219/files/" + _ROMANCHE_FILE
_ROMANCHE_NSHOT, _ROMANCHE_NREC, _ROMANCHE_NT, _ROMANCHE_DT = 3568, 964, 3201, 0.008


def _load_romanche(*, shots=None) -> dict[str, Any]:
    """``shots``: 0-based indices (int, sequence or slice) into the 3568 gathers; required."""
    if shots is None:
        raise ValueError("pass shots=... in Python, e.g. datasets.load('romanche', shots=[0, 1000]) (0-based, "
                         "13 MB each); all 3568 gathers, shots=slice(None), are a 45 GB download "
                         "and 44 GB in memory")
    from sweep.datasets._romanche_crc import CRC32

    idx = [int(i) for i in _select_shots(_ROMANCHE_NSHOT, shots)]
    tb = 240 + 4 * _ROMANCHE_NT
    length = _ROMANCHE_NREC * tb
    records = fetch_blocks(_ROMANCHE_URL, _cache.cache_path(_ROMANCHE, _ROMANCHE_FILE),
                           _cache.cache_path(_ROMANCHE, "shots"), idx, size=3600 + _ROMANCHE_NSHOT * length,
                           start=3600, length=length, crc32=np.frombuffer(base64.b85decode(CRC32), "<u4"))
    data = np.empty((len(idx), _ROMANCHE_NT, _ROMANCHE_NREC), dtype=np.float32)
    head = np.empty((len(idx), _ROMANCHE_NREC, 240), dtype=np.uint8)
    for k, body in enumerate(records):
        raw = np.frombuffer(body, dtype=np.uint8).reshape(_ROMANCHE_NREC, tb)
        head[k] = raw[:, :240]
        data[k] = _formats._segy_decode(np.ascontiguousarray(raw[:, 240:]), 1, _ROMANCHE_NT).T
    word = lambda o: _words(head, o, ">i4")  # noqa: E731
    return {"data": data, "dt": _ROMANCHE_DT, "nt": _ROMANCHE_NT,
            "geometry": {"source_x": word(72)[:, 0] / 100.0, "source_y": word(76)[:, 0] / 100.0,
                         "receiver_x": word(80) / 100.0, "receiver_y": word(84) / 100.0,
                         "source_depth": 15.0, "receiver_depth": 30.0, "water_depth": word(60)[:, 0] / 10.0,
                         "shot_point": word(16)[:, 0].astype(int), "dt": _ROMANCHE_DT, "nt": _ROMANCHE_NT}}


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
    register(Entry(
        name="kentland", variant="2d-land-data", loader=_load_kentland,
        description="Kentland impact structure (Indiana) vibroseis field data: 1298 correlated shots x 240 channels x 3 s, "
                    "4 m channels, offsets to 1.2 km, with positions and elevations. No velocity model.",
        citation="Robitaille & Schmitt (2024), Seismic Reflection Data from the Kentland Impact Structure, Indiana, "
                 "DOI 10.5281/zenodo.14212172",
        license="CC-BY-4.0", redistributable=True, tags=["2d", "land", "field", "data"]))
    register(Entry(
        name="sudbury-ln182", variant="2d-land-data", loader=_load_sudbury,
        description="Sudbury LN182 vibroseis field data (Ontario): 500 correlated shots x 1364 channels x 12 s, 5-120 Hz "
                    "sweep, offsets to 15.7 km, with positions and elevations. No velocity model. Pass shots=...",
        citation="Villamizar, Pratt & Naghizadeh (2021), Seismic reflection profile LN182, Sudbury Structure, "
                 "DOI 10.5281/zenodo.5654772",
        license="CC-BY-4.0", redistributable=True, tags=["2d", "land", "field", "data"]))
    register(Entry(
        name="romanche", variant="2d-marine-data", loader=_load_romanche,
        description="Romanche transform fault, equatorial Atlantic: 3568 marine shots x 964 channels x 25.6 s, offsets "
                    "0.24-12.1 km, demultipled and zero-phase, with positions. No velocity model. Pass shots=...",
        citation="Guo & Singh (2026), Romanche Oceanic Transform Fault multi-channel seismic data, "
                 "DOI 10.5281/zenodo.20110219",
        license="CC-BY-4.0", redistributable=True, tags=["2d", "marine", "field", "data"]))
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
