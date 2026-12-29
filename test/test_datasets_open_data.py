"""The field data sets and SubRidge in sweep.datasets: byte-range reads of remote
zip archives and the ``utah-forge``, ``poland-line-001`` and ``subridge`` loaders.

Offline against a fake ``requests`` that serves byte ranges, except the
``network`` tests (``SWEEP_TEST_NETWORK=1``), which read the real archives.
"""

import base64
import hashlib
import io
import os
import shutil
import struct
import subprocess
import sys
import tarfile
import types
import zipfile
import zlib

import numpy as np
import pytest

from sweep import datasets
from sweep.datasets import _open_data, _romanche_crc
from sweep.datasets._remote_zip import RemoteZip

network = pytest.mark.skipif(
    os.environ.get("SWEEP_TEST_NETWORK", "").lower() not in ("1", "true", "yes", "on"),
    reason="network test: set SWEEP_TEST_NETWORK=1",
)


# ------------------------------------------------------------------ fakes
class _Response:
    def __init__(self, status, body):
        self.status_code, self._body, self.headers = status, body, {"Content-Length": str(len(body))}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def close(self):
        pass

    def raise_for_status(self):
        if self.status_code >= 400:
            raise OSError(f"{self.status_code} Client Error")

    def iter_content(self, chunk_size):
        for i in range(0, len(self._body), 1000):  # not aligned with anything the reader asks for
            yield self._body[i:i + 1000]


class _Bar:
    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def update(self, n):
        pass


@pytest.fixture
def net(monkeypatch, tmp_path):
    """``net.files[url] = body``, served whole or by range; ``net.log`` lists ``(url, start, stop)``."""
    monkeypatch.setenv("SWEEP_DATASETS_CACHE", str(tmp_path / "cache"))
    state = types.SimpleNamespace(files={}, log=[], ranges=True, cut=[])

    def get(url, stream=False, timeout=None, headers=None):
        if url not in state.files:
            return _Response(404, b"Not Found")
        body = state.files[url]
        span = (headers or {}).get("Range")
        if span is None or not state.ranges:
            state.log.append((url, 0, len(body)))
            return _Response(200, body)
        a, b = map(int, span.removeprefix("bytes=").split("-"))
        state.log.append((url, a, b + 1))
        part = body[a:b + 1]
        return _Response(206, part[:state.cut.pop(0)] if state.cut else part)

    for name, attr in (("requests", {"get": get}), ("tqdm.auto", {"tqdm": _Bar})):
        mod = types.ModuleType(name)
        vars(mod).update(attr)
        monkeypatch.setitem(sys.modules, name, mod)
    tqdm = types.ModuleType("tqdm")
    tqdm.auto = sys.modules["tqdm.auto"]
    monkeypatch.setitem(sys.modules, "tqdm", tqdm)
    return state


def _zip(files, compression=zipfile.ZIP_DEFLATED):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression) as z:
        for name, body in files.items():
            z.writestr(name, body)
    return buf.getvalue()


def _pin(body):
    start = zipfile.ZipFile(io.BytesIO(body)).start_dir
    return len(body), start, hashlib.sha256(body[start:]).hexdigest()


def _remote(body, tmp_path, url="https://a/x.zip"):
    size, start, sha = _pin(body)
    return RemoteZip(url, tmp_path / "x.zip", size=size, directory_start=start, directory_sha256=sha)


FILES = {"d/a.bin": b"alpha" * 900, "d/b.bin": bytes(range(256)) * 20, "d/c.bin": b"", "d/e.bin": b"omega" * 700}


# ------------------------------------------------------------- RemoteZip
@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_remote_zip_reads_only_the_members_asked_for(net, tmp_path, monkeypatch, compression):
    monkeypatch.setattr("sweep.datasets._remote_zip._GAP", 1)
    body = net.files["https://a/x.zip"] = _zip(FILES, compression)
    z = _remote(body, tmp_path)
    paths = z.fetch(["d/e.bin", "d/a.bin"], tmp_path / "out")
    assert [p.read_bytes() for p in paths] == [FILES["d/e.bin"], FILES["d/a.bin"]]
    at = {i.filename: i.header_offset for i in zipfile.ZipFile(io.BytesIO(body)).infolist()}
    start = _pin(body)[1]
    assert net.log == [("https://a/x.zip", start, len(body)), ("https://a/x.zip", at["d/a.bin"], at["d/b.bin"]),
                       ("https://a/x.zip", at["d/e.bin"], start)]
    _remote(body, tmp_path).fetch(["d/a.bin"], tmp_path / "out")
    assert len(net.log) == 3  # directory and member both come from the cache


def test_remote_zip_joins_neighbouring_members_into_one_request(net, tmp_path):
    body = net.files["https://a/x.zip"] = _zip(FILES)
    paths = _remote(body, tmp_path).fetch(["d/a.bin", "d/c.bin", "d/e.bin"], tmp_path / "out")
    assert [p.read_bytes() for p in paths] == [FILES["d/a.bin"], b"", FILES["d/e.bin"]]
    assert len(net.log) == 2


def test_remote_zip_resumes_after_a_cut_transfer(net, tmp_path):
    body = net.files["https://a/x.zip"] = _zip(FILES, zipfile.ZIP_STORED)
    z = _remote(body, tmp_path)
    net.cut = [6000]  # ends inside the second member
    paths = z.fetch(list(FILES), tmp_path / "out")
    assert [p.read_bytes() for p in paths] == list(FILES.values())
    second = zipfile.ZipFile(io.BytesIO(body)).getinfo("d/b.bin").header_offset
    assert [a for _, a, _ in net.log[1:]] == [0, second]  # the first member is not fetched again


def test_remote_zip_gives_up_and_says_where_to_put_the_archive(net, tmp_path):
    body = net.files["https://a/x.zip"] = _zip(FILES)
    z = _remote(body, tmp_path)
    net.cut = [10] * 5
    with pytest.raises(OSError, match="place it at") as err:
        z.fetch(["d/b.bin"], tmp_path / "out")
    assert str(tmp_path / "x.zip") in str(err.value) and len(net.log) == 4
    assert not list((tmp_path / "out").iterdir())


def test_remote_zip_refuses_other_bytes(net, tmp_path):
    body = _zip(FILES, zipfile.ZIP_STORED)
    net.files["https://a/x.zip"] = body.replace(b"alpha", b"ALPHA", 1)  # a member differs, the directory does not
    with pytest.raises(OSError, match="CRC-32"):
        _remote(body, tmp_path).fetch(["d/a.bin"], tmp_path / "out")
    assert not list((tmp_path / "out").iterdir())
    other = tmp_path / "other"
    other.mkdir()
    net.files["https://a/x.zip"] = body[:-1] + b"!"
    with pytest.raises(OSError, match="directory of the archive does not match"):
        _remote(body, other)


def test_remote_zip_needs_a_host_that_serves_ranges(net, tmp_path):
    body = net.files["https://a/x.zip"] = _zip(FILES)
    net.ranges = False
    with pytest.raises(OSError, match="ignored the byte range"):
        _remote(body, tmp_path)


def test_a_complete_archive_in_the_cache_is_used_without_the_network(net, tmp_path):
    body = _zip(FILES)
    (tmp_path / "x.zip").write_bytes(body)
    path, = _remote(body, tmp_path).fetch(["d/b.bin"], tmp_path / "out")
    assert path.read_bytes() == FILES["d/b.bin"] and net.log == []


def test_a_damaged_cached_member_is_fetched_again(net, tmp_path):
    body = net.files["https://a/x.zip"] = _zip(FILES)
    z = _remote(body, tmp_path)
    path, = z.fetch(["d/a.bin"], tmp_path / "out")
    path.write_bytes(b"ALPHA" * 900)
    assert z.fetch(["d/a.bin"], tmp_path / "out")[0].read_bytes() == FILES["d/a.bin"]


def test_deflate64_goes_through_unzip(net, tmp_path, monkeypatch):
    """Python cannot write Deflate64, so the member is marked as such and ``unzip`` replaced by a stand-in
    that checks the one-member archive it is given."""
    raw = bytearray(_zip({"m.bin": b"seismic" * 500}))
    start = zipfile.ZipFile(io.BytesIO(raw)).start_dir
    raw[8:10] = raw[start + 10:start + 12] = struct.pack("<H", 9)
    raw = bytes(raw)
    net.files["https://a/x.zip"] = raw
    z = _remote(raw, tmp_path)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(OSError, match="install the `unzip` program"):
        z.fetch(["m.bin"], tmp_path / "out")

    def run(cmd, stdout, stderr):
        assert cmd[:2] == ["unzip", "-p"]
        b = bytearray(open(cmd[2], "rb").read())
        at = zipfile.ZipFile(io.BytesIO(b)).start_dir
        assert b[8:10] == b[at + 10:at + 12] == struct.pack("<H", 9)
        b[8:10] = b[at + 10:at + 12] = struct.pack("<H", 8)
        with zipfile.ZipFile(io.BytesIO(b)) as zf:
            stdout.write(zf.read("member"))
        return subprocess.CompletedProcess(cmd, 0, None, b"")

    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/unzip")
    monkeypatch.setattr(subprocess, "run", run)
    assert z.fetch(["m.bin"], tmp_path / "out")[0].read_bytes() == b"seismic" * 500


# ------------------------------------------------------------ Utah FORGE
def _forge_file(data, sx, gx, dead=(), naux=2, order="<"):
    """One FORGE shot file: ``naux`` auxiliary traces, then ``data`` (channels, samples)."""
    nt = data.shape[1]
    head = bytearray(3600)
    for o, v in ((3216, 1000), (3220, nt), (3224, 5)):
        struct.pack_into(order + "h", head, o, v)
    out = [bytes(head)]
    for j in range(-naux, len(data)):
        h = bytearray(240)
        struct.pack_into(order + "h", h, 28, 6 if j < 0 else 2 if j in dead else 1)
        struct.pack_into(order + "2h", h, 68, -10, -10)
        if j >= 0:
            struct.pack_into(order + "i", h, 44, 16001)
            struct.pack_into(order + "2i", h, 72, sx, 5000)
            if j not in dead:
                struct.pack_into(order + "i", h, 40, 15000 + j)
                struct.pack_into(order + "2i", h, 80, gx[j], 6000)
        out.append(bytes(h) + (data[j] if j >= 0 else np.ones(nt)).astype(order + "f4").tobytes())
    return b"".join(out)


@pytest.fixture
def forge(net, monkeypatch):
    nrec, nt = 3, 5
    monkeypatch.setattr(_open_data, "_FORGE_NT", nt)
    rng = np.random.default_rng(0)
    data = rng.normal(size=(4, nrec, nt)).astype(np.float32)
    data[2, 1] = 0
    gx = [100, 200, 300]
    f = [_forge_file(data[k], 1000 + k, gx, dead=(1,) if k == 2 else ()) for k in range(4)]
    two = _zip({"2D/Correlated_Shot_Gathers/": b"", "2D/Correlated_Shot_Gathers/7_99_30200_500_x_1.sgy": f[1],
                "2D/UnCorrelated_Shot_Gathers/7_99_30200_500_x_1.sgy": b"no",
                "2D/Correlated_Shot_Gathers/9_98_30100_700_x_1.sgy": f[0],
                "2D/Correlated_Shot_Gathers/3_98_30200_600_x_1.sgy": f[2]})
    three = [_zip({f"99_{k}_50100_{900 - k}_x_1.sgy": f[k]}) for k in range(4)]
    v = [(i, x, 1, 10.0 * i, 20.0 * x, t, 1500 + i + 10 * x + t) for x in (1, 11) for i in (1, 11, 21) for t in (0, 20)]
    vel = _zip({"Velocity/Forge3D_velo5D_float_01312018.txt": "header\n" + "\n".join(" ".join(map(str, r)) for r in v)})
    names = list(_open_data._FORGE_ZIPS)
    bodies = dict(zip(names, [two, *three, vel]))
    monkeypatch.setattr(_open_data, "_FORGE_ZIPS", {n: _pin(b) for n, b in bodies.items()})
    monkeypatch.setattr(_open_data, "_FORGE_SETS",
                        {k: (*s[:2], nrec + 2, nrec) for k, s in _open_data._FORGE_SETS.items()})
    net.files.update({_open_data._FORGE_URL + n: b for n, b in bodies.items()})
    return net, data


def test_forge_2d(forge):
    net, data = forge
    out = datasets.load("utah-forge")
    g = out["geometry"]
    # by line and station, not in archive order; auxiliary traces dropped
    np.testing.assert_array_equal(out["data"], data[[0, 1, 2]].transpose(0, 2, 1))
    assert out["data"].dtype == np.float32 and "vp" not in out
    assert g["line"].tolist() == [30100, 30200, 30200] and g["station"].tolist() == [700, 500, 600]
    assert g["record"].tolist() == [9, 7, 3]
    np.testing.assert_allclose(g["source_x"], [100.0, 100.1, 100.2])
    assert g["source_y"].tolist() == [500.0] * 3 and g["source_elevation"].tolist() == [1600.1] * 3
    assert g["live"].tolist() == [[True] * 3, [True] * 3, [True, False, True]]
    np.testing.assert_array_equal(g["receiver_x"], [[10, 20, 30], [10, 20, 30], [10, np.nan, 30]])
    np.testing.assert_array_equal(g["receiver_elevation"][0], [1500.0, 1500.1, 1500.2])
    v = out["vrms"]
    assert v["vrms"].shape == (3, 2, 2) and v["inline"].tolist() == [1, 11, 21] and v["crossline"].tolist() == [1, 11]
    assert v["vrms"][2, 1].tolist() == [1500 + 21 + 110, 1500 + 21 + 110 + 20] and v["time"].tolist() == [0.0, 0.02]
    assert v["x"][2, 0] == 210.0 and v["y"][0, 1] == 220.0


def test_forge_shots_and_fields_limit_the_download(forge):
    net, data = forge
    out = datasets.load("utah-forge", shots=[2, 0, 2], fields=("data",))
    np.testing.assert_array_equal(out["data"], data[[2, 0, 2]].transpose(0, 2, 1))
    assert "vrms" not in out and not any("Velocity" in u for u, *_ in net.log)
    net.log.clear()
    out = datasets.load("utah-forge", fields=("vrms",))
    assert "data" not in out and "geometry" not in out and all("Velocity" in u for u, *_ in net.log)
    with pytest.raises(ValueError, match="unknown fields"):
        datasets.load("utah-forge", fields=("vp",))


def test_forge_3d_spans_its_archives_and_needs_shots(forge):
    _, data = forge
    with pytest.raises(ValueError, match="pass shots"):
        datasets.load("utah-forge", "3d-land-data")
    out = datasets.load("utah-forge", "3d-land-data", shots=slice(None), fields=("data",))
    np.testing.assert_array_equal(out["data"], data[::-1].transpose(0, 2, 1))  # stations 897..900
    assert out["geometry"]["record"].tolist() == [3, 2, 1, 0]
    assert datasets.load("utah-forge", "3d-land-data", fields=("vrms",))["vrms"]["vrms"].shape == (3, 2, 2)


def test_forge_refuses_a_file_that_is_not_as_documented(tmp_path, monkeypatch):
    monkeypatch.setattr(_open_data, "_FORGE_NT", 5)
    p = tmp_path / "s.sgy"
    p.write_bytes(_forge_file(np.ones((3, 5)), 1, [1, 2, 3], order=">"))
    with pytest.raises(ValueError, match="little-endian"):
        _open_data._read_forge(p, 5, 3)
    p.write_bytes(_forge_file(np.ones((3, 5)), 1, [1, 2, 3]))
    with pytest.raises(ValueError, match="expected 4"):
        _open_data._read_forge(p, 5, 4)


# ------------------------------------------------------- Poland Line 001
def _ibm(v):
    """Big-endian IBM floats of values exact in 24 bits."""
    out = b""
    for x in np.ravel(v):
        e, m = 64, abs(float(x))
        while m >= 1:
            m, e = m / 16, e + 1
        out += struct.pack(">I", (int(x < 0) << 31) | (e << 24) | int(m * (1 << 24)) if x else 0)
    return out


@pytest.fixture
def poland(net, monkeypatch):
    nshot, nrec, nt = 3, 4, 5
    for k, v in (("NSHOT", nshot), ("NREC", nrec), ("NT", nt)):
        monkeypatch.setattr(_open_data, "_POLAND_" + k, v)
    data = (np.arange(nshot * nrec * nt).reshape(nshot, nrec, nt) / 8.0 - 3.0).astype(np.float32)
    head = bytearray(3600)
    struct.pack_into(">h", head, 3216, 2000), struct.pack_into(">h", head, 3220, nt), struct.pack_into(">h", head, 3224, 1)
    seg = [bytes(head)]
    for i in range(nshot):
        for j in range(-2, nrec):
            h = bytearray(240)
            struct.pack_into(">2i", h, 8, 231 + i, -1 if j < 0 else j + 1)
            seg.append(bytes(h) + _ibm(data[i, j] if j >= 0 else np.full(nt, 7.0)))
    point = lambda k, n, st, x, y, z: (f"{k}LINE_001{'':9s}{n:7d}1{'V1' if k == 'S' else 'G1'}{st:4d} 0.0   0 0 0.0"  # noqa: E731
                                       f"{x:9.1f}{y:10.1f}{z:6.1f}  0 0 0 0")
    files = {
        "Line_001.sgy": b"".join(seg),
        "Line_001.SPS": "\n".join(["H26 text"] + [point("S", 701 + 2 * i, -50, 688081.8 + i, 3838302.1, 46.0)
                                                  for i in range(nshot)]).encode(),
        "Line_001.RPS": "\n".join(["H26 text"] + [point("R", 699 + j, -48, 684590.2 + j, 3837867.6, 41.0 + j)
                                                  for j in range(nrec + 2 * nshot)]).encode(),
        "Line_001.XPS": "\n".join(["H26 text"] + [f"X1      {231 + i}1VLINE_001             {701 + 2 * i}1   1   41LINE_001"
                                                  f"             {699 + 2 * i}     {702 + 2 * i}1"
                                                  for i in range(nshot)]).encode(),
        "Line_001.TXT": b"This data is public domain",
    }
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for n, b in files.items():
            m = tarfile.TarInfo("2D_Land/" + n)
            m.size = len(b)
            tf.addfile(m, io.BytesIO(b))
    monkeypatch.setattr(_open_data, "_POLAND_SHA256", {n: hashlib.sha256(b).hexdigest() for n, b in files.items()})
    monkeypatch.setattr(_open_data, "_POLAND_TGZ",
                        (_open_data._POLAND_TGZ[0], hashlib.sha256(buf.getvalue()).hexdigest()))
    net.files[_open_data._POLAND_URLS[-1]] = buf.getvalue()  # the other hosts answer 404: the owner's server is used
    return net, data


def test_poland(poland, tmp_path):
    net, data = poland
    out = datasets.load("poland-line-001")
    g = out["geometry"]
    np.testing.assert_array_equal(out["data"], data.transpose(0, 2, 1))
    assert g["source_station"].tolist() == [701, 703, 705] and g["record"].tolist() == [231, 232, 233]
    assert g["receiver_station"][1].tolist() == [701, 702, 703, 704]
    np.testing.assert_allclose(g["source_x"], [688081.8, 688082.8, 688083.8])
    np.testing.assert_allclose(g["receiver_x"][1], 684590.2 + np.arange(2, 6))
    assert g["receiver_elevation"][1].tolist() == [43, 44, 45, 46] and g["source_static"].tolist() == [-0.05] * 3
    assert g["receiver_static"][0, 0] == -0.048 and out["nt"] == 5 and out["dt"] == 0.002 and "vp" not in out
    assert not list((tmp_path / "cache" / "poland_line_001").glob("*.tgz"))
    n = len(net.log)
    out = datasets.load("poland-line-001", shots=[2, 0])
    np.testing.assert_array_equal(out["data"], data[[2, 0]].transpose(0, 2, 1))
    assert out["geometry"]["source_station"].tolist() == [705, 701] and len(net.log) == n


# -------------------------------------------------------------- SubRidge
def _sac(w, t0=-0.1268):
    h = bytearray(632)
    struct.pack_into("<f", h, 0, 0.0169057), struct.pack_into("<f", h, 20, t0)
    struct.pack_into("<i", h, 304, 6), struct.pack_into("<i", h, 316, len(w))
    return bytes(h) + np.asarray(w, "<f4").tobytes()


@pytest.fixture
def subridge(net, monkeypatch):
    nt, shape = 6, (2, 3, 5)
    monkeypatch.setattr(_open_data, "_SUBRIDGE_NT", nt)
    grids = {k: (m, lon, shape) for k, (m, lon, _) in _open_data._SUBRIDGE_GRIDS.items()}
    monkeypatch.setattr(_open_data, "_SUBRIDGE_GRIDS", grids)
    rows = np.arange(30 * 22).reshape(30, 22) / 4.0
    line = lambda v, f: " ".join(format(x, f) for x in v)  # noqa: E731
    files = {}
    for k, (m, lon, _) in grids.items():
        files[m] = "\n".join(["# NX NY NZ", "5 3 2", "# Lon", line(np.radians(np.linspace(*lon, 5)), ".3f"), "# Lat",
                              line(np.radians([70, 90, 110]), ".3f"), "# Depth", "660000.000 0.000", "# RHO C11"]
                             + [line(r + (1 if k == "low" else 0), ".3f") for r in rows]) + "\n"
    files["SubRidge/STATIONS"] = "  9001  GLOBE  -15.0  72.0  0.0  0.0\n 10142  GLOBE  12.0  79.0  0.0  0.0\n"
    waves = {}
    for e in (1, 33):
        files[f"SubRidge/source_files/CMTSOLUTION_{e}"] = (
            f"PDE 2010  7 14\nevent name:     X\ntime shift:      6.1000\nhalf duration:   0.0000\nlatitude:  {-e}.0\n"
            "longitude:      105.0000\ndepth:          15.3000\nMrr:       3.150000e+25\nMtt:       1.0e+24\n"
            "Mpp:      -3.26e+25\nMrt:       5.0e+23\nMrp:      -1.03e+26\nMtp:      -2.0e+24\n")
        for s in (9001, 10142):
            for c in "RTZ":
                waves[e, str(s), c] = np.random.default_rng(len(waves)).normal(size=nt).astype(np.float32)
                files[f"SubRidge/SEIS/CMTSOLUTION_{e}/GLOBE.{s}.BX{c}.sem.sac"] = _sac(waves[e, str(s), c])
    body = _zip(files)
    monkeypatch.setattr(_open_data, "_SUBRIDGE_ZIP", _pin(body))
    net.files[_open_data._SUBRIDGE_URL] = body
    return net, rows.reshape(*shape, 22), waves


@pytest.mark.parametrize("resolution, first_lon, shift", [("full", 40.0, 0.0), ("low", -40.0, 1.0)])
def test_subridge_model(subridge, resolution, first_lon, shift):
    _, rows, _ = subridge
    for _ in range(2):  # parsed, then from the parsed copy in the cache
        out = datasets.load("subridge", resolution=resolution)
        assert out["c"].shape == (21, 2, 3, 5) and out["c"].dtype == out["rho"].dtype == np.float32
        # depth and latitude increase in the arrays and decrease in the file
        np.testing.assert_allclose(out["rho"], rows[::-1, ::-1, :, 0] + shift)
        np.testing.assert_allclose(out["c"], (rows[::-1, ::-1, :, 1:] + shift).transpose(3, 0, 1, 2) * 1e9, rtol=1e-6)
        assert out["depth"].tolist() == [0, 660e3] and out["lat"].tolist() == [-20, 0, 20] and out["lon"][0] == first_lon
        assert out["c_names"][:7] == ["C11", "C12", "C13", "C14", "C15", "C16", "C22"] and out["c_names"][-1] == "C66"
    with pytest.raises(ValueError, match="unknown resolution"):
        datasets.load("subridge", resolution="mid")


def test_subridge_waveforms(subridge):
    _, _, waves = subridge
    out = datasets.load("subridge", "3d-global-data", events=[33, 1], stations=[10142, "9001"], components="ZT")
    for i, e in enumerate((33, 1)):
        for j, s in enumerate(("10142", "9001")):
            for k, c in enumerate("ZT"):
                np.testing.assert_array_equal(out["data"][i, :, j, k], waves[e, s, c])
    g = out["geometry"]
    assert g["source_lat"].tolist() == [-33, -1] and g["source_depth"].tolist() == [15300, 15300]
    np.testing.assert_allclose(g["moment_tensor"][0], [3.15e18, 1e17, -3.26e18, 5e16, -1.03e19, -2e17])
    assert g["receiver_lat"].tolist() == [12, -15] and g["receiver_lon"].tolist() == [79, 72] and out["t0"] == -0.1268
    assert datasets.load("subridge", "3d-global-data", events=1)["data"].shape == (1, 6, 2, 3)


def test_subridge_waveforms_name_the_choices(subridge):
    load = lambda **k: datasets.load("subridge", "3d-global-data", **k)  # noqa: E731
    with pytest.raises(ValueError, match=r"pass events=.*\[1, 33\]"):
        load()
    with pytest.raises(ValueError, match="unknown events"):
        load(events=2)
    with pytest.raises(ValueError, match="unknown stations"):
        load(events=1, stations="7")
    with pytest.raises(ValueError, match="components"):
        load(events=1, components="N")


# ------------------------------------------------ Sudbury, Romanche, Kentland
def _trace(words, samples):
    h = bytearray(240)
    for offset, fmt, v in words:
        struct.pack_into(">" + fmt, h, offset, v)
    return bytes(h) + samples


def _segy_head(dt, nt, fmt):
    head = bytearray(3600)
    for o, v in ((3216, dt), (3220, nt), (3224, fmt)):
        struct.pack_into(">h", head, o, v)
    return bytes(head)


@pytest.fixture
def sudbury(net, monkeypatch):
    nt, stations = 4, {101: (11, 12, 14), 102: (11, 14)}  # station 13 has no receiver, shot 102 lacks station 12
    for k, v in (("NT", nt), ("STATIONS", (11, 14)), ("NREC", 3), ("NO_RECEIVER", (13,))):
        monkeypatch.setattr(_open_data, "_SUDBURY_" + k, v)
    files = {r: _segy_head(2000, nt, 1) + b"".join(
        _trace(((8, "i", r), (16, "i", 9 * r), (40, "i", 3000 + q), (44, "i", 3100), (68, "h", -10), (70, "h", -10),
                (72, "i", 500 + r), (76, "i", 700), (80, "i", 10 * q), (84, "i", 20 * q), (200, "h", q)),
               _ibm(np.full(nt, r + q / 8.0))) for q in sta) for r, sta in stations.items()}
    zips = {"LN182-1.zip": _zip({"LN182-1/102.sgy": files[102], "LN182-1/README.txt": b"x"}),
            "LN182-3.zip": _zip({"LN182-3/101.sgy": files[101]})}
    monkeypatch.setattr(_open_data, "_SUDBURY_ZIPS", {n: _pin(b) for n, b in zips.items()})
    net.files.update({_open_data._SUDBURY_URL + n: b for n, b in zips.items()})
    return net


def test_sudbury_puts_every_gather_on_the_full_spread(sudbury):
    with pytest.raises(ValueError, match="shots="):
        datasets.load("sudbury-ln182")
    out = datasets.load("sudbury-ln182", shots=slice(None))
    g = out["geometry"]
    assert out["data"].shape == (2, 4, 3) and out["data"][:, 0].tolist() == [[102.375, 102.5, 102.75], [103.375, 0, 103.75]]
    assert g["record"].tolist() == [101, 102] and g["shot_point"].tolist() == [909, 918]
    assert g["live"].tolist() == [[True] * 3, [True, False, True]] and g["station"].tolist() == [11, 12, 14]
    np.testing.assert_array_equal(g["receiver_x"], [[11, 12, 14], [11, np.nan, 14]])
    np.testing.assert_allclose(g["receiver_elevation"][0], [301.1, 301.2, 301.4])
    np.testing.assert_allclose(g["source_x"], [60.1, 60.2])
    assert out["header"]["processing"].startswith("Correlated")


@pytest.fixture
def romanche(net, monkeypatch):
    nshot, nrec, nt = 3, 2, 4
    for k, v in (("NSHOT", nshot), ("NREC", nrec), ("NT", nt)):
        monkeypatch.setattr(_open_data, "_ROMANCHE_" + k, v)
    data = (np.arange(nshot * nrec * nt).reshape(nshot, nrec, nt) / 8.0 - 1.0).astype(np.float32)
    records = [b"".join(_trace(((16, "i", 12525 + i), (60, "i", 34969), (72, "i", 100 * i), (76, "i", 300),
                                (80, "i", 100 * i + 50 * j), (84, "i", 400)), _ibm(data[i, j])) for j in range(nrec))
               for i in range(nshot)]
    crc = np.array([zlib.crc32(r) for r in records], "<u4")
    monkeypatch.setattr(_romanche_crc, "CRC32", base64.b85encode(crc.tobytes()).decode())
    net.files[_open_data._ROMANCHE_URL] = _segy_head(8000, nt, 1) + b"".join(records)
    return net, data, len(records[0])


def test_romanche_downloads_only_the_shots_asked_for(romanche):
    net, data, length = romanche
    with pytest.raises(ValueError, match="shots="):
        datasets.load("romanche")
    out = datasets.load("romanche", shots=[2, 0, 2])
    np.testing.assert_array_equal(out["data"], data[[2, 0, 2]].transpose(0, 2, 1))
    assert [(a, b) for _, a, b in net.log] == [(3600 + 2 * length, 3600 + 3 * length), (3600, 3600 + length)]
    g = out["geometry"]
    assert g["source_x"].tolist() == [2, 0, 2] and g["receiver_x"].tolist() == [[2, 2.5], [0, 0.5], [2, 2.5]]
    assert g["shot_point"].tolist() == [12527, 12525, 12527] and g["water_depth"].tolist() == [3496.9] * 3
    assert "surface multiples" in out["header"]["processing"]
    net.log.clear()
    datasets.load("romanche", shots=0)
    assert net.log == []  # from the cache


def test_romanche_retries_a_cut_record_and_refuses_other_bytes(romanche):
    net, data, _ = romanche
    net.cut.append(10)
    np.testing.assert_array_equal(datasets.load("romanche", shots=1)["data"][0], data[1].T)
    assert len(net.log) == 2
    net.files[_open_data._ROMANCHE_URL] = b"\0" * len(net.files[_open_data._ROMANCHE_URL])
    with pytest.raises(OSError, match="CRC-32 mismatch"):
        datasets.load("romanche", shots=2)


def test_romanche_uses_the_complete_file_in_the_cache(romanche):
    net, data, _ = romanche
    path = _open_data._cache.cache_path("romanche", _open_data._ROMANCHE_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(net.files.pop(_open_data._ROMANCHE_URL))
    np.testing.assert_array_equal(datasets.load("romanche", shots=[1])["data"][0], data[1].T)
    assert net.log == []


@pytest.fixture
def kentland(net, monkeypatch):
    nt, sizes = 4, (3, 2)
    for k, v in (("NTRACE", sum(sizes)), ("NREC", 3), ("NT", nt)):
        monkeypatch.setattr(_open_data, "_KENTLAND_" + k, v)
    body = _segy_head(2000, nt, 5) + b"".join(
        _trace(((8, "i", 7 + i), (12, "i", j + 1), (16, "i", 20050 + i), (68, "h", -100), (70, "h", -100),
                (44, "i", 21500), (72, "i", 100 * i), (76, "i", 200))
               + (((40, "i", 21000 + j), (80, "i", 100 * (j + 1)), (84, "i", 300)) if (i, j) != (0, 1) else ()),
               np.full(nt, 10.0 * i + j + 1, ">f4").tobytes()) for i, n in enumerate(sizes) for j in range(n))
    monkeypatch.setattr(_open_data, "_KENTLAND_FILE", ("k.sgy", hashlib.sha256(body).hexdigest()))
    net.files[_open_data._KENTLAND_URL] = body


def test_kentland_marks_channels_without_a_trace_or_a_position(kentland):
    out = datasets.load("kentland")
    g = out["geometry"]
    assert out["data"][:, 0].tolist() == [[1, 0, 3], [11, 12, 0]] and out["data"].dtype == np.float32
    assert g["live"].tolist() == [[True, False, True], [True, True, False]]
    np.testing.assert_array_equal(g["receiver_x"], [[1, np.nan, 3], [1, 2, np.nan]])
    np.testing.assert_allclose(g["receiver_elevation"][0], [210.0, np.nan, 210.02])
    assert g["record"].tolist() == [7, 8] and g["source_station"].tolist() == [20050, 20051]
    assert datasets.load("kentland", shots=[1])["data"].shape == (1, 4, 3)


# -------------------------------------------------------------- registry
def test_every_open_data_entry_is_redistributable_and_cited():
    entries = [e for e in map(lambda k: datasets.info(*k), datasets.available())
               if e.loader.__module__ == _open_data.__name__]
    assert sorted((e.name, e.variant) for e in entries) == [
        ("kentland", "2d-land-data"), ("poland-line-001", "2d-land-data"), ("romanche", "2d-marine-data"),
        ("subridge", "3d-global-data"), ("subridge", "3d-global-model"), ("sudbury-ln182", "2d-land-data"),
        ("utah-forge", "2d-land-data"), ("utah-forge", "3d-land-data")]
    assert all(e.redistributable and e.citation and e.license for e in entries)
    assert datasets.info("utah-forge").variant == "2d-land-data" and datasets.info("subridge").variant == "3d-global-model"


# --------------------------------------------------------------- network
@network
def test_forge_fresh_download_of_single_shots(tmp_path, monkeypatch):
    pytest.importorskip("requests")
    monkeypatch.setenv("SWEEP_DATASETS_CACHE", str(tmp_path))
    out = datasets.load("utah-forge", shots=[0, 165])
    assert out["data"].shape == (2, 4001, 161) and np.isfinite(out["data"]).all()
    assert out["geometry"]["line"].tolist() == [30100, 30200] and out["vrms"]["vrms"].shape == (17, 22, 201)
    if shutil.which("unzip"):
        out = datasets.load("utah-forge", "3d-land-data", shots=500, fields=("data",))
        assert out["data"].shape == (1, 4001, 1741) and out["geometry"]["live"].sum() == 1735


@network
def test_poland_hosts_still_serve_the_archive():
    requests = pytest.importorskip("requests")
    for url in _open_data._POLAND_URLS:
        with requests.get(url, stream=True, timeout=60) as r:
            assert r.status_code == 200 and int(r.headers["Content-Length"]) == 388_949_536


@network
def test_subridge_fresh_download_of_the_low_grid_and_a_seismogram(tmp_path, monkeypatch):
    pytest.importorskip("requests")
    monkeypatch.setenv("SWEEP_DATASETS_CACHE", str(tmp_path))
    assert datasets.load("subridge", resolution="low")["c"].shape == (21, 67, 51, 101)
    out = datasets.load("subridge", "3d-global-data", events=33, stations="10142", components="Z")
    assert out["data"].shape == (1, 213100, 1, 1) and np.abs(out["data"]).max() > 0


@network
def test_romanche_and_sudbury_fresh_download_of_one_shot(tmp_path, monkeypatch):
    pytest.importorskip("requests")
    monkeypatch.setenv("SWEEP_DATASETS_CACHE", str(tmp_path))
    out = datasets.load("romanche", shots=3567)
    assert out["data"].shape == (1, 3201, 964) and out["geometry"]["shot_point"].tolist() == [16100]
    out = datasets.load("sudbury-ln182", shots=499)
    assert out["data"].shape == (1, 6000, 1364) and out["geometry"]["record"].tolist() == [65365]


@network
def test_kentland_host_still_serves_the_file():
    requests = pytest.importorskip("requests")
    r = requests.head(_open_data._KENTLAND_URL, allow_redirects=True, timeout=60)
    assert r.status_code == 200 and int(r.headers["Content-Length"]) == 1_935_501_840
