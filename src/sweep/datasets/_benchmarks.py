"""Downloadable full-size benchmark velocity models, and two data sets (one synthetic, one field).

Every entry here fetches its files on first use and caches them under
``sweep.datasets._cache.cache_root()``. Each file is pinned by the sha256 of
the original bytes (plus the md5 its host publishes, where there is one), so
any URL in a file's list, tried in order, must serve the original file byte
for byte. License / usage terms are attached to each
:class:`~sweep.datasets.registry.Entry` and printed on first load.

The SEG open-data S3 bucket (``open.source.geoscience``) that served all of
these files stopped serving anonymous downloads in 2026. The originals of
``overthrust``, ``seg-eage-salt``, ``marmousi2`` (and ``marmousi``),
``bp-2004`` and ``bp-2007-tti`` are re-hosted in the project's Zenodo records,
one per model, listed first, and in a Hugging Face dataset holding the same
files, listed second; the bucket stays last in every list in case it comes
back. ``overthrust`` falls back to the HDF5 copy of the model on Zenodo.
``hess-vti`` lists only the bucket, so it loads from an existing cache or from
the original files placed in the cache by hand. ``chevron-fwi-2014`` (shot
gathers, starting model, wavelet and well log; no true model) is re-hosted on
Hugging Face only, and is otherwise extracted from the bucket's original
archive as the Internet Archive captured it. ``viking`` (field shot gathers and
far-field signature; no true model) is on Zenodo, Hugging Face and the bucket
like the models; its starting model is on Hugging Face only.

Licensing summary (see CATALOG.md for the full audit):

* ``overthrust`` / ``seg-eage-salt``  — CC-BY-4.0 (SEG), redistributable with attribution.
* ``marmousi`` / ``marmousi2``        — CC-BY-4.0 (AGL, University of Houston), cite.
* ``bp-2004`` / ``bp-2007-tti`` / ``hess-vti`` — free download + attribution,
  "AS IS" terms; passed on only with their original documentation and terms,
  as the project's BP records do (``hess-vti`` is not re-hosted).
* ``chevron-fwi-2014`` — Chevron Data License Agreement: "AS IS", passed on
  only with all of its documentation (the Hugging Face folder carries it),
  acknowledge Chevron.
* ``viking`` — the data are in the public domain, cite; the starting model is
  the project's, CC-BY-4.0.

Not included:

* Sigsbee2A/2B — gated behind a signed Data Release Agreement, original host
  dead.
* SEAM Phase I — license ambiguous (CC-BY vs CC-BY-NC-SA), Cloudflare-gated.
* OpenFWI — CC BY-NC-SA 4.0 (non-commercial), Google-Drive hosted; incompatible
  with a permissive package and its download path could not be auto-verified.

Every loader here has been byte-verified against a real download (grid shape,
value range, and slice image confirmed).
"""

from __future__ import annotations

import io
import os
import posixpath
import re
import struct
import tarfile
import time
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import _cache, _formats
from .registry import Entry, register

# The SEG open-data bucket (anonymous reads closed in 2026) and the project's
# copies of the original files (2026): Zenodo records, one per model, and a
# Hugging Face dataset with one folder per Zenodo record.
_S3 = "https://s3.amazonaws.com/open.source.geoscience/open_data/"
_ZENODO = "https://zenodo.org/records/"
_HF = "https://huggingface.co/datasets/shaowinw/seismic-benchmark-models/resolve/main/"


# ======================================================================
# Marmousi II (full acoustic vp) — CC-BY-4.0 (AGL), cite.
# vp is taken from the verified elastic-marmousi tarball (the standalone
# open.source.geoscience vp npy 403s), native 2801 (z) x 13601 (x) @ 1.25 m.
# Returns the native grid by default (like every other download entry); use
# downsample=N to coarsen, or the `2d-demo` variant for a small quick blob.
# ======================================================================
def _load_marmousi_full(*, downsample: "int | Sequence[int]" = 1) -> dict[str, Any]:
    tgz = _cache.download(_MARMOUSI2_URLS, _cache.cache_path("marmousi2", "elastic-marmousi-model.tar.gz"),
                          sha256=_MARMOUSI2_SHA256)
    workdir = _cache.cache_root() / "marmousi2"
    segy = _formats.extract_nested_tar_segy(tgz, _MARMOUSI2_MEMBERS["vp"], workdir)
    vp = _formats.read_model(segy, shape=_MARMOUSI2_SHAPE)  # (nz, nx) via transpose
    vp, fac = _formats.decimate(vp, downsample)
    nz, nx = vp.shape
    dh = (1.25 * fac[0], 1.25 * fac[1])
    dt, nt = 0.001, 4000
    sources = np.stack(
        [np.linspace(0, nx - 1, 8, dtype="int64"), np.zeros(8, dtype="int64")], axis=1
    )
    receivers = np.broadcast_to(
        np.stack([np.arange(nx, dtype="int64"), np.zeros(nx, dtype="int64")], axis=1),
        (sources.shape[0], nx, 2),
    ).copy()
    geometry = {"sources": sources, "receivers": receivers, "dt": dt, "nt": nt, "dh": dh}
    return {"vp": vp, "dh": dh, "dt": dt, "nt": nt, "geometry": geometry}


# ======================================================================
# SEG/EAGE Overthrust 3D — CC-BY-4.0. The official SEG/EAGE 3-D Modeling
# Series CD1 (re-hosted, doi:10.5281/zenodo.23469292) holds
# 3D-Velocity-Grid/overthrust.vites, a raw big-endian IEEE float32 grid; the
# ``.vites.h`` sidecar gives n1=801 n2=801 n3=187, d=25 m, esize=4, m/s (n1 is
# the fastest axis). If no source serves the CD, the HDF5 copy of the model is
# used (doi:10.5281/zenodo.4252588, CC-BY-4.0): dataset ``m`` is squared
# slowness in s^2/km^2 on axes (z, x, y), with 20 rows of 1500 m/s water on
# top that were added for its seismic data. 1000/sqrt(m) below the water, in
# float64 with x and y swapped and rounded to float32, equals the CD1 grid in
# every cell.
# ======================================================================
_OVERTHRUST_SHAPE = (187, 801, 801)  # (n3=z, n2=y, n1=x); n1 fastest -> C-order
_OVERTHRUST_CD1 = "Overthrust_3D_CD1.tar.gz"
_OVERTHRUST_CD1_URLS = (
    _ZENODO + "23469292/files/Overthrust_3D_CD1.tar.gz",
    _HF + "overthrust_3d/Overthrust_3D_CD1.tar.gz",
    _S3 + "seg_eage_models_cd/Overthrust_3D_CD1.tar.gz",
)
_OVERTHRUST_CD1_SHA256 = "7c10f9aa29beab25a40fc0cccede6631284bc2fa7e45a3511dbdceba8f5cf246"
_OVERTHRUST_H5 = "overthrust_3D_true_model.h5"
_OVERTHRUST_H5_URLS = ("https://zenodo.org/records/4252588/files/overthrust_3D_true_model.h5",)
_OVERTHRUST_H5_MD5 = "ae4082cdcebbc7714eedd382d7925804"  # as Zenodo publishes it
_OVERTHRUST_H5_SHA256 = "8957d1d012ea01a8c4fd72db23ea6cc6c72eeda383621d598f8d43a8225292b3"
_OVERTHRUST_WATER_ROWS = 20


def _read_overthrust_h5(path) -> np.ndarray:
    """vp in m/s, float32 ``(z, y, x)``, from the Zenodo HDF5 copy."""
    try:
        import h5py
    except ImportError as e:
        raise ImportError(
            "No source served the Overthrust 3-D CD, and reading its HDF5 copy needs `h5py`. "
            "Install with `pip install sweep-solver[datasets]`."
        ) from e
    nz, ny, nx = _OVERTHRUST_SHAPE
    vp = np.empty(_OVERTHRUST_SHAPE, dtype=np.float32)
    with h5py.File(path, "r") as f:
        m = f["m"]
        if m.shape != (_OVERTHRUST_WATER_ROWS + nz, nx, ny):
            raise ValueError(
                f"{path}: dataset m has shape {m.shape}, expected "
                f"{(_OVERTHRUST_WATER_ROWS + nz, nx, ny)}"
            )
        for k in range(nz):  # a depth slice at a time, in float64
            vp[k] = (1000.0 / np.sqrt(m[_OVERTHRUST_WATER_ROWS + k].astype(np.float64))).T
    return vp


def _load_overthrust_3d(*, downsample: "int | Sequence[int]" = 1) -> dict[str, Any]:
    workdir = _cache.cache_root() / "overthrust"
    try:
        cd1 = _cache.download(_OVERTHRUST_CD1_URLS, _cache.cache_path("overthrust", _OVERTHRUST_CD1),
                              sha256=_OVERTHRUST_CD1_SHA256)
    except OSError as e:  # no source serves the CD: the HDF5 copy holds the same grid
        warnings.warn(f"{e}\nUsing the HDF5 copy of the model instead.")
        h5 = _cache.download(_OVERTHRUST_H5_URLS, _cache.cache_path("overthrust", _OVERTHRUST_H5),
                             sha256=_OVERTHRUST_H5_SHA256, md5=_OVERTHRUST_H5_MD5)
        vp = _read_overthrust_h5(h5)
    else:
        vites = _formats.extract_tar_member(cd1, "3D-Velocity-Grid/overthrust.vites", workdir)
        vp = np.fromfile(vites, dtype=">f4").astype("float32").reshape(_OVERTHRUST_SHAPE)
    vp, fac = _formats.decimate(vp, downsample)
    dh = tuple(25.0 * f for f in fac)
    return {"vp": vp, "dh": dh, "dt": 0.002, "nt": 3000}


# ======================================================================
# SEG/EAGE Salt 3D — CC-BY-4.0. tar.gz -> VEL_GRIDS/SALTF.ZIP -> raw binary.
# SALTF is a raw big-endian float32 grid, x-fastest (like Overthrust's
# .vites): 676(x) x 676(y) x 210(z) @ 20 m -> read as C-order (nz, ny, nx).
# ======================================================================
_SALT_URLS = (
    _ZENODO + "23469308/files/Salt_Model_3D.tar.gz",
    _HF + "seg_eage_salt_3d/Salt_Model_3D.tar.gz",
    _S3 + "seg_eage_models_cd/Salt_Model_3D.tar.gz",
)
_SALT_SHA256 = "a6d9313d0de47a59c8903d93965c753e11794003cf109b10cafe01ce6ab6a7e5"
_SALT_SHAPE = (210, 676, 676)  # (nz, ny, nx); SALTF stored x-fastest


def _load_seg_eage_salt(*, dtype: str = ">f4", downsample: "int | Sequence[int]" = 1) -> dict[str, Any]:
    tgz = _cache.download(_SALT_URLS, _cache.cache_path("seg_eage_salt", "Salt_Model_3D.tar.gz"),
                          sha256=_SALT_SHA256)
    workdir = _cache.cache_root() / "seg_eage_salt"
    saltf_zip = _formats.extract_tar_member(tgz, "SALTF.ZIP", workdir)
    saltf = _formats.extract_zip_member(saltf_zip, "Saltf@@", workdir)
    vp = np.fromfile(saltf, dtype=np.dtype(dtype)).astype("float32")
    vp = vp.reshape(_SALT_SHAPE)  # (nz, ny, nx), x-fastest
    vp, fac = _formats.decimate(vp, downsample)
    dh = tuple(20.0 * f for f in fac)
    return {"vp": vp, "dh": dh, "dt": 0.002, "nt": 3000}


# ======================================================================
# Marmousi2 elastic (Martin et al. 2006) — public open data, cite.
# tar.gz of vp/vs/density SEG-Y. Native 2801 (z) x 13601 (x) @ 1.25 m.
# ======================================================================
_MARMOUSI2_URLS = (
    _ZENODO + "23469300/files/elastic-marmousi-model.tar.gz",
    _HF + "marmousi2_elastic/elastic-marmousi-model.tar.gz",
    _S3 + "elastic-marmousi/elastic-marmousi-model.tar.gz",
)
_MARMOUSI2_SHA256 = "b6fe8d10ce6a6dfadf203a8d0e1a040ce9f2c6cb52c1366193d35113d61797fe"
_MARMOUSI2_SHAPE = (2801, 13601)  # (nz, nx); SEG-Y is (nx, nz) traces, transposed on read
_MARMOUSI2_MEMBERS = {  # each is a nested .segy.tar.gz inside the outer tarball
    "vp": "MODEL_P-WAVE_VELOCITY_1.25m.segy.tar.gz",
    "vs": "MODEL_S-WAVE_VELOCITY_1.25m.segy.tar.gz",
    "rho": "MODEL_DENSITY_1.25m.segy.tar.gz",
}


def _load_marmousi2(*, fields=("vp", "vs", "rho"), downsample: "int | Sequence[int]" = 1) -> dict[str, Any]:
    tgz = _cache.download(_MARMOUSI2_URLS, _cache.cache_path("marmousi2", "elastic-marmousi-model.tar.gz"),
                          sha256=_MARMOUSI2_SHA256)
    workdir = _cache.cache_root() / "marmousi2"
    fac = _formats.normalize_downsample(downsample, 2)
    out: dict[str, Any] = {}
    for fld in fields:
        segy = _formats.extract_nested_tar_segy(tgz, _MARMOUSI2_MEMBERS[fld], workdir)
        arr = _formats.read_model(segy, shape=_MARMOUSI2_SHAPE)
        out[fld], _ = _formats.decimate(arr, fac)
    dh = (1.25 * fac[0], 1.25 * fac[1])
    out.update(dh=dh, dt=0.001, nt=5000)
    return out


# ======================================================================
# BP 2004 velocity benchmark — free download + attribution ("AS IS").
# vel_z6.25m_x12.5m_exact.segy.gz. Grid 1911 (z) x 5395 (x), dz=6.25 dx=12.5.
# ======================================================================
_BP2004_URLS = (
    _ZENODO + "23469290/files/vel_z6.25m_x12.5m_exact.segy.gz",
    _HF + "bp2004_velocity/vel_z6.25m_x12.5m_exact.segy.gz",
    _S3 + "bpvelanal2004/vel_z6.25m_x12.5m_exact.segy.gz",
)
_BP2004_SHA256 = "01b3d65c6318491b1412465c904614a6c35bd73ea0ffc6a8d866917181749b9c"
_BP2004_SHAPE = (1911, 5395)  # (nz, nx)


def _load_bp2004(*, downsample: "int | Sequence[int]" = 1) -> dict[str, Any]:
    gz = _cache.download(_BP2004_URLS, _cache.cache_path("bp2004", "vel_z6.25m_x12.5m_exact.segy.gz"),
                         sha256=_BP2004_SHA256)
    segy = _formats.gunzip(gz, _cache.cache_path("bp2004", "vel_z6.25m_x12.5m_exact.segy"))
    vp = _formats.read_model(segy, shape=_BP2004_SHAPE)
    vp, fac = _formats.decimate(vp, downsample)
    dh = (6.25 * fac[0], 12.5 * fac[1])
    return {"vp": vp, "dh": dh, "dt": 0.001, "nt": 6000}


# ======================================================================
# BP 2007 TTI anisotropic benchmark — free download, courtesy of BP.
# ModelParams.tar.gz of vp/epsilon/delta/theta SEG-Y. Grid 1801 x 12596 @ 6.25 m.
# ======================================================================
_BP2007_URLS = (
    _ZENODO + "23475636/files/ModelParams.tar.gz",
    _HF + "bp2007_tti/ModelParams.tar.gz",
    _S3 + "bptti2007/ModelParams.tar.gz",
)
_BP2007_SHA256 = "d023ef50634026afef3853e22395cc97b647339fa52826b21b23d1b2c090e80c"
_BP2007_SHAPE = (1801, 12596)  # (nz, nx); SEG-Y traces are (nx, nz), transposed on read
_BP2007_MEMBERS = {
    "vp": "Vp_Model.sgy",
    "epsilon": "Epsilon_Model.sgy",
    "delta": "Delta_Model.sgy",
    "theta": "Theta_Model.sgy",
}


def _load_bp2007_tti(*, fields=("vp", "epsilon", "delta", "theta"), downsample: "int | Sequence[int]" = 1) -> dict[str, Any]:
    tgz = _cache.download(_BP2007_URLS, _cache.cache_path("bp2007tti", "ModelParams.tar.gz"),
                          sha256=_BP2007_SHA256)
    workdir = _cache.cache_root() / "bp2007tti"
    fac = _formats.normalize_downsample(downsample, 2)
    out: dict[str, Any] = {}
    for fld in fields:
        segy = _formats.extract_tar_member(tgz, _BP2007_MEMBERS[fld], workdir)
        arr = _formats.read_model(segy, shape=_BP2007_SHAPE)
        out[fld], _ = _formats.decimate(arr, fac)
    dh = (6.25 * fac[0], 6.25 * fac[1])
    out.update(dh=dh, dt=0.001, nt=8000)
    return out


# ======================================================================
# Hess VTI — free download, Hess "AS IS" terms.
# timodel_{vp,epsilon,delta}.segy.gz. Decimated grid 1800 (x) x 750 (z) @ ~10 m.
# ======================================================================
_HESS_MEMBERS = {
    "vp": "timodel_vp.segy.gz",
    "epsilon": "timodel_epsilon.segy.gz",
    "delta": "timodel_delta.segy.gz",
}
_HESS_URLS = {m: (_S3 + "hessvti/" + m,) for m in _HESS_MEMBERS.values()}
_HESS_SHA256 = {
    "timodel_vp.segy.gz": "c28be0fd2ce06210a74bb99ce843a32102cb464f57566c837b391b85b0aaa1b8",
    "timodel_epsilon.segy.gz": "1524346e5dee9e3fb70a1a381b6ad2d78c66d136a940a776a14540760f994895",
    "timodel_delta.segy.gz": "c87eabf1936e43eec523eaaa0752906ed8c1497829146e6dd232706df6430f87",
}
_HESS_SHAPE = (1500, 3617)  # (nz, nx); real SEG-Y is 3617 traces x 1500 samples


_FT_TO_M = 0.3048


def _load_hess_vti(*, fields=("vp", "epsilon", "delta"), downsample: "int | Sequence[int]" = 1) -> dict[str, Any]:
    fac = _formats.normalize_downsample(downsample, 2)
    out: dict[str, Any] = {}
    for fld in fields:
        member = _HESS_MEMBERS[fld]
        gz = _cache.download(_HESS_URLS[member], _cache.cache_path("hessvti", member),
                             sha256=_HESS_SHA256[member])
        segy = _formats.gunzip(gz, _cache.cache_path("hessvti", member[:-3]))
        arr = _formats.read_model(segy, shape=_HESS_SHAPE)
        if fld == "vp":
            arr = arr * _FT_TO_M  # Hess vp ships in ft/s -> convert to m/s
        out[fld], _ = _formats.decimate(arr, fac)
    # Grid spacing ships in feet; ~25 ft ≈ 7.62 m is the widely-used value.
    dh = (25.0 * _FT_TO_M * fac[0], 25.0 * _FT_TO_M * fac[1])
    out.update(dh=dh, dt=0.001, nt=6000, units="m/s")
    return out


# ======================================================================
# SEG 2014 Chevron FWI synthetic — Chevron Data License Agreement ("AS IS";
# pass on only with all original documentation; acknowledge Chevron).
# A data benchmark, not a model: the velocity model behind the data was never
# released, so the entry returns the starting model (``vp_init``), the shot
# gathers, the source wavelet and a well log instead of ``vp``.
# The bucket served one gzipped tar split in two parts; the project re-hosts
# its members unchanged on Hugging Face only (no Zenodo record). If Hugging
# Face does not serve a member, both parts are fetched from the Internet
# Archive's 2022 captures of the bucket (the bucket itself last) and every
# member is extracted from them.
#   SEG14.Pisoelastic.segy(.gz): pressure, IBM float, 1600 shots x 321
#     hydrophones x 2001 samples @ 4 ms, traces sorted by shot; shot i at
#     x = 1000 + 25 i m, its receivers at x_shot + 25 j m (j = 0..320, end-on),
#     source and receiver depth 15 m; free-surface multiples included.
#   SEG14.Vpsmoothstarting.segy: 3820 traces x 1200 samples, dx 12.5 m from
#     x = 0 (cdpx headers), dz 5 m (sample-interval field 5000): 6 km deep,
#     47.74 km wide -- the receivers of the last shots lie beyond its x range.
#   Wavelet.txt: one header line, then the far-field wavelet at 2/3 ms.
#   SEG14.Vplog: "Depth = z  Vp = v" lines, 1000-2450 m at x = 39375 m.
# ======================================================================
_CHEVRON = "chevron_fwi_2014"
_CHEVRON_URL = _HF + "chevron_fwi_2014/"
_CHEVRON_SHA256 = {
    "SEG14.Pisoelastic.segy.gz": "2de46c3951d2ed1ebfa0f980378a7ca399bb3cd46f9ab04acb75202f9b493aba",
    "SEG14.Vpsmoothstarting.segy": "a5b2264d4c69e4adbd87276bc6db7d89c6272e48564c1805a5bb78af926bb7c5",
    "SEG14.Vplog": "94b304301056e64b6e22df95f6af67ed51fc1808e97d4876733697ed8c5f9177",
    "Wavelet.txt": "1886ddf466b79baa383b9c461c5d72da19b3cad2747d71de126815433e43b9de",
    "WellWavePic.JPG": "2f2cd1b4f7d0a842e362aeb3ee0aba71454797c39e3feb94c2cd883882d41a9d",
    "README": "6dfb5daa4239eb279d3ab0e24f34ccd88e925f6d5aa1e4822223d856f0c5c443",
    "DataLicenseAgreement": "1493aace3c2275c46ef7c001292cd1d0047dbe416ed7ac877238e189116148b7",
}
_CHEVRON_BUCKET = "http://s3.amazonaws.com/open.source.geoscience/open_data/seg_workshop_fwi_2014/"
_CHEVRON_PARTS = (  # (name, Internet Archive capture, sha256)
    ("seg_workshop_fwi_2014.tar.gz.partaa", "20220726215534",
     "37b87f5a655051688f8c5f804dc5019efe0d107c0fe84927b1464cffc531e9c8"),
    ("seg_workshop_fwi_2014.tar.gz.partab", "20220726220348",
     "0510c6b74447536e21e56e0e4999fd311285da54fe70e71ea3187506ec68d81f"),
)
_CHEVRON_NSHOT, _CHEVRON_NREC, _CHEVRON_NT = 1600, 321, 2001
_CHEVRON_DT = 0.004
_CHEVRON_VP_SHAPE = (1200, 3820)  # (nz, nx)
_CHEVRON_DH = (5.0, 12.5)
_CHEVRON_FIELDS = ("vp_init", "data", "wavelet", "well_log")


class _Concat(io.RawIOBase):
    """Read several files as one stream (the parts of a split archive)."""

    def __init__(self, paths):
        self._files = [open(p, "rb") for p in paths]
        self._i = 0

    def readable(self):
        return True

    def readinto(self, b):
        while self._i < len(self._files):
            n = self._files[self._i].readinto(b)
            if n:
                return n
            self._i += 1
        return 0

    def close(self):
        for f in self._files:
            f.close()
        super().close()


_CHEVRON_ATTEMPTS, _CHEVRON_RETRY_WAIT = 3, 30.0  # the Internet Archive often times out or answers 404 for a while


def _chevron_part(name: str, ts: str, sha: str) -> Path:
    urls = (f"https://web.archive.org/web/{ts}id_/{_CHEVRON_BUCKET}{name}",
            _CHEVRON_BUCKET.replace("http://", "https://") + name)
    for attempt in range(1, _CHEVRON_ATTEMPTS + 1):
        try:
            return _cache.download(urls, _cache.cache_path(_CHEVRON, name), sha256=sha)
        except OSError:
            if attempt == _CHEVRON_ATTEMPTS:
                raise
            time.sleep(_CHEVRON_RETRY_WAIT)


def _chevron_unpack_archive() -> None:
    """Fetch the two parts of the original archive and extract every member, checksum-verified."""
    parts = [_chevron_part(*p) for p in _CHEVRON_PARTS]
    done = set()
    with io.BufferedReader(_Concat(parts), 1 << 22) as stream, tarfile.open(fileobj=stream, mode="r|gz") as tf:
        for m in tf:
            name = posixpath.basename(m.name)
            if not m.isfile() or name not in _CHEVRON_SHA256:
                continue
            dest = _cache.cache_path(_CHEVRON, name)
            tmp = dest.with_name(f"{name}.{os.getpid()}.part")
            with tf.extractfile(m) as fin, open(tmp, "wb") as fout:
                for chunk in iter(lambda: fin.read(1 << 22), b""):
                    fout.write(chunk)
            bad = _cache.checksum_error(tmp, sha256=_CHEVRON_SHA256[name])
            if bad is not None:
                tmp.unlink()
                raise OSError(f"{name} in the archive does not match: {bad}")
            os.replace(tmp, dest)
            done.add(name)
    missing = sorted(set(_CHEVRON_SHA256) - done)
    if missing:
        raise OSError(f"the archive lacks {missing}")
    for p in parts:  # every member is cached and verified; the parts are not needed again
        p.unlink()


def _chevron_file(name: str) -> Path:
    try:
        return _cache.download((_CHEVRON_URL + name,), _cache.cache_path(_CHEVRON, name),
                               sha256=_CHEVRON_SHA256[name])
    except OSError as e:
        warnings.warn(f"{e}\nExtracting it from the original archive instead (two parts, 3.8 GB, "
                      "from the Internet Archive).")
    _chevron_unpack_archive()
    return _cache.cache_path(_CHEVRON, name)


def _chevron_geometry(shots: np.ndarray) -> dict[str, Any]:
    sx = 1000.0 + 25.0 * shots.astype(np.float64)
    return {
        "source_x": sx,
        "receiver_x": sx[:, None] + 25.0 * np.arange(_CHEVRON_NREC, dtype=np.float64),
        "source_depth": 15.0,
        "receiver_depth": 15.0,
        "dt": _CHEVRON_DT,
        "nt": _CHEVRON_NT,
    }


def _scaled(v: np.ndarray, scalar: np.ndarray) -> np.ndarray:
    """Apply a SEG-Y coordinate scalar (negative: divide by its magnitude)."""
    s = scalar.astype(np.float64)
    s[s == 0] = 1.0
    v = v.astype(np.float64)
    return np.where(s > 0, v * s, v / -s)


def _select_shots(nshot: int, shots) -> np.ndarray:
    """0-based shot indices from ``shots``: None (all), an int, a sequence or a slice."""
    idx = np.arange(nshot)
    if shots is None:
        return idx
    return idx[shots] if isinstance(shots, slice) else idx[np.atleast_1d(np.asarray(shots, dtype=np.int64))]


def _read_shots(segy: Path, shots: np.ndarray, geom: dict[str, Any], *, nshot: int, first_ffid: int) -> np.ndarray:
    """``(len(shots), nt, nrec)`` float32 gathers of a shot-sorted IBM-float SEG-Y file of ``nshot`` shots.

    Each shot's headers (field record number, source and receiver x) are checked against ``geom``.
    """
    nrec, nt, dt_us = geom["receiver_x"].shape[1], geom["nt"], round(geom["dt"] * 1e6)
    with open(segy, "rb") as f:
        f.seek(3200)
        binhdr = f.read(400)
    got_dt, ns, fmt = (struct.unpack(">h", binhdr[o:o + 2])[0] for o in (16, 20, 24))
    tb = 240 + 4 * nt
    if (fmt, ns, got_dt) != (1, nt, dt_us) or os.path.getsize(segy) != 3600 + nshot * nrec * tb:
        raise ValueError(f"{segy.name}: format {fmt}, {ns} samples at {got_dt} us, {os.path.getsize(segy)} bytes; "
                         f"expected IBM float, {nt} samples at {dt_us} us, {3600 + nshot * nrec * tb} bytes")
    raw = np.memmap(segy, dtype=np.uint8, mode="r", offset=3600, shape=(nshot, nrec, tb))
    out = np.empty((len(shots), nt, nrec), dtype=np.float32)
    for k, i in enumerate(shots):
        blk = np.ascontiguousarray(raw[i])
        h = blk[:, :240]
        word = lambda a, b, t: np.ascontiguousarray(h[:, a:b]).view(t).ravel()  # noqa: E731
        scalco = word(70, 72, ">i2")
        sx, gx = _scaled(word(72, 76, ">i4"), scalco), _scaled(word(80, 84, ">i4"), scalco)
        if not ((word(8, 12, ">i4") == i + first_ffid).all() and (sx == geom["source_x"][k]).all()
                and (gx == geom["receiver_x"][k]).all()):
            raise ValueError(f"{segy.name}: trace headers of shot {i} do not match the documented geometry")
        out[k] = _formats._segy_decode(blk[:, 240:], 1, nt).T
    del raw
    return out


def _load_chevron_fwi_2014(*, fields: Sequence[str] = _CHEVRON_FIELDS, shots=None) -> dict[str, Any]:
    """``shots``: 0-based shot indices (int, sequence or slice) of the gathers and geometry; default all 1600."""
    unknown = sorted(set(fields) - set(_CHEVRON_FIELDS))
    if unknown:
        raise ValueError(f"unknown fields {unknown}; choose from {list(_CHEVRON_FIELDS)}")
    idx = _select_shots(_CHEVRON_NSHOT, shots)
    geom = _chevron_geometry(idx)
    out: dict[str, Any] = {"dh": _CHEVRON_DH, "dt": _CHEVRON_DT, "nt": _CHEVRON_NT, "geometry": geom}
    if "vp_init" in fields:
        out["vp_init"] = _formats.read_model(_chevron_file("SEG14.Vpsmoothstarting.segy"), shape=_CHEVRON_VP_SHAPE)
    if "data" in fields:
        gz = _chevron_file("SEG14.Pisoelastic.segy.gz")
        out["data"] = _read_shots(_formats.gunzip(gz), idx, geom, nshot=_CHEVRON_NSHOT, first_ffid=1)
    if "wavelet" in fields:
        lines = _chevron_file("Wavelet.txt").read_text().split("\n")[1:]
        out["wavelet"] = np.array([float(v) for v in lines if v.strip()], dtype=np.float32)
        out["wavelet_dt"] = 1.0 / 1500.0  # "Sample Rate = 0.666666... milliseconds"
    if "well_log" in fields:
        rows = re.findall(r"Depth\s*=\s*([-\d.]+)\s+Vp\s*=\s*([-\d.]+)", _chevron_file("SEG14.Vplog").read_text())
        log = np.array(rows, dtype=np.float64)
        out["well_log"] = {"x": 39375.0, "depth": log[:, 0], "vp": log[:, 1].astype(np.float32)}
    return out


# ======================================================================
# Mobil AVO Viking Graben Line 12 — field data, public domain (terms of use on
# its SEG wiki page); cite Keys & Foster (1998).
# The original files are re-hosted on Zenodo (doi:10.5281/zenodo.23481108) and
# Hugging Face.  There is no true model; ``vp_init`` is the project's own FWI
# starting model (CC-BY-4.0, Hugging Face only), not part of the release.
#   seismic.segy: raw pressure gathers, IBM float, 1001 shots x 120 channels x
#     1500 samples @ 4 ms, traces sorted by shot (FFID 3-1003).  Shots every
#     25 m from x = 3237 m but for four longer steps; the streamer trails on
#     the -x side at offsets -3237 to -262 m, so channel 0 is the farthest.
#     The headers give the streamer depth (10 m) but leave the source depth at
#     zero; 6 m is the acquisition value.
#   FarField.dat: far-field source signature, one sample per line @ 4 ms.
#   viking_initial_vp_12.5m.npy: float64 (depth, x) in m/s, x = 0 at the SEG-Y
#     coordinate origin.
# ======================================================================
_VIKING = "viking_graben_line12"
_VIKING_ORIGINALS = (_ZENODO + "23481108/files/", _HF + "viking_graben_line12/",
                     _S3 + "Mobil_Avo_Viking_Graben_Line_12/")
_VIKING_FILES = {  # name: (folders that serve it, sha256)
    "seismic.segy": (_VIKING_ORIGINALS, "64cbb49796b940717c57cddf5c7e0130b56df7061009a770565bdd0978cfccf3"),
    "FarField.dat": (_VIKING_ORIGINALS, "ed57339125285905933984a4518ada58ad41b0697d2cdc43c1bf48412144a1df"),
    "viking_initial_vp_12.5m.npy": ((_HF + "viking_graben_line12/derived/",),
                                    "ffaa4bb07d9a91fe475e4ecee5232a9b977a1f57d5966e2aaee55e069aa2dea6"),
}
_VIKING_NSHOT, _VIKING_NREC, _VIKING_NT = 1001, 120, 1500
_VIKING_DT = 0.004
_VIKING_GAPS = ((78, 50.0), (84, 75.0), (442, 75.0), (749, 75.0))  # (shot, metres beyond 25 to the next shot)
_VIKING_VP_SHAPE = (320, 2285)  # (nz, nx)
_VIKING_DH = (12.5, 12.5)
_VIKING_FIELDS = ("vp_init", "data", "wavelet")


def _viking_file(name: str) -> Path:
    folders, sha = _VIKING_FILES[name]
    return _cache.download(tuple(f + name for f in folders), _cache.cache_path(_VIKING, name), sha256=sha)


def _viking_geometry(shots: np.ndarray) -> dict[str, Any]:
    sx = 3237.0 + 25.0 * shots.astype(np.float64)
    for shot, extra in _VIKING_GAPS:
        sx[shots > shot] += extra
    return {
        "source_x": sx,
        "receiver_x": sx[:, None] - 3237.0 + 25.0 * np.arange(_VIKING_NREC, dtype=np.float64),
        "source_depth": 6.0,
        "receiver_depth": 10.0,
        "dt": _VIKING_DT,
        "nt": _VIKING_NT,
    }


def _load_viking(*, fields: Sequence[str] = _VIKING_FIELDS, shots=None) -> dict[str, Any]:
    """``shots``: 0-based shot indices (int, sequence or slice) of the gathers and geometry; default all 1001."""
    unknown = sorted(set(fields) - set(_VIKING_FIELDS))
    if unknown:
        raise ValueError(f"unknown fields {unknown}; choose from {list(_VIKING_FIELDS)}")
    idx = _select_shots(_VIKING_NSHOT, shots)
    geom = _viking_geometry(idx)
    out: dict[str, Any] = {"dh": _VIKING_DH, "dt": _VIKING_DT, "nt": _VIKING_NT, "geometry": geom}
    if "vp_init" in fields:
        vp = _formats.read_model(_viking_file("viking_initial_vp_12.5m.npy"))
        if vp.shape != _VIKING_VP_SHAPE:
            raise ValueError(f"viking_initial_vp_12.5m.npy: grid {vp.shape} != expected {_VIKING_VP_SHAPE}")
        out["vp_init"] = vp
    if "data" in fields:
        out["data"] = _read_shots(_viking_file("seismic.segy"), idx, geom, nshot=_VIKING_NSHOT, first_ffid=3)
    if "wavelet" in fields:
        out["wavelet"] = np.array(_viking_file("FarField.dat").read_text().split(), dtype=np.float32)
        out["wavelet_dt"] = 0.004
    return out


# ======================================================================
# Registration
# ======================================================================
def _register_all() -> None:
    register(Entry(
        name="marmousi", variant="2d-acoustic", loader=_load_marmousi_full,
        description="Marmousi II 2-D acoustic vp (full size).",
        citation="Martin, Wiley, Marfurt (2006), DOI 10.1190/1.2172306; after Versteeg (1994), DOI 10.1190/1.1437051",
        license="CC-BY-4.0 (AGL/Univ. Houston) — cite the paper.",
        kind="download", redistributable=True, tags=["2d", "acoustic", "classic"],
    ))
    register(Entry(
        name="overthrust", variant="3d-acoustic", loader=_load_overthrust_3d,
        description="SEG/EAGE Overthrust 3-D acoustic vp (801x801x187 @ 25 m).",
        citation="Aminzadeh, Brac, Kunz (1997), SEG/EAGE 3-D Modeling Series No. 1",
        license="CC-BY-4.0",
        kind="download", redistributable=True, tags=["3d", "acoustic", "classic"],
    ))
    register(Entry(
        name="seg-eage-salt", variant="3d-acoustic", loader=_load_seg_eage_salt,
        description="SEG/EAGE Salt 3-D acoustic vp (SALTF grid, 676x676x210).",
        citation="Aminzadeh, Brac, Kunz (1997), SEG/EAGE 3-D Modeling Series No. 1",
        license="CC-BY-4.0",
        kind="download", redistributable=True, tags=["3d", "acoustic", "salt"],
    ))
    register(Entry(
        name="marmousi2", variant="2d-elastic", loader=_load_marmousi2,
        description="Marmousi2 elastic vp/vs/rho (AGL, 2801x13601 @ 1.25 m).",
        citation="Martin, Wiley, Marfurt (2006), DOI 10.1190/1.2172306",
        license="CC-BY-4.0 (AGL/Univ. Houston) — cite the paper.",
        kind="download", redistributable=True, tags=["2d", "elastic"],
    ))
    register(Entry(
        name="bp-2004", variant="2d-acoustic", loader=_load_bp2004,
        description="BP 2004 velocity benchmark vp (1911x5395, dz=6.25 dx=12.5).",
        citation="Billette & Brandsberg-Dahl (2005), 67th EAGE, B035",
        license="Free download + attribution; provided AS IS (acknowledge BP).",
        kind="download", redistributable=False, tags=["2d", "acoustic", "salt"],
    ))
    register(Entry(
        name="bp-2007-tti", variant="2d-tti", loader=_load_bp2007_tti,
        description="BP 2007 TTI benchmark vp/epsilon/delta/theta (1801x12596 @ 6.25 m).",
        citation="Hemang Shah, 2007 BP TTI benchmark (EAGE 2010 velocity workshop); courtesy of BP",
        license="Free download + attribution; courtesy of BP Exploration.",
        kind="download", redistributable=False, tags=["2d", "tti", "anisotropic"],
    ))
    register(Entry(
        name="hess-vti", variant="2d-vti", loader=_load_hess_vti,
        description="Hess VTI benchmark vp/epsilon/delta (1500x3617 @ ~7.62 m).",
        citation="Hess Corporation, SEG/Hess VTI benchmark (distributed via SEG)",
        license="Free download + attribution; Hess AS IS terms.",
        kind="download", redistributable=False, tags=["2d", "vti", "anisotropic"],
    ))
    register(Entry(
        name="chevron-fwi-2014", variant="2d-elastic-data", loader=_load_chevron_fwi_2014,
        description="SEG 2014 Chevron FWI synthetic: 1600 shots x 321 receivers x 8 s (isotropic elastic, "
                    "marine, free-surface multiples), starting vp (1200x3820, dz 5 dx 12.5), wavelet, well log. "
                    "The true model was never released.",
        citation="Chevron (2014), SEG 2014 FWI workshop 2-D isotropic elastic marine synthetic; acknowledge Chevron",
        license="Chevron Data License Agreement: AS IS; pass on only with all its documentation; acknowledge Chevron.",
        kind="download", redistributable=False, tags=["2d", "elastic", "marine", "data"],
    ))
    register(Entry(
        name="viking", variant="2d-marine-data", loader=_load_viking,
        description="Mobil AVO Viking Graben Line 12 field data: 1001 shots x 120 channels x 6 s (2-D streamer), "
                    "far-field signature, and an FWI starting vp (320x2285 @ 12.5 m). Field data: no true model.",
        citation="Keys & Foster (1998), SEG Open File Publications No. 4, DOI 10.1190/1.9781560802082.ch1",
        license="Data: public domain (SEG wiki terms of use). Starting vp: CC-BY-4.0 (S. Wang, 2026).",
        kind="download", redistributable=True, tags=["2d", "marine", "field", "data"],
    ))


_register_all()
