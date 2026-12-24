"""Read single members of a large zip archive over HTTP byte ranges.

Some open data sets are published as one archive of tens of gigabytes. Only its
central directory (names, offsets, CRC-32 of every member) is downloaded up
front; it is pinned by sha256, so the CRC-32 it lists pins every member in turn.
"""

from __future__ import annotations

import io
import os
import shutil
import struct
import subprocess
import tempfile
import zipfile
import zlib
from pathlib import Path
from typing import Iterable

from sweep.datasets import _cache

_DEFLATE64 = 9
_GAP = 1 << 20          # members closer than this are fetched in one request
_BLOCK = 1 << 20
_ATTEMPTS = 3


class _Tail(io.RawIOBase):
    """The last bytes of a file, addressed by their offsets in the whole file."""

    def __init__(self, tail: bytes, size: int):
        self._tail, self._size, self._pos = tail, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self._pos

    def seek(self, offset, whence=0):
        self._pos = (0, self._pos, self._size)[whence] + offset
        return self._pos

    def readinto(self, b):
        start = self._pos - (self._size - len(self._tail))
        if start < 0:
            raise OSError("read outside the downloaded directory of the archive")
        chunk = self._tail[start:start + len(b)]
        b[:len(chunk)] = chunk
        self._pos += len(chunk)
        return len(chunk)


def _crc(path: Path) -> int:
    crc = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            crc = zlib.crc32(chunk, crc)
    return crc


class _Stream:
    """``read(n)`` returning exactly ``n`` bytes from an iterator of chunks."""

    def __init__(self, chunks, bar=None):
        self._chunks, self._buf, self._bar = iter(chunks), b"", bar

    def read(self, n: int) -> bytes:
        parts = [self._buf[:n]]
        self._buf, got = self._buf[n:], len(parts[0])
        while got < n:
            chunk = next(self._chunks, b"")
            if not chunk:
                raise OSError("the transfer ended early")
            if self._bar is not None:
                self._bar.update(len(chunk))
            take = chunk[:n - got]
            self._buf = chunk[len(take):]
            parts.append(take)
            got += len(take)
        return b"".join(parts)


def _get_range(url: str, start: int, stop: int):
    """The streamed response holding bytes ``start`` to ``stop`` (excluded) of ``url``."""
    try:
        import requests
    except ImportError as e:  # pragma: no cover - trivial guard
        raise ImportError("Downloading data sets needs `requests` and `tqdm`. "
                          "Install with `pip install sweep-solver[datasets]`.") from e
    r = requests.get(url, stream=True, timeout=60, headers={"Range": f"bytes={start}-{stop - 1}"})
    try:
        r.raise_for_status()
        if r.status_code != 206:
            raise OSError(f"{url}: the host ignored the byte range (status {r.status_code})")
    except OSError:
        r.close()
        raise
    return r


def fetch_blocks(url: str, path: Path, folder: Path, blocks, *, size: int, start: int, length: int, crc32) -> list:
    """The records ``blocks`` of a file of equal-length records, as ``bytes``.

    Record ``i`` is the ``length`` bytes at ``start + i * length`` and must have the CRC-32 ``crc32[i]``. It is
    read from the complete file of ``size`` bytes if that is at ``path``, else from ``folder``, where each
    record is kept once downloaded.
    """
    path, folder, out = Path(path), Path(folder), {}
    if path.exists() and path.stat().st_size == size:
        with open(path, "rb") as f:
            for i in dict.fromkeys(blocks):
                f.seek(start + i * length)
                out[i] = f.read(length)
                if zlib.crc32(out[i]) != crc32[i]:
                    raise OSError(f"{path}: record {i} does not match its CRC-32")
        return [out[i] for i in blocks]
    files = {i: folder / f"record_{i:05d}" for i in blocks}
    for i, p in files.items():
        if p.exists() and zlib.crc32(body := p.read_bytes()) == crc32[i]:
            out[i] = body
    todo = [i for i in files if i not in out]
    if todo:
        from tqdm.auto import tqdm

        folder.mkdir(parents=True, exist_ok=True)
        with tqdm(total=len(todo) * length, unit="B", unit_scale=True, desc=path.name) as bar:
            for i in todo:
                for attempt in range(_ATTEMPTS):
                    try:
                        with _get_range(url, start + i * length, start + (i + 1) * length) as r:
                            body = b"".join(r.iter_content(chunk_size=_BLOCK))
                        if zlib.crc32(body) != crc32[i]:
                            raise OSError(f"record {i}: CRC-32 mismatch ({len(body)} of {length} bytes)")
                        break
                    except OSError as e:
                        if attempt == _ATTEMPTS - 1:
                            raise OSError(f"could not read record {i} from {url}: {e}\nIf you have the complete "
                                          f"file, place it at {path} and load again.") from e
                tmp = files[i].with_name(f"{files[i].name}.{os.getpid()}.part")
                tmp.write_bytes(body)
                os.replace(tmp, files[i])
                out[i] = body
                bar.update(length)
    return [out[i] for i in blocks]


class RemoteZip:
    """A zip archive at ``url``, or the complete archive itself if it is at ``path``.

    ``size`` is the length of the archive and ``directory_start`` the offset of
    its central directory; the bytes from there to the end must match
    ``directory_sha256``.
    """

    def __init__(self, url: str, path: Path, *, size: int, directory_start: int, directory_sha256: str):
        self.url, self.path, self.size = url, Path(path), size
        self.local = self.path.exists() and self.path.stat().st_size == size
        directory = self.path.with_name(self.path.name + ".directory")
        if self.local:
            with open(self.path, "rb") as f:
                f.seek(directory_start)
                tail = f.read()
        elif directory.exists() and _cache.checksum_error(directory, sha256=directory_sha256) is None:
            tail = directory.read_bytes()
        else:
            with self._get(directory_start, size) as r:
                tail = b"".join(r.iter_content(chunk_size=_BLOCK))
        bad = _cache._digests_of(tail, sha256=directory_sha256)
        if bad is not None:
            raise OSError(f"{self.path.name}: the directory of the archive does not match: {bad}")
        if not self.local and not directory.exists():
            tmp = directory.with_name(f"{directory.name}.{os.getpid()}.part")
            tmp.write_bytes(tail)
            os.replace(tmp, directory)
        with zipfile.ZipFile(_Tail(tail, size)) as zf:
            infos = [i for i in zf.infolist() if not i.is_dir()]
            offsets = sorted(i.header_offset for i in zf.infolist())
        self.members = {i.filename: i for i in infos}
        self._end = dict(zip(offsets, offsets[1:] + [directory_start]))

    def _get(self, start: int, stop: int):
        return _get_range(self.url, start, stop)

    def fetch(self, names: Iterable[str], folder: Path) -> list[Path]:
        """Extract the named members into ``folder`` (kept there, CRC-checked on every call)."""
        folder = Path(folder)
        infos = [self.members[n] for n in names]
        paths = [folder / Path(i.filename).name for i in infos]
        todo = {}
        for i, p in zip(infos, paths):
            if not (p.exists() and p.stat().st_size == i.file_size and _crc(p) == i.CRC):
                todo[i.header_offset] = (i, p)
        if todo:
            if any(i.compress_type == _DEFLATE64 for i, _ in todo.values()) and shutil.which("unzip") is None:
                raise OSError(f"{self.path.name} is compressed with Deflate64, which Python cannot read: "
                              "install the `unzip` program and load again")
            folder.mkdir(parents=True, exist_ok=True)
            self._extract([todo[o] for o in sorted(todo)])
        return paths

    def _extract(self, todo) -> None:
        if self.local:
            with open(self.path, "rb") as f:
                for i, p in todo:
                    f.seek(i.header_offset)
                    self._unpack(f, i, p)
            return
        from tqdm.auto import tqdm

        failures = 0
        with tqdm(total=sum(i.compress_size for i, _ in todo), unit="B", unit_scale=True, desc=self.path.name) as bar:
            while todo:
                n = 1  # as many members as follow one another
                while n < len(todo) and todo[n][0].header_offset - self._end[todo[n - 1][0].header_offset] < _GAP:
                    n += 1
                done = 0
                try:
                    with self._get(todo[0][0].header_offset, self._end[todo[n - 1][0].header_offset]) as r:
                        stream = _Stream(r.iter_content(chunk_size=_BLOCK), bar)
                        pos = todo[0][0].header_offset
                        for i, p in todo[:n]:
                            while pos < i.header_offset:
                                pos += len(stream.read(min(_BLOCK, i.header_offset - pos)))
                            pos += self._unpack(stream, i, p)
                            done += 1
                except OSError as e:
                    failures = 1 if done else failures + 1
                    if failures == _ATTEMPTS:
                        raise OSError(f"could not read {todo[done][0].filename} from {self.url}: {e}\nIf you have the "
                                      f"complete archive, place it at {self.path} and load again.") from e
                todo = todo[done:]

    @staticmethod
    def _unpack(stream, info: zipfile.ZipInfo, dest: Path) -> int:
        """Write one member, CRC-checked, from a stream at its local header; return the bytes consumed."""
        head = stream.read(30)
        if head[:4] != b"PK\3\4":
            raise OSError(f"no zip member at the offset of {info.filename}")
        skip = sum(struct.unpack("<HH", head[26:30]))
        stream.read(skip)
        tmp = dest.with_name(f"{dest.name}.{os.getpid()}.part")
        left = info.compress_size
        try:
            if info.compress_type == _DEFLATE64:
                _unzip(stream, info, tmp)
            else:
                if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                    raise OSError(f"{info.filename}: zip compression {info.compress_type} is not supported")
                inflate = zlib.decompressobj(-15) if info.compress_type == zipfile.ZIP_DEFLATED else None
                with open(tmp, "wb") as f:
                    while left:
                        chunk = stream.read(min(_BLOCK, left))
                        if not chunk:
                            raise OSError(f"{info.filename}: the archive ended early")
                        left -= len(chunk)
                        f.write(inflate.decompress(chunk) if inflate else chunk)
                    if inflate:
                        f.write(inflate.flush())
            if tmp.stat().st_size != info.file_size or _crc(tmp) != info.CRC:
                raise OSError(f"{info.filename}: CRC-32 mismatch")
            os.replace(tmp, dest)
        except zlib.error as e:
            raise OSError(f"{info.filename}: {e}") from e
        finally:
            tmp.unlink(missing_ok=True)
        return 30 + skip + info.compress_size


def _unzip(stream, info: zipfile.ZipInfo, dest: Path) -> None:
    """Decompress a Deflate64 member with the ``unzip`` program, through an archive holding only it."""
    name = b"member"
    fields = (info.compress_type, 0, 0, info.CRC, info.compress_size, info.file_size, len(name))
    local = b"PK\3\4" + struct.pack("<HHHHHIIIHH", 21, 0, *fields, 0) + name
    central = b"PK\1\2" + struct.pack("<HHHHHHIIIHHHHHII", 21, 21, 0, *fields, 0, 0, 0, 0, 0, 0) + name
    with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".zip") as z:
        z.write(local)
        left = info.compress_size
        while left:
            left -= z.write(stream.read(min(_BLOCK, left)))
        start = len(local) + info.compress_size
        z.write(central + b"PK\5\6" + struct.pack("<HHHHIIH", 0, 0, 1, 1, len(central), start, 0))
        z.flush()
        with open(dest, "wb") as f:
            run = subprocess.run(["unzip", "-p", z.name], stdout=f, stderr=subprocess.PIPE)
    if run.returncode:
        raise OSError(f"{info.filename}: unzip failed: {run.stderr.decode(errors='replace').strip()}")
