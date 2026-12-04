"""The core builds on Windows: MSVC flags, Windows quoting, a DLL -- and the
POSIX build does not move while that is being taught.

The torch-free core is compiled by sweep's own ninja graph (``jit._core_ninja``)
rather than torch's ``cpp_extension``, so nothing adds MSVC's ``/MD /EHsc`` for
it any more, and every flag it writes goes to nvcc and on to cl.exe / link.exe
verbatim.  The defects this guards were all of that kind: GNU spellings
(``-fPIC``, ``-fvisibility=hidden``, ``-Wno-...``, ``-l:libcufft.so.11``),
POSIX shell quoting (``shlex.quote``'s single quotes are literal characters to
CreateProcess), Linux file names (``libsweep_core.so``, ``bin/nvcc``,
``libcufft.so.<n>``, ``libcuda.so.1``), an rpath Windows does not have, and
ninja build lines that never escaped a drive colon.

The reverse guarantee matters as much: the POSIX ``build.ninja`` carries the
numerics of every gate baseline, so it is pinned below byte for byte, the
expectation generated from the unmodified dev tree with the same fixed inputs.

Unit tests only: no compiler, no GPU.  The Windows branch is reached on Linux
by flipping ``jit._WIN``; the real Windows build is verified separately.
"""
from __future__ import annotations

import ctypes
import importlib
import sys
from pathlib import Path

import pytest

from sweep.backend.c import jit, loader

ROOT = Path(__file__).resolve().parents[1]

# GNU-only spellings that cl.exe / link.exe reject or silently ignore.
GNU_ONLY = ("-fPIC", "-fvisibility", "-Wno-", "-Wl,", "-l:", "-rpath", "'")

POSIX_EXPECT = "nvcc = /usr/local/cuda/bin/nvcc\ncflags = -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ -gencode=arch=compute_89,code=sm_89 --expt-relaxed-constexpr --compiler-options '-fPIC' -O3 --use_fast_math -Xcompiler=-Wno-deprecated-declarations -Xcompiler=-fvisibility=hidden -std=c++17 -I/build/stage -I/usr/local/cuda/include\n\nrule nvcc\n  command = $nvcc --generate-dependencies-with-compile --dependency-output $out.d $cflags -c $in -o $out\n  depfile = $out.d\n  deps = gcc\n\nrule link\n  command = $nvcc -shared -o $out $in -L/site/nvidia/cufft/lib -Xlinker -l:libcufft.so.11\n\nbuild cuda_common_capi.o: nvcc /build/stage/cuda/common/cuda_common_capi.cu\nbuild a b.o: nvcc '/build/stage/cuda/equations/acoustic2d/a b.cu'\n\nbuild libsweep_core.so: link cuda_common_capi.o a b.o\n\ndefault libsweep_core.so\n"


@pytest.fixture
def fixed_inputs(monkeypatch):
    """The inputs _core_ninja reads besides its arguments, pinned."""
    monkeypatch.setattr(jit, "_gencode_flags", lambda: ["-gencode=arch=compute_89,code=sm_89"])
    monkeypatch.setattr(jit, "_nvidia_pip_libs", lambda major=None: ["/site/nvidia/cufft/lib"])
    monkeypatch.setattr(jit, "_build_major", lambda cuda_home: 12)


class TestPosixUnchanged:
    @pytest.mark.skipif(sys.platform == "win32",
                        reason="pins the build.ninja a POSIX host writes (os.path.join's '/')")
    def test_core_ninja_is_byte_identical_to_dev(self, monkeypatch, fixed_inputs):
        monkeypatch.setattr(jit, "_WIN", False)
        monkeypatch.setattr(jit, "_cufft_link_flag", lambda cuda_home: "-l:libcufft.so.11")
        text = jit._core_ninja(Path("/build/core"),
                               ["/build/stage/cuda/common/cuda_common_capi.cu",
                                "/build/stage/cuda/equations/acoustic2d/a b.cu"],
                               ["/build/stage", "/usr/local/cuda/include"],
                               "/usr/local/cuda")
        assert text == POSIX_EXPECT

    def test_posix_core_flags_are_pinned(self):
        assert jit._CORE_FLAGS == [
            "--expt-relaxed-constexpr", "--compiler-options", "'-fPIC'", "-O3",
            "--use_fast_math", "-Xcompiler=-Wno-deprecated-declarations",
            "-Xcompiler=-fvisibility=hidden", "-std=c++17"]

    @pytest.mark.parametrize("win,core,nvcc,shim", [
        (False, "libsweep_core.so", "nvcc", ".so"),
        (True, "sweep_core.dll", "nvcc.exe", ".pyd")])
    def test_platform_names(self, monkeypatch, win, core, nvcc, shim):
        monkeypatch.setattr(jit, "_WIN", win)
        assert (jit.core_filename(), jit._nvcc_name(), jit._shim_ext()) == (core, nvcc, shim)


CUDA_WIN = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
STAGE_WIN = r"C:\Users\John Doe\AppData\Local\torch_extensions\Cache\sweep_C\csrc_stage"


@pytest.fixture
def win_ninja(monkeypatch, fixed_inputs):
    monkeypatch.setattr(jit, "_WIN", True)
    monkeypatch.setattr(jit, "_nvidia_pip_libs", lambda major=None: [r"C:\py\Lib\site-packages\nvidia\cufft\lib\x64"])
    text = jit._core_ninja(Path("core"),
                           [STAGE_WIN + r"\cuda\common\cuda_common_capi.cu"],
                           [STAGE_WIN, CUDA_WIN + r"\include"], CUDA_WIN)
    return {ln.split(" = ", 1)[0]: ln for ln in text.splitlines()}, text


class TestWindowsCoreNinja:
    def test_builds_a_dll(self, win_ninja):
        _, text = win_ninja
        assert "build sweep_core.dll: link " in text
        assert "default sweep_core.dll" in text
        assert "libsweep_core.so" not in text

    def test_compile_flags_are_msvc(self, win_ninja):
        """/utf-8 included: measured on a zh-CN (GBK) Windows, a core built
        without it compiles but carries silently rewritten string literals
        ("FS \u2014 follow" -> "FS \xe2\x80?fol"), under 1792 C4819 warnings."""
        lines, _ = win_ninja
        cflags = lines["cflags"]
        assert [g for g in GNU_ONLY if g in cflags] == []
        for f in ("-Xcompiler=/MD", "-Xcompiler=/EHsc", "-Xcompiler=/utf-8", "-Xcompiler=/wd4996"):
            assert f in cflags, f

    def test_numerics_match_posix(self, win_ninja):
        """Same defines, gencode and numerics flags as the Linux core: only the
        host-compiler plumbing differs."""
        lines, _ = win_ninja
        cflags = lines["cflags"]
        for f in jit._CORE_DEFINES + ["-gencode=arch=compute_89,code=sm_89", "-O3",
                                      "--use_fast_math", "--expt-relaxed-constexpr", "-std=c++17"]:
            assert f in cflags, f

    def test_paths_with_spaces_are_quoted_for_createprocess(self, win_ninja):
        lines, _ = win_ninja
        assert lines["nvcc"] == 'nvcc = "' + CUDA_WIN + r'\bin\nvcc.exe"'
        assert '"-I' + CUDA_WIN + r'\include"' in lines["cflags"]

    def test_build_lines_escape_drive_colon_and_spaces(self, win_ninja):
        _, text = win_ninja
        build = [ln for ln in text.splitlines() if ln.startswith("build cuda_common_capi.o")]
        assert len(build) == 1
        assert "C$:" in build[0] and "John$ Doe" in build[0]
        src = build[0].split(": nvcc ", 1)[1]
        assert ":" not in src.replace("$:", "")

    def test_link_uses_import_library_and_no_rpath(self, win_ninja):
        _, text = win_ninja
        link = [ln for ln in text.splitlines() if "-shared" in ln][0]
        assert "-lcufft" in link
        assert [g for g in GNU_ONLY if g in link] == []

    def test_link_step_uses_the_dll_crt_too(self, win_ninja):
        """Measured on Windows 10 / MSVC 14.44 / nvcc 12.8: nvcc links through
        cl.exe, which defaults to /MT unless told otherwise, so without /MD on
        the link line the /MD objects meet the static CRT -- LNK4098 and
        2396 unresolved __imp_* symbols (fminf, getenv, _wassert...)."""
        _, text = win_ninja
        link = [ln for ln in text.splitlines() if "-shared" in ln][0]
        assert "-Xcompiler=/MD" in link

    def test_link_refuses_cudart_static_crt(self, win_ninja):
        """cudart_static.lib carries /DEFAULTLIB:LIBCMT (built /MT); without
        refusing it the DLL holds two CRTs (LNK4098), two heaps."""
        _, text = win_ninja
        link = [ln for ln in text.splitlines() if "-shared" in ln][0]
        assert "-Xlinker=/NODEFAULTLIB:LIBCMT" in link

    def test_objects_are_obj(self, win_ninja):
        """cl.exe warns D9024 for every ".o" it is handed at link time."""
        _, text = win_ninja
        assert "build cuda_common_capi.obj: nvcc " in text
        assert ".o " not in text.split("build sweep_core.dll: link", 1)[1] + " "


class TestSourceStamp:
    """The stamp decides whether a cached core is reused without a toolkit.
    Measured: with the Windows flags missing from it, changing the link line
    reused the old DLL in 4 s -- no ninja step ran at all."""

    def test_windows_stamp_covers_its_compile_and_link_flags(self, monkeypatch):
        monkeypatch.setattr(jit, "_WIN", True)
        monkeypatch.setattr(jit, "_gencode_flags", lambda: ["-gencode=arch=compute_89,code=sm_89"])
        base = jit._source_stamp()
        monkeypatch.setattr(jit, "_LINK_FLAGS_WIN", jit._LINK_FLAGS_WIN + ["-Xlinker=/X"])
        assert jit._source_stamp() != base
        monkeypatch.setattr(jit, "_CORE_FLAGS_WIN", jit._CORE_FLAGS_WIN + ["-Xcompiler=/X"])
        assert jit._source_stamp() != base

    def test_posix_stamp_ignores_the_windows_lists(self, monkeypatch):
        monkeypatch.setattr(jit, "_WIN", False)
        monkeypatch.setattr(jit, "_gencode_flags", lambda: ["-gencode=arch=compute_89,code=sm_89"])
        base = jit._source_stamp()
        monkeypatch.setattr(jit, "_LINK_FLAGS_WIN", ["changed"])
        monkeypatch.setattr(jit, "_CORE_FLAGS_WIN", ["changed"])
        assert jit._source_stamp() == base


class TestWindowsRuntimeNames:
    @pytest.mark.parametrize("major,dll", [(12, "cufft64_11.dll"), (13, "cufft64_12.dll"), (11, None)])
    def test_cufft_dll(self, major, dll):
        assert jit._cufft_dll(major) == dll

    def test_cufft_link_flag_is_the_import_library(self, monkeypatch):
        monkeypatch.setattr(jit, "_WIN", True)
        assert jit._cufft_link_flag(CUDA_WIN) == "-lcufft"

    def test_pip_import_libs_reach_x64(self, monkeypatch, tmp_path):
        (tmp_path / "cufft" / "lib" / "x64").mkdir(parents=True)
        (tmp_path / "cufft" / "bin").mkdir()
        monkeypatch.setattr(jit, "_nvidia_pip_roots", lambda: [str(tmp_path)])
        monkeypatch.setattr(jit, "_WIN", True)
        libs = jit._nvidia_pip_libs()
        assert libs[0] == str(tmp_path / "cufft" / "lib" / "x64")
        assert jit._nvidia_pip_bins() == [str(tmp_path / "cufft" / "bin")]
        monkeypatch.setattr(jit, "_WIN", False)
        assert jit._nvidia_pip_libs() == [str(tmp_path / "cufft" / "lib")]

    def test_cuda_home_found_through_nvcc_exe(self, monkeypatch, tmp_path):
        """CUDA_PATH, which the Windows toolkit installer always sets, names a
        dir holding bin/nvcc.exe -- a bare bin/nvcc never exists there."""
        (tmp_path / "bin").mkdir()
        (tmp_path / "bin" / "nvcc.exe").write_text("")
        monkeypatch.setattr(jit, "_WIN", True)
        monkeypatch.setattr(jit, "_cuda_home_cache", False)
        monkeypatch.setattr(jit, "_nvcc_version", lambda nvcc: (12, 8))
        monkeypatch.setattr(jit, "_torch_cuda_major", lambda: 12)
        monkeypatch.delenv("CUDA_HOME", raising=False)
        monkeypatch.setenv("CUDA_PATH", str(tmp_path))
        assert jit._find_cuda_home() == str(tmp_path)

    def test_build_dir_is_torchs_windows_cache(self, monkeypatch, tmp_path):
        monkeypatch.setattr(jit, "_WIN", True)
        monkeypatch.delenv("TORCH_EXTENSIONS_DIR", raising=False)
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
        monkeypatch.setattr(jit, "_torch_cuda_version", lambda: "12.8")
        py = f"py{sys.version_info.major}{sys.version_info.minor}"
        assert jit._build_dir() == (tmp_path / "torch_extensions" / "torch_extensions"
                                    / "Cache" / f"{py}_cu128" / "sweep_C")


class TestLoaderOnWindows:
    """Windows names only the DLL asked for in a failed load ("or one of its
    dependencies"), never the missing one, so the toolkit-cuFFT retry cannot
    wait for the word "libcufft" there."""

    def _arm(self, monkeypatch, win):
        calls, attempts = [], []
        monkeypatch.setattr(jit, "_WIN", win)
        monkeypatch.setattr(loader, "_lib", None)
        monkeypatch.setattr(loader, "_libs", {})
        monkeypatch.setattr(jit, "core_path", lambda: Path("C:/x/sweep_core.dll"))
        monkeypatch.setattr(jit, "_find_cuda_home", lambda: CUDA_WIN)
        monkeypatch.setattr(jit, "_preload_cufft", lambda home: calls.append(home))
        monkeypatch.setattr(loader, "_declare", lambda lib, path="": None)
        monkeypatch.setattr(loader, "_check_abi", lambda lib, path: None)
        monkeypatch.setattr(loader, "_check_device", lambda lib, kind, path: None)

        def fake_cdll(path, mode=0):
            attempts.append(path)
            if len(attempts) == 1:
                raise OSError("Could not find module 'C:/x/sweep_core.dll' (or one of "
                              "its dependencies). Try using the full path with constructor syntax.")
            return object()
        monkeypatch.setattr(ctypes, "CDLL", fake_cdll)
        return calls, attempts

    def test_windows_retries_with_the_toolkit_cufft(self, monkeypatch):
        calls, attempts = self._arm(monkeypatch, win=True)
        assert loader.core_lib() is not None
        assert calls == [None, CUDA_WIN] and len(attempts) == 2

    def test_posix_still_reraises_a_non_cufft_error(self, monkeypatch):
        calls, _ = self._arm(monkeypatch, win=False)
        with pytest.raises(OSError):
            loader.core_lib()
        assert calls == [None]


class TestMsvcEnvironment:
    """nvcc needs cl.exe on PATH; a plain cmd has none.  Measured: building
    from one failed with "nvcc fatal : Cannot find compiler 'cl.exe' in PATH"
    once per translation unit."""

    def test_off_windows_and_in_a_developer_prompt_nothing_changes(self, monkeypatch):
        monkeypatch.setattr(jit, "_WIN", False)
        assert jit._msvc_env() is None
        monkeypatch.setattr(jit, "_WIN", True)
        monkeypatch.setenv("VSCMD_ARG_TGT_ARCH", "x64")
        assert jit._msvc_env() is None

    def test_vcvars_environment_is_captured(self, monkeypatch, tmp_path):
        import subprocess
        bat = tmp_path / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
        bat.parent.mkdir(parents=True)
        bat.write_text("")
        monkeypatch.setattr(jit, "_WIN", True)
        monkeypatch.delenv("VSCMD_ARG_TGT_ARCH", raising=False)
        monkeypatch.setattr(jit.shutil, "which", lambda name: None)
        seen = []

        class R:
            def __init__(self, stdout): self.stdout = stdout

        def fake_run(cmd, **kw):
            seen.append(cmd)
            if isinstance(cmd, list):                       # vswhere
                return R(str(tmp_path) + "\n")
            return R("PATH=C:\\VC\\bin;C:\\cuda\\bin\r\nVSCMD_ARG_TGT_ARCH=x64\r\n"
                     "USERNAME=\u738b\r\n".encode("utf-16-le"))
        monkeypatch.setattr(subprocess, "run", fake_run)
        env = jit._msvc_env()
        assert env["VSCMD_ARG_TGT_ARCH"] == "x64"
        assert env["USERNAME"] == "\u738b", "non-ASCII must survive (cmd /u, UTF-16)"
        # the vcvars call must not open with a quote (cmd /c would strip it)
        assert seen[1].startswith("cmd /u /c call \"")


class TestPackaging:
    def test_wheel_tag_for_windows(self, monkeypatch):
        sys.path.insert(0, str(ROOT))
        build_config = importlib.import_module("build_config")
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr(build_config.platform, "machine", lambda: "AMD64")
        assert build_config.host_wheel_platform() == "win_amd64"

    def test_gcc_attributes_stay_guarded(self):
        """MSVC has no __attribute__.  The two in the CUDA core's sources sit
        behind a guard that excludes _WIN32 (capi.h's visibility under #else,
        module.cpp's glibc shim); a third one is a new MSVC build break until
        it gets one too.  csrc/host is left out: the host (CPU) core is built
        by g++ / clang++ only and is not offered on Windows.
        Counted per file, not by line number, so edits elsewhere don't trip it."""
        hits: dict[str, int] = {}
        host = ROOT / "src" / "sweep" / "csrc" / "host"
        for p in (ROOT / "src" / "sweep" / "csrc").rglob("*"):
            if p.suffix in {".cu", ".cuh", ".h", ".cpp"} and host not in p.parents:
                for ln in p.read_text(encoding="utf-8").splitlines():
                    if "__attribute__" in ln and not ln.lstrip().startswith("//"):
                        k = p.relative_to(ROOT).as_posix()
                        hits[k] = hits.get(k, 0) + 1
        assert hits == {"src/sweep/csrc/bindings/module.cpp": 1,
                        "src/sweep/csrc/core/capi.h": 1}, hits
        # ...and module.cpp's really is inside the guard, not just near it
        text = (ROOT / "src/sweep/csrc/bindings/module.cpp").read_text(encoding="utf-8")
        guard = text.index("#if defined(__GNUC__) && !defined(_WIN32)")
        attr = text.index("__attribute__((weak))")
        assert guard < attr < text.index("#endif", guard)
