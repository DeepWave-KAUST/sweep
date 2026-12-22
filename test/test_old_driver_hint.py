"""A torch built for a newer CUDA than the driver supports sees no GPU without
an error (``pip install sweepx`` brings PyPI's CUDA 13 torch, which needs driver
R580).  sweep says why and gives the command that fixes it:

* ``jit.old_driver_hint()`` -- the message, or None when this is not the case;
* ``jit.can_build()``       -- carries it in the "no CUDA GPU is visible" reason;
* the host core's first load warns once (the silent CPU run the user did not mean).

Everything is faked (torch's CUDA release, the driver, device visibility): the
host's GPU and driver decide nothing here.
"""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from sweep.backend.c import jit, loader   # noqa: E402


@pytest.fixture
def box(monkeypatch):
    """torch built for CUDA 13.0, a driver that supports CUDA 12.4, no GPU visible."""
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(jit, "_driver_cuda_version", lambda: (12, 4))

    def drive(torch_cuda=None, driver="keep", visible=None):
        if torch_cuda is not None:
            monkeypatch.setattr(torch.version, "cuda", torch_cuda)
        if driver != "keep":
            monkeypatch.setattr(jit, "_driver_cuda_version", lambda: driver)
        if visible is not None:
            monkeypatch.setattr(torch.cuda, "is_available", lambda: visible)
    return drive


class TestMessage:
    def test_cuda13_torch_on_a_cuda12_driver_gets_the_fix(self, box):
        msg = jit.old_driver_hint()
        assert msg is not None
        assert "torch is built for CUDA 13.0" in msg and "supports only CUDA 12.4" in msg, msg
        assert "pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu126" in msg, msg
        assert "--index-url https://mirrors.nju.edu.cn/pytorch/whl/cu126" in msg, msg
        assert "R580" in msg, msg                  # the other way out: a driver CUDA 13 runs on

    @pytest.mark.parametrize("driver, tag", [
        ((12, 0), "cu126"), ((12, 4), "cu126"), ((12, 6), "cu126"), ((12, 7), "cu126"),
        ((12, 8), "cu128"), ((12, 9), "cu129")])
    def test_wheel_tag_follows_the_driver(self, box, driver, tag):
        """A newer card on a CUDA 12.8+ driver needs the build that carries its
        kernels (cu126 has no Blackwell); an older driver gets the oldest tag."""
        box(driver=driver)
        msg = jit.old_driver_hint()
        assert f"whl/{tag}\n" in msg and f"whl/{tag})" in msg, msg
        for other in {"cu126", "cu128", "cu129"} - {tag}:
            assert other not in msg, msg

    @pytest.mark.parametrize("torch_cuda, r", [("13.0", "R580"), ("12.6", "R525")])
    def test_cuda11_driver_has_no_pip_fix(self, box, torch_cuda, r):
        """No torch build gets a sweep core below CUDA 12, so no pip command helps:
        the driver does, or CUDA forward compatibility on a data-centre GPU, which
        the message hands to the installation page."""
        box(torch_cuda=torch_cuda, driver=(11, 4))
        msg = jit.old_driver_hint()
        assert "supports only CUDA 11.4" in msg and f"{r} or newer" in msg, msg
        assert "pip install" not in msg, msg
        assert "data-centre GPU" in msg and "forward compatibility" in msg, msg
        assert msg.endswith(jit._DOC_OLD_DRIVER), msg

    def test_cuda12_driver_does_not_point_at_forward_compatibility(self, box):
        """A 12.x driver runs a CUDA 12 torch as it is: the pip command is the fix."""
        assert "forward compatibility" not in jit.old_driver_hint()

    def test_the_documented_section_exists(self):
        """The message links an anchor; its heading must be on the installation page
        (python-markdown's slug of 'Driver older than R525')."""
        page = Path(__file__).resolve().parents[1] / "docs" / "getting-started" / "installation.md"
        if not page.is_file():
            pytest.skip("docs/ is not part of this install")
        assert jit._DOC_OLD_DRIVER.endswith("/getting-started/installation/#driver-older-than-r525")
        assert "\n## Driver older than R525\n" in page.read_text(encoding="utf-8")

    def test_cuda12_torch_on_a_cuda11_driver(self, box):
        box(torch_cuda="12.6", driver=(11, 8))
        assert "torch is built for CUDA 12.6" in jit.old_driver_hint()


class TestNotThisCase:
    """Anything else stays quiet: a wrong hint is worse than none."""

    @pytest.mark.parametrize("torch_cuda, driver", [
        ("13.0", (13, 0)), ("13.0", (13, 2)), ("12.6", (12, 6)), ("12.8", (12, 4)),
        ("12.6", (13, 0))])
    def test_driver_supports_torchs_major(self, box, torch_cuda, driver):
        """CUDA minor-version compatibility: a 12.x torch runs on any 12.y driver."""
        box(torch_cuda=torch_cuda, driver=driver)
        assert jit.old_driver_hint() is None

    def test_driver_unknown(self, box):
        """No libcuda (a CPU node): there is no driver to blame."""
        box(driver=None)
        assert jit.old_driver_hint() is None

    def test_cpu_only_torch(self, box, monkeypatch):
        monkeypatch.setattr(torch.version, "cuda", None)
        assert jit.old_driver_hint() is None

    def test_gpu_visible(self, box):
        """torch sees a device, so whatever the versions say, it works."""
        box(visible=True)
        assert jit.old_driver_hint() is None

    def test_hint_does_not_probe_the_gpu_when_the_driver_is_fine(self, box, monkeypatch):
        box(driver=(13, 0))

        def boom():
            raise AssertionError("torch.cuda.is_available() asked for a driver that fits")
        monkeypatch.setattr(torch.cuda, "is_available", boom)
        assert jit.old_driver_hint() is None


class TestWhereItSpeaks:
    def test_can_build_reason_carries_it(self, box):
        ok, why = jit.can_build()
        assert not ok
        assert why.startswith("no CUDA GPU is visible: torch is built for CUDA 13.0"), why
        assert "cu126" in why

    def test_can_build_reason_unchanged_otherwise(self, box):
        box(driver=None)
        assert jit.can_build() == (False, "no CUDA GPU is visible")

    @pytest.fixture
    def stubbed_loader(self, monkeypatch):
        """core_lib with the dlopen/ABI steps stubbed: this test is about what
        the first load of each kind says, not about a library."""
        monkeypatch.setattr(loader, "_libs", {})
        monkeypatch.setattr(loader, "_lib", None)
        monkeypatch.setattr(loader, "_resolve", lambda kind: f"/nonexistent/{kind}.so")
        monkeypatch.setattr(loader, "_dlopen", lambda kind, path: object())
        for name in ("_declare", "_check_abi", "_check_device", "_check_same_table"):
            monkeypatch.setattr(loader, name, lambda *a, **k: None)

    def test_first_host_core_load_warns_once(self, box, stubbed_loader):
        with pytest.warns(RuntimeWarning, match=r"running on the CPU: torch is built for CUDA 13\.0") as rec:
            loader.core_lib("cpu")
            loader.core_lib("cpu")                 # cached: no second load, no second warning
        assert len(rec) == 1, [str(w.message) for w in rec]
        assert "cu126" in str(rec[0].message)

    def test_cuda_core_load_does_not_warn(self, box, stubbed_loader, recwarn):
        loader.core_lib("cuda")
        assert not [w for w in recwarn if "NVIDIA driver" in str(w.message)]

    def test_no_warning_when_the_driver_is_fine(self, box, stubbed_loader, recwarn):
        box(driver=(13, 0))
        loader.core_lib("cpu")
        assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)
                    and "running on the CPU" in str(w.message)]

    def test_a_process_without_torch_is_not_asked(self, box, monkeypatch, recwarn):
        """The torch-free use of the core must not import torch for a hint."""
        monkeypatch.delitem(sys.modules, "torch")
        loader._warn_old_driver()
        assert not [w for w in recwarn if "running on the CPU" in str(w.message)]

    def test_a_failing_probe_never_breaks_the_load(self, box, stubbed_loader, monkeypatch):
        def broken():
            raise OSError("libcuda exploded")
        monkeypatch.setattr(jit, "old_driver_hint", broken)
        assert loader.core_lib("cpu") is not None
