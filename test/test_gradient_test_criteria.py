"""Tests of impl='c' gradients bound them by a relative error, not by a cosine alone.

A cosine ignores the scale and admits an error orthogonal to the reference:
cos >= 1 - 1e-4 admits 1.4%. The impl='c' tests that bounded their gradients that way,
against eager float32 and at sources of 1e10 to 1e12, missed the CUDA core's flush to
zero for months (test/sem/test_sem_c_gradient_scale.py tells the story). A test file
that runs impl='c' and differentiates is to compare its gradients by a relative error --
against eager float64 where it can, at a unit source in SI units -- and may add a cosine.

COSINE_ONLY lists the files that did not when this check was written. It fails on a
file that joins them and on one that has left (take it off the list). The check reads
the source (regular expressions, like a linter), so it runs anywhere, without a GPU.
"""
from __future__ import annotations

import re
from pathlib import Path

TEST_ROOT = Path(__file__).resolve().parent

RUNS_C = re.compile(r"""impl\s*=\s*["']c["']|["']c["']\s*,\s*["']eager["']|IMPL_C|impl == ["']c["']"""
                    r"""|_C_ROUTES|C_SUPPORTED|backend=["']c["']|SEMCudaPropagator""")
DIFFERENTIATES = re.compile(r"\.grad\b|autograd\.grad|backward\(")
COSINE = re.compile(r"cos(ine)?(_sim(ilarity)?)?\s*\(|\bcos\s*[<>=]|cosine|_cos\b")
RELATIVE = re.compile(r"_rel\s*\(|rel_l2|relative|\.norm\(\)\s*/|np\.linalg\.norm\([^)]*\)\s*/"
                      r"|norm\(a - b\)|allclose|assert_close|isclose|max\(\)\s*/")

COSINE_ONLY = {
    "sem/test_propsem_c.py",
    "sem/test_propsem_c_3d.py",
    "sem/test_propsem_c_3d_topography.py",
    "sem/test_sem_bs_elastic.py",
    "sem/test_sem_bs_potential.py",
    "sem/test_sem_bs_store_dtype.py",
    "sem/test_sem_c_acoustic3d.py",
    "sem/test_sem_c_acoustic3d_deformed.py",
    "sem/test_sem_c_acoustic_backward.py",
    "sem/test_sem_c_acoustic_cpml.py",
    "sem/test_sem_c_biot3d.py",
    "sem/test_sem_c_elastic.py",
    "sem/test_sem_c_elastic3d.py",
    "sem/test_sem_c_elastic_cpml.py",
    "sem/test_sem_c_fluid_solid.py",
    "sem/test_sem_dd_rim.py",
    "sem/test_sem_free_surface_sides.py",
    "sem/test_sem_ibool_i32.py",
    "test_boundary_disk_write_failure.py",
    "test_boundary_dtype_env_leak.py",
    "test_boundary_tail_truncation.py",
    "test_dd_tail_two_tile.py",
}


def _cosine_only():
    found = set()
    for path in TEST_ROOT.rglob("test_*.py"):
        if path.name == Path(__file__).name:
            continue
        text = path.read_text(errors="replace")
        if (RUNS_C.search(text) and DIFFERENTIATES.search(text) and COSINE.search(text)
                and not RELATIVE.search(text)):
            found.add(path.relative_to(TEST_ROOT).as_posix())
    return found


def test_no_new_cosine_only_c_gradient_test():
    found = _cosine_only()
    new, gone = sorted(found - COSINE_ONLY), sorted(COSINE_ONLY - found)
    assert not new, (f"{new} bound impl='c' gradients by a cosine alone; compare them by a "
                     "relative L2 error, against eager float64 where you can (module docstring)")
    assert not gone, f"{gone} no longer bound their gradients by a cosine alone: take them off COSINE_ONLY"
