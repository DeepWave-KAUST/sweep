"""The GPU staggered operator takes the x stride as the constant 1.

``sgradient`` (csrc/cuda/operators/staggered.cuh) compiles ``SGradParam.sx`` as
a literal 1 on the device (``SGRAD_SX``): every field is laid out x-fastest and
every driver builds ``SGradParam{1, ...}``.  A driver that passed another x
stride would be computed as if it were 1, silently.  This census reads every
``SGradParam`` brace construction and every ``.sx = ...`` assignment in the
CUDA sources and requires the x stride to be 1.
"""
import re
from pathlib import Path

CSRC = Path(__file__).resolve().parents[1] / "src" / "sweep" / "csrc"
SOURCES = sorted(p for ext in ("*.cu", "*.cuh", "*.h", "*.cpp") for p in CSRC.rglob(ext))

# SGradParam{a, ...}  or  SGradParam name{a, ...}
CONSTRUCT = re.compile(r"\bSGradParam\s*(?:[A-Za-z_]\w*\s*)?\{\s*([^,{}]+?)\s*,")
ASSIGN_SX = re.compile(r"\.\s*sx\s*=(?!=)\s*([^;]+);")


def _code(path: Path) -> str:
    """The file with // and /* */ comments removed."""
    text = path.read_text(errors="replace")
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def test_every_sgradparam_is_built_with_unit_x_stride():
    found = []
    for path in SOURCES:
        for m in CONSTRUCT.finditer(_code(path)):
            found.append((path.relative_to(CSRC), m.group(1)))
    # Non-vacuous: the drivers of the 16 sgradient equations build ~30 of them.
    assert len(found) >= 20, found
    bad = [(str(p), sx) for p, sx in found if sx != "1"]
    assert not bad, f"SGradParam built with an x stride other than 1: {bad}"


def test_no_sgradparam_x_stride_is_reassigned_to_anything_but_one():
    bad = []
    for path in SOURCES:
        code = _code(path)
        if "SGradParam" not in code:
            continue
        for m in ASSIGN_SX.finditer(code):
            if m.group(1).strip() != "1":
                bad.append((str(path.relative_to(CSRC)), m.group(1).strip()))
    assert not bad, f".sx assigned something other than 1: {bad}"
