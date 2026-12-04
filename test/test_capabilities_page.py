"""docs/user-guide/capabilities.md is generated from the equations' declarations.

A declaration that changes without the page being regenerated fails here:
run ``python utils/gen_capabilities.py`` and commit the result.
"""
import importlib.util
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[1]


def _generator():
    spec = importlib.util.spec_from_file_location(
        "gen_capabilities", REPO / "utils" / "gen_capabilities.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_page_matches_the_declarations():
    gen = _generator()
    want = gen.render()
    have = gen.PAGE.read_text(encoding="utf-8")
    if have != want:
        stale = [f"  page: {a}\n  code: {b}" for a, b in zip(have.splitlines(), want.splitlines())
                 if a != b][:5]
        raise AssertionError(
            "docs/user-guide/capabilities.md is stale; run "
            "`python utils/gen_capabilities.py`. First differing lines:\n" + "\n".join(stale))


def test_every_fd_class_has_one_row():
    """Aliases are merged: one row per class, every canonical name present."""
    import sweep.equations as E

    gen = _generator()
    names = [r["name"] for r in gen.fd_rows()]
    assert len(names) == len(set(names))
    assert set(names) == set(E.list_equations(method="fd"))


def test_hand_tables_name_real_classes():
    import sweep.equations as E

    gen = _generator()
    known = set(E.list_equations(method="fd"))
    for table in (gen.HAND_C_NO_CKPT, gen.HAND_C_NO_RECURSIVE, gen.HAND_EAGER_DD):
        assert set(table) <= known, set(table) - known
