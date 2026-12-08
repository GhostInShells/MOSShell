"""The AST face: what the source says, with no import anywhere in the answer."""

from pathlib import Path

from ghoshell_moss.core.codex.pyast import (
    ClassDef,
    inherits,
    iter_sources,
    module_name_of,
    parse_file,
    parse_source,
)


def _classes(text: str) -> dict[str, ClassDef]:
    parsed = parse_source(text, module="m", file=Path("m.py"))
    assert parsed is not None
    return {cls.name: cls for cls in parsed.classes}


# ── inheritance, as written ──────────────────────────────────────────


def test_bare_base_matches_strictly():
    classes = _classes("class A(CAP):\n    pass\nclass B(Other):\n    pass\n")
    assert inherits(classes["A"], "CAP")
    assert not inherits(classes["B"], "CAP")


def test_qualified_base_matches_strictly():
    classes = _classes("class A(mod.CAP):\n    pass\n")
    assert inherits(classes["A"], "CAP")


def test_alias_needs_thorough():
    text = "from .base import CAP as C\n\nclass A(C):\n    pass\n"
    parsed = parse_source(text, module="m", file=Path("m.py"))
    assert parsed is not None
    cls = parsed.classes[0]

    assert parsed.aliases == {"C": "CAP"}
    assert not inherits(cls, "CAP")
    assert inherits(cls, "CAP", parsed.aliases, thorough=True)


def test_alias_does_not_invent_matches():
    text = "from .base import Other as C\n\nclass A(C):\n    pass\n"
    parsed = parse_source(text, module="m", file=Path("m.py"))
    assert parsed is not None
    assert not inherits(parsed.classes[0], "CAP", parsed.aliases, thorough=True)


def test_dynamic_base_is_marked_not_guessed():
    classes = _classes("class A(make_base()):\n    pass\n")
    assert classes["A"].dynamic
    assert classes["A"].bases == ()
    assert not inherits(classes["A"], "CAP")


def test_star_base_is_dynamic():
    classes = _classes("class A(*BASES):\n    pass\n")
    assert classes["A"].dynamic


# ── the definition face ──────────────────────────────────────────────


def test_all_does_not_hide_a_definition():
    text = "__all__ = []\n\nclass A(CAP):\n    pass\n"
    classes = _classes(text)
    assert "A" in classes


def test_nested_class_is_not_module_level():
    classes = _classes("class Outer:\n    class Inner(CAP):\n        pass\n")
    assert "Outer" in classes
    assert "Inner" not in classes


def test_syntax_error_reads_as_none():
    assert parse_source("class Broken(:\n", module="m", file=Path("m.py")) is None


# ── walking a space ──────────────────────────────────────────────────


def _space(tmp_path: Path) -> Path:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("")
    (tmp_path / "pkg" / "a.py").write_text("class A(CAP):\n    pass\n")
    (tmp_path / "pkg" / "_hidden.py").write_text("class H(CAP):\n    pass\n")
    (tmp_path / "_private").mkdir()
    (tmp_path / "_private" / "b.py").write_text("class B(CAP):\n    pass\n")
    (tmp_path / "pkg" / "__pycache__").mkdir()
    (tmp_path / "pkg" / "__pycache__" / "junk.py").write_text("")
    (tmp_path / "pkg" / "sub").mkdir()
    (tmp_path / "pkg" / "sub" / "c.py").write_text("class C(CAP):\n    pass\n")
    return tmp_path


def test_private_packages_are_skipped_by_default(tmp_path: Path):
    root = _space(tmp_path)
    found = {p.relative_to(root).as_posix() for p in iter_sources(root)}
    assert found == {
        "pkg/__init__.py",
        "pkg/a.py",
        "pkg/_hidden.py",
        "pkg/sub/c.py",
    }


def test_private_module_still_walked_because_it_defines(tmp_path: Path):
    """`_base.py` defining a class that a public module exports is the ordinary shape."""
    root = _space(tmp_path)
    assert root / "pkg" / "_hidden.py" in set(iter_sources(root))


def test_private_flag_includes_private_packages(tmp_path: Path):
    root = _space(tmp_path)
    found = {p.relative_to(root).as_posix() for p in iter_sources(root, private=True)}
    assert "_private/b.py" in found
    assert "pkg/__pycache__/junk.py" in found


def test_max_depth_counts_directories(tmp_path: Path):
    root = _space(tmp_path)
    assert set(iter_sources(root, max_depth=0)) == set()
    found = {p.relative_to(root).as_posix() for p in iter_sources(root, max_depth=1)}
    assert found == {"pkg/__init__.py", "pkg/a.py", "pkg/_hidden.py"}


def test_missing_root_yields_nothing(tmp_path: Path):
    assert list(iter_sources(tmp_path / "nowhere")) == []


# ── module names ─────────────────────────────────────────────────────


def test_module_name_of_a_module():
    assert module_name_of(Path("root/pkg/a.py"), Path("root")) == "pkg.a"


def test_module_name_of_a_package_init():
    assert module_name_of(Path("root/pkg/__init__.py"), Path("root")) == "pkg"


def test_parse_file_derives_the_module(tmp_path: Path):
    file = tmp_path / "pkg" / "a.py"
    file.parent.mkdir()
    file.write_text("class A(CAP):\n    pass\n")
    parsed = parse_file(file, root=tmp_path)
    assert parsed is not None
    assert parsed.module == "pkg.a"
    assert parsed.classes[0].name == "A"
