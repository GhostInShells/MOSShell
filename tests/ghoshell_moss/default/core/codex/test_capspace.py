"""The space, the protocol file, and the two modes of a family scan."""

import importlib
import sys
from pathlib import Path

import pytest

from ghoshell_moss.core.codex.capspace import CapSpaceError, CodeSpace

PROTOCOL = "class CAP:\n    pass\n"


def _space(tmp_path: Path, files: dict[str, str]) -> CodeSpace:
    for name, text in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return CodeSpace.at(tmp_path)


def _names(report) -> list[tuple[str, str]]:
    return [(hit.module, hit.klass) for hit in report.hits]


class _Base:
    pass


# ── locating ─────────────────────────────────────────────────────────


def test_at_uses_the_protocol_files_directory(tmp_path: Path):
    space = _space(tmp_path, {"code_as_prompt.py": PROTOCOL, "pkg/a.py": ""})
    assert space.root == tmp_path.resolve()
    assert space.manifest == (tmp_path / "code_as_prompt.py").resolve()


def test_locate_without_a_protocol_module_is_an_error():
    with pytest.raises(CapSpaceError, match="not importable"):
        CodeSpace.locate("definitely_not_a_protocol_module_xyz")


def test_manifest_source_is_read_from_the_manifest_module(tmp_path: Path, monkeypatch):
    space = _space(tmp_path, {"code_as_prompt.py": PROTOCOL})
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        assert "class CAP" in space.manifest_source()
    finally:
        sys.modules.pop("code_as_prompt", None)


# ── the definition face ──────────────────────────────────────────────


def test_strict_scan_finds_literal_subclasses(tmp_path: Path):
    space = _space(tmp_path, {
        "code_as_prompt.py": PROTOCOL,
        "pkg/__init__.py": "",
        "pkg/a.py": "class A(CAP):\n    pass\n\nclass B:\n    pass\n",
    })
    report = space.scan("CAP")
    assert _names(report) == [("pkg.a", "A")]
    assert report.scanned == 2
    assert report.ast_hits == 1
    assert report.import_hits == 0


def test_protocol_file_is_skipped_and_named(tmp_path: Path):
    space = _space(tmp_path, {"code_as_prompt.py": PROTOCOL})
    report = space.scan("CAP")
    assert report.hits == ()
    assert report.skipped == ((str(space.manifest), "the manifest"),)


def test_unparsable_file_is_reported_not_raised(tmp_path: Path):
    space = _space(tmp_path, {
        "code_as_prompt.py": PROTOCOL,
        "broken.py": "class Broken(:\n",
    })
    report = space.scan("CAP")
    assert report.scanned == 0
    assert dict(report.skipped) == {
        str(tmp_path / "broken.py"): "unparsed",
        str(space.manifest): "the manifest",
    }


def test_origin_names_where_the_base_came_from(tmp_path: Path):
    space = _space(tmp_path, {"code_as_prompt.py": PROTOCOL})
    report = space.scan(_Base)
    assert report.base == "_Base"
    assert report.origin == Path(__file__).resolve()


# ── aliases and the import fallback ──────────────────────────────────


def test_alias_is_invisible_to_strict_and_found_by_thorough(tmp_path: Path):
    space = _space(tmp_path, {
        "code_as_prompt.py": PROTOCOL,
        "pkg/a.py": "from .head import CAP as C\n\nclass A(C):\n    pass\n",
    })
    assert space.scan("CAP").hits == ()
    report = space.scan("CAP", thorough=True)
    assert _names(report) == [("pkg.a", "A")]
    assert report.imported == ()


def test_dynamic_base_needs_thorough_and_an_import(tmp_path: Path, monkeypatch):
    space = _space(tmp_path, {
        "code_as_prompt.py": PROTOCOL,
        "dynpkg/__init__.py": "",
        "dynpkg/dyn.py": (
            "from code_as_prompt import CAP\n"
            "\n"
            "def base():\n"
            "    return CAP\n"
            "\n"
            "class D(base()):\n"
            "    pass\n"
        ),
    })
    assert space.scan("CAP").hits == ()

    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        manifest = importlib.import_module("code_as_prompt")
        strict = space.scan(manifest.CAP)
        assert strict.hits == ()
        assert strict.imported == ()

        report = space.scan(manifest.CAP, thorough=True)
        assert _names(report) == [("dynpkg.dyn", "D")]
        assert report.imported == ("dynpkg.dyn",)
        assert report.import_hits == 1
    finally:
        for name in [n for n in sys.modules if n == "code_as_prompt" or n.startswith("dynpkg")]:
            sys.modules.pop(name, None)


# ── what a scan refuses to look at ───────────────────────────────────


def test_private_package_is_not_walked(tmp_path: Path):
    space = _space(tmp_path, {
        "code_as_prompt.py": PROTOCOL,
        "_internal/a.py": "class A(CAP):\n    pass\n",
    })
    assert space.scan("CAP").hits == ()

    report = space.scan("CAP", private=True)
    assert _names(report) == [("_internal.a", "A")]


def test_max_depth_bounds_the_walk(tmp_path: Path):
    space = _space(tmp_path, {
        "code_as_prompt.py": PROTOCOL,
        "pkg/sub/deep.py": "class Deep(CAP):\n    pass\n",
    })
    assert space.scan("CAP", max_depth=1).hits == ()
    assert _names(space.scan("CAP", max_depth=2)) == [("pkg.sub.deep", "Deep")]


def test_progress_sees_each_parsed_file(tmp_path: Path):
    space = _space(tmp_path, {
        "code_as_prompt.py": PROTOCOL,
        "a.py": "class A(CAP):\n    pass\n",
        "b.py": "class B(CAP):\n    pass\n",
    })
    seen: list[Path] = []
    space.scan("CAP", progress=seen.append)
    assert [path.name for path in seen] == ["a.py", "b.py"]


# ── generations: how far the family reaches ──────────────────────────


def _chain_space(tmp_path: Path) -> CodeSpace:
    return _space(tmp_path, {
        "code_as_prompt.py": PROTOCOL,
        "pkg/chain.py": (
            "class A(CAP):\n    pass\n"
            "\n"
            "class B(A):\n    pass\n"
            "\n"
            "class C(B):\n    pass\n"
        ),
    })


def test_the_whole_lineage_is_found_by_default(tmp_path: Path):
    report = _chain_space(tmp_path).scan("CAP")
    assert [(hit.klass, hit.generations) for hit in report.hits] == [
        ("A", 1),
        ("B", 2),
        ("C", 3),
    ]


def test_generations_one_is_direct_children_only(tmp_path: Path):
    report = _chain_space(tmp_path).scan("CAP", generations=1)
    assert [hit.klass for hit in report.hits] == ["A"]


def test_generations_limit_stops_the_lineage(tmp_path: Path):
    report = _chain_space(tmp_path).scan("CAP", generations=2)
    assert [(hit.klass, hit.generations) for hit in report.hits] == [("A", 1), ("B", 2)]


def test_lineage_crosses_files(tmp_path: Path):
    space = _space(tmp_path, {
        "code_as_prompt.py": PROTOCOL,
        "pkg/a.py": "class A(CAP):\n    pass\n",
        "pkg/b.py": "from .a import A\n\nclass B(A):\n    pass\n",
    })
    report = space.scan("CAP")
    assert [(hit.module, hit.klass, hit.generations) for hit in report.hits] == [
        ("pkg.a", "A", 1),
        ("pkg.b", "B", 2),
    ]


def test_alias_is_followed_up_the_lineage(tmp_path: Path):
    space = _space(tmp_path, {
        "code_as_prompt.py": PROTOCOL,
        "pkg/a.py": "class A(CAP):\n    pass\n",
        "pkg/b.py": "from .a import A as Z\n\nclass B(Z):\n    pass\n",
    })
    assert [hit.klass for hit in space.scan("CAP").hits] == ["A"]
    report = space.scan("CAP", thorough=True)
    assert [(hit.klass, hit.generations) for hit in report.hits] == [("A", 1), ("B", 2)]


def test_a_same_named_base_is_a_direct_hit_by_name(tmp_path: Path):
    """The known limit: strict mode matches the *name*, so a shadowed `CAP` looks like the base.

    Only an import can tell the two apart. Until thorough mode verifies direct hits
    too, this is a false positive the reader has to notice — which is why the base's
    origin file is part of every report.
    """
    space = _space(tmp_path, {
        "code_as_prompt.py": PROTOCOL,
        "pkg/odd.py": "class CAP:\n    pass\n\nclass X(CAP):\n    pass\n",
    })
    report = space.scan("CAP")
    assert [(hit.klass, hit.generations) for hit in report.hits] == [("X", 1)]


# ── the rendered face ────────────────────────────────────────────────


def test_render_names_the_family_and_the_counts(tmp_path: Path):
    from ghoshell_moss.core.codex.cap import render_family

    space = _chain_space(tmp_path)
    text = render_family(space.scan("CAP"))
    # An address, a line, no path: the module names the file, the root names the module.
    assert "base: CAP" in text
    assert "  pkg.chain:A  L" in text
    assert "gen 2" in text
    assert str(space.root) not in text
    assert "scanned 1 file" in text
    # The manifest skip is the design, not a finding; a hit without a docstring is one.
    assert "skipped" not in text
    assert "no docstring" in text


def test_a_class_seen_twice_is_one_hit(tmp_path: Path, monkeypatch):
    """A star re-export puts the same class in the manifest namespace; identity keeps it one."""
    doc = "One cap, declared once."
    space = _space(tmp_path, {
        "code_as_prompt.py": "from homepkg import *\n",
        "homepkg/__init__.py": f"class Only(CAP):\n    '''{doc}'''\n",
    })
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        importlib.invalidate_caches()
        report = space.scan("CAP")
        assert _names(report) == [("homepkg", "Only")], report.hits
        assert report.hits[0].doc == doc
    finally:
        sys.modules.pop("code_as_prompt", None)
        sys.modules.pop("homepkg", None)


def test_a_leaf_cap_is_its_own_family(tmp_path: Path, monkeypatch):
    """Nothing inherits it, and it is a CAP — "not found" would be the wrong sentence."""
    space = _space(tmp_path, {
        "code_as_prompt.py": PROTOCOL,
        "pkg/__init__.py": "",
        "pkg/only.py": (
            "from ghoshell_moss.code_as_prompt import CAP\n"
            "\n"
            "class Only(CAP):\n"
            "    '''The only one.'''\n"
        ),
    })
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        importlib.invalidate_caches()
        from pkg.only import Only

        report = space.scan(Only)
        assert [(hit.klass, hit.generations) for hit in report.hits] == [("Only", 0)]
        assert report.hits[0].doc == "The only one."
    finally:
        sys.modules.pop("pkg.only", None)
        sys.modules.pop("pkg", None)
        sys.modules.pop("code_as_prompt", None)


def test_render_space_names_protocol_manifest_and_index(tmp_path: Path):
    from ghoshell_moss.core.codex.cap import render_space

    space = _space(tmp_path, {"code_as_prompt.py": PROTOCOL})
    text = render_space(space, index=(), manifest_source="from x import *")
    assert "protocol: ghoshell_moss.code_as_prompt  (read source for detail)" in text
    assert f"manifest: {space.manifest}" in text
    assert "```python" in text
    assert "--- CAP ---" in text
    assert "manifest exports no CAP subclass" in text


# ── the index ────────────────────────────────────────────────────────


def test_index_keeps_only_cap_subclasses(tmp_path: Path, monkeypatch):
    space = _space(tmp_path, {
        "code_as_prompt.py": (
            "from ghoshell_moss.code_as_prompt import CAP\n"
            "\n"
            "class Family(CAP):\n"
            "    pass\n"
            "\n"
            "class Helper:\n"
            "    pass\n"
            "__all__ = ['Family', 'Helper']\n"
        ),
    })
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        assert [cls.__name__ for cls in space.index()] == ["Family"]
    finally:
        sys.modules.pop("code_as_prompt", None)


# ── the memory face ──────────────────────────────────────────────────


def test_memory_block_is_absent_without_a_space(monkeypatch):
    from ghoshell_moss.core.codex import cap

    def _missing(cls, module="code_as_prompt"):
        raise CapSpaceError("`code_as_prompt` is not importable")

    monkeypatch.setattr(CodeSpace, "locate", classmethod(_missing))
    assert cap.memory_block() == ""


def test_memory_block_escapes_what_would_read_as_markup(tmp_path: Path, monkeypatch):
    from ghoshell_moss.core.codex import cap

    space = _space(tmp_path, {"code_as_prompt.py": PROTOCOL})
    monkeypatch.setattr(CodeSpace, "locate", classmethod(lambda cls, module="code_as_prompt": space))
    monkeypatch.setattr(CodeSpace, "index", lambda self: ())
    monkeypatch.setattr(CodeSpace, "manifest_source", lambda self: "x = '<not a tag>'")
    text = cap.memory_block()
    assert "&lt;not a tag&gt;" in text
    assert "<not a tag>" not in text


def test_a_reexport_is_found_by_reading_the_manifest_namespace(tmp_path: Path, monkeypatch):
    """A home package that names a mechanism declares it — source alone cannot see that."""
    import types

    lib = types.ModuleType("cap_family_lib")
    lib.Widget = type("Widget", (), {})
    lib.Special = type("Special", (lib.Widget,), {})
    sys.modules["cap_family_lib"] = lib
    space = _space(tmp_path, {
        "code_as_prompt.py": "import homepkg  # the home's default face\n",
        "homepkg/__init__.py": "from cap_family_lib import Special  # re-export\n",
    })
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        importlib.invalidate_caches()
        report = space.scan(lib.Widget)

        assert _names(report) == [("homepkg", "Special")]
        assert report.hits[0].origin == "package"  # declared here, defined outside the space
        assert report.import_hits == 1
        assert report.imported == ("homepkg",)
    finally:
        for name in [n for n in sys.modules if n in ("homepkg", "cap_family_lib", "code_as_prompt")]:
            sys.modules.pop(name, None)
