"""Ground command group — spec / init / render / meta / observe / validate.

Every invocation is stateless: open → act → sediment (via __aexit__) → exit.
GROUND.md is the single source of truth across invocations.

Pin management is done by editing GROUND.md's frontmatter directly (the
YAML format is defined in SPECIFICATION.md).  Use `validate` to check
your edits.
"""

from __future__ import annotations

import asyncio
import os
import re
from pathlib import Path

import typer

from ghoshell_moss.cli.utils import (
    echo,
    print_error,
    print_info,
    print_simple_table,
    print_success,
    print_warning,
)
from ghoshell_moss.ground import DEFAULT_L0_FILENAME
from ghoshell_moss.ground._hash import observe_sync
from ghoshell_moss.ground._l0 import dump_l0_pins, load_l0

__all__ = ["ground_app"]

ground_app = typer.Typer(
    short_help="Cognitive ground — pin addresses to a directory.",
    help=(
        "Cognitive ground: a directory marked by GROUND.md renders itself as a "
        "position — body, pins, and the directories it imports, nested. Reads are "
        "cold; the state lives in GROUND.md per directory."
    ),
    no_args_is_help=True,
)


# -- helpers --------------------------------------------------------------


def _run_async(coro):
    """asyncio.run() with pydantic error wrapping — consistent with validate."""
    try:
        return asyncio.run(coro)
    except Exception as e:
        # pydantic ValidationError → clean [ERROR] like validate
        cls = type(e).__name__
        msg = str(e)
        # strip pydantic URL noise
        if "For further information visit" in msg:
            msg = msg.split("For further information visit")[0].strip()
        print_error(f"{cls}: {msg}")
        raise typer.Exit(code=2) from e


def _resolve_root(path: Path | None) -> Path:
    root = (path or Path.cwd()).resolve()
    if not root.is_dir():
        print_error(f"not a directory: {root}")
        raise typer.Exit(code=2)
    return root


def _probe_workspace(start: Path) -> Path | None:
    try:
        from ghoshell_moss.core.blueprint.project import Project

        return Project.discover().root
    except Exception:
        pass
    return _find_repo_root(start)


def _find_repo_root(start: Path) -> Path | None:
    current = start.resolve()
    while True:
        if (current / ".git").exists() or (current / ".moss").exists():
            return current
        if current == current.parent:
            return None
        current = current.parent


def _find_ancestor_ground(start: Path) -> Path | None:
    """从 start 向上找最近的 GROUND.md, 边界是项目根 (SPEC §6.1).

    与 ``render`` 用同一个解析器: 边界不是 $HOME, 而是本项目自己 — 项目之外
    的场不归这里管. start 自身也查, 因为调用方未必先判过.
    """
    from ghoshell_moss.ground._render import find_ground

    return find_ground(start, _default_boundary())


# -- spec -----------------------------------------------------------------


@ground_app.command("spec", short_help="Print the GROUND.md format specification.")
def cmd_spec() -> None:
    """Print SPECIFICATION.md — the authoritative format contract."""
    import ghoshell_moss.ground

    spec_path = (
        Path(ghoshell_moss.ground.__file__).parent / "SPECIFICATION.md"
    )
    if spec_path.is_file():
        echo(spec_path.read_text(encoding="utf-8"))
    else:
        print_error("SPECIFICATION.md not found")


# -- init -----------------------------------------------------------------


@ground_app.command("init", short_help="Create GROUND.md with defaults.")
def cmd_init(
    path: Path | None = typer.Argument(
        None, help="Directory to init (defaults to cwd)."
    ),
    template: str | None = typer.Option(
        None, "--template", "-t",
        help="Template name from .grounds/ to initialize from.",
    ),
) -> None:
    root = _resolve_root(path)
    target = root / DEFAULT_L0_FILENAME
    if target.exists():
        print_error(f"already exists: {target}")
        raise typer.Exit(code=1)

    if template is not None:
        # 模板内容是被"抄"进新场的 (SPEC §6.7), 不是引用.
        from ghoshell_moss.ground._l0 import load_l0
        from ghoshell_moss.ground._render import _discover_templates

        names = [name for name, _ in _discover_templates(root)]
        if template not in names:
            print_error(f"template '{template}' not found")
            if names:
                print_info("available templates: " + ", ".join(names))
            else:
                print_info(f"no templates under {root / '.grounds'}")
            raise typer.Exit(code=2)

        source = root / ".grounds" / f"{template}.md"
        contents = load_l0(source.parent, source.name)
        dump_l0_pins(root, contents.pins, body=contents.body)
        print_success(f"initialized {target} from template '{template}'")
    else:
        dir_name = root.resolve().name
        body = (
            f"# {dir_name}\n"
            "\n"
            "Ground body — free-form markdown.  Pins are declared in\n"
            "frontmatter above.  Available verbs: file, glob, frontmatter,\n"
            "ls, exec, content.  Run `moss ground verbs` for argument reference.\n"
            "Edit this file, then `moss ground validate` to check.\n"
        )
        dump_l0_pins(root, [], body=body)
        print_success(f"initialized {target}")


# -- templates ------------------------------------------------------------


@ground_app.command("templates", short_help="List the templates a position discovers.")
def cmd_templates(
    path: Path | None = typer.Argument(
        None, help="Directory to inspect (defaults to cwd)."
    ),
    root: Path | None = typer.Option(
        None, "--root", help="Boundary of the upward search (defaults to the project home)."
    ),
) -> None:
    """List templates discovered under the ground's own `.grounds/`.

    Discovery is per-ground (SPEC §6.7): a template is something the ground you
    are standing in offers, not a global shelf.
    """
    from ghoshell_moss.ground._render import _discover_templates, find_ground

    position = (path or Path.cwd()).resolve()
    boundary = (root or _default_boundary()).resolve()
    ground = find_ground(position, boundary)
    if ground is None:
        # Templates are discovered per ground (`<ground>/.grounds/`), so with no
        # ground there is nothing to read — say that, instead of implying the
        # command failed to find a ground it never needed.
        print_error(
            f"templates live under a ground's .grounds/, and there is no GROUND.md "
            f"from {position} up to {boundary}"
        )
        raise typer.Exit(code=1)

    found = _discover_templates(ground)
    if not found:
        print_info(f"no templates under {ground / '.grounds'}")
        return
    print_simple_table(
        [[name, desc or "-"] for name, desc in found],
        headers=["name", "description"],
    )


# -- verbs ----------------------------------------------------------------


_VERB_HELP: dict[str, dict[str, str]] = {
    "file": {
        "path": "file path (required). Anchor syntax allowed.",
        "range": "line range: N or N-M (1-indexed).",
        "budget": "content char limit, truncates with marker.",
    },
    "glob": {
        "path": "glob pattern *, **, ? (required). Anchor prefix allowed.",
        "limit": "max matched paths.",
        "max_depth": "recursion depth cap for **.",
    },
    "frontmatter": {
        "path": "file path or glob pattern (required). Anchor syntax allowed.",
        "keys": "frontmatter keys to extract; absent = full block.",
        "budget": "content char limit.",
        "limit": "max matched files in pattern mode.",
        "max_depth": "recursion depth cap in pattern mode.",
    },
    "ls": {
        "path": "directory path (required). Anchor syntax allowed.",
        "depth": "traversal depth. default 2.",
        "limit": "max directory entries.",
        "max_depth": "recursion depth cap (min of depth and max_depth wins).",
    },
    "exec": {
        "ref": "relative path to executable in ground subtree (required).",
        "timeout": "seconds. default 10, max 60.",
        "budget": "stdout char limit.",
    },
    "content": {
        "filename": "convention filename (CLAUDE.md, AGENT.md...). Collected upward from cwd to ground root (required).",
        "budget": "total char limit across collected content, truncates with marker.",
        "lines": "total line limit across collected content, truncates with marker.",
    },
}


@ground_app.command("verbs", short_help="List known pin verbs and their arguments.")
def cmd_verbs() -> None:
    """Show each verb's argument table — a quick reference for editing GROUND.md."""
    for verb, args in _VERB_HELP.items():
        echo(f"\n[{verb}]")
        rows = [[k, v] for k, v in args.items()]
        print_simple_table(rows, headers=["argument", "description"])


# -- render ---------------------------------------------------------------


@ground_app.command("render", short_help="Render the ground view.")
def cmd_render(
    path: Path | None = typer.Argument(
        None, help="Directory to view from (defaults to cwd)."
    ),
    template: str | None = typer.Option(
        None, "--template", "-t",
        help="Render through a template instead of the ground's own body+pins+imports: "
             "a template name from this ground's .grounds/, or a .md file path.",
    ),
    full: bool = typer.Option(
        False, "--full",
        help="Render the full field-root face at the position (body, every pin and "
             "imports) instead of the walk face.",
    ),
    root: Path | None = typer.Option(
        None, "--root",
        help="Boundary of the upward search (defaults to the project home).",
    ),
) -> None:
    """Render the face of a position.

    Two faces, decided by where you stand.

    field-root: the directory has its own GROUND.md. You get its body, its pins,
    and the directories its imports names, nested in one <imports> block.

    walk: the directory has no GROUND.md, so the nearest GROUND.md up to the
    boundary renders it. You get a <cwd> line, no body, positional pins in full,
    and every other pin folded into <folded> at the end.

    --full turns the walk face into the full field-root face at the same
    position: body, every pin and imports, with <cwd> still naming the position.
    $GROUND stays the ground root. With no ground and no template the result is
    still status="empty".

    -t does not add a view: it replaces the whole face — body, pins and imports —
    with the template's own.

    Rendering is a cold read, but not a pure read: exec pins run, including the
    ones inside imported directories, so a render can materialize files.

    Exit code is 0 when a face was drawn from a ground, 1 when the face says
    status="empty" or status="error" (the reason is inside the output), and 2
    when the arguments are wrong.
    """
    from ghoshell_moss.ground._render import render_position, render_status

    position = (path or Path.cwd()).resolve()
    boundary = (root or _default_boundary()).resolve()
    if not position.is_dir():
        print_error(f"not a directory: {position}")
        raise typer.Exit(code=2)

    out = asyncio.run(
        render_position(
            position, boundary=boundary, template=template,
            full=full or bool(template),
        )
    )
    echo(out)
    _report_truncations(out)
    if render_status(out) in ("empty", "error"):
        raise typer.Exit(code=1)


_TRUNCATED_RE = re.compile(
    r'<truncated reason="([^"]+)"(?: path="([^"]*)")?|status="truncated"'
)


def _report_face_budget(root: Path) -> None:
    """按场自己声明的预算渲一遍 — 场装不下的时候, 写 GROUND.md 的人应该当场知道."""
    from ghoshell_moss.ground._l0 import load_l0
    from ghoshell_moss.ground._render import (
        DEFAULT_RENDER_CHARS,
        render_and_measure,
    )

    declared = (asyncio.run(asyncio.to_thread(load_l0, root))).convention.budget
    # 预算是内容预算: 报渲染出来的字节数只会得出「还差一点」的假象 (SPEC §7.2).
    out, content = asyncio.run(
        render_and_measure(root, boundary=_default_boundary())
    )
    hits = _TRUNCATED_RE.findall(out)
    if not hits:
        source = "declared" if declared is not None else "renderer default"
        print_info(
            f"budget: {content} / {declared or DEFAULT_RENDER_CHARS} content chars "
            f"({source}), no truncation"
        )
        return
    _report_truncations(out)


def _report_truncations(out: str) -> None:
    """把截断点报到 stderr — stdout 只给面, 这一行是编写 GROUND.md 的反馈.

    A face that silently loses content looks complete. The warning is what turns
    "the ground got too big" from a mystery into a number you can act on.
    """
    hits = _TRUNCATED_RE.findall(out)
    if not hits:
        return
    reasons: dict[str, int] = {}
    first_path = ""
    for reason, path in hits:
        key = reason or "pin"
        reasons[key] = reasons.get(key, 0) + 1
        if path and not first_path:
            first_path = path
    detail = ", ".join(f"{key} × {count}" for key, count in reasons.items())
    where = f" (first at {first_path})" if first_path else ""
    print_warning(f"render truncated: {detail}{where}")


def _default_boundary() -> Path:
    """CLI 的边界 — 项目根.

    ground 属于一个项目, 不属于这台机器: 向上找最近的 ``.git``, 找不到时
    才退回 ``$HOME`` (给不在项目里的临时目录用)。
    """
    from ghoshell_moss.core.codex.features import find_project_home

    home = find_project_home()
    if home is not None:
        return home
    env_home = os.environ.get("HOME")
    return Path(env_home) if env_home else Path("/")


# -- meta -----------------------------------------------------------------


@ground_app.command("meta", short_help="Show ground identity and pin TOC.")
def cmd_meta(
    path: Path | None = typer.Argument(
        None, help="Ground root (defaults to cwd)."
    ),
) -> None:
    """Show ground location, content chain, $id, and pin table of contents.

    Separated from ``render`` so consumers who don't need ground protocol
    get a clean content-only view.
    """
    root = _resolve_root(path)

    if (root / DEFAULT_L0_FILENAME).is_file():
        ground_root = root
    else:
        ground_root = _find_ancestor_ground(root)
        if ground_root is None:
            print_error(f"no ground: no GROUND.md from {root} up to {_default_boundary()}")
            print_info("run 'moss ground init' to create one here")
            raise typer.Exit(code=1)

    from ghoshell_moss.ground._render import render_meta_at

    echo(asyncio.run(render_meta_at(ground_root)))


# -- observe --------------------------------------------------------------


@ground_app.command(
    "observe",
    short_help="Run pin observations only; emit per-pin diagnostics.",
)
def cmd_observe(
    path: Path | None = typer.Argument(
        None, help="Directory to observe from (defaults to cwd)."
    ),
) -> None:
    """Per-pin diagnostics — one line each: label, verb, status, resolved
    target, result size.  No raw mtime or hash values (shell domain, §6.1).

    Runs in ground-root mode when GROUND.md is present, walk mode otherwise
    (same resolution as ``render``).  Missing targets show the resolved
    absolute path so the failure is self-explanatory.
    """
    from ghoshell_moss.ground._addr import Anchor

    root = _resolve_root(path)

    if (root / DEFAULT_L0_FILENAME).is_file():
        ground_root = root
    else:
        ground_root = _find_ancestor_ground(root)
        if ground_root is None:
            print_error(f"no ground: no GROUND.md from {root} up to {_default_boundary()}")
            raise typer.Exit(code=1)

    async def _op() -> None:
        from ghoshell_moss.ground._l0 import load_l0

        pins = (await asyncio.to_thread(load_l0, ground_root)).pins
        if not pins:
            print_info("no pins")
            return

        anchor = Anchor(ground=ground_root, cwd=root)
        rows: list[list[str]] = []
        for p in pins:
            obs = observe_sync(p, anchor)
            target = _pin_target_display(p, anchor)
            status, size = _obs_status_and_size(p, obs)
            rows.append([p.label, p.verb, status, target, size])
        print_simple_table(
            rows,
            headers=["label", "verb", "status", "target", "size"],
            # target is a path: a wrapped path cannot be copied, and half a path lies
            nowrap_columns=(3,),
        )

    asyncio.run(_op())


def _pin_target_display(pin, anchor) -> str:
    """Resolved absolute path/spec — makes MISSING self-explanatory."""
    from ghoshell_moss.ground._addr import resolve_path
    from ghoshell_moss.ground._chain import collect_content_files
    from ghoshell_moss.ground.contract import (
        ExecPin, FilePin, FrontmatterPin, GlobPin, ContentPin, LsPin,
    )

    try:
        if isinstance(pin, (FilePin, FrontmatterPin, LsPin)):
            return str(resolve_path(pin.arguments.path, anchor))
        if isinstance(pin, GlobPin):
            return str(resolve_path(pin.arguments.path, anchor))
        if isinstance(pin, ExecPin):
            # 场根子树内相对路径 — 显示 resolved 绝对路径,
            # missing 时用户一眼看清是哪个文件缺
            resolved = (anchor.ground / pin.arguments.ref).resolve()
            return str(resolved)
        if isinstance(pin, ContentPin):
            files = collect_content_files(anchor, pin.arguments.filename)
            if not files:
                return f"{pin.arguments.filename} (none from cwd up to ground root)"
            return f"{pin.arguments.filename} x{len(files)} (cwd → ground root)"
    except Exception as e:
        return f"[unresolved: {e}]"
    return "-"


def _obs_status_and_size(pin, obs) -> tuple[str, str]:
    """(status, size) — observation carries size/unit natively."""
    from ghoshell_moss.ground.contract import ExecPin

    if not obs.exists:
        return ("missing", "-")

    # exec: 状态从 payload 头识别
    if isinstance(pin, ExecPin) and obs.payload is not None:
        head = obs.payload.splitlines()[0] if obs.payload else ""
        if head.startswith("[timeout"):
            return ("timeout", f"{obs.size}{obs.unit}" if obs.size else "-")
        if head.startswith("error:"):
            return ("error", head[:40])
        if "[exit " in obs.payload:
            return ("nonzero", f"{obs.size}{obs.unit}")

    if obs.size == 0:
        return ("empty", f"0 {obs.unit}")
    if obs.size is not None:
        unit_sep = "" if obs.unit == "B" else f" {obs.unit}"
        return ("ok", f"{obs.size}{unit_sep}")
    return ("ok", "-")


# -- validate -------------------------------------------------------------


_REQUIRED_ARGS: dict[str, frozenset[str]] = {
    "file": frozenset({"path"}),
    "glob": frozenset({"path"}),
    "frontmatter": frozenset({"path"}),
    "ls": frozenset({"path"}),
    "exec": frozenset({"ref"}),
    "content": frozenset({"filename"}),
}
_KNOWN_VERBS = frozenset(_REQUIRED_ARGS.keys())


@ground_app.command("validate", short_help="Validate GROUND.md format and pin definitions.")
def cmd_validate(
    path: Path | None = typer.Argument(
        None, help="Ground root (defaults to cwd)."
    ),
    budget: bool = typer.Option(
        False, "--budget",
        help="Also render this ground with the default budget and report "
             "truncation. Exec pins run, so this is a cold read, not a pure one.",
    ),
) -> None:
    """Check GROUND.md frontmatter and pins for format errors."""
    import re

    import yaml

    root = _resolve_root(path)
    l0_path = root / DEFAULT_L0_FILENAME

    if not l0_path.is_file():
        print_error(f"no GROUND.md found at {root}")
        print_info("run 'moss ground init' to create one")
        raise typer.Exit(code=1)

    text = l0_path.read_text(encoding="utf-8")
    errors: list[str] = []
    warnings: list[str] = []

    # --- frontmatter parse ---
    fm_match = re.match(r"\A---\s*\n(.*?)\n---", text, re.DOTALL)
    if fm_match:
        try:
            fm_data = yaml.safe_load(fm_match.group(1)) or {}
        except yaml.YAMLError as e:
            errors.append(f"frontmatter YAML: {e}")
            for e2 in errors:
                print_error(e2)
            raise typer.Exit(code=2)
    else:
        fm_data = {}
        # 文件以 --- 开头但正则没匹配 → 大概率是未闭合 frontmatter
        if text.lstrip().startswith("---"):
            warnings.append(
                "file starts with '---' but no closing '---' found — "
                "frontmatter may be unclosed; all pins will be ignored"
            )
        # no frontmatter is valid for bare-directory ground

    # --- pins ---
    pins_data = fm_data.get("pins")
    if pins_data is None:
        if warnings:
            for w in warnings:
                print_info(f"[WARN] {w}")
        else:
            print_info("no pins in frontmatter — valid")
        # 没有 pins 不等于没有脸: 纯散文的场 (branch ground 就是) 照样会被预算截断,
        # 所以 --budget 在这里也必须回答.
        if budget:
            _report_face_budget(root)
        return

    if not isinstance(pins_data, list):
        errors.append("frontmatter 'pins': must be a list")
        for e in errors:
            print_error(e)
        raise typer.Exit(code=2)

    if len(pins_data) == 0:
        if budget:
            _report_face_budget(root)
        return

    label_pattern = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_-]*$")
    seen_labels: set[str] = set()

    for i, entry in enumerate(pins_data):
        if not isinstance(entry, dict):
            errors.append(f"pin[{i}]: not a mapping")
            continue

        idx = f"pin[{i}]"

        # verb
        verb = entry.get("verb")
        if not verb:
            errors.append(f"{idx}: missing 'verb' field")
            continue
        if verb not in _KNOWN_VERBS:
            warnings.append(f"{idx}: unknown verb '{verb}' — will be skipped on load")

        # label
        label = entry.get("label")
        if not label:
            errors.append(f"{idx}: missing 'label' field")
        elif not isinstance(label, str):
            errors.append(f"{idx}: 'label' must be a string, got {type(label).__name__}")
        elif not label_pattern.match(label):
            errors.append(
                f"{idx}: label '{label}' does not match pattern "
                f"[a-zA-Z_][a-zA-Z0-9_-]* (max 63 chars)"
            )
        elif len(label) > 63:
            errors.append(f"{idx}: label '{label}' exceeds 63 char limit")
        else:
            if label in seen_labels:
                warnings.append(f"{idx}: duplicate label '{label}'")
            seen_labels.add(label)

        # verb-specific required arguments (K55: inside arguments map)
        args = entry.get("arguments") if isinstance(entry.get("arguments"), dict) else {}
        if verb in _REQUIRED_ARGS:
            for field in _REQUIRED_ARGS[verb]:
                if field not in args:
                    errors.append(f"{idx} ({verb}): missing required argument '{field}'")

        # optional argument type checks
        if "range" in args and verb == "file":
            rv = args["range"]
            if isinstance(rv, int):
                if rv < 1:
                    errors.append(f"{idx}: range {rv} must be >= 1 (1-indexed)")
            elif isinstance(rv, str):
                if not re.match(r"^\d+(-\d+)?$", rv):
                    errors.append(f"{idx}: 'range' '{rv}' does not match pattern N or N-M")
                else:
                    if "-" in rv:
                        r_start, r_end = (int(x) for x in rv.split("-", 1))
                    else:
                        r_start = r_end = int(rv)
                    if r_start < 1:
                        errors.append(f"{idx}: range start {r_start} must be >= 1 (1-indexed)")
                    elif r_start > r_end:
                        errors.append(f"{idx}: range start {r_start} > end {r_end}")
            else:
                errors.append(f"{idx}: 'range' must be str or int, got {type(rv).__name__}")
        if "depth" in args and verb == "ls":
            if not isinstance(args["depth"], int):
                errors.append(f"{idx}: 'depth' must be int, got {type(args['depth']).__name__}")
        if "description" in entry:
            desc = entry["description"]
            if not isinstance(desc, str):
                errors.append(f"{idx}: 'description' must be a string")
            elif len(desc) > 280:
                warnings.append(f"{idx}: description exceeds 280 chars ({len(desc)})")

        # exec ref reachability — warn if target missing or not +x
        if verb == "exec" and "ref" in args:
            ref = args["ref"]
            if not isinstance(ref, str):
                pass  # type error caught elsewhere
            elif ref.startswith("/"):
                warnings.append(f"{idx}: exec ref is absolute — exec requires relative path in ground subtree")
            elif ".." in Path(ref).parts:
                warnings.append(f"{idx}: exec ref contains '..' — must stay in ground subtree")
            else:
                resolved = (root / ref).resolve()
                if not resolved.is_file():
                    warnings.append(f"{idx}: exec ref '{ref}' not found on disk ({resolved})")
                elif not os.access(resolved, os.X_OK):
                    warnings.append(f"{idx}: exec ref '{ref}' missing +x — will render [missing]")

    # --- report ---
    for w in warnings:
        print_info(f"[WARN] {w}")
    for e in errors:
        print_error(e)

    if errors:
        raise typer.Exit(code=2)

    if warnings:
        print_success(f"GROUND.md is valid ({len(warnings)} warning(s))")
    else:
        print_success("GROUND.md is valid")

    if budget:
        _report_face_budget(root)
