"""
moss nodes — discover, create, launch, and maintain node cells.

CLI is the files-layer operator for node cells. Five things:
  discovery:  list / show
  creation:   create / link / install
  startup:    run     (foreground blocking, CLI is owner)
  debug:      status
  cleanup:    kill / prune

CLI stays 100% in the Project layer (0% Matrix except subprocess.Popen itself).
Runtime governance (accept/deny/mesh view/attach) is agent-in-channel — not CLI.
Deep debug = write a debug cell and Matrix.discover() inside it.

Target for run/show/install is path only. Three-in-one resolve:
  - directory        → NodeManifest.read_from_directory
  - NODE.md file     → NodeManifest.read_from_file
  - .py script       → NodeManifest.from_script (upward NODE.md, ad-hoc fallback)
  - no arg           → NodeManifest.find_upward(cwd)

Future direction: the current implementation still carries CLI-specific glue
(singleton lock, signal forwarding, crash-fast messaging, address matching).
Ideally the CLI becomes a thin shell over blueprint abstractions —
each command a one-liner delegating to Project/NodeManager/NodeLauncher.
When blueprint grows enough surface (e.g. a Runner contract that owns
spawn+lock+wait+cleanup, an address-query helper), collapse the glue here.

Design record: .ai_partners/features/workstreams/2026/06/cells-cli/plan.md
"""

import asyncio
import os
import re
import signal
import sys
from importlib import resources
from pathlib import Path

import typer

from ghoshell_moss.core.blueprint.project import Project
from ghoshell_moss.core.blueprint.cell import (
    CellAddressCodec, CellRuntimeInfo, DuplicatedError, ExecSpec, NodeLauncher,
    NodeManifest, NodeProbeError,
)

from .utils import (
    print_simple_table, print_simple_panel,
    print_error, print_warning, print_info, print_success, echo,
)

nodes_app = typer.Typer(
    help="Discover, create, launch, and maintain MOSS node cells.",
    no_args_is_help=True,
)

_NODE_STUB_PACKAGE = 'ghoshell_moss.stubs.node'
_RUN_GRACE_SECONDS = 5.0      # SIGTERM → wait → SIGKILL when CLI (owner) exits

# --simple: a python identifier becomes both the node name and the module filename.
# Stricter than CellNamePattern (which also allows -/. digits) on purpose — the stem
# is written unquoted into the manifest and executed as a script path.
_PYTHON_STEM_RE = re.compile(r'[a-zA-Z_][a-zA-Z0-9_]*')

# Minimal manifest for --simple. exec.command 'python' → the spawner's sys.executable,
# so a simple node shares the venv that runs moss (no environment of its own).
# persist/singleton are omitted → NodeManifest defaults (both True) → resident node.
_SIMPLE_NODE_MANIFEST = """\
---
name: '{name}'
description: ''
exec:
  command: python
  args: {script}
---
"""

# --router <STEM>: a node whose children are the nodes under its directory. The
# nodes channel already exists; the template only mounts it with `roots` scoped to
# this node's directory — list/read/run see the child nodes and nothing else.
_ROUTER_NODE_MANIFEST = """\
---
name: '{name}'
description: 'router — a node whose children are the nodes under its own directory'
category: router
exec:
  command: python
  args: {script}
---
"""

_ROUTER_NODE_MAIN = '''"""MOSS node router — a node whose children are the nodes under its directory.

Run:   moss nodes run <path>

It mounts the standard nodes channel, scoped by `roots` to this node's own
directory: `list` shows the child nodes (any directory below it holding a
NODE.md — recursively), `read` reads one and `run` starts it as its own cell on
the mesh. Children are not started on boot — they are loaded on demand.
"""

from pathlib import Path

from ghoshell_moss.channels.matrix_channel import new_nodes_channel
from ghoshell_moss.core.blueprint.matrix import Matrix

_NODE_DIR = Path(__file__).resolve().parent
# Which sub-directories of this node hold child nodes, relative to this file.
# "." = the whole directory; narrow it when only some directories are routers,
# e.g. _ROOT_DIRS = ["games", "tools"].
_ROOT_DIRS = ["."]


async def main(matrix: Matrix):
    channel = new_nodes_channel(
        matrix,
        name=Path(__file__).stem,
        description='router — the child nodes under this directory (list / read / run / stop)',
        roots=[(_NODE_DIR / d).resolve() for d in _ROOT_DIRS],
    )
    await matrix.provide_channel(channel)


if __name__ == "__main__":
    Matrix.discover().run(main)
'''


# ===========================================================================
# target resolve — path only, three-in-one (no name lookup)
# ===========================================================================

def _resolve_target(project: Project, target: str | None) -> NodeManifest:
    """Resolve target path to NodeManifest via node manager.

    no-arg → find_upward(cwd) (CLI 特有); 有参 → node_manager.resolve_node.
    """
    if not target:
        found = NodeManifest.find_upward(Path.cwd())
        if found is None:
            print_error(
                "No NODE.md found upward from current directory. "
                "Provide a path or cd into a node directory."
            )
            raise typer.Exit(code=1)
        return found

    try:
        return project.nodes.resolve_node(target)
    except (FileNotFoundError, LookupError) as e:
        print_error(str(e))
        raise typer.Exit(code=1)


# ===========================================================================
# discovery: list
# ===========================================================================

@nodes_app.command(name="list")
def list_nodes(
    path: str = typer.Argument(
        None,
        help="Optional directory to scan. Omit to scan the default node dirs.",
    ),
    installed: bool = typer.Option(
        False, "--installed",
        help="Only show nodes marked as installed.",
    ),
    include: list[str] | None = typer.Option(
        None, "--include",
        help="fnmatch pattern to include (repeatable, e.g. 'tools/*').",
    ),
    exclude: list[str] | None = typer.Option(
        None, "--exclude",
        help="fnmatch pattern to exclude (repeatable).",
    ),
):
    """List discovered node manifests (NODE.md scanning under project.nodes).

    Pass a directory path to scan an arbitrary location (e.g. .moss/system_test_nodes);
    omit to scan the default node dirs.
    """
    with Project.discover() as project:
        manifests = project.nodes.list_nodes(
            refresh=True,
            paths=[Path(path).resolve()] if path else None,
            installed=True if installed else None,
            include=include or None,
            exclude=exclude or None,
        )

        if not manifests:
            print_warning("No nodes found.")
            return

        rows: list[list[str]] = []
        for rel_path, m in manifests.items():
            rows.append([
                m.name,
                str(rel_path),
                "persist" if m.persist else "one-shot",
                "yes" if m.installed else "no",
                (m.description or "")[:80],
            ])

        echo("")
        print_simple_table(
            data=rows,
            headers=["Name", "Path", "Type", "Installed", "Description"],
            title=f"Nodes ({len(rows)} found)",
        )


# ===========================================================================
# discovery: show — preserve truth (raw NODE.md)
# ===========================================================================

@nodes_app.command(name="show")
def show_node(
    path: str = typer.Argument(
        help="Path to node directory, NODE.md file, or .py script.",
    ),
):
    """Show a node's NODE.md verbatim + directory contents.

    Preserves file truth — what you see IS what's on disk. No field parsing,
    no re-rendering. Edit the file directly. Field structure reference:

        moss codex get-interface ghoshell_moss.core.blueprint.cell:NodeManifest
    """
    with Project.discover() as project:
        manifest = _resolve_target(project, path)

        if not manifest.file:
            print_warning(
                f"Ad-hoc node from {path} (no NODE.md on disk). "
                f"Nothing to show. Use 'moss nodes create' or 'moss nodes link'."
            )
            return

        node_file = Path(manifest.file)
        node_dir = node_file.parent

        # Directory listing
        entries = []
        for item in sorted(node_dir.iterdir()):
            marker = "/" if item.is_dir() else ""
            entries.append(f"  {item.name}{marker}")

        echo("")
        print_info(f"[show] Node file: {node_file}")
        print_info(f"       Directory: {node_dir}")
        print_info("       Contents:")
        for line in entries:
            echo(line)

        echo("")
        print_simple_panel(
            node_file.read_text(encoding='utf-8'),
            title=f"{NodeManifest.MANIFEST_FILENAME} (verbatim)",
        )

        install_md = node_dir / NodeManifest.INSTALL_FILENAME
        installed_marker = node_dir / NodeManifest.INSTALLED_FILE
        if install_md.exists() and not installed_marker.exists():
            echo("")
            print_warning(
                f"Not installed. {NodeManifest.INSTALL_FILENAME} declares steps; "
                f"'run' will refuse until installed."
            )
            print_info(f"  Read: {install_md}")
            print_info(f"  Then: moss nodes install {path}")


# ===========================================================================
# creation: create — scaffold from stub
# ===========================================================================

@nodes_app.command(name="create")
def create_node(
    path: Path = typer.Argument(
        help="Target directory for the new node (e.g. '.moss/nodes/tools/my-node').",
    ),
    simple: str = typer.Option(
        "", "--simple",
        help="Minimal node instead of the full stub: '<STEM>.py' + NODE.md only "
             "(no README / INSTALL.md / .gitignore). STEM is a python identifier; "
             "it becomes both the node name and the module filename.",
    ),
    router: str = typer.Option(
        "", "--router",
        help="Router node: '<STEM>.py' + NODE.md only. The generated node mounts the "
             "standard nodes channel scoped to its own directory — it lists the child "
             "nodes below it (any NODE.md dir) and runs them on demand.",
    ),
):
    """Create a new node from the stub template at the given path.

    Three shapes. Default: the full stub (NODE.md + README.md + INSTALL.md + main.py);
    the directory's last component becomes the node name. `--simple <STEM>`: only
    '<STEM>.py' + a minimal NODE.md, both named by STEM — for scratch nodes that need
    no docs and no install steps. `--router <STEM>`: the same two files, but the node
    mounts the nodes channel scoped to its own directory, so it owns the child nodes
    under it (a container / router — list them, run one on demand). All other commands
    (run, show, install, link) already use path — this one does too.
    """
    if simple and router:
        print_error("--simple and --router are two shapes — pick one.")
        raise typer.Exit(code=1)
    if simple and not _PYTHON_STEM_RE.fullmatch(simple):
        print_error(f"--simple expects a python identifier, got {simple!r}.")
        print_info("  e.g. --simple my_node  ->  my_node.py + NODE.md")
        raise typer.Exit(code=1)
    if router and not _PYTHON_STEM_RE.fullmatch(router):
        print_error(f"--router expects a python identifier, got {router!r}.")
        print_info("  e.g. --router game_center  ->  game_center.py + NODE.md")
        raise typer.Exit(code=1)

    target_dir = path.resolve()

    if target_dir.exists():
        print_error(f"Directory already exists: {target_dir}")
        raise typer.Exit(code=1)

    target_dir.mkdir(parents=True, exist_ok=False)

    stub_resources = resources.files(_NODE_STUB_PACKAGE)

    if simple:
        script = _copy_simple_node(stub_resources, target_dir, stem=simple)
        print_success(f"Node '{simple}' created at {target_dir}")
        echo("")
        print_info(f"  Files: {script} + {NodeManifest.MANIFEST_FILENAME}")
        print_info(f"  Run: moss nodes run {path}")
        return

    if router:
        script = _copy_router_node(target_dir, stem=router)
        print_success(f"Router node '{router}' created at {target_dir}")
        echo("")
        print_info(f"  Files: {script} + {NodeManifest.MANIFEST_FILENAME}")
        print_info("  Put child nodes under this directory (each with its own NODE.md).")
        print_info(f"  Run: moss nodes run {path}")
        return

    name = target_dir.name
    _copy_stub(stub_resources, target_dir, name=name)

    print_success(f"Node '{name}' created at {target_dir}")
    echo("")
    print_info(f"  Read {target_dir / 'README.md'} — it maps the files in this node and what each one is for.")
    print_info(f"  Run: moss nodes run {path}")


def _copy_simple_node(stub_node, target_dir: Path, *, stem: str) -> str:
    """--simple: '<stem>.py' + a minimal NODE.md. Returns the script filename.

    Reuses the stub's main.py rather than carrying a second copy, so the two
    node shapes cannot drift apart. No README / INSTALL.md / .gitignore — a simple
    node has no developer face and no install steps, and its name comes from the
    stem, not the directory.
    """
    script = f'{stem}.py'
    text = (stub_node / 'main.py').read_text(encoding='utf-8')
    # The stub docstring names the file 'main.py'; rename it to match this node.
    target_dir.joinpath(script).write_text(text.replace('main.py', script), encoding='utf-8')
    manifest = _SIMPLE_NODE_MANIFEST.format(name=stem, script=script)
    target_dir.joinpath(NodeManifest.MANIFEST_FILENAME).write_text(manifest, encoding='utf-8')
    return script


def _copy_router_node(target_dir: Path, *, stem: str) -> str:
    """--router: the router template + a minimal NODE.md. Returns the script filename.

    The router mounts the standard nodes channel with its roots scoped to this
    directory — the child-node machinery is the same one matrix.nodes uses.
    """
    script = f'{stem}.py'
    target_dir.joinpath(script).write_text(_ROUTER_NODE_MAIN, encoding='utf-8')
    manifest = _ROUTER_NODE_MANIFEST.format(name=stem, script=script)
    target_dir.joinpath(NodeManifest.MANIFEST_FILENAME).write_text(manifest, encoding='utf-8')
    return script


def _copy_stub(stub_node, target_dir: Path, *, name: str) -> None:
    """Copy stub files into target_dir, replacing {name} placeholders in text files."""
    for item in stub_node.iterdir():
        if item.name in ("__init__.py", "__pycache__"):
            continue
        target_item = target_dir / item.name
        if item.is_dir():
            target_item.mkdir(exist_ok=True)
            _copy_stub(item, target_item, name=name)
        else:
            content = item.read_bytes()
            try:
                text = content.decode('utf-8')
                text = text.replace("{name}", name)
                target_item.write_text(text)
            except UnicodeDecodeError:
                target_item.write_bytes(content)


# ===========================================================================
# creation: link — A workspace + B script (shortcut, absolute path, no distribution)
# ===========================================================================

@nodes_app.command(name="link")
def link_node(
    workspace_dir: Path = typer.Argument(
        help="Directory A: where the NODE.md shortcut is created (cell workspace).",
        exists=True, file_okay=False, dir_okay=True,
    ),
    script: Path = typer.Argument(
        help="Directory B: absolute path to the target script (any location).",
        exists=True, file_okay=True, dir_okay=False,
    ),
    name: str = typer.Option(
        "", "--name", "-n",
        help="Node name. Defaults to script filename stem.",
    ),
    command: str = typer.Option(
        "", "--command", "-c",
        help="Explicit exec.command (e.g. 'python', '/bin/bash', '/abs/path/to/interp'). "
             "Required — no auto-detection (WW-2: detection is a dead end).",
    ),
):
    """Create a NODE.md in A pointing to a script in B (shortcut, no distribution).

    A is the cell workspace (governance home — runtime files, ledger, logs go here).
    B is where the script lives (may be outside any MOSS workspace). The absolute
    path is written into NODE.md — if B moves, the link breaks (honest failure).

    Not for distribution — this shortcut is local-only. For distributable cells,
    use `moss nodes create` and put the code inside the cell directory.
    """
    a_dir = workspace_dir.resolve()
    b_script = script.resolve()
    node_name = name or b_script.stem

    if not command:
        print_error("--command is required (no auto-detection by extension).")
        print_info("  Common values:")
        print_info("    --command python        # for .py scripts (spawner's sys.executable)")
        print_info("    --command /bin/bash     # for .sh scripts")
        print_info("    --command /abs/binary   # for anything else")
        raise typer.Exit(code=1)

    target_dir = a_dir / node_name
    if target_dir.exists():
        print_error(f"Directory already exists: {target_dir}")
        raise typer.Exit(code=1)

    target_dir.mkdir(parents=True, exist_ok=False)

    manifest = NodeManifest(
        name=node_name,
        description=f"Link to {b_script}",
        singleton=True,
        exec=ExecSpec(command=command, args=str(b_script)),
        instruction=(
            f"This node is a link to an external script:\n\n"
            f"  {b_script}\n\n"
            f"The link uses an absolute path — if the script moves, this node "
            f"stops working. Not intended for distribution."
        ),
    )
    manifest.write_file(target_dir)

    print_success(f"Node '{node_name}' linked at {target_dir}")
    print_info(f"  exec.command: {command}")
    print_info(f"  exec.args:    {b_script}")
    try:
        rel = target_dir.relative_to(Path.cwd())
    except ValueError:
        rel = target_dir
    print_info(f"  Test: moss nodes run {rel}")


# ===========================================================================
# creation: install — mark installed
# ===========================================================================

@nodes_app.command(name="install")
def install_node(
    path: str = typer.Argument(help="Path to node directory or NODE.md."),
):
    """Mark a node as installed (touches .installed marker).

    Does NOT run install steps. Read INSTALL.md, run the steps via bash, then
    call this command.
    """
    with Project.discover() as project:
        manifest = _resolve_target(project, path)
        if not manifest.file:
            print_error("Cannot install an ad-hoc node (no NODE.md on disk).")
            raise typer.Exit(code=1)

        cell_dir = Path(manifest.file).parent
        install_md = cell_dir / NodeManifest.INSTALL_FILENAME
        if not install_md.exists():
            print_warning(f"No {NodeManifest.INSTALL_FILENAME} in {cell_dir}.")
            print_info("Node requires no installation — nothing to do.")
            return

        installed_file = cell_dir / NodeManifest.INSTALLED_FILE
        installed_file.touch()
        print_success(f"Node '{manifest.name}' marked as installed ({installed_file}).")


# ===========================================================================
# startup: run — foreground blocking, CLI is owner
# ===========================================================================

@nodes_app.command(
    name="run",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
)
def run_node(
    ctx: typer.Context,
    target: str = typer.Argument(
        None,
        help="Path to node dir / NODE.md / .py script. Omit to find_upward from cwd.",
    ),
):
    """Launch a node cell in the foreground. CLI is owner (Ctrl+C stops cleanly).

    The spawn path is the single throat project.nodes.spawn_node — it enforces the
    pre-launch probe (check: in NODE.md) and the installed gate before exec.
    Extra args after `--` are appended to the child argv:

        moss nodes run nodes/tools/foo -- --port 8000 --debug
    """
    with Project.discover() as project:
        env = project.env
        manifest = _resolve_target(project, target)

        if not manifest.installed:
            install_path = (
                Path(manifest.file).parent / NodeManifest.INSTALL_FILENAME
                if manifest.file else "(ad-hoc)"
            )
            print_error(f"Node '{manifest.name}' is not installed.")
            print_info(f"  See {install_path}, run install steps, then:")
            print_info("    moss nodes install <path>")
            raise typer.Exit(code=1)

        extra_args = list(ctx.args) if ctx.args else None

        launcher = NodeLauncher.from_manifest(env, manifest)
        if extra_args:
            launcher.run.extend(extra_args)
        _print_launch_debug(launcher, env)

        try:
            returncode = asyncio.run(_foreground_run(
                project, manifest, extra_args, uid=launcher.runtime.cell.uid,
            ))
        except NodeProbeError as e:
            print_error(str(e))
            raise typer.Exit(code=1)
        except DuplicatedError as e:
            print_error(str(e))
            print_info("  moss nodes status         # inspect what's running")
            print_info("  moss nodes kill <address> # stop the running instance")
            raise typer.Exit(code=1)

        if returncode != 0:
            echo("")
            print_error(
                f"Node exited abnormally (returncode={returncode}). "
                f"See child stderr above for cause."
            )
        sys.exit(returncode)


async def _foreground_run(
    project: Project,
    manifest: NodeManifest,
    extra_args: list[str] | None = None,
    *,
    uid: str | None = None,
) -> int:
    """Spawn via the single throat, block in foreground, forward signals.

    The child inherits stdout/stderr (capture=None), so logs reach the terminal.
    SIGINT/SIGTERM → SIGTERM to the child; after _RUN_GRACE_SECONDS without exit,
    SIGKILL the process group (bottom-line, same as the old Popen path).

    uid: pin the cell uid so the address printed before spawn is the one the child gets.
    """
    loop = asyncio.get_running_loop()
    _runtime, managed = await project.nodes.spawn_node(manifest, extra_args=extra_args, uid=uid)
    proc = managed.process
    pgid = managed.meta.pgid
    grace_task: asyncio.Task | None = None

    def _forward(_signum=None, _frame=None):
        nonlocal grace_task
        try:
            proc.send_signal(signal.SIGTERM)
        except ProcessLookupError:
            pass
        if grace_task is None:
            grace_task = asyncio.ensure_future(_grace_kill_pgid(pgid))

    loop.add_signal_handler(signal.SIGINT, _forward)
    loop.add_signal_handler(signal.SIGTERM, _forward)
    try:
        return await proc.wait()
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.remove_signal_handler(sig)
            except (ValueError, RuntimeError):
                pass
        if grace_task is not None and not grace_task.done():
            grace_task.cancel()


async def _grace_kill_pgid(pgid: int | None) -> None:
    await asyncio.sleep(_RUN_GRACE_SECONDS)
    if pgid:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass


# ===========================================================================
# usage: answer-node — headless QA answering terminal (no GUI)
# ===========================================================================

@nodes_app.command(name="answer-node")
def answer_node(
    namespace: str = typer.Option(
        "", "--namespace", "-n",
        help="QA namespace to watch. Default: public ('').",
    ),
):
    """Answer QA questions broadcast on a namespace — headless, prompt-toolkit, no GUI.

    Minimal standalone QA terminal: watches a namespace and answers questions as
    they arrive. Runs in-process via Matrix.new (no subprocess, no node dir).
    """
    from ghoshell_moss.cli.nodes_answer import run_answer_node
    run_answer_node(namespace)


def _print_launch_debug(launcher: NodeLauncher, env) -> None:
    """Launch-debug section — printed before spawn.

    Operator sees: who / where / with what env / ledger location. First-order
    debug data for `moss nodes run`.
    """
    cell = launcher.runtime.cell
    ledger_path = CellRuntimeInfo.filepath(env.cell_runtimes_dir, cell.address)
    echo("")
    print_info("[run] Starting node cell")
    print_info(f"  address:   {cell.address}")
    print_info(f"  cwd:       {launcher.cwd}")
    print_info(f"  argv:      {' '.join(launcher.run)}")
    print_info(f"  ledger:    {ledger_path}")
    if cell.singleton:
        print_info(f"  singleton: true (lock '{launcher.runtime.locker_name()}')")
    else:
        print_info("  singleton: false")
    print_info("  env:")
    runtime_env = env.dump_runtime_scope()
    for key in sorted(runtime_env.keys()):
        value = runtime_env[key] or "(empty)"
        print_info(f"    {key:<30s}  {value}")
    print_info("--- child stdout/stderr below ---")


def _match_address(info_address: str, query: str) -> bool:
    return CellAddressCodec(info_address).match(query)


def _find_runtime(infos: list[CellRuntimeInfo], query: str) -> list[CellRuntimeInfo]:
    """Collect all runtime infos matching query. Returns [] if none, [one] on unique."""
    return [info for info in infos if _match_address(info.address, query)]


def _resolve_single_runtime(
    infos: list[CellRuntimeInfo], query: str, *, action: str,
) -> CellRuntimeInfo | None:
    """Resolve query to exactly one runtime. Print operator hint on ambiguity."""
    matches = _find_runtime(infos, query)
    if not matches:
        print_error(f"No runtime entry found for '{query}'.")
        return None
    if len(matches) > 1:
        print_error(
            f"Ambiguous '{query}' — matches {len(matches)} runtime entries. "
            f"Use full address to {action}:"
        )
        for m in matches:
            print_info(f"  {m.address}")
        return None
    return matches[0]


# ===========================================================================
# debug: status
# ===========================================================================

@nodes_app.command(name="status")
def status_nodes(
    address: str = typer.Argument(
        "", help="Node address to inspect. Omit to list all runtime entries.",
    ),
):
    """Show runtime status of nodes (reads CellRuntimeInfo ledger via node manager)."""
    with Project.discover() as project:
        manager = project.nodes
        runtime_dir = project.env.cell_runtimes_dir

        if address:
            _show_runtime_detail(manager, runtime_dir, address)
        else:
            _list_runtime(manager)


def _list_runtime(manager) -> None:
    infos = manager.list_runtimes()
    if not infos:
        print_info("No runtime entries found.")
        return

    rows: list[list[str]] = []
    for info in infos:
        state = "alive" if info.is_alive() else "stale"
        rows.append([
            info.address,
            info.cell.name,
            info.cell.role,
            str(info.pid) if info.pid else "—",
            state,
            "yes" if info.cell.singleton else "no",
        ])
    echo("")
    print_simple_table(
        data=rows,
        headers=["Address", "Name", "Role", "PID", "State", "Singleton"],
        title=f"Runtime Nodes ({len(rows)} found)",
    )


def _show_runtime_detail(manager, runtime_dir: Path, address: str) -> None:
    matched = _resolve_single_runtime(manager.list_runtimes(), address, action="inspect")
    if matched is None:
        return

    state = "alive" if matched.is_alive() else "stale"

    # Best-effort NodeManifest.description reverse lookup via node manager
    manifest_desc = "—"
    try:
        for _, m in manager.list_nodes(refresh=False).items():
            if m.name == matched.cell.name and m.category == matched.cell.category:
                manifest_desc = m.description or "—"
                break
    except Exception as e:
        print_warning(f"Manifest reverse lookup failed: {e}")

    echo("")
    print_simple_table(
        data=[
            ["address", matched.address],
            ["name", matched.cell.name],
            ["role", matched.cell.role],
            ["category", matched.cell.category or "—"],
            ["description", manifest_desc],
            ["state", state],
            ["pid", str(matched.pid)],
            ["pgid", str(matched.pgid)],
            ["start_time", str(matched.start_time)],
            ["singleton", "yes" if matched.cell.singleton else "no"],
            ["project_id", matched.cell.project_id or "—"],
            ["home", matched.cell.home or "—"],
            ["parent", matched.cell.parent_address or "—"],
            ["providing", ", ".join(matched.cell.providing) or "—"],
            ["event_level", matched.cell.event_level.name if matched.cell.event_level else "—"],
            ["ledger", str(CellRuntimeInfo.filepath(runtime_dir, matched.address))],
        ],
        headers=["Property", "Value"],
        title=f"Runtime Node: {matched.address}",
    )


# ===========================================================================
# cleanup: kill — maintenance action, no default defense
# ===========================================================================

@nodes_app.command(name="kill")
def kill_node(
    address: str = typer.Argument(help="Node address to kill."),
    force: bool = typer.Option(
        False, "--force", "-f",
        help="Immediate SIGKILL (skip graceful SIGTERM window).",
    ),
):
    """Kill a running node. Default: SIGTERM → 3s grace → SIGKILL. --force: immediate SIGKILL."""
    with Project.discover() as project:
        manager = project.nodes

        matched = _resolve_single_runtime(manager.list_runtimes(), address, action="kill")
        if matched is None:
            raise typer.Exit(code=1)

        # Hard floor: never kill the process that started us. A ghost (or an agent it
        # spawned) must not be able to shut its own shell down through this command.
        if matched.cell.role == "host" and manager.is_self_or_ancestor(matched.pid):
            print_error(
                f"Refusing to kill host '{matched.address}': it is this process or its "
                "ancestor. Run the command from outside the ghost."
            )
            raise typer.Exit(code=2)

        manager.kill_cell(matched.address, force=force)
        print_success(f"Killed {matched.address} (pid={matched.pid}).")


# ===========================================================================
# cleanup: prune — orphan killer (kills alive by default)
# ===========================================================================

@nodes_app.command(name="prune")
def prune_nodes(
    keep_alive: bool = typer.Option(
        False, "--keep-alive",
        help="Only remove dead entries; leave live orphans running.",
    ),
    force: bool = typer.Option(
        False, "--force", "-f",
        help="Immediate SIGKILL for live orphans (skip graceful window).",
    ),
    force_host: bool = typer.Option(
        False, "--force-host",
        help=(
            "Allow pruning a live host cell. Never applies to this process's own "
            "ancestor chain — that is a hard floor."
        ),
    ),
):
    """Prune stale runtime entries. Default: kills alive orphans (they hold singleton locks).

    --keep-alive: only remove dead entries. A live host is skipped unless
    --force-host, and never when it is this process or its ancestor.
    """
    with Project.discover() as project:
        manager = project.nodes

        removed, killed, skipped = manager.prune(
            keep_alive=keep_alive, force=force, force_host=force_host,
        )
        if removed == 0 and skipped == 0:
            print_info("No runtime entries to prune.")
            return

        msg = f"Pruned {removed} entries ({killed} killed alive)"
        if skipped:
            msg += f", {skipped} live entries kept"
        print_success(msg + ".")
