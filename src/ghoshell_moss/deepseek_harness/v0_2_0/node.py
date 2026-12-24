"""The dsh node — one dsh process, its page announced, a minimal channel.

This is the first node of the dsh family: it owns a dsh 0.2.0 web process through the
engine's launcher, announces the dsh web surface as a webview (a screen adopts it by
itself), and keeps the cell alive with a small channel.

Two responsibilities, deliberately separated:

- **install** — :func:`prepare_home` initializes a node home once: the hive directory
  (``.hive/``) holding the dsh home (``.hive/.dsh``), plus the node's ``.gitignore``. It is
  idempotent and never reprovisions an existing ``.dsh``: only the plugin bundle is replaced,
  and settings / storages / workspace.json are left alone. Invoked by the install step in
  ``INSTALL.md`` (``--install``), not by the runtime.
- **serve** — :class:`DshNodeRuntime` starts the launcher and :func:`main` provides the
  channel. The runtime assumes the home was installed; a missing environment is the
  probe's job (``check.py``) before spawn, not a second informal check here.

Two kinds of child: ``agents`` and ``ui`` are **gated** children — declared, closed, opened
by one action (``mount_child``) when the ghost actually needs them. The hive itself is
``DshHive``: its agent collection is both a child channel and the fixed ``agent_swarm``
RPC service registered on the gateway when the node starts.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

from ghoshell_dsh.v0_2_0 import DSH_VERSION
from ghoshell_dsh.v0_2_0.install import install_plugin, installed_patch, refresh_plugin
from ghoshell_dsh.v0_2_0.launcher import DshLauncher, DshLauncherConfig, resolve_dsh_binary

from ghoshell_moss.agents.blueprint.swarm import SwarmServer
from ghoshell_moss.contracts.subprocesses import Subprocesses
from ghoshell_moss.deepseek_harness.v0_2_0.page import new_page_channel
from ghoshell_moss.deepseek_harness.v0_2_0.hive import DshHive
from ghoshell_moss.core.blueprint.channel_builder import MutableChannel, new_channel
from ghoshell_moss.core.blueprint.states_channel import PrimeChannel, new_prime_channel
from ghoshell_moss.core.blueprint.matrix import Matrix
from ghoshell_moss.services.webview import WebViewDeclaration, WebViewServer

__all__ = [
    "DEFAULT_PORT",
    "DshNodeHome",
    "DshNodeRuntime",
    "main",
    "new_dsh_node_channel",
    "parse_args",
    "prepare_home",
    "run_node",
]

CHANNEL_NAME = "dsh"
"""The channel's own name — the mesh path comes from the cell alias, not from this."""

DEFAULT_PORT = 23080
"""The dsh node family's port band starts here (23080, 23081, ...)."""

DEFAULT_PROFILE = "web"
DEFAULT_TITLE = f"dsh {DSH_VERSION}"

HIVE_DIR = ".hive"
"""One directory = one hive: the engine home lives under it."""

DSH_HOME_DIR = ".dsh"

GITIGNORE = """\
# Runtime state of the dsh node — never committed.
# Sessions embed absolute paths (workspace, scratch, session refs), so none of it is portable.
.hive/
.installed
.env
__pycache__/
*.pyc

# Cell runtime logs (stdout/stderr of each launch).
runtime/*
!runtime/.gitignore
"""


@dataclass(frozen=True, slots=True)
class DshNodeHome:
    """What an initialized node home is made of."""

    root: Path
    hive: Path
    dsh_home: Path
    gitignore: Path
    plugin_patch: Path
    binary: str


def prepare_home(root: str | Path, *, profile: str = DEFAULT_PROFILE) -> DshNodeHome:
    """Initialize a node home once — idempotent, and never reprovisioning an existing home.

    A missing ``.dsh`` is provisioned by dsh itself first (``--dump-config``, no boot).
    An existing one is somebody's home already: only the plugin bundle is replaced, and
    settings / storages / workspace.json are not touched. The rest of the layout is
    created when absent.
    """
    root = Path(root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    hive_dir = root / HIVE_DIR
    hive_dir.mkdir(exist_ok=True)
    dsh_home = hive_dir / DSH_HOME_DIR
    gitignore = root / ".gitignore"
    if not gitignore.exists():
        gitignore.write_text(GITIGNORE, encoding="utf-8")
    binary = resolve_dsh_binary()
    patch = install_plugin(
        home=dsh_home,
        profile=profile,
        binary=binary,
        init=not dsh_home.exists(),
    )
    return DshNodeHome(
        root=root,
        hive=hive_dir,
        dsh_home=dsh_home,
        gitignore=gitignore,
        plugin_patch=patch,
        binary=binary,
    )


class DshNodeRuntime:
    """The cell's dsh process — started on channel startup, stopped with the cell."""

    def __init__(
        self,
        root: str | Path,
        *,
        profile: str = DEFAULT_PROFILE,
        port: int = DEFAULT_PORT,
        subprocesses: Subprocesses | None = None,
        title: str = DEFAULT_TITLE,
        logger: logging.Logger | None = None,
    ) -> None:
        self._root = Path(root).expanduser().resolve()
        self._profile = profile
        self._port = int(port)
        self._title = title
        self._subprocesses = subprocesses
        self._logger = logger or logging.getLogger("moss.dsh_node")
        self._launcher: DshLauncher | None = None
        self._url: str = ""

    @property
    def root(self) -> Path:
        return self._root

    @property
    def hive_dir(self) -> Path:
        """The hive the cell owns — the engine home under one directory."""
        return self._root / HIVE_DIR

    @property
    def dsh_home(self) -> Path:
        return self.hive_dir / DSH_HOME_DIR

    @property
    def launcher(self) -> "DshLauncher | None":
        """The live launcher once started — the connection the hive is built on."""
        return self._launcher

    @property
    def title(self) -> str:
        return self._title

    @property
    def port(self) -> int:
        """The live port once started; the configured one before that."""
        if self._launcher is not None:
            return self._launcher.config.port
        return self._port

    async def start(self) -> str:
        """Bring the dsh up; returns its web URL (with the launch token)."""
        if self._launcher is not None:
            return self._url
        dsh_home = self.dsh_home
        # The bundled plugin is versioned by its own content. Refresh it only when the bytes
        # changed: an upgraded package must not need a human to remember `--install`, and a
        # no-op start must not pay a copy (or a `--dump-config`) for nothing.
        refresh_plugin(
            home=dsh_home,
            profile=self._profile,
            binary=resolve_dsh_binary(),
        )
        config = DshLauncherConfig(
            home=dsh_home,
            profile=self._profile,
            port=self._port,
            plugin_patch=installed_patch(dsh_home),
            args=["--no-open"],
            readiness_timeout=60.0,
        )
        launcher = DshLauncher(config, subprocesses=self._subprocesses)
        await launcher.__aenter__()
        self._launcher = launcher
        self._url = launcher.web_url() or f"{config.base_url}/?token={launcher.token()}"
        return self._url

    async def close(self) -> None:
        launcher, self._launcher = self._launcher, None
        if launcher is not None:
            await launcher.__aexit__(None, None, None)

    def web_url(self) -> str:
        return self._url

    def status(self) -> str:
        running = self._launcher is not None and self._launcher.is_running()
        lines = [
            f"dsh {DSH_VERSION}",
            f"home: {self._root}",
            f"hive: {self.hive_dir}",
            f"dsh home: {self.dsh_home}",
            f"profile: {self._profile}",
            f"port: {self.port}",
            f"running: {running}",
            f"web: {self._url or '-'}",
        ]
        return "\n".join(lines)

    def notice(self, name: str = "") -> str:
        """The one-line self-description. ``name`` is the hive's, i.e. this node's own name.

        The name already carries the engine version by convention (``dsh_0_2_0_rc_2``), so the
        notice does not repeat it: one identity, stated once, in the same words the channel path
        and every callback use.
        """
        running = self._launcher is not None and self._launcher.is_running()
        state = "running" if running else "stopped"
        head = name or f"dsh {DSH_VERSION}"
        return f"{head} · {state} · :{self.port} · home {self._root.name}"


def new_dsh_node_channel(
    runtime: DshNodeRuntime,
    hive: "DshHive | None" = None,
    *,
    name: str = CHANNEL_NAME,
) -> PrimeChannel:
    """The node's own channel — its facts, its places, and a cold read of its agents.

    Driving an agent is the swarm RPC (`agent_swarm/<hive>`): open / send / configure /
    steer live on `SwarmAgentCap` in a script. This channel keeps what belongs to the node:
    its facts and places, cold reads of the roster (`agents` / `agent`), a few control
    verbs (`watch` / `cancel` / `retire`), and the gated `ui` child (dsh's own client API).
    """
    chan = new_prime_channel(
        gate=True,
        name=name,
        description="a dsh hive — one dsh web process, its page as a window, and the agents it holds.",
    )

    @chan.build.notice
    def _notice() -> str:
        line = runtime.notice(name)
        if hive is not None:
            sessions = hive.agents().list_sessions()
            running = sum(1 for item in sessions if item.state().phase.value == "running")
            line += f" · agents: {len(sessions)} (running {running})"
        return line

    @chan.build.named_notices
    def _named_notices() -> dict[str, str | None]:
        # Small, stable facts the ghost decides with every time — who can compose an agent, and
        # where one may act. The cold reads keep the schemas; these keep the picture.
        if hive is None:
            return {}
        places = hive.workspaces()
        presets = hive.presets()
        return {
            "workspaces": "\n".join(_workspace_row(place) for place in places)
            or "(none declared)",
            "presets": "\n".join(_preset_row(item) for item in presets)
            or "(none declared)",
        }

    @chan.build.refresh_meta
    async def _refresh_meta() -> None:
        if hive is not None:
            await hive.refresh_if_stale()

    @chan.build.instruction
    def _instruction() -> str:
        return (
            "A dsh node: it owns one dsh web process — its page is a window on the screen — and "
            "holds the agent sessions of a swarm hive.\n\n"
            "Driving agents is pure code: the same collection is the `agent_swarm/<hive>` RPC "
            "service on the gateway (use `SwarmAgentCap` / `moss gateway call` in a script). "
            "This channel is the node's control and observation surface.\n"
            "- `status` — home, profile, port, running state, page URL.\n"
            "- `web_url` — the page URL, token included.\n"
            "- `workspaces` — the declared places an agent may be created in, each with the "
            "directory it bounds. `create_workspace(path, name)` declares a new one.\n"
            "- `agents` — cold read: the roster, a summary line plus one row per agent "
            "(`agent(name)` for one); filter with `phase`.\n"
            "- `watch(name, session_id)` / `cancel(name, reason)` / `retire(name, reason)` — "
            "control verbs on existing agents.\n"
            "- `ui` — the page itself, a gated child channel: dsh's own client API (`layout`, "
            "`sidebarRight`, `slots`, …), driven by code run inside the page."
        )

    # The page bridge needs the connection, not the hive: it is a transport to the browser, and it
    # exists whether or not anything is being driven.
    page_channel = new_page_channel(runtime.launcher) if runtime.launcher is not None else None

    @chan.build.virtual_children
    def _children() -> dict[str, MutableChannel]:
        # Declared, not mounted: the catalog the notice exposes. Mounting is the ghost's action.
        children: dict[str, MutableChannel] = {}
        if page_channel is not None:
            children["ui"] = page_channel
        return children

    @chan.build.command(name="workspaces", blocking=False, always_observe=True)
    async def _workspaces() -> str:
        """Cold read: the declared places, each with the directory it bounds.

        A place is the permission boundary an agent acts inside, so the path is part of the answer,
        not decoration — and the id is what an agent is opened behind.
        """
        if hive is None:
            return "failed: this node holds no agents runtime"
        places = hive.workspaces()
        if not places:
            return "(no workspaces)"
        return "\n".join(_workspace_row(item) for item in places)

    @chan.build.command(name="create_workspace", blocking=False, always_observe=True)
    async def _create_workspace(path: str, name: str = "") -> str:
        """Declare a place inside this hive's root — the project home — nothing is predefined.

        A workspace is a directory an agent may act inside; creating one is a runtime act, not
        something the environment hands you. The call returns only after the engine has reported
        the place back, so a following open can use it immediately.

        :param path: resolved against the hive root (the project home). Outside it is refused,
            never clamped.
        :param name: what callers address it by from then on; empty = the engine names it.
        :return: `ok: <name> · <id>`, or `failed: <reason>`.
        """
        if hive is None:
            return "failed: this node holds no agents runtime"
        try:
            place = await hive.create_workspace(path, name)
        except Exception as exc:  # noqa: BLE001 — a refused place is a fact, not a crash
            return f"failed: {exc}"
        return f"ok: {place.name or place.id} · {place.id}"

    @chan.build.command(name="agents", blocking=False, always_observe=True)
    async def _agents(phase: str = "") -> str:
        """Cold read: the hive's agents — a phase summary line, then one row per agent.

        :param phase: optional phase filter (created / input / reasoning / tool_use / running /
            output / idle / closed); empty = all.
        """
        if hive is None:
            return "failed: this node holds no agents runtime"
        states = [item.state() for item in hive.agents().list_sessions()]
        if phase:
            states = [state for state in states if state.phase.value == phase]
        if not states:
            return "(no agents)"
        counts: dict[str, int] = {}
        for state in states:
            counts[state.phase.value] = counts.get(state.phase.value, 0) + 1
        summary = " · ".join(f"{key} {value}" for key, value in sorted(counts.items()))
        return "\n".join([f"agents: {len(states)} ({summary})"] + [_agent_row(state) for state in states])

    @chan.build.command(name="agent", blocking=False, always_observe=True)
    async def _agent(name: str) -> str:
        """Cold read: one agent's state — name, id, phase, preset, cwd, sandbox."""
        if hive is None:
            return "failed: this node holds no agents runtime"
        try:
            state = hive.agents().get(name).state()
        except Exception as exc:  # noqa: BLE001
            return f"failed: {exc}"
        return _agent_row(state)

    @chan.build.command(name="watch", blocking=False, always_observe=True)
    async def _watch(name: str, session_id: str) -> str:
        """Take up a session that already exists, under this name.

        :param name: the runtime name to address it by from now on.
        :param session_id: the engine session id to take up.
        :return: `ok: <session id>`, or `failed: <reason>`.
        """
        if hive is None:
            return "failed: this node holds no agents runtime"
        try:
            agent = await hive.agents().watch(name, session_id)
        except Exception as exc:  # noqa: BLE001
            return f"failed: {exc}"
        return f"ok: {agent.id}"

    @chan.build.command(name="cancel", blocking=False, always_observe=True)
    async def _cancel(name: str, reason: str = "") -> str:
        """Stop the turn in flight of one agent; ``reason`` reaches the agent itself."""
        if hive is None:
            return "failed: this node holds no agents runtime"
        try:
            await hive.agents().get(name).cancel(reason)
        except Exception as exc:  # noqa: BLE001
            return f"failed: {exc}"
        return "ok"

    @chan.build.command(name="retire", blocking=False, always_observe=True)
    async def _retire(name: str, reason: str = "") -> str:
        """End an agent's membership: stop its carrier, then drop it from the roster."""
        if hive is None:
            return "failed: this node holds no agents runtime"
        try:
            await hive.agents().retire(name, reason=reason)
        except Exception as exc:  # noqa: BLE001
            return f"failed: {exc}"
        return "ok"

    @chan.build.command(name="status", blocking=False, always_observe=True)
    async def _status() -> str:
        """Home, profile, port, running state, and the dsh web URL."""
        return runtime.status()

    @chan.build.command(name="web_url", blocking=False, always_observe=True)
    async def _web_url() -> str:
        """The dsh web URL, including the per-launch token."""
        return runtime.web_url() or "(not running)"

    return chan


# --------------------------------------------------------------------------- #
# formatting helpers
# --------------------------------------------------------------------------- #


def _workspace_row(item) -> str:
    """One place, as a ghost reads it: what to call it, its id, and the directory it bounds."""
    name = item.name or item.title or item.id
    return f"{name} · {item.id} · {item.path}"


def _preset_row(item) -> str:
    head = f"{item.id} · {item.name}" if item.name else item.id
    return f"{head} — {item.description}" if item.description else head


def _agent_row(item) -> str:
    bits = [
        item.name,
        item.id,
        item.phase.value,
        f"preset={item.preset or '-'}",
        item.cwd or "-",
    ]
    sandbox = (item.config or {}).get("sandbox")
    if sandbox:
        bits.append(f"sandbox={sandbox}")
    return " · ".join(bits)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="dsh-node", description="dsh 0.2.0 node")
    parser.add_argument("--home", default="", help="node home; empty = the cell's home")
    parser.add_argument("--profile", default=DEFAULT_PROFILE, help="dsh process profile")
    parser.add_argument(
        "--port", type=int, default=DEFAULT_PORT,
        help=f"dsh web port (the node family starts at {DEFAULT_PORT})",
    )
    parser.add_argument("--title", default=DEFAULT_TITLE, help="the webview's title")
    parser.add_argument(
        "--install", action="store_true",
        help="initialize the node home and exit (the INSTALL.md step)",
    )
    return parser.parse_args(argv)


async def main(matrix: Matrix) -> None:
    """The cell main: start dsh, serve the channel, announce its page — governed by the Matrix.

    Every dependency comes from the Matrix container rather than from this file: the subprocess
    manager, the logger, and the swarm RPC. The hive's runtime is entered inside the same
    ``async with``, so the node's own lifetime governs it (倒挂): when the cell goes down, the
    agents go down with it, not the other way round.
    """
    args = parse_args(sys.argv[1:])
    root = Path(args.home).expanduser() if args.home else Path(matrix.home)
    runtime = DshNodeRuntime(
        root,
        profile=args.profile,
        port=args.port,
        subprocesses=matrix.processes,
        title=args.title,
        logger=matrix.logger,
    )
    url = await runtime.start()
    print(f"[dsh-node] home: {runtime.root}", flush=True)
    print(f"[dsh-node] dsh web: {url}", flush=True)

    # The node's name comes from its own declaration (``NODE.md`` -> the cell), never from the
    # alias a launcher happened to pick: one name for the declaration, the channel and every
    # callback, so a result can always be walked back to the thing that produced it.
    hive_name = getattr(matrix.this, "name", "") or CHANNEL_NAME
    hive = DshHive(
        runtime.launcher,
        name=hive_name,
        root=matrix.project_home,
        logger=matrix.logger,
    )
    channel = new_dsh_node_channel(runtime, hive, name=hive_name)
    try:
        async with hive:
            await hive.refresh_if_stale()
            # The fixed swarm RPC contract — `agent_swarm/<hive name>` on the gateway surface.
            await matrix.register(SwarmServer.new(matrix, hive))
            await WebViewServer.serve(
                matrix,
                WebViewDeclaration(
                    url=url,
                    title=runtime.title,
                    description="the dsh web surface owned by this node",
                    icon="brain",
                ),
            )
            await matrix.provide_channel(channel)
    finally:
        await runtime.close()
        print("[dsh-node] stopped", flush=True)


def run_node() -> None:
    """Node entry — install a home, or start the cell and serve."""
    args = parse_args(sys.argv[1:])
    if args.install:
        root = Path(args.home).expanduser() if args.home else Path.cwd()
        home = prepare_home(root, profile=args.profile)
        print(f"[dsh-node] home initialized: {home.root}")
        print(f"  hive:      {home.hive}")
        print(f"  dsh home:  {home.dsh_home}")
        print(f"  gitignore: {home.gitignore}")
        print(f"  plugin:    {home.plugin_patch}")
        print(f"  binary:    {home.binary}")
        return
    Matrix.discover().run(main)


if __name__ == "__main__":
    run_node()
