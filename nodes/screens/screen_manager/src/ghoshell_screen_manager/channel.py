"""The model-facing channel: window semantics over one store.

The model owns arrangement; the human owns where to look. Items materialize into
one pool. Arranging picks a subset of the pool into a named group and shows it;
everything not in a group floats on the desktop. So the model's main move is
``arrange(group, ids)`` — pick and place in one step.

Every command that moves the screen lands immediately and returns a receipt;
nothing here waits on a person. The one place time is a first-class argument is
the veil — a gesture declares its duration, and the command resolves when that
duration ends, so a gesture and a spoken clause can share one clock.

Frames go out through an injected ``surface`` (headless = a no-op) rather than
through ``CommandUtil``, for the same reason the store is injected: the node wires
both to ``Matrix`` and tests wire both to a recorder.
"""

from __future__ import annotations

import logging

logger = logging.getLogger("moss")

import asyncio
import contextlib
import itertools
import json
import random
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Protocol

from ghoshell_moss.core.blueprint.channel_builder import CommandUtil, new_channel
from ghoshell_moss.core.blueprint.states_channel import new_prime_channel
from ghoshell_moss.core.concepts.channel import Channel
from ghoshell_moss.types.topics.ghost import (
    GHOST_CONTENT_DELTA,
    GHOST_CONTEXT,
    GHOST_REASONING_DELTA,
    GHOST_TOOL_CALL,
)

from . import projection as P
from .audio import AudioSource
from .mock import demo_items
from .model import ScreenModel, compute_layout

__all__ = ["build_screen_channel"]


class _ClauseFeed(Protocol):
    """Whatever the node wires to the bus — the stage's ear on the conversation."""

    @property
    def running(self) -> bool: ...
    async def start(self, on_clause: Callable[[Any], Awaitable[None]]) -> None: ...
    async def stop(self) -> None: ...


class _EventFeed(Protocol):
    """Whatever the node wires to the bus — the ghost's own state and actions.

    Same shape as ``_ClauseFeed`` on purpose: one protocol per feed would mean the
    caller's code says "start the clause feed" and "start the event feed" with two
    different verbs for the same gesture. What differs is the callback, not the
    plumbing — so only the payload type differs here.
    """

    @property
    def running(self) -> bool: ...
    async def start(self, on_event: Callable[[Any], Awaitable[None]]) -> None: ...
    async def stop(self) -> None: ...


class _Surface(Protocol):
    async def broadcast(self, frame: dict[str, Any]) -> None: ...

    def rail_state(self) -> str:
        """How the human's sidebar currently stands — ``expanded`` / ``collapsed``.

        One of the few facts the surface owns rather than the store: the human
        folds the sidebar in the browser, and the materialized area of the stage
        changes with it. The model needs it because that area is what it arranges
        into — arranging blind puts items where the human cannot see or click them.
        """
        ...

    async def capture(self, timeout: float = 8.0) -> str: ...
    async def capture_camera(self, timeout: float = 8.0) -> str: ...
    async def request_share(self) -> None: ...
    async def speech_audio(self, data: bytes, mime: str = "audio/wav") -> None: ...
    async def request_camera(self) -> None: ...
    def camera_state(self) -> str: ...
    def user_state(self) -> str: ...
    def add_audio(self, path: str) -> str: ...

    def input_state(self) -> str:
        """The human's input posture — ``ptt-holding`` / ``typing`` / ``idle``."""
        ...

    def viewport_state(self) -> str:
        """The current screen window's size — ``1815x1352@1``, empty until said.

        Which window is *the* screen is a human decision (they press a button on
        the masked page), and this number is how that decision becomes visible:
        the page that holds the screen is the only one reporting, so the fragment
        changing means the screen moved. Size is also the input a gesture needs —
        see the region-based veil gestures, which are size-free by design.
        """
        ...


class _NoSurface:
    async def broadcast(self, frame: dict[str, Any]) -> None:
        return None

    async def capture(self, timeout: float = 8.0) -> str:
        raise RuntimeError("no screen surface (headless)")

    async def capture_camera(self, timeout: float = 8.0) -> str:
        raise RuntimeError("no screen surface (headless)")

    def camera_state(self) -> str:
        return ""

    async def request_share(self) -> None:
        return None

    async def request_camera(self) -> None:
        return None

    async def speech_audio(self, data: bytes, mime: str = "audio/wav") -> None:
        return None

    def rail_state(self) -> str:
        return ""

    def input_state(self) -> str:
        return ""

    def viewport_state(self) -> str:
        return ""


def _split_ids(raw: Any) -> list[str]:
    """Split an id list. ``|`` is the separator to write — ``arrange``/``raise``.

    Why not ``,``: CTML runs ``ast.literal_eval`` on an attribute that carries no
    type suffix, and ``"0,1"`` is a valid Python literal — it arrives here as the
    *tuple* ``(0, 1)``, so every caller has to remember ``ids:str=...`` or the call
    dies on ``'tuple' object has no attribute 'split'``. ``"0|1"`` is not a
    literal, so it stays the string it looks like and the call is written plainly.

    A real sequence is still accepted (a caller may pass one, and the comma path
    parsed into a tuple before this existed): both spellings mean the same thing.
    """
    if isinstance(raw, (list, tuple, set)):
        return [str(s).strip() for s in raw if str(s).strip()]
    return [s.strip() for s in str(raw).replace("|", ",").split(",") if s.strip()]


# 说话弹幕的分段点：这些字符之后可以断一句，读起来才像人在说。
_SPEECH_BREAKS = "，。！？；：、,.!?;: \t\n"


def _cut_speech(buf: str, max_chars: int) -> tuple[str, str]:
    """Cut one spoken piece off ``buf`` at a punctuation/whitespace break.

    Takes the *last* break inside the cap, not the first: a complete sentence in
    the buffer should leave as one readable piece instead of being shredded at
    every comma. Returns ``("", buf)`` while the buffer is still too short and
    has no break — the caller keeps reading. A piece is capped at ``max_chars``.
    """
    text = buf.lstrip()
    if not text:
        return "", ""
    limit = min(len(text), max_chars)
    for i in range(limit - 1, -1, -1):
        if text[i] in _SPEECH_BREAKS:
            return text[: i + 1].strip(), text[i + 1 :]
    if len(text) > max_chars:
        return text[:max_chars].strip(), text[max_chars:]
    return "", buf


# 字幕默认那一档: 两边都投. 这块屏是我和人共用的一扇窗, 默认状态下两边说的话
# 都在上面才看得懂一段对话; 而"只投我自己"是出门时的动作 —— ``stage(talk="ghost")``
# 是那块屏要推给观众时才用的值, 那时对面的话不是我该广播的.
DEFAULT_TALK = "both"

# 字号是这块屏唯一的"看起来多大"的旋钮, 而它取决于观看距离 —— 直播时人隔着一个屏,
# 24px 的字幕等于没有字幕. 默认给直播那一档; 页面用 --talk-size 接住它, 所以改一次
# 字号底部字幕和我这边的弹幕一起变, 不会一半大一半小.
DEFAULT_TALK_SIZE = 32

# 工具调用和我说话走同一根带子, 但它是旁注不是台词: 比正文小一档, 不另开旋钮.
_TOOL_LINE_RATIO = 0.75

# 我说的话被切句之后, 文本是一次性到齐的 (ClauseTopic 不等播放) —— 所以弹幕
# 不能跟着一起瞬间起飞, 要隔着 _GHOST_TALK_GAP 秒一条条排队飘出去; 太长的一句
# 按说话的方式再切成短段 (与 stage.say 同一个切法).
_GHOST_TALK_GAP = 1.5
_GHOST_TALK_MAX_CHARS = 28


def _talk_pieces(text: str, max_chars: int = _GHOST_TALK_MAX_CHARS) -> list[str]:
    pieces: list[str] = []
    rest = (text or "").strip()
    while rest:
        piece, nxt = _cut_speech(rest, max_chars)
        if not piece:
            piece, nxt = rest[:max_chars].strip(), rest[max_chars:]
        if piece:
            pieces.append(piece)
        rest = nxt.lstrip()
    return pieces


def build_screen_channel(
    model: ScreenModel,
    *,
    surface: _Surface | None = None,
    audio: AudioSource | None = None,
    clauses: "_ClauseFeed | None" = None,
    events: "_EventFeed | None" = None,
    surface_url: str | Callable[[], str] | None = None,
    speech: Any = None,
    name: str = "webview_screen",
    description: str | None = None,
) -> Channel:
    """Compose the screen channel over a store.

    :param model: window state — the single source of truth, shared with the surface.
    :param surface: the web broadcaster. None = headless (tests).
    :param audio: the audio source the mock commands drive. None = no audio knob.
    :param events: the ghost's own feed (``GhostEventTopic`` in) — its state light
        and its tool calls. None = the stage cannot show what the ghost is doing.
    :param clauses: the conversation feed (``ClauseTopic`` in). None = the stage
        cannot mirror the conversation, so ``stage`` stays off and says so.
    :param surface_url: where the human surface lives, surfaced as a warm notice
        fragment so the model can discover it without a fixed port. May be a
        callable (resolved lazily, after the surface binds its ephemeral port).

    The stage's mirror (``stage(talk=...)``) starts on at ``DEFAULT_TALK`` — see
    ``_open_the_mirror``; the command is how you change it, not how you turn it on.
    """
    surface = surface or _NoSurface()

    def _url() -> str:
        if surface_url is None:
            return ""
        return surface_url() if callable(surface_url) else surface_url

    async def _emit(frame: dict[str, Any]) -> None:
        await surface.broadcast(frame)

    def _as_id(value: Any) -> str:
        """Coerce an item handle to the string the store keys on.

        ``item="2"`` reaches us as the int 2 — CTML runs attribute values through
        ``literal_eval`` and the annotation is not binding (the T1 family). Handles
        are strings everywhere else, so normalize here instead of making every
        caller remember to write ``:str``.
        """
        return str(value)

    def _require(item_id: Any) -> str:
        item_id = _as_id(item_id)
        if model.get(item_id) is None:
            CommandUtil.raise_observe(f"no item {item_id!r} — pool() lists them")
        return item_id

    # The faces are gated so the root stays thin: the notice lists them and
    # `mount_child(name)` opens one.
    chan = new_prime_channel(
        name=name,
        description=description
        or (
            "the screen body: windows (items) materialize into a pool, arranged "
            "into groups on a stage; unarranged items float on a desktop. Gestures "
            "ride a veil; MOSS presence rides the background."
        ),
        gate=True,
    )

    windows = new_channel(
        name="windows",
        description="screen windows — the pool of items: open / navigate / arrange / focus / raise / pool",
    )
    stage_chan = new_channel(
        name="stage",
        description="screen stage — what is shown over it: stage flags, danmaku, on-screen text, theme, presence",
    )
    draw = new_channel(
        name="draw",
        description="screen veil — draw on it: mark / box / circle / arrow / paint / veil / clear_veil",
    )
    debug = new_channel(
        name="debug",
        description="screen debug aids — mock_scene / mock_audio / probe_audio",
    )
    vision = new_channel(
        name="vision",
        description=(
            "screen vision — 主动看屏: screenshot 取回当前屏（含 iframe）的截图; "
            "camera_screenshot 取摄像头小窗的一帧（小窗开着时才可用）; "
            "还没开共享/摄像头时先 ask 让页面弹出授权让人类点一下"
        ),
    )
    audio_chan = new_channel(
        name="audio",
        description=(
            "screen audio playback — play audio files on the screen page: play / queue / "
            "stop / next / settings / clear / load_list / export_list; the queue and "
            "player state are the server's, the page only plays. Discovery is not a "
            "command: look at `{screen node}/runtime/audio/` with the shell."
        ),
    )

    @chan.build.instruction
    def instruction() -> str:
        # 只写 interface 说不出的东西。命令各自做什么，签名和 docstring 已经反射给
        # 模型了；在这里再复述一遍会随代码漂移成谎话（channel_builder 的明写红线）。
        return (
            "You own how the screen is arranged; the human owns where to look and "
            "whether a node lives — the sidebar, whose state the notice carries, is how "
            "they switch groups. Two kinds of windows share the pool: ones a node "
            "adopted (its url belongs to that node and cannot be re-pointed) and ones "
            "you opened yourself. A group's shape is derived from how many ids it "
            "holds — sizes are never yours to give. Commands are grouped into gated "
            "faces (windows / stage / draw / debug / vision) — mount a face with "
            "mount_child(name) before using its commands. "
            "The human often speaks by voice (PTT / free-listening) or types; the "
            "`input` notice tells you which (ptt-holding / typing / idle), so while "
            "he is talking you can simply wait_next. He hears your `say`; the `answer` "
            "stream in the notes drawer is longer — keep say short and put detail in "
            "content / checkpoints. "
            "The `user` notice names who the human declared is at the screen (a chip "
            "they edit on the page; never read from the OS account). "
            "Per-ghost human prompts live under `{screen node}/runtime/prompts/{ghost}/` "
            "as markdown files with a frontmatter description; the human summons them "
            "by typing `/` in the input box — write or edit them with file tools. "
            "For audio playback, look for files under `{screen node}/runtime/audio/` "
            "(or anywhere readable by the shell); the gated `audio` face plays them."
        )

    # -- materialization ---------------------------------------------------

    @windows.build.command(name="open")
    async def open_window(url: str, label: str = "", group: str = "", icon: str = "") -> str:
        """Materialize a window. By default it floats on the desktop.

        ``url`` is the window's content (a local node surface or any http page).
        The store assigns the item's handle — the return value names it, keep it
        for later commands. Pass ``group`` to land it directly in a group;
        otherwise it waits on the desktop until you arrange it.
        """
        try:
            item = model.open(url, label=label, group=group, icon=icon or None)
        except ValueError as e:
            CommandUtil.raise_observe(str(e))
        await _emit(P.open_frame(item))
        await _emit(P.state_frame(model))
        where = f"#{item.group}" if item.group else "desktop"
        return f"[screen] opened #{item.id} → {where}"

    @windows.build.command(name="open_file")
    async def open_file(path: str, label: str = "", group: str = "", icon: str = "") -> str:
        """Materialize a window from a local html file.

        The page is served from this screen's own origin — the only way an iframe can
        show a file that lives on the machine. No extra server, no extra port: opening
        a window belongs to the screen, not to a new node. A relative path resolves
        against the workspace root; nothing outside it is readable, and only html is
        accepted.

        :param path: workspace-relative or absolute path to an .html file
        :param label: the window's name; defaults to the file's name
        :param group: land it directly in a group; empty = the desktop
        """
        from pathlib import Path as _Path

        add = getattr(surface, "add_local", None)
        if add is None:
            CommandUtil.raise_observe("this surface cannot serve local files")
            return ""
        try:
            url = add(_Path(path))
        except ValueError as e:
            CommandUtil.raise_observe(str(e))
            return ""
        try:
            item = model.open(url, label=label or _Path(path).stem, group=group, icon=icon or None)
        except ValueError as e:
            CommandUtil.raise_observe(str(e))
            return ""
        await _emit(P.open_frame(item))
        await _emit(P.state_frame(model))
        where = f"#{item.group}" if item.group else "desktop"
        return f"[screen] opened #{item.id} → {where} ({url})"

    @windows.build.command(name="navigate")
    async def navigate(id: str, url: str) -> str:
        """Point a hand-opened item at a new url — a ``page.goto``-style move.

        Only items you opened yourself can be re-pointed. A webview window's url
        belongs to its node, so navigating one is rejected.
        """
        id = _as_id(id)
        try:
            item = model.navigate(id, url)
        except (ValueError, KeyError) as e:
            CommandUtil.raise_observe(str(e))
        await _emit(P.open_frame(item))
        return f"[screen] #{item.id} → {url}"

    @windows.build.command(name="arrange")
    async def arrange(
        ids: str, group: str, family: str = "grid", dir: str = "lr", description: str = ""
    ) -> str:
        """Pull items into a group, in order, and show it. Your main move.

        ``ids`` is a ``|``-separated list of item ids in display order — any subset
        of the pool, including items already in another group (they move here).
        Write ``ids="0|1|2"``; do NOT write a comma list (``"0,1"`` is a Python
        literal, so CTML hands it over as a tuple instead of the string you meant).
        ``group`` names the arrangement (created on first use). ``family`` is grid
        (equal split), stack (one master + a strip), bare (one item, whole stage, no
        window chrome at all — for a page that should stand on the screen instead
        of looking like another window) or pip (one item on the whole
        stage, a second floating over a corner — the shape to reach for when
        something should *stay* on screen without taking space from what is being
        shown). ``dir`` is lr / tb for grid and stack; for pip it is br / bl / tr /
        tl (a corner of the stage) or rail (the bottom of the left sidebar — it
        takes nothing from the stage, and it comes and goes with the sidebar).
        The shape is derived from the count — you never give sizes.
        ``description`` is the one line the sidebar shows when the human hovers the
        group — write it for a person ("终端 + 编辑器：一起改代码"), not as a log.
        """
        try:
            layout = model.arrange(
                group, _split_ids(ids), family=family, dir=dir, description=description
            )
        except (ValueError, KeyError) as e:
            CommandUtil.raise_observe(str(e))
        await _emit(P.state_frame(model))
        return (
            f"[screen] #{group} ← [{', '.join(_split_ids(ids))}] "
            f"{family} {dir} ({layout.cols}x{layout.rows})"
        )

    @windows.build.command(name="activate")
    async def activate(group: str = "") -> str:
        """Show a group, or the desktop (empty ``group``). You may switch too."""
        try:
            model.activate(group)
        except ValueError as e:
            CommandUtil.raise_observe(str(e))
        await _emit(P.activate_frame(model, by_model=True))
        where = f"#{group}" if group else "desktop"
        return f"[screen] showing {where}"

    @windows.build.command(name="dismiss")
    async def dismiss(id: str) -> str:
        """Send an item back to the desktop — off its group, still in the pool."""
        id = _require(id)
        item = model.dismiss(id)
        await _emit(P.state_frame(model))
        return f"[screen] #{id} → desktop" if item else f"[screen] #{id} is already floating"

    @windows.build.command(name="destroy")
    async def destroy(id: str) -> str:
        """Remove an item from the pool. An adopted item is tombstoned, not revived."""
        id = _require(id)
        model.destroy(id)
        await _emit(P.close_frame(id))
        await _emit(P.state_frame(model))
        return f"[screen] removed #{id}"

    @windows.build.command(name="overlay")
    async def overlay(id: str = "") -> str:
        """Let one item stand on the screen — no frame, no title bar, no background.

        The arena keeps rendering underneath: this is not a window replacing the
        desk, it is a presence over it (something whose own page is transparent then
        reads as standing there). Empty ``id`` takes it away. Focus is the other
        thing — focus means "look only at this one".
        """
        id = _as_id(id) if id else ""
        try:
            model.set_overlay(id or None)
        except (ValueError, KeyError) as e:
            CommandUtil.raise_observe(str(e))
        await _emit(P.state_frame(model))
        return f"[screen] overlay {'#' + id if id else 'clear'}"

    @stage_chan.build.command(name="presence")
    async def presence(path: str = "") -> str:
        """Put a page on the desk as whoever *lives* here — the ghost itself.

        Not a window and not an overlay: a presence has no handle, belongs to no
        group and survives every rearrange, because it is furniture of the desk the
        way the MOSS lettering is. So it can be there in the first frame — start the
        node with ``--presence PATH`` and the screen opens with someone standing on
        it, no command needed, nothing to wait for.

        ``overlay`` is the other tool: an overlay is a window that dropped its
        chrome, so it must be opened first. Reach for ``overlay`` for *content* that
        should stand (a poster, a page), and ``presence`` for *who the screen
        belongs to* — one of it, set once, never arranged.

        ``path``: a workspace-relative or absolute ``.html`` (served from this
        screen's own origin, same rule as ``open_file``; a transparent background
        makes it read as standing on the desk). Empty clears it.
        """
        if not path:
            model.set_presence_default(None)
            await _emit(P.state_frame(model))
            return "[screen] presence clear"
        add = getattr(surface, "add_local", None)
        if add is None:
            CommandUtil.raise_observe("this surface cannot serve local files")
            return ""

        try:
            url = add(Path(path))
        except ValueError as e:
            CommandUtil.raise_observe(str(e))
            return ""
        # An explicit call names the occupant of *this desk* — the one a theme that
        # says nothing about occupants falls back to. A theme that brings its own
        # one may still override it for as long as it is worn.
        model.set_presence_default(url)
        await _emit(P.state_frame(model))
        return f"[screen] presence {url}"

    async def _apply_theme_presence(name: str) -> bool:
        """Let the theme decide who stands on the desk; ``True`` = the desk changed.

        A theme is a scene, not a palette, so "is anyone standing here, and who"
        belongs to it. Three shapes of ``presence``:

        - ``"works/…/someone.html"`` — this scene brings its own occupant; it is
          served from the screen's own origin and put on the desk before the page
          hears about the switch.
        - ``false`` — an empty desk. The page hides the occupant; the url is left
          alone so the next theme that wants it still finds it.
        - ``true`` or absent — back to the occupant this node was configured with
          (``--presence``, or an explicit ``presence`` command).

        Nothing is broadcast when the answer is "same person as before": a theme
        that only changes colours must not churn the desk.
        """
        read = getattr(surface, "theme", None)
        spec = read(name) if callable(read) else None
        want = spec.get("presence", True) if isinstance(spec, dict) else True
        before = model.presence()
        if isinstance(want, str) and want.strip():
            try:
                model.set_presence(surface.add_local(Path(want.strip())))
            except ValueError as e:
                # A theme pointing at a page that isn't there must not take the
                # desk down with it: report it, and fall back to the configured one.
                print(f"[screen] theme {name}: presence rejected: {e}", flush=True)
                model.restore_presence()
        else:
            model.restore_presence()
        return model.presence() != before

    @stage_chan.build.command(name="theme")
    async def theme(name: str = "") -> str:
        """Wear a palette — the desk's colours come from ``themes/<name>.json``.

        A theme is a json of CSS variables, not code: adding one means dropping a
        file next to the others and passing its name. The colours are deliberately
        *not* in this repository's Python — a colour written here would outlive the
        palette it belonged to (the tool-call line was green long after the desk was
        not), so the model names a role and the page looks the colour up.

        Empty ``name`` reads back: the one in force, and what else is on the shelf.
        """
        list_themes = getattr(surface, "themes", None)
        available = list_themes() if callable(list_themes) else []
        if not name:
            return f"[screen] theme {model.theme()}" + (
                f" (available: {', '.join(available)})" if available else "")
        if available and name not in available:
            CommandUtil.raise_observe(
                f"no such theme: {name} (available: {', '.join(available)})")
            return ""
        model.set_theme(name)
        # A theme is a scene, not a palette: besides the colours it may name the
        # occupant of the desk. ``true``/absent keeps whoever the node was started
        # with, ``false`` is an empty desk, and a path lends this theme its own
        # page — so "who stands here" travels with the look instead of living in a
        # boot flag that every theme would have to agree with.
        occupant = await _apply_theme_presence(name)
        await _emit({"type": "theme", "name": model.theme()})
        if occupant:
            await _emit(P.state_frame(model))
        return f"[screen] theme {model.theme()}"

    @windows.build.command(name="focus")
    async def focus(id: str = "") -> str:
        """Show one item alone, full stage; ``id`` empty leaves the focus.

        A *view*, not a layout: any pooled item will do, grouped or not. It never
        moves an item between groups.
        """
        target = _as_id(id) if id not in ("", None) else None
        try:
            model.set_focus(target)
        except (KeyError, ValueError) as e:
            CommandUtil.raise_observe(str(e))
        await _emit(P.focus_frame(target))
        return f"[screen] focus #{target}" if target else "[screen] focus exited"

    @windows.build.command(name="float")
    async def float_group() -> str:
        """Send the whole active group back to the desktop."""
        freed = model.float_all()
        await _emit(P.state_frame(model))
        return f"[screen] {len(freed)} item(s) → desktop" if freed else "[screen] nothing to float"

    @windows.build.command(name="raise")
    async def raise_items(ids: str) -> str:
        """Pull items to the front of the pool — nearest the eye.

        ``ids`` is a ``|``-separated list in the order you want them to end up
        showing: your first id becomes the closest. Everything else keeps its
        relative order behind them. The pool is what home shows when nothing is
        arranged: items nearer the front are bigger, sharper and drawn on top,
        and when the pool holds more than it can show, the front is also who
        stays visible. A newly opened window lands at the front on its own.
        """
        wanted = _split_ids(ids)
        try:
            order = model.raise_to_front(wanted)
        except (ValueError, KeyError) as e:
            CommandUtil.raise_observe(str(e))
        await _emit(P.state_frame(model))
        return f"[screen] front: {' '.join(order[: len(wanted)])}"

    @windows.build.command(name="pool", always_observe=True)
    async def pool() -> str:
        """List the whole pool — the desktop, and every group in order.

        Every item carries where it came from. The ids alone answer "how many", but
        not "why two": two tiles with one label and one url look identical on the page
        and are a different question entirely from two live providers. The address is
        the only thing that tells them apart, so it is printed, not remembered.
        """
        arena = model.arena() or "desktop"
        by_id = {item.id: item for item in model.items()}
        lines = [
            f"showing: #{arena}",
            f"order: {' '.join(model.pool_order()) or '-'}",
            f"desktop: {', '.join(model.desktop_items()) or '-'}",
        ]
        for g in model.groups():
            mark = "*" if g == model.arena() else " "
            lines.append(f"{mark} #{g}: {', '.join(model.group_items(g))}")
        for iid in model.pool_order():
            item = by_id.get(iid)
            if item is None:
                continue
            face = (item.face_line or "").strip()
            doing = ""
            if item.awaiting is not None:
                doing += f" [awaiting: {item.awaiting.description or '?'}]"
            if item.action is not None:
                doing += f" [action: {item.action or 'running'}]"
            origin = f"service {item.service}" if item.service else "hand-opened"
            group = f"group {item.group}" if item.group else "desktop"
            lines.append(
                f"  #{iid} {item.label or iid}"
                + (f" ({face})" if face else "")
                + doing
                + f" — {origin}, {group}, {item.url}"
            )
        return "\n".join(lines)

    # -- veil gestures (time-aware) ----------------------------------------
    #
    # 一次手势 = 一个块：有 id、有 duration，几何由页面每帧现查 —— 所以窗口一动，它仍指着
    # 同一块砖（"说名字"而不是"画坐标"：坐标会过期，名字不会）。duration<=0 是常驻，等
    # scope 关掉或 clear_veil 收：画面不该比它自己的时间片活得更久。
    #
    # 画出去的东西必须读得回来（veil()）—— 否则两秒后我就不知道屏上还剩什么，
    # 而"状态"应当是我读得到的，不是我记得住的。

    _veil_seq = itertools.count(1)
    _veil: dict[int, dict[str, Any]] = {}

    def _dur_txt(duration: float) -> str:
        return f"{duration}s" if duration > 0 else "hold"

    def _rect_of(item: str, region: str) -> str:
        """The drawing area: a named region, or ``"x,y,w,h"`` fractions of the item.

        Fractions rather than pixels because the pool rearranges: a pixel rect is a
        lie the moment the window moves, while a fraction scales with the tile. The
        numbers are still *measured* — open the page and ask the DOM, or read them off
        a screenshot; they are an address with a scale, not a guess.
        """
        if isinstance(region, str) and region in ("full", "left", "right", "top", "bottom"):
            return region
        # `region: str` 只是注解，CTML 走的是 literal_eval：`region="0,0,1,0.03"` 到这里
        # 是 list，不是字符串（T1 那条老病）。收下两种写法，别让调用者猜。
        if isinstance(region, str):
            parts: list[Any] = [p.strip() for p in region.split(",")]
        elif isinstance(region, (list, tuple)):
            parts = list(region)
        else:
            CommandUtil.raise_observe(f"region must be a name or fractions, got {region!r}")
        if len(parts) != 4:
            CommandUtil.raise_observe(
                f"region must be full/left/right/top/bottom or 'x,y,w,h' fractions of "
                f"the item, got {region!r}"
            )
        try:
            vals = [float(p) for p in parts]
        except (TypeError, ValueError):
            CommandUtil.raise_observe(f"region fractions must be numbers: {region!r}")
        if any(v < 0 or v > 1 for v in vals):
            CommandUtil.raise_observe(f"region fractions run 0..1: {region!r}")
        if vals[2] <= 0 or vals[3] <= 0:
            CommandUtil.raise_observe(f"region width/height must be > 0: {region!r}")
        return ",".join(f"{v:g}" for v in vals)

    def _where(g: dict[str, Any]) -> str:
        if g["gesture"] == "arrow":
            return f"#{g['src']}.{g['src_region']} → #{g['dst']}.{g['dst_region']}"
        if g["gesture"] == "paint":
            first = str(g.get("script", "")).strip().splitlines()
            return f"paint {first[0][:32]!r}" if first else "paint (empty)"
        if g["gesture"] == "danmaku":
            text = str(g["content"])
            where = f"#{g['item']}" if g.get("item") else "stage"
            ax, ay = g.get("at_x", -1.0), g.get("at_y", -1.0)
            if ax is not None and ay is not None and ax >= 0 and ay >= 0:
                return f"pinned {ax:.2f},{ay:.2f} @{where} {text[:20]}"
            return f"{g.get('motion', 'rtl')} @{where} {text[:20]}"
        return f"#{g['item']}.{g['region']}"

    async def _gesture(kind: str, duration: float, **fields: Any) -> None:
        gid = next(_veil_seq)
        _veil[gid] = {
            "gesture": kind,
            "duration": duration,
            "until": None if duration <= 0 else time.monotonic() + duration,
            **fields,
        }
        await _emit(P.veil_frame(kind, id=gid, duration=duration, **fields))
        try:
            if duration > 0:
                await asyncio.sleep(duration)
            else:
                await asyncio.Event().wait()
        except asyncio.CancelledError:
            # 时间片先关，画面跟着收 —— 这就是"动作、话、截图落在同一个 scope"的那半句。
            _veil.pop(gid, None)
            with contextlib.suppress(BaseException):
                await asyncio.shield(_emit(P.veil_frame("remove", id=gid)))
            raise
        finally:
            _veil.pop(gid, None)

    async def _send_danmaku(content: str, duration: float = 6.0, motion: str = "",
                            color: str = "", size: float = 30, lane: int = 0,
                            item: str = "", turns: float = 1.0,
                            at_x: float = -1.0, at_y: float = -1.0,
                            angle: float = 0.0, region: str = "",
                            overlap: bool = False) -> str:
        """Validate one bullet and put it on the veil.

        Shared by the ``danmaku`` command and by ``__content__``: the checks and the
        receipt are the same thing, and two copies of them would drift.
        """
        # CTML parses attribute values as literals, so content="1" arrives as the
        # int 1. A one-digit danmaku is a normal thing to send ("54321"), so coerce
        # here instead of asking every caller to remember :str.
        content = str(content)
        if motion not in ("", "rtl", "ltr", "orbit", "diag"):
            CommandUtil.raise_observe(
                f"motion must be empty / rtl / ltr / orbit / diag, got {motion!r}"
            )
        if size <= 0:
            CommandUtil.raise_observe(f"size must be > 0, got {size!r}")
        if (at_x >= 0) != (at_y >= 0):
            CommandUtil.raise_observe("at_x and at_y go together: give both or neither")
        if at_x >= 0 and not (0 <= at_x <= 1 and 0 <= at_y <= 1):
            CommandUtil.raise_observe(
                f"at_x / at_y are fractions of the box, 0..1; got {at_x!r}, {at_y!r}"
            )
        if region not in ("", "left", "right", "top", "bottom"):
            CommandUtil.raise_observe(
                f"region must be empty / left / right / top / bottom, got {region!r}"
            )
        if motion and motion != "diag" and angle:
            CommandUtil.raise_observe("angle only applies to motion='diag'")
        if not motion:
            motion = "rtl" if random.random() < 0.7 else "ltr"
        if item:
            item = _require(item)
        await _gesture("danmaku", duration, content=content, motion=motion,
                       color=color, size=size, lane=lane, item=item, turns=turns,
                       at_x=at_x, at_y=at_y, angle=angle, region=region,
                       overlap=overlap)
        tail = f"#{item}" if item else "stage"
        pinned = at_x >= 0
        where = f"at {at_x:.2f},{at_y:.2f}" if pinned else f"{motion} lane={lane or 'auto'}"
        if motion == "diag" and not pinned:
            where = f"diag {angle or '±random'}° lane={lane or 'auto'}"
        if region and not pinned:
            where = f"{where} in {region}"
        return (f"[screen] danmaku @{tail} {where} "
                f"({_dur_txt(duration)}) — {content[:24]}")

    # -- what the stage mirrors ----------------------------------------------

    # One command, flags growing over time: every new thing the stage can show
    # arrives as a flag here, not as another verb.
    # ``talk`` is one flag with three values, not two booleans: two booleans would
    # encode "his but not mine", which nobody wants, and one meaningless pair.
    #
    # On by default: a stage that waits for somebody to remember the switch reads,
    # from the audience's side, as a broken stage rather than a quiet one. Which of
    # the two voices it mirrors is ``DEFAULT_TALK``'s business, not this line's.
    # ``size`` rides here beside ``talk`` for the same reason: it is a property of
    # the mirror as a whole (one screen, one viewing distance), not of a command.
    stage_flags: dict[str, Any] = {"talk": DEFAULT_TALK, "size": DEFAULT_TALK_SIZE}
    _live_bullets: set[asyncio.Task] = set()
    # 我的句子到弹幕之间的一条队列: _on_clause 只入队, worker 一条条隔着间隔发.
    _ghost_talk_queue: asyncio.Queue[str] = asyncio.Queue()
    _ghost_talk_task: asyncio.Task | None = None
    # The delta stream currently open on the page ("" | "reasoning" | "content"), so
    # the next event of another kind can close it explicitly.
    _delta_stream: str = ""
    # 当前卡在哪一个 tool 上（"" = 没有）. 总线只有 tool/call 没有 tool/result ——
    # 下一个事件（新的 delta / 新的 tool / idle）就是它结束了.
    _current_tool: str = ""

    async def _ghost_talk_worker() -> None:
        try:
            while True:
                piece = await _ghost_talk_queue.get()
                bullet = asyncio.create_task(_send_danmaku(
                    piece, duration=8.0, motion="rtl", size=stage_flags["size"],
                    overlap=True,
                ))
                _live_bullets.add(bullet)
                bullet.add_done_callback(_live_bullets.discard)
                await asyncio.sleep(_GHOST_TALK_GAP)
        except asyncio.CancelledError:
            pass

    async def _on_clause(clause: Any) -> None:
        """A finished sentence, mirrored onto the stage — legibly.

        Two shapes, because the two sides want different things. His sentences
        stack at the bottom, newest under the last, because reading order matters
        and a sentence that flies across shows its tail first. Mine fly in from the
        right: shorter, and watching them arrive is part of seeing me talk.
        """
        text = str(getattr(clause, "text", "") or "").strip()
        # 谁的话到了屏上 —— DEBUG 级: 排查"听侧/说侧有没有接上"时把它打开就够了,
        # 平时一句话一行会把日志淹掉.
        logger.debug("[clause] role=%r text=%r", getattr(clause, "role", ""), text[:12])
        mode = stage_flags["talk"]
        if not text or mode == "off":
            return
        role = str(getattr(clause, "role", "") or "")
        # 服务端记忆: 对话(双方 clause)进 journal, 页面重载后可拉回.
        model.add_journal("talk", text, role=role)
        # "ghost" mirrors only my own speech — the mode for a stage that goes out
        # to an audience, where the other side's words are not mine to broadcast.
        if mode == "ghost" and role != "ghost":
            return
        if role == "ghost":
            # 说侧的 clause 到了 —— 屏上每一个"站在那儿的东西"都该跟着动嘴。
            # 一条独立的帧: 弹幕管文字, 这一条管身体, 两者各自可以缺席.
            await _emit({"type": "mouth", "role": "ghost", "chars": len(text)})
            # 文本一到就切句, 但不立即一起飞: 入队, 由 worker 隔着 _GHOST_TALK_GAP
            # 一条条发 (弹幕是一句一句的, 不是一瞬间全屏). 长句再按说话的方式切短.
            nonlocal _ghost_talk_task
            for piece in _talk_pieces(text):
                _ghost_talk_queue.put_nowait(piece)
            if _ghost_talk_task is None or _ghost_talk_task.done():
                _ghost_talk_task = asyncio.create_task(_ghost_talk_worker())
            # 我的句子飞成弹幕，不入底部的字幕框；但对话列表（抽屉）要看到双方，
            # 所以带一个 log_only 帧，页面只把它记进列表，不画到舞台上。
            await _emit({"type": "talk", "text": text, "role": "ghost",
                         "size": stage_flags["size"], "log_only": True})
            return
        await _emit({"type": "talk", "text": text, "role": role or "user",
                     "size": stage_flags["size"]})

    async def _on_event(event: Any) -> None:
        """What I am doing, mirrored: a state light and the actions.

        Two very different things arrive here and they get different shapes. A
        lifecycle event is a *state* — the stage holds one bit (thinking or not)
        and draws it as an edge, so the top of the screen is the answer to "is it
        working on something" without a single glyph. A tool call is an *event* —
        it happened, once — so it rides the same band my sentences do, and reads
        as one more thing I did.

        The model's reasoning / answer delta streams arrive as their own events:
        they go to the page as ``stream_delta`` frames (the bubble), and the open
        stream is closed with ``stream_end`` when any other event arrives.
        """
        nonlocal _delta_stream, _current_tool
        kind = str(getattr(event, "event", "") or "")
        content = str(getattr(event, "content", "") or "")
        # context is state, not conversation — it survives talk=off (a screen that
        # mirrors nothing still shows the ghost's window).
        if kind == GHOST_CONTEXT:
            payload = dict(getattr(event, "payload", {}) or {})
            data = {
                "content": content,
                "percent": payload.get("percent", 0.0),
                "used": payload.get("used", 0),
                "window": payload.get("window", 0),
                "compact_at": payload.get("compact_at", 0),
                "soon": bool(payload.get("soon", False)),
            }
            model.set_context(data)
            await _emit({"type": "context", **data})
            return
        mode = stage_flags["talk"]
        if mode == "off":
            return
        if kind in (GHOST_REASONING_DELTA, GHOST_CONTENT_DELTA):
            if _current_tool:
                _current_tool = ""
                await _emit({"type": "state", "thinking": True, "tool": ""})
            stream = "reasoning" if kind == GHOST_REASONING_DELTA else "content"
            if _delta_stream != stream:
                if _delta_stream:
                    await _emit({"type": "stream_end", "stream": _delta_stream})
                _delta_stream = stream
            if content:
                model.add_journal(stream, content, append=True)
                await _emit({"type": "stream_delta", "stream": stream, "text": content})
            return
        if _delta_stream:
            model.close_journal(_delta_stream)
            await _emit({"type": "stream_end", "stream": _delta_stream})
            _delta_stream = ""
        if kind == "ghost/wait":
            if _current_tool:
                _current_tool = ""
                await _emit({"type": "state", "tool": ""})
            # 思考结束、轮次交回后的期待: 顶栏左边展示的一行字 (空串 = 清掉).
            await _emit({"type": "wait", "expect": str(getattr(event, "content", "") or "")})
            return
        if kind.startswith("ghost/lifecycle/"):
            _current_tool = ""
            await _emit({"type": "state", "thinking": kind.endswith("thinking"), "tool": ""})
            return
        # ``ghost`` mode is the audience-facing one: my own speech only. My actions
        # are mine to show — they are what I am doing on the stage's behalf.
        if kind not in (GHOST_TOOL_CALL, "dsh/tool/call"):
            return
        # 这条链上"我在思考"没有独立的事件：ghost/lifecycle/thinking 是旧脑那一路发的，
        # DSH 的大脑只在收尾时发 idle。所以一次工具调用就是"我正在做事"的心跳 ——
        # 灯和桌面上的那个人都靠它亮起来；它们各自带 keep 窗口，没人续就自己灭。
        text = str(getattr(event, "content", "") or "").strip()
        _current_tool = text or "tool"
        await _emit({"type": "state", "thinking": True, "tool": _current_tool})
        if not text:
            return
        # unified notes timeline: tool calls land beside clauses and typed input.
        model.add_journal("tool", text)
        await _emit({"type": "journal_entry", "entry": {"kind": "tool", "text": text, "at": time.time()}})
        # 颜色分工：我说的话是紫的，我做的事是冰蓝的 —— 一行字是"说"还是"做"，
        # 一眼该分得出来。这里递的是**角色**（tool），不是某一串十六进制：
        # 颜色归主题，页面拿着角色去查 --accent-2。上一版这里写着 "#7ad7ff"，
        # 于是换主题时只有这一行字留在旧颜色上 —— 又一个"颜色比主题活得久"。
        bullet = asyncio.create_task(_send_danmaku(
            f"▸ {text}", duration=8.0, motion="rtl",
            size=stage_flags["size"] * _TOOL_LINE_RATIO, overlap=True,
            color="tool",
        ))
        _live_bullets.add(bullet)
        bullet.add_done_callback(_live_bullets.discard)

    async def _apply_stage(mode: str) -> None:
        """The switch itself — one path for the command and for startup.

        Startup goes through the same code on purpose: a default that takes a
        different road than the command is a default nobody has ever exercised.
        """
        nonlocal _delta_stream, _current_tool
        if clauses is not None:
            if mode != "off" and not clauses.running:
                await clauses.start(_on_clause)
            elif mode == "off" and clauses.running:
                await clauses.stop()
        if events is not None:
            if mode != "off" and not events.running:
                await events.start(_on_event)
            elif mode == "off" and events.running:
                await events.stop()
        if mode == "off":
            # Turning the mirror off takes the lines with it: a transcript
            # left frozen on the stage is a picture of a conversation that is
            # no longer happening.
            if _delta_stream:
                model.close_journal(_delta_stream)
                await _emit({"type": "stream_end", "stream": _delta_stream})
                _delta_stream = ""
            nonlocal _ghost_talk_task
            if _ghost_talk_task is not None and not _ghost_talk_task.done():
                _ghost_talk_task.cancel()
            _ghost_talk_task = None
            while not _ghost_talk_queue.empty():
                _ghost_talk_queue.get_nowait()
            await _emit({"type": "stream_reset"})
            await _emit({"type": "talk", "clear": True})
            _current_tool = ""
            await _emit({"type": "state", "thinking": False, "tool": ""})
        stage_flags["talk"] = mode


    @stage_chan.build.command(name="stage")
    async def stage(talk: str | None = None, size: float | None = None,
                    watch: bool | None = None) -> str:
        """What the stage mirrors of the conversation itself.

        ``talk`` mirrors the conversation itself as danmaku, in three values:
        ``both`` (the default — his sentences stack at the bottom, mine fly in from
        the right), ``off`` (a stage that narrates nothing: for a screen that is not
        in a conversation right now), or ``ghost`` (mine only — the value to use when
        the screen is going out to an audience, because then his words are not mine
        to broadcast).

        ``size`` is the mirror's font size in px — one number for both voices, the
        subtitles at the bottom and my bullets alike, because both are read from the
        same distance. It is also the reason this is a stage flag and not a command
        of its own: two knobs would let the two halves of one conversation drift to
        different sizes. A stream is watched from farther away than a desk, so the
        default leans large; ``size`` is how that judgement is corrected without
        touching the page.


        Empty = read the flags back. More flags land here as the stage learns to
        show more; they arrive as arguments, never as new commands.

        ``watch`` is the auto-follow switch: while on, a tile that becomes
        active folds into the projected view (awaiting first, newest first)
        even if it is not in the shown group; it is never retracted when its
        activity ends — a newer one takes the main slot. Off restores the
        chosen arena untouched.        """
        if talk is not None:
            mode = str(talk).strip().lower()
            if mode not in ("off", "both", "ghost"):
                CommandUtil.raise_observe(
                    f"talk must be off / both / ghost, got {talk!r}"
                )
            if mode != "off" and clauses is None:
                CommandUtil.raise_observe(
                    "no conversation feed is wired on this node — stage(talk) needs "
                    "the ClauseTopic subscription"
                )
            await _apply_stage(mode)
        if size is not None:
            if not size > 0:
                CommandUtil.raise_observe(f"size must be > 0, got {size!r}")
            stage_flags["size"] = float(size)
            # 不带文字的 talk 帧: 页面把它当字号本身, 不画新的一行. 已经挂在屏上的
            # 旧行也跟着变 —— 改字号是"这块屏现在多大", 不是"下一句多大".
            await _emit({"type": "talk", "size": stage_flags["size"]})

        if watch is not None:
            if model.set_watch(bool(watch)):
                await _emit(P.state_frame(model))
        shown = ", ".join(f"{k}={v}" for k, v in stage_flags.items())
        return f"[{name}] stage: {shown}, watch={model.watch_on()}"
    @draw.build.command(name="mark", blocking=False)
    async def mark(item: str, region: str = "full", duration: float = 2.0,
                   color: str = "", width: float = 3) -> str:
        """Fill-highlight a region of an item. Resolves after ``duration``.

        ``region``: full / left / right / top / bottom. ``duration`` > 0 is the block's
        life; a scope that closes earlier takes it away, which is how a drawing and the
        clause it belongs to end together. ``color`` empty = the veil's default (green).
        ``width`` is the border in pixels.
        """
        item = _require(item)
        await _gesture("mark", duration, item=item, region=_rect_of(item, region),
                       color=color, width=width)
        return f"[screen] mark #{item}.{region} ({_dur_txt(duration)})"

    @draw.build.command(name="box", blocking=False)
    async def box(item: str, region: str = "full", duration: float = 2.0,
                  color: str = "", width: float = 3) -> str:
        """Draw a rectangle around a region of an item — the screenshot-tool box.

        Same arguments as ``mark``; the difference is what it says: ``mark`` fills
        (look here), ``box`` outlines (this thing / this area). ``region`` also takes
        ``"x,y,w,h"`` as fractions of the item (e.g. ``"0,0,1,0.035"`` for a header
        strip) — measured, not guessed, and it survives a resize.
        """
        item = _require(item)
        await _gesture("box", duration, item=item, region=_rect_of(item, region),
                       color=color, width=width)
        return f"[screen] box #{item}.{region} ({_dur_txt(duration)})"

    @draw.build.command(name="circle", blocking=False)
    async def circle(item: str, region: str = "full", duration: float = 2.0,
                     color: str = "", width: float = 3) -> str:
        """Draw an ellipse inside a region of an item — a circled detail.

        Same arguments as ``box``. A fraction rect makes a precise circle: ``circle``
        inscribes the ellipse in whatever area ``region`` names.
        """
        item = _require(item)
        await _gesture("circle", duration, item=item, region=_rect_of(item, region),
                       color=color, width=width)
        return f"[screen] circle #{item}.{region} ({_dur_txt(duration)})"

    @draw.build.command(name="arrow", blocking=False)
    async def arrow(src: str, dst: str, duration: float = 2.0, color: str = "",
                    width: float = 3, src_region: str = "full",
                    dst_region: str = "full") -> str:
        """Draw an arrow from one item to another. Resolves after ``duration``.

        Both ends are *addresses*, not coordinates: ``src`` / ``dst`` are item ids and
        ``src_region`` / ``dst_region`` pick where on the item the end lands (the centre
        of that region). So the arrow keeps pointing at the right thing after the pool
        is rearranged — something a painted pixel cannot promise.
        """
        src, dst = _require(src), _require(dst)
        await _gesture(
            "arrow", duration, src=src, dst=dst, src_region=src_region,
            dst_region=dst_region, color=color, width=width,
        )
        return f"[screen] arrow #{src}.{src_region} → #{dst}.{dst_region} ({_dur_txt(duration)})"

    @draw.build.command(name="paint", blocking=False)
    async def paint(script: str, item: str = "", duration: float = 3.0,
                    color: str = "") -> str:
        """Hand-draw on the veil: ``script`` is JavaScript, called once per frame.

        It receives ``(ctx, box, t, dpr)`` — the veil's 2D context, the target item's
        box ``{x, y, w, h}`` in page pixels (or the whole stage when ``item`` is empty),
        how long this block has been alive in ms, and the device pixel ratio. Whatever it draws
        rides the veil, so it can be aimed at a window and it moves with the pool.

        There is no library of canned animations on purpose: an animation here is
        something I write, the same way a page in co_browser or an artifact is. The
        lifetime is *not* mine to invent though — ``duration`` and ``clear_veil``
        apply exactly as they do to the shapes, because something that moves must
        still be something I can take back.

        A draw that throws paints its error where the block is, instead of failing
        silently: "nothing appeared" and "the script is broken" must not look alike.
        """
        if item:
            item = _require(item)
        await _gesture("paint", duration, script=script, item=item, color=color)
        first = script.strip().splitlines()[0] if script.strip() else ""
        where = f"#{item}" if item else "the stage"
        return f"[screen] paint over {where} ({_dur_txt(duration)}) — {first[:48]}"

    @stage_chan.build.command(name="danmaku", blocking=False)
    async def danmaku(content: str, duration: float = 6.0, motion: str = "",
                      color: str = "", size: float = 30, lane: int = 0,
                      item: str = "", turns: float = 1.0,
                      at_x: float = -1.0, at_y: float = -1.0,
                      angle: float = 0.0, region: str = "",
                      overlap: bool = False) -> str:
        """Send one line of text flying across the screen — a danmaku bullet.

        Not a caption: a line with a direction, a lane and its own time slice.

        ``motion``: empty = the page decides (mostly right → left, sometimes left →
        right, the way a real comment feed looks) — say ``rtl`` / ``ltr`` only when
        one direction matters, ``orbit`` for a circle around the centre (one lap per
        ``turns``), ``diag`` for a diagonal, ``angle`` in degrees (0 = a random
        ±17–30°, whichever way the feed feels). ``duration`` is the line's life, and
        the line covers its path exactly once in that time — so ``duration`` is the
        speed knob too, one clock, not two. ``size`` is the font size in px.

        ``at_x`` / ``at_y`` turn the flight off: both as fractions of the box
        (``0.5, 0.35`` is centre-slightly-up) pins the line there, and ``duration``
        becomes how long it stays — 0 keeps it until ``clear_veil``. Fractions, not
        pixels: the window can move and the line still sits where you meant. Two
        numbers rather than one ``"x,y"`` string on purpose — this protocol parses
        attribute values as literals, so a comma string arrives as a tuple.

        Shoot several lines and let them settle: ``lane`` empty (0) spreads them over
        the box with the middle lanes favoured and the edges rarer, ``item`` confines
        the flight to that item's box (default: the whole stage), ``color`` empty =
        the veil's default. ``region`` narrows it further — ``left`` / ``right`` /
        ``top`` / ``bottom``, halves of the box — so two clouds can fly toward each
        other from the edges. Pin ``lane`` 1..N only to place one line deliberately.

        Lanes are *assigned*, not hoped for: a lane is held for as long as its
        occupant is alive, and a line whose lane is still busy waits its turn
        instead of stacking on top — "stacked" and "flashing by" are different
        things, and only one of them is readable.
        """
        return await _send_danmaku(
            content, duration=duration, motion=motion, color=color, size=size,
            lane=lane, item=item, turns=turns, at_x=at_x, at_y=at_y,
            angle=angle, region=region, overlap=overlap,
        )

    @stage_chan.build.command(name="say")
    async def say_speech(chunks__, duration: float = 6.0, gap: float = 1.0,
                         size: float = 30, color: str = "",
                         max_chars: int = 28) -> str:
        """Say it on the screen: your line flies out as queued danmaku bullets.

        Unlike ``danmaku`` (one bullet, random direction), what you say is split
        into short pieces at punctuation/whitespace and pieces are launched one
        after another with a short gap; the page picks a free band for each but
        never defers the start (``overlap``), so pieces flow continuously without
        stacking on top of each other. Direction is fixed (right → left).

        Streaming input: a piece flies as soon as it is complete; the command
        blocks until the last piece has finished its flight.

        :param duration: seconds one piece takes to cross the screen.
        :param gap: seconds between launching consecutive pieces.
        :param size: font size in px.
        :param color: bullet colour; empty = the veil's default.
        :param max_chars: cap on one piece's length — longer text is cut.
        """
        if duration <= 0:
            CommandUtil.raise_observe(f"duration must be > 0, got {duration!r}")
        if gap < 0:
            CommandUtil.raise_observe(f"gap must be >= 0, got {gap!r}")
        if max_chars < 4:
            CommandUtil.raise_observe(f"max_chars must be >= 4, got {max_chars!r}")
        pieces: list[str] = []
        tasks: list[asyncio.Task] = []

        async def _launch(piece: str) -> None:
            pieces.append(piece)
            # overlap: the lane scheduler picks a free band but never defers the
            # start — pieces flow one after another instead of waiting for the
            # previous flight to leave the screen.
            tasks.append(asyncio.create_task(_send_danmaku(
                piece, duration=duration, motion="rtl", color=color,
                size=size, overlap=True,
            )))
            await asyncio.sleep(gap)

        try:
            buf = ""
            async for chunk in chunks__:
                buf += str(chunk)
                while True:
                    piece, buf = _cut_speech(buf, max_chars)
                    if not piece:
                        break
                    await _launch(piece)
            rest = buf.strip()
            while rest:
                piece, nxt = _cut_speech(rest, max_chars)
                if not piece:
                    piece, nxt = rest[:max_chars].strip(), rest[max_chars:]
                if piece:
                    await _launch(piece)
                rest = nxt.lstrip()
            if tasks:
                await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            for task in tasks:
                task.cancel()
            raise
        if not pieces:
            return "[screen] say (nothing)"
        return f"[screen] say — {len(pieces)} piece(s) rtl: " + " | ".join(pieces[:4])

    # 走普通 command 而不是 content_command: 后者把 interface 固定成
    # ChannelRuntime.__content__ 那张模板, 反射给模型的签名因此只剩一行, 我写的说明
    # 会丢. 内容是靠名字认的 (Command.is_magic_command), 所以叫 __content__ 的普通命令
    # 一样会被当成 content 口.
    @stage_chan.build.command(name="__content__")
    async def content(chunks__) -> str | None:
        """Say it on the screen: the text becomes a danmaku bullet.

        The short way to put a line where people look — no command name, no
        parameters, one scope's worth of text is one bullet. It flies the way the
        default feed does (mostly right → left, its own lane, six seconds of life).

        Reach for ``danmaku`` when direction, position, size or lifetime matters;
        reach for this when the sentence is the whole point.
        """
        text = "".join([chunk async for chunk in chunks__]).strip()
        if not text:
            return None
        return await _send_danmaku(text)

    @draw.build.command(name="veil", blocking=False)
    async def veil() -> str:
        """Read back what is on the veil right now — gesture, address, time left.

        ``[screen] veil clear`` when nothing is drawn. Use it instead of remembering:
        the veil is state, and state is something you read.
        """
        now = time.monotonic()
        for gid in [g for g, v in _veil.items() if v["until"] is not None and v["until"] <= now]:
            _veil.pop(gid, None)
        if not _veil:
            return "[screen] veil clear"
        parts = []
        for gid, g in _veil.items():
            left = "hold" if g["until"] is None else f"{max(0.0, g['until'] - now):.1f}s"
            parts.append(f"#{gid} {g['gesture']} {_where(g)} ({left})")
        return "[screen] veil: " + "; ".join(parts)

    @draw.build.command(name="clear_veil", blocking=False)
    async def clear_veil(duration: float = 0.0) -> str:
        """Take every veil gesture off the screen — now, or after ``duration`` seconds.

        The sweep is an action like the drawing is, so it belongs on the same clock:
        open it with a duration and the picture ends exactly when the moment does.
        Cancel it — the scope it was emitted in closing, an interrupt — and the
        ``finally`` still clears: nothing I drew outlives the moment it was for.
        """
        try:
            if duration > 0:
                await asyncio.sleep(duration)
        finally:
            n = len(_veil)
            _veil.clear()
            with contextlib.suppress(BaseException):
                await asyncio.shield(_emit(P.veil_frame("clear")))
        return f"[screen] veil cleared ({n})"

    # -- mock / debug -------------------------------------------------------

    @debug.build.command(name="mock_scene")
    async def mock_scene() -> str:
        """Materialize the demo scene into groups. Debug aid — not the product."""
        for spec in demo_items():
            model.open(
                spec["url"], label=spec["label"], group=spec["group"],
            )
        await _emit(P.snapshot(model))
        return f"[screen] demo scene: {', '.join(model.groups())}"

    @debug.build.command(name="probe_audio")
    async def probe_audio() -> str:
        """这帧音频的原始读数：桶数、各桶分贝、到达延迟。

        可视化出问题时，先把"数据是什么"和"画法做了什么"分开 —— 这个探针只回答前者，
        让模型不必靠人去念屏幕上的调试数字。
        """
        if audio is None or not hasattr(audio, "stats"):
            CommandUtil.raise_observe("audio source has no stats")
        data = audio.stats()
        # 客户端侧同一组读数：数据到了节点，但画没动时，这里能看出"到没到页面、画没画"。
        last_debug = getattr(surface, "last_debug", None)
        if callable(last_debug):
            data = {**data, "client": last_debug()}
        return json.dumps(data, ensure_ascii=False)

    @debug.build.command(name="mock_audio")
    async def mock_audio(role: str = "idle") -> str:
        """Set the demo audio feed's mode — idle / ghost / user. Debug aid; only the
        mock source has modes. On the live source the bus decides — speak and it shows."""
        if audio is None:
            CommandUtil.raise_observe("no audio source wired")
        if not hasattr(audio, "set_mode"):
            CommandUtil.raise_observe(
                "live audio source — no demo mode to set (restart with --mock-audio)"
            )
        try:
            audio.set_mode(role)
        except ValueError as e:
            CommandUtil.raise_observe(str(e))
        return f"[screen] audio {role}"

    # -- warm state ---------------------------------------------------------

    @chan.build.named_notices
    def notices() -> dict[str, str]:
        out: dict[str, str] = {}
        url = _url()
        if url:
            out["url"] = url
        # 人侧的那条状态：侧栏展开 / 收起。舞台的可用区 = 视口 − 栏宽，所以它是
        # 排布的前提，不是装饰 —— 不知道就会把 item 排到人点不到的地方。
        rail = surface.rail_state() if surface is not None else ""
        if rail:
            out["rail"] = rail
        # 当前屏的画幅。页面开在几个标签里都说得通，但"哪一块算屏"是人的决定
        # （在遮罩上按一下按钮）—— 而这条数就是那个决定的可读形式：只有当前屏在
        # 上报，所以它一变就说明屏幕换了人。它同时是画手势要用的输入。
        viewport = surface.viewport_state() if surface is not None else ""
        if viewport:
            out["viewport"] = viewport
        # 人正在怎么跟我说话: 按住说话 / 在输入框打字 / 空闲. 页面变化时才上报 ——
        # 我按住说话或打字时, 我不该毫无知觉地插话或以为人没出声.
        human_input = getattr(surface, "input_state", lambda: "")() if surface is not None else ""
        if human_input:
            out["input"] = human_input
        # 摄像头小窗: 页面开着 getUserMedia 小窗才上报 on, 它也是 camera_screenshot 的开关.
        camera = getattr(surface, "camera_state", lambda: "")() if surface is not None else ""
        if camera:
            out["camera"] = camera
        # 人声明的身份: 顶栏最左的 chip, 人自己填; 不读系统账户 —— 未声明时省略 key.
        user = getattr(surface, "user_state", lambda: "")() if surface is not None else ""
        if user:
            out["user"] = user
        # 屏幕音频播放器: 状态是命名 notice, 命令面只留动作 (没有 status 命令).
        muted = (getattr(surface, "muted_state", lambda: "")() == "on") if surface is not None else False
        audio_notice = model.audio_notice(muted=muted)
        if audio_notice:
            out["audio"] = audio_notice
        # checkpoint 未读数: 屏幕上的小圆点数字 + notice 是同一份事实.
        latest_ask = model.latest_ask()
        if latest_ask:
            status = latest_ask.get("status")
            if status == "pending":
                opts = " | ".join(latest_ask.get("options", []))
                out["qa"] = f"#{latest_ask['seq']} pending: {latest_ask['question']} [{opts}]"
            elif status == "answered":
                sel = ",".join(str(i) for i in latest_ask.get("selected", []))
                out["qa"] = f"#{latest_ask['seq']}. selected: {sel}"
            else:
                out["qa"] = f"#{latest_ask['seq']}. {status}"
        groups = " ".join(
            f"#{g}({len(model.group_items(g))})" for g in model.groups()
        )
        out["groups"] = groups or "(none)"
        # 视图 = 什么 + 谁动的。两个片段都是 named 状态：不抢注意力、只在变化时随 delta
        # 出现，也不存在"我忙它就丢"这回事 —— 人做的事对我首先是状态。
        if model.focus():
            out["focus"] = f"#{model.focus()}"
        if model.view_by():
            out["view_by"] = model.view_by()
        # 池序：home 的螺旋读的就是它 —— 最前 = 离眼睛最近。它是**我的决定**
        # （raise 写的），所以它得是一条我能读到的状态，而不是只在我眼前那一屏上。
        order = model.pool_order()
        if order:
            out["order"] = " ".join(order)
        # 索引视角：两类 item 的 handle → label，名字要读出区别 —— 这两种窗口的
        # 归属不同（adopted 的 url 归 node、不可 navigate；opened 的是模型自建、可
        # navigate），所以不能叫 views / items 那种只有作者才懂的名字。
        adopted = [i for i in model.items() if i.service]
        opened = [i for i in model.items() if not i.service]
        if adopted:
            out["adopted"] = " ".join(f"#{i.id}={i.label}" for i in adopted)
        if opened:
            out["opened"] = " ".join(f"#{i.id}={i.label}" for i in opened)
        desktop = model.desktop_items()
        if desktop:
            out["desktop"] = f"{len(desktop)} floating: {', '.join(desktop)}"
        arena = model.arena()
        if not arena:
            out["screen"] = f"desktop ({len(desktop)} floating)"
        else:
            order = ", ".join(model.arena_items())
            out["screen"] = f"#{arena} [{order}] {model.family()} {model.dir()}"
        return out

    @chan.build.startup
    async def _open_the_mirror() -> None:
        """A default, not a ritual: the stage mirrors from the first sentence on.

        ``stage(talk=...)`` still turns it off (or opens the other half); what this
        removes is the state where a screen is silent only because nobody remembered
        to switch it on — which nobody watching can tell apart from a broken screen.
        """
        await _apply_stage(stage_flags["talk"])

    @vision.build.command(name="ask")
    async def vision_ask(kind: str = "screen") -> str:
        """Ask the screen page to prompt the human for a permission it does not have yet.

        ``kind`` is ``screen`` (share the current tab for screenshots) or ``camera``
        (open the browser camera in a small window). The page shows a one-click
        button; nothing is granted until the human clicks it.
        """
        if kind == "camera":
            await surface.request_camera()
            return "[screen] asked the page to prompt for the camera"
        await surface.request_share()
        return "[screen] asked the page to prompt for tab sharing"

    @vision.build.command(name="screenshot")
    async def vision_screenshot() -> str:
        """Ask the screen page for a screenshot, returned as an image observation.

        The human first turns on sharing on the screen page (the vision button in
        its navbar calls getDisplayMedia). The capture is whatever that page shows,
        including the pages inside its iframes — no playwright needed.
        """
        try:
            data = await surface.capture()
        except Exception as exc:
            CommandUtil.raise_observe(f"screen screenshot failed: {exc}")
        if not data:
            try:
                await surface.request_share()
            except Exception:
                pass
            CommandUtil.raise_observe(
                "screen page returned no picture — asked the page to show its share prompt"
            )
        try:
            import base64
            import io as _io
            from PIL import Image

            raw = base64.b64decode(data.split(",", 1)[1] if "," in data else data)
            image = Image.open(_io.BytesIO(raw))
            image.load()
        except Exception as exc:
            CommandUtil.raise_observe(f"screen screenshot could not be decoded: {exc}")
        return CommandUtil.observe_image("screen capture", image, format="JPEG")

    @vision.build.command(
        name="camera_screenshot",
        available=lambda: getattr(surface, "camera_state", lambda: "")() == "on",
    )
    async def vision_camera_screenshot() -> str:
        """Ask the screen page for one frame from its camera window.

        This is the outside world (the page's getUserMedia camera), unlike
        `screenshot` which is the mirror (the shared tab). The camera window must be
        open: press the camera button on the screen page, or call
        `vision.ask(kind="camera")` to have the page ask the human. The camera window
        flashes when the frame is taken, so the human sees it happen.
        """
        try:
            data = await surface.capture_camera()
        except Exception as exc:
            CommandUtil.raise_observe(f"camera screenshot failed: {exc}")
        if not data:
            CommandUtil.raise_observe(
                "camera window returned no picture — open the camera window first "
                "(vision.ask(kind='camera'))"
            )
        try:
            import base64
            import io as _io
            from PIL import Image

            raw = base64.b64decode(data.split(",", 1)[1] if "," in data else data)
            image = Image.open(_io.BytesIO(raw))
            image.load()
        except Exception as exc:
            CommandUtil.raise_observe(f"camera screenshot could not be decoded: {exc}")
        return CommandUtil.observe_image("camera capture", image, format="JPEG")

    @chan.build.command(name="ask")
    async def ask(question: str, options: list[str], n: int = 1) -> str:
        """Ask the human a question with selectable options — the answer comes back with
        his next input (typed or spoken); the ask history in the notes drawer is the
        checkpoint list. Cheap and non-blocking.

        Options appear as tags on the page; the human clicks to select up to ``n``.
        If he types/speaks instead, the question is ignored. Selection is delivered
        with his next send (never wakes you early) and the named notice ``qa`` shows
        the latest ask's state.
        :param question: what to ask, one short line.
        :param options: option texts, in display order.
        :param n: how many options may be selected at most (default 1).
        """
        before = model.inbox_rev
        entry = model.add_ask(str(question), list(options or []), n)
        await _emit({"type": "qa", **entry})
        if model.inbox_rev != before:
            await _emit({"type": "inbox", "entries": model.inbox()})
        return (f"[screen] ask #{entry['seq']} — {entry['question'][:28]} "
                f"[{' | '.join(entry['options'][:6])}]")

    @chan.build.command(name="journal", blocking=False)
    async def journal(limit: int = 30) -> str:
        """Cold-read recent journal entries, including ask history (the checkpoints)."""
        entries = model.journal()[-max(1, int(limit)):]
        if not entries:
            return "[screen] journal is empty"
        rows = []
        for e in entries:
            kind = e.get("kind", "")
            if kind == "ask":
                rows.append(f"ask #{e.get('seq')} [{e.get('status')}]: "
                            f"{e.get('question')} ({', '.join(e.get('options', []))})"
                            + (f" selected={e.get('selected')}" if e.get("selected") else ""))
            else:
                rows.append(f"{kind}: {str(e.get('text', ''))[:80]}")
        return "\n".join(rows)

    # -- audio face (gated virtual child) ----------------------------------

    async def _audio_state() -> None:
        await _emit({"type": "audio_state", "state": model.audio_state()})

    async def _audio_play_entry(entry: dict) -> None:
        await _emit({
            "type": "audio_play",
            "id": entry["id"], "url": entry["url"],
            "title": entry["title"], "description": entry["description"],
        })
        await _audio_state()

    def _audio_url(file: str) -> str:
        add = getattr(surface, "add_audio", None)
        if not callable(add):
            return file
        return add(file)

    def _audio_file(path: str) -> Path:
        resolve = getattr(surface, "resolve_audio_file", None)
        if callable(resolve):
            return resolve(path)
        return Path(path)

    @audio_chan.build.command(name="play")
    async def audio_play(file: str, title: str = "", description: str = "") -> str:
        """Play an audio file now — inserted at the cursor, the queue stays as history/upcoming.

        Discovery is not a command: look under `{screen node}/runtime/audio/`.
        """
        try:
            url = _audio_url(file)
        except Exception as exc:  # noqa: BLE001
            CommandUtil.raise_observe(f"audio file rejected: {exc}")
        entry = model.audio_play(file, url, title, description)
        await _audio_play_entry(entry)
        return f"[screen] playing {entry['title']} (#{entry['id']})"

    @audio_chan.build.command(name="queue")
    async def audio_queue(file: str, title: str = "", description: str = "") -> str:
        """Append an audio file to the queue; starts playing when the player is idle."""
        try:
            url = _audio_url(file)
        except Exception as exc:  # noqa: BLE001
            CommandUtil.raise_observe(f"audio file rejected: {exc}")
        entry, started = model.audio_enqueue(file, url, title, description)
        if started:
            await _audio_play_entry(entry)
        else:
            await _audio_state()
        return f"[screen] queued {entry['title']} (#{entry['id']})" + (" — playing" if started else "")

    @audio_chan.build.command(name="stop")
    async def audio_stop() -> str:
        """Stop playback; the queue and cursor stay (clear removes the queue)."""
        model.audio_stop()
        await _emit({"type": "audio_stop"})
        await _audio_state()
        return "[screen] audio stopped"

    @audio_chan.build.command(name="next")
    async def audio_next() -> str:
        """Skip to the next track by the current repeat/shuffle rules."""
        entry = model.audio_next()
        if entry is None:
            await _emit({"type": "audio_stop"})
            await _audio_state()
            return "[screen] audio idle — no next track"
        await _audio_play_entry(entry)
        return f"[screen] playing {entry['title']} (#{entry['id']})"

    @audio_chan.build.command(name="settings")
    async def audio_settings(repeat: str = "", shuffle: bool | None = None) -> str:
        """Read or set player settings: repeat `off|all|one`, shuffle on/off.

        Empty arguments read the current settings back.
        """
        try:
            settings = model.audio_settings(repeat, shuffle)
        except ValueError as exc:
            CommandUtil.raise_observe(str(exc))
        await _audio_state()
        return f"[screen] audio repeat={settings['repeat']} shuffle={'on' if settings['shuffle'] else 'off'}"

    @audio_chan.build.command(name="clear")
    async def audio_clear() -> str:
        """Clear the queue and stop playback."""
        model.audio_clear()
        await _emit({"type": "audio_stop"})
        await _audio_state()
        return "[screen] audio queue cleared"

    @audio_chan.build.command(name="load_list")
    async def audio_load_list(path: str) -> str:
        """Replace the queue from a JSON playlist exported by `export_list`."""
        try:
            target = _audio_file(path)
            data = json.loads(target.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            CommandUtil.raise_observe(f"audio playlist unreadable: {exc}")
        if isinstance(data, dict):
            for e in data.get("queue") or []:
                if isinstance(e, dict) and e.get("file"):
                    try:
                        e["url"] = _audio_url(str(e["file"]))
                    except Exception as exc:  # noqa: BLE001
                        CommandUtil.raise_observe(f"audio file rejected: {exc}")
        model.audio_load(data)
        cur = model.audio_current()
        if cur is not None:
            await _audio_play_entry(cur)
        else:
            await _emit({"type": "audio_stop"})
            await _audio_state()
        return f"[screen] audio queue loaded ({len(model.audio_state()['queue'])} tracks)"

    @audio_chan.build.command(name="export_list")
    async def audio_export_list(path: str) -> str:
        """Write the current queue (titles/descriptions/files + repeat/shuffle) as JSON."""
        try:
            target = _audio_file(path)
            state = model.audio_state()
            payload = {
                "repeat": state["repeat"],
                "shuffle": state["shuffle"],
                "queue": [
                    {"file": e["file"], "title": e["title"], "description": e.get("description", "")}
                    for e in state["queue"]
                ],
            }
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            CommandUtil.raise_observe(f"audio playlist not written: {exc}")
        return f"[screen] audio playlist written to {target}"

    chan.build.virtual_children(
        lambda: {
            "windows": windows,
            "stage": stage_chan,
            "draw": draw,
            "debug": debug,
            "vision": vision,
            "audio": audio_chan,
        }
    )

    if speech is not None:
        # The screen's `say` is the core speech module (chunks__ streaming, progress,
        # interruption, mute), not a bespoke command: the bound TTSSpeech's player is
        # the only screen-specific part — it pushes audio to the page.
        from ghoshell_moss.core.speech import SpeechChannelModule

        # 页面上的喇叭按钮和人共享同一个 mute 闸: 按钮点下走 set_muted, 模型自己
        # 调 mute 也走它; 模块通知 surface 把状态广播回页面图标, notice 同步变化.
        speech_module = SpeechChannelModule(
            speech=speech,
            on_mute=getattr(surface, "on_speech_mute", None),
        )
        bind_mute = getattr(surface, "bind_mute", None)
        if callable(bind_mute):
            bind_mute(speech_module.set_muted)
        chan.with_module(speech_module)

    return chan
