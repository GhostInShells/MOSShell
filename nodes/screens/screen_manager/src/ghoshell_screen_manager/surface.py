"""The human-facing web surface: window frames down, steering up.

One port serves the page and the WebSocket. Downlink carries the window stream
(``snapshot`` on connect, then ``state`` / ``open`` / ``close`` / ``activate`` /
``focus`` / ``veil``), the 5Hz audio samples, and a ``notice`` line for the
human's activity log.

Uplink carries the human's moves: switch to a group or the desktop, toggle
focus on an item, and dismiss (send a window back to the desktop).

A human move is handed to the store; the store stays the only authority, and this
module re-broadcasts the change so every client stays in step. The move also
reaches the ghost as an aside — a fact it notices when free, not an interruption.

**One window is the screen at a time.** Any tab pointed at this url connects, and
with more than one live the page stops being *a* place: the same frames render at
two different window sizes, and a gesture the ghost draws lands somewhere the
human is not looking. So a page announces itself (``hello`` with a per-tab uid) and
this surface appoints exactly one *current* window; every other one is told it is
not the screen and masks itself. The page that opens from ``?claim=1`` — the one
the node opened at startup — takes the screen when it says hello, so the human
never has to pick after a restart; every other page holds a button that claims the
screen by hand. Uplink from a masked page is refused, not silently obeyed.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import json
import re
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from websockets.asyncio.server import ServerConnection, serve
from websockets.datastructures import Headers
from websockets.http11 import Response

from ghoshell_moss.contracts.audio import (
    AUDIO_SAMPLE_INTERVAL,
    LatestAudioWindow,
    compute_spectrum,
)
from ghoshell_moss.core.blueprint.mindflow import Priority
from ghoshell_moss.core.mindflow.interrupt_nucleus import new_interrupt_signal
from ghoshell_moss.message import Message
from ghoshell_moss.signals import AsideSignalMeta, InputSignalMeta
from ghoshell_moss.types.topics.audio import AudioSampleTopic, ClauseTopic

from . import projection as P
from .audio import AudioSource
from .model import ScreenModel

__all__ = ["ScreenSurface"]

_AUDIO_HZ = 5.0

# The stage's own asset folder — the few images the veil may paint. Served over
# the same port as the page, because a page from http:// cannot read file://.
_ASSET_DIR = "assets"
_LOCAL_TOKEN = re.compile(r"^[A-Za-z0-9]{6,32}$")


def _workspace_root(start: Path) -> Path:
    """The project's own tree — the boundary a local file may not be read outside of.

    "Serve a local page" is a request that must not turn into "serve any file", so the
    boundary is discovered from the code rather than taken from the caller.
    """
    for d in [start, *start.parents]:
        if (d / ".git").exists() or (d / "pyproject.toml").exists():
            return d
    return start
_ASSET_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_ASSET_TYPES = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
    "gif": "image/gif",
    "svg": "image/svg+xml",
}

# The page's own code — CSS and JS split out of index.html, under the node's
# `web/` folder and served on the same origin as `/static/<path>`. Same rule as
# `_serve_asset`: a name only, an extension whitelist, no traversal — "serve the
# page's files" must never turn into "serve any file".
_STATIC_DIR = "web"
_STATIC_TYPES = {
    "css": "text/css; charset=utf-8",
    "js": "text/javascript; charset=utf-8",
    "svg": "image/svg+xml",
    "png": "image/png",
    "json": "application/json; charset=utf-8",
    "woff2": "font/woff2",
}
_STATIC_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,127}$")
_LOCAL_AUDIO_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_AUDIO_TOKEN_PATH = re.compile(r"^/audio/([A-Za-z0-9]{6,32})\.([A-Za-z0-9]{2,5})$")
_AUDIO_TYPES = {
    "mp3": "audio/mpeg",
    "wav": "audio/wav",
    "ogg": "audio/ogg",
    "m4a": "audio/mp4",
    "flac": "audio/flac",
    "webm": "audio/webm",
    "aac": "audio/aac",
}


def _parse_prompt(text: str) -> tuple[str, str]:
    """(description, body) from a prompt markdown file with optional frontmatter."""
    body = text
    description = ""
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            meta, body = parts[1], parts[2]
            for line in meta.splitlines():
                key, sep, value = line.partition(":")
                if sep and key.strip().lower() == "description":
                    description = value.strip().strip('"').strip("'")
    return description, body.lstrip("\n")


class ScreenSurface:
    def __init__(
        self,
        model: ScreenModel,
        audio: AudioSource,
        *,
        send_signal: Callable[[Any], None],
        self_identity: str,
        host: str = "127.0.0.1",
        port: int = 0,
        html_path: Path,
        session: str = "",
        themes_dir: Path | None = None,
        brand: str = "",
        asr: Any = None,
        topics: Any = None,
    ) -> None:
        self._model = model
        self._audio = audio
        self._send_signal = send_signal
        self._identity = self_identity
        self._host = host
        self._html_path = html_path
        self._session = session
        self._themes_dir = themes_dir or (html_path.parent / "themes")
        """Where the palettes live. A theme is a json of CSS variables — adding one
        is dropping a file here, which is the whole point of not baking colours into
        the page."""
        self._brand = (brand or "").strip()
        """Whose desk this is — the word the empty page says.

        Not decoration: it names the occupant. It comes from the runtime (the ghost
        name) rather than the page, because the page cannot know who is running it,
        and a screen that always says the framework's name says the wrong name."""
        """This run's window token.

        Only the window *this node just opened* carries it, so only that window may
        take the screen without a click. A tab left over from an earlier run is
        still retrying the same port and would otherwise claim the screen the moment
        it reconnects — an invisible window becoming "the screen" is a failure that
        looks like the screen is broken. Humans are never gated by the token: the
        button sends ``claim``, which is always honoured.
        """
        self._clients: set[ServerConnection] = set()
        self._last_debug: dict | None = None
        # _page_ver 的 stat 签名缓存：没变的文件不必读盘算哈希（见 _page_ver）.
        self._ver_sig: tuple | None = None
        self._ver: str = ""
        self._input_state = "idle"
        """The human's live input posture — ptt-holding / typing / idle."""
        """The newest client self-report (isCurrent page only) — read via probe_audio."""
        self._captures: dict[str, asyncio.Future] = {}
        self._speech_waiters: dict[str, list[asyncio.Event]] = {}
        self._capture_seq = 0
        self._camera_captures: dict[str, asyncio.Future] = {}
        self._camera_capture_seq = 0
        self._camera_on = False
        """Whether the page's camera window is open — the page reports it, the channel
        turns it into a notice and gates ``vision.camera_screenshot`` on it."""
        self._user = ""
        """The human's declared identity (the top-bar chip). Browser storage, not the OS
        account: the screen is a shared surface and the identity is a statement."""
        self._user_changed_at = 0.0
        """When the declared user last changed (wall clock). Rides the ``user`` named
        notice so the ghost can see *when* the person at the screen became who they are."""
        self._audio_files: dict[str, Path] = {}
        """token -> audio file the playback queue may serve. Registered by
        ``add_audio`` only; the url alone never reads a path off disk."""
        self._prompts_dir = self._html_path.parent / "runtime" / "prompts" / (self._brand or "")
        self._muted = False
        """The speech mute flag, mirrored from the speech module (or set by the page
        when no speech module is wired). The page's speaker button is the other view
        of it."""
        self._mute_setter: Any = None
        self._asr = asr
        self._topics = topics
        """The conversation bus, so free-listening sentences can enter ClauseTopic
        and be seen by conversation pages (the stage's danmaku, voice_state, ...)."""
        self._clause_pub: Any = None
        self._mic_audio_window = LatestAudioWindow()
        self._mic_audio_pub: Any = None
        self._mic_audio_task: asyncio.Task | None = None
        self._mic_queue: asyncio.Queue | None = None
        self._mic_task: asyncio.Task | None = None
        self._mic_mode = "ptt"
        self._mic_buf: list[str] = []
        self._mic_published = False
        """Whether the current recording already streamed a ClauseTopic slice."""
        self._current: ServerConnection | None = None
        """The one window that *is* the screen. Every other page is told to mask."""
        self._uids: dict[ServerConnection, str] = {}
        """Per-tab identity, as the page reported it. Lets us name the current tab
        without pretending a connection object is a place."""
        self._server: Any = None
        self._locals: dict[str, Path] = {}
        """token -> local html file. A page served from here shares this origin, which
        is the only way an iframe can show a file on the machine."""
        self._audio_task: asyncio.Task | None = None
        self._rail = ""
        """The human's sidebar state, reported by the page. Empty until it says."""
        self._viewport = ""
        """The current window's size, as ``WxH@dpr`` — reported by the page that
        holds the screen. Empty until it says; because only the current page gets
        through, a change in this value *is* the human moving the screen."""
        self.port = port

    @property
    def url(self) -> str:
        return f"http://{self._host}:{self.port}"

    # -- downlink -----------------------------------------------------------

    async def broadcast(self, frame: dict[str, Any]) -> None:
        """Downlink goes to the one current window — never to a masked page.

        A masked page receiving frames would draw the same scene at its own size,
        which is exactly the confusion the current-screen rule exists to remove.
        """
        await self._send(self._current, frame)

    def last_debug(self) -> dict | None:
        """The newest client self-report — the page's own reading of what it got and drew."""
        return self._last_debug

    async def _send(self, connection: ServerConnection | None, frame: dict[str, Any]) -> None:
        if connection is None:
            return
        try:
            await connection.send(json.dumps(frame, ensure_ascii=False))
        except Exception:
            # A dead socket is not worth a traceback here; the connection's own
            # finally-clause clears the registry.
            if connection is self._current:
                self._current = None

    async def _set_current(self, connection: ServerConnection) -> None:
        """Appoint the screen, and demote whoever held it."""
        previous = self._current
        self._current = connection
        await self._send(connection, {"type": "current"})
        # The winner needs the whole world, not the delta it never saw.
        await self._send(connection, P.snapshot(self._model))
        # The speaker button's state is server-held (the ghost can mute too), so a
        # freshly elected page cannot know it from local state alone.
        await self._send(connection, {"type": "mute", "on": self._muted})
        if previous is not None and previous is not connection:
            await self._mask(previous, "another window took over as the screen")

    async def _mask(self, connection: ServerConnection | None, reason: str) -> None:
        await self._send(connection, {"type": "mask", "reason": reason})

    async def _mask_everyone_but(self, keeper: ServerConnection | None, reason: str) -> None:
        for client in list(self._clients):
            if client is not keeper:
                await self._mask(client, reason)

    # -- uplink -------------------------------------------------------------

    def input_state(self) -> str:
        """The human's input posture as a channel notice: ptt-holding / typing / idle."""
        return self._input_state

    def muted_state(self) -> str:
        """Speech mute as a notice fragment: ``on`` (muted) / ``off`` (speaking allowed)."""
        return "on" if self._muted else "off"

    def camera_state(self) -> str:
        """The page camera window: ``on`` / ``off``. Gates ``vision.camera_screenshot``."""
        return "on" if self._camera_on else "off"

    def user_state(self) -> str:
        """The declared screen user (empty = unregistered)."""
        return self._user

    def user_changed_state(self) -> str:
        """When the declared user last changed — ``D25 23:47``, empty when never set.

        The ``user`` named notice carries this alongside the name: a change is a
        *state*, not something that should be pushed as an input message (no signal).
        """
        if not self._user_changed_at:
            return ""
        return time.strftime("D%d %H:%M", time.localtime(self._user_changed_at))

    async def _set_user(self, name: str) -> None:
        name = " ".join(str(name or "").split())[:64]
        if name == self._user:
            return
        self._user = name
        self._user_changed_at = time.time()
        await self.broadcast({"type": "user", "name": name})

    def bind_mute(self, setter: Any) -> None:
        """Wire the speech module's mute setter — the page button goes through it so
        the notice and the fast-fail gate share one flag with the ghost's own ``mute``."""
        self._mute_setter = setter

    async def on_speech_mute(self, on: bool) -> None:
        """The speech module's mute flag changed (by the ghost's command or the
        button) — mirror it to the page and keep the local state in step."""
        self._muted = bool(on)
        await self.broadcast({"type": "mute", "on": bool(on)})

    async def _request_mute(self, on: bool) -> None:
        if self._mute_setter is not None:
            await self._mute_setter(on)
        else:
            await self.on_speech_mute(on)

    def rail_state(self) -> str:
        """How the human's sidebar stands — the channel reflects this as a notice.

        Value domain is two non-empty zeros (``expanded`` / ``collapsed``), never
        ``""``: in a named fragment ``""`` means *unchanged*, so a blank state has
        to be said out loud to be announced when it is entered or left.
        """
        return self._rail

    async def _set_rail(self, collapsed: bool) -> None:
        self._rail = "collapsed" if collapsed else "expanded"

    def viewport_state(self) -> str:
        """The current window's size — what the human chose to look through.

        One fragment, two meanings: the size a gesture has to fit, and the fact
        that the screen moved (only the current page reports, so the value
        changing means someone pressed the button on another window).
        """
        return self._viewport

    async def _set_viewport(self, frame: dict[str, Any]) -> None:
        try:
            w = int(frame.get("w", 0))
            h = int(frame.get("h", 0))
        except (TypeError, ValueError):
            return
        if w <= 0 or h <= 0:
            return
        dpr = frame.get("dpr", 1)
        self._viewport = f"{w}x{h}@{dpr}"

    async def _switch_view(self, group: str) -> None:
        """A human picked a place to look. No aside: the fact is *state* (``arena``
        + ``view_by``), and it also cancels any focus — two view-setters must not
        stack, or clicking home while focused looks like a dead button."""
        try:
            self._model.activate(group, by="human")
        except (KeyError, ValueError) as e:
            await self.broadcast({"type": "error", "text": str(e)})
            return
        await self.broadcast(P.activate_frame(self._model, by_model=False))


    async def _focus(self, item_id: str) -> None:
        """The human looked at one item alone (or left it).

        A *view* event: it never touches groups. Same item_id twice = leave, so a
        second click on the tile you are looking at closes it.
        """
        new = None if (not item_id or self._model.focus() == item_id) else item_id
        try:
            self._model.set_focus(new, by="human")
        except (KeyError, ValueError) as e:
            await self.broadcast({"type": "error", "text": str(e)})
            return
        await self.broadcast(P.focus_frame(new))
        await self.broadcast(P.state_frame(self._model))

    async def _dismiss(self, item_id: str) -> None:
        if self._model.dismiss(item_id) is None:
            return
        self._model.note_view_by("human")
        await self.broadcast(P.state_frame(self._model))

    async def _tap(self, item_id: str) -> None:
        """A human tapped a desktop proxy — interest, not a move.

        This is the one human move that changes **no** state, so there is nothing
        for a state fragment to carry: the aside is the only channel it has. Keep
        it as a tap on the shoulder, knowing it may be dropped while the ghost is
        busy — which is exactly what "aside" means.
        """
        self._aside(f"human tapped #{item_id} on the desktop")

    def _say(self, text: str, attachments: list | None = None, *, priority: int | None = None) -> None:
        """A human typed a line on the screen — the same thing as speaking it.

        Goes in as an input signal: typed input and push-to-talk are strong interaction
        (InputSignalMeta default = NOTICE); free-listening clauses pass ``Priority.INFO`` so
        they never claim the same tier as a deliberate address.

        ``attachments`` come from the input box's paste handler: a pasted image
        becomes an image content block (the model actually sees it), a pasted
        file path becomes a ``[file] <path>`` line. Both are additive — an
        attachment without text is still a message.
        """
        from ghoshell_moss.message import Base64Image

        text = (text or "").strip()
        # 若有一个 pending 的 ask: 有选择就把它随这条输入带上（选中的是 1-based 展示序号），
        # 没选择就是「人直接打字/说话 = ignore」. 不发提前唤醒, 答案只随这次发送走.
        pending_ask = self._model.pending_ask()
        if pending_ask is not None:
            selected = list(pending_ask.get("selected") or [])
            if selected:
                opts = pending_ask.get("options") or []
                labels = []
                for i in selected:
                    label = opts[i - 1] if 1 <= i <= len(opts) else str(i)
                    labels.append(f"{i}. {label}")
                # 写给模型读的：带序号和选项原文（只靠序号还得回查），自解释.
                tag = f"[qa #{pending_ask['seq']} answer: {'，'.join(labels)}]"
                text = (text + "\n" + tag).strip() if text else tag
                self._model.resolve_ask(pending_ask["seq"], "answered")
            else:
                self._model.resolve_ask(pending_ask["seq"], "ignored")
            try:
                import asyncio as _asyncio
                _asyncio.ensure_future(self.broadcast({"type": "qa_clear"}))
            except Exception:
                pass
        images: list = []
        paths: list[str] = []
        for item in attachments or []:
            if not isinstance(item, dict):
                continue
            kind = item.get("kind")
            if kind == "image":
                data = str(item.get("data") or "")
                mime = str(item.get("mime") or "image/png")
                if data.startswith("data:"):
                    head, _, data = data.partition(",")
                    mime = head[5:].split(";", 1)[0] or mime
                if data:
                    images.append(Base64Image.from_base64(mime, data))
            elif kind == "path":
                path = str(item.get("path") or "").strip()
                if path:
                    paths.append(path)
        if not text and not images and not paths:
            return
        if self._send_signal is None:
            return
        lines = []
        if text:
            lines.append(text)
        lines.extend(f"[file] {p}" for p in paths)
        message = Message.new(tag="webview_screen", name=self._identity)
        if lines:
            message.with_content("\n".join(lines))
        for image in images:
            message.with_content(image)
        preview = text or (paths[0] if paths else "attachment")
        signal = InputSignalMeta().to_signal(
            message,
            description=f"[screen] {preview[:120]}",
            priority=priority,
        )
        self._send_signal(signal)

    def _aside(self, text: str) -> None:
        if self._send_signal is None:
            return
        signal = AsideSignalMeta().to_signal(
            Message.new(tag="webview_screen", name=self._identity).with_content(
                f"[webview_screen] {text}"
            ),
            description=text[:120],
        )
        self._send_signal(signal)

    def _interrupt(self) -> None:
        """The human pressed the screen's interrupt button — stop the ghost now.

        A FATAL interrupt signal (the same one the TUI's Ctrl-C sends): mindflow
        preempts the current attention and the shell clears what is running, so a
        wrong direction (a bad search, a file being read for no reason) can be
        stopped from the screen instead of switching back to the reasoning kernel.
        """
        if self._send_signal is None:
            return
        self._send_signal(new_interrupt_signal(description="from webview_screen"))

    # -- audio pump ---------------------------------------------------------

    async def _audio_loop(self) -> None:
        while True:
            await asyncio.sleep(1 / _AUDIO_HZ)
            if self._current is None:
                continue
            await self.broadcast(P.audio_frame(self._audio.sample()))

    # -- ws server ----------------------------------------------------------

    def _process_request(self, connection: ServerConnection, request: Any):
        path = request.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            try:
                html = self._html_path.read_text(encoding="utf-8")
            except OSError:
                return connection.respond(500, "index.html not found")
            response = connection.respond(200, html)
            del response.headers["Content-Type"]
            response.headers["Content-Type"] = "text/html; charset=utf-8"
            # 这个页面在开发期一直在改：绝不能让浏览器吃缓存，
            # 否则"刷新"看起来生效了、其实加载的还是旧版本。
            response.headers["Cache-Control"] = "no-store, max-age=0"
            return response
        if path == "/__ver":
            response = connection.respond(200, json.dumps({"ver": self._page_ver()}))
            del response.headers["Content-Type"]
            response.headers["Content-Type"] = "application/json"
            response.headers["Cache-Control"] = "no-store, max-age=0"
            return response
        if path == "/__brand":
            # 页面第一帧就要写出这个名字，所以它是同源读的一个小接口，不走 ws：
            # 走 ws 的话，屏要先建连、先拿快照，字才敢写 —— 空桌在第一帧就该有主人。
            response = connection.respond(200, json.dumps({"brand": self._brand}))
            del response.headers["Content-Type"]
            response.headers["Content-Type"] = "application/json"
            response.headers["Cache-Control"] = "no-store, max-age=0"
            return response
        if path == "/ws":
            return None
        if path.startswith("/themes/"):
            return self._serve_theme(connection, path[len("/themes/"):])
        if path.startswith("/local/"):
            return self._serve_local(connection, path[len("/local/"):])
        if path.startswith("/asset/"):
            return self._serve_asset(connection, path[len("/asset/"):])
        if path.startswith("/static/"):
            return self._serve_static(connection, path[len("/static/"):])
        if path == "/prompts" or path.startswith("/prompts/"):
            return self._serve_prompts(connection, path[len("/prompts"):].lstrip("/"))
        if path.startswith("/audio/"):
            return self._serve_audio(connection, path, request.headers.get("Range", ""))
        return connection.respond(404, "not found")

    def themes(self) -> list[str]:
        """Theme names available on disk, in a stable order."""
        try:
            return sorted(p.stem for p in self._themes_dir.glob("*.json"))
        except OSError:
            return []

    def theme(self, name: str) -> dict | None:
        """Read one theme's json, or ``None`` when there is no such file.

        The screen's own process needs this too, not only the page: a theme may
        name the occupant of the desk, and that has to be resolved and served
        before the page hears about the switch — the page cannot read the workspace.

        ``name`` is the theme's *name* (what ``themes()`` lists and ``theme(name)``
        takes), not a filename: ``kawaii-shell``, and the ``.json`` is added here. Getting
        that wrong is silent — the theme would still switch, only its scene half
        would be ignored — so the guard below is about shape, not about the suffix.
        """
        safe = Path(name).name
        if not safe or safe != name:
            return None
        if not safe.endswith(".json"):
            safe += ".json"
        try:
            return json.loads((self._themes_dir / safe).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def _serve_theme(self, connection: ServerConnection, name: str):
        safe = Path(name).name
        if not safe.endswith(".json") or "/" in name:
            return connection.respond(404, "not found")
        try:
            # respond() takes text, not bytes — a theme is small json, so decoding
            # it here costs nothing and keeps one call shape for every route.
            body = (self._themes_dir / safe).read_text(encoding="utf-8")
        except OSError:
            return connection.respond(404, "not found")
        response = connection.respond(200, body)
        del response.headers["Content-Type"]
        response.headers["Content-Type"] = "application/json"
        response.headers["Cache-Control"] = "no-store, max-age=0"
        return response

    def add_local(self, path: Path) -> str:
        """Register a local html file and return a url that serves it from this origin.

        A relative path resolves against the workspace root; anything that lands outside
        it is refused, and only html is accepted — this is "show me a page I wrote", not
        a file browser.
        """
        root = _workspace_root(Path(__file__).resolve())
        target = path if path.is_absolute() else (root / path)
        try:
            target = target.resolve()
            target.relative_to(root)
        except (OSError, ValueError):
            raise ValueError(f"not inside the workspace: {path}") from None
        if not target.is_file():
            raise ValueError(f"no such file: {target}")
        if target.suffix.lower() not in (".html", ".htm"):
            raise ValueError(f"only .html pages can be opened, got {target.suffix!r}")
        token = uuid.uuid4().hex[:12]
        self._locals[token] = target
        return f"{self.url}/local/{token}"

    def _serve_local(self, connection: ServerConnection, token: str):
        token = (token or "").split("?", 1)[0]
        if not _LOCAL_TOKEN.match(token) or token not in self._locals:
            return connection.respond(404, "not found")
        try:
            body = self._locals[token].read_bytes()
        except OSError:
            return connection.respond(404, "not found")
        response = connection.respond(200, body.decode("utf-8", "replace"))
        del response.headers["Content-Type"]
        response.headers["Content-Type"] = "text/html; charset=utf-8"
        response.headers["Cache-Control"] = "no-store, max-age=0"
        return response

    def _serve_asset(self, connection: ServerConnection, name: str):
        """One image the stage draws, by file name.

        The veil can paint anything it can load, but a page served over http
        cannot read a local file, and a base64 blob does not belong in a CTML
        attribute. So the node serves the few assets it owns. A name only — no
        directories, no traversal, an extension whitelist — because "serve a
        file" is exactly the request that must not become "serve any file".
        """
        if not _ASSET_NAME.match(name or ""):
            return connection.respond(404, "not found")
        suffix = name.rsplit(".", 1)[-1].lower()
        if suffix not in _ASSET_TYPES:
            return connection.respond(404, "not found")
        try:
            body = (self._html_path.parent / _ASSET_DIR / name).read_bytes()
        except OSError:
            return connection.respond(404, "not found")
        # ``respond`` only builds text bodies; an image needs the response object
        # itself, because going through ``respond`` would re-encode the bytes.
        headers = Headers()
        headers["Content-Type"] = _ASSET_TYPES[suffix]
        headers["Content-Length"] = str(len(body))
        headers["Cache-Control"] = "no-store, max-age=0"
        return Response(200, "OK", headers, body)

    def _serve_static(self, connection: ServerConnection, rel: str):
        """One file of the page's own code (``web/css|js``) by relative path.

        The page is split into small files so it can be edited one concern at a
        time; the browser loads them from the same origin. Only files under the
        node's ``web/`` folder, by whitelisted extension, and never a path that
        escapes that folder.
        """
        rel = (rel or "").split("?", 1)[0]
        if not _STATIC_NAME.match(rel) or ".." in rel.split("/") or rel.startswith("/"):
            return connection.respond(404, "not found")
        suffix = rel.rsplit(".", 1)[-1].lower() if "." in rel else ""
        if suffix not in _STATIC_TYPES:
            return connection.respond(404, "not found")
        root = (self._html_path.parent / _STATIC_DIR).resolve()
        try:
            target = (root / rel).resolve()
            target.relative_to(root)
            body = target.read_bytes()
        except (OSError, ValueError):
            return connection.respond(404, "not found")
        headers = Headers()
        headers["Content-Type"] = _STATIC_TYPES[suffix]
        headers["Content-Length"] = str(len(body))
        headers["Cache-Control"] = "no-store, max-age=0"
        return Response(200, "OK", headers, body)

    def _serve_prompts(self, connection: ServerConnection, rel: str):
        """Per-ghost human prompts: list (``/prompts``) or one file (``/prompts/<name>``).

        Plain markdown with a frontmatter description; the page's `/` menu lists them
        and fills the body into the input. Ghost-owned, local, gitignored.
        """
        rel = (rel or "").split("?", 1)[0]
        try:
            if not self._prompts_dir.is_dir():
                payload = {"prompts": []} if not rel else {"name": rel, "description": "", "body": ""}
            elif not rel:
                rows = []
                for f in sorted(self._prompts_dir.glob("*.md")):
                    try:
                        desc, _ = _parse_prompt(f.read_text(encoding="utf-8"))
                    except OSError:
                        desc = ""
                    rows.append({"name": f.stem, "description": desc})
                payload = {"prompts": rows}
            else:
                name = rel[:-3] if rel.endswith(".md") else rel
                if not _LOCAL_AUDIO_NAME.match(name):
                    return connection.respond(404, "not found")
                target = self._prompts_dir / f"{name}.md"
                if not target.is_file():
                    return connection.respond(404, "not found")
                desc, body = _parse_prompt(target.read_text(encoding="utf-8"))
                payload = {"name": name, "description": desc, "body": body}
        except OSError:
            return connection.respond(404, "not found")
        response = connection.respond(200, json.dumps(payload, ensure_ascii=False))
        del response.headers["Content-Type"]
        response.headers["Content-Type"] = "application/json; charset=utf-8"
        response.headers["Cache-Control"] = "no-store, max-age=0"
        return response

    def _audio_roots(self) -> list[Path]:
        roots = []
        for root in (self._html_path.parent, _workspace_root(Path(__file__).resolve())):
            try:
                r = root.resolve()
            except OSError:
                continue
            if r not in roots:
                roots.append(r)
        return roots

    def resolve_audio_file(self, path: str) -> Path:
        """Resolve an audio/playlist path inside the node root or the workspace."""
        raw = Path(str(path or "")).expanduser()
        target = raw if raw.is_absolute() else (self._html_path.parent / raw)
        try:
            target = target.resolve()
        except OSError as exc:
            raise ValueError(str(exc)) from None
        if not target.is_file():
            raise ValueError(f"no such file: {path}")
        for root in self._audio_roots():
            try:
                target.relative_to(root)
                break
            except ValueError:
                continue
        else:
            raise ValueError(f"outside the screen node / workspace: {path}")
        return target

    def add_audio(self, path: str) -> str:
        """Register an audio file for playback and return a same-origin url."""
        target = self.resolve_audio_file(path)
        suffix = target.suffix.lower().lstrip(".")
        if suffix not in _AUDIO_TYPES:
            raise ValueError(f"not an audio file ({suffix or 'no extension'}): {path}")
        for token, known in self._audio_files.items():
            if known == target:
                return f"/audio/{token}.{suffix}"
        token = uuid.uuid4().hex[:12]
        self._audio_files[token] = target
        return f"/audio/{token}.{suffix}"

    def _serve_audio(self, connection: ServerConnection, path: str, range_header: str = ""):
        """Serve a registered audio file, with byte ranges so ``<audio>`` can seek."""
        m = _AUDIO_TOKEN_PATH.match((path or "").split("?", 1)[0])
        if not m:
            return connection.respond(404, "not found")
        token = m.group(1)
        target = self._audio_files.get(token)
        if target is None:
            return connection.respond(404, "not found")
        try:
            data = target.read_bytes()
        except OSError:
            return connection.respond(404, "not found")
        suffix = target.suffix.lower().lstrip(".")
        ctype = _AUDIO_TYPES.get(suffix, "application/octet-stream")
        status = 200
        body = data
        headers = Headers()
        headers["Content-Type"] = ctype
        headers["Accept-Ranges"] = "bytes"
        headers["Cache-Control"] = "no-store, max-age=0"
        if range_header.startswith("bytes="):
            spec = range_header[len("bytes="):].split(",", 1)[0].strip()
            start_s, _, end_s = spec.partition("-")
            try:
                if start_s == "":
                    length = int(end_s)
                    start = max(0, len(data) - length)
                    end = len(data) - 1
                else:
                    start = int(start_s)
                    end = int(end_s) if end_s else len(data) - 1
            except ValueError:
                start, end = 0, len(data) - 1
            if start >= len(data) or end < start:
                headers["Content-Range"] = f"bytes */{len(data)}"
                return Response(416, "Range Not Satisfiable", headers, b"")
            end = min(end, len(data) - 1)
            body = data[start:end + 1]
            status = 206
            headers["Content-Range"] = f"bytes {start}-{end}/{len(data)}"
        headers["Content-Length"] = str(len(body))
        return Response(status, "OK" if status == 200 else "Partial Content", headers, body)

    def _ver_signature(self) -> tuple | None:
        """Cheap change signal — (path, mtime_ns, size) for index.html + web/**.

        ``_page_ver`` used to read and sha1 every asset on every call; with the watcher
        ticking at 1.5s that was a full disk read of the page twice a second. A stat
        signature answers "has anything changed" without reading the files.
        """
        entries: list[tuple[str, int, int]] = []
        try:
            st = self._html_path.stat()
        except OSError:
            return None
        entries.append(("index.html", st.st_mtime_ns, st.st_size))
        root = self._html_path.parent / _STATIC_DIR
        try:
            files = sorted(p for p in root.rglob("*") if p.is_file())
        except OSError:
            files = []
        for f in files:
            try:
                st = f.stat()
                entries.append((str(f.relative_to(root)), st.st_mtime_ns, st.st_size))
            except OSError:
                continue
        return tuple(entries)

    def _page_ver(self) -> str:
        """The page's fingerprint — so an open window can tell it runs old code.

        A window left open across an edit keeps reporting the old world: we spent a
        round reading stale ``[client]`` lines that came from an old tab. The watcher
        broadcasts a reload when this changes; the fingerprint still covers
        ``index.html`` + ``web/**`` so any JS module edit bumps it. The stat signature
        short-circuits unchanged reads: no change → no file content read/hash.
        """
        sig = self._ver_signature()
        if sig is not None and sig == self._ver_sig and self._ver:
            return self._ver
        digest = hashlib.sha1()
        try:
            digest.update(self._html_path.read_bytes())
        except OSError:
            return ""
        root = self._html_path.parent / _STATIC_DIR
        try:
            files = sorted(p for p in root.rglob("*") if p.is_file())
        except OSError:
            files = []
        for f in files:
            try:
                digest.update(str(f.relative_to(root)).encode("utf-8"))
                digest.update(f.read_bytes())
            except OSError:
                continue
        ver = digest.hexdigest()[:10]
        self._ver_sig = sig
        self._ver = ver
        return ver

    async def speech_audio(self, data: bytes, mime: str = "audio/wav", speech_id: str = "") -> None:
        """Push one synthesized speech clip to the screen page for playback."""
        await self.broadcast({
            "type": "speech_audio",
            "mime": mime,
            "speech_id": speech_id,
            "data": base64.b64encode(data).decode("ascii"),
        })

    def add_speech_waiter(self, speech_id: str) -> asyncio.Event:
        """Wait until the page acknowledges it finished playing ``speech_id``."""
        event = asyncio.Event()
        self._speech_waiters.setdefault(speech_id, []).append(event)
        return event

    def discard_speech_waiter(self, speech_id: str, event: asyncio.Event) -> None:
        waiters = self._speech_waiters.get(speech_id)
        if waiters is None:
            return
        with contextlib.suppress(ValueError):
            waiters.remove(event)
        if not waiters:
            self._speech_waiters.pop(speech_id, None)

    def _speech_done(self, speech_id: str) -> None:
        for event in self._speech_waiters.pop(speech_id, []):
            event.set()

    async def request_share(self) -> None:
        """Ask the screen page to show its "allow screen sharing" prompt."""
        if self._current is not None:
            await self._send(self._current, {"type": "vision_request"})

    async def request_camera(self) -> None:
        """Ask the screen page to show its "ghost wants the camera" prompt."""
        if self._current is not None:
            await self._send(self._current, {"type": "camera_request"})

    async def _mic_start(self, mode: str = "ptt") -> None:
        """Mic turned on: open an ASR recognition stream over a queue.

        ``mode``: ``ptt`` (one turn then stop), ``free_auto`` (stream stays on,
        every VAD clause is sent), ``free_manual`` (stream stays on, clauses
        accumulate until the page asks to send).
        """
        self._mic_mode = mode or "ptt"
        if self._mic_task is not None:
            return
        self._mic_published = False
        if self._asr is None:
            await self._send(self._current, {"type": "mic_error", "message": "no ASR bound"})
            return
        q: asyncio.Queue = asyncio.Queue()
        self._mic_queue = q

        async def _chunks():
            while True:
                item = await q.get()
                if item is None:
                    break
                yield item

        try:
            stream = self._asr.recognize(_chunks())
            self._mic_task = asyncio.create_task(self._mic_loop(stream))
        except Exception as exc:
            self._mic_queue = None
            self._mic_task = None
            await self._send(self._current, {"type": "mic_error", "message": str(exc)})

    def _mic_push(self, b64: str) -> None:
        if self._mic_queue is None or not b64:
            return
        try:
            import base64 as _b64

            import numpy as np

            from ghoshell_moss.contracts.audio import AudioChunk, AudioFrameMeta

            raw = _b64.b64decode(b64)
            samples = np.frombuffer(raw, dtype=np.int16).copy()
            if samples.size == 0:
                return
            f = samples.astype(np.float32) / 32768.0
            rms_db = float(20.0 * np.log10(max(float(np.sqrt(np.mean(f * f))), 1e-10)))
            chunk = AudioChunk(
                samples=samples,
                meta=AudioFrameMeta(rms_db=rms_db, is_silent=rms_db < -50.0),
            )
            self._mic_audio_window.append(samples)
            self._mic_queue.put_nowait(chunk)
        except Exception:
            pass

    def _mic_stop(self) -> None:
        if self._mic_queue is not None:
            self._mic_queue.put_nowait(None)

    def _mic_send(self) -> None:
        """free_manual: send what has been accumulated so far."""
        text = "".join(self._mic_buf).strip()
        self._mic_buf = []
        if text:
            self._say(text)
            # Slices already went to ClauseTopic while recording; only fall back to
            # one whole-utterance notice when the ASR stream gave no clause events.
            if not self._mic_published:
                self._publish_clause(text)
        self._mic_published = False

    def _publish_clause(self, text: str) -> None:
        """Publish a user sentence to ClauseTopic so conversation pages see it.

        The screen's own mic is a second ear beside the listener: without this the
        words reach the ghost as input signals but never enter the shared
        conversation trajectory (the stage's danmaku, voice_state, ...).
        """
        if self._clause_pub is None:
            return
        try:
            self._clause_pub.pub(ClauseTopic(text=text, role="user", speaker_name="human"))
        except Exception:                              # noqa: BLE001 — a dead bus must not kill the mic
            pass

    async def _mic_loop(self, stream: Any) -> None:
        said = False
        try:
            async for ev in stream:
                phase = getattr(ev.phase, "value", ev.phase)
                text = (ev.text or "").strip()
                clause_text = ""
                if phase == "clause" and ev.clause is not None and ev.clause.text:
                    clause_text = (ev.clause.text or "").strip()
                    if self._mic_mode == "free_auto":
                        # 自由聆听是持续旁听，不是对人的一次定向发言：走 INFO，不占 NOTICE 档.
                        self._say(clause_text, priority=Priority.INFO)
                        self._publish_clause(clause_text)
                    elif self._mic_mode in ("ptt", "free_manual"):
                        # ptt: 按住期间先攒着, 松手（tail）再整段发送;
                        # free_manual: 同样攒着, 等页面按 send.
                        self._mic_buf.append(clause_text)
                        # 但对话总线要实时看到切片: 每个 clause 到达就发一条
                        # ClauseTopic(role='user'), 别等松手才一次性补.
                        self._publish_clause(clause_text)
                        self._mic_published = True
                    said = True
                await self._send(self._current, {
                    "type": "mic_partial", "text": text, "phase": phase,
                    # 刚 finalize 的这一分句: 页面按 clause 堆叠展示, 不等整段结束.
                    "clause": clause_text,
                })
                if phase == "tail":
                    if self._mic_mode == "ptt":
                        # 松手发送: 优先用攒下的 clause 全文, 没有再拿 tail 兜底.
                        buffered = "".join(self._mic_buf).strip()
                        self._mic_buf = []
                        out = buffered or text
                        if out:
                            self._say(out)
                            if not self._mic_published:
                                self._publish_clause(out)
                        self._mic_published = False
                        await self._send(self._current, {"type": "mic_final", "text": text})
                        break
                    # free_*: 一段结束, 继续听; 没发出过的整段兜底说一次。
                    if self._mic_mode == "free_auto" and text and not said:
                        self._say(text, priority=Priority.INFO)
                        self._publish_clause(text)
                    await self._send(self._current, {"type": "mic_final", "text": text})
                    said = False
        except Exception as exc:  # noqa: BLE001
            await self._send(self._current, {"type": "mic_error", "message": str(exc)})
        finally:
            self._mic_task = None
            self._mic_queue = None

    async def capture(self, timeout: float = 8.0) -> str:
        """Ask the current screen page for a screenshot; returns a data URL.

        Raises when no screen page is connected or it does not answer in time.
        """
        conn = self._current
        if conn is None:
            raise RuntimeError("no screen page connected")
        self._capture_seq += 1
        cid = str(self._capture_seq)
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._captures[cid] = fut
        try:
            await self._send(conn, {"type": "capture", "id": cid})
            return await asyncio.wait_for(fut, timeout=timeout)
        finally:
            self._captures.pop(cid, None)

    async def capture_camera(self, timeout: float = 8.0) -> str:
        """Ask the screen page for a frame from its camera window; returns a data URL.

        Camera and screen share are two different sources: the screen is the mirror
        (the page's own tab share), the camera is the outside world (getUserMedia in
        a small window). Raises when no screen page is connected or none answers.
        """
        conn = self._current
        if conn is None:
            raise RuntimeError("no screen page connected")
        self._camera_capture_seq += 1
        cid = str(self._camera_capture_seq)
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._camera_captures[cid] = fut
        try:
            await self._send(conn, {"type": "capture_camera", "id": cid})
            return await asyncio.wait_for(fut, timeout=timeout)
        finally:
            self._camera_captures.pop(cid, None)

    async def _send_audio_play(self, entry: dict) -> None:
        await self.broadcast({
            "type": "audio_play",
            "id": entry["id"], "url": entry["url"],
            "title": entry["title"], "description": entry.get("description", ""),
        })

    async def _handler(self, connection: ServerConnection) -> None:
        self._clients.add(connection)
        try:
            async for raw in connection:
                try:
                    frame = json.loads(raw)
                except (TypeError, ValueError):
                    continue
                kind = frame.get("type")
                if kind == "hello":
                    await self._hello(
                        connection,
                        str(frame.get("uid", "")),
                        bool(frame.get("claim")),
                        str(frame.get("session", "")),
                    )
                    continue
                if kind == "claim":
                    # Before the guard below: the one page that must be able to talk
                    # is the masked one asking to become the screen.
                    await self._set_current(connection)
                    continue
                if kind == "user":
                    # Identity is a statement by the page, not a screen move: accept it
                    # from any window before the masked-page guard.
                    await self._set_user(str(frame.get("name", "")))
                    continue
                if connection is not self._current:
                    # A masked page keeps talking — its moves must not land. Answer
                    # with the mask again so it settles back where it belongs.
                    await self._mask(connection, "this window is not the screen")
                    continue
                if kind == "switch_view":
                    await self._switch_view(str(frame.get("group", "")))
                elif kind == "focus":
                    await self._focus(str(frame.get("id", "")))
                elif kind == "dismiss":
                    await self._dismiss(str(frame.get("id", "")))
                elif kind == "tap":
                    await self._tap(str(frame.get("id", "")))
                elif kind == "say":
                    text = str(frame.get("text", "")).strip()
                    attachments = frame.get("attachments")
                    if text:
                        # unified notes timeline: typed input lands beside clause topics
                        # and ghost events in the same journal.
                        self._model.add_journal("talk", text, role="user")
                        await self.broadcast({"type": "journal_entry", "entry": {
                            "kind": "talk", "role": "user", "text": text, "at": time.time(),
                        }})
                    elif attachments:
                        self._model.add_journal("talk", "[attachment]", role="user")
                        await self.broadcast({"type": "journal_entry", "entry": {
                            "kind": "talk", "role": "user", "text": "[attachment]", "at": time.time(),
                        }})
                    self._say(text, attachments)
                elif kind == "interrupt":
                    self._interrupt()
                elif kind == "rail":
                    # 侧栏的展开/收起由人在页面里做，服务端看不到 —— 所以由页面上报。
                    # 这条不是 debug：它改变舞台的可用区，是要进 notice 的状态。
                    await self._set_rail(bool(frame.get("collapsed")))
                elif kind == "mic_start":
                    await self._mic_start(str(frame.get("mode", "ptt")))
                elif kind == "mic_send":
                    self._mic_send()
                elif kind == "mic_audio":
                    self._mic_push(str(frame.get("data", "")))
                elif kind == "mic_stop":
                    self._mic_stop()
                elif kind == "capture_result":
                    fut = self._captures.pop(str(frame.get("id", "")), None)
                    if fut is not None and not fut.done():
                        fut.set_result(frame.get("data") or "")
                elif kind == "camera_capture_result":
                    fut = self._camera_captures.pop(str(frame.get("id", "")), None)
                    if fut is not None and not fut.done():
                        fut.set_result(frame.get("data") or "")
                elif kind == "camera_state":
                    self._camera_on = bool(frame.get("on"))
                elif kind == "mute":
                    await self._request_mute(bool(frame.get("on")))
                elif kind == "speech_done":
                    self._speech_done(str(frame.get("speech_id", "")))
                elif kind == "viewport":
                    # 当前屏的画幅同理：也只有页面知道。它一变就说明屏幕换了人。
                    await self._set_viewport(frame)
                elif kind == "pull":
                    # 页面启动/重连时拉服务端记忆: journal (对话/thinking/answer/ask).
                    # 浏览器不做真相源 —— 重载后从这里回填.
                    pending_ask = self._model.pending_ask()
                    await self._send(connection, {
                        "type": "journal", "journal": self._model.journal(),
                        "ask": pending_ask,
                        "inbox": self._model.inbox(),
                        "audio": self._model.audio_state(),
                        "context": self._model.context(),
                    })
                elif kind == "ask_select":
                    # 点选只同步到服务端 (高亮在页面本地), 不唤醒 ghost; 等人类下一次发送
                    # (打字或语音) 时, 选中的序号随这条输入一起带上.
                    try:
                        seq = int(frame.get("seq", 0))
                        sel = [int(i) for i in (frame.get("selected") or [])]
                    except (TypeError, ValueError):
                        continue
                    self._model.set_ask_selected(seq, sel)
                elif kind == "inbox_read":
                    # 铃铛抽屉里鼠标扫过一条 = 读过；纯界面未读，没有"已处理"账.
                    try:
                        raw_ids = frame.get("ids")
                        ids = [int(i) for i in raw_ids] if isinstance(raw_ids, list) else None
                    except (TypeError, ValueError):
                        ids = []
                    if self._model.mark_inbox_read(ids):
                        await self.broadcast({"type": "inbox", "entries": self._model.inbox()})
                elif kind == "ask_dismiss":
                    # 人一有输入动作 (打字/按住) 就 ignore 掉当前 pending 的 ask.
                    pending_ask = self._model.pending_ask()
                    if pending_ask is not None:
                        self._model.resolve_ask(pending_ask["seq"], "ignored")
                        await self.broadcast({"type": "qa_clear"})
                elif kind == "input_state":
                    # 人那边的输入姿态: 按住说话 / 输入框在打字. 页面只在变化时报.
                    if frame.get("ptt"):
                        self._input_state = "ptt-holding"
                    elif frame.get("typing"):
                        self._input_state = "typing"
                    else:
                        self._input_state = "idle"
                elif kind == "audio_ended":
                    entry = self._model.audio_ended()
                    if entry is not None:
                        await self._send_audio_play(entry)
                    else:
                        await self.broadcast({"type": "audio_stop"})
                    await self.broadcast({"type": "audio_state", "state": self._model.audio_state()})
                elif kind == "audio_error":
                    print(f"[audio] page error: {frame.get('message', '')}", flush=True)
                    self._model.audio_stop()
                    await self.broadcast({"type": "audio_stop"})
                    await self.broadcast({"type": "audio_state", "state": self._model.audio_state()})
                elif kind == "audio_next":
                    entry = self._model.audio_next()
                    if entry is not None:
                        await self._send_audio_play(entry)
                    else:
                        await self.broadcast({"type": "audio_stop"})
                    await self.broadcast({"type": "audio_state", "state": self._model.audio_state()})
                elif kind == "audio_pause":
                    if bool(frame.get("paused")):
                        self._model.audio_stop()
                        await self.broadcast({"type": "audio_stop"})
                    else:
                        entry = self._model.audio_resume()
                        if entry is not None:
                            await self._send_audio_play(entry)
                        else:
                            await self.broadcast({"type": "audio_stop"})
                    await self.broadcast({"type": "audio_state", "state": self._model.audio_state()})
                elif kind == "audio_settings":
                    try:
                        self._model.audio_settings(
                            str(frame.get("repeat", "") or ""),
                            frame.get("shuffle") if "shuffle" in frame else None,
                        )
                    except ValueError:
                        continue
                    await self.broadcast({"type": "audio_state", "state": self._model.audio_state()})
                elif kind == "audio_jump":
                    try:
                        entry = self._model.audio_jump(int(frame.get("id", 0)))
                    except (TypeError, ValueError):
                        continue
                    if entry is not None:
                        await self._send_audio_play(entry)
                    await self.broadcast({"type": "audio_state", "state": self._model.audio_state()})
                elif kind == "audio_remove":
                    try:
                        entry = self._model.audio_remove(int(frame.get("id", 0)))
                    except (TypeError, ValueError):
                        continue
                    if entry is not None and self._model.audio_state()["playing"]:
                        await self._send_audio_play(entry)
                    else:
                        await self.broadcast({"type": "audio_stop"})
                    await self.broadcast({"type": "audio_state", "state": self._model.audio_state()})
                elif kind == "debug":
                    # 前端自报几何与画法状态。
                    # 动机：分屏下"贴底那层看不见"这类问题，根因在客户端，而服务端够不着
                    # 客户端。先前只能让人念控制台 —— 人不该当模型的眼睛。让页面自己把
                    # 数报回来，落在 stdout 上，模型读 read_output 就行。
                    payload = frame.get("payload")
                    if isinstance(payload, dict):
                        self._last_debug = payload
                    print(
                        f"[client] {json.dumps(payload, ensure_ascii=False)}",
                        flush=True,
                    )
        finally:
            self._clients.discard(connection)
            self._uids.pop(connection, None)
            if connection is self._current:
                # The screen left the room. Nobody is promoted behind the human's
                # back — the others show their button and wait to be told.
                self._current = None
                await self._mask_everyone_but(None, "the screen window closed")

    async def _hello(
        self, connection: ServerConnection, uid: str, claim: bool, session: str = "",
    ) -> None:
        """A page says who it is. Exactly one of them gets to be the screen.

        ``claim`` comes from the url the node opened itself with: the window we just
        asked the human to look at wins without anyone clicking. Everything else is
        masked until a human presses its button — an old tab must never quietly
        steal the screen.
        """
        self._uids[connection] = uid
        owns_run = bool(self._session) and session == self._session
        if claim and owns_run:
            # 这一轮节点开的那扇窗：它是屏，不必等人点按钮。
            await self._set_current(connection)
        elif self._current is None and not self._session:
            # 没有 token 的运行（测试、或者手工起屏）：谁先来谁是屏。
            await self._set_current(connection)
        elif self._current is None:
            # 屏空着，但来的是个不带 token 的页面（旧标签，或者人自己开的窗口）：
            # 不自动上台，给它按钮。节点开的那扇窗会自己带 token 进来。
            await self._mask(connection, "this window can be the screen")
        else:
            await self._mask(connection, "another window is the screen")

    async def start(self) -> None:
        self._server = await serve(
            self._handler,
            self._host,
            self.port,
            process_request=self._process_request,
        )
        sockets = getattr(self._server, "sockets", None)
        if sockets:
            self.port = sockets[0].getsockname()[1]
        self._audio_task = asyncio.create_task(self._audio_loop())
        self._rev_task = asyncio.create_task(self._watch_rev())
        if self._topics is not None:
            try:
                self._clause_pub = self._topics.model_publisher(
                    creator="webview_screen", model=ClauseTopic
                )
                await self._clause_pub.__aenter__()
            except Exception:                      # noqa: BLE001 — no bus still leaves a working screen
                self._clause_pub = None
            try:
                self._mic_audio_pub = self._topics.model_publisher(
                    creator="webview_screen", model=AudioSampleTopic
                )
                await self._mic_audio_pub.__aenter__()
                self._mic_audio_task = asyncio.create_task(self._mic_audio_loop())
            except Exception:                      # noqa: BLE001
                self._mic_audio_pub = None

    async def _mic_audio_loop(self) -> None:
        """Publish the page mic's audio as ``AudioSampleTopic(role=user)`` at ~5Hz.

        The page's microphone is a second ear beside the host listener: its PCM only
        goes to ASR unless it is fed onto the audio topic too. Without this the
        bottom waveform stays silent while someone is holding the talk button.
        """
        while True:
            await asyncio.sleep(AUDIO_SAMPLE_INTERVAL)
            pcm = self._mic_audio_window.take()
            if pcm is None or self._mic_audio_pub is None:
                continue
            spectrum = compute_spectrum(pcm)
            try:
                self._mic_audio_pub.pub(AudioSampleTopic(
                    role="user",
                    sample_rate=16000,
                    duration=len(pcm) / 16000,
                    rms_db=spectrum.rms_db,
                    peak=spectrum.peak,
                    spectrum_bins=spectrum.spectrum_bins,
                    n_spectrum_bins=len(spectrum.spectrum_bins),
                    waveform=spectrum.waveform,
                    n_waveform=len(spectrum.waveform),
                ))
            except Exception:                  # noqa: BLE001 — a dead bus must not kill the mic
                pass

    async def _watch_rev(self) -> None:
        """Tell the open window to reload when this file changes on disk.

        The page used to ask for its own fingerprint every few seconds; in practice
        that poll went quiet and a window kept running yesterday's code while every
        edit looked "not applied" from the outside. The server already knows the
        file — watching it here costs one hash per tick and needs nothing from the
        page but a handler."""
        seen = self._page_ver()
        while True:
            await asyncio.sleep(1.5)
            try:
                ver = self._page_ver()
            except Exception:                      # noqa: BLE001 — never die on a read
                continue
            if ver and ver != seen:
                seen = ver
                await self.broadcast({"type": "reload"})

    async def stop(self) -> None:
        if self._audio_task is not None:
            self._audio_task.cancel()
        if getattr(self, "_rev_task", None) is not None:
            self._rev_task.cancel()
        if self._clause_pub is not None:
            try:
                await self._clause_pub.__aexit__(None, None, None)
            except Exception:                      # noqa: BLE001
                pass
            self._clause_pub = None
        if self._mic_audio_task is not None:
            self._mic_audio_task.cancel()
            self._mic_audio_task = None
        if self._mic_audio_pub is not None:
            try:
                await self._mic_audio_pub.__aexit__(None, None, None)
            except Exception:                      # noqa: BLE001
                pass
            self._mic_audio_pub = None
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
