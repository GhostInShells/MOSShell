"""The co_browser channel: every call becomes an observable frame.

The channel is a thin wrapper over the module_eval runtime: every call is
mirrored to the web surface as a frame, so the human sees the source code
and the result. There is **no per-command approval** — audit is the point,
not consent. Control lives at one place: the store's ``enabled`` flag,
wired into every command's ``available``. Flip it off and the channel
disappears from the model's interface entirely.

``exec`` is async by default: it returns a receipt and the run's end reaches
the ghost as a ``notify`` signal (pass ``wait=True`` to block instead).
"""

from __future__ import annotations

import asyncio
import pathlib
import tempfile
import time
from collections.abc import Callable
from typing import Any, Protocol

from PIL import Image

from ghoshell_moss.contracts.subprocesses import Subprocesses
from ghoshell_moss.core.blueprint.channel_builder import CommandUtil, new_channel
from ghoshell_moss.core.concepts.channel import Channel
from ghoshell_moss.message import Message
from ghoshell_moss.signals import NotifySignalMeta
from ghoshell_moss.tools.module_eval import ModuleEval

from .frame import Frame, FrameKind, FrameState
from .store import FrameStore

__all__ = ["build_co_browser_channel"]


class _Surface(Protocol):
    async def broadcast(self, frame: dict[str, Any]) -> None: ...


class _NoSurface:
    async def broadcast(self, frame: dict[str, Any]) -> None:
        return None


def build_co_browser_channel(
    module_path: str,
    processes: Subprocesses | None,
    *,
    store: FrameStore,
    surface: _Surface | None = None,
    signaler: Callable[[Any], None] | None = None,
    name: str = "co_browser",
    description: str | None = None,
    history_size: int = 20,
    surface_url: str | Callable[[], str] | None = None,
) -> Channel:
    """Compose the co_browser channel over a store and a ModuleEval runtime."""
    eval = ModuleEval(module_path, subprocesses=processes, history_size=history_size)
    surface = surface or _NoSurface()

    def _notify(frame: Frame, text: str, *, description: str) -> None:
        """Tell the ghost a background exec ended — a notify survives a busy turn."""
        if signaler is None:
            return
        signal = NotifySignalMeta(next=True).to_signal(
            Message.new(tag=name, name=name).with_content(text),
            description=description,
        )
        signaler(signal)

    def _signal_ended(frame: Frame) -> None:
        if frame.state is FrameState.DONE:
            head = f"[{name} #{frame.id}] {frame.kind.value} done ({frame.elapsed()}s)"
        else:
            head = f"[{name} #{frame.id}] {frame.kind.value} error ({frame.elapsed()}s)"
        result = frame.result.strip()
        if len(result) > 1500:
            result = result[:1500] + "… (truncated; read the frame on the surface)"
        text = f"{head}\n{result}" if result else head
        _notify(frame, text, description=f"{name} frame #{frame.id} {frame.state.value}")

    enabled = lambda: store.enabled

    def _url() -> str:
        if surface_url is None:
            return ""
        return surface_url() if callable(surface_url) else surface_url

    async def _head(frame: Frame) -> None:
        await surface.broadcast({"type": "frame.head", "frame": frame.view()})

    async def _full(frame: Frame) -> None:
        await surface.broadcast({"type": "frame.full", "frame": frame.view()})

    async def _run_frame(frame: Frame, timeout: float | None, code: str | None = None, *, notify: bool = False) -> str:
        try:
            # ``code`` lets a frame show the human a readable summary while the
            # runtime receives the fully-expanded call (e.g. screenshot's temp path).
            result = await eval.exec(
                frame.source if code is None else code,
                timeout=timeout if timeout else 600.0,
            )
        except asyncio.CancelledError:
            # ``clear``/``interrupt`` cancelled the channel-layer task. Interrupt
            # the child too: it is a serial loop, so code left running there would
            # hold every later call behind it. Its result has nowhere to go now.
            eval.interrupt()
            store.append_result(frame.id, "[cleared] the channel task was cleared; "
                                          "the running code was interrupted; "
                                          "its output is not coming back")
            store.set_state(frame.id, FrameState.ERROR)
            await _full(frame)
            if notify:
                _signal_ended(frame)
            raise
        except Exception as e:
            store.append_result(frame.id, f"[error] {e}")
            store.set_state(frame.id, FrameState.ERROR)
            await _full(frame)
            if notify:
                _signal_ended(frame)
            raise
        store.append_result(frame.id, result)
        store.set_state(frame.id, FrameState.DONE)
        await _full(frame)
        if notify:
            _signal_ended(frame)
        return result

    def _fire(frame: Frame, timeout: float | None, code: str | None = None) -> None:
        """Run one frame in the background; its end reaches the ghost as a signal."""
        async def runner() -> None:
            try:
                await _run_frame(frame, timeout, code, notify=True)
            except asyncio.CancelledError:
                pass
            except Exception:
                # The frame itself already carries the error; the signal reported it.
                pass
        asyncio.create_task(runner())

    chan = new_channel(name=name, description=description or (
        "Playwright browser under human observation. Every exec streams onto a "
        "shared web surface so the human can see the source and the result. A "
        "master switch on that surface can disable the whole channel."
    ))

    @chan.build.instruction
    def instruction() -> str:
        return (
            "A live, persistent Python runtime for a headed browser. The human "
            "is watching the exec stream on a shared web surface: every call's "
            "source and result appears there. There is no per-command approval "
            "— the human's single control is a master switch. If these commands "
            "vanish from your interface, they turned the channel off; do "
            "something else.\n"
            "exec is async by default: it returns a receipt at once and a notify "
            "signal brings the result when the code finishes; pass wait=True only "
            "when you truly need the result in this turn.\n"
            "The runtime is serial: a Playwright call waiting for a missing element "
            "holds every later call behind it — the default timeout is 5s, keep "
            "waits short and explicit.\n\n"
            f"{eval.source}"
        )

    @chan.build.startup
    async def on_startup() -> None:
        await eval.start()

    @chan.build.close
    async def on_close() -> None:
        await eval.shutdown()

    @chan.build.command(name="exec", always_observe=True, available=enabled)
    async def exec_code(text__: str, timeout: float = 30.0, desc: str = "", wait: bool = False) -> str:
        """Run Python code in the live browser runtime — async by default.

        It returns a receipt at once; when the code finishes (or fails), a
        notify signal carries the result. Pass ``wait=True`` only when you
        really need the result in this same turn — it blocks the main track.

        Wrap the body in CDATA so CTML doesn't chew it:
            <co_browser:exec><![CDATA[
            page.goto("https://example.com")
            print(page.title())
            ]]></co_browser:exec>

        Variables persist across calls. The source and the result show on the
        human's surface.

        :param timeout: seconds before the call gives up.
        :param desc: one line saying why this call is made — the human sees it as
            the frame's title on the surface; empty falls back to the source summary.
        :param wait: true = block until the code ends and return its result.
        """
        frame = store.new_frame(FrameKind.EXEC, text__, desc=desc)
        await _head(frame)
        if wait:
            return await _run_frame(frame, timeout=timeout)
        _fire(frame, timeout)
        return f"[{name} #{frame.id}] running — the result will arrive as a signal"

    @chan.build.command(name="history", always_observe=True, available=enabled)
    def history(n: int = 10) -> str:
        """Recent executed commands + result summaries from the module runtime.

        :param n: how many entries to show.
        """
        return eval.history(n)

    @chan.build.command(name="screenshot", always_observe=True, available=enabled)
    async def screenshot(full_page: bool = False, timeout: float = 30.0, desc: str = "") -> str:
        """Capture the current page into TMP and return it as an image observation.

        Saves a PNG under the system temp directory, reads it back and returns
        it as an image observation, so the model sees the page without touching
        files. The call also streams onto the human's surface as a frame.

        :param full_page: capture the whole scrollable page instead of the viewport.
        :param timeout: seconds before the capture raises TimeoutError.
        :param desc: one line saying why this capture is made — the frame's title on
            the surface; empty falls back to the source summary.
        """
        path = pathlib.Path(tempfile.gettempdir()) / f"co-browser-shot-{int(time.time() * 1000)}.png"
        code = f"screenshot(path={str(path)!r}, full_page={bool(full_page)!r})"
        frame = store.new_frame(FrameKind.SCREENSHOT, f"screenshot(full_page={bool(full_page)!r})", desc=desc)
        await _head(frame)
        result = await _run_frame(frame, timeout=timeout, code=code)
        if not path.is_file():
            return f"screenshot failed: {result}"
        with Image.open(path) as image:
            return CommandUtil.observe_image(f"screenshot saved at {path}", image, format="PNG")

    @chan.build.named_notices
    def notices() -> dict[str, str]:
        running = sum(1 for f in store.frames() if f.state is FrameState.RUNNING)
        out = {name: f"running: {running}"}
        url = _url()
        if url:
            out["url"] = url
        if not store.enabled:
            out[f"{name}_disabled"] = "the human has disabled this channel"
        return out

    return chan
