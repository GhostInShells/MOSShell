"""The ghost's control surface over the table, and the node's startup wiring."""

from __future__ import annotations

from ghoshell_moss.core.blueprint.channel_builder import new_channel
from ghoshell_moss.services.webview import WebViewDeclaration, WebViewServer

from .server import StageServer
from .stage import Stage

__all__ = ["build_channel"]

_INSTRUCTION = """The Werewolf table — nine model-played seats, one live page, one control plane.

A game is nine `DoloresAgent`s (persona first, role second) driven by ordinary Python in
this node: 3 wolves, 1 seer, 1 witch, 1 hunter, 3 villagers. The page at `url` shows every
speech, death, potion, shot, vote and tally as it happens; a human can pause it there and
walk it turn by turn.

Controls:
- `start(seed=0, demo=False)` — one game; seed 0 picks a random one, `demo=True` uses
  scripted players instead of models (for looking at the stage without spending turns).
- `pause()` / `resume()` / `step()` — these act on the table through its turn boundary: the
  turn in flight finishes, then the game holds until the show is released; `step` shows
  exactly one more event while paused.
- `stop()` — cancel the game and the show; close the nine player sessions.
- `voice(enabled=None)` — read or switch the spoken table; per-seat timbres are configurable
  from the page (`configs/voices.json`).
- `reveal(on=None)` — god view: roles and secret night actions in the page and in `status`.
- `audition(seat)` — preview one seat's voice.
- `status()` — a text snapshot of the live game.
- `events(since=0, limit=50)` — the event log as text (`#seq kind: text`), secrets marked;
  the channel-side way to read a game without the page.

The page is the human's surface; these commands are yours. A human pause is authoritative:
the gate holds before the next player action, and the current turn is allowed to finish."""


def build_channel(stage: Stage, server: StageServer, matrix, *, demo: bool = False) -> object:
    chan = new_channel(
        name="werewolf",
        description=(
            "Werewolf table — nine model-played seats on one live page; start/pause/step/stop, "
            "voice per seat, god view. The page is in the `url` notice."
        ),
    )

    @chan.build.instruction
    def instruction() -> str:
        return _INSTRUCTION

    @chan.build.named_notices
    def named_notices() -> dict[str, str]:
        return {"url": stage.url or "starting..."}

    @chan.build.notice
    def notice() -> str:
        return stage.notice_text()

    @chan.build.command(always_observe=True)
    async def start(seed: int = 0, demo: bool = False) -> str:
        """Start one game. seed=0 picks a random seed; demo=True uses scripted players."""
        return await stage.start_game(seed, demo=demo)

    @chan.build.command()
    async def pause() -> str:
        """Pause the table at the next turn boundary; the turn in flight finishes."""
        return await stage.pause()

    @chan.build.command()
    async def resume() -> str:
        """Resume a paused table."""
        return await stage.resume()

    @chan.build.command()
    async def step() -> str:
        """While paused, advance exactly one player action."""
        return await stage.step()

    @chan.build.command()
    async def stop() -> str:
        """Stop the game and close the nine player sessions."""
        return await stage.stop()

    @chan.build.command(always_observe=True)
    def status() -> str:
        """Read the live game as text: state, day, phase, speaker, turns and fallbacks."""
        return stage.status_text()

    @chan.build.command(always_observe=True)
    def events(since: int = 0, limit: int = 50) -> str:
        """Read the event log as text; `since` is a sequence number, secrets are marked."""
        return stage.events_text(since, limit)

    @chan.build.command()
    async def voice(enabled: bool | None = None) -> str:
        """Read or switch the spoken table. None = read the current state."""
        text = stage.set_voice_enabled(enabled)
        await stage.notify()
        return text

    @chan.build.command()
    async def reveal(on: bool | None = None) -> str:
        """Toggle god view (roles and secret night actions) in the page and in status."""
        text = stage.set_reveal(on)
        await stage.notify()
        return text

    @chan.build.command()
    async def audition(seat: int = 0) -> str:
        """Preview a seat's voice; seat=0 previews the narrator."""
        text = stage.audition(seat or None)
        await stage.notify()
        return text

    @chan.build.startup
    async def _startup() -> None:
        await stage.start()
        await server.start()
        print(f"[werewolf] page: {server.url}", flush=True)
        await WebViewServer.serve(
            matrix,
            WebViewDeclaration(
                url=server.url,
                title="狼人杀 · 圆桌",
                description="Nine model-played seats; every speech, death and vote on one page.",
                icon="users",
            ),
        )
        if demo:
            await stage.start_game(0, demo=True)

    @chan.build.close
    async def _close() -> None:
        await stage.close()
        await server.stop()

    return chan
