"""SayLater — sleep through a quiet stretch, then say one line back to yourself."""

import asyncio

from ghoshell_moss.ghosts.dolores.mindset.idle import WhenMindflowIdle

__all__ = ["SayLater"]


class SayLater(WhenMindflowIdle):
    """Wait `seconds` of quiet, then deliver `text` back to yourself as a knock.

    A real signal arriving first cancels the run, so nothing is said — which is the point:
    this is "remind me if nothing happens", not a timer that fires regardless.

    ``once`` keeps it a reminder rather than a metronome: after the first knock the hook
    stays installed but stays silent, and ``description()`` says it has fired.
    """

    def __init__(self, seconds: float = 60.0, text: str = "", once: bool = True) -> None:
        self._seconds = max(0.0, float(seconds))
        self._text = text
        self._once = once
        self._fired = False

    def description(self) -> str:
        state = " · fired" if self._fired else ""
        return f"{self._seconds:g}s → {self._text}{state}"

    async def idle(self, ioc):
        if self._once and self._fired:
            return None
        if not self._text:
            return None
        await asyncio.sleep(self._seconds)
        if self._once:
            self._fired = True
        return self.knock(self._text)
