"""Voice for the table — one timbre per seat, streamed into the shared player.

The contract this implementation holds:

- **Streaming on purpose.** The TTS batch is consumed chunk by chunk and each chunk is
  handed to the player as it arrives, so the first syllables start playing while the rest
  of the line is still being generated. The ~1s synthesis latency is inside playback, not
  in front of it.
- **The player owns the queue.** Chunks are added in order on one stream id; the player's
  own queue makes the switch between timbres seamless. Nothing here re-orders or drops a
  line.
- **Every seat has a timbre; the configuration is editable.** The defaults come from the
  personas; ``configs/voices.json`` overrides them, and the page edits that file through the
  stage. The narrator is a separate voice for deaths, tallies and endings.

If the TTS service is not assembled (no credentials, no provider), the director degrades:
``available`` is false, the game keeps running, and the page says why.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from pathlib import Path
from typing import Any, Callable

from ghoshell_moss.contracts.speech import AudioFormat, StreamAudioPlayer, TTS

from .personas import PERSONAS, narrator_voice

__all__ = ["DEFAULT_VOICE_CONFIG", "VoiceDirector"]

logger = logging.getLogger("werewolf.voices")

DEFAULT_VOICE_CONFIG: dict[str, Any] = {
    "enabled": False,
    "narrator": {"speaker": narrator_voice()},
    "seats": {str(seat): {"speaker": persona.speaker} for seat, persona in PERSONAS.items()},
    "events": {"speech": True, "night": True, "vote": True, "system": True},
}

# A line has to be worth a request; below this it is a noise, not a sentence.
_MIN_CHARS = 2


class VoiceDirector:
    """Fetches TTS from the Matrix container and streams the table's lines in order."""

    def __init__(
        self,
        matrix,
        config_path: Path,
        *,
        on_error: Callable[[str], None] | None = None,
        on_change: Callable[[], Any] | None = None,
    ) -> None:
        self._matrix = matrix
        self._config_path = config_path
        self._on_error = on_error
        self._on_change = on_change
        self._tts: TTS | None = None
        self._player: StreamAudioPlayer | None = None
        self._available = False
        self._reason = ""
        self._speakers: dict[str, str] = {}
        self._config = self._load()
        self._closed = False
        self._current = ""
        self._current_seat: int | None = None

    # -- lifecycle ------------------------------------------------------- #

    async def start(self) -> None:
        """Assemble TTS + player once; failure is recorded, never fatal."""
        try:
            tts = self._matrix.container.force_fetch(TTS)
            await tts.start()
            player = self._matrix.container.force_fetch(StreamAudioPlayer)
            await player.start()
        except Exception as exc:  # no credentials, provider absent, device busy...
            self._reason = f"{type(exc).__name__}: {exc}"
            logger.warning("werewolf: voice unavailable — %s", self._reason)
            return
        self._tts, self._player = tts, player
        self._available = True
        with contextlib.suppress(Exception):
            self._speakers = dict(tts.get_info().tones)

    async def close(self) -> None:
        self._closed = True
        if self._tts is not None:
            with contextlib.suppress(Exception):
                await self._tts.close()

    # -- configuration --------------------------------------------------- #

    def _load(self) -> dict[str, Any]:
        config = json.loads(json.dumps(DEFAULT_VOICE_CONFIG))
        try:
            raw = json.loads(self._config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw = {}
        if isinstance(raw, dict):
            _merge(config, raw)
        return config

    def _save(self) -> None:
        self._config_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._config_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self._config_path)

    @property
    def config(self) -> dict[str, Any]:
        return self._config

    @property
    def enabled(self) -> bool:
        return bool(self._config.get("enabled")) and self._available

    def set_enabled(self, enabled: bool) -> None:
        self._config["enabled"] = bool(enabled)
        self._save()

    def update(self, patch: dict[str, Any]) -> None:
        """Merge a partial config from the page; only known shapes are accepted."""
        if "enabled" in patch:
            self._config["enabled"] = bool(patch["enabled"])
        if isinstance(patch.get("seats"), dict):
            for seat, value in patch["seats"].items():
                if str(seat) in self._config["seats"] and isinstance(value, dict):
                    if value.get("speaker"):
                        self._config["seats"][str(seat)]["speaker"] = str(value["speaker"])
        if isinstance(patch.get("narrator"), dict) and patch["narrator"].get("speaker"):
            self._config["narrator"]["speaker"] = str(patch["narrator"]["speaker"])
        if isinstance(patch.get("events"), dict):
            for kind, on in patch["events"].items():
                if kind in self._config["events"]:
                    self._config["events"][kind] = bool(on)
        self._save()

    def state(self) -> dict[str, Any]:
        speakers = [
            {"name": name, "description": description}
            for name, description in sorted(self._speakers.items())
        ] or [
            {"name": persona.speaker, "description": "默认音色"}
            for persona in PERSONAS.values()
        ]
        return {
            "enabled": bool(self._config.get("enabled")),
            "available": self._available,
            "reason": self._reason,
            "current": self._current,
            "current_seat": self._current_seat,
            "speakers": speakers,
            "config": self._config,
        }

    # -- speaking -------------------------------------------------------- #

    def _tone_for(self, seat: int | None) -> str:
        if seat is None:
            return str(self._config["narrator"].get("speaker") or narrator_voice())
        entry = self._config["seats"].get(str(seat)) or {}
        return str(entry.get("speaker") or PERSONAS[seat].speaker)

    async def speak(self, kind: str, text: str, seat: int | None = None) -> bool:
        """Stream one line if voice is on and this event kind is spoken.

        Returns True when the line was actually sent to the player — the caller uses that
        to decide whether the line paced the display or a plain delay is needed.
        """
        if not self._available or not self._config.get("enabled"):
            return False
        if not self._config["events"].get(kind, False):
            return False
        clean = " ".join((text or "").split())
        if len(clean) < _MIN_CHARS:
            return False
        return await self._stream(clean, self._tone_for(seat), seat)

    async def audition(self, seat: int | None = None) -> None:
        """Preview a seat's voice even while the table is silent."""
        if not self._available:
            return
        name = PERSONAS[seat].name if seat in PERSONAS else "旁白"
        text = f"我是{name}。这是我的声音。" if seat else "我是今晚的旁白。"
        await self._stream(text, self._tone_for(seat), seat)

    async def _stream(self, text: str, tone: str, seat: int | None) -> bool:
        """Consume a batch chunk by chunk; each chunk goes straight to the player.

        Returns True when at least one audio chunk reached the player.
        """
        if self._tts is None or self._player is None:
            return False
        import time as _time

        batch = self._tts.new_batch(batch_id=f"werewolf-{_time.time_ns()}", tone=tone)
        batch.feed(text)
        batch.commit()
        await batch.start()
        self._current = text
        self._current_seat = seat
        await self._changed()
        last_end: float | None = None
        try:
            async for item in batch.items():
                audio = item.get("audio")
                if audio is None or not getattr(audio, "size", 0):
                    continue
                last_end = self._player.add(
                    audio,
                    audio_type=AudioFormat.PCM_S16LE,
                    rate=int(item.get("sample_rate") or 16000),
                    channels=int(item.get("channels") or 1),
                    stream_id=f"werewolf:{seat if seat is not None else 0}",
                    text=text,
                )
            await batch.wait_done()
            if last_end is not None:
                delay = float(last_end) - _time.time() + 0.05
                if delay > 0:
                    await asyncio.sleep(delay)
            return last_end is not None
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("werewolf: voice line failed — %s", exc)
            if self._on_error is not None:
                self._on_error(f"{type(exc).__name__}: {exc}")
        finally:
            with contextlib.suppress(Exception):
                await batch.close()
            self._current = ""
            self._current_seat = None
            await self._changed()
        return False

    async def _changed(self) -> None:
        if self._on_change is None:
            return
        result = self._on_change()
        if asyncio.iscoroutine(result):
            await result


def _merge(base: dict[str, Any], patch: dict[str, Any]) -> None:
    """Deep-merge known keys; unknown keys are ignored (the file is not a schema playground)."""
    for key, value in patch.items():
        if key == "seats" and isinstance(value, dict):
            for seat, entry in value.items():
                if isinstance(entry, dict) and seat in base["seats"]:
                    base["seats"][seat].update({k: v for k, v in entry.items() if k == "speaker"})
        elif key in ("narrator", "events") and isinstance(value, dict):
            base[key].update({k: v for k, v in value.items() if k in base[key]})
        elif key in ("enabled",):
            base[key] = bool(value)
