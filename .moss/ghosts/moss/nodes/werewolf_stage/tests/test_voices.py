"""Voice configuration: defaults, merge, persistence, and the no-TTS degradation."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from stage.voices import VoiceDirector


class Matrix:
    """The director must not touch the container until start()."""


def test_defaults_cover_nine_seats_and_degrade_without_tts(tmp_path: Path) -> None:
    director = VoiceDirector(Matrix(), tmp_path / "voices.json")
    assert len(director.config["seats"]) == 9
    assert director.state()["available"] is False
    assert asyncio.run(director.speak("speech", "你好")) is False


def test_file_overrides_known_seats_only(tmp_path: Path) -> None:
    path = tmp_path / "voices.json"
    path.write_text(
        json.dumps(
            {
                "enabled": True,
                "seats": {"1": {"speaker": "测试音色"}, "99": {"speaker": "不存在"}},
                "events": {"speech": False},
            }
        ),
        encoding="utf-8",
    )
    director = VoiceDirector(Matrix(), path)
    assert director.config["enabled"] is True
    assert director.config["seats"]["1"]["speaker"] == "测试音色"
    assert "99" not in director.config["seats"]
    assert director.config["events"]["speech"] is False


def test_update_persists_and_ignores_unknown_keys(tmp_path: Path) -> None:
    path = tmp_path / "voices.json"
    director = VoiceDirector(Matrix(), path)
    director.update(
        {
            "seats": {"9": {"speaker": "新音色"}},
            "narrator": {"speaker": "旁白音色"},
            "events": {"vote": False},
            "unknown": "ignored",
        }
    )
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["seats"]["9"]["speaker"] == "新音色"
    assert raw["narrator"]["speaker"] == "旁白音色"
    assert raw["events"]["vote"] is False
    assert "unknown" not in raw
