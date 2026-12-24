"""TTS manager — provider registry (use / fallback) and credential validation."""

import logging

import pytest
from ghoshell_container import Container

from ghoshell_moss.contracts.configs import ConfigStore, YamlConfigStore
from ghoshell_moss.contracts.logger import LoggerItf
from ghoshell_moss.contracts.workspace import LocalStorage
from ghoshell_moss.host.providers.tts_service_provider import (
    TTSManagerConfig,
    TTSServiceProvider,
)
from ghoshell_moss.host.speech.deepseek_tts import DeepSeekTTS
from ghoshell_moss.host.speech.volcengine_tts.config import VolcengineTTSConf
from ghoshell_moss.host.speech.volcengine_tts.tts import VolcengineTTS


def _make_con(tmp_path, environ):
    store = YamlConfigStore(LocalStorage(tmp_path), environ=environ)
    con = Container()
    con.set(ConfigStore, store)
    con.set(LoggerItf, logging.getLogger("test"))
    return con


def test_manager_use_defaults_to_seed_tts_v2():
    conf = TTSManagerConfig().resolve(environ={})
    assert conf.use == "seed_tts_v2"


def test_manager_use_honors_env():
    conf = TTSManagerConfig().resolve(environ={"MOSS_TTS_PROVIDER": "deepseek_tts"})
    assert conf.use == "deepseek_tts"


def test_factory_picks_configured_provider(tmp_path):
    con = _make_con(tmp_path, {"SEED_API_KEY": "seed"})
    tts = TTSServiceProvider().factory(con)
    assert isinstance(tts, VolcengineTTS)


def test_factory_falls_back_to_deepseek_without_seed_key(tmp_path):
    con = _make_con(tmp_path, {"DEEPSEEK_API_KEY": "sk-test"})
    tts = TTSServiceProvider().factory(con)
    assert isinstance(tts, DeepSeekTTS)


def test_factory_raises_when_all_providers_unavailable(tmp_path):
    con = _make_con(tmp_path, {})
    with pytest.raises(RuntimeError, match="seed_tts_v2"):
        TTSServiceProvider().factory(con)


def test_volcengine_keeps_legacy_credentials_compatible(tmp_path):
    con = _make_con(tmp_path, {
        "VOLCENGINE_STREAM_TTS_APP": "app",
        "VOLCENGINE_STREAM_TTS_ACCESS_TOKEN": "token",
    })
    tts = TTSServiceProvider().factory(con)
    assert isinstance(tts, VolcengineTTS)


def test_volcengine_rejects_missing_credentials():
    conf = VolcengineTTSConf(api_key="", app_key="", access_token="")
    assert conf.validate_configuration() is not None


def test_volcengine_accepts_resolved_api_key():
    conf = VolcengineTTSConf(api_key="seed-key")
    assert conf.validate_configuration() is None
