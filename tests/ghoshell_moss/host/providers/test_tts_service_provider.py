"""TTS manager — provider registry (use / fallback) and credential validation."""

import logging

import pytest
from ghoshell_container import Container

from ghoshell_moss.contracts.configs import ConfigStore, YamlConfigStore
from ghoshell_moss.contracts.logger import LoggerItf
from ghoshell_moss.contracts.speech import TTS
from ghoshell_moss.contracts.workspace import LocalStorage
from ghoshell_moss.host.providers.tts_service_provider import (
    TTSManager,
    TTSManagerConfig,
    TTSServiceProvider,
    SeedTTSV2ServiceProvider,
    DeepSeekTTSServiceProvider,
    MiMoTTSServiceProvider,
)
from ghoshell_moss.host.speech.deepseek_tts import DeepSeekTTS
from ghoshell_moss.host.speech.mimo_tts.tts import MiMoTTS
from ghoshell_moss.host.speech.volcengine_tts.config import VolcengineTTSConf
from ghoshell_moss.host.speech.volcengine_tts.tts import VolcengineTTS


def _make_con(tmp_path, environ):
    store = YamlConfigStore(LocalStorage(tmp_path), environ=environ)
    con = Container()
    con.set(ConfigStore, store)
    con.set(LoggerItf, logging.getLogger("test"))
    # openbox-registered implementation providers: each binds its own class.
    con.register(
        SeedTTSV2ServiceProvider(),
        DeepSeekTTSServiceProvider(),
        MiMoTTSServiceProvider(),
    )
    return con


def test_each_provider_contracts_its_own_implementation_class():
    assert SeedTTSV2ServiceProvider().contract() is VolcengineTTS
    assert DeepSeekTTSServiceProvider().contract() is DeepSeekTTS
    assert MiMoTTSServiceProvider().contract() is MiMoTTS


def test_registration_builds_nothing(tmp_path):
    """Registering the providers must not construct implementations or read config."""
    con = _make_con(tmp_path, {})
    assert con.bound(VolcengineTTS)
    assert not con.bound(TTS)  # the manager has not been fetched


def test_manager_config_maps_aliases_to_implementation_classes():
    from ghoshell_common.helpers import import_from_path

    conf = TTSManagerConfig()
    assert import_from_path(conf.providers["seed_tts_v2"]) is VolcengineTTS
    assert import_from_path(conf.providers["deepseek_tts"]) is DeepSeekTTS
    assert import_from_path(conf.providers["mimo_tts"]) is MiMoTTS


def test_manager_use_defaults_to_seed_tts_v2():
    conf = TTSManagerConfig().resolve(environ={})
    assert conf.use == "seed_tts_v2"


def test_manager_use_honors_env():
    conf = TTSManagerConfig().resolve(environ={"MOSS_TTS_PROVIDER": "deepseek_tts"})
    assert conf.use == "deepseek_tts"


def test_factory_picks_configured_provider(tmp_path):
    con = _make_con(tmp_path, {"SEED_API_KEY": "seed"})
    tts = TTSServiceProvider().factory(con)
    assert isinstance(tts, TTSManager)
    assert isinstance(tts.current(), VolcengineTTS)


def test_factory_falls_back_to_deepseek_without_seed_key(tmp_path):
    con = _make_con(tmp_path, {"DEEPSEEK_API_KEY": "sk-test"})
    tts = TTSServiceProvider().factory(con)
    assert isinstance(tts.current(), DeepSeekTTS)
    assert tts.current_provider() == "deepseek_tts"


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
    assert isinstance(tts.current(), VolcengineTTS)


@pytest.mark.asyncio
async def test_manager_switches_provider_at_runtime(tmp_path):
    con = _make_con(tmp_path, {"SEED_API_KEY": "seed", "DEEPSEEK_API_KEY": "sk-test"})
    manager = TTSServiceProvider().factory(con)
    assert manager.current_provider() == "seed_tts_v2"
    result = await manager.switch("deepseek_tts")
    assert "deepseek_tts" in result
    assert manager.current_provider() == "deepseek_tts"
    assert isinstance(manager.current(), DeepSeekTTS)


@pytest.mark.asyncio
async def test_manager_switch_to_unknown_alias_keeps_current(tmp_path):
    con = _make_con(tmp_path, {"DEEPSEEK_API_KEY": "sk-test"})
    manager = TTSServiceProvider().factory(con)
    with pytest.raises(LookupError, match="nope"):
        await manager.switch("nope")
    assert manager.current_provider() == "deepseek_tts"


@pytest.mark.asyncio
async def test_manager_switch_failure_keeps_current(tmp_path):
    con = _make_con(tmp_path, {"DEEPSEEK_API_KEY": "sk-test"})
    manager = TTSServiceProvider().factory(con)
    with pytest.raises(Exception):
        await manager.switch("seed_tts_v2")
    assert manager.current_provider() == "deepseek_tts"


def test_manager_is_reachable_from_container(tmp_path):
    con = _make_con(tmp_path, {"DEEPSEEK_API_KEY": "sk-test"})
    manager = TTSServiceProvider().factory(con)
    assert con.force_fetch(TTSManager) is manager
    assert con.force_fetch(TTS) is manager


def test_volcengine_rejects_missing_credentials():
    conf = VolcengineTTSConf(api_key="", app_key="", access_token="")
    assert conf.validate_configuration() is not None


def test_volcengine_accepts_resolved_api_key():
    conf = VolcengineTTSConf(api_key="seed-key")
    assert conf.validate_configuration() is None
