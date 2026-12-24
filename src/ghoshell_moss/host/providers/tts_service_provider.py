from typing import Iterable, Type

from ghoshell_common.helpers import generate_import_path, import_from_path
from ghoshell_container import IoCContainer, Provider, INSTANCE
from pydantic import Field

from ghoshell_moss.contracts.configs import ConfigType, ConfigStore
from ghoshell_moss.contracts.logger import LoggerItf
from ghoshell_moss.contracts.speech import TTS

__all__ = [
    'TTSServiceProvider', 'TTSManagerConfig',
    'SeedTTSV2ServiceProvider', 'DeepSeekTTSServiceProvider', 'MiMoTTSServiceProvider',
]


class SeedTTSV2ServiceProvider(Provider[TTS]):
    """Volcengine seed-tts-2.0 provider (the default)."""

    def singleton(self) -> bool:
        # TTS carries mutable per-consumer state (current tone / voice), same as ASR.
        return False

    def aliases(self) -> Iterable[Type[INSTANCE]]:
        from ghoshell_moss.host.speech.volcengine_tts.tts import VolcengineTTS
        yield VolcengineTTS

    def factory(self, con: IoCContainer) -> INSTANCE:
        from ghoshell_moss.host.speech.volcengine_tts.config import VolcengineTTSConf
        from ghoshell_moss.host.speech.volcengine_tts.tts import VolcengineTTS
        store = con.force_fetch(ConfigStore)
        logger = con.force_fetch(LoggerItf)
        conf = store.get_or_create(VolcengineTTSConf())
        error = conf.validate_configuration()
        if error:
            raise ValueError(error)
        return VolcengineTTS(conf=conf, logger=logger)


class DeepSeekTTSServiceProvider(Provider[TTS]):
    """DeepSeek native TTS — the credential-free fallback (needs only DEEPSEEK_API_KEY)."""

    def singleton(self) -> bool:
        return False

    def aliases(self) -> Iterable[Type[INSTANCE]]:
        from ghoshell_moss.host.speech.deepseek_tts.tts import DeepSeekTTS
        yield DeepSeekTTS

    def factory(self, con: IoCContainer) -> INSTANCE:
        from ghoshell_moss.host.speech.deepseek_tts.config import DeepSeekTTSConf
        from ghoshell_moss.host.speech.deepseek_tts.tts import DeepSeekTTS
        store = con.force_fetch(ConfigStore)
        logger = con.force_fetch(LoggerItf)
        conf = store.get_or_create(DeepSeekTTSConf())
        error = conf.validate_configuration()
        if error:
            raise ValueError(error)
        return DeepSeekTTS(conf=conf, logger=logger)


class MiMoTTSServiceProvider(Provider[TTS]):

    def singleton(self) -> bool:
        return False

    def aliases(self) -> Iterable[Type[INSTANCE]]:
        from ghoshell_moss.host.speech.mimo_tts.tts import MiMoTTS
        yield MiMoTTS

    def factory(self, con: IoCContainer) -> INSTANCE:
        from ghoshell_moss.host.speech.mimo_tts.tts import MiMoTTS
        from ghoshell_moss.host.speech.mimo_tts.config import MiMoTTSConf
        store = con.force_fetch(ConfigStore)
        logger = con.force_fetch(LoggerItf)
        conf = store.get_or_create(MiMoTTSConf())
        error = conf.validate_configuration()
        if error:
            raise ValueError(error)
        return MiMoTTS(
            conf=conf,
            logger=logger,
        )


class TTSManagerConfig(ConfigType):
    """
    tts manager config
    """

    DefaultEnvValues = {
        "MOSS_TTS_PROVIDER": "seed_tts_v2",
    }

    providers: dict[str, str] = Field(
        default_factory=lambda: {
            "seed_tts_v2": generate_import_path(SeedTTSV2ServiceProvider),
            "deepseek_tts": generate_import_path(DeepSeekTTSServiceProvider),
            "mimo_tts": generate_import_path(MiMoTTSServiceProvider),
        },
    )

    use: str = Field(
        default="$MOSS_TTS_PROVIDER",
    )

    fallback: list[str] = Field(
        default_factory=lambda: ['deepseek_tts', 'mimo_tts'],
    )

    @classmethod
    def conf_name(cls) -> str:
        return 'tts_manager'


class TTSServiceProvider(Provider[TTS]):
    """tts service provider — picks a TTS implementation via `use` then `fallback`."""

    def singleton(self) -> bool:
        return False

    def factory(self, con: IoCContainer) -> INSTANCE:
        store = con.force_fetch(ConfigStore)
        manager_conf = store.get_or_create(TTSManagerConfig())
        logger = con.force_fetch(LoggerItf)
        contract = self.contract()

        providers: dict[str, Provider] = {}
        for key, import_path in manager_conf.providers.items():
            try:
                loaded = import_from_path(import_path)
                # import paths usually point at a Provider class; accept an instance too.
                provider = loaded() if isinstance(loaded, type) else loaded
                if not isinstance(provider, Provider):
                    logger.warning(
                        "TTS provider %s (%s) is not a Provider — skipped", key, import_path,
                    )
                    continue
                providers[key] = provider
            except Exception as e:
                logger.warning("TTS provider %s (%s) failed to load: %s", key, import_path, e)

        candidates = [manager_conf.use]
        for name in manager_conf.fallback:
            if name not in candidates:
                candidates.append(name)

        reasons: list[str] = []
        for name in candidates:
            provider = providers.get(name)
            if provider is None:
                reasons.append(f"{name}: not registered")
                continue
            try:
                instance = provider.factory(con)
            except Exception as e:
                logger.warning("TTS provider %s unavailable: %s", name, e)
                reasons.append(f"{name}: {e}")
                continue
            if name != manager_conf.use:
                logger.warning(
                    "TTS falling back to %s — configured provider %s is unavailable",
                    name, manager_conf.use,
                )
            for alias in provider.aliases():
                if alias is not contract:
                    con.alias(contract, alias)
            return instance

        raise RuntimeError(
            "TTS provider unavailable — tried: " + "; ".join(reasons or ["<none>"]),
        )
