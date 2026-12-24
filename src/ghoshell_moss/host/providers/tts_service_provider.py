import asyncio
from typing import Any, Iterable, Type

from ghoshell_common.helpers import generate_import_path, import_from_path
from ghoshell_container import IoCContainer, Provider, INSTANCE
from pydantic import Field

from ghoshell_moss.contracts.configs import ConfigType, ConfigStore
from ghoshell_moss.contracts.logger import LoggerItf
from ghoshell_moss.contracts.speech import TTS, TTSAudioCallback, TTSBatch, TTSInfo

__all__ = [
    'TTSServiceProvider', 'TTSManagerConfig', 'TTSManager',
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


class TTSManager(TTS):
    """Runtime-switchable TTS — the provider registry + the current instance.

    The speech side holds this object as its TTS, so a `switch(alias)` is
    transparent to it: build the target provider, start it, clear/close the old
    one (in-flight batches are cut), swap. Reachable at runtime from the IoC
    container as ``TTSManager`` (``con.force_fetch(TTSManager)``), which is how
    `exec` inspects providers()/current_provider() or switches without a
    command on any channel.
    """

    def __init__(
            self,
            *,
            con: IoCContainer,
            conf: TTSManagerConfig,
            logger: LoggerItf,
            providers: dict[str, Provider],
    ):
        self._con = con
        self._conf = conf
        self._logger = logger
        self._providers = providers
        self._current: TTS | None = None
        self._current_alias = ""
        self._lock: asyncio.Lock | None = None
        self._select_initial()

    # ── manager surface (runtime-readable) ──

    def providers(self) -> list[str]:
        """Registered provider aliases, in config order."""
        return list(self._providers)

    def current_provider(self) -> str:
        return self._current_alias

    def current(self) -> TTS:
        if self._current is None:
            raise RuntimeError("TTS is not started")
        return self._current

    async def switch(self, alias: str) -> str:
        """Switch the live TTS to one registered provider alias.

        The new instance is built and started first; a failure keeps the old one
        talking. The old instance is then cleared and closed — in-flight speech is
        cut. Returns a one-line description of the change.
        """
        lock = self._lock
        if lock is None:
            lock = self._lock = asyncio.Lock()
        async with lock:
            if alias == self._current_alias and self._current is not None:
                return f"tts provider already {alias}"
            new = self._build(alias)
            await new.start()
            old, old_alias = self._current, self._current_alias
            self._current, self._current_alias = new, alias
            if old is not None:
                try:
                    await old.clear()
                finally:
                    await old.close()
            self._logger.info("TTS switched %s -> %s", old_alias or "<none>", alias)
            return f"tts provider: {old_alias or '<none>'} -> {alias}"

    # ── TTS contract (delegated to the current instance) ──

    def new_batch(
            self,
            batch_id: str = "",
            *,
            callback: TTSAudioCallback | None = None,
            tone: str | None = None,
            voice: dict | None = None,
    ) -> TTSBatch:
        return self.current().new_batch(
            batch_id, callback=callback, tone=tone, voice=voice,
        )

    async def clear(self) -> None:
        if self._current is not None:
            await self._current.clear()

    def get_info(self) -> TTSInfo:
        return self.current().get_info()

    def use_tone(self, config_key: str) -> None:
        self.current().use_tone(config_key)

    def current_tone(self) -> str:
        return self.current().current_tone()

    def set_voice(self, config: dict[str, Any]) -> None:
        self.current().set_voice(config)

    def get_voice(self) -> dict[str, Any]:
        return self.current().get_voice()

    async def start(self) -> None:
        if self._current is not None:
            await self._current.start()

    async def close(self) -> None:
        if self._current is not None:
            await self._current.close()

    # ── internals ──

    def _build(self, alias: str) -> TTS:
        provider = self._providers.get(alias)
        if provider is None:
            raise LookupError(
                f"TTS provider {alias!r} not registered — available: {self.providers()}",
            )
        return provider.factory(self._con)

    def _select_initial(self) -> None:
        candidates = [self._conf.use]
        for name in self._conf.fallback:
            if name not in candidates:
                candidates.append(name)
        reasons: list[str] = []
        for name in candidates:
            provider = self._providers.get(name)
            if provider is None:
                reasons.append(f"{name}: not registered")
                continue
            try:
                instance = provider.factory(self._con)
            except Exception as e:
                self._logger.warning("TTS provider %s unavailable: %s", name, e)
                reasons.append(f"{name}: {e}")
                continue
            if name != self._conf.use:
                self._logger.warning(
                    "TTS falling back to %s — configured provider %s is unavailable",
                    name, self._conf.use,
                )
            self._current, self._current_alias = instance, name
            return
        raise RuntimeError(
            "TTS provider unavailable — tried: " + "; ".join(reasons or ["<none>"]),
        )


def _load_providers(
        registry: dict[str, str],
        logger: LoggerItf,
        kind: str,
) -> dict[str, Provider]:
    providers: dict[str, Provider] = {}
    for key, import_path in registry.items():
        try:
            loaded = import_from_path(import_path)
            # import paths usually point at a Provider class; accept an instance too.
            provider = loaded() if isinstance(loaded, type) else loaded
            if not isinstance(provider, Provider):
                logger.warning(
                    "%s provider %s (%s) is not a Provider — skipped", kind, key, import_path,
                )
                continue
            providers[key] = provider
        except Exception as e:
            logger.warning("%s provider %s (%s) failed to load: %s", kind, key, import_path, e)
    return providers


class TTSServiceProvider(Provider[TTS]):
    """tts service provider — builds the runtime-switchable ``TTSManager``."""

    def singleton(self) -> bool:
        return False

    def factory(self, con: IoCContainer) -> INSTANCE:
        store = con.force_fetch(ConfigStore)
        manager_conf = store.get_or_create(TTSManagerConfig())
        logger = con.force_fetch(LoggerItf)
        providers = _load_providers(manager_conf.providers, logger, "TTS")
        manager = TTSManager(
            con=con, conf=manager_conf, logger=logger, providers=providers,
        )
        # One manager per container: re-fetching TTS or TTSManager gets the same instance.
        con.set(TTS, manager)
        con.set(TTSManager, manager)
        return manager
