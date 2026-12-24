import asyncio
from typing import Any, AsyncIterable, Callable, Iterable, Type

from ghoshell_common.helpers import generate_import_path, import_from_path
from ghoshell_container import IoCContainer, Provider, INSTANCE
from pydantic import Field

from ghoshell_moss.contracts.asr import (
    ASR,
    ASRWithCorpus,
    AudioGateFactory,
    Corpus,
    RecognitionStream,
)
from ghoshell_moss.contracts.audio import AudioChunk
from ghoshell_moss.contracts.configs import ConfigType, ConfigStore
from ghoshell_moss.contracts.logger import LoggerItf

__all__ = [
    "AudioASRProvider", "ASRManagerConfig", "ASRManager",
    "SeedASRServiceProvider", "DeepSeekASRServiceProvider",
]


class SeedASRServiceProvider(Provider[ASR]):
    """Volcengine SAUC streaming ASR (the default)."""

    def singleton(self) -> bool:
        # 非单例: ASR 实例上有每消费者的可变面 (热词/上下文 corpus、error 回调、关闭状态).
        return False

    def aliases(self) -> Iterable[Type[INSTANCE]]:
        from ghoshell_moss.host.listener.volcengine_sauc import VolcengineSaucASR
        yield VolcengineSaucASR

    def factory(self, con: IoCContainer) -> INSTANCE:
        from ghoshell_moss.host.listener.volcengine_sauc import (
            VolcengineSaucASR,
            VolcengineSaucConfig,
        )
        store = con.force_fetch(ConfigStore)
        logger = con.force_fetch(LoggerItf)
        config = store.get_or_create(VolcengineSaucConfig())
        error = config.validate_configuration()
        if error:
            raise ValueError(error)
        return VolcengineSaucASR(config=config, logger=logger)


class DeepSeekASRServiceProvider(Provider[ASR]):
    """DeepSeek whole-utterance ASR — the credential-free fallback."""

    def singleton(self) -> bool:
        return False

    def aliases(self) -> Iterable[Type[INSTANCE]]:
        from ghoshell_moss.host.listener.deepseek_asr import DeepSeekASR
        yield DeepSeekASR

    def factory(self, con: IoCContainer) -> INSTANCE:
        from ghoshell_moss.host.listener.deepseek_asr import DeepSeekASR, DeepSeekASRConf
        store = con.force_fetch(ConfigStore)
        logger = con.force_fetch(LoggerItf)
        config = store.get_or_create(DeepSeekASRConf())
        error = config.validate_configuration()
        if error:
            raise ValueError(error)
        return DeepSeekASR(config=config, logger=logger)


class ASRManagerConfig(ConfigType):
    """asr manager config — which ASR provider to use, and what to try next."""

    DefaultEnvValues = {
        "MOSS_ASR_PROVIDER": "seed_asr",
    }

    providers: dict[str, str] = Field(
        default_factory=lambda: {
            "seed_asr": generate_import_path(SeedASRServiceProvider),
            "deepseek_asr": generate_import_path(DeepSeekASRServiceProvider),
        },
    )

    use: str = Field(
        default="$MOSS_ASR_PROVIDER",
    )

    fallback: list[str] = Field(
        default_factory=lambda: ['deepseek_asr'],
    )

    @classmethod
    def conf_name(cls) -> str:
        return 'asr_manager'


class ASRManager(ASRWithCorpus):
    """Runtime-switchable ASR — the provider registry + the current instance.

    Symmetric to ``TTSManager``. It implements ``ASRWithCorpus`` so the corpus
    capability surface survives the wrapper: ``corpus()``/``set_corpus_instruction()``
    delegate when the current ASR supports corpus, and degrade to a detached corpus
    (held by the manager) when it does not.

    ``switch(alias)`` builds the new instance, swaps, then closes the old one —
    an active recognition stream belongs to the old instance and ends with it;
    the next ``listen()`` session uses the new ASR.

    Reachable at runtime from the IoC container as ``ASRManager``.
    """

    def __init__(
            self,
            *,
            con: IoCContainer,
            conf: ASRManagerConfig,
            logger: LoggerItf,
            providers: dict[str, Provider],
    ):
        self._con = con
        self._conf = conf
        self._logger = logger
        self._providers = providers
        self._current: ASR | None = None
        self._current_alias = ""
        self._lock: asyncio.Lock | None = None
        self._error_callbacks: list[Callable[[Exception], None]] = []
        self._corpus_instruction = ""
        self._detached_corpus = Corpus()
        self._select_initial()

    # ── manager surface (runtime-readable) ──

    def providers(self) -> list[str]:
        return list(self._providers)

    def current_provider(self) -> str:
        return self._current_alias

    def current(self) -> ASR:
        if self._current is None:
            raise RuntimeError("ASR is not started")
        return self._current

    async def switch(self, alias: str) -> str:
        lock = self._lock
        if lock is None:
            lock = self._lock = asyncio.Lock()
        async with lock:
            if alias == self._current_alias and self._current is not None:
                return f"asr provider already {alias}"
            new = self._build(alias)
            old, old_alias = self._current, self._current_alias
            self._current, self._current_alias = new, alias
            for callback in self._error_callbacks:
                new.on_error(callback)
            if self._corpus_instruction and isinstance(new, ASRWithCorpus):
                new.set_corpus_instruction(self._corpus_instruction)
            if old is not None:
                await old.close()
            self._logger.info("ASR switched %s -> %s", old_alias or "<none>", alias)
            return f"asr provider: {old_alias or '<none>'} -> {alias}"

    # ── ASR contract (delegated to the current instance) ──

    def get_info(self):
        return self.current().get_info()

    def configure(self, params: dict) -> None:
        self.current().configure(params)

    def on_error(self, callback: Callable[[Exception], None]) -> None:
        self._error_callbacks.append(callback)
        self.current().on_error(callback)

    def recognize(
            self,
            audio_chunks: AsyncIterable[AudioChunk],
            *,
            stream_id: str | None = None,
            gate_factory: AudioGateFactory | None = None,
    ) -> RecognitionStream:
        return self.current().recognize(
            audio_chunks, stream_id=stream_id, gate_factory=gate_factory,
        )

    async def close(self) -> None:
        if self._current is not None:
            await self._current.close()

    # ── ASRWithCorpus contract ──

    def corpus(self) -> Corpus:
        current = self.current()
        if isinstance(current, ASRWithCorpus):
            return current.corpus()
        self._detached_corpus.instruction = self._corpus_instruction
        return self._detached_corpus

    def set_corpus_instruction(self, instruction: str) -> None:
        self._corpus_instruction = instruction
        current = self.current()
        if isinstance(current, ASRWithCorpus):
            current.set_corpus_instruction(instruction)

    # ── internals ──

    def _build(self, alias: str) -> ASR:
        provider = self._providers.get(alias)
        if provider is None:
            raise LookupError(
                f"ASR provider {alias!r} not registered — available: {self.providers()}",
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
                self._logger.warning("ASR provider %s unavailable: %s", name, e)
                reasons.append(f"{name}: {e}")
                continue
            if name != self._conf.use:
                self._logger.warning(
                    "ASR falling back to %s — configured provider %s is unavailable",
                    name, self._conf.use,
                )
            self._current, self._current_alias = instance, name
            return
        raise RuntimeError(
            "ASR provider unavailable — tried: " + "; ".join(reasons or ["<none>"]),
        )


def _load_providers(
        registry: dict[str, str],
        logger: LoggerItf,
) -> dict[str, Provider]:
    providers: dict[str, Provider] = {}
    for key, import_path in registry.items():
        try:
            loaded = import_from_path(import_path)
            provider = loaded() if isinstance(loaded, type) else loaded
            if not isinstance(provider, Provider):
                logger.warning(
                    "ASR provider %s (%s) is not a Provider — skipped", key, import_path,
                )
                continue
            providers[key] = provider
        except Exception as e:
            logger.warning("ASR provider %s (%s) failed to load: %s", key, import_path, e)
    return providers


class AudioASRProvider(Provider[ASR]):
    """ASR service provider — builds the runtime-switchable ``ASRManager``.

    对称 TTSServiceProvider: 链上全部不可用时降级成 NullASR (空转消费音频, 不产 event),
    而不是抛错——耳朵缺席不该阻塞 runtime 启动.
    """

    def singleton(self) -> bool:
        return False

    def factory(self, con: IoCContainer) -> INSTANCE:
        store = con.force_fetch(ConfigStore)
        manager_conf = store.get_or_create(ASRManagerConfig())
        logger = con.force_fetch(LoggerItf)
        providers = _load_providers(manager_conf.providers, logger)
        try:
            manager = ASRManager(
                con=con, conf=manager_conf, logger=logger, providers=providers,
            )
        except RuntimeError as e:
            from ghoshell_moss.core.asr import NullASR
            logger.warning("ASR degraded to NullASR — %s", e)
            return NullASR()
        # One manager per container: re-fetching ASR or ASRManager gets the same instance.
        con.set(ASR, manager)
        con.set(ASRManager, manager)
        return manager
