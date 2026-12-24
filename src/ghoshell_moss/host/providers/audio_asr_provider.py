from typing import Iterable, Type

from ghoshell_common.helpers import generate_import_path, import_from_path
from ghoshell_container import IoCContainer, Provider, INSTANCE
from pydantic import Field

from ghoshell_moss.contracts.asr import ASR
from ghoshell_moss.contracts.configs import ConfigType, ConfigStore
from ghoshell_moss.contracts.logger import LoggerItf

__all__ = [
    "AudioASRProvider", "ASRManagerConfig",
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


class AudioASRProvider(Provider[ASR]):
    """ASR service provider — picks an ASR implementation via `use` then `fallback`.

    对称 TTSServiceProvider: 链上全部不可用时降级成 NullASR (空转消费音频, 不产 event),
    而不是抛错——耳朵缺席不该阻塞 runtime 启动.
    """

    def singleton(self) -> bool:
        return False

    def factory(self, con: IoCContainer) -> INSTANCE:
        store = con.force_fetch(ConfigStore)
        manager_conf = store.get_or_create(ASRManagerConfig())
        logger = con.force_fetch(LoggerItf)
        contract = self.contract()

        providers: dict[str, Provider] = {}
        for key, import_path in manager_conf.providers.items():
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
                logger.warning("ASR provider %s unavailable: %s", name, e)
                reasons.append(f"{name}: {e}")
                continue
            if name != manager_conf.use:
                logger.warning(
                    "ASR falling back to %s — configured provider %s is unavailable",
                    name, manager_conf.use,
                )
            for alias in provider.aliases():
                if alias is not contract:
                    con.alias(contract, alias)
            return instance

        from ghoshell_moss.core.asr import NullASR
        logger.warning("ASR degraded to NullASR — tried: %s", "; ".join(reasons or ["<none>"]))
        return NullASR()
