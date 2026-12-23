from typing import Literal
from ghoshell_moss.contracts.speech import TTS
from ghoshell_moss.contracts.logger import LoggerItf
from ghoshell_moss.contracts.configs import ConfigType, ConfigStore
from ghoshell_moss.host.speech.volcengine_tts.config import VolcengineTTSConf
from ghoshell_moss.host.speech.mimo_tts.config import MiMoTTSConf
from ghoshell_moss.host.speech.deepseek_tts.config import DeepSeekTTSConf
from ghoshell_container import IoCContainer, Provider, INSTANCE
from pydantic import Field

__all__ = ['TTSServiceProvider', 'TTSManagerConfig']


class TTSManagerConfig(ConfigType):
    """
    tts manager config
    """
    use: Literal['volcengine_stream_tts_model', 'mimo_tts', 'deepseek_tts'] = Field(
        default='volcengine_stream_tts_model',
        description='which driver to use',
    )

    volcengine_stream_tts_model_config: VolcengineTTSConf = Field(
        default_factory=VolcengineTTSConf,
        description="volc engine tts config"
    )

    mimo_tts_config: MiMoTTSConf = Field(
        default_factory=MiMoTTSConf,
        description="mi mo tts config"
    )

    deepseek_tts_config: DeepSeekTTSConf = Field(
        default_factory=DeepSeekTTSConf,
        description="deepseek tts config (native fallback when volcengine key is absent)"
    )

    @classmethod
    def conf_name(cls) -> str:
        return 'tts_factory'

    def validate_configuration(self) -> None:
        """resolved 后自校验: 至少一条可用凭据 (env 缺失时 resolve 保留 $VAR 占位)."""
        if self.use == 'deepseek_tts':
            self.deepseek_tts_config.validate_configuration()
            return
        if self.use != 'volcengine_stream_tts_model':
            return
        conf = self.volcengine_stream_tts_model_config

        def usable(value: str) -> bool:
            return bool(value) and not value.startswith("$")

        # 与 gen_header 选路一致: 优先新控制台 api_key; 缺则要求旧版 app_key+access_token 成对.
        if usable(conf.api_key):
            return
        legacy_missing = [
            name for name, value in (
                ("app_key", conf.app_key),
                ("access_token", conf.access_token),
            ) if not usable(value)
        ]
        if legacy_missing:
            raise ValueError(
                f"Volcengine TTS env not set: SEED_API_KEY "
                f"(legacy missing: {', '.join(legacy_missing)})"
            )

    def deepseek_usable(self) -> bool:
        try:
            self.deepseek_tts_config.validate_configuration()
        except ValueError:
            return False
        return True

    def resolve_driver(self) -> str:
        """决定实际 driver — volcengine 凭据不可用但 DeepSeek key 可用时降级到 deepseek_tts.

        返回选中的 driver 名 (可能不同于 ``self.use``). 两边都不可用时原样抛出校验异常.
        """
        try:
            self.validate_configuration()
        except ValueError:
            if self.use == 'volcengine_stream_tts_model' and self.deepseek_usable():
                return 'deepseek_tts'
            raise
        return self.use


class TTSServiceProvider(Provider[TTS]):
    """tts service provider"""

    def singleton(self) -> bool:
        return False

    def factory(self, con: IoCContainer) -> INSTANCE:
        store = con.force_fetch(ConfigStore)
        manager_conf = store.get_or_create(TTSManagerConfig())
        driver = manager_conf.resolve_driver()
        if driver != manager_conf.use:
            logger = con.force_fetch(LoggerItf)
            logger.warning(
                "TTS falling back to DeepSeek (driver=%s) — configured driver %s is unavailable",
                driver, manager_conf.use,
            )

        if driver == 'volcengine_stream_tts_model':
            return self._factory_volcengine_stream_tts_model(
                con,
                manager_conf.volcengine_stream_tts_model_config,
            )
        elif driver == 'mimo_tts':
            return self._factory_mimo_tts(
                con,
                manager_conf.mimo_tts_config,
            )
        elif driver == 'deepseek_tts':
            return self._factory_deepseek_tts(
                con,
                manager_conf.deepseek_tts_config,
            )
        else:
            raise NotImplementedError(f"{driver} not implemented")

    def _factory_volcengine_stream_tts_model(
            self,
            con: IoCContainer,
            conf: VolcengineTTSConf,
    ) -> TTS:
        from ghoshell_moss.host.speech.volcengine_tts.tts import VolcengineTTS
        logger = con.force_fetch(LoggerItf)
        return VolcengineTTS(
            conf=conf,
            logger=logger,
        )

    def _factory_mimo_tts(
            self,
            con: IoCContainer,
            conf: MiMoTTSConf,
    ) -> TTS:
        from ghoshell_moss.host.speech.mimo_tts.tts import MiMoTTS
        logger = con.force_fetch(LoggerItf)
        return MiMoTTS(
            conf=conf,
            logger=logger,
        )

    def _factory_deepseek_tts(
            self,
            con: IoCContainer,
            conf: DeepSeekTTSConf,
    ) -> TTS:
        from ghoshell_moss.host.speech.deepseek_tts.tts import DeepSeekTTS
        logger = con.force_fetch(LoggerItf)
        return DeepSeekTTS(
            conf=conf,
            logger=logger,
        )
