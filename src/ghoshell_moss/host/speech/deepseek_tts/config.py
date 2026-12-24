"""DeepSeek TTS 配置 — 原生语音合成 (WebSocket 流式 / HTTP 整段)。

官方文档: https://api-docs.deepseek.com/zh-cn/guides/tts/

DeepSeek TTS 只有两个音色 (voice_id: stella / tide), 不支持语速调节, PCM 固定
24 kHz / 16-bit / 单声道。这里的配置只声明 DeepSeek 真有的旋钮。
"""
import os

from pydantic import BaseModel, Field

from ghoshell_moss.contracts.speech import AudioFormat, TTSInfo
from ghoshell_moss.contracts.configs import ConfigType

__all__ = [
    "DEEPSEEK_VOICES",
    "DeepSeekTTSConf",
    "DeepSeekVoiceConf",
]

#: DeepSeek 提供的音色 — voice_id → (展示名, 描述)
DEEPSEEK_VOICES: dict[str, tuple[str, str]] = {
    "stella": ("海星", "女声（默认）"),
    "tide": ("暗潮", "男声"),
}


class DeepSeekVoiceConf(BaseModel):
    """一个 DeepSeek 音色."""

    voice_id: str = Field(description="DeepSeek TTS voice_id (stella / tide)")
    description: str = Field(default="", description="音色描述")


class DeepSeekTTSConf(ConfigType):
    """DeepSeek TTS 配置.

    环境变量:
        DEEPSEEK_API_KEY — DeepSeek API key (与 llm 共用)
    """

    api_key: str = Field(default="$DEEPSEEK_API_KEY", description="DeepSeek API key")
    base_url: str = Field(
        default="https://api.deepseek.com",
        description="DeepSeek API base URL (HTTP)",
    )
    ws_url: str = Field(
        default="wss://api.deepseek.com/v1/tools/tts",
        description="DeepSeek TTS WebSocket URL",
    )
    sample_rate: int = Field(default=24000, description="音频采样率 (DeepSeek PCM 固定 24 kHz)")
    filter_markdown: bool = Field(default=True, description="朗读前是否去除 Markdown 格式")
    request_timeout: float = Field(default=60.0, description="WebSocket 连接超时秒数")

    speakers: dict[str, DeepSeekVoiceConf] = Field(
        default_factory=lambda: {
            voice_id: DeepSeekVoiceConf(
                voice_id=voice_id,
                description=f"{display} — {desc}",
            )
            for voice_id, (display, desc) in DEEPSEEK_VOICES.items()
        },
        description="可用音色",
    )
    default_speaker: str = Field(default="stella", description="默认音色")

    @classmethod
    def unwrap_env(cls, value: str, default: str = "") -> str:
        if value.startswith("$"):
            return os.environ.get(value[1:], default)
        return value or default

    def resolved_api_key(self) -> str:
        return self.unwrap_env(self.api_key)

    def validate_configuration(self) -> str | None:
        """resolved 后自校验: api_key 非空 (env 缺失时 resolve 保留 $VAR 占位)."""
        if not self.resolved_api_key():
            return "DeepSeek TTS env not set: DEEPSEEK_API_KEY"
        return None

    @classmethod
    def conf_name(cls) -> str:
        return "deepseek_tts"

    def default_speaker_conf(self) -> DeepSeekVoiceConf:
        return self.speakers.get(
            self.default_speaker,
            DeepSeekVoiceConf(voice_id=self.default_speaker),
        )

    def to_tts_info(self, current_tone: str = "") -> TTSInfo:
        return TTSInfo(
            sample_rate=self.sample_rate,
            channels=1,
            audio_format=AudioFormat.PCM_S16LE.value,
            tones={key: value.description for key, value in self.speakers.items()},
            current_tone=current_tone or self.default_speaker,
        )
