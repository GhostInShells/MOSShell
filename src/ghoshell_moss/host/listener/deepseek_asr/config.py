"""DeepSeek ASR 配置 — 整段音频 HTTP 识别 (无流式 partial)。

官方文档: https://api-docs.deepseek.com/zh-cn/guides/asr/

DeepSeek ASR 一次请求发送完整音频文件, 返回完整文本; 没有 partial, 也没有
语种 / 热词 / 标点等行为参数。唯一能调的是本地静音判停窗口 (切句用的),
所以 params 里只声明它。
"""
import os

from pydantic import BaseModel, Field

from ghoshell_moss.contracts import ConfigType

__all__ = ["DeepSeekASRConf", "DeepSeekASRParams"]


class DeepSeekASRParams(BaseModel):
    """DeepSeek ASR 的行为参数 — 反射给模型看 (ASR 抽象面的 params_schema)。"""

    end_window_size: int = Field(
        default=800,
        ge=300,
        le=5000,
        description="本地静音判停阈值 (ms): 连续静音达该值判定一句结束并送去识别。范围 [300, 5000], 推荐 [800, 1000]。",
    )


class DeepSeekASRConf(ConfigType):
    """DeepSeek ASR 配置.

    环境变量:
        DEEPSEEK_API_KEY — DeepSeek API key (与 llm 共用)
    """

    api_key: str = Field(default="$DEEPSEEK_API_KEY", description="DeepSeek API key")
    base_url: str = Field(default="https://api.deepseek.com", description="DeepSeek API base URL")
    sample_rate: int = Field(default=16000, description="默认采样率")
    bits: int = Field(default=16, description="位深")
    channel: int = Field(default=1, description="通道数")
    request_timeout: float = Field(default=60.0, description="单次 HTTP 识别超时 (秒)")
    max_clause_seconds: float = Field(
        default=100.0,
        gt=0,
        description="单句最长语音 (秒) — 超过即强制切句送识别; DeepSeek 单次请求上限 120s / 8MiB, 默认留余量。",
    )
    min_speech_ms: float = Field(
        default=300.0,
        ge=0,
        description="最小有效语音时长 (ms) — 候选段短于此按瞬时噪声丢弃: 不发请求、不发事件。",
    )

    params: DeepSeekASRParams = Field(
        default_factory=DeepSeekASRParams,
        description="行为参数 (模型反身性调参面)",
    )

    @classmethod
    def conf_name(cls) -> str:
        return "deepseek_asr_config"

    @classmethod
    def unwrap_env(cls, value: str, default: str = "") -> str:
        if value.startswith("$"):
            return os.environ.get(value[1:], default)
        return value or default

    def resolved_api_key(self) -> str:
        return self.unwrap_env(self.api_key)

    def validate_configuration(self) -> str | None:
        """resolved 后自校验: api_key 非空 (env 缺失时 resolve 保留 $VAR 占位)."""
        if not self.api_key or self.api_key.startswith("$"):
            return "DeepSeek ASR env not set: DEEPSEEK_API_KEY"
        return None
