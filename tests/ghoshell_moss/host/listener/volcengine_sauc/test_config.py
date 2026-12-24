"""VolcengineSaucConfig.validate_configuration — 缺 api_key 时返回错误串 (listener 降级触发点)."""

from ghoshell_moss.host.listener.volcengine_sauc import VolcengineSaucConfig


def test_validate_reports_missing_api_key():
    conf = VolcengineSaucConfig()
    assert conf.validate_configuration() is not None


def test_validate_passes_on_resolved_api_key(monkeypatch):
    monkeypatch.setenv("SEED_API_KEY", "key")
    conf = VolcengineSaucConfig().resolve()
    assert conf.validate_configuration() is None
