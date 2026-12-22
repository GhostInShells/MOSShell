"""Tests for MCP Hub Channel — 重新对齐后的 hub 契约。

MCPHub 是本源对象，build_mcp_hub_channel 投影成 channel。测试覆盖：
公开方法契约、config 增删（只写不连）、open/close 生命周期、子 channel 的
schema notice 与 call/acall 阻塞语义、虚拟子 channel 对齐，以及真实 stdio
MCP server 的端到端集成。
"""

import sys
import tempfile
from os.path import dirname, join
from pathlib import Path

import pytest
from mcp import types as mcp_types

from ghoshell_moss.channels.mcp_channel import (
    MCPHub,
    MCPServerSession,
    _new_server_channel,
    _reconcile_children,
    build_mcp_hub_channel,
    build_mcp_node_channel,
    mcp_result_to_observe,
    render_input_schema,
    render_tools_notice,
    render_tools_schema,
)
from ghoshell_moss.contracts.configs import YamlConfigStore
from ghoshell_moss.contracts.workspace import LocalStorage
from ghoshell_moss.core.blueprint.channel_builder import new_channel
from ghoshell_moss.core.concepts.command import Observe
from ghoshell_moss.mcp.config import MCPHubConfig, MCPServerConfig

_HELPER_PATH = join(dirname(dirname(__file__)), "bridges", "mcp_channel", "helper", "mcp_server_demo.py")


def _new_config_store():
    return YamlConfigStore(LocalStorage(Path(tempfile.mkdtemp())))


def _hub(**kwargs) -> MCPHub:
    return MCPHub(config_store=_new_config_store(), name="mcp", **kwargs)


def _stdio_demo_config() -> MCPServerConfig:
    return MCPServerConfig(
        name="demo",
        transport="stdio",
        command=sys.executable,
        args=[_HELPER_PATH],
    )


class _FakeMatrix:
    """只暴露 build_mcp_hub_channel 用到的 ``configs`` 面。"""

    def __init__(self, store):
        self.configs = store


# ---------------------------------------------------------------------------
# 纯函数
# ---------------------------------------------------------------------------

class TestRenderInputSchema:
    def test_renders_params(self):
        schema = {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "the text"},
                "n": {"type": "integer"},
            },
            "required": ["text"],
        }
        out = render_input_schema(schema)
        assert "`text`" in out
        assert "required" in out
        assert "`n`" in out

    def test_empty_schema(self):
        assert render_input_schema({}) == ""
        assert render_input_schema({"type": "object", "properties": {}}) == ""


class TestRenderToolsNotice:
    def test_disconnected(self):
        session = MCPServerSession(config=MCPServerConfig(name="demo", command="python"))
        assert "disconnected" in render_tools_notice(session)

    def test_connected_renders_schema(self):
        session = MCPServerSession(config=MCPServerConfig(name="demo", command="python"))
        session.state = "connected"
        session.tools = [
            mcp_types.Tool(
                name="add",
                description="add two numbers",
                input_schema={"type": "object", "properties": {"x": {"type": "integer"}}},
            ),
        ]
        out = render_tools_notice(session)
        assert "add(" in out
        assert "`x`" in out


class TestResultToObserve:
    def test_text_content(self):
        result = mcp_types.CallToolResult(
            content=[mcp_types.TextContent(type="text", text="hello world")],
            is_error=False,
        )
        obs = mcp_result_to_observe(result, server="s", tool="t")
        assert isinstance(obs, Observe)
        assert len(obs.messages) == 1

    def test_error_result(self):
        result = mcp_types.CallToolResult(
            content=[mcp_types.TextContent(type="text", text="boom")],
            is_error=True,
        )
        obs = mcp_result_to_observe(result, server="s", tool="t")
        assert isinstance(obs, Observe)
        assert "error" in obs.messages[0].to_content_string()


# ---------------------------------------------------------------------------
# MCPHub 公开方法契约
# ---------------------------------------------------------------------------

class TestMCPHub:
    @pytest.mark.asyncio
    async def test_open_invalid_name(self):
        result = await _hub().open("bad-name")
        assert "invalid server name" in result

    @pytest.mark.asyncio
    async def test_open_missing_config(self):
        result = await _hub().open("nope")
        assert "not found in config" in result

    @pytest.mark.asyncio
    async def test_add_server_writes_config_only(self):
        hub = _hub(allow_config_edit=True)
        result = await hub.add_server(
            '{"name": "demo", "transport": "stdio", "command": "python", "connect": true}'
        )
        assert "config added" in result
        # 只写配置、不连接
        assert hub.sessions() == {}
        listing = await hub.list_servers()
        assert "demo" in listing
        assert "not open" in listing

    @pytest.mark.asyncio
    async def test_remove_server_removes_config(self):
        hub = _hub(allow_config_edit=True)
        await hub.add_server('{"name": "demo", "transport": "stdio", "command": "python"}')
        result = await hub.remove_server("demo")
        assert "removed" in result
        assert "No MCP servers configured." in await hub.list_servers()

    @pytest.mark.asyncio
    async def test_authorize_is_pass_through(self):
        assert await _hub().authorize("open", "x") is None

    @pytest.mark.asyncio
    async def test_open_connect_failure_is_recorded(self):
        store = _new_config_store()
        store.save(MCPHubConfig(servers={
            "demo": MCPServerConfig(name="demo", transport="stdio", command="definitely-not-a-command"),
        }))
        hub = MCPHub(config_store=store)
        result = await hub.open("demo")
        assert "error" in result
        assert "demo" in hub.sessions()
        # close 保留 config，只断开
        close_result = await hub.close("demo")
        assert "closed" in close_result
        assert "demo" not in hub.sessions()
        # config 仍在，可再次 open
        assert "demo" in hub._load_config().servers


# ---------------------------------------------------------------------------
# server 子 channel 契约
# ---------------------------------------------------------------------------

class TestServerChannel:
    def test_name_and_notice(self):
        session = MCPServerSession(config=MCPServerConfig(name="demo", command="python"))
        session.state = "connected"
        session.tools = [
            mcp_types.Tool(name="add", description="add", input_schema={"type": "object"}),
        ]
        chan = _new_server_channel(session)
        assert chan.name() == "demo"

    def test_call_blocking_acall_nonblocking(self):
        session = MCPServerSession(config=MCPServerConfig(name="demo", command="python"))
        chan = _new_server_channel(session)
        assert chan.build.get_own_command("call").meta().blocking is True
        assert chan.build.get_own_command("acall").meta().blocking is False

    def test_no_config_commands(self):
        session = MCPServerSession(config=MCPServerConfig(name="demo", command="python"))
        chan = _new_server_channel(session)
        assert set(chan.build.own_commands()) == {"call", "acall"}


# ---------------------------------------------------------------------------
# 虚拟子 channel 对齐
# ---------------------------------------------------------------------------

class TestReconcileChildren:
    def test_add_and_remove_virtual_child(self):
        hub = _hub()
        session = MCPServerSession(config=MCPServerConfig(name="demo", command="python"))
        session.state = "connected"
        hub._sessions["demo"] = session

        chan = new_channel(name="mcp")
        _reconcile_children(hub, chan)
        children = chan.virtual_children()
        assert "demo" in children
        assert children["demo"].name() == "demo"

        # 关掉后子 channel 被移除
        hub._sessions.pop("demo")
        _reconcile_children(hub, chan)
        assert chan.virtual_children() == {}


# ---------------------------------------------------------------------------
# build_mcp_hub_channel 命令面
# ---------------------------------------------------------------------------

class TestBuildChannel:
    def test_commands_without_config_edit(self):
        chan = build_mcp_hub_channel(_FakeMatrix(_new_config_store()))
        commands = set(chan.build.own_commands())
        assert {"list", "open", "close"} <= commands
        assert "add" not in commands
        assert "remove" not in commands

    def test_commands_with_config_edit(self):
        chan = build_mcp_hub_channel(_FakeMatrix(_new_config_store()), allow_config_edit=True)
        commands = set(chan.build.own_commands())
        assert {"list", "open", "close", "add", "remove"} <= commands


# ---------------------------------------------------------------------------
# 集成 — 真实 stdio MCP server
# ---------------------------------------------------------------------------

class TestIntegration:
    @pytest.mark.asyncio
    async def test_open_connect_call_close(self):
        store = _new_config_store()
        store.save(MCPHubConfig(servers={"demo": _stdio_demo_config()}))
        hub = MCPHub(config_store=store)

        result = await hub.open("demo")
        assert "connected" in result

        session = hub.sessions()["demo"]
        assert session.state == "connected"
        assert {t.name for t in session.tools} >= {"add", "foo"}

        obs = await session.call_tool("add", {"x": 1, "y": 2})
        assert isinstance(obs, Observe)
        assert "3" in obs.messages[0].to_content_string()

        # 子 channel notice 反映 schema
        notice = render_tools_notice(session)
        assert "add(" in notice

        close_result = await hub.close("demo")
        assert "closed" in close_result
        assert "demo" not in hub.sessions()


# ---------------------------------------------------------------------------
# mcp node channel — what `moss mcp connect` exposes on the mesh
# ---------------------------------------------------------------------------

def _connected_demo_session() -> MCPServerSession:
    session = MCPServerSession(config=MCPServerConfig(name="demo", command="python"))
    session.state = "connected"
    session.tools = [
        mcp_types.Tool(
            name="add",
            description="add two numbers",
            input_schema={
                "type": "object",
                "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
                "required": ["x", "y"],
            },
        ),
    ]
    return session


def _task_notice(task_id: str = "t1", status: str = "working") -> mcp_types.TaskStatusNotificationParams:
    return mcp_types.TaskStatusNotificationParams(
        taskId=task_id, status=status, createdAt="now", lastUpdatedAt="now", ttl=60,
    )


class TestNodeChannel:
    def test_one_call_command_plus_task_commands(self):
        chan = build_mcp_node_channel(_connected_demo_session(), name="demo")
        assert set(chan.build.own_commands()) == {
            "call", "task_list", "task_read", "read_task_notifications",
        }

    def test_read_notifications_is_available_only_after_first_notification(self):
        session = _connected_demo_session()
        chan = build_mcp_node_channel(session, name="demo")
        cmd = chan.build.get_own_command("read_task_notifications")
        assert cmd is not None
        assert not session.has_task_notifications
        session.record_task_notification(_task_notice())
        assert session.has_task_notifications

    def test_task_notifications_unread_count_and_read(self):
        session = _connected_demo_session()
        session.record_task_notification(_task_notice("t1", "working"))
        session.record_task_notification(_task_notice("t2", "completed"))
        assert session.unread_task_notifications == 2

        first = session.read_task_notifications(unread_only=True, limit=1)
        assert [n.task_id for n in first] == ["t1"]
        assert session.unread_task_notifications == 1

        # unread_only=False peeks without marking read
        assert len(session.read_task_notifications(unread_only=False, limit=5)) == 2
        assert session.unread_task_notifications == 1

        rest = session.read_task_notifications(unread_only=True, limit=10)
        assert [n.task_id for n in rest] == ["t2"]
        assert session.unread_task_notifications == 0

    @pytest.mark.asyncio
    async def test_named_notice_shows_unread_count_and_disappears_when_read(self):
        session = _connected_demo_session()
        chan = build_mcp_node_channel(session, name="demo")
        async with chan.bootstrap() as runtime:
            assert runtime.self_meta().named_notices.get("task_notifications") is None
            session.record_task_notification(_task_notice("t1", "working"))
            await runtime.refresh_metas()
            assert "1 unread" in (runtime.self_meta().named_notices.get("task_notifications") or "")
            session.read_task_notifications(unread_only=True)
            await runtime.refresh_metas()
            assert runtime.self_meta().named_notices.get("task_notifications") is None

    def test_schema_rides_the_instruction(self):
        session = _connected_demo_session()
        assert "add" in render_tools_schema(session)
        assert "inputSchema" in render_tools_schema(session)

    @pytest.mark.asyncio
    async def test_facade_carries_tool_json_schema(self):
        chan = build_mcp_node_channel(_connected_demo_session(), name="demo")
        async with chan.bootstrap() as runtime:
            meta = runtime.self_meta()
            assert "inputSchema" in meta.instruction
            assert "\"add\"" in meta.instruction
            assert "demo" in meta.notice

    @pytest.mark.asyncio
    async def test_call_with_real_demo_server(self):
        session = MCPServerSession(config=_stdio_demo_config())
        await session.connect()
        assert session.state == "connected"
        try:
            chan = build_mcp_node_channel(session, name="demo")
            async with chan.bootstrap() as runtime:
                out = await runtime.execute_command(
                    "call", kwargs={"name": "add", "text__": '{"x": 1, "y": 2}'},
                )
                assert "3" in out.messages[0].to_content_string()
        finally:
            await session.disconnect()
