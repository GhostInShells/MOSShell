"""Live dsh checks for the plugin's session-selection bridge and permission presets.

These two invariants live inside the dsh plugin (TypeScript), so the Python unit tests cannot
see them:

- A fork's seed carries the parent's `request/header`. DSH's official selection chain reads
  the last header as the session's current selection, which used to shadow the pinned
  `agentOptions` on the first request. The plugin must write the pin through
  `selectForNextRequest` so the first request runs the pinned route/effort.
- Emanation sessions record `sandbox/mode` + `approval/policy: never`; without named
  permission presets for those pairs, DSH derives the composer chip as `custom`.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
import subprocess
import tempfile
from pathlib import Path

import pytest

from ghoshell_dsh.v0_2_0 import DshLauncher, DshLauncherConfig
from ghoshell_dsh.v0_2_0.install import install_bundle
from ghoshell_dsh.v0_2_0.types import sessions
from ghoshell_moss.ghosts.dolores._runtime import _strip_types

pytestmark = pytest.mark.skipif(
    shutil.which("dsh") is None or shutil.which("node") is None,
    reason="live dsh checks need the dsh and node binaries",
)

_PROVIDER_PATCH = """\
- id: agent-default-model
  name: "@deepseek-ai/dsh-agent-default-model"
  config:
    provider: openai-lynn
    model: gpt-6.3-astra
- id: llm-pi-ai
  name: "@deepseek-ai/dsh-llm-pi-ai"
  config:
    providers:
      openai-lynn:
        displayName: arstra
        apiKeyEnv: OPENAI_LYNN_API_KEY
        api: openai-completions
        baseURL: http://127.0.0.1:9/v1
        models:
          - id: gpt-6.3-astra
            name: gpt-6.3-astra
          - id: gpt-6.3-sol
            name: gpt-6.3-sol
            reasoningEfforts:
              off:
              low: low
              high: high
              max: max
"""


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _read_events(home: Path, session_id: str) -> list[dict]:
    files = list((home / "sessions").glob(f"**/{session_id}/session.v4.jsonl.zstd"))
    if not files:
        return []
    raw = subprocess.run(["zstd", "-dc", str(files[0])], capture_output=True, check=True).stdout
    return [json.loads(line) for line in raw.decode().splitlines() if line.strip()]


async def _wait_for_request_header(home: Path, session_id: str, *, after_seq: int, timeout: float = 20.0) -> dict:
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        for event in _read_events(home, session_id):
            if event["type"] == "request/header" and event["seq"] > after_seq:
                return event
        if asyncio.get_running_loop().time() >= deadline:
            raise TimeoutError(f"no request/header for {session_id} after seq {after_seq}")
        await asyncio.sleep(0.3)


@pytest.mark.asyncio
async def test_forked_emanation_pins_its_selection_and_permission_presets_are_named():
    os.environ["DSH_WEB_NO_OPEN"] = "1"
    os.environ["OPENAI_LYNN_API_KEY"] = "x"
    home = Path(tempfile.mkdtemp(prefix="moss-pin-verify-"))
    project = home / "project"
    project.mkdir()
    plugin_patch = install_bundle(
        source=Path("src/ghoshell_moss/ghosts/dolores/dsh_plugin"),
        name="@local/moss-dolores-ghost",
        home=home,
        profile="web",
        binary=shutil.which("dsh"),
        init=True,
        transform=_strip_types,
        verify_marker="@local/moss-dolores-ghost",
    )
    (home / "profiles" / "web" / "cordis.patch.yml").write_text(_PROVIDER_PATCH)
    launcher = DshLauncher(DshLauncherConfig(
        home=home, profile="web", port=_free_port(), readiness_timeout=60.0, plugin_patch=plugin_patch,
    ))
    async with launcher:
        await asyncio.sleep(1.5)
        ego = await launcher.call("/moss-api/ghost/dolores/ego/create", {
            "project_home": str(project), "project_name": "verify", "title": "ego",
            "instruction": "You are a verification ego.", "permission": "workspace-write",
        })
        ego_token = ego["thinkingToken"]
        # The ego's current selection is the route a fork inherits: deepseek-flash / high.
        await launcher.call("/moss-api/ghost/dolores/thinking/enter", {
            "thinkingToken": ego_token, "thinkingSeq": 1, "effort": "none",
            "provider": "deepseek-official", "model": "deepseek-flash",
            "moment": {"context": [], "inputs": []},
        })
        await asyncio.sleep(0.3)

        # A source session with a gpt-6.3-sol / high request/header for the fork seed.
        # dsh 0.2.2 validates `session/selectModel` against the home's model catalog, so this
        # temp home only offers the toy provider it patched in (no credential for deepseek-official).
        other = await launcher.client.session_create(sessions.SessionCreateParams(
            cwd=str(project), agentPreset="minimal",
        ))
        source_id = other.sessionId
        source = launcher.attach_session(source_id, follow=False)
        await source.select_model(provider="openai-lynn", model="gpt-6.3-sol", reasoning_effort="high")
        await asyncio.sleep(0.2)
        await source.prompt(content=[sessions.PromptContentPart(type="text", text="hi")])
        source_header = await _wait_for_request_header(home, source_id, after_seq=-1)
        source_seq = source_header["seq"]

        # 1. effort-only pin on a forked emanation: the ego's route @ max.
        effort_pin = await launcher.call("/moss-api/ghost/dolores/emanation/create", {
            "project_home": str(project), "project_name": "emanation:verify/effort",
            "title": "verify effort pin", "instruction": "You are a verification emanation.",
            "permission": "danger-full-access",
            "source": {"session_id": source_id, "start_turn": 0, "end_turn": 1, "end_seq": source_seq},
            "reasoning_effort": "max",
        })
        effort_id = effort_pin["sessionId"]
        await launcher.attach_session(effort_id, follow=False).prompt(
            content=[sessions.PromptContentPart(type="text", text="hi")],
        )
        effort_header = await _wait_for_request_header(home, effort_id, after_seq=source_seq)
        effort_config = effort_header["data"]["header"]["config"]
        assert effort_config["provider"] == "deepseek-official"
        assert effort_config["model"] == "deepseek-flash"
        assert effort_config["reasoningEffort"] == "max"
        selections = [e["data"] for e in _read_events(home, effort_id) if e["type"] == "model/selection"]
        assert any(s.get("reasoningEffort") == "max" for s in selections)

        # 2. explicit route pin on a forked emanation: astra, no effort.
        route_pin = await launcher.call("/moss-api/ghost/dolores/emanation/create", {
            "project_home": str(project), "project_name": "emanation:verify/astra",
            "title": "verify astra pin", "instruction": "You are a verification emanation.",
            "permission": "danger-full-access",
            "source": {"session_id": source_id, "start_turn": 0, "end_turn": 1, "end_seq": source_seq},
            "provider": "openai-lynn", "model": "gpt-6.3-astra",
        })
        route_id = route_pin["sessionId"]
        await launcher.attach_session(route_id, follow=False).prompt(
            content=[sessions.PromptContentPart(type="text", text="hi")],
        )
        route_header = await _wait_for_request_header(home, route_id, after_seq=source_seq)
        route_config = route_header["data"]["header"]["config"]
        assert route_config["provider"] == "openai-lynn"
        assert route_config["model"] == "gpt-6.3-astra"
        assert "reasoningEffort" not in route_config

        # 3. Emanations run unconfined with approval never — the shipped `danger-full-access`
        # preset names that pair, so both sessions resolve to it and no emanation-only preset
        # is registered.
        catalog = await launcher.client.remote("permissionPresets/catalog", None)
        values = [o["value"] for o in catalog["options"]]
        assert "emanation-workspace-write" not in values
        assert "emanation-read-only" not in values
        effort_perms = await launcher.client.typert(
            "session/projections", {"sessionId": effort_id}, args_key="request",
        )
        route_perms = await launcher.client.typert(
            "session/projections", {"sessionId": route_id}, args_key="request",
        )
        assert effort_perms["values"]["permissions"]["currentValue"] == "danger-full-access"
        assert route_perms["values"]["permissions"]["currentValue"] == "danger-full-access"
