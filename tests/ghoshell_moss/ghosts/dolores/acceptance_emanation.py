"""Live acceptance for emanation sessions — run AFTER a restart that loads the new plugin.

Usage::

    .venv/bin/python tests/ghoshell_moss/ghosts/dolores/acceptance_emanation.py \
        --url 'http://127.0.0.1:3083/?token=...'

The script talks to the ghost's own dsh over ``DshConnection`` (the same web URL the boot
signal prints) and does not touch the ego's session. It creates two emanation sessions in
that dsh — one fresh, one forked from the ego's latest memento anchor — drives one text turn
each, and finally reads the ego's instruction to prove the ego path still answers.

Each emanation starts its own shell first (the body), then opens its session, injects the
epoch frame, and steers one turn. The turn is deliberately tool-free: the model replies with
one word, so the acceptance tests the transport and the lifecycle, not the tool pump (the
pump is covered by the unit tests and by any real emanation).

It is a smoke, not a unit test: the model must reply without calling tools. Exit code 0 means
every step passed; a failure prints the step and exits 1.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from ghoshell_moss.deepseek_harness.v0_2_0 import (
    DshConnection,
    DshConnectionConfig,
    DshSessionAnchor,
)
from ghoshell_moss.ghosts.dolores.emanation.session import (
    EmanationInfo,
    EmanationSession,
)
from ghoshell_moss.message import Message

REPO_ROOT = Path(__file__).resolve().parents[4]
MEMENTO_ROOT = REPO_ROOT / ".moss/ghosts/moss/.memento/ego"
INSTRUCTION_ROUTE = "/moss-api/ghost/dolores/session/instruction"

PROMPT = "Reply with the single word OK. Do not call any tools and do not explain."


def parse_url(url: str) -> DshConnectionConfig:
    parsed = urlparse(url)
    if not parsed.hostname:
        raise SystemExit(f"invalid dsh url: {url!r}")
    token = parse_qs(parsed.query).get("token", [None])[0]
    return DshConnectionConfig(
        host=parsed.hostname,
        port=parsed.port or 3083,
        token=token,
    )


def latest_ego_ref() -> dict | None:
    """The ego's latest anchor ref — the fork point and the forward-compat probe."""
    ref_file = MEMENTO_ROOT / "main.ref.json"
    if not ref_file.is_file():
        return None
    ref = json.loads(ref_file.read_text(encoding="utf-8"))
    branch_id = ref.get("branch_id")
    commits = MEMENTO_ROOT / "branches" / str(branch_id) / "commits.jsonl"
    if not commits.is_file():
        return None
    last: dict | None = None
    for line in commits.read_text(encoding="utf-8").splitlines():
        if line.strip():
            last = json.loads(line)
    if last is None:
        return None
    return last.get("metadata", {}).get("ref")


def anchor_of(ref: dict) -> DshSessionAnchor:
    return DshSessionAnchor(
        session_id=ref["session_id"],
        turn=ref.get("end_turn"),
        seq=ref.get("end_seq"),
    )


async def run_turn(conn: DshConnection, label: str, anchor: DshSessionAnchor | None) -> str:
    info = EmanationInfo(name=label, kind="acceptance", description="acceptance check")
    session = EmanationSession(
        conn,
        info=info,
        instruction="You are an emanation session running a protocol acceptance check.",
        workspace=REPO_ROOT,
        writable=None,
        anchor=anchor,
        turn_timeout=180.0,
    )
    async with session:
        epoch_index, epoch = session.epoch_payload()
        await session.inject_epoch(
            memory=[
                Message.new(tag="memory").with_messages(
                    Message.new(tag="inception").with_content(
                        "You are an emanation session running a protocol acceptance check."
                    ),
                    Message.new(tag="reminder").with_content(
                        "Answer briefly; do not call any tools."
                    ),
                )
            ],
            epoch=epoch,
            epoch_index=epoch_index,
        )
        run = await session.steer([Message.new(tag="inputs").with_content(PROMPT)])
        await session.archive()
    print(f"  {label}: turn={run.turn} reason={run.stop_reason!r} text={run.final_response.strip()!r}")
    if not run.final_response.strip():
        raise AssertionError(f"{label}: the turn produced no final response")
    return run.final_response


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True, help="the dsh web url from the boot signal")
    args = parser.parse_args()
    config = parse_url(args.url)
    ref = latest_ego_ref()

    async with DshConnection(config) as conn:
        print("1. ego compatibility")
        if ref is None:
            print("  skipped: no memento ref found under", MEMENTO_ROOT)
        else:
            result = await conn.call(INSTRUCTION_ROUTE, {"sessionId": ref["session_id"]})
            instruction = result.get("instruction") or ""
            print(f"  ego session {ref['session_id'][:8]} instruction={len(instruction)} chars")
            if not instruction.strip():
                raise AssertionError("the ego session returned an empty instruction")

        print("2. fresh emanation")
        await run_turn(conn, "fresh", None)

        print("3. forked emanation")
        if ref is None:
            print("  skipped: no anchor to fork from")
        else:
            print(
                f"  source session={ref['session_id'][:8]} "
                f"turn={ref.get('end_turn')} seq={ref.get('end_seq')}"
            )
            await run_turn(conn, "forked", anchor_of(ref))

    print("PASS")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except AssertionError as error:
        print(f"FAIL: {error}")
        sys.exit(1)
