"""Quick replies — the keyed CTML table and ``moss_reply_first(quick=...)``.

Covers the table itself (preset / temporary, shadowing, one-shot consumption, the notice cap),
the startup document shape, and the run-level wiring: a quick key resolves to CTML and runs it;
an unknown key is refused; ``moss_wait_next(quick_replies=...)`` sets the temporary table.
"""

import asyncio

import pytest

from ._support import (
    FakeDispatchEgo,
    FakeRunSession,
    FakeRunThinking,
    _NoopShellFacade,
    dsh_event,
)


def _tool_call(name, arguments, call_id, seq=1):
    return dsh_event(
        "tool/call",
        {"turn": 1, "step": 1, "callId": call_id, "name": name, "arguments": arguments},
        seq=seq,
    )


def _turn_end(seq=1):
    return dsh_event("turn/end", {"turn": 1, "reason": {"kind": "completed"}}, seq=seq)


class TestQuickRepliesTable:
    def test_string_doc_becomes_a_say_line(self):
        from ghoshell_moss.ghosts.dolores._quick_replies import coerce_doc

        reply = coerce_doc("好，我去看看").to_quick_reply("看看")
        assert reply.key == "看看"
        assert reply.description == "好，我去看看"
        assert reply.ctml == "<say>好，我去看看</say>"

    def test_dict_doc_keeps_description_and_ctml(self):
        from ghoshell_moss.ghosts.dolores._quick_replies import coerce_doc

        reply = coerce_doc({"description": "读文件", "ctml": "<matrix:x:read/>"}).to_quick_reply("r")
        assert reply.description == "读文件"
        assert reply.ctml == "<matrix:x:read/>"

    def test_temp_shadows_preset_and_is_consumed_once(self):
        from ghoshell_moss.ghosts.dolores._quick_replies import QuickReplies, QuickReply

        table = QuickReplies([QuickReply("1", "preset 1", "<say>p</say>")])
        table.set_temp([QuickReply("1", "temp 1", "<say>t</say>")])
        assert table.resolve("1").ctml == "<say>t</say>"
        assert table.take("1").ctml == "<say>t</say>"
        assert table.resolve("1").ctml == "<say>p</say>", "temp is one-shot; the preset stays"

    def test_set_temp_replaces_the_previous_temporary_list(self):
        from ghoshell_moss.ghosts.dolores._quick_replies import QuickReplies, QuickReply

        table = QuickReplies()
        table.set_temp([QuickReply("1", "a", "<say>a</say>")])
        table.set_temp([QuickReply("2", "b", "<say>b</say>")])
        assert table.resolve("1") is None
        assert table.resolve("2") is not None

    def test_notice_renders_both_sections_and_caps_lines(self):
        from ghoshell_moss.ghosts.dolores._quick_replies import (
            MAX_NOTICE_LINES,
            QuickReplies,
            QuickReply,
        )

        assert QuickReplies().notice() is None
        preset = [QuickReply(f"p{i}", f"preset {i}", f"<say>{i}</say>") for i in range(MAX_NOTICE_LINES + 3)]
        table = QuickReplies(preset)
        table.set_temp([QuickReply("1", "temp", "<say>t</say>")])
        notice = table.notice()
        assert "temporary:" in notice
        assert "preset:" in notice
        assert "1 · temp → <say>t</say>" in notice
        assert "(+3 more" in notice

    def test_startup_doc_parses_quick_replies(self):
        from ghoshell_moss.ghosts.dolores._startup import StartupDoc

        doc = StartupDoc.model_validate(
            {
                "quick_replies": {
                    "看看": "好，我去看看",
                    "r": {"description": "读", "ctml": "<say>读</say>"},
                }
            }
        )
        assert doc.quick_replies["看看"].to_quick_reply("看看").ctml == "<say>好，我去看看</say>"
        assert doc.quick_replies["r"].to_quick_reply("r").ctml == "<say>读</say>"


class TestQuickRepliesOnTheRun:
    def _run(self, *, thinking=None):
        from ghoshell_moss.ghosts.dolores._run import DoloresRun

        session = FakeRunSession()
        ego = FakeDispatchEgo(session)
        thinking = thinking or FakeRunThinking()
        run = DoloresRun(
            ego=ego,
            thinking=thinking,
            thinking_event=asyncio.Event(),
            facade=_NoopShellFacade(),
        )
        return run, session, ego, thinking

    @pytest.mark.asyncio
    async def test_reply_first_quick_runs_the_table_ctml(self):
        from ghoshell_moss.ghosts.dolores._quick_replies import QuickReply

        run, session, ego, thinking = self._run()
        ego.quick_replies.set_temp([QuickReply("看看", "好，我去看看", "<say>好，我去看看</say>")])
        async with run:
            await session.emit(_tool_call("moss_reply_first", '{"quick":"看看"}', "c1", seq=1))
            await session.emit(_turn_end(seq=2))
            async for _ in run.logos():
                pass

        assert "".join(thinking.articulators[0].sent) == "<say>好，我去看看</say>"
        _cid, result, _moment, cancel = ego.rpc_calls[0]
        assert cancel is False, "reply_first keeps the turn open"
        assert result["quick"] == "看看"
        assert result["ctml"] == "<say>好，我去看看</say>"

    @pytest.mark.asyncio
    async def test_reply_first_unknown_quick_is_refused_without_running_anything(self):
        from ghoshell_moss.ghosts.dolores._quick_replies import QuickReply

        run, session, ego, thinking = self._run()
        ego.quick_replies.set_temp([QuickReply("看看", "好", "<say>好</say>")])
        async with run:
            await session.emit(_tool_call("moss_reply_first", '{"quick":"nope"}', "c1", seq=1))
            await session.emit(_turn_end(seq=2))
            async for _ in run.logos():
                pass

        assert thinking.articulators == [], "an unknown key must not reach the shell"
        _cid, result, _moment, cancel = ego.rpc_calls[0]
        assert "no quick reply" in result
        assert "看看" in result, "the refusal names what is actually available"
        assert cancel is False

    @pytest.mark.asyncio
    async def test_reply_first_without_a_key_is_refused(self):
        """reply_first 只认 quick key —— 没有自写 ctml 的口子 (那是 interpret 的事)."""
        from ghoshell_moss.ghosts.dolores._quick_replies import QuickReply

        run, session, ego, thinking = self._run()
        ego.quick_replies.set_temp([QuickReply("看看", "好", "<say>好</say>")])
        async with run:
            await session.emit(_tool_call("moss_reply_first", '{"ctml":"<say>hi</say>"}', "c1", seq=1))
            await session.emit(_turn_end(seq=2))
            async for _ in run.logos():
                pass

        assert thinking.articulators == []
        _cid, result, _moment, cancel = ego.rpc_calls[0]
        assert "needs a quick key" in result
        assert cancel is False

    @pytest.mark.asyncio
    async def test_wait_next_sets_the_temporary_quick_replies(self):
        run, session, ego, thinking = self._run()
        async with run:
            await session.emit(
                _tool_call(
                    "moss_wait_next",
                    '{"quick_replies":[{"key":"1","description":"收到"}]}',
                    "c1",
                    seq=1,
                )
            )
            await session.emit(_turn_end(seq=2))
            async for _ in run.logos():
                pass

        reply = ego.quick_replies.resolve("1")
        assert reply is not None
        assert reply.ctml == "<say>收到</say>"
        assert ego.rpc_calls[0][3] is True, "wait_next still yields the turn"

    @pytest.mark.asyncio
    async def test_reply_first_benches_a_key_whose_ctml_fails_to_compile(self):
        """A listed CTML that stopped compiling is dropped from the list; the turn stays open."""
        from ghoshell_moss.core.concepts.errors import InterpretError
        from ghoshell_moss.ghosts.dolores._quick_replies import QuickReply

        class _ErrorThinking(FakeRunThinking):
            def articulator(self, *args, **kwargs):
                art = super().articulator(*args, **kwargs)
                art.interpret_error = InterpretError("Invalid command say called inside channel __main__")
                return art

        run, session, ego, thinking = self._run(thinking=_ErrorThinking())
        ego.quick_replies.set_temp([QuickReply("看看", "好", "<say>好</say>")])
        async with run:
            await session.emit(_tool_call("moss_reply_first", '{"quick":"看看"}', "c1", seq=1))
            await session.emit(_turn_end(seq=2))
            async for _ in run.logos():
                pass

        _cid, result, _moment, cancel = ego.rpc_calls[0]
        assert cancel is False
        assert "failed to run" in result
        assert "Invalid command" in result
        assert ego.quick_replies.resolve("看看") is None, "the dead key is gone from the list"
