"""Quick replies — the preset keyed CTML table and the single prepared CTML.

Covers the table itself (preset, the one-shot prepared slot, the notice cap), the startup
document shape, and the run-level wiring: a quick key resolves to CTML and runs it; an
unknown key is refused; ``moss_wait_next(expect=..., prepare=...)`` leaves the note for the
next frame and emits a ``ghost/wait`` event.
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

    def test_prepared_is_set_and_taken_once(self):
        from ghoshell_moss.ghosts.dolores._quick_replies import QuickReplies

        table = QuickReplies()
        table.set_prepared("<say>来了</say>")
        assert table.prepared.ctml == "<say>来了</say>"
        assert table.take_prepared().ctml == "<say>来了</say>"
        assert table.prepared is None, "prepared is one-shot"

    def test_set_prepared_replaces_and_empty_clears(self):
        from ghoshell_moss.ghosts.dolores._quick_replies import QuickReplies

        table = QuickReplies()
        table.set_prepared("<say>a</say>")
        table.set_prepared("<say>b</say>")
        assert table.prepared.ctml == "<say>b</say>"
        table.set_prepared("")
        assert table.prepared is None

    def test_notice_renders_prepared_and_preset_and_caps_lines(self):
        from ghoshell_moss.ghosts.dolores._quick_replies import (
            MAX_NOTICE_LINES,
            QuickReplies,
            QuickReply,
        )

        assert QuickReplies().notice() is None
        preset = [QuickReply(f"p{i}", f"preset {i}", f"<say>{i}</say>") for i in range(MAX_NOTICE_LINES + 3)]
        table = QuickReplies(preset)
        table.set_prepared("<say>t</say>")
        notice = table.notice()
        assert "prepared: <say>t</say>" in notice
        assert "preset:" in notice
        assert "p0 · preset 0 → <say>0</say>" in notice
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

    @staticmethod
    def _with_preset(ego, *replies):
        from ghoshell_moss.ghosts.dolores._quick_replies import QuickReplies

        ego.quick_replies = QuickReplies(list(replies))

    @pytest.mark.asyncio
    async def test_reply_first_quick_runs_the_table_ctml(self):
        from ghoshell_moss.ghosts.dolores._quick_replies import QuickReply

        run, session, ego, thinking = self._run()
        self._with_preset(ego, QuickReply("看看", "好，我去看看", "<say>好，我去看看</say>"))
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
        self._with_preset(ego, QuickReply("看看", "好", "<say>好</say>"))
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
    async def test_reply_first_without_prepared_is_refused(self):
        """Bare reply_first fires the prepared CTML — none prepared means a refusal, not free text."""
        run, session, ego, thinking = self._run()
        async with run:
            await session.emit(_tool_call("moss_reply_first", '{"ctml":"<say>hi</say>"}', "c1", seq=1))
            await session.emit(_turn_end(seq=2))
            async for _ in run.logos():
                pass

        assert thinking.articulators == []
        _cid, result, _moment, cancel = ego.rpc_calls[0]
        assert "no CTML was prepared" in result
        assert cancel is False

    @pytest.mark.asyncio
    async def test_wait_next_sets_expect_and_prepared_and_emits_wait_event(self):
        from ghoshell_moss.types.topics.ghost import GHOST_WAIT

        run, session, ego, thinking = self._run()
        events = []
        async with run:
            await session.emit(
                _tool_call(
                    "moss_wait_next",
                    '{"expect":"thirdgerb 回话","prepare":"<say>来了</say>"}',
                    "c1",
                    seq=1,
                )
            )
            await session.emit(_turn_end(seq=2))
            async for delta in run.logos():
                if not isinstance(delta, str):
                    events.append(delta)

        assert ego.wait_expect == "thirdgerb 回话"
        assert ego.quick_replies.prepared.ctml == "<say>来了</say>"
        assert ego.rpc_calls[0][3] is True, "wait_next still yields the turn"
        wait_events = [e for e in events if e.event == GHOST_WAIT]
        assert len(wait_events) == 1
        assert wait_events[0].content == "thirdgerb 回话"

    @pytest.mark.asyncio
    async def test_reply_first_bare_fires_prepared_once(self):
        run, session, ego, thinking = self._run()
        ego.quick_replies.set_prepared("<say>来了</say>")
        async with run:
            await session.emit(_tool_call("moss_reply_first", "{}", "c1", seq=1))
            await session.emit(_turn_end(seq=2))
            async for _ in run.logos():
                pass

        assert "".join(thinking.articulators[0].sent) == "<say>来了</say>"
        _cid, result, _moment, cancel = ego.rpc_calls[0]
        assert result["quick"] == "prepared"
        assert result["ctml"] == "<say>来了</say>"
        assert ego.quick_replies.prepared is None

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
        self._with_preset(ego, QuickReply("看看", "好", "<say>好</say>"))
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
