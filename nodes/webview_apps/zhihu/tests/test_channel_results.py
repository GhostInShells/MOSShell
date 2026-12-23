"""The zhihu channel's action result text — paging, clipping, arg quoting.

The ghost reads a sample, not the whole data: rows are paged by offset/limit and
long strings are clipped with an explicit ellipsis so the ghost knows it can ask
for more.
"""

from __future__ import annotations

from ghoshell_zhihu.action import ActionResult, extract
from ghoshell_zhihu.channel import _argv, _result_text


def test_argv_repeats_a_flag_for_list_args():
    assert _argv("knowledge search", {"scope": ["personal", "public"], "limit": 3}) == [
        "knowledge", "search", "--scope", "personal", "--scope", "public", "--limit", "3",
    ]


def test_result_text_pages_rows_and_says_more():
    raw = [{"Title": f"t{i}"} for i in range(5)]
    result = ActionResult(count=5, fields=["Title"], sample=raw[:2], raw=raw)
    first = _result_text("hot", result, action_id=7)
    assert "rows 0-1 of 5" in first
    assert "read(7, offset=2, limit=2)" in first
    last = _result_text("hot", result, offset=4, limit=2, action_id=7)
    assert "rows 4-4 of 5" in last
    assert "more:" not in last


def test_result_text_clips_long_strings_with_ellipsis():
    raw = [{"ContentText": "x" * 500}]
    result = ActionResult(count=1, fields=["ContentText"], sample=raw, raw=raw)
    text = _result_text("search zhihu", result)
    assert "…" in text
    assert "x" * 300 not in text


def test_extract_handles_chat_completion_choices():
    result = extract({"choices": [{"message": {"role": "assistant", "content": "hello"}}]})
    assert result.fields == ["Role", "Content"]
    assert result.sample == [{"Role": "assistant", "Content": "hello"}]
