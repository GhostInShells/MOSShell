import pytest

from ghoshell_web_research.channel import build_web_research_channel
from ghoshell_web_research.store import ResearchStore


class FakeClient:
    def __init__(self):
        self.searches = []
        self.fetches = []
        self.translations = []

    def available(self):
        return True

    async def translate(self, text, *, target="中文"):
        self.translations.append((text, target))
        return f"[{target}] {text[:80]}"

    async def search(self, query, *, count=10, ori_question=""):
        self.searches.append((query, count))
        return [{
            "url": f"https://example.com/{len(self.searches)}",
            "title": f"Result for {query}",
            "snippet": "snippet",
            "summary": "summary",
            "site_name": "Example",
            "date": "",
        }]

    async def fetch(self, url):
        self.fetches.append(url)
        return {"title": "Fetched", "content": "# Fetched page\nbody"}


class FakeSurface:
    def __init__(self):
        self.url = "http://127.0.0.1:0"
        self.states = []
        self._days = 5
        self._topic = ""
        self._selected = ""

    async def start(self):
        pass

    async def stop(self):
        pass

    def days(self):
        return self._days

    def topic(self):
        return self._topic

    def selected(self):
        return self._selected

    def viewing(self):
        return self._selected or self._topic

    def selection(self):
        return getattr(self, "_selection", "")

    def set_days(self, d):
        self._days = d

    def set_topic(self, t):
        if t and t != self._topic:
            self._topic = t
            self._selected = ""
        elif t:
            self._topic = t

    def set_selected(self, a):
        self._selected = a

    def push_state(self, state):
        if state.get("selected"):
            self._selected = state["selected"]
        self.states.append(state)


def _channel(tmp_path):
    store = ResearchStore(tmp_path / "r.sqlite3")
    client = FakeClient()
    surface = FakeSurface()
    chan = build_web_research_channel(store, surface, client=client)
    return chan, store, client, surface


@pytest.mark.asyncio
async def test_search_requires_reference_and_grows_the_chain(tmp_path):
    chan, store, client, surface = _channel(tmp_path)
    try:
        async with chan.bootstrap() as runtime:
            out = await runtime.execute_command("open_topic", kwargs={"title": "topic one"})
            assert "#0" in out

            out = await runtime.execute_command("search", kwargs={"ref": "#0", "query": "deepseek"})
            assert "#0/K1" in out and "#0/R1" in out
            assert surface.selected() == "#0/K1"

            # follow-up search referencing the search node
            out = await runtime.execute_command("search", kwargs={"ref": "#0/K1", "query": "api"})
            assert "#0/K2" in out and "#0/R2" in out
            # the receipt shows the real parent (the search node), not the topic
            assert "search #0/K2 ← #0/K1" in out

            out = await runtime.execute_command("read", kwargs={"ref": "#0/R1"})
            assert "#0/D1" in out and "Fetched page" in out
            assert client.fetches == ["https://example.com/1"]

            with pytest.raises(Exception):
                await runtime.execute_command("search", kwargs={"ref": "#7", "query": "x"})

            out = await runtime.execute_command("recall", kwargs={"query": "api"})
            assert "#0/K2" in out
    finally:
        store.close()


@pytest.mark.asyncio
async def test_state_frames_carry_selected_and_topic(tmp_path):
    chan, store, client, surface = _channel(tmp_path)
    try:
        async with chan.bootstrap() as runtime:
            await runtime.execute_command("open_topic", kwargs={"title": "t"})
            await runtime.execute_command("search", kwargs={"ref": "#0", "query": "q"})
            assert surface.states
            last = surface.states[-1]
            assert last["topics"][0]["addr"] == "#0"
            assert last["selected"] == "#0/K1"
            assert last["topic"] == "#0"
            assert {n["addr"] for n in last["nodes"]} == {"#0/K1", "#0/R1"}
    finally:
        store.close()


@pytest.mark.asyncio
async def test_sql_and_view_commands_drive_the_page(tmp_path):
    chan, store, client, surface = _channel(tmp_path)
    try:
        async with chan.bootstrap() as runtime:
            await runtime.execute_command("open_topic", kwargs={"title": "t"})
            await runtime.execute_command("search", kwargs={"ref": "#0", "query": "q"})
            out = await runtime.execute_command(
                "sql", kwargs={"query": "UPDATE nodes SET desc='自己写的', importance=1 WHERE label='R1'"})
            assert "updated 1" in out
            assert surface.states[-1]["nodes"][1]["desc"] == "自己写的"
            out = await runtime.execute_command("sql", kwargs={"query": "SELECT addr FROM v_nodes WHERE kind='search'"})
            assert "#0/K1" in out
            out = await runtime.execute_command("view", kwargs={"query": "SELECT addr FROM v_nodes WHERE kind='search'"})
            assert "view:" in out
            assert surface.states[-1]["view"] == ["#0/K1"]
            await runtime.execute_command("view", kwargs={"query": ""})
            assert surface.states[-1]["view"] is None
    finally:
        store.close()


@pytest.mark.asyncio
async def test_selection_is_exposed_as_named_notice(tmp_path):
    chan, store, client, surface = _channel(tmp_path)
    try:
        surface._selection = "选中的一段正文"
        async with chan.bootstrap() as runtime:
            await runtime.refresh_metas()
            notices = runtime.self_meta().named_notices
            assert notices["selection"] == "选中的一段正文"
            assert notices["viewing"]
    finally:
        store.close()


@pytest.mark.asyncio
async def test_topic_commit_todo_and_open_topic_overview(tmp_path):
    chan, store, client, surface = _channel(tmp_path)
    try:
        async with chan.bootstrap() as runtime:
            out = await runtime.execute_command(
                "open_topic", kwargs={"title": "t", "desc": "这一轮要研究的事"})
            assert "topic #0" in out and "这一轮要研究的事" in out
            out = await runtime.execute_command("topic_commit", kwargs={"text": "第一轮：开题"})
            assert "#0@1" in out and "第一轮：开题" in out
            out = await runtime.execute_command("todo", kwargs={"text": "后续任务 A"})
            assert "open" in out and "后续任务 A" in out
            last = surface.states[-1]
            top = last["topics"][0]
            assert top["desc"] == "这一轮要研究的事"
            assert top["commits"][0]["text"] == "第一轮：开题"
            assert top["todos"][0]["text"] == "后续任务 A" and top["todos"][0]["status"] == "open"
            out = await runtime.execute_command("select", kwargs={"ref": "#0"})
            assert "#0@1" in out and "后续任务 A" in out
    finally:
        store.close()


@pytest.mark.asyncio
async def test_activity_stream_notice_and_command(tmp_path):
    chan, store, client, surface = _channel(tmp_path)
    try:
        async with chan.bootstrap() as runtime:
            await runtime.execute_command("open_topic", kwargs={"title": "t"})
            store.log_activity("select", "#0", "topic")
            store.log_activity("todo", "#0~1", "done")
            await runtime.refresh_metas()
            notice = runtime.self_meta().named_notices.get("activity", "")
            assert "2 unread" in notice and "select" in notice
            out = await runtime.execute_command("activity", kwargs={"limit": 10})
            assert "select" in out and "todo" in out and "0 unread left" in out
            await runtime.refresh_metas()
            notice = runtime.self_meta().named_notices.get("activity", "")
            assert "0 unread" in notice
            # cursor pull with mark_read=False keeps unread intact
            store.log_activity("refresh", "", "")
            out = await runtime.execute_command(
                "activity", kwargs={"after": 0, "limit": 10, "mark_read": False})
            assert "refresh" in out and "1 unread" in out
    finally:
        store.close()


@pytest.mark.asyncio
async def test_translate_command_caches_in_sqlite(tmp_path):
    chan, store, client, surface = _channel(tmp_path)
    try:
        async with chan.bootstrap() as runtime:
            await runtime.execute_command("open_topic", kwargs={"title": "t"})
            await runtime.execute_command("search", kwargs={"ref": "#0", "query": "q"})
            await runtime.execute_command("read", kwargs={"ref": "#0/R1"})
            out = await runtime.execute_command("translate", kwargs={"ref": "#0/D1", "lang": "en"})
            assert "fresh" in out and "English" in out
            out = await runtime.execute_command("translate", kwargs={"ref": "#0/D1", "lang": "en"})
            assert "cached" in out
            assert len(client.translations) == 1 and client.translations[0][1] == "English"
            st = surface.states[-1]
            node = next(n for n in st["nodes"] if n["addr"] == "#0/D1")
            assert node["translations"][0]["lang"] == "en" and "[English]" in node["translations"][0]["text"]
            sql = store.execute_sql("SELECT addr, lang FROM v_translations")
            assert "#0/D1@en" in sql
    finally:
        store.close()
