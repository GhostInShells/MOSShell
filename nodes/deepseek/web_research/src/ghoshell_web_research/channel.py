"""The web_research channel — the model's control surface over the research store."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from ghoshell_moss.core.blueprint.channel_builder import new_channel

from .deepseek import DeepSeekWebClient, DeepSeekWebError
from .store import RETENTION_DAYS, NodeRow, ResearchStore, StoreError, TopicRow

_TOOL_PREFIX = "web_research"

LANG_NAMES = {
    "zh": "中文", "zh-cn": "中文", "zh-hans": "中文",
    "en": "English", "ja": "日本語", "ko": "한국어",
    "fr": "Français", "de": "Deutsch", "es": "Español", "ru": "Русский",
}


def lang_name(code: str) -> str:
    """Human/LLM-facing target-language name for a code like 'zh' / 'en'."""
    raw = (code or "zh").strip()
    return LANG_NAMES.get(raw.lower(), raw or "中文")


async def translate_node(store: ResearchStore, client: Any, addr: str,
                         lang: str = "zh") -> tuple[str, bool]:
    """Translate a detail/result node into `lang`; cache in SQLite per (node, lang).

    Returns (text, cached). A cached translation is returned without calling the LLM.
    """
    topic, node = store.resolve_ref(addr)
    if node is None:
        raise ValueError(f"{addr!r} is a topic — select a result/detail node to translate")
    code = (lang or "zh").strip().lower() or "zh"
    cached = store.get_translation(node.id, code)
    if cached is not None:
        return str(cached["text"]), True
    detail = store.node_detail(node.addr)
    content = str(detail.get("content") or detail.get("summary") or detail.get("snippet") or "")
    if not content.strip():
        content = str(detail.get("summary") or detail.get("snippet") or "")
    if not content.strip():
        raise ValueError(f"node {addr} has no text to translate (read the page first)")
    if not client.available():
        raise ValueError("DeepSeek chat API unavailable: DEEPSEEK_API_KEY is not set")
    text = await client.translate(content, target=lang_name(code))
    saved = store.save_translation(node.id, code, text)
    return str(saved["text"]), False


def _format_search(topic: TopicRow, search: NodeRow, results: list[NodeRow],
                   parent_addr: str = "") -> str:
    parent = parent_addr or topic.addr
    lines = [
        f"[{_TOOL_PREFIX}] search {search.addr} ← {parent}  {search.query!r}  "
        f"({len(results)} result(s))"
    ]
    for r in results:
        title = r.title or r.url
        site = f" · {r.site_name}" if r.site_name else ""
        lines.append(f"  {r.addr}  {title}{site}  {r.url}")
    if results:
        lines.append(f"read(ref=\"<addr>\") fetches one of these pages into a detail node.")
    return "\n".join(lines)


def _fmt_ts(ts: Any) -> str:
    try:
        return datetime.fromtimestamp(float(ts)).strftime("%m-%d %H:%M")
    except (TypeError, ValueError, OSError):
        return ""


def _format_topic(store: ResearchStore, topic: TopicRow) -> str:
    """Self-explanatory topic overview: desc + last 8 commits + open todos."""
    lines = [f"[{_TOOL_PREFIX}] topic {topic.addr}: {topic.title}"]
    if topic.desc:
        lines.append(f"  desc: {topic.desc}")
    commits = store.topic_commits(topic.id, limit=8)
    lines.append(f"  轮次记录 (最近 {len(commits)} 条):" if commits else "  轮次记录: (空)")
    for c in commits:
        text = " ".join(str(c.get("text", "")).split())
        lines.append(f"    {c['addr']}  {_fmt_ts(c.get('created_at'))}  {text}")
    todos = store.todos(topic.id)
    open_todos = [t for t in todos if t.get("status") != "done"]
    done_todos = [t for t in todos if t.get("status") == "done"]
    if todos:
        lines.append(f"  后续任务 (open {len(open_todos)} / done {len(done_todos)}):")
        for td in open_todos + done_todos[-8:]:
            flag = "[x]" if td.get("status") == "done" else "[ ]"
            lines.append(f"    {td['addr']} {flag} {td['text']}")
    else:
        lines.append("  后续任务: (空)")
    return "\n".join(lines)


def build_web_research_channel(
        store: ResearchStore,
        surface: Any,
        *,
        client: DeepSeekWebClient | None = None,
        matrix: Any = None,
):
    """Build the channel behind the web_research node."""
    web = client or DeepSeekWebClient()
    chan = new_channel(
        name="web_research",
        description=(
            "DeepSeek web research workbench — topics (#0, #1) grow a causal graph of "
            "searches (K nodes), results (R nodes) and fetched pages (D nodes). Every "
            "search must reference the topic (#0) or a node; the page shows the graph + "
            "a markdown description panel and SQLite keeps the full trail."
        ),
    )

    @chan.build.instruction
    def instruction() -> str:
        return (
            "Workflow: open_topic(title) → search(ref=\"#0\", query=...) → read(ref=\"#0/R1\") "
            "→ search again referencing a search/result node (e.g. \"#0/K1\" or \"#0/R2\"). "
            "Addresses: #N topic, #N/K<k> search, #N/R<r> result, #N/D<d> fetched page. "
            "Every search carries a reference; search returns self-explanatory coordinates.\n"
            "SQLite is the base: `sql(query)` runs SELECT (incl. views v_topics / v_nodes / "
            "edges) or a whitelisted UPDATE of desc / importance / next on topics|nodes, or "
            "edges INSERT/DELETE. `view(sql)` sets the graph to the node addresses a SELECT "
            "returns ('' or '*' resets). Author `desc` yourself; importance is false by "
            "default — mark what matters; next marks what to search next.\n"
            "The page is a point-of-interest graph: topic/search labels show, result/detail "
            "satellites don't (hover = desc); clicking selects (page sends named notices "
            "viewing + selection). Recall hits without an edge can be joined with "
            "`INSERT INTO edges ... kind='recall'` (dashed to the topic) or recall(attach=True).\n"
            "POI tags (human-in-the-loop): `INSERT INTO pois(label, color, desc, topic_id, created_by) "
            "VALUES (...)`, `INSERT INTO node_pois(node_id, poi_id, by) SELECT ...`; v_node_pois lists "
            "them. The page shows a colour chip per poi — the human can also create a new POI from the "
            "detail panel (label/color/desc, auto-attached to the selected node, created_by='human') and "
            "attach/detach chips there; chips at the top of the canvas filter the graph.\n"
            "Topic rounds & follow-ups: open_topic(title, desc='') takes an intro; topic_commit(text) "
            "appends one round/commit entry to the current topic (#N@k), todo(text) adds a follow-up "
            "todo (#N~id). The page's topic panel shows desc + the last 8 commits + todos (humans tick "
            "them); v_topic_commits / v_todos are readable and writable via sql.\n"
            "Page activity: every human interaction on the page (select, topic, selection, days, poi "
            "attach/create, todo tick, send, translate, refresh) is appended to the `activity` log "
            "(SQLite table activity / view v_activity). The named notice `activity` shows the unread "
            "count + latest 1-2 summaries; `activity(limit=20, after=0, mark_read=True)` pulls the "
            "self-explanatory lines and clears the unread count (read-only stream, no room created "
            "per node; the page's input box still posts to the --room MessageBox room).\n"
            "Translations: detail panel has a target-language selector (zh/en/ja) — the page's translate "
            "button calls the DeepSeek chat API and stores the result in `translations` (v_translations; "
            "cached per node+lang, durable across reloads); `translate(ref, lang='zh')` does the same "
            "from the channel.\n"
            "The page bottom input box posts plain text into a MessageBox room (named notice `room`, "
            "default ghost inbox; `--room owner:name` changes it); selection text arrives as `selection`."
        )

    @chan.build.named_notices
    def named_notices() -> dict[str, str]:
        out: dict[str, str] = {}
        url = getattr(surface, "url", "")
        if url:
            out["url"] = url
        viewing = getattr(surface, "viewing", lambda: "")()
        out["viewing"] = viewing or "-"
        selection = getattr(surface, "selection", lambda: "")() if surface is not None else ""
        if selection:
            out["selection"] = selection
        room = getattr(surface, "room", lambda: "")() if surface is not None else ""
        if room:
            out["room"] = room
        unread = store.activity_unread_count()
        recent = store.activity_recent(limit=2, unread_only=True) or store.activity_recent(limit=1)
        if unread or recent:
            parts = []
            for a in recent[-2:]:
                txt = " ".join(str(a.get("text", "")).split())[:60]
                parts.append(f"{a['kind']} {a['addr']} {txt}".strip())
            out["activity"] = f"{unread} unread · " + " · ".join(parts)
        return out

    @chan.build.notice
    def notice() -> str:
        topics = store.topics(days=RETENTION_DAYS)
        if not topics:
            return "no topics yet — open_topic(title) starts one; the page shows the last 5 days"
        return (
            f"{len(topics)} topic(s) in the last {RETENTION_DAYS} days: "
            + " ".join(f"{t.addr}={t.title!r}" for t in topics[-5:])
        )

    def _emit_state(selected: str = "") -> None:
        if surface is None:
            return
        current_topic = getattr(surface, "topic", lambda: "")()
        state = store.state(
            days=surface.days() if hasattr(surface, "days") else RETENTION_DAYS,
            topic=current_topic,
            selected=selected or surface.selected(),
        )
        state["topic"] = current_topic
        surface.push_state(state)

    def _current_topic() -> TopicRow:
        cur = surface.topic() if surface is not None and hasattr(surface, "topic") else ""
        if cur:
            try:
                return store.get_topic(int(str(cur).lstrip("#").split("/")[0]))
            except (StoreError, ValueError):
                pass
        topics = store.topics(days=None)
        if not topics:
            raise ValueError("no current topic — open_topic(title) first")
        return topics[-1]

    @chan.build.command(always_observe=True)
    async def open_topic(title: str, desc: str = "") -> str:
        """Open a new research topic — the root (#N) of one causal graph.

        Topics are the top level of the workbench: the page's left column lists the
        recent ones (5 days by default); all of them stay in the SQLite file. The
        return value is the topic overview: desc + last 8 round entries + todos.

        :param title: one line naming what this exploration is about
        :param desc: optional topic intro (markdown); shown at the top of the page's topic panel
        """
        try:
            topic = store.create_topic(title, desc=desc)
        except StoreError as exc:
            raise ValueError(str(exc)) from exc
        if surface is not None:
            surface.set_topic(topic.addr)
        _emit_state(selected=topic.addr)
        return f"[{_TOOL_PREFIX}] topic {topic.addr} created\n" + _format_topic(store, topic)

    @chan.build.command(always_observe=True)
    async def topic_commit(text: str) -> str:
        """Append one round / commit-like entry to the current topic (address #N@k).

        The page's topic panel shows the latest 8 entries with time + text; open_topic
        returns them as an overview. Use this to record what one round of research found.

        :param text: the round entry — what was done or concluded
        """
        try:
            topic = _current_topic()
            entry = store.add_topic_commit(topic, text, by="ego")
        except StoreError as exc:
            raise ValueError(str(exc)) from exc
        _emit_state()
        return (
            f"[{_TOOL_PREFIX}] topic_commit {entry['addr']} ← {topic.addr}  "
            f"({_fmt_ts(entry['created_at'])})\n  {entry['text']}"
        )

    @chan.build.command(always_observe=True)
    async def todo(text: str) -> str:
        """Add one follow-up todo to the current topic (address #N~id, status open).

        The page's topic panel lists todos; humans tick them (open/done, done_at).
        Mark done via the page or sql(UPDATE todos SET status='done' ... ).

        :param text: one follow-up task
        """
        try:
            topic = _current_topic()
            item = store.add_todo(topic, text, by="ego")
        except StoreError as exc:
            raise ValueError(str(exc)) from exc
        _emit_state()
        return f"[{_TOOL_PREFIX}] todo {item['addr']} [open] ← {topic.addr}\n  {item['text']}"

    @chan.build.command(always_observe=True)
    async def search(ref: str, query: str, count: int = 10) -> str:
        """Search the web for one keyword, attached under `ref` in the causal graph.

        `ref` is the address this search grows from — the topic itself (e.g. "#0") or a
        search/result/detail node on the chain (e.g. "#0/K1", "#0/R2"). It is required:
        a search without a reference breaks the traceable chain.

        :param ref: parent address — "#0" or "#0/K1" / "#0/R2" / "#0/D1"
        :param query: the search query
        :param count: max results (1..50, default 10)
        """
        try:
            topic, parent = store.resolve_ref(ref)
        except StoreError as exc:
            raise ValueError(str(exc)) from exc
        if not web.available():
            raise ValueError("DeepSeek web search unavailable: DEEPSEEK_API_KEY is not set")
        try:
            results = await web.search(query, count=count)
        except DeepSeekWebError as exc:
            raise ValueError(str(exc)) from exc
        search_node, result_nodes = store.add_search(topic, parent, query, results)
        if surface is not None:
            surface.set_topic(topic.addr)
        _emit_state(selected=search_node.addr)
        return _format_search(topic, search_node, result_nodes,
                              parent_addr=parent.addr if parent is not None else topic.addr)

    @chan.build.command(always_observe=True)
    async def read(ref: str, url: str = "") -> str:
        """Fetch a web page into a detail node (D) attached under `ref`.

        With an empty `url`, fetches the page of the referenced result/detail node.
        With a `url`, fetches that URL and attaches the detail node to `ref` (which may
        be the topic or any node — extra pages fetched off-chain land in the graph too).

        :param ref: address to attach under — "#0", "#0/K1", "#0/R2", ...
        :param url: page URL; empty = use the referenced node's url
        """
        try:
            topic, parent = store.resolve_ref(ref)
        except StoreError as exc:
            raise ValueError(str(exc)) from exc
        target = (url or "").strip()
        if not target:
            if parent is None:
                raise ValueError(f"{ref!r} is a topic — give a result/detail address or a url")
            target = parent.url
        if not target:
            raise ValueError(f"node {ref!r} has no url — pass url explicitly")
        if not web.available():
            raise ValueError("DeepSeek web fetch unavailable: DEEPSEEK_API_KEY is not set")
        try:
            page = await web.fetch(target)
        except DeepSeekWebError as exc:
            raise ValueError(str(exc)) from exc
        detail = store.add_detail(topic, parent, target, page.get("content", ""), title=page.get("title", ""))
        if surface is not None:
            surface.set_topic(topic.addr)
        _emit_state(selected=detail.addr)
        content = page.get("content", "")
        excerpt = " ".join(content.split())[:400]
        return (
            f"[{_TOOL_PREFIX}] detail {detail.addr} ← {ref}  {detail.title or target}  ({len(content)} chars)\n"
            f"  {excerpt}"
        )

    @chan.build.command(always_observe=False)
    async def recall(query: str, days: int = 0, limit: int = 20, attach: bool = False) -> str:
        """Search the local SQLite history for topics / searches / results / fetched pages.

        With ``attach=True`` and a current topic, each hit from another place is joined to
        the current topic with an edge (kind='recall', dashed in the graph).
        :param query: text to look for (title, query, url, snippet, summary)
        :param days: only the last N days; 0 = all stored history
        :param limit: at most how many hits
        :param attach: add recall edges from the current topic to the hits
        """
        hits = store.recall(query, days=days if days > 0 else None, limit=limit)
        if attach and hits and surface is not None:
            cur = surface.topic()
            if cur:
                try:
                    cur_topic = store.get_topic(int(cur.lstrip("#").split("/")[0]))
                except (StoreError, ValueError):
                    cur_topic = None
                if cur_topic is not None:
                    for h in hits:
                        store.add_edge(cur_topic, cur_topic.addr, h["addr"], kind="recall",
                                       label="recall · " + str(h.get("day", "")))
                    _emit_state()
        if not hits:
            return f"[{_TOOL_PREFIX}] no stored hit for {query!r}"
        lines = [f"[{_TOOL_PREFIX}] recall {query!r}: {len(hits)} hit(s)"]
        for h in hits:
            lines.append(
                f"  {h['addr']} [{h['kind']}] {h['title'] or h['query'] or h['url']} ({h['day']})"
            )
        return "\n".join(lines)

    @chan.build.command(always_observe=True)
    async def sql(query: str) -> str:
        """Run one whitelisted SQL statement against the research SQLite.

        Schema (see README): tables topics / nodes / edges / pois / node_pois /
        topic_commits / todos / translations / activity + views v_topics / v_nodes /
        v_node_pois / v_topic_commits / v_todos / v_translations / v_activity (each row
        carries addr like '#0/K1', '#0@1', '#0~1').
        Allowed: SELECT (any), UPDATE topics|nodes (desc, importance, next) / pois
        (label, color, desc) / todos (status, text, done_at) ... WHERE ..., INSERT/DELETE
        on edges / pois / node_pois / topic_commits / todos / translations. Everything
        else is refused.
        A write broadcasts the new state to the page.

        :param query: one SQL statement, e.g. SELECT * FROM v_nodes WHERE kind='search'
        """
        try:
            out = store.execute_sql(query)
        except StoreError as exc:
            raise ValueError(str(exc)) from exc
        if out.startswith(("updated", "edges:", "pois:", "node_pois:", "topic_commits:", "todos:",
                           "translations:")):
            _emit_state()
        return f"[{_TOOL_PREFIX}] sql: {out}"

    @chan.build.command(always_observe=True)
    async def view(query: str = "") -> str:
        """Set the graph view to the node addresses a SELECT returns; '' or '*' resets.

        :param query: a SELECT returning node addresses (column addr, or topic+label),
            e.g. SELECT addr FROM v_nodes WHERE importance=1
        """
        try:
            out = store.execute_view(query)
        except StoreError as exc:
            raise ValueError(str(exc)) from exc
        _emit_state()
        return f"[{_TOOL_PREFIX}] {out}"

    @chan.build.command(always_observe=False)
    async def select(ref: str) -> str:
        """Point the web page at a topic/node — the right panel selects it.

        :param ref: "#0" (topic) or "#0/K1" / "#0/R2" / "#0/D1"
        """
        try:
            topic, node = store.resolve_ref(ref)
        except StoreError as exc:
            raise ValueError(str(exc)) from exc
        if surface is not None:
            surface.set_topic(topic.addr)
        target = node.addr if node is not None else topic.addr
        _emit_state(selected=target)
        if node is None:
            return f"[{_TOOL_PREFIX}] selected {target}\n" + _format_topic(store, topic)
        return f"[{_TOOL_PREFIX}] selected {target}"

    @chan.build.command(always_observe=False)
    async def show(days: int = RETENTION_DAYS, topic: str = "") -> str:
        """Set the page's day window (default 5 days) and/or focus one topic.

        :param days: how many recent days the left column shows (0 = all history)
        :param topic: optional topic address to focus ("#0")
        """
        if surface is not None:
            surface.set_days(days if days > 0 else None)
            if topic:
                try:
                    surface.set_topic(store.get_topic(int(topic.lstrip("#").split('/')[0])).addr)
                except (StoreError, ValueError) as exc:
                    raise ValueError(str(exc)) from exc
        _emit_state()
        return f"[{_TOOL_PREFIX}] showing {'all days' if days <= 0 else f'last {days} days'}"

    @chan.build.command(always_observe=True)
    async def activity(limit: int = 20, after: int = 0, mark_read: bool = True) -> str:
        """Pull human page-interaction events (named notice `activity` shows the unread count).

        The page appends an event for every interaction: select / topic / selection / days / poi
        (attach or detach) / poi_create / todo / send / translate / refresh. With after=0 the latest
        `limit` events are returned; with after=<id> only events newer than that id. `mark_read=True`
        clears them from the unread count.

        :param limit: how many events to return (default 20, max 200)
        :param after: cursor — last activity id you already saw (0 = latest page)
        :param mark_read: mark the returned events as read (default True)
        """
        items, remaining = store.activity_list(limit=limit, after=after, mark_read=mark_read)
        if not items:
            return f"[{_TOOL_PREFIX}] activity: no new events ({remaining} unread)"
        lines = [f"[{_TOOL_PREFIX}] activity: {len(items)} event(s) ({remaining} unread left)"]
        for a in items:
            text = " ".join(str(a.get("text", "")).split())[:120]
            lines.append(f"  #{a['id']}  {_fmt_ts(a.get('ts'))}  {a['kind']}  {a['addr']}  {text}".rstrip())
        return "\n".join(lines)

    @chan.build.command(always_observe=True)
    async def translate(ref: str, lang: str = "zh") -> str:
        """Translate a detail/result node into a target language (cached in SQLite).

        Same LLM path the page's translate button uses; the result is stored in `translations`
        (v_translations) and returned. A cached translation is reused without a new LLM call.

        :param ref: node address, e.g. "#0/D1" or "#0/R2"
        :param lang: target language code — zh / en / ja (others map by name; default zh)
        """
        try:
            text, cached = await translate_node(store, web, ref, lang=lang)
        except (StoreError, DeepSeekWebError) as exc:
            raise ValueError(str(exc)) from exc
        _emit_state()
        preview = " ".join(text.split())[:200]
        tag = "cached" if cached else "fresh"
        return f"[{_TOOL_PREFIX}] translation {ref} ({lang_name(lang)}, {tag}, {len(text)} chars)\n  {preview}"

    @chan.build.startup
    async def _startup() -> None:
        if surface is not None:
            await surface.start()
            if hasattr(surface, "remember"):
                state = store.state(days=surface.days(), selected=surface.selected())
                surface.remember(state)
        if matrix is not None and surface is not None:
            try:
                from ghoshell_moss.services.webview import WebViewDeclaration, WebViewServer

                await WebViewServer.serve(
                    matrix,
                    WebViewDeclaration(
                        url=surface.url,
                        title="deepseek web research",
                        description="DeepSeek web search workbench — every keyword, result and fetched page is a traceable node on one causal graph, with a description / page view panel",
                        icon="web research",
                    ),
                )
            except Exception as exc:  # noqa: BLE001 — webview adoption is optional for headless tests
                print(f"[web_research] webview declaration failed: {exc!r}", flush=True)

    @chan.build.close
    async def _close() -> None:
        if surface is not None:
            await surface.stop()

    return chan
