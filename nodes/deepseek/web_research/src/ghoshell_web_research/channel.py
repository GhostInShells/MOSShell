"""The web_research channel — the model's control surface over the research store."""

from __future__ import annotations

import json
from typing import Any

from ghoshell_moss.core.blueprint.channel_builder import new_channel

from .deepseek import DeepSeekWebClient, DeepSeekWebError
from .store import RETENTION_DAYS, NodeRow, ResearchStore, StoreError, TopicRow

_TOOL_PREFIX = "web_research"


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
            "them. The page shows a colour chip per poi — the human clicks a node then a chip to "
            "attach/detach (by='human').\n"
            "The page bottom input box posts plain text into a MessageBox room (named notice `room`, "
            "default ghost inbox; `--room owner:name` changes it); selection text arrives as `selection`. "
            "Translation: the page's 翻译 [中文] button calls the DeepSeek chat API for the selected detail "
            "node — results are pushed to the page only, nothing stored."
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

    @chan.build.command(always_observe=True)
    async def open_topic(title: str) -> str:
        """Open a new research topic — the root (#N) of one causal graph.

        Topics are the top level of the workbench: the page's left column lists the
        recent ones (5 days by default); all of them stay in the SQLite file.

        :param title: one line naming what this exploration is about
        """
        try:
            topic = store.create_topic(title)
        except StoreError as exc:
            raise ValueError(str(exc)) from exc
        if surface is not None:
            surface.set_topic(topic.addr)
        _emit_state(selected=topic.addr)
        return f"[{_TOOL_PREFIX}] topic {topic.addr} created: {topic.title}"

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

        Schema (see README): tables topics / nodes / edges / pois / node_pois + views
        v_topics / v_nodes / v_node_pois (each row carries addr like '#0/K1'). Allowed:
        SELECT (any), UPDATE topics|nodes (desc, importance, next) / pois (label, color,
        desc) ... WHERE ..., INSERT/DELETE on edges / pois / node_pois. Everything else
        is refused. A write broadcasts the new state to the page.

        :param query: one SQL statement, e.g. SELECT * FROM v_nodes WHERE kind='search'
        """
        try:
            out = store.execute_sql(query)
        except StoreError as exc:
            raise ValueError(str(exc)) from exc
        if out.startswith(("updated", "edges:")):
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
