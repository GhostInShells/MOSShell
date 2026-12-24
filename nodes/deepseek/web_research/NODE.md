---
name: 'deepseek_web_research'
description: 'DeepSeek web research — search + fetch pages as a traceable causal graph of topics, keywords, results and detail pages; SQLite keeps the full trail, the page shows the recent 5 days with a description/view panel'
category: deepseek
singleton: false
exec:
  command: python
  args: main.py
---

The DeepSeek web research workbench turns "search the web" into a traceable
exploration. It calls DeepSeek's official Search and Fetch APIs (`/v1/tools/search`,
`/v1/tools/fetch`, `DEEPSEEK_API_KEY`) and stores every topic, keyword, result,
fetched page and edge in one local SQLite file.

**Addressing is the model.** A topic is `#N`; a search node is `#N/K<k>`, a result
`#N/R<r>`, a fetched page `#N/D<d>`. `search(ref, query)` always carries a `ref`
(the topic or a node on the chain) and returns self-explanatory coordinates;
`read("#0/R1")` fetches that page into a fetched detail node.

**SQLite is the base; the channel is thin.** `sql(query)` runs SELECTs (incl. views
`v_topics` / `v_nodes` / `v_node_pois` / `v_topic_commits` / `v_todos` /
`v_translations` / `v_activity`) and whitelisted writes (`UPDATE topics|nodes SET
desc / importance / next ...`, `UPDATE pois ...`, `UPDATE todos SET status|text|done_at
...`, INSERT/DELETE on `edges` / `pois` / `node_pois` / `topic_commits` / `todos` /
`translations`). `desc` is authored by the ghost, `importance` defaults to false (graph
glows when marked), `next` marks what to search next. `view(sql)` sets the graph to the
node addresses a SELECT returns. Edges with `kind='recall'` join time-recalled nodes to
the topic as dashed edges. **POI tags**: `pois` is the tag vocabulary (ghost writes with
SQL, human can create from the detail panel), `node_pois` nails tags to nodes — the page
shows colour chips; the human selects a node and clicks a chip to attach/detach;
top-left chips filter the graph.

**Activity stream.** Every human interaction on the page (select / topic / selection /
days / poi / poi_create / todo / send / translate / refresh) goes into the SQLite
`activity` log; the named notice `activity` shows unread count + latest summaries and
`activity(limit=20, after=0, mark_read=True)` pulls self-explanatory lines. No per-node
MessageBox room is created; the page input box still posts to the `--room` room.

**Topic rounds & follow-ups.** `open_topic(title, desc='')` takes an intro and returns
the overview; `topic_commit(text)` appends a round/commit-like entry (`#N@k`), `todo(text)`
adds a follow-up task (`#N~id`). Selecting a topic shows intro, the latest 8 commits
(time + text) and the todo list (humans tick open todos → done/done_at).

**The page** is a point-of-interest graph: topic centre shows its label, search nodes
show their search labels, result/detail satellites show no label (hover = desc card;
click = enlarge + right panel); clicking a search node focuses the canvas and softly
lights neighbouring search nodes; read/unread badge per fetched page with a legend at
the graph bottom (`✓ 已读 — ghost 在本节点生命周期 fetch 过` / `○ 未读 — 尚未 fetch`);
the URL line is itself a link. The graph uses a seeded elliptical hierarchical layout
with force refinement, and the top-right `⟳ 刷新画布` button re-runs it and refreshes
state. Right panel renders ego-authored desc / markdown, POI chips + `+ 新建 POI`,
and a target-language selector + 翻译 button (DeepSeek chat; cached in `translations`
and readable via `v_translations` / `translate(ref, lang)`). Page selection goes to the
`selection` named notice (`viewing` = selected node). The canvas-bottom input box posts
plain text into a MessageBox room (named notice `room`; default the ghost's inbox,
`--room owner:name` overrides).

Run: `moss nodes run nodes/deepseek/web_research`. The port is ephemeral by default —
read `url` from the channel notice. `--db <path>` (or `MOSS_WEB_RESEARCH_DB`) chooses
the SQLite file (default: `data/web_research.sqlite3` under this node); `--room
owner:name` (or `MOSS_WEB_RESEARCH_ROOM`) sets the page input's target room (default
`ghost/<ghost_name>`). See README.md for the schema and SQL examples.
