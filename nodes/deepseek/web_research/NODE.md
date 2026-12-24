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
`v_topics` / `v_nodes` / `v_node_pois`) and whitelisted writes (`UPDATE topics|nodes
SET desc / importance / next ...`, `UPDATE pois ...`, INSERT/DELETE on `edges` /
`pois` / `node_pois`). `desc` is authored by the ghost, `importance` defaults to
false (graph glows when marked), `next` marks what to search next. `view(sql)` sets
the graph to the node addresses a SELECT returns. Edges with `kind='recall'` join
time-recalled nodes to the topic as dashed edges. **POI tags**: `pois` is the tag
vocabulary (ghost writes with SQL), `node_pois` nails tags to nodes — the page shows
colour chips; the human selects a node and clicks a chip to attach/detach.

**The page** is a point-of-interest graph: topic centre shows its label, search nodes
show their search labels, result/detail satellites show no label (hover = desc card;
click = enlarge + right panel); clicking a search node focuses the canvas and softly
lights neighbouring search nodes; read/unread badge per fetched page with a legend at
the graph bottom (`✓ 已读 — ghost 在本节点生命周期 fetch 过` / `○ 未读 — 尚未 fetch`);
the URL line is itself a link. Right panel renders ego-authored desc / markdown, a
detail node offers 翻译 [中文] (DeepSeek chat, page-only), and page selection goes to
the `selection` named notice (`viewing` = selected node). The footer input box posts
plain text into a MessageBox room (named notice `room`; default the ghost's inbox,
`--room owner:name` overrides).

Run: `moss nodes run nodes/deepseek/web_research`. The port is ephemeral by default —
read `url` from the channel notice. `--db <path>` (or `MOSS_WEB_RESEARCH_DB`) chooses
the SQLite file (default: `data/web_research.sqlite3` under this node); `--room
owner:name` (or `MOSS_WEB_RESEARCH_ROOM`) sets the page input's target room (default
`ghost/<ghost_name>`). See README.md for the schema and SQL examples.
