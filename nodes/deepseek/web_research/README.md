# DeepSeek Web Research

A traceable search + read-page workbench node. It wraps DeepSeek's official web
tools (`POST /v1/tools/search`, `POST /v1/tools/fetch`) and stores every topic,
keyword, result, fetched page and graph edge in one local SQLite file, then draws
the exploration as a causal **point-of-interest graph**.

## Shape

```
#0            topic — the root of one exploration
#0/K1         a search (keyword), attached to the topic or a node on the chain
#0/R3         a search result spawned under its search node
#0/D2         a fetched page (detail), attached to whatever node it came from
#0@1          a topic round / commit-like entry (topic_commits)
#0~2          a follow-up todo (todos)
```

- **Reference is mandatory.** `search(ref, query)` requires `ref`: `#0` for a new
  thread, or any node address on the chain (`#0/K1`, `#0/R2`, ...) for a follow-up.
  `search` returns self-explanatory coordinates (`#0/R1  title  url`); `read("#0/R1")`
  fetches that page into a detail node — no url needed.
- **SQLite is the base.** Channel commands are thin conveniences + human interaction;
  the ghost drives data with SQL: `sql(query)` and `view(sql)`.
- **desc is authored by the ghost.** `nodes.desc` / `topics.desc` override the store's
  automatic fallback description.
- **importance** is false by default; mark it (SQL) and the graph glows.
- **read / unread icon**: a result/detail is `read` once fetched during this node's
  lifetime (`state.nodes[].read`).
- **view(sql)** limits the graph to the node addresses a SELECT returns (`''`/`*`
  resets). **edges** rows join extra nodes to a topic — `kind='recall'` renders as a
  dashed edge to the topic with its label (time recall without a direct causal edge).
- **POI tags (human-in-the-loop)**: `pois` is the tag vocabulary, `node_pois` nails
  tags onto nodes. Both ghost (SQL) and human can create tags: the detail panel's
  `+ 新建 POI` form (label / color / desc) creates one with `created_by='human'` and
  attaches it to the selected node; the chips in the detail panel attach/detach
  (`by='human'`). Chips at the graph's top-left filter the graph.
- **Page activity stream**: every human interaction on the page (`select`, `topic`,
  `selection`, `days`, `poi`, `poi_create`, `todo`, `send`, `translate`, `refresh`)
  is appended to the SQLite `activity` table (rolling 500 rows, view `v_activity`).
  The named notice `activity` shows the unread count + latest 1–2 summaries;
  `activity(limit=20, after=0, mark_read=True)` pulls the lines and clears the unread
  count. No per-node MessageBox room is created — the page input box still posts to
  the configured `--room` room.
- **Topic rounds & todos**: `open_topic(title, desc='')` takes a topic intro and returns
  the overview (desc + last 8 commits + todos). `topic_commit(text)` appends one round /
  commit-like entry to the current topic (`#N@k`, by ego); `todo(text)` adds a follow-up
  task (`#N~id`, status open). The page's topic panel shows desc + the latest 8 commits
  (time + text) + todos (open ones clickable; humans tick them → `status='done'`,
  `done_at`; done ones greyed/struck). `topic_commits` / `todos` are also SQL-writable.
- **Page input box → MessageBox room**: the page's canvas-bottom plain-text input
  posts to a room (default: the ghost's inbox `ghost/<ghost_name>`; `--room owner:name`
  changes it). Responses are ordinary messages in that room.
- **Translate (cache in SQLite)**: on a detail node the right panel offers a target
  language selector (中文 / English / 日本語 / 한국어) + translate button — the backend
  calls the DeepSeek chat API (`chat/completions`, `DEEPSEEK_CHAT_MODEL` /
  `DEEPSEEK_CHAT_BASE_URL` overridable) and stores the result in `translations`
  (unique per node+lang, view `v_translations`, durable across reloads). Asking for the
  same (node, lang) again returns the cached translation without a new LLM call.
  `translate(ref, lang='zh')` does the same from the channel.

## SQLite schema

```sql
topics(id, seq, title, desc, importance, created_at, day)
nodes(id, topic_id, parent_id, kind[search|result|detail], seq, label,
      query, title, url, snippet, summary, content, site_name, date,
      desc, importance, next, created_at, day)
edges(id, topic_id, src, dst, kind, label, created_at)   -- UNIQUE(topic_id, src, dst, kind)
pois(id, label, color, desc, topic_id, created_by, created_at)   -- topic_id NULL = global
node_pois(id, node_id, poi_id, by, at)                           -- UNIQUE(node_id, poi_id)
topic_commits(id, topic_id, seq, text, by, created_at)           -- seq 0 on INSERT = next per-topic seq
todos(id, topic_id, text, status, by, created_at, done_at)       -- status 'open' | 'done'
translations(id, node_id, lang, text, created_at)                -- UNIQUE(node_id, lang) — LLM cache
activity(id, ts, kind, addr, text, read)                          -- rolling 500 human page events

-- convenience views (addr like '#0/K1'):
v_topics(addr, seq, title, desc, importance, created_at, day)
v_nodes(addr, id, topic_seq, topic, kind, seq, label, parent_id, query, title, url,
        snippet, summary, site_name, date, desc, importance, next, created_at, day)
v_node_pois(addr, node_id, topic_seq, topic, node_label, poi_id, poi_label,
            poi_color, poi_desc, by, at)
v_topic_commits(addr '#0@1', id, topic_id, topic, seq, text, by, created_at, day)
v_todos(addr '#0~1', id, topic_id, topic, text, status, by, created_at, done_at)
v_translations(addr '#0/D1@en', id, node_id, node, topic, lang, chars, text, created_at)
v_activity(ref '#1', id, at, kind, addr, text, read)
```

`sql(query)` accepts one statement:
- `SELECT` / `WITH` / `EXPLAIN` (any);
- `UPDATE topics|nodes SET ... WHERE ...` — only `desc`, `importance`, `next` are writable
  (topics: `desc`, `importance`); `WHERE` is required;
- `UPDATE pois SET label|color|desc ... WHERE ...`;
- `UPDATE todos SET status|text|done_at ... WHERE ...`;
- `INSERT` / `DELETE` on `edges`, `pois`, `node_pois`, `topic_commits`, `todos` and
  `translations`.
Everything else is refused.

Examples:

```sql
SELECT addr, kind, label FROM v_nodes WHERE kind='search'
UPDATE nodes SET importance=1 WHERE label='K1' AND topic_id=(SELECT id FROM topics WHERE seq=0)
UPDATE nodes SET desc='我写的说明' WHERE addr='#0/R1'
INSERT INTO edges(topic_id,src,dst,kind,label) VALUES (
  (SELECT id FROM topics WHERE seq=0), '#0', '#2/K1', 'recall', 'recall · 12-22')
-- POI tags
INSERT INTO pois(label, color, desc, created_by) VALUES ('值得探索', '#ffd666', '下一步看这些', 'ghost')
INSERT INTO node_pois(node_id, poi_id, by)
  SELECT n.id, p.id, 'ghost' FROM v_nodes n, pois p WHERE n.addr='#0/K1' AND p.label='值得探索'
SELECT * FROM v_node_pois
-- topic rounds / todos (topic_commits.seq defaults to next per-topic seq)
INSERT INTO topic_commits(topic_id, text, by) VALUES (
  (SELECT id FROM topics WHERE seq=0), '第一轮：找到官方文档', 'ego')
INSERT INTO todos(topic_id, text, by) VALUES ((SELECT id FROM topics WHERE seq=0), '读 rate limit 文档', 'ego')
UPDATE todos SET status='done', done_at=strftime('%s','now') WHERE id=2
SELECT addr, seq, text FROM v_topic_commits ORDER BY seq
```

`view(sql)` takes a SELECT returning node addresses (a column `addr`, or `topic`+`label`,
or a single column), e.g. `SELECT addr FROM v_nodes WHERE importance=1`.

## Page

- left: topic list (recent 5 days by default; the one 「显示最近 5 天」 selector lives on
  the graph; all days stay in SQLite)
- middle: D3 causal graph — topic centre shows its **topic label**, search nodes show
  their **search label**; result/detail satellites show no label (hover = desc card);
  clicking a result/detail enlarges it and opens the right panel; clicking a search node
  focuses/zooms the canvas, softly lights neighbouring search nodes and shows its longer
  desc; important nodes glow; recalled nodes join by dashed edges to the topic.
- right: 描述 (markdown; ego-authored desc wins, else store fallback) — the URL line
  itself is a link (opens in a new window); read/unread and important badges; POI
  badges and a POI picker (`+ 新建 POI` creates a human POI and attaches it to the
  selected node); a detail node has a target-language selector + 翻译 button
  (DeepSeek chat; results stored in `translations` and shown after reload);
  page selection is reported as the `selection` named notice (`viewing` = selected
  node); bottom safe area for the screen's voice controls. Selecting a topic shows:
  intro (topics.desc), the latest 8 round entries (time + text), and the todo list
  (click to toggle done via the WS `todo` frame; done items greyed).
- legend at the bottom of the graph explains the read/unread marks: `✓ 已读 — ghost
  在本节点生命周期 fetch 过` / `○ 未读 — 尚未 fetch`; the badge carries an SVG `<title>`
  tooltip, brightens on node hover, and the hover card repeats the status in Chinese
  (`✓ 已读` / `○ 未读`).
- POI chips sit at the graph's top-left and act as a **filter**: click one or more chips
  (multi-select, union, highlighted; click again to toggle, all-off = show everything)
  and only nodes carrying a selected POI stay bright, the rest dim (edges/labels follow);
  a `清除筛选` chip clears the filter. Attaching/detaching and creating POIs happens in
  the right-hand detail panel's POI chips (human tagging stays there).
- graph layout: a seeded elliptical hierarchical layout (topic centre → search ring →
  result/detail outer ring, each branch in its own angular sector) refined by force
  simulation (charge / link / collide / soft ellipse); the top-right `⟳ 刷新画布` button
  re-runs the layout, resets the zoom and asks the backend for a fresh snapshot
  (recorded as an `activity` refresh event).
- the canvas-bottom input box posts plain text into the MessageBox room shown at its left.

## Channel verbs

| verb | what |
| --- | --- |
| `open_topic(title, desc="")` | create a topic `#N` (returns desc + last 8 commits + todos) |
| `search(ref, query, count=10)` | one Search API call; stores K node + R nodes |
| `read(ref, url="")` | one Fetch API call → D node (coordinate `#0/R1` or explicit url) |
| `select(ref)` | point the page's right panel at a topic/node (human side sees `viewing`) |
| `sql(query)` | whitelisted SQL (see above) |
| `view(query="")` | set/reset the graph view by a SELECT of node addresses |
| `show(days=5, topic="")` | set the page's day window / focused topic |
| `recall(query, days=0, limit=20, attach=False)` | search SQLite history; `attach=True` adds `recall` edges to the current topic |
| `topic_commit(text)` / `todo(text)` | append a topic round entry (`#N@k`) / follow-up todo (`#N~id`) |
| `activity(limit=20, after=0, mark_read=True)` | pull the human page-interaction stream; marks returned events read |
| `translate(ref, lang="zh")` | translate a node into a language (cached in `translations`) |

Named notices: `url`, `viewing` (selected node/topic), `selection` (text selected in the
right panel), `room` (the MessageBox room the page input box posts to), `activity`
(unread count + latest 1–2 interaction summaries).

## Run

`moss nodes run nodes/deepseek/web_research` — needs `DEEPSEEK_API_KEY`. The port
is ephemeral; read `url` from the channel notice. `--db <path>` (or
`MOSS_WEB_RESEARCH_DB`) chooses the SQLite file (default `data/web_research.sqlite3`);
`--room owner:name` (or `MOSS_WEB_RESEARCH_ROOM`) sets the page input's target room,
default `ghost/<ghost_name>` (the ghost's inbox). `DEEPSEEK_CHAT_MODEL` (default
`deepseek-flash`) / `DEEPSEEK_CHAT_BASE_URL` override the translation LLM call.

Tests: `python -m pytest tests -q` from this directory.
