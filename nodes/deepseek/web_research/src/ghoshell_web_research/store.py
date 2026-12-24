"""SQLite store for the DeepSeek web research workbench.

Every exploration is a **topic** (#0, #1, ...); inside a topic every search,
result and fetched page is a **node** with an addressable label:

    #0          topic
    #0/K1       a search (keyword) node — always bound to a parent (topic or node)
    #0/R3       a result node spawned under a search node
    #0/D2       a fetched detail page (attached to whatever node it came from)

All rows carry `created_at` + a local `day` (YYYY-MM-DD) so the page can show the
recent window (5 days by default) while the SQLite file keeps every day for later
recall. Parent references are stored so the causal chain replays as a graph.
"""

from __future__ import annotations

import os
import sqlite3
import time
from dataclasses import dataclass
from datetime import date as _date, datetime
from pathlib import Path
from typing import Any, Iterable

RETENTION_DAYS = 5
"Page default window: topics from the last N local days. All rows stay in the DB."

_KIND_PREFIX = {"search": "K", "result": "R", "detail": "D"}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS topics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    seq INTEGER NOT NULL UNIQUE,
    title TEXT NOT NULL,
    created_at REAL NOT NULL,
    day TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS nodes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic_id INTEGER NOT NULL REFERENCES topics(id),
    parent_id INTEGER REFERENCES nodes(id),
    kind TEXT NOT NULL CHECK (kind IN ('search', 'result', 'detail')),
    seq INTEGER NOT NULL,
    label TEXT NOT NULL,
    query TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    url TEXT NOT NULL DEFAULT '',
    snippet TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL DEFAULT '',
    site_name TEXT NOT NULL DEFAULT '',
    date TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    day TEXT NOT NULL,
    UNIQUE(topic_id, label)
);
CREATE INDEX IF NOT EXISTS idx_nodes_topic ON nodes(topic_id);
CREATE INDEX IF NOT EXISTS idx_nodes_parent ON nodes(parent_id);
CREATE INDEX IF NOT EXISTS idx_nodes_day ON nodes(day);
CREATE TABLE IF NOT EXISTS edges (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic_id INTEGER NOT NULL REFERENCES topics(id),
    src TEXT NOT NULL,
    dst TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'note',
    label TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    UNIQUE(topic_id, src, dst, kind)
);
CREATE TABLE IF NOT EXISTS pois (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    label TEXT NOT NULL,
    color TEXT NOT NULL DEFAULT '',
    desc TEXT NOT NULL DEFAULT '',
    topic_id INTEGER REFERENCES topics(id),
    created_by TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL DEFAULT (strftime('%s','now'))
);
CREATE TABLE IF NOT EXISTS node_pois (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    node_id INTEGER NOT NULL REFERENCES nodes(id),
    poi_id INTEGER NOT NULL REFERENCES pois(id),
    by TEXT NOT NULL DEFAULT '',
    at REAL NOT NULL DEFAULT (strftime('%s','now')),
    UNIQUE(node_id, poi_id)
);
CREATE INDEX IF NOT EXISTS idx_node_pois_node ON node_pois(node_id);
CREATE INDEX IF NOT EXISTS idx_node_pois_poi ON node_pois(poi_id);
CREATE TABLE IF NOT EXISTS topic_commits (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic_id INTEGER NOT NULL REFERENCES topics(id),
    seq INTEGER NOT NULL DEFAULT 0,
    text TEXT NOT NULL,
    by TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL DEFAULT (strftime('%s','now'))
);
CREATE INDEX IF NOT EXISTS idx_topic_commits_topic ON topic_commits(topic_id);
CREATE TRIGGER IF NOT EXISTS trg_topic_commits_seq AFTER INSERT ON topic_commits
WHEN NEW.seq = 0
BEGIN
    UPDATE topic_commits SET seq = (
        SELECT COALESCE(MAX(seq), 0) + 1 FROM topic_commits
        WHERE topic_id = NEW.topic_id AND id < NEW.id
    ) WHERE id = NEW.id;
END;
CREATE TABLE IF NOT EXISTS todos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic_id INTEGER NOT NULL REFERENCES topics(id),
    text TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    by TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL DEFAULT (strftime('%s','now')),
    done_at REAL
);
CREATE INDEX IF NOT EXISTS idx_todos_topic ON todos(topic_id);
CREATE TABLE IF NOT EXISTS translations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    node_id INTEGER NOT NULL REFERENCES nodes(id),
    lang TEXT NOT NULL,
    text TEXT NOT NULL,
    created_at REAL NOT NULL DEFAULT (strftime('%s','now')),
    UNIQUE(node_id, lang)
);
CREATE INDEX IF NOT EXISTS idx_translations_node ON translations(node_id);
CREATE TABLE IF NOT EXISTS activity (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL DEFAULT (strftime('%s','now')),
    kind TEXT NOT NULL,
    addr TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL DEFAULT '',
    read INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_activity_read ON activity(read, id);
"""


def local_day(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d")


def recent_days(days: int, *, now: float | None = None) -> list[str]:
    """The day labels of the last `days` local days (today first)."""
    today = _date.fromtimestamp(now if now is not None else time.time())
    out: list[str] = []
    for i in range(max(1, int(days))):
        d = today.fromordinal(today.toordinal() - i)
        out.append(d.isoformat())
    return out


@dataclass
class TopicRow:
    id: int
    seq: int
    title: str
    created_at: float
    day: str
    desc: str = ""
    importance: bool = False

    @property
    def addr(self) -> str:
        return f"#{self.seq}"


@dataclass
class NodeRow:
    id: int
    topic_id: int
    topic_seq: int
    parent_id: int | None
    parent_label: str
    kind: str
    seq: int
    label: str
    query: str
    title: str
    url: str
    snippet: str
    summary: str
    site_name: str
    date: str
    created_at: float
    day: str
    desc: str = ""
    importance: bool = False
    next: bool = False

    @property
    def addr(self) -> str:
        return f"#{self.topic_seq}/{self.label}"


class StoreError(LookupError):
    """Address not found, or a reference cannot have the requested operation."""


class ResearchStore:
    """One SQLite file holds every topic and node."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._migrate()
        self._conn.commit()
        self._read_ids: set[int] = set()
        """Node ids fetched/read during this node process lifetime (the read/unread icon)."""
        self._view_addrs: set[str] | None = None
        """Current graph view (addresses) set by view(sql); None = show everything."""
        self._view_sql: str = ""

    def _migrate(self) -> None:
        """Bring an older SQLite file up to the current columns, then (re)create views."""
        def cols(table: str) -> set[str]:
            return {r["name"] for r in self._conn.execute(f"PRAGMA table_info({table})").fetchall()}

        def add(table: str, name: str, ddl: str) -> None:
            if name not in cols(table):
                self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")

        add("topics", "desc", "TEXT NOT NULL DEFAULT ''")
        add("topics", "importance", "INTEGER NOT NULL DEFAULT 0")
        add("nodes", "desc", "TEXT NOT NULL DEFAULT ''")
        add("nodes", "importance", "INTEGER NOT NULL DEFAULT 0")
        add("nodes", "next", "INTEGER NOT NULL DEFAULT 0")
        self._conn.execute("DROP VIEW IF EXISTS v_topics")
        self._conn.execute("DROP VIEW IF EXISTS v_nodes")
        self._conn.execute(
            "CREATE VIEW v_topics AS SELECT '#' || seq AS addr, seq, title, desc, importance, "
            "created_at, day FROM topics"
        )
        self._conn.execute("DROP VIEW IF EXISTS v_node_pois")
        self._conn.execute(
            "CREATE VIEW v_node_pois AS SELECT '#' || t.seq || '/' || n.label AS addr, "
            "n.id AS node_id, t.seq AS topic_seq, '#' || t.seq AS topic, n.label AS node_label, "
            "p.id AS poi_id, p.label AS poi_label, p.color AS poi_color, p.desc AS poi_desc, "
            "np.by AS by, np.at AS at FROM node_pois np "
            "JOIN nodes n ON n.id = np.node_id JOIN topics t ON t.id = n.topic_id "
            "JOIN pois p ON p.id = np.poi_id"
        )
        self._conn.execute("DROP VIEW IF EXISTS v_topic_commits")
        self._conn.execute(
            "CREATE VIEW v_topic_commits AS SELECT '#' || t.seq || '@' || c.seq AS addr, "
            "c.id, c.topic_id, '#' || t.seq AS topic, c.seq, c.text, c.by, c.created_at, "
            "date(c.created_at, 'unixepoch', 'localtime') AS day "
            "FROM topic_commits c JOIN topics t ON t.id = c.topic_id"
        )
        self._conn.execute("DROP VIEW IF EXISTS v_todos")
        self._conn.execute(
            "CREATE VIEW v_todos AS SELECT '#' || t.seq || '~' || td.id AS addr, "
            "td.id, td.topic_id, '#' || t.seq AS topic, td.text, td.status, td.by, "
            "td.created_at, td.done_at FROM todos td JOIN topics t ON t.id = td.topic_id"
        )
        self._conn.execute("DROP VIEW IF EXISTS v_translations")
        self._conn.execute(
            "CREATE VIEW v_translations AS SELECT '#' || t.seq || '/' || n.label || '@' || tr.lang AS addr, "
            "tr.id, tr.node_id, '#' || t.seq || '/' || n.label AS node, '#' || t.seq AS topic, "
            "tr.lang, length(tr.text) AS chars, tr.text, tr.created_at FROM translations tr "
            "JOIN nodes n ON n.id = tr.node_id JOIN topics t ON t.id = n.topic_id"
        )
        self._conn.execute("DROP VIEW IF EXISTS v_activity")
        self._conn.execute(
            "CREATE VIEW v_activity AS SELECT '#' || id AS ref, id, "
            "datetime(ts, 'unixepoch', 'localtime') AS at, kind, addr, text, read FROM activity"
        )
        self._conn.execute(
            "CREATE VIEW v_nodes AS SELECT '#' || t.seq || '/' || n.label AS addr, n.id, "
            "t.seq AS topic_seq, '#' || t.seq AS topic, n.kind, n.seq, n.label, n.parent_id, "
            "n.query, n.title, n.url, n.snippet, n.summary, n.site_name, n.date, n.desc, "
            "n.importance, n.next, n.created_at, n.day "
            "FROM nodes n JOIN topics t ON t.id = n.topic_id"
        )

    def close(self) -> None:
        self._conn.close()

    # -- topics -----------------------------------------------------------

    def create_topic(self, title: str, *, desc: str = "", now: float | None = None) -> TopicRow:
        title = (title or "").strip()
        if not title:
            raise StoreError("topic title is empty")
        ts = time.time() if now is None else float(now)
        cur = self._conn.execute("SELECT COALESCE(MAX(seq), -1) + 1 AS nxt FROM topics")
        seq = int(cur.fetchone()["nxt"])
        cur = self._conn.execute(
            "INSERT INTO topics(seq, title, desc, created_at, day) VALUES (?, ?, ?, ?, ?)",
            (seq, title, (desc or "").strip(), ts, local_day(ts)),
        )
        self._conn.commit()
        return TopicRow(cur.lastrowid, seq, title, ts, local_day(ts), (desc or "").strip())

    def topics(self, *, days: int | None = RETENTION_DAYS, now: float | None = None) -> list[TopicRow]:
        if days is None:
            rows = self._conn.execute("SELECT * FROM topics ORDER BY created_at ASC").fetchall()
        else:
            wanted = recent_days(days, now=now)
            marks = ",".join("?" for _ in wanted)
            rows = self._conn.execute(
                f"SELECT * FROM topics WHERE day IN ({marks}) ORDER BY created_at ASC", wanted
            ).fetchall()
        return [TopicRow(r["id"], r["seq"], r["title"], r["created_at"], r["day"],
                         r["desc"] or "", bool(r["importance"])) for r in rows]

    def get_topic(self, seq: int) -> TopicRow:
        row = self._conn.execute("SELECT * FROM topics WHERE seq = ?", (int(seq),)).fetchone()
        if row is None:
            raise StoreError(f"no topic #{seq}")
        return TopicRow(row["id"], row["seq"], row["title"], row["created_at"], row["day"],
                        row["desc"] or "", bool(row["importance"]))

    # -- refs -------------------------------------------------------------

    def resolve_ref(self, ref: str) -> tuple[TopicRow, NodeRow | None]:
        """Parse '#N' or '#N/K3' / '#N/R2' / '#N/D1' into (topic, node|None)."""
        raw = (ref or "").strip()
        if raw.startswith("#"):
            raw = raw[1:]
        if "/" in raw:
            topic_part, label = raw.split("/", 1)
        else:
            topic_part, label = raw, ""
        if not topic_part.isdigit():
            raise StoreError(f"bad ref {ref!r} — expected #N or #N/K1 (topic #N)")
        topic = self.get_topic(int(topic_part))
        if not label:
            return topic, None
        row = self._conn.execute(
            "SELECT * FROM nodes WHERE topic_id = ? AND label = ?", (topic.id, label)
        ).fetchone()
        if row is None:
            raise StoreError(f"no node {ref!r} in topic {topic.addr}")
        return topic, self._node(row)

    def _node(self, row: sqlite3.Row) -> NodeRow:
        parent_label = ""
        if row["parent_id"] is not None:
            prow = self._conn.execute("SELECT label FROM nodes WHERE id = ?", (row["parent_id"],)).fetchone()
            if prow is not None:
                parent_label = prow["label"]
        topic_seq = self._conn.execute("SELECT seq FROM topics WHERE id = ?", (row["topic_id"],)).fetchone()["seq"]
        return NodeRow(
            id=row["id"], topic_id=row["topic_id"], topic_seq=topic_seq,
            parent_id=row["parent_id"], parent_label=parent_label,
            kind=row["kind"], seq=row["seq"], label=row["label"],
            query=row["query"], title=row["title"], url=row["url"],
            snippet=row["snippet"], summary=row["summary"], site_name=row["site_name"],
            date=row["date"], created_at=row["created_at"], day=row["day"],
            desc=row["desc"] or "", importance=bool(row["importance"]), next=bool(row["next"]),
        )

    def node_by_id(self, node_id: int) -> NodeRow:
        row = self._conn.execute("SELECT * FROM nodes WHERE id = ?", (int(node_id),)).fetchone()
        if row is None:
            raise StoreError(f"no node id {node_id}")
        return self._node(row)

    # -- nodes ------------------------------------------------------------

    def _next_node_seq(self, topic_id: int, kind: str) -> tuple[int, str]:
        cur = self._conn.execute(
            "SELECT COALESCE(MAX(seq), 0) + 1 AS nxt FROM nodes WHERE topic_id = ? AND kind = ?",
            (topic_id, kind),
        )
        seq = int(cur.fetchone()["nxt"])
        return seq, f"{_KIND_PREFIX[kind]}{seq}"

    def add_search(
            self, topic: TopicRow, parent: NodeRow | None, query: str,
            results: Iterable[dict[str, Any]], *, now: float | None = None,
    ) -> tuple[NodeRow, list[NodeRow]]:
        """Store one search node and its result child nodes. Returns (search, results)."""
        query = (query or "").strip()
        if not query:
            raise StoreError("search query is empty")
        ts = time.time() if now is None else float(now)
        day = local_day(ts)
        seq, label = self._next_node_seq(topic.id, "search")
        cur = self._conn.execute(
            "INSERT INTO nodes(topic_id, parent_id, kind, seq, label, query, title, created_at, day) "
            "VALUES (?, ?, 'search', ?, ?, ?, ?, ?, ?)",
            (topic.id, parent.id if parent is not None else None, seq, label, query, query, ts, day),
        )
        search_id = cur.lastrowid
        result_nodes: list[NodeRow] = []
        for item in results:
            url = str(item.get("url", "") or "")
            if not url:
                continue
            rseq, rlabel = self._next_node_seq(topic.id, "result")
            rcur = self._conn.execute(
                "INSERT INTO nodes(topic_id, parent_id, kind, seq, label, title, url, snippet, summary, "
                "site_name, date, created_at, day) VALUES (?, ?, 'result', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    topic.id, search_id, rseq, rlabel,
                    str(item.get("title", "") or ""), url,
                    str(item.get("snippet", "") or ""), str(item.get("summary", "") or ""),
                    str(item.get("site_name", "") or ""), str(item.get("date", "") or ""),
                    ts, day,
                ),
            )
            result_nodes.append(self.node_by_id(rcur.lastrowid))
        self._conn.commit()
        return self.node_by_id(search_id), result_nodes

    def add_detail(
            self, topic: TopicRow, parent: NodeRow | None, url: str,
            content: str, *, title: str = "", now: float | None = None,
    ) -> NodeRow:
        """Store one fetched page (Markdown) as a detail node under `parent` (or the topic)."""
        url = (url or "").strip()
        if not url:
            raise StoreError("detail url is empty")
        ts = time.time() if now is None else float(now)
        seq, label = self._next_node_seq(topic.id, "detail")
        cur = self._conn.execute(
            "INSERT INTO nodes(topic_id, parent_id, kind, seq, label, title, url, summary, content, "
            "created_at, day) VALUES (?, ?, 'detail', ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                topic.id, parent.id if parent is not None else None, seq, label,
                title or url, url, (content or "")[:400], content or "", ts, local_day(ts),
            ),
        )
        self._conn.commit()
        detail_id = cur.lastrowid
        self._read_ids.add(detail_id)
        if parent is not None:
            self._read_ids.add(parent.id)
        return self.node_by_id(detail_id)

    # -- topic commits / todos ---------------------------------------------

    def add_topic_commit(self, topic: TopicRow, text: str, *, by: str = "ego",
                         now: float | None = None) -> dict[str, Any]:
        """Append one round/commit entry to a topic; returns the v_topic_commits row."""
        text = (text or "").strip()
        if not text:
            raise StoreError("topic_commit text is empty")
        ts = time.time() if now is None else float(now)
        cur = self._conn.execute(
            "SELECT COALESCE(MAX(seq), 0) + 1 AS nxt FROM topic_commits WHERE topic_id = ?",
            (topic.id,),
        )
        seq = int(cur.fetchone()["nxt"])
        ins = self._conn.execute(
            "INSERT INTO topic_commits(topic_id, seq, text, by, created_at) VALUES (?, ?, ?, ?, ?)",
            (topic.id, seq, text, str(by or "ego"), ts),
        )
        self._conn.commit()
        return {"id": ins.lastrowid, "topic_id": topic.id, "topic": topic.addr, "seq": seq,
                "addr": f"{topic.addr}@{seq}", "text": text, "by": str(by or "ego"),
                "created_at": ts, "day": local_day(ts)}

    def topic_commits(self, topic_id: int, limit: int | None = None) -> list[dict[str, Any]]:
        """Commit entries of a topic, oldest -> newest; with `limit`, the most recent N."""
        if limit is None:
            rows = self._conn.execute(
                "SELECT * FROM topic_commits WHERE topic_id = ? ORDER BY seq ASC, id ASC",
                (int(topic_id),),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM topic_commits WHERE topic_id = ? ORDER BY seq DESC, id DESC LIMIT ?",
                (int(topic_id), max(1, int(limit))),
            ).fetchall()[::-1]
        topic_seq = self._conn.execute(
            "SELECT seq FROM topics WHERE id = ?", (int(topic_id),)
        ).fetchone()
        tseq = int(topic_seq["seq"]) if topic_seq is not None else -1
        return [{"id": r["id"], "topic_id": r["topic_id"], "topic": f"#{tseq}",
                 "seq": r["seq"], "addr": f"#{tseq}@{r['seq']}", "text": r["text"],
                 "by": r["by"] or "", "created_at": r["created_at"],
                 "day": local_day(r["created_at"])} for r in rows]

    def add_todo(self, topic: TopicRow, text: str, *, by: str = "ego",
                 now: float | None = None) -> dict[str, Any]:
        """Add one follow-up todo under a topic (status 'open')."""
        text = (text or "").strip()
        if not text:
            raise StoreError("todo text is empty")
        ts = time.time() if now is None else float(now)
        cur = self._conn.execute(
            "INSERT INTO todos(topic_id, text, status, by, created_at) VALUES (?, ?, 'open', ?, ?)",
            (topic.id, text, str(by or "ego"), ts),
        )
        self._conn.commit()
        return self._todo_row(self._conn.execute(
            "SELECT * FROM todos WHERE id = ?", (cur.lastrowid,)
        ).fetchone(), topic.addr)

    def _todo_row(self, r: sqlite3.Row, topic_addr: str) -> dict[str, Any]:
        return {"id": r["id"], "topic_id": r["topic_id"], "topic": topic_addr,
                "addr": f"{topic_addr}~{r['id']}", "text": r["text"],
                "status": r["status"] or "open", "by": r["by"] or "",
                "created_at": r["created_at"], "done_at": r["done_at"]}

    def todos(self, topic_id: int, *, status: str | None = None) -> list[dict[str, Any]]:
        topic_seq = self._conn.execute(
            "SELECT seq FROM topics WHERE id = ?", (int(topic_id),)
        ).fetchone()
        taddr = f"#{int(topic_seq['seq'])}" if topic_seq is not None else "#?"
        if status:
            rows = self._conn.execute(
                "SELECT * FROM todos WHERE topic_id = ? AND status = ? ORDER BY id ASC",
                (int(topic_id), status),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM todos WHERE topic_id = ? ORDER BY id ASC", (int(topic_id),)
            ).fetchall()
        return [self._todo_row(r, taddr) for r in rows]

    def set_todo_status(self, todo_id: int, done: bool | str, *, by: str = "human") -> dict[str, Any]:
        """Tick / untick a todo (page click or SQL); returns the updated todo."""
        row = self._conn.execute("SELECT * FROM todos WHERE id = ?", (int(todo_id),)).fetchone()
        if row is None:
            raise StoreError(f"no todo {todo_id}")
        if isinstance(done, str):
            d = done.strip().lower() in ("1", "true", "done", "closed", "yes")
            status = "done" if d else "open"
        else:
            status = "done" if bool(done) else "open"
        ts = time.time() if status == "done" else None
        self._conn.execute(
            "UPDATE todos SET status = ?, done_at = ? WHERE id = ?", (status, ts, int(todo_id))
        )
        self._conn.commit()
        tseq = self._conn.execute(
            "SELECT seq FROM topics WHERE id = ?", (row["topic_id"],)
        ).fetchone()
        taddr = f"#{int(tseq['seq'])}" if tseq is not None else "#?"
        return self._todo_row(self._conn.execute(
            "SELECT * FROM todos WHERE id = ?", (int(todo_id),)
        ).fetchone(), taddr)

    # -- POI tags ---------------------------------------------------------

    def pois(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM pois ORDER BY id ASC").fetchall()
        return [{"id": r["id"], "label": r["label"], "color": r["color"] or "",
                 "desc": r["desc"] or "", "topic_id": r["topic_id"],
                 "created_by": r["created_by"] or "", "created_at": r["created_at"]}
                for r in rows]

    def node_pois_map(self, node_ids: Iterable[int]) -> dict[int, list[dict[str, Any]]]:
        ids = [int(i) for i in node_ids]
        if not ids:
            return {}
        marks = ",".join("?" for _ in ids)
        rows = self._conn.execute(
            f"SELECT np.node_id, p.id, p.label, p.color, p.desc, np.by, np.at "
            f"FROM node_pois np JOIN pois p ON p.id = np.poi_id "
            f"WHERE np.node_id IN ({marks}) ORDER BY np.at ASC, p.id ASC", ids
        ).fetchall()
        out: dict[int, list[dict[str, Any]]] = {}
        for r in rows:
            out.setdefault(int(r["node_id"]), []).append({
                "id": r["id"], "label": r["label"], "color": r["color"] or "",
                "desc": r["desc"] or "", "by": r["by"] or "", "at": r["at"],
            })
        return out

    def toggle_node_poi(self, addr: str, poi_id: int, *, by: str = "human") -> str:
        """Human click on a POI chip: attach it to the selected node, or detach it."""
        _topic, node = self.resolve_ref(addr)
        if node is None:
            raise StoreError(f"{addr!r} is a topic — POI tags attach to nodes")
        prow = self._conn.execute("SELECT id, label FROM pois WHERE id = ?", (int(poi_id),)).fetchone()
        if prow is None:
            raise StoreError(f"no poi {poi_id}")
        existing = self._conn.execute(
            "SELECT id FROM node_pois WHERE node_id = ? AND poi_id = ?", (node.id, int(poi_id))
        ).fetchone()
        if existing is not None:
            self._conn.execute("DELETE FROM node_pois WHERE id = ?", (existing["id"],))
            self._conn.commit()
            return f"detached {prow['label']!r} from {addr}"
        self._conn.execute(
            "INSERT INTO node_pois(node_id, poi_id, by, at) VALUES (?, ?, ?, ?)",
            (node.id, int(poi_id), str(by or "human"), time.time()),
        )
        self._conn.commit()
        return f"attached {prow['label']!r} to {addr}"

    def create_poi(self, label: str, *, color: str = "", desc: str = "",
                   created_by: str = "human", topic_id: int | None = None,
                   now: float | None = None) -> dict[str, Any]:
        """Create one POI tag (usually from the page's 新建 POI form)."""
        label = (label or "").strip()
        if not label:
            raise StoreError("poi label is empty")
        ts = time.time() if now is None else float(now)
        cur = self._conn.execute(
            "INSERT INTO pois(label, color, desc, topic_id, created_by, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (label, (color or "").strip(), (desc or "").strip(), topic_id,
             str(created_by or "human"), ts),
        )
        self._conn.commit()
        row = self._conn.execute("SELECT * FROM pois WHERE id = ?", (cur.lastrowid,)).fetchone()
        return {"id": row["id"], "label": row["label"], "color": row["color"] or "",
                "desc": row["desc"] or "", "topic_id": row["topic_id"],
                "created_by": row["created_by"] or "", "created_at": row["created_at"]}

    def attach_node_poi(self, addr: str, poi_id: int, *, by: str = "human") -> str:
        """Attach a POI to a node without toggling (idempotent)."""
        _topic, node = self.resolve_ref(addr)
        if node is None:
            raise StoreError(f"{addr!r} is a topic — POI tags attach to nodes")
        prow = self._conn.execute("SELECT id, label FROM pois WHERE id = ?", (int(poi_id),)).fetchone()
        if prow is None:
            raise StoreError(f"no poi {poi_id}")
        self._conn.execute(
            "INSERT OR IGNORE INTO node_pois(node_id, poi_id, by, at) VALUES (?, ?, ?, ?)",
            (node.id, int(poi_id), str(by or "human"), time.time()),
        )
        self._conn.commit()
        return f"attached {prow['label']!r} to {addr}"

    # -- translations (LLM result cache / SQL-readable) -------------------

    def get_translation(self, node_id: int, lang: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM translations WHERE node_id = ? AND lang = ?",
            (int(node_id), str(lang)),
        ).fetchone()
        if row is None:
            return None
        return {"id": row["id"], "node_id": row["node_id"], "lang": row["lang"],
                "text": row["text"], "created_at": row["created_at"]}

    def save_translation(self, node_id: int, lang: str, text: str,
                         *, now: float | None = None) -> dict[str, Any]:
        lang = (lang or "").strip() or "zh"
        text = (text or "").strip()
        if not text:
            raise StoreError("translation text is empty")
        ts = time.time() if now is None else float(now)
        self._conn.execute(
            "INSERT INTO translations(node_id, lang, text, created_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(node_id, lang) DO UPDATE SET text = excluded.text, created_at = excluded.created_at",
            (int(node_id), lang, text, ts),
        )
        self._conn.commit()
        row = self._conn.execute(
            "SELECT * FROM translations WHERE node_id = ? AND lang = ?", (int(node_id), lang)
        ).fetchone()
        return {"id": row["id"], "node_id": row["node_id"], "lang": row["lang"],
                "text": row["text"], "created_at": row["created_at"]}

    def _translations_map(self, node_ids: Iterable[int]) -> dict[int, list[dict[str, Any]]]:
        ids = [int(i) for i in node_ids]
        if not ids:
            return {}
        marks = ",".join("?" for _ in ids)
        rows = self._conn.execute(
            f"SELECT * FROM translations WHERE node_id IN ({marks}) ORDER BY lang ASC", ids
        ).fetchall()
        out: dict[int, list[dict[str, Any]]] = {}
        for r in rows:
            out.setdefault(int(r["node_id"]), []).append({
                "lang": r["lang"], "text": r["text"], "created_at": r["created_at"],
            })
        return out

    # -- activity (page interactions the ghost can pull) -------------------

    _ACTIVITY_KEEP = 500
    "Only the most recent N interaction rows stay in SQLite (a rolling log, not history)."

    def log_activity(self, kind: str, addr: str = "", text: str = "",
                     *, now: float | None = None) -> dict[str, Any]:
        """Append one human-page interaction to the activity log (prunes to 500 rows)."""
        kind = (kind or "").strip() or "event"
        ts = time.time() if now is None else float(now)
        cur = self._conn.execute(
            "INSERT INTO activity(ts, kind, addr, text, read) VALUES (?, ?, ?, ?, 0)",
            (ts, kind, str(addr or ""), str(text or ""),),
        )
        self._conn.execute(
            "DELETE FROM activity WHERE id NOT IN "
            "(SELECT id FROM activity ORDER BY id DESC LIMIT ?)",
            (self._ACTIVITY_KEEP,),
        )
        self._conn.commit()
        row = self._conn.execute("SELECT * FROM activity WHERE id = ?", (cur.lastrowid,)).fetchone()
        return self._activity_row(row)

    @staticmethod
    def _activity_row(r: sqlite3.Row) -> dict[str, Any]:
        return {"id": r["id"], "ts": r["ts"], "kind": r["kind"],
                "addr": r["addr"] or "", "text": r["text"] or "", "read": bool(r["read"])}

    def activity_unread_count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS n FROM activity WHERE read = 0").fetchone()
        return int(row["n"] or 0)

    def activity_recent(self, limit: int = 2, *, unread_only: bool = False) -> list[dict[str, Any]]:
        where = "WHERE read = 0 " if unread_only else ""
        rows = self._conn.execute(
            f"SELECT * FROM activity {where}ORDER BY id DESC LIMIT ?", (max(1, int(limit)),)
        ).fetchall()[::-1]
        return [self._activity_row(r) for r in rows]

    def activity_list(self, limit: int = 20, after: int = 0, *,
                      mark_read: bool = True) -> tuple[list[dict[str, Any]], int]:
        """Pull activity rows (after a cursor, or the latest N) and optionally mark them read."""
        limit = max(1, min(int(limit), 200))
        if int(after) > 0:
            rows = self._conn.execute(
                "SELECT * FROM activity WHERE id > ? ORDER BY id ASC LIMIT ?", (int(after), limit)
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM activity ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()[::-1]
        items = [self._activity_row(r) for r in rows]
        if mark_read and items:
            marks = ",".join("?" for _ in items)
            self._conn.execute(
                f"UPDATE activity SET read = 1 WHERE id IN ({marks})", [a["id"] for a in items]
            )
            self._conn.commit()
        return items, self.activity_unread_count()

    # -- edges / sql / view ------------------------------------------------

    def add_edge(self, topic: TopicRow, src: str, dst: str, kind: str = "note",
                 label: str = "") -> None:
        """Record one graph edge (kind='recall' renders dashed to the topic)."""
        self._conn.execute(
            "INSERT OR IGNORE INTO edges(topic_id, src, dst, kind, label, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (topic.id, str(src), str(dst), str(kind or "note"), str(label or ""), time.time()),
        )
        self._conn.commit()

    def edges(self, topic_id: int) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM edges WHERE topic_id = ? ORDER BY id ASC", (topic_id,)
        ).fetchall()
        return [{"id": r["id"], "topic_id": r["topic_id"], "src": r["src"], "dst": r["dst"],
                 "kind": r["kind"], "label": r["label"], "created_at": r["created_at"]} for r in rows]

    _WRITE_COLS = {
        "topics": {"desc", "importance"},
        "nodes": {"desc", "importance", "next"},
        "pois": {"label", "color", "desc"},
        "todos": {"status", "text", "done_at"},
    }
    _WRITE_TABLES = ("edges", "pois", "node_pois", "topic_commits", "todos", "translations")

    def execute_sql(self, query: str, limit: int = 200) -> str:
        """Run one whitelisted SQL statement for the ghost; returns a compact text table.

        - SELECT / WITH: read-only query against the schema / views (v_topics, v_nodes, edges).
        - UPDATE topics|nodes SET ... WHERE ...: only desc / importance / next (todos: status,
          text, done_at) may change.
        - INSERT/DELETE on edges / pois / node_pois / topic_commits / todos.
        Anything else is refused.
        """
        raw = (query or "").strip().rstrip(";").strip()
        if not raw:
            raise StoreError("empty sql")
        if ";" in raw:
            raise StoreError("one SQL statement at a time")
        low = raw.lower()
        if low.startswith(("select", "with", "explain")):
            try:
                rows = self._conn.execute(raw).fetchall()
            except sqlite3.Error as exc:
                raise StoreError(f"sql error: {exc}") from exc
            if not rows:
                return "0 row(s)"
            cols = list(rows[0].keys())
            out = [" | ".join(cols)]
            for r in rows[: max(1, int(limit))]:
                out.append(" | ".join("" if r[c] is None else str(r[c]) for c in cols))
            if len(rows) > limit:
                out.append(f"... ({len(rows)} rows, showing {limit})")
            return "\n".join(out)
        import re as _re
        m = _re.match(r"^update\s+(topics|nodes|pois|todos)\s+set\s+(.+?)\s+where\s+(.+)$", raw, _re.IGNORECASE | _re.DOTALL)
        if m:
            table, set_part, where_part = m.group(1).lower(), m.group(2), m.group(3)
            allowed = self._WRITE_COLS[table]
            for assign in set_part.split(","):
                col = assign.split("=", 1)[0].strip().strip('"`[]').lower()
                if col not in allowed:
                    raise StoreError(f"sql: column {col!r} of {table} is not writable (allowed: {sorted(allowed)})")
            try:
                cur = self._conn.execute(f"UPDATE {table} SET {set_part} WHERE {where_part}")
            except sqlite3.Error as exc:
                raise StoreError(f"sql error: {exc}") from exc
            self._conn.commit()
            return f"updated {cur.rowcount} row(s)"
        for table in self._WRITE_TABLES:
            if low.startswith(f"insert into {table}") or low.startswith(f"delete from {table}"):
                try:
                    cur = self._conn.execute(raw)
                except sqlite3.Error as exc:
                    raise StoreError(f"sql error: {exc}") from exc
                self._conn.commit()
                return f"{table}: {cur.rowcount} changed"
        raise StoreError(
            "sql: only SELECT, UPDATE topics/nodes(desc, importance, next)/pois(label, color, desc)/"
            "todos(status, text, done_at), and INSERT/DELETE on edges / pois / node_pois / "
            "topic_commits / todos / translations are allowed"
        )

    def execute_view(self, sql: str) -> str:
        """Set the graph view to the node addresses returned by a SELECT ('' or '*' resets)."""
        q = (sql or "").strip().rstrip(";").strip()
        if not q or q == "*":
            self._view_addrs = None
            self._view_sql = ""
            return "view: all nodes"
        low = q.lower()
        if not low.startswith(("select", "with")):
            raise StoreError("view(sql) only accepts a SELECT returning node addresses")
        try:
            rows = self._conn.execute(q).fetchall()
        except sqlite3.Error as exc:
            raise StoreError(f"view sql error: {exc}") from exc
        addrs: set[str] = set()
        for r in rows:
            vals = dict(r)
            addr = ""
            for key in ("addr", "label_addr"):
                if key in vals and vals[key]:
                    addr = str(vals[key])
                    break
            if not addr:
                topic_v = vals.get("topic") or (f"#{vals['topic_seq']}" if vals.get("topic_seq") is not None else "")
                label_v = vals.get("label")
                if topic_v and label_v:
                    t = str(topic_v)
                    t = t if t.startswith("#") else "#" + t
                    addr = f"{t}/{label_v}"
            if not addr and len(vals) == 1:
                addr = str(next(iter(vals.values())) or "")
            if addr:
                addrs.add(addr if addr.startswith("#") else "#" + addr)
        self._view_addrs = addrs
        self._view_sql = q
        return f"view: {len(addrs)} node(s)"

    def _topic_node_rows(self, topic_id: int) -> list[NodeRow]:
        rows = self._conn.execute(
            "SELECT * FROM nodes WHERE topic_id = ? ORDER BY created_at ASC, id ASC", (topic_id,)
        ).fetchall()
        return [self._node(r) for r in rows]

    def state(
            self, *, days: int | None = RETENTION_DAYS, topic: str = "",
            now: float | None = None, selected: str = "",
    ) -> dict[str, Any]:
        """The whole read model the page draws: topics in the window + their nodes."""
        topics = self.topics(days=days, now=now)
        if topic:
            t = topic.strip().lstrip("#").split("/", 1)[0]
            if t.isdigit():
                wanted = self.get_topic(int(t))
                if wanted not in topics:
                    topics = [wanted]
        topic_rows = []
        node_dicts: list[dict[str, Any]] = []
        edge_dicts: list[dict[str, Any]] = []
        seen_addrs: set[str] = set()
        poi_rows = self.pois()
        for t in topics:
            topic_rows.append({
                "id": t.id, "addr": t.addr, "seq": t.seq, "title": t.title,
                "desc": t.desc, "importance": bool(t.importance),
                "created_at": t.created_at, "day": t.day,
                "commits": self.topic_commits(t.id, limit=8),
                "todos": self.todos(t.id),
            })
            rows = self._topic_node_rows(t.id)
            poi_map = self.node_pois_map(r.id for r in rows)
            trans_map = self._translations_map(r.id for r in rows)
            child_count: dict[int, int] = {}
            for r in rows:
                if r.kind == "result" and r.parent_id is not None:
                    child_count[r.parent_id] = child_count.get(r.parent_id, 0) + 1
            for r in rows:
                d = _node_dict(r)
                auto = _desc(r, child_count.get(r.id, 0))
                d["bubble"] = _bubble(r)
                d["desc"] = (r.desc or "").strip() or auto   # ego-authored desc wins; store fallback otherwise
                d["desc_custom"] = bool((r.desc or "").strip())
                d["auto_desc"] = auto
                if r.kind == "detail":
                    crow = self._conn.execute(
                        "SELECT content FROM nodes WHERE id = ?", (r.id,)
                    ).fetchone()
                    d["content"] = ((crow["content"] if crow is not None else "") or "")[:6000]
                d["read"] = r.id in self._read_ids
                d["pois"] = poi_map.get(r.id, [])
                d["translations"] = trans_map.get(r.id, [])
                if self._view_addrs is not None and d["addr"] not in self._view_addrs:
                    continue
                node_dicts.append(d)
                seen_addrs.add(d["addr"])
            # graph edges + recalled targets (nodes from other topics attached by edge -> dashed to topic)
            for e in self.edges(t.id):
                edge_dicts.append(e)
                if e["dst"] in seen_addrs:
                    continue
                try:
                    _, rnode = self.resolve_ref(e["dst"])
                except StoreError:
                    continue
                if rnode is None:
                    continue
                d = _node_dict(rnode)
                d["bubble"] = _bubble(rnode)
                d["desc"] = (rnode.desc or "").strip() or _desc(rnode, 0)
                d["desc_custom"] = bool((rnode.desc or "").strip())
                d["auto_desc"] = _desc(rnode, 0)
                d["read"] = rnode.id in self._read_ids
                d["topic"] = t.addr            # place it in this topic's graph
                d["parent"] = e["src"] or t.addr
                d["dashed"] = True
                d["edge_kind"] = e["kind"]
                d["edge_label"] = e["label"]
                rpoi = self.node_pois_map([rnode.id]).get(rnode.id, [])
                d["pois"] = rpoi
                d["translations"] = self._translations_map([rnode.id]).get(rnode.id, [])
                node_dicts.append(d)
                seen_addrs.add(d["addr"])
        return {
            "days": days,
            "retention_days": RETENTION_DAYS,
            "available_days": self.available_days(now=now),
            "topics": topic_rows,
            "nodes": node_dicts,
            "edges": edge_dicts,
            "pois": poi_rows,
            "view": sorted(self._view_addrs) if self._view_addrs is not None else None,
            "view_sql": self._view_sql,
            "selected": selected,
        }

    def available_days(self, *, now: float | None = None) -> list[str]:
        rows = self._conn.execute("SELECT DISTINCT day FROM topics ORDER BY day DESC").fetchall()
        return [r["day"] for r in rows]

    def node_detail(self, addr: str) -> dict[str, Any]:
        topic, node = self.resolve_ref(addr)
        if node is None:
            raise StoreError(f"{addr!r} is a topic, not a node")
        out = _node_dict(node)
        if node.kind == "detail":
            row = self._conn.execute("SELECT content FROM nodes WHERE id = ?", (node.id,)).fetchone()
            out["content"] = row["content"] if row is not None else ""
        return out

    def recall(self, query: str, *, days: int | None = None, limit: int = 20,
               now: float | None = None) -> list[dict[str, Any]]:
        """Search stored topics / searches / results / details by text — the local recall."""
        q = (query or "").strip()
        if not q:
            return []
        like = f"%{q}%"
        params: list[Any] = [like, like, like, like, like]
        where = "(title LIKE ? OR query LIKE ? OR url LIKE ? OR snippet LIKE ? OR summary LIKE ?)"
        if days is not None:
            wanted = recent_days(days, now=now)
            marks = ",".join("?" for _ in wanted)
            where += f" AND day IN ({marks})"
            params.extend(wanted)
        sql = f"SELECT * FROM nodes WHERE {where} ORDER BY created_at DESC, id DESC LIMIT ?"
        params.append(int(limit))
        rows = self._conn.execute(sql, params).fetchall()
        hits = []
        for r in rows:
            node = self._node(r)
            d = _node_dict(node)
            if node.kind == "result":
                # result rows carry the parent search label as context
                d["parent"] = f"#{node.topic_seq}/{node.parent_label}" if node.parent_label else node.addr
            hits.append(d)
        return hits


def _node_dict(n: NodeRow) -> dict[str, Any]:
    return {
        "id": n.id,
        "topic_id": n.topic_id,
        "topic": f"#{n.topic_seq}",
        "parent": f"#{n.topic_seq}/{n.parent_label}" if n.parent_label else "",
        "kind": n.kind,
        "seq": n.seq,
        "label": n.label,
        "addr": n.addr,
        "query": n.query,
        "title": n.title,
        "url": n.url,
        "snippet": n.snippet,
        "summary": n.summary,
        "site_name": n.site_name,
        "date": n.date,
        "created_at": n.created_at,
        "day": n.day,
        "desc_custom": n.desc,
        "importance": bool(n.importance),
        "next": bool(n.next),
    }


def _bubble(n: NodeRow) -> str:
    """Short label the graph shows inside/next to a node's bubble."""
    if n.kind == "search":
        return n.query or n.label
    return n.title or n.url or n.label


def _desc(n: NodeRow, child_count: int = 0) -> str:
    """One-line plain description of a node (label + what it is, readable at a glance)."""
    if n.kind == "search":
        return f"搜索：{n.query} · {child_count} 条结果"
    if n.kind == "result":
        body = n.snippet or n.summary or n.url or ""
        site = f"{n.site_name} · " if n.site_name else ""
        return (site + body).strip()[:240]
    return (n.summary or n.title or n.url or "").strip()[:240]
