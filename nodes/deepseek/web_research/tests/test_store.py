import time

import pytest

from ghoshell_web_research.store import ResearchStore, StoreError, local_day, recent_days


def _store(tmp_path):
    return ResearchStore(tmp_path / "research.sqlite3")


def test_topic_search_result_detail_flow(tmp_path):
    s = _store(tmp_path)
    try:
        t = s.create_topic("DeepSeek 网页搜索")
        assert t.addr == "#0"
        search, results = s.add_search(
            t, None, "DeepSeek 官方", [
                {"url": "https://a.example/1", "title": "A", "snippet": "snip", "summary": "sum"}
            ],
        )
        assert search.addr == "#0/K1"
        assert results[0].addr == "#0/R1"
        assert results[0].parent_label == "K1"

        # a follow-up search must be attachable to the search node or a result
        follow, fres = s.add_search(t, search, "DeepSeek API", [{"url": "https://b.example/2"}])
        assert follow.addr == "#0/K2"
        assert fres[0].addr == "#0/R2"

        detail = s.add_detail(t, results[0], "https://a.example/1", "# 正文", title="A 页面")
        assert detail.addr == "#0/D1"

        topic, node = s.resolve_ref("#0")
        assert topic.id == t.id and node is None
        _, node = s.resolve_ref("#0/R1")
        assert node.kind == "result" and node.url == "https://a.example/1"
        assert s.node_detail("#0/D1")["content"] == "# 正文"
        with pytest.raises(StoreError):
            s.resolve_ref("#9/K1")
    finally:
        s.close()


def test_state_window_keeps_recent_days_and_recall_covers_all(tmp_path):
    s = _store(tmp_path)
    try:
        now = time.time()
        old = now - 10 * 86400
        t_old = s.create_topic("老主题", now=old)
        t_new = s.create_topic("新主题", now=now)
        s.add_search(t_old, None, "old query", [{"url": "https://old.example"}], now=old)
        s.add_search(t_new, None, "new query", [{"url": "https://new.example"}], now=now)

        recent = s.state(days=5, now=now)
        assert [t["addr"] for t in recent["topics"]] == [t_new.addr]
        assert all(n["day"] == local_day(now) for n in recent["nodes"])

        everything = s.state(days=None, now=now)
        assert {t["addr"] for t in everything["topics"]} == {t_old.addr, t_new.addr}

        # recall searches all days when days is None, and only the recent window otherwise
        assert len(s.recall("old query")) == 1
        assert s.recall("old query", days=5, now=now) == []
        assert len(s.recall("new query", days=5, now=now)) == 1
    finally:
        s.close()


def test_recent_days_shape():
    now = time.time()
    days = recent_days(5, now=now)
    assert len(days) == 5
    assert days[0] == local_day(now)
    assert len(set(days)) == 5


def test_state_nodes_carry_bubble_desc_and_detail_content(tmp_path):
    from ghoshell_web_research.store import ResearchStore
    store = ResearchStore(tmp_path / "r.sqlite")
    t = store.create_topic("主题")
    search, results = store.add_search(t, None, "query", [
        {"url": "https://a.example/1", "title": "甲", "snippet": "摘要甲", "site_name": "ex"},
    ])
    detail = store.add_detail(t, results[0], "https://a.example/1", "# 正文\n\n这是内容", title="甲页")
    st = store.state(days=None)
    by_addr = {n["addr"]: n for n in st["nodes"]}
    k = by_addr[search.addr]
    assert k["bubble"] == "query" and "1 条结果" in k["desc"]
    r = by_addr[results[0].addr]
    assert r["bubble"] == "甲" and "摘要甲" in r["desc"]
    d = by_addr[detail.addr]
    assert d["bubble"] == "甲页" and "正文" in d["content"]


def test_ego_desc_importance_read_and_recall_edge(tmp_path):
    s = _store(tmp_path)
    try:
        t = s.create_topic("主题")
        search, results = s.add_search(t, None, "query", [
            {"url": "https://a.example/1", "title": "甲", "snippet": "snippet"},
        ])
        r = results[0]
        st = s.state(days=None)
        by = {n["addr"]: n for n in st["nodes"]}
        assert by[r.addr]["read"] is False and by[r.addr]["importance"] is False

        # whitelisted SQL writes: ego desc / importance
        assert "updated 1" in s.execute_sql("UPDATE nodes SET desc='我的描述', importance=1 WHERE label='R1'")
        st = s.state(days=None)
        by = {n["addr"]: n for n in st["nodes"]}
        assert by[r.addr]["desc"] == "我的描述" and by[r.addr]["desc_custom"] is True
        assert by[r.addr]["importance"] is True

        # detail fetch marks result + detail as read in this node's lifetime
        d = s.add_detail(t, r, r.url, "# 正文", title="甲页")
        st = s.state(days=None)
        by = {n["addr"]: n for n in st["nodes"]}
        assert by[r.addr]["read"] is True and by[d.addr]["read"] is True

        # recall edge from another topic: dashed node joins the state + edge label
        t2 = s.create_topic("另一个主题")
        s.add_search(t2, None, "old query", [{"url": "https://old.example/1", "title": "旧"}])
        s.add_edge(t, t.addr, "#1/K1", kind="recall", label="recall · 12-20")
        st = s.state(days=None, topic="#0")
        addrs = {n["addr"] for n in st["nodes"]}
        assert "#1/K1" in addrs
        recalled = next(n for n in st["nodes"] if n["addr"] == "#1/K1")
        assert recalled["dashed"] is True and recalled["edge_label"] == "recall · 12-20"
        assert st["edges"][0]["kind"] == "recall"
    finally:
        s.close()


def test_sql_whitelist_and_view(tmp_path):
    s = _store(tmp_path)
    try:
        t = s.create_topic("主题")
        s.add_search(t, None, "q1", [{"url": "https://a.example/1", "title": "A"}])
        with pytest.raises(StoreError):
            s.execute_sql("DELETE FROM nodes")
        with pytest.raises(StoreError):
            s.execute_sql("UPDATE nodes SET url='x' WHERE id=1")
        assert "updated 1" in s.execute_sql("UPDATE nodes SET next=1 WHERE label='R1'")
        out = s.execute_sql("SELECT addr, kind FROM v_nodes ORDER BY addr")
        assert "#0/K1" in out and "#0/R1" in out
        assert "1 node(s)" in s.execute_view("SELECT addr FROM v_nodes WHERE importance=1 OR next=1")
        st = s.state(days=None)
        assert {n["addr"] for n in st["nodes"]} == {"#0/R1"}
        assert st["view"] == ["#0/R1"]
        s.execute_view("")
        assert s.state(days=None)["view"] is None
    finally:
        s.close()


def test_poi_tags_via_sql_and_human_toggle(tmp_path):
    s = _store(tmp_path)
    try:
        t = s.create_topic("POI 测试")
        _, results = s.add_search(t, None, "q", [{"url": "https://a.example/1", "title": "A"}])
        # ghost defines POIs with SQL and attaches one via SQL
        assert "changed" in s.execute_sql(
            "INSERT INTO pois(label, color, desc, created_by) VALUES ('worth', '#ffd666', '值得探索', 'ghost')"
        )
        assert "changed" in s.execute_sql(
            "INSERT INTO node_pois(node_id, poi_id, by) SELECT n.id, p.id, 'ghost' "
            "FROM v_nodes n, pois p WHERE n.addr='#0/R1' AND p.label='worth'"
        )
        st = s.state(days=None)
        assert [p["label"] for p in st["pois"]] == ["worth"]
        r1 = next(n for n in st["nodes"] if n["addr"] == "#0/R1")
        assert [p["label"] for p in r1["pois"]] == ["worth"]

        # the human clicks the chip on the search node: attach, then detach
        assert "attached" in s.toggle_node_poi("#0/K1", st["pois"][0]["id"], by="human")
        st = s.state(days=None)
        k1 = next(n for n in st["nodes"] if n["addr"] == "#0/K1")
        assert [p["label"] for p in k1["pois"]] == ["worth"]
        assert "detached" in s.toggle_node_poi("#0/K1", st["pois"][0]["id"], by="human")
        st = s.state(days=None)
        k1 = next(n for n in st["nodes"] if n["addr"] == "#0/K1")
        assert k1["pois"] == []
        with pytest.raises(StoreError):
            s.toggle_node_poi("#0", st["pois"][0]["id"])
    finally:
        s.close()


def test_topic_commits_todos_and_views(tmp_path):
    s = _store(tmp_path)
    try:
        t = s.create_topic("轮次测试", desc="简介 markdown")
        assert t.desc == "简介 markdown"
        c1 = s.add_topic_commit(t, "第一轮：找到官方文档")
        c2 = s.add_topic_commit(t, "第二轮：对比 API", by="ego")
        assert c1["addr"] == "#0@1" and c2["addr"] == "#0@2"
        td = s.add_todo(t, "读一下 rate limit 文档")
        assert td["addr"] == f"#0~{td['id']}" and td["status"] == "open"
        # human ticks it via the page callback
        done = s.set_todo_status(td["id"], True, by="human")
        assert done["status"] == "done" and done["done_at"]
        assert s.set_todo_status(td["id"], False)["status"] == "open"

        # views + sql whitelist
        assert "#0@1" in s.execute_sql("SELECT addr, text FROM v_topic_commits ORDER BY seq")
        assert "#0~" in s.execute_sql("SELECT addr, status FROM v_todos")
        assert "changed" in s.execute_sql(
            "INSERT INTO topic_commits(topic_id, text, by) SELECT id, 'via sql', 'ghost' FROM topics WHERE seq=0"
        )
        commits = s.topic_commits(t.id)
        assert [c["seq"] for c in commits] == [1, 2, 3]
        assert "updated 1" in s.execute_sql(
            f"UPDATE todos SET status='done', done_at=1 WHERE id={td['id']}"
        )
        assert s.todos(t.id)[0]["status"] == "done"
        with pytest.raises(StoreError):
            s.execute_sql("UPDATE todos SET by='x' WHERE id=1")
        with pytest.raises(StoreError):
            s.execute_sql("UPDATE topics SET title='x' WHERE seq=0")

        st = s.state(days=None)
        top = st["topics"][0]
        assert len(top["commits"]) == 3 and top["commits"][-1]["text"] == "via sql"
        assert top["todos"][0]["status"] == "done"
    finally:
        s.close()


def test_translations_and_activity_log(tmp_path):
    s = _store(tmp_path)
    try:
        t = s.create_topic("翻译测试")
        _, results = s.add_search(t, None, "q", [{"url": "https://a.example/1", "title": "A"}])
        d = s.add_detail(t, results[0], "https://a.example/1", "# Page\nhello", title="A page")

        # translation cache: save twice -> one row per (node, lang), state carries it
        s.save_translation(d.id, "zh", "第一版译文")
        s.save_translation(d.id, "zh", "更新后的译文")
        s.save_translation(d.id, "en", "English text")
        got = s.get_translation(d.id, "zh")
        assert got and got["text"] == "更新后的译文"
        st = s.state(days=None)
        node = next(n for n in st["nodes"] if n["addr"] == d.addr)
        assert {x["lang"]: x["text"] for x in node["translations"]} == {"zh": "更新后的译文", "en": "English text"}
        out = s.execute_sql("SELECT addr, lang, chars FROM v_translations ORDER BY lang")
        assert f"{d.addr}@en" in out and f"{d.addr}@zh" in out
        assert "translations: 1 changed" in s.execute_sql(
            f"DELETE FROM translations WHERE node_id = {d.id} AND lang = 'en'"
        )

        # activity log: append, unread count, recent, pull + mark read
        a1 = s.log_activity("select", "#0/R1", "node")
        a2 = s.log_activity("poi_create", "#0/R1", "值得探索 (#ffd666)")
        a3 = s.log_activity("todo", "#0~1", "done")
        assert [a1["id"], a2["id"], a3["id"]] == sorted([a1["id"], a2["id"], a3["id"]])
        assert s.activity_unread_count() == 3
        assert [a["kind"] for a in s.activity_recent(2)] == ["poi_create", "todo"]
        items, remaining = s.activity_list(limit=2, after=0, mark_read=False)
        assert [i["id"] for i in items] == [a2["id"], a3["id"]] and remaining == 3
        items, remaining = s.activity_list(limit=10, after=a1["id"], mark_read=True)
        assert [i["id"] for i in items] == [a2["id"], a3["id"]] and remaining == 1
        items, remaining = s.activity_list(limit=10, after=0, mark_read=True)
        assert len(items) == 3 and remaining == 0
        out = s.execute_sql("SELECT ref, kind, addr FROM v_activity ORDER BY id")
        assert "#1" in out and "poi_create" in out
    finally:
        s.close()


def test_human_create_poi_and_attach(tmp_path):
    s = _store(tmp_path)
    try:
        t = s.create_topic("POI 人工新建")
        _, results = s.add_search(t, None, "q", [{"url": "https://a.example/1", "title": "A"}])
        poi = s.create_poi("人工标签", color="#ffd666", desc="人建的", created_by="human")
        assert poi["label"] == "人工标签" and poi["created_by"] == "human"
        msg = s.attach_node_poi("#0/R1", poi["id"], by="human")
        assert "attached" in msg
        # idempotent
        s.attach_node_poi("#0/R1", poi["id"], by="human")
        st = s.state(days=None)
        r1 = next(n for n in st["nodes"] if n["addr"] == "#0/R1")
        assert [p["label"] for p in r1["pois"]] == ["人工标签"]
        with pytest.raises(StoreError):
            s.create_poi("  ")
    finally:
        s.close()
