"""lean memento (abcd.py) 契约行为测试 — 经 _fs_memento filesystem 实现验证.

每个测试证明一条协议承诺, 不测实现内部状态 / 私有成员 / 框架默认值.
"""

from __future__ import annotations

import asyncio
import gc
from datetime import timedelta, timezone
from pathlib import Path

import pytest

from ghoshell_moss.memento.abcd import COMMIT_MEMENTO_FILE, MementoReadonlyError
from ghoshell_moss.memento._fs_memento import FsMemento, new_local_memento, new_local_memento_from_root


@pytest.fixture
def memento(tmp_path: Path) -> FsMemento:
    return new_local_memento(tmp_path / "owner", writable=True)


# ── owner mode (writable / read-only) ──


def test_owner_is_readonly_until_opened_for_write(tmp_path: Path):
    memento = new_local_memento(tmp_path / "owner")
    with pytest.raises(MementoReadonlyError):
        memento.create_branch("main")


def test_writable_owner_is_one_instance_per_root(tmp_path: Path):
    first = new_local_memento(tmp_path / "owner", writable=True)
    second = new_local_memento(tmp_path / "owner")
    assert second is first
    first.create_branch("main")


def test_a_dropped_writable_owner_releases_its_gate(tmp_path: Path):
    """掉引用 = 释放门: 泄漏的 fd 会让 flock 一直挂着, 同进程重开也撞自己."""
    root = tmp_path / "owner"
    first = new_local_memento(root, writable=True)
    first.create_branch("main")
    del first
    gc.collect()

    again = new_local_memento(root, writable=True)
    assert again.owner == "owner"
    assert again.create_branch("next").owner == "owner"


def test_list_branch_entries_carries_the_roster_ordinal(tmp_path: Path):
    memento = new_local_memento(tmp_path / "owner", writable=True)
    memento.create_branch("main")
    memento.create_branch("idea")

    entries = memento.list_branch_entries()

    assert [(index, ref.name) for index, ref in entries] == [(1, "main"), (2, "idea")]


# ── branch 生命周期 ──


def test_create_branch_and_list(memento):
    memento.create_branch("main", "primary")
    memento.create_branch("idea")

    names = sorted(b.name for b in memento.list_branches())
    assert names == ["idea", "main"]


def test_create_duplicate_raises(memento):
    memento.create_branch("main")
    with pytest.raises(NameError):
        memento.create_branch("main")


def test_archive_keeps_dir_removes_pointer(memento):
    b = memento.create_branch("main")
    branch_dir = b.path
    b.commit(message="keep me")

    memento.archive_branch("main")

    # the pointer is gone (the name is free), while the line itself stays readable
    assert memento.get_branch("main", archived=False) is None
    assert memento.get_branch("main") is not None
    assert branch_dir.exists()  # 目录与 commits 保留


def test_branch_index_is_creation_ordinal(memento):
    first = memento.create_branch("main")
    second = memento.create_branch("idea")
    third = first.fork("branch")

    assert (first.index, second.index, third.index) == (1, 2, 3)
    assert memento.get_branch_by_index(2).ref.name == "idea"
    assert memento.get_branch_by_index(9) is None

    # 删 name 指针不回退序号: branch 目录仍在, 序号不复用
    memento.archive_branch("main")
    assert memento.get_branch_by_index(1) is not None
    assert memento.create_branch("again").index == 4


# ── commit / note 拆两步 ──


def test_commit_is_bare_anchor_then_note_fills_message(memento):
    b = memento.create_branch("main")
    # step 1: 裸锚点, 无 message (还原钥匙 opaque 存 metadata)
    ref = b.commit(metatype="session", metadata={"session_id": "s1", "tail": 3})
    assert ref.metadata == {"session_id": "s1", "tail": 3}
    assert b.notes() == {}  # 未种子任何 Note

    # step 2: 稍后补 message (旁路)
    b.note(ref.id, "first commit title\nbody here")

    assert b.notes()[ref.id].message == "first commit title\nbody here"


def test_commit_with_message_seeds_note(memento):
    b = memento.create_branch("main")
    ref = b.commit(message="second\nhas body")

    # 便捷糖: message 非空时种子一条 Note, 但单一真值仍在 Note
    assert b.notes()[ref.id].message == "second\nhas body"


def test_note_last_wins(memento):
    b = memento.create_branch("main")
    ref = b.commit()

    b.note(ref.id, "v1 title\nold body")
    b.note(ref.id, "v2 title\nnew body")

    assert b.notes()[ref.id].message == "v2 title\nnew body"
    assert len([n for n in b.notes().values() if n.commit_id == ref.id]) == 1


def test_broken_note_enters_view_collapsed(memento):
    b = memento.create_branch("main")
    refs = [b.commit(message=f"c{i}") for i in range(5)]
    for ref in refs[1:4]:  # 中间三条写成坏占位
        b.note(ref.id, "sidecar failed", error="fatal")

    v = b.view(n=10)

    # 全部落在 detail window 里, 折叠只影响窗口内的连续坏 commit → 1-1, 1-2(坏), 1-5
    assert [cv.coord for cv in v.latest] == ["1-1", "1-2", "1-5"]
    assert v.commits_total == 5
    assert v.history is None
    broken = [cv for cv in v.latest if cv.is_broken]
    assert len(broken) == 1
    assert broken[0].error == "fatal"


# ── view 折叠 ──


def test_view_folds_latest_history_and_derives_title(memento):
    b = memento.create_branch("main")
    for i in range(3):
        b.commit(message=f"commit {i}\nbody {i}")

    v = b.view(n=2)

    assert v.commits_total == 3
    assert len(v.latest) == 2
    assert v.history is not None
    assert v.history.total == 1
    assert (v.history.first, v.history.last) == ("1-1", "1-1")
    # title = message 首行, body = 其余
    assert v.latest[-1].title == "commit 2"
    assert v.latest[-1].body == "body 2"
    assert v.history.titles[0].title == "commit 0"


def test_view_coord_is_branch_index_and_commit_seq(memento):
    b = memento.create_branch("main")  # 第 1 个 branch
    for i in range(3):
        b.commit(message=f"c{i}")

    # coord = {branch_index}-{commit_seq}; seq 1-based, commit 时定死
    assert [v.coord for v in b.view().latest] == ["1-1", "1-2", "1-3"]

    # fork 出的子支 branch_index 不同 → 坐标不撞父支
    child = b.fork("idea")
    child.commit(message="child c0")
    cv = child.view()
    assert cv.index == 2
    assert [v.coord for v in cv.latest] == ["2-1"]
    assert cv.previous is not None
    # the parent is a pointer: identity + size, and the coordinate the fork left from.
    # its commits are read at the parent, never copied into the child's view.
    assert cv.previous.index == b.index
    assert cv.previous.commits_total == 3
    assert cv.previous.latest == []
    assert cv.fork_coord == "1-3"


def test_commit_view_carries_ref_and_note(memento):
    b = memento.create_branch("main")
    anchor = b.commit(metatype="session", metadata={"ref": "s1:1-3", "prev_turn": 2})

    # 未补 note: message 空, 但 ref 事实 (created / metadata) 从 view 可达
    bare = b.get_commit(1)
    assert bare is not None
    assert bare.ref.id == anchor.id
    assert bare.ref.metadata == {"ref": "s1:1-3", "prev_turn": 2}
    assert bare.created == anchor.created
    assert bare.message == ""

    b.note(anchor.id, "title\nbody")
    filled = b.get_commit(1)
    assert filled.message == "title\nbody"
    assert filled.title == "title"
    assert filled.body == "body"


def test_get_commit_by_seq_bounds(memento):
    b = memento.create_branch("main")
    b.commit(message="one")
    b.commit(message="two")

    assert b.get_commit(1).message == "one"
    assert b.get_commit(0) is None
    assert b.get_commit(3) is None


def test_resolve_commit_by_coord(memento):
    b = memento.create_branch("main")
    b.commit(message="first")
    ref = b.commit(message="second")

    hit = memento.resolve_commit("1-2")
    assert hit is not None
    assert hit.ref.id == ref.id
    assert hit.message == "second"

    # 格式错 / 未知 branch / 未知 seq → None
    assert memento.resolve_commit("nope") is None
    assert memento.resolve_commit("x-y") is None
    assert memento.resolve_commit("9-1") is None
    assert memento.resolve_commit("1-99") is None


def test_aget_commit_matches_sync(memento):
    b = memento.create_branch("main")
    b.commit(message="one")
    b.commit(message="two")

    async def inner():
        return await b.aget_commit(1), await b.aget_commit(99)

    hit, miss = asyncio.run(inner())
    assert hit.coord == "1-1"
    assert hit.message == "one"
    assert miss is None


# ── fork 引用 ──


def test_fork_references_parent_without_copy(memento):
    parent = memento.create_branch("main")
    parent.commit(message="one")
    tip = parent.commit(message="two")

    child = parent.fork("idea")

    assert len(child.commits()) == 0  # 不复制父支 commits
    fr = child.meta().fork_from
    assert fr is not None
    assert fr.branch_id == parent.ref.branch_id
    assert fr.commit_id == tip.id  # 从父支当前 tip 分叉


def test_fork_view_recaps_parent(memento):
    parent = memento.create_branch("main")
    parent.commit(message="one\nbody")
    parent.commit(message="two\nbody")

    child = parent.fork("idea")
    v = child.view()

    assert v.previous is not None
    assert v.previous.name == "main"
    assert v.previous.commits_total == 2


# ── 时间范围查询 ──


def test_query_commits_time_range(memento):
    b = memento.create_branch("main")
    first = b.commit(message="first")
    b.commit(message="second")

    first_created = first.created

    within = b.query_commits(from_date=first_created)
    assert len(within) == 2

    before = b.query_commits(until_date=first_created - timedelta(seconds=1))
    assert before == []


# ── 写门控（owner 模式）与异步面 ──


def test_write_gate_follows_the_owner_mode(tmp_path: Path):
    owner = new_local_memento(tmp_path / "owner", writable=True)
    branch = owner.create_branch("main")

    async def enters():
        async with branch:
            pass

    asyncio.run(enters())  # writable: the permission check passes

    owner.close()
    with pytest.raises(MementoReadonlyError):
        asyncio.run(enters())


def test_async_reads_match_sync(memento):
    b = memento.create_branch("main")
    ref = b.commit(message="title\nbody")

    async def inner():
        commits = await b.acommits()
        notes = await b.anotes()
        view = await b.aview()
        return commits, notes, view

    commits, notes, view = asyncio.run(inner())

    assert [c.id for c in commits] == [c.id for c in b.commits()]
    assert notes == b.notes()
    assert view.commits_total == b.view().commits_total
    assert view.latest[-1].title == "title"


def test_async_write_ops_self_contained(memento):
    b = memento.create_branch("main")

    async def inner():
        await b.acommit(message="x\ny")
        ref = await b.acommit()
        await b.anote(ref.id, "late\ntitle")
        child = await b.afork("idea")
        return child

    child = asyncio.run(inner())

    assert child.meta().fork_from is not None
    assert b.view().commits_total == 2
    assert b.notes()[b.commits()[-1].id].message == "late\ntitle"


def test_concurrent_async_commits_get_their_own_seq(memento):
    """并发 await 多次 commit: 每次拿到自己的 seq, 日志不重号 — 调用方不做写者调度."""
    b = memento.create_branch("main")

    async def inner():
        await asyncio.gather(*(b.acommit(message=f"c{i}") for i in range(8)))

    asyncio.run(inner())

    assert [c.seq for c in b.commits()] == list(range(1, 9))
    assert sorted(b.get_commit(seq).message for seq in range(1, 9)) == [
        f"c{i}" for i in range(8)
    ]


# ── commit 节点 (约定空间) ──


def test_node_path_is_coord_and_utc_month(memento):
    b = memento.create_branch("main")
    b.commit(message="one")
    view = b.get_commit(1)
    utc = view.created.astimezone(timezone.utc)

    path = view.memento_path(memento.root)

    assert path.name == COMMIT_MEMENTO_FILE
    assert path.parent.name == f"cmt_{b.index}-{view.seq}"  # 坐标进目录名
    assert path.parent.parent.name == f"{utc.month:02d}"  # 月桶 (UTC)
    assert path.parent.parent.parent.name == f"{utc.year:04d}"
    assert path.parent.parent.parent.parent.name == "commits"
    assert path.parent.parent.parent.parent.parent == memento.root


def test_node_appears_only_after_ensure(memento):
    b = memento.create_branch("main")
    b.commit(message="anchor")

    # 路径可算, 但未显式创建 → 无节点
    assert not b.get_commit(1).memento_path(memento.root).exists()
    assert b.get_commit(1).memento is None
    assert b.view().latest[-1].memento is None

    path = b.ensure_memento(1)

    # 存在则上表面: 单条读 / 坐标解析 / view 三处同源
    assert path.exists()
    assert path == b.get_commit(1).memento_path(memento.root)
    assert b.get_commit(1).memento == path
    assert b.view().latest[-1].memento == path
    assert memento.resolve_commit(f"{b.index}-1").memento == path


def test_ensure_is_idempotent_and_never_clobbers(memento):
    b = memento.create_branch("main")
    b.commit(message="anchor")

    path = b.ensure_memento(1)
    path.write_text("mine", encoding="utf-8")

    assert b.ensure_memento(1) == path
    assert path.read_text(encoding="utf-8") == "mine"  # 已有内容绝不覆盖


def test_ensure_unknown_seq_raises(memento):
    b = memento.create_branch("main")
    b.commit(message="anchor")

    with pytest.raises(KeyError):
        b.ensure_memento(2)
    with pytest.raises(KeyError):
        b.ensure_memento(0)


def test_node_surface_covers_the_whole_view(memento):
    b = memento.create_branch("main")
    for i in range(3):
        b.commit(message=f"c{i}")
    b.ensure_memento(1)  # an older commit has a node
    b.ensure_memento(3)  # the tip has a node

    view = b.view(n=1)

    # A node is reported wherever it sits, history included: the probe is one walk over the
    # node space rather than one stat per commit, so the detail window no longer decides what
    # is observable.
    assert view.history is not None
    assert [cv.memento is not None for cv in view.history.titles] == [True, False]
    assert view.history.nodes == 1
    assert view.latest[0].memento is not None


def test_reading_never_creates_a_node_directory(memento):
    """A read reports a node; it never makes one.

    The regression this pins: a view/read path used to be handed a guaranteed existing
    directory, so every commit and every read materialised one — 166 shells against 571
    anchors, and a walk over the node space paid for all of them.
    """

    def node_dirs() -> list[Path]:
        root = memento.root / "commits"
        return list(root.rglob("cmt_*")) if root.exists() else []

    b = memento.create_branch("main")
    for i in range(3):
        b.commit(message=f"c{i}")

    for seq in (1, 2, 3):
        b.get_commit(seq)
    assert node_dirs() == [], "a single read must not materialise the node space"

    b.ensure_memento(1)  # first use is the only creator
    assert len(node_dirs()) == 1


# ── branch lifecycle: fork points, the roster page, the created event ──


def test_fork_from_a_past_commit_records_that_commit_as_the_fork_point(memento):
    main = memento.create_branch("main")
    split = main.commit(message="the split")
    main.commit(message="later")

    child = main.fork("idea", commit_id=split.id)

    fork_from = child.meta().fork_from
    assert fork_from is not None
    assert fork_from.commit_id == split.id


def test_fork_from_another_branchs_commit_is_refused(memento):
    main = memento.create_branch("main")
    other = memento.create_branch("other")
    foreign = other.commit(message="not yours")

    with pytest.raises(ValueError):
        main.fork("idea", commit_id=foreign.id)


def test_fork_refuses_a_name_that_already_exists(memento):
    memento.create_branch("main")
    memento.create_branch("idea")

    with pytest.raises(NameError):
        memento.get_branch("main").fork("idea")


def test_every_creation_path_announces_created(memento):
    events: list[tuple[str, str]] = []
    memento.on_event(lambda event: events.append((event.kind, event.branch.branch_name)))

    memento.create_branch("main")
    memento.get_branch("main").fork("idea")

    assert ("created", "main") in events
    assert ("created", "idea") in events


def test_branch_catalogs_and_keeps_archived_lines(memento):
    memento.create_branch("main")
    memento.create_branch("idea")
    memento.create_branch("done")
    memento.archive_branch("done")

    total, first_page = memento.list_branch_catalog(offset=0, limit=2)
    assert total == 3
    assert [(index, ref.name, active) for index, ref, active in first_page] == [
        (1, "main", True),
        (2, "idea", True),
    ]

    _, second_page = memento.list_branch_catalog(offset=2, limit=2)
    assert [(index, ref.name, active) for index, ref, active in second_page] == [
        (3, "done", False)
    ]


def test_a_branch_name_cannot_escape_the_owner_root(memento):
    memento.create_branch("main")

    with pytest.raises(ValueError):
        memento.create_branch("../escape")
    with pytest.raises(ValueError):
        memento.create_branch(".hidden")
    with pytest.raises(ValueError):
        memento.get_branch("main").fork("../escape")


def test_fork_from_an_archived_branch_is_refused(memento):
    main = memento.create_branch("main")
    idea = main.fork("idea")
    memento.archive_branch("idea")

    with pytest.raises(RuntimeError):
        idea.fork("leaf")


# ── owner identity ──


def test_owner_defaults_to_the_directory_name(tmp_path: Path):
    memento = new_local_memento(tmp_path / "ego")
    assert memento.owner == "ego"


def test_owner_from_root_keeps_a_nested_name(tmp_path: Path):
    memento = new_local_memento_from_root(tmp_path / ".memento", "dreamers/journal")
    assert memento.owner == "dreamers/journal"
    assert memento.root == tmp_path / ".memento" / "dreamers" / "journal"


def test_a_branch_reports_its_owners_name(tmp_path: Path):
    memento = new_local_memento_from_root(tmp_path / ".memento", "ego", writable=True)
    branch = memento.create_branch("main")
    assert branch.owner == "ego"


def test_one_directory_is_one_owner_identity(tmp_path: Path):
    owner_dir = tmp_path / ".memento" / "ego"
    ego = new_local_memento(owner_dir, owner="ego", writable=True)

    with pytest.raises(ValueError):
        new_local_memento(owner_dir, owner="other")
    assert ego.owner == "ego"


@pytest.mark.parametrize("owner", ["", "../escape", "/absolute", "a/../../b"])
def test_an_owner_may_not_leave_the_memento_root(tmp_path: Path, owner: str):
    with pytest.raises(ValueError):
        new_local_memento_from_root(tmp_path / ".memento", owner)
