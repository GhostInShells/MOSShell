"""ScreenModel — the single source of truth for the screen body's window state.

One store, two faces: the channel drives it from the model side, the web surface
from the human side, and neither talks to the other directly.

Model
-----
There is one materialization pool. Every item lives in it. An item is
*additionally* in at most one group; an item in no group is **on the desktop** —
it is still there, still in the pool, just not arranged. The desktop is not a
group: it has no name, no layout, and cannot be arranged. It is the resting
state of the pool.

The screen shows exactly one thing at a time — one group, or the desktop. That
is ``arena()``. Switching the arena never moves an item between groups; it
changes which arrangement is presented.

Groups own their own layout. ``arrange`` sets one group's order and its
family/dir; switching away and back returns to what that group was told, in the
shape it was told. Fullscreen is per-group for the same reason: a group remembers
whether it was filling the stage.

The layout shape is a pure function of ``(n, family, dir)``. The model never says
*how big* anything is; it gives an ordered id list and the family, and the shape
falls out.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from math import ceil
from pathlib import Path

__all__ = [
    "Item",
    "Awaiting",
    "ScreenModel",
    "Layout",
    "Cell",

    "LayoutError",
    "WATCH_ARENA",
    "compute_layout",
    "grid_template",
]

FAMILIES = ("grid", "stack", "pip")
DIRS = ("lr", "tb")
PIP_CORNERS = ("br", "bl", "tr", "tl", "rail")
"""pip 的 dir 说的是"小窗待在哪"，不是轴方向: 四个角，或 ``rail`` ——
左侧栏的底部。``rail`` 不占舞台的格子: 它落在栏里, 所以不挡正在被展示的东西。"""


DEFAULT_LAYOUT = ("grid", "lr")
WATCH_ARENA = "@watch"
"""The pseudo-arena watch mode presents while something is active — never a real group."""
WATCH_LIMIT = 8
"""How many watched tiles the wall keeps before the oldest quiet one is squeezed out."""
WATCH_QUIET_SECONDS = 120.0
"""A watched tile retires by itself once it has been quiet this long."""
"""A group that was never arranged: equal split, left-to-right."""

DEFAULT_THEME = "moss"
"""Which palette a screen wears when nobody said: the framework's own green.

``kawaii-shell`` stays on the shelf — a theme is a choice, and the default is the
one the desk was made in. Two authorities over "the default" (a boot flag and a
store fallback) drifted apart once already; this constant is the only one.
"""


class LayoutError(ValueError):
    """A proposed arrangement cannot be laid out (bad family/dir, wrong item count)."""


@dataclass
class Awaiting:
    """A view waiting on a human decision — the screen marks its tile yellow."""

    description: str = ""
    """What is being waited for — shown on hover."""
    url: str | None = None
    """Where the human decides it; None = the item's own url."""


@dataclass
class Item:
    """A windowable thing in the materialization pool.

    ``group`` empty means the item is on the desktop. ``service`` is the mesh
    address this item was adopted from, when it came from a webview service —
    empty for items the model opened by hand.
    """

    id: str
    url: str
    label: str = ""
    group: str = ""
    service: str = ""
    icon: str | None = None
    description: str = ""
    """Human-facing explanation of the window — shown on hover, never as chrome."""
    face_line: str | None = None
    """What the tile says about itself right now — a node's own words, when it has any."""
    face_art: str | None = None
    """A still image for the tile, when the node offers one."""
    action: str | None = None
    """The node is doing something right now — an optional label (tile spins)."""

    awaiting: Awaiting | None = None
    """The node is waiting for a human decision (tile turns yellow)."""
    status_at: float = 0.0
    """When action/awaiting last changed — watch puts the most recent first."""

@dataclass(frozen=True)
class Cell:
    """One slot's grid coordinates (1-based, CSS grid line numbers)."""

    r: int
    c: int
    rs: int
    cs: int


@dataclass(frozen=True)
class Layout:
    """The resolved shape for one arrangement."""

    family: str
    dir: str
    cols: int
    rows: int
    cells: list[Cell]


@dataclass
class Group:
    """An arrangement: an ordered id list plus the layout it was told to take."""

    name: str
    ids: list[str] = field(default_factory=list)
    family: str = DEFAULT_LAYOUT[0]
    dir: str = DEFAULT_LAYOUT[1]
    description: str = ""
    """What this group is for — the human-facing line the sidebar shows on hover."""


def compute_layout(n: int, family: str, dir: str) -> Layout:
    """Resolve ``(n, family, dir)`` into grid coordinates.

    ``grid`` splits equally; ``stack`` gives one master (index 0) plus a strip of
    the rest. ``dir`` is the axis: ``lr`` fills a row first, ``tb`` a column first.

    ``pip`` is the picture-in-picture shape: one item takes the whole stage and the
    second rides in a small card over a corner of it (``dir`` = ``br`` / ``bl`` /
    ``tr`` / ``tl``). It is the only family whose cells overlap — that overlap is
    the point, so the corner reads as "still here", not as "the stage got smaller".
    """
    if family not in FAMILIES:
        raise LayoutError(f"unknown family {family!r} (grid | stack | pip)")
    if family == "pip":
        if dir not in PIP_CORNERS:
            raise LayoutError(f"pip dir must be one of {PIP_CORNERS}, got {dir!r}")
    elif dir not in DIRS:
        raise LayoutError(f"unknown dir {dir!r} (lr | tb)")
    if n <= 0:
        raise LayoutError("need at least one item to arrange")

    if family == "pip":
        if n != 2:
            raise LayoutError("pip takes exactly 2 items (one stage + one corner card)")
        # 20×20 的粗网格：主人占满整块，角落卡约 20% 宽、35% 高，贴在指定角。
        # rail 的格子只是个占位（页面用 fixed 把它摆进侧栏），主人照样占满舞台。
        if dir == "rail":
            return Layout("pip", dir, 20, 20, [Cell(1, 1, 20, 20), Cell(1, 1, 7, 4)])
        span_r, span_c = 7, 4
        rs = 1 if dir.startswith("t") else 20 - span_r + 1
        cs = 1 if dir.endswith("l") else 20 - span_c + 1
        return Layout(
            "pip", dir, 20, 20,
            [Cell(1, 1, 20, 20), Cell(rs, cs, span_r, span_c)],
        )

    if family == "stack":
        if n < 2:
            raise LayoutError("stack needs at least 2 items (one master + a strip)")
        m = n - 1
        if dir == "lr":
            cells = [Cell(1, 1, m, 1)]
            cells += [Cell(1 + k, 2, 1, 1) for k in range(m)]
            return Layout("stack", "lr", 2, m, cells)
        cells = [Cell(1, 1, 1, m)]
        cells += [Cell(2, 1 + k, 1, 1) for k in range(m)]
        return Layout("stack", "tb", m, 2, cells)

    # grid — cols = ceil(sqrt(n)) for n >= 4; n in {2, 3} lay out in one band along dir.
    if n == 1:
        cols, rows = 1, 1
    elif n == 2:
        cols, rows = (2, 1) if dir == "lr" else (1, 2)
    elif n == 3:
        cols, rows = (3, 1) if dir == "lr" else (1, 3)
    else:
        cols = ceil(n ** 0.5)
        rows = ceil(n / cols)
    cells = [Cell(k // cols + 1, k % cols + 1, 1, 1) for k in range(n)]
    return Layout("grid", dir, cols, rows, cells)


def grid_template(layout: Layout) -> tuple[str, str]:
    """The CSS ``grid-template-columns`` / ``grid-template-rows`` for a layout.

    Stack gives the master axis a 2:1 share; everything else is even — pip
    included, because its overlap comes from the cells, not from the tracks.
    """
    if layout.family == "stack":
        if layout.dir == "lr":
            return ("2fr 1fr", f"repeat({layout.rows}, 1fr)")
        return (f"repeat({layout.cols}, 1fr)", "2fr 1fr")
    return (f"repeat({layout.cols}, 1fr)", f"repeat({layout.rows}, 1fr)")


class ScreenModel:
    """Window state: the pool, the groups, the active arena, and the focus."""

    DESKTOP = ""
    """The desktop arena — no group. ``arena()`` returns this when the desktop shows."""

    def __init__(self) -> None:
        self._items: dict[str, Item] = {}
        self._groups: dict[str, Group] = {}
        self._arena: str = self.DESKTOP
        self._dismissed: dict[str, float] = {}
        """service address → the item id a human/model dismissed; a tombstone so
        auto-adoption does not resurrect it until the service stops and returns."""
        self._view_by: str = ""
        """Who last moved the view — ``human`` or ``model`` (empty = nobody yet).

        Provenance belongs to the state, not to a message: a signal can be dropped
        while the ghost is busy, and then "who did it" silently disappears. A field
        cannot be dropped.
        """

        self._focus: str | None = None
        self._watch: bool = False
        """Auto-follow: while on, active items fold into the projected view on top of
        the chosen arena (awaiting first, newest first). The base arena is untouched,
        so switching watch off returns exactly where the view was."""
        self._watch_added: list[str] = []
        """Ids that have become active while watch is on — newest first.
        Never retracted when the activity ends: a newer one takes the main slot."""
        self._presence: str = ""
        self._presence_default: str = ""
        """The occupant the node was configured with — ``--presence`` or a ``presence``
        command. Kept apart from ``_presence`` because a theme may lend the desk its
        own occupant: leaving that theme has to put this one back, and a scene that
        says nothing about occupants must not silently empty the desk."""
        """The page that *inhabits* the desk — the ghost itself, standing on home.

        Not an item: no handle, no group, no window. It is part of the desk the way
        the MOSS lettering is, which is the whole difference from ``overlay``: an
        overlay item is a pooled window that lost its chrome, so it has to be opened
        and therefore cannot be there at startup. A presence is set (or given to the
        node before it serves its first frame), so the screen *opens with someone on
        it* instead of showing an empty stage and waiting for a command.

        Empty = an unoccupied desk.
        """
        self._theme: str = DEFAULT_THEME
        """Which palette the desk wears — a name, not a set of colours.

        The colours live in ``themes/<name>.json`` as CSS variables, so a theme is
        something anyone can add by dropping a file in; the model only holds the
        choice. Keeping the choice in the state (rather than as a boot-time flag)
        means switching is a normal command that everyone can see.
        """
        self._overlay: str = ""
        """The item the human looks at *alone* — a view, not a layout.

        Deliberately independent of groups: a tile in the pool lives on the
        desktop (in no group), yet one click must show it full stage. Focus says
        where the human looks; it never says which group the item belongs to.
        """
        self._order: list[str] = []
        """The pool order, front (nearest the eye) → back.

        Explicit *state*, not a view derived from insertion time. The spiral on
        home reads this list: the front is the biggest, sharpest tile, and with
        more items than the pool can show, the front is also who stays visible.
        "What is near the eye" is a decision the model gets to make, so the list
        is the one thing ``raise`` writes — no per-item rank field (that would
        reintroduce ties, and with them a second authority over the same fact).
        A newly materialized item lands at the front.
        """
        self._next_index: int = 0
        """Monotonic item handle. Never recycled — an id must stay stable so a
        handle the model holds does not drift onto a later item after a destroy."""
        # -- journal & checkpoints (server-side memory, not browser storage) --
        # The page can drop its own memory at any reload; anything a discussion
        # passed through must survive in Python so a reloaded page can pull it back.
        self._journal: list[dict] = []
        self._journal_limit = 200
        self._ask_seq: int = 0
        # -- inbox: the human's bell (unread notes; purely UI-facing) ----------
        # Not a ledger: each entry is read/unread only, hover marks read, the
        # oldest beyond INBOX_LIMIT drops. No "handled" state to reconcile.
        self._inbox: list[dict] = []
        self._inbox_seq: int = 0
        self._inbox_rev: int = 0
        self.INBOX_LIMIT = 20
        # -- screen audio playback: server-side queue is the source of truth -----
        # The page is only a player: it asks for the next track on `ended`, and the
        # server decides what that is (repeat / shuffle / stop).
        self._audio_queue: list[dict] = []
        self._audio_cursor: int = -1
        self._audio_repeat: str = "off"
        self._audio_shuffle: bool = False
        self._audio_playing: bool = False
        self._audio_played: set[int] = set()
        self._audio_seq: int = 0
        # -- latest ghost context (ghost/context event) -------------------------
        self._context: dict | None = None

    # -- journal / checkpoints ------------------------------------------------

    def add_journal(self, kind: str, text: str, role: str = "", append: bool = False) -> None:
        """Append one item of the screen's conversation memory.

        ``append=True`` continues the newest entry of the same kind (streaming
        thinking/answer deltas coalesce into one block until ``close_journal``).
        """
        if not text:
            return
        now = time.time()
        if (append and self._journal and self._journal[-1]["kind"] == kind
                and self._journal[-1].get("role", "") == role
                and not self._journal[-1].get("closed")):
            self._journal[-1]["text"] += text
            return
        self._journal.append({
            "kind": kind, "text": text, "role": role, "at": now, "closed": False,
        })
        if len(self._journal) > self._journal_limit:
            del self._journal[: len(self._journal) - self._journal_limit]

    def close_journal(self, kind: str | None = None) -> None:
        if not self._journal:
            return
        last = self._journal[-1]
        if kind is None or last["kind"] == kind:
            last["closed"] = True

    def journal(self) -> list[dict]:
        return list(self._journal)

    # -- inbox (the human's bell) ---------------------------------------------

    def add_inbox(self, kind: str, title: str, text: str = "", url: str = "",
                  item_id: str = "") -> dict:
        """Add one unread note. Newest last internally; ``inbox()`` returns newest first."""
        self._inbox_seq += 1
        entry = {
            "id": self._inbox_seq, "kind": kind, "title": str(title),
            "text": str(text or ""), "url": str(url or ""),
            "item_id": str(item_id or ""), "at": time.time(), "read": False,
        }
        self._inbox.append(entry)
        if len(self._inbox) > self.INBOX_LIMIT:
            del self._inbox[: len(self._inbox) - self.INBOX_LIMIT]
        self._inbox_rev += 1
        return entry

    @property
    def inbox_rev(self) -> int:
        """Bumped on every inbox change — cheap comparison for who needs to broadcast."""
        return self._inbox_rev

    def inbox(self) -> list[dict]:
        """Newest first — the order the bell drawer shows."""
        return [dict(e) for e in reversed(self._inbox)]

    def unread_inbox(self) -> int:
        return sum(1 for e in self._inbox if not e.get("read"))

    def mark_inbox_read(self, ids: list[int] | None = None) -> bool:
        """Mark one entry (or all when ids is None) as seen. True when anything changed."""
        changed = False
        for e in self._inbox:
            if (ids is None or e["id"] in ids) and not e.get("read"):
                e["read"] = True
                changed = True
        if changed:
            self._inbox_rev += 1
        return changed

    # -- ask (a question with options; its history is the checkpoint list) -----

    def add_ask(self, question: str, options: list[str], n: int = 1) -> dict:
        """Register one ask — a question for the human with selectable options."""
        self._ask_seq += 1
        entry = {
            "seq": self._ask_seq, "question": str(question),
            "options": [str(o) for o in (options or [])], "n": max(1, int(n or 1)),
            "selected": [], "status": "pending", "at": time.time(),
        }
        self._journal.append({"kind": "ask", **entry})
        if len(self._journal) > self._journal_limit:
            del self._journal[: len(self._journal) - self._journal_limit]
        self.add_inbox("ask", entry["question"], " | ".join(entry["options"]))
        return entry

    def _ask_entry(self, seq: int) -> dict | None:
        for e in reversed(self._journal):
            if e.get("kind") == "ask" and e.get("seq") == seq:
                return e
        return None

    def latest_ask(self) -> dict | None:
        for e in reversed(self._journal):
            if e.get("kind") == "ask":
                return e
        return None

    def pending_ask(self) -> dict | None:
        for e in reversed(self._journal):
            if e.get("kind") == "ask" and e.get("status") == "pending":
                return e
        return None

    def set_ask_selected(self, seq: int, selected: list[int]) -> dict | None:
        e = self._ask_entry(seq)
        if e is None:
            return None
        e["selected"] = [int(i) for i in selected][: max(1, int(e.get("n", 1)))]
        return e

    def resolve_ask(self, seq: int, status: str) -> dict | None:
        e = self._ask_entry(seq)
        if e is None:
            return None
        e["status"] = status
        return e

    # -- queries -----------------------------------------------------------

    def items(self) -> list[Item]:
        return list(self._items.values())

    def get(self, item_id: str) -> Item | None:
        return self._items.get(item_id)

    def groups(self) -> list[str]:
        """Group names in creation order."""
        return list(self._groups.keys())

    def group_description(self, group: str) -> str:
        g = self._groups.get(group)
        return g.description if g is not None else ""

    def group_items(self, group: str) -> list[str]:
        """The ordered id list of a group (empty if the group does not exist)."""
        g = self._groups.get(group)
        return list(g.ids) if g is not None else []


    def arena(self) -> str:
        """What the screen shows: a group name, or ``DESKTOP`` (empty string).

        In watch mode the presented view is the base arena with watch-added
        items folded in; the chosen arena stays underneath.
        """
        if self._watch and self._watch_added:
            return WATCH_ARENA
        return self._arena

    def arena_items(self) -> list[str]:
        """The ids laid out on the stage — the active group's, or empty on the desktop."""
        if self._watch and self._watch_added:
            return self.watch_presentation()
        return self.group_items(self._arena) if self._arena else []
    def active_group(self) -> Group | None:
        """The active group object, or None when the desktop is showing."""
        return self._groups.get(self._arena) if self._arena else None

    def desktop_items(self) -> list[str]:
        """Ids on the desktop — in the pool but in no group."""
        return [i.id for i in self._items.values() if not i.group]

    def pool_order(self) -> list[str]:
        """Every pooled item, front → back — the order the pool spirals through."""
        return [i for i in self._order if i in self._items]


    def watch_on(self) -> bool:
        """Auto-follow mode — active tiles fold into the projected view on their own."""
        return self._watch

    def set_watch(self, on: bool) -> bool:
        """Turn watch on/off; returns whether it actually changed."""
        on = bool(on)
        if self._watch == on:
            return False
        self._watch = on
        if on:
            self._focus = None
            seed = [i for i in self._items.values()
                    if i.awaiting is not None or i.action is not None]
            seed.sort(key=lambda i: (i.awaiting is None, -i.status_at))
            self._watch_added = [i.id for i in seed]
        else:
            self._watch_added = []
        self._view_by = "model"
        return True

    def _watch_prune(self) -> None:
        """Drop watched items that have gone quiet for longer than the quiet window."""
        now = time.time()
        kept = []
        for item_id in self._watch_added:
            item = self._items.get(item_id)
            if item is None:
                continue
            if item.awaiting is not None or item.action is not None:
                kept.append(item_id)
            elif now - item.status_at < WATCH_QUIET_SECONDS:
                kept.append(item_id)
        self._watch_added = kept

    def watch_next_expiry(self) -> float | None:
        """Seconds until the next watched item goes quiet for longer than the window."""
        if not self._watch:
            return None
        now = time.time()
        expiries = []
        for item_id in self._watch_added:
            item = self._items.get(item_id)
            if item is None or item.awaiting is not None or item.action is not None:
                continue
            expiries.append(item.status_at + WATCH_QUIET_SECONDS - now)
        if not expiries:
            return None
        return max(0.0, min(expiries))

    def watch_presentation(self) -> list[str]:
        """The watch wall: awaiting lane first (pinned), then the gallery, then the base arena.

        Awaiting items are pinned in front, oldest waiting first, and never moved by
        other activity. The gallery is ordered by most recent activity. A watched item
        is not retracted the moment it stops, but retires on its own once quiet for
        WATCH_QUIET_SECONDS; over WATCH_LIMIT the oldest quiet one is squeezed out.
        """
        self._watch_prune()
        base = self.group_items(self._arena) if self._arena else []
        watched = [i for i in self._watch_added if i in self._items]
        waiting = sorted(
            [i for i in watched if self._items[i].awaiting is not None],
            key=lambda i: self._items[i].status_at,
        )
        gallery = sorted(
            [i for i in watched if i not in waiting],
            key=lambda i: -self._items[i].status_at,
        )
        kept = (waiting + gallery)[:WATCH_LIMIT]
        rest = [i for i in base if i not in kept]
        return kept + rest

    def _note_watch(self, item_id: str) -> None:
        """Record that an item became active — newest wins the main slot."""
        if not self._watch or item_id not in self._items:
            return
        if item_id in self._watch_added:
            self._watch_added.remove(item_id)
        self._watch_added.insert(0, item_id)

    def focus(self) -> str | None:
        """The single item shown full stage, or None. Orthogonal to groups."""
        return self._focus
    def view_by(self) -> str:
        """Who moved the view last: ``human`` / ``model`` / ``""`` (nobody yet)."""
        return self._view_by

    def overlay(self) -> str:
        """The item standing over the screen with no window chrome, or ``""``."""
        return self._overlay

    def theme(self) -> str:
        return self._theme

    def set_theme(self, name: str | None) -> None:
        self._theme = (name or "").strip() or DEFAULT_THEME

    def presence(self) -> str:
        """The page inhabiting the desk — the ghost standing on home, or ``""``."""
        return self._presence

    def set_presence(self, url: str | None) -> None:
        """Put a page on the desk as its inhabitant (``None``/``""`` empties it).

        Separate from ``set_overlay`` on purpose: an occupant has no handle to
        reference, survives every rearrange (it is furniture, not a window), and is
        what the human sees before the model has said anything at all.

        This is the *current* occupant. A theme may lend the desk its own one for a
        while (see ``set_presence_default`` / ``restore_presence``): "who stands
        here" is part of a scene, so switching scenes can change it — and switching
        back has to put the original one back, which is why the default is kept.
        """
        self._presence = url or ""

    def set_presence_default(self, url: str | None) -> None:
        """Set the occupant this node was configured with — and show it now.

        What ``--presence`` at startup and an explicit ``presence`` command mean:
        "this desk is inhabited by this page". A theme that brings its own occupant
        overrides it without destroying it, so the next theme that does not still
        finds it there.
        """
        self._presence_default = url or ""
        self._presence = self._presence_default

    def presence_default(self) -> str:
        """The configured occupant, ignoring whatever theme is currently worn."""
        return self._presence_default

    def restore_presence(self) -> None:
        """Drop a theme's borrowed occupant and put the configured one back."""
        self._presence = self._presence_default

    def set_overlay(self, item_id: str | None, *, by: str = "model") -> None:
        """Let one item stand *on* the screen instead of being shown by it.

        Unlike focus, this changes nothing about what the screen shows — the arena
        keeps rendering underneath. That is the whole point: the thing in the middle
        is not a window replacing the desk, it is a presence over it.
        """
        if item_id:
            self._require(item_id)
        self._overlay = item_id or ""
        self._view_by = by

    def set_focus(self, item_id: str | None, *, by: str = "model") -> None:
        """Point the view at one item (None = leave focus). Any pooled item will do."""
        if item_id is not None:
            self._require(item_id)
        self._focus = item_id
        self._view_by = by

    def note_view_by(self, by: str) -> None:
        """Record *who* moved the view without moving it.

        For human moves that change something else (sending an item back to the
        desktop): the provenance is still a fact worth keeping in the state.
        """
        self._view_by = by

    def _choosing_a_view_drops_the_override(self, by: str) -> None:
        """Picking a base view cancels the focus and the watch wall.

        Two view-setters must not stack: the rail says "show me this group", the
        focus says "show me this one item", the watch wall says "show me what is
        active". The later one wins — otherwise clicking home while focused or
        while watch has a wall up leaves you staring at the same thing, which
        reads as a broken button (hover kept re-sending switch_view, the view
        never changed). Watch stays on: the next activity folds in again.
        """
        self._focus = None
        self._watch_added = []
        self._view_by = by

    def family(self) -> str:
        g = self.active_group()
        return g.family if g is not None else DEFAULT_LAYOUT[0]

    def dir(self) -> str:
        g = self.active_group()
        return g.dir if g is not None else DEFAULT_LAYOUT[1]


    def layout(self) -> Layout | None:
        """The active group's resolved layout, or None on the desktop."""
        if self._watch and self._watch_added:
            ids = self.watch_presentation()
            if ids:
                waiting = any(self._items[i].awaiting is not None
                              for i in ids if i in self._items)
                if waiting and len(ids) >= 2:
                    return compute_layout(len(ids), "stack", "lr")
                return compute_layout(len(ids), "grid", "lr")
        g = self.active_group()
        if g is None or not g.ids:
            return None
        return compute_layout(len(g.ids), g.family, g.dir)

    def group_of(self, item_id: str) -> str:
        item = self._items.get(item_id)
        return item.group if item is not None else ""

    def service_of(self, item_id: str) -> str:
        item = self._items.get(item_id)
        return item.service if item is not None else ""

    def item_of_service(self, address: str) -> Item | None:
        for item in self._items.values():
            if item.service and item.service == address:
                return item
        return None

    def adopted(self) -> dict[str, str]:
        """service address → item id, for every item that came from a service."""
        return {i.service: i.id for i in self._items.values() if i.service}

    def dismissed(self) -> set[str]:
        return set(self._dismissed)

    # -- materialization ---------------------------------------------------

    def open(
        self,
        url: str,
        *,
        label: str = "",
        group: str = "",
        service: str = "",
        icon: str | None = None,
        description: str = "",
    ) -> Item:
        """Materialize a window into the pool; the store assigns its handle.

        The returned item's ``id`` is a monotonic index the caller uses as the
        handle for every later command — the model never invents a name. Default
        resting place is the desktop. Pass ``group`` to land it directly in a
        group (creating the group on first use). ``service`` records the mesh
        address it was adopted from, when it came from a webview service.
        """
        if not url:
            raise ValueError("url is required")
        if group and group not in self._groups:
            self._groups[group] = Group(name=group)
        item_id = str(self._next_index)
        self._next_index += 1
        item = Item(
            id=item_id, url=url, label=label or item_id, group=group,
            service=service, icon=icon, description=description,
        )
        self._items[item_id] = item
        # 新的落在最前面：池子是"我正在看的东西"，刚出现的东西本来就该离眼睛最近。
        self._order.insert(0, item_id)
        if group:
            self._groups[group].ids.append(item_id)
        # A hand-opened item is never tombstoned — it is a deliberate act.
        if service:
            self._dismissed.pop(service, None)
        return item

    def navigate(self, item_id: str, url: str) -> Item:
        """Point a hand-opened item at a new url. Rejected for adopted views.

        An adopted item's url is owned by its node — repointing it here would
        make the screen lie about what that node is. Only hand-opened items
        (``service`` empty) may be re-pointed; a ``page.goto``-style move.
        """
        item = self._require(item_id)
        if item.service:
            raise ValueError(
                f"#{item_id} is a webview window — its url belongs to its node, "
                f"not the screen"
            )
        if not url:
            raise ValueError("url is required")
        item.url = url
        return item

    def raise_to_front(self, item_ids: list[str]) -> list[str]:
        """Pull items to the front of the pool, in the order given; the rest follow.

        A pure reordering of the current list: the named ids end up at the front
        in exactly the order they were passed, everything else keeps its relative
        order behind them. No rank field, no ties, no incremental drift — calling
        it again with the same ids changes nothing.

        Returns the resulting order, so a caller can report what it now shows.
        """
        if not item_ids:
            raise ValueError("raise needs at least one id")
        if len(set(item_ids)) != len(item_ids):
            raise ValueError(f"duplicate ids in {item_ids!r}")
        for item_id in item_ids:
            self._require(item_id)
        for item_id in reversed(item_ids):
            self._order.remove(item_id)
            self._order.insert(0, item_id)
        return self.pool_order()

    def adopt(
        self,
        address: str,
        url: str,
        *,
        label: str,
        icon: str | None = None,
        description: str = "",
    ) -> Item | None:
        """Materialize a window discovered on the mesh (webview service).

        Lands on the desktop, never in a group — a discoverer that quietly
        arranged things would be choosing layout, which is the model's job.
        Returns None when the address is tombstoned or already present; the
        caller treats that as "nothing to do".
        """
        if address in self._dismissed:
            return None
        if self.item_of_service(address) is not None:
            return None
        return self.open(
            url, label=label, service=address, icon=icon, description=description
        )

    def set_face(self, item_id: str, line: str | None, art: str | None) -> Item | None:
        """Record what an item says about itself — a face, not a move.

        Belongs to the item's *identity in the pool*, not to any arrangement: the
        same face shows whichever view is looking, grouped or on the desktop.
        Returns the item when something actually changed, else None — callers use
        that to decide whether a frame is worth sending.
        """
        item = self._items.get(item_id)
        if item is None:
            return None
        if item.face_line == line and item.face_art == art:
            return None
        item.face_line = line
        item.face_art = art
        return item

    def set_status(
        self,
        item_id: str,
        action: str | None,
        awaiting: Awaiting | None,
    ) -> Item | None:
        """Record what an item is *doing* right now — running, or waiting on a human.

        Same pool-identity rule as ``set_face``: the status belongs to the item,
        not to any arrangement. Returns the item when it actually changed, else
        None, so callers know whether a frame is worth sending.
        """
        item = self._items.get(item_id)
        if item is None:
            return None

        if item.action == action and item.awaiting == awaiting:
            return None
        was_awaiting = item.awaiting
        item.action = action
        item.awaiting = awaiting
        item.status_at = time.time()
        if awaiting is not None and was_awaiting is None:
            self.add_inbox(
                "awaiting",
                awaiting.description or item.label or item.url,
                url=awaiting.url or item.url,
                item_id=item.id,
            )
        if action is not None or awaiting is not None:
            self._note_watch(item_id)
        return item
    def release(self, address: str) -> Item | None:
        """Drop the item adopted from a service that went away.

        A non-tombstone removal — the service is gone, not dismissed, so the
        tombstone is cleared and a later re-announce is adopted afresh.
        """
        item = self.item_of_service(address)
        self._dismissed.pop(address, None)
        if item is None:
            return None
        return self._remove(item.id)

    def dismiss(self, item_id: str) -> Item | None:
        """Send an item back to the desktop — off any group, still in the pool.

        A soft move: the item stays (and keeps its service), so it remains visible
        on the desktop. It is not a tombstone — only ``destroy`` is.
        """
        item = self._items.get(item_id)
        if item is None or not item.group:
            return None
        self._detach(item_id, item.group)
        item.group = ""
        self._prune_empty_groups()
        return item

    def destroy(self, item_id: str) -> Item | None:
        """Remove an item from the pool entirely.

        A hand-removal, not a service going away: if the item was adopted, its
        tombstone is raised so auto-adoption does not bring it straight back.
        """
        item = self._items.get(item_id)
        if item is None:
            return None
        if item.service:
            self._dismissed[item.service] = time.time()
        return self._remove(item_id)

    # -- grouping ----------------------------------------------------------

    def arrange(
        self,
        group: str,
        ids: list[str],
        *,
        family: str,
        dir: str,
        description: str = "",
        by: str = "model",
    ) -> Layout:
        """Put ``ids`` into ``group``, in that order, with that layout, and show it.

        This is the model's whole move: pick items (any subset of the pool), name
        the arrangement, and it exists. An item may be in only one group, so any
        listed item currently elsewhere in the pool is moved here. The group is
        created on first use; arranging it never deletes other groups.
        """
        if not group:
            raise ValueError("group name is required")
        if not ids:
            raise ValueError("arrange needs at least one item")
        unknown = [i for i in ids if i not in self._items]
        if unknown:
            raise ValueError(
                f"unknown item(s): {', '.join(unknown)} — items() lists them"
            )
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate ids in arrange: {', '.join(ids)}")
        layout = compute_layout(len(ids), family, dir)

        # Every listed item may currently be elsewhere (another group or the
        # desktop); detach it there before it lands here.
        for item_id in ids:
            item = self._items[item_id]
            if item.group and item.group != group:
                self._detach(item_id, item.group)

        target = self._groups.get(group)
        if target is None:
            target = Group(name=group)
            self._groups[group] = target
        # The caller named the order — an earlier arrangement must not outvote it.
        # (Keeping the old prefix and appending the new ones made re-arranging an
        # existing group unable to reorder it at all: ``ids`` was silently a set.)
        target.ids = list(ids)
        target.family = family
        target.dir = dir
        if description:
            target.description = description
        for item_id in ids:
            self._items[item_id].group = group
        self._prune_empty_groups()
        self._choosing_a_view_drops_the_override(by)
        self._arena = group
        return layout

    def activate(self, group: str, *, by: str = "model") -> None:
        """Show a group, or the desktop (``""``). Cancels any focus."""
        self._choosing_a_view_drops_the_override(by)
        if group == self.DESKTOP:
            self._arena = self.DESKTOP
            return
        if group not in self._groups:
            raise ValueError(f"no group {group!r} — groups(): {self.groups()}")
        self._arena = group

    def float_all(self, *, by: str = "model") -> list[str]:
        """Send the active group's items back to the desktop; show the desktop."""
        self._choosing_a_view_drops_the_override(by)
        freed = self.group_items(self._arena)
        for item_id in freed:
            item = self._items.get(item_id)
            if item is not None:
                item.group = ""
        g = self._groups.get(self._arena)
        if g is not None:
            g.ids = []
        self._prune_empty_groups()
        self._arena = self.DESKTOP
        return freed

    # -- screen audio playback ------------------------------------------------

    AUDIO_REPEAT = ("off", "all", "one")

    def audio_state(self) -> dict:
        """The player state the page draws and the `audio` notice reports."""
        return {
            "queue": [dict(e) for e in self._audio_queue],
            "cursor": self._audio_cursor,
            "repeat": self._audio_repeat,
            "shuffle": self._audio_shuffle,
            "playing": self._audio_playing,
        }

    def audio_current(self) -> dict | None:
        if 0 <= self._audio_cursor < len(self._audio_queue):
            return self._audio_queue[self._audio_cursor]
        return None

    def _audio_entry(self, file: str, url: str, title: str = "", description: str = "") -> dict:
        self._audio_seq += 1
        return {
            "id": self._audio_seq,
            "file": file,
            "url": url,
            "title": (title or "").strip() or Path(file).name or file,
            "description": description or "",
        }

    def audio_play(self, file: str, url: str, title: str = "", description: str = "") -> dict:
        """Insert at the cursor and play now — the queue doubles as history + upcoming."""
        entry = self._audio_entry(file, url, title, description)
        at = max(0, min(self._audio_cursor + 1, len(self._audio_queue)))
        self._audio_queue.insert(at, entry)
        self._audio_cursor = at
        self._audio_playing = True
        self._audio_played.add(entry["id"])
        return entry

    def audio_enqueue(self, file: str, url: str, title: str = "", description: str = "") -> tuple[dict, bool]:
        """Append to the queue; returns ``(entry, started)`` — idle starts playing."""
        entry = self._audio_entry(file, url, title, description)
        self._audio_queue.append(entry)
        started = False
        if self._audio_cursor < 0:
            self._audio_cursor = 0
            self._audio_playing = True
            started = True
            self._audio_played.add(entry["id"])
        return entry, started

    def audio_stop(self) -> None:
        """Stop playback; the queue and cursor stay (clear is a separate move)."""
        self._audio_playing = False

    def audio_resume(self) -> dict | None:
        """Resume the current entry (page play button); None if the queue/cursor is empty."""
        cur = self.audio_current()
        if cur is None:
            return None
        self._audio_playing = True
        self._audio_played.add(cur["id"])
        return cur

    def audio_clear(self) -> None:
        self._audio_queue = []
        self._audio_cursor = -1
        self._audio_playing = False
        self._audio_played.clear()

    def audio_jump(self, entry_id: int) -> dict | None:
        """Play one entry of the queue by id (the drawer's click)."""
        for i, e in enumerate(self._audio_queue):
            if e["id"] == int(entry_id):
                self._audio_cursor = i
                self._audio_playing = True
                self._audio_played.add(e["id"])
                return e
        return None

    def audio_remove(self, entry_id: int) -> dict | None:
        """Remove one entry; returns the current entry when playback should move to it."""
        for i, e in enumerate(self._audio_queue):
            if e["id"] != int(entry_id):
                continue
            was_current = i == self._audio_cursor
            del self._audio_queue[i]
            self._audio_played.discard(e["id"])
            if not self._audio_queue:
                self._audio_cursor = -1
                self._audio_playing = False
                return None
            if i < self._audio_cursor:
                self._audio_cursor -= 1
            elif self._audio_cursor >= len(self._audio_queue):
                self._audio_cursor = len(self._audio_queue) - 1
            if was_current:
                self._audio_played.add(self._audio_queue[self._audio_cursor]["id"])
                return self._audio_queue[self._audio_cursor]
            return self.audio_current()
        return self.audio_current()

    def _audio_shuffle_pick(self) -> int | None:
        ids = {e["id"] for e in self._audio_queue}
        self._audio_played &= ids
        remaining = [
            i for i, e in enumerate(self._audio_queue) if e["id"] not in self._audio_played
        ]
        if not remaining:
            if self._audio_repeat == "off":
                return None
            self._audio_played.clear()
            remaining = [i for i in range(len(self._audio_queue)) if i != self._audio_cursor]
        if not remaining:
            remaining = list(range(len(self._audio_queue)))
        return random.choice(remaining) if remaining else None

    def audio_next(self, *, automatic: bool = False) -> dict | None:
        """Advance per repeat/shuffle. ``automatic`` is the track-ended path."""
        n = len(self._audio_queue)
        if n == 0:
            self._audio_cursor = -1
            self._audio_playing = False
            return None
        if automatic and self._audio_repeat == "one":
            cur = self.audio_current()
            self._audio_playing = cur is not None
            return cur
        if self._audio_shuffle:
            idx = self._audio_shuffle_pick()
            if idx is None:
                self._audio_playing = False
                return None
        else:
            idx = self._audio_cursor + 1
            if idx >= n:
                if self._audio_repeat == "all":
                    idx = 0
                else:
                    self._audio_playing = False
                    return None
        self._audio_cursor = idx
        self._audio_playing = True
        entry = self._audio_queue[idx]
        self._audio_played.add(entry["id"])
        return entry

    def audio_ended(self) -> dict | None:
        """The page reports the current track finished — pick the next (or stop)."""
        return self.audio_next(automatic=True)

    def audio_settings(self, repeat: str = "", shuffle: bool | None = None) -> dict:
        if repeat:
            if repeat not in self.AUDIO_REPEAT:
                raise ValueError(f"repeat must be one of {self.AUDIO_REPEAT}, got {repeat!r}")
            self._audio_repeat = repeat
        if shuffle is not None:
            self._audio_shuffle = bool(shuffle)
        return {"repeat": self._audio_repeat, "shuffle": self._audio_shuffle}

    def audio_load(self, data: object) -> None:
        """Replace the queue from a saved list (dict with queue/repeat/shuffle, or a bare list)."""
        if isinstance(data, dict):
            entries = data.get("queue") or []
            repeat = data.get("repeat")
            shuffle = data.get("shuffle")
        elif isinstance(data, list):
            entries = data
            repeat = None
            shuffle = None
        else:
            entries = []
            repeat = shuffle = None
        self._audio_queue = []
        self._audio_played.clear()
        self._audio_seq = 0
        for e in entries:
            if not isinstance(e, dict) or not e.get("file"):
                continue
            self._audio_queue.append(self._audio_entry(
                str(e.get("file", "")), str(e.get("url", "")),
                str(e.get("title", "")), str(e.get("description", "")),
            ))
        self._audio_cursor = 0 if self._audio_queue else -1
        self._audio_playing = bool(self._audio_queue)
        if self._audio_queue:
            self._audio_played.add(self._audio_queue[0]["id"])
        if isinstance(repeat, str) and repeat in self.AUDIO_REPEAT:
            self._audio_repeat = repeat
        if shuffle is not None:
            self._audio_shuffle = bool(shuffle)

    def audio_notice(self, *, muted: bool = False) -> str | None:
        """The `audio` named notice — one line of player state, None when idle/empty."""
        n = len(self._audio_queue)
        if n == 0:
            return None
        cur = self.audio_current()
        idx = f"{self._audio_cursor + 1}/{n}" if cur is not None else f"-/{n}"
        if self._audio_playing:
            if muted:
                return f"paused (muted) · {cur['title']} ({idx})" if cur else "paused (muted)"
            if cur is not None:
                return (
                    f"playing: {cur['title']} ({idx}) · loop {self._audio_repeat} · "
                    f"shuffle {'on' if self._audio_shuffle else 'off'}"
                )
        if cur is not None:
            return (
                f"stopped: {cur['title']} ({idx}) · loop {self._audio_repeat} · "
                f"shuffle {'on' if self._audio_shuffle else 'off'}"
            )
        return f"idle ({n} in queue)"

    # -- ghost context (window accounting) ------------------------------------

    def set_context(self, data: dict | None) -> None:
        self._context = dict(data) if data else None

    def context(self) -> dict | None:
        return dict(self._context) if self._context else None

    # -- internals ---------------------------------------------------------

    def _detach(self, item_id: str, group: str) -> None:
        """Pull an item out of ``group``'s order."""
        g = self._groups.get(group)
        if g is None:
            return
        if item_id in g.ids:
            g.ids.remove(item_id)

    def _prune_empty_groups(self) -> None:
        for name in [n for n, g in self._groups.items() if not g.ids]:
            del self._groups[name]
            if self._arena == name:
                self._arena = self.DESKTOP

    def _remove(self, item_id: str) -> Item | None:
        item = self._items.pop(item_id, None)
        if item is None:
            return None
        if item_id in self._order:
            self._order.remove(item_id)
        if self._focus == item_id:
            self._focus = None
        if item.group:
            g = self._groups.get(item.group)
            if g is not None and item_id in g.ids:
                g.ids.remove(item_id)
        self._prune_empty_groups()
        return item

    def _require(self, item_id: str) -> Item:
        item = self._items.get(item_id)
        if item is None:
            raise KeyError(f"no item {item_id!r} — items(): {[i.id for i in self.items()]}")
        return item
