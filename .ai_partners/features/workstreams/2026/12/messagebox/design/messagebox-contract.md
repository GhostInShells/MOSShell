# MessageBox Contract

> Settled with thirdgerb on D10 (2026-12-10). This page is the implementable shape;
> reasoning and rejected alternatives are in `../FEATURE.md`.

## 1. Addresses

```
<kind>/<namespace>/<name>

kind      := cell | emanation | agent | human
namespace := <ghost-name> | workspace
name      := [a-z0-9][a-z0-9._-]*
```

Three levels, always. `kind` makes the address self-describing and is a closed
vocabulary — an unknown kind is a parse error, never a heuristic. `namespace`
is the minting domain: a ghost name, or `workspace` for ghost-less/shared
things. `name` is minted at creation and never derived from a path, display
name or alias; renaming retires the old address and mints a new name.

```
cell/workspace/host
emanation/moss/worker-works
agent/moss/ego
human/workspace/thirdgerb
```

Aliases (mesh alias, node alias, dsh session id) resolve at the edge; the store
only ever sees canonical addresses.

## 2. Message

```python
class Message(BaseModel):
    msg_id: str          # ULID, minted by the writer, dedupe key
    seq: int             # assigned by the store on append, monotonic
    group: str           # routing stream, e.g. "werewolf/7"
    sender: str = ""     # address
    to: str = ""         # optional directed address
    tags: tuple[str, ...] = ()
    message_type: str = ""   # "" = text; "json" / "ctml" / ...
    description: str = ""    # optional display line
    body: str = ""
    created_at: float    # epoch seconds, writer clock
```

`message_type` describes serialization only; an unknown type is opaque text.
`description` is optional; a display layer falls back to the first line of the
body.

## 3. Group

```python
class MessageGroup(BaseModel):
    name: str            # "werewolf/7" — segments of [a-z0-9][a-z0-9_-]*
    description: str = ""
    tier: int = 2        # 1 state face | 2 hint | 3 silent
    weight: int = 0
    min_priority: str | None = None
    max_priority: str | None = None
    created_at: float
    updated_at: float
```

A group is created lazily by the first publish with defaults. Removing a group
is allowed only while it holds no messages.

## 4. Store

```python
class MessageStore(ABC):
    def ensure_group(name, description="", tier=2, weight=0) -> MessageGroup
    def get_group(name) -> MessageGroup | None
    def list_groups() -> list[MessageGroup]
    def remove_group(name) -> None                 # refuses a non-empty group
    def append(message: Message) -> Message        # assigns seq, idempotent on msg_id
    def fetch(groups, after: Mapping[str, int], limit: int) -> list[Message]
    def cursors(receiver: str) -> dict[str, int]
    def set_cursor(receiver: str, group: str, seq: int) -> None   # monotonic
    def count_unread(receiver: str, groups) -> int
    def close() -> None
```

`fetch` returns messages with `seq > after[group]` for each group, merged in
ascending seq order, at most `limit` total. An empty `groups` means every
existing group.

## 5. Inbox

`Inbox(store, receiver)` is a stateless lens:

- `read(groups=(), limit=10)` — fetch after the receiver's cursors, then advance
  each touched group's cursor to the largest returned seq.
- `peek(groups=(), limit=10)` — same fetch, no cursor movement.
- `mark_read(group, seq=None)` — advance to `seq` or the group's latest.
- `unread(groups=())` — derived count, never stored.

A cursor never moves backwards. Losing the tail of a cursor update re-delivers
a few already-read messages; it never loses one.

## 6. Box and bus

```python
class MessageBus(Protocol):
    def publish(self, message: Message) -> None
    def subscribe(self, callback: Callable[[Message], None]) -> Callable[[], None]
    def close(self) -> None

class MessageBox(ABC):
    def publish(group, body, *, sender="", to="", tags=(), message_type="",
                description="", created_at=None) -> Message
    def inbox(receiver: str) -> Inbox
    def subscribe(receiver: str, filter: MessageFilter,
                  callback: Callable[[Message], None]) -> MessageSubscription
    def close() -> None
```

Order on publish: validate group/addresses, `ensure_group`, `append`, then
`bus.publish`. A bus failure is logged and never loses the stored message.
The in-process bus is the default for a single process and for contract tests;
a topic-backed bus is added without changing the box.

## 7. Filter

```python
class MessageFilter(BaseModel):
    groups: tuple[str, ...] = ()
    senders: tuple[str, ...] = ()
    to: str = ""
    tags_all: tuple[str, ...] = ()
    tags_any: tuple[str, ...] = ()
    message_types: tuple[str, ...] = ()
```

Empty fields are wildcards. A non-empty `to` matches only messages addressed
to it (`message.to == to`); a message with an empty `to` is a broadcast and
matches any filter.

## 8. Storage

sqlite file per isolation scope: `<ghost_home>/runtime/messagebox.db` when a
ghost exists, `.<workspace>/runtime/messagebox.db` otherwise. Tables:
`groups`, `messages(seq INTEGER PRIMARY KEY AUTOINCREMENT, msg_id UNIQUE, ...)`,
`cursors(receiver, group_name, last_seq)` with a composite index on
`messages(group_name, seq)`. WAL, `busy_timeout=5000`, `synchronous=NORMAL`.
