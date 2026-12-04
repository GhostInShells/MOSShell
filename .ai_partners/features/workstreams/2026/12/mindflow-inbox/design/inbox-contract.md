# Inbox Contract

> Settled with thirdgerb on D04 (2026-12-04). This page is the implementable shape; the
> reasoning and the rejected alternatives are in `../FEATURE.md`.
>
> Reading rule: this is the contract, not a discussion. Anything marked **open** is known to be
> undecided; everything else is decided and must not be silently changed by an implementation.

## 1. Vocabulary

- **group** — an address with a name and a description. A direct message is a group with one
  reader, not a second concept.
- **delivery** — one `inbox` signal arriving with a group address.
- **message** — the stored form of a delivery: `id / from / title / content / priority / created`.
- **hint** — the impulse an arrival may produce: group + title. Never the body.
- **state face** — what the ghost sees without pulling: the aggregate line, plus pinned (T1)
  groups.
- **cursor** — per group, the seq of the last message read. Read-is-read; there is no ack.

## 2. Data shapes

```python
class InboxGroup(BaseModel):
    name: str                 # address; slug-like, unique within a ghost
    description: str = ''     # why this group exists — the sender is told this string
    tier: int = 2             # 1 | 2 | 3 — visibility governance, not urgency (see §5)
    weight: int = 0           # ordering weight in `groups()`; higher first
    min_priority: str | None = None   # deliveries below this produce no impulse
    max_priority: str | None = None   # cap on the impulse priority
    created: datetime
    updated: datetime


class InboxMessage(BaseModel):
    seq: int                  # 1-based, per group, contiguous
    id: str                   # ULID; the message's own identity
    group: str
    sender: str               # `ego` / `emanation:<kind>/<name>` / `node:<alias>` / `human:<name>`
    title: str
    content: str = ''
    priority: str             # the sender's own claim, carried from the signal
    created: datetime


class InboxState(BaseModel):
    cursor: int = 0           # last read seq; 0 = nothing read
    last_seq: int = 0         # unread = last_seq - cursor (derived, not stored)
    last_title: str = ''
    last_at: datetime | None = None
    updated: datetime
```

`unread` is **derived** (`last_seq - cursor`); storing it separately would create a second truth.

## 3. Signal

One signal name, one shape. The payload is carried **entirely in metadata** — `Signal.messages`
stays empty, so the inbox never rides the message protocol:

```python
class InboxSignalMeta(SignalMeta):
    group: str        # required; the address
    owner: str        # sender identity, same vocabulary as InboxMessage.sender
    title: str        # required; one line
    content: str = '' # body; read only through `read`/`peek`
```

- `Signal.priority` is the **sender's own claim**, not a tier. Default is the framework's
  `INFO`; the sender may raise or lower it.
- `Signal.created_at` is the arrival time; it is what the message stores.
- The signal is posted with a meta-only constructor (e.g. `Signal.new('inbox', metadata=...)`);
  no `Message` is attached.

## 4. Arrival pipeline

```
signal arrives
  → validate meta (group non-empty, title non-empty)
  → ensure group exists        (lazy create with defaults, §7)
  → append message             (seq = last_seq + 1; jsonl)
  → update state               (last_seq, last_title, last_at)
  → governance                 (tier → hint or not; min/max priority bars)
  → emit hint impulse          (group + title only, if the tier allows it)
  → refresh the state face     (aggregate line; pinned groups)
```

Order matters: **store first**. A signal that cannot be stored is logged and dropped loudly; a
stored message never depends on the impulse succeeding.

## 5. Tiers — visibility governance

| tier | name | hint impulse | state face | aggregate |
|---|---|---|---|---|
| 1 | state | yes — group + title | **yes**, pinned line: unread / last / priority | counted |
| 2 | hint | yes — group + title | no | counted |
| 3 | silent | no | no | counted |

- The tier belongs to the **group**, never to the message and never to the sender.
- T1 does **not** raise the signal and does **not** auto-enter `NOTICE`. It only enters the
  state face.
- The aggregate is group-based: **`m unread of n groups`** (m = groups with unread > 0,
  n = groups). Per-message unread counts never appear in a notice — that is what makes a face
  "hot".
- The aggregate lives on the overall notice face, not appended per group.

## 6. Impulse

- Built only for T1 and T2 arrivals.
- Content: `group` + `title`. **No body.** The pull logic is unchanged.
- Priority: the signal's priority, filtered by `min_priority` (below → no impulse) and capped
  by `max_priority`. Both default `None` = pass through untouched.
- Mode: enqueue — losing the arbitration lands in the mindflow buffer instead of being
  dropped. **open:** which existing `ChallengeMode` expresses that (nearest precedent:
  `NotifyNucleus`); read it off the blueprint, do not guess.

## 7. Lazy create

A delivery to an unknown group creates it:

```
description = ''   tier = 2   weight = 0   min_priority = None   max_priority = None
```

It is legal and ordinary — the first message of a group is often the reason the group exists.
An implementation must log the creation once (so a typo'd address is visible in the log, not
silently turned into a new group forever).

## 8. Storage

Per ghost, one store per ghost name, beside the scheduler's:

```
<workspace>/runtime/inbox/ghost-<name>/
  groups/
    <group>/
      group.json      # InboxGroup
      messages.jsonl  # one InboxMessage per line, append-only
      state.json      # InboxState
```

- The store is the source of truth, not memory: a restart loses nothing.
- `messages.jsonl` is append-only. A corrupt line keeps its position and is skipped on read
  (the memento precedent), so one bad line never costs the group.
- `state.json` is written atomically (`tmp` → `fsync` → `os.replace`).
- Cursor saves after `read` are **debounced in the background**; a stop/clear flushes first.
- `contracts.workspace.Storage` is the mockable bottom layer; tests point it at a tmp dir.

## 9. Channel (the nucleus's own surface)

Mounted as a visible child of `mindflow` — not a gate-closed one: the pull surface is routine,
and the state face has to exist without the ghost mounting anything first.

```python
async def groups(flag: str = 'all') -> str
    # cold read; flag = 'all' | 'unread'
    # sorted by (weight desc, last_at desc)
    # one row: name · unread · last title @ time · tier · description

async def read(group: str, limit: int = 10) -> str
    # unread messages, oldest first, at most `limit`
    # advances the cursor by the number returned; background save

async def peek(group: str, limit: int = 10) -> str
    # the latest `limit` messages, regardless of cursor
    # never moves the cursor

async def mark_read(group: str = '') -> str
    # cursor → last_seq; empty group = every group

async def create(name: str, description: str = '', tier: int = 2, weight: int = 0) -> str
async def update(name: str, description: str | None = None, tier: int | None = None,
                 weight: int | None = None, min_priority: str | None = None,
                 max_priority: str | None = None) -> str
async def remove(name: str) -> str
    # empty group only (no messages); a non-empty group is refused
```

Rationale for two commands instead of one `read(mode=...)`: the side effect differs (cursor
moves or not), and a mode flag hides that difference at the call site.

## 10. Errors

| case | behavior |
|---|---|
| missing `group` or `title` | signal rejected, logged |
| unknown group | lazy create (§7), continue |
| unknown tier value | treated as 2, logged |
| corrupt message line | skipped, position preserved |
| store write fails | message not stored; the loss is logged as an error (never silent) |
| `read` on unknown group | returns an empty result with the group named; does not create it |

## 11. Acceptance (maps to FEATURE.md §Acceptance)

1. A non-ego sender posts into a group → hint arrives → `groups()` lists it → `read()` returns
   the body → cursor advances → unread 0 → aggregate follows.
2. The same delivery under T1 / T2 / T3 differs only in visibility; the pull path is identical.
3. Lazy create uses the documented defaults.
4. `peek` does not move the cursor; `read` does; both survive a restart.
5. Bars filter and cap; defaults pass through.
6. A group created at runtime works with no restart.
