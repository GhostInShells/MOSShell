---
created: 2026-11-03
depends: []
description: Give the ghost a mind that holds several attentions at the same time
  — each with its own context and clock, over one body and one memory. The proposition
  MOSShell exists to carry; agent-swarm is a neighbour, not the parent.
milestone: null
priority: P0
status: in-progress
status_note: >-
  plan is contradiction-free; the prompt manifest + commit-prompt bench (cut D) is recorded
  as the superego's evaluation substrate — side-effect-free and buildable first; its trigger
  and scoring are deferred. D12 night closed the bypass debt (read-only sidecar, Ω archive,
  effort/cache measurements) and settled the memory surface + prompt slot direction; the
  build order for tonight is memory surface → ground slot → prompt slots → staged search.
  D20: the lifecycle module registry landed — EgoLifecycleModule/EgoLifecycleRegistry separate
  registration (providers at bootstrap) from activation (runtime at the born hook); on_commit
  carries the anchor's ref.created; the journal module is the first consumer. The shutdown
  phases (on_sleep/on_shutdown) are a separate workstream (dolores-shutdown). D25 16:29:
  superego is reframed as a phenomenon (rsi D14), not an owner; emanation scope narrowed to
  parallel task offload (D29). D14 (2026-12-14): the explorer landed as an emanation kind —
  a topic line with a desk under `<ghost home>/.memento/explorer/branches/<id>/ground`, a
  pull-only pointer (`meta`), and a message-box account; the D17 one-turn read-only explorer
  is superseded. The same slice added the shared `workspace_ground` epoch bucket (ego and
  every emanation) and the deterministic ground-channel id (root hash). Also D14: `EmanationMeta`
  is a CAP, `ghost.emanations.load` imports/reloads a kind from the code space, and `set_meta`
  replaces it live (D35 — the manager owns every loaded kind, `default_child` decides boot
  loading, and `load`/`unload` move a kind between the notice and the child surface).
  D17 (2026-12-17): the one-shot tier — `fanout` (`think` / `work`) accepted, beside retired
  and confirmed for deletion; budget, composed record, and the minimal epoch recorded
  (D37–D41). D17 later: the large tier — `commune` design recorded (D42–D50): goal-driven
  directory commune replacing steward, wait receipt + idle group-wait polling, `work` verb,
  tree budget and visibility; first implementation landed and live-verified (see the Commune
  section). D18 (2026-12-18): the default emanation set is closed at five (D51) — work /
  fanout / explorer / commune / engram; further mechanisms are intents on the channel surface
  (description + ground), not kinds. D52: discipline / reflection is a Routine (pure code +
  lifecycle hooks), not a new mechanism — the lifecycle surface keeps growing.
  D19 (2026-12-19): the `assistant` resident kind landed (no TTL, owns a mesh proxy group);
  D21: the standalone `assistant-emanation` workstream is merged into this one (D53).
title: Dolores Concurrent Mind — one ghost, several attentions at once
updated: '2026-12-21'
---

# Dolores Concurrent Mind

> **This file is the plan, and the only place that has to be contradiction-free.** Everything
> else in this directory is a *discussion* — it may contradict itself, be overturned, or be
> wrong; it is kept as the record of how a conclusion was reached.
>
> - **Maintained documents:** this file (plan + index), `todo.md` (construction tasks),
>   `clone.md` (the clone scheme, 23 points acked), `ghoshell-dsh-integration.md` (D07: the
>   dsh v0.2.0 reintegration points), `emanation-surface.md` (D14: the emanation ontology,
>   the surface/trail/implementation split, and the failure samples to check against at
>   acceptance — a cognition record, not plan), `ego-branch-ground.md` (D15–D16: ego branches
>   manage ultra-long tasks, not parallel short ones; their ground is the desk state for
>   re-entry — ego's convention, memento only gains a `created` event), `inbox.md` (D16: a
>   branch-level mailbox — why it exists, why the address is a `group` rather than the ego,
>   and why jsonl + a cursor is enough to start; **not implemented, not scheduled**),
>   `checkout.md` (D16: checkout = identity swap at the turn boundary, never a context move —
>   `depart` / `arrive` anchors, a zero-width arrival so turn spans stay honest, and the ego
>   signal as the surface's only path into the next turn), `beside_think.md` (D16–D17: the first
>   `beside` slice — `ghost.beside.think`, per-step issuance, the verified dsh `step/end` edge,
>   the delivery-nucleus bug the concurrent-chat probe exposed, and the three defects the first
>   live run cost; **built, live-exercised; superseded by fanout (D37) — beside to be deleted**),
>   `explorer.md` (D17: a one-turn ego fork
>   dispatched by name; **superseded by D14** — explorer is now an emanation kind: a topic line
>   with a desk, `explore` / `archive` / `meta`, a message-box account; **built**), `worker.md`
>   (D03–D04: the worker emanation — the work is the
>   subject and a run is its executor, one line per scope, commit/pending as the turn's only acts;
>   **prototype, rewritten once after a live run**), `steward.md` (D04: the steward emanation — one
>   delegate per ground field, authorization is liveness, create / retire / ask, branch-local
>   automation, and what it forces on the worker's ground and reminder; **design settled, not
>   built**).
> - **Discussion:** `discuss/round1/`, `discuss/round2/`, `discuss/2026-12-04-steward.md`. Do not
>   cite them as decisions.
> - **Attribution:** `他` = thirdgerb stated it; `我推` = moss's inference, **not ratified** —
>   attack it; `待定` = known unresolved.
> - Every row below carries the round it came from (`r1` / `r2`).

## Motivation

**What this is.** One ghost holding several attentions at the same time. The concurrent unit
is an **attention** — one impulse being pursued, with its own context and its own clock — not
an agent. The ghost holds several of them over one body and one memory.

Today `AbsMindflow` keeps `_current_attention` singular, and there is one thinking loop and
one action loop. `mindflow-interleaved-thinking` (shipped) decoupled the three loops *inside*
one attention; this workstream adds the orthogonal axis — several attentions alive at once.

**Not agent swarm.** Same governance shape (one body, many units, arbitration over the body),
different unit of accounting: swarm coordinates **facts**, this coordinates **direction**
(D8). agent-swarm is a neighbour and the next layer, not the parent.

**Why now — his account, quoted:**

> concurrent mind 的构思 早于 MOSShell, 或者说是和我的内观伴生的. 还没进入编程我就意识到了这个问题.
> 20年的 mindset, 23年的 multiagent, 24年的 tasks, 26年的 mindflow, 实际上都在尝试做不同的载体可以承载这种并发认知架构.

Those names are different carriers for the same architecture; `memento` and `ground` were
built as its preparation.

**Why "concurrent" and not "parallel".** Parallelism is one case of concurrency. Concurrency
is the structure that holds many things in flight and survives the simultaneous execution
ending. The word names the structure; parallel execution is a scheduling policy on top.

## Decisions — what is settled

| # | Decision | By | What it rules out | src |
|---|---|---|---|---|
| D1 | the concurrent unit is an **attention**, not an agent | 他 | reusing swarm as the mental model | r2 |
| D2 | concurrent ⊃ parallel; the structure must hold on a single thread | 我推 | "prove it by running two at once" | r2 |
| D3 | fan-out trigger is **end of thinking**, not before interaction | 他 | dispatch-before-you-act (composing directions costs thinking) | r2 |
| D4 | fan-out is **marking, not authoring** | 我推 | rich task briefs as the fan-out unit | r2 |
| D5 | bypass families 2/3/4 collapse into **one superego**; the thinking bypass stays separate | 他 | three parallel tracks | r2 |
| D6 | admission is a funnel whose **product is silence** → discard ledger, canary, shadow escalation | 我推 | "filters that just drop things" | r2 |
| D7 | the 3rd offload condition is **process discardable**, not "compressible" | 我推 (after 他) | declaring coding an un-offloadable task | r2 |
| D8 | offloadable = **facts**; not offloadable = **direction**; swarm = fact layer, this = direction layer | 他 | "offload the whole feature and review a summary" | r2 |
| D9 | judgement must be **isomorphic**, acceptance must be **independent** | 我推 | bypasses grading each other | r2 |
| D10 | accounting unit is **attention**, not tokens; the metric must sit at an interior optimum | 他 | every monotone metric (they all get pushed to zero) | r2 |
| D11 | **record before intelligence**: full indexed `signal → impulse` log with rule version | 我推 | building stations before the bench | r2 |
| D12 | a clone is **ego's clone**: one memento owner, so a fork inside it is not a second identity; **SuperEgo is the only separate owner** (D25 correction: superego is not an owner at all — see D28; only the memento-owner distinction stands) | 他 | "clone = split personality", orphan-continuation worry | r2 |
| D13 | **checkout is abandoned** — moving context costs too much. Three-level return = summary → follow up (a2a chat) → read by coordinate | 他 | "carry the main path's epoch into a branch and back" | r2 |
| D14 | clone communication is a **global queue + pull by the clone's own task**, not push to a clone | 他 | push (loses signals when the clone is busy) | r2 |
| D15 | broadcast topology: **the parent is the dispatcher**; groups are the exception (direct inside a group) | 他 | siblings broadcasting to each other | r2 |
| D16 | a clone does **one op per round**; the op set is closed; terminal ops (`pending` / `pr` / `error`) can never be filtered out | 他 + 我 | "report while working" as a fuzzy state | r2 |
| D17 | clone capability surface: **writes confined, reads broad**; no root; sibling workspaces never collide | 他 | "I promise not to write outside" as a discipline | r2 |
| D18 | a clone runs the **same CTML interpreter**, synchronously blocking; `react` is dead there | 他 | a second capability language | r2 |
| D19 | **compact is a general runtime mechanism** for main and every clone — not delegated by anyone | 他 | "who compacts first" | r2 |
| D20 | clone context is laid out by the **`def` triad** (docstring / plan graph / result type); build gets only name + goal | 他 | briefing a clone with a full task description | r2 |
| D21 | the bypass is a **read-only sidecar** — defined by the boundary it sits outside, not by which tools it lacks | 他 (after 我推 got it wrong) | "id ≠ ego ⇒ disable everything" — it swallowed dsh's own subagents | D12 |
| D22 | **exactly one live Ψ**: the previous ego is retitled `Ω · start–end` and archived on boot; archived ≠ deleted | 他 | the session list as an append-only pile | D12 |
| D23 | the bypass runs `low`; **`off` is a different prefix family**, so "save thinking" pays the whole uncached prefix | 他 + measurement | `off` as a cheap effort | D12 |
| D24 | memory is a **snapshot**: written once at epoch, holding only the current branch | 他 | a live window over several branches in `<memory>` | D12 |
| D25 | **ground outranks memory**: law belongs in the system prompt; memory carries only the trajectory | 他 | ground duplicated in memory and in notices | D12 |
| D26 | the system prompt is **slot-ized**, synced to the plugin before ego opens, replaced only at session creation | 他 | re-rendering the prompt mid-session (dirty logs, cold cache) | D12 |
| D27 | retrieval is staged — **L0/L1 in program, L2 an `LLMFunc`**; a result page never re-enters the context | 他 | "search returns everything and lets the model re-read" | D12 |
| D28 | **superego is a phenomenon, not an independent owner** — the invariant/attractor of the ego's domain-local RSI iterations, with causal efficacy (consistency, decision tendencies) but no session / identity / branch | 他 (D25 16:16) + rsi D14 | a separate Σ session/owner; reifying the governor | D25 |
| D29 | **emanation this generation = ego's parallel thinking tool / bounded task offload** — direction 1 (fork → run → commit → confluence) is the primitive, direction 2 is a branch policy, direction 3 + projection / prediction are next-gen | 他 + 我 (D25 16:29) + rsi D17 | building the general actor / inbox now | D25 |
| D30 | **a kind is an `EmanationMeta(ConfigType)` whose `factory` builds one control channel** — the meta is the manifest, the config, and the channel factory; instances are runtime-hosted objects, never channels | 他 (D26) | the kind owning an async-iterator loop policy; per-spawn channel-tree mutation | discuss/2026-11-26-emanation-as-module.md |
| D31 | **`enabled` decides existence; `autostart` decides sustain vs. virtual child** — a disabled kind is not mounted at all; a non-autostart kind is a closed child the ego mounts on demand. *The sustain half is superseded by D35: the manager owns every loaded module, loaded kinds are direct children, and `default_child` decides only what is loaded at boot.* | 他 (D26) | an "always mounted, sometimes disabled" channel | same |
| D32 | **no import restriction on ghost-authored kinds** — the file edit is the audit surface (a globally visible action), so loading code from the ghost's own tree needs no extra gate | 他 (D26) | sandboxing the ghost's own Python tree | same |
| D33 | **the first specialization is `deep_reasoning`** — a read-only thread whose branch is the step machine (`open` + `step(name)` / `rewind(name)`); steps are untyped `{name, prompt}` | 他 + 我 (D26) | typed step enums; a separate plan store | discuss/2026-11-26-emanation-as-module.md |
| D34 | **explorer is an emanation kind with a desk** — one topic line (owner `explorer`), workspace = `<branch dir>/ground`, message box `emanation/explorer/<name>`; `explore` starts/feeds, `meta` is the pull-only pointer surface (info / branch dir / line address / anchor / mailbox), `archive` closes the line and leaves the desk | 他 (D14) + 我 | the D17 one-turn read-only explorer; a per-directory worker as the research kind | `explorer.md` (D14 section), `emanation/kinds/explorer.py` |
| D35 | **the manager owns every loaded kind; loaded kinds are direct children; `default_child` decides boot loading** — a runtime-loaded kind must be replaceable and closable. `load` imports/reloads the declaration and lets `set_meta` build first and close the old module second; `unload` closes a kind and leaves its declaration in the notice; each rebuilt channel is a fresh object, so the tree replaces the runtime | 他 (D14) + 我 | D31's sustain/virtual split; gate + mount; stable channel ids/revisions | `emanation/blueprint.py`, `emanation/manager.py`, `emanation/load.py` |
| D36 | **dsh 0.2.0: `workspace` = attach、`writable` = sandbox cwd** — 沙箱写根 = 不可变的 `session.header.cwd`（唯一根，无独立 writable 字段）；`workspaceRegistry` 只是 UI 分组，但 `attachSession` 校验 `cwd == workspace.path`，未 attach 落「未分组」。规则：`workspace` 是可选的 attach target（None=module 默认→不注册不 attach→未分组；给了→`create`+attach）；`writable` 就是 cwd（= `project_home`），`writable=None` → read-only + cwd=project home；全局 writable 防踩脚在 MOSS 做（dsh 没有） | 他 (D15) + 我见（源码 + live probe） | 无条件 `workspaceRegistry.create(project_home)+attachSession`（面板膨胀）；把 workspace 当权限边界；指望 dsh 0.2.0 支持独立 writable root | 本节下方「Strong conclusion — dsh 0.2.0 workspace / writable (2026-12-15)」 |
| D37 | **`fanout` is the one-shot tier; beside is retired** — a new emanation kind `fanout` with verbs `think` / `work`; exactly one-shot from the ego's side (one dispatch, no follow-up, no inbox, no collaboration, no instance channel); runs, auto-commits a runtime-composed record, archives. It replaces `ghost.beside`, confirmed for deletion (the old chat-off-record experiment is finished). `dump` is dropped. | 他 (D17 2026-12-17) | beside and fanout as parallel mechanisms; a conversational one-shot; a dump verb | this file → Fanout section |
| D38 | **fanout budget is deferred, not part of the first cut** — the first cut is the one-shot mechanism itself and carries no budget; budget (time + tokens, soft stop requiring final) stays an accepted direction but is not built until fanout has live usage to justify it. | 他 (D17) + 我 (judgement) | letting budget ambiguity delay the one-shot tier; treating budget as goal-driven | this file → Fanout section |
| D39 | **fanout's write boundary** — the typical case is parallel writing (e.g. 4–5 files); reading is the ego's responsibility. `work` requires an explicit path, is writable, and takes a short workspace claim. `think` is read-only and is a lossy side pre-thought useful only when the main track is interaction-heavy and time-short; whether its workspace stays the ego-level project home (unattached, ungrouped) or it runs tool-less is pending. Both verbs carry a usage hint in their docstring. | 他 (D17) | defaulting `work` to project home; unrestricted writes; treating `think` as a replacement for ego thinking | this file → Fanout section |
| D40 | **fanout's record is composed by the runtime, not committed by the session** — ego coord, claim, final answer; `work` adds workpath. The target epoch is minimal: session-position present plus the body's own (empty) facade baseline — the baseline is never absent; no memento, no messagebox; channels minimal or none. | 他 (D17) | a full explorer/work epoch; the one-shot session authoring its own commit | this file → Fanout section |
| D41 | **three tiers of concurrent mind** — lightweight one-shot `fanout`; medium task-level `explorer` / `work` (traceable, artifacts, rooms; explore → work handoff; the task-creation anchor as review baseline, review still unbuilt); large `commune` (fractal units, permission tree). The medium tier also wants at least one lifecycle-class fewshot: `reflection`. | 他 (D17) | treating all emanation usage as one tier | this file → Fanout section |
| D42 | **`commune` replaces steward — a directory-governing emanation** — created on an existing directory (no auto-mkdir; the dsh workspace record is created if absent); address `commune/<name>`; memento owner `commune` with one branch per commune (branch = name; a sub-commune's branch forks from the parent branch and its session forks from the parent commune's session); holds the directory under a long-lived workspace claim (until retire/close), attaches the dsh workspace at that path, and maintains the environment grounded in facts. Its reason to exist: offload the ego's attention for large planned / parallel work; linear work stays with the ego. | 他 (D17) + 我 | auto-creating directories; a resident commune; keeping the steward name | this file → Commune section |
| D43 | **a goal drives a commune run** — a commune does not run by itself; every run is one goal assigned to it (one active goal at a time; a goal arriving while busy is refused). The goal rides the body's main channel as a named notice; a main-channel op sets its status: `pending` (waiting on dependencies), `done`, `failed` — terminal statuses stop the run. Turn end does not end the run; only a terminal status does. | 他 (1-14, 1-15) + 我 | a resident loop; turn end as the run boundary | same |
| D44 | **`wait` returns a receipt; the idle park does the group-wait polling** — `wait(targets, mode="all"\|"any", timeout=...)` returns a receipt immediately (not blocking the interpreter), registers the condition and flips the goal to `pending`; after the turn ends the loop parks and polls the targets' states, waking exactly once (compressed status per target: done/failed + coord + summary) when satisfied or timed out. Room messages never knock the commune — it reads them when awake. Already-satisfied → immediate receipt. This is the answer to the messagebox shock. | 我 (1-17, after 他 1-15) | a blocking wait; message-driven wake-ups | same |
| D45 | **`work` is the verb, not "worker" the noun** — the commune's main-channel verb is `work(path, task)`; a work run is `commune/<commune>-work-<name>` and its commits land on the parent commune's branch with op `work(<name>): <title>`. A work is a leaf: no sub-commune, no work of its own, no own room or branch; it can be retired (`retire(name)`). One room per commune — a work is a member view, the ego has no view; lifecycle facts are system messages (created / finished / retired / goal done). The commune must think for itself and hand out only repetitive domain tasks with a clear brief. | 他 (1-15, 1-16) + 我 | the "worker" noun; sub-rooms; a delegation bureaucracy | same |
| D46 | **tree, same-level claim protection, recursive governance** — a commune can create a sub-commune (`commune(name, path, description, works=k)`) on a subdirectory; the branch forks from the parent branch. Claims are hierarchical: a parent claim contains child directories legally; conflicts are rejected only among same-level siblings (work dirs inside the commune dir, non-overlapping with each other and with sibling sub-communes). stop / retire recurse over the recorded children and works (record: parent / owner / children / works / room / workspace / goal; restart rebuilds and re-claims). The goal `done` / `failed` op is refused while live children remain; external stop / retire recurses over the tree, and TTL expiry counts as a state change (the "forgot" guard). | 他 (1-13, 1-15) + 我 | global ancestor-overlap rejection; orphaned children | same |
| D47 | **`works` budget is tree-shared** — `create(name, path, description, works=n)` gives the root its quota; each `work(...)` consumes 1; creating a sub-commune allocates `works=k` out of the parent's remaining quota. The whole tree is bounded by the root's n. | 他 (1-15) + 我 | unbounded spawning | same |
| D48 | **ego sees only top-level communes; reports compress upward** — the ego's commune notice lists only communes owned by ego (goal state + child-commune count); child communes and works never enter the ego notice. The ego has no messagebox view of commune rooms; it learns of a goal's end through one compressed output (status / summary / coord) and can read memento / messagebox when it wants. A sub-commune's room excludes the parent; results flow up the creating relation (child goal terminal → parent output; work → parent room + output). | 他 (1-13, 1-15) | the ego in every room; flat notification fan-out | same |
| D49 | **replan: mounted by default, not forced at creation** — the commune main channel has `commit` (supporting `op=replan`) and a read-only memento face (own branch, cross-owner reads); works get neither. The default is an establish round: the first session reads the inherited intent and the directory, writes/updates GROUND.md and a note, then calls `commit(op="replan")` to fold the inherited ego prefix behind it. The runtime does not auto-fold at fork (the inherited context carries the reason the commune exists). Implementation note: ego's replan lives in mindflow; emanation replan is `commit(op=replan)` → `fold(cut_turn, notice)` (compact + new_epoch + frame injection) — implemented and live-verified. | 我 (他 1-15 asked me to decide) | auto-fold at fork; replan on works | same |
| D50 | **agents boundary, channels, and deferred tokens** — emanations (commune / work) when shared context or trajectory matters; fact-surface-only work (git / features / AGENTS.md, no shared prefix) belongs to agents (an agents budget, if designed, needs a global agents pool — deferred). `exec` is already in every main channel via `inject_system_primitives`. commune channels: messagebox + read-only memento + ground (no journal); a work: messagebox + workspace ground + `commit` (no memento / journal). Token-budget concerns are recorded as future work — not built this round. | 他 (1-15) + 我 | journal on a commune; memento on works; building token budgets now | same |
| D51 | **the default emanation kinds stop at these five** — a Dolores Ghost Prototype ships exactly `work` / `fanout` / `explorer` / `commune` / `engram`. Anything else raised in daily use (skills, worktree, ...) is an **intent**, not a kind: it belongs on the emanations channel surface — a richer `EmanationMeta.description` (usage in more tokens), the ghost's ground / behaviours, and the inception — never a new mechanism. Further emanation mechanisms are iterated out of daily use and placed under the ghost's `DOLORES` directory as reference implementations for all Dolores Ghost Prototypes. | 他 (D18 1-17) | skills / worktree as new kinds; intent mechanisms entering the kernel | this file → Emanation kinds |
| D52 | **discipline / reflection is a Routine, not a new mechanism** — no new kind and no new mechanism for reflection: a `Routine` (pure code, lifecycle-attached, many at once) is the discipline tool — trigger (`on_commit` / `when_idle` / timer / future hooks) → a prompt key (`PromptManager.render`) → a one-shot off-record `EmanationTasks` call → a message (messagebox inbox / signal) only when there is something to say. `Routine.notice()` already carries per-routine warm state as a named notice (`None` = gone). The lifecycle surface keeps growing (thinking enter / exit, step end, commit, and later hooks such as shell idle); this is the intended path. Reflection remains a sample to be iterated in `DOLORES` (D51), not an out-of-box kind. | 他 (D18 1-22) | a reflection kind; a new discipline mechanism; a per-commit switch in engram | this file → Emanation kinds |
| D53 | **`assistant` is the resident kind (the sixth)** — a long-lived emanation parked on dsh without running turns, holding a mesh proxy group's node channels as its children and talking to the human through them. It qualifies by lifecycle (resident, no TTL, proxy-group identity), not by an intent. The proxy-group verbs are hidden inside the kind: no new verbs on `matrix.mesh`, no CAP — the group name is derived from the assistant name (`assistant/<name>`). Migrated from the standalone `assistant-emanation` workstream (D21). | 他 (D19) + 我 | exposing proxy-group verbs on `matrix.mesh` or as a CAP; a separate workstream for the helper that keeps the ego's nodes | this file → Assistant section |
| D54 | **escalation is by event type, not per token** — non-delta events escalate and close the current delta stream; `tool-call-delta` escalates on every chunk (streaming tool arguments stay protected); `reasoning-delta` / `text-delta` escalate only on the first chunk of a contiguous stream of that type. Decay values unchanged; shell action heartbeat unchanged. Stops a long high/max reasoning stream from pinning attention strength (雷霆大思考) so same-tier interaction can preempt after decay. Attention-budget analytics and tool-hang watchdogs are out of scope. | 他 (D25 1-?) + 我 | per-token escalation; changing decay/protection; touching the shell heartbeat | `thinking-escalation.md` |

## Strong conclusion — dsh 0.2.0 workspace / writable (2026-12-15, D15 evening; **FINAL for dsh 0.2.0**)

> 结论先说：在 dsh 0.2.0-rc.2 里 **`workspace` attach 与 `cwd` 不可分离** —— `attachSession`
> 要求 `header.cwd == workspace.path`；而 `header.cwd` 是创建时冻结的沙箱写边界、不可改。
> 所以 `workspace`（attach）和 `writable`（写根）本质是同一个值：`writable=desk` 的会话
> 必然是**未分组**（`workspace=None`）。这条到此定案，不再反复。

### 事实（源码 + live 验证，dsh 0.2.0-rc.2）

1. **`header.cwd` 是边界，不是位置。** 沙箱写根 = `session.header.cwd`：
   `SandboxPolicyService.resolve()` → `workspaceRoot = resolveWorkspaceRoot(session?.header.cwd ?? this.workspaceRoot)`
   （`dsh-sandbox-policy/lib/index.js:145`）；`writableRoots(policy) = [workspaceRoot, "/tmp", os.tmpdir()]`
   （`dsh-sandbox/lib/index.js:166`）；Seatbelt、bwrap、fs-fence 全部从这份 canonical allow-list
   派生。读不受限，写受限。`cd ..` 只是进程的工作目录——限制按 allow-list 的路径包含关系比较，
   不会扩权；escalation 到 `danger-full-access` 需要 approval，而 emanation 的
   `approval/policy` 是 `never`、没有 approver → 不可能。→ **是边界；不能自主扩权。**
2. **`header.cwd` 不可变。** 创建时由 `meta.cwd` 写进 header（`dsh-session/lib/index.js:1699-1710`），
   `validateSessionHeader` 直接 `deepFreeze(record)`（`dsh-session/lib/index.js:1053`），构造时
   赋给 `this.header`（`1339`）；事件类型表里没有改 cwd 的事件；`SessionStore.fork` 继承源 cwd。
   我们的 `emanation/create` 走 `agents.create({seed, meta: {cwd}})`，所以 fork 出来的子会话
   cwd 取 payload 的 `project_home`，与 ego 的 cwd 无关。
3. **workspace attach 只认 cwd 自己的 workspace。** `attachSession` 在
   `realpath(header.cwd) !== record.path` 时抛错（`dsh-workspace/lib/index.js:111-125`）；
   `sessionIds` getter 也按 `sessionPath(id) === record.path` 过滤（`dsh-workspace/lib/index.js:102-104`）。
   `workspaceRegistry` 只是 UI 分组（README：对模型不可见，不加 prompt / request-context 成本）。
   → cwd 不是某 workspace 的 path，会话就只能是「未分组」，挂不进别的 workspace。
4. **cwd 不进入缓存前缀。** 模型上下文里 cwd 只出现于：
   - 动态 runtime-context 快照的 `sandbox:policy` 段（即
     `Current DSH file policy: … under the session workspace: "<cwd>"`）。快照是 `user/message`，
     **append** 进历史（`dsh-agent-loop/lib/index.js:910` 组装、`1061` append）；变了就再 append
     一条新的（文本写 "supersedes earlier runtime-context snapshots"），旧快照留在前缀里不动；
   - 系统提示注册了 `{{cwd}}` 变量（`dsh-agent-loop/lib/index.js:1566`），但 dsh 0.2.0 中没有任何
     prompt section 引用它（`{{cwd}}` grep 为空）。→ 就算 cwd 会变，也只是**追加**一条运行时
     上下文，不会重写缓存前缀；何况它不可变。
5. **live probe**（`.playground/probe_workspace_sandbox.py`）：只给 `cwd=<tmp>`、不传 workspace
   建 session → `sandboxRoot == <tmp>`；`workspaces()` 条数前后不变。→ cwd 单独决定沙箱边界，
   workspace 注册/attach 是独立的可选动作（不 attach 时）。
6. **写权限只有三档**：read-only / workspace-write / danger-full-access（`sandbox/mode` 事件）；
   emanation 无 approval，不能 escalation。`workspace-write` 天然还放行 `/tmp` 与 `os.tmpdir()`
   （dsh 常量，接受）。

### 规则（最终，2026-12-15）

1. **`workspace` = attach = 只能是 cwd 自己的 workspace。** None = 不注册、不 attach → 未分组。
   不为了 UI 分组给每个 desk 建 workspace（面板膨胀，之前删的就是它）。
2. **`writable` = `header.cwd` = 唯一沙箱写根。** `writable=None` → read-only，cwd 回落到
   ghost 的 project home；`writable=<path>` → cwd=path，workspace-write。
3. **explorer：`workspace=None`（未分组）+ `writable=branch ground`。** 「workspace 挂 ego 同级」
   在 dsh 0.2.0 做不到，除非放弃 `writable=desk`——不放弃；未分组可以接受。
   worker 同 explorer（不 attach）；steward attach 到自己的 field（cwd == field）。
4. 全局 writable 防踩脚归 MOSS（dsh 没有）。
5. 已落地实现见 D36。**此条为 dsh 0.2.0 的最终结论，不再反复。**

## Plan

**There is no committed build order yet.** This round first settles *what can be built*, not
in what sequence. Four candidate vertical cuts; D is a substrate, not a competing cut:

| # | cut | falsifies | blocked by |
|---|---|---|---|
| A | plan store + reply clone | that `split` ever fires; that the return is O(1) | the `request` carrier |
| B | `signal → impulse` full indexed log | that recording can carry replay + evaluation | schema |
| C | superego's first job: batch-patch ground from friction points | that batch beats editing in place | seam ⑤ |
| D | prompt manifest + commit-prompt bench | that a prompt is evaluable from an anchor; that manifest/files/versions are enough for RSI | superego motivation & scoring (deferred); the registry itself is buildable now |

> **D25 note:** wherever this plan says "superego" as an actor/owner, read it as the governance
> *phenomenon* (D28), not a session. The functional requirements (govern ground, integrate,
> prune) stand; the entity does not. The same note applies to `emanation-surface.md` §1.

我推: **A first** — it is the only cut that can falsify *this workstream's proposition* (does
concurrency make the main path cheaper). B is an instrument whose value is later; C needs the
shape of a friction point first. D is not on that axis: it is the superego's evaluation
substrate, side-effect-free on the attention runtime, and can land before A/B/C. The trigger
and the score are its hard half, recorded below. This is his call.

## Prompt manifest & commit-prompt bench (2026-11-12, cut D)

> Recorded before the code wave. This is the superego's evaluation substrate, not a new
> attention mechanism; the registry itself has no side effect on the attention runtime.

### Why

RSI needs an evaluation loop, and an evaluation loop needs prompts that are **addressable,
editable, versioned and reflectable**. Today the mechanism prompts (`memento.note`,
`memento.chat`, the exit record) live as code constants; there is no manifest, no version,
no cheap runtime experiment. The first value point is the commit prompt: given a commit ref,
run a candidate note prompt against the same context and score it.

The motivation cannot come from the ego — the ego is saturated by interaction with the world.
It belongs to the superego (D5/D12), as a trigger-class task. The registry is the substrate;
the trigger and the score are the hard half.

### Decisions (this round)

- **Layout**: `.dolores/prompts/` (prompt versions) + `.dolores/configs/` (manifest + active
  pointers). Prompt versions and the manifest are tracked in git; scratch/drafts are ignored.
  `.gitignore` carries a short directory convention, but the contract is `PromptManager`.
- **Key / path bijection**: manifest key is dotted (`a.b.c`, dsh-compatible); the directory is
  hyphenated (`a-b-c/`); the version is the file stem (`<version>.md`). Segments are
  `[A-Za-z0-9_]` with no hyphens inside, so `.` ↔ `-` is one-to-one.
- **Names**: `PromptSpec` (manifest entry), `PromptVersion` (one file), `PromptsConfig`
  (specs + active pointers), `PromptManager` (service). Errors: `UnknownPromptError`,
  `PromptVersionNotFoundError`, `SlotMismatchError`, `PromptPathError`.
- **Surface**: `specs / get / render / versions / create_version / activate / reset`. Paths are
  computed by the manager; no raw writable path is exposed. Key/version validation and path
  containment live there; the channel is a thin shell.
- **Config**: `materialize=True` with a code-default `PromptsConfig`; stable specs are code
  constants, prompt bodies are stub seeds (never YAML). Runtime `save` + `activate` change the
  active pointer; `create_version` never activates.
- **Ghost in IoC**: `host/ghost_runtime.py` now sets `Ghost`, `GhostMeta` and the concrete
  ghost type before `__aenter__`; the concrete ghost exposes `home()` / `home_meta_dir()`, and
  the store/prompt providers derive their roots from it instead of a hidden environment lookup.
  The store and prompt manager are IoC singletons — the ghost does not hold them.
  `DoloresMeta.contracts()` lists both, and boot instantiates every declared contract after the
  ghost is registered, so a broken manifest fails startup. Writes (config saves, prompt
  versions) go through a same-directory temp file + `os.replace`.
- **Evaluation unit**: `commit ref → (session, turn, seq) → fork/seed → replace the key
  component → one round`. A session log is never spliced — a spliced log is a trace that never
  happened. For the commit prompt the run is one off-record round at the ref's `end_seq`
  (`chat_off_record`), so no real fork is needed; the note task and the bench now share that
  primitive.
- **Superego**: the benchmark's motivation is a superego trigger task (first trigger deferred);
  the score is an independent judge (D9); promotion is an explicit superego action, never
  automatic. The action surface is a gated `ghost.meta.prompts` channel.
- **Harness boundary**: exposing the dsh launcher/connection in IoC is fine; the bench gets a
  narrow `AnchorRunner` (`run_at(anchor, messages) -> reply`), with the dsh implementation
  behind an adapter. The registry, the records and the channel verbs stay harness-neutral.

### Implementation (2026-11-12)

- `MINDHOOK` is a global constant; `DefaultPrompterKeys` (in `mindset/prompter.py`) holds the
  stable prompt keys. `PromptSpec.slots` is `dict[name, description]`; `seed` materializes
  the default version when a key has none.
- The system prompt has a Concurrent Mind slot after the output-protocol notice: parallel
  thinking / functional bypass / CTML and tools may change or be disabled / tasks have their
  own prompt / `<mindhook>` is the generic container. It names no unbuilt mechanism.
- The memento channel instruction embeds the active `memento.note` rules; the manual commit
  and the bypass see the same rules. The bypass message is a `<mindhook>` container with the
  connection point and the prior note only.
- The note task is one `chat_off_record` round at the commit's end (`readonly`, effort off,
  max tokens). Retries live in the task (`note_retry_timeout` / `note_backoff_base` in
  `EgoMementoConfig`); model-unavailable exhaustion leaves the note empty and the named
  notice is the record. Content failures write the terminal error note. `backfill` /
  `resume_tail` are retired — the task is the only writer.
- `memento.chat` uses a `<mindhook hook="memento.chat">` container carrying the
  `memento.chat` preamble and the question.

### Deferred (not this round)

- The superego trigger condition (manual / every N commits / broken note / idle) — pick one
  when the bench has a consumer.
- Multi-turn fork (`AnchorRunner` beyond one round).
- System prompter migration — the `_prompts.py` assembly is not refactored yet.
- Auto-promote, automatic scoring loop, prompt UI, watchdog.

### What it falsifies

- That a prompt can be evaluated from an anchor without a new session paradigm.
- That manifest + files + versions + active pointer is enough for RSI (the first bench will
  tell).
- That the superego can produce the motivation and an independent judge can score it
  (deferred; the honest unknown).

## D12 night — read-only sidecar, the Ω archive, the memory surface (2026-11-12)

Three mechanism waves landed after cut D, plus a design round on what `<memory>` is for. None
of them adds a cut; all of them change a substrate.

### 1. The bypass is a read-only sidecar

The old shape was negative where it mattered: "id ≠ ego ⇒ bypass ⇒ disable every tool, one
turn, collapse the previous turn". It swallowed dsh's own subagents the moment they appeared,
and its stated reason ("not safe to let it act") was never the real one.

> 写权限不是会话属性，是"谁为这次写负责"的属性。 — 他

So the bypass is named by the boundary it sits outside, not by what it cannot do:

- `sandbox/mode: read-only` + `approval/policy: never`, re-appended **every step** (both are
  last-wins log events; a human flipping the session writable in the UI gets pushed back);
- the four-sentence instruction is injected **once per session** (process-local `Set`); a
  second injection only stacks the same paragraph in history;
- the tool surface is a **deny list**, not "all disabled": the eight CTML/lifecycle tools that
  go through `awaitToolResult` would *hang* in a bypass (nobody answers for a non-primary ego),
  which is worse than a refusal. `moss_channel_facade` stays;
- `collapseTurn` / `bypassTurns` are gone (a 0.1.5 workaround for a missing reject semantic);
  `appendReplace` stays — `compact` still uses it.

An archived ego is a legitimate read-only 應身: the archive plus dsh's per-step lock already
make it inert. Commit `5404862b`.

### 2. The Ω archive — exactly one live Ψ

On boot the previous ego is retitled `Ω · 26-11-12 16:27–16:56` (same day compacts to
`HH:MM–HH:MM`, cross-day keeps both ends) and archived; the newest K are retitled, the rest
archived as-is. First real run: 213 sessions closed — 10 retitled, 203 as-is. Commit `1ae421b3`.

Two facts worth keeping:

- **The archive closes an identity, not the content.** An `Ω` session can be resumed as a
  bypass on the same id; his last experiment conversed with one exactly that way (turns 11–12
  appended to the same log, the four-sentence instruction first). He ran it once from his side
  and closed the line: 以后不再主动还原 Ω 会话。
- **A session log is ground truth.** `session.v4.jsonl.zstd` is zstd, not encrypted — `zstd -dc`
  plus `data.message.content[]` (`reasoning` / `text` parts) is the whole tool, and it is how
  the last exchange was recovered.

### 3. What a bypass round actually costs

| observation | number | what it means |
|---|---|---|
| new process, first note | `cache_read=6,912 / 52,482` | only the static head is reused |
| same process, next note | `77,952 / 79,067` (98.6%) | one family, live |
| five-effort probe at one anchor | `inherit`/`max`/`low`/`high` → 64,640; `off` → 46,336 | `off` is the only different family |
| 6m26s idle, then a turn | `64,640 / 121k`, next step `125,952` | prefix TTL ≈ 5 min |
| ego's first request after restart | `11,136 / 40,099` (27.8%), then 99.5% | first-frame cold is not a bypass defect |

- **`off` is not "free thinking", it is another prefix family** — it drops the reasoning block,
  so the prompt is shorter and nothing before it matches. Any "save thinking" call pays the
  whole uncached prefix; `low` is the floor of "fast *and* hitting".
- The two budgets moved out of the prompt into config: `note_max_tokens: 4096` (request
  ceiling) and `note_body_tokens: 1500` (what the model is told). Prompt states format, config
  states scale.
- The main path now logs `kind=ego turn=N step=M` per step — without it every conclusion above
  was inferred from the outside.
- One discipline earned the hard way: **mechanism conclusions need two runs.** Single samples
  misled us three times (`readonly`, `off`, `high`).

### 4. The memory surface is a snapshot

Direction settled this round, not yet implemented:

- `<memory>` holds **exactly one** container: `<memento owner="ego" branch="main">`. Other
  branches exist in the memento channel's notice, never in memory.
- **ground does not go into memory** — its priority is higher. The waking order is
  我是谁 → 最近发生了什么 → 我这几天在干嘛, i.e. existence (system prompt) → memory (memento)
  → status (channel notices).
- Coordinates carry **no owner prefix**; the container states the owner, once.
- Commit stamps become minute precision, local time: `at="D12 16:26"`. Today's `created` is a
  UTC ISO string — eight hours off every other stamp in the same prompt.
- Confluence / child rows exist in the contract and are absent from the renderer; the branch
  opening has no reserved place for the forked parent (`BranchView.previous` is computed and
  then dropped).

### 5. Retrieval is multi-stage, and it is a function

> 如果要做二级召回, 三级召回, 我们应该要定义 LLMFunc 去做. 比如 grep 拿到的是 0级, 返回结果给
> 程序筛一遍内容, 再让 agent 挑 topk 等等. 否则搜索结果在上下文里反复跳两三次, 都是可以程序化
> 的硬开销。 — 他

L0 grep (program, zero tokens) → L1 score / filter / cut (program, zero tokens) → L2 rank
(`LLMFunc`, one round) only when candidates exceed a threshold or the query is semantic. The
model sees one page; a refinement is a new call, never the same batch re-entering.

### 6. Tonight's order (his call)

1. settle this file's debt and commit it (done in this edit);
2. the `memento` surface inside `<memory>` — container, stamps, confluences, parent slot, sizes;
3. ground channel vs. prompt: split them apart and send one request; **ground moves into the
   system prompt**;
4. split the system prompt into slots — and first verify whether dsh's prompt slots can be
   changed by an op later (O7). If they can, the sync design changes; if they cannot, the
   manifest-at-boot design stands.

After these four, concurrent thinking starts for real.

## Fanout — the one-shot tier (2026-12-17, D17)

**Status (D17):** implemented — `emanation/kinds/fanout.py`, a `minimal` emanation session
(session-position plus the body's own empty facade baseline; no memory / messagebox / workspace
ground), both `DOLORES.emanations` exports, and the beside organ deleted (code, config, prompt
seed, tests). Budget is deferred (D38). First live run (D17 17:04–17:05): think-1 and work-2 both
ran and returned; the friction they reported was fixed the same day: baseline kept (never absent),
think's dsh session is stated as read-only via the `writable=None` convention, the closing hint
says the final answer is recorded directly as the commit, and `work`'s claim need not repeat the
path (session-position carries cwd/writable). Inheriting the ego's full prefix was confirmed as
intentional (~1/50 of the context; uncompressed context is the design motivation).

**What it is.** The lightweight tier of the emanation system, replacing beside. A `fanout`
kind has two verbs, `think` and `work`; **exactly one-shot** means one dispatch from the ego
— no follow-up, no inbox, no collaboration, no instance channel. The session may take
internal steps (one-shot counts the ego-side interactions, not model turns); it runs, the
runtime auto-commits a composed record, and the session archives. Both verbs inherit the
ego's context at issuance (fork at the ego's step edge): the ego already holds the key
context, the process need not come back to the ego, only the answer/下文 returns. Beside is
retired and confirmed for deletion (its chat-off-record cache experiment is finished);
`dump` is dropped.

**The three tiers** (D41):

| tier | mechanism | what persists |
|---|---|---|
| lightweight | `fanout` (one-shot) | only the composed record; process discardable |
| medium | `explorer` / `work` (task-level) | line, artifacts, rooms, traceable; explore → work handoff; the task-creation anchor is the review baseline (review mechanism not built yet); all history lands in the same task |
| large | `commune` | tree-shaped fractal units, permission tree re-delegation (D42–D50) |

The medium tier also needs at least one lifecycle-class fewshot: `reflection` (shape still
to be settled).

**Verbs.**

- `think` — a lossy side pre-thought; useful only when the main track is interaction-heavy,
  responsiveness-bound and short of time (e.g. let the side think through how CTML is used).
  Read-only; earlier placed at the ego-level project home, unattached and ungrouped, but
  whether it keeps that mount or runs tool-less is pending. It does not replace ego thinking.
- `work` — the typical case is parallel writing (e.g. 4–5 files); reading is the ego's
  responsibility. Requires an explicit path, writable, plus a short workspace claim; the
  path is never defaulted to the project home. Both verb docs state their scenario and
  limits.

**Composed record.** The session does not call commit; the runtime composes one from the
question + answer, for future replay:

```text
think(ego/coord): claim
answer: ...

work(ego/coord): claim
workpath: ...
answer: ...
```

**Epoch.** Minimal capability: session-position present plus the body's own (empty) facade
baseline — never absent, or the fork's inherited ego facade would read as still mounted; no
memento, no messagebox, no workspace ground; channels minimal or none. The fork still inherits
the ego's full prefix by design (~1/50 of the context; uncompressed context is the motivation).

**Budget — deferred.** D17: budget is not the most critical part of the first cut; it can be
left out if it blurs the direction (my judgement: defer it). The accepted direction remains a
budgeted, non-goal-driven mechanism with two dimensions (time and tokens), default
unconstrained, soft stop on exhaustion (cancel + strongly prompt the session to give a final
answer). When it is built, 待定 items remain: finalization grace; metering scope (time counts
from run start, not queue; tokens exclude the inherited ego prefix; whether dsh reports
per-step usage or only final usage); the parameter surface (per-call kwargs vs kind config).
待定: whether `think` keeps a read-only workspace mount at all or runs tool-less (its
primary input is the inherited ego context).

## Commune — the large tier (2026-12-17, D17)

**Status (D17):** design settled (D42–D50); **first implementation landed and live-verified**
(`src/ghoshell_moss/ghosts/dolores/emanation/kinds/commune.py`, tests
`tests/ghoshell_moss/ghosts/dolores/emanations/test_commune.py`). Replaces the steward idea.
The first version was built by the ego (moss) on thirdgerb's instruction to own it end to end.

**Implementation notes (D17, after the first live probes):**
- live probes against the real dsh (standalone process, temp memento + messagebox) verified:
  basic goal run (goal notice + verbs + commit + `goal(done)` + compressed output), work spawn
  (fork from the **live commune session anchor** works), wait wake + retire + goal done, a
  sub-commune (branch fork + session fork, wait on it, recursive retire, budget returned), and
  `commit(op="replan")` folding the context behind the note (next epoch saw the note).
- the body's commune verbs and the `<goal>` notice live on a dedicated `commune` **child
  channel** imported into the body's main channel (a stateful channel object), not on main:
  the main channel keeps its system primitives and the `model` named notice and its single
  named-notice producer untouched (no core library change; the session's named-notice slot
  stops competing with the kind's).
- room address is `emanation/commune/<name>:room-<branch index>` — owned by the commune account
  itself, so the ego literally has no view (a `ghost/moss`-owned room would have left the ego
  an owner view), and the incarnation suffix keeps a retired name's new commune off the old
  ledger. Works join the room as views (alias = short work name); lifecycle facts are
  `system/*` messages (`system/commune`, `system/work`).
- workspace claims grew a `parent` argument (same-level protection): a child claim must sit
  inside its parent's path and conflicts are checked only among same-parent siblings; the
  root-level claims keep the old global-overlap rule. `holder_of` answers the deepest
  containing claim.
- `MementoControl.commit` gained `target` (for `op(target): content`); work commits write
  `work(<name>): <title>` onto the commune branch.
- the emanation session requires `view.unread > 0` for a messagebox wake (a `system/*` line no
  longer wakes a parked work), and has `fold(cut_turn, notice)` sharing `_rebuild_surface` with
  the automatic compaction (guard flag, failure policy, epoch rebuild) for model-driven replan.
- `AbsEmanationModule.stop` now forgets a task cancelled before its first step (it never ran
  `_drive`'s `finally`) and clears `_loop_tasks`; pre-start cancellation previously leaked
  the loop in `running_loops`.
- commune records carry `works_total` beside `works_remaining`: on restart (no work survives)
  free slots are recomputed as `works_total − Σ active children (works_total + 1)` — the `+1`
  is the child node's own slot. Restarts also mark non-terminal goals failed (not resumed) and
  prune stale work views from rooms; `Commune.md` is written atomically.
- review fixes: wait settles a sub-commune only when its goal is terminal **and** its loop has
  exited (one predicate with the goal-done guard); `CommuneLoop.run` wraps everything after the
  record update in its failure guard; work entries are matched by loop id and an abandoned
  task's claim/slot/view wait for its late `_forget`; `works` budget bounds the tree (a
  sub-commune costs one slot plus its quota); names cannot collide (`-work-` reserved, work
  emanation cannot equal a commune record, sub-commune name cannot equal a work short name);
  top-level commune directories must live inside the project or ghost home; ego verbs refuse
  sub-communes; wait targets/retire accept prefixes and report coords; commit ops are limited
  to `""` / `"replan"`; consecutive continue turns are capped (`max_continue_turns`, default
  25); foreign turns are retried; wait/timeout wake wording distinguishes satisfied vs timeout.
- live probe frictions fixed in wording: work wake says "settled (idle, waiting for its next
  message)"; the position text names the imported-messagebox call syntax
  (`<messagebox:read .../>` — a bare `<read/>` does not exist).
- works stay reachable through the commune room for further messages while parked (a work
  parks after a turn and wakes on room hint / TTL); retired explicitly by the commune
  (`retire(name)` / `retire("*")`).

**What it is.** A directory-governing emanation for large planned and parallel work — the
large tier (D41), the counterpart of `explorer` (topic) and `work` (task). It exists to
offload the ego's attention: the ego hands over one goal and waits for a compressed result,
not for the process. Prerequisites: the domain is repetitive, results are predictable, and
the work is parallel enough that one context cannot carry it; linear work stays with the
ego.

**Anti-bureaucracy.** The failure mode is everyone delegating and the tree exploding. The
guards are structural: `work` is a verb, not a "worker" noun; a `works` quota is shared
down the tree (D47); a commune runs only for a goal and ends on its terminal status (D43);
a work is a leaf with no children or room of its own (D45); reports compress upward (D48);
fact-surface work with no shared prefix belongs to agents (D50). The commune must think for
itself and hand out only repetitive domain tasks with a clear brief.

### Shape

- **Directory and claim** — created on an existing directory (no auto-mkdir), attached to
  the dsh workspace at that path (the workspace record is created if absent), holding a
  long-lived workspace claim until retire / close.
- **Identity and memento** — `commune/<name>`; owner `commune`, one branch per commune
  (branch = name). A sub-commune's branch forks from the parent branch; its session forks
  from the parent commune's session. A work's commits are written into the parent commune's
  branch with op `work(<name>): <title>` (`MementoControl.commit` now takes a `target`,
  rendered by `CommitMessage` as `op(target): content`).
- **Records** — each commune persists parent / owner / children / works budget / room /
  workspace / goal in `Commune.md` so stop / retire can recurse and a restart rebuilds and
  re-claims; `works_remaining` is recomputed on restart from `works_total` minus active
  children quotas (each child costs one node slot plus its `works_total`).

### Goal

A commune does not run by itself. Every run is one goal, one active goal at a time (a goal
arriving while busy is refused — no queue bookkeeping). The goal is a named notice on the
body's main channel; a main-channel op sets the status:

- `pending` — waiting on dependencies (set together with `wait`);
- `done` / `failed` — terminal; the run stops after the op.

Turn end does not end the run; the loop keeps steering until a terminal status. The goal is
persisted in the record; a goal becoming terminal produces one compressed output to its
creator (ego for a top-level commune, the parent commune otherwise) and the commune notice
line shows the goal state.

### wait — receipt now, polling in the idle park (D44)

Messagebox shock is the problem: a commune with many works must not be pinged by every
room message or state change. The answer is an explicit wait whose blocking lives in the
loop's park (where TTL and the cache warm ping already live), not in the CTML call:

1. `<wait targets="a,b" mode="all" timeout="600"/>` returns a receipt immediately
   (`pending: waiting for … (all)`), registers the condition, and flips the goal to
   `pending` (visible in the goal notice).
2. After the turn ends the loop parks and group-waits by polling target states (work
   terminal states; sub-commune goal terminal states).
3. When the condition is met (or the timeout fires) the loop wakes once: clears the
   condition, sets the goal back to `running`, injects one message carrying the compressed
   state of each target (`commune_wake kind="wait_satisfied"|"wait_timeout"`: work
   idle/ended + last report + last commit coord; sub-commune goal status + coord + summary),
   and steers a new turn with a prompt matching the wake kind. Room messages never knock; the
   commune reads the room when awake.
4. An already-satisfied condition returns an immediate receipt with no park; a second `wait`
   while one is registered is refused. A sub-commune counts as settled only when its goal is
   terminal **and** its loop exited (the same predicate as the goal-done guard); a work counts
   as settled while parked (idle after its turn) or ended.

The "forgot" guard (D46): a goal's `done` / `failed` op is refused while live works or
live sub-commune loops remain (retire works first); a TTL expiry of a work counts as a state
change and triggers the wait condition; stop / retire recurse.

### work — the verb, the leaf

- `work(path, task)` on the commune's main channel (called through CTML): claims `path`
  inside the commune's directory (same-level claim protection), forks a session from the
  commune's current session anchor, and hands over the task. The work reads the whole
  project and writes only its path.
- One room per commune (`emanation/commune/<name>:room-<branch index>`, owned by the commune
  account): the commune and its works are views; the ego has no view; the parent commune is not
  in a child commune's room. Lifecycle facts — commune created / goal started / goal done /
  work started / finished / retired — are system messages (never raising unread, and the
  session's wake requires unread > 0 so they never knock), so the room is a factual ledger; the
  commune reads it on wake. The incarnation suffix keeps a re-created commune off an old room.
- A work can be retired by the commune (`retire(name)`; `retire("*")` sweeps all works); the
  goal `done`/`failed` op refuses while live works remain, forcing reclamation. A work parks
  after its turn (TTL) and can receive further room messages meanwhile.
- A work cannot create a commune or a work: its main channel has no such verbs.
- While alive, a work's room view (alias = short name) is removed on retire/end so members
  stay bounded.

### Tree and claims

- A commune can create a sub-commune on a subdirectory: `commune(name, path, description,
  text__=goal, works=k)`. Name collisions in owner `commune`, sub-commune vs work short name,
  and the `-work-` reservation are refused.
- The `works` budget bounds the tree: a work consumes one slot (freed on retire); creating a
  sub-commune costs one node slot plus its own `works` quota, carved out of the parent's
  remaining budget (so a root with n slots can grow at most n nodes+leaves).
- Claims are hierarchical: a parent claim legally contains strictly-inside child directories;
  conflicts are rejected only among same-level siblings (works of one commune, sibling
  sub-communes). A child claim on the parent's own path is refused.
- stop / retire recurse through the recorded tree; the module re-claims active directories
  on restart parent-first. A restart does not resume a running goal: non-terminal goals
  become `failed`, works do not survive (their slots are freed), stale work views are pruned.

### Visibility

The ego's commune notice lists only top-level communes (owner = ego), with goal state and
child-commune count; sub-communes never enter the ego notice, works never do. Details are
always readable by the ego through memento or messagebox — the notice only has to make the
key state known. The general `ghost.emanations:instances` stays the global observation
surface (summary line + `kind` / `state` / `limit` / `offset` paging, already built).

### replan — mounted by default, not forced at creation (D49)

The commune main channel has `commit` (with `op=replan`) and a read-only memento face (own
branch, cross-owner reads); works have neither. The default path is an establish round:
the first session reads the inherited intent and the directory, writes/updates GROUND.md
and a note, then commits `op=replan` to fold the inherited ego prefix behind it. The
runtime does not auto-fold at fork — the inherited context carries why the commune exists.
Implementation (live-verified): ego's replan is a mindflow mechanism; an emanation replan is
`DshEmanationSession.fold(cut_turn, notice)` — `compact(notice=note)` + `new_epoch` + frame
injection — triggered by the loop after the turn in which `commit(op="replan")` ran. The
first live probe saw the folded note in the next epoch's summary.

### Names

| thing | name |
|---|---|
| kind / address | `commune/<name>` |
| memento | owner `commune`; branch `<name>`; a sub-commune's branch forks from the parent branch |
| ego channel | `ghost.emanations.commune` |
| ego verbs | `create(name, path, description, works=n)` · `goal(name, text__)` · `retire(name)` · `meta(limit=12)` |
| commune body channel | `commune` — a `commune` child channel imported into the body's main channel (`<commune:…/>`); carries the `<goal>` notice and the verbs |
| commune control verbs | `goal(status="done"\|"failed", text__)` · `wait(targets, mode="all"\|"any", timeout=…)` · `work(path, text__=task, name="")` · `commune(name, path, description, text__=goal, works=k)` · `sub_goal(name, text__)` · `retire(name)` (comma list; `commune/` / `work:` prefixes; `*` sweeps works) · `commit(title, text__, op="")` |
| goal notice | `<goal>` on the `commune` channel (status, goal, wait info, works left, summary) |
| work instance | `commune/<commune>-work-<name>`; commit op `work(<name>): <title>` |
| room | `emanation/commune/<name>:room-<branch index>` (owned by the commune account; ego has no view) |
| budget | `works` (integer; default 4): concurrency slots shared down the tree; a work = 1, a sub-commune = 1 node slot + its quota |
| owner scope | record owner = creator (ego or parent commune); the ego notice shows top-level communes only |

### 待定

- the default `works` number (currently 4);
- agents global budget pool (future); tokens cost accounting (future).

## Engram — long-lived directory governance (2026-12-17, D17 late)

The name is **engram**, not `home`: home already means the filesystem roots (`project_home` /
`ghost_home` / home roots), and the concept also covers project-level shared governance, not
only the ghost's own home. An engram is a directory the ghost governs for the long term
(journal, people, existence, skills, cap ...) — the old "superego" fields; since superego is
trajectory + weights, the ego enters through this mechanism.

Rules:

- **Address = the directory**, derived from its path relative to home (`scope.branch_name`),
  stable across hosts and copies. One engram = one `engram`-owner memento line.
- **Write = ego projected (default)**: a write session forks the ego's next step edge; an
  explicit `owner/coord` anchor forks another anchor; `""` starts fresh. The dispatcher is
  ego. The directory is claimed through the workspace arbiter for the run and is the only
  writable tree; the final answer is composed into the update record on the engram line
  (`write(ego/coord): claim`, path, answer).
- **Read = zero context**: a fresh read-only session (no ego conversation, memory/ground
  kept), cwd = the directory, its `GROUND.md` as the opening face; writes nothing, records
  nothing (`engram_answer` output is the only product).
- **Description at open carries the governance expectation** (e.g. journal — the ego's own
  body writes). Verbs: `open(path, description)` · `read(path, text__)` ·
  `write(path, text__, anchor=None)` · `meta(limit=12)`.
- **The line is NOT committed to git** — append-like local state; its backup is a physical
  compressed backup, not a repo that would rewrite the same file forever.
- **Session seam fixed**: `EmanationSession` accepts `cwd` independently of `writable`, so
  a read-only session can stand in its target directory and render its ground.

Implementation: `emanation/kinds/engram.py` (`EngramEmanation` / `EngramModule` /
`EngramLoop`), exported in both `DOLORES.emanations`; 6 tests in `test_engram.py`. Live
verification waits for a restart (the cwd/blueprint change is loaded at boot).

## Assistant — the resident kind (2026-12-19, D19)

**Status:** design settled and built (`emanation/kinds/assistant.py`); live-verified against dsh
and a mesh proxy group (create → node channel moved under the assistant → regroup → stop with
its closing commit). Its prerequisites landed in the mesh-proxy-groups workstream: CellNetwork
in-memory proxy groups, `build_mesh_proxy_group_channel`, and emanation meta refresh triggers
(`refresh_shell_metas` per turn and before observe). **Migrated here (D21) from the standalone
`assistant-emanation` workstream**: a resident kind is a concurrent-mind shape, not a separate
axis.

**What it is.** An assistant is the ego's assistant (not the human's) yet visible to the human:
a long-lived emanation that stays parked on dsh, holds some mesh node channels as children, and
talks to the human through them. Nodes are becoming self-explaining interactive assets that
should be handed to a resident assistant instead of being driven by the ego turn by turn. His
direction: proxy-group operations are NOT exposed on `matrix.mesh` and NOT a CAP — the whole
thing is hidden inside the assistant mechanism; you create an assistant and the group it owns is
an internal detail.

**Key decisions:**

- **Kind shape**: `AssistantEmanation(EmanationMeta)` + `AssistantModule(AbsEmanationModule)` +
  `AssistantLoop(EmanationLoop)` — a normal emanation kind so `instances` / `stop` / `send` /
  named notice come for free.
- **Resident**: no TTL — a parked assistant waits for messages without expiring; no auto-archive.
  `stop` or module close is the only ending (archive the session there). The loop commits on end.
- **Identity**: memento owner `assistant`, branch = instance name; the branch dir holds an
  `AGENTS.md` prompt (may be empty). `title` and `description` are required and human-readable;
  the dsh session title must be the given title (not the auto `Δ kind/name`).
- **Group binding hidden inside the kind**: the group name is derived from the assistant name
  (`assistant/<name>`). The kind's own channel carries the verbs: `create(name, title,
  description, nodes="", prompt="", workspace="")` (creates the group, adds the named proxies),
  `attach(name, nodes="")` / `detach(name, nodes="")` (regroup membership later).
- **Node names**: `channel_proxies(group)` matches `proxy.name()` while the mesh branch alias is
  the short name (`file_editor`) — what the ego knows from the mesh notice. The kind maps the
  alias to the proxy name via the matrix's spawned-node alias map, so `nodes="file_editor"`
  works; the mismatch stays a follow-up for `CellNetwork.channel_proxies`.
- **The assistant's channel**: a body channel built by `build_mesh_proxy_group_channel(group)`
  so the group's node proxies are its virtual children; membership changes show up on the next
  meta refresh (already triggered before observe + per turn). On each wake, if membership
  changed, inject one message naming add/remove (no mesh push).
- **What the ego reads**: `facade(name)` (the loop's live shell facade) and `turns(name,
  offset, limit)` (session records in reverse turn order, if cheap); commit titles reported
  through a messagebox room.
- **Out of scope this round**: flipping `replace` default, restart re-hydration (kinds are
  process-scoped; re-create with the same name resumes the branch).

**Methods:** `new_mesh_proxy_group_channel` / `build_mesh_proxy_group_channel` in
`src/ghoshell_moss/channels/matrix_channel.py`; `CellNetwork.channel_proxies(group)` in
`src/ghoshell_moss/core/blueprint/cell.py`; `AbsEmanationModule` in
`emanation/module.py`; `WorkModule` / `WorkLoop` as the closest park / commit / room pattern;
`EmanationLoop._park` and TTL in `emanation/blueprint.py`.

## Emanation kinds — the default five (2026-12-18, D18)

The default set is closed: `work` / `fanout` / `explorer` / `commune` / `engram` (D51). A
kind is justified by a lifecycle / record shape of its own, not by an intent. Proposals like
a `skills` kind or a `worktree` kind were considered and turned down: they sit on the same
lifecycle as an existing kind and would only be "an intent hung on the control surface".
The intent belongs on the surface as **words**, not as a mechanism: a few more tokens in the
`EmanationMeta.description` (when to use it, how to aim, what comes back), the ghost's
ground / behaviours, and (rarely) the global inception.

Two further notes from the discussion:

- the ego has no sense of wall-clock cost (it feels token count, not seconds); in the strong
  interaction state (`low`) this is why a side task goes to an emanation instead of running
  inline — a behaviour for the ground, not a mechanism;
- ordinary users do not read a mechanism that lives in the author's head. The low-cost
  substitute: Dolores' inception points, counter-intuitively, at `mosshell`'s own
  `.moss/ghosts/moss` ground as a live example of governance.

Future emanation mechanisms are iterated out of daily use and kept under the ghost's
`DOLORES` directory as reference implementations for every Dolores Ghost Prototype.

## Open — genuinely undecided

| # | question | stuck on | src |
|---|---|---|---|
| O1 | **how the two languages split** (interaction language owned by the main path; the plan language only mutates the graph, never executes; the main's turn format grows a section) | the grammar, and the turn format | r1 |
| O2 | **seams ②③④⑤⑦** — admission/escalation, record/improvement, facts/direction interface, judgement/acceptance, silence/injection | one seam at a time | r2 |
| O3 | **how `split`'s three conditions get mechanized** | they are judgement, not predicates | r2 |
| O4 | **the `request` carrier** — one-shot, schema-checked, retryable, billable | dsh has no structured-output path yet | impl |
| O5 | **economics**: 按时间给优先级、按空间给权重，算出 Budget 再传导 | not modelled | r2 |
| O6 | which vertical cut (see Plan) | above | — |
| O7 | can a dsh system-prompt **slot be modified by an op after the session starts** — and should we ever? | unverified; needs a read of dsh's `systemPrompt` plugin API before we design the sync | D12 |

## Overturned — and why (do not silently restore these)

| was | now | why |
|---|---|---|
| checkout a branch into the main path and back | abandoned | context change costs too much; return = summary → ask → read (D13) |
| signal **pushed** to a clone | queue + pull | push loses signals and interrupts the clone mid-round (D14) |
| Nucleus as "a kind of channel" | **asyncio lifecycle container**; Signal / Impulse are buses on it | my own misreading, corrected in r2 #15 |
| tags (`#`) as a cross-branch index | dropped, recorded | ownerless namespace: most tags hold one commit |
| a "knowledge-surface offload" bypass | dropped | anchor + bypass reloads the index every time — dearer than `skills`; with an isolated session it degenerates into an agent |
| separate reflection / perspective / prediction designs | one `pre-modeling` proposal, parked | same mechanism, three presets; cost certain, value uncertain |
| the worry that a clone is a second identity | dissolved by D12 | a fork inside one owner has no second identity |

## What exists today

- **commit note task** — `_ego_memento.py`'s `BypassCommit` state machine owns one one-shot
  `asyncio.Task` per commit; the task runs `chat_off_record` at the commit's `end_seq` with a
  `<mindhook>` container (`readonly`, `low`, max `note_max_tokens`). The old dsh plugin
  `bypass/run` route is no longer used by the note task.
- **the bypass sidecar** (plugin) — non-primary sessions are read-only + never-ask, the
  four-sentence instruction is injected once per process, and the eight `awaitToolResult` tools
  are denied. Every other session kind (dsh subagents, UI forks) is left alone.
- **the Ω archive** — `DoloresEgo.close_previous_sessions()` runs at boot and closes every
  previous ego under the project cwd; the session roster comes from `session/list`, retitle and
  archive are separate `try`s (v3 logs refuse the rename but still archive).
- **usage logging** — `kind=ego turn=N step=M` per step and `kind=note commit=…` per bypass
  round, both with `input / cache_read / output / reasoning`.
- The note's static rules live in the memento channel instruction, read from the active
  `memento.note` prompt; the container carries only the connection point and the prior note.
  `memento.chat` uses the same container with its own preamble.
- **no `request` carrier** for the bypass: `chat_off_record` returns one `ChatReply` (text +
  usage); no schema, no billing unit beyond that.
- **prompt assets are file-based** — `mindset/prompter.py`, the manifest in `.dolores/configs`,
  version files under `.dolores/prompts`, and the seeds in `mindset/seeds.py`. The note/chat
  paths consume the registry.
- **Ghost is in the IoC** (`host/ghost_runtime.py`): `Ghost` / `GhostMeta` / the concrete type
  are set before `__aenter__`; `home()` / `home_meta_dir()` are implemented.
  `DoloresMeta.contracts()` lists the config store + prompt manager, which boot instantiates.
- **no plan store, no scheduler, no clone runtime.** `AbsMindflow._current_attention` is still
  singular.
- **the lifecycle module registry** — `EgoLifecycleModule` / `EgoLifecycleRegistry`: providers
  register at bootstrap, the runtime starts once at the born hook; the journal module is the
  first consumer. The event surface adds `on_commit`, carrying the anchor's `ref.created`.

## Lifecycle module registry (2026-11-20)

Built in `mindset/ego_lifecycle_module.py` + `mindset/journal_module.py`; the substrate landed
with the journal calendar, and the vocabulary was finished this round.

- **Registration is not activation.** A `BootstrapProvider` registers an `EgoLifecycleModule`
  into `EgoLifecycleRegistry` during container bootstrap; the runtime calls `start(lifecycle)`
  once at the born hook, before `fire_startup`. Construction is side-effect-free; `__aenter__`
  resolves late dependencies and does boot work; `listen` registers listeners; `__aexit__`
  releases them in reverse order.
- **The listener surface is `EgoLifecycle`.** Phases: startup / thinking_start / thinking_exit
  / step_end / commit / commit_note. `on_commit` is the new one: the memento manager fires it
  when an anchor becomes durable, with `ref.created` — the anchor's own instant, not its
  note's.
- **The first consumer is the journal module**: it establishes the current day at start,
  re-opens after a day boundary on `thinking_start`, and records every durable anchor on its
  own day. The journal remains the mechanical calendar; prose is a ghost-side writer.
- **Shutdown is not here.** `on_sleep` / `on_shutdown` and the dreamers live in
  `dolores-shutdown`; the registry is the substrate. The multi-lifecycle bundle was
  considered and deferred — shutdown is still ego's lifecycle.
- **Vocabulary**: a *module* owns a lifetime and registers listeners; a *listener* is one
  callback on a phase; a *hook* is reserved for a single callback point. The bundle is not a
  hook.

## Index — where the discussions live

| path | what | what it produced |
|---|---|---|
| `discuss/round1/` | 方案推演轮, D03 17:35 → D04 02:02: `vm-plan.md` + 7 figures + `pre-modeling.md` + `bypass-commit.md` | the deepest reasoning on shape; largely superseded |
| `discuss/round2/acceptance-notes.md` | 验收问题, 17 exchanges, verbatim — **the only verbatim record we have** | five stations, seven seams, seam ① |
| `discuss/round2/README.md` | round 2's index, including the clone session | — |
| `clone.md` | the clone scheme: 23 points, every one acked | D12–D20 detail |
| `todo.md` | construction tasks | — |
| `ghoshell-dsh-integration.md` | D07 对齐的操作点清单：声明/安装、进程/连接、会话/事件、路由、冷读、模型、测试、版本基线 | the v0.2.0 reintegration backlog |
| memento `1-585`–`1-593` | the commit notes; for rounds without verbatim text this is all there is | — |

## D08 — the RSI delta, and the merged worker (2026-12-08)

The concurrent mind now has a concrete topology, settled across D07–D08:

- **The RSI is a delta emanation**, forked from the ego; it shares the cognitive surface and
  differs only in the execution path. It is not a text protocol the ego recites.
- **Three roles, two axes, no shared execution context.** Plan axis: rsi writes the plan, the
  ego verifies it by understanding it. Execution axis: an executor changes the world, the rsi
  verifies the result against the plan. The bridge is plan / brief / evidence.
- **No role verifies its own product.** The plan is verified by the ego, the execution by the
  rsi. Verification is a role property, not a step.
- **Worker and steward merge into one kind, worker.** `work(dir, task)` is one turn; `own(dir)`
  adopts a directory and keeps its ground. Directory ownership is the unit of memory and write
  scope; a one-turn worker without memory is only an RPC. The implementation merges back into
  one class.
- **Roles are positions, not identities.** human→ghost→worker and ghost→emanation→worker are
  the same loop at two scales.
- **A cold session is verified by a fork reading the commit**, not by reviving the cold session;
  reviving is reserved for when the plan context is needed.

## Not in scope

- agent-swarm compatibility — the next layer; the boundary is facts vs direction (D8).
- economics (budgets, batches, idle accounting) — no data until seam ③.
- surface (plan view, diff, veto) — governance will want it; not the proposition.
- pre-modeling's value — parked in `discuss/round1/pre-modeling.md`.
- the attention-metric formula — parked until a replay bench and ~1000 decision samples.

## Vocabulary

- **station（工位）** — a position on the loop, not a feature. Five: surface, history,
  prediction, research, evaluation.
- **seam（缝）** — a boundary where two subsystems meet and something must be decided.
- **admission（准入）** — the input-side funnel; every level may **abstain** (`我不判`).
- **discard ledger（丢弃账）** — without it, "I never got it" and "I ignored it" read the same.
- **canary** — a test signal that must always escalate: silence is many causes with one look.
- **shadow escalation** — 1% of dropped signals escalate anyway, to measure false negatives.
- **offload** — hand work out; returns `{declaration, change}`; the process is discardable.
- **three-level return（三级回程）** — summary → follow-up → read by coordinate (D13).
- **the invariant** — the main path's context increment is independent of the return's volume.
- **claim / virtual loss** — a scheduler-owned marker so two workers never take one node.

## Materials

- `src/ghoshell_moss/core/mindflow/_mindflow.py`, `_attention.py` — today's singular attention
- `src/ghoshell_moss/ghosts/dolores/_ego_memento.py` — the bypass commit
- `src/ghoshell_moss/ghosts/dolores/dsh_plugin/moss-dolores-ghost-plugin.ts` — bypass/run, seed
  prefix, tool gate
- `moss features review` — the zero-context review loop that makes D8 checkable in practice
