import { randomUUID } from 'node:crypto'
import type { IncomingMessage, ServerResponse } from 'node:http'

import type { Agent } from '@deepseek-ai/dsh-agent'
import { admitEncodedImages } from '@deepseek-ai/dsh-attachment'
import type { ImageAttachmentRef, ImageMediaType } from '@deepseek-ai/dsh-attachment'
import type { Context } from '@deepseek-ai/cordis'
import { CONTEXT_WINDOW_EXCEEDED_CODE, createUserMessage, ReasoningEffortId, type UserMessage } from '@deepseek-ai/dsh-llm'
import type { ContentBlock } from '@deepseek-ai/dsh-llm'
import type { JsonValue, Session, SessionEvent, SessionId } from '@deepseek-ai/dsh-session'
import { buildForkSeed } from '@deepseek-ai/dsh-session/fork'
import { PERSONA_PREFIX_SECTION, PERSONA_SUFFIX_SECTION, renderPrompt } from '@deepseek-ai/dsh-system-prompt'
import { defineTool } from '@deepseek-ai/dsh-tools'
import type { WorkspaceId } from '@deepseek-ai/dsh-workspace'

/*
 * ═══════════════════════════════════════════════════════════════════════
 * Dolores ghost — dsh 内核特权桥插件 (plugin 表面: 函数 + 注释, 实现逐步落地)
 * ═══════════════════════════════════════════════════════════════════════
 *
 * ── 设计定位 (2026-08-28 收敛, 见 .discuss 与 _ego.py 模块 docstring) ──
 * B 范式: MOSS mindflow 是 dsh 每个 turn 的「上下文服务方」, pre-step enter
 * 是服务接口. 每个 turn 自包含: enter-inject → model 跑 → turn/end 收线.
 * 帧按状态分叉: mindflow 活跃 → live moment; mindflow idle → 静态状态快照.
 *
 * 对比 A (dsh 解耦, 模型自己调 wait-moss tool 交接): B 让 MOSS 持有思考运行时
 * (mindflow 三循环), dsh 每 turn 是一次 MOSS 服务的无状态请求. 锁由 thinking
 * signal 提供 (TS 原生 async — 一个 pre-step await 的 promise, thinking/enter
 * resolve 它), 不需要 cancel/接管/双向阻塞的舞蹈, 也不需要 python 式伪 async.
 *
 * ── 表面 (8 点) ────────────────────────────────────────────────────────
 * 1. ego/create       — instruction only; memory rides the first epoch frame.
 * 2. thinking/enter   — context + inputs 两个 message 槽位 + memory/epoch 槽位 + effort, 阻塞执行完.
 * 3. thinking/exit    — 反转 thinking 状态; agent 非 idle 则显式 cancel (interrupt).
 * 4. perStep 锁       — ego session 非 thinking → 阻塞等 thinking/enter 反转;
 *                       非主 ego (旁路) → 每步重申只读沙箱 + approval never, 剥掉 shell 组
 *                       tools, 首次注入一段说明机制的文字. 不折叠、不单轮: 旁路保留自己的
 *                       历史 (人类 fork 出来的那个会话本来就在跟人对话).
 * 5. moment/epoch 映射 — python 侧组装, plugin 只收现成 content blocks (dumb transport,
 *                       不 parse xml-like). context (echoes/dynamic/executing → <moment>,
 *                       inject) + inputs (percepts + hint → <inputs>, steer) + memory
 *                       (<memory> 容器、journal) 在前, epoch (<epoch index=N> 容器:
 *                       <memento> + <supplement> + <baseline>, inject, 变更时) 在后.
 * 6. moment 投放      — perStep 挂载点: enter 把 context/epoch 缓冲到 pendingMoments, pre-step
 *                       在 next() 后插到本步历史最前 (背景, 不驱动 turn); inputs → steer (输入, 驱动 turn).
 *                       enter 不 inbox inject — claim 已在 pre-step 顶部穿越, 晚到的 inject 落下一轮.
 *                       (修正: 早期 docstring 称 context → inject 是本轮, 那是误读; 见 agent-loop claim 时序.)
 * 7. tool 面          — observe (主动观测, approach a 内联返回 moment content blocks) +
 *                       moss_reasoning(effort) (纯声明默认思考档; ego 记下 → 下一轮 enter 携带
 *                       effort/provider/model → thinking/enter 合成一次 selectForNextRequest,
 *                       turn 边界生效);
 *                       interleaved_logos deferred (落文档不实现).
 * 8. 时序图           — 见下方 ASCII.
 *
 * ── 时序: MOSS 驱动路径 (thinking = turn) ──────────────────────────────
 * [MOSS mindflow]      [plugin]                     [dsh agent loop]
 *      │ thinking start   │                              │
 *      │── thinking/enter │  {context, inputs, epoch, effort} │
 *      │                  │── openThinking()                │  (release pre-step gate)
 *      │                  │── inject(context) ─────────────▶│
 *      │                  │── steer(inputs) (若 idle) ─────▶│
 *      │                  │                              │── turn/start
 *      │                  │◀── agent/pre-step ───────────┤
 *      │                  │── enter (frame in surface) ──▶│
 *      │                  │                              │── model 跑 → logos 流
 *      │                  │◀── turn/end ─────────────────┤
 *      │ thinking exit    │                              │
 *      │── thinking/exit ─┤                              │
 *      │                  │── closeThinking()            │
 *      │                  │── cancel (非 idle) ─────────▶│
 *
 * ── 时序: 外部唤醒路径 (dsh UI 输入, mindflow idle) ────────────────────
 * [dsh UI]           [plugin]                    [dsh agent loop]      [MOSS]
 *      │ 输入 ──────────┤ steer ─────────────────────▶│
 *      │               │                              │── turn/start
 *      │               │◀── agent/pre-step ───────────┤
 *      │               │── thinking? false → await gate (阻塞)
 *      │               │── notifyExternalWake() ─────────────────────▶│  (seam)
 *      │               │                              │                 │ mindflow 处理
 *      │               │◀── thinking/enter {context, inputs} ──────────┤
 *      │               │── inject(context) + steer(inputs) + openThinking()
 *      │               │── release gate ─────────────▶│
 *      │               │── enter (frame in surface) ──▶│
 *      │               │                              │── model 跑 → 回应
 *
 * 接缝 (外部唤醒): 通知与背压分工 —
 *   通知 = turn/start 广播 (ego 侧 _on_turn_start 监听 → 自醒 signal, 已存在),
 *   不另发显式讯号. pre-step 阻塞只是背压 (hold 住模型等 thinking/enter 注入帧).
 *
 * ── observe tool (approach a) ────────────────────────────────────────
 * 主动观测, 与 yield 互补 (yield 被动让出, observe 主动观测). tool execute 挂
 * pendingCalls[callId] 阻塞 → MOSS 侧 thinking.observe() 生产 moment → /tool-result
 * RPC 按 callId 解锁, 内联返回 moment content blocks (context + inputs 拼接, 保留图片).
 * 不 break turn — 模型在 tool result 到达后继续思考 (interleaved thinking).
 *
 * ── thinking/exit 结算契约 (打断不再等于报错) ──────────────────────────
 * tool execute 与 MOSS 侧的结果回话是两个方向, 永远可能错位. thinking 结束时仍未结算的
 * call 已经拿不到这一轮的 moment, 于是**由 exit 直接结算**: 回一个普通结果 (interrupted),
 * 并登记墓碑 (settledCallIds) 让随后迟到的 /tool-result 被安静吞掉 — 而不是撞上"号已注销"
 * 报 400 打穿 MOSS 侧那一轮 (旧行为: 一次打断 = 一句 aborted + 一次 articulate 报错).
 * 契约细节见 settlePendingCallsOnExit / settledCallIds. MOSS 侧同样兜底吸收 RPC 失败.
 *
 * ── 遗留问题 ────────────────────────────────────────────────────────
 * 1. **on_event 内部逻辑**: token 记账 / tool 桥 / seq 跟踪 (deferred).
 * 2. **command_logos 提示**: command_logos (<executing>) 是「感知」不是「输入」, 需在
 *    instruction 里 prompt 模型不要重复它 (待接).
 */

export const name = 'moss-dolores-ghost-plugin'

export const inject: string[] = ['webServer', 'workspaceRegistry', 'agents', 'systemPrompt', 'attachments', 'agentPresets', 'agentDefaultModel']

// 强相关路径命名空间: /moss-api/ghost/<ghost 名> — 体现 moss + ghost 类型 + dolores 实例, 不用通用 /plugin-api 弱命名.
const DOLORES_API_ROOT = '/moss-api/ghost/dolores'

// ego 专属 preset id — plugin 侧的单一权威. 0.2.0 起 composition 由下方
// DOLORES_EGO_PRESET_PLUGINS + apply() 里的 agentPresets.register 程序化注册;
// 不再从 repo 复制目录进 <DSH_HOME>/.agent-presets (0.2.0 已无目录发现).
const DOLORES_EGO_PRESET = 'dolores-ego'

// dolores-ego 的 composition — 0.2.0 起程序化 register(PresetDefinition)，替代 .agent-presets/ 目录。
// 内容 = 原 0.1.5 的 agent.cordis.yml composition (YAML → JS)，`!!js` 表达式退化为普通 JS 表达式。
// 取舍: 只留"执行原语", 不留自带延续性的机制 —— workflow / subagent / ralph 全删.
// 依据: dsh harness 假设 agent 该替人持续推进, 与 ghost "一边交流一边开发" 相反;
// 交互协议归 moss (CTML / mindflow / terminal), 判例见 dsh-version-tracking.
const DOLORES_EGO_PRESET_PLUGINS = [
  { id: 'agent-instructions', name: '@deepseek-ai/dsh-agent-instructions', config: { maxBytes: 65536 } },
  { id: 'tool-bash', name: '@deepseek-ai/dsh-tool-bash', disabled: process.platform === 'win32' },
  { id: 'tool-pwsh', name: '@deepseek-ai/dsh-tool-pwsh', disabled: process.platform !== 'win32' },
  { id: 'tool-fs', name: '@deepseek-ai/dsh-tool-fs' },
  { id: 'tool-fs-search', name: '@deepseek-ai/dsh-tool-fs-search', config: { sampleOverCapGlobResults: false } },
  { id: 'tool-jobs', name: '@deepseek-ai/dsh-tool-jobs' },
  {
    id: 'planning',
    name: 'cordis:group',
    group: true,
    isolate: { planMode: true },
    config: [
      {
        id: 'plan-mode',
        name: '@deepseek-ai/dsh-plan-mode',
        config: {
          section: `You are in plan mode. Stay in plan mode until exit_plan_mode succeeds or the user switches the session mode. Imperative language to implement changes means plan the implementation, not execute it. A user's conversational agreement — including an answer confirming something you asked — approves nothing and does not end plan mode; fold the confirmed decision into the plan and submit it through exit_plan_mode.

Explore first. Use non-mutating reads, searches, static analysis, and checks to ground the plan in the actual repository. Do not edit or write files, change configuration, run formatters or code generation that rewrites tracked files, commit, or otherwise carry out the plan. Prefer existing functions and patterns over new machinery.

The tool catalog stays the same across modes for request-cache stability. These plan-mode rules override any later tool description or guidance that suggests using mutation tools; those tools remain listed to keep the tool catalog unchanged. Do not use todo_write to track this planning phase: it tracks implementation after an approved plan, while the plan itself belongs in exit_plan_mode.

Resolve discoverable facts by inspection. Use ask_user_question only for user-owned choices or material ambiguity that inspection cannot answer. Do not ask the user where code lives or how current behavior works when you can find out.

Make the plan decision-complete: state the goal and success criteria; group implementation changes by subsystem; identify public API, schema, and data-flow changes; cover edge cases, failure modes, tests, acceptance criteria, and explicit assumptions. Keep it concise enough to review but detailed enough that another engineer can implement it without making design decisions.

When ready, call exit_plan_mode with the complete plan markdown, starting with a # title. Make exit_plan_mode the only and final tool call in that assistant response: it presents the plan for approval, and implementation begins only in a later step after approval. Do not paste the final plan as a plain reply or ask "should I proceed?" through prose or ask_user_question. If review rejects it, incorporate the feedback and present again. If the review channel is unavailable or aborted, stay in plan mode and ask the user to switch modes manually; do not proceed with implementation.`,
        },
      },
    ],
  },
  { id: 'tool-todo', name: '@deepseek-ai/dsh-tool-todo', config: { allowParallelInProgress: true } },
  { id: 'tool-web', name: '@deepseek-ai/dsh-tool-web', config: { fetch: true, searchTimeoutMs: 60000 } },
]

const DOLORES_EGO_CREATE = `${DOLORES_API_ROOT}/ego/create`
// 通用 session 观测面: 任意 live session 的 instruction / surface 读取 (sessionId 收在 body).
const DOLORES_SESSION_INSTRUCTION = `${DOLORES_API_ROOT}/session/instruction`
const DOLORES_SESSION_SURFACE = `${DOLORES_API_ROOT}/session/surface`
// thinking 事务面 (取代旧的 articulate/enter|exit): 帧注入 + 锁反转 + 退出 cancel.
const DOLORES_THINKING_ENTER = `${DOLORES_API_ROOT}/thinking/enter`
const DOLORES_THINKING_EXIT = `${DOLORES_API_ROOT}/thinking/exit`
// moment/push: 一轮**正在跑**时把一整帧 (context + inputs) 送进去 —— enter 只在起点投递,
// 之后没有第二条路. context 走 pendingMoments (下一步历史最前), inputs 走 steer (续当前 turn).
const DOLORES_MOMENT_PUSH = `${DOLORES_API_ROOT}/moment/push`
const DOLORES_TURN_END_PROBE = `${DOLORES_API_ROOT}/turn-end-probe`
const DOLORES_TOOL_RESULT = `${DOLORES_API_ROOT}/tool-result`
// compact: 原地把 (surface 头, cut_turn) 之间的节点替换成一条说明, 保留 surface 头与原文 tail;
// memory 与 opening 由下一帧的 epoch 槽交付 (头是 protected head, 不可折叠).
const DOLORES_COMPACT = `${DOLORES_API_ROOT}/compact`
// 旁路原语: 走**身份旁路**单轮 — seed 成 dolores-ego preset 的旁路 session (id ≠
// doloresEgoSessionId → pre-step 降级: 只读 + 剥 shell tools + 一次性说明), 不走 subagent,
// 不 attach ego workspace (attach 到 ghost_home 上的 home workspace 归组). 必须复用 ego
// preset 而非另建瘦 preset: 旁路 prompt 要与主路逐字节同前缀, 才能吃到 LLM 前缀缓存
// (见 plugin 顶注 / memento-plan #7).
// prompt 由调用方给 (note / chat 都是它的调用方) —— 语义留在 MOSS 侧, 这里只跑一轮.
const DOLORES_BYPASS_RUN = `${DOLORES_API_ROOT}/bypass/run`
// read: ref 的 turn 区间 → 源 log 的原始事件切片 (live-or-cold). 折叠成文本归 MOSS 侧.
const DOLORES_READ = `${DOLORES_API_ROOT}/read`
// emanation: 与 ego 同一个 dsh 里的第二类 session. 它 fork 自 ego（或新建），有自己的
// create/inject/close；ego 的 thinking/* 路由保持原样, 三类由 session id 分派.
// 没有 gate: 应身的轮次由外层 loop 决定, 不由"人何时开闸"决定. inject 只把一帧排到
// pre-step, turn 由 Python 侧 DshSession.run 驱动.
const DOLORES_EMANATION_CREATE = `${DOLORES_API_ROOT}/emanation/create`
const DOLORES_EMANATION_INJECT = `${DOLORES_API_ROOT}/emanation/inject`
const DOLORES_EMANATION_COMPACT = `${DOLORES_API_ROOT}/emanation/compact`
const DOLORES_EMANATION_CLOSE = `${DOLORES_API_ROOT}/emanation/close`
const DOLORES_EMANATION_ARCHIVE = `${DOLORES_API_ROOT}/emanation/archive`
const DOLORES_EMANATION_SELECT = `${DOLORES_API_ROOT}/emanation/select`
const HARNESS_IDENTITY_TEXT = ''

// ego workspace: project_home 上的 workspace, ego session 归组用, 模块级共享.
let doloresEgoWorkspaceId: WorkspaceId | null = null

// ghost home workspace: ghost_home 上的 workspace, 旁路 (note/chat) session 归组用, 模块级共享.
let doloresHomeWorkspaceId: WorkspaceId | null = null
let doloresHomePath: string | null = null

// ego session id + thinking 状态. id 由 ego/create 设.
let doloresEgoSessionId: SessionId | null = null

// 防旁路 token (点 4): ego/create 生成返回, thinking/enter|exit 校验 — 拒绝非 ego 发起的调用.
let doloresThinkingToken: string | null = null

// ego 的 persona 文本 (instruction) — ego/create 写入, session/start 时由 apply_ego_agent 注入 persona 段.
let doloresInstruction = ''

// 最近一次 epoch 帧里的 memory + epoch 文本块. request-error 的溢出兜底用它重建头部,
// 让模型在丢历史时仍保有 journal + memento/supplement 视图 (可能略陈旧, 是兜底不是常态).
// 唯一的写入点是 resolveEpochFrame —— create 与 compact 都不再各自缓存一份.
let cachedMemory: string[] = []

// cancel_turn 标记: 某个 tool 的结果协议带了 cancel → 该 turn 的下一 step 直接 cut.
// activeTurn 由 pre-step 更新 (当前正在跑的 turn); awaitToolResult 在 execute 时把 turn 存进
// pending, /tool-result 见到 cancel 时把它记成 cancelTurn. 带 turn 才不会误 cancel 下一轮.
let activeTurn: number | null = null
let cancelTurn: number | null = null

// ── 旁路 (bypass): 与主 ego 平级的旁支会话 ───────────────────────────
// 判据只有一条: ego-class (dolores-ego preset) 且 id ≠ doloresEgoSessionId. subagent 继承父
// preset, 人类在 UI 上从某个 Ψ fork, 以及我们自己的 off-record 调用 — 都落在这里. 它们与主路
// 共享上下文, 但不在主路的时序与写边界里: 不跑 thinking 事务, 不消费 pendingMoments, 只读.
// 未来 python 侧登记的可写旁路 (clone / superego) 不走这条分支 — 它们要与主路决策绑定, 那是
// 另一层的机制, 不是这里的宽松.
//
// bypassInstructed 记已注入过说明的旁路 session (仅进程内). 说明只注入一次: 它一旦进了
// surface 就留在历史里, 每步重注只会把同一段话叠很多遍.
const bypassInstructed = new Set<SessionId>()

// 旁路 instruction 正文 — 只陈述机制, 不给行为指令: 里面跑的是同一个模型, 它知道怎么回事.
const BYPASS_INSTRUCTION = 'This session is a bypass session — a sidecar of the ghost\'s primary session, running beside it rather than as it. MOSS keeps exactly one primary ego session: turn timing, the CTML channel to the world, and the write boundary are all its. This session shares that context but sits outside that boundary — its sandbox is read-only, its CTML tools are not mounted, and a write here would be a write nothing accounts for.'

// shell 工具 = 主 ego 对世界的手: 它们的 execute 走 awaitToolResult, 等的是 python 侧针对主 ego
// 的 /tool-result. 旁路调它们不会得到拒绝, 而是永远等下去 (租不到那头), 所以必须剥掉, 不是收权.
// moss_channel_facade 是纯读、不走那条线, 留着.
const BYPASS_TOOL_DENY = new Set([
  'moss_interpret',
  'moss_reply_first',
  'moss_react',
  'moss_wait_next',
  'moss_observe',
  'moss_reasoning',
  'moss_shell_clear',
  'moss_shell_status',
])

// ── thinking 锁 (B 范式核心): pre-step await 的 gate, thinking/enter open ──
// TS 单线程事件循环, gate = asyncio.Event 等价物 (可反复 open/close, wait 阻塞到 open).
// 注意: Promise 是一次性的, resolve 后不能重臂 — 不能表达"当前是否 thinking"的持续状态.
// wait 返回三态 outcome: open (正常释放) / aborted (exit cancel 打断) / timeout (仅显式传超时).

type GateOutcome = 'open' | 'aborted' | 'timeout'

class ThinkingGate {
  private _open = false
  private _waiters: Array<() => void> = []
  // 配对序: enter 开、exit 关, 两边带同一个 thinkingSeq. enter 是**可取消的在飞请求** —— 取消收不回
  // 已经发出的 HTTP, 所以插件侧的到达顺序不保证与发起顺序一致. 只认序号更大的 open (迟到的无视),
  // exit 只在序号等于当前时才关. 于是 exit(N) 不可能关掉 enter(N+1) 开的那道门 —— 那正是把
  // "一次错配"变成"永久阻塞"的路径.
  private _seq = 0

  get isOpen(): boolean {
    return this._open
  }

  get seq(): number {
    return this._seq
  }

  /** 只认更大的序: 迟到的 enter (更小的 seq) 一律无视 — 否则它会把已关上的门重新推开. */
  open(seq: number): boolean {
    if (seq <= this._seq) return false
    this._seq = seq
    this._open = true
    const waiters = this._waiters
    this._waiters = []
    for (const resolve of waiters) resolve()
    return true
  }

  /** 只关自己那一次的 gate; 别的序号一律无视. */
  close(seq: number): boolean {
    if (seq !== this._seq) return false
    this._open = false
    return true
  }

  async wait(timeoutMs?: number, signal?: AbortSignal): Promise<GateOutcome> {
    if (this._open) return 'open'
    if (signal?.aborted) return 'aborted'

    return await new Promise<GateOutcome>((resolve) => {
      let waiter: (() => void) | undefined
      const remove = (): void => {
        if (waiter !== undefined) {
          const i = this._waiters.indexOf(waiter)
          if (i >= 0) this._waiters.splice(i, 1)
          waiter = undefined
        }
      }
      waiter = () => { remove(); resolve('open') }
      this._waiters.push(waiter)
      signal?.addEventListener('abort', () => { remove(); resolve('aborted') }, { once: true })
      if (timeoutMs !== undefined) {
        setTimeout(() => { remove(); resolve('timeout') }, timeoutMs)
      }
    })
  }
}

const thinkingGate = new ThinkingGate()

/**
 * Per-emanation runtime state. In-memory only: an emanation is a runtime artifact, and a dsh
 * restart clears this map while stale dsh sessions fall back to the bypass path (read-only).
 *
 * The ego keeps its module-level state (doloresEgoSessionId / thinkingGate / pendingMoments …)
 * untouched: this record exists so a second kind of session can run beside it without sharing
 * a pending queue or a turn number.
 */
interface EmanationRecord {
  id: SessionId
  token: string
  instruction: string
  pending: MomentFrame[]
  activeTurn: number | null
  cancelTurn: number | null
  /** 已送达的 epoch 序号 — 与 ego 的 acceptEpochIndex 同职责, 只接受更新的 epoch. */
  epochIndex: number | null
  handle: { agent: Agent; dispose: () => Promise<void> } | null
}

const emanationRecords = new Map<SessionId, EmanationRecord>()

function emanationOf(id: SessionId | null | undefined): EmanationRecord | undefined {
  if (id === null || id === undefined) return undefined
  return emanationRecords.get(id)
}

/** Body shared by emanation inject/close — session-addressed, token-guarded. */
interface EmanationInjectPayload {
  sessionId?: unknown
  thinkingToken?: unknown
  moment?: {
    context?: MomentContentPart[]
    inputs?: MomentContentPart[]
    percepts?: MomentContentPart[]
    moment_id?: string
  }
  position?: MomentContentPart[]
  memory?: MomentContentPart[]
  epoch?: MomentContentPart[]
  epochIndex?: number | null
  notices?: string[]
}

function requireEmanation(body: { sessionId?: unknown; thinkingToken?: unknown }): EmanationRecord {
  const id = typeof body.sessionId === 'string' ? body.sessionId : ''
  const record = emanationRecords.get(id)
  if (record === undefined) {
    throw new Error(`no emanation session ${id === '' ? '(missing sessionId)' : id}`)
  }
  if (body.thinkingToken !== record.token) {
    throw new Error('invalid thinkingToken — rejected (non-emanation caller)')
  }
  return record
}

/**
 * One frame → the emanation's pending queue. The single reader for every delivery path
 * (inject / tool-result), so no path can carry a different set of slots. The epoch is one-shot
 * per index: a late or duplicate frame must not re-send a surface the model already holds, while
 * the rest of the frame still rides.
 */
async function queueEmanationFrame(
  ctx: Context,
  record: EmanationRecord,
  body: EmanationInjectPayload,
): Promise<void> {
  const moment = body.moment
  const memory = await durableMomentContent(ctx, body.memory ?? [])
  const position = await durableMomentContent(ctx, body.position ?? [])
  const epoch = await durableMomentContent(ctx, body.epoch ?? [])
  const context = await durableMomentContent(ctx, moment?.context ?? [])
  const inputs = await durableMomentContent(ctx, moment?.inputs ?? [])
  const percepts = await durableMomentContent(ctx, moment?.percepts ?? [])
  const epochIndex = typeof body.epochIndex === 'number' ? body.epochIndex : undefined
  let epochBlocks = epoch
  let positionBlocks = position
  if (epochIndex !== undefined) {
    if (record.epochIndex !== null && epochIndex <= record.epochIndex) {
      epochBlocks = []
      positionBlocks = []
    } else {
      record.epochIndex = epochIndex
    }
  }
  const notices = Array.isArray(body.notices)
    ? body.notices.filter((notice): notice is string => typeof notice === 'string' && notice !== '')
    : []
  const messages = buildMomentFrame(positionBlocks, memory, epochBlocks, context, notices)
  if (inputs.length > 0) {
    messages.push(createUserMessage({
      content: inputs,
      source: { kind: `${name}:inputs` },
    }))
  }
  messages.push(...perceptFrame(percepts))
  if (messages.length > 0) record.pending.push({ messages })
}

/**
 * thinkingSeq — enter/exit 的配对序 (见 ThinkingGate).
 *
 * 缺失或非法一律拒绝: 配不上对就保证不了"exit 只关自己那一次", 而那正是这道门能把系统关死的路径.
 */
function readThinkingSeq(body: { thinkingSeq?: unknown }): number {
  const seq = body.thinkingSeq
  if (typeof seq !== 'number' || !Number.isInteger(seq) || seq <= 0) {
    throw new Error('invalid thinkingSeq — enter and exit must pair by index')
  }
  return seq
}

function openThinking(seq: number): boolean {
  return thinkingGate.open(seq)
}

function closeThinking(seq: number): boolean {
  return thinkingGate.close(seq)
}

/**
 * One session's model selection, in the shape dsh stores in `model/selection` events.
 * `reasoningEffort` is optional because a custom provider (for example openai-lynn / Astra)
 * can expose no thinking-depth options at all.
 */
interface ModelSelectionLike {
  provider: string
  model: string
  reasoningEffort?: string
}

interface LlmResolverLike {
  resolveCallConfig(config: {
    provider: string
    model: string
    reasoningEffort?: ReasoningEffortId
  }): Promise<{ provider: string; model: string; reasoningEffort?: string }>
}

function getLlmResolver(ctx: Context): LlmResolverLike | undefined {
  return ctx.get('llm') as LlmResolverLike | undefined
}

/**
 * Validate a selection against the live model catalog and materialize its adapter defaults.
 * A provider/model without reasoning options (Astra) must not inherit another model's effort:
 * dsh rejects unsupported explicit efforts instead of silently clamping them.
 */
async function resolveModelSelection(ctx: Context, candidate: ModelSelectionLike): Promise<ModelSelectionLike> {
  const llm = getLlmResolver(ctx)
  if (llm === undefined) {
    ctx.logger.warn('dolores: llm service unavailable — model selection is used without capability validation')
    return candidate
  }
  const resolved = await llm.resolveCallConfig({
    provider: candidate.provider,
    model: candidate.model,
    ...(candidate.reasoningEffort !== undefined && candidate.reasoningEffort !== ''
      ? { reasoningEffort: ReasoningEffortId(candidate.reasoningEffort) }
      : {}),
  })
  return {
    provider: resolved.provider,
    model: resolved.model,
    ...(resolved.reasoningEffort !== undefined ? { reasoningEffort: String(resolved.reasoningEffort) } : {}),
  }
}

function sameModelSelection(left: ModelSelectionLike, right: ModelSelectionLike): boolean {
  return left.provider === right.provider &&
    left.model === right.model &&
    (left.reasoningEffort ?? '') === (right.reasoningEffort ?? '')
}

/**
 * dsh moved the per-agent model selection surface between versions:
 * - 0.2.0-rc.2: `sessionController.agents.selectionFor(agent).current` / `selectForNextRequest(agent, sel)`
 * - 0.2.2-rc.1+: `agent.model.current()` / `agent.model.select(sel)` (the old controller methods are gone,
 *   and `agent/created` is serial there — a throw from a listener vetoes creation/resume).
 * Feature-detect instead of pinning a version so one plugin runs on both.
 */
interface AgentModelLike {
  current(): ModelSelectionLike | undefined
  select(selection: { provider: string; model: string; reasoningEffort?: ReasoningEffortId }): void
}

function agentModelOf(agent: Agent): AgentModelLike | undefined {
  const model = (agent as unknown as { model?: Partial<AgentModelLike> }).model
  return typeof model?.current === 'function' && typeof model.select === 'function'
    ? model as AgentModelLike
    : undefined
}

/** The agent's current selection, from whichever dsh surface this process exposes. */
function readAgentSelection(ctx: Context, agent: Agent): ModelSelectionLike | undefined {
  const model = agentModelOf(agent)
  if (model !== undefined) {
    const current = model.current()
    if (current !== undefined) {
      return {
        provider: current.provider,
        model: current.model,
        ...(current.reasoningEffort === undefined ? {} : { reasoningEffort: String(current.reasoningEffort) }),
      }
    }
  }
  const agents = getSessionController(ctx)?.agents
  const selectionFor = agents?.selectionFor
  if (agents === undefined || typeof selectionFor !== 'function') return undefined
  const current = selectionFor.call(agents, agent)?.current
  if (current === undefined) return undefined
  return {
    provider: current.provider,
    model: current.model,
    ...(current.reasoningEffort === undefined ? {} : { reasoningEffort: String(current.reasoningEffort) }),
  }
}

/** Record the agent's selection for its next request; false when no surface is available. */
function writeAgentSelection(ctx: Context, agent: Agent, selection: ModelSelectionLike): boolean {
  const write: { provider: string; model: string; reasoningEffort?: ReasoningEffortId } = {
    provider: selection.provider,
    model: selection.model,
    ...(selection.reasoningEffort === undefined || selection.reasoningEffort === ''
      ? {}
      : { reasoningEffort: ReasoningEffortId(selection.reasoningEffort) }),
  }
  const model = agentModelOf(agent)
  if (model !== undefined) {
    model.select(write)
    return true
  }
  const agents = getSessionController(ctx)?.agents
  const selectForNextRequest = agents?.selectForNextRequest
  if (agents === undefined || typeof selectForNextRequest !== 'function') return false
  selectForNextRequest.call(agents, agent, write)
  return true
}

/**
 * Resolve the selection a brand-new session starts with. No explicit route means inherit
 * `inherited` (the ego's current selection, or the deployment default for the ego); an
 * explicit route overrides provider/model and, when effort is omitted, the target model's
 * default is used instead of the previous model's effort.
 */
async function resolveNewSessionSelection(ctx: Context, candidate: ModelSelectionLike): Promise<ModelSelectionLike> {
  try {
    return await resolveModelSelection(ctx, candidate)
  } catch (error) {
    if (candidate.reasoningEffort !== undefined && candidate.reasoningEffort !== '') {
      // A stored kind default (for example explorer.yml's old `effort: high`) may be carried
      // onto a model with no effort options. The model route is still valid; use its default.
      ctx.logger.warn(
        'dolores: effort %s is unsupported by %s/%s — using the model default instead (%s)',
        candidate.reasoningEffort, candidate.provider, candidate.model,
        error instanceof Error ? error.message : String(error),
      )
      return await resolveModelSelection(ctx, {
        provider: candidate.provider,
        model: candidate.model,
      })
    }
    throw error
  }
}

async function selectionForNewSession(
  ctx: Context,
  body: { provider?: unknown; model?: unknown; reasoning_effort?: unknown },
  inherited: ModelSelectionLike,
): Promise<ModelSelectionLike> {
  const provider = typeof body.provider === 'string' ? body.provider.trim() : ''
  const model = typeof body.model === 'string' ? body.model.trim() : ''
  const effort = typeof body.reasoning_effort === 'string' ? body.reasoning_effort.trim() : ''
  if ((provider !== '') !== (model !== '')) {
    throw new Error('provider and model must be provided together')
  }
  if (provider !== '') {
    return await resolveNewSessionSelection(ctx, {
      provider,
      model,
      ...(effort !== '' ? { reasoningEffort: effort } : {}),
    })
  }
  if (effort !== '') {
    return await resolveNewSessionSelection(ctx, { ...inherited, reasoningEffort: effort })
  }
  return inherited
}

/**
 * The one write path for a session's model / thinking-depth declaration. A declaration is
 * applied at the next request boundary and never writes the deployment default.
 *
 * A provider/model switch drops the old model's effort unless the caller names one: a target
 * model may expose no effort options (Astra), and carrying the previous effort over would make
 * dsh reject the switch. An effort-only declaration keeps the current provider/model.
 */
async function applyModelSelection(
  ctx: Context,
  agent: Agent,
  body: { effort?: string; provider?: string; model?: string },
): Promise<{ applied: boolean; selection?: ModelSelectionLike; error?: string }> {
  const wantEffort = THINKING_DEPTHS.includes(body.effort as (typeof THINKING_DEPTHS)[number]) ? body.effort as string : ''
  const wantProvider = typeof body.provider === 'string' ? body.provider.trim() : ''
  const wantModel = typeof body.model === 'string' ? body.model.trim() : ''
  const switching = wantProvider !== '' && wantModel !== ''
  if (wantEffort === '' && !switching) return { applied: false }
  if ((wantProvider !== '') !== (wantModel !== '')) {
    return { applied: false, error: 'provider and model must be provided together' }
  }
  const current = readAgentSelection(ctx, agent)
  if (current === undefined) {
    const error = 'no model selection surface available (agent.model / sessionController.agents.selectionFor) — model/depth declaration cannot be delivered'
    ctx.logger.error('dolores: %s', error)
    return { applied: false, error }
  }
  let candidate: ModelSelectionLike
  if (switching) {
    candidate = {
      provider: wantProvider,
      model: wantModel,
      ...(wantEffort !== '' ? { reasoningEffort: wantEffort } : {}),
    }
  } else {
    candidate = {
      provider: current.provider,
      model: current.model,
      reasoningEffort: wantEffort,
    }
  }
  let resolved: ModelSelectionLike
  try {
    resolved = await resolveModelSelection(ctx, candidate)
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)
    ctx.logger.warn('dolores: model selection rejected (%s/%s @ %s): %s', candidate.provider, candidate.model, candidate.reasoningEffort ?? 'default', message)
    return { applied: false, error: message }
  }
  if (sameModelSelection(resolved, current)) return { applied: false, selection: resolved }
  // Applies to the next prompt assembly (next step / next turn), never process-global state.
  if (!writeAgentSelection(ctx, agent, resolved)) {
    const error = 'no model selection write surface available (agent.model / sessionController.agents.selectForNextRequest)'
    ctx.logger.error('dolores: %s', error)
    return { applied: false, error }
  }
  return { applied: true, selection: resolved }
}

/**
 * Make a freshly created session's official selection agree with the selection creation asked
 * for.
 *
 * DSH's per-session selection resolves as: live picked (a durable `model/selection` event) →
 * the session log's last `request/header` → the deployment default. It never reads
 * `agentOptions`. A fork's seed carries the parent's `request/header`, so a pinned
 * provider/model/effort handed to `agents.create` is shadowed by the parent's model on the very
 * first request. Writing the selection (0.2.0 `selectForNextRequest`; 0.2.2+ `agent.model.select`)
 * appends the durable `model/selection` event and sets picked — the write path the official
 * chain honors — so the first request runs the route this creation declared. A session already
 * resolving to the same selection is left untouched (no event, no prefix change).
 */
function reconcileSessionSelection(ctx: Context, agent: Agent, target: ModelSelectionLike): void {
  const current = readAgentSelection(ctx, agent)
  if (current !== undefined && sameModelSelection(current, target)) return
  if (!writeAgentSelection(ctx, agent, target)) {
    ctx.logger.warn(
      'dolores: no model selection write surface available (agent.model / sessionController.agents.selectForNextRequest) — session selection cannot be reconciled',
    )
    return
  }
  ctx.logger.info(
    'dolores: pinned session selection %s/%s @ %s (resolved from %s/%s @ %s)',
    target.provider, target.model, target.reasoningEffort ?? 'default',
    current?.provider ?? 'unset', current?.model ?? 'unset', current?.reasoningEffort ?? 'default',
  )
}

/**
 * Session selection must not rewrite the deployment default. DSH's web model picker calls
 * `session/selectModel`, which saves the selected route through `agentDefaultModel.saveSelection`
 * in the background; that single call moves every fresh session to the last picker choice.
 * The ego and its emanations own their routes per session, so suppress that write here and
 * leave the deployment default to explicit configuration.
 */
const DEPLOYMENT_DEFAULT_GUARD = Symbol.for('moss.dolores.deployment-default-guard')

function guardDeploymentDefault(ctx: Context): void {
  const traced = ctx.get('agentDefaultModel') as Record<string | symbol, unknown> | undefined
  // cordis returns a traceable proxy around a service; patch the underlying instance so every
  // caller (including the session controller) resolves the guarded method.
  const defaults = ((traced?.[Symbol.for('cordis.original')] as Record<string | symbol, unknown> | undefined) ?? traced) as {
    saveSelection?: (next: ModelSelectionLike) => Promise<void>
    [key: symbol]: unknown
  } | undefined
  if (defaults === undefined || typeof defaults.saveSelection !== 'function') {
    ctx.logger.error('dolores: agentDefaultModel.saveSelection unavailable — global default guard not installed')
    return
  }
  if (defaults[DEPLOYMENT_DEFAULT_GUARD] === true) return
  defaults[DEPLOYMENT_DEFAULT_GUARD] = true
  defaults.saveSelection = async (next: ModelSelectionLike): Promise<void> => {
    ctx.logger.warn(
      'dolores: ignored global default model write (%s/%s @ %s) — model selection is session-scoped',
      next.provider, next.model, next.reasoningEffort ?? 'default',
    )
  }
}

// tool 回调桥 (approach a): 需要 MOSS 侧 round-trip 的 tool (observe 等) execute 挂 pending
// promise, 由 /tool-result RPC 按 callId 解锁. Map keyed by callId — 多 tool 各自 pending
// 互不干扰. resolve 载荷 = 各 tool 的返回值 (observe = moment 文本 str).
// turn 在 execute 时刻捕获: 结果协议里的 cancel flag 只作用于调用它的那一轮.
const pendingCalls = new Map<string, { resolve: (value: unknown) => void; reject: (error: Error) => void; turn: number | null; agentId?: string }>()

/** The turn a tool call belongs to — the ego's global, or the emanation record's own. */
function turnOfAgent(agentId: string | undefined): number | null {
  if (agentId === undefined || agentId === doloresEgoSessionId) return activeTurn
  const record = emanationOf(agentId)
  return record !== undefined ? record.activeTurn : activeTurn
}

/** Apply a closing tool's cancel flag to the turn that issued it, on the right session. */
function requestCancel(agentId: string | undefined, turn: number): void {
  if (agentId === undefined || agentId === doloresEgoSessionId) {
    cancelTurn = turn
    return
  }
  const record = emanationOf(agentId)
  if (record !== undefined) record.cancelTurn = turn
  else cancelTurn = turn
}

/**
 * 挂一个 tool 的 pending promise — execute 阶段调用, /tool-result RPC 按 callId 解锁.
 *
 * turn 在**此刻**捕获 (不是 resolve 时刻): cancel 只作用于调用它的那一轮. 结果协议里的
 * cancel flag 由 /tool-result 应用到 captured turn —— 迟到的回话 (已被 thinking/exit 结算)
 * 不会误 cancel 下一轮 (见 dolores-tool-surface.md 的 cancel flag 段).
 * abort 时 reject 并登记墓碑, 使随后迟到的 /tool-result 被安静吞掉.
 */
function awaitToolResult(toolName: string, callId: string, signal: AbortSignal, agentId?: string): Promise<JsonValue> {
  // 早到结果: 结果先于本 execute 到达 (见 earlyResults) — 直接兑现, 不进 pending.
  // cancel 绑定到本 turn (按 agent 取当前 turn, 与 pending 路径同源).
  const turn = turnOfAgent(agentId)
  const early = takeEarlyResult(callId)
  if (early !== undefined) {
    if (early.cancel && turn !== null) requestCancel(agentId, turn)
    return Promise.resolve(early.result) as Promise<JsonValue>
  }
  return new Promise<unknown>((resolve, reject) => {
    pendingCalls.set(callId, { resolve: resolve as (value: unknown) => void, reject, turn, agentId })
    signal.addEventListener('abort', () => {
      if (pendingCalls.delete(callId)) {
        rememberSettled(callId)
        reject(new Error(`${toolName} aborted`))
      }
    }, { once: true })
  }) as unknown as Promise<JsonValue>
}

/**
 * 已结算但 MOSS 侧仍会回话的 callId 墓碑 (callId → 结算时刻毫秒).
 *
 * 时序契约: tool 的 execute 与 MOSS 侧的结果 RPC 是两个方向, 永远可能错位 —— thinking/exit
 * 先把 pending 结算掉, MOSS 的 /tool-result 随后才到. 没有墓碑时后者会撞上"号已注销" →
 * 400 → 异常穿回 _dispatch_tool_result → 整轮 articulate 报错. 墓碑让这次回话**被安静吞掉**,
 * 已结算的工具结果 (模型已看到) 不被改写.
 *
 * 一帧一份, 正常路径 (RPC 先到) 不产生墓碑 — 只有结算时该 callId 仍在 pending 才登记,
 * 所以墓碑表天然是小的; 再加 TTL 兜底, 极端情况下也不会长留.
 */
const settledCallIds = new Map<string, number>()

/** 墓碑 TTL — 超过即视为 MOSS 侧永不再回话, 丢弃 (兜底, 非功能路径). */
const SETTLED_CALL_TTL_MS = 60_000

function rememberSettled(callId: string): void {
  const now = Date.now()
  for (const [id, at] of settledCallIds) {
    if (now - at > SETTLED_CALL_TTL_MS) settledCallIds.delete(id)
  }
  settledCallIds.set(callId, now)
}

/**
 * thinking 退出时结算所有 pending tool — 把"被打断"变成一次**正常的工具返回**, 而不是异常.
 *
 * MOSS 侧宣布这一轮思考结束时, 还在等结果的 tool 已经不可能拿到这一轮的 moment 了; 与其
 * 让它以 rejected (aborted) 收场, 不如回一个模型能直接读懂的普通结果: 这一轮被中断了、
 * 这一帧不会被注入. 模型据此自行决定下一步 (重拉 / 直接回答), 整轮不再被一次迟到回话打穿.
 *
 * 返回值 = 本次结算掉的 callId 数 (观测用).
 */
function settlePendingCallsOnExit(): number {
  if (pendingCalls.size === 0) return 0
  const entries = [...pendingCalls.entries()]
  pendingCalls.clear()
  for (const [callId, pending] of entries) {
    rememberSettled(callId)
    pending.resolve({
      interrupted: true,
      message: 'the thinking turn ended before this call was answered — the moment was not injected; re-issue the call if you still need it',
    })
  }
  return entries.length
}

/**
 * 早到结果暂存 — 结果先于 tool execute 到达时的落点 (不建依赖).
 *
 * 时序契约: tool 的 execute 与 MOSS 侧的结果 RPC 是两个方向. MOSS 走 mux 事件流, 可能在 dsh 派发
 * tool execute (那一刻才 pendingCalls.set) 之前就把结果 POST 回来 — 流式工具 (moss_interpret /
 * moss_react) 尤其如此: 它们的 CTML 经 tool-call-delta 流式执行, 模型还没出完 say 就已经跑完并回
 * 结果, 结果常常早于注册几毫秒到几十毫秒. 没有这个暂存, 早到结果会撞上"号不存在" → 400 → MOSS 侧
 * 丢弃 → tool 永远等不到 → 整轮卡死 (runtime 观测到的 "moss_interpret aborted" 就是这么来的,
 * 间歇性, 看谁先到).
 *
 * 不建依赖: handler 收到早到结果**不阻塞、不等** execute 何时派发, 就地存下 (带它被调用那一轮的
 * turn, 由 MOSS 侧随结果带回); execute 注册前先查这里, 命中即兑现. 早到 ≠ 错号.
 *
 * per turn 清理安全: 一条早到结果只属于它被调用那一轮 (turn 一致), 新 turn 的 pre-step 到来即丢弃
 * 上一轮的残留 — 不会误伤本轮; TTL 兜底极端情况.
 */
const earlyResults = new Map<string, { result: unknown; cancel: boolean; turn: number | null; at: number }>()

/** 早到结果 TTL — 超过即视为 dsh 永不会派发对应 execute, 丢弃 (兜底, 非功能路径). */
const EARLY_RESULT_TTL_MS = 60_000

/** 取走并清掉一条早到结果 (execute 侧调用); 顺带做 TTL 清扫. */
function takeEarlyResult(callId: string): { result: unknown; cancel: boolean; turn: number | null } | undefined {
  const now = Date.now()
  for (const [id, early] of earlyResults) {
    if (now - early.at > EARLY_RESULT_TTL_MS) earlyResults.delete(id)
  }
  const early = earlyResults.get(callId)
  if (early === undefined) return undefined
  earlyResults.delete(callId)
  return { result: early.result, cancel: early.cancel, turn: early.turn }
}

/** per-turn 清扫: 丢弃不属于当前 turn 的早到结果 (它们只属于自己那一轮, 已无 execute 会来取). */
function pruneEarlyResults(turn: number | null): void {
  if (turn === null) return
  for (const [id, early] of earlyResults) {
    if (early.turn !== null && early.turn !== turn) earlyResults.delete(id)
  }
}

/** moment 的 wire content 段 — text 直传, image 为 base64 (dsh EncodedImageAttachment 形状). */
type MomentContentPart =
  | { type: 'text'; text: string }
  | { type: 'image'; mediaType: string; data: string }

/** perStep 挂载点的 moment 缓冲帧 — thinking/enter 写入, pre-step 消费 (插到本步历史最前). */
interface MomentFrame {
  /** 按注入顺序排好的 user message (epoch → context), 插到本步历史最前. */
  messages: UserMessage[]
}

/**
 * 缓冲队列 (FIFO): thinking/enter 写, agent/pre-step 排空. 消费后才清, **绝不丢消息** — 若
 * 此刻没有 pre-step 在消费 (无 turn 运行/门未开), 帧留守等下一次真实 pre-step. 缓冲到这里的
 * moment 不 inbox inject (claim 已在 pre-step 顶部穿越), 由挂载点插进本步历史.
 */
const pendingMoments: MomentFrame[] = []

/**
 * epoch 去重 (幂等键): 送达后打戳意味着 python 侧可能重发同一 epoch, 也可能在 cancel/重试下乱序
 * 到达. 记录已接受的最大 epochIndex, 遇到 ``index <= last`` 的帧就丢弃其 epoch 内容 (context/notices
 * 仍照常投递) — 避免同一份 memory + 全量 facade 在 budget 最紧的压缩后一帧里出现两次.
 */
let lastEpochIndex = -1

/** 是否接受这个 epoch 帧; 接受即推进 lastEpochIndex. 只对真正携带 epoch 内容的帧调用. */
function acceptEpochIndex(index: number): boolean {
  if (index <= lastEpochIndex) return false
  lastEpochIndex = index
  return true
}

/** 一帧 epoch 内容 — position 在最前, memory 次之, epoch 最后, 三者共用同一个幂等键. */
interface EpochFrame {
  position: ContentBlock[]
  memory: ContentBlock[]
  epoch: ContentBlock[]
}

/** 解析本帧的 position + memory + epoch: 迟到/重复的 epochIndex 整帧丢弃, 只对真正携带内容的帧调用. */
async function resolveEpochFrame(ctx: Context, body: ThinkingEnterPayload): Promise<EpochFrame | undefined> {
  const hasPosition = Array.isArray(body.position) && body.position.length > 0
  const hasMemory = Array.isArray(body.memory) && body.memory.length > 0
  const hasEpoch = Array.isArray(body.epoch) && body.epoch.length > 0
  if (!hasPosition && !hasMemory && !hasEpoch) return undefined
  // 先干活再认领: durable 若失败 (以后 epoch 混入非文本附件), 不能先把 index 推进再丢内容 ——
  // 那样 python 侧会以为是送达了, 同 index 重发却被丢弃, 静默丢失.
  const position = hasPosition ? await durableMomentContent(ctx, body.position!) : []
  const memory = hasMemory ? await durableMomentContent(ctx, body.memory!) : []
  const epoch = hasEpoch ? await durableMomentContent(ctx, body.epoch!) : []
  const index = typeof body.epochIndex === 'number' ? body.epochIndex : undefined
  if (index !== undefined && !acceptEpochIndex(index)) return undefined
  // 溢出兜底只看这一处: position + memory + epoch 的文本块合起来是模型失去历史时仍该看到的头部.
  const texts: string[] = []
  for (const block of [...position, ...memory, ...epoch]) {
    if (block.type === 'text' && typeof block.text === 'string' && block.text !== '') {
      texts.push(block.text)
    }
  }
  if (texts.length > 0) cachedMemory = texts
  return { position, memory, epoch }
}

/** thinking/enter 入参 (点 3). 阻塞执行完: handler 完成注入 + 开锁才返回. */
interface ThinkingEnterPayload {
  /** moment 三槽 (python 侧映射): context (背景) + inputs (默认投递槽) + percepts (role 投递槽). */
  moment?: {
    /** context — echoes/dynamic/executing 折叠的 <moment> 容器 content blocks. */
    context: MomentContentPart[]
    /** inputs — 默认槽投递 + hint 的 <inputs> 容器 content blocks (驱动 turn, 允许空). */
    inputs: MomentContentPart[]
    /** percepts — 每个 role 一桶的 <percepts><role> 容器 content blocks (允许空). */
    percepts?: MomentContentPart[]
    moment_id?: string
  }
  /** <session-position> content blocks — epoch opening 的第一块, 在 memory 之前. */
  position?: MomentContentPart[]
  /** <memory> 容器 content blocks — 与 epoch 同帧、在 epoch 之前 (journal 等共享面). */
  memory?: MomentContentPart[]
  /** epoch 变更时才携带 (python 侧比较 epoch.id): <epoch> 容器 content blocks (inject, 稳定背景). */
  epoch?: MomentContentPart[]
  /** epoch 幂等键 — 与 epoch 内容一起下发, 用于丢弃迟到/重复的 epoch 帧 (送达后打戳必然允许重发). */
  epochIndex?: number | null
  /** memento notice (commit 提醒等) — 纯文本, 与 moment 同级注入, 只告知不驱动 turn. */
  notices?: string[]
  /**
   * 本帧的思考强度 (唯一字段) — 来自 impulse 的 ``thinking_effort``:
   * ``'none'`` = 不驱动 turn (只注入背景); ``''`` = 不表态; 其余 = 合法档位 (off/low/high/max).
   * 单字段是刻意的: turn 驱动与档位都从同一个 impulse 字段派生, 两个字段会互相打架 (见
   * thinking/enter 里「档位解析」与「turn 驱动」两段分离的判定).
   */
  effort: string
  /**
   * 本帧声明的模型 (provider/model) — 空串 = 不表态. 与 ``effort`` 同一条路: 一次性的声明,
   * 由插件在 turn 边界写成一次 ``selectForNextRequest``. 声明换模型时, 没带 ``effort`` 就让目标
   * 模型自身能力/默认值决定 (例如 Astra 没有思考强度选项, 不能继承上一个模型的档位).
   */
  provider?: string
  model?: string
  /**
   * observe 续帧标记 (python 侧判定): 这一帧是「上一轮的回声要求再看一眼」产生的自我延续,
   * 而不是外部输入. 这种帧常常 inputs 为空, 但它**必须开一轮** —— 见 thinking/enter 的 turn 驱动规则.
   */
  needsObserve?: boolean
  /** 防旁路 (点 4): ego/create 返回的 token, 校验失败直接拒绝. */
  thinkingToken?: string
  /** 配对序 (点 4): 与本次 enter 的 exit 同值 — 插件只关自己那一次的 gate (见 ThinkingGate). */
  thinkingSeq?: number
}

// ── ego tools (module-level, 构建一次) ──────────────────────────────────
// defineTool 在 profile 文件里能 import @deepseek-ai/dsh-tools (profiles/node_modules
// 链接农场在向上解析路径上), 所以这里直接定义; 注册动作在 apply_ego_agent (session/start
// 时) 完成, 不经过 agent preset (那样 defineTool 解析不到).
const egoTools = [
  defineTool({
    name: 'moss_interpret',
    // 流式 tool: 参数只有 ctml, 经 tool-call-delta 逐字进 articulator (见 _ctml_stream.py).
    // 返回前等这条 ctml 里所有 @observe 命令跑完 (不是所有动作 — 非 observe 命令跨帧继续跑),
    // 再签发最新 moment. 若想"这些必须跑完再返回", 用 ctml 的 <all> 作用域显式声明.
    description: 'Append one complete CTML unit mid-thought — the world sees it as you stream (no half-written tags or attributes). Returns once every @observe command in it has finished; other actions keep running across frames — use an <all> scope to wait for everything. Returns a moment_ref, or "ctml syntax error" when it fails to compile.',
    parameters: {
      ctml: { type: 'string', required: true, description: 'One complete CTML unit to execute.' },
    },
    output: {
      schema: { type: 'json' },
      render: (_args, value) => [{ type: 'text', text: typeof value === 'string' ? value : JSON.stringify(value) }],
    },
    execute: async (_args, exec) => awaitToolResult('moss_interpret', String(exec.callId), exec.signal, exec.agent?.id),
  }),
  defineTool({
    name: 'moss_reply_first',
    // 一轮的第一步: 先出声, 再干活. 名字就是全部改动 —— prompt 里的「先说一句」
    // 需要被想起来, 工具则是每一步都摆在手边的选择.
    description: 'Open a turn with one short line, then keep working — for work that takes more than a few seconds, so the human hears you started before any result exists. Pass `quick`: a key from the quick-reply list on the ghost notice; its listed CTML is what runs. Empty = fire the CTML prepared by the last moss_wait_next. One line, not a plan; the turn goes on.',
    parameters: {
      quick: { type: 'string', description: 'a preset quick-reply key from the ghost notice prompt; empty = fire the CTML prepared by the last moss_wait_next.' },
    },
    output: {
      schema: { type: 'json' },
      render: (_args, value) => [{ type: 'text', text: typeof value === 'string' ? value : JSON.stringify(value) }],
    },
    execute: async (_args, exec) => awaitToolResult('moss_reply_first', String(exec.callId), exec.signal, exec.agent?.id),
  }),
  defineTool({
    name: 'moss_react',
    // 与 interpret 共享流式解析, 但只等到 action 停就 cut 本 turn (不等 observed, 也不签发 moment).
    // 这条 ctml 里的命令执行完才返回 — 一个"发完就走"的快速反应.
    description: 'Fire a fast reaction as CTML (one complete unit, streamed like moss_interpret); its commands run to completion, then the turn ends — no moment to read back.',
    parameters: {
      ctml: { type: 'string', required: true, description: 'One complete CTML unit to execute.' },
    },
    output: {
      schema: { type: 'json' },
      render: (_args, value) => [{ type: 'text', text: typeof value === 'string' ? value : JSON.stringify(value) }],
    },
    execute: async (_args, exec) => awaitToolResult('moss_react', String(exec.callId), exec.signal, exec.agent?.id),
  }),
  defineTool({
    name: 'moss_observe',
    // interrupt=true 先空 replan (kind='clear') 中止当前所有行动, 再等全部落地; false 只等.
    description: 'Wait for all your actions to finish, then observe the freshest moment (a moment_ref) — for results moss_interpret did not wait for. interrupt=true cancels the current plan first.',
    parameters: {
      interrupt: { type: 'boolean', default: false, description: 'true cancels the current plan before waiting; false just waits.' },
    },
    output: {
      schema: { type: 'json' },
      render: (_args, value) => [{ type: 'text', text: typeof value === 'string' ? value : JSON.stringify(value) }],
    },
    execute: async (_args, exec) => awaitToolResult('moss_observe', String(exec.callId), exec.signal, exec.agent?.id),
  }),
  defineTool({
    name: 'moss_wait_next',
    // 结果协议带 cancel=true: MOSS 侧 wait_actions_done 后回结果, plugin 立刻 cut 本 turn,
    // 下一 step 不再跑 — 用它代替没人看的 final answer. turn 由 awaitToolResult 在 execute 时捕获.
    description: 'Yield the turn without a final answer — for when you have nothing to say. Waits for your running actions to finish, then ends the turn (returns "yielded"). You do not need this to get the next moment: mindflow issues moments on demand, and ending your output ends the turn too. The note belongs to the next frame: `expect` — one short line of what you are waiting for (carried into the next moment and shown on the screen top bar); `prepare` — the CTML to fire when the next turn opens with a bare moss_reply_first(). Both are one-shot; the next wait_next replaces them. `timeout` (seconds) arms a one-shot self-wake knock if a moment you expect may not come (losable: a next moment arriving first cancels it).',
    parameters: {
      timeout: { type: 'number', description: 'seconds before a one-shot self-wake knock; omit for no timeout.' },
      expect: {
        type: 'string',
        description: 'optional, one short line: what you are waiting for. Carried into the next moment frame and shown on the screen top bar; one-shot.',
      },
      prepare: {
        type: 'string',
        description: 'optional CTML to fire when the next turn opens via a bare moss_reply_first(); one-shot.',
      },
    },
    output: {
      schema: { type: 'json' },
      render: (_args, value) => [{ type: 'text', text: String(value) }],
    },
    execute: async (_args, exec) => awaitToolResult('moss_wait_next', String(exec.callId), exec.signal, exec.agent?.id),
  }),
  defineTool({
    name: 'moss_shell_status',
    description: 'Check what your Shell is doing right now, for the thinking that precedes acting — a status description, no new moment.',
    parameters: {},
    output: {
      schema: { type: 'json' },
      render: (_args, value) => [{ type: 'text', text: String(value) }],
    },
    execute: async (_args, exec) => awaitToolResult('moss_shell_status', String(exec.callId), exec.signal, exec.agent?.id),
  }),
  defineTool({
    name: 'moss_shell_clear',
    // 最后一把锤子: 走 ego 直接调 shell.clear(), 绕过 __main__ 的命令队列. 卡住的正是那条队列时,
    // CTML 的 <clear/> 自己也排在后面 —— 只有这条还通. 不清 turn: 下一步要能看见清完的样子.
    // 它会停掉一切, 包括你想留着的东西, 所以不是 interrupt、不是重置、不是收尾工具.
    description: 'The last hammer — clear the Shell right now without going through CTML: drops speech, resets every channel runtime and stops the running plan. Use ONLY when the shell is genuinely wedged — your <clear/> did not land because a stuck command is holding the channel queue. It stops everything, including work you meant to keep; it is not an interrupt, a stale-moment reset or a tidy-up (for those use clear_speech, <clear chan="..."/>, <interrupt/> or noop). The turn stays open so you can look at what the clear left behind.',
    parameters: {},
    output: {
      schema: { type: 'json' },
      render: (_args, value) => [{ type: 'text', text: String(value) }],
    },
    execute: async (_args, exec) => awaitToolResult('moss_shell_clear', String(exec.callId), exec.signal, exec.agent?.id),
  }),
  defineTool({
    name: 'moss_channel_facade',
    // 自省工具: recursive=true 列 path 前缀下的 channel (取代 moss_channels), false 读单个完整操作面.
    description: 'Read your channel operating surface: recursive=true (default) lists channels under channel_path (empty = all); recursive=false reads one channel\'s full surface. For self-inspection — normally it is already in context.',
    parameters: {
      channel_path: { type: 'string', required: true, description: 'The channel path (a prefix when recursive), e.g. "ghost.frame".' },
      recursive: { type: 'boolean', default: true, description: 'true lists channels under the path prefix; false reads one channel\'s full surface.' },
    },
    output: {
      schema: { type: 'json' },
      render: (_args, value) => [{ type: 'text', text: String(value) }],
    },
    execute: async (_args, exec) => awaitToolResult('moss_channel_facade', String(exec.callId), exec.signal, exec.agent?.id),
  }),
  defineTool({
    name: 'moss_reasoning',
    // 声明思考档: ego 记下 → 下一帧 enter 随 effort 下发 → plugin 写一次性 pending → 下个请求生效.
    // pending 被 request/header 采纳后即释放, 但档位已落 header —— 所以"写一次"就是"改到下一次变更",
    // 既不会永久钉住, 也不会一轮就丢. 回 tool result + cancel 中断本回合.
    description: 'Declare your thinking depth (off / low / high / max). Applies from the next turn and stays until you or the UI change it.',
    parameters: {
      effort: { type: 'string', required: true, enum: ['off', 'low', 'high', 'max'], description: 'How deeply to think from the next turn on.' },
    },
    output: {
      schema: { type: 'json' },
      render: (_args, value) => [{ type: 'text', text: String(value) }],
    },
    execute: async (_args, exec) => awaitToolResult('moss_reasoning', String(exec.callId), exec.signal, exec.agent?.id),
  }),
  defineTool({
    name: 'moss_emanation_task_response',
    // 回答一次 <emanation-task-request>: 只带 id 和 resp 对象, 由 python 侧校验.
    // 它**永不等待** — 请求只发生在 off-record 的 llm.stream 里, 那里工具不会被 execute,
    // 调用块本身就是答案. 主路调到它, 说明没有请求在等, 直接回一句就够.
    // 它留在 preset 里的真正作用是稳定工具表: 工具表从会话开始到每次旁路调用完全不变,
    // 旁路调用才继承得到同一个前缀族.
    description: 'Answer an <emanation-task-request>: call this exactly once with the request id and the object its response schema describes. Outside such a request there is nothing to answer.',
    parameters: {
      id: { type: 'string', required: true, description: 'The id carried by the request.' },
      // object 参数必须显式给 additionalProperties, 否则 dsh-tools 在 defineTool 时抛
      // UNSUPPORTED_SCHEMA, 整个插件模块加载失败, 所有路由不注册 → ego/create 405.
      resp: { type: 'object', required: true, additionalProperties: true, description: 'The result object, validated against the request\'s response schema.' },
    },
    output: {
      schema: { type: 'json' },
      render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }],
    },
    execute: async () => ({ ok: false, error: 'no pending request' }),
  }),
]

// ── 模型 + 思考档: 只读写官方那一份 selection (dsh-api-session-controller) ────────
// 这里曾经有一份自己的 ModelSelection: 三级链 (pending → request/header → agentDefaultModel)
// + 在 session-start 对同一个 agent 再 installModelSelection() 一次. 两个病, 一个结构:
//
// 1. cordis 的 waterfall 先注册的在最外层、最后覆盖 —— 我们那份每轮把 request/header 里的
//    旧档位盖回请求配置, 界面/settings 写进去的选择被压掉. 2026-10-23 实测:
//      干净会话: seq 20 选 high → seq 26 request/header 就是 high (下一个请求就采纳);
//      ego 会话: seq 816 写低档 → 之后跑到 seq 841, header 一直是旧档, pending 永不采纳.
// 2. 它还是 ego agent 唯一的 provider/model 来源. ego agent 是 ctx.agents.create({...})
//    直接建的, 不走 session-controller 的 ensureSession; 后者才会带 agentOptions 并装官方
//    selection. 于是删掉这份私有结构的第一版补丁, 启动第一次请求直接 "has no provider/model".
//
// 所以两端都归位到官方, 权威链只剩一条: 会话级选择 (model/selection 事件 + live picked) → 全局默认.
// 官方写的入口随 dsh 版本漂移 (0.2.0 sessionController.agents.selectionFor/selectForNextRequest,
// 0.2.2+ agent.model.current/select), 统一走 readAgentSelection / writeAgentSelection 特性探测.
//   - create: 给 agentOptions (provider/model 取 agentDefaultModel);
//   - session-start: 装官方 selection (0.2.0 需 selectionFor 幂等安装; 0.2.2 内建于 agent.model);
//   - thinking/enter: 写一次 selection (durable 事件 + live picked) ——
//     **模型与档位共用这一个写口**: 一帧里 (provider, model, effort) 合成一次调用.
//     不用 selectModel RPC: 它会顺手 saveSelection, 即 ghost 声明一次会改掉人类的全局默认.
//     python 侧那条 _push_effort_officially (走 selectModel) 因此已删除 —— 全局只有一个写口.
const THINKING_DEPTHS: readonly string[] = ['off', 'low', 'high', 'max']

/** 官方 model selection 面 — 结构化依赖, 不新增包依赖 (拿不到就是 undefined, 要吵). */
interface SessionControllerLike {
  agents?: {
    selectionFor?(agent: Agent): {
      current: { provider: string; model: string; reasoningEffort?: string }
    }
    selectForNextRequest?(
      agent: Agent,
      selection: { provider: string; model: string; reasoningEffort?: string },
    ): void
  }
}

function getSessionController(ctx: Context): SessionControllerLike | undefined {
  return ctx.get('sessionController') as SessionControllerLike | undefined
}

/**
 * 让这个 agent 挂上官方那一条 selection 链 (幂等, session-start 调一次).
 * 0.2.2 起该链内建在 Agent 上 (agent.model), 无链可装; 0.2.0 仍需 sessionController.agents.selectionFor.
 * 两边都拿不到就大声报错 —— 静默降级正是上一版真正失效的原因.
 */
function installOfficialSelection(agent: Agent, ctx: Context): void {
  if (agentModelOf(agent) !== undefined) return
  const agents = getSessionController(ctx)?.agents
  const selectionFor = agents?.selectionFor
  if (agents === undefined || typeof selectionFor !== 'function') {
    ctx.logger.error(
      'dolores: 模型 selection 接口不可达 (agent.model 与 sessionController.agents.selectionFor 都缺失) — 思考档读不到也写不进, 界面改档位不会生效',
    )
    return
  }
  selectionFor.call(agents, agent)
}

/**
 * The selection a fork inherits: the ego's own current one (provider / model / effort),
 * falling back to the deployment default when the ego is not observable yet.
 */
function egoModelSelection(ctx: Context): { provider: string; model: string; reasoningEffort?: string } {
  const fallback = ctx.agentDefaultModel.currentSelection()
  if (doloresEgoSessionId === null) return fallback
  const ego = ctx.agents.get(doloresEgoSessionId)
  if (ego === undefined) return fallback
  const current = readAgentSelection(ctx, ego)
  if (typeof current?.provider !== 'string' || current.provider === '' ||
      typeof current?.model !== 'string' || current.model === '') {
    return fallback
  }
  return current
}

/**
 * ego agent 的模型面装配 — session/start 时对 agent.ctx 做全套注册.
 *
 * identity/persona 段 + ego tools + perStep 锁都挂在 agent 自己的 scope ctx 上 (per-agent),
 * 替代「全局 perStep + setup 里注册」的旧形状. 由 agent/session-start 在 create 和 resume
 * 各触发一次 (fresh ctx), 保证 resume 后仍还原 — 不经过 agent preset (那样 defineTool 解析
 * 不到), 也不依赖 create-only 的 setup.
 */
function apply_ego_agent(agent: Agent, ctx: Context): void {
  const agentCtx = agent.ctx
  // Three kinds share one preset: the ego, a registered emanation, and everything else
  // (bypass — human forks, subagents). Only the emanation record is additional state; the ego
  // stays on its module-level globals, untouched.
  const record = emanationOf(agent.id)
  const kind: 'ego' | 'emanation' | 'bypass' =
    record !== undefined ? 'emanation' : agent.id === doloresEgoSessionId ? 'ego' : 'bypass'
  const instruction = record !== undefined ? record.instruction : doloresInstruction
  // shadow 全局 harness:identity 成 GIS/MOSS 身份.
  agentCtx.effect(() => agentCtx.systemPrompt.section({
    name: 'harness:identity',
    order: agentCtx.systemPrompt.getSectionOrder('HARNESS_IDENTITY'),
    text: HARNESS_IDENTITY_TEXT,
  }), 'dolores-ego-identity.section()')
  // shadow 全局 persona prefix 成 ghost instruction (ego/create 已写入 doloresInstruction;
  // emanation 用自己 create 时的 instruction).
  agentCtx.effect(() => agentCtx.systemPrompt.section({
    name: PERSONA_PREFIX_SECTION,
    order: agentCtx.systemPrompt.getSectionOrder('DEPLOYMENT_PERSONA_PREFIX'),
    text: instruction,
  }), 'dolores-ego-persona.section()')
  // shadow away standard 的 persona suffix (working directory 那句).
  agentCtx.effect(() => agentCtx.systemPrompt.section({
    name: PERSONA_SUFFIX_SECTION,
    order: agentCtx.systemPrompt.getSectionOrder('DEPLOYMENT_PERSONA_SUFFIX'),
    text: '',
  }), 'dolores-ego-persona-suffix.section()')
  // shadow away host 平面的 web-surface (dsh web 不是第一公民); harness:source 保留.
  agentCtx.effect(() => agentCtx.systemPrompt.section({
    name: 'app:web-surface',
    order: agentCtx.systemPrompt.getSectionOrder('WEB_SURFACE'),
    text: '',
  }), 'dolores-ego-web-surface.section()')
  // 思考档: 装官方那一条 selection 链 (幂等). 不自己持有 —— thinking/enter 只往官方写一次.
  installOfficialSelection(agent, ctx)
  // tools 注册到 agent scope (scoped): every kind gets the same menu — the tool definitions
  // are part of the request prefix, so a per-kind variant would break the shared prefix cache.
  // A kind's different semantics travel in its session position, never in the schema.
  for (const tool of egoTools) {
    agentCtx.tools.register(tool)
  }
  // 旁路 tools: 只剥 shell 那几只 (黑名单), 其余按 dsh 默认. agent 一旦不再是主
  // (id ≠ doloresEgoSessionId), 这些调用在 dispatch 前被 guard 拒掉 (guard 经 agent.ctx 注册,
  // 只对该 agent 生效). 主路 agent 不受影响. Emanations are exempt: each owns its own shell and
  // its own Python-side pump, so the same tool names are answered by a different driver.
  agentCtx.tools.guard((exec) => {
    if (exec.agent === undefined) return undefined
    if (exec.agent.id === doloresEgoSessionId) return undefined
    if (emanationOf(exec.agent.id) !== undefined) return undefined
    if (BYPASS_TOOL_DENY.has(exec.name)) {
      return 'This session is a bypass session: the CTML tools belong to the primary ego session and are not mounted here.'
    }
    return undefined
  })
  // perStep 锁 (per-agent): 只有当前 ego 放行 (背压等 thinking/enter), 非主 ego 走旁路分支.
  // 挂在 agent 自己的 ctx 上 — 只拦这个 agent 的 pre-step, 不用全局预设过滤.
  agentCtx.on('agent/pre-step', async ({ agent: stepAgent, turn, signal }, next) => {
    // emanation: its own pending / turn state; no gate, no epoch, no compact, no module globals.
    // The turn is opened by the outer loop (a prompt on this session), not by a human opening a
    // gate — so this branch never waits. Approvals never: an emanation runs without a human at
    // the turn boundary. Re-asserted every step (last-wins log-only) for the same reason as
    // bypass — a UI toggle must not put a human into this loop.
    const record = emanationOf(stepAgent.id)
    if (record !== undefined) {
      stepAgent.session.append('approval/policy', { policy: 'never' })
      record.activeTurn = turn
      if (record.cancelTurn !== null && record.cancelTurn === turn) {
        record.cancelTurn = null
        stepAgent.cancel({ kind: 'hook', reason: 'moss cancel_turn' })
        return { kind: 'reject' }
      }
      const decision = await next()
      if (record.cancelTurn !== null && record.cancelTurn === turn) {
        record.cancelTurn = null
        stepAgent.cancel({ kind: 'hook', reason: 'moss cancel_turn' })
        return { kind: 'reject' }
      }
      if (decision.kind === 'reject') return decision
      if (record.pending.length > 0) {
        const queued = record.pending.splice(0, record.pending.length)
        const prefix = queued.flatMap(frame => frame.messages)
        return { kind: 'enter', messages: [...prefix, ...decision.messages] }
      }
      return decision
    }
    // 旁路分支 (纯身份判定, 不看 gate/token): 非主 ego session.
    if (stepAgent.id !== doloresEgoSessionId) {
      // 降级 (先降级再放行): 只读沙箱 + 审批永不为 ask. 两步都是 last-wins 的 log-only 事件,
      // 每步重申是有意的 —— 人在 UI 里把这个会话改回可写, 或改成 ask, 下一步会被按回去.
      // 不是覆盖他的操作: 这个会话本来就不该写, 也不该把任何人挂在审批上.
      stepAgent.session.append('sandbox/mode', { mode: 'read-only' })
      stepAgent.session.append('approval/policy', { policy: 'never' })
      // 说明只注入一次 (进程内): 进了 surface 就留在历史里, 每步重注只会把同一段话叠很多遍.
      const firstVisit = !bypassInstructed.has(stepAgent.id)
      if (firstVisit) bypassInstructed.add(stepAgent.id)
      const decision = await next()
      if (decision.kind === 'reject') return decision
      if (!firstVisit) return decision
      return { kind: 'enter', messages: [bypassInstruction(), ...decision.messages] }
    }
    // cancel_turn: 本 turn 的某个 tool 结果已带 cancel (moss_wait_next / moss_react / moss_reasoning), 直接 cut.
    // 这个 turn/end (aborted) 就是 MOSS 侧 thinking 退出的信号 — MOSS 自己不主动 cancel.
    activeTurn = turn
    // per-turn 清理: 上一轮残留的早到结果 (没有 execute 会再来取) 丢弃. 本轮结果 turn 一致, 不受影响.
    pruneEarlyResults(turn)
    if (cancelTurn !== null && cancelTurn === turn) {
      cancelTurn = null
      stepAgent.cancel({ kind: 'hook', reason: 'moss cancel_turn' })
      return { kind: 'reject' }
    }
    await thinkingGate.wait(undefined, signal)
    const decision = await next()
    // cancel_turn (after next): 本步内跑完的 tool 可能刚设了 flag —— 正是 moss_wait_next / moss_react
    // 的形状: tool result 本身就是这一轮的结束. 上面的 pre-next 检查只能看到「进入本步前就欠着」
    // 的 flag; 而 tool 在 next() 内返回时设的 flag 不会被消费, 因为 moss_wait_next 之后没有
    // 下一个 pre-step —— turn 卡住, MOSS 侧 wait_actions_done 永不返回, thinking 永不退出.
    // 这里 tool result 已落地, 再查一次.
    if (cancelTurn !== null && cancelTurn === turn) {
      cancelTurn = null
      stepAgent.cancel({ kind: 'hook', reason: 'moss cancel_turn' })
      return { kind: 'reject' }
    }
    if (decision.kind === 'reject') return decision
    // perStep 挂载点: 把 enter 缓冲的 moment (epoch + context) 插到本步历史最前.
    if (pendingMoments.length > 0) {
      const queued = pendingMoments.splice(0, pendingMoments.length)
      const prefix = queued.flatMap(frame => frame.messages)
      return { kind: 'enter', messages: [...prefix, ...decision.messages] }
    }
    return decision
  })
  // request-error 溢出兜底 (主动 compact 之外的最后一手): 模型窗口被冲爆时, 有损压掉当前 turn 之前
  // 的历史并重试一次. 只认 CONTEXT_WINDOW_EXCEEDED; 其它错误 delegate. 不可修 (无节点可压) 时退回原错误.
  // Ego + bypass keep the fallback exactly as before; emanations have no `cachedMemory` to replay.
  if (kind !== 'emanation') {
    agentCtx.on('agent/request-error', async ({ agent: errAgent, failure, signal, turn }, next) => {
      if (failure.code !== CONTEXT_WINDOW_EXCEEDED_CODE || signal.aborted) return next()
      if (compactLossily(errAgent, cachedMemory, turn)) {
        ctx.logger.warn('dolores: context overflow recovered by lossy compact in turn %s', turn)
        return { kind: 'retry' }
      }
      return next()
    })
  }
}

/**
 * agent start 语义: 每个 ego agent 实例启动时装配一次.
 *
 * 载体随 dsh 版本漂移 (调研结论 2026-09-19, 对齐 0.1.5-rc.2):
 * - 0.1.5-rc.2: `agent/session-start` {agent, source}, 同步通知, 抛错无害.
 * - 0.1.6-alpha.2: 该事件被移除, 语义并进 `agent/created` {agent, source, signal},
 *   且 mode 由 emit 变 serial — 监听器抛错会 veto 掉 agent 创建. 追到那一版时这个
 *   handler 必须改成不抛错; 还要判 source 新增的 'clear'/'compact' 是否会新建 agent
 *   实例 (若是, 过滤条件要放开, 否则新实例拿不到 ego tools).
 *
 * 两个载体都挂, 靠 payload 形状区分: 只有带 source 的才承载 start 语义 (0.1.5 的
 * agent/created 只有 {agent}), 天然去重, 不会双跑.
 */
function installEgoAgentStart(ctx: Context, assemble: (agent: Agent) => void): void {
  const dispatch = (payload: unknown): void => {
    if (typeof payload !== 'object' || payload === null) return
    const { agent, source } = payload as { agent?: unknown; source?: unknown }
    if (agent === undefined || typeof source !== 'string') return
    if (source !== 'startup' && source !== 'resume') return
    assemble(agent as Agent)
  }
  ctx.on('agent/session-start', dispatch)
  ctx.on('agent/created', dispatch)
}

export function apply(ctx: Context) {
  // ── 0. deployment default model is configuration, never a session side effect ──
  guardDeploymentDefault(ctx)
  // ── 0. agent preset: 程序化注册 dolores-ego (0.2.0 起替代 .agent-presets/ 目录发现) ──
  // register 同步把定义写入 registry (mount 前可见), 激活异步完成; 失败仅告警不打断 boot.
  ctx.get('agentPresets').register({
    id: DOLORES_EGO_PRESET,
    name: 'Dolores Ego',
    description: '内部使用 — Dolores 主脑会话（非 ego 请勿手动创建）。',
    plugins: DOLORES_EGO_PRESET_PLUGINS,
  }).catch((error: unknown) => {
    ctx.logger.warn('dolores: ego preset register failed: %s', String(error))
  })

  // ── 1. agent start: 每个 ego agent 实例装配一次 ────────────────────────
  // startup 和 resume 都装配, 各自 fresh ctx — 这里调 apply_ego_agent 做 tools +
  // identity/persona + perStep 的全套注册, 替代「全局 perStep + setup 里注册」.
  // 非主 ego session (界面误建 / fork 出的旁路) 也走这里装配, 由 perStep 的旁路分支降级.
  installEgoAgentStart(ctx, agent => {
    if (agent.session.header.agentPreset !== DOLORES_EGO_PRESET) return
    apply_ego_agent(agent, ctx)
  })

  // ── 1. ego agent 创建 (点 1) ──────────────────────────────────────────
  // 入参: instruction (system prompt: baseline + identity + persona).
  //       memory 不在这里 seed —— 它随第一个 epoch 帧到 pre-step, 与 epoch 同序.
  //       ping/pong 预热 (可选): 创建后验证 session 可服务.
  ctx.webServer.register({
    kind: 'exact',
    path: DOLORES_EGO_CREATE,
    handler: async (req: IncomingMessage, res: ServerResponse) => {
      if (req.method !== 'POST') {
        res.writeHead(405, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: 'method not allowed' }))
        return
      }
      try {
        const body = await readJson(req)
        const {
          project_home: projectHome,
          project_name: projectName,
          title: sessionTitle,
          instruction,
          permission,
          ghost_home: ghostHome,
          home_title: homeTitle,
        } = body
        if (typeof projectHome !== 'string' || projectHome === '') {
          throw new Error('project_home must be a non-empty string')
        }
        if (typeof projectName !== 'string' || projectName === '') {
          throw new Error('project_name must be a non-empty string')
        }
        if (typeof sessionTitle !== 'string' || sessionTitle === '') {
          throw new Error('title must be a non-empty string')
        }
        if (typeof instruction !== 'string') {
          throw new Error('instruction must be a string')
        }
        if (typeof permission !== 'string' || permission === '') {
          throw new Error('permission must be a non-empty string')
        }
        // 0. ego 专属 preset 必须已就位 (由 launcher 复制 repo 自持文件). create 挂载它的 id,
        //    否则 UnknownPresetError.
        // 1. ensure workspace over project_home, title = project_name.
        let workspace = await ctx.workspaceRegistry.resolveByPath(projectHome)
        if (workspace === undefined) {
          workspace = await ctx.workspaceRegistry.create(projectHome)
        }
        if (workspace.title !== projectName) {
          await workspace.setTitle(projectName)
        }
        doloresEgoWorkspaceId = workspace.id
        // 1b. ghost home workspace: ghost_home 上的 workspace, 旁路 note/chat session 归组用.
        //     title = home_title (如 "deepseek @ home"). 缺省 (无 home) 时跳过 —— 旁路回落 process.cwd().
        if (typeof ghostHome === 'string' && ghostHome !== '') {
          let homeWorkspace = await ctx.workspaceRegistry.resolveByPath(ghostHome)
          if (homeWorkspace === undefined) {
            homeWorkspace = await ctx.workspaceRegistry.create(ghostHome)
          }
          if (typeof homeTitle === 'string' && homeTitle !== '' && homeWorkspace.title !== homeTitle) {
            await homeWorkspace.setTitle(homeTitle)
          }
          doloresHomeWorkspaceId = homeWorkspace.id
          doloresHomePath = ghostHome
        }
        // persona 文本落到模块级, 供 apply_ego_agent 在 session/start 时注入 persona 段.
        doloresInstruction = instruction
        // 2. create ego session: 专属 preset (standard 的工具面) + overridden identity/persona.
        //    启动**不回放源 session 原文 tail**, 也不 seed memory —— 第一个 epoch 帧按序交付。
        //    dsh 历史协议再变也不碰 (防"升级后 ghost 起不来")。
        const sessionId = randomUUID()
        // agentOptions 必须有: ego agent 由 ctx.agents.create 直接建, 不走 session-controller 的
        // ensureSession (只有那条路会带 agentOptions + 安装官方 selection). 少这两个字段,
        // 启动后的第一次请求直接失败: "agent ... has no provider/model".
        const defaultSelection = ctx.agentDefaultModel.currentSelection()
        const initialSelection = await selectionForNewSession(ctx, body, defaultSelection as ModelSelectionLike)
        const handle = await ctx.agents.create({
          sessionId,
          agentOptions: {
            provider: initialSelection.provider,
            model: initialSelection.model,
            ...(initialSelection.reasoningEffort === undefined
              ? {}
              : { reasoningEffort: ReasoningEffortId(initialSelection.reasoningEffort) }),
          },
          meta: { cwd: projectHome, agentPreset: DOLORES_EGO_PRESET },
          setup: async (agentCtx: Context) => {
            await agentCtx.get('agentPresets').mount(agentCtx, DOLORES_EGO_PRESET)
          },
        })
        doloresEgoSessionId = handle.agent.id
        doloresThinkingToken = randomUUID()
        // 新 session 重开一个 epoch 序列: python 侧 epoch.index 从 1 重数, 而 lastEpochIndex 是模块级
        // 跨 session 遗留 —— 不重置会让新 session 的 epoch 全被当成「迟到」丢掉, 首次压缩后的
        // memory/opening 静默消失. pendingMoments 同理 (旧 session 的残帧不能进新 surface).
        lastEpochIndex = -1
        pendingMoments.length = 0
        // 3. title + sandbox mode + workspace membership (log-only events + account).
        handle.agent.session.append('session/title', { title: sessionTitle, messageSeqs: [], source: { kind: 'user' } })
        handle.agent.session.append('sandbox/mode', { mode: permission })
        await workspace.attachSession(handle.agent.id)
        // 4. memory 不在这里投递: 它随第一个 epoch 帧到达 pre-step, 天然落在 system/message
        //    之后 (protected first surface head), 且会话创建时不再需要一次性的 seed 槽.
        // todo: ping/pong 预热 (可选) — 创建后验证 session 可服务, 失败返回错误.
        res.writeHead(200, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ sessionId: handle.agent.id, thinkingToken: doloresThinkingToken }))
      } catch (error) {
        res.writeHead(400, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: String(error) }))
      }
    },
  })

  // ── 通用 session 观测面: 读任意 live agent 的 instruction / surface (只读, 零副作用) ──

  ctx.webServer.register({
    kind: 'exact',
    path: DOLORES_SESSION_INSTRUCTION,
    handler: async (req: IncomingMessage, res: ServerResponse) => {
      if (req.method !== 'POST') {
        res.writeHead(405, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: 'method not allowed' }))
        return
      }
      try {
        const agent = resolveLiveAgent(ctx, await readJson(req))
        // 现场组装当前指令: 与 request/header.system 同源 (agent-loop 用 renderPrompt(assembly) 生成 system).
        const assembly = await ctx.systemPrompt.assemble({ agent, scope: agent })
        const instruction = renderPrompt(assembly)
        res.writeHead(200, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ instruction }))
      } catch (error) {
        res.writeHead(400, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: String(error) }))
      }
    },
  })

  ctx.webServer.register({
    kind: 'exact',
    path: DOLORES_SESSION_SURFACE,
    handler: async (req: IncomingMessage, res: ServerResponse) => {
      if (req.method !== 'POST') {
        res.writeHead(405, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: 'method not allowed' }))
        return
      }
      try {
        const agent = resolveLiveAgent(ctx, await readJson(req))
        // surface 投影: 只含 user/assistant/tool-result, 模型可见序, 尊重 compact replace.
        const messages = agent.session.deriveMessages()
        res.writeHead(200, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ messages }))
      } catch (error) {
        res.writeHead(400, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: String(error) }))
      }
    },
  })

  // ── 2. thinking/enter (点 2/3/5/6) ────────────────────────────────────
  // 入参 = moment 一条 user message + epoch + effort. handler 阻塞执行完才返回:
  //   1. 执行档结算/下发 — 释放上一轮 pending + 本帧档位写 pending (turn 边界生效).
  //   2. moment 投放 — idle → steer (turn 输入); 非 idle → append (注入已在跑的 turn).
  //   3. openThinking — 释放 pre-step gate (外部唤醒路径的阻塞解除).
  ctx.webServer.register({
    kind: 'exact',
    path: DOLORES_THINKING_ENTER,
    handler: async (req: IncomingMessage, res: ServerResponse) => {
      if (req.method !== 'POST') {
        res.writeHead(405, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: 'method not allowed' }))
        return
      }
      try {
        const body = await readJson(req) as unknown as ThinkingEnterPayload
        if (doloresEgoSessionId === null) {
          throw new Error('no ego session — call ego/create first')
        }
        if (body.thinkingToken !== doloresThinkingToken) {
          throw new Error('invalid thinkingToken — rejected (non-ego caller)')
        }
        const agent = resolveLiveAgent(ctx, { sessionId: doloresEgoSessionId })
        const thinkingSeq = readThinkingSeq(body)
        // ── 模型 + 思考档: 全局唯一的写入口 ─────────────────────────────────────
        // 这一帧带了合法档位或一组 (provider, model) 声明 → 把它们盖到当前 selection 上,
        // 与现状不同才写一次官方 selectForNextRequest (append durable 的 model/selection +
        // 更新 live picked, 下一个进入 prompt assembly 的请求生效).
        // `''` (不表态) / `'none'` (不思考) → 该字段不动.
        // 不用 selectModel RPC: 它会顺手 saveSelection, 也就是 ghost 声明一次就把人类的全局
        // 默认改掉 —— 那条路已在 python 侧删除, 这里也不再引入第二个写口.
        // pending 的释放由官方在 request/header 事件上自己 consume —— 这里不持有任何状态.
        const modelResult = await applyModelSelection(ctx, agent, body)
        if (modelResult.error !== undefined) {
          // A rejected declaration must not break the turn: keep the current session route and
          // let request/header reconcile the optimistic notice on the next successful request.
          ctx.logger.warn('dolores: model declaration ignored for the current turn: %s', modelResult.error)
        }
        // moment 三槽 (python 侧映射): context (背景) + inputs (默认投递槽) + percepts
        // (带 role 的投递槽). 三槽**同等投递**: 槽位只决定模型看到的标签, 不决定这一帧能不能
        // 送达 —— 少读任何一槽都是静默丢弃 (2026-11-16 实测: initial 帧的 percepts 全丢,
        // 因为这一路只读了两槽, 而 push 路读三槽).
        const context = await durableMomentContent(ctx, body.moment?.context ?? [])
        const inputs = await durableMomentContent(ctx, body.moment?.inputs ?? [])
        const percepts = await durableMomentContent(ctx, body.moment?.percepts ?? [])
        // notices (memento commit 提醒等) — 纯文本, 与 moment 同级注入; 只告知不驱动 turn.
        const notices = Array.isArray(body.notices)
          ? body.notices.filter((notice): notice is string => typeof notice === 'string' && notice !== '')
          : []
        // none: 只吸收背景不驱动 turn — epoch/context 缓冲到 perStep 挂载点, 不 openThinking 不
        // steer, 等下一次真实 pre-step 消费. inputs 属 turn 驱动, none 帧不送.
        if (body.effort === 'none') {
          const opening = await resolveEpochFrame(ctx, body)
          const frame = [
            ...buildMomentFrame(
              opening?.position ?? [],
              opening?.memory ?? [],
              opening?.epoch ?? [],
              context,
              notices,
            ),
            ...perceptFrame(percepts),
          ]
          if (frame.length > 0) {
            pendingMoments.push({ messages: frame })
          }
          res.writeHead(200, { 'Content-Type': 'application/json' })
          res.end(JSON.stringify({ thinking: false }))
          return
        }
        // perStep 挂载点: epoch/context 不 inbox inject (claim 在 pre-step 顶部已穿越), 而是缓冲
        // 到 pendingMoments, 由 pre-step 在 next() 后插到本步历史最前 — 本 turn 生效.
        // 必须先 push 再 openThinking — gate 的 resolve 会同步调度 pre-step 续体为 microtask,
        // 若在 openThinking 后又 await, 续体可能在 push 落地前就 fold pendingMoments (丢帧).
        const opening = await resolveEpochFrame(ctx, body)
        const frame = [
          ...buildMomentFrame(
            opening?.position ?? [],
            opening?.memory ?? [],
            opening?.epoch ?? [],
            context,
            notices,
          ),
          ...perceptFrame(percepts),
        ]
        if (frame.length > 0) {
          pendingMoments.push({ messages: frame })
        }
        openThinking(thinkingSeq)
        if (inputs.length > 0) {
          // 正常 enter: steer inputs 驱动 turn. inputs 为空则不起 turn — turn 由真实输入驱动,
          // 不再为「无 percepts」造 'thinking' 占位.
          agent.steer(createUserMessage({
            content: inputs,
            source: { kind: 'user' },
          }))
        } else if (percepts.length > 0 || body.needsObserve === true) {
          // 这一支管两件事, 判据是同一条: 「有东西要看, 但 inputs 槽里没有它」.
          //
          // - percepts 有内容: 它已随 context 缓冲进 pendingMoments (上面), 这里只负责把 turn
          //   叫醒. 不唤醒的话, 一帧只带 percepts 的投递会躺在队列里等下一次真实输入捎带 ——
          //   2026-11-16 实测, 两条 mind 投递正是这样消失的.
          // - observe 续帧 (python 侧 needsObserve): 这一帧是「上一轮的回声要求再看一眼」的自我延续,
          // 不是外部输入 — 它往往没有 percepts, 于是 inputs 为空. 但**它必须自己开一轮**:
          // 早先"inputs 为空不起 turn"的规则本意是不为「无 percepts」造占位, 对自我延续不成立 ——
          // 少了这一支, 续帧只能滞留 pendingMoments 等下一次真实输入捎带, 于是 need_observe 亮着
          // 却不思考, 而那一帧又会在下一轮开头迟到落地 (fetch 的 moment 同样被这条缓冲拖着).
          // 用 steer 而非 inject: inject 只投递不唤醒, 此刻没有在跑的 step, 帧会一直躺着.
          // 空 content 只唤醒、不塞字 —— 回声内容照旧走 pendingMoments 注入. 若塞 "observe
          // continuation: N" 这类字, 会被模型当成用户输入.
          agent.steer(createUserMessage({
            content: [],
            source: { kind: name },
          }))
        }
        res.writeHead(200, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ thinking: true }))
      } catch (error) {
        res.writeHead(400, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: String(error) }))
      }
    },
  })

  // ── 2b. moment/push ──────────────────────────────────────────────────
  // 一轮正在跑时把整帧送进去: 两半都缓冲到 pendingMoments, 由 pre-step 挂载点插到本步历史最前.
  // 走的就是 enter / "协议返回的 moment" 那条投递路, 不用 agent.inject.
  ctx.webServer.register({
    kind: 'exact',
    path: DOLORES_MOMENT_PUSH,
    handler: async (req: IncomingMessage, res: ServerResponse) => {
      if (req.method !== 'POST') {
        res.writeHead(405, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: 'method not allowed' }))
        return
      }
      try {
        const body = await readJson(req) as unknown as { moment?: MomentPayload; thinkingToken?: string }
        if (doloresEgoSessionId === null) {
          throw new Error('no ego session — call ego/create first')
        }
        if (body.thinkingToken !== doloresThinkingToken) {
          throw new Error('invalid thinkingToken — rejected (non-ego caller)')
        }
        const agent = resolveLiveAgent(ctx, { sessionId: doloresEgoSessionId })
        // 一份 moment 两半 (context 背景 + inputs 输入) 一起缓冲, 绝不只投一半.
        if (hasMomentPayload(body.moment)) {
          await queueMomentPayload(ctx, body.moment)
        }
        // pending moment = 解锁信号 (D1=c): agent idle + gate open → 空 steer 开新 turn.
        // moment 本身由 per-step 排空 pendingMoments 消费, steer 不消费 moment.
        if (thinkingGate.isOpen && agent.status === 'idle') {
          agent.steer(createUserMessage({ content: [], source: { kind: name } }))
        }
        res.writeHead(200, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ pushed: true }))
      } catch (error) {
        res.writeHead(400, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: String(error) }))
      }
    },
  })

  // ── 2c. turn-end-probe (settle 2a 探针) ───────────────────────────────
  // push 过的 moment 在 turn 结束前可能没被 pre-step 消费 (final answer 那一轮). MOSS 侧拿到
  // turn/end 后调一次: 若 pendingMoments 非空且 agent idle 且 gate open → 空 steer 开下一 turn.
  // 返回 {steered} 让 MOSS 决定继续还是落进 settle 竞速的 action_done 分支.
  ctx.webServer.register({
    kind: 'exact',
    path: DOLORES_TURN_END_PROBE,
    handler: async (req: IncomingMessage, res: ServerResponse) => {
      if (req.method !== 'POST') {
        res.writeHead(405, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: 'method not allowed' }))
        return
      }
      try {
        const body = await readJson(req) as unknown as { thinkingToken?: string }
        if (doloresEgoSessionId === null) {
          throw new Error('no ego session — call ego/create first')
        }
        if (body.thinkingToken !== doloresThinkingToken) {
          throw new Error('invalid thinkingToken — rejected (non-ego caller)')
        }
        const agent = resolveLiveAgent(ctx, { sessionId: doloresEgoSessionId })
        let steered = false
        if (pendingMoments.length > 0 && thinkingGate.isOpen && agent.status === 'idle') {
          agent.steer(createUserMessage({ content: [], source: { kind: name } }))
          steered = true
        }
        res.writeHead(200, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ steered }))
      } catch (error) {
        res.writeHead(400, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: String(error) }))
      }
    },
  })

  // ── 3. thinking/exit (点 4) ───────────────────────────────────────────
  // 反转 thinking 状态; agent 非 idle 时显式 cancel, 不让 dsh 空跑失速.
  ctx.webServer.register({
    kind: 'exact',
    path: DOLORES_THINKING_EXIT,
    handler: async (req: IncomingMessage, res: ServerResponse) => {
      if (req.method !== 'POST') {
        res.writeHead(405, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: 'method not allowed' }))
        return
      }
      try {
        const body = await readJson(req)
        if (doloresEgoSessionId === null) {
          throw new Error('no ego session — call ego/create first')
        }
        if (body.thinkingToken !== doloresThinkingToken) {
          throw new Error('invalid thinkingToken — rejected (non-ego caller)')
        }
        const agent = resolveLiveAgent(ctx, { sessionId: doloresEgoSessionId })
        const thinkingSeq = readThinkingSeq(body)
        const gateClosed = closeThinking(thinkingSeq)
        ctx.logger.info(
          'dolores: thinking/exit seq=%d gate=%s open=%s',
          thinkingSeq, gateClosed ? 'closed' : 'ignored-not-owner', thinkingGate.isOpen,
        )
        // 先结算 (再 cancel). 这一轮思考已经结束, 仍在等 MOSS 侧回话的 tool 不会再拿到这一轮的
        // moment. 与其等 cancel 的 abort 把它变成 rejected, 不如现在给一个**普通结果** (interrupted),
        // 让模型自己决定下一步. 结算同时登记墓碑, 使 MOSS 侧随后到的 /tool-result 被安静吞掉.
        const settled = settlePendingCallsOnExit()
        if (settled > 0) {
          ctx.logger.info('dolores: settled %d pending tool call(s) on thinking/exit', settled)
        }
        // agent 非 idle → 显式 cancel (MOSS 已宣布 thinking 结束, 不让 dsh 空跑失速).
        if (agent.status !== 'idle') {
          agent.cancel({ kind: 'hook', reason: 'moss thinking/exit' })
        }
        // 不 flush pendingMoments: 债 2 — pending moment 100% 被消费 (除非硬重启), 绝不用 inbox
        // inject 兜底 (inject 不唤醒、可被丢弃). 残余 pending moment 由下一次 turn 的 pre-step 排空.
        res.writeHead(200, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ thinking: false }))
      } catch (error) {
        res.writeHead(400, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: String(error) }))
      }
    },
  })

  // ── tool-result 桥 (approach a): MOSS 侧 /tool-result 按 callId 解锁 pending tool ──
  ctx.webServer.register({
    kind: 'exact',
    path: DOLORES_TOOL_RESULT,
    handler: async (req: IncomingMessage, res: ServerResponse) => {
      if (req.method !== 'POST') {
        res.writeHead(405, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: 'method not allowed' }))
        return
      }
      try {
        const body = await readJson(req)
        const callId = String(body.callId ?? '')
        const pending = pendingCalls.get(callId)
        // Session-addressed: a pending call carries the agent that issued it; an early result
        // carries the sessionId in the payload. The ego stays the default for old callers.
        const bodySessionId = typeof body.sessionId === 'string' && body.sessionId !== '' ? body.sessionId : null
        const agentId = pending?.agentId ?? bodySessionId ?? doloresEgoSessionId
        if (pending === undefined) {
          // 墓碑路径: 该调用已在 thinking/exit 被结算 (模型已收到普通结果), 这次回话是迟到的.
          // 静默吞掉 — 已结算的结果不被改写, 也绝不把"号已注销"变成 400 打穿 MOSS 侧这一轮.
          if (settledCallIds.has(callId)) {
            res.writeHead(200, { 'Content-Type': 'application/json' })
            res.end(JSON.stringify({ ok: true, dropped: 'already settled' }))
            return
          }
          // 早到路径: 号还没注册 (dsh 尚未派发该 tool 的 execute). 不阻塞、不等 — 就地暂存结果
          // (带 MOSS 侧随话带回的 turn), 由 execute 自取. 见 earlyResults 的注释.
          if (hasMomentPayload(body.moment)) {
            const record = emanationOf(agentId)
            if (record !== undefined) {
              await queueEmanationFrame(ctx, record, { moment: body.moment as EmanationInjectPayload['moment'] })
            } else if (doloresEgoSessionId !== null) {
              // moment 仍立即注入 (agent 已存在), 与正常路径"先 inject 后 resolve"同序.
              const agent = resolveLiveAgent(ctx, { sessionId: doloresEgoSessionId })
              // 三槽由 helper 一起投 — 见 injectMomentPayload 契约注释.
              await injectMomentPayload(ctx, agent, body.moment)
            }
          }
          earlyResults.set(callId, {
            result: body.result,
            cancel: body.cancel === true,
            turn: typeof body.turn === 'number' ? body.turn : null,
            at: Date.now(),
          })
          res.writeHead(200, { 'Content-Type': 'application/json' })
          res.end(JSON.stringify({ ok: true, buffered: 'early' }))
          return
        }
        if (agentId === null) {
          throw new Error('no ego session — call ego/create first')
        }
        const record = emanationOf(agentId)
        pendingCalls.delete(callId)
        // moment 注入 (先 inject 后 resolve): 观察到的 moment 进下一个 step 的上下文.
        // context 与 inputs 两半都注 — 见 injectMomentPayload 的契约注释: 两条投递路 (enter /
        // tool-result) 走同一种 moment 数据协议, 少一半就是一次静默丢字.
        if (hasMomentPayload(body.moment)) {
          if (record !== undefined) {
            // durable for an emanation: a cancelled step must not lose the observation.
            await queueEmanationFrame(ctx, record, { moment: body.moment as EmanationInjectPayload['moment'] })
          } else {
            const agent = resolveLiveAgent(ctx, { sessionId: agentId })
            await injectMomentPayload(ctx, agent, body.moment)
          }
        }
        // result = tool 给模型的返回值 (observe 为 "{epoch}-{moment}" 短 id).
        pending.resolve(body.result)
        // cancel flag: 本调用所属那一轮的下一 step 立刻 cut. 只认 captured turn —— 迟到的回话
        // (已被 thinking/exit 结算) 不会误 cancel 下一轮. 见 awaitToolResult 的注释.
        if (body.cancel === true && pending.turn !== null) {
          requestCancel(agentId, pending.turn)
        }
        res.writeHead(200, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ ok: true }))
      } catch (error) {
        res.writeHead(400, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: String(error) }))
      }
    },
  })

  // ── 旁路原语 (单轮) — note / chat / 任何"用某段上下文跑一轮"的调用方 ─────────
  // 入参 {ref, prompt}. 冷读源 session 的 log → 尾部截断成 verbatim seed → 新建一个
  // 身份旁路 agent (只读 + 剥 shell tools) → 跑一轮 → 读最后一条 assistant text → dispose.
  // 不走 subagent (child 结果回流会驱动父 turn = 红线); 不 attach workspace (不污染工作区).
  ctx.webServer.register({
    kind: 'exact',
    path: DOLORES_BYPASS_RUN,
    handler: async (req: IncomingMessage, res: ServerResponse) => {
      if (req.method !== 'POST') {
        res.writeHead(405, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: 'method not allowed' }))
        return
      }
      try {
        const body = await readJson(req)
        const ref = parseSessionRangeRef(body.ref)
        const prompt = typeof body.prompt === 'string' ? body.prompt : ''
        if (prompt === '') throw new Error('prompt must be a non-empty string')
        // 旁路约束参数面 (MOSS 按用途传值): 显式低思考 + 输出上限. 缺省 = 不覆盖 (走 dsh 默认).
        const reasoningEffort = typeof body.reasoning_effort === 'string' && body.reasoning_effort !== ''
          ? body.reasoning_effort
          : undefined
        const maxTokens = typeof body.max_tokens === 'number' && Number.isInteger(body.max_tokens) && body.max_tokens > 0
          ? body.max_tokens
          : undefined
        // seed = 源 session 的逐字节前缀 (seq 0..切点). live 走 snapshotEvents (未 flush 的事件也在),
        // 源已不在本进程 (历史 commit / 上次运行) 时回落持久化层冷读 — 两者契约同为 seq 0 连续.
        const events = await loadSourceEvents(ctx, ref.session_id)
        const seed = seedPrefix(events, ref.end_turn, ref.end_seq)
        const handle = await ctx.agents.create({
          sessionId: randomUUID(),
          seed,
          // 必须复用 ego preset: 旁路 prompt 要与主路逐字节同前缀, 否则 LLM 前缀缓存整条失效.
          // cwd = ghost_home (home workspace 归组); 未设 home workspace 时回落 process.cwd().
          meta: { cwd: doloresHomePath ?? process.cwd(), agentPreset: DOLORES_EGO_PRESET, seedLength: seed.length },
          setup: async (agentCtx: Context) => {
            await agentCtx.get('agentPresets').mount(agentCtx, DOLORES_EGO_PRESET)
            // 显式约束 (不靠 pre-step 身份分支): 单轮请求侧注入 effort + maxTokens.
            if (reasoningEffort !== undefined || maxTokens !== undefined) {
              agentCtx.on('agent/request', async (_payload, next) => {
                const resolved = await next()
                return {
                  ...resolved,
                  ...(reasoningEffort !== undefined ? { reasoningEffort: ReasoningEffortId(reasoningEffort) } : {}),
                  ...(maxTokens !== undefined ? { maxTokens } : {}),
                }
              })
            }
          },
        })
        // 归组进 home workspace (用完 dispose, log 仍留; 旧数据由用户删 ghost_home 目录重建).
        // best-effort: 归组是 UI 语义, cwd 不匹配 / workspace 已删时 note 仍照常产出, 只落不进 home 分组.
        if (doloresHomeWorkspaceId !== null) {
          const homeWorkspace = ctx.workspaceRegistry.get(doloresHomeWorkspaceId)
          if (homeWorkspace !== undefined) {
            await homeWorkspace.attachSession(handle.agent.id).catch((error) => {
              ctx.logger.warn('dolores: bypass attach to home workspace failed: %s', String(error))
            })
          }
        }
        try {
          handle.agent.followup(createUserMessage({
            content: [{ type: 'text', text: prompt }],
            source: { kind: name },
          }))
          await handle.agent.whenIdle()
          const message = lastAssistantText(handle.agent)
          res.writeHead(200, { 'Content-Type': 'application/json' })
          res.end(JSON.stringify({ message }))
        } finally {
          // dispose 必须 (dsh 活 session 无 LRU, 不销毁会泄漏); dispose 不删 log.
          await handle.dispose()
        }
      } catch (error) {
        res.writeHead(400, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: String(error) }))
      }
    },
  })

  // ── read: commit 区间 → 源 log 的原始事件切片 ─────────────────────────────
  // 回原始事件而不是 surface 投影 —— transcript 要 tool/call 这类只在 log 里的记录; 折叠成文本
  // 是 MOSS 侧 render_transcript 的事 (plugin 不解析事件语义). live-or-cold, 与 seed 同一源.
  // select: change the thinking depth of one live emanation for its next request — the
  // non-saving write path (`selectForNextRequest`); the human's global default is untouched.
  ctx.webServer.register({
    kind: 'exact',
    path: DOLORES_EMANATION_SELECT,
    handler: async (req: IncomingMessage, res: ServerResponse) => {
      if (req.method !== 'POST') {
        res.writeHead(405, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: 'method not allowed' }))
        return
      }
      try {
        const body = await readJson(req) as {
          sessionId?: unknown
          thinkingToken?: unknown
          effort?: unknown
          provider?: unknown
          model?: unknown
        }
        const record = requireEmanation(body)
        const agent = ctx.agents.get(record.id)
        if (agent === undefined) throw new Error('no live emanation session to select on')
        const effort = typeof body.effort === 'string' ? body.effort : ''
        const provider = typeof body.provider === 'string' ? body.provider : ''
        const model = typeof body.model === 'string' ? body.model : ''
        const applied = await applyModelSelection(ctx, agent, { effort, provider, model })
        if (applied.error !== undefined) throw new Error(applied.error)
        res.writeHead(200, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ ok: true, changed: applied.applied, selection: applied.selection ?? null }))
      } catch (error) {
        res.writeHead(400, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: String(error) }))
      }
    },
  })

  ctx.webServer.register({
    kind: 'exact',
    path: DOLORES_READ,
    handler: async (req: IncomingMessage, res: ServerResponse) => {
      if (req.method !== 'POST') {
        res.writeHead(405, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: 'method not allowed' }))
        return
      }
      try {
        const body = await readJson(req)
        const ref = parseSessionRangeRef(body.ref)
        const events = await loadSourceEvents(ctx, ref.session_id)
        const slice = sliceRange(events, ref)
        res.writeHead(200, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ events: slice }))
      } catch (error) {
        res.writeHead(400, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: String(error) }))
      }
    },
  })

/** Replace (surface head, cut) with one notice; shared by ego and emanation compact. */
function compactSurface(
  agent: Agent,
  sessionId: SessionId,
  cutTurn: number,
  notice: string,
): number {
  const events = agent.session.snapshotEvents()
  const cut = resolveCut(events, { session_id: sessionId, start_turn: 0, end_turn: cutTurn })
  // surface 头 (system/message) 是 protected head, 不参与折叠: dsh v4 规定 replace 只有在
  // 「移除范围恰好是这一个节点、且替换体也是 system/message」时才允许动它; compact 的替换体是
  // 一条 user/message. 所以折叠范围从头的下一个节点起, 头原地保留.
  const nodes = agent.session.surface.nodes
  const head = nodes[0]
  const shadowed = nodes.filter(seq => seq < cut && seq !== head)
  if (shadowed.length === 0) return 0
  const message = createUserMessage({
    content: [{ type: 'text', text: notice }],
    source: { kind: `${name}:compact` },
  })
  appendReplace(agent.session, shadowed, message)
  return shadowed.length
}

// ── compact: 原地把 (surface 头, cut_turn) 折叠成一条说明, 保留 protected head 与其后原文 tail ─
  // 入参 {notice, cut_turn}. surface 替换内容只有说明; memory 与新的 opening 由下一帧的 epoch
  // 槽交付 (memory 在前, epoch 在后). 由 MOSS 在下一个 run 之前调用 (surface idle), 语义化 cut
  // 由 MOSS 给 (SCS = 倒数第二个 commit 的 end_turn), turn→seq 解析 + replace 形状都留在这里.
  ctx.webServer.register({
    kind: 'exact',
    path: DOLORES_COMPACT,
    handler: async (req: IncomingMessage, res: ServerResponse) => {
      if (req.method !== 'POST') {
        res.writeHead(405, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: 'method not allowed' }))
        return
      }
      try {
        const body = await readJson(req)
        const sessionId = doloresEgoSessionId
        if (sessionId === null) throw new Error('no ego session id (ego/create not run)')
        const agent = ctx.agents.get(sessionId)
        if (agent === undefined) throw new Error('no live ego session to compact')
        const cutTurn = typeof body.cut_turn === 'number' && Number.isInteger(body.cut_turn) && body.cut_turn >= 0
          ? body.cut_turn
          : undefined
        if (cutTurn === undefined) throw new Error('cut_turn must be a non-negative integer')
        const notice = typeof body.notice === 'string' ? body.notice : ''
        if (notice === '') throw new Error('notice must be a non-empty string')
        const replaced = compactSurface(agent, sessionId, cutTurn, notice)
        res.writeHead(200, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ replaced }))
      } catch (error) {
        res.writeHead(400, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: String(error) }))
      }
    },
  })

  // ── emanation: a second session kind in the ego's own dsh ─────────────
  // Forking requires the source session to live in this dsh: a session ref is only meaningful
  // in the store that owns it, so an emanation cannot live in a separate dsh and still fork the
  // ego. These routes are session-addressed; the ego's routes and globals are untouched.

  // create: optional `source` is a SessionRangeRef — the same seed path the bypass run uses,
  // which keeps the prompt prefix byte-identical to the source for prefix caching.
  ctx.webServer.register({
    kind: 'exact',
    path: DOLORES_EMANATION_CREATE,
    handler: async (req: IncomingMessage, res: ServerResponse) => {
      if (req.method !== 'POST') {
        res.writeHead(405, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: 'method not allowed' }))
        return
      }
      try {
        const body = await readJson(req)
        const projectHome = body.project_home
        const projectName = body.project_name
        const title = body.title
        const instruction = body.instruction
        const permission = body.permission
        if (typeof projectHome !== 'string' || projectHome === '') throw new Error('project_home must be a non-empty string')
        if (typeof projectName !== 'string' || projectName === '') throw new Error('project_name must be a non-empty string')
        if (typeof title !== 'string' || title === '') throw new Error('title must be a non-empty string')
        if (typeof instruction !== 'string') throw new Error('instruction must be a string')
        if (typeof permission !== 'string' || permission === '') throw new Error('permission must be a non-empty string')
        // `workspace` is the optional dsh workspace to attach this session to (a path). Absent
        // means the session stays ungrouped; no workspace record is created for `project_home`.
        const attachWorkspace = typeof body.workspace === 'string' && body.workspace !== '' ? body.workspace : null
        // One create, one session. A run never re-enters a previous session: its identity is
        // this run's, and a loop that ended has no identity left to hand over. Continuity lives
        // in the line (the fork seed below), not in the dsh session's lifetime.
        const sessionId = randomUUID()
        const token = randomUUID()
        const record: EmanationRecord = {
          id: sessionId,
          token,
          instruction,
          pending: [],
          activeTurn: null,
          cancelTurn: null,
          epochIndex: null,
          handle: null,
        }
        // Register before create: session-start fires inside create, and the assembly reads the
        // record (instruction + kind dispatch). On failure the record must not survive.
        emanationRecords.set(sessionId, record)
        try {
          let seed: SessionEvent[] | undefined
          let inheritedEventCount: number | undefined
          let parentSession: string | undefined
          if (body.source !== undefined && body.source !== null) {
            const ref = parseSessionRangeRef(body.source)
            // The anchor is a real event seq (a turn/end or step/end). dsh's own fork
            // semantics: an exact verbatim prefix, an inherited marker, and forked closers
            // for an open tail. `seedPrefix` is for the one-shot bypass (prefix caching);
            // a long-lived child needs the fork shape, not a trailing swallow.
            const events = await loadSourceEvents(ctx, ref.session_id)
            let boundary = ref.end_seq
            if (boundary === undefined) {
              // A legacy caller names a turn instead of a seq; resolve its last turn/end.
              for (let i = events.length - 1; i >= 0; i -= 1) {
                const event = events[i]
                if (event.type === 'turn/end' && (event.data as { turn?: number }).turn === ref.end_turn) {
                  boundary = event.seq
                  break
                }
              }
            }
            if (boundary === undefined || events[boundary] === undefined) {
              throw new Error(
                `emanation fork needs a valid anchor (end_seq or a turn/end for turn ${ref.end_turn})`,
              )
            }
            seed = buildForkSeed(events, boundary)
            inheritedEventCount = boundary + 1
            parentSession = ref.session_id
          }
          // No workspace record is created for `project_home`: grouping is a separate opt-in via
          // `workspace` below, so a per-run cwd (an explorer desk) does not grow the dsh panel.
          // A fork inherits the ego's current selection (provider / model / effort); the payload
          // may pin another provider/model for this session. When a model is overridden without
          // an effort, the target model's own capability/default decides, never the old effort.
          const inherited = egoModelSelection(ctx) as ModelSelectionLike
          const initialSelection = await selectionForNewSession(ctx, body, inherited)
          const handle = await ctx.agents.create({
            sessionId,
            ...(seed === undefined ? {} : { seed, inheritedEventCount }),
            agentOptions: {
              provider: initialSelection.provider,
              model: initialSelection.model,
              ...(initialSelection.reasoningEffort === undefined
                ? {}
                : { reasoningEffort: ReasoningEffortId(initialSelection.reasoningEffort) }),
            },
            meta: {
              cwd: projectHome,
              agentPreset: DOLORES_EGO_PRESET,
              ...(seed === undefined ? {} : { isSeeded: true }),
              ...(parentSession === undefined ? {} : { parentSession }),
            },
            setup: async (agentCtx: Context) => {
              await agentCtx.get('agentPresets').mount(agentCtx, DOLORES_EGO_PRESET)
            },
          })
          record.handle = handle
          // A fork seed carries the parent session's request/header, which DSH's official
          // selection chain treats as the current selection and would use to shadow the pin
          // passed in agentOptions. Write the resolved selection through the official write
          // path so the first request agrees with what this creation asked for.
          try {
            reconcileSessionSelection(ctx, handle.agent, initialSelection)
          } catch (error) {
            ctx.logger.warn('dolores: emanation selection reconcile failed: %s', String(error))
          }
          // A fork inherits the conversation, not the parent's pending work. Any queued input
          // copied with the prefix would otherwise sit in the child's inbox forever: nothing
          // in a fresh emanation claims it before its first step.
          try {
            handle.agent.inbox.clear()
          } catch (error) {
            ctx.logger.warn('dolores: emanation inbox clear failed: %s', String(error))
          }
          handle.agent.session.append('session/title', { title, messageSeqs: [], source: { kind: 'user' } })
          // Every emanation runs unconfined (`danger-full-access`): the OS boundary is the host
          // supervisor's sandbox and a nested Seatbelt cannot start, so dsh's own sandbox would
          // only break its tools. The assigned workspace is a session-position convention.
          handle.agent.session.append('sandbox/mode', { mode: permission })
          // Structural, not a UI default: an emanation has no human at the turn boundary.
          handle.agent.session.append('approval/policy', { policy: 'never' })
          if (attachWorkspace !== null) {
            try {
              // Create returns the existing workspace for a known directory; dsh validates that
              // the session's cwd equals the workspace path (attach fails loudly otherwise).
              const workspace = await ctx.workspaceRegistry.create(attachWorkspace)
              await workspace.attachSession(handle.agent.id)
            } catch (error) {
              ctx.logger.warn('dolores: emanation attach workspace failed: %s', String(error))
            }
          }
          res.writeHead(200, { 'Content-Type': 'application/json' })
          res.end(JSON.stringify({ sessionId: handle.agent.id, thinkingToken: token }))
        } catch (error) {
          emanationRecords.delete(sessionId)
          throw error
        }
      } catch (error) {
        res.writeHead(400, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: String(error) }))
      }
    },
  })

  // inject: queue one frame at the emanation's pre-step. No gate, no turn — the outer loop sends
  // the input that opens the turn; this only makes sure the frame is mounted ahead of it.
  // All three moment slots are read: a path that drops one is a silent delivery loss (the ego's
  // enter carries the same invariant, see buildMomentFrame / perceptFrame).
  ctx.webServer.register({
    kind: 'exact',
    path: DOLORES_EMANATION_INJECT,
    handler: async (req: IncomingMessage, res: ServerResponse) => {
      if (req.method !== 'POST') {
        res.writeHead(405, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: 'method not allowed' }))
        return
      }
      try {
        const body = await readJson(req) as unknown as EmanationInjectPayload
        const record = requireEmanation(body)
        await queueEmanationFrame(ctx, record, body)
        res.writeHead(200, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ received: true }))
      } catch (error) {
        res.writeHead(400, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: String(error) }))
      }
    },
  })

  // close: revoke the identity — the enter/exit bracket's exit half, and nothing more. The
  // record is a runtime artifact; with it gone the session runs as bypass (read-only, stamped).
  // Idempotent: an already-revoked id is not an error, because archive may have dropped it.
  ctx.webServer.register({
    kind: 'exact',
    path: DOLORES_EMANATION_CLOSE,
    handler: async (req: IncomingMessage, res: ServerResponse) => {
      if (req.method !== 'POST') {
        res.writeHead(405, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: 'method not allowed' }))
        return
      }
      try {
        const body = await readJson(req) as unknown as EmanationInjectPayload
        const record = emanationOf(typeof body.sessionId === 'string' ? body.sessionId : null)
        // Revoke the identity, nothing else. The session keeps running; with no record it is no
        // longer an emanation, and its next step takes the bypass branch (read-only, stamped).
        // Tearing it down is `archive`'s job, and whether to do that is the caller's business.
        if (record !== undefined) emanationRecords.delete(record.id)
        res.writeHead(200, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ closed: true }))
      } catch (error) {
        res.writeHead(400, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: String(error) }))
      }
    },
  })

  // archive: the mechanical put-away. Hide the session from the workspace and release its live
  // handle — the workspace keeps its membership (archive is a display set) and the log stays
  // readable by coordinate. The plugin record is dropped with the same act. Whether a run ends
  // into an archive is not decided here: the caller asks, and this route only does.
  ctx.webServer.register({
    kind: 'exact',
    path: DOLORES_EMANATION_ARCHIVE,
    handler: async (req: IncomingMessage, res: ServerResponse) => {
      if (req.method !== 'POST') {
        res.writeHead(405, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: 'method not allowed' }))
        return
      }
      try {
        const body = await readJson(req) as unknown as EmanationInjectPayload
        const record = requireEmanation(body)
        try {
          await ctx.workspaceRegistry.archiveSession(record.id, { stopActivity: true })
        } catch (error) {
          // An already-archived id, or a registry that never knew it, is not a failure of the
          // act the caller asked for; log and continue to the disposal.
          ctx.logger.warn('dolores: emanation archive %s did not land: %s', record.id, String(error))
        }
        try {
          if (record.handle !== null) await record.handle.dispose()
        } finally {
          emanationRecords.delete(record.id)
        }
        res.writeHead(200, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ archived: true }))
      } catch (error) {
        res.writeHead(400, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: String(error) }))
      }
    },
  })

  // compact: session-addressed surface replacement for one emanation; the cut policy stays in
  // Python (the loop decides when and where), this route only performs the replace.
  ctx.webServer.register({
    kind: 'exact',
    path: DOLORES_EMANATION_COMPACT,
    handler: async (req: IncomingMessage, res: ServerResponse) => {
      if (req.method !== 'POST') {
        res.writeHead(405, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: 'method not allowed' }))
        return
      }
      try {
        const body = await readJson(req) as unknown as EmanationInjectPayload & {
          cut_turn?: unknown
          notice?: unknown
        }
        const record = requireEmanation(body)
        const agent = ctx.agents.get(record.id)
        if (agent === undefined) throw new Error('no live emanation session to compact')
        const cutTurn = typeof body.cut_turn === 'number' && Number.isInteger(body.cut_turn) && body.cut_turn >= 0
          ? body.cut_turn
          : undefined
        if (cutTurn === undefined) throw new Error('cut_turn must be a non-negative integer')
        const notice = typeof body.notice === 'string' ? body.notice : ''
        if (notice === '') throw new Error('notice must be a non-empty string')
        const replaced = compactSurface(agent, record.id, cutTurn, notice)
        res.writeHead(200, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ replaced }))
      } catch (error) {
        res.writeHead(400, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ error: String(error) }))
      }
    },
  })
}

/**
 * seedPrefix — ref → verbatim seed (源 log 的 seq 前缀). 镜像 apiproxy 的 fork cut:
 * 切在 end_seq (缺省时按 end_turn 反查 turn/end), 再向后吞 trailing standalone
 * (session/title / injection 等) 到下一个 turn/start. 切在 turn/end 天然 balanced.
 *
 * 区间是半开的 ``(start_turn, end_turn]``: ``end_turn`` **含端**进 seed, 它之后的原文归下一个区间 ——
 * 所以尾巴从 turn ``end_turn + 1`` 的 ``turn/start`` 起, 那个 +1 是区间定义, 不是读取侧的推测.
 */
function seedPrefix(
  events: readonly SessionEvent[],
  endTurn: number,
  endSeq: number | undefined,
): SessionEvent[] {
  let cut = -1
  if (endSeq !== undefined) {
    cut = events.findIndex(event => event.seq === endSeq)
    if (cut < 0) throw new Error(`end_seq ${endSeq} out of log range`)
  } else {
    for (let i = 0; i < events.length; i++) {
      const event = events[i]
      if (event.type === 'turn/end' && (event.data as { turn?: number }).turn === endTurn) cut = i
    }
    if (cut < 0) throw new Error(`no turn/end for turn ${endTurn}`)
  }
  let end = cut
  for (let i = cut + 1; i < events.length; i++) {
    if (events[i].type === 'turn/start') break
    // 未被消费的输入不属于过去: 它在 turn/end 之后、turn/start 之前落盘, 但源 session
    // 还没回答它. 吞进 seed 会让副本一开场就回答一句"别人还没回答的话" (D26 实测:
    // 副本把人的上一句话记成了自己的第一个 step). 切在最后一条 turn/end 是诚实边界.
    if (events[i].type === 'user/message') break
    end = i
  }
  return events.slice(0, end + 1)
}

/** 持久化读句柄的最小结构面 (不 import dsh-session-persistence, 保持包依赖面不变). */
type SessionReadHandle = {
  read(offset?: number, length?: number): Promise<{ events: readonly SessionEvent[] }>
  close(): Promise<void>
}

/**
 * 源 session 的完整事件 log — live 优先, 源已不在本进程时回落持久化层冷读.
 *
 * 冷读 (ctx.sessionPersistence) 对任何**已落盘**的 session 恒成立, 与是否 live 无关 ——
 * 它让重启后的 note 补漏 (源 session 已死) 也能成立. live 优先的理由: 运行中的 session
 * 尾部事件可能尚未落盘, 冷读会读到被截断的前缀, 而 seed 必须覆盖到切点.
 */
async function loadSourceEvents(ctx: Context, sourceId: string): Promise<readonly SessionEvent[]> {
  const live = ctx.agents.get(sourceId)
  if (live !== undefined) return live.session.snapshotEvents()
  const persistence = ctx.get('sessionPersistence') as
    | { open(id: string, access: 'read'): Promise<SessionReadHandle> }
    | undefined
  if (persistence === undefined) {
    throw new Error(`no live session for ${sourceId}, and sessionPersistence service is unavailable`)
  }
  const handle = await persistence.open(sourceId, 'read')
  try {
    return (await handle.read()).events
  } finally {
    await handle.close()
  }
}

/**
 * memento commit 的坐标 (``DshSessionRef`` 的 wire 形): 源 session + 半开 turn 区间 ``(start, end]``.
 *
 * 只有 ``end_seq`` 有 wire 意义: 它把切点钉在一条确切的 log 位置上, 由 ``resolveCut`` /
 * ``seedPrefix`` 优先采用. ``start_turn`` 是区间左端 (开区间), ``sliceRange`` 读它.
 * (``start_seq`` 曾经在类型里, 但没有一个读取点 —— 已摘掉, 别再把它加回来除非先有消费者.)
 */
type SessionRangeRef = {
  session_id: string
  start_turn: number
  end_turn: number
  end_seq?: number
}

/** 解析 body.ref; 形状不对直接抛 (路由是外部入口, 不静默吞). */
function parseSessionRangeRef(raw: unknown): SessionRangeRef {
  const record = (raw ?? {}) as Record<string, unknown>
  const sessionId = record['session_id']
  const startTurn = record['start_turn']
  const endTurn = record['end_turn']
  if (typeof sessionId !== 'string' || sessionId === '') throw new Error('ref.session_id must be a non-empty string')
  if (!isTurn(startTurn)) throw new Error('ref.start_turn must be a non-negative integer')
  if (!isTurn(endTurn)) throw new Error('ref.end_turn must be a non-negative integer')
  const endSeq = asSeq(record['end_seq'])
  return {
    session_id: sessionId,
    start_turn: startTurn,
    end_turn: endTurn,
    ...(endSeq === undefined ? {} : { end_seq: endSeq }),
  }
}

function isTurn(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0
}

function asSeq(value: unknown): number | undefined {
  return isTurn(value) ? value : undefined
}

/**
 * ref 的 turn 区间 → 源 log 的原始事件切片. 区间是半开的 ``(start_turn, end_turn]``.
 *
 * 左端取**第一个 turn 严格大于 start_turn 的 turn/start** —— turn ``start_turn`` 归上一个 commit
 * (它就是上一个的 ``end_turn``), 本区间不重复覆盖; 首个 commit 的 ``start_turn`` 是 0, dsh 的 turn 从
 * 1 起, 严格取第一个 > 0 的 turn 自然就是 turn 1, 不需要任何退让.
 * 右端取 ``end_turn`` 的 ``turn/end``, **含端**且必须存在 (它就是 commit 的边界).
 */
function sliceRange(events: readonly SessionEvent[], ref: SessionRangeRef): SessionEvent[] {
  const start = events.findIndex(event => event.type === 'turn/start' && turnOf(event) > ref.start_turn)
  const end = events.findLastIndex(event => event.type === 'turn/end' && turnOf(event) === ref.end_turn)
  if (start < 0) throw new Error(`no turn/start after turn ${ref.start_turn}`)
  if (end < 0) throw new Error(`no turn/end for turn ${ref.end_turn}`)
  if (end < start) throw new Error(`turn range (${ref.start_turn}, ${ref.end_turn}] is empty`)
  return events.slice(start, end + 1)
}

function turnOf(event: SessionEvent): number {
  return (event.data as { turn?: number }).turn ?? -1
}

/**
 * ref → 切点 seq, 镜像官方 fork 的 cut (`dsh-api-session-controller` 的 session/fork):
 * 先校正到 end_turn 的 `turn/end`, 再向后吞掉非 `turn/start` 的杂事件, 使切点落在 turn 边界上.
 *
 * 区间是半开的 ``(start_turn, end_turn]``: 被切的这一轮 (``end_turn``) **含端进摘要**, 原文尾巴从
 * 下一个 ``turn/start`` 起 —— 归属清晰, 与相邻区间不重叠.
 */
function resolveCut(events: readonly SessionEvent[], ref: SessionRangeRef): number {
  let boundary = -1
  if (ref.end_seq !== undefined) {
    boundary = events.findIndex(event => event.seq === ref.end_seq)
    if (boundary < 0) throw new Error(`ref.end_seq ${ref.end_seq} out of log range`)
  } else {
    for (let i = 0; i < events.length; i++) {
      const event = events[i]
      if (event.type === 'turn/end' && (event.data as { turn?: number }).turn === ref.end_turn) boundary = i
    }
    if (boundary < 0) throw new Error(`no turn/end for turn ${ref.end_turn}`)
  }
  let cut = boundary + 1
  while (cut < events.length && events[cut].type !== 'turn/start') cut += 1
  return cut
}

/** 最后一条非空 assistant text (镜像 python _final_response: assistant/message 的 text 块). */
function lastAssistantText(agent: Agent): string {
  const events = agent.session.snapshotEvents()
  for (let i = events.length - 1; i >= 0; i--) {
    const event = events[i]
    if (event.type !== 'assistant/message') continue
    const content = (event.data as { message?: { content?: Array<{ type?: string; text?: string }> } })
      ?.message?.content ?? []
    const text = content.filter(block => block.type === 'text').map(block => block.text ?? '').join('')
    if (text !== '') return text
  }
  return ''
}

/** moment contents (wire PromptContentPart) → durable ContentBlock[], admit base64 image 成 ref. */
async function durableMomentContent(ctx: Context, contents: readonly MomentContentPart[]): Promise<ContentBlock[]> {
  if (contents.every(part => part.type === 'text')) {
    return contents.map(part => ({ type: 'text', text: part.text }))
  }
  const images = contents.filter((part): part is Extract<MomentContentPart, { type: 'image' }> => part.type === 'image')
  const refs = await admitEncodedImages(ctx.attachments, images.map(({ mediaType, data }) => ({
    mediaType: mediaType as ImageMediaType,
    data,
  })))
  let next = 0
  return contents.map(part => part.type === 'text'
    ? { type: 'text', text: part.text }
    : { type: 'image', attachment: refs[next++] as ImageAttachmentRef })
}

/**
 * 一次投递的 moment 载荷 — **两条投递路共用同一种数据协议**: `thinking/enter` 与 `tool-result`.
 *
 * 为什么必须同一种: MOSS 侧 `observe()` 产出的 moment 已经把挂起的 percepts **抽干**放进自己
 * 的 inputs 里 —— 消费与投递是分开的两个动作. 所以任何一条投递路只要结构上不带 inputs, 就会
 * 把那一帧已经消费掉的文字直接蒸发 (曾发生: verdict=buffered 的语音被思考中途一次
 * moss_interpret 的观察接走, 而那条路只送 context, 人的话再没出现过).
 *
 * 不变式: **没有任何一条投递路可以丢掉 inputs.** 这里是插件侧的守卫 —— MOSS 送什么注什么,
 * 但"少了一半"要先被认出来, 而不是安静地注一条只有背景的消息.
 */
interface MomentPayload {
  context: MomentContentPart[]
  inputs: MomentContentPart[]
  /** Role-classified deliveries (tool callbacks, other contexts' answers, node inboxes). */
  percepts?: MomentContentPart[]
  moment_id?: string
}

/** 载荷形状判定 — 缺省 / 空载荷 (没有 context 也没有 inputs) 视为"无 moment". */
function hasMomentPayload(moment: unknown): boolean {
  if (moment === null || typeof moment !== 'object' || Array.isArray(moment)) return false
  const { context, inputs, percepts } = moment as { context?: unknown; inputs?: unknown; percepts?: unknown }
  return (Array.isArray(context) && context.length > 0)
    || (Array.isArray(inputs) && inputs.length > 0)
    || (Array.isArray(percepts) && percepts.length > 0)
}

/** 注入一次投递的 moment: context / inputs / percepts 各成一条消息, 有哪槽注哪槽, 绝不漏槽. */
async function injectMomentPayload(ctx: Context, agent: Agent, moment: unknown): Promise<void> {
  const { context, inputs, percepts } = moment as MomentPayload
  const contextBlocks = Array.isArray(context) ? await durableMomentContent(ctx, context) : []
  if (contextBlocks.length > 0) {
    agent.inject(createUserMessage({
      content: contextBlocks,
      source: { kind: `${name}:moment` },
    }))
  }
  const inputBlocks = Array.isArray(inputs) ? await durableMomentContent(ctx, inputs) : []
  if (inputBlocks.length > 0) {
    agent.inject(createUserMessage({
      content: inputBlocks,
      source: { kind: `${name}:inputs` },
    }))
  }
  const perceptBlocks = Array.isArray(percepts) ? await durableMomentContent(ctx, percepts) : []
  for (const message of perceptFrame(perceptBlocks)) {
    agent.inject(message)
  }
}

/**
 * 缓冲一次推送的 moment —— 与 enter 同一条投递路: 两半各自成帧塞进 pendingMoments,
 * 由 pre-step 挂载点插到本步历史最前.
 *
 * 为什么不用 injectMomentPayload: ``Agent.inject`` 的契约写着 "Cancellation or disposal may
 * discard pending context" —— 它是**门口暂存**, 一轮被抢断, 挂在门口的字随 inbox 一起消失.
 * 2026-10-18 D18 实测: 四句话 17:14:21–28 全部 inject 成功, 17:14:41 那一轮被 abort,
 * inbox 记 ``removedCount=9, outcome=canceled`` —— 投了, 一句没读, 字没了.
 * pendingMoments 是插件自己的队列, pre-step 消费前一直在; 就算这一轮死掉, 下一轮的
 * pre-step 照样把它插进历史, 绝不丢.
 */
async function queueMomentPayload(ctx: Context, moment: unknown): Promise<void> {
  const { context, inputs, percepts } = moment as MomentPayload
  const messages: UserMessage[] = []
  const contextBlocks = Array.isArray(context) ? await durableMomentContent(ctx, context) : []
  if (contextBlocks.length > 0) {
    messages.push(createUserMessage({
      content: contextBlocks,
      source: { kind: `${name}:moment` },
    }))
  }
  const inputBlocks = Array.isArray(inputs) ? await durableMomentContent(ctx, inputs) : []
  if (inputBlocks.length > 0) {
    messages.push(createUserMessage({
      content: inputBlocks,
      source: { kind: `${name}:inputs` },
    }))
  }
  const perceptBlocks = Array.isArray(percepts) ? await durableMomentContent(ctx, percepts) : []
  messages.push(...perceptFrame(perceptBlocks))
  if (messages.length > 0) {
    pendingMoments.push({ messages })
  }
}

/**
 * Enter 缓冲 — 组装 moment 帧消息 (按注入顺序): session-position 在最前, memory 次之,
 * epoch <容器> 再后, context <容器> 坐落其上, notices 在 epoch 之后.
 * 只做组装, 不 inbox inject; 由 pre-step 挂载点插到本步历史最前.
 *
 * 决策 (dsh 0.2.0 跟踪): moment 保持 user/message, 不用 developer/message. 依据:
 * 1. 图两个都支持 — ContentBlockMap 含 image, user 与 developer 的 content 都是 ContentBlock[],
 *    moment 的图已由 durableMomentContent → admitEncodedImages 落成 image 块, 不需要 developer 承载.
 * 2. 头规则不碰 moment — 0.2.0 只要求 system/message 是 surface 头 (protectedHead); moment 是头之后
 *    per-step 注入的 user/message, 不触发该规则.
 * 3. 注入通道是 user 专属 — Agent.inject / Agent.steer (runtime-types.ts:231/241) 只收 UserMessage,
 *    底层写 user/message 事件; 改用 developer/message 需绕过它们直写 session.append('developer/message'),
 *    丢掉 inject/steer 的驱动/背压语义, 还得重摸 perStep 时序 — 纯语义洁癖、无功能收益.
 * 若将来想要"注入上下文 ≠ 用户回合"的语义区隔, 作为独立改动动注入通道, 不在这里混入.
 */
function buildMomentFrame(
  position: ContentBlock[],
  memory: ContentBlock[],
  epoch: ContentBlock[],
  context: ContentBlock[],
  notices: string[] = [],
): UserMessage[] {
  const messages: UserMessage[] = []
  // session-position 在最前, memory 次之, epoch 再后 —— 顺序是 python 侧的交付契约, 不是展示偏好.
  if (position.length > 0) {
    messages.push(createUserMessage({
      content: position,
      source: { kind: `${name}:position` },
    }))
  }
  if (memory.length > 0) {
    messages.push(createUserMessage({
      content: memory,
      source: { kind: `${name}:memory` },
    }))
  }
  if (epoch.length > 0) {
    messages.push(createUserMessage({
      content: epoch,
      source: { kind: `${name}:epoch` },
    }))
  }
  // notices (memento commit 提醒) — 纯文本, 与 moment 同级注入, 只告知不驱动 turn.
  if (notices.length > 0) {
    messages.push(createUserMessage({
      content: notices.map(text => ({ type: 'text' as const, text })),
      source: { kind: `${name}:notice` },
    }))
  }
  if (context.length > 0) {
    messages.push(createUserMessage({
      content: context,
      source: { kind: `${name}:moment` },
    }))
  }
  return messages
}

/**
 * percepts 槽 → 消息 — 三条投递路共用这一处.
 *
 * 判据: 槽位只换标签, 不换命运. 同一帧的 context / inputs / percepts 里, 任何一个槽有内容,
 * 就必须有一条对应消息送达; 路与路之间的差别只允许是"投进哪个队列", 不允许是"读不读这个槽".
 * 2026-11-16 的丢帧就是这条判据被打破: enter 路读两槽、push 路读三槽, 于是同一种投递
 * (role='mind') 只因仲裁结局不同 (initial vs queued) 就一半能到、一半静默消失.
 */
function perceptFrame(percepts: ContentBlock[]): UserMessage[] {
  if (percepts.length === 0) return []
  return [createUserMessage({
    content: percepts,
    source: { kind: `${name}:percepts` },
  })]
}

/** Exit 兜底 — 本交易残余缓冲帧直接投进 inbox (next-step), 由下一次 pre-step 认领, 绝不丢. */
function flushPendingMoments(agent: Agent): void {
  if (pendingMoments.length === 0) return
  // splice 原地排空并返回帧 — pendingMoments 是 const, 不能重绑 (会抛 "Assignment to constant variable").
  const queued = pendingMoments.splice(0, pendingMoments.length)
  for (const frame of queued) {
    for (const message of frame.messages) {
      agent.inject(message)
    }
  }
}

// ── helper: 旁路 instruction ───────────────────────────────────────────

/** 旁路 instruction — 该会话的第一条 user/message, 只注入一次 (见 bypassInstructed). */
function bypassInstruction(): UserMessage {
  return createUserMessage({
    content: [{ type: 'text', text: BYPASS_INSTRUCTION }],
    source: { kind: name },
  })
}

/**
 * appendReplace — 原地用一条 user/message replace 掉 shadowed 序列上的 surface 节点.
 *
 * replace 字段名跨版本漂移 (0.1.5-rc.1 要 ``{op,startSeq,endSeq}``, 0.1.5-rc.2 用 ``{op,start,end}``)；
 * ``session.append`` 在 shape 不符时**同步抛** (push 前校验, 不留半写), 于是退回另一种形状即可 ——
 * 不查版本号, 机制自适应 (唯一合法的 replace 节点是 user/message, 见 compact 的调用方)。
 */
function appendReplace(session: Session, shadowed: readonly number[], message: UserMessage): void {
  const first = shadowed[0]
  const last = shadowed[shadowed.length - 1]
  const sourceSeqs = [...shadowed]
  const tryAppend = (surfaceOp: unknown): void => {
    session.append('user/message', message, { surfaceOp, sourceEventSeqs: sourceSeqs } as never)
  }
  try {
    tryAppend({ op: 'replace', start: first, end: last })
  } catch (error) {
    tryAppend({ op: 'replace', startSeq: first, endSeq: last })
  }
}

/**
 * compactLossily — request-error 溢出兜底的模型无关有损压缩.
 *
 * 把「当前 turn 之前、surface 头之后」的节点整体替换成一条 user/message, 内容 = 缓存的
 * memory 文本块 + 一条「上下文被压缩」的说明. 保留当前 turn 的输入 (它的 seq >= 当前
 * ``turn/start``)。模型无关, 零 LLM 调用 —— 溢出路径上不该再发一次请求。
 *
 * surface 头 (system/message) 不折叠 —— 它是 dsh v4 的 protected head, 被 replace 覆盖会直接
 * 违反不变式 (surface replacement cannot shadow the protected system head).
 *
 * self-bounding: 返回 false 表示没有可遮蔽的节点 (表面已经只剩当前 turn), 调用方据此放弃重试、
 * 退回原错误 —— 避免无限重试。首次溢出时 log 顺序 == surface 顺序 (尚未发生过 replace), 故按 seq
 * 过滤是精确的; 后续再溢出只会是「memory + 单 turn 仍超限」这种不可修场景, shadowed 为空, 自然收束。
 */
function compactLossily(agent: Agent, memory: readonly string[], turn: number): boolean {
  const session = agent.session
  let turnStartSeq: number | undefined
  for (const event of session.snapshotEvents()) {
    if (event.type === 'turn/start' && (event.data as { turn?: number }).turn === turn) {
      turnStartSeq = event.seq
      break
    }
  }
  if (turnStartSeq === undefined) return false
  const shadowed = session.surface.nodes.filter(seq => seq < turnStartSeq && seq !== session.surface.nodes[0])
  if (shadowed.length === 0) return false
  const marker = 'Context exceeded the model window and was compacted: the memory view above is the compressed history; the recent turn below is live.'
  const message = createUserMessage({
    content: [...memory.map(text => ({ type: 'text', text } as const)), { type: 'text', text: marker } as const],
    source: { kind: `${name}:compact-overflow` },
  })
  try {
    appendReplace(session, shadowed, message)
  } catch (error) {
    return false
  }
  return true
}

function resolveLiveAgent(ctx: Context, body: Record<string, unknown>) {
  const sessionId = body.sessionId
  if (typeof sessionId !== 'string' || sessionId === '') {
    throw new Error('sessionId must be a non-empty string')
  }
  const agent = ctx.agents.get(sessionId)
  if (agent === undefined) {
    throw new Error(`no live agent for sessionId ${sessionId}`)
  }
  return agent
}

function readJson(req: IncomingMessage): Promise<Record<string, unknown>> {
  return new Promise((resolve, reject) => {
    let data = ''
    req.on('data', (chunk: Buffer) => { data += chunk })
    req.on('end', () => {
      try {
        resolve(JSON.parse(data) as Record<string, unknown>)
      } catch (error) {
        reject(error)
      }
    })
    req.on('error', reject)
  })
}
