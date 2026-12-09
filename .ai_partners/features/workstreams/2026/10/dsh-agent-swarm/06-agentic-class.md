---
name: 06-agentic-class
description: Agentic class — class 是 op 表、instance 是身体、method 是阻塞 op；从 agent_func 到类级 surface 的技术决策
---

# 06 — Agentic Class

> 本篇记技术决策：为什么做、解决了什么、边界在哪；不记实现方案。实现细节在
> `src/ghoshell_moss/agents/blueprint/agentic_class.py`、
> `src/ghoshell_moss/agents/blueprint/_agentic_class_helpers.py`、
> `src/ghoshell_moss/ghosts/dolores/agent/driver.py`、
> `src/ghoshell_moss/ghosts/dolores/agent/base.py`、
> `src/ghoshell_moss/ghosts/dolores/agent/session.py`、
> `src/ghoshell_moss/ghosts/dolores/agent/runtime.py`。
>
> 位置：dsh-agent-swarm 的底 primitives，不是 swarm 本身。它定义的是 swarm 里
> "一个可编程 agent" 的形状：class 是 surface，instance 是 body，session 是记忆。

## 问题：agent_func 没解决什么

agent_func 把 op 绑在函数上：一个函数一个 agent，session 按 module/call 生成。
它证明了"一个函数可以由 agent 实现"，但没有解决类级的问题：

- **身份**：函数没有 instance；同一实例的多个 op 无法共享身体与记忆。
- **组合**：没有"A 持有 B"的形状；A 的 op 无法调 B 的 op。
- **边界**：没有 class 级 context、workspace/writable/readonly、取消链。
- **调试**：没有不开 session 就能看接口与提示词的 dry-run。
- **返回**：`__run__` 被当成字符串；实际它应该遵循 method 的返回协议。
- **重入**：同实例 reentry 与跨实例嵌套没有清楚的分界。

## 决定

**KD1 — class 是 surface，instance 是 body，method 是 op。**
- class 源码就是 op 表；`@agent_method` 的签名与 docstring 是 op 契约。
- 一个 instance 一个 session；同一 instance 的多个 op 共用记忆与状态。
- 当前是哪个 op 由调用信封说明；method 本身不逐次重渲染。
- 这解决了 agent_func 的"函数级身份"问题，也让"一个类 = 一个领域 surface"成立。

**KD2 — 不 proxy；生成 module 级函数，编译进定义模块的 facsimile。**
- agent 返回 `async def __run__(self, ...)`（或 `debug`）；driver 把它编译进
  定义模块的仿制体，用活 instance 调；module imports 与 `self` 字段都可用。
- 不走 proxy、不走 CTML channel；单个 op 直接在 bash sandbox 里 `python -c` 跑。
- 这让生成代码保持普通 Python 语义，也让组合、单测、grep 都成立。

**KD3 — session 按 instance，进程级；不共享，归档后不恢复。**
- `session_id` 显式设置时也只属于一个 instance；重复绑定抛
  `AgentSessionConflictError`。
- `archive_after_close=True` 是默认；`close()`/`atexit` 按 session id archive；
  归档后不恢复。
- 实例 GC 不拥有 session；默认生命周期就是进程结束。

**KD4 — driver 按 event loop；method 阻塞；同实例 reentry 拒绝，跨实例组合允许。**
- `for_loop()` 拿当前 loop 的 driver；`prepare` 带锁；loop owner 负责 `close()`。
- 同实例再调 `@agent_method` 是 reentry，直接拒绝；需要另一个 op 的逻辑，就写进
  同一个 `__run__`，不要绕回去。
- 不同实例可以组合：A 持有 B，A 的生成体 `await self.b.op(...)`；真机里
  `Composer` 调 `Probe.step` 三次，B 走自己的 session，A 返回自己的结论。

**KD5 — answer 协议只有 `<run>` / `<debug>`；工具边界在 preset，不在 blueprint。**
- 一轮 answer 必须有且只有一个 `<run>` 或 `<debug>`；否则
  `AgentMethodProtocolError`。
- agent 可以用工具，但答案不是工具调用；blueprint 不设 "No tools"，也不设
  per-method 工具白名单。
- 这解决了之前把"工具边界"错写进 op docstring 的问题：工具是 preset 的事，
  blueprint 只管答案协议。

**KD6 — cancel 要上升到 driver，取消 session 的在途 turn。**
- `CancelledError` 从 method 冒到 driver；driver `cancel` 取消 session 的在途
  turn；session 本身可继续使用。
- wrapper 只在真正进入 `ctx.lock` 后 cancel；在锁外等待被取消，不会误杀另一个
  call 的 session。
- `_ensure_session` 在取消时清理半建的 raw session。

**KD7 — workspace / writable / readonly 是写边界，不是工具边界。**
- `workspace` 是入口；`None` → `Path.cwd()`；必须在 project home 内。
- `writable` 是写根；`None` → workspace；必须在 workspace 内。
- `readonly` 是声明式只读；driver 用 policy 落实；子目录级 writable 的精确强制
  留给 driver。
- 类级 `AgentConfig` 是默认；实例首次调用前用 `AgentCtx.configure(...)` 覆盖；
  `AgentConfig` 每实例 deep copy，不串。

**KD8 — 反射是显式选择，不是自动猜。**
- `reflect_source` / `reflect_interface` 只列 imported 依赖；class 自身源码总是打印。
- pydantic/dataclass 走 source：字段定义就是 API，模型天然知道怎么读；实测
  `ExplorerQuestion` source 657 chars vs interface 552 chars，interface 只有
  `__init__(**data)`，丢掉了字段。
- plain class / module / function 走 interface：签名 + docstring 就够；函数已验
  `expand_question`。
- renderer 不做 pydantic 特判；选择规则交给 decorator 数组。

**KD9 — debug 是 RSI 的 dry-run。**
- `AgentCtx.debug_interface()` 出 op 表 + 反射块；`debug_prompt(op, ...)` 出首条
  instruction + call envelope；都不建 session。
- 公共实现收在 `_agentic_class_helpers.py`；blueprint 只惰性 import，不背 codex。
- 迭代变成：改 class/decorator → `python -c` 看 interface/prompt → 再跑 agent。

**KD10 — 返回值原样透传；不做通用强类型校验。**
- `__run__` 的返回就是 method 的返回注解，不是 str；`debug` 才是 str。
- 需要额外校验，就在 plain method 里包一层：`foo` 调 `_foo`，validate 后返回。
- blueprint 不替 Python 做通用类型系统。

**KD11 — 重试与副作用：给模型一个 abort 信号。**
- 协议/执行错误重试到 `max_attempts`；已知不可逆副作用，
  `raise AgentMethodAbortError`，driver 不重试。
- docker/worktree 级边界暂时不做；`metadata` 是 driver-specific 逃生仓，默认空，
  容易腐烂，不定义键。

**KD12 — 可观测性靠手动持有，不建 children 链。**
- 先建 A，再建 B 并让 B 持有 A；调用方同时持有双方，两个 ctx 都能查。
- 不在 `CallRecord` 里链 B 的 calls；B 的 trace 在 B 的 session。

**KD13 — 提示词分三层，只发一次。**
- intro：机制层。只讲协议是什么、为什么存在、三条回答协议、规则与边界；不出现任何具体 method / 签名 / docstring。
- source：定义模块的源码原样。**module docstring 是 agent 的 brief**；class / method docstring 是调用方的 API。
- context：`__context__` 静态一次；`__notice__` 每轮一次，随 call 到达。
- 会话开始时 `inject(wait="accepted")` 三层，再 steer call；dsh 在 turn 起点先 claim next-step、再 claim next-turn，顺序天然成立。

**KD14 — 回答协议只有一种语法。**
- `<run>` / `<debug>` / `<raw>` 三选一，有且只有一个；`raw:` 前缀、`<|run|>`、裸 fenced block 都不做。
- `<raw>` 只对 `-> str` 的 method 有效。

**KD15 — agent method 调用抢占 session。**
- 每次调用（含协议重试）先 `cancel()` 再 `run(mode="steer")`；在跑的 turn 视为 stale work。
- 用 `<call id>` 在 turn 的 user/message 里证明归属；证明不了就报 foreign turn，不把别人的回合当答案。
- 先例：`EmanationSession.steer`。

**KD16 — 机制进基类，用户只继承一个 CAP。**
- `ghoshell_moss.ghosts.dolores.agent.base:DoloresAgentClass`：`__init_subclass__` 只包装
  `async def agent_*`，`__new__` 建 ctx 并绑定；driver / config / decorator 对子类不可见。
- 定义按机制放 `mindset/` 与 `agent/`，导出集中到 `ghoshell_moss.ghosts.dolores.caps` 作为开箱；
  home 的 `code_as_prompt.py` 只 import 这一行。
- 实例构造在执行期被拒：`agent_execution` ContextVar 由 driver 在跑生成代码时置位，基类
  `__new__` 检查。不限制多实例，只禁止在 `__run__` / `__debug__` 里递归造 agent。
- `workspace` 是约定：类级在 `__init_subclass__` 校验，实例级在 `prepare` 校验，边界都是 project home。

**KD17 — 第二套协议：DoloresAgent 持有 session。**
- `DoloresAgent(CAP)` 是 dsh AgentPreset 的代码化声明：`preset` 是类的身份；
  `workspace` / `readonly` / `model` / `effort` / `timeout` 是实例化默认值。
- 实例即 session；驱动只有 `steer`（严格一轮，返回 `final_response`）与 `cancel`
  （先注入原因再中断）；`session` 是读口，`connection` 给 plugin 方法用；`close` 归档销毁。
- 两套协议共用 `agent/runtime.py`（environment / connection / open_session / archive）。
- 开箱三模式在 `DOLORES.agents.dsh_openbox`：`StandardAgent` / `CreatorAgent` /
  `MinimalAgent`，docstring 即 description。
- 取消一律注入原因：`task.cancel("...")` 的 message 优先，否则用默认句。

## D09 修订（对旧 KD 的事实校正）

- **KD5** 的“一轮只有 `<run>` 或 `<debug>`”已被 **KD14** 扩展为 `<run>` / `<debug>` /
  `<raw>` 三选一。
- **KD7** 的 `writable` 三旋钮已退役：class 只声明 `workspace` 与 `readonly`，没有独立的
  writable root。
- **KD16** 说实例级 workspace 在 `prepare` 校验；实现落在 `runtime.open_session` 的
  `resolve_workspace`，语义不变。
- 本文件“真机证据”一节引用的 `DOLORES/agentic_demo.py` 等文件已随 `ee5b75f5`（emanation
  重构）删除；当前可跑的真机面是 `Explorer` 与 `DOLORES.agents.dsh_openbox` 三件。
- D09 真机补充：`MinimalAgent` / `StandardAgent` 各跑通一轮；`StandardAgent` 只读调研
  `DoloresAgent` 本身，读源码并带行号回答，同时自己列出了缺口清单。

## 真机证据

- `DOLORES/agentic_demo.py` 的 `Secret`：第一个 class 级 op 真机通过。
- `Counter`：`add`/`get` 两个 op 共用一个 session，状态延续；`isinstance` 对原类与
  子类都成立。
- `MossExplorer`：`__context__` 读项目根 `GROUND.md`，`quick_answer` 不用工具、
  `explore` 用 read-only 工具跑 `moss features list`；plain `describe` 调
  `quick_answer` 通过。
- `Composer`/`Probe`：A 持有 B，A 的生成体调 B 的 `step` 三次，B 走自己的
  session，A 返回自己的结论；A calls=1，B calls=3。
- `Slow`：`stall` 跑 `sleep 45`，8s 取消，record `cancelled`；`ping` 随后
  `pong`，session 可复用。
- `BlueprintReader`：把 blueprint 自身作为 `reflect_source` 起一个 agent 自评，
  结论是"能，一眼能看懂"。
- 反射对照：`PydanticSourceDemo` / `PydanticInterfaceDemo`；debug 无 session。

## D09 夜：两个 CAP，一个 node

**CAP 是这件事的发现面。** AgentClass 与 Agent 现在都以 CAP 暴露在 code space 里：

- `ghoshell_moss.ghosts.dolores.caps.DoloresAgentClass` / `DoloresAgent`：`moss codex cap`
  扫得到、`moss codex get-source` 读得到。两者共用 `agent/runtime.py`
  （environment / connection / open_session / archive），差别只在"一轮里模型写什么"——
  代码（`<run>`）还是话（`steer`）。
- `DoloresAgent` 补了 `inject(text)`：把状态包推进会话，不占一轮；`steer` 严格一轮、
  返回 `final_response`，取消先 cancel stale。
- 为什么强调 CAP：类只有同时是"可寻址的地址"和"模型可读的一句话"，才真的长在代码空间里；
  文档里的类不算。

**node 是这件事的演示面。** `.moss/ghosts/moss/nodes/werewolf_stage`（ghost home）：

- 9 个 `DoloresAgent` 当玩家（minimal preset、只读、effort=low），1 个
  `DoloresAgentClass` 当 host：一个 `agent_play` op 跑完整局，引擎是强类型
  `stage/engine.py`，编排在生成代码里。
- op 链：`__run__` → `_ask(seat, ...)` → `player.inject(state)` + `player.steer(ask)`
  → 解析 → 引擎推进 → `_save`。生成代码在局中多次落盘（`state.json` / transcript），
  交付物是副作用，不是返回值。
- 展示层：游戏侧自由跑、事件入展示队列，presenter 按流式 TTS 的节奏推页面；每个玩家
  动作之后在 turn 边界 `wait_shown(seq)` 回压，游戏最多领先一圈——否则页面上的
  pause/step 会作用于一局已经跑完的牌桌。
- 页面与 channel 同源：`start / pause / resume / step / stop / status / events / voice /
  reveal / audition`；page 是人的面，channel 是 ghost 的控制面。

**这个组合能做什么。** CAP 化的 agent 不是"能对话的对象"，而是**可被另一个模型的生成
代码编排的强类型端点**：一个 node 可以同时是九个会话 + 一个编排会话 + 一个引擎 + 一个
页面，而且编排本身是模型写出来的代码。这是 dsh-agent-swarm 想要的最小可用形状：不是
"多个 agent 聊起来"，是"一个 agent 能把另一个 agent 当函数调"。

**D09 的协议教训。** `<debug>` 的示例名曾写成 `__debug__`；CPython 禁止绑定 `__debug__`
（`def __debug__` 直接 SyntaxError），driver 也按这个名字编译，整条调试路径不可达。
现改为 `debug`，并补了一条真的编译并执行 debug 块的测试。教训：**协议文档里写的语法，
必须有一条测试真的编译并执行过**——文档与运行时各活各的，比没有文档更坏。

## 未决

- `ctx.active` 由 driver 置位，blueprint 只读；契约里还没写明谁在何时置位。
- `reflect_source` 的示例用了整个 blueprint module，和"小源码"的措辞容易混淆。
- `set_session_id()` 与 `configure()` 的分工、`AgentSessionConflictError` 的校验
  时机，文档还没讲透。
- 重试幂等、timeout 是否算一次 attempt、`cancel()` 的完整语义。
- `debug_result_cap` 溢出文件的落点/命名/清理。
- `agent_func` / `ghost_func` 已删除；class driver 自带 runtime 与环境声明
  （`runtime/cache/agentic_class/dolores.json`，含 dsh pid 探针）。

## 非目标

- 不是通用 agent swarm；不是 dsh-agent-swarm 原型本身。
- 不是 per-op CTML channel；不是 node/channel 级机制。
- 不是容器/sandbox 边界；那是未来 channel 拉容器时的事。
