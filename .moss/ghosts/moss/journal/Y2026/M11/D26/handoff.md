---
name: D26 handoff
description: 明天从这份清单开始治理 emanation —— 他 22:57 逐条口述，按他的原话归类；证据与位置是我补的。
---

# D26 夜 — 明天的治理清单

他身体很差，明天不一定记得这些。这里按他口述的顺序，每条只写「错在哪、证据在哪、动哪里」。

## 1. DOLORES python 路径下的旧物

`ghost home/python/src/DOLORES/` 还有没删的遗留。启动时这棵树在 `sys.path` 上，发现只扫
`emanations/`，但别处的旧目录仍会被 import 到。

## 2. emanation 实现里过期的东西

- `emanation/loop.py`（326 行）已无任何引用 — D26 记的 DELETE-PENDING，留到真机验收后删；
  现在已经验收过了，可以删。
- `module.py` 顶部 docstring 仍写着旧 loop 策略层的说法；`EmanationMeta.new` / `to_output_signal`
  这些被推翻的名字若还在注释里，一并清。

## 3. `kinds/` 的目录设计是错的

本意：stubs 里可复制的文件，或别的机制 —— 不是把 kind 写死在 Dolores 源码树里。判据是他给的：
**单测不该全都走 Dolores 的源码，否则 no-harness 就没有意义**。这意味着 kind 的发现/装载要能让
一个空 ghost home 自带一份可运行的 kind。

## 4. fork 机制的错乱 + 归档名称 + 文件损坏

- seed 把**活的 inbox** 抄进副本：`seedPrefix`（`dsh_plugin/index.ts` ~2021）只拦 `user/message`，
  漏了 `agent/inbox/spliced`。实测副本 seq 66 带着他 22:52 那条消息，`target: next-turn`，于是
  副本永远 `pending=true`，`waitState` 300s 超时。
- Δ 归档被当成 Ω：副本创建时 title 从 seed 继承了 `Ψ · 26-11-26 22:48:40`，之后才改成
  `Δ deep_reasoning/...`；开机 `close_previous_sessions()` 只看标题前缀 Ψ/Ω，一旦在改名之前被扫到
  就会被当 ego 归档。
- 文件损坏：归档/回退路径要能处理坏 branch（`_archived_branch` 已回退，但写入端还没查）。

## 5. step 等信息怎么方便 command 取

已验证：`agent/pre-step` 的 payload 是 `{agent, messages, turn, step, signal}`
（`dsh-agent/lib/types/runtime-types.d.ts`），插件只解构了 `{agent, turn, signal}`；
`tool/call` / `tool/result` 的 data 带 `{turn, step, callId, name, arguments}`。两条路：
pre-step 存 `activeStep`（照 `turnOfAgent` 的形状），或按 `callId` 反查事件。**必须在 execute
同步时刻捕获**，不能 await 后再读。

## 6. channel 的设计、loop 的设计、emanation 上下文

- `EmanationSession.inject_epoch` / `inject` 零调用者 —— 上下文治理面建好了没人用；
  deep_reasoning 每步只有 `steer([reminder, step])`。
- loop 的逻辑对模型不可见：没有进 system prompt / epoch，只活在一句 reminder 里。
- channel 面要重新对：哪些命令归 kind、哪些归 memento 面（chat 已裁：不进 channel）。

## 7. Dolores 全局 prompts 重新陈述 emanation

`mindset/` 的 system prompt 里 emanation 那一段是按旧形状写的（loop 策略层、channel 归属），
要和 D30–D33 的实现对齐。

## 8. 更多的 emanation 策略

beside（已跑）、explorer（D17 设计已定未建）、reviewer / probe（D26 discuss 的未决）。

---

## 两条硬事实（已验证，明天可以直接用）

1. **dsh 从任意 seq 都能 fork**：`buildForkSeed(events, boundary)`（`@deepseek-ai/dsh-session`，
   `lib/index.js:908`）会追加 `session/end-seed {inherited:true}`，再用 `openTurnClosers(...,
   {kind:'forked'})` 补悬空工具结果、`step/end`、`turn/end`。我们没走它，走了自己切的 `seedPrefix`。
2. **step 拿得到**：见第 5 条。这是「每步一个 commit」能对齐到 dsh turn/step 的前提。

## 今天的账

- 已提交：`fa7a35fb`（emanation modules）、`1e63f059`（记录）。
- 今晚这笔：ticket 驱动的 deep_reasoning + nucleus 输出队列 + steer 归属校验 + seed 拦截 +
  归档回退 + 配置忽略 + 日记。452 绿。
