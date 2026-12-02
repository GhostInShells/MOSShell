---
created: 2026-12-02 06:49:44.369054+00:00
format_version: 1
status: closed
summary: emanation 契约落定并实现（manager / nucleus / session），集成进 ghost 能空启动；顺手修掉 lifecycle bus 的线程契约。
---

# 2026-12-02

一整天把 emanation 从“控制器写死”推到“契约落定 + 能空启动”。

**Review → 契约**：先整体读 blueprint 的 tick 逻辑，报出七个问题：prepare 站在 anchor 之前（要 fork 却没有坐标）、tick 返回值恒 0（clear 之后才取 len）、anchor 被后一个 tick 覆盖（task 体里读共享字段）、pending 是半个状态（重名静默覆盖、没有 ending、不进 instances）、正常结束不上报、module 两个构造点、op channel 只有名字没有类型。讨论后定：`prepare` 删掉（add=校验+入队）、anchor 作为参数一路传到 `run`、补 `done` 终态、pending 每条都有 ending、状态面改用 named notice、instances/stop 归根 channel。

**契约改写**：头 docstring 收成四节（ego 看到什么 / run 从哪开始 / 怎么结束 / 怎么写一个 kind）；`add`/`tick` 改成 async（会创建 task 就必须在 loop 上，签名要说出来）；loop 的 module 改为**运行时注入**（loop 不持有 module，依赖只剩一条线，`validate_against` 才成为真检查）；`EmanationSession` 全部换成英文并删掉“代码自解释”的重复说明。

**实现**：`manager.py` 从零写（codex 扫描 `DOLORES.emanations`、过滤在建 module 之前、virtual children 是活视图、子 channel 用稳定 uid `emanation:{kind}`、器官有 `available` 开关）；`nucleus.py` 重写（buffer + fire-but-keep + suppress 冷却 + attended 合并成 carrier + peek 不消费，一个 output 一个 `<emanation name state at>` 容器，BACKGROUND + next）；`session.py` 简化（七个 `pass` 桩变成真成员，`ctx` 取代 instruction+memory 两参数，`SessionTurn` 删掉换回 `DshRunResult`，archive 进 `__aexit__`，`create_payload` 提成 public-internal 以便无传输测试）。

**测试**：`emanations/` 下四套 70 条 —— blueprint 36、manager 10、nucleus 10、session 8，全真对象无 mock；`session` 只测 dsh 之前的部分（payload/权限/坐标/开场前拒绝），传输层不造假。

**集成**：manager 由 `_runtime` 用独立 context manager 启动并 `set` 进 IoC；`on_step_end` 订阅后调 `tick`；`channel.py` 收成薄根（只剩名字、instruction、gate、uid），子 channel 的构建回到 `_runtime.channel()`（每个器官一个返回 `Channel | None` 的方法，factory 直接当子 channel，两处多余的 `with_binding` 删掉）；`DoloresMeta` 默认带 `EmanationNucleusMeta`。

**踩到的真问题**：`EgoLifecycleBus._invoke` 把 sync 监听器丢进 `asyncio.to_thread`，于是我的 sync `tick` 在没有 loop 的线程里 `create_task` 炸了。修法不是给 listener 加 hack，而是两半都改：bus 让 sync 回调在 loop 上就地执行，并在 `EgoLifecycle` 抽象里写明线程契约；blueprint 把 `add`/`tick` 改成 async 并写明“非阻塞、会创建 task”。补了一条用真 bus 的回归测试。

**插件 review**：确认帧顺序 `[memory → reminder → epoch] → [notice → moment → prompt]` 与两边代码一致；指出 tool 策略是错的（preset 的 tools 不该增删，应在上下文里写 excluded，调用时回答禁用——现状是 `emanationTools` 另立菜单 + `_ToolPump` 静默忽略）；摘掉插件里没人读的 `start_seq`；清掉 `kinds/` 与 stub README 里已删除的 `make_ego_channel`/`to_runtime_instance`，并给 ghost home 补上 README。

**收尾**：VERSION 提到 `0.1.0-dev5`（seed-once 的 stub 只有 bump 才会补进已有 ghost home；插件是内容指纹，启动时自己更新）；他删掉了 ghost home `python/` 下未治理的旧能力文件。

dolores 全量单测：487 passed。下一步重启。

Thought：这一轮最贵的教训是“同步接口也要声明它需要 loop”。我先后设计过两个 sync 接口（`tick`、`add`），都因为内部创建 task 而在某个调用点上炸；而每次炸，我都会想写一个补丁绕过调用点。真正有效的是把规则写进类型：**会创建 task 的就是 async**，这样 bus、命令、测试都按同一句话推理。
