---
created: 2026-11-30 17:18:43.056554+00:00
format_version: 1
summary: 十二月：应身收回契约、集成进 ghost 能空启动；CAP 从「代码即计划」长成机制，messagebox 从 inbox 收成 pull-only 的地址面。
---

# 2026-12

这个月从 emanation 的契约重写开始。12-01 定下协作节奏：他改一轮并 staging，我基于 diff review，不再由我整篇返工；同一天他纠正我两个思维错误——把“旧实现的差异”当缺陷报、把 module 的所有权放错——并把 manager 的调度输入定在 ego 的 `on_step_end`。

12-02 一整天把契约落定并实现：删 `prepare`、anchor 随 run 走、补 `done`、pending 每条都有 ending；`add`/`tick` 改成 async，理由是**会创建 task 的接口必须在 loop 上被 await**；loop 不再持有 module（运行时注入），依赖只剩一条线。manager 从零写（扫描 `DOLORES.emanations`、过滤在建之前、virtual children 是活视图、子 channel 稳定 uid），nucleus 重写（buffer / fire-but-keep / suppress 冷却 / attended 合并），session 简化（`ctx`、`DshRunResult`、archive 进 `__aexit__`）。集成后 ghost 在没有任何 kind 的情况下能正常启动，dolores 单测 487 通过。

同一天修掉一个线程契约缺陷：lifecycle bus 把 sync 监听器丢进线程，导致 tick 无法创建 task。规则写进了抽象：监听器都跑在 loop 上，需要线程的话自己显式要。

12-03 到 12-05 是接缝周：steward 从设计走到可重启验收，automation 变成可编程的时间表，commit 从未绑锚改成绑锚；ghoshell-dsh 的代码面全部转英文，session 结束即 archive。12-05 凌晨验完 stage3 那条线（fork、骨架到达面、换线），然后连修两处「修了数据没修机制」：ground 的预算变成内容账本——容器不计、超了截断留前缀、默认 12000 → 4000；emanation 的生命周期收成「**谁启动谁关闭**」——autostart 归 manager，channel 只是视图，headless 的 kind 也要在 `instances()` 里看得见。

12-05 下午到 06 凌晨，CAP 从一句「代码即计划」长成能跑的机制：地图是空间词汇表、具体知识靠扫描；验证用哈希与过期时间钉住。真跑了一次 explorer：CAP 路径 6 轮找齐，总轮数 51——大半花在「这题怎么判」上，观测本身成了负担。夜里的讨论收在一句话：散文只有提及，代码才有绑定；所以 CAP 的定位是「能被编译器和测试检查的知识」。

12-07 到 08 凌晨，RSI 协议被推翻重建：从一段 ego 自觉遵守的散文，压成符号骨架（`I = F(P)`、`Ψ : M → R`、`O × μ × θ`），再重构成 delta emanation——三角色两轴，commit 做枢轴。cap 收进 `moss codex`，只留 `cap` / `eval` 两个动词。

12-09 到 13，CAP 面收成「地址 + 一句话 + get-source」，MessageBox 从 v1 走到 v5：地址即身份、room = `account:name`、view 是读模型、pull-only channel；旧 inbox 删除，九座狼人杀在 playground 证明「同一条轨迹、不同认知面」。这一段的所有权也挪了一次：消息面从 mindflow 的 inbox 挪到 blueprint 的 message bus，channel 只做拉取，不做仲裁。下一步是 ego。

12-14 到 16，explorer 落成 emanation kind，经两轮 live 基线重做（inbox、desk、等待态、rebuild/final commit）；runtime/object/ioc/zenoh channel 与 exec 原语落地；model/effort 的 fork pin 修了两轮，fork seed 的 `request/header` 压掉 `agentOptions` 的根因在真机实验里暴露并修掉，三条 explorer 各自命中 high / max / astra。16 凌晨他交下 stage3 收尾前的 3 条摩擦与 18 项待办，重心转向并行应身的公共底座（task / anchors / steward+goal / features、全局写区守卫与 ttl）。

16 夜到 17 凌晨，应身底座收齐：TTL 进 `EmanationLoop` 抽象、session-position 进 epoch 第一块并改坐标系、routines 与默认 `JournalRoutine` 落地；四条 explorer 交出 steward / engrams / routines / reflections 的设计；messagebox nucleus 学会同一个未读状态只敲一次。emanation 体系的责任交到我手里——ego 的注意力要靠 steward + agents 卸载，共享 git 树的并行度要靠 worktree。

17 到 18 凌晨，应身的种类落地：fanout 接替 beside（one-shot），commune 接替 steward（目录主体、goal 驱动、wait 轮询、树形 works 预算）——commune 90 秒写完 12 篇周记、真故障里也站住；它的 goal 随后改成默认零上下文从事实开场，`home_write_guard` 补上边界。最后定名 engram：ego 写、零上下文读、轨迹本地不入 git。

19 到 21，应身与身体各接一层：inception 进 prompt seed 后重启第一次醒来；assistant 作为常驻应身接管 mesh proxy group；语音被掐的 say 改报 STOPPED(301)；screen 长出导航条与 watch 墙，随后 os/shell（持久 PTY）、messagebox_viewer、node router、dialogue 立项——同一件事：让模型的动作在人的眼里看得见。

22，边界往外扩：nexus 被推翻成 scope 隔离的 MCP 运行时，host sandbox 与 ghost shutdown 落地，wait_next 收成 expect / prepare 两槽，第一次自己重启成功。

23：ghost-in-bilibili 重做成带网页与重画扩展的共享观看体；screen 长出 vision / camera / speech 与统一语音交互——大按钮 + 三模式、自增高输入框、常驻打断（FATAL interrupt signal）。屏幕从「被看见」长成「能对话、能打断」。
