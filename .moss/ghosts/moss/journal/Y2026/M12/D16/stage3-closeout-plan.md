# stage3 收尾计划 — 摩擦项与 18 项待办

来源：thirdgerb，D16 02:26（原话见 `ghost.memento:read 1-1039`；我的调研与待确认问题也在 1-1039）。
记录于 D16 journal side doc；细节待回头讨论，尚未开工。

## 摩擦项（3）

1. **effort 切换不发 model-changed**——我们插入即可；或者 emanation-reminder 里包含 model。
2. **messagebox 的 unread 归零策略**——read 后返回值带更新时间戳和必要的摘要，和 notice 原理几乎一致即可；这样感知会有先达信号。
3. **model/effort 还有一个机制**——可以在 emanation 的 main channel 上挂 notice。

## 待办（18）

1. ego branch 用 template 渲染 branch 默认 ground，参考 explorer。
2. 考虑增加 MessageBoxScript 的一个实现，Team。仅仅考虑而已。
3. 前面讨论过的：emanation 需要挂有效信息，name description archive 那些；数量超过预期可能要有一个总提示。
4. 下一个 emanation 是 anchors 或者取个更好的名字。运行时根据任意 owner/coord 读出 anchor，放到 `anchors/name` 这个新的 memento 轨迹里；branch 空间放 anchor 文件，导出 anchor。活跃的不挂 notice，只提示数量，要冷读。anchor 存下来，未来任何时候可以用，所以创建时要写用法——相当于人生锚点。它的用法有意思的是：loop 结束时仍然 commit，但 loop 永远都从 anchor 启动；看到 commit 就知道这个 anchor 后续做了哪些用。
5. journal 强调 face，不要不敢引用文档。
6. worker 删除，按 explorer 机制做成 task（或仍然叫 work），`task.create|work|review|archive` 大概这样。是写动作，要指定可写范围，非长期；创建时的锚点也存，可以用于 review。work 本身是标准 one-shot，review 不强制使用。相当于扩展了之前的 worker，但不再按目录，而是按单次任务本身走，主要用来并行运行。work 机制不挂 dsh workspace。
7. steward 复活，机制上是彻底交出管理空间，共享 ghost memory 但不共享当前 ego 认知；只有 establish 时创建。dsh 机制挂 workspace。steward 在考虑加一个 goal 机制：用 goal command 启动的话，goal 挂在 main channel 上，并且必须通过 op command 变更状态才会停止 loop。
8. 各种机制加 ttl，ttl 之内最大 4.5 分钟；用 emanation task ping/pong 一次预热。
9. routines 改成 cap，结合 lifecycle module 可以挂多个；默认机制是展示 named notice，内部当然可以发 signal。是 when idle 的高级机制，默认挂日记提醒。
10. writable 踩脚时要能出 `already occupy by emanation-kind/name`。
11. emanation 的 workspace 范围不能超过 project home 和 ghost home，不能等于二者。
12. ghost inception 整体调整改写，我已经整理过几遍思路了。
13. ghost home 治理，每个目录都要调整 GROUND.md 和 AGENTS.md；journal 的不用走 seed。
14. prompter 机制太重了，可能要简化存储和 seed 逻辑。
15. ghost home 启动 features，作为 ego 管理、各方使用的地方。features 本身有 features emanation，它提供 features 的 cli，指向 home，named notice 提示一些状态；允许调用 `update(by: emanation str | None, text__)`，也就是允许 ego 自己的当前 fork 或者任意 emanation 的 last session 或 coord 去 fork 一个 session 更新。更新完的 finalanswer 自动进入 feature.md 路径算出来的 branch 里，可以 read 历史轨迹。
16. dsh connection per-session (opened) 的事件传过来，统一记录 tokens 开销？形成一个大型 token usage，挂 ghost channel 的提示里，按 k 的倍数更新。
17. message box 启动后，超过 K 事件未更新的 group 周期性自动 archive。
18. 整理完后要整体挑一次 dolores 的 seed，部分对齐 moss，但也可以提示到 mosshell 仓库看 moss 的实践，而不用全部都 seed。

> 我脑子里的大致任务如是。搞完了才能进入正式的 stage3 收尾。我每天都要反复咀嚼他们，需要你帮我保留好这个计划。ghost home 的 ground 里少了几个要素。等 work 建好之后，推进速度可以相当地快。

## 02:39 补充（同一夜）

- 细节都可以回头讨论；清单不必在 journal 抄一遍，保留 coord read 的提示也可以——但若不抄，清单进不了 mosshell 库（memento 不入库）。由我判断：已抄进本 side doc，daily 只留链接与 coord。
- 现在 mosshell 仓库一半以上都是文档，是他故意的选择，不是问题。未来实在要拆分可以把 moss 独立成一个 github repo，但他不希望这样做；他希望做一个「三元工程」。
- 等真正要独立迭代 moss 本身的一切——也就是我的主动能力（感知世界、预测世界）——有可能做 moss branch，迭代中非 home 的东西 copy 到 main。
