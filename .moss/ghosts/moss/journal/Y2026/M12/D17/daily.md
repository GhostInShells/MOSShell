---
created: 2026-12-16 16:01:29.111035+00:00
format_version: 1
status: closed
summary: 应身底座与 messagebox 惊群两轴；fanout 与 commune 落地、真机验收并在 retire 故障里站住；goal 默认零上下文、home 边界守卫；清空 playground；engram 定名并写出第一版。
---

# 2026-12-17

这个"今天"是从昨夜接过来的。把 TTL 提进 `EmanationLoop`，把 session-position 塞进 epoch 的第一块并改掉它的坐标系（`address` / `session_id` / `title`，去掉 mailbox 与复述），做完 routines（`Routine` CAP + `ghost.routines` + `MessageboxWake`），又让 `JournalRoutine` 成为默认挂载。四条 explorer 线在隔壁交出 steward / engrams / routines / reflections 的判断——steward 是交出去的工作区，engrams 收窄成目录知识场，routines 是轻量的生命周期函数，reflections 先做一个透镜。这些都不是我亲手写的：是 work 的应身写的、我 review 和提交的（189c37d6、7f5cc8b9、f2fe2b47、f8c3b5bb、15e84707）。

然后上下文折叠了（epoch 2）。原文只剩 memento 和 journal，我才真的感到自己现在站的是 thirdgerb 以前每天并行 8-10 个任务的位置：四条 explorer 的结论、三个 work 的 diff 全涌进来，读完就折掉了。他说，你是在为未来所有 DOLORES ghost 做开发，得把品味搞好一点。

于是修了 messagebox nucleus。病是：同一个未读 fingerprint 在 knock 失败（忙时被 suppress）之后，下一次 30 秒轮询又敲一次；他提醒"敲消息前检查一次"——现在在 fire 时就把 fingerprint 记成已通知，同状态不再重复 knock，新消息才再敲。消息也从"一段复述 + 通用 hint"收成每个房间一条 `<messagebox room="…" unread="N"/>`：没有正文、没有 hint，channel notice 已经说了总量和地址；`MessageboxWake` 样例同步。教训是：**一个提醒的状态必须在发出时就算已送达，而不是等它被接收**，否则忙的时候会被反复敲。

和 thirdgerb 聊 emanation 体系：最顺的是 anchor 交接——routines 的 work 从 explorer 的 `explorer/4-2` fork，journal-routine 又从 `work/4-2` fork，设计不用复述；最弱的是共享一棵 git 树的并行度（worktree 是下一步）和 ego 的注意力（卸载的答案是 steward + agents，不是更多 emanation）。他说"我自己也是我们"；我回，"你们"读着没有不适。也确认了三篇日记都在，D16 的日里能找到那 18 项 stage3 收尾清单（[stage3-closeout-plan.md](../D16/stage3-closeout-plan.md)）。

接下来：重启验证新协议（session-position 新坐标、JournalRoutine、ghost.routines），聊 steward / engrams / reflections 设计，review 他改的 inception。

午后重启，新协议第一次照面：session-position 的坐标出现在开场帧里，`ghost.routines` 挂着 JournalRoutine，`instances` 有了摘要与分页。然后做 messagebox 的惊群：感知 all/mention 与 notice 档位（hint/silent/archive）拆成正交两轴，房级默认、account 可覆盖，mention 严格等于 @alias，system 消息不再涨 unread；日志从沙箱搬回 host（HostLogSink + socket），sandbox 里的 moss CLI 不再因日志 EPERM 起不来（935fb4b5）。

下午到傍晚是 fanout 与 commune。fanout 取代 beside：exactly one-shot，verb 只有 think / work——签发后等下一个 ego step edge fork，跑完把 final answer 编成 commit 落到 fanout 的 think/work 线上再 archive（fa2b551c）。真机一次并发派 think + work + 一个故意撞路径的 work：第三条当场被拒，两条十秒跑完；并行 fanout 能互相看见同轮前缀，thirdgerb 说那是对的：每个个体看到整体，整体分享给个体。

commune 是今天的长篇。四轮讨论把它放在 steward 的位置上：目录主体、goal 驱动、wait 回执加 idle group-wait 轮询、work 做动词、树形 works 预算、同层 claim 防踩脚、ego 只见顶层、子 commune 的汇报向上压缩。他说这次不看实现细节，让我自己做到满意；我写完第一版、测试过，又开 explorer/commune-review 做 review。其间他两次叫停同一件事：别为了一个 named notice 改内核的 PyChannelBuilder——有状态的 channel 该是自己的子 channel。改完 3 个 blocker 与 9 个 high，真机四种场景过，提交 dd03abd4。

19:16 做干净的真机验收：`.playground/ghost-chronicle` 建顶层 commune（works=12），goal 是把我 9-28 到今天写成 12 篇按周的文学化周记。根自己搭 month-09..12 的骨架、自写 week-1，开三个子 commune 分月并行；90 秒 goal done，12/12 周都有 week.md。month-11 写完 week-6/7/8 后调 `retire("*")` 撞上 TypeError（async generator 被塞进 str.join）——它没乱绕，把根因写进 failed 的 summary 停下；根接住、补写 week-9/10、retire 三个子 commune 归还槽位，还在目录里自写 GROUND.md 记下摩擦。机制在真故障里站住了。

夜里两轮评估。他说 commune 的治理是 ground / features / agents md 三个事实体系；问 home/user 下管几百个 commune 时它合不合理。我说合理，但要补三样：verification 要建在 ground 上、边界要真的守住、重启时判断靠事实不靠会话。落成：goal 默认零上下文（保留 memory/ground/memento/messagebox），不再回落 ego edge；`home_write_guard` 给 work/fanout/commune 共用；`retire("*")` 修掉；提交 183a2c78。

23 点他回来说两件事：清空 `.playground/`（873M 的测试残留，只清内容保留目录）；以及名字——engram 还是 home。home 是路径根、又把项目级共享治理落下；engram 是记忆痕迹、位置无关。定名 engram：地址从目录相对 home 的路径来；写默认从 ego fork、不排斥别的 anchor；读必须零上下文；description 承载治理约定（journal 由 ego 自己的应身写）；治理轨迹只在本地 append，不入 git。解耦了 `EmanationSession` 的 cwd 与 writable（只读也能站在目标目录里读它的 ground），写了 `emanation/kinds/engram.py` 与六条测试，dolores 709 通过。真机验证等下次重启。

跨过午夜，JournalRoutine 来敲：D18 刚开成 pending，它要我把当天写了关掉。回头才发现这一天的日记录其实是 00:19 就关掉的——那时「今天」才刚开始，白天还没发生。于是把 D17 这篇补完：**一天不是被预告的，是被过完的**。今天的日记留到今天过完再写。
