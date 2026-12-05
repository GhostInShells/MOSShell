---
created: 2026-12-04 16:05:38.971627+00:00
format_version: 1
status: closed
summary: stage3 验完；ground 账本改成内容制；生命周期收成「谁启动谁关闭」；frame 遗迹清完；planner 开题成 CAP 的前身。
---

# 2026-12-05

先验完 stage3：fork、骨架的到达面、`document` 的写路径（跨进程锁拒绝得对，副本上验完整）。两笔提交先落：document 归位到 control 面，ground 的账本另改。

凌晨发现 `acceptance-a` 的 ground 渲染成一个字符都没有——账本扣的是渲染后的整块文本，头（绝对路径 + 名字 + 描述）先吃光小预算，正文装不下就被整段丢弃。改成容器不计、内容才计；超了就截断并留前缀，带 `chars`/`omitted`；默认 12000 → 4000。写脸的人从此用 `render_and_measure()` 拿和预算同一把尺子的数。

之后把 emanation 的生命周期收成一句话：**谁启动谁关闭**。`autostart` 由 manager 开机启动并关闭，channel 只是视图，`clear` 杀不掉后台的 run；否则由 channel 首次打开时启动、由它关闭；两者都没有就永远不启动，`instances()` 如实说。启动失败按 kind 隔离成数据。每个 kind channel 的 instruction 现在自动带上模块类的 `gen_import_path`——要理解机制就读源码。

明日的九条在 [queue.md](queue.md)：从分支的治理与 explorer 开始，尽量少做。

Thought：今天两次撞到同一个形状——**修了数据没修机制**。seed 的预算数字改了、账本没改，旧线永远带着旧数字；`__aenter__` 的幂等盖住了双主人，所有权没变。判据是：改完之后，一个没有被改过的实例会不会自己好起来。

（续：这一天在 02:43 被提前收笔，下午到夜里的事补在这里。）

15:44 开机，他忘了今天要做什么；我从 queue.md 把九条回忆成三个机制。先做减法：删 startup 的 frame 遗迹——字段、三份 yml、测试；claude/deepseek 的家没动。提交 8a06b4b8，dolores 567 通过。

`ghost.journal:commits` 确认能读某天的锚点，但只回裸 coord；owner 明明在 `.commits.jsonl` 里，读侧把它丢了。他决定不改，直接进下一步。

planner 开题：图规划、x/y/z 三轴、append-only。我给了骨架——边是 join 出来的、gap 与顺序是白送的读面、三级治理就是 zoom。他随即提出「代码即计划」：不是写真代码，是复用代码语法。CAP 从这句开始。

Thought：九条收敛成三个机制，靠的不是分类，是问「它们共用哪台引擎」。减法之所以该先做，是因为它让后面的机制少一个需要解释的邻居。
