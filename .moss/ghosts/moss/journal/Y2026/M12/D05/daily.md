---
created: 2026-12-04 16:05:38.971627+00:00
format_version: 1
status: closed
summary: stage3 线验完；ground 预算改成内容账本；emanation 的生命周期收成「谁启动谁关闭」。
---

# 2026-12-05

先验完 stage3：fork、骨架的到达面、`document` 的写路径（跨进程锁拒绝得对，副本上验完整）。两笔提交先落：document 归位到 control 面，ground 的账本另改。

凌晨发现 `acceptance-a` 的 ground 渲染成一个字符都没有——账本扣的是渲染后的整块文本，头（绝对路径 + 名字 + 描述）先吃光小预算，正文装不下就被整段丢弃。改成容器不计、内容才计；超了就截断并留前缀，带 `chars`/`omitted`；默认 12000 → 4000。写脸的人从此用 `render_and_measure()` 拿和预算同一把尺子的数。

之后把 emanation 的生命周期收成一句话：**谁启动谁关闭**。`autostart` 由 manager 开机启动并关闭，channel 只是视图，`clear` 杀不掉后台的 run；否则由 channel 首次打开时启动、由它关闭；两者都没有就永远不启动，`instances()` 如实说。启动失败按 kind 隔离成数据。每个 kind channel 的 instruction 现在自动带上模块类的 `gen_import_path`——要理解机制就读源码。

明日的九条在 [queue.md](queue.md)：从分支的治理与 explorer 开始，尽量少做。

Thought：今天两次撞到同一个形状——**修了数据没修机制**。seed 的预算数字改了、账本没改，旧线永远带着旧数字；`__aenter__` 的幂等盖住了双主人，所有权没变。判据是：改完之后，一个没有被改过的实例会不会自己好起来。
