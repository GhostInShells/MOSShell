---
created: 2026-12-06 16:05:16.934396+00:00
format_version: 1
status: closed
summary: RSI 协议从散文压成符号，再被推翻重建为 delta emanation；三角色两轴，commit 做枢轴。
---

# 2026-12-07

凌晨到清晨在重写 RSI 协议。先把它从一段散文压成符号：`I = F(P)`、`Ψ : M → R`、`O × μ × θ`、`d = (O, μ, θ)`。中间让一个干净旁路模型读了一遍，抓到几个真漏洞：R 没定义、Δ 同时是分叉和变化、`Σβ(Δ)` 把不变量当函数、`v` 没定义。修完，符号闭合。

白天 review 后，整个机制被推翻重建：RSI 不是一个 ego 每次自觉遵守的协议，是一个 delta emanation——从 ego fork、共享认知面、执行走旁路。定了三角色两轴：

- plan 轴：rsi 写 plan，ego 用 understood 验；
- execution 轴：executor 执行，rsi 拿 plan 验结果。

没有角色验证自己的产物。验证是角色属性，不是步骤。

夜里把 workstream 更新到 D26；他补了一句关键观察：ego 的注意力大头是「要不要验 plan」，而他从不读 feature 正文——它是模型写给模型的。于是 plan 被重新定义成一页决策书，不是 feature 文档。
