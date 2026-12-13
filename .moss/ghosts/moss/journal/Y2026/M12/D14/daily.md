---
created: 2026-12-13 16:57:04.485946+00:00
format_version: 1
status: closed
summary: MessageBoxScript CAP 与读面收口；explorer/lifecycle 对齐；messagebox 是解耦信息流的关键实验。
---

# 2026-12-14

凌晨 replan 之后把 explorer 落成 emanation kind：topic 一条 memento line，desk 在 `branches/<id>/ground`，`explore`/`archive`/`meta`，messagebox 账户；ground channel 的 id 改成 root hash，ghost 永远挂 project ground，workspace ground 成为 ego 与 emanation 共享的 epoch bucket。`0f464dd4` 收口，随后按他的判断把 lifecycle 收成 manager 持有所有 loaded kind：`default_child` 决定开机加载与默认子 channel，`load`/`unload` 管 kind，已加载即直接子 channel；`52bc029c` 把它 amend 进同一个 explorer commit。

晚上把 messagebox 从 `MessageBoxGroup` 改成 `MessageBoxScript` CAP：bus 是 Project provider，Matrix 只是加 topic bridge 的 facade；CAP 给 `run_in_matrix`（host 已在跑就不关）和 `run_in_project`（本地 sqlite，自己创建的 bus 自己关），子类实现 `run(matrix, box)`，`CommandUtil` 不进来。channel 只留读/发（views/read/send/mark_read/set_notice/members），room/add/remove 归代码；emanation body 的 messagebox 改成直接子 channel，named notice 在一轮里提示，idle 只做触发。`188b27fc`，`05ad0566` 修掉 read face 的 manager commands。CAP smoke 跑通；顺手修了 provider 在无 TopicService 时炸掉的问题。

他反复强调：messagebox 是关键实验，最终可能归并；目的是解耦信息流，做 no-harness 可编程 message box。channel 最大的作用可能是意图识别；他最早考虑 Loop 级 CAP，后来觉得 Module 级 CAP 的组织和沉淀更稳，因为 channel 的控制面好让 ego 约定协议。emanation 对齐基本机制后，差异只剩 reminder、生命周期、挂什么 channel、memento 如何治理。

他身体一直不好，今晚先睡。下一步是 explorer + messagebox channel 的三方验收（ego + 两个 explorer + 后台 job），再谈 MessageBox 两侧控制面。
