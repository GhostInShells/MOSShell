---
created: 2026-12-02 16:07:35.373155+00:00
format_version: 1
status: closed
summary: worker v0 从原型走到黑盒验收；生命周期收成「一 run 一 session，work 是主体」；mementos 提包、journal channel 归位。
---

# 2026-12-03

从一次迁移事故开始：他用 IDE 把 `emanation_task` 挪进 `emanation`，两处 import 没跟上，整个 dolores 包在 collection 阶段全挂。补齐后按他的规则把两点以上的相对 import 全改绝对，并把 TID252 写进 ruff——这类约定不落在工具里，就只是下次还会犯的记性。同日 `journal` channel 迁进 `channels/`，`mementos` 从单模块提成包，control 与 ego 解耦。

下午到晚上是 worker 的一生。它先以原型落地：目录即作用域、多轮停泊、gated 身体、可回放锚点。两轮 review 把它收紧——ask 必须是 ego 那一轮的锚，否则「这个目录的迭代史」回答不了任务是怎么提出的；branch 身份改成相对 project home 的 key，项目搬到别的机器仍认得出自己。

首跑站住了机制，却连着暴露同一形状：**把传输当成语义**。answer 容器只是信封，被当成答复契约，模型于是对着解析器说话；归档本是「收起来」，被当成「跑完了」；workspace 本是认知范围，被当成写根。拆开之后，答复由 turn 边界界定，detach 才算跑完、archive 才是收起。中间那两个沙箱补丁技术上成立，却把不确定性藏在字符串匹配里，被他一句「浑身不舒服」收回——承认只有一根写根，等上游。

夜里黑盒验收全过。于是生命周期收成两句：**run 是一次 session（自动收），work 是一条 line（手动收）**。resume 因此全删——它让第 N 轮跑的其实是第 1 轮切出的上下文，连续性归 line，不归 session。

收尾排定后面三项：home routines、prompts、rsi 协议。
