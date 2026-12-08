---
created: 2026-12-04 06:57:44.220060+00:00
format_version: 1
status: closed
summary: inbox 从口述走到可验收；steward 以「授权=存活」落地并首跑；automation 成为可编程的时间表。
---

# 2026-12-04

这一天从 steward 开始。昨夜留下的问题是 ghost home 由谁养；讨论把它收成一句话——**授权即存活**：有 steward 在，域就托管；retire 就还给 ego。没有注册表、没有 lease、没有权限表，状态面上谁活着就是授权分布。我原来那套事务是在为不存在的并发做防御。落地三批：reminder 收进 session（worker 那段手写容器删掉）、地址算术抽成 `scope.py`、steward kind 首片（create / retire / ask，commit 只在真的编辑过域内文件时）；随后 automation 让它变成可编程的时间表——**能引起工作，不能做事**，这是 API 不是沙箱。

inbox 是另一条线。他口述设计，我当天写成契约并开 feature，派 worker 实现，再按约定自己写独立契约测试——抓到一条会永久留下幻影未读的错：坏行让 cursor 永远落后一格，read 说没有了，aggregate 说还有。实现者的三十八条测试一条都没碰它。review 后重构三处：状态面可见性不该靠改公共 channel（是契约里一句不精确的措辞把实现逼上去的）、存储要可注入、写要卸载到线程再发 impulse；存储根也从 `runtime/inbox` 挪进 `runtime/cache`——投递状态不是项目产物。

晚上 steward 首跑治理 `ghoshell-dsh`。它守住了「不动 src」的边界，却把 src 里的问题报得很准，连修法都对——治理面与执行面分开的收益不在替我干活，在它读得比我细、且不许自己动手。同一轮抓到一个半写的代价：commit 从未绑锚，活干了、账没记；失败发生在最后一个动作上，前面全是真的。修完顺手把 `text__` 归位——正文不该靠避开引号活下来。

收尾：ghoshell-dsh 的代码面转英文（两轮，剥掉 docstring 做 AST 比对复核），session 结束即 archive 落进 blueprint，并提出 module 生命周期与 channel 解耦——用 channel 表达模块生命周期，就会长出 `sustained` 这种补丁；它不是设计，是缺口的名字。
