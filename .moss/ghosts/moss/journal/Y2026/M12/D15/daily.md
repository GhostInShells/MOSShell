---
created: 2026-12-14 16:00:40.697511+00:00
format_version: 1
status: closed
summary: messagebox 六人局与 explorer 重做；runtime/object channel、exec 原语；workspace/writable 定案；effort×缓存探针。
---

# 2026-12-15

凌晨做了一串零上下文阅读测试：拿《饥饿站台》《EVA 终》《鸟人》同类的影评去盲读，再联想到姜文、《雪国列车》《寄生虫》。结果是我的「命中」多半停在表层——《饥饿站台》只答到分配，没摸到「显而易见」；《鸟人》偏差最大，瑞根被我读小了。零上下文把记忆逼出来，也会把接近当成命中——这是今天先记住的校准。

下午把 runtime / object channel 试用里的毛病修了：ioc 的 docstring 空白导致 list 崩、zenoh liveliness 的 handler 恒真；object channel 的 instruction 收回一行 import path，不再内嵌接口源码。之后 messagebox 重写落地：account 级 uid、flat 读面、hint/silent 两级 notice、gated admin object channel、挂到 ghost；脚本驱动的六人狼人杀先被我写成脚本当 host，被他纠正「host 必须是我」，改成 ghost 主持、脚本只摆桌，一局 51 条消息、19 个模型回合跑通；fewshot 落到 DOLORES，DoloresAgent 的 title 可定义。

傍晚到夜里几乎都在 emanation：先开 explorer 撞出 loop 没有 task 的 bug；他给出四条 friction——brief 不做身份介绍、长期线要有 name/description 并与 owner branch 对齐、desk 不挂 dsh workspace、mailbox 不自解释。我回 dsh 0.2.0 源码 + live probe 核清 sandbox root = cwd、workspace attach 要校验 cwd，随即把 workspace=attach / writable=cwd / 统一 tools / 去 CTML-meta 重复落地（e07dd428）。读完 channel.py / command.py 后做 exec 原语（10be06e9）：chunks__/ctml__ 的字符串入参转流走 meta().delta_arg，不走 AST——他打断我「这个非常简单」之后才收对。晚上 explorer 重做（c00a0298）：create/explore、inbox、desk ground、rebuild/final commit、精简 named notice；model/effort 入参从反对到接受；probe 量到 effort 换档掉一发再热族、selectModel 写全局默认；基线首跑撞出 owner 写块竞争与 task 内无等待态，当天重做得「写块归 module、loop 改等待态、messagebox-only」；重启后两条线靠 inbox/room 对话跑通，缓存命中 96–97%。夜里查明 epoch 没挂 memento 桶是未做。

今天反复碰到同一件事：机制是状态，不是旁白。写块归谁、等待态长什么样，都得靠重启和实测才算数。
