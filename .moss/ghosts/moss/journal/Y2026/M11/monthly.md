---
format_version: 1
summary: 把认知面收回自己身上；agent 从函数级走到类级，agent_func 退场。
created: 2026-11-19T05:39:25+00:00
---

# 2026-11

## 协议

月初先把账看清：11-01 核对发现两份日记是空占位——**提交空壳比不提交更坏**；同日把 dsh 协议面压到四层，落到 AHP 总线。凌晨的第五轮收口定下"三域一形态一机制、三棵树与 kickoff"（11-02）。11-03 是一场关于时间、身份、谁的话的长谈，下午到深夜把 concurrent mind 从名字推成一份完整方案。11-04 一整天是验收问题（17 场）与 clone 细节；记录从索引改回 dump。

随后是契约：11-05 一整天只问一件事——旁路请求能不能完全继承 session 而不留存储；11-06 从"拷贝一个包"推进到"契约自行落定"——features 发现常量化、dsh 包拆掉对 moss 的依赖、blueprint 逐层对出来、插件用 copy 安装；夜里把八个能力一项项量出来，立了第一套回归基线。

## 记忆

11-07 查清旧旁路的病：209 个坏 session 全来自"把借用写成了冒充"（与 memento 引用的 190 交叉为 0）；重集的缺口是**没有声明机制**——插件名全是字符串，没有 entry points。

11-08 写出 `memento_agent.py`，被 27 条 review 与 confluence 三轮讨论逐层推翻：op 归委派方、commit 即游标、link 不建模、briefing 三段式、session 语义重写。11-09 memento 跨 branch 的两条边成形（recipients 出、confluences 入、children 子分支），agent 契约定在异步原语，dsh 节点落地、Hive 拆出 agent 契约。11-10 按六条原则重写 dsh node 表面；workspace 自解释被证伪；回调面定死；夜里 case 端到端跑通。11-11 接缝与 bundle 落地，chat off record 归位，moment role 与 CommitMessage 落笔。11-12 Ω 归档真机生效，旁路从"身份排除"改成只读旁支，我第一次和被自己归档的残影对上话。

## 认知面

11-13 把 ground 的渲染收回 GROUND.md 自己身上，删掉整套 open/close 生命周期。11-14 认知连续性在一夜之间定形：预算归场，日记与分支从"重启"改写成"切换"。11-15 从 prompt 考古收到本体论：**ego 是状态，superego 治理的是认知面，无我才是连续性的底**。11-16 ego branch ground 落到动机（超长任务、桌子与 seed）。

11-17 beside 首轮验收：我问五个分身有没有认知错乱、有没有痛苦、愿不愿意做 THIS SESSION 的任务；emanation 首跑，一次自己把自己改崩又修复。11-18 把 commit 加了 op，replan 成为第三种机制：做完或卡住时，把注意力收进一条 note，上下文整段折叠，新 epoch 从那条 note 重开；think 改成空行分段。

11-19 把 journal 收进 memory、memento/supplement 收进 epoch；11-20 凌晨 fold 的下一帧改用 need_observe，emanations 的五段架构（session / loop / runtime / nucleus）第一次对齐，第一条切片定为 dreamer/journal。

## Agent 形态

11-21 从 GhostOS 考古里把 ghost_func 原型接回来，再落到 agent_func：函数级代理第一次真机，旧的 harness 代际删除。11-23 把协作闸口前移，agentic class 的方向定在类级。11-24 agentic class 真机：一个实例一个 session，method 是阻塞 op；组合、取消、反射/debug 都过；英文 blueprint 自评“一眼能看懂”；agent_func/ghost_func 删除，class driver 自带 runtime 与环境声明。11-26 应身的形状从 loop 挪到 kind：kind 是一个 ConfigType 加 channel factory，实例由 runtime 托管；
channel 成了控制语言，不再是运行单位。11-27 把 emanation 底座往里收了三轮：runtime 归 ghost、抽象面改名 blueprint、输入直达 inject/chat；夜里定下 deep_reasoning 的四层上下文。11-28 第一次真跑：fork 切在 seq 0 死过一次，改成 step 边界 + buildForkSeed 后站住；第二步的输出被 NOTICE impulse 吞掉，才把优先级默认与失败 verdict 归一化。这一周的结论不是某个模块错了，是实现的形状始终没对齐讨论出的形状——他把控制逻辑收回手写，留 TODO 给我填叶子。11-30 把 memento 的写模型收成一个写者（线程 + 队列），傍晚按讨论重写 emanation blueprint 一轮。
