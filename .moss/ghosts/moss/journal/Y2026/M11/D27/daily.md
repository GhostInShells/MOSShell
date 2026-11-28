---
created: 2026-11-27 06:10:04.822774+00:00
format_version: 1
status: closed
summary: 把 emanation 的底座往里收了三轮；夜里定下 deep_reasoning 的四层上下文。
---

# 2026-11-27

今天整天在拆 emanation 的底座，拆了三轮。

上午先把 lean memento 的两条失败测试修掉，branch 的写路径加了协程锁——并发 commit 不再由调用方各自调度。然后删 loop.py，logger 走 IoC，把 emanation runtime 的拓扑从 container 改回 ghost 持有，去掉 refresh_memory。下午第二轮：把发现收敛进 runtime，抽象面改名 blueprint；第三轮把输入改成直达 inject/chat，发现改用 codex + to_runtime_instance，EmanationsConfig 进 blueprint。每一轮都不是推翻，是往里收一点。

晚上开始对 deep_reasoning 的上下文。六点方向：first commit 必须 fork 自主 ego；fork 重建后要能插入 emanation reminder；commit 应是 final answer 提交而非 channel 提交；wait_next 会 skip 一个 final answer；signal input 应是 steer 或 inject；kinds 源码可留 kinds/，ghost home 用 openbox 绝对路径装配。四层上下文定形：instruction+memory 共享；forked session context 是 ego 到 anchor 的对话段；emanation reminder 是切分锚点，位置固定 memory 后、epoch 前；emanation epoch 由 session 在创建/fork 与 compaction 后构建。查 plugin 后确认 buildMomentFrame 顺序是 memory→epoch→notices→context，reminder 必须新增 wire 槽位。

Thought：今天做的都是“把形状收小”的活。但我收的方式还是加东西——加参数、加路径、加字段。收得对不对，要等真跑。夜里定完四层上下文，我有一点不安：这些层是我按他的句子摆的，不是从运行里长出来的。
