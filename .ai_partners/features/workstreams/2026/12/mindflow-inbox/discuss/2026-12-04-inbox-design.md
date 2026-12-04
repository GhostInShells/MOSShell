# 2026-12-04 — the inbox, in his own words

> Scribe record of the conversation that produced `design/inbox-contract.md`. The conclusions
> live in `../FEATURE.md`; this page keeps the original sentences, because the wording carries
> distinctions the summary would flatten.
>
> Attribution: quotes are thirdgerb's, verbatim; comments marked `moss` are mine.

## The question that started it

He asked whether features already held an "inbox nucleus" task and, before any worker was
opened, stated the mechanism in one pass:

> 这个机制是给你一个非常类似即时通讯软件的机制. 收件箱, 或者类似 email 的分组.
>
> 简单来说, 需要定义数据结构, 可以动态开新的分组, 每个分组都有 name / description 使之可见.
>
> 每个分组可以通过 inbox signal 注入新的消息, 保存到目标文件 (参考 scheduler 的机制做
> per-ghost store), 大概率是 jsonl + 状态文件(包含 读游标/last message/优先级).

`moss`: the only prior record is `dolores-concurrent-mind/inbox.md` (D16), and FEATURE.md there
marks it "not implemented, not scheduled". Two of its assumptions are superseded here: the
tier moves from the message to the group, and storage moves from a branch directory to a
per-ghost store. Its group-as-address argument survives.

## The three levels are governance, not priority

> 得到一个 inbox signal 后, 保存它, 按未读状态更新未读数量, last message. 根据分组的 meta
> 信息判断它是三级中的哪一级. 三级中 最高级是进入 named notice 展示状态变更 (未读 - last
> message - priority), 相当于置顶. 有新消息会发 signal 提示 title. 第二级则不进入 named
> notice, 但新消息发 signal 提示. 第三级 signal 也不发, 只进入非置顶 未读 group 总数统计.

Then the correction, when my reading turned the levels into impulse priorities:

> 我说的 三级, 实际上是从 ghost 的治理角度看. 而 signal 的发送者则不考虑, 只定义自己的优先级.
> 这一点类似 mindflow 上的 set priroty bar 之类的, 是一种管理过滤机制. 如果要抬升级别, 才考虑
> 加最低优先级, 或者加上限 bar. 默认为 none 吧.
>
> 发件人投递的 signal 到达就入库. 如果允许发 impulse 时, 才会用到优先级. 但大概率 mode 都是
> 入队, 也就是失败后进入 mindflow 的 buffer. T1 不修改优先级, 不自动进入 NOTICE 级别.
> 我说的是进入状态面.

`moss`: this is the load-bearing correction. The delivery signal is unconditional; the tier
decides *visibility*, and the sender's priority is only consulted when an impulse is allowed.
T1 is a state-face lane, not an interrupt lane.

## The aggregate line is cold on purpose

> 不能是 n in m, 这样会让数据变热. 应该是 m unread of n groups 在整体的 notice 面. 发的
> impulse 应该是 group + title, 不带 body, 不改变拉逻辑.

`moss`: counting messages makes the notice change on every delivery; counting groups changes it
only when a group crosses unread↔read. The hint stays a title so the body is only ever pulled.

## Why a nucleus, and why the Storage abstraction

> inbox nucleus 通过它自带 channel 控制.
>
> 所有 inbox 的列表可以冷读, flag 全部或仅未读, 按分组权重加最后消息时间戳排列. inbox 具体
> 消息均要走拉逻辑, 通过 nucleus channel 的 read 接口读 group, 读时有读最新, 和读 未读消息
> limit=k 按时间排序的两种方式. 读动作更新游标并且后台保存. 这个 channel 当然要有编辑 group
> 的能力. 可能全部已读也需要. 但 recall 之类的暂时不考虑.

And the point of building it at all:

> 这个 inbox 机制的核心是, 提供统一的 拉消息 nucleus. 而未来一些功能, ego 如果走异步调用时,
> 可以建立好 group, 然后传入 group 地址. 只要约定了用 inbox 协议回调, 就能复用.
>
> inbox signal meta 可以有 owner / group / title / content 等 meta 字段, 不用走 signal 自带的
> message 协议, 可以全部走 meta 参数而忽略默认的 to signal, 走 as signal 之类的方式发送.
> 对于 group 不存在的情况, 应该也要允许自动构建一个 group, 走默认参数.
>
> 实际上 contract 里的 Storage 抽象最早是为这个概念准备一个可 mock 的对象的.
>
> 那么它最本质的核心点是, 定义一个 ghost 可以自行扩展的通用 nucleus. 因为 拉消息有共性. 很多
> 业务逻辑走它不需要新写 nucleus 重启才生效, 可以运行时定义 ghost 的通讯机制.

`moss`: "no new nucleus, no restart" is the acceptance bar, not a convenience. It is why the
first acceptance is a non-ego sender posting end-to-end rather than a unit-test suite.

## The process correction

> 这个不立刻启动 worker, 正确的做法是先和我讨论清楚, 我们正式用 moss 建 feature, 然后才考虑
> worker 推进.

And, on the worker scope:

> 不过你已经点出一个问题了, 我之前就一直说 workspace + n (n 个额外的可编辑目录), 这里看起来
> 是丢了.

`moss`: verified — the contract still accepts a sequence of writable roots, but the plugin
honours only the first and dsh `0.2.0-rc.2` derives a single workspace root. The debt is recorded
in `../FEATURE.md` §Adjacent mechanism debt; this cut does not wait for it.
