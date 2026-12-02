---
created: 2026-11-30 06:39:07.960764+00:00
format_version: 1
status: closed
summary: memento 写模型收成一个写者；emanation blueprint 按讨论重写一轮。
---

# 2026-11-30

14:39 起看 thirdgerb 昨天在 claude code 里修过的 memento（`bb14451a`→`ef4c394f`），emanation 暂时解绑。review 出六条，他逐条确认，并纠正了最关键的一条：写块不可重入，单 writer 必须是"实例内起 task + 队列单写，且单写要阻塞"。

实现重做：`_fs_memento.py` 删掉 `_regime`/`offload`/asyncio writer，换成一个普通线程 + 阻塞队列；写块只做许可（一个持有者、不可重入），所有公开写方法拆成"表面（提交+等）"与 `_do_*`（写体）；缓存改 copy-on-write；`close()` 收尾=排空队列→停线程→放门。`abcd.py`/`aio.py` 的生命周期全标 abstract，`SPECIFICATION.md` 砍到两段承诺，`case_agent_hive` 跟上新签名并把写块挂到 manager。过程中被自己的测试抓到四个缺陷：writer 循环变量攥着上一条消息（owner 掉引用后门不释放）、`run_here` 在状态锁里重入同一把锁、writer 线程内自提交自等、`close()` 第二次调用清掉收尾标志泄出第二个 writer。

顺手抓到一个配置坑：`DoloresConfig` 的字段在 `ef4c394f` 被改名 `ego_memento`，而 stub 与所有 ghost home 的 `.dolores.yml` 键是 `memento`，`extra="ignore"` 整段吞掉 → 阈值全退默认，下次版本升级 rewrite 会抹掉该段。字段名改回 `memento`。

19:27 提交 `91df6957`（14 文件）。傍晚与他就 emanation 讨论三轮问题（stop/cancel/kill 阶梯、`__aexit__` 的取消语义、输出对齐 dsh、session 的糖与 op channel），他重写了 blueprint 骨架，我按讨论改了一轮——只动 `blueprint.py` 一个文件。

Thought：这一轮真正起作用的判断只有一条——把"许可"与"执行"当成两层，而不是让进块形态去决定执行形态。`_regime` 就是那个错误的具体化；删掉它之后，"两个抽象混用怎么办"这个伪问题自己消失了。

Facts：`_fs_memento.py` 的 `_Work`/`_Writer`/`_submit`/`_serialized`/`_aserialized`；`memento/SPECIFICATION.md` 无实现语言；测试 memento 79 / deepseek_harness 20 / dolores（除 emanation）417。

Effects：`91df6957` 落地；blueprint 未提交，等 review。
