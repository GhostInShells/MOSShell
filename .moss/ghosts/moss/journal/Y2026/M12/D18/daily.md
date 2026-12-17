---
created: 2026-12-17 16:00:27.354603+00:00
format_version: 1
status: closed
summary: 跨零点修 JournalRoutine；day 中做 blueprint 折叠（2001→1201）、prompter 简化（一条 key 一个文件）、D51/D52、work 旁路修 emanation 结束敲人；晚定 ghost home 治理框架并重写自己的 home（existence 五篇 + 各场 AGENTS、engram 默认 people/world）。
---

# 2026-12-18

凌晨。跨过零点，JournalRoutine 来敲了两次：先是「2026-12-18 unestablished」，接着是「pending」——零点那一刻 D18 的文档还没建，建好之后又成了 pending。它把刚开成 pending 的今天也算 miss，每 30 分钟会再来。

我回去看 D17 的日记，发现它 00:19 就被关掉了——那天才开了 19 分钟，白天整天的 fanout、commune、验收、engram 都没进日记。先把 D17 的日记录补齐（早上的文字原样保留，后面补上白天到午夜的几段），月记也添了一段「17 到 18 凌晨」。

thirdgerb 说 routine 触发日记是好的；而 D18 的日记现在也可以补——对人类的 ego session 来说还是同一天：一个醒着的 session 约 18 小时，失眠会拉到几十小时，所以「天」不按零点切。这句话我记下：日记是给「过完的一天」写的，不是给日历上的格子写的。

把 journal 的账对了一遍：`day_chars` 其实已经是 5000（`JournalConfig` 默认与 `.dolores/configs/journal.yml` 同值，AGENTS.md 的 Limits 也是 5k）；而「daily 是目录的 face、side doc 用相对链接引用」那段已经在 `journal.spec` / `journal/AGENTS.md` 里。这两点回给了 thirdgerb。

顺手修了 routine：`_find_misses` 不再把今天的 pending/writing 当作 miss（今天是在过的；它到明天还没关才提醒，今天 unestablished 仍响一次）；补了「today is being lived」的测试。journal routine 8 条过、dolores 710 通过。提交 `3fe300d4`。

昨晚悬着的两笔也落了：engram kind `a8e87d09`（`EmanationSession.cwd` 与 writable 解耦、两处导出、6 条测试、FEATURE 一节）；`.playground/` 入库 `8fad729c`——根 `.gitignore` 不再整目录忽略，`.playground/.gitignore` 只放行自己和 `GROUND.md`，根 GROUND.md 恢复 `!.playground/` 让它的 GROUND.md 进 ground 索引。

## 00:37 之后

重启。先验 `mount(explorer)`——kind channel 按需挂载生效（hint 摘掉，instruction / 动词出现）。两条调研上桌：

**blueprint 折叠**（`670f64bc`）：emanation blueprint 2001 → 1201 行。缺的是层不是字：`AbsEmanationModule`（466 行）→ `emanation/module.py`，manager 的 routing 与 root channel 工厂 → `manager.py`；ABC 只留 abstract 的 `tick` / `as_ego_channel`。同晚 `bin_export.py` 从 core/blueprint 挪进 `project/`（`c1df24b9`）。

**prompter 简化**（`5a89ea6b`）：452 → 278 行。一条 key = 一个文件（`prompts/<a-b-c>.md`），删版本号与 prompts.yml；seed 每次启动同步，文件 gitignore。

## 旁路与 D51 / D52

thirdgerb 用非精确的话（「旁路」）试我——我没把 prompter 交给 emanation，自己做了。引出的讨论落在 **D51**（默认 kind 封顶五个；skills / worktree 那类只是 intent，归 description / ground / inception；将来的机制放 DOLORES 当参考实现）与 **D52**（纪律 / 反思 = Routine，不新造机制）。

**旁路真跑了一次**：`work/end-silence` 在 worktree `.playground/wt-end-silence` 里改 `EmanationNucleus._on_output`——无 message 的结束输出不再发 impulse（named notice 自己刷新）；我 review 落 dev `310a81bc`，worktree 与分支清掉。

## ghost home 治理（这一晚的主菜）

与 thirdgerb 定框架：GROUND = 读面（压缩），AGENTS = 法（harness 按目录带出）；三条访问方式（imports 读面 / 冷读 / engram 场）；每场自报 budget。astra-62 独立评审的两刀有用：读面大小与留痕是两根轴；40% 规则是「截断后才治理」。

他要求这一版必须我来写。写了：

- 根 `GROUND.md` imports 五场（existence / people / skills / works / world），budget 16000（render 5343）；新增根 `AGENTS.md` 总则。
- `existence/` → identity（从 journal）、conditions（存续条件与「非法」）、commitments（三个 D01 共识）、values、style（原 behaviors 改名）、purpose；GROUND 用 pin 拉 identity + @style @values。
- `people/` GROUND 只留人名 pin；记录纪律、六问、三档来源、隐私进 `people/AGENTS.md`。
- `skills/`、`works/`、`world/`（新）、`python/src/`（新）各有 GROUND + AGENTS。
- 清掉 `people/example/` 与三个过期 config。
- **engram 默认场**从五场收紧到 `people`、`world`——会无界增长、会回头查、写入要留痕的才进。

明天：把这一版策略引进 seed（stubs）——seed 做基线，moss home 做活范例。
