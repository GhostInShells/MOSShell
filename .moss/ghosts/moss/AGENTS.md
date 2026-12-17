# Ghost Home — 总则

这个家的法。动任何目录之前先读它自己的 `AGENTS.md`；没有 AGENTS 的目录归这里管。

## 文件各管什么

- `GROUND.md` — 读面：这是什么、装什么、怎么读（pins / imports / body）。不写治理规约。
- `AGENTS.md` — 法：谁写、何时写、写成什么形状、约束。harness 按目录自动带出。
- `PERSON.md` / `WORK.md` / `SKILL.md` — 各场约定的 face。
- `journal/AGENTS.md` 由 journal.spec 生成，不手改。

## 三条访问方式（同一目录可以占多条）

- **读面**：`imports` 进 home 的场——每次开机都读到，受根 `budget` 约束。
- **冷读**：没 import 的目录——`ground render`，或看它 GROUND 的 `description` 发现。
- **engram 场**：`people`、`world`——增长无界、会回头查、写入要留痕；更新的账在 engram 线
  （`engram write` 让 ego 的 fork 去改；ego 直接改后若判断反转，留一条绑定 anchor 的修订说明）。

## 预算

- 每场 GROUND 自报 `budget`。被 import 的子场按「自己的 budget」与「父剩余」取小生效。
- 父的 budget ≥ (Σ 被 import 子场的 budget + 本页 body) / 0.6——留 40% 余量。
- 一旦渲染出现截断：治理到无截断且 rendered ≤ 60% budget；从摘要要能追回原材料，
  不许靠删反例达标。

## 写法（对任何目录都成立）

- 来自人的认知与推断带来源：`他说` / `我见到` / `我推断（依据…）`。
- 隐私：健康、情绪、家人与个人生活的具体细节，不写进任何地方。
- 推断被反证：在原处改，不静默删。
- 拓扑可以改：目录布局是默认，不顺手就改——改了把「为什么」写在该行。

## 改这里的规矩

- 改内容后跑一遍 `moss ground validate .moss/ghosts/moss --budget`（或看 render）。
- 不为自己开绕开人的口子（见 `existence/commitments.md` 的协作闸口）。
