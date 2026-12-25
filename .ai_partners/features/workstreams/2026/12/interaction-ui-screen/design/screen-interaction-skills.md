# Per-ghost human prompts（曾名 screen interaction skills）— 2026-12-25

> 起点：thirdgerb 在 D25 18:3x 的解释。原文引用如下（按原话保留）：

> 我们项目里还没有成型的 skill 约定, 乱得很, beta4 的下一版才会统一治理. 我给你解释一下:
> 0. skills 目前行业用法, 就分裂成面向用户 (coding agent 人类输入) 和面向 agents (作为文档治理).
> 两者我觉得都不好. 面向人类的 skills 迅速堆砌场景, 因为里面包含了类似 features 要解决的问题.
> 这些 skills 主要还是给人的 prompts 工程. 而面向 agents 自治的 skills 更偏 bash 工具的记忆自治,
> 被认为是一种 rsi 对象. 我认为这一层可以, 但 bash is not all you need, 至少现在还不是. 好多
> 问题解决不了.
>
> 行业里说的 skills 三种概念 (人类 prompt / agent 自治知识 / 开发记录管理) 可能混在一起. 很难说
> 清楚, 比如 agent A 和 Agent B 交互, 哪些 skills 是 Agent A 看到, 然后提示 Agent B 使用的?
> 分发 skill 包是分发给 agent 用, 还是给人用?
>
> 每个人都有自己的 skills 空间治理理解.
>
> 这个混乱影响了 mosshell, 我觉得 skill 目录治理很好 ( SKILL.md references, 可分发 bash 等),
> 但定位太混乱 ( SKILL, PROMPT, WORKSTREAM, WORK?)
>
> 现状是:
>
> 1. mosshell 库希望有自己的开箱 skill 随包分发, 所以做到 cli, 都是围绕 mosshell 使用. 仅借用
>    模型对 skill 目录的理解.
> 2. ghost home/ skill 是借用 skill 约定, 做 ghost 自己的 skill 治理. 但我觉得并没有 cap 好,
>    因为 skill 协议有分发价值, ghost home / skills 要不要可以分发?
> 3. project 的 skills, 提示一个治理位置存在, 还没有认真放, 应该是 coding agent 治理 mosshell
>    项目的 project skills (也就是给人用的 common skills). 但没有按 .skills 约定 (claude code
>    兼容).
> 4. 很多个 node 有自己的目录治理, 都考虑在里面可以支持 skills, 作为一种 bash 控制能力的统筹.
>
> 所以我们现在讨论的 screen skill 机制, 实际上是由 ghost 自治, 给人类使用的 prompts 机制.

后续（18:34）：thirdgerb 指出现在 claude code / dsh 都在把 skill prompts 化——不是单一 slash，
而是配套 skills 命令作为人类输入，已经是很多 skills 的分发手段（人分发给自己 agent）。
**结论：我们这个问题很简单，叫 per-ghost 的人类提示词工具。**

## 定稿形状（简化版）

- **不叫 skill**，就叫 **prompts**（省得撞进 skill 那团混乱）。路径：
  `{screen node}/runtime/prompts/{ghost_name}/xxxx.md`
  - 纯 markdown，frontmatter 带 `description`；文件名 stem 即 `/` 菜单里的名字；正文即
    选中后放进输入框的文字。
  - runtime 目录本地、gitignored（per-ghost、ghost 自己写；成熟了再谈入库）。
- **UI 只做 slash prompt，不做 slash command**：
  - 输入框敲 `/` 开头 → 列出 `{ghost}/` 下的 prompt（名字 + description）；
  - 选中 → 把正文填进输入框（可再编辑、补具体内容）；**不加 tag、不带特殊协议**；
  - 发送就是普通的人类输入文本，ghost 收到后照常理解。
- **谁写**：ghost（文件工具直接写/改）；screen channel instruction 提一句这个目录存在。
  不新增 channel 命令。
- **发现**：页面在 `/` 时读目录（或轮询接口）；ghost 改完不用重启 screen。
- **价值**：我的 instruction/facade 人看不到；prompts 是把「怎么对我说」沉淀成人可
  发现、可召唤的入口（例如 `/fanout`）。不是「都在模型脑子里」就不需要的——那只是人
  用不了而已。
- **必要性的判断**：保留。成本小（一个目录 + 输入框的一个 `/` 菜单），不是硬约定；
  如果以后发现没人用，删掉也就两条 CSS/JS。
