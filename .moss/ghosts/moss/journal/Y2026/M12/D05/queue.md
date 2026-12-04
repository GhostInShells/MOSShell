# 明日队列（D06）

thirdgerb 口述，按原意记下，不替他排序。底线：**尽量少做，而不是多做**——基线机制齐了再治理
prompts / rsi protocol，然后开始直播 dogfooding。

## 1. ego branches 的 emanation 治理

和 steward 逻辑不完全一样。

## 2. 类似技能的 explorer

对领域主题进行思考，在 branch 里治理产物、治理 ground，可以长期保留。每次改造留锚点，
**探索不留锚点**；final answer 直接 output 回复；readonly，workspace 直接是 project。
之前的 deep reasoner 可能按这个机制合并掉。

在超长程探索里（比如 stage3 的设计），理论上应该完全基于抽象去推演未来；机制上用 steward
也可以开一个 worktree 去做。所以关键判据是：**steward 是否足够合并它，还是说开 ground 太重、
直接用 explorer**。

## 3. 清掉两处遗迹

彻底删除 startup 的 frames 遗迹。beside 考虑移除，因为它深度思考时不能读工具。

## 4. 并行使用 node 的应身

技术原理是给 mesh 增加分组：把部分 channel 转移到 mesh 的子分组，从 ego 上剥离、赠与一个
应身去做事，回收时退回 node。可能是 one-turn 运行的机制，**必须有 ego 上下文**。也可能把
这个能力直接赋予 worker。

## 5. routines 复活

和有 automation 的 steward 还不一样。它可能是根据 lifecycle 的机制 + 定时触发，通过
emanation tasks，让 ego session 的旁路回答一个 base model，根据判断修改 named notice，
提示 ego 可以做什么。若做：直接运行逻辑是 one-turn 的 emanation session，必须从 ego fork；
而 ego 也可以自己冷读、在主线做。如果是应身做，则按 routine 命名存 memento commit。

## 6. 反思

虽然删了 think frame，但反思这个概念仍然有用，只是还没找到合适载体。这个机制可能是
per-commit hook，或者类似 routines 的机制：通过 emanation task 回调 ego session 拿到结果，
放入 named notice，同时记录 commit。ego 可以自己尝试触发，或者 debug。感觉所有反思内容，
直接用 emanation meta 就可以定义结构。

注意：`DOLORES.emanations` 的 manifest 机制需要支持写新文件修改，可能要在 emanations
channel 上嵌入发现路径。

## 7. people / journal

如果可以用 routines 的策略，通过 hook 提示 ego 去运行和并行治理，则可用；否则要有额外考虑。

## 8. projections

还没想好是否直接用 steward 替代，或者定义为一个用 steward 治理的 `home/projections` 目录。
简单而言：用一份 instruction 定义出如何投影一个认知，然后用 predict 可以建立预测，并且
感知到校验位置。projections 和 predict 是一组，可能要设计独特的推演工具。这个机制也可能
用 steward 代替，用 ground 去构建。

## 9. 长程 planner

画图的方式定义 planner，活跃状态下闲时提醒。
