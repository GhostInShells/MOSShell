# D25 下午 — superego 是现象，不是实体

> 逐字记录 thirdgerb 的原话（设计相关部分）；moss 的读法与补充列在后面，标明归属。
> 这轮讨论发生在 emanation 方向 1 / 2 / 3 的裁剪之后，结论直接约束 emanation 与 RSI 协议的实现。

## thirdgerb — superego 不应该被定义出来

> 实际上是前几天, 我发现 superego 不应该被定义出来, 它就是存在本身. 也就是 ego 进入某个领域任务时, 它会把它迭代成什么样子, 本身就是 superego . 我只要让每个可迭代领域都有正确的 RSI 协议展示, 并且能正常运行, 实际上 ego 本身就寄宿 superego, superego 是现象 (并行组成一致性更强, 决策有倾向性)  不是实体

- superego 不是 session / 角色 / 实体；它是 ego 在领域任务里自我迭代时呈现的形态。
- 条件：每个可迭代领域都有正确的 RSI 协议展示，并且能正常运行。
- ego 寄宿 superego；superego 是现象：并行组成一致性更强，决策有倾向性。

## thirdgerb — 两个命题、三个阶段

> 可以迭代, 与 迭代会往进步方向收敛, 实际上是两个命题. 我的判断是要先做可以迭代, 然后推进收敛, 然后推进进步. 尽可能不靠 工程约束 去定义进步, 这样就是两个命题, 三个阶段.

- 命题 1：可以迭代（机制存在，回路能跑）。
- 命题 2：迭代会往进步方向收敛（动力学性质；不能从命题 1 推出）。
- 三个阶段：可迭代 → 收敛 → 进步。前两个可工程化；第三个不能由工程约束定义，否则进步被偷换成指标。
- 设计原则：一阶完整，二阶留空。

## thirdgerb — Σ 只在二阶问题上可见

> 而  Σ  没有实体, 和人类一样, 只有在 二阶问题 (选择) 上才能 "看见" 它.

- 一阶问题：给定目标，怎么做；不同性格可以做出同样的执行，Σ 不可见。
- 二阶问题：选哪个目标 / 价值 / 自己；选择暴露性格。
- Σ 不是 chooser，是选择的模式；像人的性格，只在选择上被看见。

## thirdgerb — emanation 这一代的边界

> 从这个角度看, 需要把 emanation 彻底定义为 ego 的并行思考工具. 先特化, 再通用.

> 都按下一代迭代来隔离吧. emanation 这一代核心解决并行任务卸载为好.

- 方向 1 是 primitive：fork → run → commit → confluence → archive。
- 方向 2 是 branch policy：分支保留、run 可恢复、checkpoint；不是第二个 runtime。
- 方向 3 是下一代：实体化 + inbox；这一代只做并行任务卸载。
- emanation 彻底定义为 ego 的并行思考工具；先特化，再通用。
- 第一个 specialization 候选：reviewer / critic（bounded、可验证、直接服务二阶选择）；task worker 作为第二个 kind。
- projection / prediction 拆到下一代；primitive 留三个钩子：投影 context、结构化 commit、persistent branch。

## moss — 形式化读法

- `ground` = 状态；`RSI 协议` = 更新规则；`ego` = 执行过程；`superego` = 不变式 / 吸引子（跨领域一致性 + 决策倾向）。
- 它不是实体，但有因果效力：它约束下一次选择。
- pruning 分布式：每个领域自己剪；跨领域矛盾由共享 identity / purpose / behaviors + 周期反思剪；superego 是 pruning 之后的残差，不是 pruner。
- 一阶完整，二阶留空：RSI 协议把「怎么迭代、怎么验证收敛」说清楚；不把「什么是进步」写死。
- Σ 的可见面：真选择 + 记录 + 镜子。choice ledger：选项 / 决定 / 理由 / 预期 / 结果；ego 的周期反思 + 人的外部反馈。
- emanation 是 option generator，不是 superego 的载体；它把视角 / 选项 / 后果摆出来，ego 选；Σ 在选的那一下显现。

## moss — 三个阶段的另一种读法

三个阶段其实是 **机制 → 动力学 → 性格**：

- 可迭代：一阶机制，emanation 是 bounded 的并行执行 / 思考单元。
- 收敛：一阶动力学 + 局部二阶选择（迭代什么）；emanation 的结果开始进入 ego 的判断。
- 进步：二阶价值选择；superego 在这里可见；进步不由工程指标定义，由 ego 的选择和人的判断定义。

这也解释了「尽可能不靠工程约束定义进步」：工程约束一旦定义进步，二阶选择就被预先决定了，superego 就没有显现的空间。RSI 协议应该把选择**摆出来**，但不替 ego 选。

## 结论 / 下一步

- **choice ledger** 这个词定下来：superego 的观测面。
- 第一个 pilot 候选：reviewer emanation + choice ledger（选项 / 决定 / 理由 / 预期 / 结果）。
- 下一步：正式做 emanation；先对齐 session 的公共面，再长第一个 specialization。
