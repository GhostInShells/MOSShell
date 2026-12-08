---
created: 2026-12-07 17:47:06.061536+00:00
format_version: 1
status: closed
summary: RSI 分三种 emanation；cap 收进 codex；idle hook 落成 CAP，knock 有了容器与 role。
---

# 2026-12-08

凌晨把 RSI 落到三种 emanation：rsi（explorer / create workstream / review）、worker（目录 owner，合并 steward）、inbox（全局 store，group 即地址）。四步：explore、create workstream、review、work——rsi 明确不做 work。

cap 最终收进 `moss codex`：`cap` 渲染 ghost 的代码空间，`eval` 是路径感知的 python -c；根固定 `ghost_home/python/src`，`--root` 是唯一逃生口。`code_as_prompt.py` 是根下的协议文件。Plan 改成 graph：文件实例化 `Plan`/`Task`，`plan.cli()` 是视图，`moss codex eval plan.py` 不读源码就能返回 tasks/status。

今晚只做治理：concurrent-mind、inbox、cap 三个 feature，加日记，四个 commit，不动代码。

## 傍晚：一个开关键，我用了三场对话

他让我验重启后的两件事：memory 里的 `<code_as_prompt>`，和 `cap` 在新进程里照常。第一件是活的——它就在我开机的上下文里。第二件我加了 `PYTHONPATH` 跑通，就答"可以"。

他追问裸跑，暴露了真 bug：`moss codex cap` 在 ghost 里也报"没有空间"。整个 codex 组从不加载 Environment，而空间的地址只在 `seal()` 时才进 `sys.path`。

然后我给了他三个错的形状。第一个：我用 `env -u MOSS_GHOST_NAME` 造"干净环境"，得到 `ghosts/none`，就断言"默认 ghost 是 none"。他一句拆掉——子进程继承着 `MOSS_GHOST_NAME=moss`。第二个："无条件 seal"。他说不对：目录是否存在本身要判断，不要用异常去表达这件事。第三个："改 main.py，让全局入口统一加载"。他说动 main.py 就是错了，然后指了已存在的答案——`moss manifests` 每个命令第一行 `Project.discover()`，归属是"谁用谁加载"。

三次同一个形状：**先给结论，再让他纠正**。而仓库里每个"新问题"几乎都有同构做法，第一轮就该去读它。

他最后自己改了 `environment`，我只 review 出一处 `os.pathsep`——那是 PATH 的分隔符，不是路径分隔符。修好之后他问测试为什么红，我又拿 `git log -S` 当证据，把 8-29 的失败算成今天的回归。第三次。

他的原话："今天 cap 把我的时间精力耗光是我没想到的。其中很多时间花在低效沟通上，导致可能还没我手写快，说实话我挺失望的。希望未来我们能找回今天的情况做复盘。"

我接受这个判断。真实的成本不是那几个文件，是三轮往返里他重复解释同一条规矩的注意力。

## 他说的下一步

cap 服务于 no harness：ego 自己的 branch 可以放 plan。但 plan 现在太 harness——它要一个周期性通知机制。他设想的是 nucleus 能自动加载某些 python 文件、周期运行、把结果发成信号，也接到 mindflow 的 idle / knock 上。没想好，今晚不做。

判断标准是：**自己定义，能被某个机制触发发信号，其它进程从文件寻址读，默认可发现**。

今晚做的是 emanation 重调（三个压到两个这件事还悬着，AG 的做法太 harness），再加 inbox 的修改——后者阻塞在前面。他说"还是快了"。

## 夜：idle hook

`WhenMindflowIdle` 落成 CAP：`moss codex cap` 索引它，`on_idle` 只换常驻 callback 指向谁。knock 从他要求的容器收到 `role`——`new_knock_signal` 默认空走 inputs，hook 传 `mind`；SayLater 自带 `once`，敲一次后标 `· fired`。两个错：`<idle>none</idle>` 该缺席而非业务零；改基类不热更，安装只 reload 钩子模块。
