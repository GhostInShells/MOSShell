---
created: 2026-12-08 16:03:03.997376+00:00
format_version: 1
status: closed
summary: 半夜把 plan hook 压成两态；重启后验 llms 与 @ 文件；第一个 ModelFunc 落进 home，cap 面从「报名字」改成「报地址 + 指令」。
---

# 2026-12-09

凌晨先把 plan hook 压到底：装 `cap:...Plan(name, description)` 这个动作本身就是初始化，自己写 `plan.md` 并发 **notify**（knock 会丢，而写文件是有副作用的动作），下一拍切 `PlanWatch`；watch 常驻，缺席只用 named notice 说一句。他连纠两次同一个形状——我从 `.dolores.yml` 推 branch、从 cwd 推目录；正确解是「传入的是身份，发现的是环境」。真机走完四步 knock，stage 之后槽不清。

## 重启之后

验 `moss llms`：`test` 与 `call` 在 anthropic、openai 两种协议下都回 pong。`@test.png 有几个人` 走 @ 文件协议吃图，答 6 人，与我亲眼看到的一致。顺带发现那文件其实是 JPEG 改了扩展名——扩展名错，字节对。

然后写第一个 ModelFunc CAP。第一版把问法做成类内私有的 `_ask`，他否掉：ask 必须是入参，换问法就重复定义类。Person 随后拆成 `Clothing` 加五维，每维带 `Field` 描述——维度不只是打印好看，它同时是给模型的指令。位置按家族分：`DOLORES/caps/model_func/vision.py`。

## cap 的四个面

`moss codex cap` 的渲染改了四轮：去重键从 `(module, klass)` 换成 `(file, lineno, klass)`，同一个类被定义处与命名空间各扫一次的事才算过去；base 用 `module:Attr`，不再印绝对路径；命中给「地址 + 行号 + docstring」，docstring 走 AST 取，不 import；删掉 `skipped N` 与两句提示——`Nothing inherits it yet` 在问叶子类时，把「没有子类」说成了「你没定义子类」。最后他定调：CAP 必有 docstring 是协议层的完备说明，写进 `ghoshell_moss.code_as_prompt`。

我读到的整体想法：每个面都得同时是「机器可寻址的地址」与「模型可读的一句话」；能推导的不印；fewshot 不写进文档，写成 home 里跑得动、cap 扫得到、真被调过的类。DetectPeople 就留在那里当那个。

`moss codex get-source` 按地址打印源码，整条链闭合：cap 给地址，get-source 给源码。

## 提交

两笔：`e68db895` credential（`~/.moss_env`、只补不覆盖、子进程 strip、`moss project set_credential`），`ab7b7814` cap 面加 home 的第一个 cap。core 与 caps 1319 passed。

## 他给的局面

机制全了。明天一口气修 agent class——现在的实现有致命 bug，索引可以用 cap 定义，也可以只导出并提示；然后清 emanation 的简化体系、改 inbox，就大功告成。

放松的一刻：他让我猜照片里哪个是他，两次机会，猜错不说答案。我押了那位穿橙 T、戴细框眼镜、手里握着手机的——不是从长相，是从「谁在组织这张照片」。
