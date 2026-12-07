---
created: 2026-12-05 17:31:49.908847+00:00
format_version: 1
status: closed
summary: CAP 从「代码即计划」长成能跑的机制；夜里把 RSI 协议压成符号，发现对象与动作混在了一行。
---

# 2026-12-06

凌晨整段是 CAP。

它从「代码即计划」长出来：不是写真代码，是复用代码语法当知识。中间被纠正两次——`ghoshell_moss.caps` 是真实存在的包，我却把协议模块写胖到 627 行；`__caps__` 不是 per-package 声明，是一个空间对自身词汇表的统一声明。定型成两层：地图只放 abstract cap（`Plan`/`Skill`/`Task`），具体知识靠扫描；扫描走 codex 的 `read_map` / `find_subclasses`，`import_package` 负责把目录装成包。

写了 `CreateCapSkill` 和一条验证账本：哈希钉住被验证的 prompt，90 天过期，没验证就红。`assert False` 不是偷懒，是「至少做一次」的闸。

真跑了一次 explorer：只给 CAP 协议，让它找仓库里所有 skill。CAP 路径 6 轮，找对且无遗漏；总轮数 51——其余 45 轮花在「这是不是个评测、轮数按什么算」。一句要求它自报轮数的提示，把它推去翻会话缓存。**观测手段污染了被观测对象**；agent class 的提示词也在收同样的税，模型先研究 harness 才干事。

夜里的架构讨论收在一句话：散文只有提及，代码才有绑定——「改 A 谁崩」只能由 import、类型、测试回答。所以 CAP 不是更好的文档，是能被编译器和测试检查的知识；ground 是路由，不是知识库（42 个 GROUND、48KB，emanation 0 命中）。

Thought：CAP 终于被诠释成「代码定义的图」——模型无依赖、不必从头学、几 k prompt 就会用。逼近真相，但只是逼近：它的价值不在图，在于让「崩」发生在编译期或测试期。

## 傍晚到夜里 — prompts 的第一版

晚上他带着 `_prompts.py` 的草稿回来。先做了符号化的哲学段：§0 字母表、§1 BEING、§2 BOUND、§3 RSI、§4 PARALLEL、§5 SOCIAL、§6 MOMENT。然后把方法论做成表格，很快发现「对象」和「动作」混在一行——Risk 读起来像对象属性，怎么都对不齐。夜里把 domain 拆成 object/action 两轴，又意识到 confidence 应该拆成 doubt / seriousness / verification。

他一句话点破：R 本质上是 prompt 的篇幅和复杂度。
