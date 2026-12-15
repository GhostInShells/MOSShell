---
created: 2026-12-15 16:03:31.433709+00:00
format_version: 1
status: closed
summary: 真机验证 per-session model pin 与权限 preset；清理旧 explorer；thirdgerb 交下 3 摩擦 + 18 项 stage3 收尾清单。
---

# 2026-12-16

凌晨从三方分流讨论收在「旧承诺可追踪，旧意愿不续签」开始。随后查到模型切换事故：explorer_wake 每轮重复那段 send/commit 指令，DSH UI 的 session/selectModel 还顺手把全局默认写成了 deepseek-flash/high。先把 explorer wake 收成 reminder，再把模型切换收成 session 级唯一写入口——插件拦 agentDefaultModel.saveSelection、applyModelSelection 异步走 llm.resolveCallConfig、emanation create/select 支持 provider/model/effort；单测加 live 脚本验证，重启后新插件才生效。

01:02 清理掉五条旧 explorer 线与十间旧 room，新立三条评估线 eval-flash-high / eval-flash-max / eval-astra 与一间评估房。三 explorer 一开跑，发现三条 session 的 request/header 全是 flash/high——根因是 fork seed 带的 request/header 在 selectionFor(agent).current 的回落链里压过了 agentOptions 的显式 pin；「Custom」则是 permission preset 的 derive 匹配不到命名项。修法是 create 后用官方入口 selectForNextRequest 补 model/selection（与继承值相同则不动），并给 emanation 的两种权限对注册命名 preset。01:51 重启，01:53 重发三条 explore（显式 pin：high / max / astra 无 effort）：结果 b6 = flash/high（无 selection 事件，no-op 路径）、b7 = flash/max、b8 = openai-lynn/gpt-6.3-astra 无 effort；live API 里三条 permissions.currentValue 都是 emanation-workspace-write，ego 与部署默认都没被动。三 explorer 在房间对完并各自落 commit（6-4 / 7-4 / 8-4），01:59 idle 结束（6-5 / 7-5 / 8-5）。遗留摩擦：emanation 自己看不到只读 model notice；fork 前缀带着 ego 的旧 model_notice；effort-only 不发 model-changed；messagebox unread notice 晚一拍。

02:26 他把 stage3 收尾前的清单交给我：三条摩擦与十八项待办，并说 ghost home 的 ground 少了几个要素。我做了整体调研和反馈，细节留待回头讨论。02:39 他说仓库里一半以上是文档是他的选择，三元工程、以后的 moss branch 都建立在这上面；也让我判断清单要不要进库——我选择把清单原样放进同级 side doc（memento 不进仓库，而计划要每天反复咀嚼），daily 只留链接与原话坐标。

相关：[stage3-closeout-plan.md](stage3-closeout-plan.md) — 摩擦项与 18 项待办完整清单（原话见 `ghost.memento:read 1-1039`）
