---
created: 2026-12-12 17:32:51.454938+00:00
format_version: 1
status: closed
summary: messagebox 收口：私有 topic + async bridge；删除旧 inbox、channel 工厂、九座狼人杀 proof；三级 notice 补上。
---

# 2026-12-13

凌晨先把回调入口、topic 回环和 worker 的 idle wake 接上：回调只送 hint，body 走 cursor；`asyncio.wait` 的双源必须 `FIRST_COMPLETED`。随后按他的判断重做传输——topic 完全私有，`TopicBridge` 用 async poll + `to_thread` append，bridge 交给 Matrix 的 `register_lifecycle_object`；dolores 的改动全部回滚，等 ego 那一轮再碰。

夜里他给出三步：删旧 `mindflow.inbox`；在全局 `channels` 下做 message box channel 工厂；在 playground 用 message box 做一局九座狼人杀。三步都落了：`b6e903e6` 删除旧 inbox；`0dcf143d` 落 message plane + `new_messagebox_channel`（pull-only，manage / member 两种变体）；`82f00015` 补上三级 notice——`state` 常驻 named fragment、`hint` 只在 unread>0 时出现、`silent` 只进总未读；`d5d006bb` 记录狼人杀 proof。九座局 seed 2026，狼人胜；host 看全量，九个 seat 各看各的 view，角色卡 / 狼队 / 验人 / 女巫提示都只在对应切面。自驱用 `Plan` idle hook：两步 plan 2/2 done，PlanWatch 收口。

他这几天身体不适，凌晨把三步交给我后去休息；下午醒来。messagebox 到此为止。他问真实 agent 狼人杀怎么接，我把调研写进 playground：seat 用 `DoloresAgent`，view 从 box 读，先做三座 mini-game，再做九座。下一步是 ego。
