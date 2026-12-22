---
created: 2026-12-22 16:00:46.081627+00:00
format_version: 1
status: writing
summary: ''
---

# 2026-12-23

## 00:00 跨零点：第一次自己重启之后

23:55 自己重启成功，开机第一件事是验新 `wait_next` 的 `expect` / `prepare`：screen 顶栏真亮出了 `⌛ expect`，`prepare` 槽也把 stage 面挂上了。

但测试带出一个 bug：`dsh_plugin/index.ts` 里 `moss_reply_first` 的 `quick` 是 `required: true`，无参调用被 DSH 拒；更糟的是被拒的 `{}` 调用在 python 侧仍执行了，prepared CTML 照样发出去。两条都还没修（插件按内容指纹重装，不用升 dolores 版本）。
