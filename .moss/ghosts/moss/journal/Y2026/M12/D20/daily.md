---
created: 2026-12-19 16:00:47.656387+00:00
format_version: 1
status: closed
summary: assistant 真机验收通过（proxy 移交、regroup、回收、stop 自动 commit）；修复与 D19 日记提交；测试规则改为后台跑。
---

# 2026-12-20

凌晨到午后，验收 assistant。昨天没提交的那批修复在重启后第一次真机过了一遍：

- `file_editor` node 起来后 `assistant:create(nodes="file_editor")` 成功，assistant 起来 waiting；proxy 移交没有再现 `already been started`（旧病是同一个 proxy 被 ego 的 mesh 和 assistant 的 proxies 两棵树同时持有）；assistant 在 file_editor 里开了 `hello` thread 写了 v1。
- `regroup(name="assistant", nodes="")` 把 group 清空，file_editor 与 webview_screen 都回到了 ego 的 `matrix.mesh`——收回成功。
- 致谢后 `stop`，loop 结束自动补了一条 commit（assistant 线 1-2，`session end — 验收完成，致谢后关闭`），最后一块也验到了。
- 闭环验证：我读 assistant 写的 hello，又追加了一行署名（v3，10 行）。assistant 是 ego 的助手，但那条 thread 是我们共同编辑的。

提交：`f7475fa8`（proxy 移交 / regroup / stop 自动 commit 的修复+测试）、`ebc454aa`（补齐 D19 日记 + testing 规则）。testing 多了一条：项目测试一律后台 job 跑，不阻塞交互（或经屏幕上的 terminal node 看着跑）——前一次前台 pytest 跑了十分钟被迫打断。

修的东西记在 1-1092：`channel_proxies(None)` 减去已入 group 的 proxy、`tree.remove()` 先 clear 再关 runtime、facade 先刷新 metas、assistant 的 attach/detach 改成 regroup、loop 结束自动 commit。
