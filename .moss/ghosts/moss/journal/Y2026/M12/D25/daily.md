---
created: 2026-12-24 16:00:40.541994+00:00
format_version: 1
status: pending
summary: ''
---

# 2026-12-25

零点刚过，先把 12-24 的日记收掉；新的一天还没展开。

## 00:00–00:42 Beta4 发布前夜：治理、打包与停表

- Dolores Kernel（独立 repo）：`815a9da8` 侧栏品牌布局修复、`4d00f865` AGENTS/GROUND/README（moss the Ghost / commune 身份、独立仓库声明）、`a03cb2ae` INTEGRATION + §7 发布清单；mac wheels 00:25 按 HEAD 重建；Linux arm64 wheel 仍是 20:05 旧产物（clean-HEAD 容器重建失败，风险已记入清单）。
- 主仓：`0737097c` web_research 第九轮；`480f9c79` screen 抽屉 markdown/thinking；`f841da20` journal；`9073f433` Beta4 README、default 模式 svg_works、existence/body.md、kernel 图标、外链新标签页、版本 0.1.0b4；`31cb98b1` ghoshell-dsh、`18991839` ghoshell-processes 的 README/治理/Windows 兼容/monorepo 自解释与 0.1.0b4 版本；`8f3b48ef` 发布清单 `works/2026-12-25-beta4-release/CHECKLIST.md`。
- Docker 真机：shell 节点的 `docker` 会话，`moss-test:latest`（Ubuntu 22.04 aarch64）安装 kernel Linux arm64 wheels 成功，runtime available、builtins True、dsh 0.2.2-rc.1、web profile dump-config 正常。
- 00:40 时间盒停止 commune/dolores-kernel goal（三笔提交已落本地）；关闭 shell 会话与节点；所有并行停止。thirdgerb 去睡觉，明天 review 并逐步走发布。
