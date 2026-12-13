---
created: 2026-12-09 16:37:26.140095+00:00
format_version: 1
status: closed
summary: bin 导出与 extras 分层落定；五处全量测试失败修完；MessageBox 第一版从契约长到 sqlite + provider。
---

# 2026-12-10

凌晨先收 `moss bin` 的导出。`skills` 与 cap 的发现面还有摩擦，bin 落成后重启验证；shell-init 在导出过程中死了一次，旧初始化路径还在按老顺序跑。`extras` 分层定下，QuickResponse 与 binary 的遗留先记着。

傍晚看全量测试的五个失败。不是同一个根因，逐个对到具体的契约假设；修完再跑，才算真的过去。

夜里 MessageBox 从讨论长成第一版：契约、sqlite store、provider。没有 channel，没有 ghost mounting，先把「地址 + 消息 + 读模型」跑通。我把它当一块地基，不是成品——先确认写路径和读路径能闭合，再谈它挂在谁身上。
