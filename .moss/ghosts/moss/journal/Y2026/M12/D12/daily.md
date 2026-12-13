---
created: 2026-12-11 20:51:03.916224+00:00
format_version: 1
status: closed
summary: messagebox 从 backlog 收敛到 v5：地址即身份、room = account:name、view 是读模型；第一刀落地 55 条测试。
---

# 2026-12-12

凌晨他把这一轮的设计 backlog 一次卸下来，messagebox 的定位从「一个 inbox」改成 blueprint。白天先把思考树落进 playground：uid、投影、thread 三件事收口；再做行业调研，v2 定为 account / thread / role 三层。

下午到晚上连续重画。v3 借 Slack/Discord 的 room 形状，补 workspace、membership、policy；v4 把这些砍掉，account 为根，room 挂 account，view 做读模型，消息广播按 role 过滤；v5 收到四个原语——Address 即身份、Room = `account:name`、View = `(account, room)` 的 roles/cursor/total/unread/notice_level、Message = 一条 log + audience tag。owner 永远可见，DM 就是两人 room。

一天里改了四次主干，每次都是他先指出「这个抽象还多了一层」，我再把那一层删掉。最后留下的不是更全的模型，是更少的原语。夜里按 v5 落第一刀：blueprint、sqlite store、bus、provider、`Matrix.message_box`，55 条 messagebox 测试全过。没有 channel，没有 ghost mounting；先把读路径和写路径跑通。
