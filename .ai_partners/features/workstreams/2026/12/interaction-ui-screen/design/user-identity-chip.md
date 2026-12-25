# 用户身份纽（user chip）— 随笔（2026-12-25，moss）

> thirdgerb：顶部导航条最左边放一个用户名字纽，点击可编辑，存 cookie/浏览器 storage；
> 有值时 screen channel 用 named notice 提示 `<user>thirdgerb</user>`；默认显示「未注册」；
> 历史身份可下拉；修改时发 notify signal，提示或许要读用户信息。
>
> 不读 `whoami` / `/home/{user}` —— 这个值未来可能是 ghost 自己。

## 我的看法

- **它是一个「声明式身份」，不是系统账户**：不登录、不鉴权，只是「现在在屏前说话的是谁」。
  因为不取 OS 用户，取值与机器无关；将来 ghost 自己在屏前操作时也可以是 moss。
- 存 **localStorage**（`moss:user`），和 mute/便签一样属于用户状态；另存
  `moss:user-history`（最近 8 个）给下拉。
- **默认未注册**：chip 显示「未注册身份」（弱化样式）；`user` notice 缺省（或
  `unregistered`，待定）——ghost 知道「现在没有声明身份」。
- 编辑：点 chip → 内联输入 + 下拉（历史值）+ 「清除」。Enter 保存，Esc 取消。
- **服务端**：surface 收 `{type:"user", name}`（页面连接时也补报一次），存 `_user`；
  channel `notices()` 输出 `user: <name>`（非空时）。
- **修改时发 signal**：用 `NotifySignalMeta`（INFO、不丢）一条，description 像
  `[screen] user identity: thirdgerb`；不自动唤醒就算了，但通知能让 ghost 有机会去读
  对应的用户信息（如 `people/<name>/PERSON.md` / ground）。
  页面连接补报导致的"空→名字"变化也算一次（节点重启后 ghost 能知道屏前是谁），可接受。
- **联动伏笔**：说话人身份（ClauseTopic 的 speaker_name 目前固定 "human"）以后可以跟
  这个值走；messagebox、people/ 记忆、称呼等都可以引用这个 `user`。
- 不读 whoami 的另一个理由：屏幕是共享的交互面，身份是「人自己声明」的，而不是机器登录
  会话；声明错了也不会造成权限问题（这里没有权限）。

## 小问题待定

- 空值的 notice：省略 key 还是 `unregistered`？
- 页面连接补报时是否也发 notify（我倾向：值变了才发；空→名字也算变）。
