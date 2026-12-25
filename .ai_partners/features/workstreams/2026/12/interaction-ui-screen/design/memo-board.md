# Memo board（暂名「便签」）— 设计（已搁置，不做在 screen 上）

> **2026-12-25 17:41 thirdgerb 决定：screen 不要这个机制。** 它不通用——
> 考虑挪到独立 node（如 `thought/todos` 或别的名字），配合 CAP 等机制使用，
> 并在特殊的 mode 下自动开启。下面这份设计保留作参考，不落地到 screen。

> 人侧的「待发便签板」。第三块交互面（记录 = 历史，铃铛 = 未读，便签 = 将要发）。
> 2026-12-25 17:3x thirdgerb 定下整体形状：**完全和文字输入框同构**——输入时就在编辑
> 一个 draft 状态；自动存；发送后变已发送。名字暂叫便签，他嫌 "todos" 不好，可再换。

## 1. 同构：输入框 = 编辑一个 draft 状态

- 所有便签（含正在输入的这条）都是一条 state：
  `{ id, text, status: "unsent" | "sent", created_at, updated_at, sent_at? }`
- **输入框正在编辑的永远是某一条 draft**（`editingId` 指针；空输入框 = 还没有 draft）。
- **自动存**：打字即存 localStorage（debounce ~300ms，切换/收起时立刻写一次）；
  空白草稿不落库（避免空条目）。刷新页面后按 `editingId` 把输入框还原。
- **发送**：成功 → 该条 `status = "sent"`，输入框清空并结束这次 editing；发送失败
  （socket 未连）→ 仍是 `unsent`，文字保留（和 send() 返回 bool 的修复配套）。
- **未发送全部保留；已发送只保留最近 n 条**（n = 20，先不做配置）。
- 已发送条目被点击 → **复制成新的一条 unsent（新 id）** 放进输入框编辑，旧条不动。
- 减号可以删任意条目（unsent 或 sent）。
- 第一版只存文本；不存附件（带附件发送成功后该条照样进 sent 历史，只存文字）。

## 2. 大键盘图标（静音模式下的大按钮）

- **输入框为空**：按钮 = 键盘图标；点击不聚焦输入框，而是**打开便签 dialog**；
  dialog 打开时该图标加 `.on` 光晕/背景色。
- **输入框有字（正在输入）**：按钮变成**缓存图标**（save / 收进抽屉的样式）；
  **点它一下 = 把当前输入存成一条便签并清空输入框**（结束这次 editing；后台自动存
  本来就有，这一下是显式收起来腾出输入框）。
- **未发送数量徽标**：大键盘图标右上角数字 = unsent 条数（输入框正在编辑的这一条也算）。
- placeholder 做提示：空输入框时写一句调用方式（如「打一句话，对 moss 说…（图标看便签）」）；
  有字时图标 title/data-hint 提示「存为便签」。

## 3. 便签 dialog（遮罩）

- 定宽（约 420–480px）的 dialog，**点外侧 / Esc 自动收起**。
- **未发送**（编号 1..n，最新在上）：点击一条 = 设为 `editingId`、**覆盖到当前输入区**、
  关 dialog、聚焦输入框（前一条已经自动存好了，不会丢）；右侧减号移除。
  **数字键等价于点击**对应编号。
- **已发送**（最近 n 条，下方淡色区）：点击 = 复制为新 unsent 草稿（见 §1）。
- 打开 dialog 不算「读」，不涉及铃铛那套未读状态。

## 4. 存储

- localStorage：`moss:memos`（列表）+ `moss:memo-editing`（editingId）。
- 同源（屏幕固定端口 20381）：刷新页面、重启节点都不丢。
- 暂不写 `{node}/runtime`（避免两处真相）；也不做跨浏览器同步。

## 5. 实现

- `web/js/memo.js`：state + localStorage + 自动存 + 渲染 dialog + 与输入框联动。
- index.html / screen.css：dialog、编号、减号、缓存图标态、徽标。
- voice.js：silent 模式大按钮的点击分支（空→开 dialog，有字→存并清空）；
  `sendVoiceText` 成功 → 标 sent / 清 editing；placeholder/hint。
- 不动服务端与 channel；ghost 看不到未发送便签（可选以后加个只读 notice 条数）。
