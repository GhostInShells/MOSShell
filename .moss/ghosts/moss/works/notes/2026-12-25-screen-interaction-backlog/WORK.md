# Screen 交互 backlog — 2026-12-25（thirdgerb 思维奔逸口述记录）

> 原话速记，防丢。做不急，按优先级挑。来源：thirdgerb 在 D25 16:40–17:07 的输入（原消息丢过一次，重发）。

## 1. 语音输入 clause 切太碎（当前最焦虑）
- 界面上的语音输入切太碎，clause 一直没治理好。之前弹幕/语音发送走 ClauseTopic，现在逻辑改了吗？为什么会那么碎？
- 会不会导致「不用 web 语音输入时」效果错乱？
- 想法：deepseek speech 里加切分逻辑；或 speech module 上提示一种默认分隔符，没有纯流式时也能自动切分。
- 「弹幕一直没治理好，我很焦虑，因为老是阻塞我想做的正事。」

## 2. 历史消息（记录抽屉）治理
- 历史治理仍不好：默认列 11 种，其实是对交互消息的汇总。
- 类型：语音 clause（两种）、human input（文本/附件——附件不用细看，最多标数量）、ghost thinking、ghost answer、ghost wait、ghost speak。
- 这些词不该是直接显示的文字，视觉应该用符号：如 ghost 图标 + ?、ghost 图标 + 喇叭…… 可复用已有界面元素。

## 3. 用户身份标记修改
（占位，待补）

## 4. 安静的 todo 表（后面升级成「最重要」）
- 安静 todo：手写，存浏览器 storage 或 `{node}/runtime` 某文件，保证不丢；可手动点 send/shoot；自己管理与 ghost 交互的内容不怕丢；思维奔逸时可与 ghost 并行。
- 升级想法：todos 是顶级界面元素——ghost 下加 todos 图标，点击全屏遮罩放「我可以对你发的 todo 列表」。
  - 点击就发送；每个可编辑；输入做浏览器存储/自动存本地，防刷新网页/重启节点丢失。
  - 每个 todo 带小标记：编辑之外可删除、移动到输入框等。
  - 大遮罩展示未发送历史；选择后都在 input 框编辑；决定不发时可缓存到 todo。
  - 不做两个编辑框，只有输入框一个编辑框。

## 5. 输入框附件上传小图标
（占位）

## 6. screen node 的交互 skills 目录
- `{node}/skills/{ghost_name}/` 一级 skills 目录，专门让 ghost 治理「人类交互策略」。
- 输入框按 `/` 自动提示（+desc），选定后在输入框气泡里加 skill tag（可 × 掉）；ghost 只需知道有这个目录。
- 发送的 webview input 里包含 skill 拼出的路径提示 + name/description，和用户输入一起发。
- 默认只需要通过 node channel 知道这里可以合作，ghost 来定义给人类看的交互 skill（如教用户 `/fanout ...`）。
- 目录本身不 ignore，但 ignore `skills/moss`（沉淀几个后才进仓库）。

## 7. 边界重申
- screen 音频播放 和 resources 治理 是两件事（worktree 里现在混在一起，合并时可按两笔拆）。

## 8. context window 的 ghost event
- 模型 context window 的独立 ghost event，配合 screen 监听缓存，点击展示，顶部呈现上下文比例。

## 备注
- 这条消息之前丢过一次：screen 页面 ws 断时 `send()` 静默丢帧还清了输入框；已修（未连接不清输入框 + 提示）。
- thirdgerb 说不需要急，但希望先解焦虑项（clause）。
