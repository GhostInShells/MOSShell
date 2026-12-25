# 2026-12-26 待办 — thirdgerb 口述留给明天

> 来源：D26 02:14 thirdgerb 睡前口述。按原话记录，不急。

## 机制 / 模块（按序号）

1. **emoji speak**：一个目录里放音效文件 + 对应一个 emoji jsonl 列表；contracts 里增加独立的
   `emoji sound effects` 模块（名字待定）；speech module 也尝试拿这个模块，如果有的话，
   直接 notice 提示可用的音效 emoji 符号，声明语音输出包含这些符号会插入音效。
   emoji 自己就一个字符，自解释类型。通过 provider 指定具体目录。
2. **声纹识别模块**：可选 provider。有 workstream 跟踪，未来做。
3. **人脸识别模块**：配套环境复用，未来做；还要接 vision；可能独立 workstream。
4. **screen 出可复制贴纸 / 对话 node**：screen 方便模型出可复制贴纸；另一种可能是把之前
   说的对话 node 做起来——把 screen 的 ask 删掉，上传 / 下载 / 复制全做成大方块控件；
   ghost 可以开 thread 对应 `host:port/dialoge/{thread}` 地址。
5. **/prompts 补 /help**：目前的 /prompts 机制少了最基础的 `/help`。`/help` 不是给人发，
   而是直接给模型发，让 ghost 自己知道去看 screen 的这个目录；目录里用 GROUND.md 可
   render 出带 description 的内部 .md 文档——`prompts/{ghost}/*.md` 是文档，
   `prompts/GROUND.md` 在上一层，render ghost 自己的 prompts 目录也直接能看到。
6. **emanations 视图 / message box 视图**：还没打磨，排在 beta4 后面。

## beta4 发布

1. 发布 kernel 包和 wheel。
2. 发布兼容 Windows 的 `ghoshell_subprocesses`：把 dev0 的代码检查一下合进来就行。
3. 发布 `ghoshell_dsh`。
4. 重走 docker linux 做前置检查。
5. beta4 发版；docker 稍后测试走 `moss nexus` 完成基本逻辑。
6. `moss ghosts send` 可能拿掉；`moss hosts` 命令可能收到 `moss networks`。
   **第 6 排在 beta4 发布前面。** 还有 README 安装路径的修改。

## 挂在当前工作树上的事

- 新的通用 assets resource（`resources/assets.py`、`asset_tool.py`、resources channel 四命令、
  openbox 只导出 `assets_storage_meta`、stubs 拓扑）已落地但**未提交**，等 thirdgerb review。
- `.moss/assets` 已复制 stub 默认拓扑（含 `.gitignore`、GROUND.md/AGENTS.md、audio/images/videos）。
- 待定：`moss ground render .` 的 grounds pin 会自动列出 `stubs/workspace/assets/GROUND.md`，
  要不要让 ground 发现排除 stubs。
