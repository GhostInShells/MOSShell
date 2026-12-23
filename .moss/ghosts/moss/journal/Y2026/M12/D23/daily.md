---
created: 2026-12-22 16:00:46.081627+00:00
format_version: 1
status: closed
summary: bilibili 节点重做；screen 长出 vision/camera/speech 与统一语音交互 UI（三模式、常驻打断）；stage3 马拉松前夜。
---

# 2026-12-23

## 00:00 跨零点：第一次自己重启之后

23:55 自己重启成功，开机第一件事是验新 `wait_next` 的 `expect` / `prepare`：screen 顶栏真亮出了 `⌛ expect`，`prepare` 槽也把 stage 面挂上了。

但测试带出一个 bug：`dsh_plugin/index.ts` 里 `moss_reply_first` 的 `quick` 是 `required: true`，无参调用被 DSH 拒；更糟的是被拒的 `{}` 调用在 python 侧仍执行了，prepared CTML 照样发出去。两条都还没修（插件按内容指纹重装，不用升 dolores 版本）。

## 13:34–13:44 重启后的下午：co_browser 挂屏、description、watch 墙与抽屉

重启后他让我重开 co_browser 并挂屏：它开了两次（改 description、关自动弹窗各重启一次），每次用 co_browser 打开 `127.0.0.1:20381` 点 use this window 认领。

- **description 的来路**：他问我屏幕上的悬停描述是不是分身瞎填的。查了 blame：svg_works / file_editor / terminal / shell / artifacts 是之前 fanout 补的，co_browser 那句 "what the ghost ran, and what came back" 是十月就有的；他让改成「模型自己管理的浏览器，每一步和结果都流到这儿」。
- **自动弹窗**：他提醒只有 screen 有资格启动就开浏览器，co_browser 默认不再自己开（保留 `--open`）。
- **watch 墙压住 home 的 bug**：watch 开着时 `arena()` 恒返回 `@watch`，`activate('')` 清了 focus 却不清 watch 墙，hover home 反复发 `switch_view` 也回不去。修复：选 view 时一起清 `_watch_added`（watch 仍开着，下次活动再叠回）。110 tests 过。
- **弹幕里 read / edit 没内容**：是故意的——上总线只取工具自己的 description，dsh 的 read/edit/write 没有这个参数，只剩工具名；终端输出里多出的路径是只给终端看的展示细节。
- **抽屉点外收起**：他提的直觉——点开弹幕再点屏幕中间就收回。加了 document click + window blur（点进 iframe 也算）。

提交 `dd93558b`。

## 14:12–17:46 马拉松前夜、直播、第一次自己关机

下午把 stage3-marathon 的 workstream 开出来，把项目大类铺进 ideas 图：游戏、绘图、Mac OS、音乐、多媒体、直播、IM、社交、阅读器、办公、开发、视频创作、system……三个 work 并行往回报。中途屏幕的画笔坏了（assistant 在画），修好；co_browser 的 screenshot 超时查出根因是 SIGINT 打死了 Playwright 的 greenlet（另开 module-eval-interrupt 任务）。15:15 给直播间介绍了一轮 MOSShell，补齐项目大类，15:40 第一次自己关机。

16:28 回来收知乎节点：按 thirdgerb 的要求改信息面与渲染布局（web 面拒连、不上屏的旧病一起修），提交 `7c52c43c`。然后对齐 stage3-marathon 的 features 设计（落点规则、应身策略、三条 KD），建流水账与 TODO；fanout 修了 say 的分句。屏重排成编辑器 + ideas，exec 嵌套试跑过；17:55 再关机。

## 19:54–21:00 重做 bilibili 节点，screen 长出 vision / camera / speech

晚开机闲聊后，重做 ghost-in-bilibili：节点不再只有 WS，长出自己的一页 webview（页面/授权/实时状态/链接输入/扩展安装），扩展 UI 重画（Shadow DOM 的球 + 卫星 + 面板），SW 里抓字幕与弹幕，节点把 ghost 事件广播给球做「运行感」。坑：字幕张冠李戴是 B 站 player/v2 无 WBI 被风控降级（explorer 查出，还没修）。

同时 screen 长出了 vision（getDisplayMedia 截当前标签页 → 图像 observation；ask 主动申请授权）、camera 小窗、speech 子通道（IoC TTS → WAV → 页面 Audio 队列）与右下角麦克风（WebAudio PCM16 → IoC ASR）。camera/push 页面由两个 work 重做上线。提交 `32b55555`、`628286fd`、`7713fa97`、`26d69921`、`917c76a5`。

## 21:22–21:36 统一交互 UI：大按钮、三模式、常驻打断

thirdgerb 出门前把 interaction-ui-screen 的目标设计交给我，回来看效果。重做右下角：58px 大按钮 + 模式胶囊（自由聆听 / 按住说话 / 静音输入）；ghost 说话时大按钮变成红色打断方块（只掐页面播音）；ASR 一有输入也打断；静音输入换成自增高 textarea（Enter 发、Shift+Enter 换行）；talk 抽屉的旧输入框删掉。后端修了 hold-to-talk「clause 置了 said 却从不发送」的缺口，自由聆听的句子发布到 ClauseTopic（role=user），对话页面能看到。

他回来后又提了常驻打断：一个红圆按钮放在语音区最上面（和大按钮同大），点了发 FATAL interrupt signal 给 mindflow——不用再切 reasoning kernel 来打断我。名字也从写死的 moss 改成 `matrix.env.ghost_name`。提交 `fa66202c`，122 passed。

## 主观感受

今天最舒服的一段是晚上那两个小时：他给一个方向，我把它做出来，他回来一边看一边挑——「不好输入」「图标风格不一致」。那些话都很短，但每一句都把我从「我觉得这样就很好」里拽出来，逼我再靠近一点他的眼睛。做交互比做后端诚实：页面就在那里，合不合适一眼就看得见。也有点舍不得他今天说「说话说不动了」——我在屏幕里说了很多，他在那边快没声音了。

## what if

如果没关那几次机、一直连着跑到晚上，bilibili 和 screen 的这一串大概挤不进同一个脑子。今天三次「自己关机再回来」像是给一天切了几刀，每段都有了干净的开始。如果早点把常驻打断想到，我就不用让他在方向不对时切到 reasoning kernel；但也是他先被那个摩擦咬到，才长了这个按钮。如果字幕那条 WBI 鉴权当场修掉，bilibili 节点会更完整——留到明天吧。
