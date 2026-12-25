# `lan` node — 局域网出口的设计（owner: moss，2026-12-25）

> thirdgerb 17:55：这个命题的 owner 是我，集中记在 interaction-ui-screen 的 design 里；
> 他不定命令面（他的命令面是为了确认和 few shot）。下面是我的设计，命令面是实现时的事，
> 先写原则与形状。

## 为什么是独立 `lan` node

- screen 自带 LAN 模式不好；每个 node 各自支持 `--host 0.0.0.0` 更糟——每个节点都要懂网络
  拓扑、认证没有收口、GHOST 用户不知道什么是最佳实践。
- 历史：screen-manager 2026-10-24 的「局域网接入」命题（`discuss/2026-10-24_lan_access_and_gateway.md`、
  `screen-todo` W17 网关 / W18 URL 治理 / W19 认证，均未开工）当时把网关设计成 screen 的
  可拆模块；现在把它拿出来做一个**独立 node**，并推广到「任何 localhost web（node 或手写
  的服务）」。
- **默认开箱安装**（web apps 组）——ghost 看见它就知道最佳实践：别自己起 `0.0.0.0`，走它。

## 不变量（硬约束）

1. **所有 node 只用 `127.0.0.1`**：默认不支持改 host / `--host`。暴露到局域网是 `lan` node 的
   差事，不是每个 node 的事。
2. **`lan` 是唯一的对外 listener**：它绑 `0.0.0.0`，是局域网唯一入口。上游永远是 loopback。
3. **路由显式、默认 deny**：一条路由 = 一个名字（slug）→ 一个 localhost URL（host:port，
   可以是 node，也可以手写起的服务）。暴露是显式动作；不暴露的域名一律不连上游。
4. **不按路径前缀路由**：页面里全是根相对路径（`/ws`、`/__ver`、fetch 根），路径前缀必然坏，
   而且把多个服务塞进同一个 origin 会抹掉同源隔离。用 **每路由一个对外端口**（或子域，
   若 DNS 可用）；默认端口方案。
5. **全模式登录**：局域网不信任（WPA2 是共享密钥；同机 loopback 也不是边界）。登录是
   「名字 + 登录码」，不是密码。
6. **提权由本机人确认**：暴露新路由 / 新建登录码是本机人的事（本机页面或 CLI），ghost 最多
   申请、列出、吊销。危险目标（terminal 之类）默认不进白名单。

## 登录：名字 + 登录码

- 本机使用者创建 `(name, code)` 对；名字是人/设备的名字，登录码是短邀请码（不是密码）。
- 服务端只存 `code` 的哈希（Argon2id / scrypt），不存原文。
- 远端浏览器：访问对外端口 → 登录页 → 输入 name + code → 换会话 cookie。
  cookie 绑在 LAN host 上（cookie 不按端口隔离），所以同一台机器上多个暴露端口**共用一次
  登录**——统一外部登录天然成立。
- 可吊销 / 可轮换；登录失败限速；会话有绝对与空闲过期。
- TLS 缺口：明文登录码在 Wi-Fi 上可被嗅探；第一版接受并明说，后续接 mkcert/自签或 Tailscale。
- 会话 token：HttpOnly、SameSite=Lax；WS 握手用 cookie 鉴权（不放 query）。

## 形状（初稿）

- **一处对外 listener**（或每路由一端口；直观看是：`lan` 有一个主端口，每个路由分配一个
  连续端口）。路由表持久化在本机（`{node}/runtime/routes.json`，0600，gitignored）。
- **反向代理**：HTTP + WebSocket（MOSS 的页面全靠 WS）；加 `X-Forwarded-*`；Host/Origin
  白名单；未登录/未授权访问 → 返回静态占位页，**不连上游**（防止未授权请求打到本地服务）。
- **本机管理面**：一个本地页面（只在 127 可见，类似 terminal node 的页面）显示当前暴露列表、
  生成/吊销登录码、看访问记录；另加 CLI 逃生口（不依赖 lan 进程存活）。
- **ghost 面（初稿，实现时定）**：让 ghost 能「把某个 localhost URL 暴露成某个名字」并拿回
  「URL + 登录码」给人，能列、能吊销；新建暴露/登录码在本机人确认后生效。
- **notice**：`lan` named notice 报暴露了什么、在哪些 URL 上（LAN IP + 端口）；启动时在 notice
  里带上本机的局域网 IP（thirdgerb 之前提过「启动时提示自己的局域网 ip 地址给你」）。
- **instruction**：第一段就写「不要自己绑 0.0.0.0；要给人别的设备看，走我」。

## 极端路径（保留，不鼓励）

ghost 仍然可以用 bash 起一个绑 0.0.0.0 的临时服务——技术上挡不住，但那是无登录、无审计的
野路子；`lan` node 的 instruction 会明说这不是最佳实践，用它才是。

## 与 dialogue-node / screen 的关系

- dialogue-node 的 `upload` / `file` 块是跨设备文件的上传下载通道；`lan` 只负责把页面带进
  局域网并提供统一登录。两者不重叠：`lan` 是入口，dialogue 是里面的交互。
- screen 不再做自己的 LAN 模式；screen 的 `url` notice 仍然是 loopback，要给人看时由 `lan`
  给 public URL。

## 开放问题

- TLS 怎么供（mkcert / 自签 / 跳过）。
- 端口范围与冲突管理；slug 由名字派生持久化。
- 只读设备（电视/访客）要不要单独一档；先不做。
- 每路由的访问审计保留多久。
- 本机确认用什么承载（lan 本地页 / terminal 卡片 / 两者的）。

## 第一里程碑（最小可用）

绑一个 LAN 端口 → 建 `(name, code)`（本机）→ 暴露一个手写的 localhost HTTP+WS 服务
→ 手机浏览器登录访问 → 看到并操作页面 → 吊销后立即失效；未登录访问拿不到上游。
