// web/js/core.js — core — DOM refs, ws connection, viewport sizing, debug report, page-version watch

// 加载期/运行期脚本错误必须可见：否则整个画面静悄悄死掉，人只会以为"没生效"。
// （教训：一次 const/let 的暂时性死区错误就让整页脚本停摆，而我只能靠用户反馈才发现。）
window.addEventListener('error', (e) => {
  const el = document.getElementById('link');
  if (el) { el.textContent = 'script error: ' + (e.message || 'unknown'); el.classList.add('down'); }
  // 这条**不受 --debug 影响**：脚本整个死掉时，屏幕上必须留下痕迹，
  // 否则人只会以为"没生效"。
  const label = document.getElementById('rail-state-text');
  if (label) { label.textContent = 'script error'; }
  document.body.classList.add('page-error');
});
// =====================================================================
// 四层合成器：bg（声音感知 + MOSS 文字）→ desktop（未入组 item 的代理圆盘
// 物理）→ stage（已入组 item 的 iframe 分格）→ veil（模型的手）。
// 语义见 web_manager.md；数据全部来自 ws 帧，页面不内嵌 mock。
//
// 关键不变量：iframe 一旦创建永不换父节点（WD1）。desktop 上的 item 没有
// iframe，只有 canvas 画的代理圆盘；入组后才物化 iframe。所有视觉变化改样式。
// =====================================================================

const $ = (s) => document.querySelector(s);
const bg = $('#bg'), bctx = bg.getContext('2d');
const desktop = $('#desktop'), dctx = desktop.getContext('2d');
const veil = $('#veil'), vctx = veil.getContext('2d');
const stage = $('#stage');
const mossEl = $('#moss span');
const st = $('#st');
const link = $('#link');
const rail = $('#rail'), railGroups = $('#rail-groups');

// 调试面：默认关。开启的唯一入口是 node 的 --debug（自开窗时它会把 ?debug=1 带上）——
// 屏幕上给人看的是产品，仪表在关掉时不该占一个像素。页面自己往 stdout 报的自查
// 不受它影响：那条线从不进人眼，是模型的眼睛。
const DEBUG = new URLSearchParams(location.search).get('debug') === '1';
if (DEBUG) document.body.classList.add('debug');

// ---- 我是哪块屏 ----
// 同一个 url 可以开在多个标签里，而每个标签的窗口尺寸不同：几块屏同时画，
// 模型画的手势就会落在人没在看的那一块。所以页面先自报身份（uid 存
// sessionStorage —— 刷新不变、换标签变），由节点指派*一块*为当前屏，其余挂遮罩。
// `?claim=1` 是节点启动时自己开的那扇窗：它带着认领意图进来，不必等人点按钮。
const SCREEN_UID_KEY = 'moss-screen-uid';
const screenUid = (() => {
  let u = sessionStorage.getItem(SCREEN_UID_KEY);
  if (!u) {
    u = 'p' + Math.random().toString(36).slice(2, 10);
    sessionStorage.setItem(SCREEN_UID_KEY, u);
  }
  return u;
})();
const WANTS_CLAIM = new URLSearchParams(location.search).get('claim') === '1';
// 这一轮起屏的窗口口令：只有节点刚开的那扇窗带着它。旧标签带的是作废的口令，
// 重连也抢不走屏 —— 它们只会拿到遮罩。
const SESSION = new URLSearchParams(location.search).get('session') || '';
let isCurrent = false;

function setMasked(on, reason) {
  isCurrent = !on;
  document.body.classList.toggle('masked', !!on);
  const line = $('#mask-line');
  if (line) line.textContent = reason || 'another window is the screen';
  // 拿到屏幕的那一刻就报一次画幅：节点那边是"人换了屏"，我这边是"我该按哪个尺寸画"。
  if (isCurrent) {
    reportViewport();
    if (typeof pausePoolIdle === 'function') pausePoolIdle(false);
    if (typeof requestFrame === 'function') requestFrame();   // 从遮罩里醒过来
  } else if (typeof pausePoolIdle === 'function') {
    pausePoolIdle(true);                                      // 被遮罩：连 CSS 动画也停下
  }
}

// 栏宽的唯一源在这里，CSS 变量由它推出来（两边各写一个 188 迟早会漂）。
const RAIL_OPEN = 188, RAIL_STRIP = 14;
document.documentElement.style.setProperty('--rail-open-w', RAIL_OPEN + 'px');
document.documentElement.style.setProperty('--rail-strip', RAIL_STRIP + 'px');
function railCollapsed() { return document.body.classList.contains('rail-collapsed'); }
function railWidth() { return railCollapsed() ? RAIL_STRIP : RAIL_OPEN; }

// 视图尺寸 —— 这个数决定"贴底"的画在哪一行，所以必须取"真正看得见的那块"。
//
// 踩过的坑：window.innerHeight（516）与 documentElement.clientHeight（812）会不一致 ——
// 分屏 / 缩放 / 内嵌 webview 下，clientHeight 报的是布局视口，可以比实际可见区高一截。
// 之前把它当基准，贴底那层就画到了可视区下方（y≈810 > 516），肉眼即"什么都没画"。
// 三个候选里取最小的那个：小的那个总是更接近"真正看得见"的一侧，
// 而画在可见区里稍微靠上，永远好过画在可见区外什么都看不见。
function viewSize() {
  const cands = [window.innerHeight, document.documentElement.clientHeight];
  if (window.visualViewport) cands.push(window.visualViewport.height);
  const h = Math.min(...cands.filter((v) => v > 0)) || window.innerHeight;
  const w = window.innerWidth || document.documentElement.clientWidth;
  return { w: Math.max(1, Math.round(w)), h: Math.max(1, Math.round(h)) };
}
function sizeCanvas(c, ctx) {
  const v = viewSize();
  c.width = v.w * devicePixelRatio;
  c.height = v.h * devicePixelRatio;
  // 必须显式写 CSS 尺寸。canvas 是替换元素：`position: fixed; inset: 0` 里的
  // `width: auto` 会解析成*固有尺寸*（也就是 width/height 属性），而不是被
  // 上下左右四个偏移撑开。于是在 dpr=2 的 Retina 屏上，画布元素变成视口的
  // 两倍大（1686×1624 对 843×812），画面被放大两倍、右下四分之三落到屏幕外，
  // 贴底画的那层（升字浪）就永远看不见。
  // dpr=1 时属性值恰好等于视口，所以它在非 Retina 下一直是"能用"的 —— 这也
  // 正是 Playwright（dpr=1）正常、他的 Chrome（dpr=2）一直不正常的原因。
  c.style.width = v.w + 'px';
  c.style.height = v.h + 'px';
  ctx.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0);
}
// 视图尺寸：所有"贴底"的画法都读它，而不是读 innerHeight。
let viewW = innerWidth, viewH = innerHeight;
function syncViewport() {
  const v = viewSize();
  viewW = v.w; viewH = v.h;
  sizeCanvas(bg, bctx); sizeCanvas(desktop, dctx); sizeCanvas(veil, vctx);
  fitMossText(); initRainCols(); layoutDesktop();
  layoutPresence();          // 字宽刚量出来，人的位置才能定
  if (typeof syncListenThreshold === 'function') syncListenThreshold();
  if (typeof exitPoolIdle === 'function') exitPoolIdle();     // 视口变了：池子坐标全变
  if (typeof poolMarkMotion === 'function') poolMarkMotion();
  if (typeof requestFrame === 'function') requestFrame();
  reportViewport();
}

// ---- ws：断线要自愈，也要说出来 ----
// 只在加载时开一条连接是不够的：弱网 / 休眠 / node 重启都会让它静默死掉，而页面会
// 继续拿最后一帧当"现在"，看起来一切正常。所以两件事一起做 ——
//   恢复：close / error → 指数退避重连（服务端每次连接都会补发 snapshot，状态自己长回来）
//   传导：给音频帧打时间戳，超时即当静音（雨停、心率持平）并在角上标出"已断开"
// ghost 侧两帧（5Hz）没来就算停了：太久的话，打断之后雨还会按最后一帧的强度
// 继续掉一秒，看上去就是"没停"。
const FEED_STALE_MS = 400;
let ws = null, wsOpen = false, retryMs = 500, feedAt = 0;
let linkText = 'online', linkDown = false, fps = 0;

function setLink(text, down) {
  linkText = text;
  link.classList.toggle('down', !!down);
  // 断线是**唯一必须常驻可见**的状态：页面不许假装自己还活着（D02 的账）。
  // 它挂在侧栏顶上那颗点上（收起成边条时边条自己变红），水位标同步表现。
  linkDown = !!down;
  document.body.classList.toggle('link-down', !!down);
  document.querySelectorAll('#rail .dot').forEach((d) => d.classList.toggle('down', !!down));
  const label = $('#rail-state-text');
  if (label) label.textContent = text;
  renderLink();
}

// 仪表行（只在 --debug 下可见）：帧率与几何。诊断自己要读的数，不该让人念。
function renderLink() {
  link.textContent = (fps ? `${fps}fps · ` : '') + `${viewW}×${viewH}@${devicePixelRatio}`;
}

function scheduleRetry() {
  const wait = retryMs;
  retryMs = Math.min(retryMs * 2, 8000);
  setTimeout(connect, wait);
}

function connect() {
  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onopen = () => {
    wsOpen = true; retryMs = 500; setLink('online', false); startDebugReport();
    // 先自报身份：节点据此指派当前屏，其余的挂遮罩。认领意图随第一次 hello 带上 ——
    // 节点重启后，它自己开的那扇窗要自己拿回屏幕，不该等人再点一次。
    send({ type: 'hello', uid: screenUid, claim: WANTS_CLAIM, session: SESSION });
    // 服务端 journal / checkpoints 回填: 页面不做真相源, 重载后从这里拉回最近记录.
    send({ type: 'pull' });
    // 重连（或首次连接）后补报一次人侧状态：服务端不持久化它，断线期间的面板
    // 变动不能丢。
    send({ type: 'rail', collapsed: railCollapsed() });
    // 摄像头小窗在页面里，重连后也补报一次（页面重载会关掉摄像头，重连不会）.
    send({ type: 'camera_state', on: (typeof camStream !== 'undefined') && !!camStream });
    // 语音开关是用户的偏好（浏览器 localStorage）; 节点/ghost 换了也把人的选择带过去.
    if (savedMuted()) send({ type: 'mute', on: true });
    // 屏幕用户身份也补报一次: 节点重启后 ghost 仍能知道屏前是谁.
    // 空值不报: 新开的窗口 / 空 localStorage 不该把别人在这块屏上声明的身份冲掉.
    if (typeof currentUser !== 'undefined' && currentUser) send({ type: 'user', name: currentUser });
    // 恢复的草稿 / 焦点状态：输入姿态也要补报一次（页面重连后别让 ghost 当没人在打字）.
    if (typeof reportInput === 'function') reportInput();
  };
  ws.onmessage = (e) => { const f = JSON.parse(e.data); route(f); };
  ws.onerror = () => { try { ws.close(); } catch (_) {} };
  ws.onclose = () => {
    if (!wsOpen) return setLink('connect failed — retrying…', true);
    wsOpen = false;
    setLink('link down — reconnecting…', true);
    scheduleRetry();
  };
}
// connect() 由 boot.js 在全部模块就位后调用：外链脚本之间会有事件空隙，
// 太早连上时第一帧会落在 route 还没定义的时候。

function send(f) {
  if (!wsOpen) return false;      // 未连接就丢弃，别让一次点击把整个脚本抛死；调用方据此决定要不要清状态
  ws.send(JSON.stringify(f));
  return true;
}

// 遮罩上的那颗按钮：人在这一页按一下，就是在说"屏幕是这块"。
$('#mask-claim').addEventListener('click', () => send({ type: 'claim' }));

// 画幅自报（只报"当前屏"）：它同时是两件事 —— 我画手势要用的尺寸，以及
// "屏幕换了人"的可读形式。只有当前屏在上报，所以这个数一变，就是人在另一个
// 窗口上按了按钮。变了才报，不是每帧都报。
let lastViewport = '';
function reportViewport() {
  if (!isCurrent || !wsOpen) return;
  const v = `${viewW}x${viewH}@${devicePixelRatio}`;
  if (v === lastViewport) return;
  lastViewport = v;
  send({ type: 'viewport', w: viewW, h: viewH, dpr: devicePixelRatio });
}

// 自查上报：每 2 秒把"我量到的几何 + 画法状态"报给服务端，落在它的 stdout 上。
// 目的只有一个 —— 让模型能自己读到客户端的真相，不必让人去念控制台。
// 分屏不可见那种问题，根因在客户端，服务端够不着；人也不该当那只眼睛。
let debugTimer = null;
const PAGE_REV = '2026-12-25-perf';
function debugPayload() {
  const riseMax = (typeof riseHeights !== 'undefined' && riseHeights.length)
    ? Math.round(Math.max(...riseHeights) * 100) / 100 : -1;
  return {
    viewW, viewH,
    innerH: Math.round(window.innerHeight),
    clientH: document.documentElement.clientHeight,
    visualH: window.visualViewport ? Math.round(window.visualViewport.height) : null,
    dpr: devicePixelRatio,
    bgH: bg.height,
    baseY: viewH - 2,
    rms: typeof userFeed !== 'undefined' ? userFeed.rms_db : null,
    loudest: (typeof userFeed !== 'undefined' && userFeed.spectrum_bins?.length)
      ? Math.max(...userFeed.spectrum_bins) : null,
    riseMax,
    userAge: typeof userAt !== 'undefined' ? Math.round(performance.now() - userAt) : null,
    // 说侧（雨）的同一组数：上一条只报了听侧，雨不画时这里看不出是"没到"还是"到了没画"。
    ghostRms: typeof feed !== 'undefined' ? feed.rms_db : null,
    ghostRole: typeof feed !== 'undefined' ? feed.role : null,
    ghostAge: typeof ghostAt !== 'undefined' ? Math.round(performance.now() - ghostAt) : null,
    rainCols: typeof cols !== 'undefined' ? cols.length : -1,
    rainParts: typeof cols !== 'undefined' ? cols.reduce((n, c) => n + c.parts.length, 0) : -1,
    rainEnergy: typeof cols !== 'undefined'
      ? Math.round(Math.max(0, ...cols.map((c) => c.e)) * 1000) / 1000 : null,
    railW: railWidth(),
    collapsed: railCollapsed(),
    groups: groupNames.length,
    arena,
    // 池子的两个相位：rot 只在"没人"时累加，spin 是缓动后的角速度。
    // 这一条是为了让"停没停"可读 —— 判断从屏幕上看不出来（漂移一直在动）。
    poolRot: Math.round(poolRot * 1000) / 1000,
    poolSpin: Math.round(poolSpin * 1000) / 1000,
    poolTiles: tiles.size,
    // 桌面上有没有住户、它的 iframe 到底加载出来没有 —— 这两件事决定"我站在屏上"
    // 是不是真的；从模型这边看，屏幕是一个我没有窗口的进程。fact，不是画法。
    // 桌面这一对的几何：我看不到自己的屏，只能让它把量到的数报回来。
    mossX: (() => {
      const m = mossEl.getBoundingClientRect();
      return [Math.round(m.left), Math.round(m.top), Math.round(m.width), Math.round(m.height)];
    })(),
    personX: (() => {
      const f = document.querySelector('#presence iframe');
      if (!f) return null;
      const r = f.getBoundingClientRect();
      return [Math.round(r.left), Math.round(r.top), Math.round(r.width), Math.round(r.height)];
    })(),
    // 想没在想、小人有没有开始挠头 —— 一条链上的两个事实，分开报，
    // 坏在哪一段一眼就看出来（没帧 / 帧到了但没递过去 / 递过去了没生效）。
    think: ghostBeatAt > 0 && performance.now() - ghostBeatAt < GHOST_KEEP_MS,
    scratch: !!(document.querySelector('#presence iframe')?.contentDocument
                ?.getElementById('art')?.classList.contains('scratch')),
    presence: presenceUrl ? 1 : 0,
    // 音频播放器自查: 服务端说在播 != 页面真的在出声; 这几个数让模型不靠耳朵也能判.
    audioTitle: (typeof musicCurrent !== 'undefined' && musicCurrent) ? musicCurrent.title : null,
    audioPaused: (typeof musicEl !== 'undefined' && musicEl) ? musicEl.paused : null,
    audioTime: (typeof musicEl !== 'undefined' && musicEl) ? Math.round(musicEl.currentTime * 10) / 10 : null,
    audioDur: (typeof musicEl !== 'undefined' && musicEl && isFinite(musicEl.duration))
      ? Math.round(musicEl.duration * 10) / 10 : null,
    audioStatePlaying: (typeof audioState !== 'undefined') ? audioState.playing : null,
    audioMuted: (typeof musicMuted !== 'undefined') ? musicMuted : null,
    // 页面自己的版本号：改过什么就写在这里，读回来一眼知道屏上跑的是不是这一版。
    rev: PAGE_REV,
    // 背景的漆：1 = 空桌的绿，0.62 = 住户在场时那身蓝紫压暗过的。这一条只回答
    // "现在画的是哪一套"，免得"颜色没换"和"换了没生效"在屏幕上看成同一件事。
    rainTint: rainDim,
    // 现在穿的是哪一套。换主题之后"改了没生效"和"根本没换"在画面上长得一样，
    // 所以让页面自己说一句。
    theme: themeName,
    presenceReady: (() => {
      const f = document.querySelector('#presence iframe');
      return f ? (f.contentDocument ? 1 : 2) : 0;  // 0 无, 1 跨源已挂, 2 同源可读
    })(),
  };
}
// 版本指纹不再由页面轮询：服务端 _watch_rev 发现文件变了会直接广播 reload.
// 旧的 3 秒 /__ver fetch 与服务端那套重复，且每次都要读盘算哈希 —— 已删除.

// 这一页此刻是不是"正在被看的那块屏”，而且标签页可见。被遮罩（另一块屏被认领）
// 或切到后台时，所有帧循环都跳过绘制 —— 非当前页不消耗 CPU.
function frameActive() { return isCurrent && !document.hidden; }

// ---- 帧调度：没有东西要动的时候，一帧都不跑 ----
// 三个自续 rAF 循环（bg / veil / desktop）合并成一个按需调度器：每个 step 函数返回
//   false — 这一刻没有要画的；true — 下一帧还要；number(ms) — 过这么久再来.
// 事件（音频帧、veil 手势、状态变化、可见性回来）负责调用 requestFrame() 把它唤醒.
let _rafPending = false;
let _delayTimer = 0;
function requestFrame(delayMs = 0) {
  if (delayMs > 0) {
    if (_rafPending || _delayTimer) return;
    _delayTimer = setTimeout(() => { _delayTimer = 0; requestFrame(); }, delayMs);
    return;
  }
  if (_rafPending) return;
  if (_delayTimer) { clearTimeout(_delayTimer); _delayTimer = 0; }
  _rafPending = true;
  requestAnimationFrame(_runFrame);
}
function _runFrame(now) {
  _rafPending = false;
  if (!frameActive()) return;   // 隐藏/被遮罩：停下；回来时由 visibilitychange / claim 唤醒
  let immediate = false, minDelay = 0;
  const take = (r) => {
    if (r === true) immediate = true;
    else if (typeof r === 'number' && r > 0) minDelay = minDelay ? Math.min(minDelay, r) : r;
  };
  if (typeof stepDesktopFrame === 'function') take(stepDesktopFrame(now));
  if (typeof stepVeilFrame === 'function') take(stepVeilFrame(now));
  if (typeof stepBgFrame === 'function') take(stepBgFrame(now));
  if (immediate) requestFrame();
  else if (minDelay) requestFrame(minDelay);
}

function startDebugReport() {
  if (debugTimer) return;
  // 只报"当前屏"：被遮罩的页面没在画，它的几何不是屏幕的几何 —— 报上去只会
  // 让我在 stdout 里读到两块屏的数、分不清哪块算。
  const tick = () => { if (frameActive()) send({ type: 'debug', payload: debugPayload() }); };
  tick();
  debugTimer = setInterval(tick, 2000);
}

// 音频帧还新鲜吗？不新鲜 = 链路断了，画面按静音处理。
function feedFresh() { return performance.now() - ghostAt < FEED_STALE_MS; }

// ---- store 镜像（与服务端 ScreenModel 同构） ----
