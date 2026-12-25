// web/js/stage.js — stage — window slots (an iframe is never reparented), focus overlay, presence

// ---- iframe 生命周期：只在被看见时加载 ----
// display:none 不会让 iframe 里的页面停下来 —— 定时器、rAF、WebSocket 照跑。
// 所以把 iframe 的加载绑到"这个 item 现在真的在屏上"（舞台 / 焦点 / 站立 / 池子唤醒
// 预览）：需要时挂 src，藏起来后留一小段宽限再换成 about:blank（页面文档被销毁，
// 后台不再消耗 CPU）。宽限是为了来回切组时不反复重载。
const IFRAME_UNLOAD_GRACE_MS = 8000;
function iframeNeeded(it) {
  if (!it) return false;
  if (focusId && String(it.id) === String(focusId)) return true;
  if (overlayId !== null && String(it.id) === String(overlayId)) return true;
  if (stageIds.includes(it.id)) return true;
  if (awakeIds.includes(it.id)) return true;
  return false;
}
function loadIframe(it) {
  if (!it || !it.iframe) return;
  if (it.iframeUnloadTimer) { clearTimeout(it.iframeUnloadTimer); it.iframeUnloadTimer = 0; }
  if (it.iframeLoaded) return;
  it.iframe.src = it.url;
  it.iframeLoaded = true;
}
function scheduleIframeUnload(it) {
  if (!it || !it.iframe || !it.iframeLoaded || it.iframeUnloadTimer) return;
  it.iframeUnloadTimer = setTimeout(() => {
    it.iframeUnloadTimer = 0;
    if (iframeNeeded(it)) return;          // 又需要了：留着
    it.iframe.src = 'about:blank';
    it.iframeLoaded = false;
  }, IFRAME_UNLOAD_GRACE_MS);
}
function syncIframe(it) {
  if (iframeNeeded(it)) loadIframe(it);
  else scheduleIframeUnload(it);
}

function makeSlot(it) {
  const slot = document.createElement('div');
  slot.className = 'slot hidden'; slot.dataset.id = it.id;
  // 标题栏由屏幕画，不由 node 的页面画：node 只交 label，chrome 归平台。
  // 那个按钮就是这个 app 自己的动作 —— 放大 / 还原，走服务端已有的 focus，
  // 不新造"窗口最大化"的第二套语义。
  const bar = document.createElement('div');
  bar.className = 'slot-bar';
  const name = document.createElement('span');
  name.className = 'name';
  name.textContent = it.label || it.id;
  const status = document.createElement('span');
  status.className = 'slot-status';
  const sp = document.createElement('span');
  sp.className = 'sp';
  const btn = document.createElement('button');
  btn.innerHTML = ICON_MAX;
  btn.title = 'maximize / restore';
  btn.addEventListener('click', (e) => {
    e.stopPropagation();
    send({ type: 'focus', id: focusId === it.id ? '' : it.id });
  });
  bar.append(name, status, sp, btn);
  const fr = document.createElement('iframe');
  // 不在这里挂 src：等 renderStage / awake 判定它真的被看见时再 loadIframe.
  slot.append(bar, fr);
  stage.appendChild(slot);
  it.slot = slot; it.iframe = fr; it.barName = name; it.barBtn = btn;
  it.barStatus = status;
  it.iframeLoaded = false; it.iframeUnloadTimer = 0;
  // 窗口悬停：和瓷砖一样，在底部提示条上亮出它的 description / 状态。
  // 只有 home（桌面池）里悬停才出 description：已经摆上舞台的窗口是"正在看的"，
  // 再弹一遍说明只会挡视线。
  slot.addEventListener('pointerenter', (ev) => {
    if (poolOn()) hintShow(items.get(it.id), ev);
  });
  slot.addEventListener('pointermove', (ev) => {
    if (poolOn()) hintPlace(ev.clientX, ev.clientY);
  });
  slot.addEventListener('pointerleave', () => hintShow(null));
  itemStatus(it.id);
}

function destroySlot(id) {
  const it = items.get(id); if (!it) return;
  if (awakeIds.includes(id)) awakeIds = awakeIds.filter((x) => x !== id);   // 砖没了，亮着的那块不留在屏幕上
  if (it.iframeUnloadTimer) { clearTimeout(it.iframeUnloadTimer); it.iframeUnloadTimer = 0; }
  it.slot.remove();
  if (focusId === id) focusId = null;
}

function gridTemplate(layout) {
  if (!layout) return null;
  if (layout.family === 'stack') {
    if (layout.dir === 'lr') return ['2fr 1fr', `repeat(${layout.rows}, 1fr)`];
    return [`repeat(${layout.cols}, 1fr)`, '2fr 1fr'];
  }
  return [`repeat(${layout.cols}, 1fr)`, `repeat(${layout.rows}, 1fr)`];
}

function renderStage(ids, layout) {
  stageIds = ids; stageLayout = layout;
  // 每个 item 的 slot 都挂在 stage；active group 的 ids 显示并分格。
  // 焦点视图是**第三件**事：正在被看的那一个，即使不在任何组里也上舞台 ——
  // 整屏是"呈现"，与"它属于哪个组"无关（旧的 per-group fullscreen 把两者绑死了）。
  items.forEach((it) => {
    const focused = !!focusId && it.id === focusId;
    const stood = overlayId !== null && String(it.id) === String(overlayId);
    it.slot.classList.toggle('overlay', stood);
    // 站着的那一件：位置直接写在行内。类名容易被别的规则盖住，试过一次它就缩在左上角；
    // 行内样式没有这个悬念。离开站立时把这些键全部还回去。
    if (stood) {
      // 站在**旋心**上，不是站在屏幕正中 —— 池子的洞就是给自己挖的 (cx=0.46, cy=0.60)，
      // 这样砖不会被人挡住，人也不会压在砖上。
      Object.assign(it.slot.style, {
        position: 'fixed',
        left: 'calc(var(--rail-w) + (100vw - var(--rail-w)) * 0.46)',
        top: 'calc(100vh * 0.60)',
        width: 'min(72vh, 72vw)', height: 'min(72vh, 72vw)',
        transform: 'translate(-50%, -50%)',
        right: '', bottom: '',
        zIndex: '6', background: 'transparent', border: '0', boxShadow: 'none',
        pointerEvents: 'none', overflow: 'visible',
        gridRow: '', gridColumn: '',
      });
    } else if (it.slot.style.position === 'fixed') {
      Object.assign(it.slot.style, {
        position: '', left: '', right: '', top: '', bottom: '', zIndex: '',
        width: '', height: '', transform: '',
        background: '', border: '', pointerEvents: '',
      });
    }
    // 正亮着活页的那块不走这条：它此刻摆在砖的位置上，不是"没上舞台所以要藏"。
    const awaking = awakeIds.includes(it.id);
    const willHide = !awaking && !stood && !ids.includes(it.id) && !focused;
    const wasHidden = it.slot.classList.contains('hidden');
    it.slot.classList.toggle('hidden', willHide);
    syncIframe(it);          // 在台上才加载 iframe；藏起来的卸掉（宽限后）
    if (wasHidden && !willHide) {
      it.slot.classList.remove('enter');
      void it.slot.offsetWidth;
      it.slot.classList.add('enter');
      setTimeout(() => it.slot.classList.remove('enter'), 340);
    }
    it.slot.classList.toggle('focused', focused);
    // 标题栏跟着 item 的 label 走 —— 名字只有一处真相（node 的声明），这里只是读它。
    if (it.barName) it.barName.textContent = it.label || it.id;
    if (it.barBtn) it.barBtn.innerHTML = focused ? ICON_RESTORE : ICON_MAX;
  });
  syncScrim();
  document.body.classList.toggle(
    'rail-pip', !!layout && layout.family === 'pip' && layout.dir === 'rail');
  items.forEach((it) => it.slot.classList.toggle(
    'bare', !!layout && layout.family === 'bare' && ids.includes(it.id)));
  const t = gridTemplate(layout);
  if (!t) { stage.style.gridTemplateColumns = ''; stage.style.gridTemplateRows = ''; return; }
  stage.style.gridTemplateColumns = t[0];
  stage.style.gridTemplateRows = t[1];
  ids.forEach((id, k) => {
    const it = items.get(id); if (!it) return;
    const c = layout.cells[k]; if (!c) return;
    it.slot.style.gridRow = `${c.r} / span ${c.rs}`;
    it.slot.style.gridColumn = `${c.c} / span ${c.cs}`;
    // pip：格子是重叠的，主人铺满，角落卡浮在上面。层高靠 DOM 顺序不可靠，
    // 所以这里显式给一层 —— 也让角落卡能有自己的投影，读成"一张小卡片"。
    const pip = layout.family === 'pip';
    const rail = pip && layout.dir === 'rail' && k > 0;
    it.slot.classList.toggle('pip', pip && k > 0);
    it.slot.classList.toggle('pip-rail', rail);
    // 栏里那块要压在栏(z-index 9)之上，否则它被栏那层 92% 的底盖住，读起来是"变暗了"。
    it.slot.style.zIndex = pip ? (k > 0 ? (rail ? '10' : '6') : '1') : '';
  });
}

// ---- fullscreen（per-group，插 scrim 不改 DOM 结构） ----
// 焦点视图：一个 item 单独占满舞台。它**不动任何分组**，也不复制 iframe ——
// 只是给同一个 slot 换一套样式（.fullscreen = position:fixed; inset:0）。
function syncScrim() { $('#scrim').style.display = focusId ? 'block' : 'none'; }

let overlayId = null;
/** 桌面的住户：不是 item，没有把手 —— 只换 src，不参与 pool / group 的任何逻辑。
 *  同一个 url 不重建 iframe（重建就会重载页面，小人的呼吸会被打断一次）。 */
let presenceUrl = '';

/** 递一条事实给桌面上的住户（它自己的页面）。
 *  现在是"我说话时的音量"：屏只有频谱，开口度得由真实幅度决定，正弦是猜的。 */
function presencePost(msg) {
  const frame = document.querySelector('#presence iframe');
  if (!frame || !frame.contentWindow) return;
  try { frame.contentWindow.postMessage(msg, '*'); } catch (e) { /* 跨源就静默 */ }
}

function syncPresence(url) {
  url = url || '';
  if (url === presenceUrl) return;
  const had = presenceUrl;
  presenceUrl = url;
  const box = document.getElementById('presence');
  if (!box) return;
  box.replaceChildren();
  box.classList.toggle('on', !!url);
  layoutPresence();
  if (!url) return;
  const frame = document.createElement('iframe');
  frame.setAttribute('title', 'presence');
  frame.setAttribute('scrolling', 'no');
  frame.setAttribute('allowtransparency', 'true');
  frame.src = url;
  box.appendChild(frame);
  // 住户真的加载出来时，报一次事实（不是 debug 模式的周期上报）：
  // "桌面上有人"这件事，模型这边没有窗口可看，只能由页面说。
  frame.addEventListener('load', () => {
    send({ type: 'debug', payload: debugPayload() });
  });
  // 第一帧就带着 url 来的（--presence 起屏）：这时不要 log，屏刚起来，没有"变了"。
  if (had) console.log('[presence] -> ' + url);
}

/** 人 + 字是一对：人站在左，字让到右边，中间的空当是留白给的。
 *
 *  两边的几何必须同源：人的方块由 presence 页的 `height:53%` 决定，字的位置从这里
 *  反推 —— 各写一套百分比，窗口一变比例就散架。字宽只有量了才知道（字号是 JS 反解
 *  出来的），所以这一条在 fitMossText 之后跑。
 */
function layoutPresence() {
  // 有 presence 页 ≠ 这套主题里有住户：原味那套是空桌，字回到正中。
  const on = typeof presenceUrl === 'string' && !!presenceUrl && themePresence;
  // 舞台上有内容（或有人在看某一件）时，住户缩进侧栏底部 —— 它自己知道该让开。
  const compact = on && !!arena;
  // 显不显示住在这里决定，不在"有没有配一个 presence 页"决定 —— 原味主题配着它，
  // 但那套场景里桌上不该有人。
  const pbox = document.getElementById('presence');
  if (pbox) pbox.classList.toggle('on', on);
  document.body.classList.toggle('presence-on', on);
  document.body.classList.toggle('compact', compact);
  applyRainTint();                            // 人上桌，背景跟着换漆
  const frame = document.querySelector('#presence iframe');
  if (!on) {
    mossEl.style.removeProperty('--moss-dx');
    mossEl.style.removeProperty('--moss-dy');
    if (frame) frame.style.removeProperty('transform');
    return;
  }
  const side = viewH * 0.477;                 // = presence 页 svg 的 height
  const top = (viewH - side) / 2;             // = 它的 top
  if (compact) {
    // 侧栏档：整块 iframe 缩小平移过去（人形页面本身不动，位置只在这一处算）。
    const target = Math.round(Math.min(150, viewH * 0.2));
    const s = target / side;
    // 左下角：左边留一点空，人脚踩在底边上方一点
    const dx = 18 - s * viewW * 0.22;
    const dy = viewH - 24 - target - s * viewH * 0.2615;
    if (frame) {
      frame.style.transformOrigin = '0 0';
      frame.style.transform = `translate(${Math.round(dx)}px, ${Math.round(dy)}px) scale(${s.toFixed(4)})`;
    }
    mossEl.style.setProperty('--moss-dx', '0px');
    mossEl.style.setProperty('--moss-dy', '0px');
    return;
  }
  // 桌面档：人站屏心，名字挂在它右边、底对齐脚下。
  const gap = Math.max(8, viewW * 0.008);
  const lw = mossEl.offsetWidth || 0;
  const lh = mossEl.offsetHeight || 0;
  const personLeft = (viewW - side) / 2;
  if (frame) {
    frame.style.transformOrigin = '0 0';
    frame.style.transform = `translateX(${Math.round(personLeft - viewW * 0.22)}px)`;
  }
  mossEl.style.setProperty(
    '--moss-dx', Math.round(personLeft + side + gap + lw / 2 - viewW / 2) + 'px');
  const groundY = top + side * 0.765;         // 脚下那条线，不是更下面的影子
  mossEl.style.setProperty(
    '--moss-dy', Math.round(groundY - (viewH / 2 + lh / 2)) + 'px');
}
let railBeforeFocus = false;   // 进焦点前的栏状态，离开时原样还回去

function setFocus(id) {
  const wasOn = !!focusId, on = !!id;
  focusId = id || null;
  // 进焦点：栏自动收成边条 —— 页面几乎整屏，而"栏在哪"仍然可预测（焦点 = 窄条）。
  // 这是动人家的家具，所以只做可逆的一步：离开时原样还原。
  if (on && !wasOn) { railBeforeFocus = railCollapsed(); setRailCollapsed(true); }
  if (!on && wasOn) { setRailCollapsed(railBeforeFocus); }
  renderStage(stageIds, stageLayout);
  renderRail();
  syncPool();
  if (typeof syncHomeButton === 'function') syncHomeButton();
}

// Esc = 离开焦点：浏览器里唯一的"退出"直觉
addEventListener('keydown', (e) => { if (e.key === 'Escape' && focusId) send({ type: 'focus', id: '' }); });

