// web/js/drawer.js — drawer — top-right icon drawers, logs, watch widget

// ===== 帧路由 =====
let watchOn = false;
function syncWatchWidget() {
  const b = document.getElementById('nav-watch');
  if (!b) return;
  b.classList.toggle('on', watchOn);
  b.dataset.hint = watchOn ? 'watch 已开 — 点击关闭自动跟随' : 'watch — 点击开启自动跟随';
  const h = document.getElementById('nav-hint');
  if (h && b.matches(':hover')) h.textContent = b.dataset.hint;
}
document.getElementById('nav-watch')?.addEventListener('click', () => {
  send({ type: 'watch', on: !watchOn });
});
// ===== drawer：右上角图标 -> 右侧抽屉 =====
let talkLog = [];       // 屏上收到过的对话（页面这一侧留下的记录，供抽屉查看）
let danmakuLog = [];    // 飞过的弹幕（最近的在最后），点一条可重发
let drawerKind = null;  // null | 'talk' | 'danmaku' | 'groups'

function drawerLine(cls, text) {
  const d = document.createElement('div');
  d.className = 'drawer-line' + (cls ? ' ' + cls : '');
  d.textContent = text;
  return d;
}

function renderDrawer() {
  const dr = document.getElementById('drawer');
  const body = document.getElementById('drawer-body');
  const title = document.getElementById('drawer-title');
  if (!dr || !body || !title) return;
  dr.classList.toggle('open', !!drawerKind);
  document.body.classList.toggle('drawer-open', !!drawerKind);
  dr.classList.toggle('talk', drawerKind === 'talk');
  document.getElementById('nav-talk')?.classList.toggle('on', drawerKind === 'talk');
  document.getElementById('nav-danmaku')?.classList.toggle('on', drawerKind === 'danmaku');
  document.getElementById('nav-vision')?.classList.toggle('on', drawerKind === 'vision' || !!visionStream);
  if (typeof syncReasoningIcon === 'function') syncReasoningIcon();
  dr.setAttribute('aria-hidden', drawerKind ? 'false' : 'true');
  if (!drawerKind) return;
  body.textContent = '';
  if (drawerKind === 'reasoning') {
    if (typeof renderReasoningDrawer === 'function') renderReasoningDrawer(body, title);
  } else if (drawerKind === 'talk') {
    title.textContent = '对话';
    talkLog.forEach((ln) => body.appendChild(drawerLine(ln.role === 'ghost' ? 'ghost' : 'me', ln.text)));
    body.scrollTop = body.scrollHeight;
  } else if (drawerKind === 'danmaku') {
    title.textContent = '弹幕';
    if (!danmakuLog.length) body.appendChild(drawerLine('', '还没有飞过弹幕'));
    danmakuLog.slice().reverse().forEach((dm) => {
      const d = document.createElement('div');
      d.className = 'drawer-danmaku';
      d.textContent = dm.content;
      d.addEventListener('click', () => replayDanmaku(dm));
      body.appendChild(d);
    });
  } else if (drawerKind === 'vision') {
    title.textContent = 'vision 截图';
    if (!shots.length) body.appendChild(drawerLine('', '还没有截图'));
    shots.slice().reverse().forEach((sh) => {
      const d = document.createElement('div');
      d.className = 'drawer-shot';
      const img = document.createElement('img');
      img.src = sh.data;
      const cap = document.createElement('div');
      cap.className = 'cap';
      const ts = new Date(sh.at);
      cap.textContent = ts.toLocaleTimeString();
      d.appendChild(img); d.appendChild(cap);
      d.addEventListener('click', () => {
        const v = document.getElementById('shot-view');
        document.getElementById('shot-view-img').src = sh.data;
        v?.classList.add('on');
      });
      body.appendChild(d);
    });
  } else if (drawerKind === 'groups') {
    title.textContent = '窗口与分组';
    const mk = (label, sub, group) => {
      const d = document.createElement('div');
      d.className = 'drawer-group';
      d.textContent = label;
      if (sub) { const sm = document.createElement('small'); sm.textContent = sub; d.appendChild(sm); }
      d.addEventListener('click', () => send({ type: 'switch_view', group }));
      body.appendChild(d);
    };
    mk('home（桌面）', `${desktopIds.length} 个窗口在桌面上`, '');
    groupNames.forEach((g) => {
      const desc = groupDescs[g] || '';
      mk('#' + g, desc || '', g);
    });
    if (!groupNames.length) body.appendChild(drawerLine('', '还没有分组'));
  }
}

function replayDanmaku(dm) {
  const id = 'replay-' + Date.now() + '-' + Math.floor(Math.random() * 1e6);
  veilDanmaku(id, dm.content || '', dm.motion || '', 8000, dm.color || '',
              dm.size || 30, 0, dm.item || '', 1,
              undefined, undefined, 0, dm.region || '', !!dm.overlap);
}

function toggleDrawer(kind) {
  drawerKind = (drawerKind === kind) ? null : kind;
  renderDrawer();
}

// 点别处就收起抽屉 —— 和人直觉一致：点开弹幕列表，再点屏幕中间就收回去。
// 窗口是 iframe，点进 iframe 时 document 收不到 click（焦点离开本窗口），
// 所以同时听 window blur：焦点落进任何一扇窗也算"点了别处"。
// 抽屉自己、顶栏图标不算别处（点图标走 toggle，点抽屉里照常选弹幕）。
document.addEventListener('click', (e) => {
  if (!drawerKind) return;
  if (e.target.closest('#drawer') || e.target.closest('#navbar')) return;
  drawerKind = null;
  renderDrawer();
});
window.addEventListener('blur', () => {
  if (!drawerKind) return;
  // 延迟一拍：焦点可能是被抽屉里的输入框之外的控件抢走，也可能是 iframe。
  setTimeout(() => {
    if (drawerKind && !document.hasFocus()) { drawerKind = null; renderDrawer(); }
  }, 0);
});

document.getElementById('nav-talk')?.addEventListener('click', () => toggleDrawer('talk'));
document.getElementById('nav-danmaku')?.addEventListener('click', () => toggleDrawer('danmaku'));
document.getElementById('nav-groups')?.addEventListener('click', () => toggleDrawer('groups'));
document.getElementById('drawer-close')?.addEventListener('click', () => { drawerKind = null; renderDrawer(); });

// ===== vision: getDisplayMedia 共享当前标签页, 响应服务端的 capture 请求 =====
// ===== hover 抽屉: 悬停有内容的图标自动开, 移开自动关 =====
let hoverCloseTimer = null;
function openDrawerHover(kind) {
  if (kind === 'vision' && !visionStream) return;
  clearTimeout(hoverCloseTimer);
  if (drawerKind !== kind) { drawerKind = kind; renderDrawer(); }
}
function scheduleDrawerClose() {
  clearTimeout(hoverCloseTimer);
  hoverCloseTimer = setTimeout(() => {
    if (drawerKind) { drawerKind = null; renderDrawer(); }
  }, 300);
}
[['nav-talk', 'talk'], ['nav-danmaku', 'danmaku'], ['nav-vision', 'vision']].forEach(([id, kind]) => {
  const b = document.getElementById(id);
  if (!b) return;
  b.addEventListener('mouseenter', () => openDrawerHover(kind));
  b.addEventListener('mouseleave', scheduleDrawerClose);
});
{
  const dr = document.getElementById('drawer');
  if (dr) {
    dr.addEventListener('mouseenter', () => clearTimeout(hoverCloseTimer));
    dr.addEventListener('mouseleave', scheduleDrawerClose);
  }
}

