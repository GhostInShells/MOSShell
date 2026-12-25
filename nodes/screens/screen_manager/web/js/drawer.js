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
let talkLog = [];       // 屏上收到过的对话（服务端 journal 回填 + 实时追加）
let eventLog = [];      // 非对话的 ghost 事件（工具调用等），与对话同列进统一消息列表
let danmakuLog = [];    // 飞过的弹幕（最近的在最后），点一条可重发
let drawerKind = null;  // null | 'notes' | 'talk' | 'danmaku' | 'vision' | 'groups'
let askItems = [];     // ask history (from server journal + live frames) — the checkpoints
let qaPending = null;  // the pending ask shown in the prompt above the input
let qaSelected = new Set();  // 1-based option indices selected locally
let inboxEntries = []; // bell inbox: unread notes, newest first (server-ordered)

function updateInboxBadge() {
  const b = document.getElementById('nav-inbox-count');
  if (!b) return;
  const n = inboxEntries.filter((e) => !e.read).length;
  b.textContent = n > 0 ? String(n) : '';
  b.classList.toggle('on', n > 0);
}
function applyInbox(entries) {
  inboxEntries = Array.isArray(entries) ? entries : [];
  updateInboxBadge();
  if (drawerKind === 'inbox') renderDrawer();
}
function markInboxRead(ids) {
  let changed = false;
  inboxEntries.forEach((e) => { if (ids.includes(e.id) && !e.read) { e.read = true; changed = true; } });
  if (changed) { updateInboxBadge(); send({ type: 'inbox_read', ids }); }
}

function applyQa(entry) {
  qaPending = entry || null;
  qaSelected = new Set();
  renderQaPrompt();
}
function clearQa() {
  if (!qaPending) return;
  qaPending = null;
  qaSelected = new Set();
  renderQaPrompt();
}
function _placeQa() {
  // 问题条放在输入框正上方; 没有输入框的语音模式下放在语音列上方.
  const box = document.getElementById('qa-prompt');
  if (!box) return;
  const input = document.getElementById('voice-input');
  const wrap = document.getElementById('voice-wrap');
  let anchor = wrap;
  if (input && getComputedStyle(input).display !== 'none') anchor = input;
  if (!anchor) return;
  const r = anchor.getBoundingClientRect();
  if (!r.width || !r.height) return;
  box.style.right = (window.innerWidth - r.right) + 'px';
  box.style.left = 'auto';
  box.style.bottom = (window.innerHeight - r.top + 8) + 'px';
}

function renderQaPrompt() {
  const box = document.getElementById('qa-prompt');
  if (!box) return;
  if (!qaPending || !qaPending.options || !qaPending.options.length) {
    box.classList.remove('on');
    return;
  }
  _placeQa();
  const q = document.getElementById('qa-question');
  if (q) q.textContent = '#' + qaPending.seq + ' ' + (qaPending.question || '');
  const opts = document.getElementById('qa-options');
  if (opts) {
    opts.replaceChildren();
    qaPending.options.forEach((text, idx) => {
      const k = idx + 1;
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'qa-option' + (qaSelected.has(k) ? ' on' : '');
      b.textContent = k + ' ' + text;
      b.addEventListener('click', (e) => {
        e.stopPropagation();
        if (qaSelected.has(k)) qaSelected.delete(k);
        else {
          const n = Math.max(1, qaPending.n || 1);
          if (qaSelected.size >= n) { if (n === 1) qaSelected.clear(); else return; }
          qaSelected.add(k);
        }
        renderQaPrompt();
        send({ type: 'ask_select', seq: qaPending.seq,
               selected: Array.from(qaSelected).sort((a, b) => a - b) });
      });
      opts.appendChild(b);
    });
  }
  box.classList.add('on');
}
// 人一有输入动作 (打字 / 按住说话 / 开口): pending 的 ask 就 ignore 掉.
function dismissQa() {
  if (!qaPending) return;
  const seq = qaPending.seq;
  clearQa();
  send({ type: 'ask_dismiss', seq });
}

// 服务端 journal 回填（页面启动/重连拉回来的记忆）.
function applyJournal(f) {
  const j = Array.isArray(f.journal) ? f.journal : [];
  talkLog = [];
  reasonBlocks.length = 0;
  askItems = [];
  eventLog = [];
  for (const e of j) {
    if (e.kind === 'talk') {
      talkLog.push({ role: e.role || 'user', text: e.text || '', at: e.at || 0 });
    } else if (e.kind === 'tool') {
      eventLog.push({ text: e.text || '', at: e.at || 0 });
    } else if (e.kind === 'reasoning' || e.kind === 'content') {
      reasonBlocks.push({ kind: e.kind, text: e.text || '', at: (e.at || 0) * 1000, done: true });
    } else if (e.kind === 'ask') {
      askItems.push(e);
    }
  }
  // 回填也必须受实时路径的同一套上限约束 —— 服务端 journal 很长时，重连/刷新
  // 不能一次性把几千条灌进内存.
  if (talkLog.length > 300) talkLog.splice(0, talkLog.length - 300);
  if (eventLog.length > 300) eventLog.splice(0, eventLog.length - 300);
  if (askItems.length > 200) askItems.splice(0, askItems.length - 200);
  if (typeof REASON_KEEP_BLOCKS === 'number' && reasonBlocks.length > REASON_KEEP_BLOCKS) {
    reasonBlocks.splice(0, reasonBlocks.length - REASON_KEEP_BLOCKS);
  }
  if (f.ask) applyQa(f.ask); else clearQa();
  if (typeof syncReasoningIcon === 'function') syncReasoningIcon();
  if (drawerKind === 'notes' || drawerKind === 'talk' || drawerKind === 'reasoning') renderDrawer();
}

// One live entry arriving after the page connected (typed input, tool call, ...).
function applyJournalEntry(e) {
  if (!e) return;
  if (e.kind === 'talk') {
    talkLog.push({ role: e.role || 'user', text: e.text || '', at: e.at || 0 });
    if (talkLog.length > 300) talkLog.splice(0, talkLog.length - 300);
  } else if (e.kind === 'tool') {
    eventLog.push({ text: e.text || '', at: e.at || 0 });
    if (eventLog.length > 300) eventLog.splice(0, eventLog.length - 300);
  } else {
    return;
  }
  if (drawerKind === 'notes' || drawerKind === 'talk') renderDrawer();
}

function _entryCard(cls, tag, text) {
  const d = document.createElement('div');
  d.className = 'drawer-entry ' + cls;
  const tg = document.createElement('span');
  tg.className = 'de-tag';
  tg.textContent = tag;
  const b = document.createElement('span');
  b.className = 'de-body';
  b.textContent = text || '';
  d.append(tg, b);
  return d;
}

// ---- 轻量 markdown -> 安全 HTML（抽屉里的 answer/thinking 正文用） ----
function _escHtml(t) {
  return String(t == null ? '' : t)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}
function _mdInline(t) {
  let s = _escHtml(t);
  s = s.replace(/`([^`]+)`/g, '<code>$1</code>');
  s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(^|[^*])\*([^*\n]+)\*/g, '$1<em>$2</em>');
  s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
                '<a href="$2" target="_blank" rel="noopener">$1</a>');
  return s;
}
function mdToHtml(text) {
  const lines = String(text || '').replace(/\r\n?/g, '\n').split('\n');
  const out = [];
  let inCode = false, code = [], list = null; // 'ul' | 'ol'
  const closeList = () => { if (list) { out.push('</' + list + '>'); list = null; } };
  for (const raw of lines) {
    const line = raw.replace(/\s+$/, '');
    if (/^```/.test(line)) {
      if (inCode) { out.push('<pre><code>' + _escHtml(code.join('\n')) + '</code></pre>'); code = []; inCode = false; }
      else { closeList(); inCode = true; }
      continue;
    }
    if (inCode) { code.push(raw); continue; }
    if (!line.trim()) { closeList(); continue; }
    const h = /^(#{1,4})\s+(.*)$/.exec(line);
    if (h) { closeList(); const n = h[1].length; out.push('<h' + n + '>' + _mdInline(h[2]) + '</h' + n + '>'); continue; }
    const ul = /^\s*[-*+]\s+(.*)$/.exec(line);
    if (ul) {
      if (list !== 'ul') { closeList(); out.push('<ul>'); list = 'ul'; }
      out.push('<li>' + _mdInline(ul[1]) + '</li>'); continue;
    }
    const ol = /^\s*\d+[.)]\s+(.*)$/.exec(line);
    if (ol) {
      if (list !== 'ol') { closeList(); out.push('<ol>'); list = 'ol'; }
      out.push('<li>' + _mdInline(ol[1]) + '</li>'); continue;
    }
    const bq = /^\s*>\s?(.*)$/.exec(line);
    if (bq) { closeList(); out.push('<blockquote>' + _mdInline(bq[1]) + '</blockquote>'); continue; }
    closeList();
    out.push('<p>' + _mdInline(line) + '</p>');
  }
  if (inCode) out.push('<pre><code>' + _escHtml(code.join('\n')) + '</code></pre>');
  closeList();
  return out.join('');
}
function _mdPreview(text) {
  const t = String(text || '').replace(/```[\s\S]*?```/g, ' ').replace(/[#>*`_\[\]()]/g, ' ')
    .replace(/\s+/g, ' ').trim();
  return t.length > 48 ? t.slice(0, 48) + '…' : t;
}

// thinking / answer 在抽屉里折叠: thinking 默认收起（summary 带一行预览）, answer 默认展开.
// 正文走轻量 markdown 渲染.
function _collapsibleCard(cls, tag, text, open) {
  const d = document.createElement('details');
  d.className = 'drawer-entry fold ' + cls;
  if (open) d.open = true;
  const s = document.createElement('summary');
  s.className = 'de-tag';
  s.textContent = tag + (cls === 'thinking' ? ' · ' + _mdPreview(text) : '');
  const b = document.createElement('div');
  b.className = 'de-body md';
  b.innerHTML = mdToHtml(text || '');
  d.append(s, b);
  return d;
}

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
  document.getElementById('nav-inbox')?.classList.toggle('on', drawerKind === 'inbox');
  if (drawerKind === 'notes') {
    title.textContent = '记录';
    const entries = [];
    talkLog.forEach((ln) => entries.push({
      at: ((ln.at || 0) < 1e12 ? (ln.at || 0) * 1000 : (ln.at || 0)),
      kind: 'talk', cls: 'talk ' + (ln.role === 'ghost' ? 'ghost' : 'user'),
      tag: (ln.role === 'ghost' ? 'ghost' : 'me') + ' · ' + new Date((ln.at || 0) < 1e12 ? (ln.at || 0) * 1000 : (ln.at || 0)).toLocaleTimeString(),
      text: ln.text,
    }));
    reasonBlocks.forEach((b) => entries.push({
      at: b.at || 0, kind: 'reason',
      cls: b.kind === 'content' ? 'answer' : 'thinking',
      tag: (b.kind === 'content' ? 'answer' : 'thinking') + ' · ' + new Date(b.at || 0).toLocaleTimeString(),
      text: b.text,
    }));
    eventLog.forEach((e) => {
      const ms = (e.at || 0) < 1e12 ? (e.at || 0) * 1000 : (e.at || 0);
      entries.push({
        at: ms, kind: 'event', cls: 'tool',
        tag: 'tool · ' + new Date(ms).toLocaleTimeString(),
        text: e.text,
      });
    });
    askItems.forEach((a) => {
      const selected = (a.selected || []).join(',');
      const status = a.status || 'pending';
      const details = (a.options || []).map((o, i) => `${i + 1}. ${o}`).join('  ');
      entries.push({
        at: ((a.at || 0) < 1e12 ? (a.at || 0) * 1000 : (a.at || 0)),
        kind: 'ask', cls: 'ask',
        tag: 'ask #' + a.seq + ' ' + status + (selected ? ' → ' + selected : ''),
        text: (a.question || '') + (details ? '  [' + details + ']' : ''),
      });
    });
    entries.sort((a, b) => (a.at || 0) - (b.at || 0));
    if (!entries.length) body.appendChild(drawerLine('', '还没有记录'));
    entries.forEach((e) => {
      if (e.kind === 'reason') {
        const open = e.cls === 'answer' && typeof drawerKind !== 'undefined';
        body.appendChild(_collapsibleCard(e.cls, e.tag, e.text, open));
      } else body.appendChild(_entryCard(e.cls, e.tag, e.text));
    });
    body.scrollTop = body.scrollHeight;
  } else if (drawerKind === 'inbox') {
    title.textContent = '未读';
    if (!inboxEntries.length) body.appendChild(drawerLine('', '没有未读'));
    inboxEntries.forEach((e) => {
      const d = document.createElement('div');
      d.className = 'drawer-inbox' + (e.read ? ' read' : '');
      const tag = document.createElement('div');
      tag.className = 'ib-tag';
      tag.textContent = (e.kind || 'note') + ' · ' + new Date((e.at || 0) * 1000).toLocaleTimeString();
      const ttl = document.createElement('div');
      ttl.className = 'ib-title';
      ttl.textContent = e.title || '';
      d.append(tag, ttl);
      if (e.text) {
        const tx = document.createElement('div');
        tx.className = 'ib-text';
        tx.textContent = e.text;
        d.append(tx);
      }
      // 扫过就当读过（只改未读，不代表「已处理」）。
      d.addEventListener('mouseenter', () => markInboxRead([e.id]));
      d.addEventListener('click', () => {
        markInboxRead([e.id]);
        if (e.item_id) send({ type: 'focus', id: e.item_id });
        else if (e.url) window.open(e.url, '_blank', 'noopener');
      });
      body.appendChild(d);
    });
  } else if (drawerKind === 'audio') {
    if (typeof renderAudioDrawer === 'function') renderAudioDrawer(body, title);
  } else if (drawerKind === 'reasoning') {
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
  if (e.target.closest('#drawer') || e.target.closest('#navbar')
      || e.target.closest('#voice-checkpoint')) return;
  drawerKind = null;
  renderDrawer();
});
window.addEventListener('resize', () => { if (qaPending) _placeQa(); });
{
  for (const id of ['voice-bar', 'voice-input', 'voice-text']) {
    const el = document.getElementById(id);
    if (el && typeof ResizeObserver !== 'undefined') {
      new ResizeObserver(() => { if (qaPending) _placeQa(); }).observe(el);
    }
  }
}
window.addEventListener('blur', () => {
  if (!drawerKind) return;
  // 延迟一拍：焦点可能是被抽屉里的输入框之外的控件抢走，也可能是 iframe。
  setTimeout(() => {
    if (drawerKind && !document.hasFocus()) { drawerKind = null; renderDrawer(); }
  }, 0);
});

document.getElementById('nav-inbox')?.addEventListener('click', () => toggleDrawer('inbox'));
document.getElementById('voice-checkpoint')?.addEventListener('click', (e) => {
  e.stopPropagation();   // 否则 document 的"点别处收起抽屉"会立刻把刚打开的抽屉关掉
  toggleDrawer('notes');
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
  if (drawerKind !== kind) {
    drawerKind = kind;
    // hover 打开不算确认；点按(=toggleDrawer)才把 checkpoints 标已读。
    renderDrawer();
  }
}
function scheduleDrawerClose() {
  clearTimeout(hoverCloseTimer);
  hoverCloseTimer = setTimeout(() => {
    if (drawerKind) { drawerKind = null; renderDrawer(); }
  }, 300);
}
[['nav-inbox', 'inbox'], ['nav-talk', 'talk'], ['nav-danmaku', 'danmaku'], ['nav-vision', 'vision']].forEach(([id, kind]) => {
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

