// ghost-in-bilibili content script.
//
// 页面侧界面:主球(灰=停 / 绿=授权感知本页)+ 环绕卫星(每颗=一项能力,绿=授权)。
// 界面挂在 Shadow DOM 里,和 B 站自己的样式互不干扰。
// 内容变化(B 站自动播放换视频)靠"url 变化 + video src 变化"双信号检测,不只盯 url。
// 模型下发的 cmd 只走枚举动作表,绝不在页面里 eval —— CSP 禁 unsafe-eval,这也是
// 安全性质:ghost 对页面的权力恰好是这张表。

(function () {
  if (document.getElementById('moss-gib-root')) return;

  // ---------------------------------------------------------------- styles
  const STYLE = `
    :host { all: initial; }
    * { box-sizing: border-box; }
    .widget {
      position: fixed; width: 48px; height: 48px;
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "PingFang SC", "Microsoft YaHei", sans-serif;
      -webkit-font-smoothing: antialiased;
    }
    .ball {
      position: absolute; inset: 0; border-radius: 50%; cursor: grab;
      background: radial-gradient(140% 140% at 30% 24%, #243346 0%, #131c27 55%, #0a1018 100%);
      border: 1px solid rgba(140, 165, 195, .22);
      box-shadow: 0 4px 18px rgba(0, 0, 0, .55), inset 0 1px 0 rgba(255, 255, 255, .07);
      display: flex; align-items: center; justify-content: center;
      transition: border-color .22s, box-shadow .22s, transform .18s;
      padding: 0; outline: none;
    }
    .ball:hover { transform: scale(1.06); }
    .ball:active { cursor: grabbing; }
    .ball svg { width: 23px; height: 23px; display: block; transition: color .22s, filter .22s; color: #7d8ea4; }
    .ball.on {
      border-color: rgba(61, 220, 143, .55);
      box-shadow: 0 0 0 1px rgba(61, 220, 143, .28), 0 0 22px rgba(61, 220, 143, .35), 0 4px 18px rgba(0, 0, 0, .55);
      background: radial-gradient(140% 140% at 30% 24%, #1d3a35 0%, #102a2a 55%, #0a1518 100%);
    }
    .ball.on svg { color: #3ddc8f; filter: drop-shadow(0 0 5px rgba(61, 220, 143, .6)); }
    .ball.on::after {
      content: ""; position: absolute; inset: -4px; border-radius: 50%;
      border: 1px solid rgba(61, 220, 143, .35);
      animation: pulse 2.4s ease-out infinite; pointer-events: none;
    }
    .widget.alive .ball {
      border-color: rgba(120, 200, 255, .55);
      box-shadow: 0 0 0 1px rgba(120, 200, 255, .22), 0 0 22px rgba(90, 180, 255, .38), 0 4px 18px rgba(0, 0, 0, .55);
    }
    .widget.alive .ball svg { color: #8fd0ff; filter: drop-shadow(0 0 6px rgba(120, 200, 255, .7)); }
    @keyframes pulse {
      0% { transform: scale(.9); opacity: .7; }
      70% { transform: scale(1.35); opacity: 0; }
      100% { transform: scale(1.35); opacity: 0; }
    }

    /* satellites: fan out to the left of the ball on hover */
    .sats {
      position: absolute; top: 50%; right: 58px; display: flex; gap: 8px;
      transform: translate(10px, -50%); opacity: 0; pointer-events: none;
      transition: opacity .2s ease, transform .2s ease;
    }
    .widget:hover .sats, .widget.pinned .sats { opacity: 1; pointer-events: auto; transform: translate(0, -50%); }
    .widget.flip .sats { right: auto; left: 58px; transform: translate(-10px, -50%); }
    .widget.flip:hover .sats, .widget.flip.pinned .sats { transform: translate(0, -50%); }

    .sat {
      position: relative; width: 30px; height: 30px; border-radius: 50%; cursor: pointer;
      background: #141d29; border: 1px solid #2a3a4e; color: #74869c;
      display: flex; align-items: center; justify-content: center; padding: 0;
      box-shadow: 0 3px 12px rgba(0, 0, 0, .45);
      transition: background .18s, color .18s, border-color .18s, transform .15s, box-shadow .18s;
    }
    .sat:hover { transform: translateY(-2px) scale(1.12); color: #a9bbcf; }
    .sat svg { width: 14px; height: 14px; display: block; }
    .sat.on {
      background: rgba(61, 220, 143, .14); border-color: rgba(61, 220, 143, .55); color: #3ddc8f;
      box-shadow: 0 0 12px rgba(61, 220, 143, .3), 0 3px 12px rgba(0, 0, 0, .45);
    }
    .sat .tip {
      position: absolute; top: calc(100% + 7px); left: 50%; transform: translateX(-50%) translateY(-3px);
      font-size: 10px; line-height: 1; white-space: nowrap; padding: 4px 7px; border-radius: 6px;
      background: rgba(10, 15, 22, .92); border: 1px solid #2a3a4e; color: #c3d1e2;
      opacity: 0; pointer-events: none; transition: opacity .15s, transform .15s;
    }
    .sat:hover .tip { opacity: 1; transform: translateX(-50%) translateY(0); }

    /* panel */
    .panel {
      position: fixed; width: 308px; display: none; flex-direction: column;
      background: rgba(13, 19, 28, .93); border: 1px solid rgba(90, 115, 145, .28);
      border-radius: 15px; padding: 12px 13px 11px; color: #dbe5f0;
      box-shadow: 0 16px 44px rgba(0, 0, 0, .55), inset 0 1px 0 rgba(255, 255, 255, .05);
      backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
      font-size: 12px;
    }
    .panel.show { display: flex; }
    .p-head { display: flex; align-items: center; gap: 7px; font-size: 11px; color: #8b9cb0; margin-bottom: 9px; }
    .p-head .dot { width: 7px; height: 7px; border-radius: 50%; background: #3ddc8f; box-shadow: 0 0 8px rgba(61, 220, 143, .7); }
    .p-head .title { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .p-head .now { font-family: ui-monospace, "SF Mono", Menlo, monospace; color: #6f8096; }

    .msgs { display: flex; flex-direction: column; gap: 6px; max-height: 130px; overflow-y: auto; margin-bottom: 9px; }
    .msgs:empty { display: none; }
    .msg {
      align-self: flex-start; max-width: 88%; padding: 6px 10px; border-radius: 11px 11px 11px 4px;
      background: rgba(61, 220, 143, .1); border: 1px solid rgba(61, 220, 143, .28); color: #cfeee0;
      line-height: 1.45; word-break: break-word;
    }
    .msg.me {
      align-self: flex-end; border-radius: 11px 11px 4px 11px;
      background: rgba(76, 125, 190, .16); border-color: rgba(76, 125, 190, .35); color: #cfe0f5;
    }

    .composer { display: flex; gap: 6px; }
    .composer input {
      flex: 1; min-width: 0; background: rgba(5, 10, 16, .75); color: #dbe5f0; font: inherit;
      border: 1px solid #2a3a4e; border-radius: 9px; padding: 7px 10px; outline: none;
      transition: border-color .15s;
    }
    .composer input:focus { border-color: rgba(61, 220, 143, .5); }
    .composer input::placeholder { color: #566477; }
    .composer button {
      background: rgba(61, 220, 143, .14); color: #3ddc8f; border: 1px solid rgba(61, 220, 143, .4);
      border-radius: 9px; padding: 0 12px; font: inherit; cursor: pointer;
    }
    .composer button:hover { background: rgba(61, 220, 143, .22); }
  `;

  const GHOST_SVG = `<svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
    <path d="M12 2.2c-4.9 0-8.6 3.5-8.6 8.4v6.1c0 1.5-1 2.2-1 2.2h19.2s-1-.7-1-2.2v-6.1c0-4.9-3.7-8.4-8.6-8.4z"
          stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"/>
    <circle cx="9" cy="11.4" r="1.3" fill="currentColor"/>
    <circle cx="15" cy="11.4" r="1.3" fill="currentColor"/>
    <path d="M9.6 15.2c.7.6 1.5.9 2.4.9s1.7-.3 2.4-.9" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
  </svg>`;

  const ICONS = {
    sense: `<svg viewBox="0 0 24 24" fill="none"><path d="M2.5 12S6 5.5 12 5.5 21.5 12 21.5 12 18 18.5 12 18.5 2.5 12 2.5 12z" stroke="currentColor" stroke-width="1.8"/><circle cx="12" cy="12" r="3" stroke="currentColor" stroke-width="1.8"/></svg>`,
    control: `<svg viewBox="0 0 24 24" fill="none"><path d="M8 5.5v13l10.5-6.5L8 5.5z" fill="currentColor"/></svg>`,
    subtitle: `<svg viewBox="0 0 24 24" fill="none"><rect x="3" y="5" width="18" height="14" rx="3" stroke="currentColor" stroke-width="1.8"/><path d="M7 14h4M13 14h4M7 10.5h3M12.5 10.5H17" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/></svg>`,
    interact: `<svg viewBox="0 0 24 24" fill="none"><path d="M20.5 11.5c0 3.9-3.8 7-8.5 7-1 0-2-.15-2.9-.4L4 20l1.1-3.3C3.8 15.4 3 13.6 3 11.5c0-3.9 3.8-7 8.5-7s9 3.1 9 7z" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/></svg>`,
  };

  const GROUPS = [
    { key: 'sense', label: '状态' },
    { key: 'control', label: '控制' },
    { key: 'subtitle', label: '字幕' },
    { key: 'interact', label: '弹幕' },
  ];

  let presence = false;
  const grants = { sense: false, control: false, subtitle: false, interact: false };
  let lastHref = location.href;
  let lastSrc = '';

  const bvid = () => (location.href.match(/BV[0-9A-Za-z]{10}/) || [])[0] || null;
  const title = () => document.title;

  function send(msg) {
    try { chrome.runtime.sendMessage(msg, () => void chrome.runtime.lastError); } catch (e) {}
  }

  function findVideo() {
    let v = document.querySelector('video');
    if (v) return v;
    for (const sel of ['bwp-video', 'bilibili-player', '.bpx-player-video-wrap']) {
      const el = document.querySelector(sel);
      if (el && el.shadowRoot) {
        v = el.shadowRoot.querySelector('video');
        if (v) return v;
      }
    }
    return null;
  }

  // ---------------------------------------------------------------- DOM
  const host = document.createElement('div');
  host.id = 'moss-gib-root';
  host.style.cssText = 'position:fixed;left:0;top:0;width:0;height:0;z-index:2147483647;';
  const shadow = host.attachShadow({ mode: 'open' });
  shadow.innerHTML = `<style>${STYLE}</style>`;
  (document.documentElement || document.body).appendChild(host);

  const widget = document.createElement('div');
  widget.className = 'widget';
  widget.innerHTML = `
    <div class="sats"></div>
    <button class="ball" aria-label="ghost">${GHOST_SVG}</button>
  `;
  shadow.appendChild(widget);

  const ball = widget.querySelector('.ball');
  const satsWrap = widget.querySelector('.sats');
  const sats = GROUPS.map((g) => {
    const s = document.createElement('button');
    s.className = 'sat';
    s.innerHTML = `${ICONS[g.key]}<span class="tip">${g.label}</span>`;
    s.addEventListener('click', (e) => {
      e.stopPropagation();
      grants[g.key] = !grants[g.key];
      paintSat(s, grants[g.key]);
      send({ type: 'auth', group: g.key, on: grants[g.key] });
      if (g.key === 'subtitle' && grants[g.key]) fetchSubtitles(true);
      if (g.key === 'interact' && grants[g.key]) fetchDanmaku(true);
    });
    satsWrap.appendChild(s);
    return s;
  });

  function paintSat(s, on) { s.classList.toggle('on', on); }

  // panel
  const panel = document.createElement('div');
  panel.className = 'panel';
  panel.innerHTML = `
    <div class="p-head">
      <span class="dot"></span>
      <span class="title">感知中</span>
      <span class="now">0:00</span>
    </div>
    <div class="msgs"></div>
    <div class="composer">
      <input type="text" placeholder="对 ghost 说…（回车发送）">
      <button type="button">发</button>
    </div>
  `;
  shadow.appendChild(panel);

  const headTitle = panel.querySelector('.p-head .title');
  const headNow = panel.querySelector('.p-head .now');
  const msgsEl = panel.querySelector('.msgs');
  const input = panel.querySelector('.composer input');
  const sendBtn = panel.querySelector('.composer button');

  function addMsg(text, mine) {
    const el = document.createElement('div');
    el.className = 'msg' + (mine ? ' me' : '');
    el.textContent = text;
    msgsEl.appendChild(el);
    msgsEl.scrollTop = msgsEl.scrollHeight;
  }

  function pushInput() {
    const text = input.value.trim();
    if (!text) return;
    send({ type: 'input', text });
    addMsg(text, true);
    input.value = '';
  }
  sendBtn.addEventListener('click', pushInput);
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.isComposing) { e.preventDefault(); pushInput(); }
  });
  panel.addEventListener('mousedown', (e) => e.stopPropagation());
  panel.addEventListener('click', (e) => e.stopPropagation());

  // ---------------------------------------------------------------- position
  const POS_KEY = 'gib_pos_v1';
  let pos = { left: window.innerWidth - 48 - 22, top: 74 };
  try {
    const saved = JSON.parse(localStorage.getItem(POS_KEY) || 'null');
    if (saved && typeof saved.left === 'number') pos = saved;
  } catch (e) {}

  function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

  function place() {
    pos.left = clamp(pos.left, 8, window.innerWidth - 48 - 8);
    pos.top = clamp(pos.top, 8, window.innerHeight - 48 - 8);
    widget.style.left = pos.left + 'px';
    widget.style.top = pos.top + 'px';
    widget.classList.toggle('flip', pos.left < 250);

    // panel under (or above) the ball, aligned not to leave the viewport
    let left = pos.left - 308 + 48;
    left = clamp(left, 10, window.innerWidth - 308 - 10);
    let top = pos.top + 48 + 12;
    if (top + 220 > window.innerHeight - 10) top = Math.max(10, pos.top - 220 - 12);
    panel.style.left = left + 'px';
    panel.style.top = top + 'px';
  }
  place();
  window.addEventListener('resize', place);

  // drag vs click
  let drag = null, dragged = false;
  ball.addEventListener('mousedown', (e) => {
    e.preventDefault();
    drag = { dx: e.clientX - pos.left, dy: e.clientY - pos.top };
    dragged = false;
  });
  document.addEventListener('mousemove', (e) => {
    if (!drag) return;
    if (Math.abs(e.clientX - drag.dx - pos.left) + Math.abs(e.clientY - drag.dy - pos.top) > 3) dragged = true;
    if (!dragged) return;
    pos.left = e.clientX - drag.dx;
    pos.top = e.clientY - drag.dy;
    place();
  });
  document.addEventListener('mouseup', () => {
    if (drag && dragged) {
      try { localStorage.setItem(POS_KEY, JSON.stringify(pos)); } catch (e) {}
    }
    drag = null;
  });

  function updateHead() {
    headTitle.textContent = bvid() || '非视频页';
  }

  ball.addEventListener('click', (e) => {
    e.stopPropagation();
    if (dragged) { dragged = false; return; }
    presence = !presence;
    ball.classList.toggle('on', presence);
    widget.classList.toggle('pinned', presence);
    panel.classList.toggle('show', presence);
    if (presence) { updateHead(); place(); }
    send({ type: 'auth', group: null, on: presence });
  });

  // clicking the page outside the panel folds it (presence stays on)
  document.addEventListener('click', () => {
    if (panel.classList.contains('show') && !drag) panel.classList.remove('show');
  });

  // ---------------------------------------------------------------- cmd + say
  const ACTIONS = {
    play: async () => { const v = findVideo(); if (!v) throw new Error('video not found'); await v.play(); return 'playing'; },
    pause: () => { const v = findVideo(); if (!v) throw new Error('video not found'); v.pause(); return 'paused'; },
    seek: (sec) => { const v = findVideo(); if (!v) throw new Error('video not found'); v.currentTime = sec; return 'seeked ' + sec; },
    speed: (r) => { const v = findVideo(); if (!v) throw new Error('video not found'); v.playbackRate = r; return 'speed ' + r; },
  };

  async function execAction(cmd) {
    const fn = ACTIONS[cmd.action];
    if (!fn) return { ok: false, error: 'unknown action ' + cmd.action };
    try {
      const result = await fn(cmd.value);
      return { ok: true, result: result === undefined ? '(done)' : String(result) };
    } catch (e) {
      return { ok: false, error: e.name + ': ' + e.message };
    }
  }

  chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
    if (msg.type === 'cmd') {
      execAction(msg).then((result) => {
        send({ type: 'result', cid: msg.cid, ...result });
      });
      sendResponse({ ok: true });
      return false;
    }
    if (msg.type === 'ghost_event') {
      onGhostEvent(msg);
      sendResponse({ ok: true });
      return false;
    }
    if (msg.type === 'say') {
      addMsg(msg.text, false);
      if (!panel.classList.contains('show')) {
        panel.classList.add('show');
        widget.classList.add('pinned');
        place();
      }
      sendResponse({ ok: true });
      return false;
    }
  });

  // ---------------------------------------------------------------- subtitles
  // 字幕卫星授权后:从播放器接口拿当前视频的整条字幕轨,bvid 变了重取一次;
  // 隐私在 node 侧剥(只留 from/to/content)。
  let danmakuFor = '';
  function fetchDanmaku(force) {
    const bv = bvid();
    if (!bv || !grants.interact) return;
    if (!force && danmakuFor === bv) return;
    danmakuFor = bv;
    send({ type: 'danmaku_request', bvid: bv });
  }

  let subtitleFor = '';
  function fetchSubtitles(force) {
    const bv = bvid();
    if (!bv || !grants.subtitle) return;
    if (!force && subtitleFor === bv) return;
    subtitleFor = bv;
    send({ type: 'subtitle_request', bvid: bv });
  }

  // ---------------------------------------------------------------- ghost events
  // 节点把 ghost 的事件中继过来:thinking / tool / output 时球会亮一下,idle 熄灭;
  // 面板的标题行短暂显示事件摘要 —— 人在 B 站页面也能看出 ghost 还活着。
  let aliveTimer = null;
  let eventTimer = null;
  function onGhostEvent(ev) {
    const name = ev.event || '';
    const content = (ev.content || '').trim();
    if (/(^|\/)idle$/.test(name)) {
      widget.classList.remove('alive');
    } else {
      widget.classList.add('alive');
      clearTimeout(aliveTimer);
      aliveTimer = setTimeout(() => widget.classList.remove('alive'), 4000);
    }
    if (content) {
      headTitle.textContent = content.slice(0, 60);
      clearTimeout(eventTimer);
      eventTimer = setTimeout(() => updateHead(), 5000);
    }
  }

  // ---------------------------------------------------------------- reporting
  function reportContent() {
    send({ type: 'content', bvid: bvid(), title: title(), url: location.href });
    updateHead();
  }

  function reportState() {
    const v = findVideo();
    if (!v) return;
    send({
      type: 'state', t: v.currentTime, paused: v.paused,
      rate: v.playbackRate, duration: (v.duration || 0),
    });
    const sec = Math.floor(v.currentTime || 0);
    headNow.textContent = Math.floor(sec / 60) + ':' + String(sec % 60).padStart(2, '0');
  }

  function watchContent() {
    setInterval(() => {
      const v = findVideo();
      const src = v ? (v.currentSrc || v.src) : '';
      if (location.href !== lastHref || src !== lastSrc) {
        lastHref = location.href;
        lastSrc = src;
        reportContent();
        if (grants.subtitle) fetchSubtitles(true);
        if (grants.interact) fetchDanmaku(true);
      }
    }, 1000);
  }

  reportContent();
  watchContent();
  setInterval(reportState, 2000);
})();
