// ghost-in-bilibili service worker.
//
// 一条 WS 复用一个浏览器 session(一个扩展一个 SW)。内容脚本每 ~2s 的心跳消息
// 既续命(每次消息重置 SW 的 ~30s 空闲计时)又唤醒(睡了会被消息叫醒),所以这里
// 不靠 chrome.alarms,重连由内容脚本的下一条心跳自然触发。

const NODE = 'ws://127.0.0.1:23880/';
const BOOT = Date.now();

let ws = null;
let session = null;

async function getSession() {
  if (session) return session;
  const got = await chrome.storage.local.get('gib_session');
  session = got.gib_session || 's' + Math.random().toString(36).slice(2, 10);
  if (!got.gib_session) await chrome.storage.local.set({ gib_session: session });
  return session;
}

function ensureConnected() {
  if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) return;
  getSession().then((s) => {
    ws = new WebSocket(NODE);
    ws.onopen = () => {
      ws.send(JSON.stringify({ type: 'hello', session: s, boot: BOOT, ua: navigator.userAgent }));
    };
    ws.onmessage = (ev) => {
      let msg = {};
      try { msg = JSON.parse(ev.data); } catch (e) { return; }
      // 下行 cmd / say 都带 tab,路由到对应内容脚本
      if ((msg.type === 'cmd' || msg.type === 'say') && msg.tab != null) {
        chrome.tabs.sendMessage(msg.tab, msg, () => void chrome.runtime.lastError);
      }
      if (msg.type === 'open' && msg.url) {
        chrome.tabs.create({ url: msg.url });
      }
      if (msg.type === 'ghost_event') {
        chrome.tabs.query({}, (tabs) => {
          for (const t of tabs) {
            if (t.id != null) {
              chrome.tabs.sendMessage(t.id, msg, () => void chrome.runtime.lastError);
            }
          }
        });
      }
    };
    ws.onclose = () => { ws = null; };
    ws.onerror = () => { ws = null; };
  });
}

chrome.runtime.onStartup.addListener(ensureConnected);
chrome.runtime.onInstalled.addListener(ensureConnected);

// 内容脚本 → SW:盖 sender.tab.id 戳后转给 node。SW 睡着时这条消息会把它唤醒。
// 字幕抓取放在 SW 里做: 内容脚本在隔离世界, 跨域 fetch 受 CORS 限制;
// SW 有 host permissions, 可以直连 bilibili 的接口和字幕文件.
async function loadSubtitles(bvid) {
  try {
    const vr = await fetch(`https://api.bilibili.com/x/web-interface/view?bvid=${bvid}`, { credentials: 'include' });
    const vj = await vr.json();
    const vd = vj && vj.data;
    const cid = vd && (vd.cid || (vd.pages && vd.pages[0] && vd.pages[0].cid));
    if (!cid) return { lines: [], err: 'no cid', url: '' };
    const pr = await fetch(`https://api.bilibili.com/x/player/v2?bvid=${bvid}&cid=${cid}`, { credentials: 'include' });
    const pj = await pr.json();
    const subs = (pj && pj.data && pj.data.subtitle && pj.data.subtitle.subtitles) || [];
    if (!subs.length) return { lines: [], err: 'empty subtitle list', url: '' };
    const pick = subs.find((s) => /^(zh|ai-zh)/.test(s.lan || '')) || subs[0];
    let url = pick.subtitle_url || '';
    if (url.startsWith('//')) url = 'https:' + url;
    const sr = await fetch(url, { credentials: 'include' });
    const sj = await sr.json();
    const lines = (sj.body || []).map((l) => ({ from: l.from, to: l.to, content: l.content }));
    return { lines, err: '', url };
  } catch (e) {
    return { lines: [], err: String(e), url: '' };
  }
}

// 弹幕: 有 cid 就能从 comment.bilibili.com 拿整段 XML, 格式 <d p="时间,...">文本</d>.
async function loadDanmaku(bvid) {
  try {
    const vr = await fetch(`https://api.bilibili.com/x/web-interface/view?bvid=${bvid}`, { credentials: 'include' });
    const vj = await vr.json();
    const cid = vj && vj.data && vj.data.cid;
    if (!cid) return { lines: [], err: 'no cid' };
    const r = await fetch(`https://comment.bilibili.com/${cid}.xml`, { credentials: 'include' });
    const text = await r.text();
    const lines = [];
    const re = /<d p="([^"]*)">([^<]*)<\/d>/g;
    let m;
    while ((m = re.exec(text)) && lines.length < 6000) {
      const t = parseFloat(m[1].split(',')[0]);
      if (!isNaN(t)) lines.push({ from: t, to: t, content: m[2] });
    }
    return { lines, err: '' };
  } catch (e) {
    return { lines: [], err: String(e) };
  }
}

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  ensureConnected();
  if (sender.tab && sender.tab.id != null) msg.tab = sender.tab.id;
  if (msg.type === 'danmaku_request') {
    const tab = msg.tab;
    loadDanmaku(msg.bvid).then(({ lines, err }) => {
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: 'danmaku', tab, bvid: msg.bvid, lines }));
        ws.send(JSON.stringify({ type: 'input', tab, text: `[debug] danmaku ${msg.bvid}: ${lines.length} lines ${err}` }));
      }
    });
    sendResponse({ ok: true });
    return false;
  }
  if (msg.type === 'subtitle_request') {
    const tab = msg.tab;
    loadSubtitles(msg.bvid).then(({ lines, err, url }) => {
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: 'subtitle', tab, bvid: msg.bvid, lines }));
        ws.send(JSON.stringify({ type: 'input', tab, text: `[debug] subtitle ${msg.bvid}: ${lines.length} lines ${err} url=${url}` }));
      }
    });
    sendResponse({ ok: true });
    return false;
  }
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(msg));
  }
  sendResponse({ ok: true });
  return false;
});

// node → SW: the human pasted a link on the node's page; open it in a new tab.
// (tabs.create needs no extra permission; content scripts take over once loaded.)
