// web/js/reasoning.js — reasoning — the model's stream deltas: bubbles + drawer

// The protocol (types/topics/ghost.py): ghost/reasoning/delta and ghost/content/delta
// carry chunks of text in arrival order; one contiguous run of the same kind is one
// block, closed by any other ghost event (the server sends stream_end). Blocks are
// kept here so the drawer can show them after the bubbles have faded.

const reasonBlocks = [];
const REASON_KEEP_BLOCKS = 80;
let reasonActive = null;          // the block currently streaming, if any
let reasonSource = '';            // 'reasoning' | 'content' | ''
const bubbleHideTimers = { thinking: null, answer: null };

function _reasonBlockText(kind) {
  for (let i = reasonBlocks.length - 1; i >= 0; i--) {
    if (reasonBlocks[i].kind === kind) return reasonBlocks[i].text;
  }
  return '';
}

function _placeBubbles() {
  // 贴在语音列（#voice-wrap）左侧：气泡顶边与右侧最高图标（拖拽手柄）齐平，宽度与静音输入框一致。
  const el = document.getElementById('ghost-bubbles');
  const wrap = document.getElementById('voice-wrap');
  if (!el || !wrap) return;
  const r = wrap.getBoundingClientRect();
  if (!r.width || !r.height) return;
  // 顶边对齐最上面的可见图标: 不在 home 时 voice-grip 是 display:none(getBoundingClientRect top=0,
  // 曾把 thinking/answer 气泡顶到页面最顶端), 这时要改用 Ghost 图标.
  let top = r.top;
  for (const id of ['voice-grip', 'voice-ghost-icon']) {
    const el2 = document.getElementById(id);
    if (el2 && getComputedStyle(el2).display !== 'none') {
      top = el2.getBoundingClientRect().top;
      break;
    }
  }
  el.style.top = top + 'px';
  el.style.bottom = 'auto';
  el.style.right = (window.innerWidth - r.left + 16) + 'px';
}

function _showBubble(id) {
  const el = document.getElementById(id);
  if (!el) return;
  _placeBubbles();
  // 位置只有一个：新的 thinking/answer/tool 气泡接管，其余立刻退场，绝不同时叠着。
  for (const other of ['bubble-thinking', 'bubble-answer', 'bubble-tool', 'bubble-expect']) {
    if (other !== id) document.getElementById(other)?.classList.remove('on');
  }
  el.classList.add('on');
}
function _hideBubble(id) {
  const el = document.getElementById(id);
  if (el) el.classList.remove('on');
}
function _clearHideTimer(kind) {
  if (bubbleHideTimers[kind]) { clearTimeout(bubbleHideTimers[kind]); bubbleHideTimers[kind] = null; }
}
function _scheduleHide(kind, ms) {
  _clearHideTimer(kind);
  bubbleHideTimers[kind] = setTimeout(() => {
    bubbleHideTimers[kind] = null;
    _hideBubble(kind === 'reasoning' ? 'bubble-thinking' : 'bubble-answer');
  }, ms);
}

// 阻塞在工具上时的小提示: 工具名 + 一直在点的省略号 —— 人能看到"卡在哪一步".
function setToolBubble(text) {
  const el = document.getElementById('bubble-tool');
  if (!el) return;
  const label = (text || '').trim();
  if (!label) { _hideBubble('bubble-tool'); return; }
  const t = el.querySelector('.bubble-text');
  if (t) t.textContent = label;
  _showBubble('bubble-tool');
}

function _paintBubbles() {
  const thinkEl = document.getElementById('bubble-thinking');
  const answerEl = document.getElementById('bubble-answer');
  if (thinkEl) {
    const text = _reasonBlockText('reasoning');
    const t = thinkEl.querySelector('.bubble-text');
    if (t && t.textContent !== text) { t.textContent = text; t.scrollTop = t.scrollHeight; }
  }
  if (answerEl) {
    const text = _reasonBlockText('content');
    const t = answerEl.querySelector('.bubble-text');
    if (t && t.textContent !== text) { t.textContent = text; t.scrollTop = t.scrollHeight; }
  }
}

function syncReasoningIcon() {
  const b = document.getElementById('nav-reasoning');
  if (!b) return;
  const active = reasonSource === 'reasoning';
  b.classList.toggle('on', active || drawerKind === 'reasoning');
  b.classList.toggle('streaming', active);
  b.dataset.hint = active
    ? 'thinking… — 点击查看流式内容'
    : 'thinking & answer — 点击查看流式内容';
}

function onStreamDelta(f) {
  const stream = f.stream === 'content' ? 'content' : 'reasoning';
  const kind = stream === 'content' ? 'content' : 'reasoning';
  const text = f.text || '';
  if (!text) return;
  if (!reasonActive || reasonActive.kind !== kind) {
    if (reasonActive) reasonActive.done = true;
    reasonActive = { kind, text: '', at: Date.now(), done: false };
    reasonBlocks.push(reasonActive);
    if (reasonBlocks.length > REASON_KEEP_BLOCKS) {
      reasonBlocks.splice(0, reasonBlocks.length - REASON_KEEP_BLOCKS);
    }
  }
  reasonActive.text += text;
  reasonSource = stream;
  setToolBubble('');   // 模型又开始写思考/答案了, 工具那一步已经过去
  if (typeof dismissHeard === 'function') dismissHeard();
  _clearHideTimer(stream);
  if (stream === 'reasoning') _showBubble('bubble-thinking');
  else _showBubble('bubble-answer');
  _paintBubbles();
  syncReasoningIcon();
  if (drawerKind === 'reasoning') liveUpdateReasoningDrawer();
}

function onStreamEnd(f) {
  const stream = f.stream === 'content' ? 'content' : 'reasoning';
  if (reasonActive && reasonActive.kind === stream) {
    reasonActive.done = true;
    reasonActive = null;
    reasonSource = '';
  }
  // answer lingers longer than thinking: it is what someone looked up to read.
  _scheduleHide(stream, stream === 'content' ? 9000 : 1600);
  if (drawerKind === 'reasoning' || drawerKind === 'notes') renderDrawer();
  syncReasoningIcon();
}

function onStreamReset() {
  reasonBlocks.length = 0;
  reasonActive = null;
  reasonSource = '';
  _clearHideTimer('reasoning');
  _clearHideTimer('content');
  _hideBubble('bubble-thinking');
  _hideBubble('bubble-answer');
  _hideBubble('bubble-tool');
  if (drawerKind === 'reasoning') renderDrawer();
  syncReasoningIcon();
}

function _reasonTime(at) {
  try { return new Date(at).toLocaleTimeString(); } catch (e) { return ''; }
}

function _reasonLabel(block) {
  return (block.kind === 'content' ? 'answer' : 'thinking')
    + ' · ' + _reasonTime(block.at) + ' · ' + block.text.length + ' chars';
}

function renderReasoningDrawer(body, title) {
  title.textContent = 'thinking & answer';
  if (!reasonBlocks.length) {
    body.appendChild(drawerLine('', '还没有 reasoning / answer 流'));
    return;
  }
  reasonBlocks.forEach((block, i) => {
    const d = document.createElement('details');
    d.className = 'reason-block kind-' + block.kind;
    d.dataset.idx = String(i);
    if (i === reasonBlocks.length - 1) d.open = true;
    const s = document.createElement('summary');
    s.textContent = _reasonLabel(block);
    const t = document.createElement('div');
    t.className = 'rb-text';
    t.textContent = block.text;
    d.appendChild(s); d.appendChild(t);
    body.appendChild(d);
  });
  body.scrollTop = body.scrollHeight;
}

function liveUpdateReasoningDrawer() {
  const body = document.getElementById('drawer-body');
  if (!body) return;
  const last = body.querySelector('.reason-block:last-of-type');
  if (!last || Number(last.dataset.idx) !== reasonBlocks.length - 1) {
    renderDrawer();
    return;
  }
  const block = reasonBlocks[reasonBlocks.length - 1];
  const t = last.querySelector('.rb-text');
  if (t) t.textContent = block.text;
  const s = last.querySelector('summary');
  if (s) s.textContent = _reasonLabel(block);
  body.scrollTop = body.scrollHeight;
}

const reasoningBtn = document.getElementById('nav-reasoning');
reasoningBtn?.addEventListener('click', () => toggleDrawer('reasoning'));
reasoningBtn?.addEventListener('mouseenter', () => openDrawerHover('reasoning'));
reasoningBtn?.addEventListener('mouseleave', () => scheduleDrawerClose());

// 点任何一个气泡都拉开同一个 thinking & answer 历史抽屉；
// stopPropagation：否则 document 的"点别处收起抽屉"会立刻把它关掉。
for (const id of ['bubble-thinking', 'bubble-answer']) {
  document.getElementById(id)?.addEventListener('click', (e) => {
    e.stopPropagation();
    drawerKind = 'reasoning';
    renderDrawer();
  });
}

syncReasoningIcon();

window.addEventListener('resize', _placeBubbles);
// 拖拽 voice-bar 或展开模式菜单/输入框时，语音列会动：气泡跟着重新锚定。
{
  const wrap = document.getElementById('voice-wrap');
  if (wrap && typeof ResizeObserver !== 'undefined') {
    new ResizeObserver(_placeBubbles).observe(wrap);
  }
  const bar = document.getElementById('voice-bar');
  if (bar && typeof MutationObserver !== 'undefined') {
    new MutationObserver(_placeBubbles).observe(bar, { attributes: true, attributeFilter: ['style', 'class'] });
  }
}
