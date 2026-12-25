// web/js/voice.js — voice — bottom-right interaction panel: mic, mode, input, slash prompts, drag, home, user chip

// ===== mic: browser mic -> PCM16 16k mono -> WS -> node ASR =====
function b64FromU8(u8) {
  let s = '';
  for (let i = 0; i < u8.length; i += 0x8000) {
    s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
  }
  return btoa(s);
}

function downsampleTo16k(f32, srcRate) {
  if (srcRate === 16000) return f32;
  const ratio = srcRate / 16000;
  const outLen = Math.floor(f32.length / ratio);
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const start = Math.floor(i * ratio);
    const end = Math.min(f32.length, Math.floor((i + 1) * ratio));
    let sum = 0;
    for (let j = start; j < end; j++) sum += f32[j];
    out[i] = sum / Math.max(1, end - start);
  }
  return out;
}

// ===== voice: 右下角统一交互 UI — 大按钮 + 模式选择 =====
// 三种模式: free_auto(自由聆听, 分句即发) / ptt(按住说话) / silent(静音输入, 打字)
// 大按钮随状态变: ghost 在说话 → 打断方框; 聆听 → 话筒; 静音输入 → 键盘.
const VOICE_MODES = { free_auto: '自由聆听', ptt: '按住说话', silent: '静音输入' };
let micOn = false;
let micMode = 'ptt';
try {
  const savedMode = localStorage.getItem('moss-voice-mode');
  if (savedMode && ['ptt', 'free_auto', 'silent'].includes(savedMode)) micMode = savedMode;
} catch (e) { /* private mode: keep default */ }
let voiceModesOpen = false;
let pttHolding = false;
let pttSource = '';   // 'pointer' | 'key' — 谁按住的，就由谁松开
let pttTailTimer = null;   // 松手后延迟停麦的计时器（收住最后一个字尾）
const PTT_TAIL_MS = 300;   // 松手后继续采多久再停麦 — 不是 VAD，只是让在路上的音频说完
let suppressClick = false;
let micCtx = null, micStream = null, micNode = null;

const voiceWrap = document.getElementById('voice-wrap');
const voiceModesEl = document.getElementById('voice-modes');
const voiceAlt1 = document.getElementById('voice-alt-1');
const voiceAlt2 = document.getElementById('voice-alt-2');
const ICON_EAR = '<svg width="15" height="15" viewBox="0 0 24 24" aria-hidden="true"><path d="M4 12a8 8 0 0 1 16 0" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/><path d="M7.5 12a4.5 4.5 0 0 1 9 0" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/><circle cx="12" cy="12" r="1.4" fill="currentColor"/></svg>';
const voiceBig = document.getElementById('voice-big');
const voiceInput = document.getElementById('voice-input');
const voiceText = document.getElementById('voice-text');
const micHeard = document.getElementById('mic-heard');
const voicePttKey = document.getElementById('voice-ptt-key');

const ICON_MIC = '<svg width="26" height="26" viewBox="0 0 24 24" aria-hidden="true"><rect x="9" y="3" width="6" height="11" rx="3" fill="none" stroke="currentColor" stroke-width="1.7"/><path d="M5.5 11.5a6.5 6.5 0 0 0 13 0M12 18v3M8.5 21h7" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/></svg>';
const ICON_STOP = '<svg width="22" height="22" viewBox="0 0 24 24" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="2.5" fill="currentColor"/></svg>';
const ICON_KEYBOARD = '<svg width="24" height="24" viewBox="0 0 24 24" aria-hidden="true"><rect x="2.5" y="6" width="19" height="12" rx="2" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M6 10h1M9.5 10h1M13 10h1M16.5 10h1M6 13.5h1M9.5 13.5h1M13 13.5h1M6 16h12" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>';
const ICON_DRAFT = '<svg width="24" height="24" viewBox="0 0 24 24" aria-hidden="true"><path d="M5 4h10l4 4v12H5Z" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/><path d="M8.5 12.5h7M8.5 16h4.5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>';
const MODE_ICONS = { free_auto: ICON_EAR, ptt: ICON_MIC, silent: ICON_KEYBOARD };

// 在听气泡: 状态提示 (在听… / 错误 / 没听清) 或 已识别的文本.
// 只保留**最后一个分句** (clause) 一 finalize 就显示, 半句 (partial) 是淡色尾行 ——
// 不堆叠历史分句。松手/mic_final 之后气泡不清空, 用户能在发弹幕前看到自己说了什么;
// 下一次开口、切模式、ghost 开口说话/回答时才会收起。
let heardLines = [];
let heardPartial = '';
let heardStatus = '';
let heardClosed = false;

function heardHasContent() { return heardLines.length > 0 || !!heardPartial; }
function heardVisible() { return micMode !== 'silent' && (heardHasContent() || !!heardStatus); }

function renderHeard() {
  if (!heardHasContent()) {
    micHeard.textContent = heardStatus;
  } else {
    micHeard.replaceChildren();
    for (const line of heardLines) {
      const d = document.createElement('div');
      d.className = 'heard-line';
      d.textContent = line;
      micHeard.appendChild(d);
    }
    if (heardPartial) {
      const d = document.createElement('div');
      d.className = 'heard-line partial';
      d.textContent = heardPartial;
      micHeard.appendChild(d);
    }
  }
  micHeard.classList.toggle('on', heardVisible());
  if (heardHasContent()) micHeard.scrollTop = micHeard.scrollHeight;
}

// 人侧的输入姿态上报给节点 → channel 的 `input` notice: 我在按住说话 / 在输入框打字
// 时 ghost 应该感知到 (决定要不要等、要不要插话). 只在变化时报, 不刷屏.
function dismissHeard() {
  if (!heardHasContent() && !heardStatus) return;
  heardLines = [];
  heardPartial = '';
  heardClosed = false;
  heardStatus = '';
  renderHeard();
  reportInput();
}

function clearGhostBubbles() {
  if (typeof _hideBubble !== 'function') return;
  _hideBubble('bubble-thinking');
  _hideBubble('bubble-answer');
}

function reportInput() {
  // 打字不打断: 人常常是趁着 ghost 还在说话先把话打好. 打断只由发送/按住说话/自由聆听触发.
  const focused = !!voiceText && document.activeElement === voiceText;
  const hasText = !!String(voiceText?.value || '').trim();
  const typing = focused || hasText;
  send({ type: 'input_state', ptt: pttHolding, typing });
}

function setHeard(text) {
  heardLines = [];
  heardPartial = '';
  heardClosed = false;
  heardStatus = (text || '').trim();
  renderHeard();
}

function syncVoiceUI() {
  if (!voiceBig) return;
  // 另外两种模式放在两个小圆里: 点谁就和当前大按钮的互换.
  const others = ['ptt', 'free_auto', 'silent'].filter((m) => m !== micMode);
  [voiceAlt1, voiceAlt2].forEach((el, i) => {
    if (!el) return;
    const m = others[i];
    if (!m) return;
    el.innerHTML = MODE_ICONS[m] || '';
    el.title = VOICE_MODES[m] || m;
    el.onclick = (e) => { e.stopPropagation(); setMode(m); };
  });
  document.querySelectorAll('#voice-modes .mode-chip').forEach((b) => {
    b.classList.toggle('on', b.dataset.mode === micMode);
  });
  voiceModesEl?.classList.toggle('open', voiceModesOpen);

  const speaking = speechPlaying;
  const listening = !speaking && micMode === 'free_auto' && micOn;
  voiceBig.classList.toggle('speaking', speaking);
  voiceBig.classList.toggle('listening', listening);
  voiceBig.classList.toggle('holding', !speaking && micMode === 'ptt' && micOn);
  // 自由聆听时底部那条虚线安全线（DOM/CSS，合成器呼吸）也由同一个状态管.
  document.body.classList.toggle('listening-free', listening);

  if (speaking) {
    voiceBig.innerHTML = ICON_STOP;
    voiceBig.title = '打断 ghost 的播音';
  } else if (micMode === 'free_auto') {
    voiceBig.innerHTML = ICON_MIC;
    voiceBig.title = micOn ? '聆听中（点击停止）' : '自由聆听（点击开始）';
  } else if (micMode === 'silent') {
    _draftUiKey = '';           // force updateDraftUI to rewrite the icon
    updateDraftUI();
  } else {
    voiceBig.innerHTML = ICON_MIC;
    voiceBig.title = micOn ? '在听…松开结束' : '按住说话';
  }
  voiceInput?.classList.toggle('on', micMode === 'silent');
  if (micMode === 'silent') autoGrowVoice();   // 输入框刚变可见/刚恢复草稿时也要量一次高度
  micHeard.classList.toggle('on', heardVisible());
  if (voicePttKey) {
    voicePttKey.classList.toggle('on', micMode === 'ptt' && pttHolding && !speaking);
    voicePttKey.classList.toggle('hidden', micMode !== 'ptt' || speaking);
  }
  // 图标的状态跟着同一个 sync 走：说话/听/思考/空闲 都在这里切换，不再靠 800ms 轮询.
  if (typeof updateGhostIcon === 'function') updateGhostIcon();
}

// 键盘图标随状态变：输入框有字 → 「存草稿」；空但有草稿 → 键盘 + 条数徽标；
// 都没有 → 普通键盘。按 key 去重，别每个 keystroke 都写一次 DOM。
let _draftUiKey = '';
function updateDraftUI() {
  if (!voiceBig) return;
  const n = voiceDrafts.length;
  const hasContent = !!String(voiceText?.value || '').trim() || voiceAttachments.length > 0;
  const cur = _currentDraft();
  const key = micMode + '|' + (hasContent ? 1 : 0) + '|' + n + '|' + (cur ? cur.seq : 0);
  if (key !== _draftUiKey) {
    _draftUiKey = key;
    if (micMode === 'silent' && !speechPlaying) {
      if (hasContent) {
        voiceBig.innerHTML = ICON_DRAFT;
        voiceBig.title = cur ? `存为草稿（#${cur.seq} 留在列表里）` : '存为草稿（收起输入框，草稿留在列表里）';
      } else {
        voiceBig.innerHTML = ICON_KEYBOARD + (n ? `<span class="vb-badge">${n}</span>` : '');
        voiceBig.title = n ? `草稿：${n} 条未发 — 点击查看` : '打字输入';
      }
    }
  }
  // 正在编辑一条草稿时，输入框左上角的 #序号 角标（跟草稿抽屉里是同一个号）。
  if (draftTag) {
    draftTag.classList.toggle('on', !!cur);
    if (cur) draftTag.textContent = '#' + cur.seq;
  }
  if (voiceText && micMode === 'silent') {
    const want = n ? `打一句话，对 moss 说…（${n} 条草稿）` : '打一句话，对 moss 说…';
    if (voiceText.placeholder !== want) voiceText.placeholder = want;
  }
}

function isEditableTarget(t) {
  if (!t) return false;
  const tag = (t.tagName || '').toLowerCase();
  return tag === 'input' || tag === 'textarea' || t.isContentEditable;
}

function cancelPttTail() {
  if (pttTailTimer) { clearTimeout(pttTailTimer); pttTailTimer = null; }
}

function beginPtt(source) {
  if (micMode !== 'ptt' || pttHolding) return;
  cancelPttTail();                 // 尾窗内又按住：不打断这口气
  pttSource = source;
  pttHolding = true;
  syncVoiceUI();
  if (speechPlaying) stopSpeech();   // 按住说话 = 人的输入动作, 先掐掉 ghost 正在播的话
  if (!micOn) startMic();
  reportInput();
}

function endPtt(source) {
  if (!pttHolding) return;
  if (source && pttSource && source !== pttSource) return;
  pttHolding = false;
  pttSource = '';
  syncVoiceUI();
  reportInput();
  // PTT 的结束时刻是松手，但人松手总比自己以为的更早：立刻停麦会切掉
  // 最后一个字的尾巴（页面缓冲里那几十到几百毫秒还没推给 ASR）。所以松手后
  // 再采一小段 PTT_TAIL_MS 才发 mic_stop —— 这是收尾，不是 VAD，不判断静音。
  if (micMode === 'ptt' && micOn) {
    cancelPttTail();
    pttTailTimer = setTimeout(() => {
      pttTailTimer = null;
      if (micMode === 'ptt' && !pttHolding) stopMic();
    }, PTT_TAIL_MS);
  }
}

function setMode(mode) {
  cancelPttTail();
  if (micOn) stopMic();
  micMode = VOICE_MODES[mode] ? mode : 'ptt';
  try { localStorage.setItem('moss-voice-mode', micMode); } catch (e) { /* ignore */ }
  reportInput();
  voiceModesOpen = false;
  setHeard('');
  syncVoiceUI();
  if (micMode === 'free_auto') startMic();
  else if (micMode === 'silent') setTimeout(() => voiceText?.focus(), 0);
}

// 常驻打断: 不管 ghost 在说话还是在干活, 一键发 interrupt signal 给它.
const interruptBtn = document.getElementById('voice-interrupt');
interruptBtn?.addEventListener('click', (e) => {
  e.stopPropagation();
  stopSpeech();
  send({ type: 'interrupt' });
  interruptBtn.classList.add('hit');
  setTimeout(() => interruptBtn.classList.remove('hit'), 500);
});

document.addEventListener('click', (e) => {
  if (!voiceModesOpen) return;
  if (voiceWrap && voiceWrap.contains(e.target)) return;
  voiceModesOpen = false;
  syncVoiceUI();
});
document.querySelectorAll('#voice-modes .mode-chip').forEach((b) => {
  b.addEventListener('click', (e) => {
    e.stopPropagation();
    setMode(b.dataset.mode || 'ptt');
  });
});

async function startMic() {
  if (micOn) return;
  if (!navigator.mediaDevices?.getUserMedia) {
    setHeard('这个页面拿不到麦克风');
    return;
  }
  try {
    micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    if (micMode === 'ptt' && !pttHolding) {
      // 按住说话在授权那一下就已经松手了 —— 不要把话筒一直开着.
      try { micStream.getTracks().forEach((t) => t.stop()); } catch (e) {}
      micStream = null;
      return;
    }
    micCtx = new (window.AudioContext || window.webkitAudioContext)();
    const src = micCtx.createMediaStreamSource(micStream);
    micNode = micCtx.createScriptProcessor(4096, 1, 1);
    micNode.onaudioprocess = (e) => {
      if (!micOn) return;
      const f32 = e.inputBuffer.getChannelData(0);
      const ds = downsampleTo16k(f32, micCtx.sampleRate);
      const i16 = new Int16Array(ds.length);
      for (let i = 0; i < ds.length; i++) {
        const v = Math.max(-1, Math.min(1, ds[i]));
        i16[i] = v < 0 ? v * 32768 : v * 32767;
      }
      send({ type: 'mic_audio', data: b64FromU8(new Uint8Array(i16.buffer)) });
    };
    src.connect(micNode);
    micNode.connect(micCtx.destination);
    send({ type: 'mic_start', mode: micMode });
    micOn = true;
    setHeard(micMode === 'ptt' ? '在听…' : '聆听中…');
    syncVoiceUI();
  } catch (err) {
    micOn = false;
    setHeard('麦克风打不开：' + (err && err.message ? err.message : err));
    syncVoiceUI();
  }
}

function stopMic() {
  cancelPttTail();
  if (!micOn) return;
  micOn = false;
  send({ type: 'mic_stop' });
  try { micNode && micNode.disconnect(); } catch (e) {}
  try { micStream && micStream.getTracks().forEach((t) => t.stop()); } catch (e) {}
  try { micCtx && micCtx.close(); } catch (e) {}
  micNode = null; micStream = null; micCtx = null;
  reportInput();
  // 刚说出的分句留在气泡里 (mic_final 之后也要看得见); 只有没内容时才收掉提示.
  if (heardHasContent()) renderHeard();
  else setHeard('');
  syncVoiceUI();
}

// 大按钮: 说话中 → 打断; ptt → 按住说话; free → 点一下开关; silent → 聚焦输入框.
voiceBig?.addEventListener('pointerdown', (e) => {
  if (e.button !== 0) return;
  if (speechPlaying) {
    e.preventDefault();
    suppressClick = true;
    stopSpeech();
    return;
  }
  if (micMode !== 'ptt') return;
  e.preventDefault();
  try { voiceBig.setPointerCapture(e.pointerId); } catch (err) {}
  beginPtt('pointer');
});
['pointerup', 'pointercancel', 'pointerleave'].forEach((evt) => {
  voiceBig?.addEventListener(evt, () => endPtt('pointer'));
});

// PTT 键盘等价：按住右 Option（⌥）说话。不用空格 —— 空格在页面里是按钮激活/滚动键，
// 输入框外按它会误触别的东西；右 Option 几乎没人按，且不产生输入字符。视觉上是一枚键帽。
const PTT_KEY = 'AltRight';
document.addEventListener('keydown', (e) => {
  if (e.code !== PTT_KEY || e.repeat || e.metaKey || e.ctrlKey) return;
  if (isEditableTarget(e.target)) return;
  if (micMode !== 'ptt' || speechPlaying) return;
  e.preventDefault();
  beginPtt('key');
});
document.addEventListener('keyup', (e) => {
  if (e.code !== PTT_KEY) return;
  if (pttSource !== 'key') return;
  e.preventDefault();
  endPtt('key');
});
window.addEventListener('blur', () => { if (pttSource === 'pointer') endPtt('pointer'); else endPtt('key'); });
document.addEventListener('visibilitychange', () => { if (document.hidden) endPtt(''); });
voiceBig?.addEventListener('click', () => {
  if (suppressClick) { suppressClick = false; return; }
  if (speechPlaying) { stopSpeech(); return; }
  if (micMode === 'ptt') return;
  if (micMode === 'free_auto') {
    if (micOn) stopMic(); else startMic();
  } else if (micMode === 'silent') {
    const hasText = !!String(voiceText?.value || '').trim();
    if (hasText) stashVoiceDraft();
    else if (voiceDrafts.length) openDraftDrawer();
    else voiceText?.focus();
  }
});
voiceBig?.addEventListener('contextmenu', (e) => e.preventDefault());

let voiceComposing = false;
voiceText?.addEventListener('compositionstart', () => { voiceComposing = true; });
voiceText?.addEventListener('compositionend', () => { voiceComposing = false; });

function autoGrowVoice() {
  if (!voiceText) return;
  voiceText.style.height = 'auto';
  const max = 160;
  const h = Math.min(voiceText.scrollHeight, max);
  voiceText.style.height = h + 'px';
  voiceText.style.overflowY = voiceText.scrollHeight > max ? 'auto' : 'hidden';
}
function pulseSent() {
  const el = (micMode === 'silent' && voiceInput) ? voiceInput : voiceBig;
  if (!el) return;
  el.classList.remove('sent');
  void el.offsetWidth;
  el.classList.add('sent');
  setTimeout(() => el.classList.remove('sent'), 480);
}

// ===== input drafts =====
// 输入框永远在编辑一条 draft：`voiceDrafts` 是未发草稿的列表，`editingDraftId`
// 指着输入框里正在编辑的那条。一条 draft = 输入框的全部内容（文字 + 附件），
// 用 seq 编号（#1、#2…，进草稿抽屉看到的是同一个号）。
// 打字 debounce 自动存；空白且无附件不落库。
// 输入框有字/附件时键盘图标变「存草稿」——点一下把当前草稿收进列表并清空输入框；
// 输入框空时点键盘图标打开草稿抽屉（点一条载入输入框 / × 删除）。
// 发送成功 → 那条出队（sent 不存，历史在 ghost 那边）。
const VOICE_DRAFTS_KEY = 'moss-voice-drafts';
const VOICE_EDITING_KEY = 'moss-voice-editing';
const VOICE_LEGACY_DRAFT_KEY = 'moss-voice-draft';
let voiceDrafts = [];          // [{id, seq, text, attachments, created_at, updated_at}]
let editingDraftId = null;
let voiceDraftTimer = null;
const draftTag = document.getElementById('draft-tag');

function _newDraftId() {
  return 'd' + Date.now().toString(36) + Math.random().toString(36).slice(2, 6);
}
function _nextDraftSeq() {
  return voiceDrafts.reduce((m, d) => Math.max(m, d.seq || 0), 0) + 1;
}
function _currentDraft() {
  return voiceDrafts.find((d) => d.id === editingDraftId) || null;
}
function _cloneAttachments(list) {
  return (Array.isArray(list) ? list : [])
    .filter((a) => a && typeof a === 'object')
    .map((a) => (a.kind === 'image'
      ? { kind: 'image', name: a.name || 'pasted-image', mime: a.mime || 'image/png', data: a.data || '' }
      : { kind: 'path', path: a.path || '' }))
    .filter((a) => (a.kind === 'image' ? !!a.data : !!a.path));
}
function persistVoiceDrafts() {
  try {
    localStorage.setItem(VOICE_DRAFTS_KEY, JSON.stringify(voiceDrafts));
    if (editingDraftId) localStorage.setItem(VOICE_EDITING_KEY, editingDraftId);
    else localStorage.removeItem(VOICE_EDITING_KEY);
  } catch (e) { /* private mode / quota: keep in memory */ }
}

function saveVoiceDraft() {
  if (!voiceText) return;
  const text = voiceText.value || '';
  const atts = _cloneAttachments(voiceAttachments);
  if (text.trim() || atts.length) {
    const d = _currentDraft();
    if (!d) {
      // 输入框里的内容还没登记成草稿：登记一条（下一个 seq），并让它成为正在编辑的那条。
      voiceDrafts.push({
        id: _newDraftId(), seq: _nextDraftSeq(), text,
        attachments: atts, created_at: Date.now(), updated_at: Date.now(),
      });
      editingDraftId = voiceDrafts[voiceDrafts.length - 1].id;
    } else {
      d.text = text;
      d.attachments = atts;
      d.updated_at = Date.now();
    }
  } else if (editingDraftId) {
    // 输入框被清空（且没附件）→ 这条草稿删掉（空白草稿不落库）。
    voiceDrafts = voiceDrafts.filter((d) => d.id !== editingDraftId);
    editingDraftId = null;
  }
  persistVoiceDrafts();
  updateDraftUI();
}

function scheduleVoiceDraftSave() {
  clearTimeout(voiceDraftTimer);
  voiceDraftTimer = setTimeout(saveVoiceDraft, 250);
}

function restoreVoiceDrafts() {
  try {
    const raw = JSON.parse(localStorage.getItem(VOICE_DRAFTS_KEY) || '[]');
    voiceDrafts = Array.isArray(raw)
      ? raw.filter((d) => d && typeof d.id === 'string' && typeof d.text === 'string')
      : [];
  } catch (e) { voiceDrafts = []; }
  // 旧数据没有 seq / attachments 的补上（seq 按原顺序给号）。
  let maxSeq = 0;
  voiceDrafts.forEach((d) => {
    if (!d.seq) d.seq = (_nextDraftSeq());
    d.attachments = _cloneAttachments(d.attachments);
    maxSeq = Math.max(maxSeq, d.seq);
  });
  try { editingDraftId = localStorage.getItem(VOICE_EDITING_KEY) || null; } catch (e) { editingDraftId = null; }
  if (editingDraftId && !voiceDrafts.some((d) => d.id === editingDraftId)) editingDraftId = null;
  // 旧版单条草稿缓存（moss-voice-draft）迁移成一条草稿，载入输入框。
  if (!editingDraftId && voiceText && !voiceText.value) {
    let legacy = '';
    try { legacy = localStorage.getItem(VOICE_LEGACY_DRAFT_KEY) || ''; } catch (e) { legacy = ''; }
    if (legacy) {
      const d = {
        id: _newDraftId(), seq: _nextDraftSeq(), text: legacy,
        attachments: [], created_at: Date.now(), updated_at: Date.now(),
      };
      voiceDrafts.push(d);
      editingDraftId = d.id;
      try { localStorage.removeItem(VOICE_LEGACY_DRAFT_KEY); } catch (e) { /* ignore */ }
      persistVoiceDrafts();
    }
  }
  const d = _currentDraft();
  if (d && voiceText && !voiceText.value) {
    voiceText.value = d.text || '';
    voiceAttachments = _cloneAttachments(d.attachments);
    if (typeof renderVoiceAttachments === 'function') renderVoiceAttachments();
    autoGrowVoice();
    reportInput();
  }
  updateDraftUI();
}

// 键盘图标的「存为草稿」：把当前这条草稿留在列表里，输入框清空并结束编辑。
function stashVoiceDraft() {
  if (!voiceText) return;
  clearTimeout(voiceDraftTimer);
  saveVoiceDraft();                 // 先把最新的字/附件存进当前草稿
  voiceText.value = '';
  voiceAttachments = [];
  if (typeof renderVoiceAttachments === 'function') renderVoiceAttachments();
  editingDraftId = null;
  persistVoiceDrafts();
  autoGrowVoice();
  hideSlash();
  updateDraftUI();
  reportInput();
  voiceText.focus();
}

// 草稿视图 = 「记录」抽屉的一个 kind（'drafts'）。抽掉面板，跟其它抽屉同构。
function openDraftDrawer() {
  if (!voiceDrafts.length) return;
  drawerKind = 'drafts';
  renderDrawer();
}
function closeDraftDrawer() {
  if (typeof drawerKind !== 'undefined' && drawerKind === 'drafts') {
    drawerKind = null;
    renderDrawer();
  }
}
function renderDraftDrawer(body) {
  body.replaceChildren();
  if (!voiceDrafts.length) {
    const e = document.createElement('div');
    e.className = 'draft-empty';
    e.textContent = '没有未发送的草稿';
    body.appendChild(e);
    return;
  }
  // 最新在上（seq 大的在前）；#序号 = draft.seq，载入输入框后角标显示同一个号。
  voiceDrafts.slice().sort((a, b) => (b.seq || 0) - (a.seq || 0)).forEach((d) => {
    const row = document.createElement('div');
    row.className = 'draft-item';
    const pick = document.createElement('button');
    pick.type = 'button';
    pick.className = 'draft-pick';
    const num = document.createElement('span');
    num.className = 'draft-num';
    num.textContent = '#' + d.seq;
    const txt = document.createElement('span');
    txt.className = 'draft-text';
    txt.textContent = d.text || '';
    pick.append(num, txt);
    const atts = d.attachments || [];
    if (atts.length) {
      const att = document.createElement('span');
      att.className = 'draft-att';
      att.textContent = '附件 ×' + atts.length;
      pick.append(att);
    }
    pick.title = d.text || '';
    pick.addEventListener('click', () => loadDraft(d.id));
    const del = document.createElement('button');
    del.type = 'button';
    del.className = 'draft-del';
    del.textContent = '×';
    del.title = '删除草稿';
    del.addEventListener('click', (e) => { e.stopPropagation(); deleteDraft(d.id); });
    row.append(pick, del);
    body.appendChild(row);
  });
}
function loadDraft(id) {
  const d = voiceDrafts.find((x) => x.id === id);
  if (!d || !voiceText) return;
  clearTimeout(voiceDraftTimer);
  editingDraftId = d.id;
  voiceText.value = d.text || '';
  voiceAttachments = _cloneAttachments(d.attachments);
  if (typeof renderVoiceAttachments === 'function') renderVoiceAttachments();
  persistVoiceDrafts();
  autoGrowVoice();
  closeDraftDrawer();
  updateDraftUI();
  reportInput();
  voiceText.focus();
}
function deleteDraft(id) {
  voiceDrafts = voiceDrafts.filter((d) => d.id !== id);
  if (editingDraftId === id) {
    editingDraftId = null;
    if (voiceText) { voiceText.value = ''; autoGrowVoice(); reportInput(); }
    voiceAttachments = [];
    if (typeof renderVoiceAttachments === 'function') renderVoiceAttachments();
  }
  persistVoiceDrafts();
  updateDraftUI();
  if (typeof drawerKind !== 'undefined' && drawerKind === 'drafts') renderDrawer();
}

function sendVoiceText() {
  if (voiceComposing) return;   // 中文输入法选词的确认 Enter 不算发送
  const text = (voiceText?.value || '').trim();
  if (!text && !voiceAttachments.length) return;
  const frame = { type: 'say', text };
  if (voiceAttachments.length) {
    frame.attachments = voiceAttachments.map((a) =>
      a.kind === 'image'
        ? { kind: 'image', name: a.name, mime: a.mime, data: a.data }
        : { kind: 'path', path: a.path });
  }
  // 没连上就别清输入框：静默丢帧 + 清空 = 人写了很久的东西直接消失。
  if (!send(frame)) {
    if (typeof setHeard === 'function') setHeard('还没连上 — 这条没发出去，文字还在');
    return;
  }
  clearGhostBubbles();          // 发送才是人的输入动作: 旧的 ghost 气泡让位
  if (speechPlaying) stopSpeech(); // 正在播的 ghost 语音先断
  pulseSent();
  voiceText.value = '';
  voiceAttachments = [];
  renderVoiceAttachments();
  autoGrowVoice();
  clearTimeout(voiceDraftTimer);
  saveVoiceDraft();             // 输入框已清空 → 正在编辑的那条草稿出队
  closeDraftDrawer();
  hideSlash();
  voiceText.focus();
}

voiceText?.addEventListener('input', autoGrowVoice);
voiceText?.addEventListener('input', () => { maybeShowSlash(); });
voiceText?.addEventListener('input', scheduleVoiceDraftSave);
voiceText?.addEventListener('input', updateDraftUI);
window.addEventListener('beforeunload', saveVoiceDraft);
voiceText?.addEventListener('focus', reportInput);
voiceText?.addEventListener('blur', () => { reportInput(); setTimeout(hideSlash, 120); });
voiceText?.addEventListener('input', reportInput);
voiceText?.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') { hideSlash(); return; }
  if (e.key !== 'Enter') return;
  if (e.shiftKey) return;                        // Shift+Enter 换行
  if (e.isComposing || voiceComposing) return;  // 输入法选词的 Enter 不发送
  e.preventDefault();
  sendVoiceText();
});
// 点输入框整条胶囊都算点进输入框 —— 只有那一小条文本框能聚焦时，点击手感很差。
voiceInput?.addEventListener('click', (e) => {
  if (e.target?.tagName !== 'BUTTON') voiceText?.focus();
});
voiceInput?.addEventListener('submit', (e) => {
  e.preventDefault();
  sendVoiceText();
});

// ===== input box attachments (paste) =====
// ctrl+v / cmd+v on the textarea: an image in the clipboard (a screenshot) becomes
// an image attachment — sent as an image content block, the model really sees it;
// a copied file path (Finder's file:// URI or a single-line absolute path) becomes
// a path chip (sent as a `[file] <path>` line). Ordinary text pastes normally.
let voiceAttachments = [];
const voiceAttachmentsEl = document.getElementById('voice-attachments');
const PATH_LIKE = /^(?:\/|~\/|[A-Za-z]:[\\/])[^\n]*$/;

function attachmentFromDataUrl(dataUrl, name) {
  const m = /^data:([^;,]+);base64,(.*)$/.exec(dataUrl || '');
  if (!m) return null;
  return { kind: 'image', name: name || 'pasted-image', mime: m[1], data: m[2] };
}

function renderVoiceAttachments() {
  if (!voiceAttachmentsEl) return;
  voiceAttachmentsEl.replaceChildren();
  voiceAttachmentsEl.classList.toggle('on', voiceAttachments.length > 0);
  voiceAttachments.forEach((att, i) => {
    const chip = document.createElement('span');
    chip.className = 'att-chip';
    if (att.kind === 'image') {
      const img = document.createElement('img');
      img.src = `data:${att.mime};base64,${att.data}`;
      img.alt = att.name;
      chip.appendChild(img);
    }
    const name = document.createElement('span');
    name.className = 'att-name';
    name.textContent = att.kind === 'image' ? att.name : att.path;
    name.title = name.textContent;
    chip.appendChild(name);
    const x = document.createElement('button');
    x.type = 'button'; x.className = 'att-x'; x.textContent = '×';
    x.title = '移除附件';
    x.addEventListener('click', (e) => {
      e.stopPropagation();
      voiceAttachments.splice(i, 1);
      renderVoiceAttachments();
      saveVoiceDraft();
    });
    chip.appendChild(x);
    voiceAttachmentsEl.appendChild(chip);
  });
}

function addAttachment(att) {
  if (!att) return;
  if (att.kind === 'path' && voiceAttachments.some((a) => a.kind === 'path' && a.path === att.path)) return;
  voiceAttachments.push(att);
  renderVoiceAttachments();
  saveVoiceDraft();           // 附件也是草稿的一部分（输入框里的全部内容都是）
}

function readClipboardImage(item) {
  return new Promise((resolve) => {
    const file = item.getAsFile();
    if (!file) return resolve(null);
    const reader = new FileReader();
    reader.onload = () => resolve(attachmentFromDataUrl(String(reader.result || ''), file.name));
    reader.onerror = () => resolve(null);
    reader.readAsDataURL(file);
  });
}

function pathsFromClipboard(ev) {
  const out = [];
  const uriList = (ev.clipboardData?.getData('text/uri-list') || '')
    .split(/\r?\n/).map((s) => s.trim()).filter((s) => s && !s.startsWith('#'));
  for (const uri of uriList) {
    let p = uri;
    if (p.startsWith('file://')) {
      try { p = decodeURIComponent(new URL(p).pathname); } catch (e) { /* keep raw */ }
    }
    if (p) out.push(p);
  }
  return out;
}

voiceText?.addEventListener('paste', (ev) => {
  const data = ev.clipboardData;
  if (!data) return;
  const imageItems = [];
  for (const it of data.items || []) {
    if (it.kind === 'file' && it.type && it.type.startsWith('image/')) imageItems.push(it);
  }
  if (imageItems.length) {
    ev.preventDefault();
    Promise.all(imageItems.map(readClipboardImage)).then((items) => {
      items.forEach(addAttachment);
    });
    return;
  }
  let paths = pathsFromClipboard(ev);
  if (!paths.length) {
    const text = (data.getData('text/plain') || '').trim();
    if (text && !text.includes('\n') && PATH_LIKE.test(text)) paths = [text];
  }
  if (paths.length) {
    ev.preventDefault();
    paths.forEach((p) => addAttachment({ kind: 'path', path: p }));
  }
});

// ===== home 快捷 / 整组拖拽复位 / 顶栏显隐开关 =====
const voiceHome = document.getElementById('voice-home');
const voiceGhostIcon = document.getElementById('voice-ghost-icon');
const voiceBarEl = document.getElementById('voice-bar');
const GHOST_ICONS = {
  idle: '<svg width="26" height="26" viewBox="0 0 24 24" aria-hidden="true"><path d="M6 19V10a6 6 0 0 1 12 0v9l-2-1.6L14 19l-2-1.6L10 19l-2-1.6L6 19Z" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"/><circle cx="9.6" cy="10.5" r="1.2" fill="currentColor"/><circle cx="14.4" cy="10.5" r="1.2" fill="currentColor"/></svg>',
  thinking: '<svg width="26" height="26" viewBox="0 0 24 24" aria-hidden="true"><path d="M6 19V10a6 6 0 0 1 12 0v9l-2-1.6L14 19l-2-1.6L10 19l-2-1.6L6 19Z" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"/><circle cx="9.6" cy="10.5" r="1.2" fill="currentColor"/><circle cx="14.4" cy="10.5" r="1.2" fill="currentColor"/><circle cx="19.5" cy="6" r="1.1" fill="currentColor"/><circle cx="21.6" cy="3.6" r="0.9" fill="currentColor"/></svg>',
  listening: '<svg width="26" height="26" viewBox="0 0 24 24" aria-hidden="true"><path d="M6 19V10a6 6 0 0 1 12 0v9l-2-1.6L14 19l-2-1.6L10 19l-2-1.6L6 19Z" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"/><path d="M9 11.5a3 3 0 0 1 6 0" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/><circle cx="12" cy="12" r="1.1" fill="currentColor"/></svg>',
  speaking: '<svg width="26" height="26" viewBox="0 0 24 24" aria-hidden="true"><path d="M6 19V10a6 6 0 0 1 12 0v9l-2-1.6L14 19l-2-1.6L10 19l-2-1.6L6 19Z" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"/><path d="M9.5 12.5c.8-.9 1.7-.9 2.5 0s1.7.9 2.5 0" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>',
};
let voiceCollapsed = false;
let atHomeNow = true;
const navVoiceBtn = document.getElementById('nav-voice');
const VOICE_BAR_POS_KEY = 'moss-voice-bar-pos';
const VOICE_BAR_OFF_KEY = 'moss-voice-bar-hidden';

function applyVoiceCollapsed() {
  document.body.classList.toggle('voice-collapsed', voiceCollapsed);
}

let ghostContext = null;
function applyContext(c) {
  ghostContext = c || null;
  updateGhostIcon();
  if (drawerKind === 'audio') renderDrawer();
}

function updateGhostIcon() {
  if (!voiceGhostIcon) return;
  // 写前比较：同一个值重写 dataset 也会让样式失效；没变就不碰 DOM.
  let pct = '';
  let soon = '';
  if (ghostContext && ghostContext.window > 0 && ghostContext.percent != null) {
    pct = Math.round(ghostContext.percent) + '%';
    soon = ghostContext.soon ? '1' : '0';
  }
  if (voiceGhostIcon.dataset.pct !== pct) voiceGhostIcon.dataset.pct = pct;
  if ((voiceGhostIcon.dataset.soon || '') !== soon) {
    if (soon) voiceGhostIcon.dataset.soon = soon;
    else delete voiceGhostIcon.dataset.soon;
  }
  let st = 'idle';
  if (speechPlaying) st = 'speaking';
  else if (micOn) st = 'listening';
  else if (typeof ghostBeatAt !== 'undefined' && ghostBeatAt > 0
           && performance.now() - ghostBeatAt < (typeof GHOST_KEEP_MS !== 'undefined' ? GHOST_KEEP_MS : 3000)) {
    st = 'thinking';
  }
  if (voiceGhostIcon.dataset.state !== st) {
    voiceGhostIcon.dataset.state = st;
    voiceGhostIcon.innerHTML = GHOST_ICONS[st];
  }
}
// 状态图标: 按 说话/听/思考/空闲 在 Ghost SVG 之间切换 —— 事件驱动：speech/mic 变化走
// syncVoiceUI，思考心跳走 ghostBeat() 自己排的熄灭定时器，context 走 applyContext.
updateGhostIcon();
// 展开/收起时保住 Ghost 图标在屏幕上的位置: 面板以右下角锚定, 变高时正常会整体往上顶
// (图标在最上面就会弹起来). 这里量一下图标 before/after 的 top, 把 bottom 补偿掉 ——
// 效果是图标钉在原地, 展开的控件从它下面长出来. 只在用户点击时做; 换 home 的自动收放不弹.
function setVoiceCollapsed(v) {
  if (voiceCollapsed === v) return;
  const before = voiceGhostIcon ? voiceGhostIcon.getBoundingClientRect().top : null;
  voiceCollapsed = v;
  applyVoiceCollapsed();
  if (before != null && voiceGhostIcon && voiceBarEl) {
    const after = voiceGhostIcon.getBoundingClientRect().top;
    const delta = before - after;   // >0: 展开后图标被顶上去多少
    if (Math.abs(delta) > 0.5) {
      const curBottom = parseFloat(getComputedStyle(voiceBarEl).bottom) || 24;
      voiceBarEl.style.bottom = Math.max(6, curBottom - delta) + 'px';
      voiceBarEl.style.top = 'auto';
      saveVoiceBarPos();
    }
  }
}
voiceGhostIcon?.addEventListener('click', (e) => {
  e.stopPropagation();
  if (suppressClick) return;
  if (e.detail !== 1) return;     // double-click is reset, not a toggle
  setVoiceCollapsed(!voiceCollapsed);
});

function syncHomeButton() {
  // home 是「回到瓷砖那层」：在组里、或在焦点视图里（arena 可能还是 desktop）
  // 点它都应生效 —— 焦点态由 switch_view 一并清掉，与左上角 rail home 同一语义。
  const home = arena === '' && !focusId;
  if (voiceHome) voiceHome.classList.toggle('at-home', home);
  document.body.classList.toggle('not-home', !home);
  // 离开 home -> 默认收成 Ghost 图标; 回到 home -> 展开成套控件.
  if (home) voiceCollapsed = false;
  else if (atHomeNow) voiceCollapsed = true;
  atHomeNow = home;
  applyVoiceCollapsed();
  updateGhostIcon();
}
voiceHome?.addEventListener('click', (e) => {
  e.stopPropagation();
  send({ type: 'switch_view', group: '' });
});

// 位置用「离右下角的距离」记，不用 left/top：输入框从组件左侧长出来，
// 锚在右边时它只是向左伸展，控件不会跟着漂。拖拽时才临时换算。
function clampVoiceBar(right, bottom) {
  const r = voiceBarEl.getBoundingClientRect();
  const w = r.width || 120, h = r.height || 120;
  const margin = 6;
  return [
    Math.max(margin, Math.min(window.innerWidth - w - margin, right)),
    Math.max(margin, Math.min(window.innerHeight - h - margin, bottom)),
  ];
}

function applyVoiceBarPos(pos) {
  if (!voiceBarEl) return;
  if (!pos || pos.right == null || pos.bottom == null) {
    voiceBarEl.style.left = ''; voiceBarEl.style.top = '';
    voiceBarEl.style.right = ''; voiceBarEl.style.bottom = '';
    return;
  }
  const [right, bottom] = clampVoiceBar(pos.right, pos.bottom);
  voiceBarEl.style.right = right + 'px';
  voiceBarEl.style.bottom = bottom + 'px';
  voiceBarEl.style.left = 'auto';
  voiceBarEl.style.top = 'auto';
}

function saveVoiceBarPos() {
  const r = voiceBarEl.getBoundingClientRect();
  try {
    localStorage.setItem(VOICE_BAR_POS_KEY, JSON.stringify({
      right: window.innerWidth - r.right,
      bottom: window.innerHeight - r.bottom,
    }));
  } catch (e) { /* private mode: the drag still works for this page */ }
}

function restoreVoiceBarPos() {
  try {
    const raw = localStorage.getItem(VOICE_BAR_POS_KEY);
    if (raw) applyVoiceBarPos(JSON.parse(raw));
  } catch (e) { /* ignore a bad stored value */ }
}

if (voiceBarEl) {
  let drag = null;
  const DRAG_THRESHOLD = 4;
  const handle = voiceGhostIcon;
  if (handle) {
    handle.addEventListener('pointerdown', (e) => {
      if (e.button !== undefined && e.button !== 0) return;
      e.stopPropagation();
      const r = voiceBarEl.getBoundingClientRect();
      drag = {
        dx: e.clientX - r.left, dy: e.clientY - r.top,
        sx: e.clientX, sy: e.clientY, moved: false, pid: e.pointerId,
      };
      try { handle.setPointerCapture(e.pointerId); } catch (_) {}
    });
    handle.addEventListener('pointermove', (e) => {
      if (!drag) return;
      if (!drag.moved) {
        const dist = Math.hypot(e.clientX - drag.sx, e.clientY - drag.sy);
        if (dist < DRAG_THRESHOLD) return;
        drag.moved = true;
        handle.classList.add('dragging');
      }
      const r = voiceBarEl.getBoundingClientRect();
      const left = e.clientX - drag.dx, top = e.clientY - drag.dy;
      const [right, bottom] = clampVoiceBar(
        window.innerWidth - left - r.width, window.innerHeight - top - r.height);
      voiceBarEl.style.right = right + 'px';
      voiceBarEl.style.bottom = bottom + 'px';
      voiceBarEl.style.left = 'auto';
      voiceBarEl.style.top = 'auto';
    });
    const endDrag = (e) => {
      if (!drag) return;
      const moved = drag.moved;
      const pid = drag.pid;
      drag = null;
      handle.classList.remove('dragging');
      try { handle.releasePointerCapture(pid); } catch (_) {}
      if (moved) {
        saveVoiceBarPos();
        // A drag must not read as a click: remember it for the click handler.
        suppressClick = true;
        setTimeout(() => { suppressClick = false; }, 0);
      }
    };
    handle.addEventListener('pointerup', endDrag);
    handle.addEventListener('pointercancel', endDrag);
    handle.addEventListener('dblclick', (e) => {
      e.preventDefault();
      e.stopPropagation();
      applyVoiceBarPos(null);
      try { localStorage.removeItem(VOICE_BAR_POS_KEY); } catch (_) {}
    });
  }
}
restoreVoiceBarPos();
window.addEventListener('resize', restoreVoiceBarPos);

function setVoiceBarVisible(v) {
  const on = v !== false;
  voiceBarEl?.classList.toggle('hidden', !on);
  // #ghost-bubbles 是 #voice-bar 的兄弟节点，不在它里面 —— 只藏 voice-bar
  // 会留下一个悬空的 thinking/answer 气泡。整组隐藏由 body 上的同一个态管。
  document.body.classList.toggle('voice-bar-off', !on);
  if (navVoiceBtn) {
    navVoiceBtn.classList.toggle('on', on);
    navVoiceBtn.dataset.hint = on ? '交互组件 — 点击隐藏右下控件' : '交互组件 — 点击显示右下控件';
  }
  try { localStorage.setItem(VOICE_BAR_OFF_KEY, on ? '0' : '1'); } catch (_) { /* ignore */ }
}
{
  let hidden = false;
  try { hidden = localStorage.getItem(VOICE_BAR_OFF_KEY) === '1'; } catch (_) { /* ignore */ }
  setVoiceBarVisible(!hidden);
}
navVoiceBtn?.addEventListener('click', () => {
  const on = !voiceBarEl?.classList.contains('hidden');
  setVoiceBarVisible(!on);
});

// ===== context hover tip (ghost icon, ~0.7s) =====
const ghostContextTip = document.getElementById('ghost-context-tip');
let ghostTipTimer = null;
function hideGhostTip() {
  clearTimeout(ghostTipTimer);
  ghostContextTip?.classList.remove('on');
}
function placeGhostTip() {
  if (!ghostContextTip || !voiceGhostIcon) return;
  const r = voiceGhostIcon.getBoundingClientRect();
  ghostContextTip.style.left = '0px';
  ghostContextTip.style.top = '0px';
  const w = ghostContextTip.offsetWidth, h = ghostContextTip.offsetHeight;
  let left = r.left + r.width / 2 - w / 2;
  left = Math.max(8, Math.min(window.innerWidth - w - 8, left));
  let top = r.top - h - 8;
  if (top < 8) top = r.bottom + 8;
  ghostContextTip.style.left = left + 'px';
  ghostContextTip.style.top = top + 'px';
}
// 一段一行: 内容本身是 `A · B · C` 的句子, 让它自己折行会把
// "compact at" 和数值拆开 — 按分隔符显式分行.
function renderGhostTip(text) {
  if (!ghostContextTip) return;
  ghostContextTip.replaceChildren();
  String(text || '').split(' · ').forEach((part, i) => {
    if (i) ghostContextTip.appendChild(document.createElement('br'));
    ghostContextTip.appendChild(document.createTextNode(part));
  });
}
voiceGhostIcon?.addEventListener('mouseenter', () => {
  if (!ghostContext || !ghostContext.content) return;
  clearTimeout(ghostTipTimer);
  ghostTipTimer = setTimeout(() => {
    if (!ghostContext || !ghostContextTip) return;
    renderGhostTip(ghostContext.content);
    ghostContextTip.classList.add('on');
    placeGhostTip();
  }, 700);
});
voiceGhostIcon?.addEventListener('mouseleave', hideGhostTip);
// 拖拽时鼠标一直压在图标上 (pointer capture), mouseleave 不触发 —— 提示要么藏起来,
// 要么跟着走. 拖拽不是看数的时机: 按下就收起.
voiceGhostIcon?.addEventListener('pointerdown', hideGhostTip);

// ===== user identity chip (topbar left) =====
const USER_KEY = 'moss:user';
const USER_HISTORY_KEY = 'moss:user-history';
let currentUser = '';
const navUserName = document.getElementById('nav-user-name');
const navUser = document.getElementById('nav-user');
const userEditor = document.getElementById('user-editor');
const userInput = document.getElementById('user-input');
const userHistoryEl = document.getElementById('user-history');

function readUserHistory() {
  try { const v = JSON.parse(localStorage.getItem(USER_HISTORY_KEY) || '[]'); return Array.isArray(v) ? v : []; }
  catch (e) { return []; }
}
function applyUser(name) {
  currentUser = String(name || '').trim();
  if (navUserName) navUserName.textContent = currentUser || '未注册';
  navUser?.classList.toggle('unregistered', !currentUser);
  navUser?.setAttribute('title', currentUser ? '屏幕前的用户身份：' + currentUser + ' — 点击编辑' : '屏幕前的用户身份未注册 — 点击设置');
}
function renderUserHistory() {
  if (!userHistoryEl) return;
  userHistoryEl.replaceChildren();
  readUserHistory().forEach((n) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = n;
    b.addEventListener('click', (e) => { e.stopPropagation(); if (userInput) userInput.value = n; });
    userHistoryEl.appendChild(b);
  });
}
function closeUserEditor() {
  userEditor?.classList.remove('on');
  userEditor?.setAttribute('aria-hidden', 'true');
}
function saveUser(name) {
  const value = String(name || '').trim();
  try {
    localStorage.setItem(USER_KEY, value);
    if (value) {
      const h = readUserHistory().filter((x) => x !== value);
      h.unshift(value);
      localStorage.setItem(USER_HISTORY_KEY, JSON.stringify(h.slice(0, 8)));
    }
  } catch (e) { /* private mode: still report this session */ }
  applyUser(value);
  renderUserHistory();
  closeUserEditor();
  send({ type: 'user', name: value });
}
function initUser() {
  let v = '';
  try { v = localStorage.getItem(USER_KEY) || ''; } catch (e) { /* ignore */ }
  applyUser(v);
  renderUserHistory();
}
navUser?.addEventListener('click', (e) => {
  e.stopPropagation();
  if (!userEditor) return;
  const open = !userEditor.classList.contains('on');
  if (open) {
    if (userInput) userInput.value = currentUser;
    renderUserHistory();
    userEditor.classList.add('on');
    userEditor.setAttribute('aria-hidden', 'false');
    setTimeout(() => userInput?.focus(), 0);
  } else closeUserEditor();
});
document.getElementById('user-save')?.addEventListener('click', (e) => {
  e.stopPropagation();
  saveUser(userInput ? userInput.value : '');
});
document.getElementById('user-clear')?.addEventListener('click', (e) => {
  e.stopPropagation();
  if (userInput) userInput.value = '';
  saveUser('');
});
userInput?.addEventListener('keydown', (e) => {
  if (e.key === 'Enter') { e.preventDefault(); saveUser(userInput.value); }
  else if (e.key === 'Escape') { e.preventDefault(); closeUserEditor(); }
});
document.addEventListener('click', (e) => {
  if (!userEditor?.classList.contains('on')) return;
  if (userEditor.contains(e.target) || navUser?.contains(e.target)) return;
  closeUserEditor();
});

// ===== slash prompts: `/` menu fills a per-ghost human prompt into the input =====
const slashMenu = document.getElementById('slash-menu');
let promptCache = null;
let promptFetchedAt = 0;
async function fetchPrompts() {
  if (promptCache && Date.now() - promptFetchedAt < 5000) return promptCache;
  try {
    const d = await (await fetch('/prompts', { cache: 'no-store' })).json();
    promptCache = d.prompts || [];
    promptFetchedAt = Date.now();
    return promptCache;
  } catch (e) { return []; }
}
function hideSlash() {
  slashMenu?.classList.remove('on');
  if (slashMenu) slashMenu.dataset.open = '0';
}
function placeSlashMenu() {
  if (!slashMenu || !voiceText) return;
  const r = voiceText.getBoundingClientRect();
  slashMenu.style.left = 'auto';
  slashMenu.style.right = Math.max(8, window.innerWidth - r.right) + 'px';
  slashMenu.style.bottom = (window.innerHeight - r.top + 8) + 'px';
}
function renderSlash(items, query) {
  if (!slashMenu) return;
  slashMenu.replaceChildren();
  if (!items.length) {
    const d = document.createElement('div');
    d.className = 'slash-empty';
    d.textContent = '没有匹配的 prompt';
    slashMenu.appendChild(d);
  }
  items.forEach((p) => {
    const row = document.createElement('div');
    row.className = 'slash-item';
    const n = document.createElement('div');
    n.className = 'sl-name';
    n.textContent = '/' + p.name;
    const d = document.createElement('div');
    d.className = 'sl-desc';
    d.textContent = p.description || '';
    row.append(n, d);
    row.addEventListener('mousedown', (e) => e.preventDefault());
    row.addEventListener('click', async (e) => {
      e.stopPropagation();
      try {
        const r = await fetch('/prompts/' + encodeURIComponent(p.name), { cache: 'no-store' });
        const d = await r.json();
        if (voiceText) {
          voiceText.value = (d.body || '').replace(/\s+$/, '');
          autoGrowVoice();
          saveVoiceDraft();
          voiceText.focus();
          const len = voiceText.value.length;
          try { voiceText.setSelectionRange(len, len); } catch (_) {}
        }
      } catch (_) { /* leave the typed slash text as is */ }
      hideSlash();
      reportInput();
    });
    slashMenu.appendChild(row);
  });
  placeSlashMenu();
  slashMenu.classList.add('on');
  slashMenu.dataset.open = '1';
}
async function maybeShowSlash() {
  if (!voiceText) return;
  const v = voiceText.value;
  if (!v.startsWith('/') || v.includes('\n') || v.slice(1).includes(' ')) {
    hideSlash();
    return;
  }
  const q = v.slice(1).toLowerCase();
  const items = (await fetchPrompts()).filter((p) => p.name.toLowerCase().includes(q));
  if (!voiceText.value.startsWith('/')) return;   // typed away meanwhile
  renderSlash(items, q);
}

initUser();
restoreVoiceDrafts();
syncHomeButton();
syncVoiceUI();

function onMicPartial(f) {
  const t = (f.text || '').trim();
  // 自由聆听 / 按住说话: 只要人声一进来, 就掐断网页里 ghost 的播音.
  if (t) clearGhostBubbles();
  if (t && speechPlaying) stopSpeech();
  if (!micOn) return;
  const phase = f.phase || '';
  const clause = (f.clause || '').trim();
  if (heardClosed) {            // 新的一句开口: 上一句的分句让位
    heardLines = [];
    heardPartial = '';
    heardClosed = false;
  }
  if (phase === 'clause' && clause) {
    heardLines = [clause];      // 只保留最后一个分句
    heardPartial = '';
  } else if (t && phase !== 'tail') {
    // ev.text 是整段的累积文本: 去掉已 finalize 的分句, 剩下的是当前半句.
    const done = heardLines.join('');
    heardPartial = (done && t.startsWith(done)) ? t.slice(done.length).trim() : t;
  }
  heardStatus = '';
  renderHeard();
}
function onMicFinal(f) {
  const text = (f.text || '').trim();
  if (!heardLines.length && !heardPartial && text) heardPartial = text;
  if (heardPartial) { heardLines = [heardPartial]; heardPartial = ''; }
  const said = heardLines.length > 0;
  if (micMode === 'ptt') {
    if (said) {
      heardClosed = true;
      heardStatus = '';
      renderHeard();
      pulseSent();
      stopMic();                // 气泡保留到下一次按住 / 切模式
    } else {
      setHeard('没听清，再说一次');
      stopMic();
      setTimeout(() => { if (!micOn && !heardHasContent()) setHeard(''); }, 1500);
    }
  } else if (micMode === 'free_auto') {
    if (said) {
      heardClosed = true;
      heardStatus = '';
      renderHeard();
    } else {
      setHeard(micOn ? '聆听中…' : '');
    }
  }
}

