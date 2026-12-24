// web/js/speech.js — speech — page-side streaming playback for the screen speech channel

// The node sends PCM chunks as they come (speech_chunk), then a speech_end marker
// for the utterance. Chunks are scheduled gaplessly on a WebAudio clock; the page
// acknowledges speech_done only after the last scheduled buffer really ended.
let speechPlaying = false;
let speechCtx = null;
let speechNextAt = 0;
let speechSources = [];     // [{ src }]
let speechAckId = '';

function _speechAudioCtx() {
  if (!speechCtx) {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return null;
    try { speechCtx = new AC(); } catch (e) { speechCtx = null; return null; }
    speechCtx.onstatechange = () => {
      if (speechCtx && speechCtx.state === 'suspended') speechCtx.resume().catch(() => {});
    };
  }
  if (speechCtx.state === 'suspended') speechCtx.resume().catch(() => {});
  return speechCtx;
}

function _b64Pcm16(b64) {
  const bin = atob(b64 || '');
  const n = bin.length >> 1;
  const out = new Int16Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = (bin.charCodeAt(i * 2) | (bin.charCodeAt(i * 2 + 1) << 8)) << 16 >> 16;
  }
  return out;
}

function _flushSpeechAck() {
  if (!speechAckId || speechSources.length) return;
  const id = speechAckId;
  speechAckId = '';
  send({ type: 'speech_done', speech_id: id });
}

function enqueueSpeechChunk(b64, rate, channels, speechId) {
  const ctx = _speechAudioCtx();
  if (!ctx) return;
  const i16 = _b64Pcm16(b64);
  if (!i16.length) return;
  const f32 = new Float32Array(i16.length);
  for (let i = 0; i < i16.length; i++) f32[i] = i16[i] / 32768;
  const buf = ctx.createBuffer(1, f32.length, rate || 24000);
  buf.copyToChannel(f32, 0);
  const src = ctx.createBufferSource();
  src.buffer = buf;
  src.connect(ctx.destination);
  const now = ctx.currentTime;
  if (speechNextAt < now + 0.03) speechNextAt = now + 0.03;
  try { src.start(speechNextAt); } catch (e) { return; }
  speechNextAt += buf.duration;
  const rec = { src };
  speechSources.push(rec);
  src.onended = () => {
    const i = speechSources.indexOf(rec);
    if (i >= 0) speechSources.splice(i, 1);
    if (!speechSources.length) {
      speechPlaying = false;
      speechNextAt = 0;
      syncVoiceUI();
      _flushSpeechAck();
    }
  };
  if (!speechPlaying) {
    speechPlaying = true;
    syncVoiceUI();
  }
}

function endSpeechStream(speechId) {
  speechAckId = speechId || '';
  _flushSpeechAck();
}

function stopSpeech() {
  const pendingId = speechAckId;
  speechAckId = '';
  const recs = speechSources.splice(0);
  for (const rec of recs) {
    try { rec.src.onended = null; rec.src.stop(); } catch (e) {}
  }
  speechPlaying = false;
  speechNextAt = 0;
  syncVoiceUI();
  if (pendingId) send({ type: 'speech_done', speech_id: pendingId });
}
