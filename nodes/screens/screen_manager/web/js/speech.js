// web/js/speech.js — speech — page-side playback queue for the screen speech channel (root say)

// ===== speech: page-side playback queue for the screen speech channel =====
const speechQueue = [];
let speechPlaying = false;
let currentSpeech = null;
function enqueueSpeech(mime, b64) {
  speechQueue.push({ mime, b64 });
  if (!speechPlaying) playNextSpeech();
  syncVoiceUI();
}
function playNextSpeech() {
  const item = speechQueue.shift();
  if (!item) { speechPlaying = false; currentSpeech = null; syncVoiceUI(); return; }
  speechPlaying = true;
  syncVoiceUI();
  const a = new Audio(`data:${item.mime};base64,${item.b64}`);
  currentSpeech = a;
  a.onended = () => playNextSpeech();
  a.onerror = () => playNextSpeech();
  a.play().catch(() => playNextSpeech());
}
function stopSpeech() {
  speechQueue.length = 0;
  if (currentSpeech) { try { currentSpeech.pause(); } catch (e) {} }
  speechPlaying = false;
  currentSpeech = null;
  syncVoiceUI();
}

