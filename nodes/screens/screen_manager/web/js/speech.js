// web/js/speech.js — speech — page-side playback for the screen speech channel (root say)

// One utterance arrives as one speech_audio blob (the node does not shred it); the
// page plays it and acknowledges with speech_done so the host's say ends at the
// page's real clock rather than a guessed duration.
const speechQueue = [];
let speechPlaying = false;
let currentSpeech = null;
let currentSpeechId = '';
let speechDoneSent = true;

function _ackSpeechDone() {
  if (!currentSpeechId || speechDoneSent) return;
  speechDoneSent = true;
  send({ type: 'speech_done', speech_id: currentSpeechId });
}
function enqueueSpeech(mime, b64, speechId) {
  speechQueue.push({ mime: mime || 'audio/wav', b64, speechId: speechId || '' });
  if (!speechPlaying) playNextSpeech();
  syncVoiceUI();
}
function playNextSpeech() {
  const item = speechQueue.shift();
  if (!item) {
    speechPlaying = false; currentSpeech = null; currentSpeechId = ''; speechDoneSent = true;
    syncVoiceUI();
    return;
  }
  speechPlaying = true;
  currentSpeechId = item.speechId || '';
  speechDoneSent = false;
  syncVoiceUI();
  const a = new Audio(`data:${item.mime};base64,${item.b64}`);
  currentSpeech = a;
  a.onended = () => { _ackSpeechDone(); playNextSpeech(); };
  a.onerror = () => { _ackSpeechDone(); playNextSpeech(); };
  a.play().catch(() => { _ackSpeechDone(); playNextSpeech(); });
}
function stopSpeech() {
  speechQueue.length = 0;
  if (currentSpeech) { try { currentSpeech.pause(); } catch (e) {} }
  _ackSpeechDone();
  speechPlaying = false;
  currentSpeech = null;
  currentSpeechId = '';
  syncVoiceUI();
}
