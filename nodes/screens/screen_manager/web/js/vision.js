// web/js/vision.js — vision / camera — screen-share capture and the floating camera window

let visionStream = null;
let visionVideo = null;
const visionBtn = document.getElementById('nav-vision');

// ===== speaker: the page's mute button =====
// The flag lives on the server (the ghost can mute through its own `mute` command),
// so the page only sends the intent and draws whatever state comes back in a `mute` frame.
const muteBtn = document.getElementById('nav-mute');
const MUTE_KEY = 'moss:mute';
function setMuted(on) {
  if (!muteBtn) return;
  // 开着就是亮（默认），关了压暗并划一道斜线 —— 和顶栏其它 on 状态同一套视觉语言.
  muteBtn.classList.toggle('off', !!on);
  muteBtn.classList.toggle('on', !on);
  muteBtn.title = on ? 'moss 的语音：已关闭（点一下打开）' : 'moss 的语音：开着（点一下关闭）';
  // 人的偏好是人的: 存在浏览器里, 换一个 node / ghost 也不跟着丢.
  try { localStorage.setItem(MUTE_KEY, on ? '1' : '0'); } catch (_) {}
  // Music shares the same mute gate: pause / resume (audio.js).
  if (typeof onMuteChanged === 'function') onMuteChanged(!!on);
}
function savedMuted() {
  try { return localStorage.getItem(MUTE_KEY) === '1'; } catch (_) { return false; }
}
muteBtn?.addEventListener('click', () => {
  send({ type: 'mute', on: !muteBtn.classList.contains('off') });
});
setMuted(savedMuted());

function visionStop() {
  if (visionStream) visionStream.getTracks().forEach((t) => t.stop());
  visionStream = null;
  if (visionVideo) { visionVideo.srcObject = null; visionVideo = null; }
  visionBtn?.classList.remove('on');
}

async function visionStart() {
  if (!navigator.mediaDevices?.getDisplayMedia) return;
  try {
    visionStream = await navigator.mediaDevices.getDisplayMedia({
      video: true, audio: false, preferCurrentTab: true,
    });
    visionVideo = document.createElement('video');
    visionVideo.muted = true;
    visionVideo.srcObject = visionStream;
    await visionVideo.play();
    const track = visionStream.getVideoTracks()[0];
    if (track) track.addEventListener('ended', visionStop);
    visionBtn?.classList.add('on');
  } catch (e) {
    visionStop();
  }
}

visionBtn?.addEventListener('click', () => {
  if (visionStream) toggleDrawer('vision'); else visionStart();
});
let visionPromptTimer = null;
document.getElementById('vision-allow')?.addEventListener('click', () => {
  document.getElementById('vision-prompt')?.classList.remove('on');
  visionStart();
});
let cameraPromptTimer = null;
document.getElementById('camera-allow')?.addEventListener('click', () => {
  document.getElementById('camera-prompt')?.classList.remove('on');
  camOpen();
});

let shots = [];
document.getElementById('shot-view')?.addEventListener('click', (e) => {
  document.getElementById('shot-view')?.classList.remove('on');
});

function captureFrame() {
  if (!visionVideo || !visionVideo.videoWidth) return '';
  const maxW = 1600;
  const scale = Math.min(1, maxW / visionVideo.videoWidth);
  const w = Math.round(visionVideo.videoWidth * scale);
  const h = Math.round(visionVideo.videoHeight * scale);
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  c.getContext('2d').drawImage(visionVideo, 0, 0, w, h);
  return c.toDataURL('image/jpeg', 0.86);
}

let shotFlashTimer = null;
function flashShot(data) {
  const el = document.getElementById('shot-flash');
  if (!el) return;
  el.src = data;
  el.classList.add('on');
  clearTimeout(shotFlashTimer);
  shotFlashTimer = setTimeout(() => el.classList.remove('on'), 1600);
}

// ===== camera widget: getUserMedia 开个小窗, 可拖 =====
let camStream = null;
let camPos = null;
const camFloat = document.getElementById('cam-float');
const camVideo = document.getElementById('cam-video');
const camMsgEl = document.getElementById('cam-msg');
const camBtn = document.getElementById('nav-cam');

function camPlace(left, top) {
  if (!camFloat) return;
  const w = camFloat.offsetWidth || 240, h = camFloat.offsetHeight || 220;
  left = Math.max(8, Math.min(window.innerWidth - w - 8, left));
  top = Math.max(40, Math.min(window.innerHeight - h - 8, top));
  camPos = { left, top };
  camFloat.style.left = left + 'px';
  camFloat.style.top = top + 'px';
}

function camClose() {
  if (camStream) {
    camStream.getTracks().forEach((t) => t.stop());
    camStream = null;
    send({ type: 'camera_state', on: false });
  }
  if (camVideo) camVideo.srcObject = null;
  if (camFloat) {
    camFloat.classList.remove('show', 'err', 'min');
    camFloat.setAttribute('aria-hidden', 'true');
  }
  camBtn?.classList.remove('on');
}

async function camOpen() {
  if (!navigator.mediaDevices?.getUserMedia) {
    camFloat.classList.add('show', 'err');
    camMsgEl.textContent = '这个页面里拿不到 getUserMedia（需要 https 或 localhost）。';
    return;
  }
  camFloat.classList.remove('err', 'min');
  camFloat.classList.add('show');
  camFloat.setAttribute('aria-hidden', 'false');
  if (!camPos) camPlace(window.innerWidth - 256, 48);
  try {
    camStream = await navigator.mediaDevices.getUserMedia({ video: true });
    camVideo.srcObject = camStream;
    camBtn?.classList.add('on');
    send({ type: 'camera_state', on: true });
  } catch (err) {
    camFloat.classList.add('err');
    camMsgEl.textContent = '摄像头没打开：' + (err && err.message ? err.message : err);
  }
}

camBtn?.addEventListener('click', () => {
  if (camStream) camClose(); else camOpen();
});

// 被 ghost 拍照: 先闪一下小窗, 再从视频帧抓一张 JPEG 回去.
function camFlash() {
  if (!camFloat) return;
  camFloat.classList.remove('shot');
  void camFloat.offsetWidth;
  camFloat.classList.add('shot');
  setTimeout(() => camFloat.classList.remove('shot'), 600);
}

function captureCameraFrame() {
  camFlash();
  if (!camVideo || !camVideo.videoWidth) return '';
  const maxW = 960;
  const scale = Math.min(1, maxW / camVideo.videoWidth);
  const w = Math.round(camVideo.videoWidth * scale);
  const h = Math.round(camVideo.videoHeight * scale);
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  c.getContext('2d').drawImage(camVideo, 0, 0, w, h);
  return c.toDataURL('image/jpeg', 0.86);
}
document.getElementById('cam-close')?.addEventListener('click', camClose);
document.getElementById('cam-min')?.addEventListener('click', () => {
  camFloat?.classList.toggle('min');
});

// 拖动标题栏移动小窗
(() => {
  const head = camFloat?.querySelector('.cam-head');
  if (!head) return;
  let drag = null;
  head.addEventListener('pointerdown', (e) => {
    if (e.target.tagName === 'BUTTON') return;
    const r = camFloat.getBoundingClientRect();
    drag = { dx: e.clientX - r.left, dy: e.clientY - r.top };
    head.setPointerCapture(e.pointerId);
  });
  head.addEventListener('pointermove', (e) => {
    if (!drag) return;
    camPlace(e.clientX - drag.dx, e.clientY - drag.dy);
  });
  head.addEventListener('pointerup', () => { drag = null; });
  head.addEventListener('pointercancel', () => { drag = null; });
})();

document.querySelectorAll('.nav-widget').forEach((b) => {
  const hint = document.getElementById('nav-hint');
  const show = () => {
    hint.textContent = b.dataset.hint || '';
    hint.classList.remove('on'); void hint.offsetWidth; hint.classList.add('on');
  };
  const hide = () => hint.classList.remove('on');
  b.addEventListener('mouseenter', show);
  b.addEventListener('mouseleave', hide);
  b.addEventListener('focus', show);
  b.addEventListener('blur', hide);
});

