// web/js/audio.js — audio — screen audio playback (server queue is truth; page is a player)
//
// The server holds the queue, cursor, repeat/shuffle and playing flag; the page only
// plays what `audio_play` names and reports `ended`. Music shares the speech AudioContext
// (speech.js): music -> musicGain -> destination, speech -> speechGain (ducked to .25
// while music plays). The top-right speaker mute pauses / resumes music too.

let audioState = { queue: [], cursor: -1, repeat: 'off', shuffle: false, playing: false };
let musicEl = null;
let musicSrcNode = null;
let musicCurrentId = null;
let musicCurrent = null;
let musicMuted = (typeof savedMuted === 'function') ? savedMuted() : false;
let musicPausedByMute = false;

const musicBtn = document.getElementById('nav-music');

function audioEl() {
  if (!musicEl) {
    musicEl = new Audio();
    musicEl.preload = 'auto';
    musicEl.addEventListener('ended', () => {
      if (musicCurrentId != null) send({ type: 'audio_ended', id: musicCurrentId });
    });
    musicEl.addEventListener('error', () => {
      if (musicCurrentId != null) {
        send({ type: 'audio_error', id: musicCurrentId, message: 'playback error' });
      }
    });
    musicEl.addEventListener('timeupdate', syncAudioProgress);
    const bus = (typeof sharedAudio === 'function') ? sharedAudio() : null;
    if (bus) {
      try {
        musicSrcNode = bus.ctx.createMediaElementSource(musicEl);
        musicSrcNode.connect(bus.musicGain);
      } catch (e) { /* no WebAudio routing: the element still plays directly */ }
    }
  }
  return musicEl;
}

function playCurrent(entry) {
  musicCurrentId = entry.id;
  musicCurrent = entry;
  if (musicMuted) {
    musicPausedByMute = true;
    updateMusicWidget();
    if (drawerKind === 'audio') renderDrawer();
    return;
  }
  const el = audioEl();
  const url = new URL(entry.url, location.href).href;
  if (el.src !== url) {
    el.src = entry.url;
  } else {
    try { el.currentTime = 0; } catch (e) {}
  }
  const p = el.play();
  if (p && p.catch) p.catch(() => {});
  musicPausedByMute = false;
  if (typeof setSpeechDuck === 'function') setSpeechDuck(true);
  updateMusicWidget();
  if (drawerKind === 'audio') renderDrawer();
}

function stopMusic() {
  musicCurrentId = null;
  musicCurrent = null;
  if (musicEl) {
    try { musicEl.pause(); } catch (e) {}
  }
  if (typeof setSpeechDuck === 'function') setSpeechDuck(false);
  updateMusicWidget();
  if (drawerKind === 'audio') renderDrawer();
}

function onAudioPlay(f) {
  playCurrent({ id: f.id, url: f.url, title: f.title || '', description: f.description || '' });
}

function onAudioStop() {
  stopMusic();
}

function applyAudioState(state) {
  if (!state) return;
  audioState = state;
  const cur = (state.queue || [])[state.cursor];
  if (state.playing && cur) {
    if (musicCurrentId !== cur.id) playCurrent(cur);
  } else if (!state.playing) {
    if (musicCurrentId != null) stopMusic();
  }
  updateMusicWidget();
  if (drawerKind === 'audio') renderDrawer();
}

function onMuteChanged(on) {
  musicMuted = !!on;
  if (on) {
    if (musicEl && !musicEl.paused) {
      musicPausedByMute = true;
      musicEl.pause();
    }
  } else if (musicPausedByMute && audioState.playing && musicCurrent) {
    const el = audioEl();
    const p = el.play();
    if (p && p.catch) p.catch(() => {});
    musicPausedByMute = false;
  }
  updateMusicWidget();
  if (drawerKind === 'audio') renderDrawer();
}

function updateMusicWidget() {
  if (!musicBtn) return;
  const playing = !!(audioState.playing || (musicEl && !musicEl.paused));
  musicBtn.classList.toggle('on', playing);
  const cur = audioState.queue[audioState.cursor];
  const name = cur ? cur.title : '';
  musicBtn.dataset.hint = name ? '音频 — ' + name : '音频 — 播放队列';
}

function syncAudioProgress() {
  const fill = document.getElementById('audio-prog-fill');
  if (!fill || !musicEl) return;
  const d = musicEl.duration;
  const frac = (d && isFinite(d)) ? Math.max(0, Math.min(1, musicEl.currentTime / d)) : 0;
  fill.style.width = (frac * 100).toFixed(1) + '%';
}

function _audioBtn(label, title, onClick) {
  const b = document.createElement('button');
  b.type = 'button';
  b.textContent = label;
  b.title = title;
  b.addEventListener('click', (e) => { e.stopPropagation(); onClick(); });
  return b;
}

function renderAudioDrawer(body, title) {
  title.textContent = '音频';
  const state = audioState;
  const cur = state.queue[state.cursor];
  const now = document.createElement('div');
  now.className = 'audio-now';
  const tt = document.createElement('div');
  tt.className = 'an-title';
  tt.textContent = cur ? cur.title : '还没有在播放';
  const dd = document.createElement('div');
  dd.className = 'an-desc';
  dd.textContent = cur ? (cur.description || '') : (state.queue.length ? '队列里有 ' + state.queue.length + ' 首' : '用 audio.play 放一首');
  now.append(tt, dd);
  if (cur) {
    const ctrl = document.createElement('div');
    ctrl.className = 'an-ctrl';
    const playing = !!state.playing;
    ctrl.appendChild(_audioBtn(playing ? '⏸' : '▶', playing ? '暂停' : '继续',
      () => send({ type: 'audio_pause', paused: playing })));
    const prog = document.createElement('div');
    prog.className = 'audio-prog';
    const fill = document.createElement('i');
    fill.id = 'audio-prog-fill';
    prog.appendChild(fill);
    ctrl.appendChild(prog);
    ctrl.appendChild(_audioBtn('⏭', '下一首', () => send({ type: 'audio_next' })));
    now.appendChild(ctrl);
    syncAudioProgress();
  }
  body.appendChild(now);

  if (state.queue.length) {
    state.queue.forEach((e, i) => {
      const row = document.createElement('div');
      row.className = 'audio-row' + (i === state.cursor ? ' cur' : '');
      const idx = document.createElement('span');
      idx.className = 'ar-idx';
      idx.textContent = String(i + 1);
      const main = document.createElement('div');
      main.className = 'ar-main';
      const t = document.createElement('div');
      t.className = 'ar-title';
      t.textContent = e.title || e.file;
      const des = document.createElement('div');
      des.className = 'ar-desc';
      des.textContent = e.description || '';
      main.append(t);
      if (e.description) main.appendChild(des);
      const x = document.createElement('button');
      x.type = 'button';
      x.className = 'ar-x';
      x.textContent = '×';
      x.title = '移出队列';
      x.addEventListener('click', (ev) => {
        ev.stopPropagation();
        send({ type: 'audio_remove', id: e.id });
      });
      row.append(idx, main, x);
      row.addEventListener('click', () => send({ type: 'audio_jump', id: e.id }));
      body.appendChild(row);
    });
  } else {
    const empty = document.createElement('div');
    empty.className = 'drawer-line';
    empty.textContent = '队列是空的';
    body.appendChild(empty);
  }

  const foot = document.createElement('div');
  foot.className = 'audio-foot';
  const rep = document.createElement('button');
  rep.type = 'button';
  const nextMode = { off: 'all', all: 'one', one: 'off' };
  rep.textContent = 'loop ' + (state.repeat || 'off');
  rep.className = (state.repeat && state.repeat !== 'off') ? 'on' : '';
  rep.title = '点一下切换 repeat：off → all → one';
  rep.addEventListener('click', (e) => {
    e.stopPropagation();
    send({ type: 'audio_settings', repeat: nextMode[state.repeat || 'off'] || 'off' });
  });
  const sh = document.createElement('button');
  sh.type = 'button';
  sh.textContent = 'shuffle ' + (state.shuffle ? 'on' : 'off');
  sh.className = state.shuffle ? 'on' : '';
  sh.addEventListener('click', (e) => {
    e.stopPropagation();
    send({ type: 'audio_settings', shuffle: !state.shuffle });
  });
  foot.append(rep, sh);
  body.appendChild(foot);
}

musicBtn?.addEventListener('click', (e) => {
  e.stopPropagation();
  toggleDrawer('audio');
});
musicBtn?.addEventListener('mouseenter', () => openDrawerHover('audio'));
musicBtn?.addEventListener('mouseleave', () => scheduleDrawerClose());
