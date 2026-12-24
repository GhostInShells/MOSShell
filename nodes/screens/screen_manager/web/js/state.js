// web/js/state.js — state — apply an incoming state frame to the page

function setExpect(text) {
  const el = document.getElementById('nav-expect');
  if (el) { el.textContent = text || ''; el.title = text || ''; }
}

function applyState(f) {
  if ('watch' in f) { watchOn = !!f.watch; syncWatchWidget(); }
  arena = f.arena || '';
  if (f.groups) groupNames = f.groups;
  if (f.group_descriptions) groupDescs = f.group_descriptions;
  if (f.order) poolIds = f.order;
  const ids = f.ids || [];
  desktopIds = f.desktop || [];
  focusId = f.focus || null;
  overlayId = f.overlay || null;
  syncHomeButton();   // 必须在 arena/focusId 都更新之后: 否则刷新后不在 home 也按 home 算.
  if ('presence' in f) syncPresence(f.presence);
  renderStage(ids, f.layout);
  renderRail();
  layoutPresence();          // 有没有内容上场，决定住户站在桌面还是缩进侧栏
  syncDiscs();
  syncPool();
}

// ---- rail：人切组的唯一入口 ----
// 人点一下 = 一次 switch_view 上行；服务端 activate 后回 broadcast，并把这件事
// 作为 aside 回流给模型（"human switched to #x"）—— 所以这里不需要模型参与，
// 也不需要页面自己维护"当前在哪"：arena 永远从帧里来。
