// web/js/rail.js — rail — left sidebar: home, groups, diagnostics, collapse/expand

function railButton(label, group, extraClass) {
  const b = document.createElement('button');
  const desc = groupDescs[group] || '';
  const focusedHere = !!focusId && (() => {
    const it = items.get(String(focusId));
    return it && (it.group || '') === group;
  })();
  b.className = 'rail-item' + (extraClass ? ' ' + extraClass : '')
    + (group === arena ? ' active' : '')
    + (focusedHere ? ' has-focus' : '');
  b.textContent = label;
  if (focusedHere) {
    const it = items.get(String(focusId));
    const sub = document.createElement('span');
    sub.className = 'rail-focus';
    sub.textContent = '● ' + (it.label || it.id);
    b.appendChild(sub);
  }
  b.addEventListener('click', () => send({ type: 'switch_view', group }));
  // 悬停一会儿就切过去（macOS dock 式的「停一下」），路过不算。
  let hoverSwitchTimer = null;
  b.addEventListener('pointerenter', () => {
    if (group === arena) return;
    hoverSwitchTimer = setTimeout(() => send({ type: 'switch_view', group }), 450);
  });
  b.addEventListener('pointerleave', () => { clearTimeout(hoverSwitchTimer); });
  // 组的 description：贴着指针出提示条（和窗口同一套），没有就走原生 title
  if (desc) {
    b.title = desc;
    b.addEventListener('pointerenter', (ev) => hintShowText(desc, ev));
    b.addEventListener('pointermove', (ev) => hintPlace(ev.clientX, ev.clientY));
    b.addEventListener('pointerleave', () => hintShowText(''));
  } else {
    b.title = group || 'home';
  }
  return b;
}

// home 那一行和别的组不同：它前面挂一颗心跳点（在线呼吸 / 断线红且静止），
// 后面在错误或调试时带一行字。它表达的是"我在不在"，而不是"有哪些地方"。
function homeButton() {
  const b = document.createElement('button');
  const focusedDesktop = !!focusId && (() => {
    const it = items.get(String(focusId));
    return it && !it.group;
  })();
  b.className = 'rail-item rail-home' + (arena === '' ? ' active' : '')
    + (focusedDesktop ? ' has-focus' : '');
  b.title = 'home';
  const dot = document.createElement('span');
  dot.className = 'dot' + (linkDown ? ' down' : '');
  const label = document.createElement('span');
  label.textContent = 'home';
  const note = document.createElement('span');
  note.id = 'rail-state-text';
  note.textContent = linkText;
  b.append(dot, label, note);
  b.addEventListener('click', () => send({ type: 'switch_view', group: '' }));
  let homeTimer = null;
  b.addEventListener('pointerenter', () => {
    if (arena !== '') homeTimer = setTimeout(() => send({ type: 'switch_view', group: '' }), 450);
  });
  b.addEventListener('pointerleave', () => { clearTimeout(homeTimer); });
  return b;
}

function renderRail() {
  railGroups.textContent = '';
  // "home" = 把舞台交还给我（arena = desktop）。它不是组，所以单独一行、隔开。
  railGroups.appendChild(homeButton());
  railGroups.appendChild(Object.assign(document.createElement('div'), { id: 'rail-sep' }));
  if (!groupNames.length) {
    const empty = document.createElement('div');
    empty.className = 'rail-empty';
    empty.textContent = 'no groups yet';
    railGroups.appendChild(empty);
    return;
  }
  groupNames.forEach((g) => railGroups.appendChild(railButton('#' + g, g)));
}

$('#scrim-exit').addEventListener('click', (e) => { e.stopPropagation(); send({ type: 'focus', id: '' }); });

let logCount = 0;
function logLine(text) {
  logCount++;
  $('#log-badge').textContent = logCount;
  const el = document.createElement('div');
  el.textContent = text;
  const list = $('#log-list');
  list.prepend(el);
  while (list.children.length > 50) list.lastChild.remove();
}
$('#log-badge').addEventListener('click', () => $('#log-list').classList.toggle('open'));

// ---- rail 的两个人侧行为：收起、闲置淡出 ----
// 收起是**手动**的（人不点，它不消失）；闲置只是淡，不停用，也不隐藏。

let railIdle = null;
function railPoke() {
  rail.classList.remove('idle');
  clearTimeout(railIdle);
  railIdle = setTimeout(() => {
    if (!rail.matches(':hover') && !railCollapsed()) rail.classList.add('idle');
  }, 4000);
}
rail.addEventListener('pointerenter', railPoke);
rail.addEventListener('pointermove', railPoke);
rail.addEventListener('pointerleave', railPoke);
railPoke();

// macOS 式侧边栏：收起后指针移到边条上就展开（短延迟，避免擦边弹开），
// 指针离开时如果是被悬停唤出的，就自己收回去。点了展开/收起按钮算手动，不收。
let railExpandTimer = null;
let railAutoOpen = false;     // 这次展开是悬停唤出的，离开时要自己收
rail.addEventListener('pointerenter', () => {
  if (!railCollapsed()) return;
  clearTimeout(railExpandTimer);
  railExpandTimer = setTimeout(() => {
    if (railCollapsed()) { railAutoOpen = true; setRailCollapsed(false); }
  }, 160);
});
rail.addEventListener('pointerleave', () => {
  clearTimeout(railExpandTimer);
  if (railAutoOpen) { railAutoOpen = false; setRailCollapsed(true); }
});

function setRailCollapsed(v) {
  document.body.classList.toggle('rail-collapsed', v);
  $('#rail-toggle').textContent = v ? '›' : '‹';
  rail.classList.remove('idle');
  // 上报给人侧状态面：栏宽改变的是舞台的**可用区**，模型排布时得知道。
  // （它不进 debug 面 —— debug 面是要退役的，这是语义状态。）
  send({ type: 'rail', collapsed: v });
  // 栏宽变了 → 舞台可用区变了 → 画布与桌面圆盘重新对齐（贴底那层最容易在这里出血）
  syncViewport();
}
$('#rail-toggle').addEventListener('click', (e) => {
  e.stopPropagation();
  railAutoOpen = false;
  setRailCollapsed(!railCollapsed());
});
// 收起后整条边条就是"展开"的按钮 —— 收起是手动的，展开也是。
rail.addEventListener('click', () => { if (railCollapsed()) setRailCollapsed(false); });

// 首次同步放在这里，不放在定义处：syncViewport 会读 MOSS_SCALE 等 const，
// 在它们初始化之前调用会撞上暂时性死区（TDZ）。此刻所有 const 已就位。
