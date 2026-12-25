// web/js/pool.js — pool — the home pool: tiles for every open item

// ===== pool：home 的池子 =====
// home = 舞台空闲。空闲时不该是一片虚空：**所有开着的 item**（含已入组的）都在这里，
// 按 recency 排成前景 / 中景 / 远景 —— 越老越远、越小、越糊，糊就是"现在不是说它"
// （这个语法取自《极限审判》里 AI 法官开场那一片物料）。
//
// 这一层只画画像（脸 + 名字），不画 iframe —— 活页由 awake 那一层在指针进场时摆上来。
const poolEl = $('#pool');
const tiles = new Map();     // id -> { el, band, bl }
let poolHover = null;        // 指针正停在哪一张上（焦点拉伸系数的来源）
let poolPhase = 0;           // 漂移相位（一直在走：那是"活着"）
let poolRot = 0;             // 螺旋的整体转角
const POOL_SPIN = 0.05;      // 约 2 分钟一圈（2π/0.05≈126s）；取 0.05 是为了和漂移基频共周期，CSS 动画才有精确闭环
let poolSpin = POOL_SPIN;    // 当前角速度（rad/s）—— 缓动，不是开关
let poolSpinWant = POOL_SPIN;
let tileSeed = 0;            // 每块砖出生时领一个稳定序号（漂移相位的身份，不是池序）
// 醒（awake）：指针**停稳**在一块砖上 = 整片从"画像"变"屏幕"。
//
// 判据分两半，缺一不可：
//   · 时间 —— 在一块砖上累计待够 AWAKE_DWELL 毫秒（划过不算：停在那里和路过，在时间上
//     长得一样，光看时间分不开）；
//   · 位移 —— 这段时间里指针没走够 AWAKE_TRAVEL 像素（手还在走，就不算"停"）。
// 这两条是"悬停"这个词的可执行定义。落点不重要（一停十块都变），但没有这两条，
// 一滑过去整片就闪一次 —— 那读成"抽搐"，不是"场活了"。
const AWAKE_DWELL = 260;    // 悬停多久才算"停"（等于场停稳所需的时间）
const AWAKE_TRAVEL = 8;     // 这段时间里允许的累计位移（px）——超过就重新起算
const AWAKE_LEAVE_MS = 180; // 离场滞回：砖一直在漂，指针不动也会 enter/leave 抖
let awakeIds = [];          // 此刻亮着的活页（同一时刻一起亮、一起收）
let awakeLeaveAt = 0;       // 离场后的收回时刻（0 = 指针在场）
let hoverSince = 0;         // 指针停在这块砖上、且没走动的起点
let hoverTravel = 0;        // 从那个起点起累计走过的距离
let ptrX = -1, ptrY = -1;

const POOL_HOLE = 0.46;   // 旋心留空的半径占比：小人在那儿站着
// 台上真站了人的时候，这个洞要跟着人一起变大 —— 瓷砖绕开他，不是从他身上碾过去。
// 洞是"家的位置"，人的大小是它唯一该听的量。
function poolHole() {
  const standing = document.body.classList.contains('presence-on')
    && !document.body.classList.contains('compact');
  return standing ? 0.64 : POOL_HOLE;
}
const POOL_MAX = 14;         // 再老的不画 —— 不活跃的东西不该占视野
const GOLDEN = 2.399963229728653;   // 黄金角 137.5°（弧度）—— 向日葵螺旋的种子序
const POOL_EASE = 6;         // 槽位缓动速率（1/s）：排序一变，卡片是滑过去的，不是瞬移

// 池序从服务端来 —— 它是模型的决定（`raise` 写的），不是页面能从插入序猜出来的。
// 页面自己再算一遍 = 对同一件事有两个权威，那种账今天已经付过一次了。
let poolIds = [];
function poolOrder() { return poolIds.filter((id) => items.has(id)); }

function tileFace(id) {
  const t = tiles.get(id); if (!t) return;
  const it = items.get(id); if (!it) return;
  const art = it.face_art, line = it.face_line;
  el_setText(t.name, it.label || it.id);
  el_setText(t.line, line || '');
  t.line.style.display = line ? '' : 'none';
  t.el.classList.toggle('faced', !!line);
  // 图是可选项：节点不给，就不画 —— 一行字加一个名字已经是一张能认的脸。
  if (art) {
    if (t.art.getAttribute('src') !== art) t.art.setAttribute('src', art);
    t.art.style.display = ''; t.el.classList.add('arted');
  } else {
    t.art.removeAttribute('src'); t.art.style.display = 'none';
    t.el.classList.remove('arted');
  }
  itemStatus(id);
}

// action（在跑）与 awaiting（等人）是砖面上的两种状态；文字只在悬停时露出来。
function itemStatus(id) {
  const it = items.get(id); if (!it) return;
  const acting = it.action !== null && it.action !== undefined;
  const waiting = it.awaiting || null;
  const text = waiting ? (waiting.description || 'awaiting') : (acting ? (it.action || 'working') : '');
  const t = tiles.get(id);
  if (t) {
    t.el.classList.toggle('acting', acting && !waiting);
    t.el.classList.toggle('awaiting', !!waiting);
    if (t.status) el_setText(t.status, text);
  }
  const s = it.slot;
  if (s) {
    s.classList.toggle('acting', acting && !waiting);
    s.classList.toggle('awaiting', !!waiting);
    if (it.barStatus) el_setText(it.barStatus, text);
  }
}

// 悬停说明：把“在做什么/在等什么”挂在屏幕底部、弹幕上方的一行，不塞进砖里。
function hintPlace(x, y) {
  const hint = document.getElementById('hint');
  if (!hint) return;
  const r = hint.getBoundingClientRect();
  let left = x + 18, top = y + 22;
  if (left + r.width > window.innerWidth - 12) left = Math.max(12, x - r.width - 12);
  if (top + r.height > window.innerHeight - 12) top = Math.max(12, y - r.height - 14);
  hint.style.left = left + 'px';
  hint.style.top = top + 'px';
}

function hintShowText(text, ev, extraClass) {
  const hint = document.getElementById('hint');
  if (!hint) return;
  hint.className = text ? ('on' + (extraClass ? ' ' + extraClass : '')) : '';
  hint.innerHTML = '';
  if (text) {
    const span = document.createElement('span');
    span.textContent = text;
    hint.appendChild(span);
    if (ev) hintPlace(ev.clientX, ev.clientY);
  }
}

function hintShow(it, ev) {
  const waiting = it && it.awaiting ? (it.awaiting.description || 'awaiting') : '';
  const acting = it && it.action !== null && it.action !== undefined ? (it.action || 'working') : '';
  const desc = (it && it.description) || '';
  const parts = [];
  if (desc) parts.push(desc);
  if (waiting || acting) parts.push(waiting || acting);
  hintShowText(parts.join(' · '), ev, waiting ? 'awaiting' : acting ? 'acting' : '');
}

function el_setText(el, text) { if (el.textContent !== text) el.textContent = text; }

function makeTile(it) {
  const el = document.createElement('div');
  el.className = 'tile';
  const art = document.createElement('img'); art.className = 'tile-art';
  art.alt = ''; art.style.display = 'none';
  const line = document.createElement('span'); line.className = 'tile-line';
  const status = document.createElement('span'); status.className = 'tile-status';
  const name = document.createElement('span'); name.className = 'tile-name';
  const caption = document.createElement('div'); caption.className = 'tile-caption';
  caption.append(line, status, name);
  el.append(art, caption);
  // hover = 焦点拉伸的入口，也是"醒"的计时器起点。只做"变大变清"，**绝不移动**
  // （理由见 layoutPool）。亮不亮由"停够没有"决定，不由"碰到了没有"决定。
  el.addEventListener('pointerenter', (ev) => {
    poolHover = it.id;
    hoverSince = performance.now();      // 每进一块砖，重新起算"停"了多久
    hoverTravel = 0;
    hintShow(items.get(it.id), ev);
    poolMarkMotion();
    if (typeof requestFrame === 'function') requestFrame();
  });
  el.addEventListener('pointermove', (ev) => {
    if (poolHover === it.id) hintPlace(ev.clientX, ev.clientY);
  });
  el.addEventListener('pointerleave', () => {
    if (poolHover === it.id) poolHover = null;
    hintShow(null);
    poolMarkMotion();
    if (typeof requestFrame === 'function') requestFrame();
  });
  // 一下点击 = 看它整屏。这是一次**视图动作**：服务端回广播，并把 view_by 写进
  // notice 的状态面 —— 不再走 aside（旁路会丢，见 FEATURE「呈现模型」）。
  el.addEventListener('click', () => {
    // awaiting 带着该去的地方：点它时先把窗口指过去（多数时候与它自己的 url 相同），再 focus。
    const cur = items.get(it.id);
    const jump = cur && cur.awaiting && cur.awaiting.url;
    if (jump) {
      cur.url = jump;
      if (cur.iframe && cur.iframeLoaded && cur.iframe.getAttribute('src') !== jump) cur.iframe.setAttribute('src', jump);
    }
    send({ type: 'focus', id: it.id });
  });
  poolEl.appendChild(el);
  // seed 是这块砖的**稳定**身份，不随池序变 —— 漂移的相位若挂在序号 k 上，
  // 每次重排所有卡片的抖动会同时跳一下，看着像全屏抽筋。
  tiles.set(it.id, { el, bl: -1, hk: 0, line, status, name, art, seed: tileSeed++,
                     bx: null, by: null, bu: null });
  tileFace(it.id);
}

function dropTile(id) {
  const t = tiles.get(id); if (!t) return;
  t.el.remove(); tiles.delete(id);
}

// 池子只在 home 且没有焦点时在场：焦点视图要独占舞台。
function poolOn() { return arena === '' && tiles.size > 0 && !focusId; }

// ---- awake：指针在场 = 整片瓷砖变屏幕 ----
// 两层各归各的：瓷砖层一直游动、永不装 iframe；slot 层一直物化、永不 reparent。
// 它们只在"指针在场"这一个状态上交接 —— 而且不是搬，是把那块 slot 摆到砖的位置上。
//
// 一次切换驱动全部，不是十块各自计时：同一件事有十个时钟，边缘擦过时读成一串碎闪，
// 而不是"场活了"。
function awakeNow() {
  return poolOrder().slice(0, POOL_MAX).filter((id) => {
    const it = items.get(id), t = tiles.get(id);
    return !!(it && it.slot && t);
  });
}

function awakeOn() {
  const ids = awakeNow();
  const same = ids.length === awakeIds.length && ids.every((id, k) => id === awakeIds[k]);
  if (same) { syncAwakeRects(); return; }
  const leaving = awakeIds.filter((id) => !ids.includes(id));
  const fresh = ids.filter((id) => !awakeIds.includes(id));
  awakeIds = ids;                  // 先换名单，retreat/raise 里的 iframeNeeded 才看得到新状态
  leaving.forEach(retreatSlot);
  fresh.forEach(raiseSlot);        // 只对"这一批新亮的"做淡入，已亮的不重放动画
  syncAwakeRects();
}

function raiseSlot(id) {
  const it = items.get(id); if (!it || !it.slot) return;
  if (typeof loadIframe === 'function') loadIframe(it);   // 唤醒预览要看到真页面：这时才加载
  const s = it.slot;
  s.dataset.label = it.label || it.id;     // 名字跟着活页走（CSS ::after 取它）
  // 被 scale 的元素里，框与字都要预先乘回去；重排模式（PEEK_SCALE=false）没有缩放，乘 1。
  s.style.setProperty('--pb', String(PEEK_SCALE ? PEEK_BASE : 1));
  s.classList.remove('hidden');
  s.classList.add('peek', 'fade');
  // 淡入：先把 0 写进去、逼一次重排让它成为起点，再放开 —— 否则它和 display 的切换
  // 落在同一帧，transition 根本不会跑。
  s.style.opacity = '0';
  void s.offsetWidth;
  s.style.opacity = '1';
}

function retreatSlot(id) {
  const it = items.get(id); if (!it || !it.slot) return;
  const s = it.slot;
  s.classList.remove('peek', 'fade', 'pointed');
  s.style.opacity = '';
  s.style.left = s.style.top = s.style.width = s.style.height = '';
  s.style.transform = '';
  // 回到它本来该在的位置：还在舞台上或正被看着的留可见，其余收回 hidden。
  if (!stageIds.includes(id) && focusId !== id) s.classList.add('hidden');
  if (typeof scheduleIframeUnload === 'function') scheduleIframeUnload(it);   // 隐藏的 iframe 宽限后卸载
}

function hideAwake() {
  const ids = awakeIds;
  awakeIds = [];
  ids.forEach(retreatSlot);
}

// 框跟着砖走，而不是在亮出那一刻拍一张尺寸照：砖本身在漂、hover 放大也是缓动的，
// 一次性量下来的矩形会比砖最终的位置小一圈，看起来像"贴歪了"。
//
// 两种"变小"是两件事，取决于页面照什么尺寸排版：
//   PEEK_SCALE=true  光学缩小 —— 页面按 PEEK_BASE 倍渲染，再整体 scale 下去。
//                    看到的是**完整的原构图被拍扁**，像一张缩略图/海报。
//   PEEK_SCALE=false 重排 —— 盒子直接设成砖的矩形，页面按这个视口重新布局。
//                    看到的是**它真的变小之后长什么样**（响应式布局的真实结果）。
const PEEK_SCALE = true;
const PEEK_BASE = 4;         // 光学缩小时，页面按瓷砖的几倍尺寸渲染

let tileW = 264, tileH = 164;   // 由 layoutPool 随视口短边重算
let poolTs = 0;                 // 当前瓷砖缩放系数（写到 #pool 的 --ts 上）
function syncAwakeRects() {
  awakeIds.forEach((id) => {
    const it = items.get(id), t = tiles.get(id);
    if (!it || !it.slot || !t) return;
    const r = t.el.getBoundingClientRect();
    const s = it.slot;
    s.classList.toggle('pointed', id === poolHover);   // 框加粗=指针正停在这块
    s.style.left = `${r.left}px`; s.style.top = `${r.top}px`;
    if (PEEK_SCALE) {

      const bw = tileW * PEEK_BASE, bh = tileH * PEEK_BASE;
      s.style.width = `${bw}px`; s.style.height = `${bh}px`;
      s.style.transformOrigin = '0 0';
      s.style.transform = `scale(${(r.width / bw).toFixed(4)})`;
    } else {
      s.style.width = `${r.width}px`; s.style.height = `${r.height}px`;
      s.style.transform = '';
    }
  });
}

// ---- 池子的几何（layoutPool 与 CSS 空闲动画共用） ----
function poolGeom() {
  const x0 = railWidth(), w = Math.max(1, viewW - x0);
  // 旋心略低于中线、偏左三分：正中是墓碑位，偏一点才像有人在构图。
  const cx = x0 + w * 0.46, cy = viewH * 0.60;
  const RY = 0.56;                       // 竖直压扁 = 伪透视（把圆摊成一片"地"）
  const rmax = Math.min(w * 0.50, viewH * 0.50);
  const standing = document.body.classList.contains('presence-on')
    && !document.body.classList.contains('compact');
  return { w, cx, cy, RY, rmax, standing };
}
function poolSlotTarget(k, n, rot, g) {
  // 黄金回旋：半径 ∝ √序号，角度 ∝ 序号 —— 不重叠、有机、增删不必重排全场。
  // 旋心**留空**：那里站着"我"（overlay 的小人）。第一块砖不再压在正中，
  // 所有砖都从内圈往外排 —— 家在中间，东西围着它。只有一件时也落在内圈上。
  // 台上真站着人的时候，回旋让位给"泊位"：瓷砖沿底边排成一条，中间的画布
  // 整个留给那个人和他的名字。围着他转好看，但两张砖就能把他糊住 ——
  // 所以有人在场时，规则从"围着家"改成"排在家的下面"，两条都要能读。
  if (g.standing) {
    const step = Math.min(g.w * 0.15, 200);
    return { u: 0.55, bx: g.cx + (k - (n - 1) / 2) * step, by: viewH - 150 };
  }
  const u = Math.max(
    poolHole(),
    n === 1 ? 1 : Math.sqrt((k + 0.6) / (n + 0.6)),   // 内圈 → 边缘/最老
  );
  const rad = g.rmax * u, ang = k * GOLDEN + rot;
  return {
    u,
    bx: g.cx + rad * Math.cos(ang),
    by: g.cy + rad * Math.sin(ang) * g.RY - u * 46,
  };
}
function poolAmp(u, g) { return ((1 - u) * 0.022 * Math.min(g.w, viewH)) + 5; }
function poolDrift(phase, seed, amp) {
  return {
    x: (Math.sin(phase * .7 + seed * .9) * .7 + Math.sin(phase * 1.9 + seed * 2.3) * .3) * amp,
    y: (Math.cos(phase * .6 + seed * .7) * .7 + Math.cos(phase * 1.7 + seed * 1.9) * .3) * amp * .6,
  };
}

// ---- CSS 驱动的空闲运动（Web Animations on `translate`） ----
// 空闲时瓷砖的呼吸/自转交给合成器：每块砖一条 translate 动画，主线程一帧都不用跑。
// 周期 T 是漂移基频 0.1 rad/s 的公倍数（62.83s）；自转取 0.05 rad/s = 2π/(2T)，
// 于是自转也在同一个周期里闭合（T=2*62.83s 时正好一圈）。
const POOL_IDLE_PERIOD = 2 * Math.PI / 0.1;
const POOL_IDLE_STEPS = 256;
let poolIdleActive = false;
let poolIdleRotating = false;
let poolIdlePhase0 = 0;
let poolIdleRot0 = 0;
let poolIdlePeriod = POOL_IDLE_PERIOD;
let poolIdleAnims = [];
let poolIdleRef = null;
let poolIdleTiles = [];
let poolMotionAt = 0;       // 最近一次"运动参数"变化（settle 判定用）
function poolMarkMotion() { poolMotionAt = performance.now(); }

function enterPoolIdle() {
  const ids = poolOrder().slice(0, POOL_MAX);
  const g = poolGeom();
  const n = Math.max(1, ids.length);
  const rotating = poolSpinWant > 0;
  const T = POOL_IDLE_PERIOD * (rotating ? 2 : 1);
  const omega = rotating ? (2 * Math.PI / T) : 0;
  const phase0 = poolPhase, rot0 = poolRot;
  poolIdleTiles = [];
  poolIdleAnims = [];
  poolIdleRef = null;
  ids.forEach((id, k) => {
    const t = tiles.get(id); if (!t) return;
    const tgt = poolSlotTarget(k, n, rot0, g);
    const amp = poolAmp(tgt.u, g);
    const bx0 = t.bx, by0 = t.by;
    poolIdleTiles.push({ t, bx: bx0, by: by0, k });
    const frames = [];
    for (let i = 0; i <= POOL_IDLE_STEPS; i++) {
      const tau = T * i / POOL_IDLE_STEPS;
      const rot = rot0 + omega * tau;
      const tgt2 = poolSlotTarget(k, n, rot, g);
      const d = poolDrift(phase0 + tau, t.seed, amp);
      const x = bx0 + (tgt2.bx - tgt.bx) + d.x;
      const y = by0 + (tgt2.by - tgt.by) + d.y;
      frames.push({
        offset: i / POOL_IDLE_STEPS,
        translate: `${x.toFixed(1)}px ${y.toFixed(1)}px`,
      });
    }
    const anim = t.el.animate(frames, {
      duration: T * 1000, iterations: Infinity, easing: 'linear',
    });
    poolIdleAnims.push(anim);
    if (!poolIdleRef) poolIdleRef = anim;
  });
  poolIdleActive = true;
  poolIdleRotating = rotating;
  poolIdlePhase0 = phase0;
  poolIdleRot0 = rot0;
  poolIdlePeriod = T;
}

function exitPoolIdle() {
  if (!poolIdleActive) return;
  const elapsed = poolIdleRef ? Math.max(0, (poolIdleRef.currentTime || 0) / 1000) : 0;
  const omega = poolIdleRotating ? (2 * Math.PI / poolIdlePeriod) : 0;
  const phase = poolIdlePhase0 + elapsed;
  const rot = poolIdleRot0 + omega * elapsed;
  poolPhase = phase;
  poolRot = rot;
  if (poolIdleRotating) poolSpin = omega;
  const g = poolGeom();
  const n = Math.max(1, poolOrder().slice(0, POOL_MAX).length);
  // 把动画此刻的位置接回 JS 状态：t.bx = 动画位置 − 当前漂移；下一帧 JS 接着走.
  poolIdleTiles.forEach((it) => {
    const { t, bx: bx0, by: by0, k } = it;
    const tgt0 = poolSlotTarget(k, n, poolIdleRot0, g);
    const tgt1 = poolSlotTarget(k, n, rot, g);
    const d = poolDrift(phase, t.seed, poolAmp(tgt1.u, g));
    t.bx = bx0 + (tgt1.bx - tgt0.bx);
    t.by = by0 + (tgt1.by - tgt0.by);
    t.bu = tgt1.u;
    t.hk = 0;
    t.el.style.translate = `${(t.bx + d.x).toFixed(2)}px ${(t.by + d.y).toFixed(2)}px`;
  });
  poolIdleAnims.forEach((a) => a.cancel());
  poolIdleAnims = [];
  poolIdleRef = null;
  poolIdleTiles = [];
  poolIdleActive = false;
}

function pausePoolIdle(paused) {
  for (const a of poolIdleAnims) { if (paused) a.pause(); else a.play(); }
}

function layoutPool(dt = 0.016) {
  const g = poolGeom();
  const w = g.w, standing = g.standing;
  // 瓷砖尺寸随视口短边等比：小屏不撑满，大屏不缩成邮票，字跟着一起长。
  const ts = Math.max(0.75, Math.min(1.6, Math.min(w, viewH) / 1000));
  if (poolTs !== ts) { poolTs = ts; poolEl.style.setProperty('--ts', ts.toFixed(3)); }
  tileW = 264 * ts; tileH = 164 * ts;
  const ids = poolOrder().slice(0, POOL_MAX);
  const n = Math.max(1, ids.length);
  // hover 系数逐帧缓动（不用 CSS transition：位置本来每帧都在写，两套动画会打架）。
  // 缓动让"升起来"是呼吸，不是抽搐。
  ids.forEach((id) => {
    const t = tiles.get(id); if (!t) return;
    const want = poolHover === id ? 1 : 0;
    t.hk = t.hk + (want - t.hk) * Math.min(1, dt * 9);
  });
  const anyHover = ids.reduce((m, id) => Math.max(m, tiles.get(id)?.hk || 0), 0);
  ids.forEach((id, k) => {
    const t = tiles.get(id); if (!t) return;
    const el = t.el;
    // 黄金回旋：半径 ∝ √序号，角度 ∝ 序号 —— 不重叠、有机、增删不必重排全场。
    // 旋心**留空**：那里站着"我"（overlay 的小人）。第一块砖不再压在正中，
    // 所有砖都从内圈往外排 —— 家在中间，东西围着它。只有一件时也落在内圈上。
    // 台上真站着人的时候，回旋让位给"泊位"：瓷砖沿底边排成一条，中间的画布
    // 整个留给那个人和他的名字。围着他转好看，但两张砖就能把他糊住 ——
    // 所以有人在场时，规则从"围着家"改成"排在家的下面"，两条都要能读。
    const tgt = poolSlotTarget(k, n, poolRot, g);
    const u = tgt.u, bxT = tgt.bx, byT = tgt.by;
    t.tx = bxT; t.ty = byT; t.tu = u;
    // 槽位（目标）与**显示位置**分开：池序一变，k 就变，槽位是瞬移的；
    // 让显示位置追着槽位走，卡片才是"滑"过去的，而不是跳过去。
    // 缓动的只有槽位 —— 呼吸（drift）照旧即时叠加，它是活着的证据，不该被平滑掉。
    if (t.bx === null) { t.bx = bxT; t.by = byT; t.bu = u; }   // 新砖不飞入：直接站在槽上
    const e = Math.min(1, dt * POOL_EASE);
    t.bx += (bxT - t.bx) * e;
    t.by += (byT - t.by) * e;
    t.bu += (u - t.bu) * e;
    // 远近由半径算出：越靠边越小、越糊、越淡、越往上抬（灭点在三分线上）
    const sc = (1.06 - t.bu * 0.44) * (standing ? 0.74 : 1);
    // 双八度漂移：低频大摆 + 高频小抖；近的动得多，远的几乎不动（视差）。
    //
    // 幅度按**视口**算，不按固定像素：13px 在 1280 宽的屏上是呼吸，在 2560 宽上
    // 是一根头发 —— 同一份代码在两种屏上不该表现成两种性格。
    //
    // 而且只要有人把指针放在场上，整个**运动场**就缓动停住（不只是自转）：
    // 判据还是那条——**指针不许改变靶子的位置**。一个在你瞄准线下继续漂的场，
    // 就是把靶子从光标底下挪走。
    //
    // 相位挂在每块砖自己的 seed 上，不挂在序号 k 上：重排时 k 集体换位，
    // 挂在 k 上等于让全场的抖动同时跳一下。
    const amp = ((1 - t.bu) * 0.022 * Math.min(w, viewH)) + 5;
    const motion = 1 - anyHover;
    const drift = poolDrift(poolPhase, t.seed, amp);
    const x = t.bx + drift.x * motion;
    const y = t.by + drift.y * motion;

    const hk = t.hk || 0;
    // 状态也点亮：在跑 = 绿圈、等审批 = 黄边，亮度和悬停同级（黄色优先）。
    // 悬停仍只是"人正看着"——两种亮共存，各说各的。
    const it0 = items.get(id);
    const waiting = !!(it0 && it0.awaiting);
    const acting = !!(it0 && !waiting && it0.action !== null && it0.action !== undefined);
    const lift = Math.max(hk, waiting ? 1 : (acting ? 0.8 : 0));
    // 焦点拉伸**原地**放大：transform-origin 是中心，所以光标永远还在它里面。
    // 一旦平移，光标会掉出边界 → enter/leave 互相打架 → 画面抽搐。
    // 邻居不让位，只降一点亮度："退到后面"用明暗说，不用位移说。

    const sc2 = sc * (1 + 0.26 * lift);
    // 写前比较：opacity / zIndex / filter / class 大多数帧都不变，别每帧重写一遍样式
    // （每写一次都是一次样式失效）。位移用独立的 translate 属性写 —— 空闲时它在
    // WAAPI 动画手里（合成器跑），JS 只管 transform 的 scale，两者正交.
    el.style.translate = `${x.toFixed(2)}px ${y.toFixed(2)}px`;
    el.style.transform = `translate(-50%,-50%) scale(${sc2})`;
    const op = (1 - t.bu * 0.28) * (1 - 0.20 * anyHover * (1 - lift));
    if (t.op !== op) { el.style.opacity = op; t.op = op; }
    const z = 200 - k + Math.round(lift * 400);
    if (t.z !== z) { el.style.zIndex = String(z); t.z = z; }
    // 模糊只做"一点点霜"：瓷砖是**可点的目标**，糊到认不出字就等于没做交互。
    // 远近的感觉主要交给缩放、压暗和漂移幅度，不是交给失焦。
    const bl = +(t.bu * 1.1 * (1 - lift)).toFixed(2);
    if (t.bl !== bl) { el.style.filter = bl ? `blur(${bl}px)` : ''; t.bl = bl; }
    const lit = lift > 0.4;
    if (t.lit !== lit) { t.lit = lit; el.classList.toggle('lit', lit); }
  });
}

function syncPool() {
  if (poolIdleActive) exitPoolIdle();   // 池序/在场变了：先回到 JS 手里再改
  poolMarkMotion();
  const keep = new Set(poolOrder().slice(0, POOL_MAX));
  [...tiles.keys()].forEach((id) => { if (!keep.has(id)) { retreatSlot(id); dropTile(id); } });
  keep.forEach((id) => {
    // 站着的那一件不画砖 —— 它不是桌上的一件东西。只丢掉砖，不碰它的 slot。
    if (overlayId !== null && String(id) === String(overlayId)) {
      if (tiles.has(id)) dropTile(id);
      return;
    }
    if (!tiles.has(id) && items.has(id)) makeTile(items.get(id));
  });
  const on = poolOn();
  if (!on) hideAwake();         // 池子不在场（切组 / 进焦点）时，活页必须收回
  poolEl.classList.toggle('on', on);
  document.body.classList.toggle('pool-on', on);
  desktop.style.display = on ? 'none' : '';   // 圆盘那一套退役：它的职责搬到池子
  if (on) layoutPool();
  if (typeof requestFrame === 'function') requestFrame();
}

let poolLayoutAt = 0;
function stepPool(dt) {
  if (!frameActive()) return false;
  if (!poolEl.classList.contains('on')) return false;
  const now = performance.now();
  // CSS 空闲动画在跑：主线程不用做事 —— 只有"需要 JS 介入"时才退出 idle
  // （悬停、活页预览、转速意图变了）。
  if (poolIdleActive) {
    if (!poolHover && !awakeIds.length && (poolSpinWant > 0) === poolIdleRotating) {
      return false;
    }
    exitPoolIdle();
    poolLayoutAt = 0;                 // 接管后立刻排一帧 JS 布局
  }
  // 缓动用的 dt 按"实际过了多久"算：布局可能被节流到 ~30fps，而 bg 在 60fps 跑.
  const gap = poolHover ? 0 : 30;
  if (now - poolLayoutAt < gap) {
    return Math.max(1, gap - (now - poolLayoutAt));
  }
  const stepDt = poolLayoutAt ? Math.min(0.1, (now - poolLayoutAt) / 1000) : dt;
  poolLayoutAt = now;
  poolPhase += stepDt;                               // 漂移一直在走：它不打扰任何人
  // 自转只在"没人"的时候走，而且**缓动到停**，不是开关 —— 指针进来时它是"回头看你"，
  // 不是"啪地刹住"。这也是唯一允许整体移动的时刻：没人正瞄着某一张。
  poolSpin += (poolSpinWant - poolSpin) * Math.min(1, stepDt * 2.5);
  poolRot += poolSpin * stepDt;
  layoutPool(stepDt);
  // 醒：**停稳**才亮（悬停判据 = AWAKE_DWELL 时间 + AWAKE_TRAVEL 位移），离场延迟收回。
  // 一次切换驱动全部活页，不是十块各自计时。
  if (poolHover) {
    awakeLeaveAt = 0;
    if (awakeIds.length || now - hoverSince > AWAKE_DWELL) awakeOn();
  } else if (awakeIds.length) {
    if (!awakeLeaveAt) awakeLeaveAt = now + AWAKE_LEAVE_MS;
    else if (now > awakeLeaveAt) { hideAwake(); awakeLeaveAt = 0; }
  }
  if (awakeIds.length) syncAwakeRects();   // 活页跟着砖走（砖在漂、hover 放大也在缓动）
  // 收敛了就把运动交回 CSS（主线程停帧）：没人悬停、没有活页、缓动/转速稳定.
  let settled = !poolHover && !awakeIds.length
    && Math.abs(poolSpin - poolSpinWant) < 0.004
    && now - poolMotionAt > 500;
  if (settled) {
    for (const t of tiles.values()) {
      if (Math.abs(t.hk || 0) > 0.01) { settled = false; break; }
      if (t.tu !== undefined && Math.abs(t.bu - t.tu) > 0.002) { settled = false; break; }
      if (poolSpinWant === 0 && t.tx !== undefined
          && (Math.abs(t.bx - t.tx) > 0.6 || Math.abs(t.by - t.ty) > 0.6)) { settled = false; break; }
    }
  }
  if (settled) { enterPoolIdle(); return false; }
  // 漂移/自转是慢动作：没人悬停时让调度器 24ms 后再来（≈30fps 有效帧率），
  // 指针在场时回每帧（hover 的缓动要跟手）.
  return poolHover ? true : 24;
}

// 指针进屏 = 注意状态：停转。出屏 = 回到呼吸。
// 同时累计"在砖上走了多远" —— "停稳"要的是"没在走"，不只是"待够时间"。
addEventListener('pointermove', (e) => {
  if (typeof requestFrame === 'function') requestFrame();
  const want = (e.clientX > railWidth()) ? 0 : POOL_SPIN;
  if (want !== poolSpinWant) { poolSpinWant = want; poolMarkMotion(); }
  if (ptrX >= 0) hoverTravel += Math.abs(e.clientX - ptrX) + Math.abs(e.clientY - ptrY);
  ptrX = e.clientX; ptrY = e.clientY;
  if (hoverTravel > AWAKE_TRAVEL) { hoverSince = performance.now(); hoverTravel = 0; }
});

