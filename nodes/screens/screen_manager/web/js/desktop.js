// web/js/desktop.js — desktop — proxy discs for desktop items (slot physics)

// ===== desktop：代理圆盘物理（花束 / 布朗 / 环绕） =====
// 圆盘是 item 的灵魂，不是 iframe。每个圆盘有一个 home 槽位，稳定位置是 recency 的
// 函数（最近的靠中心）；力场是槽位之上的噪声，不是比槽位更强的引力 —— 否则所有圆盘
// 会被拉成一团、不可扫。
let orbitMode = 'bouquet';   // bouquet | brownian | orbit
const discs = [];            // { id, x, y, vx, vy, hx, hy, label }

function layoutDesktop() {
  const n = discs.length;
  // 舞台的可用区 = 整屏 − 栏宽。桌面圆盘是**接收点击**的物料，所以它必须待在
  // 让开栏的那一侧；否则圆盘会漂到栏底下，看着在、点不到。
  const x0 = railWidth();
  const w = Math.max(1, viewW - x0);
  const cx = x0 + w / 2, cy = viewH / 2;
  const R = Math.min(w, viewH) * 0.28;
  discs.forEach((d, k) => {
    const th = (k / Math.max(1, n)) * Math.PI * 2 - Math.PI / 2;
    const r = n === 1 ? 0 : R * (0.5 + 0.5 * (k / Math.max(1, n - 1)));
    d.hx = cx + r * Math.cos(th); d.hy = cy + r * Math.sin(th);
    d.x = d.hx; d.y = d.hy; d.vx = 0; d.vy = 0;
  });
}

function syncDiscs() {
  if (typeof requestFrame === 'function') requestFrame();
  discs.length = 0;
  // 最近的靠中心：desktopIds 是老在前，倒序让 k=0 = 最近出现的那个。
  [...desktopIds].reverse().forEach((id) => {
    const it = items.get(id); if (!it) return;
    discs.push({ id, x: 0, y: 0, vx: 0, vy: 0, hx: 0, hy: 0, label: it.label });
  });
  layoutDesktop();
}

function stepDiscs(dt) {
  const K = 6.0;      // 归位弹簧：拉回各自的 home 槽位
  const SEP = 40;     // 分离半径
  for (const d of discs) {
    let fx = 0, fy = 0;
    if (orbitMode === 'bouquet') {
      fx += K * (d.hx - d.x); fy += K * (d.hy - d.y);
    } else if (orbitMode === 'brownian') {
      fx += (Math.random() - 0.5) * 400; fy += (Math.random() - 0.5) * 400;
      // 布朗是槽位上的抖动，不是漂移：保留弱归位，否则会贴边停死
      fx += K * 0.6 * (d.hx - d.x); fy += K * 0.6 * (d.hy - d.y);
    } else if (orbitMode === 'orbit') {
      const dx = d.x - d.hx, dy = d.y - d.hy;
      const r = Math.hypot(dx, dy) || 1;
      const tang = 140;  // 切向速度，维持环绕
      fx += -dy / r * tang; fy += dx / r * tang;
      // 弱归位，防止漂出自己的槽位
      fx += K * 0.4 * (d.hx - d.x); fy += K * 0.4 * (d.hy - d.y);
    }
    // 分离斥力
    for (const o of discs) {
      if (o === d) continue;
      const dx = d.x - o.x, dy = d.y - o.y;
      const dist = Math.hypot(dx, dy) || 1;
      if (dist < SEP) { const push = (SEP - dist) / SEP * 220; fx += dx / dist * push; fy += dy / dist * push; }
    }
    // 阻尼 + 积分（半隐式欧拉）
    d.vx = (d.vx + fx * dt) * 0.9;
    d.vy = (d.vy + fy * dt) * 0.9;
    d.x += d.vx * dt; d.y += d.vy * dt;
    // 边界软反弹（左边界让开侧栏：那一列接收指针的是栏，不是桌面）
    const M = 40, XL = railWidth() + M;
    if (d.x < XL) { d.x = XL; d.vx = Math.abs(d.vx); }
    if (d.x > viewW - M) { d.x = viewW - M; d.vx = -Math.abs(d.vx); }
    if (d.y < M) { d.y = M; d.vy = Math.abs(d.vy); }
    if (d.y > viewH - M) { d.y = viewH - M; d.vy = -Math.abs(d.vy); }
  }
}

function drawDiscs() {
  dctx.clearRect(0, 0, viewW, viewH);
  for (const d of discs) {
    const r = 26;
    dctx.beginPath();
    dctx.arc(d.x, d.y, r, 0, Math.PI * 2);
    dctx.fillStyle = cssVar('--disc-fill', 'rgba(22,29,38,.92)');
    dctx.fill();
    // 圆盘是"还没入组的东西"：给它一圈自己的光，它才不像贴上去的贴纸。
    dctx.shadowColor = cssVar('--disc-stroke', 'rgba(155,140,255,.5)');
    dctx.shadowBlur = 14;
    dctx.strokeStyle = cssVar('--disc-stroke', 'rgba(155,140,255,.5)');
    dctx.lineWidth = 1.5;
    dctx.stroke();
    dctx.shadowBlur = 0;
    dctx.fillStyle = cssVar('--disc-text', '#9b8cff');
    dctx.font = 'bold 13px ui-monospace, monospace';
    dctx.textAlign = 'center'; dctx.textBaseline = 'middle';
    const label = d.label.length > 6 ? d.label.slice(0, 6) : d.label;
    dctx.fillText(label, d.x, d.y + r + 14);
  }
}

function hitDisc(x, y) {
  for (let i = discs.length - 1; i >= 0; i--) {
    const d = discs[i];
    if (Math.hypot(x - d.x, y - d.y) < 30) return d.id;
  }
  return null;
}

desktop.addEventListener('click', (e) => {
  const id = hitDisc(e.clientX, e.clientY);
  if (id) {
    // 点击代理 = 人表达"我看这个"。主权仍在模型：它决定是否 arrange。
    send({ type: 'tap', id });
  }
});

// ---- 物理步进（由 core.js 的按需帧调度器驱动） ----
let lastT = performance.now();
let desktopDrawn = false;
function stepDesktopFrame(now) {
  if (!frameActive()) { lastT = now; return false; }
  const dt = Math.min(0.05, (now - lastT) / 1000); lastT = now;
  if (discs.length && !poolEl.classList.contains('on')) {
    stepDiscs(dt);
    drawDiscs();
    desktopDrawn = true;
    return true;
  }
  if (desktopDrawn) {
    // 没有圆盘（或者池子在场、desktop 本身 display:none）时只清一次，不再每帧 clear.
    dctx.clearRect(0, 0, viewW, viewH);
    desktopDrawn = false;
  }
  return false;
}
