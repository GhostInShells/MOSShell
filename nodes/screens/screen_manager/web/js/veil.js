// web/js/veil.js — veil — the gesture layer: blocks, marks, boxes, arrows, paint

// ===== veil：姿态层（手势块，多块可叠加） =====
// 一个块 = 一次手势。块带 id，所以能被单独撤掉，也能被一次清空；几何**每帧现查**，
// 所以窗口一动，我指的仍是那块砖，而不是我当初按下的那个像素 —— 这是"说名字"和
// "画坐标"的区别：坐标会过期，名字不会。
const veilBlocks = new Map();   // id -> {draw, start, dur}
// 状态灯只认"最后一次来自我这侧的事件是什么时候"：任何事件都算一次心跳，
// 心跳之后 GHOST_KEEP_MS 内亮着，超过就自己灭。于是刷新/新窗口接上后，
// 下一件事发生灯就亮；而我如果卡住、停了、死了，它不需要谁来撤，自己会暗。
let ghostBeatAt = 0;
const GHOST_KEEP_MS = 3000;
let ghostBeatTimer = 0;
function ghostBeat() {
  ghostBeatAt = performance.now();
  // 状态图标也吃这个心跳（thinking 状态）；熄灭靠一次性定时器，不再靠 800ms 轮询.
  if (typeof updateGhostIcon === 'function') updateGhostIcon();
  clearTimeout(ghostBeatTimer);
  ghostBeatTimer = setTimeout(() => {
    ghostBeatTimer = 0;
    if (typeof updateGhostIcon === 'function') updateGhostIcon();
  }, GHOST_KEEP_MS + 60);
}
const VEIL_DEFAULT = {
  mark: 'rgba(80,255,150,1)', box: 'rgba(80,255,150,1)',
  circle: 'rgba(80,255,150,1)', arrow: 'rgba(255,130,80,1)',
  // 弹幕跟背后的字符雨同一种材质：雨是住户那身蓝紫，弹幕也是。白色的字浮在
  // 雨上像贴纸，同色的字像从雨里长出来。
  danmaku: '#b7a9ff',
};
function addBlock(id, draw, durMs) {
  veilBlocks.set(id, { draw, start: performance.now(), dur: durMs });
  if (typeof requestFrame === 'function') requestFrame();   // 叫醒调度器来画
}
function removeBlock(id) { veilBlocks.delete(id); }
// 一帧里多块 veil（弹幕/箭头/标记）各自调用 geometry() 的其实是同一个瞬间：
// 缓存当帧的结果，别重复读布局.
let _geomCache = null;
let _geomFrame = 0;
function geometry() {
  if (_geomFrame === veilFrameSeq && _geomCache) return _geomCache;
  const out = {};
  items.forEach((it) => {
    const r = it.slot.getBoundingClientRect();
    out[it.id] = { x: r.x, y: r.y, w: r.width, h: r.height };
  });
  _geomCache = out;
  _geomFrame = veilFrameSeq;
  return out;
}
const REGION = {
  full:   (r) => [r.x, r.y, r.w, r.h],
  left:   (r) => [r.x, r.y, r.w / 2, r.h],
  right:  (r) => [r.x + r.w / 2, r.y, r.w / 2, r.h],
  top:    (r) => [r.x, r.y, r.w, r.h / 2],
  bottom: (r) => [r.x, r.y + r.h / 2, r.w, r.h / 2],
};
function regionRect(g, region) {
  if (REGION[region]) return REGION[region](g);
  // "x,y,w,h" —— 相对这块砖的比例。比例而不是像素：砖会重排、窗口会缩放，
  // 像素矩形的正确性只在画下的那一瞬成立，比例跟着砖走。
  const p = String(region || '').split(',').map(Number);
  if (p.length === 4 && p.every((v) => !Number.isNaN(v))) {
    return [g.x + p[0] * g.w, g.y + p[1] * g.h, p[2] * g.w, p[3] * g.h];
  }
  return REGION.full(g);
}
// 端点在**区域中心**上：arrow 的"起点/终点"因此也是地址，不是裸坐标。
function anchor(g, region) {
  const [x, y, w, h] = regionRect(g, region);
  return [x + w / 2, y + h / 2];
}
function fade(p) { const a = 0.15; if (p < a) return p / a; if (p > 1 - a) return (1 - p) / a; return 1; }
// durMs = Infinity 表示常驻（由撤除命令收），淡入淡出仍走同一条曲线。
function veilAlpha(b, now) {
  if (b.dur === Infinity) return 1;
  return fade((now - b.start) / b.dur);
}
function veilColor(kind, color) {
  if (color) return resolveColor(color);
  // 弹幕跟着主题走：雨是什么颜色，飞过去的字就是什么颜色。
  if (kind === 'danmaku') return cssVar('--danmaku', VEIL_DEFAULT.danmaku);
  return VEIL_DEFAULT[kind] || 'rgba(255,255,255,1)';
}

function veilMark(id, item, region, durMs, color, width) {
  addBlock(id, (c, a) => {
    const g = geometry()[item]; if (!g) return;
    const [x, y, w, h] = regionRect(g, region);
    c.globalAlpha = a;
    c.fillStyle = veilColor('mark', color); c.globalAlpha = a * 0.15;
    c.fillRect(x, y, w, h);
    c.globalAlpha = a;
    c.strokeStyle = veilColor('mark', color); c.lineWidth = width;
    c.strokeRect(x, y, w, h);
  }, durMs);
}
function veilBox(id, item, region, durMs, color, width) {
  addBlock(id, (c, a) => {
    const g = geometry()[item]; if (!g) return;
    const [x, y, w, h] = regionRect(g, region);
    c.globalAlpha = a;
    c.strokeStyle = veilColor('box', color); c.lineWidth = width;
    c.strokeRect(x, y, w, h);
  }, durMs);
}
function veilCircle(id, item, region, durMs, color, width) {
  addBlock(id, (c, a) => {
    const g = geometry()[item]; if (!g) return;
    const [x, y, w, h] = regionRect(g, region);
    c.globalAlpha = a;
    c.strokeStyle = veilColor('circle', color); c.lineWidth = width;
    c.beginPath();
    c.ellipse(x + w / 2, y + h / 2, w / 2, h / 2, 0, 0, Math.PI * 2);
    c.stroke();
  }, durMs);
}
function veilArrow(id, src, srcRegion, dst, dstRegion, durMs, color, width) {
  addBlock(id, (c, a) => {
    const A = geometry()[src], B = geometry()[dst]; if (!A || !B) return;
    // 两端各缩一点，箭头不压在目标框上 —— 指过去，不是糊上去。
    const [ax, ay] = anchor(A, srcRegion), [bx, by] = anchor(B, dstRegion);
    c.globalAlpha = a;
    c.strokeStyle = veilColor('arrow', color); c.lineWidth = width;
    c.beginPath(); c.moveTo(ax, ay); c.lineTo(bx, by); c.stroke();
    const ang = Math.atan2(by - ay, bx - ax);
    const head = 6 + width * 2;
    c.beginPath(); c.moveTo(bx, by);
    c.lineTo(bx - head * Math.cos(ang - 0.4), by - head * Math.sin(ang - 0.4));
    c.lineTo(bx - head * Math.cos(ang + 0.4), by - head * Math.sin(ang + 0.4));
    c.closePath(); c.fillStyle = veilColor('arrow', color); c.fill();
  }, durMs);
}

// 手绘层：脚本每一帧被调一次，拿到画布、目标砖的框、以及"它活了多久"。
// 不给积木式的动画 —— 动画由脚本自己算。这和 co_browser / artifacts 里直接下代码
// 是同一件事：这一层要动，就得是我写的。
//
// 生命周期与其它手势完全一致（duration / clear_veil / 绑 item）：动的东西也必须
// 收得回来，否则它会在我看不见的地方一直跑。
const paintCache = new Map();
function compilePaint(src) {
  let fn = paintCache.get(src);
  if (!fn) {
    fn = new Function('ctx', 'box', 't', 'dpr', src);
    paintCache.set(src, fn);
  }
  return fn;
}
function veilPaint(id, script, item, durMs, color) {
  addBlock(id, (c, a, t) => {
    const g = item ? geometry()[item] : null;
    const box = g ? { x: g.x, y: g.y, w: g.w, h: g.h }
                  : { x: 0, y: 0, w: viewW, h: viewH };
    c.globalAlpha = a;
    c.fillStyle = veilColor('paint', color);
    c.strokeStyle = veilColor('paint', color);
    try {
      compilePaint(script)(c, box, t, devicePixelRatio);
    } catch (e) {
      // 脚本错了要说出来 —— 静默失败比崩溃坏：屏上"什么都没画"看起来像没生效。
      c.globalAlpha = a;
      c.fillStyle = '#ff5f56';
      c.font = '13px ui-monospace, monospace';
      c.fillText('paint error: ' + e.message, box.x + 10, box.y + 20);
    }
    c.globalAlpha = 1;
  }, durMs);
}

let veilDrawn = false;
let veilFrameSeq = 0;
function stepVeilFrame(now) {
  if (!frameActive()) return false;
  veilFrameSeq++;
  if (!veilBlocks.size) {
    // 没有手势块时不该每帧清一张全屏 canvas：只在从"有"变"无"的那一次清掉.
    if (veilDrawn) { vctx.clearRect(0, 0, viewW, viewH); veilDrawn = false; }
    return false;
  }
  vctx.clearRect(0, 0, viewW, viewH);
  veilBlocks.forEach((b, id) => {
    const age = now - b.start;
    if (age >= b.dur) { veilBlocks.delete(id); return; }
    // 第三个参数是"这个块活了多久"：静态块不看它，动态块靠它算位置 —— 所以
    // 动画是时间的函数，不是累积状态，掉帧也不会走样。
    b.draw(vctx, veilAlpha(b, now), age);
  });
  vctx.globalAlpha = 1;
  veilDrawn = true;
  return true;
}
