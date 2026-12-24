// web/js/danmaku.js — danmaku — flying text blocks on the veil layer

// ===== 弹幕：会飞的字 =====
// 和居中大字不同，一条弹幕是"一行的飞行"：它有轨道、有方向、有它自己的时间片。
//
// 三条规矩，和这一层其它手势一致：
//   1. 位置是"活了多久"的函数，不是累积位移 —— 掉帧也不会走样，重画多少次都一样；
//   2. 有 id、有 duration、能被 clear_veil 收 —— 会动的东西更要收得回来；
//   3. 轨道是排出来的，不是碰运气：一条弹幕占住一条带，占着期间不再放第二条，
//      所以字不会叠在一起（"叠"和"闪过"在观感上完全是两回事）。
//
// 唯一带状态的地方是轨道占用表 danmakuLanes —— 它记的不是"屏上现在有什么"，
// 而是"哪条带什么时候空出来"，所以它只是排班，不是第二份画面真相。
const danmakuLanes = new Map();   // key -> Array<freeAt>，下标就是轨道号

// 排一条带：want>0 是指定轨道（1 起数），want<=0 是自动 —— 在空出来的带里按
// 「中间密、两头疏」的权重随机挑一条，像人真的在打弹幕；都占着就挑最早空出来的
// 那条（宁可延后出发，也不叠上去）。
function danmakuLane(key, lanes, want, now, busyMs) {
  let arr = danmakuLanes.get(key);
  if (!arr || arr.length !== lanes) { arr = new Array(lanes).fill(0); danmakuLanes.set(key, arr); }
  let li = 0;
  if (want > 0) {
    li = Math.min(want, lanes) - 1;
  } else {
    // 权重 = 1 + 2·(1 − 距竖直中线的归一化距离)：中线 3，上下边缘 1。
    // 随机的是轨道，不是"有没有空"——空了才有资格被抽到。
    const mid = (lanes - 1) / 2;
    const span = Math.max(mid, 0.5);
    const free = [];
    let total = 0;
    for (let i = 0; i < lanes; i++) {
      if (arr[i] > now) continue;
      const w = 1 + 2 * (1 - Math.abs(i - mid) / span);
      free.push(i);
      total += w;
    }
    if (free.length === 0) {
      for (let i = 0; i < lanes; i++) if (arr[i] < arr[li]) li = i;
    } else {
      let r = Math.random() * total;
      li = free[free.length - 1];
      for (let k = 0; k < free.length; k++) {
        r -= 1 + 2 * (1 - Math.abs(free[k] - mid) / span);
        if (r <= 0) { li = free[k]; break; }
      }
    }
  }
  // 这条带最早什么时候空出来 —— 排到后面就晚一点出发，但绝不叠上去。
  const startAt = Math.max(now, arr[li]);
  arr[li] = startAt + busyMs;
  return { li: li, startAt: startAt };
}

function veilDanmaku(id, content, motion, durMs, color, size, lane, item, turns, atX, atY, angle, region, overlap) {
  const font = 'bold ' + size + 'px ui-monospace, monospace';
  vctx.font = font;
  const tw = vctx.measureText(content).width;
  const laneH = Math.max(size * 1.6, size + 8);
  const hold = (durMs === Infinity);
  // 常驻（hold）也得有个穿越速度，否则它会僵在边上；8 秒一趟是默认节奏。
  const travel = hold ? 8000 : durMs;
  // 可读性：弹幕会从白色面板上飘过去，字得自己站得住。用描边而不是底色块 ——
  // 一块矩形比一行字重得多，会像贴纸；一圈深色轮廓只让字变清楚，不改变它的重量。
  const ink = (c, text, x, y) => {
    c.save();
    c.lineJoin = 'round';
    c.lineWidth = Math.max(2, size * 0.16);
    // 轮廓仍然是深色（字要压得住背后的画面），但不是纯黑：同色系的深紫。
    // 黑边落在紫雨上读起来是"贴上去的一块"，深紫边才像同一个材质。
    c.strokeStyle = 'rgba(10, 6, 26, 0.85)';
    c.strokeText(text, x, y);
    // 一层很轻的同色光晕：字自己也发一点光，才跟这一屏的调子一致。
    c.shadowColor = 'rgba(160, 145, 255, .6)';
    c.shadowBlur = size * 0.45;
    c.fillText(text, x, y);
    c.restore();
  };
  // region：只在一半里飞 —— 左右各占半屏、各自朝中间走，靠的就是这一格。
  const REG = { left: [0, 0, 0.5, 1], right: [0.5, 0, 0.5, 1],
                top: [0, 0, 1, 0.5], bottom: [0, 0.5, 1, 0.5] };
  // 没指定 region 的弹幕只在上方三成里飞 —— 弹幕是"飘过画面的旁白"，不是满屏的
  // 字；它若从顶端一直落到最下面，就压住了正在被看的东西（thirdgerb 定的，D19）。
  const reg = REG[region] || [0, 0, 1, 0.3];
  const box0 = item ? geometry()[item] : null;
  // 顶部导航条是屏幕的家具：整屏弹幕从它下面起，不从它底下穿过去。
  const stageTop = box0 ? 0 : (document.getElementById('navbar')?.offsetHeight || 0);
  const h0 = (box0 ? box0.h : viewH - stageTop) * reg[3];
  const lanes = Math.max(1, Math.floor(h0 / laneH));
  const now = performance.now();
  // at_x / at_y（0..1 的比例，两个数）把这行钉在那个点上：不排队、不横穿，
  // 寿命就是它留在那儿的时长。比例而不是像素 —— 窗口一动它还在那个相对位置上。
  const pinned = (typeof atX === 'number' && typeof atY === 'number'
                  && atX >= 0 && atY >= 0);
  let slot = { li: 0, startAt: now };
  if (overlap) {
    // Avoid overlap, but never at the price of being late. The lane scheduler
    // already knows which bands are still occupied — ask it *where* to go, then
    // ignore its answer to "when". A mirror that queues its own sentences arrives
    // after the moment they describe; a mirror that stacks them stays in time and
    // only occasionally rides over its predecessor.
    const key = (item || 'stage') + '|' + (region || '-') + '|' +
                Math.round(h0) + '|' + Math.round(size);
    // A band is occupied only until the previous line's *tail* is in, not until
    // it leaves — that is what makes a dense feed look even instead of slotted.
    const enterMs = Math.max(300, travel * Math.min(0.5, (tw + 80) / (viewW + tw)));
    const picked = danmakuLane(key, lanes, lane, now, hold ? 1e9 : enterMs);
    slot = { li: picked.li, startAt: now };
  } else if (!pinned) {
    const key = (item || 'stage') + '|' + (region || '-') + '|' +
                Math.round(h0) + '|' + Math.round(size);
    slot = danmakuLane(key, lanes, lane, now, hold ? 1e9 : travel);
  }
  const li = slot.li;
  // 轨道排到后面了就先等 —— 这条延迟和它的寿命一样是真的，不是"看起来没叠"。
  const delay = (hold || pinned) ? 0 : Math.max(0, slot.startAt - now);
  // 斜角：角度归我（正负都行），默认随机 ±(17°..30°)；0 就是"随你"。
  const deg = angle || (17 + Math.random() * 13) * (Math.random() < 0.5 ? -1 : 1);
  const aRad = deg * Math.PI / 180;
  addBlock(id, (c, a, age) => {
    const t = age - delay;
    if (t < 0) return;
    // 每帧现查几何：窗口一动，这条弹幕跟着它那块砖走（和 mark/box 同一条规矩）。
    const g = item ? geometry()[item] : null;
    const box = g ? { x: g.x, y: g.y, w: g.w, h: g.h }
                  : { x: 0, y: stageTop, w: viewW, h: viewH - stageTop };
    const p = hold ? 1 : Math.min(1, t / travel);
    c.globalAlpha = hold ? 1 : fade(t / (delay + travel));
    c.fillStyle = veilColor('danmaku', color);
    c.font = font;
    c.textBaseline = 'middle';
    if (pinned) {
      c.textAlign = 'center';
      ink(c, content, box.x + atX * box.w, box.y + atY * box.h);
      return;
    }
    if (motion === 'orbit') {
      const R = Math.max(0, Math.min(box.w, box.h) / 2 - size);
      const th = p * turns * Math.PI * 2 - Math.PI / 2;
      c.textAlign = 'center';
      ink(c, content, box.x + box.w / 2 + R * Math.cos(th),
                        box.y + box.h / 2 + R * Math.sin(th));
      return;
    }
    if (motion === 'diag') {
      // 字自己转过来躺在斜线上，再沿那条斜线走过去 —— 转的是字，不是屏幕。
      const ca = Math.cos(aRad), sa = Math.sin(aRad);
      const L = (box.w + tw) / Math.max(Math.abs(ca), 0.2) + Math.abs(box.h * Math.tan(aRad)) + size * 2;
      const mx = box.x + box.w / 2, my = box.y + box.h / 2;
      c.save();
      c.translate(mx - ca * L / 2 + ca * L * p, my - sa * L / 2 + sa * L * p);
      c.rotate(aRad);
      c.textAlign = 'center';
      ink(c, content, 0, 0);
      c.restore();
      return;
    }
    const span = box.w + tw;
    c.textAlign = 'left';
    const yy = box.y + laneH * (li + 0.5);
    if (motion === 'ltr') ink(c, content, box.x - tw + span * p, yy);
    else ink(c, content, box.x + box.w - span * p, yy);
  }, durMs + delay);
}
