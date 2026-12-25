// web/js/rain.js — rain — the ghost side as a character waterfall; 5Hz frame clock

// ===== 字符雨 = 频谱瀑布 =====
// 语义：这不是"按内容写字"，是**声音的另一种呈现**。ECG 把同一份信号画成一条横线，
// 这里把它画成从上往下走的字符：
//   - **生产由前端时钟驱动**（5Hz，每 200ms 产出一行）；到点就去看"手上最新拿到的那帧
//     topic 是什么"，用它的频谱算这一行；手上没有（没声音 / 链路断了）就产一行 null。
//     所以纵向是**时间轴**，节奏恒定连贯，跟 topic 的到达率无关 —— topic 丢帧只是
//     丢一行内容，不会让画面卡顿或错位。
//   - 横向每一格 = 一个频点，16 个 bin 线性插值铺满整屏宽度（低频在左）。
//   - 该格这一帧的分贝决定它**发不发字、发哪种字**；不发的格子是这一行里的 null 占位，
//     随行一起往下走（空隙是属于行的，不是漂在屏幕上的）。
//   - 队列容量 = 一屏，所以屏幕展示的是**最近约十秒**的录音带；静音时录带继续往下走，
//     内容被空白行顶出去，而不是当场消失。
const FRAME_MS = 200;              // 前端生产时钟：5Hz，跟 AudioSampleTopic 同拍
const ROW_PX = GH;                 // 一行字占的高度
const ROW_STEP = 2;                // 每产一行整片下落几行 —— 行与行之间空出呼吸的缝
const ROW_PITCH = ROW_PX * ROW_STEP;
const CATCHUP_MAX = 25;            // 一帧 rAF 里最多补产多少行（防后台标签页回来时爆量）
const FADE_BOTTOM = 0.3;           // 屏幕底部保留的透明度（1 = 不渐隐）
const BREATH_MIN = 0.4;            // 最安静时的亮度（呼吸的底）
const BREATH_SCALE = 0.3;          // 呼吸时字形最多放大多少比例

// ── 画法 ────────────────────────────────────────────────────────────────
// 'columns'（默认）：**致敬 Matrix 的列雨**。每一列是独立的 —— 它有自己的头、自己的
//         速度、自己的落字节奏、自己的尾长。列的横坐标 = 一个频点，所以这一列有多活跃
//         完全由它对应的那个频带此刻的能量决定：
//             能量高 → 落得勤、落得快、尾巴长（像雨）
//             能量低 → 偶尔滴一颗，甚至停住
//         元音一变，活跃的列就换一批。整片因此是"声音的雨"，而不是一排排的波形。
//         代价（要说清）：列的纵向不再等于时间轴 —— 每列有自己的速度，位置表达的是
//         "这一列的能量×时间"。这是为了列感付的价。
// 'hybrid'：行式画法（帧内归一 + 白化），纵向 = 时间轴，做对照用。
// 想对比画法不用改代码：地址后面加 ?mode=hybrid / ?mode=bars / ?mode=edge 即可。
const RAIN_MODE = new URLSearchParams(location.search).get('mode') || 'columns';
const SPEED_MIN = 70;              // px/s：最弱时的下落速度。原为 14 —— 声音一停，空中的字要爬半分钟才走完，
                                   // 看着像"声音停了还在掉个不停"。抬到 70，一屏约六秒走完，"慢"靠字距不靠爬。
const SPEED_MAX = 260;             // px/s：最强时
const SPACE_MIN = GH * 1.5;        // 最强的列：字与字之间隔 1.5 格
const SPACE_MAX = GH * 4.5;        // 最弱的列：隔 4.5 格（稀疏的滴）
const TAIL_LIT = 10;               // 尾迹点亮多少个字，再往上就淡尽了
const TAIL_DIM = 0.12;             // 尾巴最末端的透明度
const EMIT_EPS = 0.10;             // 能量低于此值：这一列不落字（越大，参与下雨的列越少）
// 雨的底线跟着升字区走（BAR_FLOOR_Y）：两层各占各的地，屏幕一高带宽一点就自己让开，
// 不再用两个写死的比例互相打架。
const RAIN_FLOOR_FADE = GH * 3;    // 底线前这几像素渐隐，免得雨在中间被硬切出一条边
// 逐频带自动增益（AGC）：每个频带按**它自己的**历史最高/最低来归一。
// 不这么做的话，语音能量天然堆在低频，屏幕左边永远在下暴雨、右边永远是干的。
const AGC_DECAY_DB = 2.0;          // 每秒衰减多少 dB（最高往下掉、最低往上抬）
const AGC_ABS_FLOOR = -50;         // 这一带的峰值低于它 → 从来没出过声，不参与
const AGC_MIN_RANGE = 8;           // 自己的最高最低差不到这个数 → 全是噪声，不参与
const LOUD_SMOOTH = 8;             // 呼吸的平滑速率（每秒收敛多少）—— 不平滑就会 5Hz 闪
const BAND_TILT = 0.7;             // 带宽分配：权重 ∝ 1/(k+1)^BAND_TILT（越大越偏向低频）
const GATE_DROP_DB = 12;           // 比"衰减峰值"低这么多 → 这一行不画（自动门限，不标定绝对值）
const RMS_FLOOR = -45;             // 兜底门限：低于它一定是底噪
const PEAK_DECAY_DB = 0.25;        // 每行峰值衰减（≈1.25 dB/s）
const EMA_ALPHA = 0.08;            // 每频带慢速均值的更新率（≈2.5s 时间常数）
const DEV_FLOOR = 2.5;             // 白化门限：高出自己均值这么多分贝才出声（越高越疏）
const DEV_FULL = 12.0;             // 高出这么多分贝 = 满亮度
const CELL_STRIDE = 1;             // 段内每 N 列画一个字（密度旋钮）
const GLYPH_TRIES = 6;             // 同一条内不重复，最多重抽几次

let rows = [];                     // rows[0] = 最新一行：{ g: 字形或 null, a: 透明度 }
let rowTickAt = 0;                 // 上一次产出时刻 = 前端时钟的相位
let ema = [];                      // 每个频带自己的慢速均值（白化基线）
let rmsPeak = -120;                // 衰减峰值：门限拿它当参照
let bmax = [], bmin = [];          // 每频带的衰减最高/抬升最低（逐带 AGC 的两端）
let loudSmooth = 0;                // 平滑后的"呼吸量"：直接用它会让整片 5Hz 闪

// 逐频带 AGC：每个频带按**它自己的**历史区间归一，所以"能量天然堆在低频"这件事
// 不再把整屏压到左边。返回每个频带 0..1 的能量。
let agcOut = [];   // 复用输出数组：每帧新建一次小数组没必要
function agcEnergies(bins, dt) {
  const nb = bins.length;
  if (bmax.length !== nb) { bmax = bins.slice(); bmin = bins.slice(); }
  if (agcOut.length !== nb) agcOut = new Array(nb);
  const out = agcOut;
  for (let k = 0; k < nb; k++) {
    const db = bins[k];
    bmax[k] = Math.max(db, bmax[k] - AGC_DECAY_DB * dt);
    bmin[k] = Math.min(db, bmin[k] + AGC_DECAY_DB * dt);
    const range = bmax[k] - bmin[k];
    out[k] = (bmax[k] > AGC_ABS_FLOOR && range >= AGC_MIN_RANGE)
      ? Math.min(1, Math.max(0, (db - bmin[k]) / range))
      : 0;                          // 这一带从来没出过声 / 只有噪声：不参与
  }
  return out;
}

// 雨只铺到升字区上沿：两层各占各的地，谁也不盖谁。升字区高度固定，所以这个界限
// 只跟窗口高度有关，与列数无关。
function rainCapacity() {
  const floorY = Math.max(0, BAR_FLOOR_Y());
  return Math.max(1, Math.floor(floorY / ROW_PITCH) + 2);
}

// 频带 → 列区间的分配表：累计权重取整，保证每段至少一列、末段收在总宽上。
function bandSpans(nb, total) {
  const raw = [];
  let sum = 0;
  for (let k = 0; k < nb; k++) { const v = 1 / Math.pow(k + 1, BAND_TILT); raw.push(v); sum += v; }
  const spans = [];
  let acc = 0, prev = 0;
  for (let k = 0; k < nb; k++) {
    acc += raw[k];
    let end = Math.round((total * acc) / sum);
    if (end < prev + 1) end = prev + 1;
    if (end > total) end = total;
    spans.push({ lo: prev, hi: end });
    prev = end;
  }
  if (spans.length) spans[spans.length - 1].hi = total;   // 收尾对齐右边界
  return spans;
}
let bands = bandSpans((feed.spectrum_bins || []).length || 16, RAIN_COLS);

const randGlyph = () => Math.floor(Math.random() * CHARSET.length);

// 同一条（段）内不重复：重抽几次，抽不到就用最后一次，避免退化成死循环。
function glyphUniqueIn(used) {
  let g = randGlyph();
  for (let t = 0; t < GLYPH_TRIES && used.has(g); t++) g = randGlyph();
  used.add(g);
  return g;
}

// 帧内相对高低：每帧摊满 0..1，跟绝对分贝无关。
function frameShape(bins) {
  const lo = Math.min(...bins), hi = Math.max(...bins);
  const span = Math.max(1e-6, hi - lo);
  return (db) => (db - lo) / span;
}

// 'hybrid'：白化决定出声与亮度，帧内归一决定段长。
function fillHybrid(g, a, bins) {
  const shape = frameShape(bins);
  for (let k = 0; k < bins.length && k < bands.length; k++) {
    const dev = bins[k] - ema[k];
    if (dev < DEV_FLOOR) continue;                 // 不比自己的基线响：这一行这段不出声
    const sp = bands[k], width = sp.hi - sp.lo;
    const len = Math.max(1, Math.round(shape(bins[k]) * width));
    const alpha = 0.5 + 0.5 * Math.min(1, dev / DEV_FULL);
    const used = new Set();
    for (let c = sp.lo; c < sp.lo + len && c < g.length; c += CELL_STRIDE) {
      g[c] = glyphUniqueIn(used);
      a[c] = alpha;
    }
  }
}

// 'bars'：帧内归一的条形图，不做白化。
function fillBars(g, a, bins) {
  const shape = frameShape(bins);
  for (let k = 0; k < bins.length && k < bands.length; k++) {
    const sp = bands[k], width = sp.hi - sp.lo;
    const len = Math.round(shape(bins[k]) * width);
    const used = new Set();
    for (let c = sp.lo; c < sp.lo + len && c < g.length; c += CELL_STRIDE) {
      g[c] = glyphUniqueIn(used);
      a[c] = 1;
    }
  }
}

// 'edge'：每段只落一个点，位置由帧内归一决定。
function fillEdge(g, a, bins) {
  const shape = frameShape(bins);
  for (let k = 0; k < bins.length && k < bands.length; k++) {
    const sp = bands[k], width = sp.hi - sp.lo;
    const col = sp.lo + Math.min(width - 1, Math.floor(shape(bins[k]) * width));
    g[col] = randGlyph();
    a[col] = 1;
  }
}

// 产出一行：门限开着就按当前这帧 topic 算字，否则整行空。
function produceRow(now) {
  const n = RAIN_COLS;
  const g = new Array(n).fill(null);
  const a = new Array(n).fill(0);
  const bins = feed.spectrum_bins;
  if (bins.length && ema.length !== bins.length) ema = new Array(bins.length).fill(null);

  // 白化基线始终跟着更新（静音也更新），否则声音回来时基线是旧的，会误判成"变化"
  for (let k = 0; k < bins.length; k++) {
    ema[k] = ema[k] === null ? bins[k] : ema[k] + EMA_ALPHA * (bins[k] - ema[k]);
  }
  rmsPeak = Math.max(feed.rms_db, rmsPeak - PEAK_DECAY_DB);

  const fresh = feed.role === 'ghost' && now - ghostAt <= FRAME_MS * 1.5;
  const gateFloor = Math.max(RMS_FLOOR, rmsPeak - GATE_DROP_DB);
  const gateOpen = fresh && feed.rms_db > gateFloor;
  // 这一行的"呼吸量"：0 = 刚到门限，1 = 达到最近峰值。整片的亮度与字的大小都跟着它。
  const loud = Math.min(1, Math.max(0, (feed.rms_db - gateFloor) / GATE_DROP_DB));
  if (gateOpen && bins.length) {
    if (bands.length !== bins.length) bands = bandSpans(bins.length, RAIN_COLS);
    if (RAIN_MODE === 'hybrid') fillHybrid(g, a, bins);
    else if (RAIN_MODE === 'bars') fillBars(g, a, bins);
    else fillEdge(g, a, bins);
  }

  rows.unshift({ g, a, loud });
  while (rows.length > rainCapacity()) rows.pop();
  rowTickAt = now;
}

// ── 'columns'：逐列独立的 Matrix 列雨 ──────────────────────────────────
// 每一列一个粒子队列。列的横坐标 t ∈ [0,1] 映射到一个频点（16 个桶线性插值），
// 该频点此刻的能量 e 决定这一列的一切：
//     下落速度  v = SPEED_MIN + (SPEED_MAX-SPEED_MIN) * e
//     落字间隔  T = 字距 / v，字距 = 从一格到三格随 e 变（强列密，弱列疏）
//     尾迹长度  点亮 TAIL_LIT 个字，再往上的尾部淡到 TAIL_DIM
// 于是"哪几列在下雨"就是"哪几个频带在出声"，元音一变活跃的列就换一批。
function stepRainColumns(dt, now, loud, gateOpen) {
  const bins = feed.spectrum_bins;
  const nb = bins.length;
  const colE = nb ? agcEnergies(bins, dt) : [];
  const n = cols.length;
  const rainFloorY = Math.max(0, BAR_FLOOR_Y());   // 整帧不变，别每列算一遍
  for (let i = 0; i < n; i++) {
    const c = cols[i];
    const t = n > 1 ? i / (n - 1) : 0;
    let target = 0;
    if (gateOpen && nb) {
      // 这一列的横坐标落在哪两个频带之间 → 把两带的能量插值给它
      const pos = t * (nb - 1), bi = Math.floor(pos), fr = pos - bi;
      const e0 = colE[Math.min(bi, nb - 1)], e1 = colE[Math.min(bi + 1, nb - 1)];
      target = (e0 + (e1 - e0) * fr) * (0.15 + 0.85 * loud);
    }
    c.e += (target - c.e) * Math.min(1, dt * 6);      // 平滑：能量抖动不该让列抽筋

    const v = (SPEED_MIN + (SPEED_MAX - SPEED_MIN) * c.e) * c.jitter;

    // **一列一个速度**：整列的字一起落，速度听这一列此刻的能量。
    // 试过"每颗字在出生时定死速度"（想让声音停了以后旧字赶紧走完），代价是快的会追上慢的：
    // 要么穿过去（同一处被不同字形反复覆盖 = 闪），要么加一道最小间距闸——但那样快的字
    // 会**堆在慢的后面**，整列退化成跟着最慢那颗走。两个都不是雨该有的样子。
    // 现在回到整列同速：不可能追尾（间距就是落字时的间距），速度也照样跟着声音走。
    // 声音停了旧字会一起慢下来这件事，靠把 SPEED_MIN 抬高解决（见常量）。
    const fall = v * dt;

    if (c.e > EMIT_EPS) {
      const spacing = SPACE_MIN + (SPACE_MAX - SPACE_MIN) * (1 - c.e);
      if (now >= c.nextAt) {
        c.parts.push({ g: randGlyph(), y: -GH });
        c.nextAt = now + (spacing / Math.max(1, v)) * 1000;
      }
    } else {
      c.nextAt = now;                                  // 停了就随时可以从头开始下
    }

    for (const p of c.parts) p.y += fall;
    const rainFloor = rainFloorY;
    let alive = 0;
    for (let k = 0; k < c.parts.length; k++) {          // 淘汰过底线的（最老的在前）
      if (c.parts[k].y <= rainFloor) break;
      alive++;
    }
    if (alive) c.parts.splice(0, alive);
    if (c.parts.length > TAIL_LIT * 2) c.parts.splice(0, c.parts.length - TAIL_LIT * 2);

    const base = BREATH_MIN + (1 - BREATH_MIN) * loud;  // 呼吸：整片随音量亮暗
    const zoom = 1 + BREATH_SCALE * loud;
    const w = GW * zoom, h = GH * zoom;
    const cnt = c.parts.length;
    for (let k = 0; k < cnt; k++) {
      const p = c.parts[k];
      const age = cnt - 1 - k;                          // 0 = 最新的那颗（雨头）
      // 雨头就是最新那颗，直接给满亮度、用白字。曾试过按年龄淡入（想压掉顶端那点闪），
      // 但闪的是**听侧**那一波浪，不是雨这边 —— 那一下只是把白雨头压暗了，观感反而变差。
      // 恢复原样：雨头干脆、白亮。
      const fade = age === 0 ? 1 : Math.max(TAIL_DIM, 1 - age / TAIL_LIT);
      const edge = Math.max(0, Math.min(1, (rainFloor - p.y) / RAIN_FLOOR_FADE));
      bctx.globalAlpha = rainAlpha(base * fade * edge);
      const img = age === 0 ? headAtlas : atlas;        // 雨头白亮，尾绿
      bctx.drawImage(img, p.g * GW, 0, GW, GH,
        c.x + (GW - w) / 2, p.y + (GH - h) / 2, w, h);
    }
  }
  bctx.globalAlpha = 1;
}

function stepRain(dt, now) {
  if (RAIN_MODE === 'columns') {
    const gateFloor = Math.max(RMS_FLOOR, rmsPeak - GATE_DROP_DB);
    rmsPeak = Math.max(feed.rms_db, rmsPeak - PEAK_DECAY_DB * (dt * 5));
    const fresh = feed.role === 'ghost' && now - ghostAt <= FEED_STALE_MS;
    const gateOpen = fresh && feed.rms_db > gateFloor;
    const loud = gateOpen ? Math.min(1, Math.max(0, (feed.rms_db - gateFloor) / GATE_DROP_DB)) : 0;
    // 平滑：topic 是 5Hz 来的，直接用会让整片亮度每秒跳五次 —— 那就是看到的"闪"
    loudSmooth += (loud - loudSmooth) * Math.min(1, dt * LOUD_SMOOTH);
    stepRainColumns(dt, now, loudSmooth, gateOpen);
    return;
  }

  if (!rowTickAt) rowTickAt = now - FRAME_MS;
  let produced = 0;
  while (now - rowTickAt >= FRAME_MS && produced < CATCHUP_MAX) {
    produceRow(rowTickAt + FRAME_MS);     // 按时间轴补产：补出来的行多为空白（手上没有新帧）
    produced++;
  }

  // 分数位移：一行的间距在一整个 200ms 里平滑铺开，所以 5Hz 的生产看起来是连续下落
  const shift = Math.min(1, (now - rowTickAt) / FRAME_MS) * ROW_PITCH;
  const cap = rows.length;
  const zoom = 1 + BREATH_SCALE * (rows.length ? rows[0].loud : 0);   // 呼吸：整片随音量微微胀缩
  const w = GW * zoom, h = GH * zoom;
  const floorY = BAR_FLOOR_Y();   // 升字区上沿：雨到这儿为止，不盖住人说话那层
  for (let r = 0; r < cap; r++) {
    const y = (r - 1) * ROW_PITCH + shift;   // 最新一行从屏幕上方一格滑入
    if (y > floorY) break;
    const row = rows[r];
    // 渐隐（位置越靠下越淡，但不归零：位置仍是时间） × 呼吸（整片随当前音量亮暗）
    const base = (FADE_BOTTOM + (1 - FADE_BOTTOM) * Math.max(0, 1 - y / viewH))
      * (BREATH_MIN + (1 - BREATH_MIN) * row.loud);
    if (base <= 0.01) continue;
    for (let i = 0; i < row.g.length; i++) {
      const gg = row.g[i];
      if (gg === null) continue;
      bctx.globalAlpha = rainAlpha(base * (row.a[i] || 1));
      bctx.drawImage(atlas, gg * GW, 0, GW, GH,
        cols[i].x + (GW - w) / 2, y + (GH - h) / 2, w, h);
    }
  }
  bctx.globalAlpha = 1;
}
// 16 个频带 → 48 格：线性插值铺满。0dB 的绝对电平没有意义，所以用固定窗口
// (floor..ceil) 而不是自适应 —— 自适应会让安静时的底噪被放大成满格。
function resampleBins(bins) {
  const n = bins.length;
  if (barSrc.length !== BAR_CELLS) barSrc = new Array(BAR_CELLS).fill(0);
  if (!n) { for (let i = 0; i < BAR_CELLS; i++) barSrc[i] = 0; return barSrc; }
  for (let i = 0; i < BAR_CELLS; i++) {
    const pos = (i / (BAR_CELLS - 1)) * (n - 1);
    const lo = Math.floor(pos), hi = Math.min(lo + 1, n - 1), fr = pos - lo;
    const db = bins[lo] + (bins[hi] - bins[lo]) * fr;
    const t = (db - BAR_DB_FLOOR) / (BAR_DB_CEIL - BAR_DB_FLOOR);
    barSrc[i] = Math.max(0, Math.min(1, t));
  }
  return barSrc;
}

// 每一格 = 一个频点：这一格此刻有多响，就决定它长出多高的一串字。
// 一层 = 一格字高。想让浪更连续，密的是列、不是层：层数固定，宽度用来铺满。
const RISE_COLS = 28;              // 升字列数 —— 比雨的 60 列疏，浪才看得出形状
const RISE_SMOOTH = 0.35;          // 相邻列的能量平滑：锯齿来自频带跳变，不是声音本身
const RISE_BELL = 0.62;            // 钟形包络强度：0 = 平坦，1 = 完全按正态分布压
let riseColV = [], riseColS = [];

function drawListenerRise(dt, now) {
  const bins = userFeed.spectrum_bins || [];
  // 门限与画法必须同尺度：GATE 是 rms_db 的门（-45），而 bins 是各帧自归一化后的
  // 相对值（安静时最强桶也只到 -20 上下）。拿 GATE 去比 bins，等于用一把尺量另一把
  // 尺的量出的数——人说话时两侧都过门，一静下来 bin 落回 -25 就误判成"没声音"，
  // 一层字都不画。所以这里按 rms_db 判活，画幅交给 BAR_DB_FLOOR..BAR_DB_CEIL。
  // 门就取 BAR_DB_FLOOR：显示窗口的下沿才定义"这帧能不能长出字"，两个门没必要分开。
  const live = userFeed.rms_db > BAR_DB_FLOOR && now - userAt <= FEED_STALE_MS;
  resampleBins(live ? bins : []);

  // 层数 = 屏高 × 目标比例 ÷ 字高。原来写死 7 层 —— 812 高的屏上只有 140px ≈ 17%，
  // 浪只像底部一层毛边，而且"一格最多长 7 层"这件事跟屏多大无关，本来就不该写死。
  const needRows = Math.max(6, Math.round((viewH * RISE_TARGET_FRAC) / GH));
  if (RISE_ROWS !== needRows) {
    RISE_ROWS = needRows;
    riseHeights = []; riseFilled = []; riseGlyphs = [];
    syncListenThreshold();
  }
  if (riseHeights.length !== RISE_COLS) {
    riseHeights = new Array(RISE_COLS).fill(0);
    riseFilled = new Array(RISE_COLS).fill(0);
    riseGlyphs = Array.from({ length: RISE_COLS }, () =>
      Array.from({ length: RISE_ROWS }, () => randGlyph()));
  }

  // 把 48 格的 barSrc 再抽到 RISE_COLS 列，并做一次横向平滑 —— 浪要连成起伏，
  // 不是一排各自独立的钉子。
  if (riseColV.length !== RISE_COLS) { riseColV = new Array(RISE_COLS); riseColS = new Array(RISE_COLS); }
  const colV = riseColV, colS = riseColS;
  for (let i = 0; i < RISE_COLS; i++) {
    const pos = (i / (RISE_COLS - 1)) * (BAR_CELLS - 1);
    const lo = Math.floor(pos), hi = Math.min(lo + 1, BAR_CELLS - 1), fr = pos - lo;
    colV[i] = barSrc[lo] + (barSrc[hi] - barSrc[lo]) * fr;
  }
  for (let i = 0; i < RISE_COLS; i++) colS[i] = colV[i];
  for (let pass = 0; pass < 2; pass++) {
    for (let i = 1; i < RISE_COLS - 1; i++) {
      colS[i] += (colV[i - 1] + colV[i + 1] - 2 * colV[i]) * RISE_SMOOTH;
    }
  }

  // 钟形包络：字不该挤在某一侧，而该像正态分布 —— 中段最盛、两侧渐稀。
  // 这是**画法**不是数据：频谱本身长什么样仍由 colS 决定，钟形只给它一个重心。
  const mid = (RISE_COLS - 1) / 2;
  for (let i = 0; i < RISE_COLS; i++) {
    const z = (i - mid) / (RISE_COLS * 0.32);   // 标准差 ≈ 屏宽的 32%
    const bell = Math.exp(-0.5 * z * z);
    colS[i] = colS[i] * ((1 - RISE_BELL) + bell * RISE_BELL);
  }

  // 列能量的**时间**平滑。频谱帧是 5Hz 来的：每一帧直接拿来当高度，等于让整个浪头
  // 每秒上下抖五次 —— 横向平滑解决不了这个，那是空间上的锯齿，这是时间上的。
  // 涨得快、落得慢，浪才是"起伏"，而不是一排各自跳动的钉子。
  if (riseEnv.length !== RISE_COLS) riseEnv = new Array(RISE_COLS).fill(0);
  for (let i = 0; i < RISE_COLS; i++) {
    const tau = colS[i] > riseEnv[i] ? RISE_ENV_ATTACK_S : RISE_ENV_RELEASE_S;
    riseEnv[i] += (colS[i] - riseEnv[i]) * Math.min(1, dt / tau);
  }

  // 归一化：让**最强的列**长到 RISE_ROWS 的 RISE_PEAK_TARGET 那么高。这样"浪的平均高度"
  // 钉在屏高的一定比例上，不会随话筒电平、说话远近整体上下漂 —— 形状仍由 colS 决定，
  // 归一化只决定它画多大。参考峰慢慢回落（不是每帧重算），所以它不会自己抖。
  let peak = 0;
  for (let i = 0; i < RISE_COLS; i++) peak = Math.max(peak, riseEnv[i]);
  riseRef = Math.max(peak, riseRef - (dt / RISE_REF_FALL_S) * riseRef);
  const norm = RISE_PEAK_TARGET / Math.max(riseRef, RISE_REF_FLOOR);

  // 列宽 = 屏宽 / 列数，但字形按格距居中：字比格窄，所以列与列之间自然有缝，
  // 而那点缝正好让浪看起来是"一串字"而不是一堵墙。
  const colW = viewW / RISE_COLS;
  const baseY = viewH - 2;
  const RISE_OFFSET = GH / 2;        // 与雨错开半格：两条浪不落在同一行上
  // 每列的字横坐标：整列共用，避免逐层算出来错位
  for (let i = 0; i < RISE_COLS; i++) {
    const want = Math.max(0, Math.min(1, riseEnv[i] * norm)) * RISE_ROWS;
    // 按**时间常数**逼近期望高度，而不是每帧按固定比例衰减：帧率一变，观感就变。
    const tau = want > riseHeights[i] ? RISE_ATTACK_S : RISE_RELEASE_S;
    riseHeights[i] += (want - riseHeights[i]) * Math.min(1, dt / tau);
    const h = riseHeights[i];
    const full = Math.floor(h);
    const x = i * colW + colW / 2;
    const energy = Math.max(0, Math.min(1, colS[i]));
    // 换字只换**这一帧刚长出来的**那几层。原来每帧对每一层都掷 10%×energy 的骰子，
    // 浪头那颗字一秒钟要换好几次 —— 那才是"疯狂闪烁"的直接来源。
    for (let k = riseFilled[i]; k < full && k < RISE_ROWS; k++) riseGlyphs[i][k] = randGlyph();
    riseFilled[i] = Math.min(full, RISE_ROWS);
    // 真静音时一格都不画。此前 k <= full 在 full=0 时会留下一层底痕 —— 那让"没声音"
    // 也看着有字，正是要避免的。层的存在必须完全由高度决定。
    for (let k = 0; k < full && k < RISE_ROWS; k++) {
      const y = baseY - (k + 1) * GH - RISE_OFFSET;
      const dim = k / RISE_ROWS;                      // 越高越淡：尾部渐隐
      const top = k === Math.min(full, RISE_ROWS) - 1;  // 最上面那格才是"浪头"
      bctx.globalAlpha = rainAlpha((0.35 + 0.65 * (1 - dim)) * (0.30 + 0.70 * energy));
      bctx.drawImage(
        top ? headAtlas : atlas,
        riseGlyphs[i][k] * GW, 0, GW, GH,
        x - GW / 2, y, GW, GH);
    }
  }
  bctx.globalAlpha = 1;
}

// 自由聆听的"安全线"：把 GATE (-45dB) 画在听侧升字区里的同一个高度上。
// 现在是一个极轻的 DOM 虚线（CSS 呼吸，合成器上完成）—— 不再每帧 canvas 重画.
function syncListenThreshold() {
  const el = document.getElementById('listen-threshold');
  if (!el) return;
  const tGate = Math.max(0, Math.min(1, (GATE - BAR_DB_FLOOR) / (BAR_DB_CEIL - BAR_DB_FLOOR)));
  const y = (viewH - 2) - RISE_ROWS * GH * tGate - GH / 2;
  el.style.bottom = Math.max(0, Math.round(viewH - y)) + 'px';
}

// ---- 空闲判定：没有任何东西要动时不画 ----
// 「最近约十秒的录音带」只在有声音时成立；静下来后，等余波（空中的字、正在衰减的
// 能量/高度）归零，画布清一次，bg 循环进入空转 —— 等下一帧音频到达再醒。
function rainBusy() {
  // 注意：不是"收到音频帧就算忙"——静音帧也在 5Hz 地来（topic 是常推的）。
  // 只有真的越过门限（有声音），或者还有余波（在空中的字 / 正在衰减的能量）才画.
  const fresh = feed.role === 'ghost' && feedFresh();
  const gateFloor = Math.max(RMS_FLOOR, rmsPeak - GATE_DROP_DB);
  if (fresh && feed.rms_db > gateFloor) return true;
  for (let i = 0; i < cols.length; i++) {
    const c = cols[i];
    if (c.parts.length || c.e > 0.002) return true;
  }
  return loudSmooth > 0.004;
}
function userBusy() {
  if (userAt && performance.now() - userAt <= FEED_STALE_MS && userFeed.rms_db > BAR_DB_FLOOR) return true;
  if (riseRef > 0.02) return true;
  for (let i = 0; i < riseHeights.length; i++) if (riseHeights[i] > 0.01) return true;
  for (let i = 0; i < riseEnv.length; i++) if (riseEnv[i] > 0.01) return true;
  return false;
}

let lastB = performance.now();
let fpsFrames = 0, fpsAt = performance.now();
let bgDrawn = false;           // 画布上是否留有上一帧的内容（静下来时清一次）
let mossAlive = false;
function stepBgFrame(now) {
  const dt = Math.min(0.1, (now - lastB) / 1000); lastB = now;

  fpsFrames++;
  if (now - fpsAt >= 500) {
    fps = Math.round((fpsFrames * 1000) / (now - fpsAt));
    fpsFrames = 0; fpsAt = now;
    renderLink();
  }

  // MOSS 文字吃断线判定：链路死了它就不该继续发光（传导，不是恢复）
  const alive = feed.role === 'ghost' && feed.rms_db > GATE && feedFresh();
  if (alive !== mossAlive) { mossAlive = alive; mossEl.classList.toggle('alive', alive); }

  const rBusy = rainBusy();
  const uBusy = userBusy();
  let bgWants = false;
  if (rBusy || uBusy) {
    bctx.clearRect(0, 0, viewW, viewH);
    if (rBusy) stepRain(dt, now);
    if (uBusy) drawListenerRise(dt, now);
    bgDrawn = true;
    bgWants = true;
  } else if (bgDrawn) {
    bctx.clearRect(0, 0, viewW, viewH);
    bgDrawn = false;
    // 睡下：把残留的衰减态归零，下一次声音进来是干净的起点
    rmsPeak = feed.rms_db; loudSmooth = 0; riseRef = 0;
  }
  // 池子：home 空闲时，所有 item 的那片场（缓慢漂移，视差分档）
  const poolNext = stepPool(dt);
  // 声音的雨/浪本身是慢动作：封顶 ~30fps（延迟 26ms 再排 rAF ≈ 每 30ms 一帧）——
  // 省一半 canvas 栅格化；悬停时由 stepPool 的 true 拉回每帧.
  if (bgWants) return 26;
  return poolNext;
}

syncListenThreshold();
