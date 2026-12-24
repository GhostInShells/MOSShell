// web/js/background.js — background — the MOSS wordmark and the listener-side rising glyphs

// ===== background：MOSS 文字（等宽反解） + 字符雨 + ECG =====
// 字号沿袭 lab/background.html 的 24vmin 意图：一个克制的词标，不是满屏大字。
const MOSS_SCALE = 0.24;  // 相对 min(屏宽, 屏高)
function fitMossText() {
  const span = mossEl;
  const target = Math.min(viewW, viewH) * MOSS_SCALE;
  let size = 10;
  span.style.fontSize = size + 'px';
  while (span.offsetWidth < target && size < 400) {
    size += 1; span.style.fontSize = size + 'px';
  }
  span.style.fontSize = Math.max(10, size - 1) + 'px';
}
fitMossText();

// 桌面上那个词是**谁的名字**：屏不属于框架，属于住在这里的 ghost。名字由服务端给
// （它从运行环境里读 MOSS_GHOST_NAME），页面自己不知道谁在跑它 —— 写死 MOSS 就等于
// 谁来住都挂框架的牌子。字号是量出来的，所以换了字要重新量一次。
(async () => {
  try {
    const d = await (await fetch('/__brand', { cache: 'no-store' })).json();
    const word = (d.brand || '').trim();
    if (!word) return;
    // 输入框里那句「对 xxx 说」也跟着住户的名字走 —— 写死 moss 就又是框架的牌子。
    for (const el of [document.getElementById('voice-text')]) {
      if (el) el.placeholder = `打一句话，对 ${word} 说…`;
    }
    if (word === mossEl.textContent) return;
    // 拉丁名按老版大写（这套字重本来就是为四五个大写字母调的）；中文名原样写。
    mossEl.textContent = /^[\x20-\x7e]+$/.test(word) ? word.toUpperCase() : word;
    fitMossText();
  } catch (e) { /* 服务没起上来：留着框架自己的名字，不是错误 */ }
})();

// 字形单元尺寸：升字区高度、雨的排布都以它为单位，必须先于一切使用点。
const GW = 16, GH = 20;                 // 字形图集单元尺寸（固定，与屏宽无关）

let feed = { role: 'ghost', rms_db: -80, peak: 0, spectrum_bins: new Array(16).fill(-96), waveform: new Array(128).fill(0) };

// ===== 听侧：从底部长上来的字 =====
// 同一套字形、同一套配色，方向相反 —— 我的声音从上往下掉，人的声音从下往上长。
// 这样两层共用一种材质（都是字），却一眼分得出谁在说；也不像频谱柱那样横向横扫。
// 常量与状态提到这里：雨的容量和升字区都要用，必须先于一切函数。
const BAR_CELLS = 48;              // 格数固定：与屏宽无关，格宽才是柔软量
const BAR_DB_FLOOR = -52;          // 低于此分贝 = 全空。静音底噪落在 -55 上下，地板得抬到
                                   // 这儿，"没声音"才真的读成零；低了会留一排矮字。
const BAR_DB_CEIL = -20;           // 高于此分贝 = 全满
const RISE_TARGET_FRAC = 0.25;     // 听侧升字浪的高度 = 屏高的这个比例（thirdgerb 定的）
let RISE_ROWS = 22;                // 一格最多长几层字（层 = 字高）；随屏高重算
const RISE_PEAK_TARGET = 0.95;     // 归一化后最强的列长到 RISE_ROWS 的几成
const RISE_ATTACK_S = 0.06;        // 涨上去的时间常数（秒）
const RISE_RELEASE_S = 0.55;       // 回落的时间常数（秒）。原来是按帧 ×0.80 —— 一帧就掉两成，
                                   // 浪头一直在跳，看起来就是"最上面那颗字在疯狂闪烁"
const RISE_ENV_ATTACK_S = 0.15;    // 列能量的时间平滑：涨
const RISE_ENV_RELEASE_S = 0.40;   // 列能量的时间平滑：落
const RISE_REF_FALL_S = 2.5;       // 归一化参考峰的回落时间常数（秒）
const RISE_REF_FLOOR = 0.22;       // 参考峰低于它就不再放大：静音不该被拉成满格
// 雨落到屏高的 55% 为止 —— 和听侧的 30% 是两个独立的数，不再由升字区反推。
const RAIN_BOTTOM = 0.55;
const BAR_FLOOR_Y = () => Math.max(0, viewH * RAIN_BOTTOM);
let barSrc = [];                   // 16 bin → 48 格，0..1
let riseHeights = [];              // 每格当前高度（0..RISE_ROWS），按时间常数平滑
let riseFilled = [];               // 每格上一帧已经长到第几层 —— 换字只换"刚长出来"的那几层
let riseEnv = [];                  // 每列能量的时间平滑值（5Hz 的帧不能直接当高度用）
let riseRef = 0;                   // 归一化参考峰：让"浪的平均高度"钉在屏高的一定比例上
let riseGlyphs = [];               // 每格每层的字（换字只换这里）
let userFeed = { role: 'user', rms_db: -80, peak: 0, spectrum_bins: new Array(16).fill(-96), waveform: new Array(128).fill(0) };
let userAt = 0;   // 人那一侧最后一帧的时刻，独立于 ghost 侧
let ghostAt = 0;  // ghost 侧最后一帧的时刻。断线判定必须按角色，不能共用 feedAt ——
                  // 人说话时 user 帧一直在到，feedAt 就被不停刷新，雨会以为
                  // ghost 还活着，继续按最后一帧的强度往下掉（18:14 实测）。
const GATE = -45;
// 字符集：数字（最低）→ 小写 → 大写 → 希腊（最高）。映射按分贝从低到高走一遍，
// 所以常见语音电平应该落在字母段。换字符集只动这一处。
const CHARSET = (() => {
  const parts = [];
  parts.push('0123456789');
  for (let c = 0x61; c <= 0x7A; c++) parts.push(String.fromCharCode(c));     // a-z
  for (let c = 0x41; c <= 0x5A; c++) parts.push(String.fromCharCode(c));     // A-Z
  for (let c = 0x3B1; c <= 0x3C9; c++) parts.push(String.fromCharCode(c));   // α-ω
  for (let c = 0x391; c <= 0x3A9; c++) parts.push(String.fromCharCode(c));   // Α-Ω
  return parts.join('');
})();
const GLYPH_PX = 12;                    // 字形大小 —— 越小字越细
/** 一张字色图集：整张表只换漆，字与字形不动 —— 换色不重排，只重上一次色。 */
function glyphAtlas(fill) {
  const cv = document.createElement('canvas');
  cv.width = CHARSET.length * GW; cv.height = GH;
  const cx = cv.getContext('2d');
  cx.font = `bold ${GLYPH_PX}px ui-monospace, "PingFang SC", monospace`;
  cx.textAlign = 'center'; cx.textBaseline = 'middle';
  cx.fillStyle = fill;
  for (let i = 0; i < CHARSET.length; i++) cx.fillText(CHARSET[i], i * GW + GW / 2, GH / 2);
  return cv;
}

// 两套漆：空桌上它是 Matrix 的绿（雨头白亮、尾绿）；桌上有住户时换成他那一身蓝紫，
// 并整体压暗一档 —— 有人站在那儿，背景就不该跟他抢注意力，但也不能消失：
// 它是这块屏的呼吸，安静的时候还得看得见。两套图集同形不同色，切换只是换引用。
// 主题一换就得重新上漆：图集是画好的位图，改不了颜色，只能重画。
let atlas = null;
let headAtlas = null;
let rainDim = 1;
function rebuildRainAtlas() {
  atlas = glyphAtlas(cssVar('--rain-tail', '#7c6fc8'));
  headAtlas = glyphAtlas(cssVar('--rain-head', '#e7e2ff'));
}
rebuildRainAtlas();
/** 背景的亮度闸：住户在场时整片压暗，其余不变。 */
function rainAlpha(a) { return Math.min(1, a * rainDim); }
/** 换漆：只在"桌上站着人、而且看的就是桌面"时走蓝紫，缩进侧栏那段交给舞台。 */
function applyRainTint() {
  const body = document.body.classList;
  const occupied = body.contains('presence-on') && !body.contains('compact');
  // 只有一套漆（住户身上那身蓝紫），两种音量：他站在桌面上时压暗一档，
  // 桌空着时亮一点。整块屏不再有第二种颜色 —— 绿只留在项目里，不留在画面上。
  rainDim = parseFloat(
    cssVar(occupied ? '--rain-dim-resident' : '--rain-dim-empty', '0.62')) || 0.62;
}

// 横向格数：60 是**上限**，不是定值。字形宽 GW 固定 16px，而格距 = 屏宽 / 格数 ——
// 屏一窄，60 列的格距就小于字形宽，相邻列的字互相压住，看起来就是"挤在一起"。
// 所以格数跟着屏宽走：先保证格距放得下一个字（×1.2 留缝），再封顶到 60。
// 宽屏仍是 60 列；窄屏少几列，但字不重叠，照样均匀铺满整宽。
const RAIN_COLS_MAX = 60;
let RAIN_COLS = RAIN_COLS_MAX;
let pitch = 0;
let cols = [];
function initRainCols() {
  RAIN_COLS = Math.max(12, Math.min(RAIN_COLS_MAX, Math.floor(viewW / (GW * 1.2))));
  pitch = viewW / RAIN_COLS;
  cols = Array.from({ length: RAIN_COLS }, (_, i) => ({
    x: i * pitch + (pitch - GW) / 2,
    parts: [],                                   // 这一列自己的字符：{ g, y }，最老的在前
    e: 0,                                        // 这一列此刻的能量（平滑后）
    nextAt: 0,                                   // 下一次落字的时刻
    jitter: 0.75 + Math.random() * 0.5,          // 每列自己的快慢，避免相邻列同步
  }));
}
initRainCols();

