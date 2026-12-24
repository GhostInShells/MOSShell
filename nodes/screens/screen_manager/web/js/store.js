// web/js/store.js — store — the server model mirrored on the page (items / arena / focus / groups)

const items = new Map();   // id -> { el, iframe, url, label, group, icon, slot }
let arena = '';            // 当前 group 名，'' = desktop
let groupNames = [];       // 全部 group（创建序）—— 侧栏读它。delta 帧也带，
                           // 否则新起的组要等下一次刷新才看得见。
let focusId = null;        // 焦点视图：被"单独看"的那一个 item（与分组无关）
let stageIds = [];         // 最近一次 state 的舞台 ids —— focus 变化时要重算可见性
let groupDescs = {};       // group 名 → 人话说明（悬停时出提示条）
let stageLayout = null;
let desktopIds = [];       // 未入组的 item id，顺序即 recency

function item(id) { return items.get(id); }
function slotEl(id) { return items.get(id)?.slot; }

// 图标用 SVG 而不是字形：字体里有没有那个字符，不该决定一个按钮长什么样。
// 方框 = 最大化，错位双框 = 还原 —— 这是窗口系统的通用语。
const ICON_MAX =
  '<svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true">'
  + '<rect x="1.5" y="1.5" width="7" height="7" rx="1" fill="none" stroke="currentColor" stroke-width="1.1"/></svg>';
const ICON_RESTORE =
  '<svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true">'
  + '<rect x="1" y="3" width="6" height="6" rx="1" fill="none" stroke="currentColor" stroke-width="1.1"/>'
  + '<path d="M3.5 3V2.2a1.2 1.2 0 0 1 1.2-1.2h3.1a1.2 1.2 0 0 1 1.2 1.2v3.1a1.2 1.2 0 0 1-1.2 1.2H7" '
  + 'fill="none" stroke="currentColor" stroke-width="1.1"/></svg>';

// ---- stage：slot 池（iframe 永不 reparent） ----
