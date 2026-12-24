// web/js/theme.js — theme — CSS-variable themes; canvas reads colours back from :root

// ===== 主题 =====
// 屏的颜色是一份 json（themes/<name>.json）里的一组 CSS 变量。这里只负责把变量
// 贴到 :root 上，然后让 canvas 那几处（字符雨、圆盘）重新取一次色 —— canvas 不认
// CSS 变量，它只能被读出来再喂进去。
let themeName = '';
// 一套主题管的是**这一屏长什么样**，不只是几串颜色：原味那套里桌上是空的，
// 没有住户。所以主题除了 vars，还可以带 presence:false —— 场景的构成也归它。
let themePresence = true;
function cssVar(name, fallback) {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback || '';
}
// Python 那边递过来的是"这是谁的颜色"，不是某一串十六进制：写死颜色的话，
// 主题一换，那一行字就永远停在旧主题上（今晚就为这个白找了两轮）。
const COLOR_TOKENS = { tool: '--accent-2', ghost: '--danmaku', accent: '--accent' };
function resolveColor(c) {
  const token = COLOR_TOKENS[c];
  return token ? cssVar(token, c) : c;
}
async function applyTheme(name) {
  if (!name || name === themeName) return;
  try {
    const r = await fetch('/themes/' + encodeURIComponent(name) + '.json', { cache: 'no-store' });
    if (!r.ok) return;
    const theme = await r.json();
    const root = document.documentElement;
    for (const [k, v] of Object.entries(theme.vars || {})) root.style.setProperty(k, String(v));
    themeName = name;
    themePresence = theme.presence !== false;
    rebuildRainAtlas();     // canvas 的两张字色图集要按新主题重上一次漆
    applyRainTint();
    layoutPresence();       // 住户在不在也是这一套的一部分，位置要跟着重算
  } catch (e) { /* 主题取不到就用页面里那份默认值，屏不该因此变黑 */ }
}

