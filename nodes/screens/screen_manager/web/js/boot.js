// web/js/boot.js — boot — start everything after every module has loaded


// 首次同步放在这里，不放在定义处：syncViewport 会读 MOSS_SCALE 等 const，
// 在它们初始化之前调用会撞上暂时性死区（TDZ）。此刻所有 const 已就位。
syncViewport();
connect();
// 帧调度器（core.js）按需唤醒：这里只点第一把火，之后由事件与各 step 的返回值续帧.
requestFrame();

// 标签页回来时接着画（hidden 时调度器停下，不空转）.
document.addEventListener('visibilitychange', () => {
  if (document.hidden) {
    if (typeof pausePoolIdle === 'function') pausePoolIdle(true);   // 后台：合成器动画也停
    return;
  }
  if (typeof pausePoolIdle === 'function') pausePoolIdle(false);
  if (typeof lastB !== 'undefined') lastB = performance.now();
  if (typeof lastT !== 'undefined') lastT = performance.now();
  requestFrame();
});

// 视口变化的监听也放在这里：ResizeObserver 的第一个回调可能在后面的模块解析完
// 之前就触发 —— 那时 fitMossText / initRainCols 还没定义，syncViewport 会抛
// ReferenceError（页面会在加载期挂上 page-error）。此刻所有模块已就位。
addEventListener('resize', syncViewport);
if (window.visualViewport) {
  // visualViewport 的 resize 比 window 的更贴近"看得见的那块变了"——
  // 分屏、缩放常常只动它，不动 window 的 resize。
  window.visualViewport.addEventListener('resize', syncViewport);
  window.visualViewport.addEventListener('scroll', syncViewport);
}
if (typeof ResizeObserver !== 'undefined') {
  new ResizeObserver(syncViewport).observe(document.documentElement);
}
