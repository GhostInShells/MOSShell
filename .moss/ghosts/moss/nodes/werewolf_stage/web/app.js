const $ = (id) => document.getElementById(id);

const els = {
  seats: $("seats"),
  log: $("log"),
  phaseChip: $("phase-chip"),
  phaseIcon: $("phase-icon"),
  phaseTitle: $("phase-title"),
  phaseSub: $("phase-sub"),
  centerPulse: $("center-pulse"),
  brandMeta: $("brand-meta"),
  start: $("start-btn"),
  demo: $("demo-input"),
  pause: $("pause-btn"),
  step: $("step-btn"),
  stop: $("stop-btn"),
  seed: $("seed-input"),
  stats: $("stats"),
  live: $("live-dot"),
  tFoot: $("t-foot"),
  voiceToggle: $("voice-toggle"),
  godToggle: $("god-toggle"),
  settings: $("settings-btn"),
  drawer: $("drawer"),
  mask: $("drawer-mask"),
  drawerClose: $("drawer-close"),
  voiceStatus: $("voice-status"),
  voiceRows: $("voice-rows"),
  eventToggles: $("event-toggles"),
  voiceSave: $("voice-save"),
  drawerNote: $("drawer-note"),
};

let state = null;
let socket = null;
let reconnectTimer = null;
let drawerOpen = false;

const seatEls = new Map();
const ROLE_LABEL = { "狼人": "狼", "预言家": "预", "女巫": "女", "猎人": "猎", "村民": "民" };

// ---------- socket ----------

function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  socket = new WebSocket(`${proto}://${location.host}/ws`);
  socket.onmessage = (event) => {
    let frame;
    try { frame = JSON.parse(event.data); } catch { return; }
    if (frame.type === "state") {
      state = frame.state;
      render();
    } else if (frame.type === "notice" && frame.text) {
      els.tFoot.textContent = frame.text;
    }
  };
  socket.onclose = () => {
    els.live.classList.remove("on");
    clearTimeout(reconnectTimer);
    reconnectTimer = setTimeout(connect, 1500);
  };
  socket.onopen = () => {
    els.tFoot.textContent = "已连接";
  };
}

function send(frame) {
  if (!socket || socket.readyState !== WebSocket.OPEN) return;
  socket.send(JSON.stringify(frame));
}

// ---------- render ----------

function personas() {
  return (state && state.personas) || [];
}

function game() {
  return (state && state.game) || null;
}

function playerMap() {
  const map = new Map();
  const g = game();
  for (const p of personas()) map.set(p.seat, { ...p, alive: true, turns: 0 });
  if (g) for (const p of g.players) map.set(p.seat, { ...map.get(p.seat), ...p });
  return map;
}

function ensureSeats() {
  const map = playerMap();
  if (!seatEls.size) {
    for (const [seat, persona] of [...map.entries()].sort((a, b) => a[0] - b[0])) {
      const el = document.createElement("div");
      el.className = "seat";
      el.dataset.seat = String(seat);
      el.style.setProperty("--c", persona.color);
      const angle = ((-90 + (seat - 1) * (360 / Math.max(9, map.size))) * Math.PI) / 180;
      const radius = 44;
      el.style.left = `${50 + radius * Math.cos(angle)}%`;
      el.style.top = `${50 + radius * Math.sin(angle)}%`;
      el.innerHTML = `
        <div class="seat-top">
          <div class="avatar"></div>
          <div>
            <div class="seat-name"><span class="seat-num">${seat}</span> <span class="nm"></span></div>
            <div class="seat-tag"></div>
          </div>
          <div class="thinking">思考中</div>
        </div>
        <div class="seat-bottom">
          <span class="badge role"></span>
          <span class="badge vote"></span>
          <span class="badge state">在座</span>
        </div>`;
      el.querySelector(".avatar").textContent = persona.glyph;
      el.querySelector(".nm").textContent = persona.name;
      el.querySelector(".seat-tag").textContent = persona.description;
      els.seats.appendChild(el);
      seatEls.set(seat, el);
    }
  }
}

function votesThisRound() {
  const votes = new Map();
  const g = game();
  if (!g) return votes;
  for (const e of g.events) {
    if (e.kind === "night.start" || e.kind === "day.start" || e.kind === "game.start") votes.clear();
    if (e.kind === "vote") votes.set(e.seat, e.target);
  }
  return votes;
}

function render() {
  if (!state) return;
  ensureSeats();
  const g = game();
  const voice = state.voice;
  const map = playerMap();
  const votes = votesThisRound();
  const paused = Boolean(g && g.paused);
  const running = Boolean(g && g.status === "running");

  // seats
  for (const [seat, el] of seatEls) {
    const p = map.get(seat) || {};
    el.classList.toggle("dead", Boolean(g) && p.alive === false);
    el.classList.toggle("speaking", Boolean(g) && g.speaker === seat && running);
    el.classList.toggle("paused", paused && g.speaker === seat);
    const role = el.querySelector(".badge.role");
    if (g && state.reveal && p.role) {
      role.textContent = ROLE_LABEL[p.role] || p.role;
      role.classList.toggle("wolf", p.role === "狼人");
      role.style.display = "inline-flex";
    } else {
      role.style.display = "none";
    }
    const vote = el.querySelector(".badge.vote");
    if (votes.has(seat)) {
      vote.textContent = `→ ${votes.get(seat)}`;
      vote.style.display = "inline-flex";
    } else {
      vote.style.display = "none";
    }
    const thinking = el.querySelector(".thinking");
    const speakingNow = Boolean(state.voice && state.voice.current_seat === seat && state.voice.current);
    thinking.textContent = paused ? "暂停" : speakingNow ? "说话中" : "思考中";
    const st = el.querySelector(".badge.state");
    if (g && p.alive === false) {
      st.textContent = "出局";
      st.classList.add("out");
    } else {
      st.textContent = g ? "在座" : "待开局";
      st.classList.remove("out");
    }
  }
  document.body.classList.toggle("god", Boolean(state.reveal));

  // phase
  const phase = phaseText(g);
  els.phaseChip.textContent = phase.chip;
  els.phaseChip.className = "phase-chip" + (g ? (paused ? " paused" : running ? " live" : " over") : "");
  els.phaseTitle.textContent = phase.title;
  els.phaseSub.textContent = phase.sub;
  els.phaseIcon.textContent = phase.icon;
  els.centerPulse.classList.toggle("active", running && !paused);
  els.brandMeta.textContent = g ? `seed ${g.seed}` : "seed —";

  // transcript
  renderLog(g);

  // controls
  els.start.disabled = running;
  els.pause.disabled = !running;
  els.pause.textContent = paused ? "继续" : "暂停";
  els.step.disabled = !(paused && running);
  els.stop.disabled = !running;
  els.stats.textContent = g
    ? `${g.stats.turns} 回合 · ${g.stats.fallbacks} fallback · ${g.stats.elapsed}s` +
      (g.behind ? ` · 缓冲 ${g.behind}` : "")
    : "尚未开局";

  // voice / god
  els.voiceToggle.classList.toggle("on", Boolean(voice.enabled) && voice.available);
  els.voiceToggle.disabled = !voice.available;
  els.voiceToggle.title = voice.available
    ? (voice.enabled ? "语音：开" : "语音：关")
    : `语音不可用：${voice.reason || "未知原因"}`;
  els.godToggle.classList.toggle("on", Boolean(state.reveal));

  // live dot
  els.live.classList.toggle("on", running && !paused);

  if (drawerOpen) renderDrawer();
}

function phaseText(g) {
  if (!g) {
    return { chip: "等待开局", title: "等待开局", sub: "九人局 · 3 狼 / 1 预言家 / 1 女巫 / 1 猎人 / 3 村民", icon: "☾" };
  }
  if (g.status === "done") {
    const winner = { wolves: "狼人胜利", villagers: "好人胜利", draw: "平局" }[g.winner] || "结束";
    return { chip: `结束 · ${winner}`, title: winner, sub: `seed ${g.seed} · ${g.stats.turns} 回合`, icon: "◈" };
  }
  if (g.status === "stopped") return { chip: "已停止", title: "已停止", sub: `seed ${g.seed}`, icon: "■" };
  if (g.status === "error") return { chip: "出错", title: "对局出错", sub: "看发言记录", icon: "!" };
  if (g.paused) {
    return { chip: `已暂停 · 第 ${g.day} 天`, title: "已暂停", sub: "点「继续」或「单步」", icon: "❚❚" };
  }
  if (g.phase === "night") return { chip: `第 ${g.day + 1} 夜`, title: `第 ${g.day + 1} 夜`, sub: "天黑请闭眼", icon: "☾" };
  if (g.phase === "vote") return { chip: `第 ${g.day} 天 · 投票`, title: "投票", sub: `第 ${g.day} 天`, icon: "▣" };
  if (g.phase === "day") return { chip: `第 ${g.day} 天 · 发言`, title: `第 ${g.day} 天`, sub: "依次发言", icon: "☀" };
  return { chip: "准备中", title: "准备中", sub: `seed ${g.seed}`, icon: "…" };
}

function renderLog(g) {
  const body = els.log;
  const nearBottom = body.scrollHeight - body.scrollTop - body.clientHeight < 90;
  body.innerHTML = "";
  if (!g || !g.events.length) {
    const hint = document.createElement("div");
    hint.className = "line banner";
    hint.textContent = g ? "" : "还没有对局。按「开始」开一桌。";
    body.appendChild(hint);
    return;
  }
  for (const e of g.events) {
    const node = renderEvent(e);
    if (node) body.appendChild(node);
  }
  if (nearBottom) body.scrollTop = body.scrollHeight;
}

function renderEvent(e) {
  const div = document.createElement("div");
  if (e.kind === "night.start" || e.kind === "day.start") {
    div.className = "day-divider";
    div.textContent = e.kind === "night.start" ? `第 ${(e.text.match(/\d+/) || [""])[0]} 夜` : `第 ${(e.text.match(/\d+/) || [""])[0]} 天`;
    return div;
  }
  if (e.kind === "speech") {
    div.className = "line speech";
    const persona = personas().find((p) => p.seat === e.seat) || {};
    div.style.setProperty("--c", persona.color || "#7ef0c0");
    const chip = document.createElement("div");
    chip.className = "chip";
    chip.textContent = String(e.seat);
    const wrap = document.createElement("div");
    const who = document.createElement("div");
    who.className = "who";
    who.textContent = persona.name || `${e.seat} 号`;
    const nm = document.createElement("span");
    nm.className = "nm";
    nm.textContent = persona.description || "";
    who.appendChild(nm);
    const say = document.createElement("div");
    say.className = "say";
    say.textContent = e.text;
    wrap.append(who, say);
    div.append(chip, wrap);
    return div;
  }
  if (e.kind === "vote") {
    div.className = "line vote";
    div.textContent = e.text;
    return div;
  }
  if (e.kind === "night.action") {
    div.className = "line secret";
    div.textContent = `（夜）${e.text}`;
    return div;
  }
  if (e.kind === "game.start") {
    div.className = "line banner";
    div.textContent = e.text;
    return div;
  }
  if (e.kind === "game.end") {
    div.className = "line banner";
    div.textContent = e.text;
    return div;
  }
  if (e.kind === "game.error") {
    div.className = "line system error";
    div.textContent = e.text;
    return div;
  }
  div.className = "line system";
  div.textContent = e.text || "";
  return div;
}

// ---------- drawer ----------

function openDrawer() {
  drawerOpen = true;
  els.drawer.classList.add("open");
  els.mask.classList.add("open");
  renderDrawer(true);
}

function closeDrawer() {
  drawerOpen = false;
  els.drawer.classList.remove("open");
  els.mask.classList.remove("open");
}

function renderDrawer(force = false) {
  if (!state) return;
  const voice = state.voice;
  els.voiceStatus.innerHTML = voice.available
    ? "TTS 已就绪。每个座位一个音色；试听会立刻排队播放。"
    : `<span class="bad">语音不可用：</span>${voice.reason || "未知原因"}（对局仍可正常进行）`;
  if (!force && els.voiceRows.dataset.built === "1") return;

  const speakers = voice.speakers || [];
  const config = voice.config || {};
  els.voiceRows.innerHTML = "";

  const rows = [
    { key: "narrator", seat: null, name: "旁白", note: "", color: "#8b949e", current: config.narrator?.speaker },
    ...personas().map((p) => ({
      key: `seat-${p.seat}`, seat: p.seat, name: `${p.name}`, note: p.voice_note || "", color: p.color,
      current: config.seats?.[String(p.seat)]?.speaker,
    })),
  ];

  for (const row of rows) {
    const el = document.createElement("div");
    el.className = "voice-row";
    const dot = document.createElement("div");
    dot.className = "dot";
    dot.style.setProperty("--c", row.color);
    dot.textContent = row.seat ? String(row.seat) : "旁";
    const name = document.createElement("div");
    name.className = "vname";
    name.textContent = row.note ? `${row.name} · ${row.note}` : row.name;
    const select = document.createElement("select");
    select.dataset.key = row.key;
    for (const sp of speakers) {
      const opt = document.createElement("option");
      opt.value = sp.name;
      opt.textContent = sp.name;
      if (sp.name === row.current) opt.selected = true;
      select.appendChild(opt);
    }
    select.addEventListener("change", () => { els.voiceSave.disabled = false; });
    const preview = document.createElement("button");
    preview.className = "audition";
    preview.textContent = "试听";
    preview.addEventListener("click", () => {
      send({ type: "audition", seat: row.seat });
      els.drawerNote.textContent = "试听已排队";
    });
    el.append(dot, name, select, preview);
    els.voiceRows.appendChild(el);
  }

  els.eventToggles.innerHTML = "";
  const events = config.events || {};
  const labels = { speech: "发言", night: "夜晚", vote: "投票", system: "系统" };
  for (const [key, label] of Object.entries(labels)) {
    const wrap = document.createElement("label");
    const input = document.createElement("input");
    input.type = "checkbox";
    input.dataset.event = key;
    input.checked = Boolean(events[key]);
    input.addEventListener("change", () => { els.voiceSave.disabled = false; });
    wrap.append(input, document.createTextNode(label));
    els.eventToggles.appendChild(wrap);
  }
  els.voiceRows.dataset.built = "1";
  els.voiceSave.disabled = false;
}

function saveVoice() {
  const seats = {};
  const narrator = {};
  for (const select of els.voiceRows.querySelectorAll("select")) {
    const key = select.dataset.key;
    if (key === "narrator") narrator.speaker = select.value;
    else seats[key.replace("seat-", "")] = { speaker: select.value };
  }
  const events = {};
  for (const input of els.eventToggles.querySelectorAll("input")) {
    events[input.dataset.event] = input.checked;
  }
  send({ type: "voice_config", config: { seats, narrator, events } });
  els.drawerNote.textContent = "已保存";
}

// ---------- wiring ----------

els.start.addEventListener("click", () => {
  const seed = Number(els.seed.value) || 0;
  send({ type: "start", seed, demo: els.demo.checked });
});
els.pause.addEventListener("click", () => {
  send({ type: state.game?.paused ? "resume" : "pause" });
});
els.step.addEventListener("click", () => send({ type: "step" }));
els.stop.addEventListener("click", () => send({ type: "stop" }));
els.voiceToggle.addEventListener("click", () => send({ type: "voice", enabled: !(state?.voice?.enabled) }));
els.godToggle.addEventListener("click", () => send({ type: "reveal", on: !state?.reveal }));
els.settings.addEventListener("click", openDrawer);
els.drawerClose.addEventListener("click", closeDrawer);
els.mask.addEventListener("click", closeDrawer);
els.voiceSave.addEventListener("click", saveVoice);

connect();
