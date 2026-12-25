// web/js/route.js — route — the single ws frame dispatcher

function route(f) {
  switch (f.type) {
    // The conversation itself: one line per clause, newest at the bottom.
    // The state light: one bit, drawn as an edge. Deliberately not a word.
    //
    // It is driven by *freshness*, not by a boolean: the page may connect at any
    // moment (a reload, a second window claiming the stage), and a boolean that
    // only ever arrives inside a frame leaves a reloaded page dark while the ghost
    // is in fact working. So every ghost-side event is a beat, and the light stays
    // on for GHOST_KEEP_MS after the last one — which also gets the other half for
    // free: a ghost that stopped talking and stopped acting goes dark by itself,
    // instead of glowing on a stale state nobody can retract.
    // Two producers share this frame name, and they are not the same message:
    // the ghost light (`{type:'state', thinking}`) and the layout
    // (`P.state_frame` — arena/ids/layout/desktop/groups/order). Keeping them as
    // two `case 'state'` arms was a silent bug: the first arm matched, broke, and
    // the second became dead code — so every model-side arrange updated the
    // server's pool and never reached the page, while a human click worked
    // because it comes back as `activate`. One arm, both jobs, asked by shape.
    case 'state': {
      if ('thinking' in f) {
        if (f.thinking) { ghostBeat(); setExpect(''); }
        else {
          ghostBeatAt = 0;             // an explicit idle: off now, not in K seconds
          if (typeof updateGhostIcon === 'function') updateGhostIcon();
        }
        // 屏幕顶上那条灯是给人的第一眼；站在桌面上的那一个也要有这个状态：
        // 想事情的时候挠挠头、冒个问号。同一份事实，两处表达。
        presencePost({ type: 'moss:think', on: !!f.thinking });
      }
      if ('tool' in f) setToolBubble(f.tool || '');
      if ('layout' in f || 'arena' in f) applyState(f);
      break;
    }
    case 'wait': {
      setExpect(f.expect || '');
      break;
    }
    case 'journal': applyJournal(f); if (f.inbox) applyInbox(f.inbox);
      if (f.audio) applyAudioState(f.audio);
      if (f.context) applyContext(f.context);
      break;
    case 'journal_entry': if (typeof applyJournalEntry === 'function') applyJournalEntry(f.entry); break;
    case 'inbox': applyInbox(f.entries || []); break;
    case 'context': applyContext(f); break;
    case 'user': if (typeof applyUser === 'function') applyUser(f.name || ''); break;
    case 'audio_state': applyAudioState(f.state); break;
    case 'audio_play': onAudioPlay(f); break;
    case 'audio_stop': onAudioStop(); break;
    case 'qa': {
      if (!askItems.some((a) => a.seq === f.seq)) askItems.push(f);
      applyQa(f);
      if (drawerKind === 'notes') renderDrawer();
      break;
    }
    case 'qa_clear': clearQa(); break;
    case 'stream_delta': onStreamDelta(f); break;
    case 'stream_end': onStreamEnd(f); break;
    case 'stream_reset': onStreamReset(); break;
    case 'mouth': {
      if (typeof dismissHeard === 'function') dismissHeard();
      // 说侧开口了: 转给每一个"人形"的 iframe (overlay / pip 里那一件).
      // 屏不替它们决定怎么动 —— 只递一个事实: 现在我这边有声音出来, 长度多少.
      items.forEach((it) => {
        const standing = it.slot.classList.contains('overlay')
          || it.slot.classList.contains('pip') || it.slot.classList.contains('pip-rail');
        if (!standing || !it.iframe || !it.iframe.contentWindow) return;
        try {
          it.iframe.contentWindow.postMessage(
            { type: 'moss:mouth', chars: f.chars || 0, role: f.role || 'ghost' }, '*');
        } catch (e) { /* 跨源就静默: 那不是我们的人形 */ }
      });
      // 桌面上的住户也是"人形": 说话时它同样要开口 —— 它不在 pool 里, 所以要单独递.
      const pf = document.querySelector('#presence iframe');
      if (pf && pf.contentWindow) {
        try {
          pf.contentWindow.postMessage(
            { type: 'moss:mouth', chars: f.chars || 0, role: f.role || 'ghost' }, '*');
        } catch (e) { /* 同上 */ }
      }
      break;
    }
    case 'talk': {
      const box = document.getElementById('talk');
      if (!box) break;
      // 字号是这块屏的状态, 不是某一行的属性: 收到的第一件事是把它挂到 box 上,
      // 于是已经在屏上的旧行也一起变 —— 否则改一次字号要等两句才看得全.
      if (f.size) box.style.setProperty('--talk-size', f.size + 'px');
      if (f.clear) { box.replaceChildren(); break; }
      // 只带 size 的帧到此为止: 它是"现在的字号", 不是一句话.
      if (!f.text) break;
      talkLog.push({ role: f.role || 'user', text: f.text || '', at: Date.now() / 1000 });
      if (talkLog.length > 300) talkLog.splice(0, talkLog.length - 300);
      if (drawerKind === 'talk' || drawerKind === 'notes') renderDrawer();
      if (f.log_only) break;      // 只进对话列表（比如 ghost 的话已经飞成弹幕了）
      const line = document.createElement('div');
      line.className = 'line';
      line.textContent = f.text || '';
      box.append(line);
      // New lines push the old ones up; the oldest fade out rather than vanish.
      // Two lines, not one: with a single slot the next clause yanks the sentence
      // you were still reading off the screen — "kept up to date" beat "readable",
      // and that was the wrong trade. The history beyond these two lives in the
      // DSH surface; these two are for whoever is watching the stream, and for me
      // to see how ASR parsed what was said.
      while (box.children.length > 2) box.firstElementChild.remove();
      setTimeout(() => line.classList.add('gone'), 16000);
      setTimeout(() => line.remove(), 17500);
      break;
    }
    case 'current': setMasked(false, ''); break;
    // 主题：一份 json 的变量名，页面把它贴到 :root 上，canvas 自己再取一次色。
    case 'theme': applyTheme(f.name || ''); break;
    // 服务端盯着 index.html：它一变就让我重载。页面自己那份轮询是上一版的做法，
    // 实测会静默失效（人以为没生效，其实只是旧代码还在跑）。
    case 'camera_request': {
      const el = document.getElementById('camera-prompt');
      if (el) {
        el.classList.add('on');
        clearTimeout(cameraPromptTimer);
        cameraPromptTimer = setTimeout(() => el.classList.remove('on'), 30000);
      }
      break;
    }
    case 'vision_request': {
      const el = document.getElementById('vision-prompt');
      if (el) {
        el.classList.add('on');
        clearTimeout(visionPromptTimer);
        visionPromptTimer = setTimeout(() => el.classList.remove('on'), 30000);
      }
      break;
    }
    case 'mic_partial': { onMicPartial(f); break; }
    case 'mic_final': { onMicFinal(f); break; }
    case 'mic_error': {
      setHeard('ASR 出错：' + (f.message || ''));
      break;
    }
    case 'speech_chunk': {
      if (typeof dismissHeard === 'function') dismissHeard();
      if (f.data) enqueueSpeechChunk(f.data, f.rate || 24000, f.channels || 1, f.speech_id || '');
      break;
    }
    case 'speech_end': {
      endSpeechStream(f.speech_id || '');
      break;
    }
    case 'speech_stop': {
      stopSpeech();
      break;
    }
    case 'capture': {
      const data = captureFrame();
      send({ type: 'capture_result', id: f.id, data });
      if (data) { shots.push({ data, at: Date.now() }); if (shots.length > 12) shots.shift(); flashShot(data); if (drawerKind === 'vision') renderDrawer(); }
      break;
    }
    case 'capture_camera': {
      const data = captureCameraFrame();
      send({ type: 'camera_capture_result', id: f.id, data });
      break;
    }
    case 'mute': setMuted(!!f.on); break;
    case 'reload': location.reload(); break;
    case 'mask': setMasked(true, f.reason); break;
    case 'snapshot': {
      // 全量帧：reconcile（缺建、多删）。f.items 是所有 item 的详情（含桌面），
      // 页面据此物化 iframe；桌面 item 的 iframe 隐藏，只画代理圆盘。
      // 主题也随状态来：换一个窗口连上来，它第一帧就该是这块屏的颜色。
      applyTheme(f.theme || '');
      const seen = new Set();
      f.items.forEach((it) => {
        seen.add(it.id);
        if (items.has(it.id)) {
          const cur = items.get(it.id);
          cur.label = it.label; cur.group = it.group; cur.url = it.url;
          cur.description = it.description || '';
          cur.face_line = it.face_line; cur.face_art = it.face_art;
          cur.action = it.action ?? null; cur.awaiting = it.awaiting || null;
          tileFace(it.id); itemStatus(it.id);
        } else {
          const entry = { id: it.id, url: it.url, label: it.label, group: it.group, icon: it.icon,
                          description: it.description || '',
                          face_line: it.face_line, face_art: it.face_art,
                          action: it.action ?? null, awaiting: it.awaiting || null };
          items.set(it.id, entry); makeSlot(entry);
        }
      });
      [...items.keys()].filter((id) => !seen.has(id)).forEach(destroySlot);
      applyState(f);
      if (f.inbox) applyInbox(f.inbox);
      if (f.audio) applyAudioState(f.audio);
      if (f.context) applyContext(f.context);
      break;
    }
    case 'open': {
      const it = f.item;
      if (!items.has(it.id)) {
        const entry = { id: it.id, url: it.url, label: it.label, group: it.group, icon: it.icon,
                        description: it.description || '',
                        face_line: it.face_line, face_art: it.face_art,
                        action: it.action ?? null, awaiting: it.awaiting || null };
        items.set(it.id, entry); makeSlot(entry);
      } else {
        // navigate：已存在的 item 换 url，iframe 原地重载（不 reparent）。
        const cur = items.get(it.id);
        cur.url = it.url;
        if (cur.iframe && cur.iframeLoaded) cur.iframe.src = it.url;
      }
      syncPool();
      break;
    }
    case 'close': {
      destroySlot(f.id); items.delete(f.id); syncPool(); break;
    }
    case 'activate': {
      if (f.by_model) { /* 模型切组：可在此处做 activate 动画（WD6） */ }
      applyState(f); break;
    }
    case 'focus': setFocus(f.id); break;
    case 'face': {
      const it = items.get(f.id); if (!it) break;
      it.face_line = f.face_line; it.face_art = f.face_art;
      it.action = f.action ?? null; it.awaiting = f.awaiting || null;
      tileFace(f.id); itemStatus(f.id);
      break;
    }
    case 'veil': {
      // duration<=0 = 常驻（Infinity），交给撤除命令收；有 id 才能被单独撤掉。
      const d = f.duration > 0 ? f.duration * 1000 : Infinity;
      const id = f.id;
      const w = f.width || 3;
      if (f.gesture === 'mark') veilMark(id, f.item, f.region || 'full', d, f.color, w);
      else if (f.gesture === 'box') veilBox(id, f.item, f.region || 'full', d, f.color, w);
      else if (f.gesture === 'circle') veilCircle(id, f.item, f.region || 'full', d, f.color, w);
      else if (f.gesture === 'arrow') {
        veilArrow(id, f.src, f.src_region || 'full', f.dst, f.dst_region || 'full',
                  d, f.color, w);
      } else if (f.gesture === 'danmaku') {
        ghostBeat();      // 我说的话、我做的动作 —— 都是"我还在"的证据
        if (f.content) {
          danmakuLog.push({ content: f.content, motion: f.motion || '', color: f.color || '',
                            size: f.size || 30, item: f.item || '', region: f.region || '',
                            overlap: !!f.overlap });
          if (danmakuLog.length > 100) danmakuLog.splice(0, danmakuLog.length - 100);
          if (drawerKind === 'danmaku') renderDrawer();
        }
        veilDanmaku(id, f.content || '', f.motion || '', d, f.color,
                    f.size || 30, f.lane || 0, f.item || '', f.turns || 1,
                    f.at_x, f.at_y, f.angle || 0, f.region || '', !!f.overlap);
      } else if (f.gesture === 'paint') veilPaint(id, f.script || '', f.item || '', d, f.color);
      else if (f.gesture === 'remove') removeBlock(id);
      else if (f.gesture === 'clear') veilBlocks.clear();
      break;
    }
    case 'audio': {
      // 两侧共用一条总线，谁说话谁发帧。雨只认 ghost，升字只认 user —— 所以按角色
      // 分家存，另一侧说话时不会把这一侧抹掉。
      feedAt = performance.now();          // 这一帧是什么时候到的
      if (f.sample.role === 'user') {
        userFeed = f.sample;
        userAt = feedAt;
      } else {
        ghostAt = feedAt;                  // 断线判定要按角色：见 ghostAt 的注释
        feed = f.sample;
        mossEl.classList.toggle('alive', feed.rms_db > GATE);
        // 我说的话，开口度按真实幅度走：-45dB 起，-15dB 张满。5Hz 的帧，
        // 页面自己补间；这里只报一个 0~1 的数，不替它决定怎么动。
        presencePost({
          type: 'moss:mouth',
          role: 'ghost',
          level: Math.max(0, Math.min(1, (feed.rms_db + 45) / 30)),
        });
      }
      st.textContent = `#${arena || 'desktop'} · ${f.sample.role} ${f.sample.rms_db.toFixed(0)}dB`;
      if (typeof requestFrame === 'function') requestFrame();   // 新音频帧：把 bg 唤醒
      break;
    }
    case 'notice': {
      logLine(f.text); break;
    }
  }
}

