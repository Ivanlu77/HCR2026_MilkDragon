// Debug > Voice: test the wake word and the sound direction on their own.
// The live wake score against the threshold, where the voice is coming
// from, and every wake word heard with its score and direction. In test
// mode the voice node only reports a wake word: no task, no turn.
import {$, T, draw, esc, notice, post} from './core.js';

const SPAN = 10;            // seconds of score history in the graph
// The wake words with a threshold each (the voice node's threshold_<key>).
const WORDS = [['nailong', () => T('Hey Nailong', '奶龙')], ['milk_dragon', () => 'Milk Dragon']];
const POLL_MS = 200;
let timer = 0, busy = false, polled = false, seq = 0, reply = null, history = [], lastWake = 0, flashUntil = 0;

export function build(id) {
  $(id).innerHTML = `
    <div class="card-head"><h2>${T('Wake word and direction test', '唤醒词与方位测试')}</h2>
      <span class="fine">${T('Test mode', '测试模式')}</span>
      <button class="toggle" id="vt-test" role="switch" aria-checked="false"
        aria-label="${T('Test mode: only report wake words', '测试模式：只报告唤醒词')}"></button></div>
    <p class="fine" id="vt-mode"></p>
    <div class="line off" id="vt-line"><span class="dot"></span><span></span></div>
    <div class="vt-grid">
      <div>
        <h3>${T('Wake score', '唤醒分数')}</h3>
        ${WORDS.map(([k, name]) => `<div class="vt-word vt-${k}">
          <div class="vt-score"><span class="vt-name"><i></i>${esc(name())}</span><b id="vt-num-${k}">—</b></div>
          <div class="vt-bar" aria-hidden="true"><i id="vt-fill-${k}"></i><s id="vt-peak-${k}"></s><u id="vt-thr-${k}"></u></div>
          <label class="vt-slider"><span>${T('Threshold', '阈值')} <b id="vt-thr-val-${k}"></b></span>
            <input type="range" id="vt-thr-in-${k}" min="0.05" max="0.95" step="0.01"></label></div>`).join('')}
        <div class="btn-row vt-apply"><button class="btn primary" id="vt-apply">${T('Apply to the whole robot', '应用到整个流程')}</button></div>
        <p class="fine" id="vt-saved"></p>
        <svg class="vt-graph" id="vt-graph" viewBox="0 0 300 90" preserveAspectRatio="none" role="img"
          aria-label="${T('Wake scores over the last 10 seconds', '最近 10 秒的唤醒分数')}"></svg>
        <p class="fine">${T('Each wake word counts when its score reaches its own threshold. Lower: easier to wake, more false wakes.', '每个唤醒词的分数达到它自己的阈值就算唤醒。调低更容易唤醒，也更容易误唤醒。')}</p>
      </div>
      <div>
        <h3>${T('Direction of the voice', '声源方位')}</h3>
        <svg class="vt-dial" id="vt-dial" viewBox="-110 -110 220 220" role="img"
          aria-label="${T('Direction of the voice, robot front up', '声源方位，机器人前方朝上')}"></svg>
        <dl class="kv" id="vt-dir"></dl>
        <label class="vt-slider"><span>${T('Min. confidence to turn', '转向所需最低置信度')} <b id="vt-conf-val"></b></span>
          <input type="range" id="vt-conf-in" min="0" max="1" step="0.05"></label>
      </div>
    </div>
    <div class="card-head vt-heard-head"><h3>${T('Wake words heard', '听到的唤醒词')}</h3>
      <button class="btn small" id="vt-clear">${T('Clear', '清空')}</button></div>
    <div id="vt-heard"></div>`;
  $('vt-test').addEventListener('click', async e => {
    const on = !(reply && reply.live && reply.live.test);
    e.currentTarget.disabled = true;
    const r = await post('/api/voice_test', {test: on});
    e.currentTarget.disabled = false;
    if (!r.ok) notice(r.error === 'VOICE_NODE_UNAVAILABLE' ? T('The voice node is not running', '语音节点没在运行') : r.error, true);
    else notice(on ? T('Test mode on: wake words start nothing', '测试模式已开：唤醒词不会启动任何任务') : T('Test mode off: wake words go to the Task Manager again', '测试模式已关：唤醒词重新交给任务管理器'));
    poll();
  });
  for (const [input, key, shown] of [...WORDS.map(([k]) => [`vt-thr-in-${k}`, `threshold_${k}`, `vt-thr-val-${k}`]),
                                     ['vt-conf-in', 'min_confidence', 'vt-conf-val']]) {
    $(input).addEventListener('input', e => { $(shown).textContent = Number(e.target.value).toFixed(2); });
    $(input).addEventListener('change', async e => {
      const r = await post('/api/voice_test', {[key]: Number(e.target.value)});
      if (!r.ok) notice(r.error === 'VOICE_NODE_UNAVAILABLE' ? T('The voice node is not running', '语音节点没在运行') : r.error, true);
      poll();
    });
  }
  $('vt-apply').addEventListener('click', async e => {
    const apply = Object.fromEntries(WORDS.map(([k]) => [k, Number($(`vt-thr-in-${k}`).value)]));
    e.currentTarget.disabled = true;
    const r = await post('/api/voice_test', {apply});
    e.currentTarget.disabled = false;
    if (!r.ok) notice(r.error === 'VOICE_NODE_UNAVAILABLE' ? T('The voice node is not running', '语音节点没在运行') : r.error, true);
    else notice(T('Applied: the robot uses these thresholds now and after a restart', '已应用：整个流程现在就用这组阈值，重启后也用'));
    poll();
  });
  $('vt-clear').addEventListener('click', async () => { await post('/api/voice_test', {clear: true}); poll(); });
  for (const k of ['vt-line', 'vt-dir', 'vt-heard', 'vt-mode']) draw(k, '');
  reply = null; history = []; seq = 0; polled = false;
  render();
}

export function start() { stop(); timer = setInterval(poll, POLL_MS); poll(); }
export function stop() { clearInterval(timer); timer = 0; }

async function poll() {
  if (busy) return;
  busy = true;
  try {
    const r = await (await fetch(`/api/voice_test?after=${seq}`)).json();
    if (r.seq < seq) history = [];       // the console restarted
    const now = performance.now() / 1000;
    for (const [, ago, score, each] of r.scores) history.push([now - ago, score, each || {}]);
    history = history.filter(([t]) => now - t <= SPAN);
    seq = r.seq;
    const newest = r.heard.length ? r.heard[0].time : 0;
    if (lastWake && newest > lastWake) flashUntil = now + 1.5;
    lastWake = newest || lastWake;
    reply = r;
  } catch (e) { reply = null; }
  busy = false; polled = true;
  if ($(`vt-num-${WORDS[0][0]}`)) render();
}

const fmt = (v, d = 2) => v == null ? '—' : Number(v).toFixed(d);
const signed = v => v == null ? '—' : `${v >= 0 ? '+' : ''}${Number(v).toFixed(0)}°`;
// Robot front up, positive yaw to the left (anticlockwise, as ROS).
const at = (deg, r) => { const a = deg * Math.PI / 180; return [(-Math.sin(a) * r).toFixed(1), (-Math.cos(a) * r).toFixed(1)]; };

function render() {
  const live = reply && reply.live;
  const now = performance.now() / 1000;
  const stale = !live || live.age_s > 2;
  const fresh = live && !stale && live.running && !live.paused && live.score_age_s != null && live.score_age_s < 2;   // the audio comes in bursts

  const t = $('vt-test');
  t.classList.toggle('on', !!(live && live.test)); t.setAttribute('aria-checked', String(!!(live && live.test)));
  t.disabled = !live || stale;
  draw('vt-mode', live && live.test
    ? T('On: a wake word is only shown here. The Task Manager is not told, the base does not turn and nothing is recorded.', '已开：唤醒词只在这里显示，不通知任务管理器，底盘不转，也不录指令。')
    : T('Off: wake words work as usual (turn, beep, listen for a command). Turn it on to test without starting anything.', '已关：唤醒词照常工作（转向、提示音、听指令）。打开后可以只测试、不启动任何东西。'));

  let tone = 'ok', text = T('Listening: say the wake word', '正在听：请说唤醒词');
  if (!reply && !polled) [tone, text] = ['off', T('Connecting…', '连接中…')];
  else if (!reply) [tone, text] = ['error', T('The console backend does not answer', '控制台后端没有响应')];
  else if (!reply.running && stale) [tone, text] = ['error', T('The voice node is not running: start with voice:=true', '语音节点没在运行：用 voice:=true 启动')];
  else if (stale) [tone, text] = ['warn', T('No live data from the voice node (it may be an older version: restart the program)', '语音节点没有发实时数据（可能是旧版本：重启程序）')];
  else if (!live.running) [tone, text] = ['warn', T('The voice node is loading its models…', '语音节点正在加载模型…')];
  else if (live.paused) [tone, text] = ['warn', T('Voice is off while the base is navigating', '底盘导航时语音关闭')];
  else if (!fresh) [tone, text] = ['warn', T('No audio reaching the wake word model (answering a wake word, or the microphone stopped)', '唤醒模型没有收到音频（正在应答唤醒，或麦克风停了）')];
  if (now < flashUntil && reply && reply.heard.length) {
    const h = reply.heard[0];
    [tone, text] = ['ok', T(`Heard "${h.word}"`, `听到 “${h.word}”`) + (h.yaw_deg == null ? T(' · no direction', ' · 无方位') : ` · ${signed(h.yaw_deg)}`)];
  }
  $('vt-line').className = `line ${tone}${now < flashUntil ? ' vt-flash' : ''}`;
  draw('vt-line', `<span class="dot ${tone}"></span><span>${esc(text)}</span>`);

  // ---- score: one bar, slider and graph line per wake word
  const thrOf = k => live ? ((live.thresholds || {})[k] ?? live.threshold) : 0.5;
  const scoreOf = k => fresh ? ((live.scores || {})[k] ?? 0) : null;
  const y = s => (88 - s * 86).toFixed(1);
  const x = tt => (300 - (now - tt) / SPAN * 300).toFixed(1);
  let graph = '';
  for (const [k] of WORDS) {
    const thr = thrOf(k), score = scoreOf(k);
    const peak = history.filter(([tt]) => now - tt <= 2).reduce((m, [, , e]) => Math.max(m, e[k] || 0), 0);
    const hit = score != null && score >= thr;
    $(`vt-num-${k}`).textContent = fmt(score);
    $(`vt-num-${k}`).className = hit ? 'hit' : '';
    $(`vt-fill-${k}`).style.width = `${Math.min(100, (score || 0) * 100)}%`;
    $(`vt-fill-${k}`).className = hit ? 'hit' : '';
    $(`vt-peak-${k}`).style.left = `${Math.min(100, peak * 100)}%`;
    $(`vt-thr-${k}`).style.left = `${thr * 100}%`;
    const thrIn = $(`vt-thr-in-${k}`);
    if (live && document.activeElement !== thrIn) { thrIn.value = thr; $(`vt-thr-val-${k}`).textContent = fmt(thr); }
    thrIn.disabled = !live || stale;
    const pts = history.map(([tt, , e]) => `${x(tt)},${y(e[k] || 0)}`).join(' ');
    graph += `<g class="vt-${k}"><line class="thr" x1="0" x2="300" y1="${y(thr)}" y2="${y(thr)}"/>`
      + (pts ? `<polyline points="${pts}"/>` : '')
      + history.filter(([, , e]) => (e[k] || 0) >= thr).map(([tt, , e]) => `<circle cx="${x(tt)}" cy="${y(e[k])}" r="2.5"/>`).join('') + '</g>';
  }
  draw('vt-graph', graph);
  const saved = reply && reply.saved_thresholds;
  const list = v => WORDS.map(([k, name]) => `${name()} ${fmt(v[k])}`).join(' · ');
  const current = Object.fromEntries(WORDS.map(([k]) => [k, thrOf(k)]));
  const same = saved && live && WORDS.every(([k]) => Math.abs(current[k] - saved[k]) < 0.005);
  draw('vt-saved', !saved ? ''
    : same ? esc(T(`Applied: ${list(saved)}. The whole robot uses them, also after a restart.`, `已应用：${list(saved)}。整个流程都用这组阈值，重启后也用。`))
    : esc(T(`Not applied: the sliders work now, but a restart goes back to ${list(saved)}. Press Apply to keep them.`, `未应用：滑块的值现在就生效，但重启后会回到 ${list(saved)}。点「应用」保存。`)));
  $('vt-apply').disabled = !reply;

  // ---- direction
  const minConf = live ? live.min_confidence : 0.5;
  const yaw = fresh ? live.yaw_deg : null, conf = fresh ? live.confidence : 0;
  const recent = reply ? reply.heard.slice(0, 5) : [];
  const ticks = [0, 45, 90, 135, 180, 225, 270, 315].map(d => { const [x1, y1] = at(d, 92), [x2, y2] = at(d, 100); return `<line class="tick" x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}"/>`; }).join('');
  const labels = [[0, T('front', '前')], [90, T('left', '左') + ' +90°'], [-90, T('right', '右') + ' −90°'], [180, T('back', '后')]]
    .map(([d, l]) => { const [x, yy] = at(d, d % 180 ? 64 : 78); return `<text x="${x}" y="${yy}" dy="4">${esc(l)}</text>`; }).join('');
  const wakes = recent.filter(h => h.yaw_deg != null).map((h, i) => { const [x, yy] = at(h.yaw_deg, 100); return `<circle class="wake${i ? '' : ' last'}" cx="${x}" cy="${yy}" r="${i ? 4 : 6}"/>`; }).join('');
  let needle = '';
  if (yaw != null) {
    const [x, yy] = at(yaw, 88);
    needle = `<line class="needle${conf >= minConf ? '' : ' weak'}" x1="0" y1="0" x2="${x}" y2="${yy}" style="opacity:${(0.3 + 0.7 * conf).toFixed(2)}"/>`;
  }
  draw('vt-dial', `<circle class="ring" r="100"/><circle class="ring inner" r="60"/>${ticks}${labels}${wakes}${needle}
    <rect class="robot" x="-14" y="-16" width="28" height="32" rx="6"/><path class="nose" d="M-7,-16 L0,-27 L7,-16 Z"/>`);
  const cal = live && live.calibration;
  draw('vt-dir', `<dt>${T('Now', '当前')}</dt><dd>${yaw == null ? T('no voice', '没有声音') : `${signed(yaw)} · ${T('confidence', '置信度')} ${fmt(conf)} (${live.samples} ${T('readings', '次读数')})`}</dd>
    <dt>${T('Last wake', '上次唤醒')}</dt><dd>${recent.length ? (recent[0].yaw_deg == null ? T('no direction', '无方位') : `${signed(recent[0].yaw_deg)} · ${fmt(recent[0].confidence)}`) : '—'}</dd>
    <dt>${T('Calibration', '校准')}</dt><dd>${cal ? `${T('front at mic', '前方 = 麦克风')} ${fmt(cal.front_device_deg, 1)}°, ${T('sign', '方向')} ${cal.sign > 0 ? '+1' : '−1'}` : (live ? T('not calibrated: run direction_calibrate', '未校准：运行 direction_calibrate') : '—')}</dd>`);
  const confIn = $('vt-conf-in');
  if (live && document.activeElement !== confIn) { confIn.value = minConf; $('vt-conf-val').textContent = fmt(minConf); }
  confIn.disabled = !live || stale;

  // ---- wake words heard
  draw('vt-heard', !reply || !reply.heard.length ? `<p class="fine">${T('None yet.', '还没有。')}</p>`
    : `<div class="vt-table" role="table">` + reply.heard.map(h => {
      const result = h.test ? ['', T('test only', '仅测试')]
        : h.error === 'NOT_STARTED' ? ['warn', T('ignored: no run started', '忽略：没按开始')]
        : h.accepted === false ? ['warn', T('refused', '被拒绝') + (h.error ? ` (${h.error})` : '')]
        : h.accepted ? ['ok', h.turning ? T('turning', '转向') : T('accepted, no turn', '已接受，不转')]
        : ['error', h.error || '?'];
      const dir = h.yaw_deg == null ? T('no direction', '无方位') : `${signed(h.yaw_deg)} · ${fmt(h.confidence)}${h.turn_to_deg == null ? T(' (too unsure to turn)', '（太不确定，不转）') : ''}`;
      return `<div class="ready-row" role="row"><div>${new Date(h.time * 1000).toLocaleTimeString('zh-CN', {hour12: false})} · <b>${esc(h.word)}</b>
        <span>${h.by === 'speech' ? T('by speech-to-text', '语音转文字识别') : h.by === 'clip' ? `${T('clip check', '整段识别')} ${fmt(h.score)}` : `${T('score', '分数')} ${fmt(h.score)}`} · ${esc(dir)}</span></div>
        <b class="${result[0]}">${esc(result[1])}</b></div>`;
    }).join('') + `</div>`);
}
