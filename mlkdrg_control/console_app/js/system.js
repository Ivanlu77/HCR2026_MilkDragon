// System: what is plugged in and running, what corrects the heading in
// turns, the modules that can be switched from the page, and the log.
import {$, S, T, active, draw, esc, explain, forget, notice, post, store} from './core.js';
import * as tools from './tools.js';

// The log is kept here, not in the page, so that a filter can be changed
// and the Run workspace can show the latest lines.
const events = [];
const filter = {problems: false, text: ''};
let logDirty = true, envDrawn = '', odomDrawn = '';
// What corrects the wheel heading when the base turns in place.
const HEADINGS = {
  wheel: [['Wheels', '轮子'], ['The wheel encoders alone: no compass. Slips add up as heading error.', '只用轮式编码器，不用指南针。打滑会累积成朝向误差。']],
  phone: [['Phone IMU', '手机 IMU'], ['Wheels corrected by the phone compass over Wi-Fi (50–250 ms late).', '轮子 + 手机指南针（Wi-Fi，延迟 50–250 毫秒）校正。']],
  bno: [['BNO08x', 'BNO08x'], ['Wheels corrected by the BNO08x board on USB: gyro-fused, no Wi-Fi lag.', '轮子 + BNO08x 板（USB，陀螺仪融合，无 Wi-Fi 延迟）校正。']],
};
const ENV = {
  MLKDRG_MODE: [['Mode', '模式'], {task: ['Do tasks (saved map)', '做任务（用已存的地图）'], mapping: ['Build a map', '建图'], turn: ['Turn and listen only (no map)', '只转身听指令（不用地图）']}],
  MLKDRG_ARM: [['Arm', '机械臂'], {none: ['None', '不用'], remote: ['Arm Jetson', '机械臂 Jetson'], local: ['This Jetson', '本机推理'], sim: ['Simulated', '模拟']}],
};

export function addEvents(list, first) {
  if (first) events.length = 0;
  for (const e of list) {
    events.push({id: e.id, level: e.level, source: e.source, text: e.text,
      clock: new Date(e.time * 1000).toLocaleTimeString('zh-CN', {hour12: false})});
  }
  while (events.length > 400) events.shift();
  if (list.length) logDirty = true;
}
export const recentEvents = count => events.slice(-count).reverse();

export function build() {
  $('view-system').innerHTML = `
  <div class="cols">
    <div class="col">
      <div class="card">
        <h2 id="s-headline"></h2>
        <div id="s-problems"></div>
      </div>
      <div class="card">
        <h2>${T('Heading for turns', '转向用的朝向来源')}</h2>
        <p class="fine first">${T('What corrects the wheel heading when the base turns in place (turn towards the speaker, Turn on the Manual page, the last turn after Nav2). Can only be changed while the robot is idle; a compass is switched on when chosen.', '原地转向时（转向说话人、手动页的转向、导航到点后的最后一转）用什么来校正轮子的朝向。只能在机器人闲置时切换；选指南针时会自动打开它。')}</p>
        <span class="seg block" id="s-heading" role="radiogroup" aria-label="${T('Heading for turns', '转向用的朝向来源')}"></span>
        <p class="fine" id="s-heading-note"></p>
      </div>
      <div class="card">
        <h2>${T('Modules you can switch here', '可以在这里开关的模块')}</h2>
        <div id="s-switches"></div>
      </div>
      <div class="card">
        <h2>${T('Odometry', '里程计')}</h2>
        <p class="fine first">${T('Which sensors the robot works out its own movement from. Applies at once: the position filter restarts and keeps its pose, with about a second of no odometry. Change it with the robot standing still.', '机器人用哪些传感器推算自己的移动。立即生效：位置滤波器会重启并保留当前位姿，期间约一秒没有里程计。请在机器人静止时切换。')}</p>
        <div id="s-odom-now"></div>
        <div id="s-odom"></div>
        <div class="btn-row"><button class="btn primary" id="s-odom-apply">${T('Apply', '应用')}</button></div>
      </div>
      <div class="card">
        <h2>${T('Running now', '现在的运行状态')}</h2>
        <div id="s-config"></div>
        <p class="fine"><a href="/classic">${T('Open the previous console page', '打开旧版控制台页面')}</a></p>
      </div>
      <div class="card">
        <h2>${T('Launch settings', '启动配置')}</h2>
        <p class="fine first">${T('What the robot service starts with next time. Saved in ', '机器人服务下次启动时用的配置。保存在 ')}<code id="s-env-file"></code></p>
        <div id="s-env"></div>
        <div class="btn-row"><button class="btn primary" id="s-env-save">${T('Save', '保存')}</button><button class="btn" id="s-env-restart">${T('Save and restart the service', '保存并重启服务')}</button></div>
        <p class="fine">${T('Restarting takes the whole robot down for about a minute, this page included, and only works where the service is installed and may be restarted without a password. Started by hand (start.sh)? Stop it with Ctrl+C and start it again.', '重启会让整套程序（包括这个页面）停大约一分钟；只有装了服务、并且允许免密码重启时才有效。如果是手动用 start.sh 启动的，请 Ctrl+C 停掉后重新启动。')}</p>
      </div>
    </div>
    <div class="col wide">
      <div class="card">
        <div class="two">
          <div><div class="card-head"><h2>${T('Hardware', '硬件')}</h2><span class="fine" id="s-hw-sum"></span></div><div id="s-hardware"></div></div>
          <div><div class="card-head"><h2>${T('Software', '软件')}</h2><span class="fine" id="s-sw-sum"></span></div><div id="s-software"></div></div>
        </div>
      </div>
      <div class="card">
        <h2>${T('Calibration tools', '校准工具')}</h2>
        <p class="fine first">${T('Each tool is the command-line program of the same name, started here; it prints what to do and what it measured. One runs at a time. Stop ends it the way Ctrl+C does.', '每个工具就是同名的命令行程序，从这里启动；它会打印该做什么、测到了什么。一次只能运行一个。“停止”相当于 Ctrl+C。')}</p>
        <div id="s-tools"></div>
      </div>
      <div class="card">
        <div class="card-head"><h2>${T('Log', '日志')}</h2>
          <span class="seg" id="s-level" role="group"><button data-problems="0">${T('All', '全部')}</button><button data-problems="1">${T('Problems only', '只看问题')}</button></span>
          <input type="text" id="s-search" placeholder="${T('Search', '搜索')}" aria-label="${T('Search the log', '搜索日志')}">
          <button class="btn" id="s-clear">${T('Clear', '清空')}</button></div>
        <div id="s-log" class="log"></div>
      </div>
    </div>
  </div>`;
  $('s-search').value = filter.text;
  tools.mount('s-tools', ['wake_turn', 'direction', 'mouse_distance', 'mouse_rotation']);
  envDrawn = ''; odomDrawn = '';
  $('s-odom-apply').addEventListener('click', async () => {
    const field = $('s-odom').querySelector('select'); if (!field) return;
    const reply = await post('/api/odom', {mode: field.value});
    if (explain(reply)) { odomDrawn = ''; notice(reply.started_compass ? T('Odometry changed. The phone compass was switched on for it.', '里程计已切换，并为它打开了手机指南针。') : T('Odometry changed.', '里程计已切换。')); }
  });
  const saveEnv = async restart => {
    const settings = {};
    for (const field of $('s-env').querySelectorAll('[data-env]')) settings[field.dataset.env] = field.type === 'checkbox' ? String(field.checked) : field.value;
    if (restart && !confirm(T('Save and restart the robot service now?\nEverything stops, this page included, and comes back in about a minute.' + (settings.MLKDRG_HARDWARE === 'true' ? '\nIt will start with the MOTORS LIVE.' : ''),
      '保存并立刻重启机器人服务？\n所有程序（包括这个页面）都会停下，大约一分钟后恢复。' + (settings.MLKDRG_HARDWARE === 'true' ? '\n重启后电机是上电的。' : '')))) return;
    const reply = await post('/api/config', {settings, restart});
    if (explain(reply)) { envDrawn = ''; notice(restart ? T('Restarting…', '正在重启…') : T('Saved. It takes effect at the next start.', '已保存，下次启动时生效。')); }
  };
  $('s-env-save').addEventListener('click', () => saveEnv(false));
  $('s-env-restart').addEventListener('click', () => saveEnv(true));
  $('s-heading').addEventListener('click', async e => {
    const b = e.target.closest('[data-heading]'); if (!b || b.disabled || b.classList.contains('on')) return;
    for (const other of $('s-heading').children) other.disabled = true;
    if (explain(await post('/api/turn_heading', {source: b.dataset.heading}))) notice(T('Turn heading: ', '转向朝向来源：') + T(...HEADINGS[b.dataset.heading][0]));
    forget('s-heading');
  });
  $('s-switches').addEventListener('click', async e => {
    const b = e.target.closest('[data-switch]'); if (!b || b.disabled) return;
    b.disabled = true;
    explain(await post('/api/switch', {id: b.dataset.switch, on: b.dataset.on !== '1'}));
    forget('s-switches');
  });
  $('s-level').addEventListener('click', e => { const b = e.target.closest('[data-problems]'); if (b) { filter.problems = b.dataset.problems === '1'; logDirty = true; update(); } });
  $('s-search').addEventListener('input', e => { filter.text = e.target.value.trim().toLowerCase(); logDirty = true; update(); });
  $('s-clear').addEventListener('click', () => { events.length = 0; logDirty = true; update(); });
  logDirty = true;
}

const row = c => `<div class="check ${c.status}"><span class="dot ${c.status}"></span><span class="name">${esc(S(c.name))}</span>
  <span class="detail">${esc(S(c.detail))}</span>${c.hint && c.status !== 'ok' ? `<span class="hint">${esc(S(c.hint))}</span>` : ''}</div>`;

export function update() {
  const snap = store.snap;
  if (!snap) return;
  const all = snap.checks.hardware.concat(snap.checks.software);
  const bad = all.filter(c => c.status === 'error' || c.status === 'warn');
  const okCount = all.filter(c => c.status === 'ok').length;
  $('s-headline').textContent = bad.length ? T(`${okCount} ready, ${bad.length} to look at`, `${okCount} 项就绪，${bad.length} 项要看一下`) : T(`All ${okCount} running modules are ready`, `运行中的 ${okCount} 项全部就绪`);
  draw('s-problems', bad.map(c => `<div class="callout ${c.status}"><b>${esc(S(c.name))}</b><span>${esc(S(c.detail))}</span>${c.hint ? `<span>${esc(S(c.hint))}</span>` : ''}</div>`).join('')
    || `<p class="fine">${T('Nothing needs attention. Modules shown as "not started" are simply not part of this launch.', '没有需要处理的问题。显示“未启动”的模块只是这次启动没有带上。')}</p>`);
  for (const [group, sum] of [['hardware', 's-hw-sum'], ['software', 's-sw-sum']]) {
    const list = snap.checks[group];
    draw('s-' + group, list.map(row).join(''));
    $(sum).textContent = T(`${list.filter(c => c.status === 'ok').length} / ${list.length} ready`, `${list.filter(c => c.status === 'ok').length} / ${list.length} 就绪`);
  }
  const heading = snap.turn_heading || {choices: []};
  const canChange = heading.available && heading.idle;
  draw('s-heading', heading.choices.map(c => `<button data-heading="${esc(c.id)}" class="${c.id === heading.current ? 'on' : ''}" role="radio" aria-checked="${c.id === heading.current}"
      title="${esc(T(...(HEADINGS[c.id] || [[c.name, c.name], ['', '']])[1]))}" ${canChange ? '' : 'disabled'}>${esc(T(...(HEADINGS[c.id] || [[c.name, c.name]])[0]))}</button>`).join(''));
  $('s-heading-note').textContent = !heading.available ? T('The MoveTo server is not running, so nothing turns.', 'MoveTo 服务没有运行，现在不会原地转。')
    : !heading.idle ? T('Busy: change it when the task or drive has finished.', '忙碌中：等任务或行驶结束后再切换。')
    : heading.current && HEADINGS[heading.current] ? T(...HEADINGS[heading.current][1]) : '';
  draw('s-switches', (snap.switches || []).map(s => `<div class="switch-card">
    <div class="top"><b>${esc(S(s.name))}</b>
      <button class="toggle ${s.on ? 'on' : ''}" data-switch="${esc(s.id)}" data-on="${s.on ? 1 : 0}" role="switch" aria-checked="${s.on}"
        aria-label="${esc(S(s.name))}" title="${esc(S(s.locked ? s.locked_reason : s.on ? 'Switch off' : 'Switch on'))}" ${s.locked ? 'disabled' : ''}></button></div>
    <div class="line ${s.status}"><span class="dot ${s.status}"></span><span>${esc(S(s.detail))}</span></div>
    <dl class="kv">${s.info.map(([k, v]) => `<dt>${esc(S(k))}</dt><dd>${/^https?:\/\//.test(v) ? `<a href="${esc(v)}" target="_blank" rel="noopener">${esc(v)}</a>` : esc(S(v))}</dd>`).join('')}</dl>
    ${s.hint ? `<p class="fine">${esc(S(s.hint))}</p>` : ''}${s.locked ? `<p class="fine">${esc(S(s.locked_reason))}</p>` : ''}
  </div>`).join('') || `<p class="fine">${T('None.', '没有。')}</p>`);
  const safety = snap.safety || {};
  draw('s-config', `<div class="ready-row"><div>${T('Motors', '电机')}</div><b class="${snap.hardware_enabled ? 'error' : ''}">${snap.hardware_enabled ? T('live', '已上电') : T('off (dry run)', '不动（演练）')}</b></div>
    <div class="ready-row"><div>${T('Navigation', '导航')}</div><b>${snap.simulated_navigation ? T('simulated', '模拟') : T('real', '真实')}</b></div>
    <div class="ready-row"><div>${T('Start needed before the wake word', '唤醒词之前要先按“开始”')}</div><b>${snap.wake_needs_start ? T('yes', '是') : T('no', '否')}</b></div>
    <div class="ready-row"><div>${T('Safety stop node', '安全停止节点')}</div><b class="${safety.available ? 'ok' : 'warn'}">${safety.available ? T('running', '运行中') : T('not running', '没有运行')}</b></div>`);

  // ---- the odometry mode: the list is drawn once per mode, so that a
  // choice not yet applied is not lost
  const odom = snap.odom;
  if (odom) {
    const name = id => { const m = odom.modes.find(x => x.id === id); return m ? T(...m.label) : id; };
    draw('s-odom-now', !odom.available
      ? `<div class="callout warn"><span>${T('The odometry filter is not running under this launch (no odom_select node), so it cannot be changed here.', '这次启动里没有运行里程计滤波器（没有 odom_select 节点），这里无法切换。')}</span></div>`
      : `<div class="ready-row"><div>${T('In use now', '当前使用')}</div><b class="${odom.error || !odom.running ? 'error' : 'ok'}">${esc(name(odom.mode))}${odom.switching ? T(' (changing…)', '（切换中…）') : ''}</b></div>`
        + (odom.error ? `<div class="callout error"><span>${esc(odom.error)}</span></div>` : ''));
    const key = odom.mode + odom.available + document.documentElement.lang;
    if (odomDrawn !== key) {
      odomDrawn = key;
      $('s-odom').innerHTML = `<label class="field">${T('Change to', '切换为')}<select>${odom.modes.map(m =>
        `<option value="${m.id}" ${m.id === odom.mode ? 'selected' : ''}>${esc(T(...m.label))}${m.compass ? T(' (needs the phone)', '（需要手机）') : ''}</option>`).join('')}</select></label>`;
    }
    $('s-odom-apply').disabled = !odom.available || odom.switching || active();
  }

  // ---- the launch settings: drawn once, so that edits are not lost
  const config = snap.config;
  if (config) {
    $('s-env-file').textContent = config.file;
    const key = JSON.stringify(config.settings) + document.documentElement.lang;
    if (envDrawn !== key) {
      envDrawn = key;
      const set = config.settings;
      $('s-env').innerHTML = Object.keys(ENV).map(name => `<label class="field">${T(...ENV[name][0])}<select data-env="${name}">${config.choices[name].map(v =>
          `<option value="${v}" ${v === set[name] ? 'selected' : ''}>${esc(T(...(ENV[name][1][v] || [v, v])))}</option>`).join('')}</select></label>`).join('')
        + `<label class="tick-box"><input type="checkbox" data-env="MLKDRG_HARDWARE" ${set.MLKDRG_HARDWARE === 'true' ? 'checked' : ''}> ${T('Motors live (off: a dry run, nothing moves)', '电机上电（不勾：演练，什么都不动）')}</label>
          <label class="field">${T('Other launch arguments (name:=value)', '其它启动参数（name:=value）')}<input type="text" data-env="MLKDRG_ARGS" value="${esc(set.MLKDRG_ARGS)}" placeholder="console_host:=0.0.0.0 voice:=true"></label>`;
    }
    $('s-env-restart').disabled = active();
  }
  tools.update();
  for (const b of $('s-level').children) b.classList.toggle('on', (b.dataset.problems === '1') === filter.problems);
  if (!logDirty) return;
  logDirty = false;
  const log = $('s-log'), stick = log.scrollHeight - log.scrollTop - log.clientHeight < 40;
  const shown = events.filter(e => (!filter.problems || e.level === 'WARN' || e.level === 'ERROR')
    && (!filter.text || (e.source + ' ' + e.text).toLowerCase().includes(filter.text)));
  log.innerHTML = shown.map(e => `<div><span class="t">${e.clock}</span> <span class="src">${esc(e.source)}</span> <span class="${e.level}">${esc(e.text)}</span></div>`).join('')
    || `<p class="fine">${events.length ? T('No line matches.', '没有匹配的记录。') : T('Nothing logged yet.', '还没有日志。')}</p>`;
  if (stick) log.scrollTop = log.scrollHeight;
}
