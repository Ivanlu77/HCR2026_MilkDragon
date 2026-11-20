// Run: one task from start to finish, for the person standing next to
// the robot. What is happening, what they should do now, and the one
// button that does it.
import {$, S, STEP_TEXT, T, lacks, tableChoice, understood, active, choice, control, draw, esc, failure, manual, post, explain, startRun, stateTone, stateWords, stepRows, store, taskName, taskReadiness} from './core.js';
import {recentEvents} from './system.js';
import * as camera from './camera.js';

export function build() {
  $('view-run').innerHTML = `
  <div class="cols">
    <div class="col wide">
      <div class="card hero" id="run-hero">
        <div class="hero-text">
          <div class="kicker" id="run-kicker"></div>
          <div class="big" id="run-title"></div>
          <div class="lead" id="run-hint"></div>
          <div class="callout error" id="run-error" hidden></div>
        </div>
        <div class="hero-acts">
          <button class="btn primary xl" id="run-start"></button>
          <button class="btn primary xl" id="run-continue" hidden></button>
          <button class="btn primary xl" id="run-confirm" hidden></button>
          <button class="btn primary xl" id="run-reset" hidden></button>
          <button class="btn danger" id="run-cancel"></button>
        </div>
      </div>
      <div class="card">
        <div class="card-head"><h2>${T('This run', '这次运行')}</h2><a href="#tasks">${T('Breakpoints, start part-way', '设暂停点、从中间开始')}</a></div>
        <div class="track" id="run-steps"></div>
        <dl class="kv" id="run-voice"></dl>
      </div>
      <div class="card">
        <div class="card-head"><h2>${T('What it sees', '它看到的')}</h2><span class="fine" id="run-objects"></span></div>
        <div id="run-cam"></div>
      </div>
    </div>
    <div class="col">
      <div class="card" id="run-gaze-card" hidden>
        <div class="card-head"><h2>${T('Gaze', '视线')}</h2><a href="#system">${T('Switch', '开关')}</a></div>
        <div id="run-gaze"></div>
      </div>
      <div class="card">
        <h2>${T('The four tasks', '它会做的四件事')}</h2>
        <div id="run-ready"></div>
      </div>
      <div class="card">
        <h2>${T('Task arm', '任务机械臂')}</h2>
        <button class="btn" id="run-arm-mode" aria-pressed="false"></button>
        <p class="fine" id="run-arm-hint"></p>
      </div>
      <div class="card">
        <h2>${T('Safety', '安全状态')}</h2>
        <div id="run-safety"></div>
        <p class="fine">${T('While it moves, saying "stop" also stops it, with no wake word. The buttons on this page do not replace a power cut-off within reach.', '运动中说 “stop” 也会停，不需要唤醒词。屏幕上的按钮不能代替手边的断电开关。')}</p>
      </div>
      <div class="card">
        <div class="card-head"><h2>${T('What just happened', '刚刚发生了什么')}</h2><a href="#system">${T('Full log', '完整日志')}</a></div>
        <div class="recent" id="run-recent"></div>
      </div>
    </div>
  </div>`;
  camera.mount('run-cam', ['detect', 'rgb']);
  $('run-start').addEventListener('click', () => startRun());
  $('run-arm-mode').addEventListener('click', async () => {
    const button = $('run-arm-mode');
    const enabled = !store.snap.arm.use_arm;
    if (!enabled && store.snap.arm.joints && !confirm(T(
      'Stow the connected arm before running without arm steps.',
      '如果机械臂仍连接，请先收好机械臂，再运行跳过机械臂的任务。'))) return;
    button.disabled = true;
    explain(await post('/api/arm/mode', {enabled}));
  });
  $('run-continue').addEventListener('click', () => control('CONTINUE'));
  $('run-confirm').addEventListener('click', () => control('CONFIRM'));
  $('run-reset').addEventListener('click', () => control('RESET'));
  $('run-cancel').addEventListener('click', () => control('CANCEL'));
}

const yesNo = value => value === null || value === undefined ? `<b class="off">${T('not measured', '没有测量')}</b>`
  : value ? `<b class="ok">${T('yes', '是')}</b>` : `<b class="error">${T('no', '否')}</b>`;

export function update() {
  const {snap, flows} = store, t = snap.task, s = t.state, up = !!s;
  const words = stateWords(s), tone = stateTone(s);
  const arm = snap.arm;
  const armButton = $('run-arm-mode');
  const armKnown = typeof arm?.use_arm === 'boolean';
  armButton.disabled = !armKnown || !['IDLE', 'FAILED'].includes(s) || !!(arm.job && !arm.job.done);
  armButton.setAttribute('aria-pressed', String(arm?.use_arm === true));
  armButton.textContent = !armKnown ? T('Reading arm mode…', '正在读取机械臂模式…')
    : arm.use_arm ? T('Use arm: on', '使用机械臂：开') : T('Use arm: off', '使用机械臂：关');
  $('run-arm-hint').textContent = !armKnown ? ''
    : arm.use_arm ? T('Tasks run arm steps. Click to skip them.', '任务会执行机械臂步骤。点击可跳过。')
    : T('Tasks skip arm steps. Navigation and handover confirmation still run.', '任务会跳过机械臂步骤，仍会导航并等待交接确认。');
  $('run-hero').className = 'card hero ' + tone;
  // ---- what is happening, and what to do now
  $('run-kicker').textContent = !up ? '' : active() && t.task_type ? `${taskName(t.task_type)} · ${t.task_id}`
    : s === 'IDLE' || s === 'WAIT_WAKE' ? (manual() ? T(`Next run: ${taskName(choice.task)} (chosen in Tasks)`, `下一次运行：${taskName(choice.task)}（在“任务调试”里指定）`)
      : T('Next run: the LLM decides the task from what you say', '下一次运行：由 LLM 根据你说的话决定任务')) : '';
  $('run-title').textContent = words.title;
  $('run-hint').textContent = s === 'IDLE' && !snap.wake_needs_start ? T('Say the wake word to begin: no need to press Start.', '直接说唤醒词就能开始，不需要按“开始”。') : words.hint;
  const error = $('run-error');
  error.hidden = s !== 'FAILED';
  if (s === 'FAILED') {
    const f = failure(t.error);
    draw('run-error', `<b>${esc(f.what)}</b><span>${esc(T('At step: ', '出错的步骤：') + S(t.step || '—'))} · <code>${esc(t.error || '')}</code></span><span>${esc(f.fix)}</span>
      <span>${esc(T('Nothing more is sent to the robot until you press Reset.', '按“复位”之前不会再给机器人发送任何指令。'))}</span>`);
  }
  // ---- the one button for this moment
  const waiting = s === 'WAIT_WAKE';
  const start = $('run-start');
  start.hidden = up && s !== 'IDLE' && !waiting;
  start.disabled = !up || waiting;
  start.textContent = waiting ? T('Waiting for the wake word…', '等待唤醒词…') : T('Start', '开始');
  $('run-continue').hidden = s !== 'PAUSED'; $('run-continue').textContent = T('Continue', '继续');
  $('run-confirm').hidden = !(s === 'WAIT_LOAD' || s === 'WAIT_TAKE');
  $('run-confirm').textContent = s === 'WAIT_LOAD' ? T('Trash is on the tray', '已放好') : T('Item taken', '已取走');
  $('run-reset').hidden = s !== 'FAILED'; $('run-reset').textContent = T('Reset', '复位');
  const cancel = $('run-cancel');
  cancel.disabled = !up || s === 'IDLE' || s === 'FAILED';
  cancel.hidden = cancel.disabled;
  cancel.textContent = waiting ? T('Cancel', '取消') : T('Cancel the task', '取消任务');

  // ---- the steps
  const {rows, task} = stepRows();
  draw('run-steps', rows.map(r => `<div class="tick ${r.status} ${r.skipped ? 'skipped' : ''}" title="${esc(S(STEP_TITLE(r.step)))}">
      <b>${esc(S(r.step.name))}</b><span>${esc(STATUS_WORD(r))}</span></div>`).join('')
    + (task ? '' : `<div class="tick pending"><b>…</b><span>${esc(T('the task, once understood', '听懂指令后显示任务步骤'))}</span></div>`));
  const voice = snap.voice || {};
  const lines = [['wake', T('Wake word', '唤醒词')], ['heard', T('Heard', '听到')], ['gaze', T('Looked at', '看的方向')], ['understood', T('Understood as', '理解为')],
    ['table', T('Goes to', '去哪张桌')], ['result', T('Result', '结果')]]
    .filter(([key]) => voice[key]).map(([key, label]) => `<dt>${label}</dt><dd>${esc(key === 'understood' ? understood(voice[key]) : key === 'table' ? tableChoice(voice[key]) : S(voice[key]))}</dd>`);
  draw('run-voice', lines.join(''));

  // ---- gaze, while it is switched on
  const gaze = snap.gaze || {};
  $('run-gaze-card').hidden = !gaze.running;
  if (gaze.running) {
    const table = {left: T('left table', '左边的桌子'), middle: T('middle table', '中间的桌子'), right: T('right table', '右边的桌子')}[gaze.table] || gaze.table;
    draw('run-gaze', `<div class="ready-row"><div>${T('State', '状态')}</div><b class="${gaze.status}">${esc(S(gaze.detail))}</b></div>
      <div class="ready-row"><div>${T('Looking at now', '现在看的')}</div><b>${gaze.session === 'running' ? esc(table || T('no table', '没有看桌子')) + (gaze.via_robot ? T(' (through the robot)', '（视线穿过机器人）') : '') : '—'}</b></div>
      <div class="ready-row"><div>${T('Voice uses gaze', '语音使用视线')}</div><b class="${gaze.use_gaze === false ? 'warn' : ''}">${gaze.use_gaze === true ? T('yes', '是') : gaze.use_gaze === false ? T('no', '否') : '—'}</b></div>`
      + (gaze.hint ? `<p class="fine">${esc(S(gaze.hint))}</p>` : '')
      + `<p class="fine">${T('The camera is lent to gaze only while the robot listens; navigation gets it back before the task drives.', '只有机器人聆听时才把相机借给视线，任务开始行驶前会还给导航。')}${gaze.page ? ` <a href="${esc(gaze.page)}" target="_blank" rel="noopener">${T('Gaze page', '视线页面')}</a>` : ''}</p>`);
  }

  // ---- can each task run
  draw('run-ready', Object.keys(flows.tasks).map(key => {
    const r = taskReadiness(key);
    const why = lacks(r);
    return `<div class="ready-row"><div><b>${esc(taskName(key))}</b>${why.length ? `<span>${esc(why.join(T('; ', '；')))}</span>` : ''}</div>
      <b class="${r.ready ? 'ok' : 'error'}">${r.ready ? T('ready', '可以跑') : T('not ready', '还不能跑')}</b></div>`;
  }).join(''));

  // ---- safety
  const robot = snap.robot, safety = snap.safety || {};
  draw('run-safety', `<div class="ready-row"><div>${T('Stop in force', '停止指令生效中')}</div>${safety.estop ? `<b class="error">${T('EMERGENCY STOP', '急停已锁定')}</b>` : safety.stop_active ? `<b class="warn">${T('yes, holding the base', '是，底盘被按住')}</b>` : `<b class="ok">${T('no', '否')}</b>`}</div>
    <div class="ready-row"><div>${T('Safety stop node', '安全停止节点')}</div>${safety.available ? `<b class="ok">${T('running', '运行中')}</b>` : `<b class="warn">${T('not running', '没有运行')}</b>`}</div>`
    + (robot ? `<div class="ready-row"><div>${T('Base standing still', '底盘已停稳')}</div>${yesNo(robot.base_stopped)}</div>
    <div class="ready-row"><div>${T('Arm stowed', '机械臂已收起')}</div>${yesNo(robot.arms_stowed)}</div>
    <div class="ready-row"><div>${T('Tray (from the task flow: there is no sensor)', '托盘（按流程推断，没有传感器）')}</div><b>${esc({EMPTY: T('empty', '空'), LOADED: T('loaded', '有物品')}[robot.tray] || T('unknown', '未知'))}</b></div>`
      : `<div class="ready-row"><div>${T('Robot state (/robot/state)', '机器人状态（/robot/state）')}</div><b class="off">${T('not published', '没有发布')}</b></div>`));

  const seen = snap.align && snap.align.objects;
  $('run-objects').textContent = !snap.align || !snap.align.detector ? T('Detector not running', '识别没有运行') : !seen ? '' : !seen.length ? T('No object in view', '视野里没有目标物体')
    : seen.map(o => `${o.label} · ${o.depth_m.toFixed(2)} ${T('m', '米')}`).join(T(', ', '、'));
  draw('run-recent', recentEvents(6).map(e => `<div class="${e.level}"><time>${e.clock}</time><span>${esc(e.text)}</span></div>`).join('')
    || `<p class="fine">${T('Nothing yet.', '还没有记录。')}</p>`);
}

const STEP_TITLE = step => STEP_TEXT[step.name] || '';
function STATUS_WORD(r) {
  if (r.skipped) return T('skipped', '跳过');
  return {done: T('done', '已完成'), now: T('now', '进行中'), paused: T('paused', '已暂停'), failed: T('failed', '失败')}[r.status] || '';
}
