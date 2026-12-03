// Data: record training data on the arm Jetson, with the leader arms
// plugged into this laptop (docs/DATA_COLLECTION.md).
//
//   Leader arms  leader_bridge reads them here and sends them over the
//                cable (switch it on first)
//   Record       the followers copy the leaders; each episode from
//                "Start recording" to "Save" (or "Discard")
//   DAgger       a model acts; pause it, take over with the leaders,
//                save the correction, give the arms back
//
// Opening a session unloads the policy on the arm Jetson: the data worker
// owns the arms until it is closed. The datasets stay on the arm Jetson
// (data_dir) and can be copied here.
import {$, T, draw, errorText, esc, explain, modelName, notice, post, store} from './core.js';
import * as camera from './camera.js';

const KEY = 'mlkdrg-data';
const form = {mode: 'record', name: 'jay/', task: '', model: '', taskEdited: false, nameEdited: false};
try { Object.assign(form, JSON.parse(localStorage.getItem(KEY) || '{}')); } catch (e) { /* private mode */ }
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(form)); } catch (e) { /* private mode */ } };
let sending = false;

// The four tasks and their sentences, word for word as in the training
// datasets (data_1202/recording_dual_so101_<task>/meta/tasks.parquet).
const TASKS = [
  ['table', 'Pick from the table', '从桌上取药瓶', 'Pick and place the vial from the table to the platform.'],
  ['box', 'Pick from the box', '从盒子里取药瓶', 'Open the box and move the vial from box to platform.'],
  ['light', 'Switch off the light', '关灯', 'Reach and switch off the light.'],
  ['bin', 'Throw the trash', '扔垃圾', 'Throw the trash from the platform to the bin.'],
];
const SENTENCES = TASKS.map(t => t[3]);
if (!SENTENCES.includes(form.task)) form.task = '';

// What each phase is called, its colour and what to do in it.
const PHASES = {
  ALIGNING: ['Aligning the leaders', '主臂对齐中', 'busy', ['The leader arms move to where the followers are, then go limp. Let them move.', '主臂正在移动到从臂的位置，之后会松开。让它动，不要用力扳。']],
  FOLLOWING: ['Following, not recording', '跟随中（未录制）', 'ok', ['The followers copy the leaders. Set the scene, then start recording.', '从臂跟着主臂动。摆好场景后点“开始录制”。']],
  RECORDING: ['Recording', '录制中', 'error', ['Do the task with the leader arms, then Save. Discard throws this episode away.', '用主臂完成任务，然后点“保存”。“丢弃”会扔掉这一条。']],
  SAVING: ['Saving', '保存中', 'busy', ['Writing the episode (a few seconds). The arms hold.', '正在写入这一条（几秒钟），机械臂保持不动。']],
  HALTED: ['Halted', '已暂停', 'warn', ['A stop came, or the head camera stopped. The followers hold. Continue when it is safe.', '收到停止指令，或头部相机断了。从臂保持不动。安全后点“继续”。']],
  IDLE: ['Policy not running', '策略未运行', 'ok', ['Put the scene in its start state, then run the policy.', '把场景摆回初始状态，然后点“运行策略”。']],
  AUTONOMOUS: ['Policy acting', '策略执行中', 'busy', ['Watch it. The moment it is about to go wrong, press "Take over and record": it stops, the leaders come to the followers, and recording starts.', '盯着它。一旦要出错就点“接管并采集”：策略停下，主臂对齐从臂，然后开始录制。']],
  PAUSED: ['Paused: the leaders are at the followers', '已暂停：主臂已对齐从臂', 'warn', ['Take over and record, or give the arms back to the policy.', '点“接管并采集”开始纠正（会录下来），或“交还策略”让策略继续。']],
  TAKING_OVER: ['Taking over: the leaders come to the followers', '接管中：主臂正在对齐从臂', 'busy', ['Let the leaders move (about 2 s). Recording starts by itself once they are there.', '让主臂自己动（约 2 秒），对齐后自动开始录制。']],
  GIVING_BACK: ['Saving, then back to the policy', '保存中，随后交还策略', 'busy', ['The correction is written (a few seconds), then the policy acts again from where the arms are.', '正在写入这段纠正（几秒钟），然后策略从当前位置继续执行。']],
  CORRECTING: ['Correcting: recording', '纠正中：录制中', 'error', ['Bring the task back on track with the leaders, then press "Save and continue".', '用主臂把任务拉回正轨，然后点“保存并继续”。']],
};
const SESSION_STATES = {CLOSED: ['Closed', '未开启'], OPENING: ['Opening', '开启中'], LOADING: ['Loading', '加载中'], OPEN: ['Open', '已开启'], CLOSING: ['Closing', '关闭中'], FAILED: ['Failed', '出错']};
const BRIDGE = {off: ['Off', '未开启'], starting: ['Starting', '启动中'], ready: ['Sending', '发送中'], stuck: ['Not reading', '读不到'], failed: ['Failed', '出错']};
const EVENTS = {saved: ['Saved', '已保存'], discarded: ['Discarded', '已丢弃'], warning: ['Warning', '警告'], saving: ['Saving', '保存中'], returning: ['Arms going back', '机械臂回位'], run_done: ['Run ended', '本轮结束'], failed: ['Failed', '出错']};

export function build() {
  $('view-data').innerHTML = `
  <div class="cols">
    <div class="col wide">
      <div class="card">
        <div class="card-head"><h2>${T('Session', '采集会话')}</h2><span class="state-tag" id="d-state"></span></div>
        <div id="d-form">
          <span class="seg" id="d-mode" role="group">
            <button data-mode="record">${T('Record by hand', '示教采集')}</button>
            <button data-mode="dagger">${T('DAgger (model + corrections)', 'DAgger（策略 + 人工纠正）')}</button>
          </span>
          <div class="arm-form">
            <label class="field" id="d-model-field">${T('Model that acts', '执行的模型')}<select id="d-model"></select></label>
            <label class="field">${T('Dataset (owner/name; an existing one is added to)', '数据集（owner/name；已有的会接着往里加）')}<input type="text" id="d-name" list="d-names" spellcheck="false" autocomplete="off"><datalist id="d-names"></datalist></label>
            <label class="field">${T('Task sentence (stored with every frame: the same as the training data)', '任务描述（每一帧都会存：要和训练数据一致）')}<select id="d-task"><option value="">${T('Choose the task', '选择任务')}</option>${TASKS.map(([, en, zh, sentence]) => `<option value="${esc(sentence)}">${T(en, zh)}: ${esc(sentence)}</option>`).join('')}</select></label>
          </div>
        </div>
        <div id="d-session"></div>
        <div class="btn-row">
          <button class="btn primary" id="d-open">${T('Open session', '开启会话')}</button>
          <button class="btn" id="d-close">${T('Close session', '关闭会话')}</button>
        </div>
        <div id="d-why"></div>
        <p class="fine">${T('Opening unloads the policy on the arm Jetson and connects both arms and the leaders; closing finishes the dataset, brings the arms back to where they were and lets go of them. A DAgger dataset\'s name starts with rollout_ (added if missing).', '开启会话会卸载机械臂 Jetson 上的模型，连上两条从臂和主臂；关闭会话会写完数据集，让机械臂回到开启时的位置并断力矩。DAgger 数据集的名字以 rollout_ 开头（没写会自动加）。')}</p>
      </div>
      <div class="card">
        <div class="card-head"><h2>${T('Recording', '录制')}</h2><span class="fine" id="d-rate"></span></div>
        <div id="d-phase"></div>
        <div class="btn-row" id="d-acts"></div>
        <dl class="kv" id="d-stats"></dl>
      </div>
      <div class="card">
        <h2>${T('What happened', '记录')}</h2>
        <div id="d-events"></div>
      </div>
    </div>
    <div class="col">
      <div class="card">
        <div class="card-head"><h2>${T('Leader arms (this laptop)', '主臂（接在本机）')}</h2><span class="state-tag" id="d-bridge"></span></div>
        <div id="d-leader"></div>
        <div class="btn-row">
          <button class="btn primary" id="d-leader-on">${T('Start sending', '开始发送')}</button>
          <button class="btn" id="d-leader-off">${T('Stop', '停止')}</button>
        </div>
        <p class="fine">${T('leader_bridge reads both leaders 60 times a second and sends them to the arm Jetson over the cable. Their torque stays off, except while DAgger moves them to the followers.', 'leader_bridge 每秒读 60 次两只主臂，通过网线发给机械臂 Jetson。主臂一直不上力矩，只有 DAgger 把它们移到从臂位置时才会短暂上力。')}</p>
      </div>
      <div class="card">
        <h2>${T('Head camera', '头部相机')}</h2>
        <div id="d-cam"></div>
      </div>
      <div class="card">
        <div class="card-head"><h2>${T('Datasets on the arm Jetson', '机械臂 Jetson 上的数据集')}</h2></div>
        <div id="d-sets"></div>
        <div id="d-sync"></div>
      </div>
    </div>
  </div>`;
  camera.mount('d-cam', ['head']);
  $('d-mode').addEventListener('click', e => {
    const b = e.target.closest('[data-mode]');
    if (!b) return;
    form.mode = b.dataset.mode; form.taskEdited = form.nameEdited = false; save(); fillTask(); update();
  });
  $('d-model').addEventListener('change', e => { form.model = e.target.value; form.taskEdited = form.nameEdited = false; save(); fillTask(); });
  $('d-name').addEventListener('input', e => { form.name = e.target.value.trim(); form.nameEdited = true; save(); });
  $('d-task').addEventListener('change', e => { form.task = e.target.value; form.taskEdited = true; save(); });
  $('d-name').value = form.name;
  $('d-task').value = form.task;
  $('d-open').addEventListener('click', open);
  $('d-close').addEventListener('click', () => {
    if (confirm(T('Close the session? The dataset is finished, the arms go back to where they were at opening and their torque goes off.', '关闭会话？数据集会写完，机械臂回到开启时的位置然后断力矩。'))) command('close');
  });
  $('d-acts').addEventListener('click', e => { const b = e.target.closest('[data-cmd]'); if (b) command(b.dataset.cmd); });
  $('d-leader-on').addEventListener('click', async () => explain(await post('/api/data/leader', {on: true})));
  $('d-leader-off').addEventListener('click', async () => {
    const d = data();
    if (d.open && !confirm(T('A session is open: without the leaders a correction or an episode is thrown away and the followers hold. Stop anyway?', '会话还开着：没有主臂数据时，正在录的一条会被丢弃，从臂原地保持。仍然停止？'))) return;
    explain(await post('/api/data/leader', {on: false}));
  });
  $('d-sets').addEventListener('click', async e => {
    const b = e.target.closest('[data-sync]');
    if (b && explain(await post('/api/data/sync', {name: b.dataset.sync}))) notice(T('Copying…', '正在复制……'));
  });
}

// The page's view of the backend: the station's side and the leaders.
function data() {
  const d = (store.snap && store.snap.data) || {};
  const station = d.station && d.station.fresh ? d.station : null;
  const session = station && station.session;
  const state = station ? station.state : '';
  const open = ['OPENING', 'LOADING', 'OPEN', 'CLOSING'].includes(state);
  return {d, station, session, state, open, status: (session && session.status) || {}};
}

function fillTask() {
  const {station} = data();
  if (!station || form.mode !== 'dagger') return;
  // The model's task from its name (table, light_2, smolvla_bin ...), else its own sentence.
  const task = TASKS.find(([key]) => form.model.split(/[^a-z]+/).includes(key));
  if (!form.taskEdited) {
    const m = (station.models || {})[form.model];
    const sentence = task ? task[3] : (m && SENTENCES.includes(m.instruction) ? m.instruction : '');
    if (sentence) { form.task = sentence; $('d-task').value = sentence; }
  }
  if (!form.nameEdited && task) {
    // The dataset after the task too (rollout_ is added by the station),
    // so another task's corrections do not land in the last one's dataset.
    const owner = form.name.split('/')[0] || 'jay';
    form.name = `${owner}/dagger_${task[0]}`; $('d-name').value = form.name;
  }
  save();
}

async function open() {
  if (!form.task.trim()) { notice(T('Choose the task first.', '先选择任务。'), true); return; }
  if (form.mode === 'dagger' && !confirm(T('Open DAgger? The policy is unloaded, then the model is loaded with both arms and the leaders (about a minute). It acts only when you press "Run policy".', '开启 DAgger？会先卸载当前模型，再加载这个模型并连上两条机械臂和主臂（约一分钟）。只有点“运行策略”后它才会动。'))) return;
  await command('open', {mode: form.mode, name: form.name, task: form.task.trim(), model: form.mode === 'dagger' ? form.model : ''});
}

async function command(cmd, extra) {
  sending = true; update();
  try {
    const reply = await post('/api/data/command', {cmd, ...(extra || {})});
    if (explain(reply) && reply.message && cmd === 'open') notice(T('Opening… (the arms are connected and the leaders aligned)', '开启中……（连接机械臂、对齐主臂）'));
  } finally { sending = false; update(); }
}

// The buttons for the phase now: [command, en, zh, style].
function actions(mode, phase) {
  if (mode === 'record') {
    return {
      FOLLOWING: [['start', 'Start recording', '开始录制', 'primary xl']],
      RECORDING: [['save', 'Save episode', '保存这一条', 'primary xl'], ['discard', 'Discard', '丢弃', 'danger']],
      HALTED: [['resume', 'Continue', '继续', 'primary']],
    }[phase] || [];
  }
  return {
    IDLE: [['start', 'Run policy', '运行策略', 'primary xl']],
    // One click to take over (pause + leaders aligned + record), one to
    // give back (save + resume): the data worker chains the two halves.
    AUTONOMOUS: [['takeover', 'Take over and record', '接管并采集', 'primary xl'], ['stop', 'End run', '结束本轮', '']],
    PAUSED: [['takeover', 'Take over and record', '接管并采集', 'primary xl'], ['giveback', 'Give back to the policy', '交还策略', ''], ['stop', 'End run', '结束本轮', '']],
    TAKING_OVER: [], GIVING_BACK: [],
    CORRECTING: [['giveback', 'Save and continue', '保存并继续', 'primary xl'], ['discard', 'Discard (stay paused)', '丢弃（保持暂停）', 'danger']],
  }[phase] || [];
}

const num = (v, unit = '', digits = 0) => v == null ? '—' : `${Number(v).toFixed(digits)}${unit ? ' ' + unit : ''}`;
const row = (name, sub, cls, text) => `<div class="ready-row"><div>${name}${sub ? `<span>${sub}</span>` : ''}</div><b class="${cls}">${text}</b></div>`;

export function update() {
  if (!$('d-state')) return;
  const {d, station, session, state, open, status} = data();
  const leader = d.leader || {};

  // ---- session
  $('d-state').textContent = !station ? T('arm station silent', 'arm_station 无响应') : T(...(SESSION_STATES[state] || [state, state]));
  $('d-state').className = 'state-tag ' + (!station || state === 'FAILED' ? 'error' : open ? 'ok' : '');
  for (const b of $('d-mode').children) { b.classList.toggle('on', b.dataset.mode === form.mode); b.disabled = open; }
  $('d-model-field').hidden = form.mode !== 'dagger';
  // DAgger runs a model as the policy worker does: ACT, or SmolVLA on TensorRT.
  const models = Object.entries((station && station.models) || {}).filter(([, m]) => m.dagger != null ? m.dagger : m.type === 'act');
  if ((!form.model || !models.some(([name]) => name === form.model)) && models.length) { form.model = models[0][0]; form.taskEdited = form.nameEdited = false; fillTask(); }
  draw('d-model', models.map(([name, m]) => `<option value="${esc(name)}" ${name === form.model ? 'selected' : ''}>${esc(modelName(name))} (${esc(m.type)})</option>`).join(''));
  draw('d-names', ((station && station.datasets) || []).map(s => `<option value="${esc(s.name)}">`).join(''));
  for (const id of ['d-model', 'd-name', 'd-task']) $(id).disabled = open;
  $('d-form').hidden = open;
  draw('d-session', open && session ? `<dl class="kv">${[
    [T('Mode', '模式'), session.mode === 'dagger' ? 'DAgger' : T('Record by hand', '示教采集')],
    ...(session.model ? [[T('Model', '模型'), esc(modelName(session.model))]] : []),
    [T('Dataset', '数据集'), esc(session.name) + (session.info && session.info.root ? ` <span class="fine">${esc(session.info.root)}</span>` : '')],
    [T('Task', '任务'), esc(session.task)],
    [T('Log on the Jetson', 'Jetson 上的日志'), esc(session.log)],
  ].map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('')}</dl>` : open ? `<p class="fine">${T('Unloading the policy…', '正在卸载模型……')}</p>` : '');
  $('d-open').disabled = sending || open || !station || leader.state !== 'ready';
  $('d-close').disabled = sending || !open || state === 'CLOSING';

  let why = '';
  if (!station) why = T('No /arm_station/data/status: arm_station on the arm Jetson is not running, or is an older version without data recording.', '收不到 /arm_station/data/status：机械臂 Jetson 上的 arm_station 没运行，或者是没有数据采集功能的旧版本。');
  else if (!open && leader.state !== 'ready') why = T('Start the leader arms first (right).', '先在右边启动主臂发送。');
  else if (state === 'FAILED' && session) why = T('The data worker failed: ', '数据进程出错：') + esc(session.error) + (session.tail && session.tail.length ? `<br><span class="fine">${esc(session.tail.join(' | '))}</span>` : '');
  else if (!open && station.reply && station.reply.cmd === 'open' && !station.reply.ok) why = esc(errorText(station.reply.error));
  if (station && station.halted) why = (why ? why + '<br>' : '') + T('A stop is in force or the head camera stopped: recording halted, the arms hold.', '停止指令生效中，或头部相机断了：录制已暂停，机械臂保持不动。');
  draw('d-why', why ? `<div class="callout ${state === 'FAILED' || !station ? 'error' : 'warn'}"><span>${why}</span></div>` : '');

  // ---- recording
  // While the second half of a click waits, show what is happening.
  const raw = state === 'OPEN' ? (status.phase || '') : '';
  const phase = raw === 'PAUSED' && status.next === 'correct' ? 'TAKING_OVER'
    : raw === 'PAUSED' && status.next === 'resume' ? 'GIVING_BACK' : raw;
  const p = PHASES[phase];
  draw('d-phase', !open ? `<p class="fine">${T('Open a session to record.', '开启会话后才能录制。')}</p>`
    : !p ? `<div class="callout busy"><b>${T(...(SESSION_STATES[state] || [state, state]))}</b><span>${state === 'LOADING' ? T('Connecting the arms, cameras and leaders' + (session && session.mode === 'dagger' ? ', loading the model' : ''), '正在连接机械臂、相机和主臂' + (session && session.mode === 'dagger' ? '，加载模型' : '')) : ''}</span></div>`
      : `<div class="callout d-phase ${p[2]}"><b>${T(p[0], p[1])}${status.episode_s != null && phase === 'RECORDING' ? ` · ${num(status.episode_s, 's', 0)}` : ''}</b><span>${T(...p[3])}</span></div>`);
  const mode = session ? session.mode : form.mode;
  draw('d-acts', actions(mode, phase).map(([cmd, en, zh, cls]) => `<button class="btn ${cls}" data-cmd="${cmd}" ${sending ? 'disabled' : ''}>${T(en, zh)}</button>`).join(''));
  $('d-rate').textContent = open && status.control_hz != null ? T(`control ${num(status.control_hz, 'Hz')}`, `控制 ${num(status.control_hz, 'Hz')}`) + (status.inference_ms ? T(` · inference ${num(status.inference_ms, 'ms')}`, ` · 推理 ${num(status.inference_ms, 'ms')}`) : '') : '';
  draw('d-stats', open && state === 'OPEN' ? [
    [T('Episodes in the dataset', '数据集里的条数'), num(status.episodes)],
    [T('This session', '本次会话'), T(`${status.saved || 0} saved, ${status.discarded || 0} discarded`, `保存 ${status.saved || 0} 条，丢弃 ${status.discarded || 0} 条`)],
    [T('Frames now', '当前帧数'), num(status.frames)],
    [T('Leader arms', '主臂数据'), status.leader_stale ? `<b class="error">${T('silent: the followers hold', '断了：从臂保持不动')}</b>` : T(`${num(status.leader_age_s * 1000, 'ms')} old`, `延迟 ${num(status.leader_age_s * 1000, 'ms')}`)],
  ].map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('') : '');

  const events = (session && session.events) || [];
  draw('d-events', events.length ? events.slice().reverse().filter(e => e.event !== 'ack' || !e.ok).slice(0, 10).map(e => {
    const when = e.time ? new Date(e.time * 1000).toLocaleTimeString() : '';
    const name = e.event === 'ack' ? T(`Refused: ${e.cmd}`, `被拒绝：${e.cmd}`) : T(...(EVENTS[e.event] || [e.event, e.event]));
    const what = e.event === 'saved' ? T(`episode ${e.episodes}, ${e.frames} frames`, `第 ${e.episodes} 条，${e.frames} 帧`)
      : e.event === 'discarded' ? T(`${e.frames} frames${e.why ? ' (' + e.why + ')' : ''}`, `${e.frames} 帧${e.why ? '（' + e.why + '）' : ''}`)
        : esc(errorText(e.error || ''));
    const cls = e.event === 'saved' ? 'ok' : e.event === 'discarded' ? 'warn' : e.event === 'ack' || e.event === 'warning' || e.event === 'failed' ? 'error' : '';
    return row(name, `${when} · ${what}`, cls, '');
  }).join('') : `<p class="fine">${T('Nothing yet.', '还没有记录。')}</p>`);

  // ---- leader arms
  const bridge = leader.state || 'off';
  $('d-bridge').textContent = T(...(BRIDGE[bridge] || [bridge, bridge]));
  $('d-bridge').className = 'state-tag ' + ({ready: 'ok', failed: 'error', stuck: 'error', starting: 'warn'}[bridge] || '');
  const ports = leader.ports || {};
  draw('d-leader', ['left', 'right'].map(side => row(side === 'left' ? T('Left leader', '左主臂') : T('Right leader', '右主臂'), esc((ports[side] || {}).path || ''), (ports[side] || {}).there ? 'ok' : 'error', (ports[side] || {}).there ? T('plugged in', '已接入') : T('not found', '没找到'))).join('')
    + (bridge === 'ready' ? row(T('Read', '读取频率'), '', leader.hz >= 50 ? 'ok' : 'warn', num(leader.hz, 'Hz', 1))
      + row(T('Torque', '力矩'), T('on only while DAgger moves them', '只在 DAgger 移动主臂时开'), leader.torque ? 'warn' : 'ok', leader.torque ? T('on', '开') : T('off', '关'))
      + row(T('Arm Jetson', '机械臂 Jetson'), T('its last command to the leaders', '它最后一次给主臂发命令'), '', leader.command_age_s == null ? T('none yet', '还没有') : T(`${num(leader.command_age_s, 's', 1)} ago`, `${num(leader.command_age_s, 's', 1)} 前`)) : '')
    + (leader.error ? `<div class="callout error"><span>${esc(leader.error)}</span></div>` : '')
    + (!leader.python ? `<div class="callout error"><span>${T('No LeRobot Python on this laptop: set leader_python.', '本机找不到 LeRobot 的 Python：设置 leader_python 参数。')}</span></div>` : ''));
  $('d-leader-on').disabled = bridge === 'ready' || bridge === 'starting';
  $('d-leader-off').disabled = bridge === 'off';

  // ---- datasets
  const sets = (station && station.datasets) || [];
  const sync = d.sync || {};
  const copying = sync.state === 'copying';
  draw('d-sets', !station ? '' : sets.length ? sets.map(s => `<div class="ready-row"><div>${esc(s.name)}<span>${T(`${s.episodes} episodes · ${s.frames} frames`, `${s.episodes} 条 · ${s.frames} 帧`)}${s.intervention ? ' · DAgger' : ''}</span></div><button class="btn small" data-sync="${esc(s.name)}" ${copying ? 'disabled' : ''}>${T('Copy here', '复制到本机')}</button></div>`).join('')
    : `<p class="fine">${T(`No dataset yet in ${station.data_dir}.`, `${station.data_dir} 里还没有数据集。`)}</p>`);
  draw('d-sync', sync.state && sync.state !== 'idle' ? `<div class="callout ${{copying: 'busy', done: 'ok', failed: 'error'}[sync.state]}"><b>${esc(sync.name)}: ${{copying: T('copying', '复制中'), done: T('copied', '已复制'), failed: T('copy failed', '复制失败')}[sync.state]}</b><span>${esc(sync.detail || '')}${sync.state === 'done' ? ' → ' + esc(sync.target) : ''}</span></div>` : '');
}

export function enter() { update(); }
