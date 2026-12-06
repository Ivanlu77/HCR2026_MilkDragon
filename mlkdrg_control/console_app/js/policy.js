// Arm: the arm station and its policy. arm:=local runs it on this Jetson;
// arm:=remote on the arm Jetson over the Ethernet link
// (docs/ARM_JETSON.md).
//
// The Inference card drives the policy by hand, in four steps, with any of
// the arm station's models (table, light, bin, box: models: in its
// settings; a task's step uses the one its operation names in policies:):
//   Load   the checkpoint onto the GPU and connect both arms (they hold,
//          torque on); where they are now is where every run ends
//   Start  run it with an instruction for a number of seconds
//   Stop   end the run: the arms go back to where they were at Load
//   Unload go back, torque off, free the GPU
// A task's arm step does the same by itself (loading when needed).
import {$, T, draw, errorText, esc, explain, MODEL_NAMES, modelName, modelStateName, notice, OPERATION_NAMES, operationName, post, store, taskName} from './core.js';
import * as camera from './camera.js';

// Where the model is, as a line of steps; the run loops back to READY.
const FLOW = ['UNLOADED', 'LOADING', 'READY', 'RUNNING', 'RETURNING'];
let chosen = '', instruction = '', edited = false, sending = false;   // chosen: a model's name

// The station's models ({name: policy type, '' without a checkpoint}) and
// the operations whose task step uses one.
const models = s => (s && s.fresh && s.models) || {};
const usedBy = (s, name) => Object.entries((s && s.operation_models) || {}).filter(([, model]) => model === name).map(([op]) => op);

// The picker splits a model's name into its kind and its task: the task is
// the word of MODEL_NAMES in it (table, light, bin, box), the kind the rest
// (smolvla_table_fp32: kind smolvla_fp32, task table; plain table: kind '',
// the original ACT models). A name with no task word is a kind of its own.
const TASKS = Object.keys(MODEL_NAMES);
function split(name) {
  const words = name.split('_'), at = words.findIndex(w => TASKS.includes(w));
  if (at < 0) return {kind: name, task: ''};
  return {kind: words.filter((w, i) => i !== at).join('_'), task: words[at]};
}
const WORDS = {act: 'ACT', multi: 'Multi', smolvla: 'SmolVLA', fp32: 'FP32', fp16: 'FP16'};
const words = text => text.split('_').map(w => WORDS[w] || w).join(' ');
// A kind as words: smolvla_fp32 -> SmolVLA FP32, act_multi_1206 -> ACT
// Multi 1206; '' -> its policy type. The type leads unless the kind starts with it.
function kindName(kind, type) {
  if (!kind) return type ? words(type) : T('Plain', '基础');
  return type && kind !== type && !kind.startsWith(type + '_') ? `${words(type)} ${words(kind)}` : words(kind);
}
// One checkpoint for every task: its sentence picks the task, so runs
// always get the model's own (the arm station sends it).
const fixedSentence = type => type === 'act_multi';
const taskLabel = task => task ? modelName(task) : T('this model', '这个模型');

export function build() {
  $('view-policy').innerHTML = `
  <div class="cols">
    <div class="col wide">
      <div class="card">
        <div class="card-head"><h2>${T('Inference', '推理控制')}</h2><span class="state-tag" id="p-state"></span></div>
        <div class="track" id="p-flow"></div>
        <div class="arm-form">
          <div class="pick-cols">
            <div class="field">${T('Model', '模型')}<div class="pick" id="p-kind" role="radiogroup"></div></div>
            <div class="field">${T('Task', '任务')}<div class="pick" id="p-task" role="radiogroup"></div></div>
          </div>
          <label class="field">${T('Instruction (language policies use it; ACT ignores it)', '指令（语言策略会用到；ACT 不看）')}<input type="text" id="p-instr" spellcheck="false" autocomplete="off" placeholder="${T('empty: the model\'s own sentence', '留空：用模型自己配置的句子')}"></label>
          <label class="field">${T('Run for (s, 0 = its own duration)', '运行时长（秒，0 = 用配置的时长）')}<input type="number" id="p-dur" min="0" max="600" step="5" value="0"></label>
        </div>
        <div class="btn-row" id="p-acts">
          <button class="btn" id="p-load"></button>
          <button class="btn primary" id="p-start">${T('Start inference', '开始推理')}</button>
          <button class="btn danger solid" id="p-stop">${T('Stop inference', '结束推理')}</button>
          <button class="btn" id="p-unload">${T('Unload model', '卸载模型')}</button>
        </div>
        <div id="p-why"></div>
        <div id="p-run"></div>
        <p class="fine">${T('Loading connects both arms and holds them with torque on; they must be in the stow pose, as every run ends where they were at loading. Stop brings them back there and keeps the model in memory; Unload also lets go of them (torque off). The emergency stop kills the policy: the arms hold where they are.', '加载会连上两条机械臂并上力矩保持；加载时机械臂必须在收起姿态，因为每次推理结束都会回到加载时的位置。“结束推理”让机械臂回到那里，模型留在显存里；“卸载模型”还会松开机械臂（断力矩）。急停会直接杀掉策略进程，机械臂停在原位保持。')}</p>
      </div>
      <div class="card">
        <div class="card-head"><h2>${T('Run duration per task', '各任务推理时长')}</h2><button class="btn" id="p-dur-reload">${T('Reload', '刷新')}</button></div>
        <div id="p-durs"><p class="fine">${T('Asking the arm station…', '正在向 arm_station 读取……')}</p></div>
        <p class="fine">${T('How long the arms act in each task, in seconds (each task has its own model; a Start with 0 above uses the model\'s too). Saved on the arm Jetson; the next run uses it. A task step is cut short to fit its 240 s limit (loading and going back included).', '每个任务里机械臂动作多少秒（每个任务用自己的模型；上面运行时长填 0 的“开始推理”也用模型的这个时长）。保存在机械臂 Jetson 上，下一次推理就生效。任务步骤总共限时 240 秒（含加载和回位），超出会被截短。')}</p>
      </div>
      <div class="card">
        <div class="card-head"><h2>${T('Head camera for the policy', '策略看到的头部相机')}</h2></div>
        <div id="p-cam"></div>
        <p class="fine">${T('This is the picture the policy gets as its head view. Compare it with the training pictures before trusting the policy: the field of view must match.', '这就是策略收到的头部画面。信任策略之前先和训练时的画面对比一下：视野要一致。')}</p>
      </div>
    </div>
    <div class="col">
      <div class="card">
        <h2>${T('Resources', '资源占用')}</h2>
        <dl class="kv" id="p-res"></dl>
        <p class="fine" id="p-res-note"></p>
      </div>
      <div class="card">
        <div class="card-head"><h2 id="p-link-title"></h2><a href="#debug/arm_link">${T('Debug: every topic', '调试：每个话题')}</a></div>
        <div id="p-link"></div>
      </div>
      <div class="card">
        <h2>${T('Stow pose', '收起姿态')}</h2>
        <div id="p-stow"></div>
        <div class="btn-row">
          <button class="btn primary" id="p-gostow">${T('Go to stow pose', '回到收起姿态')}</button>
          <button class="btn danger solid" id="p-stopmove">${T('Stop', '停止')}</button>
        </div>
        <p class="fine">${T('Moves every joint straight to the saved pose, slowly (4 s or more). It plans no path: watch that the arms do not hit the table or each other, and hold the emergency stop.', '每个关节匀速直线移动到保存的姿态，较慢（至少 4 秒）。不做路径规划：注意别撞到桌子或另一条臂，有人守着急停。')}</p>
        <div class="btn-row">
          <button class="btn" id="p-release">${T('1. Let go (torque off)', '1. 松开机械臂（断力矩）')}</button>
          <button class="btn primary" id="p-teach">${T('2. Save as stow pose', '2. 保存为收起姿态')}</button>
        </div>
        <p class="fine">${T('Let go of the arms, put both on their rests by hand, then save. Every load needs the arms there. Only with no model loaded.', '先松开机械臂，用手把两条臂摆到收起位置，再保存。每次加载模型都要求机械臂在这个位置。只能在没有加载模型时示教。')}</p>
      </div>
      <div class="card">
        <h2>${T('Arms and wrist cameras', '机械臂与腕部相机')}</h2>
        <div id="p-arm"></div>
      </div>
      <div class="card">
        <h2>${T('Models', '模型')}</h2>
        <div id="p-ops"></div>
      </div>
    </div>
  </div>`;
  camera.mount('p-cam', ['head']);
  const choose = name => { if (name && name !== chosen) { chosen = name; edited = false; fillInstruction(true); update(); } };
  // Another kind keeps the task when it has one, else its first with a checkpoint.
  $('p-kind').addEventListener('click', e => {
    const b = e.target.closest('button[data-kind]');
    if (!b || b.disabled) return;
    const s = store.snap && store.snap.arm_station && store.snap.arm_station.station, ops = models(s);
    const names = Object.keys(ops).filter(name => split(name).kind === b.dataset.kind);
    choose(names.find(name => split(name).task === split(chosen).task) || names.find(name => ops[name]) || names[0]);
  });
  $('p-task').addEventListener('click', e => { const b = e.target.closest('button[data-model]'); if (b && !b.disabled) choose(b.dataset.model); });
  $('p-instr').addEventListener('input', e => { instruction = e.target.value; edited = true; });
  $('p-load').addEventListener('click', load);
  $('p-release').addEventListener('click', () => {
    if (confirm(T('Turn the arms\' torque off? Hold them: they fall under their own weight.', '断开机械臂力矩？请先扶住机械臂：断力后它们会因重力落下。'))) armAction('arm_release');
  });
  $('p-gostow').addEventListener('click', () => {
    if (confirm(T('Move both arms to the stow pose now?\nThey move in a straight line in joint space, with no path planning. Keep hands away and someone at the emergency stop.', '现在让两条臂回到收起姿态？\n关节直线插值，不做路径规划。手远离机械臂，有人守着急停。'))) armAction('arm_go_stow');
  });
  $('p-stopmove').addEventListener('click', () => send({command: 'STOP'}));
  $('p-teach').addEventListener('click', () => {
    if (confirm(T('Save where both arms are now as the stow pose?', '把两条臂现在的位置保存为收起姿态？'))) armAction('arm_teach_stow');
  });
  $('p-start').addEventListener('click', start);
  $('p-dur-reload').addEventListener('click', loadDurations);
  $('p-durs').addEventListener('click', e => { const b = e.target.closest('button[data-model]'); if (b) saveDuration(b.dataset.model); });
  $('p-durs').addEventListener('keydown', e => { if (e.key === 'Enter' && e.target.dataset.model) saveDuration(e.target.dataset.model); });
  $('p-stop').addEventListener('click', () => send({command: 'STOP'}));
  $('p-unload').addEventListener('click', () => {
    if (confirm(T('Unload the model? The arms go back, then their torque is turned off: they must rest on their own.', '卸载模型？机械臂会先回位，然后断力矩：它们要能自己放稳。'))) send({command: 'UNLOAD'});
  });
}

async function send(body) {
  sending = true; update();
  try { explain(await post('/api/arm/model', body)); } finally { sending = false; update(); }
}

async function armAction(action) {
  sending = true; update();
  try {
    const r = await post('/api/module/action', {action});
    const done = {arm_release: T('Torque off: put the arms on their rests, then save.', '已断力矩：把机械臂摆到收起位置，再点“保存为收起姿态”。'),
      arm_teach_stow: T('Stow pose saved.', '收起姿态已保存。'), arm_go_stow: T('Moving to the stow pose…', '正在回到收起姿态……')};
    if (r.ok && r.success) notice(done[action] || '');
    else explain(r.ok ? {ok: false, error: r.message} : r);
  } finally { sending = false; update(); }
}

function load() {
  if (!confirm(T(`Load the "${modelName(chosen)}" model?\nBoth arms are connected and hold where they are (torque on). They must be in the stow pose now.`, `加载“${modelName(chosen)}”模型？\n两条机械臂会被连上并在原位上力矩保持。它们现在必须在收起姿态。`))) return;
  send({command: 'LOAD', operation: chosen});
}

function start() {
  const seconds = Number($('p-dur').value) || 0;
  if (!confirm(T(`The arms will move now ("${modelName(chosen)}"${seconds ? `, ${seconds} s` : ''}).\nKeep hands away and someone at the emergency stop.`, `机械臂马上开始动作（“${modelName(chosen)}”${seconds ? `，${seconds} 秒` : ''}）。\n手远离机械臂，并有人守在急停旁。`))) return;
  const s = store.snap && store.snap.arm_station && store.snap.arm_station.station;
  const text = fixedSentence(models(s)[chosen]) ? '' : $('p-instr').value.trim();
  send({command: 'START', operation: chosen, instruction: text, duration_s: seconds});
}

// ---- run durations, by task. The arm station answers DURATIONS with
// {durations: {model: s}, targets: {place: model}, operations: {arm
// operation: model}}. Drawn only when read or saved, not on every
// update, so typing is not overwritten.
// Each task's arm step: the place it goes to (target_models) first, else
// its arm operation (policies), as task_fsm.py and the arm station do.
const TASK_ARMS = [
  ['FETCH_TABLE', 'table', 'PICK_TO_TRAY'],
  ['FETCH_BOX', 'box', 'PICK_TO_TRAY'],
  ['TURN_OFF_LIGHT', '', 'TURN_OFF_LIGHT'],
  ['THROW_TRASH', '', 'DROP_TRASH'],
];
let durations = null, durAsked = false, durModel = null;

async function loadDurations() {
  durAsked = true;
  const r = await post('/api/arm/model', {command: 'DURATIONS'});
  if (r.ok) {
    try { durations = JSON.parse(r.message); } catch (e) { durations = null; }
  }
  drawDurations(r.ok ? '' : errorText(r.error || 'FAILED'));
}

async function saveDuration(name) {
  const input = $('p-durs').querySelector(`input[data-model="${CSS.escape(name)}"]`);
  const seconds = Number(input && input.value);
  if (!(seconds >= 1 && seconds <= 600)) { notice(T('Between 1 and 600 s.', '时长要在 1 到 600 秒之间。'), true); return; }
  const r = await post('/api/arm/model', {command: 'SET_DURATION', operation: name, duration_s: seconds});
  if (r.ok) {
    try { durations = JSON.parse(r.message); } catch (e) { /* keep */ }
    notice(T(`${modelName(name)}: ${seconds} s from the next run.`, `${modelName(name)}：下一次推理起运行 ${seconds} 秒。`));
    drawDurations('');
  } else explain(r);
}

function durationRow(title, sub, name, seconds) {
  return `<div class="ready-row"><div>${title}<span>${sub}</span></div>
    <input type="number" min="1" max="600" step="1" value="${Number(seconds)}" data-model="${esc(name)}" style="width:6em"> <span>${T('s', '秒')}</span>
    <button class="btn" data-model="${esc(name)}">${T('Save', '保存')}</button></div>`;
}

function drawDurations(problem) {
  const d = durations && durations.durations;
  if (problem || !d) {
    $('p-durs').innerHTML = `<p class="fine">${problem ? T('Could not read them: ', '读取失败：') + esc(problem) : T('No answer.', '没有回应。')}</p>`;
    return;
  }
  const targets = durations.targets || {}, operations = durations.operations || {};
  const tasks = TASK_ARMS.map(([task, place, op]) => [task, (place && targets[place]) || operations[op] || '']);
  const used = new Set(tasks.map(([, name]) => name).filter(Boolean));
  const rows = tasks.map(([task, name]) => {
    if (!name || !(name in d)) return `<div class="ready-row"><div>${esc(taskName(task))}<span>${durations.following === '' && 'following' in durations
      ? T('no model loaded: tasks use the loaded model', '没有加载模型：任务用已加载的模型') : T('no model', '没有模型')}</span></div></div>`;
    const shared = tasks.filter(([other, n]) => n === name && other !== task).map(([other]) => taskName(other));
    const sub = T('model ', '模型 ') + `<code>${esc(name)}</code>` + (shared.length ? T(` · shared with ${shared.join(', ')}`, ` · 和${shared.join('、')}共用`) : '');
    return durationRow(esc(taskName(task)), sub, name, d[name]);
  });
  const others = Object.keys(d).filter(name => !used.has(name));
  $('p-durs').innerHTML = rows.join('')
    + (others.length ? `<details><summary class="fine">${T(`Other models (${others.length}, no task uses them)`, `其他模型（${others.length} 个，任务里不用）`)}</summary>`
      + others.map(name => durationRow(esc(modelName(name)), `<code>${esc(name)}</code>`, name, d[name])).join('') + '</details>' : '');
}

// The sentence of the first operation that uses the model ('' : the
// model's own, from the arm station's settings).
function fillInstruction(force) {
  const a = store.snap && store.snap.arm_station;
  const op = usedBy(a && a.station, chosen)[0];
  const text = (a && a.instructions && op && a.instructions[op]) || '';
  if (force || (!edited && !instruction)) { instruction = text; $('p-instr').value = text; }
}

const row = (name, sub, tone, text) => `<div class="ready-row"><div>${name}${sub ? `<span>${sub}</span>` : ''}</div><b class="${tone}">${text}</b></div>`;
const num = (v, unit, digits = 0) => v == null || Number.isNaN(v) ? '—' : `${Number(v).toFixed(digits)} ${unit}`;

// The steps as dots: done before the current one, the current one lit.
function flow(m) {
  const state = m.state || 'UNLOADED', now = FLOW.indexOf(state);
  return FLOW.map((step, i) => {
    let tone = 'pending';
    if (state === 'FAILED') tone = i === 0 ? 'failed' : 'skipped';
    else if (state === 'UNLOADING') tone = i === 0 ? 'now' : 'done';
    else if (i < now) tone = 'done';
    else if (i === now) tone = 'now';
    const label = state === 'FAILED' && i === 0 ? modelStateName('FAILED') : state === 'UNLOADING' && i === 0 ? modelStateName('UNLOADING') : modelStateName(step);
    return `<div class="tick ${tone}"><b>${esc(label)}</b><span></span></div>`;
  }).join('');
}

export function update() {
  const a = store.snap && store.snap.arm_station;
  if (!a || !$('p-kind')) return;
  const s = a.station, fresh = s && s.fresh, local = a.mode === 'local';
  const m = (fresh && s.model) || {state: ''};
  // Tasks use the loaded model's family: read the list again when it changes.
  const inUse = ['LOADING', 'READY', 'RUNNING', 'RETURNING'].includes(m.state) ? m.model : '';
  if (fresh && (!durAsked || inUse !== durModel)) { durModel = inUse; loadDurations(); }
  const worker = Boolean(m.state);               // a station with the policy worker
  const state = m.state || 'UNLOADED';
  // Every model on the GPU (preload_models), else the one loaded.
  const gpuHeld = ['READY', 'RUNNING', 'RETURNING', 'UNLOADING'].includes(state);
  const onGpu = !gpuHeld ? [] : m.loaded_models && m.loaded_models.length ? m.loaded_models : m.model ? [m.model] : [];

  // ---- the model picker: the loaded one, else the first with a checkpoint
  const ops = models(s), names = Object.keys(ops);
  if (!chosen || (fresh && !(chosen in ops)) || (m.model && ['RUNNING', 'RETURNING', 'LOADING'].includes(state))) {
    chosen = (m.model in ops && m.model) || names.find(name => ops[name]) || names[0] || '';
  }
  // Left column the kinds (ACT, SmolVLA, SmolVLA FP32...), right the
  // tasks of the chosen kind.
  const busyNow = ['RUNNING', 'RETURNING', 'LOADING', 'UNLOADING'].includes(state);
  const kinds = [...new Set(names.map(name => split(name).kind))];
  const here = split(chosen).kind;
  draw('p-kind', kinds.map(kind => {
    const mine = names.filter(name => split(name).kind === kind);
    const type = (mine.map(name => ops[name]).find(Boolean)) || '';
    const ready = mine.filter(name => ops[name]).length, loadedHere = mine.filter(name => onGpu.includes(name)).length;
    const sub = T(`${ready} of ${mine.length} with a checkpoint`, `${mine.length} 个里 ${ready} 个有权重`) + (loadedHere ? T(' · loaded', ' · 已加载') : '');
    return `<button type="button" role="radio" aria-checked="${kind === here}" class="${kind === here ? 'on' : ''}" data-kind="${esc(kind)}" ${busyNow ? 'disabled' : ''}><b>${esc(kindName(kind, type))}</b><span>${sub}</span></button>`;
  }).join('') || `<p class="fine">${fresh ? T('no models configured', '没有配置模型') : T('station silent', '服务未上报')}</p>`);
  const inKind = names.filter(name => split(name).kind === here);
  const taskRows = [...TASKS.map(task => [task, inKind.find(name => split(name).task === task)]), ...inKind.filter(name => !split(name).task).map(name => ['', name])];
  draw('p-task', !names.length ? '' : taskRows.map(([task, name]) => {
    if (!name) return `<button type="button" disabled><b>${esc(taskLabel(task))}</b><span>${T('no such model', '没有这个模型')}</span></button>`;
    const steps = usedBy(s, name).map(operationName).join(', ');
    const sub = [ops[name] ? esc(ops[name]) : T('no checkpoint', '没有权重'), steps && esc(steps), onGpu.includes(name) && T('loaded', '已加载')].filter(Boolean).join(' · ');
    return `<button type="button" role="radio" aria-checked="${name === chosen}" class="${name === chosen ? 'on' : ''}" data-model="${esc(name)}" title="${esc(name)}" ${busyNow && name !== chosen ? 'disabled' : ''}><b>${esc(task ? taskLabel(task) : name)}</b><span>${sub}</span></button>`;
  }).join(''));
  fillInstruction(false);
  const fixed = fixedSentence(ops[chosen]);
  $('p-instr').disabled = fixed;
  $('p-instr').placeholder = fixed ? T('this model always uses its own sentence (it picks the task)', '这个模型总是用自己的句子（句子决定做哪个任务）')
    : T('empty: the model\'s own sentence', '留空：用模型自己配置的句子');
  if (fixed && $('p-instr').value) { $('p-instr').value = ''; instruction = ''; }

  // ---- state, flow, buttons
  // The tasks of one multi-task checkpoint are one model on the GPU.
  const resident = new Set(onGpu.map(name => fixedSentence(ops[name]) ? 'multi:' + split(name).kind : name)).size;
  const tone = {READY: 'ok', RUNNING: 'busy', RETURNING: 'busy', LOADING: 'busy', UNLOADING: 'busy', FAILED: 'error'}[state] || '';
  $('p-state').textContent = !fresh ? T('station silent', '服务未上报') : modelStateName(state) + (m.model && state !== 'UNLOADED' ? ` · ${modelName(m.model)}` : '')
    + (resident > 1 ? T(` · ${resident} models on the GPU`, ` · 显存里 ${resident} 个模型`) : '');
  $('p-state').className = 'state-tag ' + (fresh ? tone : 'error');
  draw('p-flow', flow(m));

  const thisLoaded = Boolean(chosen) && onGpu.includes(chosen) && ['READY', 'RUNNING', 'RETURNING'].includes(state);
  const otherLoaded = m.model && !onGpu.includes(chosen) && state === 'READY';
  const loadBlock = !fresh ? 'ARM_STATION_UNAVAILABLE' : !ops[chosen] ? 'NO_POLICY'
    : ['LOADING', 'RUNNING', 'RETURNING', 'UNLOADING'].includes(state) ? 'ARM_BUSY'
    : thisLoaded ? '' : m.load_blocker;
  const startBlock = !fresh ? 'ARM_STATION_UNAVAILABLE' : !thisLoaded ? 'NOT_LOADED' : m.start_blocker;
  $('p-load').textContent = otherLoaded ? T('Switch to this model', '换成这个模型') : T('Load model', '加载模型');
  $('p-load').className = 'btn' + (state === 'UNLOADED' || state === 'FAILED' || otherLoaded ? ' primary' : '');
  $('p-load').disabled = sending || !worker || thisLoaded || Boolean(loadBlock);
  $('p-start').disabled = sending || !worker || state !== 'READY' || Boolean(startBlock);
  $('p-stop').disabled = sending || state !== 'RUNNING';
  $('p-unload').disabled = sending || !['READY', 'RUNNING', 'FAILED'].includes(state);
  // Teaching needs the servo boards: not while a model holds them.
  const moving = fresh && s.state === 'MOVING';
  const free = fresh && ['UNLOADED', 'FAILED', ''].includes(m.state) && !['HOLDING', 'MOVING'].includes(s.state);
  $('p-release').disabled = $('p-teach').disabled = sending || !free;
  $('p-gostow').disabled = sending || !free || !s.stow_pose_set || s.estop_latched;
  $('p-stopmove').disabled = !moving;
  draw('p-stow', !fresh ? '' : (moving ? `<div class="callout busy"><b>${T('Moving to the stow pose…', '正在回到收起姿态……')}</b><span>${T('Stop holds the arms where they are.', '点“停止”会让机械臂停在原位保持。')}</span></div>` : '')
    + (!moving && free && s.detail && /move/.test(s.detail) ? `<div class="callout warn"><span>${esc(s.detail)}</span></div>` : '')
    + row(T('Stow pose', '收起姿态'), free || moving ? '' : T('unload the model to teach or move', '卸载模型后才能示教或回位'), s.stow_pose_set ? 'ok' : 'warn', s.stow_pose_set ? T('set', '已设置') : T('not set', '没设置'))
    + row(T('Arms in it now', '机械臂现在在收起位置'), '', s.arms_stowed ? 'ok' : s.arms_stowed == null ? 'off' : 'warn', s.arms_stowed == null ? T('not known', '未知') : s.arms_stowed ? T('yes', '是') : T('no', '否')));

  // Why the next step is not possible, in words.
  let why = '';
  if (fresh && !worker) why = T('This arm station has no policy worker (an older arm-station branch): only whole operations can be tried (Manual).', '这个 arm_station 没有常驻推理进程（旧版 arm-station 分支）：只能在“手动”页试跑整个动作。');
  else if (!fresh) why = errorText('ARM_STATION_UNAVAILABLE');
  else if (state === 'FAILED') why = T('The policy failed: ', '策略出错：') + esc(s.detail || '') + T(' Unload it, then load again.', ' 先卸载，再重新加载。');
  else if (!thisLoaded && loadBlock && loadBlock !== 'ARM_BUSY') why = T('Cannot load: ', '不能加载：') + esc(errorText(loadBlock));
  else if (state === 'READY' && thisLoaded && startBlock) why = T('Cannot start: ', '不能开始：') + esc(errorText(startBlock));
  draw('p-why', why ? `<div class="callout ${state === 'FAILED' ? 'error' : 'warn'}"><span>${why}</span></div>` : '');

  // The run in progress, or the last result.
  let run = '';
  if (state === 'RUNNING') {
    const total = m.duration_s || 0, done = m.elapsed_s || 0;
    const pct = total > 0 ? Math.min(100, done / total * 100) : 0;
    run = `<div class="meter"><i style="width:${pct.toFixed(1)}%"></i></div>
      <p class="fine first">${T(`Running ${done.toFixed(0)} s${total ? ` of ${total.toFixed(0)} s` : ''}`, `已运行 ${done.toFixed(0)} 秒${total ? `，共 ${total.toFixed(0)} 秒` : ''}`)} · “${esc(m.instruction || '')}”${s.detail ? ` · ${esc(s.detail)}` : ''}</p>`;
  } else if (state === 'RETURNING') {
    run = `<p class="fine first">${T('The run is over: the arms are going back to where they were at loading.', '推理结束：机械臂正在回到加载时的位置。')}</p>`;
  } else if (state === 'LOADING') {
    run = `<p class="fine first">${T('Loading the checkpoint and connecting the arms… (the first time can take a minute)', '正在加载模型并连接机械臂……（第一次可能要一分钟）')}</p>`;
  } else if (fresh && state === 'READY' && /^task done/.test(s.detail || '')) {
    // ACT Multi's done check ended the last run before its time was up.
    run = `<p class="fine first">${T('Last run: the task was done, so it ended early.', '上一次推理：检测到任务完成，提前结束。')}</p>`;
  } else if (fresh && s.last) {
    run = `<p class="fine first">${T('Last task operation: ', '上一个任务动作：')}${esc(operationName(s.last.operation))} · ${s.last.success ? T('done', '完成') : esc(errorText(s.last.error || 'FAILED'))}</p>`;
  }
  draw('p-run', run);

  // ---- resources
  const loaded = ['READY', 'RUNNING', 'RETURNING'].includes(state);
  draw('p-res', !fresh || !worker ? '' : [
    [T('Model', '模型'), loaded ? `${esc(modelName(m.model))} · ${esc(m.policy_type)}` : modelStateName(state)],
    [T('Load time', '加载耗时'), num(m.load_s, T('s', '秒'), 1)],
    [T('GPU memory', '显存'), loaded ? num(m.gpu_mb, 'MB') : '—'],
    [T('Process memory', '进程内存'), loaded ? num(m.rss_mb, 'MB') : '—'],
    [T('CPU', 'CPU'), loaded ? `${num(m.cpu_percent, '%')} ${T('of one core', '（单核）')}` : '—'],
    [T('Inference', '单次推理'), state === 'RUNNING' && m.inference_ms ? num(m.inference_ms, 'ms', 0) : '—'],
    [T('Inference rate', '推理频率'), state === 'RUNNING' ? num(m.inference_hz, 'Hz', 2) : '—'],
    [T('Arm commands', '控制频率'), state === 'RUNNING' ? num(m.control_hz, 'Hz', 0) : '—'],
  ].map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join(''));
  $('p-res-note').textContent = loaded ? T('The policy predicts a chunk of actions at a time: the inference rate is how often, the arm commands go out at the control rate (30 Hz).', '策略一次预测一段动作：推理频率是多久推理一次，控制指令按控制频率（30 Hz）下发。') : '';

  // ---- link
  $('p-link-title').textContent = local ? T('Arm station (this Jetson)', '机械臂服务（本机）') : T('Link to the arm Jetson', '到机械臂 Jetson 的链路');
  const ping = a.ping == null ? ['off', T('checking', '检测中')] : a.ping ? ['ok', T('answers', '能 ping 通')] : ['error', T('no answer', 'ping 不通')];
  let link = (local ? '' : row(T('Network', '网络'), esc(a.host), ...ping))
    + row(T('Status', '状态上报'), '/arm_station/status',
      fresh ? 'ok' : 'error',
      fresh ? T('arriving', '在收到') : s ? T(`silent for ${s.age_s.toFixed(0)} s`, `已 ${s.age_s.toFixed(0)} 秒没收到`) : T('never seen', '从没收到'));
  if (fresh) {
    link += row(T('Heartbeat from here', '这边的心跳'), '/robot/state', s.main_link_ok ? 'ok' : 'error', s.main_link_ok ? T('arrives', '收得到') : T('missing', '收不到'))
      + (local ? '' : row(T('Clock difference', '时钟差'), '', s.skew_s != null && Math.abs(s.skew_s) > 0.5 ? 'warn' : 'ok', s.skew_s == null ? '—' : `${s.skew_s >= 0 ? '+' : ''}${s.skew_s.toFixed(2)} s`))
      + row(T('Emergency hold', '急停保持'), '', s.estop_latched ? 'error' : 'ok', s.estop_latched ? T('latched', '已锁定') : T('clear', '未触发'));
  }
  if (!local && a.mode !== 'remote') link = `<p class="fine first">${T(`Not started with arm:=local or arm:=remote (now: ${esc(a.mode)}).`, `没有用 arm:=local 或 arm:=remote 启动（现在是 ${esc(a.mode)}）。`)}</p>` + link;
  draw('p-link', link);

  if (!fresh) {
    draw('p-arm', `<p class="fine">${T('Nothing known until the arm station reports.', 'arm_station 上报之前什么都不知道。')}</p>`);
    draw('p-ops', '');
    return;
  }
  const held = loaded || state === 'LOADING';
  const armText = side => { const x = s.arms[side]; return !x.connected ? ['error', T('not connected', '没接上')] : held ? ['ok', T('held by the policy', '由策略持有')] : s.check_age_s == null ? ['warn', T('connected, not checked', '接上了，还没检测')] : x.responding ? ['ok', T('servos answer', '舵机有应答')] : ['error', T('servos silent', '舵机没应答')]; };
  draw('p-arm', row(T('Left arm', '左臂'), '', ...armText('left')) + row(T('Right arm', '右臂'), '', ...armText('right'))
    + row(T('Left wrist camera', '左腕相机'), '', s.wrist.left ? 'ok' : 'error', s.wrist.left ? T('connected', '已连接') : T('not connected', '没连接'))
    + row(T('Right wrist camera', '右腕相机'), '', s.wrist.right ? 'ok' : 'error', s.wrist.right ? T('connected', '已连接') : T('not connected', '没连接'))
    + row(T('Head pictures', '头部画面'), T(`sent ${a.head_sent_hz} Hz`, `发送 ${a.head_sent_hz} Hz`), s.head_hz >= 5 ? 'ok' : s.head_hz > 0 ? 'warn' : 'error', T(`${s.head_hz} Hz arrive`, `到达 ${s.head_hz} Hz`))
    + row(T('Arms stowed', '已收臂'), held ? T('at the pose of the load', '在加载时的位置') : s.check_age_s == null ? '' : T(`checked ${s.check_age_s.toFixed(0)} s ago`, `${s.check_age_s.toFixed(0)} 秒前检测`), s.arms_stowed ? 'ok' : s.arms_stowed == null ? 'off' : 'warn', s.arms_stowed == null ? T('not known', '未知') : s.arms_stowed ? T('yes', '是') : T('no', '否'))
    + row(T('Stow pose', '收起姿态'), '', s.stow_pose_set ? 'ok' : 'warn', s.stow_pose_set ? T('set', '已设置') : T('not set', '没设置')));
  const unused = Object.keys(OPERATION_NAMES).filter(op => !(s.operation_models || {})[op]);
  draw('p-ops', (names.map(name => {
    const tasks = usedBy(s, name);
    const sub = tasks.length ? T('task step: ', '任务步骤：') + tasks.map(op => `${esc(operationName(op))} <code>${op}</code>`).join(', ') : T('not used by a task step', '任务里不用');
    const left = (m.skipped || {})[name];
    return row(esc(modelName(name)) + (onGpu.includes(name) ? T(' · loaded', ' · 已加载') : left ? T(' · left out', ' · 没加载') : ''), left ? esc(left) : sub, ops[name] ? 'ok' : 'off', ops[name] ? esc(ops[name]) : T('no checkpoint', '没有权重'));
  }).join('') || `<p class="fine">${T('No models configured', '没有配置模型')}</p>`)
    + unused.map(op => row(esc(operationName(op)), `<code>${op}</code>`, 'off', T('no model', '没有模型'))).join(''));
}
