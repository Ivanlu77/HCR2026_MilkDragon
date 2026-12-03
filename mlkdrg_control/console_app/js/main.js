// The frame of the page: polls the backend, shows the top bar, switches
// between the workspaces and owns the two stop buttons.
import {$, S, T, active, choice, explain, language, notice, post, redrawAll, setLanguage, stateTone, stateWords, store} from './core.js';
import * as run from './run.js';
import * as tasks from './tasks.js';
import * as map from './map.js';
import * as manual from './manual.js';
import * as policy from './policy.js';
import * as jetson from './jetson.js';
import * as data from './data.js';
import * as debug from './debug.js';
import * as system from './system.js';
import * as camera from './camera.js';
import * as tools from './tools.js';
import * as drive from './drive.js';
import {ICONS} from './icons.js';

const VIEWS = {run, tasks, map, manual, policy, jetson, data, debug, system};
const TAB_NAMES = {
  run: ['Run', '运行'], tasks: ['Tasks', '任务调试'], map: ['Map', '地图'], manual: ['Manual', '手动与示教'], policy: ['Arm', '机械臂'], jetson: ['Jetson', 'Jetson'], data: ['Data', '数据采集'], debug: ['Debug', '模块调试'], system: ['System', '系统'],
};
// What each workspace is for, under its title.
const TAB_SUBS = {
  run: ['One task, from the wake word to home', '一次任务，从唤醒词到回原点'], tasks: ['Choose the task, set breakpoints, start part-way', '指定任务、设暂停点、从中间开始'],
  map: ['Map sets, places, driving there, driving by hand', '地图集、路点、开过去、手动开车'], manual: ['Drive by hand, line up with an object, try an arm operation', '手动开底盘、对准物体、试跑机械臂动作'],
  policy: ['The arm Jetson: link, arms, wrist cameras, policies', '机械臂 Jetson：链路、机械臂、腕部相机、策略'],
  jetson: ['The arm Jetson itself: CPU, memory, GPU, temperatures, power, models', '机械臂 Jetson 本身：CPU、内存、GPU、温度、功耗、模型'],
  data: ['Record training data: by hand with the leader arms, or DAgger', '采集训练数据：主臂示教，或 DAgger 边推理边纠正'],
  debug: ['One module at a time: its nodes, topics, parameters and log', '一次看一个模块：节点、话题、参数和日志'], system: ['What is running, launch settings, calibration, log', '运行状态、启动配置、校准、日志'],
};
let current = '', lastEvent = 0, adopted = false;

function show(name) {
  if (!VIEWS[name]) name = 'run';
  if (name === current) return;
  if (current && VIEWS[current].leave) VIEWS[current].leave();
  current = name;
  for (const key of Object.keys(VIEWS)) $('view-' + key).hidden = key !== name;
  for (const a of $('tabs').children) a.setAttribute('aria-current', a.dataset.view === name ? 'page' : 'false');
  if (VIEWS[name].enter) VIEWS[name].enter();
  titles();
  render();
}

function titles() {
  if (!current) return;
  $('view-title').textContent = T(...TAB_NAMES[current]);
  $('view-sub').textContent = T(...TAB_SUBS[current]);
}

function words() {
  document.documentElement.lang = language() === 'zh' ? 'zh-CN' : 'en';
  for (const b of $('lang').children) b.classList.toggle('on', b.dataset.lang === language());
  for (const a of $('tabs').children) a.innerHTML = ICONS[a.dataset.view] + `<span>${T(...TAB_NAMES[a.dataset.view])}</span>`;
  titles(); tools.reset();
  $('stop').textContent = T('Stop', '停止');
  $('stop').title = T('Stop everything now. The robot can be used again straight after.', '立刻全部停下。之后可以马上继续使用。');
  $('estop').textContent = T('E-stop', '急停');
  $('estop').title = T('Emergency stop: stays stopped until released here. The arm Jetson holds the arms where they are.', '急停：一直保持停止，直到在这里解除。机械臂 Jetson 会让机械臂停在原位保持。');
  $('estop-release').textContent = T('Release', '解除急停');
  drive.build();
  for (const view of Object.values(VIEWS)) view.build();
  redrawAll();
  // The views were rebuilt empty: put the drive panel back in the shown one.
  if (current && VIEWS[current].enter) VIEWS[current].enter();
}

// CPU and memory of the robot's computer, in the top bar.
function gauge(id, label, percent) {
  const known = typeof percent === 'number';
  $(id).className = 'gauge' + (!known ? ' off' : percent >= 90 ? ' error' : percent >= 75 ? ' warn' : '');
  $(id).querySelector('.meter i').style.height = (known ? Math.min(100, percent) : 0) + '%';
  $(id).lastElementChild.textContent = `${label} ${known ? Math.round(percent) + '%' : '—'}`;
}
function loads() {
  const load = (store.connected && store.snap && store.snap.load) || {};
  const gb = bytes => (bytes / 1024 ** 3).toFixed(1);
  gauge('load-cpu', 'CPU', load.cpu_percent);
  gauge('load-mem', T('Mem', '内存'), load.mem_percent);
  // The arm Jetson next to it, while it reports (/arm_jetson/system).
  const j = jetson.headline(), seen = store.snap && store.snap.jetson && store.snap.jetson.seen;
  $('chip-jetson').hidden = !seen;
  if (seen) {
    gauge('jet-cpu', 'CPU', j ? j.cpu : undefined);
    gauge('jet-gpu', 'GPU', j ? j.gpu : undefined);
    $('chip-jetson').classList.toggle('stale', !j);
    $('chip-jetson').title = j ? T(`The arm Jetson. Memory ${j.mem == null ? '—' : Math.round(j.mem) + '%'}, hottest ${j.hot < 0 ? '—' : j.hot.toFixed(0) + ' °C'}. Click for everything.`, `机械臂 Jetson。内存 ${j.mem == null ? '—' : Math.round(j.mem) + '%'}，最高温度 ${j.hot < 0 ? '—' : j.hot.toFixed(0) + ' °C'}。点开看全部。`)
      : T('The arm Jetson has stopped reporting.', '机械臂 Jetson 停止上报了。');
  }
  $('chip-load').title = T(`The robot's computer. CPU: all ${load.cores || '?'} cores together.`, `机器人电脑。CPU：${load.cores || '?'} 个核合计。`)
    + (load.mem_total ? T(` Memory: ${gb(load.mem_used)} of ${gb(load.mem_total)} GB in use.`, ` 内存：已用 ${gb(load.mem_used)} / ${gb(load.mem_total)} GB。`) : '');
}

function header() {
  const snap = store.snap, link = $('chip-link');
  loads();
  if (!store.connected || !snap) {
    link.firstElementChild.className = 'dot error';
    link.lastElementChild.textContent = T('Console backend not answering', '控制台后端没有应答');
    return;
  }
  const all = snap.checks.hardware.concat(snap.checks.software);
  const count = status => all.filter(c => c.status === status).length;
  link.firstElementChild.className = 'dot ' + (count('error') ? 'error' : count('warn') ? 'warn' : 'ok');
  link.lastElementChild.textContent = T(`Modules ${count('ok')}/${all.length} ready`, `模块 ${count('ok')}/${all.length} 就绪`)
    + (count('error') ? T(` · ${count('error')} failed`, ` · ${count('error')} 项故障`) : '');
  const motors = $('chip-motors'), base = all.find(c => c.id === 'base');
  if (!base || base.status !== 'ok') { motors.textContent = S('Base not running'); motors.className = 'chip'; }
  else if (snap.hardware_enabled) { motors.textContent = T('Motors live', '电机已上电'); motors.className = 'chip armed'; }
  else { motors.textContent = T('Dry run: motors off', '演练：电机不动'); motors.className = 'chip'; }
  // Localize first, then call the robot: Start waits for this.
  const loc = $('chip-loc'), located = !!snap.localized;
  loc.firstElementChild.className = 'dot ' + (located ? 'ok' : 'warn');
  loc.lastElementChild.textContent = located ? T('Localized', '已定位') : T('Localizing…', '定位中…');
  loc.title = located ? '' : T('Not yet matched against the map: turn the camera towards a mapped part of the room. Start waits for this.', '还没和地图匹配上：让相机对着建图时看过的地方慢慢转。定位好之前不能开始任务。');
  const state = snap.task.state, pill = $('chip-state');
  pill.firstElementChild.className = 'dot ' + ({error: 'error', warn: 'warn', ok: 'ok', busy: 'ok', idle: 'ok'}[stateTone(state)] || '');
  pill.lastElementChild.textContent = stateWords(state).short;
  // The emergency stop is shown for as long as it is latched.
  const safety = snap.safety || {};
  $('estop-banner').hidden = !safety.estop;
  $('estop-banner').firstElementChild.textContent = T(
    'EMERGENCY STOP is on. Nothing will move until it is released. The arm Jetson holds the arms where they are.',
    '急停已锁定。解除之前什么都不会动。机械臂 Jetson 会让机械臂停在原位保持。');
  $('estop').disabled = !!safety.estop;
  document.body.classList.toggle('stopped', !!safety.stop_active);
  document.body.dataset.tone = stateTone(state);
}

function render() {
  if (!store.flows || !store.snap) return;
  header();
  if (current) VIEWS[current].update();
  camera.update();
}

async function poll() {
  try {
    if (!store.flows) store.flows = await (await fetch('/api/flows')).json();
    const next = await (await fetch('/api/state?after=' + lastEvent)).json();
    const first = store.snap === null;
    store.snap = next; store.connected = true;
    for (const e of next.events) lastEvent = Math.max(lastEvent, e.id);
    if (!active()) store.sawInteraction = false;
    else if (!next.task.task_type || next.task.step === 'listen') store.sawInteraction = true;
    // On first contact with a running task, show its breakpoints and how
    // its command is understood, not the ones saved in the browser.
    if (!adopted && next.task.state) {
      adopted = true;
      if (active()) {
        const p = next.debug.pause_after;
        choice.all = p.includes('all'); if (!choice.all) choice.bp = p;
        choice.startAt = next.debug.start_at;
        const u = next.understand;
        if (u.mode) { choice.understand = u.mode === 'llm' ? 'llm' : 'manual'; if (u.task) { choice.task = u.task; choice.object = u.object; } }
        tasks.syncInputs();
      }
    }
    system.addEvents(next.events, first);
    render();
  } catch (e) {
    store.connected = false; header();
  }
  setTimeout(poll, 500);
}

$('lang').addEventListener('click', e => { const b = e.target.closest('[data-lang]'); if (b) { setLanguage(b.dataset.lang); words(); render(); } });
// #debug/arm_link: a workspace, and what to open in it.
function route() {
  const [name, sub] = location.hash.slice(1).split('/');
  show(name);
  if (sub && VIEWS[current] && VIEWS[current].route) VIEWS[current].route(sub);
}
window.addEventListener('hashchange', route);

// ---- the two stop buttons: no confirmation, they act at once ----
$('stop').addEventListener('click', async () => {
  drive.release();
  const reply = await post('/api/stop');
  if (reply.ok) notice(reply.handled_by_safety_stop ? T('Stopped.', '已停止。')
    : T('Stop sent, but the safety stop node is not running: only the task and the drives started from this page were stopped.', '已发送停止，但安全停止节点没有运行：只停下了任务和从本页发起的行驶。'), !reply.handled_by_safety_stop);
  else explain(reply);
});
$('estop').addEventListener('click', async () => {
  drive.release();
  const reply = await post('/api/estop', {on: true});
  if (reply.ok && !reply.handled_by_safety_stop) notice(T('Emergency stop sent, but the safety stop node is not running: cut the power if the robot is still moving.', '已发送急停，但安全停止节点没有运行：如果机器人还在动，请直接断电。'), true);
  else explain(reply);
});
$('estop-release').addEventListener('click', async () => {
  if (!confirm(T('Release the emergency stop?\nMake sure the robot and the area around it are safe.', '解除急停？\n请确认机器人和周围环境是安全的。'))) return;
  explain(await post('/api/estop', {on: false}));
});

words();
if (location.hash.length > 1) route(); else show('run');
poll();
