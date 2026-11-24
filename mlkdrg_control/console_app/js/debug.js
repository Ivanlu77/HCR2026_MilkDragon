// Debug: one module at a time. What its nodes publish and listen to
// (from the ROS graph, with rate, size and the latest message), what
// they serve, their parameters and their log. For the arm Jetson link,
// also everything this Jetson gives the arm Jetson.
import {$, S, T, checkIndex, draw, esc, explain, forget, notice, operationName, post, store} from './core.js';
import * as camera from './camera.js';
import * as voicetest from './voicetest.js';

const PAGES = {run: ['Run', '运行'], tasks: ['Tasks', '任务调试'], map: ['Map', '地图'], manual: ['Manual', '手动与示教'], policy: ['Arm', '机械臂'], system: ['System', '系统']};
const ACTIONS = {arm_check: [['Read the arms now', '现在读一次机械臂'], ['The arm Jetson reads both arms\' joints (no torque change) and reports whether they are stowed. Takes a few seconds.', '机械臂 Jetson 读一次两条臂的关节（不改变力矩），并报告是否已收起。要几秒钟。']]};
let module = '', detail = null, timer = 0, busy = false, camFor = '', entered = false;
const opened = new Set();       // topics whose latest message is shown
let wantParams = false, paramFilter = '';
try { module = localStorage.getItem('mlkdrg-debug-module') || ''; } catch (e) { /* private mode */ }

export function build() {
  $('view-debug').innerHTML = `
  <div class="cols">
    <div class="col narrow">
      <div class="card">
        <h2>${T('Modules', '模块')}</h2>
        <div id="d-list" class="mod-list" role="listbox" aria-label="${T('Modules', '模块')}"></div>
        <p class="fine">${T('Each module is found in the ROS graph from its nodes, so this shows what really runs, not what should.', '每个模块都按它的节点从 ROS 图里查出来，所以这里显示的是实际在跑的东西，而不是应该在跑的。')}</p>
      </div>
    </div>
    <div class="col wide">
      <div class="card">
        <div class="card-head"><h2 id="d-title"></h2><span id="d-page"></span></div>
        <div id="d-nodes"></div>
        <div id="d-checks"></div>
        <div id="d-acts" class="btn-row"></div>
      </div>
      <div class="card" id="d-voice-card" hidden></div>
      <div class="card" id="d-arm-card" hidden>
        <h2>${T('What the arm Jetson gets from here', '这台发给机械臂 Jetson 的内容')}</h2>
        <div id="d-arm"></div>
      </div>
      <div class="card" id="d-cam-card" hidden><div id="d-cam"></div></div>
      <div class="card">
        <div class="card-head"><h2>${T('Topics', '话题')}</h2><span class="fine">${T('→ in: the module listens · out →: it publishes. Click a row for its latest message.', '→ 入：模块订阅 · 出 →：模块发布。点一行看最新一条消息。')}</span></div>
        <div id="d-topics"></div>
      </div>
      <div class="two-cards">
        <div class="card"><h2>${T('Services and actions', '服务与动作')}</h2><div id="d-services"></div></div>
        <div class="card">
          <div class="card-head"><h2>${T('Parameters', '参数')}</h2>
            <input type="text" id="d-pfilter" placeholder="${T('Filter', '筛选')}" aria-label="${T('Filter the parameters', '筛选参数')}">
            <button class="btn small" id="d-params"></button></div>
          <div id="d-paramlist"></div>
        </div>
      </div>
      <div class="card">
        <h2>${T('Log of its nodes', '它的节点日志')}</h2>
        <div id="d-log" class="log"></div>
      </div>
    </div>
  </div>`;
  $('d-pfilter').value = paramFilter;
  $('d-list').addEventListener('click', e => { const b = e.target.closest('[data-module]'); if (b) pick(b.dataset.module); });
  $('d-topics').addEventListener('click', e => {
    const r = e.target.closest('[data-topic]'); if (!r) return;
    const topic = r.dataset.topic;
    if (opened.has(topic)) opened.delete(topic); else opened.add(topic);
    fetchNow();
  });
  $('d-params').addEventListener('click', () => { wantParams = !wantParams; forget('d-paramlist'); fetchNow(); });
  $('d-pfilter').addEventListener('input', e => { paramFilter = e.target.value.trim().toLowerCase(); render(); });
  $('d-acts').addEventListener('click', async e => {
    const b = e.target.closest('[data-action]'); if (!b || b.disabled) return;
    b.disabled = true; notice(T('Asking…', '请求中…'));
    const reply = await post('/api/module/action', {action: b.dataset.action});
    b.disabled = false;
    if (reply.ok) notice(`${reply.service}: ${reply.success ? T('done', '成功') : T('refused', '被拒绝')} · ${reply.message}`, !reply.success);
    else if (reply.error === 'SERVICE_UNAVAILABLE') notice(T(`${reply.service} is not there: is the module running?`, `${reply.service} 不存在：模块在运行吗？`), true);
    else if (reply.error === 'SERVICE_TIMEOUT') notice(T(`${reply.service} did not answer in time`, `${reply.service} 没有及时应答`), true);
    else explain(reply);
  });
  camFor = '';
  voicetest.build('d-voice-card');
}

// The wake-word test polls fast, so only while Voice is open and shown.
function voiceTest() {
  const on = entered && module === 'voice';
  $('d-voice-card').hidden = !on;
  if (on) voicetest.start(); else voicetest.stop();
}

// #debug/<module> opens that module (links from the other workspaces).
export function route(sub) { if (mods().some(m => m.id === sub) || !store.snap) pick(sub); }

function pick(id) {
  if (id === module) return;
  module = id; detail = null; opened.clear(); wantParams = false;
  try { localStorage.setItem('mlkdrg-debug-module', id); } catch (e) { /* private mode */ }
  if (location.hash !== '#debug/' + id) history.replaceState(null, '', '#debug/' + id);
  for (const key of ['d-topics', 'd-services', 'd-paramlist', 'd-log', 'd-arm', 'd-nodes', 'd-checks', 'd-acts']) forget(key);
  render(); fetchNow(); voiceTest();
}

async function fetchNow() {
  if (!module || busy) return;
  busy = true;
  try {
    const r = await fetch(`/api/module?id=${encodeURIComponent(module)}&open=${encodeURIComponent([...opened].join(','))}&params=${wantParams ? 1 : 0}`);
    const reply = await r.json();
    if (reply.id === module) detail = reply;
  } catch (e) { /* the frame shows the backend is gone */ }
  busy = false;
  render();
}

export function enter() { clearInterval(timer); timer = setInterval(fetchNow, 1000); fetchNow(); entered = true; voiceTest(); }
export function leave() { clearInterval(timer); timer = 0; entered = false; voiceTest(); }

const mods = () => (store.snap && store.snap.modules) || [];
const num = (v, digits = 0) => v == null ? '—' : Number(v).toFixed(digits);
const shortType = type => String(type).replace('/msg/', '/');
const row = (name, sub, tone, text) => `<div class="ready-row"><div>${name}${sub ? `<span>${sub}</span>` : ''}</div><b class="${tone}">${text}</b></div>`;

export function update() { render(); }

function render() {
  const list = mods();
  if (!list.length) return;
  if (!list.some(m => m.id === module)) { module = list[0].id; voiceTest(); }
  const m = list.find(x => x.id === module);
  draw('d-list', list.map(x => `<button data-module="${x.id}" class="${x.id === module ? 'on' : ''}" role="option" aria-selected="${x.id === module}">
    <span class="dot ${x.status}"></span><span>${esc(S(x.name))}</span></button>`).join(''));
  $('d-title').textContent = S(m.name);
  draw('d-page', PAGES[m.page] ? `<a href="#${m.page}">${T('Try it on the ', '到“')}${T(...PAGES[m.page])}${T(' page', '”页试')}</a>` : '');

  // ---- nodes, checks, test buttons
  const nodes = detail ? detail.nodes : [];
  const anyRunning = nodes.some(n => n.running);
  draw('d-nodes', `<div class="node-chips">${nodes.map(n => `<span class="chip ${n.running ? '' : 'off'}"><span class="dot ${n.running ? 'ok' : ''}"></span><code>${esc(n.name)}</code></span>`).join('')}</div>`
    + (detail && !anyRunning ? `<div class="callout"><b>${T('None of its nodes is running', '它的节点一个都没在运行')}</b><span>${esc(S(m.start))}</span></div>` : ''));
  const index = checkIndex();
  draw('d-checks', m.checks.filter(c => index[c]).map(c => { const x = index[c]; return `<div class="check ${x.status}"><span class="dot ${x.status}"></span><span class="name">${esc(S(x.name))}</span>
    <span class="detail">${esc(S(x.detail))}</span>${x.hint && x.status !== 'ok' ? `<span class="hint">${esc(S(x.hint))}</span>` : ''}</div>`; }).join(''));
  draw('d-acts', m.actions.map(a => `<button class="btn" data-action="${a}" title="${esc(T(...ACTIONS[a][1]))}">${esc(T(...ACTIONS[a][0]))}</button>`).join(''));

  // ---- the camera of the module, mounted once per module
  $('d-cam-card').hidden = !m.cameras.length;
  if (m.cameras.length && camFor !== m.id) { camFor = m.id; camera.mount('d-cam', m.cameras); }

  // ---- the arm Jetson link: what goes over the cable
  $('d-arm-card').hidden = m.id !== 'arm_link';
  if (m.id === 'arm_link' && detail && detail.arm) draw('d-arm', armLink(detail.arm));

  if (!detail) { draw('d-topics', `<p class="fine">${T('Reading the ROS graph…', '正在读 ROS 图…')}</p>`); return; }
  draw('d-topics', topics(detail.topics));
  draw('d-services', detail.services.concat(detail.actions.map(a => ({...a, action: true}))).map(s =>
    `<div class="svc"><span class="tag">${s.action ? T('action', '动作') : T('service', '服务')} · ${s.role === 'server' ? T('serves', '提供') : T('calls', '调用')}</span><code>${esc(s.name)}</code></div>`).join('')
    || `<p class="fine">${T('None.', '没有。')}</p>`);
  $('d-params').textContent = wantParams ? T('Stop reading', '停止读取') : T('Read', '读取');
  draw('d-paramlist', !wantParams ? `<p class="fine">${T('Read the parameters of its running nodes (refreshed every 15 s).', '读取它在运行的节点的参数（每 15 秒刷新）。')}</p>` : params(detail.parameters));
  const log = $('d-log'), stick = log.scrollHeight - log.scrollTop - log.clientHeight < 40;
  draw('d-log', detail.logs.map(e => `<div><span class="t">${new Date(e.time * 1000).toLocaleTimeString('zh-CN', {hour12: false})}</span> <span class="src">${esc(e.node)}</span> <span class="${e.level}">${esc(e.text)}</span></div>`).join('')
    || `<p class="fine">${T('Nothing logged since the console started.', '控制台启动以来没有日志。')}</p>`);
  if (stick) log.scrollTop = log.scrollHeight;
}

// One row per topic: direction, rate, size, who is on the other side.
function topics(list) {
  if (!list.length) return `<p class="fine">${T('No topics: none of its nodes is running.', '没有话题：它的节点都没在运行。')}</p>`;
  const order = t => t.roles.includes('in') && !t.roles.includes('out') ? 0 : t.roles.includes('out') && !t.roles.includes('in') ? 1 : 2;
  return `<div class="topics">` + [...list].sort((a, b) => order(a) - order(b) || a.topic.localeCompare(b.topic)).map(t => {
    const input = t.roles.includes('in'), output = t.roles.includes('out');
    // An input nobody publishes, or one that is silent, is where to look.
    const tone = input && !output && !t.publishers.length ? 'error'
      : t.listened && t.age_s == null ? 'warn' : t.listened ? 'ok' : '';
    const other = input && !output ? (t.publishers.length ? T('from ', '来自 ') + t.publishers.join(', ') : T('nobody publishes it', '没人发布'))
      : (t.subscribers.length ? T('to ', '发给 ') + t.subscribers.join(', ') : T('nobody listens', '没人订阅'));
    const rate = t.listened ? (t.age_s == null ? T('nothing yet', '还没收到') : `${num(t.hz, t.hz < 10 ? 1 : 0)} Hz · ${num(t.kbps, t.kbps < 10 ? 1 : 0)} kB/s`
      + (t.hz === 0 ? T(` · last ${num(t.age_s, 1)} s ago`, ` · ${num(t.age_s, 1)} 秒前`) : '')) : esc(S(t.why || ''));
    const open = opened.has(t.topic);
    return `<div class="topic ${tone} ${open ? 'open' : ''}" data-topic="${esc(t.topic)}" role="button" tabindex="0" aria-expanded="${open}">
      <span class="dot ${tone}"></span>
      <div class="what"><code class="name">${input && !output ? T('in ', '入 ') : output && !input ? T('out ', '出 ') : ''}${esc(t.topic)}</code><span>${esc(shortType(t.type))} · ${esc(other)}</span></div>
      <b>${rate}</b></div>`
      + (open ? `<pre class="msg">${t.latest == null ? esc(t.listened ? T('No message yet.', '还没有消息。') : T('Listening…', '正在订阅…')) : esc(JSON.stringify(t.latest, null, 2))}</pre>` : '');
  }).join('') + `</div>`;
}

function params(all) {
  const nodes = Object.keys(all);
  if (!nodes.length) return `<p class="fine">${T('Asking the nodes…', '正在问节点…')}</p>`;
  return nodes.map(n => {
    const shown = all[n].filter(([k, v]) => !paramFilter || (k + ' ' + v).toLowerCase().includes(paramFilter));
    return `<h3><code>${esc(n)}</code> <span class="fine">${shown.length}/${all[n].length}</span></h3>
      <dl class="kv params">${shown.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join('')}</dl>`;
  }).join('');
}

// Everything the arm Jetson decides with: the heartbeat and what it
// says, the two stops, the head pictures, the sentences.
function armLink(a) {
  const r = a.robot_state, yes = T('yes', '是'), no = T('no', '否');
  const flag = (v, good) => v == null ? ['off', T('not known', '未知')] : [v === good ? 'ok' : 'warn', v ? yes : no];
  const buf = a.buffers || {values: {}};
  const kb = v => v == null ? '?' : `${Math.round(v / 1024)} kB`;
  return row(T('Heartbeat', '心跳'), '/robot/state · 10 Hz', r ? 'ok' : 'error', r ? T('sent', '在发') : T('not sent: start with arm:=local or arm:=remote', '没在发：用 arm:=local 或 arm:=remote 启动'))
    + (r ? row(T('Base stopped', '底盘已停'), T('the arm only starts with the base still', '底盘不动时机械臂才会开始'), ...flag(r.base_stopped, true))
      + row(T('Safety OK', '安全正常'), '', ...flag(r.safety_ok, true))
      + row(T('Tray', '托盘'), T('from the task flow (no sensor)', '按任务流程推断（没有传感器）'), '', esc(r.tray))
      + row(T('Arms stowed (as told back)', '已收臂（对方回报）'), '', ...flag(r.arms_stowed, true)) : '')
    + row(T('Soft stop', '软停'), '/safety/stop_active', a.stop_active ? 'error' : 'ok', a.stop_active ? T('active', '生效中') : T('clear', '未触发'))
    + row(T('Hard stop', '急停'), '/safety/estop_latched', a.estop ? 'error' : 'ok', a.estop ? T('latched', '已锁定') : T('clear', '未触发'))
    + row(T('Head pictures', '头部画面'), '/arm/head/image/compressed · 640×480 JPEG', a.head_sent_hz >= 5 ? 'ok' : a.head_sent_hz > 0 ? 'warn' : 'error', `${a.head_sent_hz} Hz`)
    + row(T('Socket buffers', '套接字缓冲区'), Object.entries(buf.values).map(([k, v]) => `${k.replace('net.core.', '')} ${kb(v)}`).join(', ')
      + T(`; under ${kb(buf.advice)} pictures get lost (docs/ARM_JETSON.md)`, `；低于 ${kb(buf.advice)} 会丢画面（见 docs/ARM_JETSON.md）`),
      buf.ok == null ? 'off' : buf.ok ? 'ok' : 'warn', buf.ok == null ? '?' : buf.ok ? T('large enough', '够大') : T('too small', '太小'))
    + Object.entries(a.instructions).map(([op, text]) => row(esc(operationName(op)), `<code>${op}</code>`, text ? '' : 'warn', text ? `“${esc(text)}”` : T('no sentence', '没有句子'))).join('');
}
