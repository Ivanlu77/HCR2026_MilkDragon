// Driving by hand: the keyboard or the on-screen keys (W/S forward and
// back, A/D slide, Q/E turn), and a measured turn on the spot.
//
// One panel, shown in two workspaces: Map (drive while watching the
// robot on the map) and Manual (drive while lining up with an object).
// The workspace being entered calls attach() with its own empty
// container and the panel moves there; leaving it calls detach().
//
// The switch is off after every reload and whenever the panel's
// workspace is left, so a page left open cannot move the robot. While
// keys are held their state is re-sent every 100 ms; the backend stops
// the base when the repeats stop coming.
import {T, active, checkIndex, choice, esc, explain, post, save, store} from './core.js';

const DRIVE_KEYS = {KeyW: ['x', 1], KeyS: ['x', -1], KeyA: ['y', 1], KeyD: ['y', -1], KeyQ: ['turn', 1], KeyE: ['turn', -1]};
const held = new Set();
let driveOn = false, driveBusy = false, driveDirty = false, driveMoving = false, driveError = '', shown = false;
let panel = null;
const turnDrawn = {html: null};

// The panel's own parts, found inside it whether or not it is on the page.
const part = id => panel && panel.querySelector('#' + id);

export function build() {
  // Rebuilt for another language: the new switch is drawn off, so be off.
  if (driveOn) setDrive(false);
  const old = panel;
  panel = document.createElement('div');
  panel.className = 'drive-panel';
  panel.innerHTML = `
      <div class="card">
        <div class="card-head"><h2>${T('Drive the base by hand', '手动开底盘')}</h2>
          <button class="toggle" id="d-toggle" role="switch" aria-checked="false" aria-label="${T('Drive the base by hand', '手动开底盘')}"></button></div>
        <div class="line off" id="d-line"><span class="dot"></span><span></span></div>
        <div class="keys disabled" id="d-keys">
          <button data-key="KeyQ">Q<small>${T('turn left', '左转')}</small></button>
          <button data-key="KeyW">W<small>${T('forward', '前进')}</small></button>
          <button data-key="KeyE">E<small>${T('turn right', '右转')}</small></button>
          <button data-key="KeyA">A<small>${T('slide left', '左移')}</small></button>
          <button data-key="KeyS">S<small>${T('back', '后退')}</small></button>
          <button data-key="KeyD">D<small>${T('slide right', '右移')}</small></button>
        </div>
        <div class="speeds">
          <label>${T('Speed', '直线速度')} <input type="number" id="d-linear" min="0.02" step="0.01"> m/s</label>
          <label>${T('Turn rate', '转向速度')} <input type="number" id="d-angular" min="0.1" step="0.1"> rad/s</label>
        </div>
        <p class="fine">${T('Hold a key to move; release to stop. The base also stops if this page loses focus, is closed or loses the connection. A held key overrides navigation. The switch turns off when you leave this workspace.', '按住移动，松开就停。页面失去焦点、被关掉或断网时底盘也会停。按住按键时盖过导航。离开这个工作区后开关自动关掉。')}</p>
        <div id="d-state"></div>
      </div>
      <div class="card">
        <h2>${T('Turn on the spot', '原地转一个角度')}</h2>
        <div class="btn-row first" id="d-turns">
          <button class="btn" data-turn="90">${T('Left 90°', '左转 90°')}</button><button class="btn" data-turn="180">180°</button><button class="btn" data-turn="-90">${T('Right 90°', '右转 90°')}</button>
        </div>
        <div id="d-turn-state"></div>
        <p class="fine">${T('A measured turn through the navigation module: within ±1.5°, no map needed, no obstacle avoidance.', '通过导航模块做闭环转向：误差 ±1.5°，不需要地图，不避障。')}</p>
      </div>`;
  turnDrawn.html = null;
  // Take the old panel's place, if it was showing.
  if (old && old.parentNode) old.parentNode.replaceChild(panel, old);

  part('d-turns').addEventListener('click', async e => {
    const b = e.target.closest('[data-turn]'); if (!b || b.disabled) return;
    const degrees = Number(b.dataset.turn), snap = store.snap;
    if (snap.hardware_enabled && !confirm(T(`Motors are live. The robot will turn ${Math.abs(degrees)}° now.\nMake sure nothing is in its way.`, `电机已上电，机器人将立即转 ${Math.abs(degrees)}°。\n请确认周围没有东西挡着。`))) return;
    explain(await post('/api/go', {turn: degrees}));
  });
  part('d-turn-state').addEventListener('click', async e => { if (e.target.closest('[data-halt]')) explain(await post('/api/go', {stop: true})); });
  part('d-linear').value = choice.linear; part('d-angular').value = choice.angular;
  part('d-toggle').addEventListener('click', e => { setDrive(!driveOn); e.currentTarget.blur(); });
  const keys = part('d-keys');
  keys.addEventListener('pointerdown', e => {
    const b = e.target.closest('[data-key]'); if (!b || !driveOn) return;
    e.preventDefault(); b.setPointerCapture(e.pointerId); driveKey(b.dataset.key, true);
  });
  for (const type of ['pointerup', 'pointercancel', 'lostpointercapture'])
    keys.addEventListener(type, e => { const b = e.target.closest('[data-key]'); if (b) driveKey(b.dataset.key, false); });
  keys.addEventListener('contextmenu', e => e.preventDefault());
  for (const [id, key] of [['d-linear', 'linear'], ['d-angular', 'angular']])
    part(id).addEventListener('change', e => {
      const v = parseFloat(e.target.value), max = parseFloat(e.target.max) || Infinity;
      if (v > 0) choice[key] = Math.min(v, max);
      e.target.value = choice[key]; save(); e.target.blur();
    });
}

// Show the panel in this container (an element id) and take the keys.
export function attach(hostId) {
  const host = document.getElementById(hostId);
  if (!panel || !host) return;
  if (panel.parentNode !== host) host.appendChild(panel);
  shown = true;
  if (store.snap) update();
}
// The workspace showing the panel was left: stop and let go of the keys.
export function detach() { shown = false; setDrive(false); }
// Let go of everything: the stop buttons call this.
export function release() { if (driveOn) setDrive(false); }

function driveCommand() {
  const c = {x: 0, y: 0, turn: 0, linear: choice.linear, angular: choice.angular};
  if (driveOn) for (const k of held) c[DRIVE_KEYS[k][0]] += DRIVE_KEYS[k][1];
  return c;
}
// One request at a time, always ending with the latest key state, so a
// late "move" can never arrive after the "stop" that followed it.
async function driveSend() {
  if (driveBusy) { driveDirty = true; return; }
  driveBusy = true;
  do {
    driveDirty = false;
    const c = driveCommand();
    driveMoving = !!(c.x || c.y || c.turn);
    const r = await post('/api/drive', c);
    driveError = r.ok ? '' : (r.error || 'Drive command failed');
  } while (driveDirty);
  driveBusy = false;
  if (store.snap) update();
}
function showKeys() { const keys = part('d-keys'); if (keys) for (const b of keys.children) b.classList.toggle('down', held.has(b.dataset.key)); }
function driveKey(code, down) {
  if (down === held.has(code)) return;
  if (down) held.add(code); else held.delete(code);
  showKeys(); driveSend();
}
function driveRelease() { for (const k of [...held]) driveKey(k, false); }
function setDrive(on) {
  const was = driveOn;
  driveOn = on;
  if (!on) { held.clear(); showKeys(); if (was || driveMoving) driveSend(); }
  if (store.snap && panel) update();
}

export function update() {
  const snap = store.snap, t = part('d-toggle'), d = snap && snap.drive;
  if (!snap || !t) return;
  t.classList.toggle('on', driveOn); t.setAttribute('aria-checked', driveOn);
  t.title = driveOn ? T('Switch off', '关闭') : T('Switch on', '打开');
  part('d-keys').classList.toggle('disabled', !driveOn);
  let status = 'off', text = T('Off', '已关闭');
  if (driveOn) {
    if (driveError) { status = 'error'; text = driveError; }
    else if (!d || !d.listening) { status = 'warn'; text = T('The base is not running: nothing listens to the drive commands', '底盘没有运行：没有节点在接收行驶指令'); }
    else {
      status = 'ok';
      text = T('On', '已开启') + (d.topic === '/cmd_vel' ? '' : T(' · overrides navigation while a key is held', ' · 按住按键时盖过导航'))
        + (snap.hardware_enabled ? '' : T(' · dry run, the motors stay off', ' · 演练，电机不动'));
    }
  }
  const line = part('d-line');
  line.className = 'line ' + status; line.firstElementChild.className = 'dot ' + status; line.lastElementChild.textContent = text;
  if (d) { part('d-linear').max = d.max_linear; part('d-angular').max = d.max_angular; }
  const stateHtml = d ? `<div class="ready-row"><div>${T('Commands go to', '指令发往')}</div><b><code>${d.topic}</code></b></div>
    <div class="ready-row"><div>${T('Limits', '上限')}</div><b>${d.max_linear} m/s · ${d.max_angular} rad/s</b></div>
    <div class="ready-row"><div>${T('Motors', '电机')}</div><b class="${snap.hardware_enabled ? 'error' : ''}">${snap.hardware_enabled ? T('live: the robot really moves', '已上电：机器人会真的动') : T('off (dry run)', '不动（演练）')}</b></div>` : '';
  if (part('d-state').innerHTML !== stateHtml) part('d-state').innerHTML = stateHtml;

  // ---- turning on the spot
  const going = snap.map.going, moving = going && !going.done, busy = active();
  const canMove = checkIndex().move_to && checkIndex().move_to.status === 'ok' && !moving && !busy;
  for (const b of part('d-turns').children) b.disabled = !canMove;
  const turning = going && going.name.startsWith('turn');
  const turnHtml = !turning ? '' : !going.done ? `<div class="callout busy"><b>${esc(T('Turning: ', '正在转：') + going.name.slice(5))}</b><button class="btn danger solid" data-halt="1">${T('Stop', '停下')}</button></div>`
    : going.error ? `<div class="callout error"><b>${esc(T('The turn ended: ', '转向结束：') + going.error)}</b></div>` : `<div class="callout ok"><b>${T('Turn done', '转好了')}</b></div>`;
  // Only when it changed, so a press on its Stop button is not lost.
  if (turnDrawn.html !== turnHtml) { turnDrawn.html = turnHtml; part('d-turn-state').innerHTML = turnHtml; }
}

const typing = e => e.target instanceof HTMLElement && (e.target.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName));
window.addEventListener('keydown', e => {
  if (!shown || !driveOn || !DRIVE_KEYS[e.code] || e.ctrlKey || e.metaKey || e.altKey || typing(e)) return;
  e.preventDefault(); driveKey(e.code, true);
});
window.addEventListener('keyup', e => { if (DRIVE_KEYS[e.code]) driveKey(e.code, false); });
window.addEventListener('blur', driveRelease);
document.addEventListener('visibilitychange', () => { if (document.hidden) driveRelease(); });
setInterval(() => { if (driveOn && (held.size || driveMoving)) driveSend(); }, 100);
