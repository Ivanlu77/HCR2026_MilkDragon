// Manual: drive the base from the keyboard or the on-screen keys (W/S
// forward and back, A/D slide, Q/E turn), turn it by an angle, line it
// up with a detected object, and teach the arm its poses.
//
// The switch is off after every reload and whenever this workspace is
// left, so a page left open cannot move the robot. While keys are held
// their state is re-sent every 100 ms; the backend stops the base when
// the repeats stop coming.
import {$, T, active, checkIndex, choice, draw, esc, explain, operationName, placeLabel, post, save, store} from './core.js';
import * as camera from './camera.js';

const DRIVE_KEYS = {KeyW: ['x', 1], KeyS: ['x', -1], KeyA: ['y', 1], KeyD: ['y', -1], KeyQ: ['turn', 1], KeyE: ['turn', -1]};
const held = new Set();
let driveOn = false, driveBusy = false, driveDirty = false, driveMoving = false, driveError = '', shown = false;
let slot = '';      // the place whose object is being lined up with

export function build() {
  $('view-manual').innerHTML = `
  <div class="cols">
    <div class="col">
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
      </div>
    </div>
    <div class="col mid">
      <div class="card">
        <div class="card-head"><h2>${T('Camera and lining up with an object', '相机与物体对准')}</h2><span class="fine" id="a-seen"></span></div>
        <div id="a-cam"></div>
        <div class="btn-row" id="a-acts"></div>
        <div id="a-slots"></div>
        <p class="fine">${T('Lining up moves the base slowly (at most 4 cm/s, never closer than 0.30 m) until the object is centred and at the saved distance; any drive key interrupts it. To save a distance: choose the place, drive to where the arm works well, then save.', '对准会让底盘慢慢挪动（最快 4 厘米/秒，不会近于 0.30 米），直到物体居中并处在保存的距离；按任何行驶键都会打断。保存距离：先选作业点，把底盘开到机械臂好操作的位置，再点保存。')}</p>
      </div>
    </div>
    <div class="col">
      <div class="card">
        <h2>${T('Teach the arm', '机械臂示教')}</h2>
        <p class="fine first">${T('Put the arm where it should be, then record the pose. An operation moves through its poses in order and returns to the stow pose.', '把手臂摆到位，然后记下姿态。执行时按顺序经过这些姿态，最后回到收起姿态。')}</p>
        <div id="t-arm"></div>
        <div id="t-joints"></div>
      </div>
    </div>
  </div>`;
  camera.mount('a-cam', ['detect', 'rgb']);
  $('d-turns').addEventListener('click', async e => {
    const b = e.target.closest('[data-turn]'); if (!b || b.disabled) return;
    const degrees = Number(b.dataset.turn), snap = store.snap;
    if (snap.hardware_enabled && !confirm(T(`Motors are live. The robot will turn ${Math.abs(degrees)}° now.\nMake sure nothing is in its way.`, `电机已上电，机器人将立即转 ${Math.abs(degrees)}°。\n请确认周围没有东西挡着。`))) return;
    explain(await post('/api/go', {turn: degrees}));
  });
  $('d-turn-state').addEventListener('click', async e => { if (e.target.closest('[data-halt]')) explain(await post('/api/go', {stop: true})); });
  $('a-acts').addEventListener('click', async e => {
    const b = e.target.closest('[data-align]'); if (!b || b.disabled) return;
    if (b.dataset.align === 'on') {
      if (store.snap.hardware_enabled && !confirm(T('Motors are live. The base will move by itself towards the object.\nKeep the area clear.', '电机已上电，底盘会自己朝物体挪动。\n请保持周围没有障碍。'))) return;
      explain(await post('/api/align', {slot: slot || undefined, on: true}));
    } else if (b.dataset.align === 'off') explain(await post('/api/align', {on: false}));
    else if (b.dataset.align === 'capture') {
      if (!confirm(T(`Save the object's present distance as the target at "${placeLabel(slot)}"?`, `把物体现在的距离存为“${placeLabel(slot)}”处的目标距离？`))) return;
      explain(await post('/api/align', {slot, capture: true}));
    }
  });
  $('a-slots').addEventListener('click', async e => {
    const b = e.target.closest('[data-slot]'); if (!b || b.disabled) return;
    slot = b.dataset.slot; explain(await post('/api/align', {slot})); update();
  });
  $('t-arm').addEventListener('click', async e => {
    const b = e.target.closest('[data-teach]'), run = e.target.closest('[data-run]'), halt = e.target.closest('[data-arm-stop]');
    if (halt) explain(await post('/api/arm/run', {stop: true}));
    else if (run && !run.disabled) {
      if (store.snap.hardware_enabled && !confirm(T(`Motors are live. The arm will do "${operationName(run.dataset.run)}" now.\nKeep hands away from it.`, `电机已上电，机械臂将立即执行“${operationName(run.dataset.run)}”。\n请不要把手伸到它附近。`))) return;
      explain(await post('/api/arm/run', {operation: run.dataset.run}));
    } else if (b && !b.disabled) {
      const what = b.dataset.teach, operation = b.dataset.operation || '';
      if (what === 'clear' && !confirm(T(`Forget every pose of "${operationName(operation)}"?`, `清空“${operationName(operation)}”的全部姿态？`))) return;
      if (what === 'stow' && store.snap.prereq.arm.stow && !confirm(T('Replace the stow pose with where the arm is now?', '用手臂现在的位置替换收起姿态？'))) return;
      explain(await post('/api/arm/teach', {what, operation}));
    }
  });
  $('d-linear').value = choice.linear; $('d-angular').value = choice.angular;
  $('d-toggle').addEventListener('click', e => { setDrive(!driveOn); e.currentTarget.blur(); });
  $('d-keys').addEventListener('pointerdown', e => {
    const b = e.target.closest('[data-key]'); if (!b || !driveOn) return;
    e.preventDefault(); b.setPointerCapture(e.pointerId); driveKey(b.dataset.key, true);
  });
  for (const type of ['pointerup', 'pointercancel', 'lostpointercapture'])
    $('d-keys').addEventListener(type, e => { const b = e.target.closest('[data-key]'); if (b) driveKey(b.dataset.key, false); });
  $('d-keys').addEventListener('contextmenu', e => e.preventDefault());
  for (const [id, key] of [['d-linear', 'linear'], ['d-angular', 'angular']])
    $(id).addEventListener('change', e => {
      const v = parseFloat(e.target.value), max = parseFloat(e.target.max) || Infinity;
      if (v > 0) choice[key] = Math.min(v, max);
      e.target.value = choice[key]; save(); e.target.blur();
    });
  // Rebuilt for another language: the new switch is drawn off, so be off.
  if (driveOn) setDrive(false);
}

export function enter() { shown = true; }
export function leave() { shown = false; setDrive(false); }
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
function showKeys() { const keys = $('d-keys'); if (keys) for (const b of keys.children) b.classList.toggle('down', held.has(b.dataset.key)); }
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
  if (store.snap && $('d-toggle')) update();
}

export function update() {
  const snap = store.snap, t = $('d-toggle'), d = snap && snap.drive;
  t.classList.toggle('on', driveOn); t.setAttribute('aria-checked', driveOn);
  t.title = driveOn ? T('Switch off', '关闭') : T('Switch on', '打开');
  $('d-keys').classList.toggle('disabled', !driveOn);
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
  const line = $('d-line');
  line.className = 'line ' + status; line.firstElementChild.className = 'dot ' + status; line.lastElementChild.textContent = text;
  if (d) { $('d-linear').max = d.max_linear; $('d-angular').max = d.max_angular; }
  $('d-state').innerHTML = d ? `<div class="ready-row"><div>${T('Commands go to', '指令发往')}</div><b><code>${d.topic}</code></b></div>
    <div class="ready-row"><div>${T('Limits', '上限')}</div><b>${d.max_linear} m/s · ${d.max_angular} rad/s</b></div>
    <div class="ready-row"><div>${T('Motors', '电机')}</div><b class="${snap.hardware_enabled ? 'error' : ''}">${snap.hardware_enabled ? T('live: the robot really moves', '已上电：机器人会真的动') : T('off (dry run)', '不动（演练）')}</b></div>` : '';

  // ---- turning on the spot
  const going = snap.map.going, moving = going && !going.done, busy = active();
  const canMove = checkIndex().move_to && checkIndex().move_to.status === 'ok' && !moving && !busy;
  for (const b of $('d-turns').children) b.disabled = !canMove;
  const turning = going && going.name.startsWith('turn');
  draw('d-turn-state', !turning ? '' : !going.done ? `<div class="callout busy"><b>${esc(T('Turning: ', '正在转：') + going.name.slice(5))}</b><button class="btn danger solid" data-halt="1">${T('Stop', '停下')}</button></div>`
    : going.error ? `<div class="callout error"><b>${esc(T('The turn ended: ', '转向结束：') + going.error)}</b></div>` : `<div class="callout ok"><b>${T('Turn done', '转好了')}</b></div>`);

  // ---- lining up with an object
  const align = snap.align || {}, slots = (snap.prereq && snap.prereq.slots) || [];
  if (!slot || !slots.some(s => s.slot === slot)) slot = (slots.find(s => s.ready) || slots[0] || {}).slot || '';
  const seen = align.objects && align.objects[0];
  $('a-seen').textContent = !align.detector ? T('Detector not running (object_depth.launch.py)', '识别没有运行（object_depth.launch.py）') : !seen ? T('No object in view', '视野里没有目标物体')
    : `${seen.label} · ${seen.depth_m.toFixed(2)} ${T('m away', '米远')} · ${Math.abs(seen.lateral_m) < 0.01 ? T('centred', '已居中') : (seen.lateral_m > 0 ? T('left ', '偏左 ') : T('right ', '偏右 ')) + Math.round(Math.abs(seen.lateral_m) * 100) + T(' cm', ' 厘米')}`;
  const chosen = slots.find(s => s.slot === slot);
  draw('a-acts', align.on ? `<button class="btn danger solid" data-align="off">${T('Stop lining up', '停止对准')}</button><span class="line ok"><span class="dot ok"></span><span>${T('The base is lining up by itself', '底盘正在自己对准')}</span></span>`
    : `<button class="btn primary" data-align="on" ${align.available && chosen && chosen.ready && chosen.depth_m != null && !busy ? '' : 'disabled'}>${T('Line the base up', '让底盘自动对准')}</button>
       <button class="btn" data-align="capture" ${align.available && chosen && chosen.ready && seen ? '' : 'disabled'}>${esc(chosen ? T(`Save this distance for "${placeLabel(slot)}"`, `把现在的距离存为“${placeLabel(slot)}”的目标`) : T('Save this distance', '保存现在的距离'))}</button>
       ${align.available ? '' : `<span class="fine">${T('The alignment node is not running.', '对准节点没有运行。')}</span>`}`);
  const WHY = {'no target': T('no object named', '没有指定物体'), 'no model file': T('model file missing', '找不到模型文件'), 'not in the model': T('not known to the detector', '识别模型不认识')};
  draw('a-slots', slots.length ? `<div class="slots">${slots.map(s => `<button data-slot="${esc(s.slot)}" class="${s.slot === slot ? 'on' : ''}">
      <b>${esc(placeLabel(s.slot))}</b><code>${esc(s.target || '—')}</code>
      <span class="${s.ready ? (s.depth_m == null ? 'warn' : 'ok') : 'error'}">${s.ready ? (s.depth_m == null ? T('no distance saved', '还没存距离') : T(`holds ${s.depth_m.toFixed(2)} m`, `保持 ${s.depth_m.toFixed(2)} 米`)) : esc(WHY[s.why] || s.why)}</span></button>`).join('')}</div>`
    : `<p class="fine">${T('No alignment slots are configured (config/align_slots.yaml).', '没有配置对准作业点（config/align_slots.yaml）。')}</p>`);

  // ---- teaching the arm
  const arm = snap.arm || {}, taught = (snap.prereq && snap.prereq.arm) || {stow: false, operations: {}};
  const job = arm.job, working = job && !job.done, has = !!arm.joints;
  draw('t-arm', (taught.error ? `<div class="callout error"><b>${T('The motions file cannot be read', '动作文件读不出来')}</b><span>${esc(taught.error)}</span></div>` : '')
    + `<div class="teach ${taught.stow ? 'ok' : 'unset'}"><div class="top"><div><b>${T('Stow pose', '收起姿态')}</b><span>${taught.stow ? T('taught', '已教') : T('not taught: the base will not move with a real arm', '没教：接真机械臂时底盘不会动')}</span></div>
        <button class="btn" data-teach="stow" ${has ? '' : 'disabled'}>${taught.stow ? T('Record again', '重记') : T('Record', '记下')}</button></div></div>`
    + Object.keys(taught.operations).map(op => {
      const n = taught.operations[op], mine = job && job.operation === op;
      return `<div class="teach ${n ? '' : 'unset'} ${mine && working ? 'going' : ''}"><div class="top"><div><b>${esc(operationName(op))}</b><span><code>${op}</code> · ${n ? T(`${n} poses`, `${n} 个姿态`) : T('not taught: a task is refused at this step', '没教：任务到这步会被拒绝')}</span></div></div>
        ${mine ? `<div class="trip ${job.error ? 'error' : working ? '' : 'ok'}">${esc(working ? T('Running: ', '执行中：') + job.stage.toLowerCase() : job.error ? T('Ended: ', '结束：') + job.error : T('Done, arm stowed', '完成，已收臂'))}</div>` : ''}
        <div class="acts"><button class="btn primary" data-teach="add" data-operation="${op}" ${has && !working ? '' : 'disabled'}>${T('Record pose', '记下当前姿态')}</button>
          ${mine && working ? `<button class="btn danger solid" data-arm-stop="1">${T('Stop', '停止')}</button>` : `<button class="btn" data-run="${op}" ${n && taught.stow && arm.server && !working && !busy ? '' : 'disabled'}>${T('Try it', '试跑')}</button>`}
          <button class="btn" data-teach="undo" data-operation="${op}" ${n && !working ? '' : 'disabled'}>${T('Undo last', '撤销一个')}</button>
          <button class="btn" data-teach="clear" data-operation="${op}" ${n && !working ? '' : 'disabled'}>${T('Clear', '清空')}</button></div></div>`;
    }).join(''));
  const JOINTS = {shoulder_pan: ['Base', '底座'], shoulder_lift: ['Shoulder', '肩'], elbow_flex: ['Elbow', '肘'], wrist_flex: ['Wrist pitch', '腕俯仰'], wrist_roll: ['Wrist roll', '腕旋转'], gripper: ['Gripper', '夹爪']};
  draw('t-joints', has ? `<div class="joints">${arm.names.map((name, i) => `<div><b>${arm.joints[i].toFixed(1)}${name === 'gripper' ? '' : '°'}</b><span>${T(...(JOINTS[name] || [name, name]))}</span></div>`).join('')}</div>`
    : `<p class="fine">${T('No joint angles: the arm bridge is not running, so poses cannot be recorded.', '读不到关节角：机械臂桥没有运行，无法记录姿态。')}</p>`);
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
