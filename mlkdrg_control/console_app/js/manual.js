// Manual: drive the base by hand (the panel of drive.js, which the Map
// workspace shows too), line it up with a detected object, and teach the
// arm its poses.
import {$, T, active, choice, draw, esc, explain, notice, operationName, placeLabel, post, save, store} from './core.js';
import * as camera from './camera.js';
import * as drive from './drive.js';

let slot = '';      // the place whose object is being lined up with
let shown = false, photoBusy = false, autoTimer = null, lastPhoto = '';

export function build() {
  $('view-manual').innerHTML = `
  <div class="cols">
    <div class="col" id="manual-drive"></div>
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
        <div class="card-head"><h2>${T('Training photos', '训练照片')}</h2><b id="p-count"></b></div>
        <label class="photo-name">${T('Object', '物体')} <input type="text" id="p-object" spellcheck="false" autocomplete="off"></label>
        <div class="btn-row" id="p-picks"></div>
        <div class="btn-row">
          <button class="btn primary" id="p-take">${T('Take photo', '拍照')} <kbd>Space</kbd></button>
          <button class="toggle" id="p-auto" role="switch" aria-checked="false" aria-label="${T('Take photos by themselves', '自动连拍')}"></button>
          <span>${T('Auto every', '自动，每')} <input type="number" id="p-every" min="0.3" max="10" step="0.1"> ${T('s', '秒')}</span>
        </div>
        <div class="line off" id="p-line"><span class="dot"></span><span></span></div>
        <div id="p-others"></div>
        <p class="fine">${T('The picture in the middle (Camera view) is what is saved, at full size. Drive with the keys on the left and take 100-300 photos: near and far (0.5-3 m), from the sides, in different light. The folder name is the class name the model will learn.', '保存的是中间的相机画面（原始分辨率）。用左边的按键开车，拍 100-300 张：远近（0.5-3 米）、侧面、不同光线都要有。文件夹名就是模型要学的类别名。')}</p>
      </div>
      <div class="card">
        <h2>${T('Teach the arm', '机械臂示教')}</h2>
        <p class="fine first">${T('Put the arm where it should be, then record the pose. An operation moves through its poses in order and returns to the stow pose.', '把手臂摆到位，然后记下姿态。执行时按顺序经过这些姿态，最后回到收起姿态。')}</p>
        <div id="t-arm"></div>
        <div id="t-joints"></div>
      </div>
    </div>
  </div>`;
  camera.mount('a-cam', ['detect', 'rgb']);
  choice.photoObject = choice.photoObject || 'dragon_drawing';
  choice.photoEvery = choice.photoEvery || 1.0;
  $('p-object').value = choice.photoObject; $('p-every').value = choice.photoEvery;
  $('p-object').addEventListener('change', e => { choice.photoObject = e.target.value.trim().toLowerCase(); e.target.value = choice.photoObject; save(); update(); });
  $('p-every').addEventListener('change', e => {
    const v = parseFloat(e.target.value); if (v >= 0.3 && v <= 10) choice.photoEvery = v;
    e.target.value = choice.photoEvery; save(); if (autoTimer) { setAuto(false); setAuto(true); }
  });
  $('p-take').addEventListener('click', e => { takePhoto(); e.currentTarget.blur(); });
  $('p-picks').addEventListener('click', e => {
    const b = e.target.closest('[data-photo-object]'); if (!b) return;
    choice.photoObject = b.dataset.photoObject; $('p-object').value = choice.photoObject; save(); update(); b.blur();
  });
  $('p-auto').addEventListener('click', e => { setAuto(!autoTimer); e.currentTarget.blur(); });
  if (autoTimer) setAuto(false);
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
}

export function enter() { shown = true; drive.attach('manual-drive'); }
export function leave() { shown = false; drive.detach(); setAuto(false); }

// ---- training photos
async function takePhoto() {
  if (photoBusy) return;
  // What is saved is the plain camera picture: show it first.
  if (camera.showing('a-cam') !== 'rgb') {
    camera.show('a-cam', 'rgb');
    notice(T('Switched to the Camera view: take the photo again once the picture shows.', '已切换到相机画面：画面出来后再拍一次。'));
    return;
  }
  photoBusy = true;
  const reply = await post('/api/photo', {object: choice.photoObject});
  photoBusy = false;
  if (reply.ok) {
    lastPhoto = reply.path.split('/').pop();
    const counts = store.snap && store.snap.photos && store.snap.photos.counts;
    if (counts) counts[reply.object] = (counts[reply.object] || 0) + 1;
    const cam = $('a-cam').querySelector('.cam');
    if (cam) { cam.classList.remove('flash'); void cam.offsetWidth; cam.classList.add('flash'); }
  } else { explain(reply); if (autoTimer) setAuto(false); }
  if (store.snap) update();
}
function setAuto(on) {
  if (autoTimer) { clearInterval(autoTimer); autoTimer = null; }
  if (on) { camera.show('a-cam', 'rgb'); autoTimer = setInterval(takePhoto, choice.photoEvery * 1000); }
  const t = $('p-auto');
  if (t) { t.classList.toggle('on', !!autoTimer); t.setAttribute('aria-checked', !!autoTimer); }
  if (store.snap && $('p-line')) update();
}

export function update() {
  const snap = store.snap;
  drive.update();
  const busy = active();

  // ---- training photos
  const photos = snap.photos || {counts: {}, root: ''}, name = choice.photoObject, n = photos.counts[name] || 0;
  $('p-count').textContent = T(`${n} photos`, `${n} 张`);
  const pl = $('p-line'), tone = autoTimer ? 'ok' : 'off';
  pl.className = 'line ' + tone; pl.firstElementChild.className = 'dot ' + tone;
  pl.lastElementChild.textContent = (autoTimer ? T(`Taking a photo every ${choice.photoEvery} s`, `每 ${choice.photoEvery} 秒自动拍一张`) : T('Saved in ', '保存在 ') + `${photos.root}/${name}/`)
    + (lastPhoto ? T(' · last: ', ' · 最近：') + lastPhoto : '');
  // One button per class the tasks look for (config/align_slots.yaml), so
  // the folder names match the class names exactly.
  const targets = [...new Set(((snap.prereq && snap.prereq.slots) || []).map(sl => sl.target).filter(Boolean))];
  draw('p-picks', targets.map(t => `<button class="btn small ${t === name ? 'on' : ''}" data-photo-object="${esc(t)}">${esc(t)} · ${photos.counts[t] || 0}</button>`).join(''));
  const others = Object.entries(photos.counts).filter(([k]) => k !== name && !targets.includes(k));
  draw('p-others', others.length ? `<p class="fine">${T('Other objects: ', '其他物体：')}${others.map(([k, v]) => `<code>${esc(k)}</code> ${v}`).join(' · ')}</p>` : '');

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

// Space takes a photo while this workspace is shown (not while typing).
window.addEventListener('keydown', e => {
  if (!shown || e.code !== 'Space' || e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
  const t = e.target;
  if (t instanceof HTMLElement && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT|BUTTON)$/.test(t.tagName))) return;
  e.preventDefault(); takePhoto();
});
