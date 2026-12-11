// Map: the occupancy grid, the robot and the places the tasks drive to,
// with the hand drive (drive.js) beside it to steer while watching the map.
// World coordinates are the map frame's: x right, y up, metres.
import {$, S, T, active, checkIndex, choice, draw, esc, explain, forget, notice, placeLabel, post, save, store, taskName} from './core.js';
import * as drive from './drive.js';

// What a drive is doing, beyond the distance left.
const STAGES = {
  LOCALIZING: ['finding where it is on the map', '正在确认在地图上的位置'],
  TURNING: ['turning to the place\'s heading', '正在转到点位的朝向'],
  ALIGNING: ['fine positioning on the object', '正在对准物体微调'],
};
const stageText = stage => STAGES[stage] ? T(...STAGES[stage]) : String(stage || '').toLowerCase();

const WP_COLORS = ['#2f6fde', '#c2410c', '#0f8a6a', '#9333ea', '#b45309', '#be185d', '#0e7490', '#4d7c0f'];
const view = {x: 0, y: 0, scale: 50, fitted: false};
const mapImage = new Image(), costImage = new Image();
let mapVersion = 0, costVersion = 0, costShown = null, placing = '', dragging = null;
const POINT = '@point';     // placing a pose to drive to, not a waypoint
let canvas = null, ctx = null, setsDrawn = '';
mapImage.onload = () => { if (!view.fitted) fitMap(); drawMap(); };
// Drawn with the grid it was made from, which the next poll may replace.
costImage.onload = () => { costShown = costImage.grid; drawMap(); };

const toScreen = (x, y) => [canvas.clientWidth / 2 + (x - view.x) * view.scale, canvas.clientHeight / 2 - (y - view.y) * view.scale];
const toWorld = (sx, sy) => [view.x + (sx - canvas.clientWidth / 2) / view.scale, view.y - (sy - canvas.clientHeight / 2) / view.scale];
const wpColor = id => id === POINT ? '#2563eb' : WP_COLORS[Math.max(0, store.flows.waypoints.findIndex(w => w.id === id)) % WP_COLORS.length];

export function build() {
  $('view-map').innerHTML = `
  <div class="cols">
    <div class="col wide">
      <div class="card">
        <div class="set-bar">
          <label for="m-set">${T('Map set', '地图集')}</label>
          <select id="m-set"></select>
          <button class="btn" id="m-load">${T('Load', '载入')}</button>
          <span class="fine" id="m-set-note"></span>
          <span class="spacer"></span>
          <span class="fine" id="m-sum"></span>
        </div>
        <div class="map-wrap">
          <canvas id="m-canvas"></canvas>
          <div class="banner" id="m-banner"></div>
          <div class="tools"><label id="m-cost-label" title="${T('Global costmap, in RViz colours', '全局代价地图，颜色同 RViz')}"><input type="checkbox" id="m-cost"> ${T('Costmap', '代价地图')}</label>
            <button id="m-point">${T('Drive to a point', '点哪去哪')}</button><button id="m-clear" title="${T('Forget obstacles that are no longer there (e.g. a person who walked away). The costmap refills from the saved map and the camera.', '清除已经不存在的障碍物（比如走开的人），代价地图会从已存地图和摄像头重新生成。')}">${T('Refresh map', '刷新地图')}</button><button id="m-fit">${T('Whole map', '看全图')}</button><button id="m-robot">${T('Find robot', '找机器人')}</button></div>
        </div>
        <div class="cost-legend" id="m-legend"></div>
        <p class="fine">${T('Marking a place: press where the robot should stand and drag towards where it should face. Otherwise drag to move the map, scroll to zoom. Marking only saves the pose; Go drives there.', '标路点：在机器人该站的位置按下，朝它该面对的方向拖。平时拖动可平移地图，滚轮缩放。标定只保存位姿，“前往”才会开过去。')}</p>
      </div>
    </div>
    <div class="col">
      <div id="map-drive"></div>
      <div class="card">
        <div class="card-head"><h2>${T('Navigation speed', '导航速度')}</h2><b id="m-speed-val"></b></div>
        <input type="range" class="speed-range" id="m-speed" min="10" max="100" step="5" aria-label="${T('Navigation speed', '导航速度')}">
        <div class="btn-row" id="m-speed-presets">
          <button class="btn small" data-speed="30">30%</button><button class="btn small" data-speed="50">50%</button><button class="btn small" data-speed="75">75%</button><button class="btn small" data-speed="100">100%</button>
        </div>
        <p class="fine" id="m-speed-note"></p>
      </div>
      <div class="card">
        <h2>${T('Robot', '机器人')}</h2>
        <div id="m-pose"></div>
        <div id="m-trip"></div>
      </div>
      <div class="card">
        <h2>${T('Places the tasks drive to', '任务要去的路点')}</h2>
        <p class="fine" id="m-file"></p>
        <div id="m-places"></div>
      </div>
    </div>
  </div>`;
  canvas = $('m-canvas'); ctx = canvas.getContext('2d'); setsDrawn = '';
  $('m-cost').checked = choice.costmap;
  $('m-places').addEventListener('click', onPlaceClick);
  $('m-trip').addEventListener('click', onPlaceClick);
  canvas.addEventListener('pointerdown', e => {
    if (e.button !== 0 || !store.snap) return;
    const [sx, sy] = pointerAt(e), [x, y] = toWorld(sx, sy);
    canvas.setPointerCapture(e.pointerId);
    if (placing) {
      const old = store.snap.map.waypoints[placing];
      dragging = {place: placing, x, y, sx, sy, yaw: old ? old.yaw_degrees : 0};
    } else dragging = {sx, sy, vx: view.x, vy: view.y};
    drawMap();
  });
  canvas.addEventListener('pointermove', e => {
    if (!dragging) return;
    const [sx, sy] = pointerAt(e);
    if (dragging.place) {
      // A plain click keeps the heading; a drag of a few pixels sets it.
      if (Math.hypot(sx - dragging.sx, sy - dragging.sy) > 6) dragging.yaw = Math.atan2(dragging.sy - sy, sx - dragging.sx) * 180 / Math.PI;
    } else { view.x = dragging.vx - (sx - dragging.sx) / view.scale; view.y = dragging.vy + (sy - dragging.sy) / view.scale; }
    drawMap();
  });
  canvas.addEventListener('pointerup', () => {
    const d = dragging; dragging = null;
    if (d && d.place === POINT) { placing = ''; drivePoint(d); }
    else if (d && d.place) { placing = ''; saveWaypoint({name: d.place, x: d.x, y: d.y, yaw_degrees: d.yaw}); }
    else drawMap();
  });
  canvas.addEventListener('pointercancel', () => { dragging = null; drawMap(); });
  canvas.addEventListener('wheel', e => {
    e.preventDefault();
    const [sx, sy] = pointerAt(e), [x, y] = toWorld(sx, sy);
    view.scale = Math.min(800, Math.max(5, view.scale * Math.exp(-e.deltaY * 0.0015)));
    // Keep the point under the cursor where it is.
    view.x = x - (sx - canvas.clientWidth / 2) / view.scale; view.y = y + (sy - canvas.clientHeight / 2) / view.scale;
    drawMap();
  }, {passive: false});
  // The map fills its panel, so it changes size with the window.
  new ResizeObserver(() => { if (!view.fitted) fitMap(); drawMap(); }).observe(canvas);
  $('m-set').addEventListener('change', () => { if (store.snap) update(); });
  $('m-load').addEventListener('click', loadSet);
  $('m-cost').addEventListener('change', e => { choice.costmap = e.target.checked; save(); if (store.snap) update(); });
  $('m-point').addEventListener('click', () => { placing = placing === POINT ? '' : POINT; if (store.snap) update(); });
  $('m-clear').addEventListener('click', clearCostmaps);
  $('m-fit').addEventListener('click', () => { fitMap(); drawMap(); });
  $('m-robot').addEventListener('click', () => { const r = store.snap && store.snap.map.robot; if (r) { view.x = r.x; view.y = r.y; drawMap(); } });
  // Navigation speed: the label follows the slider while it moves; the
  // speed is sent when it is let go (or a preset is pressed).
  const slider = $('m-speed');
  slider.addEventListener('pointerdown', () => { speedHeld = true; });
  slider.addEventListener('input', () => speedLabel(Number(slider.value)));
  slider.addEventListener('change', () => { speedHeld = false; setSpeed(Number(slider.value)); });
  $('m-speed-presets').addEventListener('click', e => { const b = e.target.closest('[data-speed]'); if (b) setSpeed(Number(b.dataset.speed)); });
}
let speedHeld = false;

function speedLabel(percent) {
  const n = store.snap && store.snap.nav_speed, top = n && n.top && n.top.linear;
  $('m-speed-val').textContent = `${Math.round(percent)}%` + (top ? ` · ${(top * percent / 100).toFixed(2)} m/s` : '');
}
async function clearCostmaps() {
  const button = $('m-clear');
  button.disabled = true;
  const reply = await post('/api/clear_costmaps');
  button.disabled = false;
  if (explain(reply)) notice(T(`Map refreshed (${reply.cleared.length} costmaps cleared)`, `地图已刷新（清除了 ${reply.cleared.length} 个代价地图）`));
}

async function setSpeed(percent) {
  const reply = await post('/api/nav_speed', {percent});
  explain(reply);
  if (reply.ok && store.snap) { store.snap.nav_speed.percent = reply.percent; update(); }
}
window.addEventListener('keydown', e => { if (e.key === 'Escape' && placing) { placing = ''; dragging = null; if (store.snap) update(); } });

export function enter() { drive.attach('map-drive'); if (canvas && store.snap) { if (!view.fitted) fitMap(); drawMap(); } }
export function leave() { placing = ''; dragging = null; drive.detach(); }

const pointerAt = e => { const b = canvas.getBoundingClientRect(); return [e.clientX - b.left, e.clientY - b.top]; };

function fitMap() {
  const g = store.snap && store.snap.map.grid; if (!g || !canvas.clientWidth) return;
  const w = g.width * g.resolution, h = g.height * g.resolution;
  view.x = g.origin[0] + w / 2; view.y = g.origin[1] + h / 2;
  view.scale = Math.max(5, Math.min(canvas.clientWidth / w, canvas.clientHeight / h) * 0.95);
  view.fitted = true;
}
function drawGrid(image, g, alpha) {
  const [left, top] = toScreen(g.origin[0], g.origin[1] + g.height * g.resolution);
  ctx.imageSmoothingEnabled = false; ctx.globalAlpha = alpha;
  ctx.drawImage(image, left, top, g.width * g.resolution * view.scale, g.height * g.resolution * view.scale);
  ctx.globalAlpha = 1;
}
function arrow(x, y, yawDeg, color, label, size) {
  const [sx, sy] = toScreen(x, y), a = -yawDeg * Math.PI / 180;
  ctx.save(); ctx.translate(sx, sy); ctx.rotate(a);
  ctx.strokeStyle = '#fff'; ctx.fillStyle = color; ctx.lineWidth = 1.5; ctx.lineJoin = 'round';
  ctx.beginPath();
  ctx.moveTo(size * 1.9, 0); ctx.lineTo(size * 0.9, size * 0.62); ctx.lineTo(size * 0.9, size * 0.24);
  ctx.lineTo(-size * 0.5, size * 0.24); ctx.lineTo(-size * 0.5, -size * 0.24); ctx.lineTo(size * 0.9, -size * 0.24);
  ctx.lineTo(size * 0.9, -size * 0.62); ctx.closePath(); ctx.fill(); ctx.stroke();
  ctx.beginPath(); ctx.arc(0, 0, size * 0.42, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
  ctx.restore();
  if (label) {
    ctx.font = '600 12px system-ui, sans-serif'; ctx.lineWidth = 3; ctx.strokeStyle = 'rgba(255,255,255,.9)';
    ctx.strokeText(label, sx + size * 0.7, sy - size * 0.9); ctx.fillStyle = '#16181a'; ctx.fillText(label, sx + size * 0.7, sy - size * 0.9);
  }
}
function drawMap() {
  const {flows, snap} = store;
  if (!flows || !snap || !canvas || !canvas.clientWidth) return;
  const ratio = window.devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) { canvas.width = Math.round(w * ratio); canvas.height = Math.round(h * ratio); }
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.fillStyle = '#cdcdcd'; ctx.fillRect(0, 0, w, h);
  const g = snap.map.grid;
  if (g && mapImage.complete && mapImage.naturalWidth) drawGrid(mapImage, g, 1);
  if (choice.costmap && snap.map.costmap && costShown && costImage.complete && costImage.naturalWidth) drawGrid(costImage, costShown, 0.6);
  // The map frame's origin: where the robot stood when the map began.
  const [ox, oy] = toScreen(0, 0);
  ctx.lineWidth = 2; ctx.strokeStyle = '#d23b30'; ctx.beginPath(); ctx.moveTo(ox, oy); ctx.lineTo(ox + 18, oy); ctx.stroke();
  ctx.strokeStyle = '#2a8f5b'; ctx.beginPath(); ctx.moveTo(ox, oy); ctx.lineTo(ox, oy - 18); ctx.stroke();
  for (const wp of flows.waypoints) {
    const p = snap.map.waypoints[wp.id];
    if (p && !(dragging && dragging.place === wp.id)) arrow(p.x, p.y, p.yaw_degrees, wpColor(wp.id), S(wp.label), 15);
  }
  const r = snap.map.robot;
  if (r) arrow(r.x, r.y, r.yaw_degrees, '#16181a', T('robot', '机器人'), 13);
  if (dragging && dragging.place) arrow(dragging.x, dragging.y, dragging.yaw, wpColor(dragging.place), '', 15);
}

export function update() {
  drive.update();
  const {flows, snap} = store, m = snap.map, g = m.grid;
  if (g && g.version !== mapVersion) { mapVersion = g.version; mapImage.src = '/api/map.png?v=' + g.version; }
  const c = m.costmap;
  if (c && choice.costmap && c.version !== costVersion) { costVersion = c.version; costImage.grid = c; costImage.src = '/api/costmap.png?v=' + c.version; }
  $('m-cost-label').classList.toggle('none', !c);
  draw('m-legend', !choice.costmap ? '' : !c ? esc(T('No costmap yet: it is published while navigating or mapping.', '还没有代价地图：导航或建图运行时才会发布。'))
    : `<span><i style="background:#ff00ff"></i>${T('obstacle', '障碍')}</span><span><i style="background:#00ffff"></i>${T('robot centre would touch', '机器人中心不能进入')}</span>
       <span><i class="ramp"></i>${T('cost: low → high', '代价：低 → 高')}</span><span>${esc(c.topic)}</span>`);
  $('m-sum').textContent = g ? T(`${(g.width * g.resolution).toFixed(1)} × ${(g.height * g.resolution).toFixed(1)} m · ${+(g.resolution * 100).toFixed(1)} cm grid`, `${(g.width * g.resolution).toFixed(1)} × ${(g.height * g.resolution).toFixed(1)} 米 · ${+(g.resolution * 100).toFixed(1)} 厘米栅格`) : '';
  const banner = $('m-banner');
  banner.className = 'banner' + (placing ? ' placing' : '');
  banner.textContent = placing === POINT ? T('Press where the robot should go and drag towards where it should face. Esc cancels.', '在要去的位置按下，朝它该面对的方向拖。Esc 取消。')
    : placing ? T(`Marking "${placeLabel(placing)}": press at the position, drag towards the heading. Esc cancels.`, `正在标“${placeLabel(placing)}”：在位置处按下，朝面对的方向拖。Esc 取消。`)
    : !g ? T('No map: start mapping or navigation', '没有地图：请先启动建图或导航') : !m.robot ? T('Robot position unknown', '不知道机器人在哪') : '';
  canvas.classList.toggle('placing', !!placing);
  $('m-robot').disabled = !m.robot;
  $('m-point').classList.toggle('on', placing === POINT);
  $('m-file').textContent = T('Valid for this map set only. Saved in ', '只对当前地图集有效。保存于 ') + m.waypoint_file;
  const going = m.going, moving = going && !going.done;
  const index = checkIndex();
  $('m-point').disabled = !g || !(index.move_to && index.move_to.status === 'ok') || moving || active();
  // A drive that is not to a marked place (a point, a turn) has no card.
  const loose = going && !flows.waypoints.some(w => w.id === going.name);
  draw('m-trip', !loose ? '' : !going.done ? `<div class="callout busy"><b>${esc(T('Driving to ', '正在前往 ') + going.name)}</b><span>${esc(going.distance_m != null ? T(`${going.distance_m.toFixed(2)} m to go`, `还剩 ${going.distance_m.toFixed(2)} 米`) : stageText(going.stage))}</span>
      <button class="btn danger solid" data-halt="1">${T('Stop', '停下')}</button></div>`
    : going.error ? `<div class="callout error"><b>${esc(T('Last trip failed: ', '上次行驶失败：') + going.error)}</b></div>` : '');
  const ready = index.move_to && index.move_to.status === 'ok';
  const busy = active();    // a task is running

  // ---- navigation speed
  const n = snap.nav_speed;
  if (n) {
    const slider = $('m-speed');
    slider.min = n.min_percent;
    if (!speedHeld) { slider.value = n.percent; speedLabel(n.percent); }
    for (const b of $('m-speed-presets').children) b.classList.toggle('on', Number(b.dataset.speed) === Math.round(n.percent));
    const t = n.top || {};
    $('m-speed-note').textContent = (n.listening ? '' : T('Navigation is not running: the speed applies when it starts. ', '导航没有运行：启动后按这个速度走。'))
      + (t.linear ? T(`Top speed at 100%: ${t.linear} m/s forward, ${t.lateral} m/s sideways, ${t.angular} rad/s turning. `, `100% 时最快：前进 ${t.linear} 米/秒，横移 ${t.lateral} 米/秒，转向 ${t.angular} 弧度/秒。`) : '')
      + T('Applies at once, also to a drive under way. Near obstacles the robot still slows down.', '立刻生效，正在行驶时也生效。靠近障碍物时仍会自动减速。');
  }

  // ---- the robot
  const loc = index.localization;
  draw('m-pose', `<div class="ready-row"><div>${T('Position', '位置')}</div><b>${m.robot ? `x ${m.robot.x.toFixed(2)} · y ${m.robot.y.toFixed(2)} · ${m.robot.yaw_degrees.toFixed(0)}°` : T('unknown', '未知')}</b></div>`
    + (loc ? `<div class="ready-row"><div>${esc(S(loc.name))}</div><b class="${loc.status}">${esc(S(loc.detail))}</b></div>` : '')
    + (snap.simulated_navigation ? `<div class="ready-row"><div>${T('Navigation', '导航')}</div><b class="warn">${T('simulated: goals succeed without driving', '模拟：不行驶，直接算到达')}</b></div>` : ''));

  // ---- which map set
  const sets = m.sets, select = $('m-set');
  const options = sets.names.map(s => `<option value="${esc(s.name)}">${esc(s.name)}${s.has_map ? '' : T(' (no map yet)', '（还没建图）')}</option>`).join('');
  if (setsDrawn !== options + sets.current) { setsDrawn = options + sets.current; select.innerHTML = options; select.value = sets.current; }
  const picked = sets.names.find(s => s.name === select.value);
  $('m-load').disabled = !picked || select.value === sets.current || moving || busy || (sets.live && !picked.has_map);
  $('m-set-note').textContent = !sets.names.length ? T('No map sets yet: build a map first (mapping mode)', '还没有地图集：请先用建图模式建一张')
    : T(`In use: ${sets.current || '?'}. `, `使用中：${sets.current || '?'}。`) + (sets.live ? T('Load switches to the chosen set now.', '“载入”会立刻切换到选中的地图集。') : T('RTAB-Map is not running: Load takes effect at the next start.', 'RTAB-Map 没有运行：“载入”在下次启动时生效。'));

  // ---- the places
  draw('m-places', flows.waypoints.map(wp => {
    const p = m.waypoints[wp.id];
    const mine = going && going.name === wp.id;
    const trip = !mine ? '' : !going.done ? `<div class="trip">${esc(T('On the way', '正在前往') + (going.distance_m != null ? T(` · ${going.distance_m.toFixed(2)} m to go`, ` · 还剩 ${going.distance_m.toFixed(2)} 米`) : ` · ${stageText(going.stage)}`))}</div>`
      : going.error ? `<div class="trip error">${esc(T('Last trip failed: ', '上次行驶失败：') + going.error)}</div>` : `<div class="trip ok">${T('Arrived', '已到达')}</div>`;
    const why = !p ? T('Mark this place first', '请先标出这个路点') : !ready ? T('The navigation module is not running', '导航模块没有运行') : busy ? T('A task is running', '有任务正在运行') : moving ? T('Already driving somewhere', '已经在前往别处') : T('Drive the robot here', '让机器人开到这里');
    const go = mine && !going.done ? `<button class="btn danger solid" data-halt="1">${T('Stop', '停下')}</button>`
      : `<button class="btn primary" data-go="${esc(wp.id)}" ${p && ready && !moving && !busy ? '' : 'disabled'} title="${esc(why)}">${T('Go', '前往')}</button>`;
    const used = wp.used_by.length ? T('Used by: ', '用于：') + wp.used_by.map(taskName).join(T(', ', '、')) : T('Not used by a task', '没有任务用到');
    return `<div class="place ${placing === wp.id ? 'placing' : ''} ${mine && !going.done ? 'going' : ''} ${p ? '' : 'unset'}">
      <div class="top"><span class="swatch" style="background:${wpColor(wp.id)}"></span><b>${esc(S(wp.label))}</b><code>${esc(wp.id)}</code></div>
      <div class="where">${p ? `x ${p.x.toFixed(2)} · y ${p.y.toFixed(2)} · ${p.yaw_degrees.toFixed(0)}°` : T('Not marked yet', '还没标')} · ${esc(used)}</div>
      ${trip}
      <div class="acts">${go}<button class="btn ${placing === wp.id ? 'on' : ''}" data-place="${esc(wp.id)}">${placing === wp.id ? T('Marking…', '正在标…') : T('Mark on map', '在图上标')}</button>
        <button class="btn" data-here="${esc(wp.id)}" ${m.robot ? '' : 'disabled'}>${T('Use robot pose', '用当前位置')}</button>
        <button class="btn" data-clear="${esc(wp.id)}" ${p ? '' : 'disabled'}>${T('Clear', '清除')}</button></div>
    </div>`;
  }).join(''));
  drawMap();
}

async function saveWaypoint(body) {
  const reply = await post('/api/waypoint', body);
  explain(reply);
  const snap = store.snap;
  // Show it at once rather than at the next poll.
  if (reply.ok && snap) { if (body.clear) delete snap.map.waypoints[body.name]; else snap.map.waypoints[body.name] = {x: body.x, y: body.y, yaw_degrees: body.yaw_degrees}; }
  forget('m-places'); if (snap) update();
}
async function onPlaceClick(e) {
  const pick = name => e.target.closest(`[data-${name}]`);
  const place = pick('place'), here = pick('here'), clear = pick('clear'), go = pick('go'), halt = pick('halt');
  const snap = store.snap;
  if (halt) explain(await post('/api/go', {stop: true}));
  else if (go && !go.disabled) {
    if (snap.hardware_enabled && !confirm(T(`Motors are live. The robot will drive to "${placeLabel(go.dataset.go)}" now.\nMake sure the path is clear and someone is watching.`, `电机已上电，机器人将立即前往“${placeLabel(go.dataset.go)}”。\n请确认路线畅通，并且有人看着它。`))) return;
    go.disabled = true; explain(await post('/api/go', {name: go.dataset.go}));
  }
  else if (place) { placing = placing === place.dataset.place ? '' : place.dataset.place; update(); }
  else if (here && !here.disabled && snap.map.robot) { placing = ''; saveWaypoint(Object.assign({name: here.dataset.here}, snap.map.robot)); }
  else if (clear && !clear.disabled && confirm(T(`Clear the place "${placeLabel(clear.dataset.clear)}"?`, `清除路点“${placeLabel(clear.dataset.clear)}”？`))) saveWaypoint({name: clear.dataset.clear, clear: true});
}
async function drivePoint(d) {
  const snap = store.snap;
  if (snap.hardware_enabled && !confirm(T(`Motors are live. The robot will drive to x ${d.x.toFixed(2)}, y ${d.y.toFixed(2)} now.\nMake sure the path is clear and someone is watching.`, `电机已上电，机器人将立即开往 x ${d.x.toFixed(2)}、y ${d.y.toFixed(2)}。\n请确认路线畅通，并且有人看着它。`))) { update(); return; }
  explain(await post('/api/go', {x: d.x, y: d.y, yaw_degrees: d.yaw}));
  update();
}
async function loadSet() {
  const name = $('m-set').value, live = store.snap.map.sets.live;
  if (!confirm(T(`Switch to map set "${name}"?`, `切换到地图集“${name}”？`) + (live ? T('\nThe map loads now and the robot must find itself in it again.', '\n地图会立刻载入，机器人需要重新定位。') : ''))) return;
  $('m-load').disabled = true; notice(live ? T('Loading the map…', '正在载入地图…') : '');
  const reply = await post('/api/mapset', {name});
  explain(reply);
  if (reply.ok) { view.fitted = false; mapVersion = costVersion = 0; costShown = null; mapImage.removeAttribute('src'); placing = ''; }
}
