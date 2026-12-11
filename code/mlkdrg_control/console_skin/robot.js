// Robot panel for the MilkDragon console skin: the XLeRobot simulation
// model (model.bin, built by build_model.py) drawn as a turning line
// drawing, with callouts fed by the console's own /api/state replies.
// Display only: it never posts anything.
(() => {
  'use strict';
  const THREE_URL = '/skin/three.min.js';   // three.js r128 (MIT), served by the console
  const WORDS = {
    en: { title: 'Robot', head: 'Camera', arm: 'Arm', base: 'Base', mic: 'Mic', x: 'X', y: 'Y', yaw: 'Heading', none: 'no data', drag: 'Drag to turn' },
    zh: { title: '机器人', head: '相机', arm: '机械臂', base: '底盘', mic: '麦克风', x: 'X', y: 'Y', yaw: '航向', none: '无数据', drag: '拖动旋转' },
  };
  // callout -> ids in state.checks, first one found wins; anchor in model metres
  const CALLOUTS = [
    { key: 'head', checks: ['camera', 'oak_usb'], at: [0.02, 0, 1.12], side: 'right', top: '6%' },
    { key: 'arm', checks: ['arm_bridge', 'arm_serial'], at: [0.05, 0.3, 0.78], side: 'left', top: '30%' },
    { key: 'mic', checks: ['mic_usb'], at: [0, 0, 0.95], side: 'right', top: '34%' },
    { key: 'base', checks: ['base', 'wheel_serial'], at: [-0.15, -0.22, 0.06], side: 'right', top: '80%' },
  ];
  const lang = () => (document.documentElement.lang || 'en').startsWith('zh') ? 'zh' : 'en';
  const el = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text != null) n.textContent = text; return n; };

  const panel = el('section'); panel.id = 'robot-panel'; panel.setAttribute('data-i18n-skip', '');
  const title = el('h2');
  const view = el('div', 'robot-view');
  const lines = document.createElementNS('http://www.w3.org/2000/svg', 'svg'); lines.setAttribute('class', 'leaders');
  const hint = el('div', 'robot-hint');
  const read = el('div', 'robot-read');
  view.append(lines, hint); panel.append(title, view, read);
  const cells = {};
  for (const key of ['x', 'y', 'yaw']) {
    const cell = el('div'); cells[key] = { name: el('span'), value: el('b', null, '—') };
    cell.append(cells[key].value, cells[key].name); read.append(cell);
  }
  for (const c of CALLOUTS) {
    c.box = el('div', 'callout ' + c.side); c.box.style.top = c.top;
    c.dot = el('i', 'dot'); c.name = el('b'); c.detail = el('span');
    c.box.append(c.dot, c.name, c.detail); view.append(c.box);
    c.line = document.createElementNS('http://www.w3.org/2000/svg', 'line'); lines.append(c.line);
  }

  let state = null;
  const fmt = (v, digits) => (typeof v === 'number' && isFinite(v)) ? v.toFixed(digits) : '—';
  function refresh() {
    const w = WORDS[lang()];
    title.textContent = w.title; hint.textContent = w.drag;
    cells.x.name.textContent = w.x + ' m'; cells.y.name.textContent = w.y + ' m'; cells.yaw.name.textContent = w.yaw + ' °';
    const pose = state && state.map && state.map.robot;
    cells.x.value.textContent = fmt(pose && pose.x, 2);
    cells.y.value.textContent = fmt(pose && pose.y, 2);
    cells.yaw.value.textContent = fmt(pose && (pose.yaw_degrees != null ? pose.yaw_degrees : pose.yaw), 0);
    const all = state && state.checks ? [...(state.checks.hardware || []), ...(state.checks.software || [])] : [];
    for (const c of CALLOUTS) {
      const found = c.checks.map((id) => all.find((item) => item.id === id)).filter(Boolean);
      const live = found.find((item) => item.status !== 'off') || found[0];
      c.name.textContent = w[c.key];
      c.detail.textContent = live ? live.detail : w.none;
      c.dot.className = 'dot ' + (live ? live.status : '');
    }
  }
  // Listen in on the page's own polling instead of polling again.
  const realFetch = window.fetch;
  window.fetch = async function (...args) {
    const reply = await realFetch.apply(this, args);
    try {
      if (String(args[0]).startsWith('/api/state') && reply.ok) reply.clone().json().then((data) => { state = data; refresh(); }).catch(() => {});
    } catch (e) { /* display only */ }
    return reply;
  };
  new MutationObserver(refresh).observe(document.documentElement, { attributes: true, attributeFilter: ['lang'] });

  function draw(THREE, buffer) {
    const css = getComputedStyle(document.documentElement);
    const colour = (name, fallback) => new THREE.Color((css.getPropertyValue(name) || fallback).trim() || fallback);
    const LINE = [colour('--m-line', '#8fb2d6'), colour('--m-servo', '#37d66a'), colour('--m-line', '#8fb2d6'), colour('--m-cam', '#46b4ff')];
    const FILL = [colour('--m-fill', '#243040'), colour('--m-servo-fill', '#163824'), colour('--m-fill', '#243040'), colour('--m-cam-fill', '#143049')];
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    view.prepend(renderer.domElement);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(26, 1, 0.1, 50); camera.up.set(0, 0, 1);
    const robot = new THREE.Group(); scene.add(robot);
    const data = new DataView(buffer); let at = 4; const box = new THREE.Box3();
    for (let g = 0, groups = data.getUint32(0, true); g < groups; g++) {
      const kind = data.getUint32(at, true), count = data.getUint32(at + 4, true); at += 8;
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(buffer.slice(at, at + count * 4)), 3)); at += count * 4;
      robot.add(new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ color: FILL[kind] || FILL[0], side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 })));
      robot.add(new THREE.LineSegments(new THREE.EdgesGeometry(geometry, 32), new THREE.LineBasicMaterial({ color: LINE[kind] || LINE[0] })));
      geometry.computeBoundingBox(); box.union(geometry.boundingBox);
    }
    const size = box.getSize(new THREE.Vector3()), centre = box.getCenter(new THREE.Vector3());
    const radius = Math.hypot(size.x, size.y) / 2;
    for (const r of [radius * 0.75, radius * 1.15]) {
      const ring = new THREE.BufferGeometry().setFromPoints(Array.from({ length: 97 }, (_, i) => new THREE.Vector3(Math.cos(i / 96 * 6.2832) * r, Math.sin(i / 96 * 6.2832) * r, 0)));
      scene.add(new THREE.Line(ring, new THREE.LineBasicMaterial({ color: colour('--outline', '#2a3644') })));
    }
    let yaw = -0.6, dragging = false, lastX = 0, idle = 0;
    const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
    view.addEventListener('pointerdown', (e) => { dragging = true; lastX = e.clientX; view.setPointerCapture(e.pointerId); });
    view.addEventListener('pointermove', (e) => { if (dragging) { yaw += (e.clientX - lastX) * 0.01; lastX = e.clientX; idle = 0; } });
    const release = () => { dragging = false; };
    view.addEventListener('pointerup', release); view.addEventListener('pointercancel', release);
    const point = new THREE.Vector3();
    let width = 0, height = 0, before = performance.now();
    function frame(now) {
      requestAnimationFrame(frame);
      const dt = Math.min(0.1, (now - before) / 1000); before = now;
      const w = view.clientWidth, h = view.clientHeight;
      if (!w || !h) return;
      if (w !== width || h !== height) {
        width = w; height = h; renderer.setSize(w, h, false); camera.aspect = w / h;
        const half = Math.tan(camera.fov * Math.PI / 360);
        const distance = Math.max(size.z / 2 / half, radius / (half * camera.aspect)) * 1.0;
        camera.position.set(distance * 0.94, 0, centre.z + distance * 0.34); camera.lookAt(0, 0, centre.z); camera.updateProjectionMatrix();
        lines.setAttribute('viewBox', `0 0 ${w} ${h}`);
      }
      idle += dt;
      if (!dragging && !still && idle > 1.5) yaw += dt * 0.22;
      robot.rotation.z = yaw;
      renderer.render(scene, camera);
      const frameBox = view.getBoundingClientRect();
      for (const c of CALLOUTS) {
        point.set(...c.at).applyAxisAngle(camera.up, yaw).project(camera);
        const label = c.box.getBoundingClientRect();
        c.line.setAttribute('x1', (point.x + 1) / 2 * w); c.line.setAttribute('y1', (1 - point.y) / 2 * h);
        c.line.setAttribute('x2', (c.side === 'left' ? label.right : label.left) - frameBox.left);
        c.line.setAttribute('y2', label.top + label.height / 2 - frameBox.top);
      }
    }
    requestAnimationFrame(frame);
  }

  function start() {
    const main = document.querySelector('main');
    if (!main) return;
    main.prepend(panel); refresh();
    const script = document.createElement('script'); script.src = THREE_URL;
    script.onload = () => realFetch('/skin/model.bin').then((r) => r.ok ? r.arrayBuffer() : Promise.reject(r.status))
      .then((buffer) => draw(window.THREE, buffer)).catch((error) => { hint.textContent = 'model: ' + error; });
    script.onerror = () => { hint.textContent = 'three.js not reachable'; };
    document.head.append(script);
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start); else start();
})();
