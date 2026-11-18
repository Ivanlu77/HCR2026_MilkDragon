// A camera picture: asks the backend for a JPEG a few times a second
// while it is on screen, and for nothing while it is not.
import {$, T, esc, store} from './core.js';

const NAMES = {detect: ['Detections', '识别画面'], rgb: ['Camera', '相机'], head: ['Policy: head', '策略：头部'], wrist: ['Policy: wrist', '策略：腕部']};
const widgets = {};     // element id -> {source, sources, busy, shown}

export function mount(id, sources) {
  const old = widgets[id];
  const w = widgets[id] = {sources, source: old && sources.includes(old.source) ? old.source : sources[0], busy: false, shown: false};
  $(id).innerHTML = `<div class="cam"><img alt=""><div class="cam-empty"></div></div>
    ${sources.length > 1 ? `<span class="seg cam-pick" role="group">${sources.map(s => `<button data-source="${s}">${esc(T(...NAMES[s]))}</button>`).join('')}</span>` : ''}`;
  const img = $(id).querySelector('img');
  img.addEventListener('load', () => { w.busy = false; w.shown = true; paint(id); });
  img.addEventListener('error', () => { w.busy = false; w.shown = false; paint(id); });
  $(id).addEventListener('click', e => { const b = e.target.closest('[data-source]'); if (b) { w.source = b.dataset.source; w.shown = false; paint(id); } });
  paint(id);
}

function paint(id) {
  const w = widgets[id], box = $(id);
  if (!box) return;
  const live = ((store.snap && store.snap.cameras) || []).find(c => c.id === w.source);
  box.querySelector('.cam').classList.toggle('on', w.shown);
  box.querySelector('.cam-empty').textContent = live && !live.live ? T('Nothing is publishing this camera', '这个相机现在没有画面发布') : T('Waiting for a picture…', '正在等画面…');
  for (const b of box.querySelectorAll('[data-source]')) b.classList.toggle('on', b.dataset.source === w.source);
}
export function update() { for (const id of Object.keys(widgets)) paint(id); }
// Show this source in a mounted widget (photos need the plain camera).
export function show(id, source) {
  const w = widgets[id];
  if (!w || !w.sources.includes(source) || w.source === source) return;
  w.source = source; w.shown = false; paint(id);
}
export const showing = id => widgets[id] && widgets[id].shown ? widgets[id].source : '';

setInterval(() => {
  for (const [id, w] of Object.entries(widgets)) {
    const box = $(id);
    // offsetParent is null while the workspace is hidden.
    if (!box || box.offsetParent === null || w.busy || document.hidden || !store.connected) continue;
    // Nothing publishes it: do not ask, and say so.
    const live = ((store.snap && store.snap.cameras) || []).find(c => c.id === w.source);
    if (!live || !live.live) { if (w.shown) { w.shown = false; paint(id); } continue; }
    w.busy = true;
    box.querySelector('img').src = `/api/camera.jpg?${w.source}&t=${Date.now()}`;
  }
}, 250);
