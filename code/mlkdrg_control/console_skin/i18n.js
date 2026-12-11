// Product wording and the English / Chinese switch for the console.
//
// The page's own script writes developer English. This layer rewrites
// what is shown, per language, without touching that script: it watches
// the page and replaces whole text nodes and tooltips from the tables
// below (TEXT: exact strings; RULES: strings with values in them).
// The log is left alone. A string with no entry is shown as it is.
(() => {
'use strict';
const KEY = 'mlkdrg-lang';
let lang = 'en';
try { lang = localStorage.getItem(KEY) || (navigator.language.startsWith('zh') ? 'zh' : 'en'); } catch (e) {}

// source string: [English shown, Chinese shown]; the table is words.js
const TEXT = window.MLKDRG_TEXT;
const TASKS = {FETCH_BOX: 'Fetch from box', FETCH_TABLE: 'Fetch from table', TURN_OFF_LIGHT: 'Turn off light', THROW_TRASH: 'Throw trash'};
const pick = (en, zh) => lang === 'zh' ? zh : en;
const word = s => { const e = TEXT[s]; return e ? e[lang === 'zh' ? 1 : 0] : s; };

// Strings that carry values. Each returns the shown text.
const RULES = [
  [/^Connections (\d+)\/(\d+)(?:, (\d+) (failed|with a problem))?$/, m => pick(`System ${m[1]}/${m[2]}`, `系统 ${m[1]}/${m[2]}`) + (m[3] ? pick(` · ${m[3]} ${m[4] === 'failed' ? 'offline' : 'warning'}`, ` · ${m[3]} 项${m[4] === 'failed' ? '离线' : '异常'}`) : '')],
  [/^(\d+) \/ (\d+) ok$/, m => pick(`${m[1]} / ${m[2]} ready`, `${m[1]} / ${m[2]} 就绪`)],
  [/^This run: (.+?)(?: \((.*)\))?$/, m => pick('Mission: ', '本次任务：') + word(m[1]) + (m[2] ? ` (${m[2]})` : '')],
  [/^Not ready: (.+)$/, m => pick('Needs: ', '未就绪：') + m[1].split(', ').map(word).join(pick(', ', '、'))],
  [/^Modules this run needs are not ready: (.+)\. You can still start; the run will fail at those steps\.$/, m => pick(`Not ready: ${m[1].split(', ').map(word).join(', ')}. You can still start, but those steps will fail.`, `以下模块未就绪：${m[1].split(', ').map(word).join('、')}。仍可开始，但相关步骤会失败。`)],
  [/^(.+) → ([\w-]+)$/, m => `${word(m[1])} → ${m[2]}`],
  [/^Using set "(.*)"\. (Load switches RTAB-Map.*|RTAB-Map is not running.*)$/, m => pick(`Active map: ${m[1]}. `, `当前地图：${m[1]}。`) + (m[2].startsWith('Load') ? pick('Load switches to the selected map now.', '点击加载立即切换到所选地图。') : pick('Load takes effect at the next start.', '加载将在下次启动时生效。'))],
  [/^Placing "(.*)": press at the position, drag towards the heading\. Esc cancels\.$/, m => pick(`Setting "${word(m[1])}": press at the position, drag toward the heading. Esc cancels.`, `正在标定"${word(m[1])}"：在位置处按下，朝面向方向拖动。按 Esc 取消。`)],
  [/^Saved in (.+)$/, m => pick('Saved to ', '保存于 ') + m[1]],
  [/^Driving here: ([^,]+)(?:, ([\d.]+) m left)?$/, m => pick('On the way', '正在前往') + (m[2] ? pick(` · ${m[2]} m to go`, ` · 还剩 ${m[2]} 米`) : '')],
  [/^Last drive: (.+)$/, m => pick('Last trip failed: ', '上次行驶失败：') + m[1]],
  [/^([\d.]+) × ([\d.]+) m, ([\d.]+) cm cells$/, m => pick(`${m[1]} × ${m[2]} m · ${m[3]} cm grid`, `${m[1]} × ${m[2]} 米 · ${m[3]} 厘米栅格`)],
  [/^On, sending to (\S+)( \(overrides navigation while a key is held\))?(, dry run)?$/, m => pick('Active', '已开启') + (m[2] ? pick(' · overrides navigation while a key is held', ' · 按键时优先于导航') : '') + (m[3] ? pick(' · simulation', ' · 模拟') : '')],
  [/^Nothing listens on (\S+): the base is not running$/, () => pick('The base is not running', '底盘未运行')],
  [/^(.+) \(no map yet\)$/, m => m[1] + pick(' (empty)', '（空）')],
  [/^Motors are enabled: the robot will drive to "(.*)" now\.\n[\s\S]*$/, m => pick(`Motors are live. The robot will drive to "${m[1]}" now.\nMake sure the path is clear and someone is watching.`, `电机已启用，机器人将立即前往"${m[1]}"。\n请确认路径畅通，并有人在旁看护。`)],
  [/^Clear the "(.*)" waypoint\?$/, m => pick(`Clear the "${m[1]}" waypoint?`, `清除路点"${m[1]}"？`)],
  [/^Use map set "(.*)"\?(\n[\s\S]*)?$/, m => pick(`Switch to map "${m[1]}"?`, `切换到地图"${m[1]}"？`) + (m[2] ? pick('\nThe map loads now and the robot must locate itself in it again.', '\n地图将立即加载，机器人需要重新定位。') : '')],
  [/^Motors are enabled: the robot will really move after the wake word\.\n[\s\S]*$/, () => pick('Motors are live. The robot will move after the wake word.\nMake sure the area is clear and someone is watching.', '电机已启用，唤醒后机器人会真实移动。\n请确认周围无障碍，并有人在旁看护。')],
  [/^(FETCH_BOX|FETCH_TABLE|TURN_OFF_LIGHT|THROW_TRASH)(\s+\S+)?$/, m => word(TASKS[m[1]]) + (m[2] || '')],
];

function show(source) {
  const s = source.trim();
  if (!s) return source;
  let out = TEXT[s] ? word(s) : null;
  if (out === null) for (const [pattern, make] of RULES) { const m = s.match(pattern); if (m) { out = make(m); break; } }
  return out === null ? source : source.replace(s, () => out);
}

const texts = new WeakMap();    // text node -> {source, shown}
const attrs = new WeakMap();    // element -> {name: {source, shown}}
const ATTRS = ['title', 'placeholder', 'aria-label'];
const skipped = node => { const e = node.nodeType === 1 ? node : node.parentElement; return !e || e.closest('#log, script, style, [data-i18n-skip]'); };

function doText(node) {
  if (skipped(node)) return;
  const saved = texts.get(node), now = node.nodeValue;
  const source = saved && saved.shown === now ? saved.source : now;
  const shown = show(source);
  texts.set(node, {source, shown});
  if (shown !== now) node.nodeValue = shown;
}
function doAttrs(element) {
  if (skipped(element)) return;
  let saved = attrs.get(element);
  for (const name of ATTRS) {
    if (!element.hasAttribute(name)) continue;
    const now = element.getAttribute(name), old = saved && saved[name];
    const source = old && old.shown === now ? old.source : now;
    const shown = show(source);
    if (!saved) attrs.set(element, saved = {});
    saved[name] = {source, shown};
    if (shown !== now) element.setAttribute(name, shown);
  }
}
function sweep(root) {
  if (root.nodeType === 3) return doText(root);
  if (root.nodeType !== 1) return;
  doAttrs(root);
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT);
  for (let n = walker.nextNode(); n; n = walker.nextNode()) n.nodeType === 3 ? doText(n) : doAttrs(n);
}
const observer = new MutationObserver(records => {
  for (const r of records) {
    if (r.type === 'childList') r.addedNodes.forEach(sweep);
    else if (r.type === 'characterData') doText(r.target);
    else doAttrs(r.target);
  }
  observer.takeRecords();     // drop the changes this pass made itself
});

function apply() {
  document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en';
  for (const b of document.querySelectorAll('#lang button')) b.classList.toggle('on', b.dataset.lang === lang);
  sweep(document.body);
  observer.takeRecords();
}
function setLanguage(next) {
  lang = next;
  try { localStorage.setItem(KEY, lang); } catch (e) {}
  apply();
}

// Text the page draws or asks outside the document.
for (const name of ['fillText', 'strokeText']) {
  const draw = CanvasRenderingContext2D.prototype[name];
  CanvasRenderingContext2D.prototype[name] = function (text, ...rest) { return draw.call(this, show(String(text)), ...rest); };
}
const ask = window.confirm.bind(window);
window.confirm = message => ask(show(String(message)));

document.getElementById('lang').addEventListener('click', e => { const b = e.target.closest('[data-lang]'); if (b) setLanguage(b.dataset.lang); });
observer.observe(document.body, {subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ATTRS});
apply();
})();
