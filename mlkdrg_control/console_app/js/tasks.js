// Tasks: choose how the command is understood, set breakpoints on the
// steps, start part-way through. For whoever is debugging a task.
import {$, S, T, STEP_TEXT, lacks, understood, active, choice, control, draw, esc, manual, placeLabel, pushBreakpoints, save, startRun, stateWords, stepRows, store, taskName, taskReadiness, explain} from './core.js';

export function build() {
  $('view-tasks').innerHTML = `
  <div class="cols">
    <div class="col">
      <div class="card">
        <h2>${T('How the command is decided', '指令怎么定')}</h2>
        <div class="seg block" id="t-mode" role="group">
          <button data-mode="manual">${T('Chosen here', '这里指定')}</button><button data-mode="llm">${T('Follow spoken command', '按语音指令')}</button>
        </div>
        <p class="fine" id="t-mode-hint"></p>
        <div class="choices" id="t-tasks"></div>
        <label class="field" id="t-object-wrap">${T('Object to fetch (optional)', '要取的物品（可不填）')}<input type="text" id="t-object"></label>
      </div>
      <div class="card">
        <h2>${T('Pausing', '暂停')}</h2>
        <label class="tick-box"><input type="checkbox" id="t-all"> ${T('Pause after every step', '每一步后都暂停')}</label>
        <p class="fine">${T('A breakpoint fires after its step succeeded: the robot stops and waits for Continue. A failed step does not pause, it fails.', '暂停点在那一步成功之后生效：机器人停下，等你点“继续”。失败的步骤不会暂停，而是直接进入失败。')}</p>
      </div>
    </div>
    <div class="col wide">
      <div class="card">
        <div class="card-head"><h2 id="t-title"></h2><span class="state-tag" id="t-state"></span></div>
        <div class="steps" id="t-steps"></div>
        <div class="callout warn" id="t-startat" hidden></div>
        <div class="callout warn" id="t-missing" hidden></div>
        <div class="bar">
          <button class="btn primary xl" id="t-start"></button>
          <button class="btn primary xl" id="t-continue" hidden></button>
          <button class="btn primary xl" id="t-confirm" hidden></button>
          <button class="btn primary xl" id="t-reset" hidden></button>
          <button class="btn danger" id="t-cancel"></button>
        </div>
      </div>
    </div>
    <div class="col">
      <div class="card">
        <h2>${T('What each task still needs', '每个任务还差什么')}</h2>
        <div id="t-ready"></div>
        <p class="fine">${T('Checked: the modules each step uses, the places it drives to, the arm motions taught, and the alignment distance where the detector knows the object. Where it does not know the object, the arm starts straight after the drive.', '检查了：每一步用到的模块、要去的路点、已示教的机械臂动作，以及识别模型认识目标处的对准距离。模型不认识目标的地方，导航到位后直接动手臂。')}</p>
      </div>
    </div>
  </div>`;
  $('t-mode').addEventListener('click', e => {
    const b = e.target.closest('[data-mode]'); if (!b || b.disabled) return;
    choice.understand = b.dataset.mode; save(); update();
  });
  $('t-tasks').addEventListener('click', e => {
    const b = e.target.closest('[data-task]'); if (!b || b.disabled) return;
    choice.task = b.dataset.task; choice.startAt = ''; save(); update();
  });
  $('t-steps').addEventListener('click', e => {
    const bp = e.target.closest('[data-bp]'), st = e.target.closest('[data-start]');
    if (bp && !bp.disabled) {
      const name = bp.dataset.bp, i = choice.bp.indexOf(name);
      if (i >= 0) choice.bp.splice(i, 1); else choice.bp.push(name);
      save(); update();
      if (active()) pushBreakpoints().then(r => { if (!r.ok) explain(r); });
    } else if (st) {
      choice.startAt = choice.startAt === st.dataset.start ? '' : st.dataset.start;
      save(); update();
    }
  });
  $('t-object').addEventListener('input', e => { choice.object = e.target.value; save(); });
  $('t-all').addEventListener('change', e => {
    choice.all = e.target.checked; save(); update();
    if (active()) pushBreakpoints().then(r => { if (!r.ok) explain(r); });
  });
  $('t-start').addEventListener('click', () => startRun(choice.understand));
  $('t-continue').addEventListener('click', () => control('CONTINUE'));
  $('t-confirm').addEventListener('click', () => control('CONFIRM'));
  $('t-reset').addEventListener('click', () => control('RESET'));
  $('t-cancel').addEventListener('click', () => control('CANCEL'));
  syncInputs();
}

export function syncInputs() {
  if (!$('t-object')) return;
  $('t-object').value = choice.object; $('t-all').checked = choice.all;
}

export function update() {
  if (!store.flows || !store.snap) return;
  const {snap, flows} = store, t = snap.task, s = t.state, up = !!s;
  const {rows, task, known, running, missing} = stepRows();
  const marked = name => choice.all || choice.bp.includes(name);

  for (const b of $('t-mode').children) { b.classList.toggle('on', (b.dataset.mode === 'manual') === manual()); b.disabled = running; }
  $('t-mode-hint').textContent = known ? T(`This run: ${taskName(t.task_type)}`, `本次任务：${taskName(t.task_type)}`) + (snap.voice && snap.voice.understood ? ` (${understood(snap.voice.understood)})` : '')
    : manual() ? T('The run does the task chosen below, whatever is said after the wake word. The LLM is not called.', '唤醒后不管说什么，都执行下面选中的任务，不调用 LLM。')
    : T('The LLM chooses the task from what is said after the wake word (keyword rules without an API key). It is marked below once understood.', 'LLM 根据唤醒后说的话决定任务（没有 API 密钥时用关键词规则），听懂后会在下面标出。');
  draw('t-tasks', Object.keys(flows.tasks).map(k => {
    const r = taskReadiness(k);
    return `<button data-task="${k}" class="${k === task ? 'on' : ''}" ${running || !manual() ? 'disabled' : ''}>
      <b>${esc(taskName(k))}</b><span class="${r.ready ? '' : 'error'}">${k} · ${r.ready ? T('ready', '前提齐全') : T(`${lacks(r).length} missing`, `差 ${lacks(r).length} 项`)}</span></button>`;
  }).join(''));
  $('t-object-wrap').hidden = !(manual() && task.startsWith('FETCH'));
  $('t-object').disabled = active();
  $('t-all').checked = choice.all;

  $('t-title').textContent = task ? taskName(task) : T('The task is decided by the LLM', '任务由 LLM 决定');
  $('t-state').textContent = stateWords(s).title;
  draw('t-steps', rows.map(r => {
    const name = r.step.name;
    // The pause "after listen" comes once the task is known.
    const dot = !r.last && !choice.all;
    const target = r.step.kind === 'NAVIGATE' && r.step.target ? ` → ${placeLabel(r.step.target)}` : '';
    const tag = {done: T('done', '已完成'), now: T('in progress', '进行中'), paused: T('paused here', '在这里暂停'), failed: T('failed', '失败')}[r.status] || '';
    return `<div class="step ${r.status} ${r.skipped ? 'skipped' : ''} ${marked(name) && !r.last ? 'bp' : ''} ${r.first ? 'sep' : ''} ${r.isTask ? '' : 'shared'}">
      <button class="gutter" data-bp="${name}" aria-pressed="${marked(name)}" aria-label="${esc(T('Pause after ', '在这一步之后暂停：') + S(name))}"
        title="${r.last ? T('No pause after the last step', '最后一步之后不能暂停') : T('Pause after this step', '在这一步之后暂停')}" ${dot ? '' : 'disabled'}><i></i></button>
      <div class="label"><b>${esc(S(name))}</b><span>${esc(S(STEP_TEXT[name] || '') + target)} · <code>${name}</code></span>
        ${marked(name) && !r.last ? `<em class="warn">${T('pauses after this step', '成功后暂停')}</em>` : ''}
        ${r.lacks.length && !running ? `<em class="error">${esc(T('Not ready: ', '未就绪：') + r.lacks.map(S).join(T(', ', '、')))}</em>` : ''}</div>
      <div class="side">${tag ? `<span class="tag ${r.status}">${tag}</span>` : ''}
        ${r.isTask && !running && manual() ? `<button class="btn small ${choice.startAt === name ? 'on' : ''}" data-start="${name}">${choice.startAt === name ? T('Starts here ✓', '从这步开始 ✓') : T('Start here', '从这步开始')}</button>` : ''}</div>
    </div>`;
  }).join('') + (task ? '' : `<div class="step pending"><span></span><div class="label"><span>${T('The steps of the task appear here once the LLM has understood the command.', 'LLM 听懂指令后，任务的步骤会显示在这里。')}</span></div></div>`));
  const from = $('t-startat');
  from.hidden = !(manual() && choice.startAt && !running);
  if (!from.hidden) from.textContent = T(`Starting at "${S(choice.startAt)}": the earlier steps count as done. The robot must already be where that step expects; nothing checks.`, `从“${S(choice.startAt)}”开始：前面的步骤算作已完成。机器人必须已经在这一步需要的位置，没有任何检查会替你确认。`);
  const miss = $('t-missing');
  miss.hidden = !(s === 'IDLE' && missing.length);
  if (!miss.hidden) miss.textContent = T(`Not ready: ${missing.map(S).join(', ')}. You can still start; the run will fail at those steps.`, `以下模块未就绪：${missing.map(S).join('、')}。仍然可以开始，但会在用到它们的步骤失败。`);

  const waiting = s === 'WAIT_WAKE', start = $('t-start');
  start.hidden = up && s !== 'IDLE' && !waiting;
  start.disabled = !up || waiting;
  start.textContent = waiting ? T('Waiting for the wake word…', '等待唤醒词…') : T('Start', '开始');
  $('t-continue').hidden = s !== 'PAUSED'; $('t-continue').textContent = T('Continue', '继续');
  $('t-confirm').hidden = !(s === 'WAIT_LOAD' || s === 'WAIT_TAKE'); $('t-confirm').textContent = T('User confirmed', '用户已确认');
  $('t-reset').hidden = s !== 'FAILED'; $('t-reset').textContent = T('Reset', '复位');
  const cancel = $('t-cancel');
  cancel.disabled = !up || s === 'IDLE' || s === 'FAILED'; cancel.textContent = T('Cancel', '取消');

  draw('t-ready', Object.keys(flows.tasks).map(key => {
    const r = taskReadiness(key);
    return `<div class="need ${r.ready ? 'ok' : 'error'}"><b>${esc(taskName(key))}</b>
      ${r.ready ? `<span>${T('Modules running, places marked, arm taught.', '模块在运行，路点已标，机械臂已示教。')}</span>` : ''}
      ${r.places.length ? `<span>${esc(T('Places not marked: ', '没标的路点：') + r.places.map(placeLabel).join(T(', ', '、')))} · <a href="#map">${T('mark them', '去标')}</a></span>` : ''}
      ${r.gaps.length ? `<span>${esc(lacks({places: [], modules: [], gaps: r.gaps}).join(T('; ', '；')))} · <a href="#manual">${T('teach / save', '去示教')}</a></span>` : ''}
      ${r.modules.length ? `<span>${esc(T('Not ready: ', '未就绪：') + r.modules.map(S).join(T(', ', '、')))} · <a href="#system">${T('see why', '看原因')}</a></span>` : ''}</div>`;
  }).join(''));
}
