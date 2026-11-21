// Command-line tools run from the page: a start button, what the tool
// needs, and what it prints.
import {$, T, active, esc, explain, post, store} from './core.js';

const WORDS = {
  wake_turn: ['Wake word: turn to the voice', '唤醒词：转向说话的人', 'Over and over: say "MilkDragon" or "Hey Nailong" and the base turns to where the voice came from. Each line shows the word, the direction and how sure the microphones were. Starts no task.', '循环测试：说 “MilkDragon” 或 “Hey Nailong”，底盘就转向声音来的方向。每一行显示听到的词、方向和麦克风有多确定。不会启动任务。',
    'Robot stack running with voice on (start.sh), motors enabled, floor around the robot clear. Do not press Start while it runs.', '整机在运行且语音开着（start.sh）、电机上电、周围地面清空。测试期间不要按“开始”。'],
  direction: ['Microphone directions', '麦克风方向', 'Lines the microphone directions up with the base turns. Stand 1 m in front of the robot and clap when told to.', '让“声音来自哪”和底盘转角对上。站在机器人正前方约 1 米，听到提示就拍手。',
    'Task Manager running, voice off, motors enabled, floor around the robot clear: the base turns by itself.', '任务管理在运行、语音关闭、电机上电、周围地面清空：底盘会自己转。'],
  mouse_distance: ['Floor mouse: straight line', '地面鼠标：走直线', 'Drives straight until the mouse has counted a fixed distance. Measure the real distance with a tape.', '直线行驶到鼠标数够固定计数为止。用卷尺量出实际走了多远。',
    'Base running with use_mouse:=false (no mouse_odom node), motors enabled, about 1 m of free floor ahead.', '底盘以 use_mouse:=false 启动（没有 mouse_odom 节点）、电机上电、前方约 1 米无障碍。'],
  mouse_rotation: ['Floor mice: turning', '地面鼠标：原地转', 'Turns the base in steps and fits the second mouse against the phone compass.', '底盘分步原地转，用手机指南针标定第二只鼠标。',
    'Base running with use_mouse:=false, phone compass on and connected, motors enabled, floor around the robot clear.', '底盘以 use_mouse:=false 启动、手机指南针已连接、电机上电、周围地面清空。'],
  record: ['Record demonstrations', '录制示范数据', 'Runs the LeRobot recording script: leader and follower arm, head and wrist camera, into data/<dataset>.', '运行 LeRobot 录制脚本：主从机械臂、头部和腕部相机，保存到 data/<数据集>。',
    'Nothing else may hold the arm or the cameras: stop the robot launch (arm bridge, OAK-D driver) first. The follower arm moves with the leader.', '机械臂和相机不能被别的程序占用：先停掉整机启动（机械臂桥、OAK-D 驱动）。从臂会跟着主臂动。'],
};
const LABELS = {counts: ['Counts', '计数'], direction: ['Direction (1 / -1)', '方向（1 / -1）'], dataset: ['Dataset (name/dataset)', '数据集（名字/数据集）'], task: ['Task description', '任务描述']};
const lang = () => document.documentElement.lang.startsWith('zh') ? 1 : 0;
const boxes = {};   // element id -> the tool ids it lists
const typed = {};   // input values, kept across redraws

export function mount(id, ids) {
  boxes[id] = ids;
  $(id).innerHTML = `<div class="tool-list"></div><pre class="tool-out" hidden></pre>`;
  $(id).addEventListener('input', e => { if (e.target.dataset.field) typed[e.target.dataset.field] = e.target.value; });
  $(id).addEventListener('click', async e => {
    const start = e.target.closest('[data-tool]'), stop = e.target.closest('[data-tool-stop]');
    if (stop) explain(await post('/api/tool', {stop: true}));
    else if (start && !start.disabled) {
      const tool = store.snap.tools.tools.find(t => t.id === start.dataset.tool);
      const w = WORDS[tool.id];
      if (!confirm(T('Start "', '启动“') + (w ? w[lang()] : tool.name) + T('"?\n\nIt needs: ', '”？\n\n它需要：') + (w ? w[4 + lang()] : tool.needs))) return;
      const params = {}, texts = {};
      for (const name of Object.keys(tool.params)) params[name] = typed[`${tool.id}.${name}`] ?? tool.params[name][0];
      for (const name of tool.texts) texts[name] = typed[`${tool.id}.${name}`] ?? '';
      explain(await post('/api/tool', {id: tool.id, params, texts}));
    }
  });
}

let drawn = {};
export function reset() { drawn = {}; }
export function update() {
  const state = store.snap && store.snap.tools;
  if (!state) return;
  for (const [id, ids] of Object.entries(boxes)) {
    const box = $(id);
    if (!box || box.offsetParent === null) continue;
    const tools = state.tools.filter(t => ids.includes(t.id));
    const html = tools.map(t => {
      const w = WORDS[t.id] || [t.name, t.name, t.what, t.what, t.needs, t.needs];
      const mine = state.running === t.id;
      const fields = Object.keys(t.params).concat(t.texts).map(name => {
        const key = `${t.id}.${name}`, value = typed[key] ?? (t.params[name] ? t.params[name][0] : '');
        return `<label class="field inline">${esc(T(...(LABELS[name] || [name, name])))}<input ${t.params[name] ? `type="number" min="${t.params[name][1]}" max="${t.params[name][2]}"` : 'type="text"'} data-field="${key}" value="${esc(value)}"></label>`;
      }).join('');
      return `<div class="tool ${mine ? 'running' : ''} ${t.available ? '' : 'missing'}">
        <div class="top"><div><b>${esc(w[lang()])}</b><span>${esc(w[2 + lang()])}</span><span class="needs">${esc(T('Needs: ', '需要：') + w[4 + lang()])}</span></div>
          ${mine ? `<button class="btn danger solid" data-tool-stop="1">${T('Stop', '停止')}</button>`
            : `<button class="btn" data-tool="${t.id}" ${t.available && !state.running && !active() ? '' : 'disabled'}>${T('Start', '启动')}</button>`}</div>
        ${t.available ? (fields ? `<div class="fields">${fields}</div>` : '') : `<p class="fine">${T('Not set up: start the console with record_script:=<path to commands/record.sh>.', '还没配置：启动控制台时加上 record_script:=<commands/record.sh 的路径>。')}</p>`}
      </div>`;
    }).join('');
    // Typing in a field must survive the next poll: redraw only on change.
    const key = id + (state.running || '') + html.length + (active() ? 1 : 0) + lang();
    if (drawn[id] !== key) { drawn[id] = key; box.querySelector('.tool-list').innerHTML = html; }
    const out = box.querySelector('.tool-out'), shows = ids.includes(state.last) && state.lines.length > 0;
    out.hidden = !shows;
    if (shows && out.dataset.count !== String(state.count)) {
      const stick = out.scrollHeight - out.scrollTop - out.clientHeight < 40;
      out.dataset.count = state.count; out.textContent = state.lines.join('\n');
      if (stick) out.scrollTop = out.scrollHeight;
    }
  }
}
