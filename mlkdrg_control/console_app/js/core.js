// What every workspace shares: the latest reply from the backend, the
// user's choices, the two languages, and small helpers.

export const $ = id => document.getElementById(id);
export const esc = s => String(s).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));

// ---- language ----
// T(en, zh) is for the page's own words. S(text) is for what the backend
// says in developer English: it is looked up in console_skin/words.js.
const LANG_KEY = 'mlkdrg-lang';
let lang = 'en';
try { lang = localStorage.getItem(LANG_KEY) || (navigator.language.startsWith('zh') ? 'zh' : 'en'); } catch (e) { /* private mode */ }
export const language = () => lang;
export const T = (en, zh) => lang === 'zh' ? zh : en;
const WORDS = window.MLKDRG_TEXT || {};
export const S = text => { const entry = WORDS[String(text).trim()]; return entry ? entry[lang === 'zh' ? 1 : 0] : String(text); };
export function setLanguage(next) {
  lang = next === 'zh' ? 'zh' : 'en';
  try { localStorage.setItem(LANG_KEY, lang); } catch (e) { /* private mode */ }
}

// ---- what the backend calls things ----
export const TASK_NAMES = {FETCH_BOX: 'Fetch from box', FETCH_TABLE: 'Fetch from table', TURN_OFF_LIGHT: 'Turn off light', THROW_TRASH: 'Throw trash'};
export const taskName = type => S(TASK_NAMES[type] || type);
export const STEP_TEXT = {
  turn_to_user: 'Wake word, then turn to the voice', listen: 'Listen for the command',
  go_to_source: 'Drive to the pick-up point', pick: 'Arm picks onto the tray', go_to_user: 'Drive to the user',
  present_tray: 'Turn 180° so the tray faces the user', wait_take: 'Wait for the user to take the item', wait_load: 'Wait for the user to load the trash',
  go_to_bin: 'Drive to the bin', drop: 'Arm drops the trash', go_to_switch: 'Drive to the light switch',
  switch_off: 'Arm turns off the light', back_off: 'Back away from the object', return_home: 'Return home',
};
export const ERROR_TEXT = {
  NO_COSTMAP: ['No costmap answers: start navigation (or mapping) first', '没有代价地图响应：请先启动导航（或建图）'],
  TASK_MANAGER_UNAVAILABLE: 'The Task Manager does not answer: start task_manager.launch.py first',
  BUSY: 'The Task Manager is busy (not idle)', FAILED_NEEDS_RESET: 'The last task failed: click Reset first',
  WAYPOINT_NOT_SET: 'This pose is not set yet', MOVE_TO_UNAVAILABLE: 'The MoveTo server is not running: start task_manager.launch.py',
  ALREADY_GOING: 'The robot is already driving to a pose: stop that first', UNKNOWN_MAP_SET: 'No such map set',
  MAP_SET_HAS_NO_MAP: 'This map set has no map yet: survey it first (mapping.launch.py map:=<name>)',
  RTABMAP_DID_NOT_ANSWER: 'RTAB-Map did not finish loading the map in time; check its terminal',
  UNKNOWN_WAYPOINT: 'No such waypoint', BAD_WAYPOINT_VALUE: 'The pose is not a number',
  UNKNOWN_START_STEP: 'The start step is not part of this task', NOT_PAUSED: 'Not at a breakpoint',
  NOT_OWNED: 'Started by the launch file; cannot be switched off here', UNKNOWN_SWITCH: 'No such switch',
  UNKNOWN_TURN_HEADING: ['No such heading source', '没有这个朝向来源'],
  VOICE_NODE_UNAVAILABLE: 'The voice node is not running: it hears the wake word and submits the task. Start with --voice (voice:=true)',
  INVALID_TASK: 'Choose one of the four tasks first', NOT_STARTED: 'No run was started',
  UNKNOWN_OPERATION: ['The arm has no such operation', '机械臂没有这个动作'], UNKNOWN_TEACH_COMMAND: ['Unknown teaching command', '未知的示教指令'],
  NO_JOINT_STATES: ['The arm reports no joint angles: is the arm bridge running?', '读不到机械臂关节角：机械臂桥在运行吗？'],
  ARM_SERVER_UNAVAILABLE: ['Nothing serves /manipulation/execute (start with arm:=local, or arm:=remote and arm_station on the arm Jetson, or arm:=sim)', '没有节点提供 /manipulation/execute（启动时加 arm:=local；或加 arm:=remote 并在机械臂 Jetson 上运行 arm_station；或用 arm:=sim）'],
  UNKNOWN_ODOM_MODE: ['No such odometry mode', '没有这种里程计模式'], NO_ODOM_SELECT: ['The odometry filter is not running under this launch, so it cannot be changed here', '这次启动里没有运行里程计滤波器，这里无法切换'],
  ARM_MODE_DISABLED: ['Arm steps are disabled', '机械臂步骤已关闭'],
  ARM_BUSY: ['The arm is already doing an operation', '机械臂正在执行别的动作'], ALIGN_SERVER_UNAVAILABLE: ['Object alignment is not running (object_depth.launch.py)', '物体对准没有运行（object_depth.launch.py）'],
  TOOL_RUNNING: ['Another tool is running: stop it first', '有别的工具在运行，请先停掉'], UNKNOWN_TOOL: ['No such tool', '没有这个工具'], NO_RECORD_SCRIPT: ['No recording script is configured', '没有配置录制脚本'],
  NOT_LOCALIZED_YET: ['Localize first, then call the robot: it has not matched the map yet. Turn the camera towards a mapped part of the room (Manual), wait for "Localized" at the top, then press Start.', '先定位再叫：机器人还没和地图匹配上。到“手动”页让相机对着建图时看过的地方慢慢转，等顶部显示“已定位”后再点开始。'],
  // The arm's policy (Arm workspace: load / start / stop / unload).
  NOT_LOADED: ['No policy is loaded: load one first', '还没有加载模型：先点“加载模型”'],
  NO_ARM_MODEL: ['No arm model for this task: load one on the Arm page first (tasks use the loaded model)', '这个任务没有机械臂模型：先在“机械臂”页加载一个模型（任务用已加载的模型）'],
  NO_MODEL_LOADED: ['No arm model loaded: load one on the Arm page first', '没有加载机械臂模型：先在“机械臂”页加载一个'],
  ARM_STATION_SILENT: ['The arm Jetson stopped reporting (/arm_station/status)', '机械臂 Jetson 不再上报状态（/arm_station/status）'],
  OTHER_POLICY_LOADED: ['Another model is loaded: load this one first', '加载的是另一个模型：先加载这个'],
  UNKNOWN_MODEL: ['The arm station has no model of that name', '机械臂服务里没有这个名字的模型'],
  ESTOP_LATCHED: ['The emergency stop is latched: release it first', '急停已锁定：先解除'],
  SAFETY_STOP: ['A stop is in force (Stop button or "stop")', '停止指令生效中（停止按钮或说了 stop）'],
  MAIN_JETSON_SILENT: ['No heartbeat (/robot/state): robot_state is not running', '没有心跳（/robot/state）：robot_state 没在运行'],
  BASE_NOT_STOPPED: ['The base is moving: the arms only work with it still', '底盘在动：底盘停稳后机械臂才会动'],
  NO_HEAD_IMAGES: ['No head camera pictures (the OAK-D): loading and running both need them', '没有头部相机画面（OAK-D）：加载和推理都需要'],
  ARM_NOT_CONNECTED: ['An arm\'s servo board is not connected', '有一条机械臂的舵机板没接上'],
  WRIST_CAMERA_MISSING: ['A wrist camera is not connected', '有一个腕部相机没接上'],
  NO_STOW_POSE: ['No stow pose: teach it first (Stow pose, right column)', '还没有收起姿态：先在右侧“收起姿态”卡片里示教'],
  NO_POLICY: ['This model\'s checkpoint is not there (models: in config/arm_local.yaml)', '这个模型的权重文件不在（config/arm_local.yaml 的 models:）'],
  ARM_NOT_RESPONDING: ['An arm does not answer: check its power', '有一条机械臂没有应答：检查电源'],
  NOT_STOWED_AT_START: ['The arms are not in the stow pose: every run comes back to where they are at loading', '机械臂不在收起姿态：每次推理结束都会回到加载时的位置'],
  LOAD_FAILED: ['Loading failed: see the arm station log', '模型加载失败：看 arm_station 的日志'],
  LOAD_TIMEOUT: ['Loading took too long and was stopped', '加载太久，已停止'],
  START_FAILED: ['The policy did not start', '策略没有启动'],
  ARM_STATION_UNAVAILABLE: ['The arm station is not running (start with arm:=local)', 'arm_station 没有运行（用 arm:=local 启动）'],
  ARM_STATION_TIMEOUT: ['The arm station did not answer in time', 'arm_station 没有及时应答'],
  // Recording data (Data workspace).
  LEADER_BRIDGE_OFF: ['Start the leader arms first (Data page, right)', '先启动主臂发送（数据采集页右侧）'],
  LEADER_NOT_CONNECTED: ['A leader arm is not plugged into this laptop', '有一只主臂没有接到本机'],
  NO_LEROBOT_PYTHON: ['No LeRobot Python on this laptop (leader_python)', '本机没有 LeRobot 的 Python（leader_python）'],
  ARM_STATION_NOT_INSTALLED: ['arm_station is not built on this laptop (colcon build --packages-select arm_station)', '本机没有编译 arm_station（colcon build --packages-select arm_station）'],
  DATA_OPEN: ['A data session is already open', '已经有一个采集会话开着'],
  DATA_NOT_OPEN: ['No data session is open', '没有开着的采集会话'],
  DATA_MODE: ['Recording data: the data worker owns the arms. Close the session on the Data page first', '正在采集数据，机械臂被数据进程占用。先在数据采集页关闭会话'],
  DATA_WORKER_GONE: ['The data worker is gone: see its log', '数据进程已退出：看它的日志'],
  BAD_DATASET_NAME: ['The dataset name must be owner/name (letters, digits, _ - .)', '数据集名要写成 owner/name（字母、数字、_ - .）'],
  NO_TASK: ['Choose the task first', '先选择任务'], UNKNOWN_MODE: ['Unknown recording mode', '未知的采集模式'],
  UNKNOWN_DATASET: ['No such dataset on the arm Jetson', '机械臂 Jetson 上没有这个数据集'], SYNC_RUNNING: ['A copy is already running', '已经在复制了'],
  NOT_FOLLOWING: ['Wait until the followers follow the leaders', '等从臂开始跟随主臂再操作'], NOT_RECORDING: ['Not recording', '没有在录制'],
  NOT_HALTED: ['Not halted', '没有暂停'], EMPTY_EPISODE: ['Nothing was recorded: discarded', '什么都没录到，已丢弃'],
  LEADER_SILENT: ['No data from the leader arms: the followers hold. Check the leader bridge and the cable', '收不到主臂数据：从臂保持不动。检查主臂发送和网线'],
  EPISODE_TIME_UP: ['The episode reached its time limit and was saved', '这一条到了时长上限，已自动保存'],
  DAGGER_NOT_AUTONOMOUS: ['The policy is not acting', '策略没有在执行'], DAGGER_NOT_PAUSED: ['Pause first', '先暂停'], DAGGER_NOT_CORRECTING: ['Not correcting', '没有在纠正'],
  ALREADY_RUNNING: ['Already running', '已经在运行了'],
  DAGGER_ACT_ONLY: ['DAgger runs ACT models, and SmolVLA on TensorRT', 'DAgger 只支持 ACT，以及 TensorRT 版 SmolVLA'],
  DAGGER_NEEDS_TENSORRT: ['SmolVLA DAgger needs smolvla_backend: tensorrt on the arm Jetson', 'SmolVLA 做 DAgger 需要机械臂 Jetson 上 smolvla_backend: tensorrt'],
  DAGGER_CANNOT_TAKEOVER_IN_CORRECTING: ['Already correcting', '已经在纠正了'], DAGGER_CANNOT_TAKEOVER_IN_IDLE: ['Run the policy first', '先运行策略'],
  DAGGER_CANNOT_GIVEBACK_IN_AUTONOMOUS: ['The policy is already acting', '策略已经在执行了'], DAGGER_CANNOT_GIVEBACK_IN_IDLE: ['Run the policy first', '先运行策略'],
  UNKNOWN_COMMAND: ['Unknown command', '未知指令'], BAD_DURATION: ['The duration is not a number', '时长不是数字'],
  NOT_WAITING: 'Not waiting for a user confirmation', NOT_FAILED: 'Not in the failed state', NO_ACTIVE_TASK: 'No task is running',
};
// Why a task stopped, for the errors of docs/INTERFACE_SPEC.md and
// docs/ROBOT_STACK.md: [what happened, what to do].
const FAILURES = {
  NAV_SERVER_UNAVAILABLE: [['The navigation module did not answer', '导航模块没有应答'], ['Check that move_to_server is running (System).', '到“系统”里确认 move_to_server 在运行。']],
  ARM_SERVER_UNAVAILABLE: [['The arm station did not answer', '机械臂服务没有应答'], ['Start with arm:=local (this Jetson), or arm:=remote with arm_station on the arm Jetson (or arm:=sim). The Arm workspace shows where it breaks.', '启动时加 arm:=local（本机推理），或加 arm:=remote 并在机械臂 Jetson 上运行 arm_station（或用 arm:=sim）。“机械臂”页会显示断在哪里。']],
  NO_POLICY: [['The arm Jetson has no policy for this operation', '机械臂 Jetson 没有这个动作的策略'], ['The loaded model has no model for this task: load another on the Arm page, or set one in config/arm_local.yaml on the arm Jetson.', '已加载的模型没有这个任务：在“机械臂”页换一个，或在机械臂 Jetson 的 config/arm_local.yaml 里设置。']],
  NO_MODEL_LOADED: [['No arm model was loaded', '没有加载机械臂模型'], ['Load one on the Arm page: the tasks use the loaded model.', '在“机械臂”页加载一个：任务会用已加载的模型。']],
  ARMS_NOT_STOWED: [['The arm finished without folding away', '机械臂做完后没有收起'], ['The base will not move with the arm out. Stow the arm, then reset.', '手臂伸着时底盘不会动。把手臂收好再复位。']],
  NOT_LOCALIZED: [['The robot could not find itself on the map', '机器人没能在地图里找到自己'], ['Turn it towards a part of the room it has seen, or check the map set.', '让它朝向建图时看过的地方，或检查地图集是否选对。']],
  NAV_UNAVAILABLE: [['Navigation (Nav2) is not running', '导航（Nav2）没有运行'], ['Start the robot in task mode.', '用任务模式启动。']],
  UNKNOWN_WAYPOINT: [['A place this task drives to is not marked', '任务要去的路点还没标'], ['Mark it on the map.', '到“地图”里标出来。']],
  ABORTED: [['Navigation could not reach the place', '导航没能到达目的地'], ['Look for something in the way, then reset.', '看看路上有没有挡住的东西，然后复位。']],
  REJECTED: [['The module refused the command', '模块拒绝了这条指令'], ['It may still be busy with the previous one. Reset and try again.', '可能还在忙上一条。复位后再试。']],
  TIMEOUT: [['The step took too long', '这一步超时了'], ['Reset, then start again from this step.', '复位后可以从这一步重新开始。']],
  NO_ODOMETRY: [['The base reports no movement data', '底盘没有里程计数据'], ['Check the wheel servo connection (System).', '到“系统”里检查轮子舵机的连接。']],
  STOP_NOT_CONFIRMED: [['A module did not confirm that it stopped', '有模块没有确认已停下'], ['Check the robot by eye before resetting.', '复位前先亲眼确认机器人停稳了。']],
  WAIT_LOAD_TIMEOUT: [['Nobody confirmed that the tray was loaded', '没有人确认垃圾已放上托盘'], ['Reset and start again.', '复位后重新开始。']],
  WAIT_TAKE_TIMEOUT: [['Nobody confirmed that the item was taken', '没有人确认物品已取走'], ['Take the item, then reset.', '取走物品，然后复位。']],
  NO_REFERENCE: [['No target distance is saved for this place', '这个作业点还没存对准距离'], ['Save one: see docs/ROBOT_STACK.md, "After Nav2, in a task".', '先保存一个，见 docs/ROBOT_STACK.md。']],
  OBJECT_LOST: [['The camera lost sight of the object', '相机看不到目标物体了'], ['Put the object back in view, then reset.', '把物体放回视野里，然后复位。']],
  NO_MODEL: [['The detector does not know this object', '识别模型不认识这个物体'], ['Train a model that includes it (config/align_slots.yaml).', '训练包含它的模型（config/align_slots.yaml）。']],
  ALIGN_SERVER_UNAVAILABLE: [['Object alignment is not running', '物体对准没有运行'], ['Start object_depth.launch.py next to the robot launch.', '在整机启动之外再启动 object_depth.launch.py。']],
  SAFETY_NOT_OK: [['A stop is in force', '有停止指令在生效'], ['Release the stop, then reset.', '解除停止后再复位。']],
  CANCELED: [['The step was cancelled', '这一步被取消了'], ['Reset to start again.', '复位后可以重新开始。']],
  STEP_FAILED: [['The step failed without saying why', '这一步失败了，没有给出原因'], ['Look at the log (System).', '到“系统”里看日志。']],
};
export function failure(code) {
  const entry = FAILURES[code];
  const i = lang === 'zh' ? 1 : 0;
  return entry ? {what: entry[0][i], fix: entry[1][i]} : {what: code || T('Unknown error', '未知错误'), fix: T('Look at the log (System), clear the area, then reset.', '到“系统”里看日志，清理现场后复位。')};
}
// The state, for a person: [title, what it means / what to do].
const STATES = {
  '': [['Offline', '离线'], ['The Task Manager is not running. Start it: ros2 launch mlkdrg_control task_manager.launch.py', '任务管理没有运行。启动它：ros2 launch mlkdrg_control task_manager.launch.py']],
  IDLE: [['Ready', '待机'], ['Press Start, then say the wake word.', '按“开始”，然后说唤醒词。']],
  WAIT_WAKE: [['Say the wake word', '请说唤醒词'], ['The robot is listening for "MilkDragon". It will turn to you and beep; then say the command in English.', '它在等“MilkDragon”。听到后会转向你并响一声，然后请用英语说指令。']],
  TURNING_TO_USER: [['Turning to you', '正在转向你'], ['Wait for the beep before speaking.', '听到提示音后再说话。']],
  LISTENING: [['Listening', '正在听'], ['Say the command now, in English.', '现在请用英语说指令。']],
  NAVIGATING: [['Driving', '行驶中'], ['Keep the way clear.', '请保持路线畅通。']],
  ALIGNING: [['Lining up with the object', '正在对准物体'], ['The base is moving slowly to face the object. Keep the object in view.', '底盘在慢慢挪到物体正前方，请不要挡住物体。']],
  MANIPULATING: [['Arm working', '机械臂作业中'], ['Keep your hands away from the arm.', '请不要把手伸到机械臂附近。']],
  WAIT_LOAD: [['Put the trash on the tray', '请把垃圾放到托盘上'], ['The tray is facing you. Confirm here when it is loaded, or say "done".', '托盘已经朝向你。放好后在这里确认，或者说 “done”。']],
  WAIT_TAKE: [['Take the item', '请取走物品'], ['The tray is facing you. Confirm here when you have it, or say "done".', '托盘已经朝向你。取走后在这里确认，或者说 “done”。']],
  RETURNING: [['Returning home', '正在回原点'], ['Keep the way clear.', '请保持路线畅通。']],
  PAUSED: [['Paused at a breakpoint', '已在暂停点停下'], ['Nothing moves. Continue when you are ready.', '现在什么都不会动。准备好后点“继续”。']],
  COMPLETED: [['Done', '已完成'], ['', '']],
  CANCELED: [['Cancelled', '已取消'], ['', '']],
  FAILED: [['Stopped: something went wrong', '已停下：出了问题'], ['', '']],
};
// Short forms, for the chip in the top bar.
const SHORT = {WAIT_WAKE: ['Waiting for wake word', '等唤醒词'], WAIT_LOAD: ['Waiting for you', '等你放好'], WAIT_TAKE: ['Waiting for you', '等你取走'],
  ALIGNING: ['Lining up', '对准中'], PAUSED: ['Paused', '已暂停'], FAILED: ['Failed', '失败'], TURNING_TO_USER: ['Turning', '转向中']};
export function stateWords(state) {
  const entry = STATES[state] || [[state, state], ['', '']];
  const i = lang === 'zh' ? 1 : 0;
  return {title: entry[0][i], hint: entry[1][i], short: (SHORT[state] || entry[0])[i]};
}
// "FETCH_TABLE pill bottle", as the voice node logs it, for a person.
export const understood = text => String(text).replace(/^(FETCH_BOX|FETCH_TABLE|TURN_OFF_LIGHT|THROW_TRASH)\b/, type => taskName(type) + ' ·').replace(/ ·$/, '');
// ok / warn / error / off / busy, for the colour of a state.
export const stateTone = s => !s ? 'off' : s === 'FAILED' ? 'error' : s === 'PAUSED' || s.startsWith('WAIT') ? 'warn' : s === 'IDLE' || s === 'CANCELED' ? 'idle' : s === 'COMPLETED' ? 'ok' : 'busy';

// ---- the user's choices; kept across reloads (same key as the classic page) ----
export const choice = {understand: 'llm', task: 'FETCH_BOX', bp: [], all: false, startAt: '', object: '', linear: 0.15, angular: 0.8, costmap: true};
try {
  const saved = JSON.parse(localStorage.getItem('mlkdrg-debug') || '{}');
  // Manual routing must be selected explicitly in the current page.
  delete saved.understand;
  Object.assign(choice, saved);
} catch (e) { /* private mode */ }
export const save = () => { try { localStorage.setItem('mlkdrg-debug', JSON.stringify(choice)); } catch (e) { /* private mode */ } };

// ---- the backend's latest reply ----
export const store = {flows: null, snap: null, sawInteraction: false, connected: false};
export const active = () => !!(store.snap && store.snap.task.state && store.snap.task.state !== 'IDLE');
export const manual = () => choice.understand !== 'llm';
export const pauseList = () => choice.all ? ['all'] : choice.bp;
export const startAt = () => manual() ? choice.startAt : '';
export function checkIndex() {
  const index = {};
  if (store.snap) for (const g of ['hardware', 'software']) for (const c of store.snap.checks[g]) index[c.id] = c;
  return index;
}

// Write a part of the page only when it changed, so that a click or a
// selection in it is not lost to the next poll.
const drawn = {};
export function draw(id, html) { if (drawn[id] !== html) { drawn[id] = html; $(id).innerHTML = html; } }
export function redrawAll() { for (const id of Object.keys(drawn)) delete drawn[id]; }
export function forget(id) { delete drawn[id]; }

export async function post(path, body) {
  try {
    const r = await fetch(path, {method: 'POST', headers: {'Content-Type': 'application/json', 'X-Debug-Console': '1'}, body: JSON.stringify(body || {})});
    return await r.json();
  } catch (e) { return {ok: false, error: 'The console backend does not answer'}; }
}

// One line under the top bar for what an action answered.
let noticeTimer = 0;
export function notice(text, error) {
  const n = $('notice');
  n.textContent = text || ''; n.className = 'notice' + (error ? ' error' : ''); n.hidden = !text;
  clearTimeout(noticeTimer);
  if (text && !error) noticeTimer = setTimeout(() => { n.hidden = true; }, 6000);
}
export function explain(reply) {
  if (reply.ok) notice('');
  else {
    const known = ERROR_TEXT[reply.error];
    notice(Array.isArray(known) ? T(...known) : S(known || reply.error || 'Operation failed'), true);
  }
  return reply.ok;
}
export const pushBreakpoints = () => post('/api/breakpoints', {pause_after: pauseList(), start_at: startAt()});

// The Run page always uses spoken instructions. Tasks can opt into manual routing.
export async function startRun(mode = "llm") {
  const snap = store.snap;
  if (snap && snap.hardware_enabled && !confirm(T(
    'Motors are live. The robot will move after the wake word.\nMake sure the area is clear and someone is watching.',
    '电机已上电，唤醒后机器人会真的移动。\n请确认周围没有障碍，并且有人看着它。'))) return;
  notice('');
  const preset = mode === 'preset';
  const reply = await post('/api/start', {
    understand: mode,
    task_type: preset ? choice.task : '',
    object_name: preset ? choice.object : '',
    pause_after: pauseList(),
    start_at: preset ? startAt() : '',
  });
  if (explain(reply)) choice.understand = preset ? 'manual' : 'llm';
}
export const control = async operation => explain(await post('/api/control', {operation}));

// The steps of the run as the page shows them, each with its state.
// Returns {rows, task, missing}: missing = modules a run would lack.
export function stepRows() {
  const {flows, snap} = store;
  const running = active(), index = checkIndex();
  const t = snap ? snap.task : {state: '', step: ''};
  const known = running && !!t.task_type;
  const task = known ? t.task_type : manual() ? choice.task : '';
  const interaction = flows.interaction, steps = task ? flows.tasks[task] || [] : [];
  const names = interaction.concat(steps).map(s => s.name);
  if (manual() && !steps.some(s => s.name === choice.startAt)) choice.startAt = '';
  const startIndex = startAt() ? steps.findIndex(s => s.name === startAt()) : 0;
  const at = running ? names.indexOf(t.step) : -1;
  const missing = new Set();
  const rows = interaction.concat(steps).map((s, i) => {
    const isTask = i >= interaction.length;
    const skipped = (s.kind === 'MANIPULATE' && snap?.arm?.use_arm === false)
      || (!running && isTask && i - interaction.length < startIndex);
    let status = '';
    if (running && at >= 0) {
      if (i === at && s.name === 'listen') status = t.state === 'LISTENING' ? 'now' : 'done';
      else if (i === at) status = t.state === 'PAUSED' ? 'paused' : t.state === 'FAILED' ? 'failed' : t.state === 'COMPLETED' ? 'done' : 'now';
      // A task submitted directly never went through the interaction.
      else if (i < at && (isTask || store.sawInteraction)) status = 'done';
    }
    const lacks = skipped ? [] : s.needs.filter(n => index[n] && index[n].status !== 'ok').map(n => index[n].name);
    if (!running) lacks.forEach(n => missing.add(n));
    return {step: s, isTask, skipped, status, lacks, last: isTask && i === names.length - 1, first: isTask && i === interaction.length};
  });
  return {rows, task, known, running, missing: [...missing], at, interactionCount: interaction.length};
}

// What a task still lacks before it can run through: modules that are
// not ready and places it drives to that are not marked on the map.
export function taskReadiness(task) {
  const {flows, snap} = store, index = checkIndex();
  const modules = new Set(), places = new Set();
  for (const s of flows.interaction.concat(flows.tasks[task] || [])) {
    if (s.kind === 'MANIPULATE' && snap.arm?.use_arm === false) continue;
    for (const n of s.needs) if (index[n] && index[n].status !== 'ok') modules.add(index[n].name);
    if (s.kind === 'NAVIGATE' && s.target && !snap.map.waypoints[s.target]) places.add(s.target);
  }
  // Beyond modules and places: what the arm was taught and what the
  // fine positioning has saved (console_prereq.task_gaps).
  const gaps = ((snap.prereq && snap.prereq.gaps[task]) || []).map(([kind, name]) => ({kind, name}));
  // With gaze on, a task sent to another place by location needs each of
  // those places marked and its distance saved (none by default).
  const where = flows.locations && flows.locations[task];
  if (where && snap.gaze && snap.gaze.running) {
    const seen = new Set(gaps.map(g => g.kind + g.name));
    for (const [location, waypoint] of Object.entries(where.waypoints)) {
      if (!snap.map.waypoints[waypoint]) places.add(waypoint);
      for (const [kind, name] of ((snap.prereq && snap.prereq.location_gaps && snap.prereq.location_gaps[task] || {})[location] || [])) {
        if (kind === 'reference' && !seen.has(kind + name)) { seen.add(kind + name); gaps.push({kind, name}); }
      }
    }
  }
  return {modules: [...modules], places: [...places], gaps, ready: !modules.size && !places.size && !gaps.length};
}
export const OPERATION_NAMES = {PICK_TO_TRAY: ['Pick onto the tray', '抓到托盘'], TURN_OFF_LIGHT: ['Press the light switch', '按灯开关'], DROP_TRASH: ['Drop the trash', '倒垃圾']};
// The arm's policy, as the worker reports it.
export const MODEL_STATES = {
  UNLOADED: ['Not loaded', '未加载'], LOADING: ['Loading', '加载中'], READY: ['Ready', '已就绪'],
  RUNNING: ['Running', '推理中'], RETURNING: ['Going back', '收臂中'], UNLOADING: ['Unloading', '卸载中'], FAILED: ['Failed', '出错'],
};
export const modelStateName = state => MODEL_STATES[state] ? T(...MODEL_STATES[state]) : (state || T('unknown', '未知'));
export const errorText = code => { const known = ERROR_TEXT[code]; return Array.isArray(known) ? T(...known) : S(known || code); };
export const operationName = op => OPERATION_NAMES[op] ? T(...OPERATION_NAMES[op]) : op;
// The arm's models (checkpoints), by their name in the arm station's settings.
// The name is the one in the settings; Chinese adds what it is.
export const MODEL_NAMES = {table: '桌面', light: '开关灯', bin: '垃圾桶', box: '箱子'};
export const modelName = name => MODEL_NAMES[name] ? T(name, `${name}（${MODEL_NAMES[name]}）`) : name;
// Every reason a task cannot run through yet, as short phrases.
export function lacks(r) {
  return r.places.map(p => T(`place "${placeLabel(p)}" not marked`, `路点“${placeLabel(p)}”没标`))
    .concat(r.gaps.map(g => g.kind === 'stow' ? T('arm stow pose not set on the arm Jetson', '机械臂 Jetson 上没设置收起姿态')
      : g.kind === 'no_model' ? T('no arm model loaded (Arm page)', '没有加载机械臂模型（“机械臂”页）')
      : g.kind === 'motion' ? T(`no arm policy for "${operationName(g.name)}"`, `机械臂动作“${operationName(g.name)}”没有策略`)
      : T(`no alignment distance saved at "${placeLabel(g.name)}"`, `“${placeLabel(g.name)}”处没存对准距离`)))
    .concat(r.modules.map(m => T(`${S(m)} not ready`, `${S(m)}未就绪`)));
}
// The voice node's "Table: <region> | <how>" line, for people: the gaze
// region of a FETCH_TABLE / FETCH_BOX and what chose the task.
const TABLE_NAMES = {
  table: ['pick-from table', '取物桌'], box: ['box table', '箱子桌'],
  left: ['light switch', '开关灯'], right: ['rubbish bin', '垃圾桶'],
};
const TABLE_HOW = {words: ['said in the words', '话里说了'], gaze: ['chosen by where the user looked', '按用户看的方向选的'], default: ['by default', '默认']};
export function tableChoice(line) {
  const [region, how] = String(line).split('|').map(x => x.trim());
  const name = TABLE_NAMES[region] ? T(...TABLE_NAMES[region]) : region;
  return `${name} · ${TABLE_HOW[how] ? T(...TABLE_HOW[how]) : how}`;
}
export const placeLabel = id => { const wp = store.flows.waypoints.find(w => w.id === id); return wp ? S(wp.label) : id; };
