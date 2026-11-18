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

// source string: [English shown, Chinese shown]
const TEXT = {
  // header
  'Connecting': ['Connecting…', '连接中…'], 'Console connected': ['Link online', '已连接'],
  'Console backend disconnected': ['Link lost', '连接已断开'], 'Motor state unknown': ['Motors: unknown', '电机状态未知'],
  'Base not running': ['Base offline', '底盘未运行'], 'Dry run: no motor writes': ['Simulation, motors off', '模拟运行，电机关闭'],
  '⚠ Motors enabled: the robot will really move': ['Motors on', '电机已启用'],
  'Task Manager not running': ['Offline', '离线'], 'Connections': ['System check', '系统自检'],
  // states
  'offline': ['Offline', '离线'], 'IDLE': ['Standby', '待机'], 'WAIT_WAKE': ['Ready', '等待唤醒'], 'TURNING_TO_USER': ['Turning', '转向用户'],
  'LISTENING': ['Listening', '聆听中'], 'NAVIGATING': ['Driving', '行驶中'], 'ALIGNING': ['Aligning', '位置微调'], 'MANIPULATING': ['Arm working', '机械臂作业'],
  'WAIT_LOAD': ['Waiting for load', '等待放入'], 'WAIT_TAKE': ['Waiting for pickup', '等待取走'], 'RETURNING': ['Returning', '返航中'],
  'PAUSED': ['Paused', '已暂停'], 'COMPLETED': ['Completed', '已完成'], 'FAILED': ['Failed', '失败'], 'CANCELED': ['Canceled', '已取消'],
  'Idle: press Start, then say the wake word': ['Press Start, then say the wake word', '按下开始，然后说出唤醒词'],
  'Idle: any wake word starts the interaction': ['Say the wake word to begin', '说出唤醒词即可开始'],
  'Started: waiting for the wake word': ['Ready. Say the wake word', '已就绪，请说出唤醒词'], 'Turning to the user': ['Turning to face you', '正在转向你'],
  'Waiting for a command': ['Listening for your command', '正在聆听指令'], 'Base moving': ['Driving', '底盘行驶中'], 'Fine positioning on the object': ['Aligning to the object', '正在对准物体'], 'Arm working': ['Arm at work', '机械臂作业中'],
  'Waiting for the user to load the trash and confirm': ['Place the trash on the tray, then confirm', '请把垃圾放到托盘上，然后确认'],
  'Waiting for the user to take the item and confirm': ['Take the item, then confirm', '请取走物品，然后确认'],
  'Returning home': ['Returning home', '正在返回原点'], 'Paused at a breakpoint, robot stopped': ['Paused at a checkpoint. Robot stopped', '已在检查点暂停，机器人静止'],
  'Task completed': ['Mission complete', '任务完成'], 'Task failed: clear the scene, then reset': ['Mission failed. Clear the area, then reset', '任务失败：请清理现场后复位'],
  'Canceled': ['Mission canceled', '任务已取消'],
  // panels
  'Chassis control': ['Manual control', '手动控制'], 'Keyboard drive': ['Manual drive', '手动驾驶'], 'Off': ['Off', '已关闭'],
  'turn ↺': ['Rotate ↺', '左转 ↺'], 'turn ↻': ['Rotate ↻', '右转 ↻'], 'forward': ['Forward', '前进'], 'back': ['Reverse', '后退'],
  'left': ['Left', '左移'], 'right': ['Right', '右移'], 'Linear': ['Speed', '速度'], 'Turn': ['Turn rate', '转速'],
  'Hold a key to move; release to stop. The base also stops if this page loses focus or the connection.':
    ['Hold a key to move, release to stop. The robot also stops if this page loses focus or the link drops.', '按住按键移动，松开即停。页面失去焦点或连接中断时，机器人也会自动停下。'],
  'Navigation': ['Map & waypoints', '地图与路点'], 'Map set': ['Map', '地图'], 'Load': ['Load', '加载'], 'Costmap': ['Obstacles', '障碍层'],
  'Fit': ['Fit', '全图'], 'Robot': ['Locate', '定位'], 'Task planning': ['Mission', '任务'],
  'Single step (pause after every step)': ['Step-by-step mode', '单步模式（每步后暂停）'],
  'Decide the task': ['Choose what to do', '选择任务'], 'Choose here': ['Manual', '手动选择'], 'LLM understands': ['Voice AI', '语音理解'],
  'Object': ['Item', '物品'], 'optional': ['optional', '可选'], 'breakpoint: the run pauses': ['Checkpoint: the mission pauses', '检查点：任务会在该步骤'],
  'after': ['after', '完成后'], 'that step.': ['that step.', '暂停。'],
  '▶ Start': ['Start mission', '开始任务'], 'Waiting for the wake word…': ['Waiting for the wake word…', '等待唤醒词…'], 'Continue': ['Continue', '继续'],
  'User confirmed': ['Confirm', '确认'], 'Reset': ['Reset', '复位'], '■ Cancel': ['Stop', '停止'], 'Status': ['Status', '状态'],
  'Log': ['Activity', '运行日志'], 'Clear': ['Clear', '清除'], 'Module switches': ['Modules', '模块开关'], 'Hardware': ['Hardware', '硬件'], 'Software': ['Software', '软件'],
  'Task': ['Mission', '任务'], 'Step': ['Step', '步骤'], 'Command': ['Command', '指令'], 'Error': ['Error', '错误'], 'Wake': ['Wake word', '唤醒'],
  'Heard': ['Heard', '听到'], 'Understood as': ['Understood', '理解为'], 'Result': ['Result', '结果'],
  // tasks and steps
  'Fetch from box': ['Fetch from box', '从箱子取物'], 'Fetch from table': ['Fetch from table', '从桌面取物'], 'Turn off light': ['Lights off', '关灯'], 'Throw trash': ['Take out trash', '丢垃圾'],
  'turn_to_user': ['Face the speaker', '转向说话人'], 'listen': ['Listen', '聆听'], 'understand': ['Understand', '理解指令'], 'go_to_source': ['Go to pick-up', '前往取物点'],
  'pick': ['Pick up', '抓取'], 'go_to_user': ['Go to user', '前往用户'], 'present_tray': ['Present tray', '递出托盘'], 'wait_take': ['Hand over', '交付物品'],
  'wait_load': ['Collect trash', '接收垃圾'], 'go_to_bin': ['Go to bin', '前往垃圾桶'], 'drop': ['Drop', '投放'], 'go_to_switch': ['Go to switch', '前往开关'],
  'switch_off': ['Switch off', '关闭开关'], 'return_home': ['Return home', '返回原点'],
  'Wake word, then turn to the voice': ['Wake word, then turn toward the voice', '听到唤醒词后转向声音来源'], 'Listen for the command': ['Hear the spoken command', '聆听语音指令'],
  'Drive to the pick-up point': ['Drive to the pick-up point', '行驶到取物点'], 'Arm picks onto the tray': ['Arm places the item on the tray', '机械臂把物品放到托盘上'],
  'Drive to the user': ['Drive to the user', '行驶到用户面前'], 'Turn 180° so the tray faces the user': ['Turn so the tray faces the user', '掉头，让托盘朝向用户'],
  'Wait for the user to take the item': ['Wait for the item to be taken', '等待用户取走物品'], 'Wait for the user to load the trash': ['Wait for the trash to be loaded', '等待用户放入垃圾'],
  'Drive to the bin': ['Drive to the bin', '行驶到垃圾桶'], 'Arm drops the trash': ['Arm drops the trash', '机械臂投放垃圾'], 'Drive to the light switch': ['Drive to the light switch', '行驶到电灯开关'],
  'Arm turns off the light': ['Arm turns off the light', '机械臂关灯'], 'Return home': ['Return to the home position', '返回原点'],
  'Start here': ['Start here', '从此开始'], 'Start here ✓': ['Start here ✓', '从此开始 ✓'],
  'The steps of the task appear here once the LLM has understood the command.': ['The mission steps appear here once your command is understood.', '指令被理解后，任务步骤会显示在这里。'],
  'The run does the task chosen here, whatever is said after the wake word.': ['The mission selected here runs, whatever is said after the wake word.', '无论唤醒后说什么，都执行这里选中的任务。'],
  'The LLM chooses the task from what is said after the wake word; it is marked above once understood.': ['The mission is chosen from what you say after the wake word.', '根据唤醒后所说的话自动选择任务。'],
  // waypoints
  'Home (initial pose)': ['Home', '原点'], 'In front of the user': ['User', '用户面前'], 'Box': ['Box', '箱子'], 'Table': ['Table', '桌子'],
  'Light switch': ['Light switch', '电灯开关'], 'Rubbish bin': ['Bin', '垃圾桶'], 'robot': ['Robot', '机器人'],
  'Go': ['Go', '前往'], 'Place': ['Set', '标定'], 'Placing…': ['Setting…', '标定中…'], 'Here': ['Current', '此处'], '■ Stop': ['Stop', '停止'],
  'Not set': ['Not set', '未设置'], 'Arrived': ['Arrived', '已到达'],
  'No map: /map is not published (start mapping or navigation)': ['No map yet. Start mapping or navigation', '暂无地图：请先启动建图或导航'],
  'Robot position unknown (no map → base_link transform)': ['Robot position unknown', '机器人位置未知'],
  'No global costmap: it is published by navigation (/global_costmap/costmap) or mapping (/mapping_costmap/costmap).': ['Obstacle layer unavailable until mapping or navigation is running.', '障碍层需要建图或导航运行后才会显示。'],
  'obstacle': ['Obstacle', '障碍物'], 'robot centre would touch': ['Too close for the robot', '机器人无法通过'], 'cost: low → high': ['Clearance: wide → tight', '通行空间：宽 → 窄'],
  'No map sets yet: run mapping.launch.py': ['No maps yet. Build one first', '还没有地图，请先建图'],
  // checks
  'Wheel servo serial port': ['Wheel motors', '轮组电机'], 'Arm serial port': ['Arm motors', '机械臂电机'], 'Optical mouse (odometry)': ['Floor sensor', '地面位移传感器'],
  'OAK-D camera': ['Depth camera', '深度相机'], 'reSpeaker microphone array': ['Microphone array', '麦克风阵列'], 'Task Manager': ['Mission manager', '任务管理'],
  'MoveTo server (turns / navigation)': ['Motion service', '运动服务'], 'Base drive /wheel/odom': ['Base drive', '底盘驱动'], 'Mouse odometry /mouse/odom': ['Floor odometry', '地面里程计'],
  'Phone compass /phone/imu': ['Phone compass', '手机指南针'], 'OAK-D image /oak/rgb': ['Camera stream', '相机画面'], 'RTAB-Map localization': ['Localization', '定位'],
  'Waypoint navigation': ['Waypoint navigation', '路点导航'], 'Arm server /manipulation/execute': ['Arm service', '机械臂服务'], 'Arm driver /so101/joint_states': ['Arm driver', '机械臂驱动'],
  'Robot state /robot/state': ['Robot state', '机器人状态'], 'Voice node': ['Voice', '语音'],
  'not connected': ['Not connected', '未连接'], 'not started': ['Not started', '未启动'], 'no data': ['No data', '无数据'], 'off': ['Off', '关闭'],
  'Check the servo driver board USB cable': ['Check the wheel driver USB cable', '请检查轮组驱动板的 USB 线'], 'Check the SO-101 driver board USB cable': ['Check the arm driver USB cable', '请检查机械臂驱动板的 USB 线'],
  'Install config/99-mlkdrg-odom-mouse.rules, then replug': ['Install the floor-sensor rule, then replug', '安装传感器的 udev 规则后重新插拔'],
  'Check the camera USB 3 cable': ['Check the camera USB 3 cable', '请检查相机的 USB 3 线'], 'Check the microphone USB cable': ['Check the microphone USB cable', '请检查麦克风的 USB 线'],
  'Without the compass, turns rely on wheel odometry only': ['Turns use wheel odometry only', '未接入指南针，转向仅依靠轮式里程计'],
  // errors and notices
  'The console backend does not answer': ['The console is not responding', '控制台无响应'], 'Operation failed': ['Something went wrong', '操作失败'],
  'The Task Manager does not answer: start task_manager.launch.py first': ['The mission manager is not running', '任务管理未运行'],
  'The Task Manager is busy (not idle)': ['A mission is already in progress', '已有任务正在进行'], 'The last task failed: click Reset first': ['The last mission failed. Reset first', '上一个任务失败，请先复位'],
  'This pose is not set yet': ['This waypoint is not set yet', '该路点尚未设置'], 'The MoveTo server is not running: start task_manager.launch.py': ['The motion service is not running', '运动服务未运行'],
  'The robot is already driving to a pose: stop that first': ['The robot is already on its way. Stop it first', '机器人正在前往另一个路点，请先停止'], 'No such map set': ['Map not found', '找不到该地图'],
  'This map set has no map yet: survey it first (mapping.launch.py map:=<name>)': ['This map is empty. Build it first', '该地图为空，请先建图'],
  'RTAB-Map did not finish loading the map in time; check its terminal': ['The map took too long to load', '地图加载超时'], 'No such waypoint': ['Waypoint not found', '找不到该路点'],
  'The pose is not a number': ['Invalid position', '位置数值无效'], 'The start step is not part of this task': ['That step is not part of this mission', '该步骤不属于此任务'],
  'Not at a breakpoint': ['Not paused at a checkpoint', '当前未在检查点暂停'], 'Started by the launch file; cannot be switched off here': ['Started with the robot. It cannot be switched off here', '随系统启动，无法在此关闭'],
  'No such switch': ['Module not found', '找不到该模块'],
  'The voice node is not running: it hears the wake word and submits the task. Start with --voice (voice:=true)': ['Voice is off. Start the robot with voice enabled', '语音未开启，请以语音模式启动机器人'],
  'Choose one of the four tasks first': ['Choose a mission first', '请先选择任务'], 'No run was started': ['No mission has been started', '尚未开始任务'],
  'Not waiting for a user confirmation': ['Nothing to confirm right now', '当前无需确认'], 'Not in the failed state': ['Nothing to reset', '当前无需复位'], 'No task is running': ['No mission is running', '当前没有任务在运行'],
  'Task Manager not running: ros2 launch mlkdrg_control task_manager.launch.py': ['The mission manager is not running', '任务管理未运行'],
  'The Task Manager runs with wait_for_start:=false: a wake word starts the interaction without Start.': ['Start is not required: the wake word begins a mission directly.', '无需按开始：说出唤醒词即可直接开始任务。'],
  'Loading the map…': ['Loading the map…', '正在加载地图…'], 'Drive command failed': ['Drive command failed', '驾驶指令发送失败'],
  // tooltips
  'Show the hardware and software connections': ['Open the system check', '打开系统自检'], 'Switch on': ['Switch on', '开启'], 'Switch off': ['Switch off', '关闭'],
  'Show the whole map': ['Show the whole map', '显示整张地图'], 'Centre on the robot': ['Centre on the robot', '以机器人为中心'], 'Empty the log shown here': ['Clear the activity list', '清空运行日志'],
  "Global costmap, in RViz's costmap colours": ['Show where the robot cannot go', '显示机器人无法通行的区域'], "Use the robot's current pose": ["Use the robot's current position", '使用机器人当前位置'],
  'Pause after this step': ['Add a checkpoint after this step', '在此步骤后设置检查点'], 'No pause after the last step': ['The last step has no checkpoint', '最后一步不能设置检查点'],
  'Pause once the task is known, before its first step': ['Pause once the mission is known', '确定任务后暂停'], 'Set this pose first': ['Set this waypoint first', '请先设置该路点'],
  'The MoveTo server is not running': ['The motion service is not running', '运动服务未运行'], 'A task is running': ['A mission is running', '任务进行中'],
  'Already driving to a pose': ['Already on the way to a waypoint', '正在前往另一个路点'], 'Drive the robot to this pose': ['Drive the robot here', '让机器人行驶到这里'],
  'Click Place, then on the map press where the robot should stand and drag towards where it should face. Without placing: drag to move the map, scroll to zoom. Placing only saves the pose; Go drives the robot there.':
    ['Choose Set, then press on the map where the robot should stand and drag toward where it should face. Otherwise drag to pan and scroll to zoom. Setting only saves the waypoint; Go drives there.', '点击"标定"，在地图上按下机器人应停的位置，并朝它应面对的方向拖动。未标定时：拖动平移地图，滚轮缩放。标定只保存路点，"前往"才会让机器人行驶过去。'],
};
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
