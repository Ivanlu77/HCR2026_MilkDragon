// Arm: the arm Jetson (docs/ARM_JETSON.md). Its two arms and wrist
// cameras are on it; this Jetson sends it the head camera and the arm
// operations over the Ethernet link. The rows go from the cable to the
// policy, so the first red one is where the link breaks. With arm:=local
// the same arm_station runs on this Jetson: no cable, no second clock.
import {$, T, draw, esc, operationName, store} from './core.js';
import * as camera from './camera.js';

export function build() {
  $('view-policy').innerHTML = `
  <div class="cols">
    <div class="col">
      <div class="card">
        <div class="card-head"><h2>${T('Link to the arm Jetson', '到机械臂 Jetson 的链路')}</h2><a href="#debug/arm_link">${T('Debug: every topic over the cable', '调试：网线上的每个话题')}</a></div>
        <div id="p-link"></div>
        <p class="fine">${T('Ethernet cable with static addresses, the same ROS_DOMAIN_ID on both, arm_station running there. Setup: docs/ARM_JETSON.md.', '网线直连、两边静态地址、ROS_DOMAIN_ID 相同、那台上运行 arm_station。配置见 docs/ARM_JETSON.md。')}</p>
      </div>
      <div class="card">
        <h2>${T('Arms and wrist cameras', '机械臂与腕部相机')}</h2>
        <div id="p-arm"></div>
      </div>
    </div>
    <div class="col wide">
      <div class="card">
        <h2>${T('Policies', '策略')}</h2>
        <div id="p-ops"></div>
        <p class="fine">${T('Each operation runs its own checkpoint (ACT or SmolVLA) on the arm Jetson, set in its config/arm_station.yaml. SmolVLA is given the sentence of config/arm_instructions.yaml here.', '每个动作在机械臂 Jetson 上跑各自的模型（ACT 或 SmolVLA），在那台的 config/arm_station.yaml 里设置。SmolVLA 收到的指令句子来自这台的 config/arm_instructions.yaml。')}</p>
      </div>
      <div class="card">
        <div class="card-head"><h2>${T('Head camera sent to the arm Jetson', '发给机械臂 Jetson 的头部相机')}</h2></div>
        <div id="p-cam"></div>
        <p class="fine">${T('This is the picture the policy gets as its head view. Compare it with the training pictures before trusting the policy: the field of view must match.', '这就是策略收到的头部画面。信任策略之前先和训练时的画面对比一下：视野要一致。')}</p>
      </div>
    </div>
  </div>`;
  camera.mount('p-cam', ['head']);
}

const row = (name, sub, tone, text) => `<div class="ready-row"><div>${name}${sub ? `<span>${sub}</span>` : ''}</div><b class="${tone}">${text}</b></div>`;

export function update() {
  const a = store.snap.arm_station;
  if (!a) return;
  const s = a.station, fresh = s && s.fresh;
  const local = a.mode === 'local';
  const ping = a.ping == null ? ['off', T('checking', '检测中')] : a.ping ? ['ok', T('answers', '能 ping 通')] : ['error', T('no answer', 'ping 不通')];
  let link = (local ? '' : row(T('Network', '网络'), esc(a.host), ...ping))
    + row(local ? T('Arm station (this Jetson)', '机械臂服务（本机）') : T('ROS link', 'ROS 链路'), '/arm_station/status',
      fresh ? 'ok' : 'error',
      fresh ? T('arriving', '在收到') : s ? T(`silent for ${s.age_s.toFixed(0)} s`, `已 ${s.age_s.toFixed(0)} 秒没收到`) : T('never seen', '从没收到'));
  if (fresh) {
    link += row(T('It hears this Jetson', '它能收到这台'), '/robot/state', s.main_link_ok ? 'ok' : 'error', s.main_link_ok ? T('yes', '能') : T('no', '收不到'))
      + (local ? '' : row(T('Clock difference', '时钟差'), '', s.skew_s != null && Math.abs(s.skew_s) > 0.5 ? 'warn' : 'ok', s.skew_s == null ? '—' : `${s.skew_s >= 0 ? '+' : ''}${s.skew_s.toFixed(2)} s`))
      + row(T('State', '状态'), esc(s.detail || ''), s.state === 'FAULT' || s.state === 'HOLDING' ? 'error' : s.state === 'IDLE' ? 'ok' : 'warn', esc(s.state))
      + row(T('Emergency hold', '急停保持'), '', s.estop_latched ? 'error' : 'ok', s.estop_latched ? T('latched', '已锁定') : T('clear', '未触发'));
  }
  if (local) link = `<p class="fine first">${T('arm:=local: the arms and the policy run on this Jetson (config/arm_local.yaml).', 'arm:=local：机械臂和策略都在本机运行（config/arm_local.yaml）。')}</p>` + link;
  else if (a.mode !== 'remote') link = `<p class="fine first">${T(`Not started with arm:=remote or arm:=local (now: ${esc(a.mode)}).`, `没有用 arm:=remote 或 arm:=local 启动（现在是 ${esc(a.mode)}）。`)}</p>` + link;
  draw('p-link', link);

  if (!fresh) {
    draw('p-arm', `<p class="fine">${T('Nothing known until the arm Jetson reports.', '机械臂 Jetson 上报之前什么都不知道。')}</p>`);
    draw('p-ops', '');
  } else {
    const armText = side => { const x = s.arms[side]; return !x.connected ? ['error', T('not connected', '没接上')] : s.check_age_s == null ? ['warn', T('connected, not checked', '接上了，还没检测')] : x.responding ? ['ok', T('servos answer', '舵机有应答')] : ['error', T('servos silent', '舵机没应答')]; };
    draw('p-arm', row(T('Left arm', '左臂'), '', ...armText('left')) + row(T('Right arm', '右臂'), '', ...armText('right'))
      + row(T('Left wrist camera', '左腕相机'), '', s.wrist.left ? 'ok' : 'error', s.wrist.left ? T('connected', '已连接') : T('not connected', '没连接'))
      + row(T('Right wrist camera', '右腕相机'), '', s.wrist.right ? 'ok' : 'error', s.wrist.right ? T('connected', '已连接') : T('not connected', '没连接'))
      + row(T('Head pictures', '头部画面'), T(`sent ${a.head_sent_hz} Hz from here`, `这边发 ${a.head_sent_hz} Hz`), s.head_hz >= 5 ? 'ok' : s.head_hz > 0 ? 'warn' : 'error', T(`${s.head_hz} Hz arrive`, `到达 ${s.head_hz} Hz`))
      + row(T('Arms stowed', '已收臂'), s.check_age_s == null ? '' : T(`checked ${s.check_age_s.toFixed(0)} s ago`, `${s.check_age_s.toFixed(0)} 秒前检测`), s.arms_stowed ? 'ok' : s.arms_stowed == null ? 'off' : 'warn', s.arms_stowed == null ? T('not known', '未知') : s.arms_stowed ? T('yes', '是') : T('no', '否'))
      + row(T('Stow pose', '收起姿态'), '', s.stow_pose_set ? 'ok' : 'warn', s.stow_pose_set ? T('set', '已设置') : T('not set', '没设置')));
    draw('p-ops', Object.entries(s.operations).map(([op, kind]) => row(esc(operationName(op)), `<code>${op}</code>`, kind ? 'ok' : 'off', kind ? esc(kind) : T('no policy', '没有策略'))).join('')
      + (s.last ? row(T('Last operation', '上一个动作'), esc(operationName(s.last.operation)), s.last.success ? 'ok' : 'error', s.last.success ? T('done', '完成') : esc(s.last.error || T('failed', '失败'))) : ''));
  }
}
