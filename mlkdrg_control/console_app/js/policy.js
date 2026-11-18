// Policy & data: the arm's learned policy (Pi0.5 on the Windows PC, see
// docs/ARM_INFERENCE.md) and recording demonstrations for training it.
import {$, T, draw, store} from './core.js';
import * as camera from './camera.js';
import * as tools from './tools.js';

export function build() {
  $('view-policy').innerHTML = `
  <div class="cols">
    <div class="col">
      <div class="card">
        <h2>${T('Policy link', '策略链路')}</h2>
        <div id="p-link"></div>
        <p class="fine">${T('The arm bridge sends the two camera pictures and the joint angles to the inference server on the Windows PC, which answers with chunks of joint targets. Setup: docs/ARM_INFERENCE.md.', '机械臂桥把两路相机画面和关节角发给 Windows 电脑上的推理服务，推理服务回传一段段关节目标。配置方法见 docs/ARM_INFERENCE.md。')}</p>
      </div>
      <div class="card">
        <h2>${T('Arm', '机械臂')}</h2>
        <div id="p-arm"></div>
      </div>
    </div>
    <div class="col wide">
      <div class="card">
        <div class="card-head"><h2>${T('What the policy sees', '策略看到的画面')}</h2></div>
        <div id="p-cam"></div>
        <p class="fine">${T('Look at both pictures before enabling motion: a fallback camera may not show what the model was trained on.', '上电前先看一眼这两路画面：备用相机拍到的可能不是模型训练时看到的内容。')}</p>
      </div>
      <div class="card">
        <h2>${T('Record demonstrations', '录制示范数据')}</h2>
        <p class="fine first">${T('Recording runs outside ROS and needs the arm and the cameras to itself, so it cannot run while the robot launch is up.', '录制在 ROS 之外运行，需要独占机械臂和相机，所以整机启动着的时候不能录。')}</p>
        <div id="p-tools"></div>
      </div>
    </div>
  </div>`;
  camera.mount('p-cam', ['head', 'wrist']);
  tools.mount('p-tools', ['record']);
}

const yes = (value, yesText, noText) => `<b class="${value ? 'ok' : 'off'}">${value ? yesText : noText}</b>`;

export function update() {
  const snap = store.snap, p = snap.policy, arm = snap.arm || {};
  if (!p) return;
  const chunks = p.chunk_age_s == null ? `<b class="off">${T('none received', '没有收到')}</b>`
    : p.chunk_age_s > 2 ? `<b class="warn">${T(`last one ${p.chunk_age_s.toFixed(0)} s ago`, `上一段在 ${p.chunk_age_s.toFixed(0)} 秒前`)}</b>`
    : `<b class="ok">${T(`${p.chunk_rate_hz} per second`, `每秒 ${p.chunk_rate_hz} 段`)}</b>`;
  draw('p-link', `<div class="ready-row"><div>${T('Arm bridge', '机械臂桥')}<span>so101_bridge</span></div>${yes(p.bridge, T('running', '运行中'), T('not running', '没有运行'))}</div>
    <div class="ready-row"><div>${T('Head camera to the server', '发给推理服务的头部相机')}</div>${yes(p.head, T('publishing', '在发布'), T('silent', '没有画面'))}</div>
    <div class="ready-row"><div>${T('Wrist camera to the server', '发给推理服务的腕部相机')}</div>${yes(p.wrist, T('publishing', '在发布'), T('silent', '没有画面'))}</div>
    <div class="ready-row"><div>${T('Inference server', '推理服务')}<span>${T('seen on the network', '在网络上能看到')}</span></div>${yes(p.server, T('connected', '已连接'), T('not seen', '没看到'))}</div>
    <div class="ready-row"><div>${T('Action chunks', '动作片段')}<span>/so101/policy_trajectory</span></div>${chunks}</div>`);
  draw('p-arm', `<div class="ready-row"><div>${T('Joint angles', '关节角')}</div><b>${arm.joints ? p.joints : T('no data', '无数据')}</b></div>
    <div class="ready-row"><div>${T('Motors', '电机')}</div><b class="${snap.hardware_enabled ? 'error' : ''}">${snap.hardware_enabled ? T('live', '已上电') : T('off (dry run)', '不动（演练）')}</b></div>
    <div class="ready-row"><div>${T('Emergency stop', '急停')}<span>${T('the bridge latches it: restart the bridge after releasing', '机械臂桥会锁定：解除后要重启机械臂桥')}</span></div><b class="${snap.safety && snap.safety.estop ? 'error' : 'ok'}">${snap.safety && snap.safety.estop ? T('latched', '已锁定') : T('clear', '未触发')}</b></div>`);
  tools.update();
}
