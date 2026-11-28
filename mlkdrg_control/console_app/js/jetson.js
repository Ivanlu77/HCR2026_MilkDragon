// Jetson: the arm Jetson itself, as its jetson_monitor reports it on
// /arm_jetson/system once a second (arm_station/jetson_monitor.py): the
// board, CPU (each core), memory, GPU, temperatures, power, fan, disk, the
// cable to this laptop, the clock, its busiest processes, and the models
// the arm station holds on its GPU.
import {$, T, draw, esc, modelName, modelStateName, store} from './core.js';

const num = (v, unit = '', digits = 0) => v == null || Number.isNaN(Number(v)) ? '—' : `${Number(v).toFixed(digits)}${unit ? ' ' + unit : ''}`;
const tone = (v, warn, error) => v == null ? 'off' : v >= error ? 'error' : v >= warn ? 'warn' : 'ok';
const row = (name, sub, cls, text) => `<div class="ready-row"><div>${name}${sub ? `<span>${sub}</span>` : ''}</div><b class="${cls}">${text}</b></div>`;
const kv = pairs => pairs.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('');
// A labelled bar: what, how full, the numbers.
const bar = (label, percent, text, warn = 75, error = 90) => `<div class="j-bar ${tone(percent, warn, error)}">
  <div class="j-bar-head"><span>${label}</span><b>${text}</b></div>
  <div class="meter"><i style="width:${percent == null ? 0 : Math.min(100, Math.max(0, percent)).toFixed(1)}%"></i></div></div>`;

function uptime(s) {
  if (s == null) return '—';
  const d = Math.floor(s / 86400), h = Math.floor(s % 86400 / 3600), m = Math.floor(s % 3600 / 60);
  return (d ? T(`${d} d `, `${d} 天 `) : '') + T(`${h} h ${m} min`, `${h} 小时 ${m} 分`);
}

export function build() {
  $('view-jetson').innerHTML = `
  <div class="cols">
    <div class="col wide">
      <div class="card">
        <div class="card-head"><h2>${T('The arm Jetson', '机械臂 Jetson')}</h2><span class="state-tag" id="j-state"></span></div>
        <div id="j-why"></div>
        <dl class="kv" id="j-board"></dl>
      </div>
      <div class="card">
        <div class="card-head"><h2>${T('CPU', 'CPU')}</h2><span class="fine" id="j-load"></span></div>
        <div id="j-cpu"></div>
        <div class="j-cores" id="j-cores"></div>
      </div>
      <div class="card">
        <h2>${T('GPU and memory', 'GPU 与内存')}</h2>
        <div id="j-gpu"></div>
        <p class="fine">${T('On a Jetson the GPU and the CPU share one memory: the policy\'s GPU memory is part of the memory in use.', 'Jetson 上 GPU 和 CPU 共用同一块内存：策略占的显存也算在已用内存里。')}</p>
      </div>
      <div class="card">
        <h2>${T('Busiest processes', '占用最高的进程')}</h2>
        <div id="j-procs"></div>
        <p class="fine">${T('CPU is a share of one core (100 % = one core busy). The arm station and its policy worker are always listed.', 'CPU 按单核计（100 % = 占满一个核）。arm_station 和策略进程总会列出来。')}</p>
      </div>
    </div>
    <div class="col">
      <div class="card">
        <div class="card-head"><h2>${T('Models on the GPU', '显存里的模型')}</h2><a href="#policy">${T('Arm page', '机械臂页')}</a></div>
        <div id="j-models"></div>
      </div>
      <div class="card">
        <h2>${T('Cable to this laptop', '到笔记本的网线')}</h2>
        <div id="j-link"></div>
      </div>
      <div class="card">
        <h2>${T('Temperatures', '温度')}</h2>
        <div id="j-temps"></div>
      </div>
      <div class="card">
        <h2>${T('Power', '功耗')}</h2>
        <div id="j-power"></div>
      </div>
      <div class="card">
        <h2>${T('Fan and disk', '风扇与磁盘')}</h2>
        <div id="j-misc"></div>
      </div>
    </div>
  </div>`;
}

export function update() {
  const j = store.snap && store.snap.jetson;
  const a = store.snap && store.snap.arm_station;
  if (!j || !$('j-state')) return;
  const local = a && a.mode === 'local';
  $('j-state').textContent = j.fresh ? T('reporting', '在上报') : j.seen ? T(`silent ${num(j.age_s)} s`, `已 ${num(j.age_s)} 秒没上报`) : T('never seen', '从没收到');
  $('j-state').className = 'state-tag ' + (j.fresh ? 'ok' : 'error');
  let why = '';
  if (!j.fresh) {
    why = local ? T('arm:=local: the arms run on this computer, so there is no arm Jetson; the top bar shows this computer\'s load.', 'arm:=local：机械臂就在本机，没有单独的机械臂 Jetson；本机负载看顶栏。')
      : T('Nothing on /arm_jetson/system. On the arm Jetson start arm_station with its launch file (scripts/start_arm.sh or mlkdrg-arm.service); its jetson_monitor reports here. If the Arm page sees the station but this stays silent, the monitor was started with monitor:=false.',
        '没有收到 /arm_jetson/system。在机械臂 Jetson 上用 launch 文件启动 arm_station（scripts/start_arm.sh 或 mlkdrg-arm.service），其中的 jetson_monitor 会上报到这里。如果机械臂页能看到 arm_station、这里却没有，说明启动时加了 monitor:=false。');
  }
  draw('j-why', why ? `<div class="callout ${local ? '' : 'error'}"><span>${why}</span></div>` : '');
  if (!j.seen) {
    for (const id of ['j-board', 'j-cpu', 'j-cores', 'j-gpu', 'j-procs', 'j-link', 'j-temps', 'j-power', 'j-misc']) draw(id, '');
    $('j-load').textContent = '';
    models(a);
    return;
  }
  const b = j.board || {}, clock = j.clock || {};
  const offset = clock.offset_ms;
  draw('j-board', kv([
    [T('Board', '板子'), esc(b.model || '—')],
    [T('Name', '主机名'), esc(b.hostname || '—')],
    ['L4T', esc(b.l4t || '—')],
    [T('Power mode', '功率模式'), esc(b.power_mode || '—')],
    [T('Up for', '已运行'), uptime(j.uptime_s)],
    [T('Clock vs this laptop', '与笔记本的时钟差'), offset != null
      ? `<b class="${tone(Math.abs(offset), 5, 50)}">${offset >= 0 ? '+' : ''}${num(offset, 'ms', 2)}</b> · chrony ${esc(clock.source || '')}`
      : j.skew_s != null ? `${j.skew_s >= 0 ? '+' : ''}${num(j.skew_s * 1000, 'ms')} ${T('(from the message, chrony not read)', '（按消息估算，没读到 chrony）')}` : '—'],
    ['tegrastats', j.tegrastats ? T('read', '在读') : T('not found: no GPU, power or EMC figures', '没找到：没有 GPU、功耗、EMC 数据')],
  ]));

  // ---- CPU
  const cpu = j.cpu || {};
  $('j-load').textContent = cpu.load ? T(`load ${cpu.load.join(' / ')} (1 / 5 / 15 min)`, `负载 ${cpu.load.join(' / ')}（1 / 5 / 15 分钟）`) : '';
  const cores = cpu.cores || [];
  draw('j-cpu', bar(T(`All ${cores.length} cores`, `${cores.length} 个核合计`), cpu.percent, num(cpu.percent, '%')));
  draw('j-cores', cores.map((c, i) => c.mhz == null
    ? `<div class="j-core off"><span>CPU${i}</span><b>${T('off', '关')}</b><div class="meter"><i style="width:0"></i></div></div>`
    : `<div class="j-core ${tone(c.percent, 75, 90)}"><span>CPU${i} · ${num(c.mhz, 'MHz')}</span><b>${num(c.percent, '%')}</b><div class="meter"><i style="width:${Math.min(100, c.percent || 0)}%"></i></div></div>`).join(''));

  // ---- GPU and memory
  const gpu = j.gpu || {}, mem = j.memory || {};
  const memPct = mem.total_mb ? 100 * mem.used_mb / mem.total_mb : null;
  const swapPct = mem.swap_total_mb ? 100 * mem.swap_used_mb / mem.swap_total_mb : null;
  const gb = mb => (mb / 1024).toFixed(1);
  const m = a && a.station && a.station.fresh ? a.station.model : null;
  draw('j-gpu', bar('GPU', gpu.gpu_percent, gpu.gpu_percent == null ? '—' : `${num(gpu.gpu_percent, '%')}${gpu.gpu_mhz ? ` · ${num(gpu.gpu_mhz, 'MHz')}` : ''}`, 85, 98)
    + (j.emc_percent != null ? bar(T('Memory bus (EMC)', '内存总线（EMC）'), j.emc_percent, num(j.emc_percent, '%')) : '')
    + bar(T('Memory', '内存'), memPct, mem.total_mb ? `${gb(mem.used_mb)} / ${gb(mem.total_mb)} GB` : '—', 80, 92)
    + bar(T('Swap', '交换'), swapPct, mem.swap_total_mb ? `${gb(mem.swap_used_mb)} / ${gb(mem.swap_total_mb)} GB` : T('none', '没有'), 25, 60)
    + (m && m.gpu_mb ? `<dl class="kv j-gap">${kv([[T('Policy on the GPU', '策略占显存'), num(m.gpu_mb, 'MB')]])}</dl>` : ''));

  // ---- processes
  const procs = j.processes || [];
  draw('j-procs', procs.length ? `<table class="j-table"><thead><tr><th>${T('Process', '进程')}</th><th>PID</th><th>CPU</th><th>${T('Memory', '内存')}</th></tr></thead><tbody>`
    + procs.map(p => `<tr class="${p.role ? 'ours' : ''}"><td>${esc(p.name)}${p.role ? ` <span class="tag">${esc(roleName(p.role))}</span>` : ''}</td><td>${p.pid}</td><td><b class="${tone(p.cpu_percent, 80, 150)}">${num(p.cpu_percent, '%')}</b></td><td>${num(p.rss_mb, 'MB')}</td></tr>`).join('')
    + '</tbody></table>' : `<p class="fine">${T('No processes reported.', '没有上报进程。')}</p>`);

  // ---- cable
  const link = j.link;
  draw('j-link', !link ? `<div class="callout warn"><span>${T('No 192.168.50.x address on the Jetson: the cable is out, or scripts/setup_link.sh arm was not run there.', 'Jetson 上没有 192.168.50.x 地址：网线没插，或者那边没运行 scripts/setup_link.sh arm。')}</span></div>`
    : row(T('Interface', '网口'), esc(link.address), link.up ? 'ok' : 'error', esc(link.interface) + (link.up ? '' : T(' down', ' 断开')))
      + row(T('Speed', '速率'), T('1000 Mbit/s expected', '应为 1000 Mbit/s'), link.speed_mbps == null ? 'off' : link.speed_mbps >= 1000 ? 'ok' : 'warn', num(link.speed_mbps, 'Mbit/s'))
      + row(T('Traffic in / out', '收 / 发'), T('the head pictures come in', '头部画面是“收”'), 'ok', `${num(link.rx_mbit_s, '', 1)} / ${num(link.tx_mbit_s, 'Mbit/s', 1)}`)
      + row(T('Errors / drops', '错误 / 丢包'), T('since the Jetson started', '自 Jetson 开机'), (link.rx_errors + link.tx_errors) ? 'warn' : 'ok', `${link.rx_errors + link.tx_errors} / ${link.rx_dropped + link.tx_dropped}`));

  // ---- temperatures, power, fan, disk
  const temps = Object.entries(j.temps || {}).sort((x, y) => y[1] - x[1]);
  draw('j-temps', temps.length ? temps.map(([name, c]) => row(esc(name), '', tone(c, 75, 90), num(c, '°C', 1))).join('') : `<p class="fine">${T('No thermal zones.', '没有温度传感器。')}</p>`);
  const rails = Object.entries(j.power || {});
  const total = (j.power || {}).VDD_IN;
  draw('j-power', rails.length ? (total ? row(T('Whole board', '整板'), 'VDD_IN', 'ok', num(total.mw / 1000, 'W', 1)) : '')
    + rails.filter(([name]) => name !== 'VDD_IN').map(([name, r]) => row(esc(name), T(`average ${num(r.avg_mw / 1000, 'W', 2)}`, `平均 ${num(r.avg_mw / 1000, 'W', 2)}`), 'ok', num(r.mw / 1000, 'W', 2))).join('')
    : `<p class="fine">${T('Power rails come from tegrastats.', '功耗数据来自 tegrastats。')}</p>`);
  const fan = j.fan, disk = j.disk || {};
  const diskPct = disk.total_gb ? 100 * disk.used_gb / disk.total_gb : null;
  draw('j-misc', (fan ? row(T('Fan', '风扇'), fan.rpm != null ? num(fan.rpm, 'rpm') : '', 'ok', num(fan.percent, '%')) : row(T('Fan', '风扇'), '', 'off', T('not found', '没找到')))
    + bar(T('Disk /', '磁盘 /'), diskPct, disk.total_gb ? `${num(disk.used_gb, '', 1)} / ${num(disk.total_gb, 'GB', 1)}` : '—', 85, 95));
  models(a);
}

const ROLES = {'policy worker': ['policy worker', '策略进程'], 'arm station': ['arm station', 'arm_station'], 'this monitor': ['monitor', '本监控'], 'arm tool': ['arm tool', '机械臂工具']};
const roleName = r => ROLES[r] ? T(...ROLES[r]) : r;

// What the arm station holds on the GPU (preload_models: all of them).
function models(a) {
  const s = a && a.station;
  if (!s || !s.fresh) { draw('j-models', `<p class="fine">${T('The arm station does not report.', 'arm_station 没有上报。')}</p>`); return; }
  const m = s.model || {}, loaded = m.loaded_models && m.loaded_models.length ? m.loaded_models
    : m.model && ['READY', 'RUNNING', 'RETURNING', 'UNLOADING'].includes(m.state) ? [m.model] : [];
  const skipped = Object.entries(m.skipped || {});
  const busy = m.state === 'RUNNING';
  draw('j-models', row(T('Policy worker', '策略进程'), esc(s.detail || ''), {READY: 'ok', RUNNING: 'ok', FAILED: 'error'}[m.state] || 'off', esc(modelStateName(m.state)))
    + (loaded.length ? loaded.map(name => row(esc(modelName(name)), name === m.model ? (busy ? T('running now', '正在推理') : T('ran last', '上次用的')) : T('loaded, ready', '已加载，随时可用'),
      name === m.model && busy ? 'ok' : 'ok', name === m.model && busy ? T('running', '推理中') : T('on the GPU', '在显存'))).join('')
      : `<p class="fine">${T('No model on the GPU.', '显存里没有模型。')}</p>`)
    + skipped.map(([name, why]) => row(esc(modelName(name)), esc(why), 'warn', T('left out', '没加载'))).join('')
    + `<dl class="kv j-gap">${kv([
      [T('GPU memory', '显存'), num(m.gpu_mb, 'MB')],
      [T('Worker CPU / memory', '进程 CPU / 内存'), `${num(m.cpu_percent, '%')} / ${num(m.rss_mb, 'MB')}`],
      [T('Inference', '单次推理'), busy && m.inference_ms ? `${num(m.inference_ms, 'ms')} · ${num(m.inference_hz, 'Hz', 2)}` : '—'],
      [T('Arm commands', '控制频率'), busy ? num(m.control_hz, 'Hz') : '—'],
    ])}</dl>`);
}

// For the top bar: the Jetson's CPU and GPU, or null when it is silent.
export function headline() {
  const j = store.snap && store.snap.jetson;
  if (!j || !j.fresh) return null;
  return {cpu: j.cpu && j.cpu.percent, gpu: j.gpu && j.gpu.gpu_percent,
    mem: j.memory && j.memory.total_mb ? 100 * j.memory.used_mb / j.memory.total_mb : null,
    hot: Math.max(-1, ...Object.values(j.temps || {}))};
}
