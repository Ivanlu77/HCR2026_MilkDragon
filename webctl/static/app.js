"use strict";
const $ = (s) => document.querySelector(s);
const api = (path, opts = {}) => {
  opts.headers = Object.assign({ "Content-Type": "application/json" }, opts.headers || {});
  if (TOKEN) opts.headers["Authorization"] = "Bearer " + TOKEN;
  return fetch(path, opts).then(async (r) => {
    if (r.status === 401) { logout(); throw new Error("未授权"); }
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.detail || r.statusText);
    return data;
  });
};

let TOKEN = localStorage.getItem("token") || "";
let ME = null, ROLE = null, WS = null;
const ARM_IDS = [1, 2, 3, 4, 5, 6], BASE_IDS = [7, 8, 9];
const POS_MIN = 200, POS_MAX = 3900;

// ---------- auth ----------
$("#loginForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    const d = await api("/api/login", { method: "POST", body: JSON.stringify({ username: $("#u").value, password: $("#p").value }) });
    TOKEN = d.token; localStorage.setItem("token", TOKEN);
    ME = d.username; ROLE = d.role;
    startApp();
  } catch (err) { $("#loginErr").textContent = err.message; }
});
$("#logout").addEventListener("click", logout);
function logout() {
  TOKEN = ""; localStorage.removeItem("token");
  if (WS) { WS.close(); WS = null; }
  $("#app").hidden = true; $("#login").hidden = false;
}

// ---------- startup ----------
async function startApp() {
  $("#login").hidden = true; $("#app").hidden = false;
  $("#me").textContent = ME; $("#role").textContent = ROLE;
  $("#adminTab").hidden = ROLE !== "admin";
  buildJoints();
  connectWS();
  // control-capable UI only for operator/admin
  const canCtrl = ROLE === "operator" || ROLE === "admin";
  $("#takeBtn").hidden = !canCtrl;
  $("#seizeBtn").hidden = ROLE !== "admin";
}

// resume session if token present
if (TOKEN) {
  api("/api/state").then((d) => { ME = d.me.user; ROLE = d.me.role; startApp(); }).catch(() => logout());
}

// ---------- tabs ----------
document.querySelectorAll(".tab").forEach((t) =>
  t.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((x) => x.classList.remove("active"));
    t.classList.add("active");
    const v = t.dataset.view;
    $("#view-control").hidden = v !== "control";
    $("#view-admin").hidden = v !== "admin";
    if (v === "admin") loadUsers();
  })
);

// ---------- websocket live state ----------
function connectWS() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  WS = new WebSocket(`${proto}://${location.host}/ws?token=${encodeURIComponent(TOKEN)}`);
  WS.onopen = () => $("#connDot").classList.add("on");
  WS.onclose = () => { $("#connDot").classList.remove("on"); setTimeout(() => { if (TOKEN) connectWS(); }, 1500); };
  WS.onmessage = (ev) => render(JSON.parse(ev.data));
}

// ---------- render ----------
let dragging = null;
function buildJoints() {
  const box = $("#joints"); box.innerHTML = "";
  ARM_IDS.forEach((id) => {
    const row = document.createElement("div"); row.className = "joint";
    row.innerHTML = `<label>J${id}</label>
      <input type="range" min="${POS_MIN}" max="${POS_MAX}" value="2048" data-id="${id}">
      <span class="val" id="jv${id}">—</span>`;
    const slider = row.querySelector("input");
    slider.addEventListener("pointerdown", () => (dragging = id));
    slider.addEventListener("pointerup", () => (dragging = null));
    slider.addEventListener("input", throttle(() => sendJoint(id, +slider.value), 120));
    box.appendChild(row);
  });
}

function render(msg) {
  const s = msg.state, c = msg.control;
  $("#holder").textContent = c.holder || "无人";
  $("#idle").textContent = c.holder ? `空闲 ${c.idle}s` : "";
  const iAmHolder = c.holder === ME;
  $("#takeBtn").hidden = iAmHolder || !(ROLE === "operator" || ROLE === "admin");
  $("#releaseBtn").hidden = !iAmHolder;
  $("#seizeBtn").hidden = !(ROLE === "admin" && c.holder && !iAmHolder);
  setControlsEnabled(iAmHolder);

  // arm
  const arm = s.arm || {};
  $("#armStatus").textContent = arm.available ? (arm.torque ? "在线·扭矩开" : "在线·扭矩关") : (arm.error || "离线");
  $("#armTorque").checked = !!arm.torque;
  for (const id of ARM_IDS) {
    const m = (arm.motors || {})[id]; const vEl = $("#jv" + id); const sl = document.querySelector(`#joints input[data-id="${id}"]`);
    if (m && typeof m.pos === "number") {
      vEl.textContent = m.pos; vEl.classList.remove("pos-bad");
      if (dragging !== id) sl.value = m.pos;
    } else { vEl.textContent = "✕"; vEl.classList.add("pos-bad"); }
  }
  // base
  const base = s.base || {};
  $("#baseStatus").textContent = base.available ? (base.torque ? "在线·扭矩开" : "在线·扭矩关") : (base.error || "离线");
  $("#baseTorque").checked = !!base.torque;
  const w = $("#wheels"); w.innerHTML = "";
  for (const id of BASE_IDS) {
    const m = (base.motors || {})[id];
    const txt = m && typeof m.pos === "number" ? `${m.volt?.toFixed?.(1) ?? "?"}V ${m.temp ?? "?"}°C` : "✕";
    w.innerHTML += `<span>W${id}<br>${txt}</span>`;
  }
}

function setControlsEnabled(on) {
  document.querySelectorAll("#joints input, .drive, #armTorque, #baseTorque, #speed").forEach((el) => (el.disabled = !on));
}

// ---------- control lock ----------
$("#takeBtn").onclick = () => api("/api/control/acquire", { method: "POST" }).catch((e) => alert(e.message));
$("#releaseBtn").onclick = () => api("/api/control/release", { method: "POST" });
$("#seizeBtn").onclick = () => api("/api/control/acquire?force=1", { method: "POST" }).catch((e) => alert(e.message));
$("#estop").onclick = () => api("/api/estop", { method: "POST" }).then(() => flash("已急停"));

// ---------- arm ----------
function sendJoint(id, pos) { api("/api/arm/joint", { method: "POST", body: JSON.stringify({ id, pos }) }).catch(() => {}); }
$("#armTorque").onchange = (e) => api("/api/torque", { method: "POST", body: JSON.stringify({ bus: "arm", on: e.target.checked }) }).catch((x) => alert(x.message));
$("#baseTorque").onchange = (e) => api("/api/torque", { method: "POST", body: JSON.stringify({ bus: "base", on: e.target.checked }) }).catch((x) => alert(x.message));

// ---------- base dead-man drive ----------
$("#speed").addEventListener("input", (e) => ($("#speedv").textContent = e.target.value));
let driveTimer = null;
function startDrive(vx, vy, wz) {
  const sc = +$("#speed").value;
  const send = () => api("/api/base/drive", { method: "POST", body: JSON.stringify({ vx: vx * sc, vy: vy * sc, wz: wz * sc }) }).catch(() => {});
  send(); clearInterval(driveTimer); driveTimer = setInterval(send, 200);
}
function stopDrive() { clearInterval(driveTimer); driveTimer = null; api("/api/base/stop", { method: "POST" }).catch(() => {}); }
document.querySelectorAll(".drive").forEach((b) => {
  if (b.id === "bstop") { b.onclick = stopDrive; return; }
  const vx = +b.dataset.vx, vy = +b.dataset.vy, wz = +b.dataset.wz;
  const down = (e) => { e.preventDefault(); startDrive(vx, vy, wz); };
  b.addEventListener("pointerdown", down);
  b.addEventListener("pointerup", stopDrive);
  b.addEventListener("pointerleave", stopDrive);
  b.addEventListener("pointercancel", stopDrive);
});

// ---------- admin ----------
async function loadUsers() {
  const users = await api("/api/admin/users");
  const tb = $("#userTable tbody"); tb.innerHTML = "";
  for (const [name, info] of Object.entries(users)) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${name}</td><td>${info.role}</td>
      <td><button class="ghost" data-del="${name}">删除</button></td>`;
    tb.appendChild(tr);
  }
  tb.querySelectorAll("[data-del]").forEach((b) => (b.onclick = async () => {
    if (!confirm(`删除用户 ${b.dataset.del}？`)) return;
    try { await api("/api/admin/users/" + encodeURIComponent(b.dataset.del), { method: "DELETE" }); loadUsers(); }
    catch (e) { alert(e.message); }
  }));
}
$("#saveUser").onclick = async () => {
  const body = { username: $("#nu").value.trim(), role: $("#nr").value };
  if ($("#np").value) body.password = $("#np").value;
  if (!body.username) return;
  try {
    await api("/api/admin/users", { method: "POST", body: JSON.stringify(body) });
    $("#nu").value = ""; $("#np").value = ""; $("#adminMsg").textContent = "已保存"; loadUsers();
  } catch (e) { $("#adminMsg").textContent = e.message; }
};

// ---------- utils ----------
function throttle(fn, ms) { let t = 0; return (...a) => { const n = Date.now(); if (n - t >= ms) { t = n; fn(...a); } }; }
function flash(msg) { const d = $("#idle"); const old = d.textContent; d.textContent = msg; setTimeout(() => (d.textContent = old), 1200); }
