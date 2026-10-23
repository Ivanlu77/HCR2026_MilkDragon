"""Robot web control backend (FastAPI).

Serves the control UI, authenticates users, enforces roles and a single-driver
control lock, and exposes motor commands. A background thread polls motor state
into a cache that is pushed to clients over WebSocket.
"""
import asyncio
import threading
import time

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request, HTTPException, Depends
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import os

import auth
import motors

HERE = os.path.dirname(os.path.abspath(__file__))
READ_PERIOD = 0.5          # seconds between motor state polls
CONTROL_IDLE = 20.0        # seconds of inactivity before control auto-releases

app = FastAPI()
robot = motors.Robot()

STATE_CACHE = {"arm": {}, "base": {}}
_ws_clients = set()

# ---- single-driver control lock ----
_ctrl_lock = threading.Lock()
_controller = {"user": None, "ts": 0.0}


def control_status():
    with _ctrl_lock:
        return {"holder": _controller["user"], "idle": round(robot.idle_seconds, 1)}


def _acquire(user, role, force=False):
    with _ctrl_lock:
        cur = _controller["user"]
        if cur and cur != user and not (force and role == "admin"):
            return False
        _controller["user"] = user
        _controller["ts"] = time.time()
    robot.touch()
    return True


def _release(user, by_admin=False):
    with _ctrl_lock:
        if _controller["user"] == user or by_admin:
            _controller["user"] = None
    try:
        robot.stop_base()
    except Exception:  # noqa: BLE001
        pass


def _is_controller(user):
    with _ctrl_lock:
        return _controller["user"] == user


# ---- auth dependency ----
def current_user(request: Request):
    h = request.headers.get("authorization", "")
    token = h[7:] if h.lower().startswith("bearer ") else request.query_params.get("token")
    res = auth.verify_token(token) if token else None
    if not res:
        raise HTTPException(status_code=401, detail="unauthorized")
    return {"user": res[0], "role": res[1]}


def require(min_role):
    order = {"viewer": 0, "operator": 1, "admin": 2}

    def dep(u=Depends(current_user)):
        if order[u["role"]] < order[min_role]:
            raise HTTPException(status_code=403, detail="forbidden")
        return u

    return dep


def require_controller(u):
    if u["role"] not in ("operator", "admin"):
        raise HTTPException(status_code=403, detail="not an operator")
    if not _is_controller(u["user"]):
        raise HTTPException(status_code=409, detail="you do not hold control")


# ---- models ----
class Login(BaseModel):
    username: str
    password: str


class Joint(BaseModel):
    id: int
    pos: int


class Drive(BaseModel):
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0


class Torque(BaseModel):
    bus: str
    on: bool


class UserEdit(BaseModel):
    username: str
    password: str | None = None
    role: str | None = None


# ---- endpoints ----
@app.post("/api/login")
def login(body: Login):
    role = auth.verify_login(body.username, body.password)
    if not role:
        raise HTTPException(status_code=401, detail="bad credentials")
    return {"token": auth.make_token(body.username), "username": body.username, "role": role}


@app.get("/api/state")
def get_state(u=Depends(current_user)):
    return {"state": STATE_CACHE, "control": control_status(), "me": u}


@app.post("/api/control/acquire")
def acquire(request: Request, u=Depends(require("operator"))):
    force = request.query_params.get("force") == "1"
    ok = _acquire(u["user"], u["role"], force=force)
    if not ok:
        raise HTTPException(status_code=409, detail="someone else holds control")
    return control_status()


@app.post("/api/control/release")
def release(u=Depends(require("operator"))):
    _release(u["user"])
    return control_status()


@app.post("/api/arm/joint")
def arm_joint(body: Joint, u=Depends(current_user)):
    require_controller(u)
    try:
        applied = robot.set_joint(body.id, body.pos)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(e))
    return {"applied": applied}


@app.post("/api/base/drive")
def base_drive(body: Drive, u=Depends(current_user)):
    require_controller(u)
    try:
        robot.base_drive(body.vx, body.vy, body.wz)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(e))
    return {"ok": True}


@app.post("/api/base/stop")
def base_stop(u=Depends(current_user)):
    robot.stop_base()
    return {"ok": True}


@app.post("/api/torque")
def torque(body: Torque, u=Depends(current_user)):
    require_controller(u)
    if body.bus not in ("arm", "base"):
        raise HTTPException(status_code=400, detail="bad bus")
    robot.set_torque(body.bus, body.on)
    return {"ok": True}


class JointTorque(BaseModel):
    id: int
    on: bool


@app.post("/api/arm/torque_joint")
def torque_joint(body: JointTorque, u=Depends(current_user)):
    """Torque for ONE joint, so direction checks can be done on a safe joint."""
    require_controller(u)
    if body.id not in motors.ARM_IDS:
        raise HTTPException(status_code=400, detail="bad joint id")
    arm = robot.arm
    if not arm.available:
        raise HTTPException(status_code=400, detail="arm bus unavailable")
    with robot.lock:
        if body.on:
            ok, rep = arm.enable_torque_verified(only=body.id)
            if not ok:
                raise HTTPException(status_code=409, detail=f"refused: {rep}")
            return rep
        try:
            arm.bus.disable_torque(f"m{body.id}")
        except Exception as e:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=str(e))
        return {"disabled": body.id}


@app.post("/api/arm/joint_nudge")
def joint_nudge(body: Joint, u=Depends(current_user)):
    """Move ONE joint to an absolute target, clamped, for bring-up checks.

    Requires that joint's torque to be on already, and limits the move to
    MAX_STEP ticks from where it actually is.
    """
    require_controller(u)
    try:
        applied = robot.set_joint(body.id, body.pos)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(e))
    return {"applied": applied}


@app.post("/api/arm/test_sync_write")
def test_sync_write(u=Depends(require("operator"))):
    """Does sync_write actually reach the servos? Runs with torque OFF.

    Writes goal = present + delta via sync_write, reads the goals back, then
    re-pins them to the present position. Torque is never enabled, so nothing
    can move whatever the result.
    """
    delta = 5
    arm = robot.arm
    if not arm.available:
        raise HTTPException(status_code=400, detail="arm bus unavailable")
    with robot.lock:
        if arm.torque_on:
            raise HTTPException(status_code=409, detail="torque is on; disable it first")
        present, wanted = {}, {}
        for i in arm.ids:
            m = f"m{i}"
            present[i] = arm.bus.read("Present_Position", m, normalize=False)
            wanted[m] = present[i] + delta
        arm.bus.sync_write("Goal_Position", wanted, normalize=False)
        rep = {}
        for i in arm.ids:
            m = f"m{i}"
            back = arm.bus.read("Goal_Position", m, normalize=False)
            rep[i] = {"present": present[i], "wrote": wanted[m], "readback": back,
                      "sync_write_worked": back == wanted[m]}
        ok, pin = arm.hold_current_pose()   # clean up: goals back to present
    return {"sync_write_works": all(r["sync_write_worked"] for r in rep.values()),
            "joints": rep, "repinned": ok}


@app.post("/api/arm/pin_goals")
def pin_goals(u=Depends(require("operator"))):
    """Set every Goal_Position to the present position and read it back.

    Torque stays off, so this cannot move anything. It answers the one question
    that matters before enabling torque: do goal writes actually stick?
    """
    ok, rep = robot.arm.hold_current_pose()
    return {"pinned": ok, "joints": rep}


@app.get("/api/arm/torque_preflight")
def torque_preflight(u=Depends(current_user)):
    """Where each joint would go if torque were switched on. Changes nothing."""
    ok, rep = robot.arm.torque_preflight()
    return {"safe": ok, "joints": rep,
            "note": "would_move is stored_goal - present, in ticks (4096 = 360 deg)"}


@app.post("/api/estop")
def estop(u=Depends(current_user)):
    robot.estop()
    return {"ok": True, "by": u["user"]}


# ---- admin ----
@app.get("/api/admin/users")
def admin_list(u=Depends(require("admin"))):
    return auth.list_users()


@app.post("/api/admin/users")
def admin_set(body: UserEdit, u=Depends(require("admin"))):
    try:
        auth.set_user(body.username, password=body.password, role=body.role)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"ok": True}


@app.delete("/api/admin/users/{username}")
def admin_delete(username: str, u=Depends(require("admin"))):
    if username == u["user"]:
        raise HTTPException(status_code=400, detail="cannot delete yourself")
    auth.delete_user(username)
    return {"ok": True}


# ---- websocket (live state push) ----
@app.websocket("/ws/teleop")
async def ws_teleop(websocket: WebSocket):
    """Low-latency pose streaming from a leader arm.

    Protocol (JSON per message):
      {"type":"engage","joints":{"1":2048,...}}  -> checks closeness, arms streaming
      {"type":"pose","joints":{...}}             -> applies a clamped pose
      {"type":"release"}                         -> disarm (follower holds position)
    The caller must be an operator/admin holding the control lock. If the socket
    drops, streaming disarms and the follower simply holds its last pose.
    """
    token = websocket.query_params.get("token")
    res = auth.verify_token(token) if token else None
    if not res:
        await websocket.close(code=4401)
        return
    user, role = res
    if role not in ("operator", "admin"):
        await websocket.close(code=4403)
        return
    await websocket.accept()
    try:
        while True:
            msg = await websocket.receive_json()
            if not _is_controller(user):
                await websocket.send_json({"ok": False, "error": "you do not hold control"})
                continue
            kind = msg.get("type")
            joints = msg.get("joints") or {}
            if kind == "engage":
                ok, detail = robot.teleop_engage(joints)
                await websocket.send_json({"ok": ok, "engage": detail})
            elif kind == "pose":
                try:
                    applied = robot.teleop_write(joints)
                    await websocket.send_json({"ok": True, "applied": applied})
                except Exception as e:  # noqa: BLE001
                    await websocket.send_json({"ok": False, "error": str(e)})
            elif kind == "release":
                robot.teleop_release()
                await websocket.send_json({"ok": True, "released": True})
            else:
                await websocket.send_json({"ok": False, "error": "unknown type"})
    except WebSocketDisconnect:
        pass
    finally:
        robot.teleop_release()


@app.websocket("/ws")
async def ws(websocket: WebSocket):
    token = websocket.query_params.get("token")
    if not auth.verify_token(token):
        await websocket.close(code=4401)
        return
    await websocket.accept()
    _ws_clients.add(websocket)
    try:
        while True:
            await websocket.receive_text()  # keepalive / ignore
    except WebSocketDisconnect:
        pass
    finally:
        _ws_clients.discard(websocket)


# ---- background loops ----
def reader_loop():
    while True:
        try:
            robot.maintain()
            STATE_CACHE.update(robot.state())
        except Exception:  # noqa: BLE001
            pass
        # idle auto-release of control
        with _ctrl_lock:
            holder = _controller["user"]
        if holder and robot.idle_seconds > CONTROL_IDLE:
            _release(holder, by_admin=True)
        time.sleep(READ_PERIOD)


async def broadcast_loop():
    while True:
        if _ws_clients:
            payload = {"type": "state", "state": STATE_CACHE, "control": control_status()}
            dead = []
            for c in list(_ws_clients):
                try:
                    await c.send_json(payload)
                except Exception:  # noqa: BLE001
                    dead.append(c)
            for c in dead:
                _ws_clients.discard(c)
        await asyncio.sleep(0.4)


@app.on_event("startup")
async def _startup():
    pw = auth.ensure_seed_admin()
    if pw:
        print("=" * 60)
        print("  Seeded default admin account:")
        print(f"    username: admin")
        print(f"    password: {pw}")
        print("  Log in and change it / create users in the admin panel.")
        print("=" * 60)
    robot.connect()
    threading.Thread(target=reader_loop, daemon=True).start()
    asyncio.create_task(broadcast_loop())


@app.on_event("shutdown")
def _shutdown():
    robot.close()


# ---- static frontend ----
app.mount("/static", StaticFiles(directory=os.path.join(HERE, "static")), name="static")


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "static", "index.html"))
