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
