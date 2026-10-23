"""Minimal user store + signed tokens (stdlib only).

Users live in users.json next to this file. Passwords are PBKDF2-HMAC-SHA256.
Tokens are HMAC-signed "username.expiry.sig" strings, verified server-side.
Roles: admin > operator > viewer.
"""
import os
import json
import hmac
import time
import base64
import hashlib
import secrets
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
USERS_FILE = os.path.join(HERE, "users.json")
SECRET_FILE = os.path.join(HERE, ".secret")
TOKEN_TTL = 12 * 3600

ROLES = ("viewer", "operator", "admin")
_lock = threading.Lock()


def _load_secret():
    if os.path.exists(SECRET_FILE):
        with open(SECRET_FILE, "rb") as f:
            return f.read()
    sec = secrets.token_bytes(32)
    with open(SECRET_FILE, "wb") as f:
        f.write(sec)
    os.chmod(SECRET_FILE, 0o600)
    return sec


SECRET = _load_secret()


def _hash_pw(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200_000).hex()


def _load_users():
    if not os.path.exists(USERS_FILE):
        return {}
    with open(USERS_FILE) as f:
        return json.load(f)


def _save_users(users):
    tmp = USERS_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(users, f, indent=2)
    os.replace(tmp, USERS_FILE)


def ensure_seed_admin():
    """Create a default admin on first run; return the one-time password or None."""
    with _lock:
        users = _load_users()
        if users:
            return None
        pw = secrets.token_urlsafe(9)
        salt = secrets.token_bytes(16)
        users["admin"] = {
            "salt": salt.hex(),
            "hash": _hash_pw(pw, salt),
            "role": "admin",
        }
        _save_users(users)
        return pw


def verify_login(username, password):
    users = _load_users()
    u = users.get(username)
    if not u:
        return None
    if _hash_pw(password, bytes.fromhex(u["salt"])) != u["hash"]:
        return None
    return u["role"]


def make_token(username):
    exp = str(int(time.time()) + TOKEN_TTL)
    msg = f"{username}.{exp}".encode()
    sig = hmac.new(SECRET, msg, hashlib.sha256).digest()
    return msg.decode() + "." + base64.urlsafe_b64encode(sig).decode().rstrip("=")


def verify_token(token):
    """Return (username, role) or None."""
    try:
        username, exp, sig = token.rsplit(".", 2)
    except (ValueError, AttributeError):
        return None
    msg = f"{username}.{exp}".encode()
    expected = base64.urlsafe_b64encode(
        hmac.new(SECRET, msg, hashlib.sha256).digest()
    ).decode().rstrip("=")
    if not hmac.compare_digest(sig, expected):
        return None
    if int(exp) < time.time():
        return None
    users = _load_users()
    u = users.get(username)
    if not u:
        return None
    return username, u["role"]


# ---- admin CRUD ----
def list_users():
    return {k: {"role": v["role"]} for k, v in _load_users().items()}


def set_user(username, password=None, role=None):
    with _lock:
        users = _load_users()
        u = users.get(username, {})
        if role is not None:
            if role not in ROLES:
                raise ValueError("bad role")
            u["role"] = role
        elif "role" not in u:
            u["role"] = "operator"
        if password is not None:
            salt = secrets.token_bytes(16)
            u["salt"] = salt.hex()
            u["hash"] = _hash_pw(password, salt)
        if "hash" not in u:
            raise ValueError("new user needs a password")
        users[username] = u
        _save_users(users)


def delete_user(username):
    with _lock:
        users = _load_users()
        if username in users:
            del users[username]
            _save_users(users)
