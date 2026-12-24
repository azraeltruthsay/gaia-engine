"""Who may call the engine's HTTP routes, and which files they may name.

Two checks, both stdlib only (the managed server imports no torch):

* Signed requests. A caller sends ``X-GAIA-Auth: <unix-ts>:<hex>``, where hex
  is HMAC-SHA256 over ``f"{ts}:{METHOD}:{path}"`` with the shared service key,
  the same header the GAIA services use among themselves. The key is read
  from the file named by ``GAIA_SERVICE_KEY_FILE`` (default
  ``/run/secrets/gaia_service_key``). ``ENGINE_AUTH_MODE``: ``log`` (default)
  serves every request and logs, once per caller and route every few
  minutes, what enforce would refuse; ``enforce`` answers 401 instead. GET
  ``/health`` and the other read-only status routes stay open.

* Paths in requests. ``/model/load|swap``, ``/adapter/load`` and
  ``/cache/save|load`` take file paths; each kind has a list of roots
  (``ENGINE_MODEL_ROOTS``, ``ENGINE_ADAPTER_ROOTS``, ``ENGINE_CACHE_ROOTS``,
  colon-separated). The path is resolved (symlinks followed) before the
  check. ``ENGINE_PATH_MODE``: ``log`` (default) or ``enforce``, as above.

Remote code in a model directory runs only for directories under the model
roots (``allow_remote_code``), whatever the mode.

Log lines start with ``harden-log:`` so they can be found and counted.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import threading
import time
from typing import Dict, Iterable, Mapping, Optional, Tuple
from urllib.parse import urlparse

logger = logging.getLogger("GAIA.Engine.Guard")

AUTH_HEADER = "X-GAIA-Auth"
TIMESTAMP_TOLERANCE_S = 30
DEFAULT_KEY_FILE = "/run/secrets/gaia_service_key"

# Read-only routes anyone on the network may GET (health probes, status polls).
PUBLIC_GET_PATHS = frozenset({"/health", "/status", "/model/info", "/stats/speed", "/v1/models"})

DEFAULT_ROOTS = {
    "model": "/models",
    "adapter": "/models",
    "cache": "/shared/kvcache:/shared/kv_states",
}

_LOG_EVERY_S = 300.0


def _mode(value) -> str:
    return "enforce" if str(value or "log").strip().lower() == "enforce" else "log"


def auth_mode() -> str:
    return _mode(os.environ.get("ENGINE_AUTH_MODE", "log"))


def path_mode() -> str:
    return _mode(os.environ.get("ENGINE_PATH_MODE", "log"))


# ── Key ─────────────────────────────────────────────────────────────────

_key_lock = threading.Lock()
_key_cache: Dict[str, object] = {"key": None, "checked": 0.0, "file": None}


def load_key() -> Optional[bytes]:
    """The shared key, or None when its file is missing or empty. A missing
    key is looked for again at most once a minute."""
    path = os.environ.get("GAIA_SERVICE_KEY_FILE", DEFAULT_KEY_FILE) or DEFAULT_KEY_FILE
    with _key_lock:
        if _key_cache["file"] == path:
            if _key_cache["key"] is not None:
                return _key_cache["key"]  # type: ignore[return-value]
            if time.monotonic() - float(_key_cache["checked"]) < 60:
                return None
        key = None
        try:
            with open(path, "rb") as f:
                key = f.read().strip() or None
        except OSError:
            key = None
        _key_cache.update(key=key, checked=time.monotonic(), file=path)
        return key


def _reset_key_cache() -> None:
    with _key_lock:
        _key_cache.update(key=None, checked=0.0, file=None)


# ── Signing ─────────────────────────────────────────────────────────────

def compute_signature(key: bytes, timestamp: str, method: str, path: str) -> str:
    return hmac.new(key, f"{timestamp}:{method}:{path}".encode(), hashlib.sha256).hexdigest()


def auth_headers(method: str, path: str, key: Optional[bytes] = None,
                 now: Optional[float] = None) -> Dict[str, str]:
    """``{X-GAIA-Auth: ...}`` for a request this process makes, or {} without
    a key. `path` is the URL path, without the query."""
    key = key if key is not None else load_key()
    if not key:
        return {}
    ts = str(int(now if now is not None else time.time()))
    return {AUTH_HEADER: f"{ts}:{compute_signature(key, ts, method.upper(), _route(path))}"}


def verify(header: str, method: str, path: str, key: Optional[bytes],
           now: Optional[float] = None) -> Tuple[bool, str]:
    """(ok, reason) for one X-GAIA-Auth value."""
    if not key:
        return False, "no service key configured"
    if not header:
        return False, "unsigned"
    ts, sep, sig = header.partition(":")
    if not sep:
        return False, "malformed signature"
    try:
        drift = abs(int(now if now is not None else time.time()) - int(ts))
    except ValueError:
        return False, "malformed signature"
    if drift > TIMESTAMP_TOLERANCE_S:
        return False, f"stale signature ({drift}s)"
    if not hmac.compare_digest(sig, compute_signature(key, ts, method.upper(), _route(path))):
        return False, "wrong signature"
    return True, "signed"


def _route(raw_path: str) -> str:
    return urlparse(raw_path or "").path or "/"


def _header(headers: Mapping[str, str], name: str) -> str:
    if headers is None:
        return ""
    v = headers.get(name)
    if v is None:
        v = headers.get(name.lower())
    if v is None:
        for k, val in getattr(headers, "items", lambda: [])():
            if k.lower() == name.lower():
                return val or ""
    return v or ""


# ── Rate-limited log ────────────────────────────────────────────────────

_seen: Dict[tuple, float] = {}
_seen_lock = threading.Lock()


def _log_once(key: tuple, msg: str, *args) -> None:
    now = time.monotonic()
    with _seen_lock:
        last = _seen.get(key)
        if last is not None and now - last < _LOG_EVERY_S:
            return
        _seen[key] = now
        if len(_seen) > 4096:
            _seen.clear()
    logger.warning(msg, *args)


# ── Request check ───────────────────────────────────────────────────────

def check_request(method: str, raw_path: str, headers: Mapping[str, str],
                  peer: str = "?") -> Tuple[bool, str]:
    """Whether to serve this request: (serve, reason). In log mode every
    request is served; the ones enforce would refuse are logged."""
    route = _route(raw_path)
    method = (method or "GET").upper()
    if method == "GET" and route in PUBLIC_GET_PATHS:
        return True, "public"
    ok, reason = verify(_header(headers, AUTH_HEADER), method, route, load_key())
    if ok:
        return True, reason
    mode = auth_mode()
    if mode == "enforce":
        _log_once(("auth-refused", method, route, peer, reason),
                  "harden-log: refused %s %s from %s (%s)", method, route, peer, reason)
        return False, reason
    _log_once(("auth", method, route, peer, reason),
              "harden-log: would refuse %s %s from %s (%s; ENGINE_AUTH_MODE=log)",
              method, route, peer, reason)
    return True, reason


# ── Paths ───────────────────────────────────────────────────────────────

def roots(kind: str) -> Tuple[str, ...]:
    if kind == "model":
        raw = os.environ.get("ENGINE_MODEL_ROOTS", DEFAULT_ROOTS["model"])
    elif kind == "adapter":
        raw = os.environ.get("ENGINE_ADAPTER_ROOTS", DEFAULT_ROOTS["adapter"])
    else:
        raw = os.environ.get("ENGINE_CACHE_ROOTS", DEFAULT_ROOTS["cache"])
    raw = raw or DEFAULT_ROOTS.get(kind, "")
    return tuple(os.path.realpath(r) for r in raw.split(":") if r.strip())


def _under(path: str, allowed: Iterable[str]) -> bool:
    real = os.path.realpath(path)
    for root in allowed:
        if real == root or real.startswith(root.rstrip("/") + "/"):
            return True
    return False


def path_allowed(kind: str, path: str) -> bool:
    """Whether `path` (symlinks followed) is under one of `kind`'s roots."""
    if not path or "\x00" in str(path):
        return False
    return _under(str(path), roots(kind))


def check_path(kind: str, path: str, route: str = "", peer: str = "?") -> Tuple[bool, str]:
    """Whether a request may use `path`: (serve, message). In log mode a path
    outside the roots is served and logged."""
    if path_allowed(kind, path):
        return True, ""
    msg = f"{kind} path outside {':'.join(roots(kind))}"
    if path_mode() == "enforce":
        _log_once(("path-refused", kind, str(path), peer),
                  "harden-log: refused %s %s path %r from %s", route, kind, path, peer)
        return False, msg
    _log_once(("path", kind, str(path), peer),
              "harden-log: would refuse %s %s path %r from %s (outside %s; ENGINE_PATH_MODE=log)",
              route, kind, path, peer, ":".join(roots(kind)))
    return True, ""


def allow_remote_code(model_path: str) -> bool:
    """trust_remote_code for a model directory: only under the model roots."""
    ok = bool(model_path) and path_allowed("model", model_path)
    if not ok and model_path:
        _log_once(("remote-code", str(model_path)),
                  "harden-log: loading %r without its remote code (outside %s)",
                  model_path, ":".join(roots("model")))
    return ok
