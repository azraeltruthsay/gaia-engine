"""service_guard: signed requests to the engine's HTTP routes, the roots that
paths in requests must sit under, and the log/enforce switches for both."""

import http.client
import json
import logging
import threading
from http.server import HTTPServer

import pytest

from gaia_engine import service_guard as guard

KEY = b"made-up-test-key"
# Shared with the services' own signing helper: HMAC-SHA256 over
# "<ts>:<METHOD>:<path>" with this key gives this hex.
VECTOR = ("1700000000", "POST", "/model/swap",
          "5a8e3a4077a20d9591cfde531990b86023b8875efeccd9e57a2fcde8abdbc55f")


@pytest.fixture
def keyfile(tmp_path, monkeypatch):
    p = tmp_path / "service_key"
    p.write_bytes(KEY + b"\n")
    monkeypatch.setenv("GAIA_SERVICE_KEY_FILE", str(p))
    guard._reset_key_cache()
    guard._seen.clear()
    yield p
    guard._reset_key_cache()


@pytest.fixture
def nokey(tmp_path, monkeypatch):
    monkeypatch.setenv("GAIA_SERVICE_KEY_FILE", str(tmp_path / "absent"))
    guard._reset_key_cache()
    guard._seen.clear()
    yield
    guard._reset_key_cache()


# ── Signature format ────────────────────────────────────────────────────

def test_signature_matches_the_shared_vector():
    ts, method, path, hexdigest = VECTOR
    assert guard.compute_signature(KEY, ts, method, path) == hexdigest
    h = guard.auth_headers(method, path, key=KEY, now=int(ts))
    assert h == {"X-GAIA-Auth": f"{ts}:{hexdigest}"}


def test_verify_accepts_fresh_and_ignores_the_query():
    ts, method, path, hexdigest = VECTOR
    ok, _ = guard.verify(f"{ts}:{hexdigest}", method, path + "?x=1", KEY, now=int(ts) + 5)
    assert ok


@pytest.mark.parametrize("header,now,reason", [
    ("", 1700000000, "unsigned"),
    ("garbage", 1700000000, "malformed"),
    ("1700000000:" + "0" * 64, 1700000000, "wrong"),
    ("1700000000:" + VECTOR[3], 1700000100, "stale"),
])
def test_verify_refuses(header, now, reason):
    ok, why = guard.verify(header, "POST", "/model/swap", KEY, now=now)
    assert not ok and reason in why


def test_verify_without_a_key_refuses():
    ok, why = guard.verify("1:2", "POST", "/x", None)
    assert not ok and "no service key" in why


def test_signature_binds_method_and_path():
    ts, _, _, hexdigest = VECTOR
    assert not guard.verify(f"{ts}:{hexdigest}", "GET", "/model/swap", KEY, now=int(ts))[0]
    assert not guard.verify(f"{ts}:{hexdigest}", "POST", "/model/load", KEY, now=int(ts))[0]


# ── Modes ───────────────────────────────────────────────────────────────

def test_log_mode_serves_unsigned_and_logs(keyfile, monkeypatch, caplog):
    monkeypatch.delenv("ENGINE_AUTH_MODE", raising=False)
    with caplog.at_level(logging.WARNING, logger="GAIA.Engine.Guard"):
        ok, _ = guard.check_request("POST", "/adapter/load", {}, "10.0.0.9")
    assert ok
    line = [r.getMessage() for r in caplog.records if "harden-log:" in r.getMessage()]
    assert line and "/adapter/load" in line[0] and "10.0.0.9" in line[0]


def test_log_lines_are_rate_limited(keyfile, monkeypatch, caplog):
    monkeypatch.delenv("ENGINE_AUTH_MODE", raising=False)
    with caplog.at_level(logging.WARNING, logger="GAIA.Engine.Guard"):
        for _ in range(5):
            guard.check_request("POST", "/cache/save", {}, "10.0.0.9")
    assert sum("harden-log:" in r.getMessage() for r in caplog.records) == 1


def test_enforce_refuses_unsigned_and_serves_signed(keyfile, monkeypatch):
    monkeypatch.setenv("ENGINE_AUTH_MODE", "enforce")
    assert guard.check_request("POST", "/model/unload", {}, "p")[0] is False
    signed = guard.auth_headers("POST", "/model/unload")
    assert guard.check_request("POST", "/model/unload", signed, "p")[0] is True
    lower = {k.lower(): v for k, v in signed.items()}
    assert guard.check_request("POST", "/model/unload", lower, "p")[0] is True


def test_enforce_keeps_health_open(keyfile, monkeypatch):
    monkeypatch.setenv("ENGINE_AUTH_MODE", "enforce")
    assert guard.check_request("GET", "/health", {}, "p")[0] is True
    assert guard.check_request("POST", "/health", {}, "p")[0] is False
    assert guard.check_request("GET", "/cache/export_context", {}, "p")[0] is False


def test_enforce_without_a_key_refuses(nokey, monkeypatch):
    monkeypatch.setenv("ENGINE_AUTH_MODE", "enforce")
    assert guard.check_request("POST", "/v1/chat/completions", {}, "p")[0] is False
    assert guard.auth_headers("POST", "/x") == {}


def test_unknown_mode_value_means_log(monkeypatch):
    monkeypatch.setenv("ENGINE_AUTH_MODE", "strict")
    assert guard.auth_mode() == "log"


# ── Paths ───────────────────────────────────────────────────────────────

@pytest.fixture
def roots(tmp_path, monkeypatch):
    models = tmp_path / "models"
    (models / "lora_adapters" / "a1").mkdir(parents=True)
    cache = tmp_path / "kv"
    cache.mkdir()
    other = tmp_path / "elsewhere"
    other.mkdir()
    monkeypatch.setenv("ENGINE_MODEL_ROOTS", str(models))
    monkeypatch.setenv("ENGINE_ADAPTER_ROOTS", str(models))
    monkeypatch.setenv("ENGINE_CACHE_ROOTS", f"{cache}:{tmp_path / 'kv2'}")
    guard._seen.clear()
    return models, cache, other


def test_paths_under_roots(roots):
    models, cache, other = roots
    assert guard.path_allowed("adapter", str(models / "lora_adapters" / "a1"))
    assert guard.path_allowed("cache", str(cache / "new_state.pt"))
    assert guard.path_allowed("cache", str(cache.parent / "kv2" / "x.pt"))
    assert not guard.path_allowed("model", str(other))
    assert not guard.path_allowed("model", str(models) + "_sibling")
    assert not guard.path_allowed("model", str(models / ".." / "elsewhere"))
    assert not guard.path_allowed("model", "")


def test_symlink_out_of_a_root_is_outside(roots):
    models, _, other = roots
    (models / "link").symlink_to(other)
    assert not guard.path_allowed("model", str(models / "link"))
    (models / "inner").symlink_to(models / "lora_adapters")
    assert guard.path_allowed("model", str(models / "inner"))


def test_check_path_modes(roots, monkeypatch, caplog):
    _, _, other = roots
    monkeypatch.delenv("ENGINE_PATH_MODE", raising=False)
    with caplog.at_level(logging.WARNING, logger="GAIA.Engine.Guard"):
        assert guard.check_path("adapter", str(other), "/adapter/load", "p")[0] is True
    assert any("harden-log: would refuse" in r.getMessage() for r in caplog.records)
    monkeypatch.setenv("ENGINE_PATH_MODE", "enforce")
    ok, msg = guard.check_path("adapter", str(other), "/adapter/load", "p")
    assert not ok and "outside" in msg


def test_remote_code_only_under_model_roots(roots):
    models, _, other = roots
    assert guard.allow_remote_code(str(models / "lora_adapters"))
    assert not guard.allow_remote_code(str(other))
    assert not guard.allow_remote_code("")


def test_default_roots(monkeypatch):
    for k in ("ENGINE_MODEL_ROOTS", "ENGINE_ADAPTER_ROOTS", "ENGINE_CACHE_ROOTS"):
        monkeypatch.delenv(k, raising=False)
    assert guard.path_allowed("model", "/models/prime-gpu.gguf")
    assert guard.path_allowed("adapter", "/models/lora_adapters/tier1_global/x")
    assert guard.path_allowed("cache", "/shared/kvcache/prefix_state.pt")
    assert not guard.path_allowed("cache", "/shared/other/prefix_state.pt")
    assert not guard.path_allowed("adapter", "/shared/adapters/x")


# ── Managed server over HTTP ────────────────────────────────────────────

class FakeManager:
    def __init__(self):
        self.calls = []
        self._lock = threading.Lock()
        self._cpp_backend = None

    def health_response(self):
        return {"status": "ok"}

    def swap_worker(self, path, *a):
        self.calls.append(("swap", path))
        return {"ok": True}

    def start_worker(self, path, *a):
        self.calls.append(("load", path))
        return {"ok": True}

    def stop_worker_drained(self):
        self.calls.append(("unload",))
        return {"ok": True}

    def proxy_to_worker(self, method, path, headers, body=b""):
        self.calls.append(("proxy", path, body))
        return 200, {"Content-Type": "application/json"}, b'{"ok": true}'


def _serve(handler_cls):
    srv = HTTPServer(("127.0.0.1", 0), handler_cls)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv


def _post(port, path, body, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    data = json.dumps(body).encode()
    c.request("POST", path, body=data, headers={"Content-Type": "application/json", **(headers or {})})
    r = c.getresponse()
    out = r.status, r.read()
    c.close()
    return out


def _get(port, path):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("GET", path)
    r = c.getresponse()
    out = r.status, r.read()
    c.close()
    return out


@pytest.fixture
def managed(keyfile, roots, monkeypatch):
    from gaia_engine.manager import ManagedEngineHandler
    mgr = FakeManager()
    cls = type("H", (ManagedEngineHandler,), {"manager": mgr})
    srv = _serve(cls)
    yield mgr, srv.server_address[1], roots
    srv.shutdown()
    srv.server_close()


def test_managed_enforce(managed, monkeypatch):
    mgr, port, (models, _, other) = managed
    monkeypatch.setenv("ENGINE_AUTH_MODE", "enforce")
    assert _get(port, "/health")[0] == 200
    assert _post(port, "/model/swap", {"model": str(models)})[0] == 401
    assert _post(port, "/model/unload", {})[0] == 401
    assert mgr.calls == []
    signed = guard.auth_headers("POST", "/model/swap")
    assert _post(port, "/model/swap", {"model": str(models)}, signed)[0] == 200
    assert mgr.calls == [("swap", str(models))]


def test_managed_log_mode_serves_unsigned(managed, monkeypatch):
    mgr, port, (models, _, _) = managed
    monkeypatch.setenv("ENGINE_AUTH_MODE", "log")
    assert _post(port, "/model/unload", {})[0] == 200
    assert mgr.calls == [("unload",)]


def test_managed_paths_enforced(managed, monkeypatch):
    mgr, port, (models, _, other) = managed
    monkeypatch.setenv("ENGINE_PATH_MODE", "enforce")
    h = lambda p: guard.auth_headers("POST", p)  # noqa: E731
    assert _post(port, "/model/load", {"model": str(other)}, h("/model/load"))[0] == 403
    assert _post(port, "/model/swap", {"model": str(other)}, h("/model/swap"))[0] == 403
    assert _post(port, "/adapter/load", {"name": "x", "path": str(other)}, h("/adapter/load"))[0] == 403
    assert _post(port, "/adapter/load", {"adapter_path": str(other / "a.gguf")}, h("/adapter/load"))[0] == 403
    assert mgr.calls == []
    ok = str(models / "lora_adapters" / "a1")
    assert _post(port, "/adapter/load", {"name": "a1", "path": ok}, h("/adapter/load"))[0] == 200
    assert mgr.calls[0][:2] == ("proxy", "/adapter/load")


def test_managed_paths_logged_in_log_mode(managed, monkeypatch):
    mgr, port, (_, _, other) = managed
    monkeypatch.delenv("ENGINE_PATH_MODE", raising=False)
    assert _post(port, "/model/swap", {"model": str(other)})[0] == 200
    assert mgr.calls == [("swap", str(other))]


def test_proxy_forwards_with_its_own_signature(keyfile, monkeypatch):
    """The manager checks the caller, then signs what it sends the worker."""
    from http.server import BaseHTTPRequestHandler
    from gaia_engine.manager import EngineManager
    seen = {}

    class Worker(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            seen["auth"] = self.headers.get("X-GAIA-Auth")
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            body = b"{}"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = _serve(Worker)
    try:
        m = EngineManager.__new__(EngineManager)
        m._lock = threading.Lock()
        m._cpp_backend = None
        m.worker_port = srv.server_address[1]
        m.worker_process = None
        status, _, _ = m.proxy_to_worker("POST", "/cache/export_context",
                                         {"X-GAIA-Auth": "1:stale"}, b"{}")
        assert status == 200
        assert guard.verify(seen["auth"], "POST", "/cache/export_context", KEY)[0]
    finally:
        srv.shutdown()
        srv.server_close()


# ── Worker server over HTTP ─────────────────────────────────────────────

class _FakePrefix:
    def __init__(self):
        self.loaded = []
        self._cached_len = 0
        self.segments = {"identity": "x"}

    def load_state(self, p):
        self.loaded.append(p)
        return True

    def save_state(self, p):
        self.loaded.append(p)
        return True


class _FakeEngine:
    def __init__(self):
        self.prefix_cache = _FakePrefix()
        self.adapters = []

    def load_adapter(self, name, path):
        self.adapters.append(path)
        return {"ok": True}


@pytest.fixture
def worker(keyfile, roots, monkeypatch):
    core = pytest.importorskip("gaia_engine.core")
    eng = _FakeEngine()
    monkeypatch.setattr(core, "_engine", eng)
    srv = _serve(core.EngineHandler)
    yield eng, srv.server_address[1], roots
    srv.shutdown()
    srv.server_close()


def test_worker_auth_and_paths(worker, monkeypatch):
    eng, port, (models, cache, other) = worker
    monkeypatch.setenv("ENGINE_AUTH_MODE", "enforce")
    monkeypatch.setenv("ENGINE_PATH_MODE", "enforce")
    assert _post(port, "/cache/export_context", {})[0] == 401
    h = lambda p: guard.auth_headers("POST", p)  # noqa: E731
    assert _post(port, "/cache/load", {"path": str(other / "s.pt")}, h("/cache/load"))[0] == 403
    assert _post(port, "/adapter/load", {"name": "x", "path": str(other)}, h("/adapter/load"))[0] == 403
    assert eng.prefix_cache.loaded == [] and eng.adapters == []
    assert _post(port, "/cache/load", {"path": str(cache / "s.pt")}, h("/cache/load"))[0] == 200
    assert eng.prefix_cache.loaded == [str(cache / "s.pt")]
    status, body = _post(port, "/cache/export_context", {}, h("/cache/export_context"))
    assert status == 200 and json.loads(body)["segments"] == {"identity": "x"}
