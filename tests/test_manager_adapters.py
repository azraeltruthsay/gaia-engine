"""Adapter selection survives a backend swap, and gaia_cpp's /adapter/set acts.

Clients cache "already loaded" and send only /adapter/set afterwards. When a
gear shift swapped Core's backend, the new one never got the adapter; and on
gaia_cpp /adapter/set answered ok without loading or clearing anything.
"""

import json
import threading

from gaia_engine.manager import EngineManager


class FakeCpp:
    def __init__(self):
        self._lora_path = None
        self.loads = []

    def load_adapter(self, path, scale=1.0):
        self.loads.append(path)
        self._lora_path = path
        return True

    def unload_adapter(self):
        self._lora_path = None

    def health(self):
        return {"lora_active": int(bool(self._lora_path))}


def _mgr(tmp_path):
    adir = tmp_path / "core_thinking_v1"
    adir.mkdir()
    (adir / "adapter.gguf").write_bytes(b"gguf")
    m = EngineManager.__new__(EngineManager)
    m._op_lock = threading.RLock()
    m._loading = None
    m._adapter_paths = {}
    m._adapter_scales = {}
    m._lock = threading.Lock()
    return m, str(adir)


def _post(m, cpp, path, body):
    status, _, out = m._proxy_cpp("POST", path, json.dumps(body).encode(), cpp)
    return status, json.loads(out)


def test_set_loads_a_remembered_adapter_and_none_clears_it(tmp_path):
    m, adir = _mgr(tmp_path)
    m._remember_adapter(json.dumps({"name": "core_thinking_v1", "path": adir}).encode())
    cpp = FakeCpp()
    status, out = _post(m, cpp, "/adapter/set", {"name": "core_thinking_v1"})
    assert status == 200 and out["active"] == "core_thinking_v1"
    assert cpp._lora_path.endswith("adapter.gguf")
    _post(m, cpp, "/adapter/set", {"name": "core_thinking_v1"})
    assert len(cpp.loads) == 1          # already active: no reload
    status, out = _post(m, cpp, "/adapter/set", {"name": None})
    assert status == 200 and cpp._lora_path is None


def test_set_unknown_adapter_is_an_error_not_a_silent_ok(tmp_path):
    m, _ = _mgr(tmp_path)
    status, out = _post(m, FakeCpp(), "/adapter/set", {"name": "never_loaded"})
    assert status == 404 and out["ok"] is False


def test_load_registers_and_set_switches_one_at_a_time(tmp_path):
    """995m.3: load no longer switches (a client loading for its own request
    left it on for everyone); set replaces instead of stacking."""
    m, adir = _mgr(tmp_path)
    other = tmp_path / "other" / "adapter.gguf"
    other.parent.mkdir()
    other.write_bytes(b"gguf")
    cpp = FakeCpp()
    assert _post(m, cpp, "/adapter/load", {"name": "core_thinking_v1", "path": adir})[1]["ok"]
    assert _post(m, cpp, "/adapter/load", {"adapter_path": str(other)})[1]["ok"]
    assert cpp._lora_path is None and cpp.loads == []
    _post(m, cpp, "/adapter/set", {"name": "core_thinking_v1"})
    _post(m, cpp, "/adapter/set", {"name": "other"})        # named from its directory
    assert cpp._lora_path == str(other) and len(cpp.loads) == 2
    assert not _post(m, cpp, "/adapter/load", {"adapter_path": str(tmp_path / "missing.gguf")})[1]["ok"]


def test_worker_set_loads_adapter_it_lacks(tmp_path):
    m, adir = _mgr(tmp_path)
    m._adapter_paths["core_thinking_v1"] = adir
    calls = []
    answers = iter([{"ok": False, "error": "adapter 'core_thinking_v1' not loaded"}, {"ok": True}, {"ok": True}])

    def fake_proxy(method, path, headers, body=b"", direct=False):
        calls.append((path, direct))
        return 200, {}, json.dumps(next(answers)).encode()
    m.proxy_to_worker = fake_proxy
    status, _, out = m._set_adapter_on_worker({}, json.dumps({"name": "core_thinking_v1"}).encode())
    assert [c[0] for c in calls] == ["/adapter/set", "/adapter/load", "/adapter/set"]
    assert all(direct for _, direct in calls) and json.loads(out)["ok"]


def test_cpp_health_identifies_the_gaia_engine(tmp_path):
    m, _ = _mgr(tmp_path)
    m._draining, m._active_inference_count = False, 0
    cpp = FakeCpp()
    cpp.health = lambda: {"has_gpu": False}
    status, _, out = m._proxy_cpp("GET", "/health", b"", cpp)
    assert json.loads(out)["engine"] == "gaia"


def test_manager_health_identifies_the_gaia_engine_on_cpp(tmp_path):
    import threading
    m, _ = _mgr(tmp_path)
    m._lock, m._draining, m._active_inference_count = threading.Lock(), False, 0
    m.backend, m.model_path, m.device = "cpp", "/models/core.gguf", "cpu"
    cpp = FakeCpp()
    cpp.health = lambda: {"has_gpu": False}
    m._cpp_backend = cpp
    assert m._build_health_response()["engine"].startswith("gaia")


def test_status_names_the_active_adapter(tmp_path):
    """995m.2: practice checks /adapter/status after each answer; gaia_cpp lacked it."""
    m, adir = _mgr(tmp_path)
    m._remember_adapter(json.dumps({"name": "core_thinking_v1", "path": adir}).encode())
    cpp = FakeCpp()
    status, out = _post(m, cpp, "/adapter/status", {})
    assert status == 200 and out["active"] is None
    _post(m, cpp, "/adapter/set", {"name": "core_thinking_v1"})
    status, out = m._proxy_cpp("GET", "/adapter/status", b"", cpp)[0], json.loads(m._proxy_cpp("GET", "/adapter/status", b"", cpp)[2])
    assert status == 200 and out["active"] == "core_thinking_v1"


# ── 995m.3: a request names its adapter; others on another one wait ──────
class GenCpp(FakeCpp):
    """Answers with the adapter it generated on; `hold` keeps it running."""
    def __init__(self):
        super().__init__()
        self.hold = threading.Event()
        self.hold.set()
        self.started = threading.Event()

    def generate_json(self, messages, *a, **k):
        self.started.set()
        on = self._lora_path
        self.hold.wait(5)
        assert self._lora_path == on, "the adapter changed under a running request"
        return {"choices": [{"message": {"content": str(on)}}]}


def _chat(m, cpp, **extra):
    status, out = _post(m, cpp, "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], **extra})
    return status, (out["choices"][0]["message"]["content"] if status == 200 else out)


def test_a_request_runs_on_the_adapter_it_names(tmp_path):
    m, adir = _mgr(tmp_path)
    m._remember_adapter(json.dumps({"name": "core_thinking_v1", "path": adir}).encode())
    cpp = GenCpp()
    assert _chat(m, cpp, adapter="core_thinking_v1")[1].endswith("adapter.gguf")
    assert _chat(m, cpp, adapter=None)[1] == "None"            # the base model
    assert _chat(m, cpp)[1] == "None"                          # names none: whatever is set
    status, out = _chat(m, cpp, adapter="never_loaded")
    assert status == 404 and "never_loaded" in out["error"]


def test_a_switch_waits_for_the_request_running_on_the_old_adapter(tmp_path):
    m, adir = _mgr(tmp_path)
    m._remember_adapter(json.dumps({"name": "core_thinking_v1", "path": adir}).encode())
    cpp = GenCpp()
    cpp.hold.clear()
    got = {}
    t = threading.Thread(target=lambda: got.update(r=_chat(m, cpp, adapter="core_thinking_v1")))
    t.start()
    cpp.started.wait(5)
    s = threading.Thread(target=lambda: got.update(s=_post(m, cpp, "/adapter/set", {"name": None})))
    s.start()
    s.join(0.3)
    assert s.is_alive(), "/adapter/set didn't wait for the running request"
    cpp.hold.set()
    t.join(5); s.join(5)
    assert got["r"][1].endswith("adapter.gguf")                # answered on its own adapter
    assert got["s"][0] == 200 and cpp._lora_path is None


def test_the_torch_worker_gets_the_named_adapter_set_before_the_request(tmp_path):
    m, _ = _mgr(tmp_path)
    sets = []
    m._set_adapter_on_worker = lambda headers, body: sets.append(json.loads(body)["name"])
    m._worker_adapter_for(json.dumps({"messages": [], "adapter": "core_thinking_v1"}).encode())
    m._worker_adapter_for(json.dumps({"messages": [], "adapter": None}).encode())
    m._worker_adapter_for(json.dumps({"messages": []}).encode())       # names none: left alone
    m._worker_adapter_for(b"not json")
    assert sets == ["core_thinking_v1", None]
