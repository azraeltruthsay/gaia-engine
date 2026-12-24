"""yj81.1: stop a generation without unloading the model (runaways, a gear
shift releasing a busy copy). The extension's abort_generation() ends every
generation in flight; this checks the Python side that drives it."""
import threading
import time

import pytest

backend = pytest.importorskip("gaia_engine.cpp.backend")
from gaia_engine.manager import EngineManager  # noqa: E402


class FakeNative:
    """Stands in for the extension: a generation runs until aborted."""

    def __init__(self):
        self.running = False
        self.aborts = 0

    def generating(self):
        return self.running

    def abort_generation(self):
        if not self.running:
            return False
        self.aborts += 1
        self.running = False
        return True

    def save_state(self, path):
        open(path, "wb").close()
        return 0

    def kv_stats(self):
        return {}


def _adapter(native, model_path=""):
    a = object.__new__(backend.GaiaCppBackendAdapter)
    a._backend = native
    a._request_lock = threading.Lock()
    a._inflight_lock = threading.Lock()
    a._inflight = 0
    a._kv_control = True
    a._kv_last = {}
    a._last_prompt = ""
    a._context_prompt = ""
    a.model_path = model_path
    return a


def _manager(a):
    m = EngineManager.__new__(EngineManager)
    m._lock = threading.Lock()
    m._cpp_backend = a
    m.model_path = a.model_path
    m.worker_process = None
    m.worker_port = None
    m.device = "cpu"
    m.backend = "cpp"
    return m


def test_abort_stops_a_running_generation_and_says_so():
    n = FakeNative()
    a = _adapter(n)
    assert a.abort() is False          # nothing running: nothing stopped
    n.running = True
    assert a.generating() and a.abort() and not a.generating()


def test_manager_route_aborts_without_unloading():
    n = FakeNative()
    n.running = True
    m = _manager(_adapter(n))
    out = m.abort_inference()
    assert out == {"ok": True, "aborted": True, "message": "generation aborted"}
    assert m._cpp_backend is not None
    assert m.abort_inference()["aborted"] is False


def test_abort_needs_gaia_cpp():
    m = _manager(_adapter(FakeNative()))
    m._cpp_backend = None
    assert m.abort_inference()["ok"] is False


def test_release_aborts_then_saves(tmp_path, monkeypatch):
    monkeypatch.setenv("GAIA_CPP_CONTINUITY_DIR", str(tmp_path / "c"))
    model = tmp_path / "m.gguf"
    model.write_bytes(b"m")
    n = FakeNative()
    n.running = True
    t0 = time.time()
    out = _manager(_adapter(n, str(model))).stop_worker()
    assert out["ok"] and n.aborts == 1 and time.time() - t0 < 2


def test_runaway_limit_is_off_by_default(monkeypatch):
    monkeypatch.delenv("GAIA_CPP_MAX_GENERATION_S", raising=False)
    n = FakeNative()
    a = _adapter(n)
    n.running = True
    with a._generation():
        time.sleep(0.1)
    assert n.aborts == 0


def test_runaway_limit_aborts(monkeypatch):
    monkeypatch.setenv("GAIA_CPP_MAX_GENERATION_S", "0.1")
    n = FakeNative()
    a = _adapter(n)
    n.running = True
    with a._generation():
        time.sleep(0.4)
    assert n.aborts == 1


def test_an_aborted_reply_says_so():
    from types import SimpleNamespace
    assert backend._finish_reason(SimpleNamespace(aborted=True)) == "abort"
    assert backend._finish_reason(SimpleNamespace(aborted=False)) == "stop"
    assert backend._finish_reason(object()) == "stop"   # an extension built before abort


class TaggedNative(FakeNative):
    def __init__(self):
        super().__init__()
        self.bound, self.seen, self.stopped = [], [], []

    def bind_request(self, tag):
        self.bound.append(tag)

    def generate(self, *args):
        self.seen.append(self.bound[-1] if self.bound else "")
        return "ok"

    def abort_request(self, tag):
        self.stopped.append(tag)
        return 1 if tag == "discord_dm_1" else 0


def test_a_generation_is_bound_to_its_session():
    n = TaggedNative()

    class A:
        _backend = n

        @backend._session_tagged
        def generate_json(self, messages, session_id=""):
            return backend._native_call(self._backend.generate, "p")

    assert A().generate_json([], session_id="discord_dm_1") == "ok"
    assert n.seen == ["discord_dm_1"] and n.bound[-1] == ""   # cleared after
    A().generate_json([])                                      # no session: nothing bound
    assert n.seen == ["discord_dm_1", ""] and len(n.bound) == 2   # and no new bind


def test_abort_by_session_stops_only_that_one():
    n = TaggedNative()
    a = _adapter(n)
    assert a.abort("discord_dm_1") is True
    assert a.abort("discord_dm_2") is False
    assert n.stopped == ["discord_dm_1", "discord_dm_2"] and n.aborts == 0


def test_manager_route_passes_the_session():
    n = TaggedNative()
    m = _manager(_adapter(n))
    assert m.abort_inference("discord_dm_1")["aborted"] is True
    assert n.stopped == ["discord_dm_1"]
