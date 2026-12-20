"""flor: a stalled stream is visible in /health, new requests are refused at
once while it lasts, and a caller hanging up ends the worker's generation
quietly, with the engine lock released."""
import threading

import gaia_engine.core as core
import gaia_engine.manager as mgr
from gaia_engine.manager import EngineManager


def _manager() -> EngineManager:
    return EngineManager(port=9999)


def test_no_streams_no_stall():
    m = _manager()
    assert m.stall_state() is None
    assert m.stall_refusal() is None


def test_first_token_gets_the_longer_allowance():
    m = _manager()
    sid = m.stream_begin()
    t0 = m._streams[sid]["since"]
    assert not m.stall_state(now=t0 + mgr.STREAM_TOKEN_STALL_S + 1)["stalled"]
    st = m.stall_state(now=t0 + mgr.STREAM_FIRST_TOKEN_STALL_S + 1)
    assert st["stalled"] and st["chunks"] == 0


def test_no_next_token_stalls_after_the_shorter_allowance():
    m = _manager()
    sid = m.stream_begin()
    m.stream_progress(sid)
    last = m._streams[sid]["last"]
    assert not m.stall_state(now=last + mgr.STREAM_TOKEN_STALL_S - 1)["stalled"]
    assert m.stall_state(now=last + mgr.STREAM_TOKEN_STALL_S + 1)["stalled"]


def test_ended_stream_is_forgotten():
    m = _manager()
    sid = m.stream_begin()
    m.stream_end(sid)
    assert m.stall_state() is None


def test_stalled_engine_refuses_new_requests_at_once(monkeypatch):
    m = _manager()
    sid = m.stream_begin()
    m._streams[sid]["last"] -= mgr.STREAM_FIRST_TOKEN_STALL_S + 5
    status, body = m.stall_refusal()
    assert status == 503 and body["error_code"] == "GAIA-ENGINE-STALLED"
    # The proxy answers without waiting on the inference queue.
    m.worker_port = 1
    m._inference_semaphore = threading.Semaphore(0)
    code, _, payload = m.proxy_to_worker("POST", "/v1/chat/completions", {}, b"{}")
    assert code == 503 and b"engine stalled" in payload


def test_health_shows_the_stream_while_in_flight():
    m = _manager()

    class _Alive:
        pid = 42

        def poll(self):
            return None

    m.worker_process, m.worker_port, m.device = _Alive(), 1, "cpu"
    m._active_inference_count = 1
    sid = m.stream_begin()
    m.stream_progress(sid)
    data = m.health_response()
    assert data["stream"]["chunks"] == 1 and data["stream"]["stalled"] is False


class _Gone:
    def write(self, b):
        raise BrokenPipeError(32, "Broken pipe")

    def flush(self):
        pass


def test_caller_hanging_up_stops_generation_and_frees_the_lock(monkeypatch, caplog):
    lock, steps = threading.Lock(), []

    class _Engine:
        device = "cpu"
        def generate_stream(self, *a, **k):
            with lock:
                for i in range(100):
                    steps.append(i)
                    yield {"choices": [{"delta": {"content": "x"}}]}

    monkeypatch.setattr(core, "_engine", _Engine())
    h = core.EngineHandler.__new__(core.EngineHandler)
    h.path, h.command, h.request_version = "/v1/chat/completions", "POST", "HTTP/1.1"
    h._body = lambda: {"stream": True, "messages": []}
    h.send_response = lambda s: None
    h.send_header = lambda k, v: None
    h.end_headers = lambda: None
    h.wfile = _Gone()
    with caplog.at_level("INFO"):
        h.do_POST()
    assert steps == [0]
    assert lock.acquire(blocking=False)
    assert "Caller hung up" in caplog.text and "Generation failed" not in caplog.text


class _Stuck:
    """A caller that stopped reading: the write blocks until released."""

    def __init__(self):
        self.go = threading.Event()

    def write(self, b):
        self.go.wait(5)

    def flush(self):
        pass


def test_a_caller_not_reading_is_not_an_engine_stall(caplog):
    m = _manager()
    sid, waiting = m.stream_begin(), m.stream_begin()       # one blocked on its caller, one on the engine
    out = _Stuck()
    t = threading.Thread(target=m.stream_write, args=(sid, out, b"data: x\n\n"))
    t.start()
    for _ in range(100):
        if m._streams[sid].get("writing"):
            break
        threading.Event().wait(0.01)
    m.stream_progress(waiting)
    later = m._streams[sid]["writing"] + mgr.STREAM_TOKEN_STALL_S + 5
    m._streams[waiting]["last"] = later - 1                  # the engine is still producing for this one
    with caplog.at_level("WARNING"):
        assert not m.stall_state(now=later)["stalled"]
    assert "isn't reading" in caplog.text
    out.go.set()
    t.join(5)
    assert m._streams[sid]["writing"] is None and m._streams[sid]["chunks"] == 1


def test_only_a_blocked_caller_means_no_stall_state():
    m = _manager()
    sid = m.stream_begin()
    m._streams[sid]["writing"] = m._streams[sid]["since"] - mgr.STREAM_FIRST_TOKEN_STALL_S - 5
    assert m.stall_state() is None and m.stall_refusal() is None


def test_an_engine_stall_beside_a_blocked_caller_still_refuses():
    m = _manager()
    blocked, quiet = m.stream_begin(), m.stream_begin()
    m._streams[blocked]["writing"] = m._streams[blocked]["since"]
    m._streams[quiet]["last"] -= mgr.STREAM_FIRST_TOKEN_STALL_S + 5
    assert m.stall_refusal()[0] == 503
